// ============================================================================
// smrast_index_ue — Universal UE4 / UE5 (.pak/.utoc) -> SMAS01 Asset Indexer
//
// Builds a deterministic SMAS01 binary index consumable by smrast_replay
// (--asset-index <out.smas>) in strict O(1) lookup time (~5 ns/query).
//
// Indexes:
//   1. UTexture2D: every non-degenerate mip (tight raw BCn/RGBA bytes) using
//      the exact bit-identical 64-bit hash of sm_asset_hash_tex_mip().
//   2. UStaticMesh & USkeletalMesh: every LOD full IB and per-section IB slice
//      using the exact bit-identical normalized relative topology hash of
//      sm_asset_hash_ib_slice_u32(), unifying all LODs & submeshes under one
//      canonical /Game/... asset path.
// ============================================================================

using System;
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using CUE4Parse.Compression;
using CUE4Parse.Encryption.Aes;
using CUE4Parse.FileProvider;
using CUE4Parse.FileProvider.Objects;
using CUE4Parse.MappingsProvider.Usmap;
using CUE4Parse.UE4.Assets;
using CUE4Parse.UE4.Assets.Exports.SkeletalMesh;
using CUE4Parse.UE4.Assets.Exports.StaticMesh;
using CUE4Parse.UE4.Assets.Exports.Texture;
using CUE4Parse.UE4.Objects.Core.Misc;
using CUE4Parse.UE4.Versions;
using CUE4Parse.UE4.VirtualFileSystem;
using Newtonsoft.Json.Linq;
using OodleDotNet;

namespace SmrastIndexUe;

internal static class SmAssetHash
{
    public const ulong Magic = 0x0000313053414D53UL; // "SMAS01\0\0"
    public const uint Version = 1u;

    public static ulong Mix64(ulong x)
    {
        x += 0x9e3779b97f4a7c15UL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9UL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebUL;
        return x ^ (x >> 31);
    }

    public static ulong HashBytesStep(ulong h, ReadOnlySpan<byte> data)
    {
        int n = data.Length;
        int i = 0;
        while (i + 8 <= n)
        {
            ulong w = BinaryPrimitives.ReadUInt64LittleEndian(data.Slice(i, 8));
            h ^= w;
            h *= 0x9E3779B97F4A7C15UL;
            h ^= (h >> 33);
            i += 8;
        }
        if (i < n)
        {
            ulong tail = 0UL;
            int rem = n - i;
            for (int k = 0; k < rem; ++k)
                tail |= ((ulong)data[i + k]) << (k * 8);
            h ^= tail ^ ((ulong)rem << 56);
            h *= 0x9E3779B97F4A7C15UL;
            h ^= (h >> 33);
        }
        return h;
    }

    public static bool IsDegenerateMipBytes(ReadOnlySpan<byte> src, uint mipW, uint mipH,
                                            uint blockW, uint blockH, uint blockBytes)
    {
        if (mipW == 0 || mipH == 0 || blockW == 0 || blockH == 0 || blockBytes == 0)
            return true;
        uint bx = (mipW + blockW - 1u) / blockW;
        uint by = (mipH + blockH - 1u) / blockH;
        long tightBytesL = (long)bx * by * blockBytes;
        if (tightBytesL <= 0 || tightBytesL > src.Length)
            return true;
        int totalBlocks = checked((int)((long)bx * by));
        if (totalBlocks <= 1)
            return false;
        int bb = (int)blockBytes;
        ReadOnlySpan<byte> first = src.Slice(0, bb);
        for (int b = 1; b < totalBlocks; ++b)
        {
            if (!src.Slice(b * bb, bb).SequenceEqual(first))
                return false;
        }
        return true;
    }

    public static ulong HashTexMip(ReadOnlySpan<byte> src, uint mipW, uint mipH,
                                   uint blockW, uint blockH, uint blockBytes)
    {
        if (mipW == 0 || mipH == 0 || blockW == 0 || blockH == 0 || blockBytes == 0)
            return 0UL;
        uint bx = (mipW + blockW - 1u) / blockW;
        uint by = (mipH + blockH - 1u) / blockH;
        long tightBytesL = (long)bx * by * blockBytes;
        if (tightBytesL <= 0 || tightBytesL > src.Length)
            return 0UL;
        int tightBytes = (int)tightBytesL;
        ulong h = Mix64(((ulong)mipW << 32) | ((ulong)mipH << 8) | blockBytes);
        h = HashBytesStep(h, src.Slice(0, tightBytes));
        h = Mix64(h);
        return h != 0UL ? h : 1UL;
    }

    public static ulong HashIbSlice(uint[] indices, int firstIndex, int indexCount)
    {
        if (indices == null || indexCount < 3 || firstIndex < 0 || firstIndex + indexCount > indices.Length)
            return 0UL;
        int headN = Math.Min(indexCount, 256);
        int tailStart = (indexCount > 256) ? Math.Max(256, indexCount - 64) : indexCount;
        int tailN = indexCount - tailStart;

        uint minIdx = indices[firstIndex];
        for (int i = 1; i < headN; ++i)
        {
            uint v = indices[firstIndex + i];
            if (v < minIdx) minIdx = v;
        }
        for (int i = 0; i < tailN; ++i)
        {
            uint v = indices[firstIndex + tailStart + i];
            if (v < minIdx) minIdx = v;
        }

        Span<uint> norm = stackalloc uint[320];
        int nOut = 0;
        for (int i = 0; i < headN; ++i)
            norm[nOut++] = indices[firstIndex + i] - minIdx;
        for (int i = 0; i < tailN; ++i)
            norm[nOut++] = indices[firstIndex + tailStart + i] - minIdx;

        ulong h = Mix64((ulong)(uint)indexCount ^ 0x4942544F504F3031UL);
        h = HashBytesStep(h, MemoryMarshal.AsBytes(norm.Slice(0, nOut)));
        h = Mix64(h);
        return h != 0UL ? h : 1UL;
    }

    public static bool PixelFormatBlockInfo(string pf, out uint blockW, out uint blockH, out uint blockBytes)
    {
        blockW = blockH = blockBytes = 0;
        if (string.IsNullOrEmpty(pf)) return false;
        switch (pf)
        {
            case "PF_DXT1":
            case "PF_BC4":
                blockW = 4; blockH = 4; blockBytes = 8; return true;
            case "PF_DXT3":
            case "PF_DXT5":
            case "PF_BC5":
            case "PF_BC6H":
            case "PF_BC7":
                blockW = 4; blockH = 4; blockBytes = 16; return true;
            case "PF_G8":
            case "PF_A8":
            case "PF_R8":
                blockW = 1; blockH = 1; blockBytes = 1; return true;
            case "PF_G16":
            case "PF_R16F":
            case "PF_R16F_FILTER":
            case "PF_R16_UINT":
            case "PF_R16_SINT":
            case "PF_R8G8":
            case "PF_B5G6R5_UNORM":
            case "PF_B5G5R5A1_UNORM":
                blockW = 1; blockH = 1; blockBytes = 2; return true;
            case "PF_B8G8R8A8":
            case "PF_R8G8B8A8":
            case "PF_R8G8B8A8_UINT":
            case "PF_R8G8B8A8_SNORM":
            case "PF_A2B10G10R10":
            case "PF_FloatR11G11B10":
            case "PF_FloatRGB":
            case "PF_R32_FLOAT":
            case "PF_R32_UINT":
            case "PF_R32_SINT":
            case "PF_G16R16":
            case "PF_G16R16F":
            case "PF_G16R16F_FILTER":
                blockW = 1; blockH = 1; blockBytes = 4; return true;
            case "PF_FloatRGBA":
            case "PF_A16B16G16R16":
            case "PF_G32R32F":
            case "PF_R16G16B16A16_UINT":
            case "PF_R16G16B16A16_SINT":
            case "PF_R16G16B16A16_UNORM":
            case "PF_R16G16B16A16_SNORM":
                blockW = 1; blockH = 1; blockBytes = 8; return true;
            case "PF_A32B32G32R32F":
                blockW = 1; blockH = 1; blockBytes = 16; return true;
            default:
                return false;
        }
    }

    public static string CanonicalUePath(string rawPath)
    {
        string s = rawPath.Replace('\\', '/');
        int dot = s.LastIndexOf('.');
        int slash = s.LastIndexOf('/');
        if (dot > slash && dot >= 0) s = s.Substring(0, dot);

        int idxContent = s.IndexOf("/Content/", StringComparison.OrdinalIgnoreCase);
        if (idxContent >= 0)
        {
            string head = s.Substring(0, idxContent);
            string tail = s.Substring(idxContent + "/Content/".Length);
            if (head.Equals("Engine", StringComparison.OrdinalIgnoreCase))
                return "/Engine/" + tail;
            return "/Game/" + tail;
        }
        if (s.StartsWith("Content/", StringComparison.OrdinalIgnoreCase))
            return "/Game/" + s.Substring("Content/".Length);
        return s.StartsWith("/") ? s : "/" + s;
    }

    public static string CanonicalGroup(string path)
    {
        string s = path;
        if (s.Length >= 5)
        {
            int pos = s.Length;
            while (pos > 0 && char.IsDigit(s[pos - 1])) pos--;
            if (pos < s.Length && pos >= 4)
            {
                string pfx = s.Substring(pos - 4, 4);
                if (pfx.Equals("_lod", StringComparison.OrdinalIgnoreCase))
                    s = s.Substring(0, pos - 4);
            }
        }
        return s;
    }
}

internal sealed class IndexedAsset
{
    public string Path;
    public string Group;
    public uint ResourceType; // 1=Texture2D, 2=StaticMesh, 3=SkeletalMesh
    public List<(ulong Hash, uint Meta)> TexHashes = new();
    public List<(ulong Hash, uint Meta)> IbHashes = new();
}

internal static class Program
{
    static EGame ParseGame(string s)
    {
        string low = s.ToLowerInvariant().Replace("-", "_");
        return low switch
        {
            "ue5_1" or "mingmo" or "wuchang" => EGame.GAME_UE5_1,
            "ue5_2" => EGame.GAME_UE5_2,
            "ue5_3" => EGame.GAME_UE5_3,
            "ue5_4" => EGame.GAME_UE5_4,
            "ue4_25" => EGame.GAME_UE4_25,
            "ue4_26" => EGame.GAME_UE4_26,
            "ue4_27" => EGame.GAME_UE4_27,
            "wuwa" or "wuthering_waves" or "wutheringwaves" => EGame.GAME_WutheringWaves,
            _ => Enum.TryParse<EGame>(s, true, out var g) ? g
               : Enum.TryParse<EGame>("GAME_" + s, true, out var g2) ? g2
               : throw new ArgumentException($"Unknown --game value: {s}")
        };
    }

    static int Main(string[] args)
    {
        string pakDir = null;
        string gameStr = "ue5_1";
        string aesHex = null;
        string keysJson = null;
        string usmapPath = null;
        string oodlePath = null;
        string outPath = null;
        string pathContains = null;
        int threads = Math.Min(Environment.ProcessorCount, 16);
        int maxMipDim = 1024;
        int sampleLimit = 0;

        for (int i = 0; i < args.Length; ++i)
        {
            switch (args[i])
            {
                case "--pak-dir": pakDir = args[++i]; break;
                case "--game": gameStr = args[++i]; break;
                case "--aes": aesHex = args[++i]; break;
                case "--keys-json": keysJson = args[++i]; break;
                case "--usmap": usmapPath = args[++i]; break;
                case "--oodle": oodlePath = args[++i]; break;
                case "-o":
                case "--out": outPath = args[++i]; break;
                case "--threads": threads = Math.Max(1, int.Parse(args[++i])); break;
                case "--max-mip-dim": maxMipDim = int.Parse(args[++i]); break;
                case "--sample": sampleLimit = int.Parse(args[++i]); break;
                case "--path-contains": pathContains = args[++i]; break;
                default:
                    Console.Error.WriteLine($"Unknown argument: {args[i]}");
                    return 2;
            }
        }

        if (string.IsNullOrEmpty(pakDir) || string.IsNullOrEmpty(outPath))
        {
            Console.Error.WriteLine("Usage: smrast_index_ue --pak-dir <dir> --game <ue5_1|wuthering_waves|...> -o <out.smas> [--aes <hex>] [--keys-json <path>] [--usmap <path>] [--oodle <liboo2core.so>] [--threads N] [--max-mip-dim 1024]");
            return 2;
        }

        var sw = Stopwatch.StartNew();

        if (!string.IsNullOrEmpty(oodlePath) && File.Exists(oodlePath))
        {
            OodleHelper.Initialize(new Oodle(oodlePath));
            Console.WriteLine($"[smrast_index_ue] Oodle initialized from {oodlePath}");
        }

        var egame = ParseGame(gameStr);
        var provider = new DefaultFileProvider(pakDir, SearchOption.TopDirectoryOnly, new VersionContainer(egame), StringComparer.OrdinalIgnoreCase);
        provider.Initialize();

        var keyDict = new Dictionary<FGuid, FAesKey>();
        if (!string.IsNullOrEmpty(aesHex))
        {
            string norm = aesHex.StartsWith("0x", StringComparison.OrdinalIgnoreCase) ? aesHex : "0x" + aesHex;
            keyDict[new FGuid()] = new FAesKey(norm);
        }
        if (!string.IsNullOrEmpty(keysJson) && File.Exists(keysJson))
        {
            var root = JObject.Parse(File.ReadAllText(keysJson));
            if (root["guid2key"] is JObject g2k)
            {
                foreach (var prop in g2k.Properties())
                {
                    string k = prop.Value.ToString();
                    if (string.IsNullOrWhiteSpace(k)) continue;
                    string norm = k.StartsWith("0x", StringComparison.OrdinalIgnoreCase) ? k : "0x" + k;
                    try
                    {
                        keyDict[new FGuid(prop.Name)] = new FAesKey(norm);
                    }
                    catch { /* ignore malformed guid */ }
                }
            }
        }
        if (keyDict.Count > 0)
            provider.SubmitKeys(keyDict);

        provider.PostMount();

        if (!string.IsNullOrEmpty(usmapPath) && File.Exists(usmapPath))
            provider.MappingsContainer = new FileUsmapTypeMappingsProvider(usmapPath);

        Console.WriteLine($"[smrast_index_ue] Mounted game={egame} files={provider.Files.Count} keys={keyDict.Count} usmap={(provider.MappingsContainer != null)} in {sw.Elapsed.TotalSeconds:F1}s");

        // Collect all .uasset files deterministically
        var uassets = new List<GameFile>(provider.Files.Count / 3);
        foreach (var kv in provider.Files)
        {
            if (!kv.Key.EndsWith(".uasset", StringComparison.OrdinalIgnoreCase)) continue;
            if (!string.IsNullOrEmpty(pathContains) &&
                kv.Key.IndexOf(pathContains, StringComparison.OrdinalIgnoreCase) < 0)
                continue;
            uassets.Add(kv.Value);
        }
        uassets.Sort((a, b) => string.CompareOrdinal(a.Path, b.Path));
        if (sampleLimit > 0 && uassets.Count > sampleLimit)
            uassets = uassets.Take(sampleLimit).ToList();

        Console.WriteLine($"[smrast_index_ue] Scanning {uassets.Count} .uasset packages with {threads} threads (maxMipDim={maxMipDim})...");

        var bag = new ConcurrentBag<IndexedAsset>();
        long scanned = 0, texPkgs = 0, smPkgs = 0, skPkgs = 0, texHashesTot = 0, ibHashesTot = 0, errs = 0;

        var po = new ParallelOptions { MaxDegreeOfParallelism = threads };
        Parallel.ForEach(uassets, po, file =>
        {
            long cur = Interlocked.Increment(ref scanned);
            if ((cur % 10000) == 0)
            {
                Console.WriteLine($"[smrast_index_ue] Progress: {cur}/{uassets.Count} (tex={Interlocked.Read(ref texPkgs)} sm={Interlocked.Read(ref smPkgs)} sk={Interlocked.Read(ref skPkgs)} texH={Interlocked.Read(ref texHashesTot)} ibH={Interlocked.Read(ref ibHashesTot)} err={Interlocked.Read(ref errs)}) {sw.Elapsed.TotalSeconds:F1}s");
            }

            try
            {
                var pkgBase = provider.LoadPackage(file);
                if (pkgBase is not Package pkg) return;

                // Fast header-only class filter (zero export deserialization for Blueprints/Audio/Anim/etc.)
                List<int> targetExports = null;
                for (int ei = 0; ei < pkg.ExportMap.Length; ++ei)
                {
                    string cls = pkg.ExportMap[ei].ClassName;
                    if (cls == "Texture2D" || cls == "StaticMesh" || cls == "SkeletalMesh")
                    {
                        targetExports ??= new List<int>(2);
                        targetExports.Add(ei);
                    }
                }
                if (targetExports == null) return;

                string baseCanon = SmAssetHash.CanonicalUePath(file.Path);
                foreach (int ei in targetExports)
                {
                    var obj = pkg.ExportsLazy[ei]?.Value;
                    if (obj == null) continue;

                    if (obj is UTexture2D tex)
                    {
                        var pd = tex.PlatformData;
                        if (pd == null || pd.Mips == null || pd.Mips.Length == 0) continue;
                        string pfStr = !string.IsNullOrEmpty(pd.PixelFormat) ? pd.PixelFormat : tex.Format.ToString();
                        if (!SmAssetHash.PixelFormatBlockInfo(pfStr, out uint bw, out uint bh, out uint bbytes))
                            continue;

                        // Check if any mip <= maxMipDim exists with dim >= 64
                        bool hasMidMip = false;
                        int smallestNonEmpty = -1;
                        int smallestDim = int.MaxValue;
                        for (int mi = 0; mi < pd.Mips.Length; ++mi)
                        {
                            var m = pd.Mips[mi];
                            if (m == null || m.SizeX < 4 || m.SizeY < 4) continue;
                            int d = Math.Min(m.SizeX, m.SizeY);
                            if (d >= 64 && d <= maxMipDim) hasMidMip = true;
                            if (d < smallestDim) { smallestDim = d; smallestNonEmpty = mi; }
                        }

                        var rec = new IndexedAsset
                        {
                            Path = (targetExports.Count == 1) ? baseCanon : (baseCanon + "." + tex.Name),
                            ResourceType = 1u
                        };
                        rec.Group = SmAssetHash.CanonicalGroup(rec.Path);

                        for (int mi = 0; mi < pd.Mips.Length; ++mi)
                        {
                            var m = pd.Mips[mi];
                            if (m == null || m.SizeX < 4 || m.SizeY < 4) continue;
                            int d = Math.Min(m.SizeX, m.SizeY);
                            if (d > maxMipDim && (hasMidMip || mi != smallestNonEmpty)) continue;

                            byte[] raw = null;
                            try { raw = m.BulkData?.Data; } catch { continue; }
                            if (raw == null || raw.Length == 0) continue;

                            uint mw = (uint)m.SizeX, mh = (uint)m.SizeY;
                            if (SmAssetHash.IsDegenerateMipBytes(raw, mw, mh, bw, bh, bbytes))
                                continue;

                            ulong h = SmAssetHash.HashTexMip(raw, mw, mh, bw, bh, bbytes);
                            if (h != 0UL)
                            {
                                rec.TexHashes.Add((h, (mw << 16) | (mh & 0xFFFFu)));
                            }
                        }

                        if (rec.TexHashes.Count > 0)
                        {
                            bag.Add(rec);
                            Interlocked.Increment(ref texPkgs);
                            Interlocked.Add(ref texHashesTot, rec.TexHashes.Count);
                        }
                    }
                    else if (obj is UStaticMesh sm)
                    {
                        var rd = sm.RenderData;
                        if (rd?.LODs == null || rd.LODs.Length == 0) continue;
                        var rec = new IndexedAsset
                        {
                            Path = (targetExports.Count == 1) ? baseCanon : (baseCanon + "." + sm.Name),
                            ResourceType = 2u
                        };
                        rec.Group = SmAssetHash.CanonicalGroup(rec.Path);

                        var seen = new HashSet<ulong>();
                        foreach (var lod in rd.LODs)
                        {
                            var buf = lod?.IndexBuffer?.Buffer;
                            if (buf == null || buf.Length < 48) continue;
                            ulong hFull = SmAssetHash.HashIbSlice(buf, 0, buf.Length);
                            if (hFull != 0UL && seen.Add(hFull))
                                rec.IbHashes.Add((hFull, (uint)buf.Length));
                            if (lod.Sections != null)
                            {
                                foreach (var sec in lod.Sections)
                                {
                                    int cnt = sec.NumTriangles * 3;
                                    if (cnt < 48) continue;
                                    ulong hSec = SmAssetHash.HashIbSlice(buf, sec.FirstIndex, cnt);
                                    if (hSec != 0UL && seen.Add(hSec))
                                        rec.IbHashes.Add((hSec, (uint)cnt));
                                }
                            }
                        }

                        if (rec.IbHashes.Count > 0)
                        {
                            bag.Add(rec);
                            Interlocked.Increment(ref smPkgs);
                            Interlocked.Add(ref ibHashesTot, rec.IbHashes.Count);
                        }
                    }
                    else if (obj is USkeletalMesh sk)
                    {
                        if (sk.LODModels == null || sk.LODModels.Length == 0) continue;
                        var rec = new IndexedAsset
                        {
                            Path = (targetExports.Count == 1) ? baseCanon : (baseCanon + "." + sk.Name),
                            ResourceType = 3u
                        };
                        rec.Group = SmAssetHash.CanonicalGroup(rec.Path);

                        var seen = new HashSet<ulong>();
                        foreach (var lod in sk.LODModels)
                        {
                            var buf = lod?.Indices?.Buffer;
                            if (buf == null || buf.Length < 48) continue;
                            ulong hFull = SmAssetHash.HashIbSlice(buf, 0, buf.Length);
                            if (hFull != 0UL && seen.Add(hFull))
                                rec.IbHashes.Add((hFull, (uint)buf.Length));
                            if (lod.Sections != null)
                            {
                                foreach (var sec in lod.Sections)
                                {
                                    int cnt = sec.NumTriangles * 3;
                                    if (cnt < 48) continue;
                                    ulong hSec = SmAssetHash.HashIbSlice(buf, sec.BaseIndex, cnt);
                                    if (hSec != 0UL && seen.Add(hSec))
                                        rec.IbHashes.Add((hSec, (uint)cnt));
                                }
                            }
                        }

                        if (rec.IbHashes.Count > 0)
                        {
                            bag.Add(rec);
                            Interlocked.Increment(ref skPkgs);
                            Interlocked.Add(ref ibHashesTot, rec.IbHashes.Count);
                        }
                    }
                }
            }
            catch
            {
                Interlocked.Increment(ref errs);
            }
        });

        // Deterministic sort & SMAS01 serialization
        var assets = bag.ToList();
        assets.Sort((a, b) => string.CompareOrdinal(a.Path, b.Path));

        var texMap = new Dictionary<ulong, (uint AssetId, uint Meta)>(assets.Count * 4);
        var ibMap = new Dictionary<ulong, (uint AssetId, uint Meta)>(assets.Count * 2);
        var texEntries = new List<(ulong Hash, uint AssetId, uint Meta)>(assets.Count * 4);
        var ibEntries = new List<(ulong Hash, uint AssetId, uint Meta)>(assets.Count * 2);

        using var strMs = new MemoryStream(assets.Count * 128);
        var diskRecs = new (uint PathOff, uint GroupOff, uint ResType, uint Flags)[assets.Count];

        for (int i = 0; i < assets.Count; ++i)
        {
            uint aid = (uint)(i + 1);
            var a = assets[i];

            uint pathOff = (uint)strMs.Position;
            byte[] pb = Encoding.UTF8.GetBytes(a.Path);
            strMs.Write(pb, 0, pb.Length);
            strMs.WriteByte(0);

            uint groupOff = (uint)strMs.Position;
            byte[] gb = Encoding.UTF8.GetBytes(a.Group);
            strMs.Write(gb, 0, gb.Length);
            strMs.WriteByte(0);

            diskRecs[i] = (pathOff, groupOff, a.ResourceType, 0u);

            foreach (var (h, meta) in a.TexHashes)
            {
                if (texMap.TryAdd(h, (aid, meta)))
                    texEntries.Add((h, aid, meta));
            }
            foreach (var (h, meta) in a.IbHashes)
            {
                if (ibMap.TryAdd(h, (aid, meta)))
                    ibEntries.Add((h, aid, meta));
            }
        }

        byte[] strBytes = strMs.ToArray();
        string outDir = Path.GetDirectoryName(Path.GetFullPath(outPath));
        if (!string.IsNullOrEmpty(outDir)) Directory.CreateDirectory(outDir);

        using (var fs = File.Create(outPath))
        using (var bw = new BinaryWriter(fs))
        {
            // SmAssetIndexHeader (32 bytes)
            bw.Write(SmAssetHash.Magic);
            bw.Write(SmAssetHash.Version);
            bw.Write((uint)diskRecs.Length);
            bw.Write((uint)texEntries.Count);
            bw.Write((uint)ibEntries.Count);
            bw.Write((ulong)strBytes.Length);

            // SmAssetDiskRec[] (16 bytes each)
            foreach (var r in diskRecs)
            {
                bw.Write(r.PathOff);
                bw.Write(r.GroupOff);
                bw.Write(r.ResType);
                bw.Write(r.Flags);
            }

            // SmAssetHashEntry[] tex (16 bytes each)
            foreach (var e in texEntries)
            {
                bw.Write(e.Hash);
                bw.Write(e.AssetId);
                bw.Write(e.Meta);
            }

            // SmAssetHashEntry[] ib (16 bytes each)
            foreach (var e in ibEntries)
            {
                bw.Write(e.Hash);
                bw.Write(e.AssetId);
                bw.Write(e.Meta);
            }

            // NUL-terminated UTF-8 string table
            bw.Write(strBytes);
        }

        long outSize = new FileInfo(outPath).Length;
        Console.WriteLine($"[smrast_index_ue] DONE in {sw.Elapsed.TotalSeconds:F1}s -> {outPath} ({outSize / (1024.0 * 1024.0):F2} MB)");
        Console.WriteLine($"[smrast_index_ue] assets={assets.Count} (tex={texPkgs} sm={smPkgs} sk={skPkgs}) uniq_tex_hashes={texEntries.Count} uniq_ib_hashes={ibEntries.Count} errs={errs}");
        return 0;
    }
}
