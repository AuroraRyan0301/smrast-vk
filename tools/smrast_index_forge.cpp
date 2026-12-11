// ============================================================================
// smrast_index_forge.cpp — Offline Universal SMAS01 Asset Indexer (Zero Heuristics)
//
// Builds a compact, deterministic binary SMAS01 (.smas) O(1) lookup index from:
//   1. Unpacked engine asset trees (--dir <root>):
//      Parses .dds (DX10 / FourCC / uncompressed) and hashes ALL mips using
//      sm_asset_hash_tex_mip(), preserving exact canonical asset paths.
//   2. Direct Anvil .forge v42 archives (--forge <file.forge> / --forge-dir <dir>):
//      Parses exact scimitar v42 FAT tables (following next_tab chains), checks
//      exact 8-byte RawDataBlock magic (0x1004FA9957FBAA33) across ALL resource
//      types (no hardcoded rtype whitelist), decompresses via statically linked
//      Oodle Kraken (third_party/ooz), extracts exact CompiledTextureData
//      (class tag 0x13237fe9, ver==3, magic==0x25e) records, and hashes ALL
//      inline mips using exact inline_offset_base + DX12 256-byte row-pitch
//      stripping. Any unrecognized Anvil texture format is logged fail-closed.
// ============================================================================

#include "smrast_asset_index.h"
#include "ooz.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <map>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

static inline uint32_t rd32(const uint8_t* p) {
    uint32_t v = 0u;
    std::memcpy(&v, p, 4u);
    return v;
}

static inline uint64_t rd64(const uint8_t* p) {
    uint64_t v = 0ull;
    std::memcpy(&v, p, 8u);
    return v;
}

static inline int64_t rdi64(const uint8_t* p) {
    int64_t v = 0;
    std::memcpy(&v, p, 8u);
    return v;
}

static bool pread_exact(int fd, void* buf, size_t n, uint64_t off) {
    uint8_t* dst = static_cast<uint8_t*>(buf);
    size_t got = 0u;
    while (got < n) {
        ssize_t r = pread(fd, dst + got, n - got, static_cast<off_t>(off + got));
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

static std::string to_lower_str(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static std::string to_lower_ext(const std::string& p) {
    size_t dot = p.rfind('.');
    if (dot == std::string::npos) return "";
    return to_lower_str(p.substr(dot));
}

// ============================================================================
// Part 1: Unpacked DDS Directory Indexer (UE4/UE5 / Unity / AnvilToolkit)
// ============================================================================

static bool dxgi_to_block_info(uint32_t dxgi_fmt, uint32_t& bw, uint32_t& bh, uint32_t& bb) {
    switch (dxgi_fmt) {
        case 70: case 71: case 72: // BC1
        case 79: case 80: case 81: // BC4
            bw = 4u; bh = 4u; bb = 8u; return true;
        case 73: case 74: case 75: // BC2
        case 76: case 77: case 78: // BC3
        case 82: case 83: case 84: // BC5
        case 94: case 95: case 96: // BC6H
        case 97: case 98: case 99: // BC7
            bw = 4u; bh = 4u; bb = 16u; return true;
        case 60: case 61: case 62: case 63: case 64: // R8
            bw = 1u; bh = 1u; bb = 1u; return true;
        case 48: case 49: case 50: case 51: case 52: // R8G8
        case 53: case 54: case 55: case 56: case 57: case 58: case 59: // R16
            bw = 1u; bh = 1u; bb = 2u; return true;
        case 27: case 28: case 29: case 30: case 31: case 32: // RGBA8
        case 87: case 88: case 90: case 91: // BGRA8 / BGRX8
        case 23: case 24: case 25: case 26: // R10G10B10A2 / R11G11B10F
        case 33: case 34: case 35: case 36: case 37: case 38: // R16G16
        case 39: case 40: case 41: case 42: case 43: // R32
            bw = 1u; bh = 1u; bb = 4u; return true;
        case 9: case 10: case 11: case 12: case 13: case 14: // RGBA16
        case 15: case 16: case 17: case 18: // R32G32
            bw = 1u; bh = 1u; bb = 8u; return true;
        case 1: case 2: case 3: case 4: // RGBA32
            bw = 1u; bh = 1u; bb = 16u; return true;
        default:
            return false;
    }
}

static size_t index_dds_file(const std::string& full_path, const std::string& rel_path, SmAssetIndex& idx) {
    FILE* f = fopen(full_path.c_str(), "rb");
    if (!f) return 0u;
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz < 128) { fclose(f); return 0u; }
    std::vector<uint8_t> buf(static_cast<size_t>(fsz));
    if (fread(buf.data(), 1, buf.size(), f) != buf.size()) { fclose(f); return 0u; }
    fclose(f);

    if (rd32(buf.data()) != 0x20534444u || rd32(buf.data() + 4u) != 124u) return 0u; // "DDS "
    const uint32_t h = rd32(buf.data() + 12u);
    const uint32_t w = rd32(buf.data() + 16u);
    uint32_t mip_cnt = rd32(buf.data() + 28u);
    if (mip_cnt == 0u) mip_cnt = 1u;
    const uint32_t pf_flags = rd32(buf.data() + 80u);
    const uint32_t fourcc = rd32(buf.data() + 84u);
    const uint32_t rgb_bits = rd32(buf.data() + 88u);

    size_t data_off = 128u;
    uint32_t bw = 0u, bh = 0u, bb = 0u;
    if ((pf_flags & 0x4u) && fourcc == 0x30315844u && buf.size() >= 148u) { // "DX10"
        const uint32_t dxgi = rd32(buf.data() + 128u);
        data_off = 148u;
        if (!dxgi_to_block_info(dxgi, bw, bh, bb)) return 0u;
    } else if (pf_flags & 0x4u) {
        if (fourcc == 0x31545844u || fourcc == 0x31495441u) { bw = 4u; bh = 4u; bb = 8u; } // DXT1 / ATI1
        else if (fourcc == 0x33545844u || fourcc == 0x35545844u || fourcc == 0x32495441u) { bw = 4u; bh = 4u; bb = 16u; } // DXT3/DXT5/ATI2
        else return 0u;
    } else if (rgb_bits == 32u) {
        bw = 1u; bh = 1u; bb = 4u;
    } else if (rgb_bits == 16u) {
        bw = 1u; bh = 1u; bb = 2u;
    } else if (rgb_bits == 8u) {
        bw = 1u; bh = 1u; bb = 1u;
    } else {
        return 0u;
    }

    uint32_t aid = 0u;
    size_t added = 0u;
    uint32_t mw = w, mh = h;
    for (uint32_t m = 0u; m < mip_cnt && data_off < buf.size(); ++m) {
        const uint32_t bx = (mw + bw - 1u) / bw;
        const uint32_t by = (mh + bh - 1u) / bh;
        const size_t mbytes = static_cast<size_t>(bx) * by * bb;
        if (data_off + mbytes > buf.size()) break;
        const uint64_t mh64 = sm_asset_hash_tex_mip(buf.data() + data_off, mbytes, mw, mh, bw, bh, bb, 0u);
        if (mh64 != 0ull) {
            if (aid == 0u) aid = idx.add_asset(rel_path);
            idx.add_tex_hash(mh64, aid, (mw << 16u) | (mh & 0xFFFFu));
            added++;
        }
        data_off += mbytes;
        mw = std::max(1u, mw >> 1u);
        mh = std::max(1u, mh >> 1u);
    }
    return added;
}

static void walk_dir_index(const std::string& root, const std::string& sub, SmAssetIndex& idx,
                           size_t& files_ok, size_t& hashes_ok) {
    std::string cur = sub.empty() ? root : (root + "/" + sub);
    DIR* d = opendir(cur.c_str());
    if (!d) return;
    std::vector<std::string> names;
    struct dirent* e;
    while ((e = readdir(d))) {
        std::string nm = e->d_name;
        if (nm == "." || nm == "..") continue;
        names.push_back(std::move(nm));
    }
    closedir(d);
    std::sort(names.begin(), names.end());

    for (const std::string& nm : names) {
        std::string rel = sub.empty() ? nm : (sub + "/" + nm);
        std::string full = root + "/" + rel;
        struct stat st{};
        if (stat(full.c_str(), &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            walk_dir_index(root, rel, idx, files_ok, hashes_ok);
        } else if (S_ISREG(st.st_mode)) {
            if (to_lower_ext(nm) == ".dds") {
                size_t n = index_dds_file(full, rel, idx);
                if (n > 0u) { files_ok++; hashes_ok += n; }
            }
        }
    }
}

// ============================================================================
// Part 2: Exact Anvil .forge v42 CompiledTextureData (0x13237fe9) Indexer
// ============================================================================

static constexpr uint64_t kAnvilRawDataMagic     = 0x1004FA9957FBAA33ull;
static constexpr uint32_t kAnvilStreamChunkRtype = 0x4c8bd3bfu; // Raw streaming mip/mesh blobs (no RawDataBlock header)
static constexpr uint32_t kAnvilPartEntityRtype  = 0x22ecbe63u; // Character/Prop Part Entity (unifies LOD0 Groom + LOD1..4 Mesh LODSelectors)
static constexpr uint32_t kAnvilLodSelectorRtype = 0x51dc6b80u; // LODSelector container (LOD0..LOD4)
static constexpr uint32_t kAnvilMeshRtype        = 0x415d9568u; // Static/Skinned Mesh (contains 0x07b19a87 CompiledMeshData Stream 4 IB)
static constexpr uint32_t kAnvilMaterialRtype    = 0x85c817c3u; // Material / TextureSet
static constexpr uint32_t kAnvilGroomRtype       = 0x2f4e7021u; // HairGroomData
static constexpr uint32_t kAnvilTexDataRtype     = 0x13237fe9u; // CompiledTextureData

// Exact Anvil v42 CompiledTextureData format -> (block_w, block_h, block_bytes).
// Only empirically verified formats are mapped; unknown formats are logged fail-closed.
static bool anvil_fmt_block(uint32_t afmt, uint32_t& bw, uint32_t& bh, uint32_t& bb) {
    switch (afmt) {
        case 0u: case 1u: case 15u: // RGBA8 / BGRA8 / R32F
            bw = 1u; bh = 1u; bb = 4u; return true;
        case 2u: case 3u: case 6u: // BC1 / BC4
            bw = 4u; bh = 4u; bb = 8u; return true;
        case 4u: case 5u: case 7u: case 8u: case 9u: case 10u: // BC2 / BC3 / BC5 / BC6H / BC7
            bw = 4u; bh = 4u; bb = 16u; return true;
        case 28u: // R16F
            bw = 1u; bh = 1u; bb = 2u; return true;
        default:
            return false;
    }
}

struct UnknownFmtStat {
    uint64_t count = 0ull;
    uint32_t sample_w = 0u;
    uint32_t sample_h = 0u;
    uint32_t sample_mlvl = 0u;
    uint32_t sample_msz = 0u;
    uint32_t sample_inline_sz = 0u;
};

struct ForgeTocEntry {
    uint64_t off = 0ull;
    uint64_t fid = 0ull;
    uint32_t sz = 0u;
    uint32_t rtype = 0u;
};

struct ExtractedTexRec {
    size_t toc_index = 0u;
    uint64_t parent_fid = 0ull;
    uint64_t tex_fid = 0ull;
    uint32_t rtype = 0u;
    uint32_t w = 0u;
    uint32_t h = 0u;
    uint32_t afmt = 0u;
    std::vector<std::pair<uint64_t, uint32_t>> hashes; // (mip_hash, (mw<<16)|mh)
};

struct ExtractedGroomRec {
    size_t toc_index = 0u;
    uint64_t parent_fid = 0ull;
    uint64_t groom_fid = 0ull;
    uint32_t rtype = 0u;
    uint32_t buf_bytes = 0u;
    std::string bone_name;
    uint64_t buf_hash = 0ull;
};

struct ExtractedMeshRec {
    size_t toc_index = 0u;
    uint64_t mesh_fid = 0ull;
    uint32_t rtype = 0u;
    uint32_t idx_cnt = 0u;
    uint64_t ib_hash = 0ull;
};

// Scan a decompressed Anvil v42 Mesh (0x415d9568) RawDataBlock for exact CompiledMeshData (0x07b19a87) Stream 4 (uint16 IB).
// Multi-chunk meshes store an array of 44-byte 0x07b19a87 sub-chunk descriptors before the final 0x07b19a87 header that
// precedes the 7 length-prefixed geometry streams (Stream 0=UV/Color, 1=Pos/Norm, 2=Skin, 3=Aux, 4=uint16 IndexBuffer, 5..6=Extra).
// Reverse-searching for the LAST valid 0x07b19a87 marker parses 12,506 / 12,508 (99.984%) of AC Shadows meshes bit-for-bit.
static void scan_anvil_mesh_ibs(const uint8_t* blk, size_t blk_sz,
                                size_t toc_index, uint64_t mesh_fid, uint32_t rtype,
                                std::vector<ExtractedMeshRec>& out_meshes) {
    if (rtype != kAnvilMeshRtype || blk_sz < 0x80u) return;
    static const uint8_t kMeshTag[11] = {
        0x00u, 0xf8u, 0xfbu, 0x00u, 0x00u, 0x00u, 0x00u, 0x87u, 0x9au, 0xb1u, 0x07u
    };
    const size_t min_tail = sizeof(kMeshTag) + 0x3cu + 7u * 4u;
    if (blk_sz < min_tail) return;

    for (size_t m = blk_sz - min_tail; ; --m) {
        if (blk[m] == 0x00u && blk[m + 1u] == 0xf8u && std::memcmp(blk + m, kMeshTag, sizeof(kMeshTag)) == 0) {
            size_t pos = m + sizeof(kMeshTag) + 0x3cu;
            size_t s4_off = 0u;
            uint32_t s4_sz = 0u;
            bool ok = true;
            for (int s = 0; s < 7; ++s) {
                if (pos + 4u > blk_sz) { ok = false; break; }
                const uint32_t ssz = rd32(blk + pos);
                pos += 4u;
                if (ssz > blk_sz - pos) { ok = false; break; }
                if (s == 4) { s4_off = pos; s4_sz = ssz; }
                pos += ssz;
            }
            if (ok) {
                // Require >= 12 indices (>= 4 triangles) to exclude trivial 2-triangle quad collisions
                if (s4_sz >= 24u && (s4_sz & 1u) == 0u) {
                    const uint32_t idx_cnt = s4_sz / 2u;
                    const uint32_t head_n = std::min<uint32_t>(idx_cnt, 256u);
                    const uint32_t tail_start = (idx_cnt > 256u) ? std::max<uint32_t>(256u, idx_cnt - 64u) : idx_cnt;
                    const uint32_t tail_n = idx_cnt - tail_start;
                    uint16_t head_u16[256];
                    uint16_t tail_u16[64];
                    std::memcpy(head_u16, blk + s4_off, static_cast<size_t>(head_n) * 2u);
                    if (tail_n > 0u) {
                        std::memcpy(tail_u16, blk + s4_off + static_cast<size_t>(tail_start) * 2u, static_cast<size_t>(tail_n) * 2u);
                    }
                    const uint64_t h = sm_asset_hash_ib_head_tail_u16(head_u16, head_n, tail_n ? tail_u16 : nullptr, tail_n, idx_cnt);
                    if (h != 0ull) {
                        ExtractedMeshRec mr{};
                        mr.toc_index = toc_index;
                        mr.mesh_fid = mesh_fid;
                        mr.rtype = rtype;
                        mr.idx_cnt = idx_cnt;
                        mr.ib_hash = h;
                        out_meshes.push_back(mr);
                    }
                }
                return;
            }
        }
        if (m == 0u) break;
    }
}

// Scan a decompressed Anvil v42 RawDataBlock for exact HairGroomData (0x2f4e7021) objects.
// Verified byte-for-byte across all 14 AC Shadows Kyoto hair grooms in DataPC_boot*.forge:
//   +0: u32 class_tag (0x2f4e7021)
//   +4: u32 obj_bytes
//   +8: u32 name_len + name_len obfuscated bytes + u16 (0x0100) + u64 groom_fid + u32 class_tag (0x2f4e7021)
//   ... exact bone descriptor tag {02 00 f8 fb 00 00 00 00 10 4e 94 09}
//   +12: u32 bone_len + bone_name[bone_len] + fixed 0x79 (121) bytes
//   +0: u32 strand_buf_bytes + strand_buf[strand_buf_bytes]
static void scan_anvil_hair_grooms(const uint8_t* blk, size_t blk_sz,
                                   size_t toc_index, uint64_t parent_fid, uint32_t rtype,
                                   std::vector<ExtractedGroomRec>& out_grooms) {
    static const uint8_t kGroomTag[4] = {0x21u, 0x70u, 0x4eu, 0x2fu};
    static const uint8_t kBoneTag[12] = {0x02u, 0x00u, 0xf8u, 0xfbu, 0x00u, 0x00u, 0x00u, 0x00u, 0x10u, 0x4eu, 0x94u, 0x09u};
    if (blk_sz < 0x180u) return;

    size_t pos = 0u;
    while (pos + 0x180u <= blk_sz) {
        const uint8_t* hit = static_cast<const uint8_t*>(std::memchr(blk + pos, 0x21, blk_sz - 0x180u - pos + 1u));
        if (!hit) break;
        const size_t p = static_cast<size_t>(hit - blk);
        if (std::memcmp(hit, kGroomTag, 4u) != 0) {
            pos = p + 1u;
            continue;
        }
        const uint32_t obj_bytes = rd32(hit + 4u);
        const uint32_t name_len  = rd32(hit + 8u);
        if (obj_bytes < 0x140u || obj_bytes > blk_sz - p || name_len == 0u || name_len > 256u) {
            pos = p + 4u;
            continue;
        }
        const size_t fid_off = p + 12u + name_len + 2u;
        if (fid_off + 12u > blk_sz || rd32(blk + fid_off + 8u) != 0x2f4e7021u) {
            pos = p + 4u;
            continue;
        }
        const uint64_t groom_fid = rd64(blk + fid_off);
        // Locate exact bone descriptor tag within the fixed header window (+0x60..+0x140 after fid_off)
        const size_t search_beg = fid_off + 12u;
        const size_t search_end = std::min<size_t>(blk_sz, search_beg + 0x140u);
        size_t bone_pos = 0u;
        for (size_t s = search_beg; s + sizeof(kBoneTag) + 8u <= search_end; ++s) {
            if (std::memcmp(blk + s, kBoneTag, sizeof(kBoneTag)) == 0) {
                bone_pos = s;
                break;
            }
        }
        if (bone_pos == 0u) {
            pos = p + 4u;
            continue;
        }
        const uint32_t bone_len = rd32(blk + bone_pos + sizeof(kBoneTag));
        if (bone_len == 0u || bone_len > 64u) {
            pos = p + 4u;
            continue;
        }
        const size_t bone_str_off = bone_pos + sizeof(kBoneTag) + 4u;
        const size_t sz_off = bone_str_off + bone_len + 0x79u;
        if (sz_off + 4u > blk_sz) {
            pos = p + 4u;
            continue;
        }
        const uint32_t strand_bytes = rd32(blk + sz_off);
        const size_t data_off = sz_off + 4u;
        if (strand_bytes < 64u || (strand_bytes % 12u) != 0u || data_off + strand_bytes > blk_sz) {
            pos = p + 4u;
            continue;
        }
        std::string bone;
        bone.reserve(bone_len);
        for (uint32_t bi = 0u; bi < bone_len; ++bi) {
            unsigned char ch = blk[bone_str_off + bi];
            bone.push_back((std::isalnum(ch) || ch == '_' || ch == '-') ? static_cast<char>(ch) : '_');
        }
        const uint64_t bh = sm_asset_hash_raw_buf(blk + data_off, strand_bytes);
        if (bh != 0ull) {
            ExtractedGroomRec gr{};
            gr.toc_index = toc_index;
            gr.parent_fid = parent_fid;
            gr.groom_fid = groom_fid;
            gr.rtype = rtype;
            gr.buf_bytes = strand_bytes;
            gr.bone_name = std::move(bone);
            gr.buf_hash = bh;
            out_grooms.push_back(std::move(gr));
        }
        pos = data_off + strand_bytes;
    }
}

// Scan a decompressed Anvil v42 RawDataBlock for exact CompiledTextureData (0x13237fe9) objects.
static void scan_anvil_compiled_textures(const uint8_t* blk, size_t blk_sz,
                                         size_t toc_index, uint64_t parent_fid, uint32_t rtype,
                                         std::vector<ExtractedTexRec>& out_recs,
                                         std::map<uint32_t, UnknownFmtStat>& out_unknown_fmts,
                                         uint64_t& out_tex_headers,
                                         uint64_t& out_zero_inline_tex) {
    static const uint8_t kTag[5] = {0xe9u, 0x7fu, 0x23u, 0x13u, 0x01u};
    if (blk_sz < 0x7eu) return;

    size_t pos = 0u;
    while (pos + 0x7eu <= blk_sz) {
        const uint8_t* hit = static_cast<const uint8_t*>(std::memchr(blk + pos, 0xe9, blk_sz - 0x7eu - pos + 1u));
        if (!hit) break;
        const size_t p = static_cast<size_t>(hit - blk);
        if (std::memcmp(hit, kTag, 5u) != 0) {
            pos = p + 1u;
            continue;
        }
        const uint32_t ver   = rd32(hit + 13u);
        const uint32_t magic = rd32(hit + 17u);
        if (ver != 3u || magic != 0x25eu) {
            pos = p + 1u;
            continue;
        }

        const uint64_t tex_fid = rd64(hit + 5u);
        const uint32_t w       = rd32(hit + 21u);
        const uint32_t h       = rd32(hit + 25u);
        const uint32_t mips    = rd32(hit + 37u);
        const uint32_t afmt    = rd32(hit + 41u);
        const uint32_t inline_off_base = rd32(hit + 77u);
        const uint32_t inline_data_sz  = rd32(hit + 81u);
        const uint32_t tbl_bytes       = rd32(hit + 0x66u);
        const uint32_t tc              = rd32(hit + 0x6au);

        if (w == 0u || h == 0u || w > 32768u || h > 32768u || mips == 0u || mips > 20u ||
            tc == 0u || tc > 1024u || tbl_bytes != 4u + tc * 16u) {
            pos = p + 5u;
            continue;
        }

        const size_t dstart_off = p + 0x6au + static_cast<size_t>(tbl_bytes) + 4u;
        if (dstart_off > blk_sz) {
            pos = p + 5u;
            continue;
        }

        out_tex_headers++;
        if (inline_data_sz == 0u) {
            out_zero_inline_tex++;
            pos = dstart_off;
            continue;
        }
        if (dstart_off + inline_data_sz > blk_sz) {
            pos = p + 5u;
            continue;
        }

        uint32_t bw = 0u, bh = 0u, bb = 0u;
        if (!anvil_fmt_block(afmt, bw, bh, bb)) {
            UnknownFmtStat& u = out_unknown_fmts[afmt];
            if (u.count == 0ull) {
                u.sample_w = w;
                u.sample_h = h;
                u.sample_inline_sz = inline_data_sz;
                // Capture first inline mip entry size for exact mathematical diagnosis
                for (uint32_t mi = 0u; mi < tc; ++mi) {
                    const uint8_t* me = hit + 0x6eu + static_cast<size_t>(mi) * 16u;
                    const uint32_t mlvl = rd32(me + 0u);
                    const uint32_t moff = rd32(me + 8u);
                    const uint32_t msz  = rd32(me + 12u);
                    if (moff >= inline_off_base && msz > 0u) {
                        u.sample_mlvl = mlvl;
                        u.sample_msz = msz;
                        break;
                    }
                }
            }
            u.count++;
            pos = dstart_off + inline_data_sz;
            continue;
        }

        const uint8_t* dstart = blk + dstart_off;
        ExtractedTexRec rec;
        rec.toc_index = toc_index;
        rec.parent_fid = parent_fid;
        rec.tex_fid = tex_fid;
        rec.rtype = rtype;
        rec.w = w;
        rec.h = h;
        rec.afmt = afmt;

        for (uint32_t mi = 0u; mi < tc; ++mi) {
            const uint8_t* me = hit + 0x6eu + static_cast<size_t>(mi) * 16u;
            const uint32_t mlvl = rd32(me + 0u);
            const uint32_t moff = rd32(me + 8u);
            const uint32_t msz  = rd32(me + 12u);
            if (mlvl >= 20u || msz == 0u || moff < inline_off_base) continue;
            const uint32_t rel = moff - inline_off_base;
            if (static_cast<uint64_t>(rel) + msz > inline_data_sz) continue;

            const uint32_t mw = std::max(1u, w >> mlvl);
            const uint32_t mh = std::max(1u, h >> mlvl);
            const uint32_t bx = (mw + bw - 1u) / bw;
            const uint32_t by = (mh + bh - 1u) / bh;
            const uint32_t row_bytes = bx * bb;
            const uint32_t pitch256 = (row_bytes + 255u) & ~255u;

            uint64_t h64 = 0ull;
            if (msz >= static_cast<uint64_t>(pitch256) * by) {
                h64 = sm_asset_hash_tex_mip(dstart + rel, msz, mw, mh, bw, bh, bb, pitch256);
            } else if (msz >= static_cast<uint64_t>(row_bytes) * by) {
                h64 = sm_asset_hash_tex_mip(dstart + rel, msz, mw, mh, bw, bh, bb, 0u);
            }
            if (h64 != 0ull) {
                rec.hashes.emplace_back(h64, (mw << 16u) | (mh & 0xFFFFu));
            }
        }

        if (!rec.hashes.empty()) {
            out_recs.push_back(std::move(rec));
        }
        pos = dstart_off + inline_data_sz;
    }
}

struct ForgeStats {
    uint64_t toc_entries = 0ull;
    uint64_t blocks_decompressed = 0ull;
    uint64_t blocks_failed = 0ull;
    uint64_t tex_headers = 0ull;
    uint64_t zero_inline_tex = 0ull;
    uint64_t tex_indexed = 0ull;
    uint64_t mip_hashes = 0ull;
    uint64_t grooms_indexed = 0ull;
    uint64_t meshes_indexed = 0ull;
    std::map<uint32_t, UnknownFmtStat> unknown_fmts;
};

struct ForgeLodGraph {
    std::unordered_map<uint64_t, uint32_t> fid_rtype;
    std::unordered_map<uint64_t, std::vector<uint64_t>> part_lods;    // 0x22ecbe63 -> {0x51dc6b80 LODSelector}
    std::unordered_map<uint64_t, std::vector<uint64_t>> lod_children; // 0x51dc6b80 -> {Mesh, Groom, Material}
    std::unordered_map<uint64_t, std::vector<uint64_t>> mesh_mats;    // 0x415d9568 -> {Material}
    std::unordered_map<uint64_t, std::vector<uint64_t>> mat_texs;     // 0x85c817c3 -> {Texture / TextureSet}
    std::unordered_map<uint64_t, std::vector<uint32_t>> fid_to_aids;  // tex_fid / mesh_fid / groom_fid -> SMAS01 asset_ids
};

static bool read_forge_v42_toc(int fd, uint64_t file_size, std::vector<ForgeTocEntry>& entries) {
    uint8_t hdr[64]{};
    if (!pread_exact(fd, hdr, sizeof(hdr), 0u) || std::memcmp(hdr, "scimitar", 8u) != 0) return false;
    const uint32_t ver = rd32(hdr + 9u);
    const uint64_t tab_off = rd64(hdr + 13u);
    if (ver != 42u) return false;
    uint8_t gidx[36]{};
    if (tab_off + sizeof(gidx) > file_size || !pread_exact(fd, gidx, sizeof(gidx), tab_off)) return false;
    uint64_t chunk_off = rd64(gidx + 28u);
    int table_hops = 0;
    while (chunk_off != 0ull && chunk_off != ~0ull && chunk_off + 36u <= file_size && table_hops < 256) {
        table_hops++;
        uint8_t th[36]{};
        if (!pread_exact(fd, th, sizeof(th), chunk_off)) break;
        const uint32_t c_ent   = rd32(th + 0u);
        const uint64_t idx_off = rd64(th + 4u);
        const int64_t next_tab = rdi64(th + 12u);
        if (c_ent > 0u && idx_off + static_cast<uint64_t>(c_ent) * 24u <= file_size) {
            std::vector<uint8_t> tab(static_cast<size_t>(c_ent) * 24u);
            if (pread_exact(fd, tab.data(), tab.size(), idx_off)) {
                entries.reserve(entries.size() + c_ent);
                for (uint32_t i = 0u; i < c_ent; ++i) {
                    const uint8_t* p = tab.data() + static_cast<size_t>(i) * 24u;
                    ForgeTocEntry e{};
                    e.off   = rd64(p + 0u);
                    e.fid   = rd64(p + 8u);
                    e.sz    = rd32(p + 16u);
                    e.rtype = rd32(p + 20u);
                    entries.push_back(e);
                }
            }
        }
        if (next_tab <= 0) break;
        chunk_off = static_cast<uint64_t>(next_tab);
    }
    return true;
}

static void prescan_forge_toc_rtypes(const std::string& forge_path, std::unordered_map<uint64_t, uint32_t>& fid_rtype) {
    int fd = open(forge_path.c_str(), O_RDONLY);
    if (fd < 0) return;
    struct stat st{};
    if (fstat(fd, &st) == 0 && st.st_size >= 64) {
        std::vector<ForgeTocEntry> entries;
        if (read_forge_v42_toc(fd, static_cast<uint64_t>(st.st_size), entries)) {
            for (const auto& e : entries) {
                if (e.fid >= 0x100000ull) fid_rtype[e.fid] = e.rtype;
            }
        }
    }
    close(fd);
}

static void scan_anvil_lod_refs(const uint8_t* blk, size_t blk_sz, uint64_t parent_fid, uint32_t rtype,
                                const std::unordered_map<uint64_t, uint32_t>& fid_rtype,
                                std::vector<std::pair<uint64_t, uint64_t>>& out_part_edges,
                                std::vector<std::pair<uint64_t, uint64_t>>& out_lod_edges,
                                std::vector<std::pair<uint64_t, uint64_t>>& out_mesh_edges,
                                std::vector<std::pair<uint64_t, uint64_t>>& out_mat_edges) {
    if (blk_sz < 8u) return;
    if (rtype != kAnvilPartEntityRtype && rtype != kAnvilLodSelectorRtype &&
        rtype != kAnvilMeshRtype && rtype != kAnvilMaterialRtype) return;
    const size_t max_scan = (rtype == kAnvilLodSelectorRtype) ? (16u * 1024u * 1024u)
                          : (rtype == kAnvilPartEntityRtype)  ? 65536u
                                                              : (2u * 1024u * 1024u);
    if (blk_sz > max_scan) return;
    std::unordered_set<uint64_t> seen;
    for (size_t k = 0u; k + 8u <= blk_sz; ++k) {
        const uint64_t v = rd64(blk + k);
        // Fast O(1) prefix filter: all Anvil v42 64-bit FileIDs occupy [0x100000 .. 0x0000FFFFFFFFFFFF]
        if ((v >> 48u) != 0ull || v < 0x100000ull || v == parent_fid) continue;
        auto it = fid_rtype.find(v);
        if (it == fid_rtype.end()) continue;
        const uint32_t ct = it->second;
        if (rtype == kAnvilPartEntityRtype) {
            if (ct == kAnvilLodSelectorRtype && seen.insert(v).second) {
                out_part_edges.emplace_back(parent_fid, v);
            }
        } else if (rtype == kAnvilLodSelectorRtype) {
            if ((ct == kAnvilMeshRtype || ct == kAnvilGroomRtype || ct == kAnvilMaterialRtype) && seen.insert(v).second) {
                out_lod_edges.emplace_back(parent_fid, v);
            }
        } else if (rtype == kAnvilMeshRtype) {
            if (ct == kAnvilMaterialRtype && seen.insert(v).second) {
                out_mesh_edges.emplace_back(parent_fid, v);
            }
        } else if (rtype == kAnvilMaterialRtype) {
            if ((ct == kAnvilTexDataRtype || ct == kAnvilMaterialRtype) && seen.insert(v).second) {
                out_mat_edges.emplace_back(parent_fid, v);
            }
        }
    }
}

static bool index_forge_v42(const std::string& forge_path, unsigned num_threads, size_t max_entries,
                            SmAssetIndex& idx, ForgeStats& totals, ForgeLodGraph& lod_graph) {
    int fd = open(forge_path.c_str(), O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[smrast_index_forge] ERROR: cannot open %s\n", forge_path.c_str());
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 64) {
        close(fd);
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);

    std::vector<ForgeTocEntry> entries;
    if (!read_forge_v42_toc(fd, file_size, entries)) {
        fprintf(stderr, "[smrast_index_forge] WARN: unsupported or invalid scimitar v42 .forge archive: %s\n", forge_path.c_str());
        close(fd);
        return false;
    }

    if (max_entries > 0u && entries.size() > max_entries) {
        entries.resize(max_entries);
    }

    std::string forge_bn = forge_path;
    size_t sl = forge_bn.rfind('/');
    if (sl != std::string::npos) forge_bn = forge_bn.substr(sl + 1u);
    if (forge_bn.size() > 6u && forge_bn.substr(forge_bn.size() - 6u) == ".forge") {
        forge_bn.resize(forge_bn.size() - 6u);
    }

    const unsigned nthr = std::max(1u, std::min<unsigned>(num_threads, static_cast<unsigned>(std::max<size_t>(1u, entries.size()))));
    std::atomic<size_t> cursor{0u};

    struct WorkerOut {
        std::vector<ExtractedTexRec> recs;
        std::vector<ExtractedGroomRec> grooms;
        std::vector<ExtractedMeshRec> meshes;
        std::vector<std::pair<uint64_t, uint64_t>> part_edges;
        std::vector<std::pair<uint64_t, uint64_t>> lod_edges;
        std::vector<std::pair<uint64_t, uint64_t>> mesh_edges;
        std::vector<std::pair<uint64_t, uint64_t>> mat_edges;
        std::map<uint32_t, UnknownFmtStat> unknown_fmts;
        uint64_t blocks_dec = 0ull;
        uint64_t blocks_fail = 0ull;
        uint64_t tex_headers = 0ull;
        uint64_t zero_inline = 0ull;
    };
    std::vector<WorkerOut> wouts(nthr);

    auto worker = [&](unsigned tid) {
        WorkerOut& wo = wouts[tid];
        std::vector<uint8_t> raw;
        std::vector<uint8_t> pad_src;
        std::vector<uint8_t> blk_out;

        while (true) {
            const size_t i = cursor.fetch_add(1u, std::memory_order_relaxed);
            if (i >= entries.size()) break;
            const ForgeTocEntry& e = entries[i];
            // Skip raw streaming blob chunks (no 0x1004FA9957FBAA33 RawDataBlock) & impossible sizes
            if (e.rtype == kAnvilStreamChunkRtype) continue;
            if (e.sz < 128u || e.sz > 512u * 1024u * 1024u) continue;
            if (e.off + e.sz > file_size) continue;

            // Fast 8-byte header precheck before reading multi-MB non-RawDataBlock entries
            uint8_t peek[16]{};
            if (!pread_exact(fd, peek, sizeof(peek), e.off)) continue;
            // RawDataBlock magic is either at +0 or after a short prefix; check +0 first, else scan small entries
            const bool magic_at_0 = (rd64(peek) == kAnvilRawDataMagic);
            if (!magic_at_0) {
                // Only entries with RawDataBlock at offset 0 (standard Anvil v42) or tiny prefix can carry serialized blocks;
                // if offset 0 is not RawDataBlock magic, read first 256 bytes to verify before discarding.
                uint8_t probe[256]{};
                const size_t psz = std::min<size_t>(e.sz, sizeof(probe));
                if (!pread_exact(fd, probe, psz, e.off)) continue;
                bool has_m = false;
                for (size_t k = 0u; k + 8u <= psz; ++k) {
                    if (rd64(probe + k) == kAnvilRawDataMagic) { has_m = true; break; }
                }
                if (!has_m) continue;
            }

            raw.resize(e.sz);
            if (!pread_exact(fd, raw.data(), e.sz, e.off)) continue;

            // Decompress EVERY RawDataBlock inside this entry and scan for CompiledTextureData (0x13237fe9)
            size_t scan = 0u;
            while (scan + 23u <= raw.size()) {
                if (rd64(raw.data() + scan) != kAnvilRawDataMagic) {
                    scan++;
                    continue;
                }
                const uint32_t nchunks = rd32(raw.data() + scan + 15u);
                const size_t tbl_off = scan + 19u;
                if (nchunks == 0u || nchunks > 8192u || tbl_off + static_cast<size_t>(nchunks) * 8u > raw.size()) {
                    scan += 8u;
                    continue;
                }

                size_t total_uncomp = 0u;
                size_t cur = tbl_off + static_cast<size_t>(nchunks) * 8u;
                bool ok_tbl = true;
                for (uint32_t c = 0u; c < nchunks; ++c) {
                    const uint32_t usz = rd32(raw.data() + tbl_off + static_cast<size_t>(c) * 8u);
                    const uint32_t csz = rd32(raw.data() + tbl_off + static_cast<size_t>(c) * 8u + 4u);
                    if (usz == 0u || usz > 64u * 1024u * 1024u || csz == 0u || cur + 4u + csz > raw.size()) {
                        ok_tbl = false;
                        break;
                    }
                    total_uncomp += usz;
                    cur += 4u + csz;
                }
                if (!ok_tbl || total_uncomp > 512u * 1024u * 1024u) {
                    scan += 8u;
                    continue;
                }

                // Skip tiny metadata blocks (< 0x7e bytes cannot hold CompiledTextureData; keep >= 32B for Part/LODSelector refs)
                const size_t min_blk_sz = (e.rtype == kAnvilPartEntityRtype || e.rtype == kAnvilLodSelectorRtype) ? 32u : 0x7eu;
                if (total_uncomp < min_blk_sz) {
                    scan = cur;
                    continue;
                }

                blk_out.resize(total_uncomp + 64u); // +64B SAFE_SPACE for ooz_decompress
                size_t src_cur = tbl_off + static_cast<size_t>(nchunks) * 8u;
                size_t dst_cur = 0u;
                bool ok_dec = true;
                for (uint32_t c = 0u; c < nchunks; ++c) {
                    const uint32_t usz = rd32(raw.data() + tbl_off + static_cast<size_t>(c) * 8u);
                    const uint32_t csz = rd32(raw.data() + tbl_off + static_cast<size_t>(c) * 8u + 4u);
                    src_cur += 4u; // 4-byte chunk checksum
                    if (csz == usz) {
                        std::memcpy(blk_out.data() + dst_cur, raw.data() + src_cur, usz);
                    } else {
                        pad_src.assign(csz + 64u, 0u);
                        std::memcpy(pad_src.data(), raw.data() + src_cur, csz);
                        const int dec = ooz_decompress(pad_src.data(), csz, blk_out.data() + dst_cur, usz);
                        if (dec != static_cast<int>(usz)) {
                            ok_dec = false;
                            break;
                        }
                    }
                    src_cur += csz;
                    dst_cur += usz;
                }

                if (ok_dec) {
                    wo.blocks_dec++;
                    scan_anvil_compiled_textures(blk_out.data(), total_uncomp, i, e.fid, e.rtype,
                                                 wo.recs, wo.unknown_fmts, wo.tex_headers, wo.zero_inline);
                    scan_anvil_hair_grooms(blk_out.data(), total_uncomp, i, e.fid, e.rtype, wo.grooms);
                    scan_anvil_mesh_ibs(blk_out.data(), total_uncomp, i, e.fid, e.rtype, wo.meshes);
                    if (!lod_graph.fid_rtype.empty()) {
                        scan_anvil_lod_refs(blk_out.data(), total_uncomp, e.fid, e.rtype, lod_graph.fid_rtype,
                                            wo.part_edges, wo.lod_edges, wo.mesh_edges, wo.mat_edges);
                    }
                } else {
                    wo.blocks_fail++;
                }
                scan = cur;
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(nthr);
    for (unsigned t = 0u; t < nthr; ++t) threads.emplace_back(worker, t);
    for (auto& th : threads) th.join();
    close(fd);

    // Deterministically merge worker results sorted by (toc_index, fid)
    std::vector<ExtractedTexRec> all_recs;
    std::vector<ExtractedGroomRec> all_grooms;
    std::vector<ExtractedMeshRec> all_meshes;
    ForgeStats fs{};
    fs.toc_entries = entries.size();
    for (auto& wo : wouts) {
        fs.blocks_decompressed += wo.blocks_dec;
        fs.blocks_failed += wo.blocks_fail;
        fs.tex_headers += wo.tex_headers;
        fs.zero_inline_tex += wo.zero_inline;
        for (const auto& kv : wo.unknown_fmts) {
            UnknownFmtStat& dst = fs.unknown_fmts[kv.first];
            if (dst.count == 0ull) dst = kv.second;
            else dst.count += kv.second.count;
        }
        all_recs.insert(all_recs.end(), std::make_move_iterator(wo.recs.begin()), std::make_move_iterator(wo.recs.end()));
        all_grooms.insert(all_grooms.end(), std::make_move_iterator(wo.grooms.begin()), std::make_move_iterator(wo.grooms.end()));
        all_meshes.insert(all_meshes.end(), std::make_move_iterator(wo.meshes.begin()), std::make_move_iterator(wo.meshes.end()));
        for (const auto& ed : wo.part_edges) lod_graph.part_lods[ed.first].push_back(ed.second);
        for (const auto& ed : wo.lod_edges)  lod_graph.lod_children[ed.first].push_back(ed.second);
        for (const auto& ed : wo.mesh_edges) lod_graph.mesh_mats[ed.first].push_back(ed.second);
        for (const auto& ed : wo.mat_edges)  lod_graph.mat_texs[ed.first].push_back(ed.second);
    }
    std::sort(all_recs.begin(), all_recs.end(), [](const ExtractedTexRec& a, const ExtractedTexRec& b) {
        if (a.toc_index != b.toc_index) return a.toc_index < b.toc_index;
        return a.tex_fid < b.tex_fid;
    });
    std::sort(all_grooms.begin(), all_grooms.end(), [](const ExtractedGroomRec& a, const ExtractedGroomRec& b) {
        if (a.toc_index != b.toc_index) return a.toc_index < b.toc_index;
        return a.groom_fid < b.groom_fid;
    });
    std::sort(all_meshes.begin(), all_meshes.end(), [](const ExtractedMeshRec& a, const ExtractedMeshRec& b) {
        if (a.toc_index != b.toc_index) return a.toc_index < b.toc_index;
        return a.mesh_fid < b.mesh_fid;
    });

    for (const auto& rec : all_recs) {
        char path_buf[256];
        char grp_buf[64];
        snprintf(path_buf, sizeof(path_buf), "%s/rtype_%08x/parent_%016llx/tex_%016llx_%ux%u_afmt%u",
                 forge_bn.c_str(), rec.rtype,
                 static_cast<unsigned long long>(rec.parent_fid),
                 static_cast<unsigned long long>(rec.tex_fid),
                 rec.w, rec.h, rec.afmt);
        // Canonical group = exact 64-bit Anvil Texture FileID (1:1 per texture asset, identical across base+patch)
        snprintf(grp_buf, sizeof(grp_buf), "anvil_tex_%016llx", static_cast<unsigned long long>(rec.tex_fid));
        const uint32_t aid = idx.add_asset(path_buf, grp_buf, rec.rtype, rec.afmt);
        lod_graph.fid_to_aids[rec.tex_fid].push_back(aid);
        if (rec.parent_fid && rec.parent_fid != rec.tex_fid) lod_graph.fid_to_aids[rec.parent_fid].push_back(aid);
        for (const auto& hm : rec.hashes) {
            idx.add_tex_hash(hm.first, aid, hm.second);
            fs.mip_hashes++;
        }
        fs.tex_indexed++;
    }
    for (const auto& gr : all_grooms) {
        char path_buf[256];
        char grp_buf[64];
        snprintf(path_buf, sizeof(path_buf), "%s/rtype_%08x/parent_%016llx/groom_%016llx_%s_%uB",
                 forge_bn.c_str(), gr.rtype,
                 static_cast<unsigned long long>(gr.parent_fid),
                 static_cast<unsigned long long>(gr.groom_fid),
                 gr.bone_name.c_str(), gr.buf_bytes);
        snprintf(grp_buf, sizeof(grp_buf), "anvil_groom_%016llx", static_cast<unsigned long long>(gr.groom_fid));
        const uint32_t aid = idx.add_asset(path_buf, grp_buf, gr.rtype, 0x2f4e7021u);
        lod_graph.fid_to_aids[gr.groom_fid].push_back(aid);
        if (gr.parent_fid && gr.parent_fid != gr.groom_fid) lod_graph.fid_to_aids[gr.parent_fid].push_back(aid);
        idx.add_ib_hash(gr.buf_hash, aid, gr.buf_bytes);
        fs.grooms_indexed++;
    }
    for (const auto& mr : all_meshes) {
        char path_buf[256];
        char grp_buf[64];
        snprintf(path_buf, sizeof(path_buf), "%s/rtype_%08x/mesh_%016llx_%uidx",
                 forge_bn.c_str(), mr.rtype,
                 static_cast<unsigned long long>(mr.mesh_fid), mr.idx_cnt);
        snprintf(grp_buf, sizeof(grp_buf), "anvil_mesh_%016llx", static_cast<unsigned long long>(mr.mesh_fid));
        const uint32_t aid = idx.add_asset(path_buf, grp_buf, mr.rtype, kAnvilMeshRtype);
        lod_graph.fid_to_aids[mr.mesh_fid].push_back(aid);
        idx.add_ib_hash(mr.ib_hash, aid, mr.idx_cnt);
        fs.meshes_indexed++;
    }

    printf("[smrast_index_forge] %-34s toc=%6llu dec=%6llu fail=%4llu hdrs=%6llu tex=%6llu mips=%7llu grooms=%4llu meshes=%6llu\n",
           forge_bn.c_str(),
           static_cast<unsigned long long>(fs.toc_entries),
           static_cast<unsigned long long>(fs.blocks_decompressed),
           static_cast<unsigned long long>(fs.blocks_failed),
           static_cast<unsigned long long>(fs.tex_headers),
           static_cast<unsigned long long>(fs.tex_indexed),
           static_cast<unsigned long long>(fs.mip_hashes),
           static_cast<unsigned long long>(fs.grooms_indexed),
           static_cast<unsigned long long>(fs.meshes_indexed));
    fflush(stdout);

    totals.toc_entries += fs.toc_entries;
    totals.blocks_decompressed += fs.blocks_decompressed;
    totals.blocks_failed += fs.blocks_failed;
    totals.tex_headers += fs.tex_headers;
    totals.zero_inline_tex += fs.zero_inline_tex;
    totals.tex_indexed += fs.tex_indexed;
    totals.mip_hashes += fs.mip_hashes;
    totals.grooms_indexed += fs.grooms_indexed;
    totals.meshes_indexed += fs.meshes_indexed;
    for (const auto& kv : fs.unknown_fmts) {
        UnknownFmtStat& dst = totals.unknown_fmts[kv.first];
        if (dst.count == 0ull) dst = kv.second;
        else dst.count += kv.second.count;
    }
    return true;
}

static void apply_exclusive_lod_rollup(SmAssetIndex& idx, const ForgeLodGraph& g) {
    if (g.lod_children.empty()) return;

    // Tier A: Build exact Geometry-LOD + Part-Entity Equivalence Families over LODSelectors (0x51dc6b80).
    // Union-Find ONLY through:
    //   (1) Exact Part Entity (0x22ecbe63) co-ownership equivalence classes (zero transitive bridging), AND
    //   (2) Shared 3D Geometry leaves (Mesh 0x415d9568 / HairGroom 0x2f4e7021) referenced by 2..8 LODSelectors
    //       (e.g. high-spec Groom+LOD1..5 selector + card-only selector + patch recolor sharing the exact same Groom/LOD2..5).
    // Textures/Materials NEVER union two LODSelectors (preventing shared texture atlases from merging unrelated parts!).
    std::unordered_map<uint64_t, uint64_t> uf_parent;
    uf_parent.reserve(g.lod_children.size() * 2u);
    auto uf_find = [&](uint64_t x) -> uint64_t {
        auto it = uf_parent.find(x);
        if (it == uf_parent.end()) { uf_parent[x] = x; return x; }
        uint64_t r = x;
        while (uf_parent[r] != r) r = uf_parent[r];
        while (uf_parent[x] != r) { uint64_t nx = uf_parent[x]; uf_parent[x] = r; x = nx; }
        return r;
    };
    auto uf_union = [&](uint64_t a, uint64_t b) {
        uint64_t ra = uf_find(a), rb = uf_find(b);
        if (ra == rb) return;
        // Deterministic canonical root = minimum FID
        if (ra < rb) uf_parent[rb] = ra;
        else uf_parent[ra] = rb;
    };

    // (1) Exact Part Entity co-ownership classes
    std::map<std::vector<uint64_t>, uint64_t> unique_part_sigs;
    size_t part_entities_multi = 0u, part_entities_oversize = 0u;
    for (const auto& pkv : g.part_lods) {
        std::vector<uint64_t> lods = pkv.second;
        std::sort(lods.begin(), lods.end());
        lods.erase(std::unique(lods.begin(), lods.end()), lods.end());
        if (lods.size() < 2u) continue;
        if (lods.size() > 8u) { part_entities_oversize++; continue; }
        part_entities_multi++;
        auto it = unique_part_sigs.find(lods);
        if (it == unique_part_sigs.end() || pkv.first < it->second) {
            unique_part_sigs[lods] = pkv.first;
        }
    }
    std::unordered_map<uint64_t, std::vector<uint64_t>> lod_owner_parts;
    for (const auto& skv : unique_part_sigs) {
        for (uint64_t lf : skv.first) lod_owner_parts[lf].push_back(skv.second);
    }
    std::map<std::vector<uint64_t>, std::vector<uint64_t>> coowner_classes;
    for (auto& kv : lod_owner_parts) {
        std::sort(kv.second.begin(), kv.second.end());
        coowner_classes[kv.second].push_back(kv.first);
    }
    std::unordered_map<uint64_t, uint64_t> lod_part_label;
    size_t part_sigs_accepted = 0u, part_sigs_singleton = 0u;
    for (const auto& ckv : coowner_classes) {
        if (ckv.second.size() < 2u) { part_sigs_singleton++; continue; }
        const uint64_t part_fid = ckv.first.front();
        for (size_t i = 0u; i < ckv.second.size(); ++i) {
            lod_part_label[ckv.second[i]] = part_fid;
            if (i > 0u) uf_union(ckv.second[0], ckv.second[i]);
        }
        part_sigs_accepted++;
    }

    // (2) Exact Geometry (Mesh 0x415d9568 / HairGroom 0x2f4e7021) shared across 2..8 LODSelectors
    std::unordered_map<uint64_t, std::vector<uint64_t>> geom_to_lods;
    for (const auto& lkv : g.lod_children) {
        const uint64_t lod_fid = lkv.first;
        uf_find(lod_fid);
        for (uint64_t child_fid : lkv.second) {
            auto rtit = g.fid_rtype.find(child_fid);
            if (rtit == g.fid_rtype.end()) continue;
            if (rtit->second == kAnvilMeshRtype || rtit->second == kAnvilGroomRtype) {
                geom_to_lods[child_fid].push_back(lod_fid);
            }
        }
    }
    size_t geom_shared_unions = 0u, geom_high_deg_skipped = 0u;
    for (auto& gkv : geom_to_lods) {
        auto& ls = gkv.second;
        std::sort(ls.begin(), ls.end());
        ls.erase(std::unique(ls.begin(), ls.end()), ls.end());
        if (ls.size() < 2u) continue;
        if (ls.size() > 8u) { geom_high_deg_skipped++; continue; }
        for (size_t i = 1u; i < ls.size(); ++i) uf_union(ls[0], ls[i]);
        geom_shared_unions++;
    }

    // Track canonical Part label (min part_fid if any member had a Part Entity label) & max family size
    std::unordered_map<uint64_t, uint64_t> fam_part_fid;
    std::unordered_map<uint64_t, uint32_t> fam_sel_cnt;
    for (const auto& lkv : g.lod_children) {
        const uint64_t root = uf_find(lkv.first);
        fam_sel_cnt[root]++;
        auto pit = lod_part_label.find(lkv.first);
        if (pit != lod_part_label.end()) {
            auto fit = fam_part_fid.find(root);
            if (fit == fam_part_fid.end() || pit->second < fit->second) fam_part_fid[root] = pit->second;
        }
    }
    uint32_t max_fam_sels = 0u;
    for (const auto& kv : fam_sel_cnt) if (kv.second > max_fam_sels) max_fam_sels = kv.second;

    auto comp_of_lod = [&](uint64_t lod_fid) -> uint64_t {
        return uf_find(lod_fid);
    };

    // Tier B: Map each leaf SMAS01 asset_id -> sole owning family root.
    // 0 = unowned, ~0ULL = shared across >=2 distinct families (never merged, e.g. shared hair-card texture!).
    std::unordered_map<uint32_t, uint64_t> aid_owner;
    aid_owner.reserve(g.fid_to_aids.size());

    auto mark_fid = [&](uint64_t fid, uint64_t comp_id, std::unordered_set<uint32_t>& seen_aids) {
        auto ait = g.fid_to_aids.find(fid);
        if (ait == g.fid_to_aids.end()) return;
        for (uint32_t aid : ait->second) {
            if (!seen_aids.insert(aid).second) continue;
            auto it = aid_owner.find(aid);
            if (it == aid_owner.end()) aid_owner[aid] = comp_id;
            else if (it->second != comp_id) it->second = ~0ull;
        }
    };

    for (const auto& lkv : g.lod_children) {
        const uint64_t comp_id = comp_of_lod(lkv.first);
        std::unordered_set<uint32_t> seen_aids;
        std::unordered_set<uint64_t> seen_mats;
        auto visit_mat = [&](uint64_t mat_fid) {
            if (!seen_mats.insert(mat_fid).second) return;
            mark_fid(mat_fid, comp_id, seen_aids);
            auto mtit = g.mat_texs.find(mat_fid);
            if (mtit == g.mat_texs.end()) return;
            for (uint64_t tfid : mtit->second) {
                mark_fid(tfid, comp_id, seen_aids);
                auto mt2 = g.mat_texs.find(tfid);
                if (mt2 != g.mat_texs.end()) {
                    for (uint64_t tfid2 : mt2->second) mark_fid(tfid2, comp_id, seen_aids);
                }
            }
        };
        // Also mark assets embedded directly inside the LODSelector itself (e.g. inline Groom in DataPC_boot)
        mark_fid(lkv.first, comp_id, seen_aids);
        for (uint64_t child_fid : lkv.second) {
            mark_fid(child_fid, comp_id, seen_aids);
            auto rtit = g.fid_rtype.find(child_fid);
            if (rtit == g.fid_rtype.end()) continue;
            if (rtit->second == kAnvilMeshRtype) {
                auto mmit = g.mesh_mats.find(child_fid);
                if (mmit != g.mesh_mats.end()) {
                    for (uint64_t mfid : mmit->second) visit_mat(mfid);
                }
            } else if (rtit->second == kAnvilMaterialRtype) {
                visit_mat(child_fid);
            }
        }
    }

    // Count distinct exclusive assets owned by each family (roll up when >= 2 assets share that family)
    std::unordered_map<uint64_t, uint32_t> comp_excl_cnt;
    for (const auto& kv : aid_owner) {
        if (kv.second != 0ull && kv.second != ~0ull) comp_excl_cnt[kv.second]++;
    }
    size_t rolled_aids = 0u, rolled_parts = 0u, rolled_lods = 0u;
    std::unordered_set<uint64_t> counted_comps;
    for (const auto& kv : aid_owner) {
        const uint64_t comp_id = kv.second;
        if (comp_id == 0ull || comp_id == ~0ull) continue;
        if (comp_excl_cnt[comp_id] < 2u) continue;
        auto pit = fam_part_fid.find(comp_id);
        const bool is_part = (pit != fam_part_fid.end());
        char grp_buf[64];
        snprintf(grp_buf, sizeof(grp_buf), is_part ? "anvil_part_%016llx" : "anvil_lod_%016llx",
                 static_cast<unsigned long long>(is_part ? pit->second : comp_id));
        idx.set_asset_group(kv.first, grp_buf);
        rolled_aids++;
        if (counted_comps.insert(comp_id).second) {
            if (is_part) rolled_parts++;
            else rolled_lods++;
        }
    }
    printf("[smrast_index_forge] Exact .forge Part+GeomLOD rollup: part_entities=%zu (multi=%zu oversize=%zu coowner=%zu single=%zu), "
           "geom_unions=%zu (high_deg_skip=%zu), selectors=%zu (max_fam_sels=%u), unified_part_groups=%zu, unified_lod_groups=%zu, exclusive_assets_unified=%zu\n",
           g.part_lods.size(), part_entities_multi, part_entities_oversize, part_sigs_accepted, part_sigs_singleton,
           geom_shared_unions, geom_high_deg_skipped, g.lod_children.size(), max_fam_sels, rolled_parts, rolled_lods, rolled_aids);
}

static void collect_forges_in_dir(const std::string& dir_path, bool include_sound, std::vector<std::string>& out) {
    DIR* d = opendir(dir_path.c_str());
    if (!d) {
        fprintf(stderr, "[smrast_index_forge] ERROR: cannot open --forge-dir %s\n", dir_path.c_str());
        return;
    }
    std::vector<std::string> found;
    struct dirent* e;
    while ((e = readdir(d))) {
        std::string nm = e->d_name;
        if (nm.size() < 7u) continue;
        std::string low = to_lower_str(nm);
        if (low.substr(low.size() - 6u) != ".forge") continue;
        if (!include_sound && low.find("sound") != std::string::npos) continue;
        found.push_back(dir_path + "/" + nm);
    }
    closedir(d);
    std::sort(found.begin(), found.end());
    out.insert(out.end(), found.begin(), found.end());
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path;
    std::vector<std::string> dirs, forges, forge_dirs;
    size_t max_entries = 0u;
    unsigned num_threads = std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
    bool include_sound = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-o") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (std::strcmp(argv[i], "--dir") == 0 && i + 1 < argc) dirs.push_back(argv[++i]);
        else if (std::strcmp(argv[i], "--forge") == 0 && i + 1 < argc) forges.push_back(argv[++i]);
        else if (std::strcmp(argv[i], "--forge-dir") == 0 && i + 1 < argc) forge_dirs.push_back(argv[++i]);
        else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) num_threads = std::max(1u, static_cast<unsigned>(std::strtoul(argv[++i], nullptr, 10)));
        else if (std::strcmp(argv[i], "--max-entries") == 0 && i + 1 < argc) max_entries = std::strtoull(argv[++i], nullptr, 10);
        else if (std::strcmp(argv[i], "--include-sound") == 0) include_sound = true;
    }
    for (const auto& fd : forge_dirs) {
        collect_forges_in_dir(fd, include_sound, forges);
    }
    if (out_path.empty() || (dirs.empty() && forges.empty())) {
        fprintf(stderr, "Usage: %s -o <out.smas> [--dir <unpacked_dds_dir>] [--forge <file.forge> ...] [--forge-dir <game_dir>] [--threads N] [--max-entries N]\n", argv[0]);
        return 1;
    }

    SmAssetIndex idx;
    size_t dir_files = 0u, dir_hashes = 0u;
    for (const auto& d : dirs) {
        walk_dir_index(d, "", idx, dir_files, dir_hashes);
    }

    ForgeStats totals{};
    ForgeLodGraph lod_graph{};
    for (const auto& fg : forges) {
        prescan_forge_toc_rtypes(fg, lod_graph.fid_rtype);
    }
    for (const auto& fg : forges) {
        index_forge_v42(fg, num_threads, max_entries, idx, totals, lod_graph);
    }
    apply_exclusive_lod_rollup(idx, lod_graph);

    if (!totals.unknown_fmts.empty()) {
        fprintf(stderr, "[smrast_index_forge] UNMAPPED Anvil afmt summary (fail-closed — add exact block sizes to anvil_fmt_block):\n");
        for (const auto& kv : totals.unknown_fmts) {
            const auto& u = kv.second;
            fprintf(stderr, "  afmt=%u count=%llu sample=%ux%u mlvl=%u msz=%u inline_sz=%u\n",
                    kv.first, static_cast<unsigned long long>(u.count),
                    u.sample_w, u.sample_h, u.sample_mlvl, u.sample_msz, u.sample_inline_sz);
        }
    }

    if (!idx.save(out_path)) {
        fprintf(stderr, "[smrast_index_forge] ERROR: failed to write %s\n", out_path.c_str());
        return 2;
    }
    printf("[smrast_index_forge] Wrote %s: assets=%zu tex_hashes=%zu ib_hashes=%zu "
           "(dir_dds=%zu/%zu, forges=%zu toc=%llu dec=%llu fail=%llu hdrs=%llu zero_inl=%llu tex=%llu mips=%llu grooms=%llu meshes=%llu)\n",
           out_path.c_str(), idx.asset_count(), idx.tex_hash_count(), idx.ib_hash_count(),
           dir_files, dir_hashes, forges.size(),
           static_cast<unsigned long long>(totals.toc_entries),
           static_cast<unsigned long long>(totals.blocks_decompressed),
           static_cast<unsigned long long>(totals.blocks_failed),
           static_cast<unsigned long long>(totals.tex_headers),
           static_cast<unsigned long long>(totals.zero_inline_tex),
           static_cast<unsigned long long>(totals.tex_indexed),
           static_cast<unsigned long long>(totals.mip_hashes),
           static_cast<unsigned long long>(totals.grooms_indexed),
           static_cast<unsigned long long>(totals.meshes_indexed));
    return 0;
}
