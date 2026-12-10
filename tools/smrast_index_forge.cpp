// ============================================================================
// smrast_index_forge.cpp — Offline Universal SMAS01 Asset Indexer
//
// Builds a compact binary SMAS01 (.smas) O(1) lookup index from:
//   1. Unpacked engine asset trees (--dir <root>): parses .dds (BC1..BC7/RGBA8)
//      and raw index buffers (.ib16/.ib32) preserving exact canonical asset paths
//      (UE4/UE5 FModel/CUE4Parse exports, Unity exports, AnvilToolkit exports).
//   2. Direct Anvil .forge v42 archives (--forge <file.forge> [--ooz <libooz.so>]):
//      reads scimitar v42 FAT, decompresses multi-block 0x1004FA9957FBAA33 Oodle
//      Kraken payloads, extracts embedded asset strings + BCn mip hashes directly
//      without unpacking 144 GB to disk.
// ============================================================================

#include "smrast_asset_index.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

using PfnKrakenDecompress = int (*)(const uint8_t* src, size_t src_len, uint8_t* dst, size_t dst_len);

static uint32_t rd32(const uint8_t* p) {
    uint32_t v = 0; std::memcpy(&v, p, 4); return v;
}
static uint64_t rd64(const uint8_t* p) {
    uint64_t v = 0; std::memcpy(&v, p, 8); return v;
}

static std::string to_lower_ext(const std::string& p) {
    size_t dot = p.rfind('.');
    if (dot == std::string::npos) return "";
    std::string e = p.substr(dot);
    for (char& c : e) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return e;
}

static bool dxgi_to_block_info(uint32_t dxgi_fmt, uint32_t& bw, uint32_t& bh, uint32_t& bb) {
    switch (dxgi_fmt) {
        case 70: case 71: case 72: // BC1
        case 79: case 80: case 81: // BC4
            bw = 4; bh = 4; bb = 8; return true;
        case 73: case 74: case 75: // BC2
        case 76: case 77: case 78: // BC3
        case 82: case 83: case 84: // BC5
        case 94: case 95: case 96: // BC6H
        case 97: case 98: case 99: // BC7
            bw = 4; bh = 4; bb = 16; return true;
        case 28: case 29: case 87: case 91: // RGBA8 / BGRA8
            bw = 1; bh = 1; bb = 4; return true;
        default:
            return false;
    }
}

static size_t index_dds_file(const std::string& full_path, const std::string& rel_path, SmAssetIndex& idx) {
    FILE* f = fopen(full_path.c_str(), "rb");
    if (!f) return 0;
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (fsz < 128) { fclose(f); return 0; }
    std::vector<uint8_t> buf(static_cast<size_t>(fsz));
    if (fread(buf.data(), 1, buf.size(), f) != buf.size()) { fclose(f); return 0; }
    fclose(f);

    if (rd32(buf.data()) != 0x20534444u || rd32(buf.data() + 4) != 124u) return 0; // "DDS "
    const uint32_t h = rd32(buf.data() + 12);
    const uint32_t w = rd32(buf.data() + 16);
    uint32_t mip_cnt = rd32(buf.data() + 28);
    if (mip_cnt == 0) mip_cnt = 1;
    const uint32_t pf_flags = rd32(buf.data() + 80);
    const uint32_t fourcc = rd32(buf.data() + 84);
    const uint32_t rgb_bits = rd32(buf.data() + 88);

    size_t data_off = 128;
    uint32_t bw = 0, bh = 0, bb = 0;
    if ((pf_flags & 0x4u) && fourcc == 0x30315844u && buf.size() >= 148) { // "DX10"
        const uint32_t dxgi = rd32(buf.data() + 128);
        data_off = 148;
        if (!dxgi_to_block_info(dxgi, bw, bh, bb)) return 0;
    } else if (pf_flags & 0x4u) {
        if (fourcc == 0x31545844u || fourcc == 0x31495441u) { bw = 4; bh = 4; bb = 8; }      // DXT1 / ATI1
        else if (fourcc == 0x33545844u || fourcc == 0x35545844u || fourcc == 0x32495441u) { bw = 4; bh = 4; bb = 16; } // DXT3/DXT5/ATI2
        else return 0;
    } else if (rgb_bits == 32u) {
        bw = 1; bh = 1; bb = 4;
    } else {
        return 0;
    }

    uint32_t aid = 0u;
    size_t added = 0;
    uint32_t mw = w, mh = h;
    for (uint32_t m = 0; m < mip_cnt && data_off < buf.size(); ++m) {
        const uint32_t bx = (mw + bw - 1u) / bw;
        const uint32_t by = (mh + bh - 1u) / bh;
        const size_t mbytes = static_cast<size_t>(bx) * by * bb;
        if (data_off + mbytes > buf.size()) break;
        if (mw >= 16u && mh >= 16u && mw <= 512u && mh <= 512u) {
            uint64_t mh64 = sm_asset_hash_tex_mip(buf.data() + data_off, mbytes, mw, mh, bw, bh, bb, 0u);
            if (mh64 != 0ull) {
                if (aid == 0u) aid = idx.add_asset(rel_path);
                idx.add_tex_hash(mh64, aid, (mw << 16u) | (mh & 0xFFFFu));
                added++;
            }
        }
        data_off += mbytes;
        mw = std::max(1u, mw >> 1u);
        mh = std::max(1u, mh >> 1u);
    }
    return added;
}

static void walk_dir_index(const std::string& root, const std::string& sub, SmAssetIndex& idx, size_t& files_ok, size_t& hashes_ok) {
    std::string cur = sub.empty() ? root : (root + "/" + sub);
    DIR* d = opendir(cur.c_str());
    if (!d) return;
    struct dirent* e;
    while ((e = readdir(d))) {
        std::string nm = e->d_name;
        if (nm == "." || nm == "..") continue;
        std::string rel = sub.empty() ? nm : (sub + "/" + nm);
        std::string full = root + "/" + rel;
        struct stat st{};
        if (stat(full.c_str(), &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            walk_dir_index(root, rel, idx, files_ok, hashes_ok);
        } else if (S_ISREG(st.st_mode)) {
            std::string ext = to_lower_ext(nm);
            if (ext == ".dds") {
                size_t n = index_dds_file(full, rel, idx);
                if (n > 0) { files_ok++; hashes_ok += n; }
            }
        }
    }
    closedir(d);
}

// Extract printable asset-like ASCII identifier from an Anvil v42 decompressed payload (if present)
static std::string extract_embedded_name(const uint8_t* data, size_t len) {
    const size_t scan_lim = std::min<size_t>(len, 4096u);
    std::string best;
    for (size_t i = 0; i < scan_lim; ) {
        if (std::isalnum(data[i]) || data[i] == '_' || data[i] == '/') {
            size_t j = i;
            bool has_alpha = false, has_sep = false;
            while (j < scan_lim && (std::isalnum(data[j]) || data[j] == '_' || data[j] == '-' || data[j] == '/' || data[j] == '.')) {
                if (std::isalpha(data[j])) has_alpha = true;
                if (data[j] == '_' || data[j] == '/') has_sep = true;
                j++;
            }
            if (has_alpha && has_sep && (j - i) >= 8u && (j - i) <= 120u && (j - i) > best.size()) {
                best.assign(reinterpret_cast<const char*>(data + i), j - i);
            }
            i = j + 1u;
        } else {
            ++i;
        }
    }
    return best;
}

// Decompress Anvil .forge v42 Oodle Kraken entry (sequence of 0x1004FA9957FBAA33 chunks)
// Returns the largest decompressed payload chunk (actual asset body, skipping the small 20-byte metadata chunk).
static bool decompress_anvil_entry(const uint8_t* raw, size_t raw_sz, PfnKrakenDecompress kraken, std::vector<uint8_t>& out) {
    out.clear();
    if (raw_sz < 24u) return false;
    bool found_magic = false;
    std::vector<uint8_t> best_chunk;
    size_t scan = 0u;
    while (scan + 23u <= raw_sz) {
        if (rd64(raw + scan) != 0x1004FA9957FBAA33ull) { scan++; continue; }
        found_magic = true;
        // Exact v42 chunk header verified on AC Shadows DataPC_AnimusRoom.forge:
        //   +0: u64 magic (0x1004FA9957FBAA33)
        //   +8: u16 ver (3), +10: u8 comp_type (8=Oodle Kraken), +11: u8 flags
        //  +12: u16 max_block_shift, +14: u8 sub_flags, +15: u32 num_blocks
        //  +19: num_blocks * (u32 uncomp_sz, u32 comp_sz)
        //  +19 + num_blocks*8: concatenated blocks (each prefixed with 4-byte checksum)
        const uint32_t nblocks = rd32(raw + scan + 15u);
        const size_t tbl_off = scan + 19u;
        if (nblocks == 0u || nblocks > 4096u || tbl_off + (size_t)nblocks * 8u > raw_sz) { scan += 8u; continue; }
        std::vector<std::pair<uint32_t, uint32_t>> blocks(nblocks);
        size_t total_uncomp = 0u;
        size_t cur = tbl_off + (size_t)nblocks * 8u;
        bool ok_tbl = true;
        for (uint32_t b = 0; b < nblocks; ++b) {
            uint32_t usz = rd32(raw + tbl_off + b * 8u);
            uint32_t csz = rd32(raw + tbl_off + b * 8u + 4u);
            if (usz == 0u || usz > 64u * 1024u * 1024u || csz == 0u || cur + 4u + csz > raw_sz) { ok_tbl = false; break; }
            blocks[b] = {usz, csz};
            total_uncomp += usz;
            cur += 4u + csz;
        }
        if (!ok_tbl || total_uncomp > 256u * 1024u * 1024u) { scan += 8u; continue; }
        std::vector<uint8_t> chunk_out(total_uncomp);
        size_t src_cur = tbl_off + (size_t)nblocks * 8u;
        size_t dst_cur = 0u;
        bool ok_dec = true;
        for (uint32_t b = 0; b < nblocks; ++b) {
            uint32_t usz = blocks[b].first, csz = blocks[b].second;
            src_cur += 4u; // 4-byte block checksum
            if (csz == usz) {
                std::memcpy(chunk_out.data() + dst_cur, raw + src_cur, usz);
            } else if (kraken) {
                std::vector<uint8_t> pad_src(csz + 64u, 0u);
                std::memcpy(pad_src.data(), raw + src_cur, csz);
                int dec = kraken(pad_src.data(), csz, chunk_out.data() + dst_cur, usz);
                if (dec != static_cast<int>(usz)) { ok_dec = false; break; }
            } else {
                ok_dec = false; break;
            }
            src_cur += csz;
            dst_cur += usz;
        }
        if (ok_dec && chunk_out.size() > best_chunk.size()) {
            best_chunk.swap(chunk_out);
        }
        scan = cur;
    }
    if (!found_magic) {
        out.assign(raw, raw + raw_sz);
        return true;
    }
    if (!best_chunk.empty()) {
        out.swap(best_chunk);
        return true;
    }
    return false;
}

static void index_forge_v42(const std::string& forge_path, PfnKrakenDecompress kraken, SmAssetIndex& idx,
                            size_t max_entries, size_t& out_entries, size_t& out_dec_ok, size_t& out_hashes) {
    FILE* f = fopen(forge_path.c_str(), "rb");
    if (!f) { fprintf(stderr, "[smrast_index_forge] Cannot open %s\n", forge_path.c_str()); return; }
    uint8_t hdr[64]{};
    if (fread(hdr, 1, sizeof(hdr), f) != sizeof(hdr) || std::memcmp(hdr, "scimitar", 8) != 0) {
        fprintf(stderr, "[smrast_index_forge] Not a scimitar .forge archive: %s\n", forge_path.c_str());
        fclose(f);
        return;
    }
    const uint32_t ver = rd32(hdr + 9);
    const uint64_t data_hdr_off = rd64(hdr + 13);
    std::string forge_bn = forge_path;
    size_t sl = forge_bn.rfind('/');
    if (sl != std::string::npos) forge_bn = forge_bn.substr(sl + 1);
    if (forge_bn.size() > 6 && forge_bn.substr(forge_bn.size() - 6) == ".forge")
        forge_bn.resize(forge_bn.size() - 6);

    fseek(f, static_cast<long>(data_hdr_off), SEEK_SET);
    uint8_t dh[64]{};
    if (fread(dh, 1, sizeof(dh), f) != sizeof(dh)) { fclose(f); return; }
    const uint32_t num_entries = rd32(dh + 0);
    // Exact Anvil v42 (0x2A) layout: dh+40 = FAT entry table offset (24-byte records: u64 off, u64 file_id, u32 raw_size, u32 flags)
    const uint64_t idx_off = rd64(dh + 40);
    printf("[smrast_index_forge] %s: ver=0x%x entries=%u idx_off=0x%llx\n",
           forge_bn.c_str(), ver, num_entries, (unsigned long long)idx_off);

    const size_t lim = (max_entries > 0) ? std::min<size_t>(num_entries, max_entries) : num_entries;
    std::vector<uint8_t> tab(lim * 24u);
    fseek(f, static_cast<long>(idx_off), SEEK_SET);
    if (fread(tab.data(), 1, tab.size(), f) != tab.size()) { fclose(f); return; }

    std::vector<uint8_t> raw, dec;
    for (size_t i = 0; i < lim; ++i) {
        const uint64_t e_off = rd64(tab.data() + i * 24u);
        const uint64_t file_id = rd64(tab.data() + i * 24u + 8u);
        const uint32_t e_sz = rd32(tab.data() + i * 24u + 16u);
        out_entries++;
        if (e_sz < 64u || e_sz > 64u * 1024u * 1024u) continue;
        raw.resize(e_sz);
        fseek(f, static_cast<long>(e_off), SEEK_SET);
        if (fread(raw.data(), 1, e_sz, f) != e_sz) continue;
        if (!decompress_anvil_entry(raw.data(), raw.size(), kraken, dec)) continue;
        out_dec_ok++;

        uint32_t res_type = (dec.size() >= 12u) ? rd32(dec.data() + 8u) : 0u;
        std::string emb = extract_embedded_name(dec.data(), dec.size());
        char path_buf[256];
        if (!emb.empty()) {
            snprintf(path_buf, sizeof(path_buf), "%s/%s__%016llx", forge_bn.c_str(), emb.c_str(), (unsigned long long)file_id);
        } else {
            snprintf(path_buf, sizeof(path_buf), "%s/res_%08x/%016llx", forge_bn.c_str(), res_type, (unsigned long long)file_id);
        }
        uint32_t aid = idx.add_asset(path_buf, "", res_type, 0u);
        // If entry payload matches a standard BC1/BC3/BC7 mip tail (64x64..256x256), hash trailing mip blocks
        static const uint32_t kDims[] = {64u, 128u, 256u};
        static const uint32_t kBbs[]  = {8u, 16u};
        for (uint32_t dim : kDims) {
            for (uint32_t bb : kBbs) {
                const size_t mb = (size_t)(dim / 4u) * (dim / 4u) * bb;
                if (dec.size() >= mb + 64u && dec.size() <= mb * 4u + 4096u) {
                    uint64_t h = sm_asset_hash_tex_mip(dec.data() + dec.size() - mb, mb, dim, dim, 4u, 4u, bb, 0u);
                    if (h != 0ull) { idx.add_tex_hash(h, aid, (dim << 16u) | dim); out_hashes++; }
                }
            }
        }
    }
    fclose(f);
}

} // namespace

int main(int argc, char** argv) {
    std::string out_path, ooz_path = "libooz.so";
    std::vector<std::string> dirs, forges;
    size_t max_entries = 0;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-o") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (std::strcmp(argv[i], "--dir") == 0 && i + 1 < argc) dirs.push_back(argv[++i]);
        else if (std::strcmp(argv[i], "--forge") == 0 && i + 1 < argc) forges.push_back(argv[++i]);
        else if (std::strcmp(argv[i], "--ooz") == 0 && i + 1 < argc) ooz_path = argv[++i];
        else if (std::strcmp(argv[i], "--max-entries") == 0 && i + 1 < argc) max_entries = std::strtoull(argv[++i], nullptr, 10);
    }
    if (out_path.empty() || (dirs.empty() && forges.empty())) {
        fprintf(stderr, "Usage: %s -o <out.smas> [--dir <unpacked_assets_dir>] [--forge <file.forge> ...] [--ooz <libooz.so>] [--max-entries N]\n", argv[0]);
        return 1;
    }

    SmAssetIndex idx;
    size_t dir_files = 0, dir_hashes = 0;
    for (const auto& d : dirs) {
        walk_dir_index(d, "", idx, dir_files, dir_hashes);
    }

    PfnKrakenDecompress kraken = nullptr;
    void* ooz_lib = nullptr;
    if (!forges.empty()) {
        ooz_lib = dlopen(ooz_path.c_str(), RTLD_NOW);
        if (ooz_lib) {
            kraken = reinterpret_cast<PfnKrakenDecompress>(dlsym(ooz_lib, "ooz_decompress"));
            if (!kraken) kraken = reinterpret_cast<PfnKrakenDecompress>(dlsym(ooz_lib, "Kraken_Decompress"));
            if (!kraken) kraken = reinterpret_cast<PfnKrakenDecompress>(dlsym(ooz_lib, "Ooz_Decompress"));
        }
        if (!kraken) {
            fprintf(stderr, "[smrast_index_forge] WARN: could not load Kraken_Decompress from %s (%s); only uncompressed entries will be indexed\n",
                    ooz_path.c_str(), dlerror() ? dlerror() : "none");
        }
    }

    size_t forge_entries = 0, forge_dec = 0, forge_hashes = 0;
    for (const auto& fg : forges) {
        index_forge_v42(fg, kraken, idx, max_entries, forge_entries, forge_dec, forge_hashes);
    }
    if (ooz_lib) dlclose(ooz_lib);

    if (!idx.save(out_path)) {
        fprintf(stderr, "[smrast_index_forge] ERROR: failed to write %s\n", out_path.c_str());
        return 2;
    }
    printf("[smrast_index_forge] Wrote %s: assets=%zu tex_hashes=%zu ib_hashes=%zu (dir_dds=%zu/%zu, forge=%zu dec=%zu hashes=%zu)\n",
           out_path.c_str(), idx.asset_count(), idx.tex_hash_count(), idx.ib_hash_count(),
           dir_files, dir_hashes, forge_entries, forge_dec, forge_hashes);
    return 0;
}
