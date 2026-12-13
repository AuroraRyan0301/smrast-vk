#include "smrast_asset_index.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>

namespace {

inline uint64_t mix64_asset(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27u)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31u);
}

inline uint64_t load_le64_bytes(const uint8_t* p) {
    return static_cast<uint64_t>(p[0]) |
           (static_cast<uint64_t>(p[1]) << 8u) |
           (static_cast<uint64_t>(p[2]) << 16u) |
           (static_cast<uint64_t>(p[3]) << 24u) |
           (static_cast<uint64_t>(p[4]) << 32u) |
           (static_cast<uint64_t>(p[5]) << 40u) |
           (static_cast<uint64_t>(p[6]) << 48u) |
           (static_cast<uint64_t>(p[7]) << 56u);
}

// Streaming 8-byte little-endian word accumulator (TEX_MIP_V2, P1-04):
// Bit-identical to legacy SMAS01 for every 8B-aligned row (all BC1-BC7, RGBA16F/32F, even RGBA8)
// AND strictly padding-invariant for non-8B-aligned rows (e.g. R8 3x2, RGBA8 3x2).
struct HashStream {
    uint64_t h = 0ull;
    uint8_t  buf[8]{};
    uint8_t  fill = 0u;

    explicit HashStream(uint64_t seed) : h(seed) {}

    inline void mix_word(uint64_t w) {
        h ^= w;
        h *= 0x9E3779B97F4A7C15ull;
        h ^= (h >> 33u);
    }

    inline void update(const uint8_t* p, size_t n) {
        if (!p || n == 0u) return;
        size_t i = 0u;
        if (fill > 0u) {
            const size_t take = std::min<size_t>(static_cast<size_t>(8u - fill), n);
            std::memcpy(buf + fill, p, take);
            fill = static_cast<uint8_t>(fill + take);
            i += take;
            if (fill == 8u) {
                mix_word(load_le64_bytes(buf));
                fill = 0u;
            }
        }
        while (i + 8u <= n) {
            mix_word(load_le64_bytes(p + i));
            i += 8u;
        }
        if (i < n) {
            const size_t rem = n - i;
            std::memcpy(buf, p + i, rem);
            fill = static_cast<uint8_t>(rem);
        }
    }

    inline uint64_t finish() {
        if (fill > 0u) {
            uint8_t tail_bytes[8]{};
            std::memcpy(tail_bytes, buf, fill);
            const uint64_t tail = load_le64_bytes(tail_bytes);
            mix_word(tail ^ (static_cast<uint64_t>(fill) << 56u));
            fill = 0u;
        }
        return h;
    }
};

// Fast 64-bit word-at-a-time streaming hash (explicit LE, zero UB/endian assumptions)
inline uint64_t hash_bytes_step(uint64_t h, const uint8_t* p, size_t n) {
    HashStream st(h);
    st.update(p, n);
    return st.finish();
}

inline uint64_t hash_str64(const std::string& s) {
    uint64_t h = 0xCBF29CE484222325ull;
    h = hash_bytes_step(h, reinterpret_cast<const uint8_t*>(s.data()), s.size());
    return mix64_asset(h ^ s.size());
}

template <typename T>
uint64_t hash_ib_head_tail_impl(const T* head, uint32_t head_n,
                                const T* tail, uint32_t tail_n,
                                uint32_t total_index_count) {
    if (!head || head_n == 0u || total_index_count < 3u) return 0ull;
    if (head_n > 256u) head_n = 256u;
    if (tail_n > 64u) tail_n = 64u;
    if (!tail) tail_n = 0u;

    uint32_t min_idx = static_cast<uint32_t>(head[0]);
    for (uint32_t i = 1u; i < head_n; ++i) {
        uint32_t v = static_cast<uint32_t>(head[i]);
        if (v < min_idx) min_idx = v;
    }
    for (uint32_t i = 0u; i < tail_n; ++i) {
        uint32_t v = static_cast<uint32_t>(tail[i]);
        if (v < min_idx) min_idx = v;
    }

    uint8_t norm_bytes[320 * 4];
    uint32_t n_out = 0u;
    auto push_u32_le = [&](uint32_t v) {
        const size_t o = static_cast<size_t>(n_out++) * 4u;
        norm_bytes[o + 0u] = static_cast<uint8_t>(v & 0xFFu);
        norm_bytes[o + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        norm_bytes[o + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        norm_bytes[o + 3u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    };
    for (uint32_t i = 0u; i < head_n; ++i) push_u32_le(static_cast<uint32_t>(head[i]) - min_idx);
    for (uint32_t i = 0u; i < tail_n; ++i) push_u32_le(static_cast<uint32_t>(tail[i]) - min_idx);

    uint64_t h = mix64_asset(static_cast<uint64_t>(total_index_count) ^ 0x4942544F504F3031ull);
    h = hash_bytes_step(h, norm_bytes, static_cast<size_t>(n_out) * 4u);
    h = mix64_asset(h);
    return h ? h : 1ull;
}

template <typename T>
uint64_t hash_ib_slice_impl(const T* indices, uint32_t index_count) {
    if (!indices || index_count < 3u) return 0ull;
    const uint32_t head_n = std::min<uint32_t>(index_count, 256u);
    const uint32_t tail_start = (index_count > 256u) ? std::max<uint32_t>(256u, index_count - 64u) : index_count;
    const uint32_t tail_n = index_count - tail_start;
    return hash_ib_head_tail_impl<T>(indices, head_n, tail_n ? (indices + tail_start) : nullptr, tail_n, index_count);
}

std::string to_lower_ascii(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

} // namespace

bool sm_asset_vk_format_block_info(uint32_t vk_format, uint32_t& block_w, uint32_t& block_h, uint32_t& block_bytes) {
    // Standard Vulkan 1.3 VkFormat enum values (exhaustive coverage for compressed & uncompressed color textures)
    switch (vk_format) {
        // BC1 (RGB/RGBA) & BC4 (8 bytes per 4x4 block)
        case 131u: case 132u: case 133u: case 134u: // BC1
        case 139u: case 140u:                       // BC4
            block_w = 4u; block_h = 4u; block_bytes = 8u; return true;
        // BC2, BC3, BC5, BC6H, BC7 (16 bytes per 4x4 block)
        case 135u: case 136u: // BC2
        case 137u: case 138u: // BC3
        case 141u: case 142u: // BC5
        case 143u: case 144u: // BC6H
        case 145u: case 146u: // BC7
            block_w = 4u; block_h = 4u; block_bytes = 16u; return true;
        // 1-byte uncompressed (R8_*)
        case 9u: case 10u: case 11u: case 12u: case 13u: case 14u: case 15u:
            block_w = 1u; block_h = 1u; block_bytes = 1u; return true;
        // 2-byte uncompressed (R4G4B4A4..A1R5G5B5, R8G8_*, R16_*)
        case 2u: case 3u: case 4u: case 5u: case 6u: case 7u: case 8u:
        case 16u: case 17u: case 18u: case 19u: case 20u: case 21u: case 22u:
        case 70u: case 71u: case 72u: case 73u: case 74u: case 75u: case 76u:
            block_w = 1u; block_h = 1u; block_bytes = 2u; return true;
        // 4-byte uncompressed (R8G8B8A8_*, B8G8R8A8_*, A8B8G8R8_*, A2R10G10B10_*, A2B10G10R10_*, R16G16_*, R32_*, B10G11R11, E5B9G9R9)
        case 37u: case 38u: case 39u: case 40u: case 41u: case 42u: case 43u:
        case 44u: case 45u: case 46u: case 47u: case 48u: case 49u: case 50u:
        case 51u: case 52u: case 53u: case 54u: case 55u: case 56u: case 57u:
        case 58u: case 59u: case 60u: case 61u: case 62u: case 63u: case 64u:
        case 65u: case 66u: case 67u: case 68u: case 69u:
        case 77u: case 78u: case 79u: case 80u: case 81u: case 82u: case 83u:
        case 98u: case 99u: case 100u:
        case 122u: case 123u:
            block_w = 1u; block_h = 1u; block_bytes = 4u; return true;
        // 8-byte uncompressed (R16G16B16A16_*, R32G32_*, R64_*)
        case 91u: case 92u: case 93u: case 94u: case 95u: case 96u: case 97u:
        case 101u: case 102u: case 103u:
        case 110u: case 111u: case 112u:
            block_w = 1u; block_h = 1u; block_bytes = 8u; return true;
        // 16-byte uncompressed (R32G32B32A32_*)
        case 107u: case 108u: case 109u:
            block_w = 1u; block_h = 1u; block_bytes = 16u; return true;
        default:
            return false;
    }
}

uint64_t sm_asset_hash_tex_slice_v2(const uint8_t* src,
                                    size_t src_bytes,
                                    uint32_t mip_w,
                                    uint32_t mip_h,
                                    uint32_t block_w,
                                    uint32_t block_h,
                                    uint32_t block_bytes,
                                    uint32_t row_pitch_bytes,
                                    uint32_t slice_index) {
    if (!src || mip_w == 0u || mip_h == 0u || block_w == 0u || block_h == 0u || block_bytes == 0u) return 0ull;
    const uint64_t bx = (static_cast<uint64_t>(mip_w) + static_cast<uint64_t>(block_w) - 1ull) / static_cast<uint64_t>(block_w);
    const uint64_t by = (static_cast<uint64_t>(mip_h) + static_cast<uint64_t>(block_h) - 1ull) / static_cast<uint64_t>(block_h);
    if (by == 0ull || bx == 0ull) return 0ull;
    if (bx > UINT64_MAX / static_cast<uint64_t>(block_bytes)) return 0ull;
    const uint64_t tight_row_u64 = bx * static_cast<uint64_t>(block_bytes);
    if (tight_row_u64 > static_cast<uint64_t>(SIZE_MAX)) return 0ull;
    const size_t tight_row = static_cast<size_t>(tight_row_u64);
    if (row_pitch_bytes != 0u && static_cast<size_t>(row_pitch_bytes) < tight_row) {
        return 0ull; // Fail-closed on invalid sub-tight pitch (P1-04)
    }
    const uint64_t pitch_u64 = (row_pitch_bytes != 0u) ? static_cast<uint64_t>(row_pitch_bytes) : tight_row_u64;
    if ((by - 1ull) > UINT64_MAX / pitch_u64) return 0ull;
    const uint64_t off_last = (by - 1ull) * pitch_u64;
    if (tight_row_u64 > UINT64_MAX - off_last) return 0ull;
    const uint64_t last_row_end = off_last + tight_row_u64;
    if (last_row_end > static_cast<uint64_t>(src_bytes)) return 0ull;

    const uint64_t base_seed = (static_cast<uint64_t>(mip_w) << 32u) | (static_cast<uint64_t>(mip_h) << 8u) | block_bytes;
    const uint64_t seed_in = (slice_index == 0u)
        ? base_seed
        : (base_seed ^ (static_cast<uint64_t>(slice_index) * 0x9E3779B97F4A7C15ull));
    const uint64_t seed = mix64_asset(seed_in);
    HashStream st(seed);
    if (pitch_u64 == tight_row_u64) {
        st.update(src, static_cast<size_t>(tight_row_u64 * by));
    } else {
        for (uint64_t r = 0ull; r < by; ++r) {
            st.update(src + static_cast<size_t>(r * pitch_u64), tight_row);
        }
    }
    const uint64_t h = mix64_asset(st.finish());
    return h ? h : 1ull;
}

uint64_t sm_asset_hash_tex_mip(const uint8_t* src,
                               size_t src_bytes,
                               uint32_t mip_w,
                               uint32_t mip_h,
                               uint32_t block_w,
                               uint32_t block_h,
                               uint32_t block_bytes,
                               uint32_t row_pitch_bytes) {
    return sm_asset_hash_tex_slice_v2(src, src_bytes, mip_w, mip_h, block_w, block_h, block_bytes, row_pitch_bytes, 0u);
}

uint64_t sm_asset_hash_ib_slice_u16(const uint16_t* indices, uint32_t index_count) {
    return hash_ib_slice_impl<uint16_t>(indices, index_count);
}

uint64_t sm_asset_hash_ib_slice_u32(const uint32_t* indices, uint32_t index_count) {
    return hash_ib_slice_impl<uint32_t>(indices, index_count);
}

uint64_t sm_asset_hash_ib_head_tail_u16(const uint16_t* head, uint32_t head_n,
                                        const uint16_t* tail, uint32_t tail_n,
                                        uint32_t total_index_count) {
    return hash_ib_head_tail_impl<uint16_t>(head, head_n, tail, tail_n, total_index_count);
}

uint64_t sm_asset_hash_ib_head_tail_u32(const uint32_t* head, uint32_t head_n,
                                        const uint32_t* tail, uint32_t tail_n,
                                        uint32_t total_index_count) {
    return hash_ib_head_tail_impl<uint32_t>(head, head_n, tail, tail_n, total_index_count);
}

uint64_t sm_asset_hash_raw_buf(const uint8_t* src, size_t bytes) {
    if (!src || bytes < 16u) return 0ull;
    uint64_t h = mix64_asset(0x5241574255463031ull ^ static_cast<uint64_t>(bytes));
    const size_t head = std::min<size_t>(bytes, 4096u);
    h = hash_bytes_step(h, src, head);
    if (bytes > head) {
        const size_t tail = std::min<size_t>(bytes - head, 1024u);
        h = hash_bytes_step(h, src + (bytes - tail), tail);
    }
    h = mix64_asset(h);
    return h ? h : 1ull;
}

std::string sm_asset_canonical_group(const std::string& raw_path) {
    std::string s = raw_path;
    for (char& c : s) if (c == '\\') c = '/';
    // Strip trailing file extension (.dds, .uasset, .mesh, .TextureMap, etc.)
    size_t slash = s.find_last_of('/');
    size_t dot = s.find_last_of('.');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
        s.resize(dot);
    }
    // Strip trailing _LOD\d+ / _lod\d+ suffix so LOD0/LOD1/LOD2 merge cleanly
    if (s.size() >= 5u) {
        size_t pos = s.size();
        while (pos > 0u && std::isdigit(static_cast<unsigned char>(s[pos - 1u]))) --pos;
        if (pos < s.size() && pos >= 4u) {
            std::string pfx = to_lower_ascii(s.substr(pos - 4u, 4u));
            if (pfx == "_lod") s.resize(pos - 4u);
        }
    }
    return s;
}

void SmAssetIndex::clear() {
    assets_.clear();
    tex_map_.clear();
    ib_map_.clear();
    tex_entries_.clear();
    ib_entries_.clear();
}

uint32_t SmAssetIndex::add_asset(const std::string& path, const std::string& group, uint32_t resource_type, uint32_t flags) {
    SmAssetEntry e{};
    e.id = static_cast<uint32_t>(assets_.size()) + 1u;
    e.path = path;
    e.group = group.empty() ? sm_asset_canonical_group(path) : group;
    e.resource_type = resource_type;
    e.flags = flags;
    e.group_hash = hash_str64(e.group);
    assets_.push_back(std::move(e));
    return assets_.back().id;
}

void SmAssetIndex::set_asset_group(uint32_t asset_id, const std::string& new_group) {
    if (asset_id == 0u || asset_id > assets_.size() || new_group.empty()) return;
    SmAssetEntry& e = assets_[asset_id - 1u];
    e.group = new_group;
    e.group_hash = hash_str64(e.group);
}

void SmAssetIndex::add_tex_hash(uint64_t h, uint32_t asset_id, uint32_t meta) {
    if (h == 0ull || asset_id == 0u || asset_id > assets_.size()) return;
    if (tex_map_.emplace(h, asset_id).second) {
        tex_entries_.push_back({h, asset_id, meta});
    }
}

void SmAssetIndex::add_ib_hash(uint64_t h, uint32_t asset_id, uint32_t meta) {
    if (h == 0ull || asset_id == 0u || asset_id > assets_.size()) return;
    if (ib_map_.emplace(h, asset_id).second) {
        ib_entries_.push_back({h, asset_id, meta});
    }
}

bool SmAssetIndex::save(const std::string& path) const {
    std::string strtab;
    std::vector<SmAssetDiskRec> recs;
    recs.reserve(assets_.size());
    for (const auto& a : assets_) {
        SmAssetDiskRec r{};
        r.path_off = static_cast<uint32_t>(strtab.size());
        strtab.append(a.path);
        strtab.push_back('\0');
        r.group_off = static_cast<uint32_t>(strtab.size());
        strtab.append(a.group);
        strtab.push_back('\0');
        r.resource_type = a.resource_type;
        r.flags = a.flags;
        recs.push_back(r);
    }

    SmAssetIndexHeader hdr{};
    hdr.magic = SM_ASSET_INDEX_MAGIC;
    hdr.version = SM_ASSET_INDEX_VERSION;
    hdr.asset_count = static_cast<uint32_t>(recs.size());
    hdr.tex_hash_count = static_cast<uint32_t>(tex_entries_.size());
    hdr.ib_hash_count = static_cast<uint32_t>(ib_entries_.size());
    hdr.string_bytes = static_cast<uint64_t>(strtab.size());

    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = (fwrite(&hdr, sizeof(hdr), 1u, f) == 1u);
    if (ok && !recs.empty()) ok = (fwrite(recs.data(), sizeof(SmAssetDiskRec), recs.size(), f) == recs.size());
    if (ok && !tex_entries_.empty()) ok = (fwrite(tex_entries_.data(), sizeof(SmAssetHashEntry), tex_entries_.size(), f) == tex_entries_.size());
    if (ok && !ib_entries_.empty()) ok = (fwrite(ib_entries_.data(), sizeof(SmAssetHashEntry), ib_entries_.size(), f) == ib_entries_.size());
    if (ok && !strtab.empty()) ok = (fwrite(strtab.data(), 1u, strtab.size(), f) == strtab.size());
    fclose(f);
    return ok;
}

bool SmAssetIndex::load(const std::string& path) {
    clear();
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    SmAssetIndexHeader hdr{};
    if (fread(&hdr, sizeof(hdr), 1u, f) != 1u ||
        hdr.magic != SM_ASSET_INDEX_MAGIC || hdr.version != SM_ASSET_INDEX_VERSION ||
        hdr.asset_count > 10000000u || hdr.tex_hash_count > 50000000u || hdr.ib_hash_count > 50000000u ||
        hdr.string_bytes > (1ull << 31)) {
        fclose(f);
        return false;
    }

    std::vector<SmAssetDiskRec> recs(hdr.asset_count);
    tex_entries_.resize(hdr.tex_hash_count);
    ib_entries_.resize(hdr.ib_hash_count);
    std::string strtab(static_cast<size_t>(hdr.string_bytes), '\0');

    bool ok = true;
    if (ok && hdr.asset_count) ok = (fread(recs.data(), sizeof(SmAssetDiskRec), hdr.asset_count, f) == hdr.asset_count);
    if (ok && hdr.tex_hash_count) ok = (fread(tex_entries_.data(), sizeof(SmAssetHashEntry), hdr.tex_hash_count, f) == hdr.tex_hash_count);
    if (ok && hdr.ib_hash_count) ok = (fread(ib_entries_.data(), sizeof(SmAssetHashEntry), hdr.ib_hash_count, f) == hdr.ib_hash_count);
    if (ok && hdr.string_bytes) ok = (fread(&strtab[0], 1u, static_cast<size_t>(hdr.string_bytes), f) == static_cast<size_t>(hdr.string_bytes));
    fclose(f);
    if (!ok) { clear(); return false; }

    // Ensure NUL termination on string table for fail-closed reads
    if (!strtab.empty() && strtab.back() != '\0') { clear(); return false; }

    assets_.reserve(hdr.asset_count);
    for (uint32_t i = 0u; i < hdr.asset_count; ++i) {
        if (recs[i].path_off >= strtab.size() || recs[i].group_off >= strtab.size()) {
            clear();
            return false;
        }
        SmAssetEntry e{};
        e.id = i + 1u;
        e.path = strtab.c_str() + recs[i].path_off;
        e.group = strtab.c_str() + recs[i].group_off;
        e.resource_type = recs[i].resource_type;
        e.flags = recs[i].flags;
        e.group_hash = hash_str64(e.group);
        assets_.push_back(std::move(e));
    }

    tex_map_.reserve(hdr.tex_hash_count);
    for (const auto& te : tex_entries_) {
        if (te.asset_id == 0u || te.asset_id > hdr.asset_count) { clear(); return false; }
        tex_map_[te.hash] = te.asset_id;
    }
    ib_map_.reserve(hdr.ib_hash_count);
    for (const auto& ie : ib_entries_) {
        if (ie.asset_id == 0u || ie.asset_id > hdr.asset_count) { clear(); return false; }
        ib_map_[ie.hash] = ie.asset_id;
    }
    return true;
}

std::unordered_set<uint32_t> SmAssetIndex::match_substr(const std::string& substr) const {
    std::unordered_set<uint32_t> out;
    if (substr.empty()) return out;
    const std::string needle = to_lower_ascii(substr);
    for (const auto& a : assets_) {
        if (to_lower_ascii(a.path).find(needle) != std::string::npos ||
            to_lower_ascii(a.group).find(needle) != std::string::npos) {
            out.insert(a.id);
        }
    }
    return out;
}
