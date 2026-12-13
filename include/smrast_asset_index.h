#pragma once

// ============================================================================
// smrast_asset_index.h — Universal O(1) Asset-Side Path & Semantic Index (SMAS01)
//
// Engine-agnostic (works identically for UE4/UE5 .pak/.utoc, Anvil .forge,
// Unity AssetBundles, RE Engine, etc.). Zero Vulkan / external dependencies.
//
// Core contracts:
//   1. Texture Mip Hash: strips DX12 256-byte row-pitch padding so unpacked
//      tight BCn textures match GPU CopyBufferToImage uploads byte-for-byte.
//   2. IB Topology Hash: normalizes relative indices (idx[k] - min_idx) across
//      first 256 + last 64 indices in uint32 form — immune to u16/u32 width,
//      vertexOffset shifts, and skeletal skinning deformation.
//   3. Canonical Asset Grouping: strips _LOD\d+ / extensions so LOD0/1/2
//      and multi-submesh characters automatically aggregate into one Asset ID.
//   4. Strict O(1) runtime lookup (~5 ns) at upload time (zero GPU readback).
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

inline constexpr uint64_t SM_ASSET_INDEX_MAGIC = 0x0000313053414D53ull; // "SMAS01\0\0"
inline constexpr uint32_t SM_ASSET_INDEX_VERSION = 1u;
inline constexpr uint32_t SM_ASSET_MIN_VALID_INDEX_COUNT = 3u;

enum class SmAssetFingerprintKind : uint8_t {
    Unknown        = 0,
    TexMipV2       = 1,
    NativeGpuIb    = 2,
    CanonicalGlbIb = 3,
    RawBufV1       = 4,
    TexMipLegacyV1 = 5,
};

struct SmAssetIndexHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t asset_count;
    uint32_t tex_hash_count;
    uint32_t ib_hash_count;
    uint64_t string_bytes;
};
static_assert(sizeof(SmAssetIndexHeader) == 32u, "SmAssetIndexHeader must be 32 bytes");

struct SmAssetDiskRec {
    uint32_t path_off;
    uint32_t group_off;
    uint32_t resource_type;
    uint32_t flags;
};
static_assert(sizeof(SmAssetDiskRec) == 16u, "SmAssetDiskRec must be 16 bytes");

struct SmAssetHashEntry {
    uint64_t hash;
    uint32_t asset_id;
    uint32_t meta; // optional mip dim / index count metadata
};
static_assert(sizeof(SmAssetHashEntry) == 16u, "SmAssetHashEntry must be 16 bytes");

// Deterministic, padding-independent 64-bit hash of a single BCn / uncompressed texture mip.
// `row_pitch_bytes == 0` means tightly packed (`row_bytes = ceil(mip_w / block_w) * block_bytes`).
// Set `block_w = 4, block_h = 4` for BC1..BC7 (block_bytes = 8 or 16), or `1, 1` for uncompressed.
uint64_t sm_asset_hash_tex_mip(const uint8_t* src,
                               size_t src_bytes,
                               uint32_t mip_w,
                               uint32_t mip_h,
                               uint32_t block_w,
                               uint32_t block_h,
                               uint32_t block_bytes,
                               uint32_t row_pitch_bytes = 0u);

// 3D / TextureArray / Cubemap slice-aware TEX_MIP_V2 hash (P1-04).
// Bit-identical to `sm_asset_hash_tex_mip` when `slice_index == 0`.
uint64_t sm_asset_hash_tex_slice_v2(const uint8_t* src,
                                    size_t src_bytes,
                                    uint32_t mip_w,
                                    uint32_t mip_h,
                                    uint32_t block_w,
                                    uint32_t block_h,
                                    uint32_t block_bytes,
                                    uint32_t row_pitch_bytes,
                                    uint32_t slice_index);

// Map standard Vulkan VkFormat integer to (block_w, block_h, block_bytes). Returns false if unsupported.
bool sm_asset_vk_format_block_info(uint32_t vk_format, uint32_t& block_w, uint32_t& block_h, uint32_t& block_bytes);

// Deterministic normalized relative IB topology hashes (immune to u16/u32, vertexOffset, skinning).
uint64_t sm_asset_hash_ib_slice_u16(const uint16_t* indices, uint32_t index_count);
uint64_t sm_asset_hash_ib_slice_u32(const uint32_t* indices, uint32_t index_count);
uint64_t sm_asset_hash_ib_head_tail_u16(const uint16_t* head, uint32_t head_n,
                                        const uint16_t* tail, uint32_t tail_n,
                                        uint32_t total_index_count);
uint64_t sm_asset_hash_ib_head_tail_u32(const uint32_t* head, uint32_t head_n,
                                        const uint32_t* tail, uint32_t tail_n,
                                        uint32_t total_index_count);

// Deterministic O(1)-bounded raw static geometry/groom buffer slice hash (size + head 4KB + tail 1KB).
uint64_t sm_asset_hash_raw_buf(const uint8_t* src, size_t bytes);

// Normalize raw asset path into canonical LOD-independent group key.
std::string sm_asset_canonical_group(const std::string& raw_path);

struct SmAssetEntry {
    uint32_t id = 0u; // 1-based (0 = unknown)
    std::string path;
    std::string group;
    uint32_t resource_type = 0u;
    uint32_t flags = 0u;
    uint64_t group_hash = 0ull;
};

class SmAssetIndex {
public:
    void clear();
    bool empty() const { return assets_.empty(); }
    size_t asset_count() const { return assets_.size(); }
    size_t tex_hash_count() const { return tex_map_.size(); }
    size_t ib_hash_count() const { return ib_map_.size(); }

    // Builder API (offline indexers)
    uint32_t add_asset(const std::string& path, const std::string& group = "", uint32_t resource_type = 0u, uint32_t flags = 0u);
    void set_asset_group(uint32_t asset_id, const std::string& new_group);
    void add_tex_hash(uint64_t h, uint32_t asset_id, uint32_t meta = 0u);
    void add_ib_hash(uint64_t h, uint32_t asset_id, uint32_t meta = 0u);

    // Binary SMAS01 serialization (fail-closed)
    bool save(const std::string& path) const;
    bool load(const std::string& path);

    // Strict O(1) runtime lookup (returns 0 if not found)
    uint32_t lookup_tex(uint64_t h) const {
        auto it = tex_map_.find(h);
        return (it != tex_map_.end()) ? it->second : 0u;
    }
    uint32_t lookup_ib(uint64_t h) const {
        auto it = ib_map_.find(h);
        return (it != ib_map_.end()) ? it->second : 0u;
    }

    const SmAssetEntry* get(uint32_t asset_id) const {
        if (asset_id == 0u || asset_id > assets_.size()) return nullptr;
        return &assets_[asset_id - 1u];
    }

    // Match all asset IDs whose path or canonical group contains `substr` (case-insensitive)
    std::unordered_set<uint32_t> match_substr(const std::string& substr) const;

private:
    std::vector<SmAssetEntry> assets_;
    std::unordered_map<uint64_t, uint32_t> tex_map_;
    std::unordered_map<uint64_t, uint32_t> ib_map_;
    std::vector<SmAssetHashEntry> tex_entries_;
    std::vector<SmAssetHashEntry> ib_entries_;
};
