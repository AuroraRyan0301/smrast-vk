#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

class SmAssetIndex;

// ============================================================================
// SmRast Unified Replay Data Export Module (Hardware + Software ICD Agnostic)
//
// Powers:
//   - Pass-Map / Draw-Metadata Probe (--tap-probe)
//   - GBuffer MRT + Depth Export (--tap-gbuf auto|<rp>)
//   - Pre-UI Clean RGB Export (--tap-preui auto|<rp>|fs:<HEX>)
//   - Exact Vulkan BlendConstants + EQUAL-Depth ID-Pass (--tap-id-pass)
//   - Auto-ROI Foreground Selection + Dual-Pass Player-Hide (--tap-hide-*)
//
// Pure-logic module: zero Vulkan header dependency (compiles into smrast_replay
// AND GPU-free unit/ASan test_unit).
// ============================================================================

inline constexpr uint64_t SM_REPLAY_TAP_MAGIC = 0x0031305041544D53ull; // "SMTAP01\0" (compatible with smrast_tap.cpp)
inline constexpr uint32_t SM_REPLAY_TAP_MAX_MRT = 8u;
inline constexpr uint32_t SM_REPLAY_TAP_ATT_DEPTH  = 0xFFFFu;
inline constexpr uint32_t SM_REPLAY_TAP_ATT_PREUI  = 0xFFFEu;
inline constexpr uint32_t SM_REPLAY_TAP_ATT_DRAWID  = 0xFFFDu;
inline constexpr uint32_t SM_REPLAY_TAP_ATT_MASK    = 0xFFFCu;
inline constexpr uint32_t SM_REPLAY_TAP_ATT_ASSETID = 0xFFFAu;
inline constexpr uint32_t SM_REPLAY_TAP_NO_DRAW     = 0xFFFFFFFFu;

struct SmReplayTapFileHeader {
    uint64_t magic;    // SM_REPLAY_TAP_MAGIC ("SMTAP01\0")
    uint64_t frame_id;
    uint32_t rp_idx;
    uint32_t att_idx;  // 0..7 color, 0xFFFF depth, 0xFFFE preui, 0xFFFD draw_id, 0xFFFC mask
    uint32_t width;
    uint32_t height;
    uint32_t vk_format;
    uint32_t bpp;
};
static_assert(sizeof(SmReplayTapFileHeader) == 40u, "SmReplayTapFileHeader must be 40 bytes");

struct SmReplayTapConfig {
    bool enabled = false;
    std::string out_dir; // defaults to --render <out_dir> when empty
    bool probe = false;

    bool gbuf_enabled = false;
    int32_t gbuf_rp = -1; // -1 = auto-detect full-res MRT + depth pass

    bool preui_enabled = false;
    int32_t preui_rp = -1;
    uint64_t preui_first_fs = 0;

    bool id_pass_enabled = false;
    bool asset_mrt_enabled = false;  // Track B single-pass inline Asset-Texture + draw_id MRT via SPIR-V IR
    bool dual_hide_enabled = false;
    bool hide_continuous = false;    // skip matching draws inline on EVERY frame (for TAA-clean 2-pass clean plates!)
    bool mask_only = false;          // export locked player mask during ID-Pass without running in-place Hide-Pass
    bool hide_propagate_mesh = true; // also skip same vb0/ib/ind in shadows & secondary passes during Hide pass
    bool hide_restore_after = false; // optional Pass-1 re-run after Hide pass on consecutive frames

    bool auto_roi_enabled = false;
    uint32_t roi_x0 = 0, roi_y0 = 0, roi_x1 = 0, roi_y1 = 0;
    float roi_min_z = 0.04f; // >= 0: Reverse-Z (depth >= roi_min_z); < 0: Standard-Z (depth <= -roi_min_z)
    uint32_t roi_min_px = 16u;
    uint32_t roi_min_pct = 60u; // percentage of draw's pixels inside ROI+foreground depth

    bool export_previews = false;
    uint8_t export_format = 0u; // 0 = v2 raw planes, 1 = OpenEXR Multi-Part+Cryptomatte, 2 = both

    // Track B: Universal O(1) Asset-Side Path & Semantic Index (SMAS01)
    std::string asset_index_path;
    std::string dump_asset_catalog_path;
    std::vector<std::string> hide_asset_substrs;
    std::unordered_set<uint32_t> skip_asset_ids;

    std::unordered_set<uint32_t> skip_draws;
    std::unordered_set<uint64_t> skip_fs;
    std::unordered_set<uint64_t> skip_vs;
    std::unordered_set<uint64_t> skip_vb0;
    std::unordered_set<uint64_t> skip_ib;
    std::unordered_set<uint64_t> skip_ind;
};

struct SmReplayTapRpLog {
    uint32_t rp_idx = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t color_count = 0;
    uint32_t color_fmts[SM_REPLAY_TAP_MAX_MRT]{};
    bool color_swapchain[SM_REPLAY_TAP_MAX_MRT]{};
    uint32_t depth_fmt = 0;
    uint64_t dep_img_id = 0;
    uint64_t col0_img_id = 0;
    bool is_dynamic = false;
    uint32_t draw_count = 0;
    uint32_t mesh_draw_count = 0;
    uint32_t indirect_draw_count = 0;
    uint64_t vert_count = 0;
    bool any_blend = false;
    bool any_depth_write = false;
    uint64_t first_vs = 0, first_fs = 0;
    uint64_t last_vs = 0, last_fs = 0;
    std::vector<uint64_t> uniq_fs;
};

struct SmReplayTapDrawMeta {
    uint32_t draw_id = 0;
    uint32_t rp_idx = 0;
    uint64_t pipe_id = 0;
    uint64_t vs_hash = 0;
    uint64_t fs_hash = 0;
    uint32_t cnt = 0;
    uint32_t inst = 0;
    uint8_t indexed = 0; // 0=draw, 1=indexed, 2=indirect, 3=mesh
    uint64_t vb0_key = 0;
    uint64_t ib_key = 0;
    uint64_t ind_key = 0;
    uint64_t pc_hash = 0;       // hash of bound push constants at draw time
    uint64_t ind_geo_key = 0;   // GPU-readback indirect draw geometry key (indexCount/firstIndex/vertexOffset)
    uint32_t asset_id = 0;      // Track B: O(1) resolved unique SMAS01/SMAS02 asset ID (0 = unknown or ambiguous)
    uint32_t canonical_group_id = 0; // Track B: O(1) resolved SMAS02 canonical group ID (0 = unknown/cross-group)
    uint32_t asset_cand_count = 0;   // Track B: candidate count (0=miss, 1=unique, >1=ambiguous asset)
    uint8_t  asset_evidence = 0u;    // Track B: smrast::common::EvidenceClass numeric value (0=Unsupported..5=Ambiguous)
    uint8_t  group_evidence = 0u;    // Track B: smrast::common::EvidenceClass numeric value (0=Unsupported..5=Ambiguous)
    uint64_t ib_slice_hash = 0; // Track B: normalized relative IB topology hash (cached once per slice)
    uint64_t asset_group_hash = 0; // Track B: LOD-invariant canonical asset group hash
    uint64_t bound_ds[4]{};     // Track B: bound DescriptorSet IDs (sets 0..3) at draw time for O(1) pixel asset lookup
    bool     is_7mrt = false;   // Track B: true when draw belongs to an nc==7 single-slot Asset-MRT pass
};

// Hash helpers (exact FNV-1a 64-bit matching smrast_tap.cpp)
uint64_t sm_replay_tap_hash_spv(const uint32_t* words, size_t word_count);
uint64_t sm_replay_tap_buf_key(uint64_t rec_buf_id, uint64_t offset);
// Temporally stable 64-bit object/instance key invariant to per-frame frustum-cull draw-order shifts
uint64_t sm_replay_tap_stable_instance_key(const SmReplayTapDrawMeta& dm);

// CLI / CSV parsing helpers
void sm_replay_tap_parse_hex_csv(const char* csv, std::unordered_set<uint64_t>& out);
void sm_replay_tap_parse_dec_csv(const char* csv, std::unordered_set<uint32_t>& out);
bool sm_replay_tap_parse_roi(const char* spec, uint32_t& x0, uint32_t& y0, uint32_t& x1, uint32_t& y1, float& min_z);

// Format & ID-Pass encoding/decoding
uint32_t sm_replay_tap_format_bpp(uint32_t vk_format, bool is_depth_aspect);
bool sm_replay_tap_is_depth_format(uint32_t vk_format);
void sm_replay_tap_encode_draw_id_rgba(uint32_t draw_id, float out_rgba[4]);
void sm_replay_tap_unpack_id_rgba8(const uint8_t* rgba8, size_t pixel_count, uint32_t* out_ids);

// Validated 83-word Vulkan 1.0 SPIR-V Fragment Shader: layout(location=0) out vec4 out_col = vec4(1.0);
const uint32_t* sm_replay_tap_id_fs_spirv(size_t& out_word_count);

// RP classification & draw filtering
bool sm_replay_tap_is_gbuf_candidate(const SmReplayTapRpLog& rp, const SmReplayTapConfig& cfg);
bool sm_replay_tap_is_preui_candidate(const SmReplayTapRpLog& rp, const SmReplayTapConfig& cfg);
bool sm_replay_tap_should_skip_draw(const SmReplayTapDrawMeta& dm,
                                    const SmReplayTapConfig& cfg,
                                    const std::unordered_set<uint32_t>* extra_skip_draws,
                                    const std::unordered_set<uint64_t>* extra_skip_vb0,
                                    const std::unordered_set<uint64_t>* extra_skip_ib,
                                    const std::unordered_set<uint64_t>* extra_skip_ind);

// Exact Auto-ROI foreground draw selector & binary mask generator
struct SmReplayTapAutoRoiResult {
    size_t selected_draws = 0;
    size_t selected_pixels = 0;
};
SmReplayTapAutoRoiResult sm_replay_tap_auto_roi_select(
    const uint32_t* draw_ids,
    const float* depth_f32,
    uint32_t width, uint32_t height,
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
    float min_z, uint32_t min_px, uint32_t min_pct,
    std::unordered_set<uint32_t>& out_draw_ids,
    std::vector<uint8_t>* out_mask_u8);

// Build exact binary player/object mask from locked filter keys (skip_ind/vb0/ib/fs/vs/draws)
void sm_replay_tap_build_locked_mask(
    const uint32_t* draw_ids, size_t pixel_count,
    const std::vector<SmReplayTapDrawMeta>& draws,
    const SmReplayTapConfig& cfg,
    std::vector<uint8_t>& out_mask_u8,
    size_t& out_selected_draws,
    size_t& out_selected_pixels);

// Output writers (SMTAP01 binary, pass_map JSON, draws JSONL, and visual PPM previews)
bool sm_replay_tap_write_bin(const std::string& path,
                             const SmReplayTapFileHeader& hdr,
                             const void* payload, size_t bytes);
std::string sm_replay_tap_format_pass_map_json(uint64_t frame_id,
                                               const std::vector<SmReplayTapRpLog>& rps,
                                               size_t copy_count,
                                               size_t staging_bytes);
bool sm_replay_tap_write_pass_map_json(const std::string& path,
                                       uint64_t frame_id,
                                       const std::vector<SmReplayTapRpLog>& rps,
                                       size_t copy_count,
                                       size_t staging_bytes);
std::string sm_replay_tap_format_draws_jsonl(const std::vector<SmReplayTapDrawMeta>& draws,
                                             const SmAssetIndex* opt_assets = nullptr);
bool sm_replay_tap_write_draws_jsonl(const std::string& path,
                                     const std::vector<SmReplayTapDrawMeta>& draws,
                                     const SmAssetIndex* opt_assets = nullptr);
bool sm_replay_tap_write_stable_id_ppm(const std::string& path,
                                       uint32_t width, uint32_t height,
                                       const uint32_t* draw_ids,
                                       const std::vector<SmReplayTapDrawMeta>& draws);
bool sm_replay_tap_write_entity_ppm(const std::string& path,
                                    uint32_t width, uint32_t height,
                                    const uint64_t* entity_uids);
std::string sm_replay_tap_format_gbuf_meta_json(uint64_t frame_id,
                                                int32_t normal_att,
                                                const uint32_t normal_votes[SM_REPLAY_TAP_MAX_MRT],
                                                const uint32_t vel_votes[SM_REPLAY_TAP_MAX_MRT],
                                                uint32_t color_count,
                                                const uint32_t color_fmts[SM_REPLAY_TAP_MAX_MRT],
                                                uint32_t primary_rp = UINT32_MAX,
                                                uint32_t width = 0u,
                                                uint32_t height = 0u);
bool sm_replay_tap_write_gbuf_meta_json(const std::string& path,
                                        uint64_t frame_id,
                                        int32_t normal_att,
                                        const uint32_t normal_votes[SM_REPLAY_TAP_MAX_MRT],
                                        const uint32_t vel_votes[SM_REPLAY_TAP_MAX_MRT],
                                        uint32_t color_count,
                                        const uint32_t color_fmts[SM_REPLAY_TAP_MAX_MRT],
                                        uint32_t primary_rp = UINT32_MAX,
                                        uint32_t width = 0u,
                                        uint32_t height = 0u);
bool sm_replay_tap_preview_format_supported(uint32_t vk_format, uint32_t att_idx) noexcept;
bool sm_replay_tap_write_preview_ppm(const std::string& path,
                                     uint32_t width, uint32_t height,
                                     uint32_t vk_format, uint32_t att_idx,
                                     const void* data, size_t bytes,
                                     const float* opt_depth_f32 = nullptr);

// ============================================================================
// Track B: Universal Pixel-Level Asset Provenance Resolver (Zero Heuristics!)
//
// Strictly classifies every covered fragment into 4 mutually exclusive exact buckets:
//   1. SM_ASSET_PROV_SMAS01      : bit-exact match to offline SMAS01 archive index (.forge/.pak)
//   2. SM_ASSET_PROV_STATIC_HASH : bit-exact CPU CopyBufferToImage/CopyImage content hash (static texture)
//   3. SM_ASSET_PROV_GPU_RT      : explicitly proven GPU-generated RenderTarget / StorageImage / Blit / Resolve
//   4. SM_ASSET_PROV_UNACCOUNTED : fail-closed anomaly (must be 0; caller logs exact VkImage metadata)
//
// Zero matrix guessing, zero SSBO reverse engineering, zero distance thresholds, zero fake handle hashes.
// ============================================================================
inline constexpr uint32_t SM_TAINT_MULTIPLE_SENTINEL = 0xFFFFFFFFu;

enum SmAssetProv : uint8_t {
    SM_ASSET_PROV_NONE        = 0u,
    SM_ASSET_PROV_SMAS01      = 1u,
    SM_ASSET_PROV_STATIC_HASH = 2u,
    SM_ASSET_PROV_GPU_RT      = 3u,
    SM_ASSET_PROV_UNACCOUNTED = 4u,
    SM_ASSET_PROV_AMBIGUOUS   = 5u, // ProvenanceState::Multiple (multi-writer conflict or ambiguous candidates)
};

// Full lossless SMAS02/SMAS01 lookup tag (N11): never collapses multi-candidate ambiguity into unique asset!
struct SmAssetLookupTag {
    uint32_t unique_asset_id = 0u;      // non-zero ONLY when cand_count == 1
    uint32_t canonical_group_id = 0u;   // non-zero when ALL candidates share ONE verified canonical group
    uint64_t canonical_group_hash = 0ull;
    uint32_t cand_count = 0u;           // 0=miss, 1=unique candidate, >1=multi-candidate
    uint8_t  asset_evidence = 0u;       // EvidenceClass (0=Unsupported, 1=Sampled, 2=UniqueFP, 3=FullDigest, 4=VerifiedNative, 5=Ambiguous)
    uint8_t  group_evidence = 0u;       // EvidenceClass for canonical_group_id
    bool     hit = false;               // true when fingerprint exists in snapshot
};

struct SmReplayTapAssetResolveStats {
    size_t covered_px           = 0;
    size_t tex_resolved_px      = 0;
    size_t smas_hit_px          = 0; // unique SMAS asset hits (cand_count == 1)
    size_t geom_hit_px          = 0; // subset resolved via exact Mesh IB geometry -> Part/LOD SMAS
    size_t rt_inherited_px      = 0; // subset inherited across Render-Graph GPU RT / Compute taint
    size_t static_hash_px       = 0; // static CPU-uploaded texture hash (not in snapshot)
    size_t gpu_rt_px            = 0; // physically GPU-rendered RenderTarget / StorageImage with no static lineage
    size_t ambiguous_px         = 0; // multi-candidate asset ambiguity or ProvenanceState::Multiple conflict
    size_t unaccounted_px       = 0; // fail-closed gap (must be 0)
    // Honest 8-metric counters (N11): strictly separated, never conflated!
    size_t fingerprint_avail_px = 0; // foreground pixels with a valid static content/IB fingerprint
    size_t candidate_hit_px     = 0; // foreground pixels matching >=1 candidate in snapshot
    size_t unique_candidate_px  = 0; // foreground pixels matching exactly 1 candidate in snapshot
    size_t verified_asset_px    = 0; // foreground pixels with unique candidate AND asset_evidence <= UniqueFingerprintInSnapshot
    size_t verified_group_px    = 0; // foreground pixels with canonical_group_id > 0 AND group_evidence <= UniqueFingerprintInSnapshot
    size_t unsupported_px       = 0; // foreground pixels explicitly unsupported
    size_t unique_assets        = 0;
    size_t unique_imgs          = 0;
};

using SmDsImgViewMap = std::unordered_map<uint64_t, std::unordered_map<uint32_t, std::vector<uint64_t>>>;

struct SmTapImgMetaInfo {
    uint64_t content_hash = 0ull;
    uint32_t asset_id = 0u;
    SmAssetLookupTag asset_tag{};
    bool is_gpu_gen = false;
};
using SmTapLookupDsImgFn   = uint64_t (*)(void* ctx, uint64_t dsid, uint32_t binding, uint32_t idx);
using SmTapLookupImgInfoFn = bool (*)(void* ctx, uint64_t img_id, SmTapImgMetaInfo& out);

SmReplayTapAssetResolveStats sm_replay_tap_resolve_pixel_assets_cb(
    uint32_t width, uint32_t height,
    const uint32_t* asset_rgba32,
    const uint32_t* draw_ids,
    const std::vector<SmReplayTapDrawMeta>& draws,
    SmTapLookupDsImgFn lookup_ds_img,
    SmTapLookupImgInfoFn lookup_img_info,
    void* lookup_ctx,
    const SmAssetIndex* opt_asset_index,
    std::vector<uint64_t>& out_asset_hashes,
    std::vector<uint8_t>* opt_out_prov_u8 = nullptr,
    std::vector<uint32_t>* opt_out_asset_ids = nullptr,
    std::vector<uint64_t>* opt_out_img_ids = nullptr,
    const std::unordered_map<uint64_t, const uint32_t*>* opt_rt_prov_pixels = nullptr,
    std::vector<uint32_t>* opt_out_group_ids = nullptr);

SmReplayTapAssetResolveStats sm_replay_tap_resolve_pixel_assets(
    uint32_t width, uint32_t height,
    const uint32_t* asset_rgba32,
    const uint32_t* draw_ids,
    const std::vector<SmReplayTapDrawMeta>& draws,
    const SmDsImgViewMap& ds_img_views,
    const std::unordered_map<uint64_t, uint64_t>& view_to_img,
    const std::unordered_map<uint64_t, uint64_t>& img_content_hash,
    const std::unordered_map<uint64_t, uint32_t>& img_asset_id,
    const std::unordered_set<uint64_t>& img_is_gpu_gen,
    const SmAssetIndex* opt_asset_index,
    std::vector<uint64_t>& out_asset_hashes,
    std::vector<uint8_t>* opt_out_prov_u8 = nullptr,
    std::vector<uint32_t>* opt_out_asset_ids = nullptr,
    std::vector<uint64_t>* opt_out_img_ids = nullptr,
    const std::unordered_map<uint64_t, const uint32_t*>* opt_rt_prov_pixels = nullptr,
    const SmDsImgViewMap* opt_frame_ds_snaps = nullptr,
    const std::unordered_map<uint64_t, SmAssetLookupTag>* opt_img_asset_tag = nullptr,
    std::vector<uint32_t>* opt_out_group_ids = nullptr);

bool sm_replay_tap_write_asset_prov_ppm(const std::string& path,
                                        uint32_t width, uint32_t height,
                                        const uint8_t* prov_u8);
