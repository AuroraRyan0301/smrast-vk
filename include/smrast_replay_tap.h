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
inline constexpr uint32_t SM_REPLAY_TAP_ATT_INSTID  = 0xFFFBu;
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
    bool inst_mrt_enabled = false;   // single-pass inline R32G32B32A32_UINT hardware InstanceID + draw_id MRT via SPIR-V IR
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

    bool export_previews = true;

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

    // Universal occluded inner-mesh closure (reads/updates target_entity_hide_keys.txt)
    std::string hide_keys_file;
    bool hide_peel_enabled = false;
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
    bool is_dynamic = false;
    uint32_t draw_count = 0;
    uint32_t mesh_draw_count = 0;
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
    uint32_t asset_id = 0;      // Track B: O(1) resolved SMAS01 asset ID (0 = unknown)
    uint64_t ib_slice_hash = 0; // Track B: normalized relative IB topology hash (cached once per slice)
    uint64_t asset_group_hash = 0; // Track B: LOD-invariant canonical asset group hash
    uint64_t bound_ds[4]{};     // Track B: bound DescriptorSet IDs (sets 0..3) at draw time for O(1) pixel asset lookup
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
bool sm_replay_tap_write_pass_map_json(const std::string& path,
                                       uint64_t frame_id,
                                       const std::vector<SmReplayTapRpLog>& rps,
                                       size_t copy_count,
                                       size_t staging_bytes);
bool sm_replay_tap_write_draws_jsonl(const std::string& path,
                                     const std::vector<SmReplayTapDrawMeta>& draws,
                                     const SmAssetIndex* opt_assets = nullptr);
bool sm_replay_tap_write_stable_id_ppm(const std::string& path,
                                       uint32_t width, uint32_t height,
                                       const uint32_t* draw_ids,
                                       const std::vector<SmReplayTapDrawMeta>& draws);
bool sm_replay_tap_write_hw_inst_ppm(const std::string& path,
                                     uint32_t width, uint32_t height,
                                     const uint32_t* inst_rgba32,
                                     const uint32_t* draw_ids,
                                     const std::vector<SmReplayTapDrawMeta>& draws);
bool sm_replay_tap_write_entity_ppm(const std::string& path,
                                    uint32_t width, uint32_t height,
                                    const uint64_t* entity_uids);
bool sm_replay_tap_write_gbuf_meta_json(const std::string& path,
                                        uint64_t frame_id,
                                        int32_t normal_att,
                                        const uint32_t normal_votes[SM_REPLAY_TAP_MAX_MRT],
                                        const uint32_t vel_votes[SM_REPLAY_TAP_MAX_MRT],
                                        uint32_t color_count,
                                        const uint32_t color_fmts[SM_REPLAY_TAP_MAX_MRT]);
bool sm_replay_tap_write_preview_ppm(const std::string& path,
                                     uint32_t width, uint32_t height,
                                     uint32_t vk_format, uint32_t att_idx,
                                     const void* data, size_t bytes,
                                     const float* opt_depth_f32 = nullptr);

// ============================================================================
// Universal Pure-Transform-Provenance Entity Tree & O(1) Temporal Tracker
//
// Zero CV, zero optical flow, zero pixel-overlap matching, zero per-game hacks.
// Operates strictly on the 128-bit hardware Inst-MRT uvec4(h_cur, h_prev, pos_xy, pos_z|flags|tag):
//   1. Level-1 Entity Merge: draws sharing bit-identical world transform M_cur merge into one entity.
//   2. O(1) Temporal Chain:  dual-matrix instances inherit UID via exact H_prev(t) === H_cur(t-1),
//      handling arbitrary multi-instance array swaps (e.g. did=216) with zero flicker.
//   3. Level-2 Rigid Bone-Socket Tree: small single-draw attachments within 35 cm of a multi-part
//      articulated root (e.g. head hairpin, held weapon) attach deterministically to their parent UID.
//   4. Entity-Tree Auto-ROI: locks onto the dominant foreground entity UID once and tracks it across
//      all subsequent frames purely by transform provenance, producing pixel-exact masks & hide keys.
// ============================================================================
struct SmReplayTapEntityResolveResult {
    size_t   unique_raw_nodes       = 0;
    size_t   unique_entities        = 0;
    size_t   chained_dual_mat       = 0;
    size_t   socket_attached        = 0;
    uint64_t target_entity_uid      = 0;
    uint32_t target_root_hcur       = 0;
    int16_t  target_root_px_cm      = 0;
    int16_t  target_root_py_cm      = 0;
    int16_t  target_root_pz_cm      = 0;
    bool     target_root_has_pos    = false;
    size_t   target_pixels          = 0;
    size_t   target_exclusive_draws = 0;
    size_t   target_shared_draws    = 0;
};

struct SmReplayTapEntityRef {
    uint64_t frame_id = 0ull;
    uint32_t h_cur    = 0u;
    int16_t  px_cm    = 0;
    int16_t  py_cm    = 0;
    int16_t  pz_cm    = 0;
    bool     has_pos  = false;
};

bool sm_replay_tap_load_hide_keys_file(const std::string& path,
                                       SmReplayTapConfig& cfg,
                                       std::unordered_map<uint64_t, SmReplayTapEntityRef>* out_refs = nullptr);

size_t sm_replay_tap_peel_exposed_draws(uint32_t width, uint32_t height,
                                        const uint32_t* inst_rgba32,
                                        const uint32_t* draw_ids,
                                        const std::vector<SmReplayTapDrawMeta>& draws,
                                        const SmReplayTapEntityRef& ref,
                                        std::unordered_set<uint64_t>& io_ind_keys,
                                        std::unordered_set<uint64_t>& io_vb0_keys,
                                        std::unordered_set<uint64_t>& io_ib_keys,
                                        size_t* out_exposed_px = nullptr);

// Track B Universal Pixel-Level Asset Provenance Resolver (zero matrix/SSBO guessing!):
// Maps per-pixel uvec4(tex0_idx, sb0, tex1_idx, sb1) + draw_id through bound DescriptorSet image views
// -> VkImage -> CopyBufferToImage content hash (and SMAS01 asset_id/group_hash when loaded).
struct SmReplayTapAssetResolveStats {
    size_t covered_px        = 0;
    size_t tex_resolved_px   = 0;
    size_t content_hashed_px = 0;
    size_t smas_hit_px       = 0;
    size_t unique_assets     = 0;
    size_t unique_imgs       = 0;
};

using SmDsImgViewMap = std::unordered_map<uint64_t, std::unordered_map<uint32_t, std::vector<uint64_t>>>;

SmReplayTapAssetResolveStats sm_replay_tap_resolve_pixel_assets(
    uint32_t width, uint32_t height,
    const uint32_t* asset_rgba32,
    const uint32_t* draw_ids,
    const std::vector<SmReplayTapDrawMeta>& draws,
    const SmDsImgViewMap& ds_img_views,
    const std::unordered_map<uint64_t, uint64_t>& view_to_img,
    const std::unordered_map<uint64_t, uint64_t>& img_content_hash,
    const std::unordered_map<uint64_t, uint32_t>& img_asset_id,
    const SmAssetIndex* opt_asset_index,
    std::vector<uint64_t>& out_asset_hashes,
    std::vector<uint32_t>* opt_out_asset_ids = nullptr);

class SmReplayTapTemporalTracker {
public:
    void reset();

    SmReplayTapEntityResolveResult resolve_frame(
        uint32_t width, uint32_t height,
        const uint32_t* inst_rgba32,
        const uint32_t* draw_ids,
        const std::vector<SmReplayTapDrawMeta>& draws,
        std::vector<uint64_t>& out_entity_uids,
        const float* opt_depth_f32 = nullptr,
        const SmReplayTapConfig* opt_roi_cfg = nullptr,
        std::vector<uint8_t>* opt_out_mask_u8 = nullptr,
        std::unordered_set<uint32_t>* opt_out_target_draws = nullptr,
        std::unordered_set<uint64_t>* opt_out_target_ind_keys = nullptr,
        std::unordered_set<uint64_t>* opt_out_target_vb0_keys = nullptr,
        const uint64_t* opt_pixel_asset_hashes = nullptr);

    uint64_t locked_target_uid() const { return locked_target_uid_; }
    const std::unordered_set<uint64_t>& accumulated_target_ind_keys() const { return accum_target_ind_keys_; }
    const std::unordered_set<uint64_t>& accumulated_target_vb0_keys() const { return accum_target_vb0_keys_; }
    const std::unordered_set<uint64_t>& accumulated_target_ib_keys()  const { return accum_target_ib_keys_;  }
    const std::unordered_set<uint64_t>& accumulated_shared_ind_keys() const { return accum_shared_ind_keys_; }

private:
    uint64_t next_uid_seq_ = 1000001ull;
    uint64_t locked_target_uid_ = 0ull;
    uint32_t frame_idx_ = 0u;

    // Frame t-1 -> frame t exact O(1) transform provenance table: H_cur(t-1) -> raw_uid
    std::unordered_map<uint32_t, uint64_t> prev_hcur_to_uid_;
    // Stationary dual-mat occlusion recovery: (h_cur, pos_xyz) -> raw_uid
    std::unordered_map<uint64_t, uint64_t> static_dual_to_uid_;
    // Exclusive single-draw occlusion recovery: stable_draw_key -> raw_uid
    std::unordered_map<uint64_t, uint64_t> single_draw_to_uid_;
    // Permanent Level-2 rigid bone-socket parent: child_raw_uid -> parent_raw_uid
    std::unordered_map<uint64_t, uint64_t> socket_parent_;
    // UIDs observed on birth without any multi-part parent within 35 cm (prevents passing-NPC false attachment)
    std::unordered_set<uint64_t> independent_uids_;

    // Accumulated across all resolved frames for clean Pass-2 hiding
    std::unordered_set<uint64_t> accum_target_ind_keys_;
    std::unordered_set<uint64_t> accum_target_vb0_keys_;
    std::unordered_set<uint64_t> accum_target_ib_keys_;
    std::unordered_set<uint64_t> accum_shared_ind_keys_;
};
