#pragma once

#include <cstdint>
#include "smrast_flags.h"
#include "smrast_config.h"

// ============================================================================
// SMRast-VK Pure Batch-Planning & Geometry/Ring Helpers (GPU-Free, Unit-Testable)
//
// Separates the pure decision phase of `sm_flush_one_batch` and core ring /
// tile-grid calculations from Vulkan command-buffer recording. Zero Vulkan
// runtime dependencies so every branch can be exhaustively verified on CPU
// under ASan/UBSan in CI.
// ============================================================================

struct SmTileGrid {
    uint32_t tiles_x = 0;
    uint32_t tiles_y = 0;
    uint32_t num_tiles = 0;
};

// Compute 2D tile grid dimensions (default 16x16 tiles) with safe zero handling.
constexpr SmTileGrid sm_compute_tile_grid(uint32_t width, uint32_t height, uint32_t tile_size = 16u) {
    if (width == 0u || height == 0u || tile_size == 0u) return {0u, 0u, 0u};
    const uint32_t tx = (width  + tile_size - 1u) / tile_size;
    const uint32_t ty = (height + tile_size - 1u) / tile_size;
    return {tx, ty, tx * ty};
}

// Allocate `count` contiguous slots from a circular ring of capacity `capacity`.
// Wraps cleanly to 0 if [cursor, cursor+count) would straddle the ring boundary.
// Returns UINT32_MAX if count == 0 or count > capacity.
uint32_t sm_ring_alloc_slots(uint32_t& cursor, uint32_t count, uint32_t capacity);

// Aligned byte-offset ring allocator (returns UINT64_MAX on invalid/oversized request).
uint64_t sm_ring_alloc_bytes(uint64_t& cursor, uint64_t size, uint64_t align, uint64_t capacity);

// Clamp desired VisBuf layer count to fit inside vis_cap_px for a WxH target.
uint32_t sm_clamp_kdp_to_vis_budget(uint32_t desired_k, uint32_t width, uint32_t height, uint64_t vis_cap_px);

// Check whether two draw batches have compatible Fine rasterizer state for merging.
constexpr bool sm_fine_state_compatible(uint32_t fine_rflags_a, uint32_t fine_rflags2_a,
                                        float min_db_a, float max_db_a,
                                        uint32_t fine_rflags_b, uint32_t fine_rflags2_b,
                                        float min_db_b, float max_db_b) {
    return ((fine_rflags_a & SM_RFLAG_FINE_KEY_MASK) == (fine_rflags_b & SM_RFLAG_FINE_KEY_MASK)) &&
           (fine_rflags2_a == fine_rflags2_b) &&
           (min_db_a == min_db_b) &&
           (max_db_a == max_db_b);
}

// Vulkan §25.4: {1,1} + {KEEP(0), KEEP(0)} is an identity 1x1 shading rate (attached by DXVK
// to every graphics pipeline) and must NOT trigger Wave-A2 VRS lowering.
constexpr bool sm_is_nontrivial_vrs(uint32_t width, uint32_t height, uint32_t comb0, uint32_t comb1) {
    const uint32_t w = (width < 1u) ? 1u : ((width > 4u) ? 4u : width);
    const uint32_t h = (height < 1u) ? 1u : ((height > 4u) ? 4u : height);
    return w > 1u || h > 1u || comb0 != 0u || comb1 != 0u;
}

// Indirect draw batches have unknown GPU-side vertex/triangle counts at CPU record time.
// Cap cross-material coalescing (NaniteMultiFS / depth-only MegaBatch / blend pool) below
// SM_MEGA_MAX_DRAWS so many heterogeneous indirect draws cannot exceed one slot's fixed
// clip_vert/tri_setup budget and get silently clamped to tv=0/tt=0 by indirect_prep/FusedIP.
static constexpr uint32_t SM_MAX_INDIRECT_COALESCED_DRAWS = 256u;
constexpr uint32_t sm_max_coalesced_draws(bool any_indirect, uint32_t direct_max_k) {
    return any_indirect
        ? ((direct_max_k < SM_MAX_INDIRECT_COALESCED_DRAWS) ? direct_max_k : SM_MAX_INDIRECT_COALESCED_DRAWS)
        : direct_max_k;
}

// Input snapshot to the pure batch-flush decision planner.
struct SmBatchPlanInput {
    uint32_t draw_count = 0;
    uint32_t first_draw_tris = 0;
    uint32_t accum_tris = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t tx = 0;
    uint32_t ty = 0;
    uint32_t cap_active_tiles = 0;
    uint64_t vis_cap_px = 0;

    uint32_t fine_rflags = 0;
    uint32_t fine_rflags2 = 0;
    uint32_t stn_flags = 0;
    uint32_t pers_mask = 0x0Bu;

    bool is_reference_path = false;
    bool is_indirect = false;
    bool is_occ_direct = false;
    bool is_blend_peel = false;
    bool fs_has_discard = false;
    bool batch_has_fs = false;
    bool eff_stest = false;
    bool eff_dwrite = false;
    bool has_depth_img = false;
    bool depth_img_stride_ok = true;
    bool can_use_hiz = false;
    bool can_fuse_dep = false;
};

// Pure decision output produced by sm_plan_one_batch().
struct SmBatchPlanDecision {
    bool     pers_mega = false;
    bool     pers_fine = false;
    bool     pers_fs = false;
    bool     pers_dh = false;
    bool     is_single_small = false;
    bool     use_mega_pipe = false;
    uint32_t fine_dop = 0;
    bool     direct_depth_only = false;
    bool     should_sort_vs = false;
    bool     batch_early_stn = false;
    bool     batch_compact_stn = false;
    bool     equal_disc_1lay = false;
    bool     m5_dop_ok = false;
    bool     use_mode4_ordered = false;
    uint32_t fuse_bits = 0u;
};

// Pure, side-effect-free decision phase for sm_flush_one_batch.
SmBatchPlanDecision sm_plan_one_batch(const SmBatchPlanInput& in, const SmConfig& cfg);

// Pure draw raster-flag builder (extracted from sm_execute_draw_core for CPU unit testing).
enum class SmDepthBiasReprKind : uint8_t {
    LEAST_REP_FORMAT = 0, // VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT
    FORCE_UNORM      = 1, // VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT
    FLOAT            = 2, // VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT
};

enum class SmDepthFormatKind : uint8_t {
    UNORM24 = 0, // D24_UNORM_S8 / X8_D24_UNORM (default 24-bit unorm)
    UNORM16 = 1, // D16_UNORM / D16_UNORM_S8_UINT
    FLOAT32 = 2, // D32_SFLOAT / D32_SFLOAT_S8_UINT
};

struct SmDrawFlagInput {
    bool cull_back             = false;
    bool cull_front            = false;
    bool front_cw              = false;
    bool depth_test            = false;
    bool needs_stencil_dfail   = false;
    bool has_depth_img         = false;
    uint32_t depth_op          = 0u; // SmCompareOp 0..7
    uint32_t bin_topo_code     = 0u; // 0..15 (bits 0..2 in rflags, bit 3 in bin rflags2)
    bool depth_clip            = true;
    bool depth_bias_active     = false;
    SmDepthBiasReprKind dbias_repr = SmDepthBiasReprKind::LEAST_REP_FORMAT;
    SmDepthFormatKind   depth_fmt  = SmDepthFormatKind::UNORM24;
    bool use_prebin_hiz        = false;
    bool vs_writes_point_size  = false;
    bool direct_2d             = false;
    bool depth_bounds_en       = false;
    uint32_t pass_msaa         = 1u;
    bool pass_msaa_2x          = false;

    // Bin/Fine extended flags2 inputs
    bool last_provoking_vertex = false;
    bool indexed               = false;
    bool prim_restart          = false;
    bool vs_writes_clip_dist   = false;
    uint32_t vs_clip_count     = 0u;
    bool vs_writes_cull_dist   = false;
    uint32_t vs_cull_count     = 0u;
    bool use_late_z            = false;
    bool use_mode4             = false;
    bool poly_non_fill         = false;
    bool poly_is_line          = false; // true=LINE, false=POINT when poly_non_fill
    bool gs_or_mesh_prim_id    = false;
    bool is_line_draw          = false;
    uint32_t line_mode         = 0u;
    bool line_stipple_en       = false;
    uint32_t cons_pad          = 0u;
};

struct SmDrawFlagOutput {
    uint32_t rflags       = 0u;
    uint32_t rflags2      = 0u;
    uint32_t fine_rflags2 = 0u;
};

SmDrawFlagOutput sm_build_draw_flags(const SmDrawFlagInput& in);
