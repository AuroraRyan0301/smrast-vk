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

// Compute effective single-pass overflow continuation round count for a given K-layer budget.
uint32_t sm_compute_sp_ovf_rounds(uint32_t sp_k, bool is_blend, const SmConfig& cfg);

// Clamp desired depth-peel layer count kDP to fit inside vis_cap_px for a WxH target.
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
    bool     use_sp_peel = false;
    uint32_t kdp_layers = 1u;
    uint32_t ovf_rounds = 0u;
    uint32_t fuse_bits = 0u;
};

// Pure, side-effect-free decision phase for sm_flush_one_batch.
SmBatchPlanDecision sm_plan_one_batch(const SmBatchPlanInput& in, const SmConfig& cfg);
