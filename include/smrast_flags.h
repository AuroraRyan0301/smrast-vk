#pragma once

#include <cstdint>

// ============================================================================
// SMRast-VK Named Rasterizer Bitflags & GPU Shader Protocol Constants
//
// Single source of truth for bitmasks shared between the CPU ICD
// (smrast_icd / smrast_batch / smrast_cmdbuf / smrast_hopper_*) and GPU
// compute shaders (smrast_bin.comp, smrast_fine.comp, smrast_depth_only.comp,
// and lowered FS/VS shaders).
// ============================================================================

// ----------------------------------------------------------------------------
// 1. Depth Compare Operations (exact match to Vulkan VkCompareOp 0..7)
// ----------------------------------------------------------------------------
enum SmCompareOp : uint32_t {
    SM_CMP_NEVER            = 0u,
    SM_CMP_LESS             = 1u,
    SM_CMP_EQUAL            = 2u,
    SM_CMP_LESS_OR_EQUAL    = 3u,
    SM_CMP_GREATER          = 4u,
    SM_CMP_NOT_EQUAL        = 5u,
    SM_CMP_GREATER_OR_EQUAL = 6u,
    SM_CMP_ALWAYS           = 7u,
};

// ----------------------------------------------------------------------------
// 2. Shared Bin/Fine Primary Raster Flags (bin_rflags / fine_rflags / pc.flags)
// ----------------------------------------------------------------------------
constexpr uint32_t SM_RFLAG_CULL_BACK         = 1u << 0;   // 1u
constexpr uint32_t SM_RFLAG_CULL_FRONT        = 1u << 1;   // 2u
constexpr uint32_t SM_RFLAG_FRONT_CW          = 1u << 2;   // 4u
constexpr uint32_t SM_RFLAG_DEPTH_TEST        = 1u << 3;   // 8u
constexpr uint32_t SM_RFLAG_DEPTH_OP_SHIFT    = 4u;
constexpr uint32_t SM_RFLAG_DEPTH_OP_MASK     = 7u << SM_RFLAG_DEPTH_OP_SHIFT; // bits 4..6
constexpr uint32_t SM_RFLAG_TOPO_SHIFT        = 8u;
constexpr uint32_t SM_RFLAG_TOPO_MASK         = 7u << SM_RFLAG_TOPO_SHIFT;     // bits 8..10
constexpr uint32_t SM_RFLAG_NO_DEPTH_CLIP     = 1u << 11;  // 2048u  (depthClampEnable)
constexpr uint32_t SM_RFLAG_DEPTH_BIAS        = 1u << 12;  // 4096u
constexpr uint32_t SM_RFLAG_USE_PREBIN_HIZ    = 1u << 13;  // 8192u
constexpr uint32_t SM_RFLAG_HAS_POINT_SIZE    = 1u << 14;  // 16384u
constexpr uint32_t SM_RFLAG_DIRECT_2D         = 1u << 15;  // 32768u
constexpr uint32_t SM_RFLAG_SMALL_TRI_DIRECT  = 1u << 16;  // 65536u (also small_tri_coop in Bin)
constexpr uint32_t SM_RFLAG_LARGE_TILE_FAST   = 1u << 17;  // 131072u
constexpr uint32_t SM_RFLAG_DEPTH_BOUNDS_EN   = 1u << 18;  // 262144u
constexpr uint32_t SM_RFLAG_DBIAS_D32_FLOAT   = 1u << 19;  // 524288u  (D32_SFLOAT bias r = 2^(max_exp-23))
constexpr uint32_t SM_RFLAG_DBIAS_D16_UNORM   = 1u << 20;  // 1048576u (D16_UNORM bias r = 2^-16)
constexpr uint32_t SM_RFLAG_DBIAS_REP_FLOAT   = SM_RFLAG_DBIAS_D32_FLOAT | SM_RFLAG_DBIAS_D16_UNORM; // 1572864u (r = 1.0)
// Note: bits 21..27 + 30..31 carry legacy non-Mega-Bin g_draw_id12 (9 bits); MSAA occupies bits 28..29.
constexpr uint32_t SM_RFLAG_MSAA_PACKED       = 1u << 28;  // 0x10000000u (spatial-packed 2x/4x MSAA)
constexpr uint32_t SM_RFLAG_MSAA_2X           = 1u << 29;  // 0x20000000u (2x MSAA sub-mode)
constexpr uint32_t SM_RFLAG_MSAA_2X_PACKED    = SM_RFLAG_MSAA_PACKED | SM_RFLAG_MSAA_2X; // 0x30000000u

// Subset of fine_rflags that determines Fine/Batch merge compatibility
constexpr uint32_t SM_RFLAG_FINE_KEY_MASK =
    SM_RFLAG_DEPTH_TEST |
    SM_RFLAG_DEPTH_OP_MASK |
    SM_RFLAG_USE_PREBIN_HIZ |
    SM_RFLAG_DIRECT_2D |
    SM_RFLAG_SMALL_TRI_DIRECT |
    SM_RFLAG_DEPTH_BOUNDS_EN |
    SM_RFLAG_MSAA_PACKED;

// ----------------------------------------------------------------------------
// 3. Bin Secondary Flags (bin_rflags2 / smrast_bin.comp pc.flags2)
// ----------------------------------------------------------------------------
constexpr uint32_t SM_BIN_F2_LAST_PV           = 1u << 0;   // 1u
constexpr uint32_t SM_BIN_F2_PRIM_RESTART      = 1u << 1;   // 2u
constexpr uint32_t SM_BIN_F2_NO_CURAST_BYPASS  = 1u << 2;   // 4u  (peel/Mode4/stencil: force all tris into tile_bins)
constexpr uint32_t SM_BIN_F2_HAS_CLIP_DIST     = 1u << 3;   // 8u
constexpr uint32_t SM_BIN_F2_HAS_CULL_DIST     = 1u << 4;   // 16u
constexpr uint32_t SM_BIN_F2_CLIP_CNT_SHIFT    = 5u;        // bits 5..7  (count - 1)
constexpr uint32_t SM_BIN_F2_CULL_CNT_SHIFT    = 8u;        // bits 8..10 (count - 1)
constexpr uint32_t SM_BIN_F2_DEPTH_BOUNDS_EN   = 1u << 11;  // 2048u
constexpr uint32_t SM_BIN_F2_LATE_Z            = 1u << 12;  // 4096u
constexpr uint32_t SM_BIN_F2_POLY_LINE         = 1u << 13;  // 8192u  (also mat_pack in Mega-Bin)
constexpr uint32_t SM_BIN_F2_POLY_POINT        = 1u << 14;  // 16384u
constexpr uint32_t SM_BIN_F2_PERSISTENT_WS     = 1u << 15;  // 32768u
constexpr uint32_t SM_BIN_F2_UNIFORM_STATE     = 1u << 16;  // 65536u
constexpr uint32_t SM_BIN_F2_GS_PRIM_ID        = 1u << 17;  // 131072u
constexpr uint32_t SM_BIN_F2_TOPO_BIT3         = 1u << 18;  // 262144u
constexpr uint32_t SM_BIN_F2_LINE_MODE_SHIFT   = 19u;       // bits 19..20
constexpr uint32_t SM_BIN_F2_LINE_STIPPLE_EN   = 1u << 21;  // 2097152u
constexpr uint32_t SM_BIN_F2_DEPTH_FMT_SHIFT   = 22u;       // bits 22..23 (0=F32, 1=UNORM24, 2=UNORM16)
constexpr uint32_t SM_BIN_F2_DEPTH_FMT_MASK    = 3u << SM_BIN_F2_DEPTH_FMT_SHIFT;
constexpr uint32_t SM_BIN_F2_DIRECT_DEPTH_ONLY = 1u << 24;  // 16777216u
constexpr uint32_t SM_BIN_F2_TRISETUP_ONLY     = 1u << 25;  // 33554432u (cluster TriSetup-only)
constexpr uint32_t SM_BIN_F2_CONS_PAD_SHIFT    = 27u;       // bits 27..28
constexpr uint32_t SM_BIN_F2_LAYER_FROM_ATTR   = 1u << 30;  // 0x40000000u (pass-through gl_Layer GS bypass: min_db=lay_h|lc, max_db=loc|comp)

// ----------------------------------------------------------------------------
// 4. Fine Secondary Flags (fine_rflags2 / smrast_fine.comp pc.flags2)
// ----------------------------------------------------------------------------
constexpr uint32_t SM_FINE_F2_LATE_Z              = 1u << 0;   // 1u          (late_z_no_early_reject)
constexpr uint32_t SM_FINE_F2_BLEND_ORDER         = 1u << 1;   // 2u          (ascending tid blend order)
constexpr uint32_t SM_FINE_F2_PERSISTENT_WS       = 1u << 2;   // 4u          (persistent work-stealing)
constexpr uint32_t SM_FINE_F2_WS_CURSOR_SHIFT     = 3u;        // bits 3..10  (cursor slot - SM_DC_WS_BASE)
constexpr uint32_t SM_FINE_F2_DIRECT_DEPTH_WRITE  = 1u << 11;  // 2048u       (inline depth write / m5 split / zsort)
constexpr uint32_t SM_FINE_F2_DIRECT_HIZ_WRITE    = 1u << 12;  // 4096u       (inline Hi-Z tighten / m5 split)
constexpr uint32_t SM_FINE_F2_SP_K_SHIFT          = 13u;       // bits 13..15 (single-pass K layer count)
constexpr uint32_t SM_FINE_F2_NANITE_CLASSIFY     = 1u << 16;  // 65536u      (Nanite 128-mat classify)
constexpr uint32_t SM_FINE_F2_NANITE_PER_LAYER    = 1u << 17;  // 131072u     (per-layer Nanite classify)
constexpr uint32_t SM_FINE_F2_SP_OVF_EMIT         = 1u << 18;  // 0x00040000u (emit sparse overflow tile list)
constexpr uint32_t SM_FINE_F2_SP_CONT_ROUND       = 1u << 19;  // 0x00080000u (sparse overflow continuation round)
constexpr uint32_t SM_FINE_F2_SP_OVF_SEL_SHIFT    = 20u;       // bits 20..22 (overflow round selector bits 0..2)
constexpr uint32_t SM_FINE_F2_SP_FINAL_ROUND      = 1u << 23;  // 0x00800000u (final overflow round)
constexpr uint32_t SM_FINE_F2_SP_OVF_SEL_BIT3     = 1u << 24;  // 0x01000000u (overflow round selector bit 3)
constexpr uint32_t SM_FINE_F2_SP_DEPTH_ATOMIC     = 1u << 25;  // 0x02000000u (atomic depth continuation / adep)
constexpr uint32_t SM_FINE_F2_RO_PAINTER_OCC_ONE  = 1u << 26;  // 0x04000000u (ro_painter in mode 0 / occ_single_q in mode 7)
constexpr uint32_t SM_FINE_F2_ZVIS_ONLY           = 1u << 27;  // 0x08000000u (Hopper zvis fast-path bit)
constexpr uint32_t SM_FINE_F2_OCC_MULTI_Q         = 1u << 27;  // 0x08000000u (mode 7 only: CTA-local SMEM reduction for K<=512 queries)
constexpr uint32_t SM_FINE_F2_OCC_NQ_SHIFT        = 16u;       // bits 16..25 (mode 7 only: query draw count K, 1..512)
constexpr uint32_t SM_FINE_F2_OCC_FIELD_MASK      = 0x0FFF0000u;
constexpr uint32_t SM_FINE_F2_HOPPER_ZVIS_ADEP    = SM_FINE_F2_ZVIS_ONLY | SM_FINE_F2_SP_DEPTH_ATOMIC; // 0x0A000000u
constexpr uint32_t SM_FINE_F2_DEPTH_FMT_SHIFT     = 28u;       // bits 28..29 (0=F32, 1=UNORM24, 2=UNORM16)
constexpr uint32_t SM_FINE_F2_DEPTH_FMT_MASK      = 3u << SM_FINE_F2_DEPTH_FMT_SHIFT;

// ----------------------------------------------------------------------------
// 5. Fine Peel Mode Values (smrast_fine.comp pc.peel_mode)
// ----------------------------------------------------------------------------
enum SmFinePeelMode : uint32_t {
    SM_FINE_PEEL_NORMAL       = 0u,
    SM_FINE_PEEL_ITER0        = 1u,
    SM_FINE_PEEL_ITERN        = 2u,
    SM_FINE_PEEL_CLEANUP      = 3u,
    SM_FINE_PEEL_SP_DISCARD   = 4u,
    SM_FINE_PEEL_SP_BLEND     = 5u,
    SM_FINE_PEEL_STENCIL_ONLY = 6u,
    SM_FINE_PEEL_OCC_DIRECT   = 7u,
};

// ----------------------------------------------------------------------------
// 6. Clear Mask Bits (SmClearUBO::clear_mask)
// ----------------------------------------------------------------------------
constexpr uint32_t SM_CLEAR_RT_BIT(uint32_t i) { return 1u << i; }
constexpr uint32_t SM_CLEAR_DEPTH_BIT   = 1u << 8;
constexpr uint32_t SM_CLEAR_VIS_BIT     = 1u << 9;
constexpr uint32_t SM_CLEAR_STENCIL_BIT = 1u << 10;

// ----------------------------------------------------------------------------
// 7. Inline Extraction & Predicate Helpers
// ----------------------------------------------------------------------------
constexpr uint32_t sm_rflag_depth_op(uint32_t rflags) {
    return (rflags >> SM_RFLAG_DEPTH_OP_SHIFT) & 7u;
}

constexpr uint32_t sm_rflag_encode_depth_op(uint32_t dop) {
    return (dop & 7u) << SM_RFLAG_DEPTH_OP_SHIFT;
}

constexpr uint32_t sm_rflag_encode_topo(uint32_t topo_code) {
    return (topo_code & 7u) << SM_RFLAG_TOPO_SHIFT;
}

constexpr bool sm_rflag_has_depth_test(uint32_t rflags) {
    return (rflags & SM_RFLAG_DEPTH_TEST) != 0u;
}

constexpr bool sm_rflag_has_depth_bounds(uint32_t rflags) {
    return (rflags & SM_RFLAG_DEPTH_BOUNDS_EN) != 0u;
}

constexpr bool sm_rflag_has_direct_2d(uint32_t rflags) {
    return (rflags & SM_RFLAG_DIRECT_2D) != 0u;
}

constexpr bool sm_rflag_has_msaa(uint32_t rflags) {
    return (rflags & SM_RFLAG_MSAA_PACKED) != 0u;
}

constexpr bool sm_rflag_is_msaa_2x(uint32_t rflags) {
    return (rflags & SM_RFLAG_MSAA_2X_PACKED) == SM_RFLAG_MSAA_2X_PACKED;
}
constexpr bool sm_needs_unorm_depth_eq(uint32_t rflags, uint32_t fine_rflags2) {
    if ((fine_rflags2 & SM_FINE_F2_DEPTH_FMT_MASK) == 0u || (rflags & SM_RFLAG_DEPTH_TEST) == 0u) return false;
    const uint32_t dop = sm_rflag_depth_op(rflags);
    return dop == SM_CMP_EQUAL || dop == SM_CMP_NOT_EQUAL;
}

constexpr bool sm_fine_f2_is_late_z(uint32_t fine_rflags2) {
    return (fine_rflags2 & SM_FINE_F2_LATE_Z) != 0u;
}

// Monotonic depth comparison ops (LESS, LEQUAL, GREATER, GEQUAL) where
// Early-Z, Hi-Z, and depth-ordered Top-K peeling are valid.
constexpr bool sm_dop_is_ordered(uint32_t dop) {
    return dop == SM_CMP_LESS || dop == SM_CMP_LESS_OR_EQUAL ||
           dop == SM_CMP_GREATER || dop == SM_CMP_GREATER_OR_EQUAL;
}

// Strict inequality depth ops (LESS, GREATER).
constexpr bool sm_dop_is_strict(uint32_t dop) {
    return dop == SM_CMP_LESS || dop == SM_CMP_GREATER;
}

constexpr bool sm_dop_is_equal(uint32_t dop) {
    return dop == SM_CMP_EQUAL;
}

constexpr bool sm_dop_is_always(uint32_t dop) {
    return dop == SM_CMP_ALWAYS;
}

// True when Fine does not perform Early-Z rejection (depth test off, late-Z, or ALWAYS).
constexpr bool sm_fine_is_painter_only(uint32_t fine_rflags, uint32_t fine_rflags2) {
    return !sm_rflag_has_depth_test(fine_rflags) ||
           sm_fine_f2_is_late_z(fine_rflags2) ||
           sm_dop_is_always(sm_rflag_depth_op(fine_rflags));
}

// Build persistent work-stealing cursor bits for fine_rflags2.
constexpr uint32_t sm_fine_ws_flags2(bool persistent, uint32_t cursor_slot, uint32_t ws_base) {
    return persistent ? (SM_FINE_F2_PERSISTENT_WS | ((cursor_slot - ws_base) << SM_FINE_F2_WS_CURSOR_SHIFT)) : 0u;
}

// Build direct depth + optional Hi-Z fuse bits for fine_rflags2.
constexpr uint32_t sm_fine_fuse_depth_bits(bool can_fuse_dep, bool can_use_hiz) {
    return can_fuse_dep ? (SM_FINE_F2_DIRECT_DEPTH_WRITE | (can_use_hiz ? SM_FINE_F2_DIRECT_HIZ_WRITE : 0u)) : 0u;
}

// Compile-time invariants locking bit values to shader push-constant ABI
static_assert(SM_RFLAG_DEPTH_TEST == 8u, "SM_RFLAG_DEPTH_TEST ABI mismatch");
static_assert(SM_RFLAG_DIRECT_2D == 32768u, "SM_RFLAG_DIRECT_2D ABI mismatch");
static_assert(SM_RFLAG_SMALL_TRI_DIRECT == 65536u, "SM_RFLAG_SMALL_TRI_DIRECT ABI mismatch");
static_assert(SM_RFLAG_DEPTH_BOUNDS_EN == 262144u, "SM_RFLAG_DEPTH_BOUNDS_EN ABI mismatch");
static_assert(SM_RFLAG_FINE_KEY_MASK == (8u | (7u << 4u) | 8192u | 32768u | 65536u | 262144u | 0x10000000u),
              "SM_RFLAG_FINE_KEY_MASK ABI mismatch");
static_assert(SM_FINE_F2_LATE_Z == 1u, "SM_FINE_F2_LATE_Z ABI mismatch");
static_assert(SM_FINE_F2_DIRECT_DEPTH_WRITE == 2048u, "SM_FINE_F2_DIRECT_DEPTH_WRITE ABI mismatch");
static_assert(SM_FINE_F2_DIRECT_HIZ_WRITE == 4096u, "SM_FINE_F2_DIRECT_HIZ_WRITE ABI mismatch");
static_assert(SM_FINE_F2_NANITE_CLASSIFY == 65536u, "SM_FINE_F2_NANITE_CLASSIFY ABI mismatch");
static_assert(SM_FINE_F2_NANITE_PER_LAYER == 131072u, "SM_FINE_F2_NANITE_PER_LAYER ABI mismatch");
static_assert(SM_FINE_F2_SP_OVF_EMIT == 0x00040000u, "SM_FINE_F2_SP_OVF_EMIT ABI mismatch");
static_assert(SM_FINE_F2_SP_CONT_ROUND == 0x00080000u, "SM_FINE_F2_SP_CONT_ROUND ABI mismatch");
static_assert(SM_FINE_F2_HOPPER_ZVIS_ADEP == 0x0A000000u, "SM_FINE_F2_HOPPER_ZVIS_ADEP ABI mismatch");
