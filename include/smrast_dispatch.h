// smrast_dispatch.h — SPIR-V Shader Semantic Analysis & Correctness-First Dual-Pipeline Dispatch
#pragma once

#include "smrast_config.h"

#include <cstdint>
#include <cstdlib>
#include <vector>

enum class SmRasterPathMode : uint8_t {
    AUTO = 0,       // Correctness-first: Optimized when provably safe, Reference fallback otherwise
    REFERENCE = 1,  // Force strict draw-order preserving Reference Path (debug & differential testing)
    OPTIMIZED = 2,  // Force aggressive Optimized Path (benchmarking & differential comparison)
};

enum class SmDispatchFallbackReason : uint8_t {
    NONE = 0,
    FORCED_REFERENCE,
    FRAGMENT_SIDE_EFFECTS,
    FRAGMENT_INTERLOCK,
    ALPHA_BLENDING,
    COMPLEX_STENCIL,
    LOGIC_OP,
    FRAG_DEPTH_WRITE,
    DEPTH_UNORDERED,
    NON_FILL_OR_GEOM,
    OTHER_STATE,
};

// Static IR-level semantics extracted directly from the Fragment SPIR-V binary.
struct SmShaderSemantics {
    bool has_discard              = false; // OpKill / OpTerminateInvocation
    bool has_demote               = false; // OpDemoteToHelperInvocation
    bool writes_depth             = false; // BuiltIn FragDepth
    bool writes_sample_mask       = false; // BuiltIn SampleMask (output)
    bool has_storage_buffer_write = false; // OpStore to StorageBuffer / PhysicalStorageBuffer
    bool has_storage_image_write  = false; // OpImageWrite
    bool has_atomic_ops           = false; // OpAtomic*
    bool has_fragment_interlock   = false; // PixelInterlock* / OpBeginInvocationInterlockEXT
    bool has_early_fragment_tests = false; // ExecutionMode EarlyFragmentTests
    bool has_post_depth_coverage  = false; // ExecutionMode PostDepthCoverage (4446)

    bool has_side_effects() const {
        return has_storage_buffer_write || has_storage_image_write ||
               has_atomic_ops || has_fragment_interlock;
    }
};

struct SmDrawDispatchInput {
    SmShaderSemantics fs_sem;
    bool has_fs               = false;
    bool any_blend            = false;
    bool logic_op_enable      = false;
    bool stencil_batch_ok     = true;
    bool needs_stencil_dfail  = false;
    bool depth_ordered_op     = false;
    bool equal_prepass_op     = false;
    bool batchable_blend      = false;
    bool batchable_m4         = false;
    bool use_late_z           = false;
    bool use_emit             = false;
    bool poly_non_fill        = false;
    bool do_xfb               = false;
    bool rast_discard         = false;
    bool occ_active           = false;
    bool cond_render_active   = false;
    bool is_indirect          = false;
    bool has_push_desc        = false;
    bool dyn_off_fit          = true;
    uint32_t topo_code        = 0;
    uint32_t total_tris       = 0;
    uint32_t max_batch_tris   = 65536u;
};

struct SmDispatchDecision {
    bool use_reference_path   = false;
    bool allow_mega_batch     = true;
    bool allow_hiz_cull       = true;
    bool allow_blend_peel     = true;
    bool allow_fused_quad     = true;
    bool allow_small_tri_coop = true;
    bool allow_persistent_ws  = true;
    SmDispatchFallbackReason reason = SmDispatchFallbackReason::NONE;
};

// O(N) SPIR-V binary word-stream semantic analyzer (no GLSL string heuristics).
SmShaderSemantics sm_analyze_fragment_spirv(const std::vector<uint32_t>& spv);

// Reads SMRAST_RASTER_PATH=auto|reference|optimized (cached).
SmRasterPathMode sm_get_raster_path_mode();

// Evaluates Correctness-First Dual-Pipeline dispatch policy for a draw call.
// Pure eligibility predicate for multi-slot concurrent attachmentless atomic-only Mesh Shader waves (SmMeshWave).
struct SmMeshWaveEligibilityInput {
    bool use_mesh = false;
    bool has_task = false;
    bool has_bda = false;
    bool has_mesh_prep = false;
    uint32_t num_slots = 1u;
    bool any_col_rt = false;
    bool eff_dwrite = false;
    bool eff_dtest = false;
    bool eff_stest = false;
    bool use_mode4 = false;
    bool use_mode5_single = false;
    bool m4_yslice_ok = false;
    bool m4_direct_ok = false;
    bool use_prim_bin = false;
    bool direct_2d = false;
    bool fused_quad = false;
    bool occ_active = false;
    bool pstats_active = false;
    bool pgen_active = false;
    bool mesh_pgen_active = false;
    bool eff_rast_discard = false;
    bool do_xfb = false;
    bool layered_stack_in_draw = false;
    bool cond_render_active = false;
    bool wave_a2_m4 = false;
    bool eff_dbias_float = false;
    bool uses_desc_buf = false;
    SmShaderSemantics fs_sem{};
};

// Pure bounds-checked packing helper for GPU-driven indirect striped Mega-Bin.
// Returns 0xFFFFFFFFu if ineligible; otherwise ((max_t << 8) | stripe_y).
static inline uint32_t sm_bin_ind_stripe_pack(uint32_t tx, uint32_t ty,
                                       uint32_t flags, uint32_t flags2,
                                       uint32_t cap_verts, uint32_t cap_tris,
                                       uint32_t extra_v_base, uint32_t extra_t_base,
                                       uint32_t max_tris_cap = 512u) {
    if ((flags & (65536u | 131072u)) != 0u) return 0xFFFFFFFFu;       // exclude small_coop / fused_quad
    if ((flags2 & (8u | 33554432u)) != 0u) return 0xFFFFFFFFu;        // exclude user clip_dist / cluster
    const uint64_t ntiles = (uint64_t)tx * (uint64_t)ty;
    if (ntiles < 1024ULL) return 0xFFFFFFFFu;
    uint32_t sy = (uint32_t)((ntiles + 255ULL) / 256ULL);
    if (sy > 32u) sy = 32u;
    if (sy <= 1u) return 0xFFFFFFFFu;
    if ((uint64_t)extra_v_base >= (uint64_t)cap_verts) return 0xFFFFFFFFu;
    if ((uint64_t)extra_t_base >= (uint64_t)cap_tris) return 0xFFFFFFFFu;
    const uint64_t max_t_v = ((uint64_t)cap_verts - (uint64_t)extra_v_base) / 32ULL;
    const uint64_t max_t_t = ((uint64_t)cap_tris  - (uint64_t)extra_t_base) / 16ULL;
    uint64_t max_t = (max_t_v < max_t_t) ? max_t_v : max_t_t;
    if ((flags2 & 8192u) != 0u) {
        if ((uint64_t)extra_t_base >= 0x00FFFFFFULL) return 0xFFFFFFFFu;
        const uint64_t max_t_mp = (0x00FFFFFFULL - (uint64_t)extra_t_base) / 16ULL;
        if (max_t_mp < max_t) max_t = max_t_mp;
    }
    const uint64_t hard_cap = (max_tris_cap < 4096u) ? (uint64_t)max_tris_cap : 4096ULL;
    if (max_t > hard_cap) max_t = hard_cap;
    if (max_t == 0ULL) return 0xFFFFFFFFu;
    return (((uint32_t)max_t) << 8u) | (sy & 0xFFu);
}

static inline bool sm_mesh_wave_draw_eligible(const SmMeshWaveEligibilityInput& in) {
    if (!in.use_mesh || in.has_task || !in.has_bda || !in.has_mesh_prep || in.num_slots < 2u)
        return false;
    if (in.any_col_rt || in.eff_dwrite || in.eff_dtest || in.eff_stest)
        return false;
    if (!in.fs_sem.has_atomic_ops || in.fs_sem.has_storage_buffer_write ||
        in.fs_sem.has_storage_image_write || in.fs_sem.has_fragment_interlock)
        return false;
    if (!in.use_mode4 || in.use_mode5_single || in.m4_yslice_ok || in.m4_direct_ok ||
        in.use_prim_bin || in.direct_2d || in.fused_quad)
        return false;
    if (in.occ_active || in.pstats_active || in.pgen_active || in.mesh_pgen_active ||
        in.eff_rast_discard || in.do_xfb || in.layered_stack_in_draw ||
        in.cond_render_active || in.wave_a2_m4 || in.eff_dbias_float || in.uses_desc_buf)
        return false;
    return true;
}

static inline SmDispatchDecision sm_evaluate_draw_dispatch_fast(const SmDrawDispatchInput& in,
                                                                SmRasterPathMode mode) {
    SmDispatchDecision d{};
    if (mode == SmRasterPathMode::REFERENCE) {
        d.use_reference_path   = true;
        d.allow_mega_batch     = false;
        d.allow_hiz_cull       = false;
        d.allow_blend_peel     = true;
        d.allow_fused_quad     = false;
        d.allow_small_tri_coop = false;
        d.allow_persistent_ws  = false;
        d.reason               = SmDispatchFallbackReason::FORCED_REFERENCE;
        return d;
    }
    // Opt 15.3 + 15.3b: Vulkan spec mandates early depth/stencil test BEFORE FS execution when EarlyFragmentTests is set.
    // For read-only EQUAL Z-prepass G-Buffer draws with EarlyFragmentTests and imageStore-only feedback (no SSBO write,
    // no atomics, no interlock, no discard/depth-write), batching via MegaBatch/NaniteMultiFS eliminates 500+ serial
    // 5-barrier single-draw flushes per frame (12.65 ms/f on AC Shadows) while preserving exact winning-pixel G-Buffer
    // and VT feedback semantics.
    if (mode == SmRasterPathMode::AUTO && in.has_fs && in.fs_sem.has_side_effects()) {
        const bool kNoSeEqualBatch = false;
        const bool se_equal_prepass_img_ok =
            (!kNoSeEqualBatch && in.equal_prepass_op &&
             in.fs_sem.has_early_fragment_tests && !in.fs_sem.has_fragment_interlock &&
             !in.fs_sem.has_storage_buffer_write && !in.fs_sem.has_atomic_ops &&
             !in.fs_sem.has_discard && !in.fs_sem.writes_depth &&
             in.topo_code <= 2u && !in.use_emit && !in.poly_non_fill &&
             !in.any_blend && !in.logic_op_enable &&
             in.stencil_batch_ok && !in.needs_stencil_dfail &&
             !in.do_xfb && !in.rast_discard && !in.occ_active && !in.cond_render_active &&
             (in.is_indirect || in.total_tris < in.max_batch_tris) &&
             in.dyn_off_fit && !in.has_push_desc);
        if (!se_equal_prepass_img_ok) {
            const bool se_m4_batch_ok = (in.batchable_m4 && !in.fs_sem.has_fragment_interlock &&
                                         !in.has_push_desc && in.dyn_off_fit);
            if (se_m4_batch_ok) {
                d.use_reference_path   = false;
                d.allow_mega_batch     = true;
                d.allow_hiz_cull       = in.fs_sem.has_early_fragment_tests && !in.fs_sem.writes_depth;
                d.allow_blend_peel     = true; // Strict-order Tile-SRAM Mode 4 batches SE draws in exact API order
                d.allow_fused_quad     = false;
                d.allow_small_tri_coop = false;
                d.allow_persistent_ws  = true;
                d.reason               = SmDispatchFallbackReason::NONE;
                return d;
            }
            d.use_reference_path   = true;
            d.allow_mega_batch     = false;
            d.allow_hiz_cull       = !in.fs_sem.has_fragment_interlock && in.fs_sem.has_early_fragment_tests;
            d.allow_blend_peel     = true; // Lossless Tile-SRAM Mode 4 handles side-effect shaders in exact draw order
            d.allow_fused_quad     = false;
            d.allow_small_tri_coop = false;
            d.allow_persistent_ws  = false;
            d.reason               = in.fs_sem.has_fragment_interlock
                                     ? SmDispatchFallbackReason::FRAGMENT_INTERLOCK
                                     : SmDispatchFallbackReason::FRAGMENT_SIDE_EFFECTS;
            return d;
        }
    }
    bool batch_safe = in.batchable_blend || in.batchable_m4 ||
                      (in.topo_code <= 2u && !in.use_emit && !in.poly_non_fill &&
                       !in.any_blend && !in.logic_op_enable &&
                       in.stencil_batch_ok && !in.needs_stencil_dfail &&
                       (in.depth_ordered_op || in.equal_prepass_op) && !in.do_xfb && !in.rast_discard &&
                       !in.fs_sem.writes_depth && !in.occ_active && !in.cond_render_active &&
                       (in.is_indirect || in.total_tris < in.max_batch_tris) &&
                       in.dyn_off_fit && !in.has_push_desc);
    d.allow_mega_batch     = batch_safe;
    d.allow_hiz_cull       = !in.fs_sem.writes_depth;
    d.allow_blend_peel     = true;
    d.allow_fused_quad     = true;
    d.allow_small_tri_coop = true;
    d.allow_persistent_ws  = true;
    if (!batch_safe) {
        d.use_reference_path = true;
        if (in.any_blend)                  d.reason = SmDispatchFallbackReason::ALPHA_BLENDING;
        else if (in.logic_op_enable)       d.reason = SmDispatchFallbackReason::LOGIC_OP;
        else if (!in.stencil_batch_ok || in.needs_stencil_dfail)
                                           d.reason = SmDispatchFallbackReason::COMPLEX_STENCIL;
        else if (in.fs_sem.writes_depth)   d.reason = SmDispatchFallbackReason::FRAG_DEPTH_WRITE;
        else if (!(in.depth_ordered_op || in.equal_prepass_op))
                                           d.reason = SmDispatchFallbackReason::DEPTH_UNORDERED;
        else if (in.use_emit || in.poly_non_fill || in.topo_code > 2u)
                                           d.reason = SmDispatchFallbackReason::NON_FILL_OR_GEOM;
        else                               d.reason = SmDispatchFallbackReason::OTHER_STATE;
    }
    return d;
}
SmDispatchDecision sm_evaluate_draw_dispatch(const SmDrawDispatchInput& in,
                                             SmRasterPathMode mode);

const char* sm_raster_path_mode_name(SmRasterPathMode mode);
const char* sm_fallback_reason_name(SmDispatchFallbackReason reason);
