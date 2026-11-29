// smrast_dispatch.h — SPIR-V Shader Semantic Analysis & Correctness-First Dual-Pipeline Dispatch
#pragma once

#include <cstdint>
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
    bool allow_sp_bpeel       = true;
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
SmDispatchDecision sm_evaluate_draw_dispatch(const SmDrawDispatchInput& in,
                                             SmRasterPathMode mode);

const char* sm_raster_path_mode_name(SmRasterPathMode mode);
const char* sm_fallback_reason_name(SmDispatchFallbackReason reason);
