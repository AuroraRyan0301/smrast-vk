// frag_lower_internal.h — Shared context for fragment shader SPIR-V -> compute lowering stages
#pragma once

#include "smrast_spirv_lower_internal.h"
#include "smrast/spirv/glsl_rewriter.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct SmFusedVsQuadInput {
    const std::vector<uint32_t>* vs_spv = nullptr;
    const SmVertexInputState*    vtx_in = nullptr;
    bool                         enable_direct_storage = false;
};

struct SmMode5LowerInput {
    const std::vector<SmBindlessSlot>* pinned_bl_slots = nullptr;
    bool                               pinned_batched_push = false;
    const SmDynUboDesc*                pinned_dyn_ubo = nullptr;
    uint32_t                           target_mode = 5u; // 2u = dedicated Mode-2 Quad, 4u = dedicated Mode-4, 5u = dedicated Mode-5
};

namespace smrast::spirv {

struct FragLowerCtx {
    // Caller inputs / outputs (references valid for duration of sm_lower_fragment_spirv_impl)
    const std::vector<uint32_t>& in_spv;
    uint32_t                     sm_set_idx;
    const SmFsCompileHints&      hints;
    std::vector<uint32_t>&       out_comp_spv;
    std::string&                 err;
    bool*                        out_fs_uses_push = nullptr;
    bool*                        out_fs_has_discard = nullptr;
    bool*                        out_fs_writes_depth = nullptr;
    const std::vector<SmDynUboDesc>* dyn_ubos = nullptr;
    bool*                        out_fs_batched_push_ok = nullptr;
    SmDynUboDesc*                out_batched_dyn_ubo = nullptr;
    uint32_t*                    out_stride_vec4 = nullptr;
    bool                         enable_bindless = false;
    SmFsBindlessMeta*            out_bindless = nullptr;
    bool*                        out_uses_flat_or_primid = nullptr;
    const SmFusedVsQuadInput*    fused_vs = nullptr;
    SmFusedVsQuadMeta*           out_fused_meta = nullptr;
    const SmMode5LowerInput*     m5_in = nullptr;

    // Mode flags
    bool is_fused_vsfs = false;
    bool is_mode2_only = false;
    bool is_mode4_only = false;
    bool is_mode5_only = false;
    bool is_ded_mode = false;
    bool m5_was_sliced = false;
    std::vector<uint32_t> m5_sliced_spv;

    // Reflected / rewritten shader state
    std::string glsl;
    std::vector<ReflectedIO> inputs;
    std::vector<ReflectedIO> outputs;
    ReflectedBlock push_blk{};
    ReflectedBlock dyn_ubo_blk{};
    std::vector<ReflectedBlock> all_ubos;
    uint32_t used_sets = 0u;
    std::vector<uint64_t> fs_bindings;
    std::string user_exts;
    std::string body;
    SmSpirvBuiltins fs_bi{};
    bool reads_clip_dist = false;
    bool reads_cull_dist = false;
    bool uses_frag_depth = false;
    uint32_t fs_req_stride = 2u;

    // Fused VS+FS quad state
    std::string vs_user_exts;
    std::string vs_body;
    std::vector<ReflectedIO> vs_inputs;
    std::vector<ReflectedIO> vs_outputs;
    SmFusedVsQuadMeta fmeta{};
    uint32_t fused_stride = 2u;
    uint32_t fused_vs_clip_cnt = 0u;
    bool fused_shared_push = false;
    uint32_t fused_push_base_off = 0u;
    uint32_t fused_push_words = 0u;
    std::string vs_push_init_code;

    // Resource / bindless state
    bool has_discard = false;
    std::string push_init_code;
    std::string dyn_ubo_init_code;
    std::string bindless_ubo_init_code;
    bool allow_bpush = false;
    std::string push_inst_name;
    bool batched_push = false;
    bool use_nonuniform_ext = false;
    bool use_bindless_set = false;
    bool use_bindless_bda = false;
    bool use_bl_img3d = false;
    bool use_bl_cube = false;
    bool use_bl_cubearr = false;
    bool use_bl_uimg3d = false;
    bool use_bl_uimg2d = false;
    bool use_bl_img2darr = false;
    bool use_bl_tbuf_k[3] = {false, false, false};
    uint32_t bl_res_cnt = 0u;
    uint32_t bl_ubo_cnt = 0u;
    std::vector<SmBindlessSlot> bl_slots;
    const std::vector<SmBindlessSlot>* pinned_bl = nullptr;
    bool batched_dyn_ubo = false;
    bool allow_dyn_ubo = false;
    bool uses_subpass_input = false;

    // Semantics & eligibility flags
    SmShaderSemantics fs_sem{};
    bool fs_has_side_effects = false;
    bool early_any_blend = false;
    std::vector<int> bacc_rts;
    bool fs_needs_quad_helpers = false;
    bool is_wave_a2_shader = false;
    bool can_general_m4 = false;
    bool enable_m4 = false;
    bool m4_comm_attachless = false;
    bool mode5_eligible = false;
    bool enable_m5 = false;

    // Header-computed flags consumed by shade / mode emitters
    std::ostringstream ss;
    bool need_qvb_bda = false;
    bool enable_pstats_bda = false;
    bool fs_direct_rt0_en = false;
    bool need_any_blend = false;
    bool need_any_rmw = false;
    bool need_dyn_fmt = false;
    bool need_srgb = false;
    bool need_r11g11b10 = false;
    bool need_logic_op = false;
    bool uses_flat_or_primid = false;
    bool kDiscardRet = false;
    bool trivial_fdepth_io = false;
    uint32_t tf_off = 1u;
    uint32_t tf_comp = 0u;
    bool tf_nopersp = false;
    bool kNoTrivialFd = false;
    bool sp_peel_capable = false;
    bool vsfs_can_dclr = false;
    const ReflectedIO* dual_src1 = nullptr;
    bool early_stencil = false;
    static constexpr const char* comps = "xyzw";

    bool prepare();
    void emit_header();
    bool sm_body_uses_ident(const std::string& id);
    void emit_rt_pack_write(int rt_i, int kfc, uint32_t kwm, const std::string& buf, const std::string& ind, bool f16_rn = false);
    void emit_rt_bacc_clamp(int kfc, const std::string& ind);
    void emit_rt_store(int rt_i, const ReflectedIO& io, bool reg_bacc_ctx, bool pf_sample1 = false);
    void emit_shade_body(const char* eff_tri_expr, bool is_quad_mode, bool is_full_cov, bool use_shared_q = false, bool in_m4 = false, bool quad_occ = false, bool in_m5 = false);
    bool emit_mode5();
    bool emit_quads(bool& out_done);
    bool emit_mode4();
    bool emit_opaque_main();
};

} // namespace smrast::spirv
