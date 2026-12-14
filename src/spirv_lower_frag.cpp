// spirv_lower_frag.cpp — Fragment Shader SPIR-V -> Compute Lowering (Modes 0..5, Fused VS+FS, Null-FS)
#include "smrast_spirv_lower_internal.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

struct SmFusedVsQuadInput {
    const std::vector<uint32_t>* vs_spv = nullptr;
    const SmVertexInputState*    vtx_in = nullptr;
    bool                         enable_direct_storage = false;
};

struct SmMode5LowerInput {
    const std::vector<SmBindlessSlot>* pinned_bl_slots = nullptr;
    bool                               pinned_batched_push = false;
    const SmDynUboDesc*                pinned_dyn_ubo = nullptr;
    uint32_t                           target_mode = 5u; // 4u = dedicated Mode-4, 5u = dedicated Mode-5
};

// Wave 2B-2: Exact In-Process SPIR-V Dead-Output Backward Slicing for Mode 5 Alpha-Test!
// Strips OpStore instructions targeting write-only color Output variables (keeping BuiltIn FragDepth,
// OpKill, OpDemoteToHelperInvocation, OpTerminateInvocation, and all control flow 100% intact),
// then runs spvtools::Optimizer (Inline + SSA + AggressiveDCE + DeadBranchElim) BEFORE SPIRV-Cross.
static bool sm_run_spv_dce_opt(const std::vector<uint32_t>& stripped, std::vector<uint32_t>& sliced) {
#if SM_HAS_SPV_OPT
    spvtools::Optimizer opt((stripped[1] >= 0x00010600u) ? SPV_ENV_VULKAN_1_3 : SPV_ENV_VULKAN_1_2);
    opt.SetMessageConsumer([](spv_message_level_t, const char*, const spv_position_t&, const char*) {});
    opt.RegisterPass(spvtools::CreateInlineExhaustivePass());
    opt.RegisterPass(spvtools::CreateEliminateDeadFunctionsPass());
    opt.RegisterPass(spvtools::CreateLocalAccessChainConvertPass());
    opt.RegisterPass(spvtools::CreateLocalSingleBlockLoadStoreElimPass());
    opt.RegisterPass(spvtools::CreateLocalSingleStoreElimPass());
    opt.RegisterPass(spvtools::CreateSSARewritePass());
    opt.RegisterPass(spvtools::CreateAggressiveDCEPass());
    opt.RegisterPass(spvtools::CreateDeadBranchElimPass());
    opt.RegisterPass(spvtools::CreateAggressiveDCEPass());
    spvtools::OptimizerOptions opt_opts;
    opt_opts.set_run_validator(false); // DXVK hoists OpSampledImage across blocks; spirv-opt handles it cleanly
    return opt.Run(stripped.data(), stripped.size(), &sliced, opt_opts) && sm_spirv_validate_stream(sliced);
#else
    (void)stripped; (void)sliced;
    return false;
#endif
}

static bool sm_slice_spirv_for_alpha_test(const std::vector<uint32_t>& in_spv,
                                          std::vector<uint32_t>& out_spv) {
#if SM_HAS_SPV_OPT
    std::vector<uint32_t> stripped = in_spv;
    uint32_t n_noped = sm_spirv_nop_color_output_stores(stripped, /*all_color_outputs=*/true, 0u, SM_MAX_MRT, /*require_kill_op=*/true);
    if (n_noped == 0u) return false;
    std::vector<uint32_t> sliced;
    if (!sm_run_spv_dce_opt(stripped, sliced)) return false;
    bool still_has_kill = false;
    for (size_t p = 5u; p < sliced.size(); ) {
        uint32_t w0 = sliced[p], wc = w0 >> 16, op = w0 & 0xFFFFu;
        if (wc == 0u || p + wc > sliced.size()) return false;
        if (op == 252u || op == 5380u || op == 4416u) { still_has_kill = true; break; }
        p += wc;
    }
    if (!still_has_kill) return false;
    if (sm_config().perf_diag) {
        fprintf(stderr, "[SmSliceM5] sliced %zu -> %zu words (noped=%u)\n", in_spv.size(), sliced.size(), n_noped);
    }
    out_spv.swap(sliced);
    return true;
#else
    (void)in_spv; (void)out_spv;
    return false;
#endif
}

static bool sm_slice_spirv_dead_mrt(const std::vector<uint32_t>& in_spv,
                                    const SmFsCompileHints& hints,
                                    std::vector<uint32_t>& out_spv) {
#if SM_HAS_SPV_OPT
    if (sm_config().no_dead_mrt_slice) return false;
    uint32_t active_mask = 0u;
    bool any_zero_wm = false;
    for (uint32_t r = 0u; r < SM_MAX_MRT; ++r) {
        if ((hints.write_mask[r] & 0xFu) != 0u) active_mask |= (1u << r);
        else any_zero_wm = true;
    }
    if (!any_zero_wm) return false;
    std::vector<uint32_t> stripped = in_spv;
    if (sm_spirv_nop_color_output_stores(stripped, /*all_color_outputs=*/false, active_mask, SM_MAX_MRT, /*require_kill_op=*/false) == 0u)
        return false;
    std::vector<uint32_t> sliced;
    if (!sm_run_spv_dce_opt(stripped, sliced)) return false;
    out_spv.swap(sliced);
    return true;
#else
    (void)in_spv; (void)hints; (void)out_spv;
    return false;
#endif
}

static bool sm_lower_fragment_spirv_impl(const std::vector<uint32_t>& in_spv,
                                         const VkSpecializationInfo*,
                                         uint32_t sm_set_idx,
                                         const SmFsCompileHints& hints,
                                         std::vector<uint32_t>& out_comp_spv,
                                         std::string& err,
                                         bool* out_fs_uses_push,
                                         bool* out_fs_has_discard,
                                         bool* out_fs_writes_depth,
                                         const std::vector<SmDynUboDesc>* dyn_ubos,
                                         bool* out_fs_batched_push_ok,
                                         SmDynUboDesc* out_batched_dyn_ubo,
                                         uint32_t* out_stride_vec4,
                                         bool enable_bindless,
                                         SmFsBindlessMeta* out_bindless,
                                         bool* out_uses_flat_or_primid,
                                         const SmFusedVsQuadInput* fused_vs,
                                         SmFusedVsQuadMeta* out_fused_meta,
                                         const SmMode5LowerInput* m5_in = nullptr) {
    SmCancelDisableGuard _cancel_guard;
    const bool is_fused_vsfs = (fused_vs != nullptr && fused_vs->vs_spv != nullptr && fused_vs->vtx_in != nullptr);
    const bool is_mode4_only = (m5_in != nullptr && !is_fused_vsfs && m5_in->target_mode == 4u);
    const bool is_mode5_only = (m5_in != nullptr && !is_fused_vsfs && m5_in->target_mode == 5u);
    const bool is_ded_mode   = (is_mode4_only || is_mode5_only);
    std::vector<uint32_t> m5_sliced_spv;
    bool m5_was_sliced = false;
    if (is_mode5_only) {
        m5_was_sliced = sm_slice_spirv_for_alpha_test(in_spv, m5_sliced_spv);
    } else {
        m5_was_sliced = sm_slice_spirv_dead_mrt(in_spv, hints, m5_sliced_spv);
    }
    const std::vector<uint32_t>& eff_in_spv = m5_was_sliced ? m5_sliced_spv : in_spv;
    std::string glsl;
    std::vector<ReflectedIO> inputs, outputs;
    ReflectedBlock push_blk, dyn_ubo_blk;
    std::vector<ReflectedBlock> all_ubos;
    uint32_t used_sets = 0u;
    std::vector<uint64_t> fs_bindings;
    if (!decompile_spirv(eff_in_spv, glsl, inputs, outputs, err, dyn_ubos, &push_blk, &dyn_ubo_blk,
                         enable_bindless ? &all_ubos : nullptr, &used_sets,
                         &fs_bindings, nullptr)) return false;

    std::string user_exts;
    std::string body = strip_version_and_stage_io(glsl, user_exts);
    const SmSpirvBuiltins fs_bi = sm_spirv_reflect_builtins(eff_in_spv);
    bool reads_clip_dist = fs_bi.uses_clip_distance;
    bool reads_cull_dist = fs_bi.uses_cull_distance;
    bool uses_frag_depth = fs_bi.uses_frag_depth;

    uint32_t fs_req_stride = 2u;
    if (reads_clip_dist || reads_cull_dist) {
        fs_req_stride = SM_VERT_STRIDE_VEC4;
    } else {
        uint32_t max_slot = 1u;
        for (const auto& io : inputs) {
            uint32_t elems = io.is_pervertex
                ? ((io.num_array_dims >= 2 && io.array_size > 0) ? io.array_size : std::max(1u, io.columns))
                : ((io.array_size > 0) ? io.array_size : std::max(1u, io.columns));
            for (uint32_t a = 0; a < elems; ++a) {
                uint32_t loc = io.location + a;
                if (loc < SM_MAX_VARYINGS) max_slot = std::max(max_slot, 2u + loc);
            }
        }
        fs_req_stride = std::min<uint32_t>(SM_VERT_STRIDE_VEC4, std::max<uint32_t>(2u, max_slot));
    }
    if (out_stride_vec4) *out_stride_vec4 = fs_req_stride;

    // v1.8 1-Dispatch Fused VS+FS Quad: decompile & validate VS with guaranteed 0 symbol/binding collisions!
    std::string vs_user_exts, vs_body;
    std::vector<ReflectedIO> vs_inputs, vs_outputs;
    SmFusedVsQuadMeta fmeta{};
    uint32_t fused_stride = fs_req_stride;
    if (is_fused_vsfs) {
        if (reads_clip_dist || reads_cull_dist || hints.alpha_to_one || hints.has_discard_rects ||
            hints.has_adv_blend || hints.has_wave_a2_m4 || hints.has_vrs) return false;
        if (fs_bi.uses_bary_coord || fs_bi.uses_fully_covered ||
            fs_bi.uses_shading_rate || fs_bi.uses_invocation_interlock) return false;
        if (!sm_spirv_vs_fused_quad_safe(*fused_vs->vs_spv)) return false;
        for (const auto& io : inputs)  if (io.basetype == SPVC_BASETYPE_STRUCT || io.is_pervertex) return false;
        for (const auto& io : outputs) if (io.basetype == SPVC_BASETYPE_STRUCT) return false;
        std::string vs_glsl;
        std::vector<uint64_t> vs_bindings;
        if (!decompile_spirv(*fused_vs->vs_spv, vs_glsl, vs_inputs, vs_outputs, err,
                             nullptr, nullptr, nullptr, nullptr, nullptr, &vs_bindings, "smv_")) return false;
        for (const auto& io : vs_inputs)  if (io.basetype == SPVC_BASETYPE_STRUCT || io.array_size > 0u) return false;
        for (const auto& io : vs_outputs) if (io.basetype == SPVC_BASETYPE_STRUCT) return false;
        // Reject overlapping push constants or overlapping (set, binding) between VS and FS
        const SmSpirvBuiltins fused_vs_bi = sm_spirv_reflect_builtins(*fused_vs->vs_spv);
        if (fs_bi.uses_push_constant && fused_vs_bi.uses_push_constant) return false;
        for (uint64_t vb : vs_bindings) {
            for (uint64_t fb : fs_bindings) {
                if (vb == fb) return false;
            }
        }
        vs_body = strip_version_and_stage_io(vs_glsl, vs_user_exts);
        if (fused_vs_bi.uses_point_size ||
            fused_vs_bi.uses_clip_distance ||
            fused_vs_bi.uses_cull_distance ||
            fused_vs_bi.uses_layer ||
            fused_vs_bi.uses_viewport_index) return false;
        // Map distinct vertex bindings used by VS inputs -> slots 0..1 (bail if > 2 VBs)
        for (const auto& io : vs_inputs) {
            uint32_t ncols = std::max(1u, io.columns);
            uint32_t loc_step = (io.basetype == SPVC_BASETYPE_FP64 && io.vecsize >= 3u) ? 2u : 1u;
            for (uint32_t col = 0; col < ncols; ++col) {
                uint32_t target_loc = io.location + col * loc_step;
                const VkVertexInputAttributeDescription* found = nullptr;
                for (const auto& a : fused_vs->vtx_in->attrs) {
                    if (a.location == target_loc) { found = &a; break; }
                }
                if (!found) continue;
                if (found->binding >= SM_MAX_VTX_BINDINGS) return false;
                int slot = -1;
                for (uint8_t k = 0; k < fmeta.vb_count; ++k) {
                    if (fmeta.vb_binds[k] == (uint8_t)found->binding) { slot = k; break; }
                }
                if (slot < 0) {
                    if (fmeta.vb_count >= 2u) return false;
                    slot = fmeta.vb_count++;
                    fmeta.vb_binds[slot] = (uint8_t)found->binding;
                }
                uint32_t attr_end = (found->offset & ~3u) + sm_vk_vtx_attr_words(found->format) * 4u + ((found->offset & 3u) ? 4u : 0u);
                if (attr_end > fmeta.vb_min_elem_bytes[slot]) fmeta.vb_min_elem_bytes[slot] = attr_end;
            }
        }
        vs_body = replace_ident(vs_body, "gl_Position", "sm_gl_Position");
        vs_body = replace_ident(vs_body, "gl_VertexIndex", "sm_vidx");
        vs_body = replace_ident(vs_body, "gl_VertexID", "sm_vidx");
        vs_body = replace_ident(vs_body, "gl_InstanceIndex", "sm_iidx");
        vs_body = replace_ident(vs_body, "gl_InstanceID", "sm_iidx");
        vs_body = replace_ident(vs_body, "gl_BaseVertex", "sm_base_vertex");
        vs_body = replace_ident(vs_body, "gl_BaseVertexARB", "sm_base_vertex");
        vs_body = replace_ident(vs_body, "gl_BaseInstance", "sm_base_instance");
        vs_body = replace_ident(vs_body, "gl_BaseInstanceARB", "sm_base_instance");
        vs_body = replace_ident(vs_body, "gl_DrawID", "int(sm_fs.qv_draw_id)");
        vs_body = replace_ident(vs_body, "gl_DrawIDARB", "int(sm_fs.qv_draw_id)");
        vs_body = replace_ident(vs_body, "gl_ViewIndex", "int(sm_fs.view_index)");
        vs_body = std::regex_replace(vs_body, std::regex(R"(\bvoid\s+main\s*\(\s*\))"), "void sm_user_vs_main()");
        fmeta.stride_vec4 = fused_stride;
        if (out_fused_meta) *out_fused_meta = fmeta;
    }

    if (out_fs_uses_push) *out_fs_uses_push = fs_bi.uses_push_constant;
    if (out_fs_batched_push_ok) *out_fs_batched_push_ok = false;
    if (out_batched_dyn_ubo) out_batched_dyn_ubo->dyn_slot = 0xFFFFFFFFu;
    if (out_bindless) {
        out_bindless->bindless_ok = false;
        out_bindless->used_set_mask = used_sets;
        out_bindless->bindless_set_mask = 0u;
        out_bindless->used_bindings = fs_bindings;
        std::sort(out_bindless->used_bindings.begin(), out_bindless->used_bindings.end());
        out_bindless->used_bindings.erase(
            std::unique(out_bindless->used_bindings.begin(), out_bindless->used_bindings.end()),
            out_bindless->used_bindings.end());
        out_bindless->has_used_bindings = true;
        out_bindless->slots.clear();
    }

    body = replace_ident(body, "gl_FragCoord", "sm_gl_FragCoord");
    body = replace_ident(body, "gl_FrontFacing", "sm_gl_FrontFacing");
    body = replace_ident(body, "gl_FragDepth", "sm_gl_FragDepth");
    body = replace_ident(body, "gl_HelperInvocation", "sm_gl_HelperInvocation");
    body = std::regex_replace(body, std::regex(R"(\bhelperInvocationEXT\s*\(\s*\))"), "sm_gl_HelperInvocation");
    body = replace_ident(body, "gl_SampleMask", "sm_gl_SampleMask");
    body = replace_ident(body, "gl_SampleMaskIn", "sm_gl_SampleMaskIn");
    body = replace_ident(body, "gl_SampleID", "sm_gl_SampleID");
    body = replace_ident(body, "gl_SamplePosition", "sm_gl_SamplePosition");
    body = replace_ident(body, "gl_Layer", "sm_gl_Layer");
    body = replace_ident(body, "gl_ViewportIndex", "sm_gl_ViewportIndex");
    body = replace_ident(body, "gl_PrimitiveID", "sm_gl_PrimitiveID");
    body = replace_ident(body, "gl_ClipDistance", "sm_gl_ClipDistance");
    body = replace_ident(body, "gl_CullDistance", "sm_gl_CullDistance");
    body = replace_ident(body, "gl_PointCoord", "vec2(0.5)");
    body = replace_ident(body, "gl_ViewIndex", "int(sm_fs.view_index)");
    body = replace_ident(body, "gl_BaryCoordKHR", "sm_gl_BaryCoord");
    body = replace_ident(body, "gl_BaryCoordEXT", "sm_gl_BaryCoord");
    body = replace_ident(body, "gl_BaryCoordNV", "sm_gl_BaryCoord");
    body = replace_ident(body, "gl_BaryCoordNoPerspKHR", "sm_gl_BaryCoordNoPersp");
    body = replace_ident(body, "gl_BaryCoordNoPerspEXT", "sm_gl_BaryCoordNoPersp");
    body = replace_ident(body, "gl_BaryCoordNoPerspNV", "sm_gl_BaryCoordNoPersp");
    body = replace_ident(body, "gl_FullyCoveredEXT", "sm_gl_FullyCoveredEXT");
    body = replace_ident(body, "gl_FragFullyCoveredNV", "sm_gl_FullyCoveredEXT");
    body = replace_ident(body, "gl_ShadingRateEXT", "sm_gl_ShadingRateEXT");
    body = std::regex_replace(body, std::regex(R"(\b(?:SPIRV_Cross_)?beginInvocationInterlock(?:ARB|NV)?\s*\(\s*\)\s*;)"),
                              "{ memoryBarrierBuffer(); memoryBarrierImage(); }");
    body = std::regex_replace(body, std::regex(R"(\b(?:SPIRV_Cross_)?endInvocationInterlock(?:ARB|NV)?\s*\(\s*\)\s*;)"),
                              "{ memoryBarrierBuffer(); memoryBarrierImage(); }");
    body = std::regex_replace(body, std::regex(R"(\bbeginFragmentShaderOrderingINTEL\s*\(\s*\)\s*;)"),
                              "{ memoryBarrierBuffer(); memoryBarrierImage(); }");
    body = replace_ident(body, "dFdx", "sm_dFdx");
    body = replace_ident(body, "dFdy", "sm_dFdy");
    body = replace_ident(body, "dFdxFine", "sm_dFdxFine");
    body = replace_ident(body, "dFdyFine", "sm_dFdyFine");
    body = replace_ident(body, "dFdxCoarse", "sm_dFdx");
    body = replace_ident(body, "dFdyCoarse", "sm_dFdy");
    body = replace_ident(body, "fwidth", "sm_fwidth");
    body = replace_ident(body, "fwidthFine", "sm_fwidthFine");
    body = replace_ident(body, "fwidthCoarse", "sm_fwidth");
    body = rewrite_texture_calls(body);
    body = std::regex_replace(body, std::regex(R"(\bdemote\s*;)"), "{ sm_discarded = true; sm_gl_HelperInvocation = true; }");
    body = std::regex_replace(body, std::regex(R"(\bdiscard\s*;)"), "{ sm_discarded = true; sm_gl_HelperInvocation = true; }");
    bool has_discard = (body.find("sm_discarded = true;") != std::string::npos) || hints.line_stipple || hints.has_discard_rects;
    if (out_fs_has_discard)  *out_fs_has_discard  = has_discard;
    if (out_fs_writes_depth) *out_fs_writes_depth = uses_frag_depth;
    body = std::regex_replace(body, std::regex(R"(\bvoid\s+main\s*\(\s*\))"), "void sm_user_fs_main()");

    // v0.8/v1.3 Per-Draw Push-Constant, Dynamic-UBO, and Cross-Material Bindless + BDA Lowering!
    std::string push_init_code, dyn_ubo_init_code, bindless_ubo_init_code;
    bool allow_bpush = !is_fused_vsfs && (!is_ded_mode || m5_in->pinned_batched_push);
    bool batched_push = allow_bpush ? rewrite_block_to_ssbo_unpack(
        body, push_blk, true, "SmBatchPushStruct", "sm_bp_raw",
        "(sm_fs.batch_push_base + sm_draw_id) * 32u", push_init_code) : false;
    if (out_fs_batched_push_ok) *out_fs_batched_push_ok = batched_push;

    bool use_bindless_set = false;
    bool use_bindless_bda = false;
    bool use_bl_img3d = false;
    bool use_bl_cube = false;
    bool use_bl_cubearr = false;
    bool use_bl_uimg3d = false;
    bool use_bl_uimg2d = false;
    bool use_bl_img2darr = false;
    bool use_bl_tbuf_k[3] = {false, false, false};
    const bool kNoBlExtFs = sm_config().no_bl_ext;
    uint32_t bl_res_cnt = 0u, bl_ubo_cnt = 0u;
    std::vector<SmBindlessSlot> bl_slots;
    const std::vector<SmBindlessSlot>* pinned_bl = (is_ded_mode && m5_in->pinned_bl_slots) ? m5_in->pinned_bl_slots : nullptr;
    if (enable_bindless && sm_set_idx < 15u) {
        // 1. Check if any user-defined function takes a sampler/texture/texelBuffer formal parameter (safe guard!)
        bool has_fn_sampler_param = std::regex_search(body, std::regex(R"(\([^)]*\b(?:sampler2D|texture2DArray|texture2D|utexture2D|texture3D|utexture3D|textureCubeArray|textureCube|sampler|samplerBuffer|usamplerBuffer|isamplerBuffer)\s+[A-Za-z_])"));
        if (!has_fn_sampler_param) {
            std::regex re_res_decl(R"(^\s*layout\s*\(\s*set\s*=\s*(\d+)\s*,\s*binding\s*=\s*(\d+)\s*\)\s*uniform\s+(?:(?:highp|mediump|lowp)\s+)?(sampler2D|texture2DArray|texture2D|utexture2D|texture3D|utexture3D|textureCubeArray|textureCube|sampler|samplerBuffer|usamplerBuffer|isamplerBuffer)\s+([A-Za-z_][A-Za-z0-9_]*)\s*;\s*$)");
            std::istringstream iss_bl(body);
            std::ostringstream oss_bl;
            std::string ln;
            std::vector<std::pair<std::string, std::string>> replacements;
            while (std::getline(iss_bl, ln)) {
                std::smatch m;
                if ((pinned_bl != nullptr || bl_res_cnt < SM_BINDLESS_MAX_RES) && std::regex_match(ln, m, re_res_decl)) {
                    uint32_t s = (uint32_t)std::strtoul(m[1].str().c_str(), nullptr, 10);
                    uint32_t b = (uint32_t)std::strtoul(m[2].str().c_str(), nullptr, 10);
                    std::string ty = m[3].str();
                    std::string nm = m[4].str();
                    bool is_tb = (ty == "samplerBuffer" || ty == "usamplerBuffer" || ty == "isamplerBuffer");
                    bool is_ext_tex = (ty == "utexture3D" || ty == "utexture2D" || ty == "texture2DArray");
                    if (s < 8u && (!is_tb || hints.enable_tbuf) && (!is_ext_tex || !kNoBlExtFs)) {
                        uint32_t assigned_slot = 0xFFFFFFFFu;
                        if (pinned_bl) {
                            for (const auto& ps : *pinned_bl) {
                                if (ps.kind != SM_BL_UBO_BDA && ps.kind != SM_BL_SSBO_BDA && ps.set == s && ps.binding == b) {
                                    assigned_slot = ps.slot_idx;
                                    break;
                                }
                            }
                        } else {
                            assigned_slot = bl_res_cnt++;
                        }
                        if (assigned_slot != 0xFFFFFFFFu) {
                            SmBindlessSlot sl;
                            sl.set = s; sl.binding = b; sl.slot_idx = assigned_slot;
                            std::string arr;
                            if (ty == "sampler2D")             { sl.kind = SM_BL_COMBINED_2D; arr = "sm_bl_tex2d"; }
                            else if (ty == "texture2D")        { sl.kind = SM_BL_IMG_2D;      arr = "sm_bl_img2d"; }
                            else if (ty == "utexture2D")       { sl.kind = SM_BL_UIMG_2D;     arr = "sm_bl_uimg2d"; use_bl_uimg2d = true; }
                            else if (ty == "texture3D")        { sl.kind = SM_BL_IMG_3D;      arr = "sm_bl_img3d"; use_bl_img3d = true; }
                            else if (ty == "utexture3D")       { sl.kind = SM_BL_UIMG_3D;     arr = "sm_bl_uimg3d"; use_bl_uimg3d = true; }
                            else if (ty == "texture2DArray")   { sl.kind = SM_BL_IMG_2DARR;   arr = "sm_bl_img2darr"; use_bl_img2darr = true; }
                            else if (ty == "textureCubeArray") { sl.kind = SM_BL_IMG_CUBEARR; arr = "sm_bl_cubearr"; use_bl_cubearr = true; }
                            else if (ty == "textureCube")      { sl.kind = SM_BL_IMG_CUBE;    arr = "sm_bl_cube";  use_bl_cube = true; }
                            else if (ty == "samplerBuffer")    { sl.kind = SM_BL_TBUF_F;      arr = "sm_bl_ftbuf"; use_bl_tbuf_k[0] = true; }
                            else if (ty == "usamplerBuffer")   { sl.kind = SM_BL_TBUF_U;      arr = "sm_bl_utbuf"; use_bl_tbuf_k[1] = true; }
                            else if (ty == "isamplerBuffer")   { sl.kind = SM_BL_TBUF_I;      arr = "sm_bl_itbuf"; use_bl_tbuf_k[2] = true; }
                            else                               { sl.kind = SM_BL_SAMPLER;     arr = "sm_bl_samp";  }
                            bl_slots.push_back(sl);
                            replacements.push_back({nm, arr + "[nonuniformEXT(sm_bl_mat[sm_bl_mat_base + " + std::to_string(sl.slot_idx) + "u])]"});
                            oss_bl << "// bindless promoted: " << ty << " " << nm << " (set=" << s << ", binding=" << b << ")\n";
                            continue;
                        }
                    }
                }
                oss_bl << ln << "\n";
            }
            if (!replacements.empty()) {
                body = oss_bl.str();
                auto replace_var_ident = [](const std::string& src, const std::string& id, const std::string& rep) {
                    auto is_id = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; };
                    std::string out; out.reserve(src.size() + 256);
                    size_t pos = 0;
                    while (pos < src.size()) {
                        size_t f = src.find(id, pos);
                        if (f == std::string::npos) { out.append(src, pos, std::string::npos); break; }
                        bool lb = (f == 0) || (!is_id(src[f - 1]) && src[f - 1] != '.');
                        bool rb = (f + id.size() == src.size()) || !is_id(src[f + id.size()]);
                        if (lb && rb) { out.append(src, pos, f - pos); out.append(rep); pos = f + id.size(); }
                        else          { out.append(src, pos, f - pos + 1); pos = f + 1; }
                    }
                    return out;
                };
                for (const auto& kv : replacements) body = replace_var_ident(body, kv.first, kv.second);
                use_bindless_set = true;
            }
        }
        // 2. Promote up to SM_BINDLESS_MAX_UBOS (8) UBOs (static OR dynamic, bounds-checked!) to 64-bit BDA pointers!
        for (const auto& ub : all_ubos) {
            if (ub.set >= 8u) continue;
            uint32_t ubo_slot = bl_ubo_cnt;
            if (pinned_bl) {
                ubo_slot = 0xFFFFFFFFu;
                for (const auto& ps : *pinned_bl) {
                    if (ps.kind == SM_BL_UBO_BDA && ps.set == ub.set && ps.binding == ub.binding) {
                        ubo_slot = ps.slot_idx;
                        break;
                    }
                }
                if (ubo_slot == 0xFFFFFFFFu) continue;
            } else if (bl_ubo_cnt >= SM_BINDLESS_MAX_UBOS) {
                continue;
            }
            std::string uinit;
            uint32_t min_bytes = 0u;
            bool ok = rewrite_ubo_to_bda_ref(body, ub, ubo_slot, uinit, min_bytes);
            if (!ok && ub.batchable) {
                min_bytes = (uint32_t)ub.byte_size;
                std::string pre = "SmBdaU32 _ub" + std::to_string(ubo_slot) +
                                  " = SmBdaU32(packUint2x32(uvec2(sm_bl_mat[sm_bl_mat_base + " + std::to_string(16u + ubo_slot) +
                                  "u], sm_bl_mat[sm_bl_mat_base + " + std::to_string(24u + ubo_slot) + "u])));";
                ok = rewrite_block_to_ssbo_unpack(body, ub, false,
                                                  "SmBlUboStruct" + std::to_string(ubo_slot),
                                                  "_ub" + std::to_string(ubo_slot) + ".w",
                                                  "0u", uinit, pre);
            }
            if (ok) {
                SmBindlessSlot sl;
                sl.kind = SM_BL_UBO_BDA;
                sl.set = ub.set; sl.binding = ub.binding; sl.dyn_slot = ub.dyn_slot;
                sl.slot_idx = ubo_slot;
                if (!pinned_bl) bl_ubo_cnt++;
                sl.min_bytes = min_bytes;
                bl_slots.push_back(sl);
                bindless_ubo_init_code += uinit;
                use_bindless_set = true;
                use_bindless_bda = true;
            }
        }
        // 2b. Wave 3I-1: Promote readonly SSBOs (e.g. DXVK StructuredBuffer `t15`) to 64-bit BDA pointers!
        if (!kNoBlExtFs &&
            rewrite_readonly_ssbos_to_bda_ref(body, sm_spirv_has_op_array_length(eff_in_spv), dyn_ubos, pinned_bl, bl_ubo_cnt, bl_slots, bindless_ubo_init_code)) {
            use_bindless_set = true;
            use_bindless_bda = true;
        }
        // 3. Determine which descriptor sets are now 100% eliminated from body (zero remaining `layout(set = S, ...)`!)
        uint32_t rem_sets = 0u;
        {
            std::regex re_rem_set(R"(\blayout\s*\([^)]*\bset\s*=\s*(\d+)\b)");
            auto beg = std::sregex_iterator(body.begin(), body.end(), re_rem_set);
            auto end = std::sregex_iterator();
            for (auto it = beg; it != end; ++it) {
                uint32_t s = (uint32_t)std::strtoul((*it)[1].str().c_str(), nullptr, 10);
                if (s < 32u) rem_sets |= (1u << s);
            }
            if (g_sm_diag_en && rem_sets != 0u) {
                static std::atomic<int> diag_rem_cnt{0};
                if (diag_rem_cnt.fetch_add(1, std::memory_order_relaxed) < 24) {
                    std::istringstream iss_d(body);
                    std::string dl, summary;
                    while (std::getline(iss_d, dl)) {
                        if (dl.find("set =") != std::string::npos && dl.find("//") == std::string::npos) {
                            summary += " | " + dl;
                            if (summary.size() > 360) break;
                        }
                    }
                    fprintf(stderr, "[SmRast-DIAG-FS] used=0x%x bl=0x%x rem=0x%x (res=%u ubo=%u fn_param=%d)%s\n",
                            used_sets, used_sets & ~rem_sets, rem_sets, bl_res_cnt, bl_ubo_cnt,
                            has_fn_sampler_param ? 1 : 0, summary.c_str());
                    fflush(stderr);
                }
            }
        }
        if (out_bindless) {
            out_bindless->bindless_ok       = use_bindless_set;
            out_bindless->used_set_mask     = used_sets;
            out_bindless->bindless_set_mask = used_sets & ~rem_sets;
            out_bindless->slots             = bl_slots;
        }
    }

    bool batched_dyn_ubo = false;
    // Fallback to legacy single-buffer batched_dyn_ubo only if the dynamic UBO wasn't already promoted to BDA
    bool allow_dyn_ubo = dyn_ubo_blk.batchable &&
                         (!is_ded_mode || (m5_in->pinned_dyn_ubo && m5_in->pinned_dyn_ubo->dyn_slot != 0xFFFFFFFFu &&
                                             dyn_ubo_blk.set == m5_in->pinned_dyn_ubo->set &&
                                             dyn_ubo_blk.binding == m5_in->pinned_dyn_ubo->binding));
    if (allow_dyn_ubo) {
        bool already_bda = false;
        for (const auto& sl : bl_slots)
            if (sl.kind == SM_BL_UBO_BDA && sl.set == dyn_ubo_blk.set && sl.binding == dyn_ubo_blk.binding) already_bda = true;
        if (!already_bda) {
            batched_dyn_ubo = rewrite_block_to_ssbo_unpack(
                body, dyn_ubo_blk, false, "SmBatchDynUboStruct", "sm_dyn_raw",
                "sm_dyn_off[sm_fs.batch_push_base + sm_draw_id] >> 2u", dyn_ubo_init_code);
        }
    }
    if (batched_dyn_ubo && out_batched_dyn_ubo) {
        out_batched_dyn_ubo->set      = dyn_ubo_blk.set;
        out_batched_dyn_ubo->binding  = dyn_ubo_blk.binding;
        out_batched_dyn_ubo->dyn_slot = dyn_ubo_blk.dyn_slot;
    }

    bool uses_subpass_input = (body.find("subpassInput") != std::string::npos) ||
                              (body.find("subpassLoad") != std::string::npos);
    if (uses_subpass_input) {
        body = std::regex_replace(body, std::regex(R"(,\s*input_attachment_index\s*=\s*\d+)"), "");
        body = std::regex_replace(body, std::regex(R"(\binput_attachment_index\s*=\s*\d+\s*,\s*)"), "");
        body = std::regex_replace(body, std::regex(R"(\binput_attachment_index\s*=\s*\d+\s*)"), "");
        body = std::regex_replace(body, std::regex(R"(\bsubpassInputMS\b)"), "texture2D");
        body = std::regex_replace(body, std::regex(R"(\bisubpassInputMS\b)"), "itexture2D");
        body = std::regex_replace(body, std::regex(R"(\busubpassInputMS\b)"), "utexture2D");
        body = std::regex_replace(body, std::regex(R"(\bsubpassInput\b)"), "texture2D");
        body = std::regex_replace(body, std::regex(R"(\bisubpassInput\b)"), "itexture2D");
        body = std::regex_replace(body, std::regex(R"(\busubpassInput\b)"), "utexture2D");
        body = std::regex_replace(body, std::regex(R"(\bsubpassLoad\s*\(\s*([^,\)]+?)\s*,\s*[^\)]+\))"),
                                  "texelFetch($1, ivec2(sm_gl_FragCoord.xy), 0)");
        body = std::regex_replace(body, std::regex(R"(\bsubpassLoad\s*\(\s*([^\)]+?)\s*\))"),
                                  "texelFetch($1, ivec2(sm_gl_FragCoord.xy), 0)");
    }

    const SmShaderSemantics fs_sem = sm_analyze_fragment_spirv(in_spv);
    const bool fs_has_side_effects = fs_sem.has_side_effects();
    bool early_any_blend = false;
    std::vector<int> bacc_rts;
    if (!is_fused_vsfs && !hints.logic_op_en) {
        bool seen_rt[SM_MAX_MRT] = {};
        for (const auto& io : outputs) {
            if (io.array_size != 0 || io.index != 0 || io.location >= SM_MAX_MRT) continue;
            int rti = (int)io.location;
            if (seen_rt[rti]) continue;
            int kfc = hints.rt_fmt[rti];
            uint32_t kwm = hints.write_mask[rti] & 0xFu;
            if (kwm == 0u) continue;
            bool ben = hints.blend_en[rti];
            if (ben) early_any_blend = true;
            bool is_int_io = (io.basetype == SPVC_BASETYPE_UINT32 || io.basetype == SPVC_BASETYPE_INT32 ||
                              kfc == 11 || (kfc >= 24 && kfc <= 30));
            if (ben && !is_int_io) {
                seen_rt[rti] = true;
                bacc_rts.push_back(rti);
            }
        }
    }
    const bool fs_needs_quad_helpers =
        (body.find("sm_dFdx(") != std::string::npos) ||
        (body.find("sm_dFdy(") != std::string::npos) ||
        (body.find("sm_fwidth(") != std::string::npos) ||
        (body.find("sm_dFdxFine(") != std::string::npos) ||
        (body.find("sm_dFdyFine(") != std::string::npos) ||
        (body.find("sm_fwidthFine(") != std::string::npos) ||
        (body.find("subgroup") != std::string::npos);
    const bool is_wave_a2_shader = (hints.has_wave_a2_m4 || hints.has_adv_blend || hints.has_vrs ||
                                    fs_sem.has_fragment_interlock || fs_sem.has_post_depth_coverage);
    const bool enable_wave_a2_m4 = (!is_fused_vsfs && !is_mode5_only && !is_mode4_only && is_wave_a2_shader);
    const bool can_fused_blend_m4 = (!is_fused_vsfs && !is_mode5_only && !is_wave_a2_shader && hints.enable_fused_blend &&
                                     early_any_blend && !bacc_rts.empty() && !uses_frag_depth && !fs_has_side_effects &&
                                     !hints.logic_op_en);
    const bool can_fused_depth_m4 = (!is_fused_vsfs && !is_mode5_only && !is_wave_a2_shader && hints.enable_fused_blend &&
                                     uses_frag_depth && !fs_has_side_effects && !hints.logic_op_en);
    const bool enable_fused_blend_m4 = is_mode4_only && can_fused_blend_m4;
    const bool enable_fused_depth_m4 = is_mode4_only && can_fused_depth_m4;
    const bool enable_m4 = enable_fused_blend_m4 || enable_fused_depth_m4 || enable_wave_a2_m4;
    if (is_mode4_only && !enable_m4) {
        err = "shader not eligible for dedicated Mode-4 module";
        return false;
    }
    const bool mode5_eligible = (!is_fused_vsfs && !is_wave_a2_shader && hints.enable_fused_blend && has_discard &&
                                 !early_any_blend && !uses_frag_depth && !fs_has_side_effects &&
                                 !hints.logic_op_en && hints.depth_write_en);
    const bool enable_m5 = is_mode5_only;
    if (out_bindless) {
        out_bindless->fused_blend_ok = can_fused_blend_m4;
        out_bindless->fused_depth_ok = can_fused_depth_m4;
        out_bindless->mode5_atest_ok = mode5_eligible;
    }

    std::ostringstream ss;
    ss << "#version 460\n";
    ss << "#extension GL_ARB_gpu_shader_int64 : require\n";
    if (enable_m5) ss << "#extension GL_EXT_shader_atomic_int64 : require\n";
    ss << "#extension GL_KHR_shader_subgroup_quad : require\n";
    ss << "#extension GL_KHR_shader_subgroup_vote : require\n";
    ss << "#extension GL_KHR_shader_subgroup_ballot : require\n";
    ss << "#extension GL_KHR_shader_subgroup_arithmetic : require\n";
    if (is_mode4_only)
        ss << "#extension GL_KHR_shader_subgroup_shuffle : require\n";
    ss << "#extension GL_EXT_texture_shadow_lod : enable\n";
    if (uses_subpass_input) ss << "#extension GL_EXT_samplerless_texture_functions : require\n";
    if (use_bindless_set) ss << "#extension GL_EXT_nonuniform_qualifier : require\n";
    const bool need_qvb_bda = is_fused_vsfs && (fmeta.vb_count > 0u);
    const bool enable_pstats_bda = (!is_fused_vsfs && !is_mode4_only && !is_mode5_only && hints.enable_pstats_bda);
    if (use_bindless_bda || need_qvb_bda || enable_m4 || enable_m5 || enable_pstats_bda) ss << "#extension GL_EXT_buffer_reference : require\n";
    if (enable_pstats_bda && !enable_m5) ss << "#extension GL_EXT_shader_atomic_int64 : require\n";
    std::string combined_exts = user_exts;
    if (is_fused_vsfs && !vs_user_exts.empty()) {
        std::istringstream iss_e(vs_user_exts);
        std::string el;
        while (std::getline(iss_e, el)) {
            if (el.empty()) continue;
            if (combined_exts.find(el) == std::string::npos) combined_exts += el + "\n";
        }
    }
    if (!combined_exts.empty()) ss << combined_exts;
    emit_io_type_exts(ss, combined_exts, inputs, outputs);
    if (is_fused_vsfs) {
        std::string cur_hdr = ss.str();
        emit_io_type_exts(ss, cur_hdr, vs_inputs, vs_outputs);
    }
    if (is_mode4_only) {
        ss << "layout(local_size_x_id = " << SM_M4_WG_SIZE_SPEC_ID << ") in;\n";
    } else {
        ss << "layout(local_size_x = 256) in;\n";
    }
    if (!is_fused_vsfs && !is_ded_mode)
        ss << "layout(constant_id = " << SM_FS_MODE_SPEC_ID << ") const uint SM_FS_MODE = 0u;\n";
    if (is_mode4_only) {
        ss << "layout(constant_id = " << SM_M4_STENCIL_SPEC_ID << ") const bool SM_M4_STENCIL = true;\n";
        ss << "layout(constant_id = " << SM_M4_DWRITE_SPEC_ID  << ") const bool SM_M4_DWRITE  = true;\n";
        ss << "layout(constant_id = " << SM_M4_DTEST_SPEC_ID   << ") const bool SM_M4_DTEST   = true;\n";
        ss << "layout(constant_id = " << SM_M4_MSAA_SPEC_ID    << ") const uint SM_M4_MSAA    = 3u;\n";
    }
    ss << "\n";
    if (use_bindless_bda) {
        ss << "layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer SmBdaU32 { uint w[]; };\n";
    }
    if (need_qvb_bda) {
        ss << "layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer SmQuadVbU32 { uint w[]; };\n";
    }
    if (enable_m4 || enable_m5) {
        ss << "layout(buffer_reference, std430, buffer_reference_align = 4) buffer SmFbU32RW { uint w[]; };\n";
        ss << "layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer SmFbU32RO { uint w[]; };\n";
    }
    if (enable_pstats_bda) {
        ss << "layout(buffer_reference, std430, buffer_reference_align = 8) buffer SmQ64Buf { uint64_t v[]; };\n";
    }
    if (use_bindless_set) {
        uint32_t bl_set = sm_set_idx + 1u;
        ss << "layout(set = " << bl_set << ", binding = 0) uniform sampler2D sm_bl_tex2d[];\n";
        ss << "layout(set = " << bl_set << ", binding = 1) uniform texture2D sm_bl_img2d[];\n";
        ss << "layout(set = " << bl_set << ", binding = 2) uniform sampler   sm_bl_samp[];\n";
        ss << "layout(std430, set = " << bl_set << ", binding = 3) readonly buffer SmBlMatBuf { uint sm_bl_mat[]; };\n";
        if (use_bl_img3d)     ss << "layout(set = " << bl_set << ", binding = 4) uniform texture3D sm_bl_img3d[];\n";
        if (use_bl_cube)      ss << "layout(set = " << bl_set << ", binding = 5) uniform textureCube sm_bl_cube[];\n";
        if (use_bl_cubearr)   ss << "layout(set = " << bl_set << ", binding = 6) uniform textureCubeArray sm_bl_cubearr[];\n";
        if (use_bl_tbuf_k[0]) ss << "layout(set = " << bl_set << ", binding = 7) uniform samplerBuffer sm_bl_ftbuf[];\n";
        if (use_bl_tbuf_k[1]) ss << "layout(set = " << bl_set << ", binding = 8) uniform usamplerBuffer sm_bl_utbuf[];\n";
        if (use_bl_tbuf_k[2]) ss << "layout(set = " << bl_set << ", binding = 9) uniform isamplerBuffer sm_bl_itbuf[];\n";
        if (use_bl_uimg3d)    ss << "layout(set = " << bl_set << ", binding = 10) uniform utexture3D sm_bl_uimg3d[];\n";
        if (use_bl_uimg2d)    ss << "layout(set = " << bl_set << ", binding = 11) uniform utexture2D sm_bl_uimg2d[];\n";
        if (use_bl_img2darr)  ss << "layout(set = " << bl_set << ", binding = 12) uniform texture2DArray sm_bl_img2darr[];\n";
        ss << "uint sm_bl_mat_base = 0u;\n";
    }

    ss << "struct SmTriSetup {\n"
       << "    vec4 v0; vec4 v1; vec4 v2; vec4 area; uvec4 idx;\n"
       << "};\n";

    // SmRast v1.2 Full 8-MRT + Depth + Stencil + Active-Tile + GPU Depth-Peeling + Occlusion Queries!
    if (!is_fused_vsfs) {
        ss << "layout(std430, set = " << sm_set_idx << ", binding = 0)  readonly buffer SmClipVertBuf    { vec4 sm_clip_verts[]; };\n";
        ss << "layout(std430, set = " << sm_set_idx << ", binding = 1)  readonly buffer SmTriSetupBuf    { SmTriSetup sm_tris[]; };\n";
        ss << "layout(std430, set = " << sm_set_idx << ", binding = 2)  buffer SmVisBuf                  { uint64_t sm_vis_px[]; };\n";
    }
    if (!is_mode5_only) {
        for (uint32_t m = 0; m < SM_MAX_MRT; ++m) {
            ss << "layout(std430, set = " << sm_set_idx << ", binding = " << (3u + m) << ") buffer SmColor" << m << "Buf { uint sm_col" << m << "[]; };\n";
        }
    }
    const bool fs_direct_rt0_en = is_fused_vsfs
        ? fused_vs->enable_direct_storage
        : (!is_mode4_only && !is_mode5_only && hints.enable_direct_storage);
    if (fs_direct_rt0_en) {
        ss << "layout(set = " << sm_set_idx << ", binding = 20) writeonly uniform image2D sm_direct_rt0;\n";
    }
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 11) buffer SmDepthBuf                { uint sm_depth_px[]; };\n";
    if (!is_mode5_only) {
        ss << "layout(std430, set = " << sm_set_idx << ", binding = 12) buffer SmStencilBuf              { uint sm_stencil_px[]; };\n";
    }
    ss << "layout(std430, set = " << sm_set_idx << ", binding = 13) readonly buffer SmFsParams {\n"
       << "    uint width;\n"
       << "    uint height;\n"
       << "    uint vert_stride_vec4;\n"
       << "    uint depth_write;\n"
       << "    uint rt_active_mask;\n"
       << "    uint stencil_enable;\n"
       << "    uint stencil_front_cfg;\n"
       << "    uint stencil_back_cfg;\n"
       << "    uint stencil_refs;\n"
       << "    uint tiles_x; uint direct_2d; uint batch_push_base;\n"
       << "    vec4 blend_const;\n"
       << "    uvec4 rt_fmt[2];\n"
       << "    uvec4 rt_blend_en[2];\n"
       << "    uvec4 rt_src_blend[2];\n"
       << "    uvec4 rt_dst_blend[2];\n"
       << "    uvec4 rt_blend_op[2];\n"
       << "    uvec4 rt_src_alpha[2];\n"
       << "    uvec4 rt_dst_alpha[2];\n"
       << "    uvec4 rt_alpha_op[2];\n"
       << "    uvec4 rt_write_mask[2];\n"
       << "    uvec4 rt_stride[2];\n"
       << "    vec4  quad_vp;\n"
       << "    ivec4 quad_sc;\n"
       << "    vec2  quad_z;\n"
       << "    uint  quad_meta;\n"
       << "    uint  peel_in_base;\n"
       << "    uint  peel_out_base;\n"
       << "    uint  peel_out_hdr;\n"
       << "    uint  extra_cfg;\n"
       << "    uint  occ_query_idx;\n"
       << "    vec2  depth_bounds;\n"
       << "    uint  view_index;\n"
       << "    uint  ws_cursor_idx;\n"
       << "    uint  mat_filter_id;\n"
       << "    uint  line_stipple_cfg;\n"
       << "    uint  qv_vb0_lo;\n"
       << "    uint  qv_vb0_hi;\n"
       << "    uint  qv_vb1_lo;\n"
       << "    uint  qv_vb1_hi;\n"
       << "    uint  qv_vb0_stride;\n"
       << "    uint  qv_vb1_stride;\n"
       << "    uint  qv_vcount;\n"
       << "    uint  qv_fvert;\n"
       << "    uint  qv_finst;\n"
       << "    uint  qv_draw_id;\n"
       << "    uint  extra_cfg2;\n"
       << "    uint  pstats_query_slot;\n"
       << "    uint  pstats_bda_lo;\n"
       << "    uint  pstats_bda_hi;\n"
       << "    ivec4 discard_rects[8];\n"
       << "    vec2  sample_locs[4];\n"
       << "    float cons_over_extra;\n"
       << "    uint  vrs_comb_ops;\n"
       << "    uint  vrs_img_bda_lo;\n"
       << "    uint  vrs_img_bda_hi;\n"
       << "    uint  vrs_texel_w;\n"
       << "    uint  vrs_texel_h;\n"
       << "    uint  vrs_stride;\n"
       << "    uint  adv_blend_cfg;\n"
       << "    uvec4 dyn_rt_loc_map[2];\n"
       << "    uvec4 fs_ext_pad;\n"
       << "} sm_fs;\n";
    if (!is_fused_vsfs && !is_ded_mode) ss << "shared uint sm_ws_idx;\n";
    if (!is_ded_mode) {
        ss << "shared SmTriSetup sm_qt[2];\n";
        ss << "shared SmTriSetup sm_qe[2];\n";
        ss << "shared vec4 sm_qhom_c0[2];\n";
        ss << "shared vec4 sm_qhom_c1[2];\n";
        ss << "shared vec4 sm_qhom_c2[2];\n";
        ss << "shared uint sm_q_full;\n";
        ss << "shared uint sm_q_ftri;\n";
    }
    ss << "shared uint sm_q_ntri;\n";
    if (enable_m4) {
        ss << "shared uint sm_fb_tids[2048];\n";
        ss << "shared uint sm_fb_wmin;\n";
        ss << "shared uint sm_fb_wmax;\n";
    }
    if (enable_m5) {
        ss << "shared uint sm_m5_filt[256];\n";
        ss << "shared uint sm_m5_lo;\n";
        ss << "shared uint sm_m5_hi;\n";
        ss << "shared uint sm_m5_sl_idx;\n";
        ss << "shared uint sm_m5_sl_cnt;\n";
    }
    if (enable_m4 || enable_m5) {
        ss << "shared uint sm_fb_chunk_tids[64];\n";
        if (is_mode4_only || enable_m5) {
            ss << "shared uvec4 sm_fb_idx[64];\n";
            ss << "shared vec4 sm_fb_invw[64];\n";
        }
        ss << "shared vec4 sm_fb_e0[64];\n";
        ss << "shared vec4 sm_fb_e1[64];\n";
        ss << "shared vec4 sm_fb_e2[64];\n";
        ss << "shared vec4 sm_fb_zinv[64];\n";
        ss << "shared vec4 sm_fb_bb[64];\n";
        ss << "shared vec2 sm_fb_zmm[64];\n";
        ss << "shared uint sm_fb_tl[64];\n";
        if (enable_wave_a2_m4 && hints.has_vrs) {
            ss << "shared uint sm_vrs_any;\n";
            ss << "shared uint sm_vrs_ldr[256];\n";
            if (uses_frag_depth) ss << "shared float sm_vrs_dep[256];\n";
            for (const auto& io : outputs) {
                if (io.array_size == 0 && io.index == 0 && io.location < SM_MAX_MRT) {
                    ss << "shared vec4 sm_vrs_out_" << io.location << "[256];\n";
                }
            }
        }
        if (is_mode4_only || enable_m5) {
            ss << "shared uint sm_fb_sub[8][2];\n";
            ss << "shared float sm_fb_wzmin[8];\n";
            ss << "shared float sm_fb_wzmax[8];\n";
            ss << "shared float sm_fb_tzmin;\n";
            ss << "shared float sm_fb_tzmax;\n";
            ss << "shared uint sm_fb_wcnt;\n";
        }
    }
    if (is_fused_vsfs) {
        ss << "shared vec4 sm_qv_smem[" << (6u * fused_stride) << "u];\n";
    } else if (is_mode5_only) {
        ss << "layout(std430, set = " << sm_set_idx << ", binding = 14) readonly buffer SmActiveTilesBuf { uint sm_active_tiles[]; };\n";
        if (batched_push)
            ss << "layout(std430, set = " << sm_set_idx << ", binding = 15) readonly buffer SmBatchPushBuf   { uint sm_bp_raw[]; };\n";
        if (batched_dyn_ubo) {
            ss << "layout(std430, set = " << sm_set_idx << ", binding = 16) readonly buffer SmBatchDynUboBuf { uint sm_dyn_raw[]; };\n";
            ss << "layout(std430, set = " << sm_set_idx << ", binding = 17) readonly buffer SmBatchDynOffBuf { uint sm_dyn_off[]; };\n";
        }
    } else {
        if (has_discard && !is_mode4_only) {
            ss << "shared uint sm_peel_any;\n";
            ss << "layout(std430, set = " << sm_set_idx << ", binding = 14) buffer SmActiveTilesBuf { uint sm_active_tiles[]; };\n";
        } else {
            ss << "layout(std430, set = " << sm_set_idx << ", binding = 14) readonly buffer SmActiveTilesBuf { uint sm_active_tiles[]; };\n";
        }
        if (batched_push)
            ss << "layout(std430, set = " << sm_set_idx << ", binding = 15) readonly buffer SmBatchPushBuf   { uint sm_bp_raw[]; };\n";
        if (batched_dyn_ubo) {
            ss << "layout(std430, set = " << sm_set_idx << ", binding = 16) readonly buffer SmBatchDynUboBuf { uint sm_dyn_raw[]; };\n";
            ss << "layout(std430, set = " << sm_set_idx << ", binding = 17) readonly buffer SmBatchDynOffBuf { uint sm_dyn_off[]; };\n";
        }
        ss << "layout(std430, set = " << sm_set_idx << ", binding = 18) buffer SmDispCmdBuf              { uint sm_disp_cmds[]; };\n";
        ss << "layout(std430, set = " << sm_set_idx << ", binding = 19) buffer SmOccQueryBuf             { uint sm_occ_counts[]; };\n";
    }
    ss << "\n";

    ss << "uint sm_quad_lane;\n";
    ss << "vec4 sm_gl_FragCoord;\n";
    ss << "bool sm_gl_FrontFacing = true;\n";
    ss << "float sm_gl_FragDepth = 0.0;\n";
    ss << "bool sm_gl_HelperInvocation = false;\n";
    ss << "int sm_gl_SampleMask[1];\n";
    ss << "int sm_gl_SampleMaskIn[1] = int[1](1);\n";
    ss << "int sm_gl_SampleID = 0;\n";
    ss << "vec2 sm_gl_SamplePosition = vec2(0.5);\n";
    ss << "int sm_gl_Layer = 0;\n";
    ss << "int sm_gl_ViewportIndex = 0;\n";
    ss << "int sm_gl_PrimitiveID = 0;\n";
    ss << "vec3 sm_gl_BaryCoord = vec3(1.0, 0.0, 0.0);\n";
    ss << "vec3 sm_gl_BaryCoordNoPersp = vec3(1.0, 0.0, 0.0);\n";
    ss << "bool sm_gl_FullyCoveredEXT = false;\n";
    ss << "int sm_gl_ShadingRateEXT = 0;\n";
    if (reads_clip_dist || reads_cull_dist) {
        ss << "float sm_gl_ClipDistance[8];\n";
        ss << "float sm_gl_CullDistance[8];\n";
    }
    ss << "bool sm_discarded = false;\n";
    if (!is_fused_vsfs && !is_mode4_only && !is_mode5_only) {
        ss << "bool sm_pf_msaa2 = false;\n";
        ss << "uint sm_pf_mask = 0u;\n";
    }
    ss << "bool sm_quad_any_alive() { uint _a = sm_gl_HelperInvocation ? 0u : 1u; _a |= subgroupQuadSwapHorizontal(_a); _a |= subgroupQuadSwapVertical(_a); return _a != 0u; }\n\n";

    // 1-cycle Branchless Hopper/Blackwell Quad Subgroup Derivatives:
    // NVIDIA hardware OpImageSampleImplicitLod / dFdx / dFdxCoarse use coarse quad differences
    // (lane1 - lane0 for dPdx, lane2 - lane0 for dPdy); explicit dFdxFine/dFdyFine use per-row/col swaps.
    // For spatial-packed 4x MSAA (extra_cfg & 0x01000000u), the 4 quad lanes hold the 4 Vulkan standard
    // sample positions of ONE logical pixel: d1 = 0.5*dx + 0.25*dy, d2 = -0.25*dx + 0.5*dy,
    // whose exact inverse Jacobian is dx = 1.6*d1 - 0.8*d2, dy = 0.8*d1 + 1.6*d2.
    // For spatial-packed 2x MSAA (extra_cfg & 0x04000000u):
    //   - Wave 3I Pixel-Frequency 2x MSAA (SM_M4_MSAA == 2u or sm_pf_msaa2 == true): each 4-lane quad IS a true
    //     2x2 logical-pixel quad at pixel centers, giving 1-cycle native hardware derivatives (v1 - v0, v2 - v0)!
    //   - sample_shading=false fallback (SM_M4_MSAA == 3u or !sm_pf_msaa2): active lanes 0&1 interpolate at pixel
    //     center, helper lane 2 at (X+1.5,Y+0.5), helper lane 3 at (X+0.5,Y+1.5) -> dFdx = v2 - v0, dFdy = v3 - v0.
    //   - sample_shading=true (extra_cfg & 0x02000000u != 0u): lane0=(0.75,0.75), lane1=(0.25,0.25), lane2=(0.75,0.25),
    //     d1 = -0.5*dx - 0.5*dy, d2 = -0.5*dy -> exact inverse Jacobian: dx = 2.0*(d2 - d1), dy = -2.0*d2.
    if (is_mode4_only) {
        auto emit_m4_deriv = [&](const char* ty) {
            ss << ty << " sm_dFdx(" << ty << " v) { " << ty << " v0 = subgroupQuadBroadcast(v, 0u); "
               << "if (SM_M4_MSAA == 0u || SM_M4_MSAA == 2u) return subgroupQuadBroadcast(v, 1u) - v0; "
               << "if (SM_M4_MSAA == 1u) return 1.6 * (subgroupQuadBroadcast(v, 1u) - v0) - 0.8 * (subgroupQuadBroadcast(v, 2u) - v0); "
               << "if ((sm_fs.extra_cfg & 0x01000000u) != 0u) { " << ty << " d2 = subgroupQuadBroadcast(v, 2u) - v0; if ((sm_fs.extra_cfg & 0x04000000u) != 0u) return ((sm_fs.extra_cfg & 0x02000000u) == 0u) ? d2 : (2.0 * (d2 - (subgroupQuadBroadcast(v, 1u) - v0))); return 1.6 * (subgroupQuadBroadcast(v, 1u) - v0) - 0.8 * d2; } "
               << "return subgroupQuadBroadcast(v, 1u) - v0; }\n";
        };
        auto emit_m4_derivy = [&](const char* ty) {
            ss << ty << " sm_dFdy(" << ty << " v) { " << ty << " v0 = subgroupQuadBroadcast(v, 0u); "
               << "if (SM_M4_MSAA == 0u || SM_M4_MSAA == 2u) return subgroupQuadBroadcast(v, 2u) - v0; "
               << "if (SM_M4_MSAA == 1u) return 0.8 * (subgroupQuadBroadcast(v, 1u) - v0) + 1.6 * (subgroupQuadBroadcast(v, 2u) - v0); "
               << "if ((sm_fs.extra_cfg & 0x01000000u) != 0u) { if ((sm_fs.extra_cfg & 0x04000000u) != 0u) return ((sm_fs.extra_cfg & 0x02000000u) == 0u) ? (subgroupQuadBroadcast(v, 3u) - v0) : (-2.0 * (subgroupQuadBroadcast(v, 2u) - v0)); return 0.8 * (subgroupQuadBroadcast(v, 1u) - v0) + 1.6 * (subgroupQuadBroadcast(v, 2u) - v0); } "
               << "return subgroupQuadBroadcast(v, 2u) - v0; }\n";
        };
        emit_m4_deriv("float"); emit_m4_deriv("vec2"); emit_m4_deriv("vec3"); emit_m4_deriv("vec4");
        emit_m4_derivy("float"); emit_m4_derivy("vec2"); emit_m4_derivy("vec3"); emit_m4_derivy("vec4");
        ss << "float sm_fwidth(float v) { return abs(sm_dFdx(v)) + abs(sm_dFdy(v)); }\n";
        ss << "vec2  sm_fwidth(vec2  v) { return abs(sm_dFdx(v)) + abs(sm_dFdy(v)); }\n";
        ss << "vec3  sm_fwidth(vec3  v) { return abs(sm_dFdx(v)) + abs(sm_dFdy(v)); }\n";
        ss << "vec4  sm_fwidth(vec4  v) { return abs(sm_dFdx(v)) + abs(sm_dFdy(v)); }\n";
        const std::string m4_any_msaa = "(SM_M4_MSAA == 1u || (SM_M4_MSAA == 3u && (sm_fs.extra_cfg & 0x01000000u) != 0u))";
        ss << "float sm_dFdxFine(float v) { if " << m4_any_msaa << " return sm_dFdx(v); return (subgroupQuadSwapHorizontal(v) - v) * (1.0 - 2.0 * float(sm_quad_lane & 1u)); }\n";
        ss << "vec2  sm_dFdxFine(vec2  v) { if " << m4_any_msaa << " return sm_dFdx(v); return (subgroupQuadSwapHorizontal(v) - v) * (1.0 - 2.0 * float(sm_quad_lane & 1u)); }\n";
        ss << "vec3  sm_dFdxFine(vec3  v) { if " << m4_any_msaa << " return sm_dFdx(v); return (subgroupQuadSwapHorizontal(v) - v) * (1.0 - 2.0 * float(sm_quad_lane & 1u)); }\n";
        ss << "vec4  sm_dFdxFine(vec4  v) { if " << m4_any_msaa << " return sm_dFdx(v); return (subgroupQuadSwapHorizontal(v) - v) * (1.0 - 2.0 * float(sm_quad_lane & 1u)); }\n";
        ss << "float sm_dFdyFine(float v) { if " << m4_any_msaa << " return sm_dFdy(v); return (subgroupQuadSwapVertical(v)   - v) * (1.0 - 2.0 * float((sm_quad_lane >> 1u) & 1u)); }\n";
        ss << "vec2  sm_dFdyFine(vec2  v) { if " << m4_any_msaa << " return sm_dFdy(v); return (subgroupQuadSwapVertical(v)   - v) * (1.0 - 2.0 * float((sm_quad_lane >> 1u) & 1u)); }\n";
        ss << "vec3  sm_dFdyFine(vec3  v) { if " << m4_any_msaa << " return sm_dFdy(v); return (subgroupQuadSwapVertical(v)   - v) * (1.0 - 2.0 * float((sm_quad_lane >> 1u) & 1u)); }\n";
        ss << "vec4  sm_dFdyFine(vec4  v) { if " << m4_any_msaa << " return sm_dFdy(v); return (subgroupQuadSwapVertical(v)   - v) * (1.0 - 2.0 * float((sm_quad_lane >> 1u) & 1u)); }\n";
        ss << "float sm_fwidthFine(float v) { return abs(sm_dFdxFine(v)) + abs(sm_dFdyFine(v)); }\n";
        ss << "vec2  sm_fwidthFine(vec2  v) { return abs(sm_dFdxFine(v)) + abs(sm_dFdyFine(v)); }\n";
        ss << "vec3  sm_fwidthFine(vec3  v) { return abs(sm_dFdxFine(v)) + abs(sm_dFdyFine(v)); }\n";
        ss << "vec4  sm_fwidthFine(vec4  v) { return abs(sm_dFdxFine(v)) + abs(sm_dFdyFine(v)); }\n\n";
    } else {
        const std::string msaa_cond = (!is_fused_vsfs && !is_mode5_only)
            ? "((!sm_pf_msaa2) && ((sm_fs.extra_cfg & 0x01000000u) != 0u))"
            : "((sm_fs.extra_cfg & 0x01000000u) != 0u)";
        ss << "float sm_dFdx(float v) { float v0 = subgroupQuadBroadcast(v, 0u); if " << msaa_cond << " { float d2 = subgroupQuadBroadcast(v, 2u) - v0; if ((sm_fs.extra_cfg & 0x04000000u) != 0u) return ((sm_fs.extra_cfg & 0x02000000u) == 0u) ? d2 : (2.0 * (d2 - (subgroupQuadBroadcast(v, 1u) - v0))); return 1.6 * (subgroupQuadBroadcast(v, 1u) - v0) - 0.8 * d2; } return subgroupQuadBroadcast(v, 1u) - v0; }\n";
        ss << "vec2  sm_dFdx(vec2  v) { vec2  v0 = subgroupQuadBroadcast(v, 0u); if " << msaa_cond << " { vec2  d2 = subgroupQuadBroadcast(v, 2u) - v0; if ((sm_fs.extra_cfg & 0x04000000u) != 0u) return ((sm_fs.extra_cfg & 0x02000000u) == 0u) ? d2 : (2.0 * (d2 - (subgroupQuadBroadcast(v, 1u) - v0))); return 1.6 * (subgroupQuadBroadcast(v, 1u) - v0) - 0.8 * d2; } return subgroupQuadBroadcast(v, 1u) - v0; }\n";
        ss << "vec3  sm_dFdx(vec3  v) { vec3  v0 = subgroupQuadBroadcast(v, 0u); if " << msaa_cond << " { vec3  d2 = subgroupQuadBroadcast(v, 2u) - v0; if ((sm_fs.extra_cfg & 0x04000000u) != 0u) return ((sm_fs.extra_cfg & 0x02000000u) == 0u) ? d2 : (2.0 * (d2 - (subgroupQuadBroadcast(v, 1u) - v0))); return 1.6 * (subgroupQuadBroadcast(v, 1u) - v0) - 0.8 * d2; } return subgroupQuadBroadcast(v, 1u) - v0; }\n";
        ss << "vec4  sm_dFdx(vec4  v) { vec4  v0 = subgroupQuadBroadcast(v, 0u); if " << msaa_cond << " { vec4  d2 = subgroupQuadBroadcast(v, 2u) - v0; if ((sm_fs.extra_cfg & 0x04000000u) != 0u) return ((sm_fs.extra_cfg & 0x02000000u) == 0u) ? d2 : (2.0 * (d2 - (subgroupQuadBroadcast(v, 1u) - v0))); return 1.6 * (subgroupQuadBroadcast(v, 1u) - v0) - 0.8 * d2; } return subgroupQuadBroadcast(v, 1u) - v0; }\n";
        ss << "float sm_dFdy(float v) { float v0 = subgroupQuadBroadcast(v, 0u); if " << msaa_cond << " { if ((sm_fs.extra_cfg & 0x04000000u) != 0u) return ((sm_fs.extra_cfg & 0x02000000u) == 0u) ? (subgroupQuadBroadcast(v, 3u) - v0) : (-2.0 * (subgroupQuadBroadcast(v, 2u) - v0)); return 0.8 * (subgroupQuadBroadcast(v, 1u) - v0) + 1.6 * (subgroupQuadBroadcast(v, 2u) - v0); } return subgroupQuadBroadcast(v, 2u) - v0; }\n";
        ss << "vec2  sm_dFdy(vec2  v) { vec2  v0 = subgroupQuadBroadcast(v, 0u); if " << msaa_cond << " { if ((sm_fs.extra_cfg & 0x04000000u) != 0u) return ((sm_fs.extra_cfg & 0x02000000u) == 0u) ? (subgroupQuadBroadcast(v, 3u) - v0) : (-2.0 * (subgroupQuadBroadcast(v, 2u) - v0)); return 0.8 * (subgroupQuadBroadcast(v, 1u) - v0) + 1.6 * (subgroupQuadBroadcast(v, 2u) - v0); } return subgroupQuadBroadcast(v, 2u) - v0; }\n";
        ss << "vec3  sm_dFdy(vec3  v) { vec3  v0 = subgroupQuadBroadcast(v, 0u); if " << msaa_cond << " { if ((sm_fs.extra_cfg & 0x04000000u) != 0u) return ((sm_fs.extra_cfg & 0x02000000u) == 0u) ? (subgroupQuadBroadcast(v, 3u) - v0) : (-2.0 * (subgroupQuadBroadcast(v, 2u) - v0)); return 0.8 * (subgroupQuadBroadcast(v, 1u) - v0) + 1.6 * (subgroupQuadBroadcast(v, 2u) - v0); } return subgroupQuadBroadcast(v, 2u) - v0; }\n";
        ss << "vec4  sm_dFdy(vec4  v) { vec4  v0 = subgroupQuadBroadcast(v, 0u); if " << msaa_cond << " { if ((sm_fs.extra_cfg & 0x04000000u) != 0u) return ((sm_fs.extra_cfg & 0x02000000u) == 0u) ? (subgroupQuadBroadcast(v, 3u) - v0) : (-2.0 * (subgroupQuadBroadcast(v, 2u) - v0)); return 0.8 * (subgroupQuadBroadcast(v, 1u) - v0) + 1.6 * (subgroupQuadBroadcast(v, 2u) - v0); } return subgroupQuadBroadcast(v, 2u) - v0; }\n";
        ss << "float sm_fwidth(float v) { return abs(sm_dFdx(v)) + abs(sm_dFdy(v)); }\n";
        ss << "vec2  sm_fwidth(vec2  v) { return abs(sm_dFdx(v)) + abs(sm_dFdy(v)); }\n";
        ss << "vec3  sm_fwidth(vec3  v) { return abs(sm_dFdx(v)) + abs(sm_dFdy(v)); }\n";
        ss << "vec4  sm_fwidth(vec4  v) { return abs(sm_dFdx(v)) + abs(sm_dFdy(v)); }\n";
        ss << "float sm_dFdxFine(float v) { if " << msaa_cond << " return sm_dFdx(v); return (subgroupQuadSwapHorizontal(v) - v) * (1.0 - 2.0 * float(sm_quad_lane & 1u)); }\n";
        ss << "vec2  sm_dFdxFine(vec2  v) { if " << msaa_cond << " return sm_dFdx(v); return (subgroupQuadSwapHorizontal(v) - v) * (1.0 - 2.0 * float(sm_quad_lane & 1u)); }\n";
        ss << "vec3  sm_dFdxFine(vec3  v) { if " << msaa_cond << " return sm_dFdx(v); return (subgroupQuadSwapHorizontal(v) - v) * (1.0 - 2.0 * float(sm_quad_lane & 1u)); }\n";
        ss << "vec4  sm_dFdxFine(vec4  v) { if " << msaa_cond << " return sm_dFdx(v); return (subgroupQuadSwapHorizontal(v) - v) * (1.0 - 2.0 * float(sm_quad_lane & 1u)); }\n";
        ss << "float sm_dFdyFine(float v) { if " << msaa_cond << " return sm_dFdy(v); return (subgroupQuadSwapVertical(v)   - v) * (1.0 - 2.0 * float((sm_quad_lane >> 1u) & 1u)); }\n";
        ss << "vec2  sm_dFdyFine(vec2  v) { if " << msaa_cond << " return sm_dFdy(v); return (subgroupQuadSwapVertical(v)   - v) * (1.0 - 2.0 * float((sm_quad_lane >> 1u) & 1u)); }\n";
        ss << "vec3  sm_dFdyFine(vec3  v) { if " << msaa_cond << " return sm_dFdy(v); return (subgroupQuadSwapVertical(v)   - v) * (1.0 - 2.0 * float((sm_quad_lane >> 1u) & 1u)); }\n";
        ss << "vec4  sm_dFdyFine(vec4  v) { if " << msaa_cond << " return sm_dFdy(v); return (subgroupQuadSwapVertical(v)   - v) * (1.0 - 2.0 * float((sm_quad_lane >> 1u) & 1u)); }\n";
        ss << "float sm_fwidthFine(float v) { return abs(sm_dFdxFine(v)) + abs(sm_dFdyFine(v)); }\n";
        ss << "vec2  sm_fwidthFine(vec2  v) { return abs(sm_dFdxFine(v)) + abs(sm_dFdyFine(v)); }\n";
        ss << "vec3  sm_fwidthFine(vec3  v) { return abs(sm_dFdxFine(v)) + abs(sm_dFdyFine(v)); }\n";
        ss << "vec4  sm_fwidthFine(vec4  v) { return abs(sm_dFdxFine(v)) + abs(sm_dFdyFine(v)); }\n\n";
    }
    if (enable_m4) {
        ss << "bool sm_fb_hiz_cull(uint wv, uint dop, float tz0, float tz1) {\n"
           << "    SmTriSetup zt = sm_tris[wv];\n"
           << "    float tmn = clamp(min(zt.v0.z, min(zt.v1.z, zt.v2.z)), 0.0, 1.0);\n"
           << "    float tmx = clamp(max(zt.v0.z, max(zt.v1.z, zt.v2.z)), 0.0, 1.0);\n"
           << "    return (dop == 1u && tmn >= tz1) || (dop == 3u && tmn > tz1) ||\n"
           << "           (dop == 4u && tmx <= tz0) || (dop == 6u && tmx < tz0) ||\n"
           << "           (dop == 2u && (tmx < tz0 || tmn > tz1));\n"
           << "}\n\n";
    }

    // Determine helper requirements (zero register bloat for opaque RGBA8/BGRA8 or Mode 5!)
    bool need_any_blend = false;
    bool need_any_rmw = false;
    bool need_dyn_fmt = false;
    bool need_srgb = false;
    bool need_r11g11b10 = false;
    bool need_logic_op = !is_mode5_only && hints.logic_op_en;
    if (!is_mode5_only) {
        for (const auto& io : outputs) {
            if (io.array_size == 0 && io.location < SM_MAX_MRT) {
                uint32_t kwm = hints.write_mask[io.location] & 0xFu;
                if (kwm == 0u) continue;
                if (hints.blend_en[io.location] && !hints.logic_op_en) { need_any_blend = true; need_any_rmw = true; }
                if (kwm != 0xFu) need_any_rmw = true;
                int fc = hints.rt_fmt[io.location];
                if (fc < 0) { need_dyn_fmt = true; need_any_rmw = true; need_srgb = true; need_r11g11b10 = true; }
                else {
                    if (fc == 2 || fc == 3) need_srgb = true;
                    if (fc == 5) need_r11g11b10 = true;
                }
            }
        }
    }

    if (!is_mode5_only) {
        ss << "vec4 sm_safe_f16(vec4 v) { bvec4 bad = bvec4(isnan(v.x)||isinf(v.x), isnan(v.y)||isinf(v.y), isnan(v.z)||isinf(v.z), isnan(v.w)||isinf(v.w)); return clamp(mix(v, vec4(0.0), bad), vec4(-65504.0), vec4(65504.0)); }\n";
        ss << "uint sm_f32_to_f16_rtz(float v) { uint u = floatBitsToUint(v); uint s = (u >> 16u) & 0x8000u; uint a = u & 0x7FFFFFFFu; uint e = a >> 23u; if (e < 113u) return s | uint(abs(v) * 16777216.0); return s | ((e - 112u) << 10u) | ((a >> 13u) & 0x3FFu); }\n";
        ss << "uint sm_pack_f16x2_rtz(vec2 v) { return sm_f32_to_f16_rtz(v.x) | (sm_f32_to_f16_rtz(v.y) << 16u); }\n";
        ss << "uint sm_unorm8_hw(float v) { return (min(4095u, uint(clamp(v, 0.0, 1.0) * 4096.0)) * 255u + 2047u) >> 12u; }\n";
        ss << "uint sm_pack_unorm4x8_hw(vec4 v) { uvec4 u = (min(uvec4(4095u), uvec4(clamp(v, 0.0, 1.0) * 4096.0)) * 255u + 2047u) >> 12u; return u.x | (u.y << 8u) | (u.z << 16u) | (u.w << 24u); }\n";
        ss << "uint sm_unorm10_hw(float v) { return (min(16383u, uint(clamp(v, 0.0, 1.0) * 16384.0)) * 1023u + 8191u) >> 14u; }\n";
    }
    if (need_logic_op) {
        ss << "uint sm_logic_op(uint op, uint s, uint d) {\n"
           << "    if (op == 0u)  return 0u;\n"
           << "    if (op == 1u)  return s & d;\n"
           << "    if (op == 2u)  return s & (~d);\n"
           << "    if (op == 3u)  return s;\n"
           << "    if (op == 4u)  return (~s) & d;\n"
           << "    if (op == 5u)  return d;\n"
           << "    if (op == 6u)  return s ^ d;\n"
           << "    if (op == 7u)  return s | d;\n"
           << "    if (op == 8u)  return ~(s | d);\n"
           << "    if (op == 9u)  return ~(s ^ d);\n"
           << "    if (op == 10u) return ~d;\n"
           << "    if (op == 11u) return s | (~d);\n"
           << "    if (op == 12u) return ~s;\n"
           << "    if (op == 13u) return (~s) | d;\n"
           << "    if (op == 14u) return ~(s & d);\n"
           << "    return 0xFFFFFFFFu;\n"
           << "}\n";
    }
    if (need_srgb) {
        ss << "const uint SM_SRGB_THR[256] = uint[256](\n"
           << "    2u,7u,12u,17u,22u,27u,32u,37u,42u,47u,52u,58u,63u,69u,75u,82u,\n"
           << "    88u,96u,103u,110u,118u,127u,136u,145u,154u,164u,174u,184u,196u,208u,218u,230u,\n"
           << "    244u,256u,268u,282u,296u,310u,324u,340u,356u,372u,388u,404u,420u,440u,456u,476u,\n"
           << "    492u,512u,532u,552u,572u,592u,616u,636u,660u,680u,704u,728u,752u,776u,800u,828u,\n"
           << "    852u,880u,904u,936u,960u,992u,1016u,1048u,1076u,1104u,1136u,1168u,1200u,1232u,1264u,1296u,\n"
           << "    1328u,1368u,1400u,1432u,1472u,1504u,1544u,1580u,1616u,1656u,1696u,1736u,1776u,1816u,1856u,1896u,\n"
           << "    1936u,1984u,2024u,2064u,2112u,2152u,2200u,2248u,2288u,2336u,2384u,2432u,2480u,2528u,2576u,2632u,\n"
           << "    2680u,2736u,2784u,2832u,2888u,2944u,2992u,3048u,3104u,3160u,3216u,3272u,3328u,3392u,3448u,3504u,\n"
           << "    3568u,3632u,3688u,3744u,3808u,3872u,3936u,4000u,4064u,4128u,4192u,4264u,4336u,4400u,4464u,4528u,\n"
           << "    4608u,4672u,4744u,4816u,4888u,4960u,5040u,5104u,5184u,5264u,5328u,5408u,5488u,5568u,5648u,5712u,\n"
           << "    5792u,5872u,5952u,6048u,6128u,6208u,6288u,6368u,6464u,6544u,6624u,6720u,6800u,6896u,6976u,7072u,\n"
           << "    7152u,7248u,7344u,7424u,7520u,7616u,7712u,7808u,7904u,8000u,8096u,8192u,8284u,8380u,8492u,8588u,\n"
           << "    8684u,8796u,8892u,8988u,9100u,9196u,9308u,9404u,9516u,9628u,9724u,9836u,9948u,10060u,10172u,10268u,\n"
           << "    10396u,10492u,10620u,10732u,10844u,10956u,11068u,11196u,11308u,11420u,11548u,11676u,11788u,11900u,12028u,12156u,\n"
           << "    12284u,12396u,12524u,12636u,12764u,12892u,13020u,13148u,13276u,13404u,13548u,13676u,13820u,13948u,14076u,14204u,\n"
           << "    14332u,14492u,14620u,14748u,14892u,15036u,15164u,15308u,15452u,15580u,15740u,15868u,16028u,16156u,16316u,16385u\n"
           << ");\n"
           << "uint sm_srgb8_hw(float x) {\n"
           << "    float c = isnan(x) ? 0.0 : clamp(x, 0.0, 1.0);\n"
           << "    uint q = min(16384u, uint(c * 16384.0));\n"
           << "    float s = (c <= 0.0031308) ? (c * 12.92) : fma(1.055, pow(c, 0.4166666567325592), -0.055);\n"
           << "    uint k = clamp(uint(fma(s, 255.0, 0.5)), 0u, 255u);\n"
           << "    if (k > 0u && q < SM_SRGB_THR[k - 1u]) k -= 1u;\n"
           << "    else if (k < 255u && q >= SM_SRGB_THR[k]) k += 1u;\n"
           << "    return k;\n"
           << "}\n"
           << "uint sm_srgb_alp_tr(uint idx) {\n"
           << "    if (idx < 8u) return (idx << 8u) + 129u + idx;\n"
           << "    if (idx < 16u) return (idx << 8u) + 130u + (idx & ~1u);\n"
           << "    if (idx < 32u) return (idx << 8u) + 132u + (idx & ~3u);\n"
           << "    if (idx < 64u) return (idx << 8u) + 136u + (idx & ~7u);\n"
           << "    if (idx < 127u) return (idx << 8u) + 144u + (idx & ~15u);\n"
           << "    if (idx == 127u) return 32784u;\n"
           << "    return (idx << 8u) + 272u + (((idx - 127u) >> 5u) << 5u);\n"
           << "}\n"
           << "uint sm_srgb_alpha_hw(float x) {\n"
           << "    float c = isnan(x) ? 0.0 : clamp(x, 0.0, 1.0);\n"
           << "    uint q = min(65535u, uint(c * 65536.0));\n"
           << "    if (q >= 65392u) return 255u;\n"
           << "    uint k = min(254u, q >> 8u);\n"
           << "    if (q >= sm_srgb_alp_tr(k)) return k + 1u;\n"
           << "    if (k > 0u && q < sm_srgb_alp_tr(k - 1u)) return k - 1u;\n"
           << "    return k;\n"
           << "}\n"
           << "uint sm_pack_srgb4x8_hw(vec4 v, bool bgra) {\n"
           << "    uint r = sm_srgb8_hw(v.r), g = sm_srgb8_hw(v.g), b = sm_srgb8_hw(v.b), a = sm_srgb_alpha_hw(v.a);\n"
           << "    return bgra ? (b | (g << 8u) | (r << 16u) | (a << 24u)) : (r | (g << 8u) | (b << 16u) | (a << 24u));\n"
           << "}\n"
           << "float sm_srgb_to_lin(float x) { return (x <= 0.04045) ? (x / 12.92) : pow((max(x, 0.0) + 0.055) / 1.055, 2.4); }\n";
    }
    if (need_r11g11b10) {
        ss << "uint sm_f32_to_uf11(float v) {\n"
           << "    if (isnan(v) || v <= 0.0) return 0u;\n"
           << "    if (isinf(v) || v >= 65024.0) return 0x7BFu;\n"
           << "    uint u = floatBitsToUint(v);\n"
           << "    uint e = (u >> 23u) & 255u;\n"
           << "    if (e < 113u) return uint(v * 1048576.0);\n"
           << "    return min(((e - 112u) << 6u) | ((u >> 17u) & 63u), 0x7BFu);\n"
           << "}\n"
           << "uint sm_f32_to_uf10(float v) {\n"
           << "    if (isnan(v) || v <= 0.0) return 0u;\n"
           << "    if (isinf(v) || v >= 64512.0) return 0x3DFu;\n"
           << "    uint u = floatBitsToUint(v);\n"
           << "    uint e = (u >> 23u) & 255u;\n"
           << "    if (e < 113u) return uint(v * 524288.0);\n"
           << "    return min(((e - 112u) << 5u) | ((u >> 18u) & 31u), 0x3DFu);\n"
           << "}\n"
           << "float sm_uf11_to_f32(uint v) { uint e = (v >> 6u) & 31u; uint m = v & 63u; if (e == 0u) return float(m) * exp2(-20.0); if (e == 31u) return 65024.0; return uintBitsToFloat(((e + 112u) << 23u) | (m << 17u)); }\n"
           << "float sm_uf10_to_f32(uint v) { uint e = (v >> 5u) & 31u; uint m = v & 31u; if (e == 0u) return float(m) * exp2(-19.0); if (e == 31u) return 64512.0; return uintBitsToFloat(((e + 112u) << 23u) | (m << 18u)); }\n";
    }
    if (need_dyn_fmt) {
        ss << "uint sm_pack_u32_fmt(vec4 c, uint fc) {\n"
           << "    if (fc == 5u)  return sm_f32_to_uf11(c.r) | (sm_f32_to_uf11(c.g) << 11u) | (sm_f32_to_uf10(c.b) << 22u);\n"
           << "    if (fc == 6u)  return floatBitsToUint((isnan(c.r) || isinf(c.r)) ? 0.0 : c.r);\n"
           << "    if (fc == 7u)  return sm_pack_f16x2_rtz(sm_safe_f16(c).rg);\n"
           << "    if (fc == 9u)  { vec4 cl = clamp(c, 0.0, 1.0); return sm_unorm10_hw(cl.r) | (sm_unorm10_hw(cl.g)<<10u) | (sm_unorm10_hw(cl.b)<<20u) | (uint(round(cl.a*3.0))<<30u); }\n"
           << "    if (fc == 11u) return uint(c.r);\n"
           << "    if (fc == 12u) return packSnorm4x8(clamp(c, -1.0, 1.0));\n"
           << "    if (fc == 13u) return packUnorm2x16(clamp(c.rg, 0.0, 1.0));\n"
           << "    if (fc == 14u) return packSnorm2x16(clamp(c.rg, -1.0, 1.0));\n"
           << "    c = clamp(c, 0.0, 1.0);\n"
           << "    if (fc == 2u || fc == 3u) return sm_pack_srgb4x8_hw(c, fc == 3u);\n"
           << "    if (fc == 1u) c = c.bgra;\n"
           << "    return sm_pack_unorm4x8_hw(c);\n"
           << "}\n";
    }
    if (need_any_rmw && need_dyn_fmt) {
        ss << "vec4 sm_unpack_u32_fmt(uint pk, uint fc) {\n"
           << "    if (fc == 5u)  return vec4(sm_uf11_to_f32(pk & 0x7FFu), sm_uf11_to_f32((pk>>11u) & 0x7FFu), sm_uf10_to_f32((pk>>22u) & 0x3FFu), 1.0);\n"
           << "    if (fc == 6u)  return vec4(uintBitsToFloat(pk), 0.0, 0.0, 1.0);\n"
           << "    if (fc == 7u)  return vec4(unpackHalf2x16(pk), 0.0, 1.0);\n"
           << "    if (fc == 9u)  return vec4(float(pk&1023u)/1023.0, float((pk>>10u)&1023u)/1023.0, float((pk>>20u)&1023u)/1023.0, float((pk>>30u)&3u)/3.0);\n"
           << "    if (fc == 12u) return unpackSnorm4x8(pk);\n"
           << "    if (fc == 13u) return vec4(unpackUnorm2x16(pk), 0.0, 1.0);\n"
           << "    if (fc == 14u) return vec4(unpackSnorm2x16(pk), 0.0, 1.0);\n"
           << "    vec4 c = unpackUnorm4x8(pk);\n"
           << "    if (fc == 1u || fc == 3u) c = c.bgra;\n"
           << "    if (fc == 2u || fc == 3u) c.rgb = vec3(sm_srgb_to_lin(c.r), sm_srgb_to_lin(c.g), sm_srgb_to_lin(c.b));\n"
           << "    return c;\n"
           << "}\n";
    }
    if (need_any_blend) {
        ss << "vec4 sm_blend_factor(uint f, vec4 src, vec4 dst, vec4 src1) {\n"
           << "    if (f == 0u)  return vec4(0.0);\n"
           << "    if (f == 1u)  return vec4(1.0);\n"
           << "    if (f == 2u)  return src;\n"
           << "    if (f == 3u)  return vec4(1.0) - src;\n"
           << "    if (f == 4u)  return dst;\n"
           << "    if (f == 5u)  return vec4(1.0) - dst;\n"
           << "    if (f == 6u)  return vec4(src.a);\n"
           << "    if (f == 7u)  return vec4(1.0 - src.a);\n"
           << "    if (f == 8u)  return vec4(dst.a);\n"
           << "    if (f == 9u)  return vec4(1.0 - dst.a);\n"
           << "    if (f == 10u) return sm_fs.blend_const;\n"
           << "    if (f == 11u) return vec4(1.0) - sm_fs.blend_const;\n"
           << "    if (f == 12u) return vec4(sm_fs.blend_const.a);\n"
           << "    if (f == 13u) return vec4(1.0 - sm_fs.blend_const.a);\n"
           << "    if (f == 14u) return vec4(vec3(min(src.a, 1.0 - dst.a)), 1.0);\n"
           << "    if (f == 15u) return src1;\n"
           << "    if (f == 16u) return vec4(1.0) - src1;\n"
           << "    if (f == 17u) return vec4(src1.a);\n"
           << "    if (f == 18u) return vec4(1.0 - src1.a);\n"
           << "    return vec4(1.0);\n"
           << "}\n"
           << "vec3 sm_blend_combine3(uint op, vec3 rs, vec3 rd, vec3 sf, vec3 df) {\n"
           << "    if (op == 1u) return rs * sf - rd * df;\n"
           << "    if (op == 2u) return rd * df - rs * sf;\n"
           << "    if (op == 3u) return min(rs, rd);\n"
           << "    if (op == 4u) return max(rs, rd);\n"
           << "    return rs * sf + rd * df;\n"
           << "}\n"
           << "float sm_blend_combine1(uint op, float rs, float rd, float sf, float df) {\n"
           << "    if (op == 1u) return rs * sf - rd * df;\n"
           << "    if (op == 2u) return rd * df - rs * sf;\n"
           << "    if (op == 3u) return min(rs, rd);\n"
           << "    if (op == 4u) return max(rs, rd);\n"
           << "    return rs * sf + rd * df;\n"
           << "}\n\n";
    }
    if (!is_mode5_only && hints.has_adv_blend) {
        // Khronos Vulkan Spec §29.1.2 VK_EXT_blend_operation_advanced (all 46 ops, exact HSL & overlap modes)
        ss << "float sm_hsl_lum(vec3 c) { return dot(c, vec3(0.3, 0.59, 0.11)); }\n"
           << "float sm_hsl_sat(vec3 c) { return max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b)); }\n"
           << "vec3 sm_hsl_clip(vec3 c) {\n"
           << "    float l = sm_hsl_lum(c), n = min(c.r, min(c.g, c.b)), x = max(c.r, max(c.g, c.b));\n"
           << "    if (n < 0.0 && l != n) c = vec3(l) + ((c - vec3(l)) * l) / (l - n);\n"
           << "    if (x > 1.0 && x != l) c = vec3(l) + ((c - vec3(l)) * (1.0 - l)) / (x - l);\n"
           << "    return c;\n"
           << "}\n"
           << "vec3 sm_hsl_setlum(vec3 c, float l) { return sm_hsl_clip(c + vec3(l - sm_hsl_lum(c))); }\n"
           << "vec3 sm_hsl_setsat(vec3 c, float s) {\n"
           << "    float mn = min(c.r, min(c.g, c.b)), mx = max(c.r, max(c.g, c.b));\n"
           << "    if (mx <= mn) return vec3(0.0);\n"
           << "    return (c - vec3(mn)) * (s / (mx - mn));\n"
           << "}\n"
           << "float sm_adv_chan(uint op, float cs, float cd) {\n"
           << "    if (op == 12u) return cs * cd;\n"
           << "    if (op == 13u) return cs + cd - cs * cd;\n"
           << "    if (op == 14u) return (cd <= 0.5) ? (2.0 * cs * cd) : (1.0 - 2.0 * (1.0 - cs) * (1.0 - cd));\n"
           << "    if (op == 15u) return min(cs, cd);\n"
           << "    if (op == 16u) return max(cs, cd);\n"
           << "    if (op == 17u) return (cd <= 0.0) ? 0.0 : ((cs >= 1.0) ? 1.0 : min(1.0, cd / (1.0 - cs)));\n"
           << "    if (op == 18u) return (cd >= 1.0) ? 1.0 : ((cs <= 0.0) ? 0.0 : (1.0 - min(1.0, (1.0 - cd) / cs)));\n"
           << "    if (op == 19u) return (cs <= 0.5) ? (2.0 * cs * cd) : (1.0 - 2.0 * (1.0 - cs) * (1.0 - cd));\n"
           << "    if (op == 20u) {\n"
           << "        if (cs <= 0.5) return cd - (1.0 - 2.0 * cs) * cd * (1.0 - cd);\n"
           << "        if (cd <= 0.25) return cd + (2.0 * cs - 1.0) * cd * ((16.0 * cd - 12.0) * cd + 3.0);\n"
           << "        return cd + (2.0 * cs - 1.0) * (sqrt(max(cd, 0.0)) - cd);\n"
           << "    }\n"
           << "    if (op == 21u) return abs(cd - cs);\n"
           << "    if (op == 22u) return cs + cd - 2.0 * cs * cd;\n"
           << "    if (op == 23u) return 1.0 - cd;\n"
           << "    if (op == 24u) return cs * (1.0 - cd);\n"
           << "    if (op == 25u) return min(1.0, cs + cd);\n"
           << "    if (op == 26u) return max(0.0, cs + cd - 1.0);\n"
           << "    if (op == 27u) return (cs <= 0.5) ? ((cs <= 0.0) ? 0.0 : (1.0 - min(1.0, (1.0 - cd) / (2.0 * cs))))\n"
           << "                                      : ((cs >= 1.0) ? 1.0 : min(1.0, cd / (2.0 * (1.0 - cs))));\n"
           << "    if (op == 28u) return clamp(2.0 * cs + cd - 1.0, 0.0, 1.0);\n"
           << "    if (op == 29u) return (2.0 * cs - 1.0 > cd) ? (2.0 * cs - 1.0) : ((2.0 * cs < cd) ? (2.0 * cs) : cd);\n"
           << "    if (op == 30u) return ((cs + cd) >= 1.0) ? 1.0 : 0.0;\n"
           << "    if (op == 41u) return clamp(0.5 + 2.0 * (cd - 0.5) * (cs - 0.5), 0.0, 1.0);\n"
           << "    if (op == 42u) return 1.0 - cd;\n"
           << "    return cs;\n"
           << "}\n"
           << "vec4 sm_adv_blend(uint op, vec4 src, vec4 dst, uint cfg) {\n"
           << "    bool src_pre = (cfg & 1u) != 0u;\n"
           << "    bool dst_pre = (cfg & 2u) != 0u;\n"
           << "    uint ov = (cfg >> 2u) & 3u;\n"
           << "    float as_v = clamp(src.a, 0.0, 1.0), ad_v = clamp(dst.a, 0.0, 1.0);\n"
           << "    vec3 sp = src_pre ? src.rgb : (src.rgb * as_v);\n"
           << "    vec3 dp = dst_pre ? dst.rgb : (dst.rgb * ad_v);\n"
           << "    vec3 cs = src_pre ? ((as_v > 0.0) ? clamp(src.rgb / as_v, 0.0, 1.0) : vec3(0.0)) : clamp(src.rgb, 0.0, 1.0);\n"
           << "    vec3 cd = dst_pre ? ((ad_v > 0.0) ? clamp(dst.rgb / ad_v, 0.0, 1.0) : vec3(0.0)) : clamp(dst.rgb, 0.0, 1.0);\n"
           << "    if (op == 35u) return vec4(sp + dp, as_v + ad_v);\n"
           << "    if (op == 36u) return min(vec4(1.0), vec4(sp + dp, as_v + ad_v));\n"
           << "    if (op == 37u) { float ra = min(1.0, as_v + ad_v); return vec4(min(vec3(ra), sp + dp), ra); }\n"
           << "    if (op == 38u) { float ra = min(1.0, as_v + ad_v); return vec4(max(vec3(0.0), vec3(ra) - ((vec3(as_v) - sp) + (vec3(ad_v) - dp))), ra); }\n"
           << "    if (op == 39u) return vec4(dp - sp, ad_v - as_v);\n"
           << "    if (op == 40u) return max(vec4(0.0), vec4(dp - sp, ad_v - as_v));\n"
           << "    if (op == 43u) return vec4(sp.r, dp.g, dp.b, ad_v);\n"
           << "    if (op == 44u) return vec4(dp.r, sp.g, dp.b, ad_v);\n"
           << "    if (op == 45u) return vec4(dp.r, dp.g, sp.b, ad_v);\n"
           << "    float p0, p1, p2;\n"
           << "    if (ov == 1u)      { p0 = max(as_v + ad_v - 1.0, 0.0); p1 = min(as_v, 1.0 - ad_v); p2 = min(ad_v, 1.0 - as_v); }\n"
           << "    else if (ov == 2u) { p0 = min(as_v, ad_v); p1 = max(as_v - ad_v, 0.0); p2 = max(ad_v - as_v, 0.0); }\n"
           << "    else               { p0 = as_v * ad_v; p1 = as_v * (1.0 - ad_v); p2 = ad_v * (1.0 - as_v); }\n"
           << "    float X = 1.0, Y = 1.0, Z = 1.0;\n"
           << "    vec3 f = vec3(0.0);\n"
           << "    if (op == 0u)      { X = 0.0; Y = 0.0; Z = 0.0; }\n"
           << "    else if (op == 1u) { Y = 1.0; Z = 0.0; f = cs; }\n"
           << "    else if (op == 2u) { Y = 0.0; Z = 1.0; f = cd; }\n"
           << "    else if (op == 3u) { f = cs; }\n"
           << "    else if (op == 4u) { f = cd; }\n"
           << "    else if (op == 5u) { Y = 0.0; Z = 0.0; f = cs; }\n"
           << "    else if (op == 6u) { Y = 0.0; Z = 0.0; f = cd; }\n"
           << "    else if (op == 7u) { X = 0.0; Y = 1.0; Z = 0.0; }\n"
           << "    else if (op == 8u) { X = 0.0; Y = 0.0; Z = 1.0; }\n"
           << "    else if (op == 9u) { Y = 0.0; Z = 1.0; f = cs; }\n"
           << "    else if (op == 10u){ Y = 1.0; Z = 0.0; f = cd; }\n"
           << "    else if (op == 11u){ X = 0.0; Y = 1.0; Z = 1.0; }\n"
           << "    else if (op == 31u){ f = sm_hsl_setlum(sm_hsl_setsat(cs, sm_hsl_sat(cd)), sm_hsl_lum(cd)); }\n"
           << "    else if (op == 32u){ f = sm_hsl_setlum(sm_hsl_setsat(cd, sm_hsl_sat(cs)), sm_hsl_lum(cd)); }\n"
           << "    else if (op == 33u){ f = sm_hsl_setlum(cs, sm_hsl_lum(cd)); }\n"
           << "    else if (op == 34u){ f = sm_hsl_setlum(cd, sm_hsl_lum(cs)); }\n"
           << "    else {\n"
           << "        if (op == 23u || op == 24u || op == 41u) Y = 0.0;\n"
           << "        f = vec3(sm_adv_chan(op, cs.r, cd.r), sm_adv_chan(op, cs.g, cd.g), sm_adv_chan(op, cs.b, cd.b));\n"
           << "    }\n"
           << "    return vec4(f * p0 + Y * cs * p1 + Z * cd * p2, X * p0 + Y * p1 + Z * p2);\n"
           << "}\n\n";
    }
    if (hints.has_vrs) {
        ss << "uvec2 sm_vrs_comb(uint op, uvec2 a, uvec2 b) {\n"
           << "    if (op == 1u) return b;\n"
           << "    if (op == 2u) return min(a, b);\n"
           << "    if (op == 3u) return max(a, b);\n"
           << "    if (op == 4u) return min(a * b, uvec2(4u));\n"
           << "    return a;\n"
           << "}\n"
           << "uint sm_vrs_log2(uint v) { return (v >= 4u) ? 2u : ((v >= 2u) ? 1u : 0u); }\n\n";
    }
    if (!is_mode5_only && hints.stencil_en) {
        ss << "bool sm_stencil_cmp(uint op, uint ref_m, uint val_m) {\n"
           << "    if (op == 0u) return false;\n"
           << "    if (op == 1u) return ref_m <  val_m;\n"
           << "    if (op == 2u) return ref_m == val_m;\n"
           << "    if (op == 3u) return ref_m <= val_m;\n"
           << "    if (op == 4u) return ref_m >  val_m;\n"
           << "    if (op == 5u) return ref_m != val_m;\n"
           << "    if (op == 6u) return ref_m >= val_m;\n"
           << "    return true;\n"
           << "}\n"
           << "uint sm_stencil_apply(uint op, uint cur, uint ref) {\n"
           << "    if (op == 1u) return 0u;\n"
           << "    if (op == 2u) return ref;\n"
           << "    if (op == 3u) return min(cur + 1u, 255u);\n"
           << "    if (op == 4u) return (cur > 0u) ? (cur - 1u) : 0u;\n"
           << "    if (op == 5u) return (~cur) & 0xFFu;\n"
           << "    if (op == 6u) return (cur + 1u) & 0xFFu;\n"
           << "    if (op == 7u) return (cur - 1u) & 0xFFu;\n"
           << "    return cur;\n"
           << "}\n\n";
    }

    bool uses_flat_or_primid = reads_clip_dist || reads_cull_dist ||
                               (body.find("sm_gl_PrimitiveID") != std::string::npos) ||
                               (body.find("sm_gl_BaryCoord") != std::string::npos);
    for (const auto& io : inputs) {
        if (io.is_flat || io.is_pervertex || io.basetype == SPVC_BASETYPE_INT32 || io.basetype == SPVC_BASETYPE_UINT32 ||
            io.basetype == SPVC_BASETYPE_INT16 || io.basetype == SPVC_BASETYPE_UINT16) {
            uses_flat_or_primid = true;
            break;
        }
    }
    if (out_uses_flat_or_primid) *out_uses_flat_or_primid = uses_flat_or_primid;

    // Vulkan Spec (Helper Invocations): helper lanes must never execute storage/image/atomic side effects.
    if (fs_has_side_effects && fs_needs_quad_helpers) {
        body = std::regex_replace(
            body,
            std::regex(R"(((?:imageStore|atomicAdd|atomicMin|atomicMax|atomicAnd|atomicOr|atomicXor|atomicExchange|atomicCompSwap)\s*\([^;]*\)\s*;))"),
            "if (!sm_gl_HelperInvocation) { $1 }");
    }
    // Wave 3I-4A: Quad-Safe Early-Return on `discard;` / `demote;` (opt-in: ACU shadow foliage discards at tail!).
    const bool kDiscardRet = sm_config().discard_ret;
    if (has_discard && !fs_has_side_effects && kDiscardRet) {
        size_t mp = body.find("void sm_user_fs_main()");
        if (mp != std::string::npos) {
            size_t ob = body.find('{', mp);
            if (ob != std::string::npos) {
                int bd = 1;
                size_t cur = ob + 1;
                while (cur < body.size() && bd > 0) {
                    if (body[cur] == '{') bd++;
                    else if (body[cur] == '}') bd--;
                    cur++;
                }
                if (bd == 0) {
                    const std::string needle = "{ sm_discarded = true; sm_gl_HelperInvocation = true; }";
                    const std::string repl = fs_needs_quad_helpers
                        ? "{ sm_discarded = true; sm_gl_HelperInvocation = true; if (!sm_quad_any_alive()) return; }"
                        : "{ sm_discarded = true; sm_gl_HelperInvocation = true; return; }";
                    std::string main_slice = body.substr(ob, cur - ob);
                    size_t rp = 0;
                    while ((rp = main_slice.find(needle, rp)) != std::string::npos) {
                        main_slice.replace(rp, needle.size(), repl);
                        rp += repl.size();
                    }
                    body.replace(ob, cur - ob, main_slice);
                }
            }
        }
    }
    // Wave 3I-6: Detect trivial `sm_gl_FragDepth = sm_io_in_X;` depth-only shader (enables 1-pass direct loop + vertex-minmax Hi-Z!).
    bool trivial_fdepth_io = false;
    uint32_t tf_off = 1u;
    uint32_t tf_comp = 0u;
    bool tf_nopersp = false;
    const bool kNoTrivialFd = sm_config().no_trivial_fd;
    if (!kNoTrivialFd && is_mode4_only && enable_m4 && uses_frag_depth && !early_any_blend && !has_discard &&
        !fs_needs_quad_helpers && !fs_has_side_effects && !hints.logic_op_en) {
        size_t mp = body.find("void sm_user_fs_main()");
        if (mp != std::string::npos) {
            size_t ob = body.find('{', mp);
            if (ob != std::string::npos) {
                int bd = 1;
                size_t cur = ob + 1;
                while (cur < body.size() && bd > 0) {
                    if (body[cur] == '{') bd++;
                    else if (body[cur] == '}') bd--;
                    cur++;
                }
                if (bd == 0) {
                    std::string main_slice = body.substr(ob, cur - ob);
                    std::smatch m;
                    std::regex re_tfd(R"(^\{\s*sm_gl_FragDepth\s*=\s*(sm_io_in_\d+)(?:\.([xyzw]))?\s*;\s*\}$)");
                    if (std::regex_match(main_slice, m, re_tfd)) {
                        std::string vnm = m[1].str();
                        uint32_t swc = m[2].matched ? (uint32_t)std::string("xyzw").find(m[2].str()[0]) : 0u;
                        for (const auto& io : inputs) {
                            if (io.name == vnm && io.array_size == 0u && io.columns <= 1u &&
                                !io.is_flat && io.basetype == SPVC_BASETYPE_FP32 &&
                                io.location < SM_MAX_VARYINGS && (io.component + swc) < 4u) {
                                trivial_fdepth_io = true;
                                tf_off = 1u + io.location;
                                tf_comp = io.component + swc;
                                tf_nopersp = io.is_noperspective;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    if (is_fused_vsfs) {
        ss << "vec4 sm_gl_Position;\n"
           << "int  sm_vidx;\n"
           << "int  sm_iidx;\n"
           << "int  sm_base_vertex;\n"
           << "int  sm_base_instance;\n\n";
        ss << vs_body << "\n\n";
        ss << "void sm_run_fused_quad_vert(uint gid) {\n"
           << "    sm_base_instance = int(sm_fs.qv_finst);\n"
           << "    sm_base_vertex   = int(sm_fs.qv_fvert);\n"
           << "    sm_iidx          = int(sm_fs.qv_finst);\n"
           << "    sm_vidx          = int(sm_fs.qv_fvert + gid);\n";
        if (fmeta.vb_count >= 1u)
            ss << "    SmQuadVbU32 _sm_qvb0 = SmQuadVbU32(packUint2x32(uvec2(sm_fs.qv_vb0_lo, sm_fs.qv_vb0_hi)));\n";
        if (fmeta.vb_count >= 2u)
            ss << "    SmQuadVbU32 _sm_qvb1 = SmQuadVbU32(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        for (const auto& io : vs_inputs) {
            uint32_t ncols = std::max(1u, io.columns);
            uint32_t loc_step = (io.basetype == SPVC_BASETYPE_FP64 && io.vecsize >= 3u) ? 2u : 1u;
            for (uint32_t col = 0; col < ncols; ++col) {
                uint32_t target_loc = io.location + col * loc_step;
                const VkVertexInputAttributeDescription* found = nullptr;
                for (const auto& a : fused_vs->vtx_in->attrs) {
                    if (a.location == target_loc) { found = &a; break; }
                }
                if (found) {
                    ReflectedIO col_io = io;
                    col_io.location = target_loc;
                    col_io.columns = 1;
                    if (ncols > 1u) {
                        col_io.name = io.name + "[" + std::to_string(col) + "]";
                        col_io.glsl_type = glsl_type_str(io.basetype, io.vecsize);
                    }
                    int slot = (fmeta.vb_count >= 2u && fmeta.vb_binds[1] == (uint8_t)found->binding) ? 1 : 0;
                    std::string bda_arr    = (slot == 0) ? "_sm_qvb0.w" : "_sm_qvb1.w";
                    std::string bda_off    = (slot == 0) ? "((sm_fs.qv_vcount >> 16u) & 3u)" : "((sm_fs.qv_vcount >> 18u) & 3u)";
                    std::string bda_stride = (slot == 0) ? "sm_fs.qv_vb0_stride" : "sm_fs.qv_vb1_stride";
                    std::string bda_icond  = (slot == 0) ? "((sm_fs.qv_vcount & 256u) != 0u)" : "((sm_fs.qv_vcount & 512u) != 0u)";
                    ss << emit_attr_unpack(col_io, found, 1u, bda_arr, bda_off, bda_stride, bda_icond, "sm_fs.qv_finst");
                }
            }
        }
        ss << "    sm_user_vs_main();\n"
           << "    uint base_slot = gid * " << fused_stride << "u;\n"
           << "    sm_qv_smem[base_slot] = sm_gl_Position;\n";
        for (uint32_t k = 1u; k < fused_stride; ++k)
            ss << "    sm_qv_smem[base_slot + " << k << "u] = vec4(0.0);\n";
        const char* vcomps = "xyzw";
        std::unordered_map<uint32_t, std::vector<const ReflectedIO*>> vloc_map;
        for (const auto& io : vs_outputs) {
            if (io.array_size == 0 && io.columns <= 1u) {
                if (1u + io.location < fused_stride) vloc_map[io.location].push_back(&io);
            } else {
                uint32_t n = (io.array_size > 0) ? io.array_size : io.columns;
                for (uint32_t a = 0; a < n; ++a) {
                    uint32_t loc = io.location + a;
                    if (1u + loc >= fused_stride) continue;
                    std::string expr = io.name + "[" + std::to_string(a) + "]";
                    ss << "    sm_qv_smem[base_slot + " << (1u + loc) << "u] = "
                       << pack_varying_to_vec4(expr, io.basetype, io.vecsize) << ";\n";
                }
            }
        }
        for (const auto& kv : vloc_map) {
            uint32_t loc = kv.first;
            if (kv.second.size() == 1 && kv.second[0]->component == 0) {
                const ReflectedIO* p = kv.second[0];
                ss << "    sm_qv_smem[base_slot + " << (1u + loc) << "u] = "
                   << pack_varying_to_vec4(p->name, p->basetype, p->vecsize) << ";\n";
            } else {
                ss << "    {\n        vec4 _v = vec4(0.0);\n";
                for (const ReflectedIO* p : kv.second) {
                    std::string expr = p->name;
                    if (p->basetype == SPVC_BASETYPE_INT32) expr = "intBitsToFloat(" + expr + ")";
                    else if (p->basetype == SPVC_BASETYPE_UINT32) expr = "uintBitsToFloat(" + expr + ")";
                    else if (p->basetype == SPVC_BASETYPE_FP16) expr = (p->vecsize == 1 ? std::string("float(") : ("vec" + std::to_string(p->vecsize) + "(")) + expr + ")";
                    else if (p->basetype == SPVC_BASETYPE_INT16) expr = "intBitsToFloat(" + (p->vecsize == 1 ? std::string("int(") : ("ivec" + std::to_string(p->vecsize) + "(")) + expr + "))";
                    else if (p->basetype == SPVC_BASETYPE_UINT16) expr = "uintBitsToFloat(" + (p->vecsize == 1 ? std::string("uint(") : ("uvec" + std::to_string(p->vecsize) + "(")) + expr + "))";
                    std::string s = ".";
                    for (uint32_t c = 0; c < p->vecsize && (p->component + c) < 4; ++c) s += vcomps[p->component + c];
                    ss << "        _v" << s << " = " << expr << ";\n";
                }
                ss << "        sm_qv_smem[base_slot + " << (1u + loc) << "u] = _v;\n    }\n";
            }
        }
        ss << "}\n\n";
    }

    ss << body << "\n\n";

    auto sm_body_uses_ident = [&](const std::string& id) -> bool {
        if (id.empty()) return true;
        auto is_id = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; };
        size_t fn_start = body.find("void sm_user_fs_main()");
        if (fn_start == std::string::npos) fn_start = 0;
        // Also scan any helper functions declared before sm_user_fs_main() by checking inside function bodies (depth > 0 after ')')
        size_t pos = fn_start;
        while (pos < body.size()) {
            size_t f = body.find(id, pos);
            if (f == std::string::npos) break;
            bool lb = (f == 0) || (!is_id(body[f - 1]) && body[f - 1] != '.');
            bool rb = (f + id.size() >= body.size()) || !is_id(body[f + id.size()]);
            if (lb && rb) return true;
            pos = f + 1;
        }
        // Check if any helper function precedes sm_user_fs_main()
        if (fn_start > 0 && body.find('(', 0) < fn_start) {
            int depth = 0;
            bool after_paren = false;
            for (size_t i = 0; i < fn_start; ++i) {
                char c = body[i];
                if (c == ')') after_paren = true;
                else if (c == ';') after_paren = false;
                else if (c == '{') { if (after_paren || depth > 0) depth++; }
                else if (c == '}') { if (depth > 0) { depth--; if (depth == 0) after_paren = false; } }
                else if (depth > 0 && i + id.size() <= fn_start && body.compare(i, id.size(), id) == 0) {
                    bool lb = (i == 0) || (!is_id(body[i - 1]) && body[i - 1] != '.');
                    bool rb = (i + id.size() >= fn_start) || !is_id(body[i + id.size()]);
                    if (lb && rb) return true;
                }
            }
        }
        return false;
    };

    // Locate optional Dual-Source Blending secondary color output (layout(location = 0, index = 1))
    const ReflectedIO* dual_src1 = nullptr;
    for (const auto& io : outputs) {
        if (io.array_size == 0 && io.location == 0 && io.index == 1) {
            dual_src1 = &io;
            break;
        }
    }

    const bool sp_peel_capable = (has_discard || need_any_blend);
    if ((!sp_peel_capable && !can_fused_depth_m4) || !need_any_blend) bacc_rts.clear();

    auto emit_rt_pack_write = [&](int rt_i, int kfc, uint32_t kwm, const std::string& buf, const std::string& ind, bool f16_rn = false) {
        auto apply_u32_lop = [&](const std::string& sw_expr, bool bgra_order) {
            if (!hints.logic_op_en) {
                ss << ind << buf << "[rpidx] = " << sw_expr << ";\n";
            } else {
                uint32_t bmask = 0;
                if (!bgra_order) {
                    if (kwm & 1u) bmask |= 0x000000FFu;
                    if (kwm & 2u) bmask |= 0x0000FF00u;
                    if (kwm & 4u) bmask |= 0x00FF0000u;
                    if (kwm & 8u) bmask |= 0xFF000000u;
                } else {
                    if (kwm & 4u) bmask |= 0x000000FFu;
                    if (kwm & 2u) bmask |= 0x0000FF00u;
                    if (kwm & 1u) bmask |= 0x00FF0000u;
                    if (kwm & 8u) bmask |= 0xFF000000u;
                }
                ss << ind << "{ uint sw = " << sw_expr << "; uint dw = " << buf << "[rpidx]; uint lw = sm_logic_op(" << hints.logic_op << "u, sw, dw); "
                   << buf << "[rpidx] = (dw & ~" << bmask << "u) | (lw & " << bmask << "u); }\n";
            }
        };
        if (kfc >= 0) {
            if (kfc == 0)      apply_u32_lop("sm_pack_unorm4x8_hw(out_c)", false);
            else if (kfc == 1) apply_u32_lop("sm_pack_unorm4x8_hw(out_c.bgra)", true);
            else if (kfc == 2) apply_u32_lop("sm_pack_srgb4x8_hw(out_c, false)", false);
            else if (kfc == 3) apply_u32_lop("sm_pack_srgb4x8_hw(out_c, true)", true);
            else if (kfc == 4) {
                const char* pf = f16_rn ? "packHalf2x16" : "sm_pack_f16x2_rtz";
                ss << ind << "{ vec4 s16 = sm_safe_f16(out_c); " << buf << "[rpidx*2u] = " << pf << "(s16.rg); " << buf << "[rpidx*2u+1u] = " << pf << "(s16.ba); }\n";
            }
            else if (kfc == 5) ss << ind << buf << "[rpidx] = sm_f32_to_uf11(out_c.r) | (sm_f32_to_uf11(out_c.g) << 11u) | (sm_f32_to_uf10(out_c.b) << 22u);\n";
            else if (kfc == 6) ss << ind << buf << "[rpidx] = floatBitsToUint((isnan(out_c.r) || isinf(out_c.r)) ? 0.0 : out_c.r);\n";
            else if (kfc == 7) ss << ind << buf << "[rpidx] = " << (f16_rn ? "packHalf2x16" : "sm_pack_f16x2_rtz") << "(sm_safe_f16(out_c).rg);\n";
            else if (kfc == 8) ss << ind << buf << "[rpidx*4u]=floatBitsToUint(out_c.r); " << buf << "[rpidx*4u+1u]=floatBitsToUint(out_c.g); " << buf << "[rpidx*4u+2u]=floatBitsToUint(out_c.b); " << buf << "[rpidx*4u+3u]=floatBitsToUint(out_c.a);\n";
            else if (kfc == 9) { ss << ind << "{ vec4 cl = clamp(out_c, 0.0, 1.0); uint sw9 = sm_unorm10_hw(cl.r)|(sm_unorm10_hw(cl.g)<<10u)|(sm_unorm10_hw(cl.b)<<20u)|(uint(round(cl.a*3.0))<<30u);\n";
                if (hints.logic_op_en) ss << ind << buf << "[rpidx] = sm_logic_op(" << hints.logic_op << "u, sw9, " << buf << "[rpidx]); }\n";
                else ss << ind << buf << "[rpidx] = sw9; }\n"; }
            else if (kfc == 10) ss << ind << buf << "[rpidx*2u] = floatBitsToUint(out_c.r); " << buf << "[rpidx*2u+1u] = floatBitsToUint(out_c.g);\n";
            else if (kfc == 12) apply_u32_lop("packSnorm4x8(clamp(out_c, -1.0, 1.0))", false);
            else if (kfc == 13) { uint32_t m13 = ((kwm&1u)?0xFFFFu:0u)|((kwm&2u)?0xFFFF0000u:0u);
                if (hints.logic_op_en) ss << ind << "{ uint sw=packUnorm2x16(clamp(out_c.rg,0.0,1.0)); uint dw=" << buf << "[rpidx]; " << buf << "[rpidx]=(dw&~" << m13 << "u)|(sm_logic_op(" << hints.logic_op << "u,sw,dw)&" << m13 << "u); }\n";
                else ss << ind << buf << "[rpidx] = packUnorm2x16(clamp(out_c.rg, 0.0, 1.0));\n"; }
            else if (kfc == 14) { uint32_t m14 = ((kwm&1u)?0xFFFFu:0u)|((kwm&2u)?0xFFFF0000u:0u);
                if (hints.logic_op_en) ss << ind << "{ uint sw=packSnorm2x16(clamp(out_c.rg,-1.0,1.0)); uint dw=" << buf << "[rpidx]; " << buf << "[rpidx]=(dw&~" << m14 << "u)|(sm_logic_op(" << hints.logic_op << "u,sw,dw)&" << m14 << "u); }\n";
                else ss << ind << buf << "[rpidx] = packSnorm2x16(clamp(out_c.rg, -1.0, 1.0));\n"; }
            else if (kfc == 15) {
                if (hints.logic_op_en) ss << ind << buf << "[rpidx*2u]=sm_logic_op(" << hints.logic_op << "u,packUnorm2x16(clamp(out_c.rg,0.0,1.0))," << buf << "[rpidx*2u]); " << buf << "[rpidx*2u+1u]=sm_logic_op(" << hints.logic_op << "u,packUnorm2x16(clamp(out_c.ba,0.0,1.0))," << buf << "[rpidx*2u+1u]);\n";
                else ss << ind << buf << "[rpidx*2u] = packUnorm2x16(clamp(out_c.rg, 0.0, 1.0)); " << buf << "[rpidx*2u+1u] = packUnorm2x16(clamp(out_c.ba, 0.0, 1.0));\n"; }
            else if (kfc == 16) {
                if (hints.logic_op_en) ss << ind << buf << "[rpidx*2u]=sm_logic_op(" << hints.logic_op << "u,packSnorm2x16(clamp(out_c.rg,-1.0,1.0))," << buf << "[rpidx*2u]); " << buf << "[rpidx*2u+1u]=sm_logic_op(" << hints.logic_op << "u,packSnorm2x16(clamp(out_c.ba,-1.0,1.0))," << buf << "[rpidx*2u+1u]);\n";
                else ss << ind << buf << "[rpidx*2u] = packSnorm2x16(clamp(out_c.rg, -1.0, 1.0)); " << buf << "[rpidx*2u+1u] = packSnorm2x16(clamp(out_c.ba, -1.0, 1.0));\n"; }
            else if (kfc == 17) ss << ind << "{ uint sh=(rpidx&3u)<<3u; uint v8=sm_unorm8_hw(out_c.r)&0xFFu; " << (hints.logic_op_en ? ("v8=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v8,(" + buf + "[rpidx>>2u]>>sh)&0xFFu)&0xFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>2u],~(0xFFu<<sh)); atomicOr(" << buf << "[rpidx>>2u],v8<<sh); }\n";
            else if (kfc == 21) ss << ind << "{ uint sh=(rpidx&3u)<<3u; uint v8=uint(int(round(clamp(out_c.r,-1.0,1.0)*127.0)))&0xFFu; " << (hints.logic_op_en ? ("v8=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v8,(" + buf + "[rpidx>>2u]>>sh)&0xFFu)&0xFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>2u],~(0xFFu<<sh)); atomicOr(" << buf << "[rpidx>>2u],v8<<sh); }\n";
            else if (kfc == 18) ss << ind << "{ uint sh=(rpidx&1u)<<4u; uint v16=(sm_unorm8_hw(out_c.r)&0xFFu)|((sm_unorm8_hw(out_c.g)&0xFFu)<<8u); " << (hints.logic_op_en ? ("v16=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v16,(" + buf + "[rpidx>>1u]>>sh)&0xFFFFu)&0xFFFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
            else if (kfc == 22) ss << ind << "{ uint sh=(rpidx&1u)<<4u; uint v16=(uint(int(round(clamp(out_c.r,-1.0,1.0)*127.0)))&0xFFu)|((uint(int(round(clamp(out_c.g,-1.0,1.0)*127.0)))&0xFFu)<<8u); " << (hints.logic_op_en ? ("v16=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v16,(" + buf + "[rpidx>>1u]>>sh)&0xFFFFu)&0xFFFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
            else if (kfc == 19) ss << ind << "{ uint sh=(rpidx&1u)<<4u; uint v16=" << (f16_rn ? "packHalf2x16(vec2(sm_safe_f16(out_c).r, 0.0))" : "sm_f32_to_f16_rtz(sm_safe_f16(out_c).r)") << "&0xFFFFu; atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
            else if (kfc == 20) ss << ind << "{ uint sh=(rpidx&1u)<<4u; uint v16=uint(round(clamp(out_c.r,0.0,1.0)*65535.0))&0xFFFFu; " << (hints.logic_op_en ? ("v16=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v16,(" + buf + "[rpidx>>1u]>>sh)&0xFFFFu)&0xFFFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
            else if (kfc == 23) ss << ind << "{ uint sh=(rpidx&1u)<<4u; uint v16=uint(int(round(clamp(out_c.r,-1.0,1.0)*32767.0)))&0xFFFFu; " << (hints.logic_op_en ? ("v16=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v16,(" + buf + "[rpidx>>1u]>>sh)&0xFFFFu)&0xFFFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
            else if (kfc == 31) ss << ind << "{ uint sh=(rpidx&1u)<<4u; vec3 c=clamp(out_c.rgb,0.0,1.0); uint v16=(uint(round(c.r*31.0))<<11u)|(uint(round(c.g*63.0))<<5u)|uint(round(c.b*31.0)); " << (hints.logic_op_en ? ("v16=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v16,(" + buf + "[rpidx>>1u]>>sh)&0xFFFFu)&0xFFFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
            else if (kfc == 32) ss << ind << "{ uint sh=(rpidx&1u)<<4u; vec4 c=clamp(out_c,0.0,1.0); uint v16=(uint(round(c.r*15.0))<<12u)|(uint(round(c.g*15.0))<<8u)|(uint(round(c.b*15.0))<<4u)|uint(round(c.a*15.0)); " << (hints.logic_op_en ? ("v16=sm_logic_op(" + std::to_string(hints.logic_op) + "u,v16,(" + buf + "[rpidx>>1u]>>sh)&0xFFFFu)&0xFFFFu; ") : "") << "atomicAnd(" << buf << "[rpidx>>1u],~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u],v16<<sh); }\n";
        } else {
            const char* pf = f16_rn ? "packHalf2x16" : "sm_pack_f16x2_rtz";
            ss << ind << "if (fc == 4u)       { vec4 s16 = sm_safe_f16(out_c); " << buf << "[rpidx*2u] = " << pf << "(s16.rg); " << buf << "[rpidx*2u+1u] = " << pf << "(s16.ba); }\n";
            ss << ind << "else if (fc == 10u) { " << buf << "[rpidx*2u] = floatBitsToUint(out_c.r); " << buf << "[rpidx*2u+1u] = floatBitsToUint(out_c.g); }\n";
            ss << ind << "else if (fc == 15u) { " << buf << "[rpidx*2u] = packUnorm2x16(clamp(out_c.rg,0.0,1.0)); " << buf << "[rpidx*2u+1u] = packUnorm2x16(clamp(out_c.ba,0.0,1.0)); }\n";
            ss << ind << "else if (fc == 16u) { " << buf << "[rpidx*2u] = packSnorm2x16(clamp(out_c.rg,-1.0,1.0)); " << buf << "[rpidx*2u+1u] = packSnorm2x16(clamp(out_c.ba,-1.0,1.0)); }\n";
            ss << ind << "else if (fc == 8u)  { " << buf << "[rpidx*4u]=floatBitsToUint(out_c.r); " << buf << "[rpidx*4u+1u]=floatBitsToUint(out_c.g); " << buf << "[rpidx*4u+2u]=floatBitsToUint(out_c.b); " << buf << "[rpidx*4u+3u]=floatBitsToUint(out_c.a); }\n";
            ss << ind << "else if (fc == 17u) { uint sh=(rpidx&3u)<<3u; uint v8=sm_unorm8_hw(out_c.r)&0xFFu; atomicAnd(" << buf << "[rpidx>>2u], ~(0xFFu<<sh)); atomicOr(" << buf << "[rpidx>>2u], v8<<sh); }\n";
            ss << ind << "else if (fc == 21u) { uint sh=(rpidx&3u)<<3u; uint v8=uint(int(round(clamp(out_c.r,-1.0,1.0)*127.0)))&0xFFu; atomicAnd(" << buf << "[rpidx>>2u], ~(0xFFu<<sh)); atomicOr(" << buf << "[rpidx>>2u], v8<<sh); }\n";
            ss << ind << "else if (fc == 18u) { uint sh=(rpidx&1u)<<4u; uint v16=(sm_unorm8_hw(out_c.r)&0xFFu)|((sm_unorm8_hw(out_c.g)&0xFFu)<<8u); atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            ss << ind << "else if (fc == 22u) { uint sh=(rpidx&1u)<<4u; uint v16=(uint(int(round(clamp(out_c.r,-1.0,1.0)*127.0)))&0xFFu)|((uint(int(round(clamp(out_c.g,-1.0,1.0)*127.0)))&0xFFu)<<8u); atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            ss << ind << "else if (fc == 19u) { uint sh=(rpidx&1u)<<4u; uint v16=" << (f16_rn ? "packHalf2x16(vec2(sm_safe_f16(out_c).r, 0.0))" : "sm_f32_to_f16_rtz(sm_safe_f16(out_c).r)") << "&0xFFFFu; atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            ss << ind << "else if (fc == 20u) { uint sh=(rpidx&1u)<<4u; uint v16=uint(round(clamp(out_c.r,0.0,1.0)*65535.0))&0xFFFFu; atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            ss << ind << "else if (fc == 23u) { uint sh=(rpidx&1u)<<4u; uint v16=uint(int(round(clamp(out_c.r,-1.0,1.0)*32767.0)))&0xFFFFu; atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            ss << ind << "else if (fc == 31u) { uint sh=(rpidx&1u)<<4u; vec3 c=clamp(out_c.rgb,0.0,1.0); uint v16=(uint(round(c.r*31.0))<<11u)|(uint(round(c.g*63.0))<<5u)|uint(round(c.b*31.0)); atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            ss << ind << "else if (fc == 32u) { uint sh=(rpidx&1u)<<4u; vec4 c=clamp(out_c,0.0,1.0); uint v16=(uint(round(c.r*15.0))<<12u)|(uint(round(c.g*15.0))<<8u)|(uint(round(c.b*15.0))<<4u)|uint(round(c.a*15.0)); atomicAnd(" << buf << "[rpidx>>1u], ~(0xFFFFu<<sh)); atomicOr(" << buf << "[rpidx>>1u], v16<<sh); }\n";
            if (hints.logic_op_en) {
                ss << ind << "else { uint sw = sm_pack_u32_fmt(out_c, fc); uint dw = " << buf << "[rpidx]; uint lw = sm_logic_op(" << hints.logic_op << "u, sw, dw);\n"
                   << ind << "       bool bgr = (fc == 1u || fc == 3u); uint bm = (bgr ? (((wm&4u)!=0u?0xFFu:0u)|((wm&2u)!=0u?0xFF00u:0u)|((wm&1u)!=0u?0xFF0000u:0u)) : (((wm&1u)!=0u?0xFFu:0u)|((wm&2u)!=0u?0xFF00u:0u)|((wm&4u)!=0u?0xFF0000u:0u))) | ((wm&8u)!=0u?0xFF000000u:0u);\n"
                   << ind << "       " << buf << "[rpidx] = (dw & ~bm) | (lw & bm); }\n";
            } else {
                ss << ind << "else { " << buf << "[rpidx] = sm_pack_u32_fmt(out_c, fc); }\n";
            }
        }
    };

    auto emit_rt_bacc_clamp = [&](int kfc, const std::string& ind) {
        if (kfc >= 0) {
            if (kfc == 0 || kfc == 1)
                ss << ind << "out_c = vec4((min(uvec4(4095u), uvec4(clamp(out_c, 0.0, 1.0) * 4096.0)) * 255u + 2047u) >> 12u) * (1.0 / 255.0);\n";
            else if (kfc == 2 || kfc == 3)
                ss << ind << "out_c = vec4(sm_srgb_to_lin(float(sm_srgb8_hw(out_c.r)) * (1.0 / 255.0)), sm_srgb_to_lin(float(sm_srgb8_hw(out_c.g)) * (1.0 / 255.0)), sm_srgb_to_lin(float(sm_srgb8_hw(out_c.b)) * (1.0 / 255.0)), float(sm_srgb_alpha_hw(out_c.a)) * (1.0 / 255.0));\n";
            else if (kfc <= 3 || kfc == 9 || kfc == 13 || kfc == 15 || kfc == 17 || kfc == 18 || kfc == 20 || kfc == 31 || kfc == 32)
                ss << ind << "out_c = clamp(out_c, 0.0, 1.0);\n";
            else if (kfc == 12 || kfc == 14 || kfc == 16 || kfc == 21 || kfc == 22 || kfc == 23)
                ss << ind << "out_c = clamp(out_c, -1.0, 1.0);\n";
            else if (kfc == 4 || kfc == 7 || kfc == 19)
                ss << ind << "{ vec4 _b16 = sm_safe_f16(out_c); out_c = vec4(unpackHalf2x16(packHalf2x16(_b16.rg)), unpackHalf2x16(packHalf2x16(_b16.ba))); }\n";
            else if (kfc == 5)
                ss << ind << "out_c = vec4(sm_uf11_to_f32(sm_f32_to_uf11(out_c.r)), sm_uf11_to_f32(sm_f32_to_uf11(out_c.g)), sm_uf10_to_f32(sm_f32_to_uf10(out_c.b)), 1.0);\n";
        } else {
            ss << ind << "if (fc == 0u || fc == 1u) out_c = vec4((min(uvec4(4095u), uvec4(clamp(out_c, 0.0, 1.0) * 4096.0)) * 255u + 2047u) >> 12u) * (1.0 / 255.0);\n";
            ss << ind << "else if (fc == 2u || fc == 3u) out_c = vec4(sm_srgb_to_lin(float(sm_srgb8_hw(out_c.r)) * (1.0 / 255.0)), sm_srgb_to_lin(float(sm_srgb8_hw(out_c.g)) * (1.0 / 255.0)), sm_srgb_to_lin(float(sm_srgb8_hw(out_c.b)) * (1.0 / 255.0)), float(sm_srgb_alpha_hw(out_c.a)) * (1.0 / 255.0));\n";
            ss << ind << "else if (fc == 9u || fc == 13u || fc == 15u || fc == 17u || fc == 18u || fc == 20u || fc == 31u || fc == 32u) out_c = clamp(out_c, 0.0, 1.0);\n";
            ss << ind << "else if (fc == 12u || fc == 14u || fc == 16u || fc == 21u || fc == 22u || fc == 23u) out_c = clamp(out_c, -1.0, 1.0);\n";
            ss << ind << "else if (fc == 4u || fc == 7u || fc == 19u) { vec4 _b16 = sm_safe_f16(out_c); out_c = vec4(unpackHalf2x16(packHalf2x16(_b16.rg)), unpackHalf2x16(packHalf2x16(_b16.ba))); }\n";
            ss << ind << "else if (fc == 5u) out_c = vec4(sm_uf11_to_f32(sm_f32_to_uf11(out_c.r)), sm_uf11_to_f32(sm_f32_to_uf11(out_c.g)), sm_uf10_to_f32(sm_f32_to_uf10(out_c.b)), 1.0);\n";
        }
    };

    // Per-RT write helper: compile-time specialized when format/blend/writeMask/logicOp are known!
    auto emit_rt_store = [&](int rt_i, const ReflectedIO& io, bool reg_bacc_ctx, bool pf_sample1 = false) {
        std::string buf = "sm_col" + std::to_string(rt_i);
        std::string rts = std::to_string(rt_i) + "u";
        auto u4 = [&](const char* f) -> std::string {
            return std::string("sm_fs.") + f + "[" + std::to_string(rt_i >> 2) + "u]." + "xyzw"[rt_i & 3];
        };
        int kfc = hints.rt_fmt[rt_i];
        bool ben = hints.blend_en[rt_i] && !hints.logic_op_en;
        uint32_t kwm = hints.write_mask[rt_i] & 0xFu;
        if (kwm == 0u) return;

        ss << "        if ((sm_fs.rt_active_mask & (1u << " << rts << ")) != 0u) {\n";
        ss << "            uint rpidx = p.y * " << u4("rt_stride") << " + p.x" << (pf_sample1 ? " + 1u" : "") << ";\n";
        bool is_int_io = (io.basetype == SPVC_BASETYPE_UINT32 || io.basetype == SPVC_BASETYPE_INT32 ||
                          kfc == 11 || (kfc >= 24 && kfc <= 30));
        if (is_int_io) {
            ss << "            uvec4 iv = ";
            if (io.vecsize == 4)      ss << "uvec4(" << io.name << ");\n";
            else if (io.vecsize == 3) ss << "uvec4(" << io.name << ", 0u);\n";
            else if (io.vecsize == 2) ss << "uvec4(" << io.name << ", 0u, 0u);\n";
            else                      ss << "uvec4(uint(" << io.name << "), 0u, 0u, 0u);\n";
            ss << "            uint ifc = " << (kfc >= 0 ? (std::to_string(kfc) + "u") : u4("rt_fmt")) << ";\n";
            auto lop_w = [&](const std::string& sw, const std::string& dw) -> std::string {
                if (!hints.logic_op_en) return sw;
                return "sm_logic_op(" + std::to_string(hints.logic_op) + "u, " + sw + ", " + dw + ")";
            };
            ss << "            if (ifc == 17u) {\n"
               << "                uint sh = (rpidx & 3u) << 3u; uint dw = (" << buf << "[rpidx >> 2u] >> sh) & 0xFFu;\n"
               << "                uint v8 = (" << lop_w("iv.x & 0xFFu", "dw") << ") & 0xFFu;\n"
               << "                atomicAnd(" << buf << "[rpidx >> 2u], ~(0xFFu << sh)); atomicOr(" << buf << "[rpidx >> 2u], v8 << sh);\n"
               << "            } else if (ifc == 20u) {\n"
               << "                uint sh = (rpidx & 1u) << 4u; uint dw = (" << buf << "[rpidx >> 1u] >> sh) & 0xFFFFu;\n"
               << "                uint v16 = (" << lop_w("iv.x & 0xFFFFu", "dw") << ") & 0xFFFFu;\n"
               << "                atomicAnd(" << buf << "[rpidx >> 1u], ~(0xFFFFu << sh)); atomicOr(" << buf << "[rpidx >> 1u], v16 << sh);\n"
               << "            } else if (ifc == 24u) {\n"
               << "                uint sh = (rpidx & 1u) << 4u; uint dw = (" << buf << "[rpidx >> 1u] >> sh) & 0xFFFFu;\n"
               << "                uint sw = (iv.x & 0xFFu) | ((iv.y & 0xFFu) << 8u);\n"
               << "                uint v16 = (" << lop_w("sw", "dw") << ") & 0xFFFFu;\n"
               << "                atomicAnd(" << buf << "[rpidx >> 1u], ~(0xFFFFu << sh)); atomicOr(" << buf << "[rpidx >> 1u], v16 << sh);\n"
               << "            } else if (ifc == 25u) {\n"
               << "                uint sw = (iv.x & 0xFFu) | ((iv.y & 0xFFu) << 8u) | ((iv.z & 0xFFu) << 16u) | ((iv.w & 0xFFu) << 24u);\n"
               << "                " << buf << "[rpidx] = " << lop_w("sw", buf + "[rpidx]") << ";\n"
               << "            } else if (ifc == 26u) {\n"
               << "                uint sw = (iv.x & 0xFFFFu) | ((iv.y & 0xFFFFu) << 16u);\n"
               << "                " << buf << "[rpidx] = " << lop_w("sw", buf + "[rpidx]") << ";\n"
               << "            } else if (ifc == 30u) {\n"
               << "                uint sw = (iv.x & 1023u) | ((iv.y & 1023u) << 10u) | ((iv.z & 1023u) << 20u) | ((iv.w & 3u) << 30u);\n"
               << "                " << buf << "[rpidx] = " << lop_w("sw", buf + "[rpidx]") << ";\n"
               << "            } else if (ifc == 27u) {\n"
               << "                uint sw0 = (iv.x & 0xFFFFu) | ((iv.y & 0xFFFFu) << 16u), sw1 = (iv.z & 0xFFFFu) | ((iv.w & 0xFFFFu) << 16u);\n"
               << "                " << buf << "[rpidx*2u] = " << lop_w("sw0", buf + "[rpidx*2u]") << ";\n"
               << "                " << buf << "[rpidx*2u+1u] = " << lop_w("sw1", buf + "[rpidx*2u+1u]") << ";\n"
               << "            } else if (ifc == 28u) {\n"
               << "                " << buf << "[rpidx*2u] = " << lop_w("iv.x", buf + "[rpidx*2u]") << ";\n"
               << "                " << buf << "[rpidx*2u+1u] = " << lop_w("iv.y", buf + "[rpidx*2u+1u]") << ";\n"
               << "            } else if (ifc == 29u) {\n"
               << "                " << buf << "[rpidx*4u+0u] = " << lop_w("iv.x", buf + "[rpidx*4u+0u]") << ";\n"
               << "                " << buf << "[rpidx*4u+1u] = " << lop_w("iv.y", buf + "[rpidx*4u+1u]") << ";\n"
               << "                " << buf << "[rpidx*4u+2u] = " << lop_w("iv.z", buf + "[rpidx*4u+2u]") << ";\n"
               << "                " << buf << "[rpidx*4u+3u] = " << lop_w("iv.w", buf + "[rpidx*4u+3u]") << ";\n"
               << "            } else {\n"
               << "                " << buf << "[rpidx] = " << lop_w("iv.x", buf + "[rpidx]") << ";\n"
               << "            }\n";
            ss << "        }\n";
            return;
        }
        const bool reg_bacc = (reg_bacc_ctx && ben && !is_int_io);
        const std::string bacc_var = (pf_sample1 ? "sm_bacc1_" : "sm_bacc_") + std::to_string(rt_i);
        const std::string bacc_v   = (pf_sample1 ? "sm_bacc1_v_" : "sm_bacc_v_") + std::to_string(rt_i);
        ss << "            vec4 out_c = ";
        if (io.vecsize == 4) ss << "vec4(" << io.name << ");\n";
        else if (io.vecsize == 3) ss << "vec4(" << io.name << ", 1.0);\n";
        else if (io.vecsize == 2) ss << "vec4(" << io.name << ", 0.0, 1.0);\n";
        else ss << "vec4(float(" << io.name << "), 0.0, 0.0, 1.0);\n";
        if (hints.line_smooth) {
            ss << "            if ((sm_fs.line_stipple_cfg & (1u << 26u)) != 0u && sm_fs.vert_stride_vec4 >= 16u) {\n"
               << "                float _v0 = sm_clip_verts[vi0 + 15u].y;\n"
               << "                float _vp = _v0 + (sm_clip_verts[vi1 + 15u].y - _v0) * l1 + (sm_clip_verts[vi2 + 15u].y - _v0) * l2;\n"
               << "                float _hw = sm_clip_verts[vi0 + 15u].w;\n"
               << "                float _cov = clamp((_hw + 0.6 - abs(_vp)) / 1.2, 0.0, 1.0);\n"
               << "                out_c.a *= _cov;\n"
               << "            }\n";
        }
        if (hints.alpha_to_one) {
            ss << "            if ((sm_fs.extra_cfg2 & 2u) != 0u) out_c.a = 1.0;\n";
        }
        if (ben) {
            ss << "            vec4 src1_c = ";
            if (rt_i == 0 && dual_src1) {
                if (dual_src1->vecsize == 4)      ss << "vec4(" << dual_src1->name << ");\n";
                else if (dual_src1->vecsize == 3) ss << "vec4(" << dual_src1->name << ", 1.0);\n";
                else if (dual_src1->vecsize == 2) ss << "vec4(" << dual_src1->name << ", 0.0, 1.0);\n";
                else                              ss << "vec4(float(" << dual_src1->name << "), 0.0, 0.0, 1.0);\n";
            } else {
                ss << "vec4(0.0);\n";
            }
        }

        const bool do_direct_img0 = (fs_direct_rt0_en && rt_i == 0 && !hints.logic_op_en);
        if (do_direct_img0) {
            ss << "            if ((sm_fs.extra_cfg & 0x80000000u) != 0u) {\n"
               << "                vec4 sm_dc = out_c;\n"
               << "                uint sm_dfc = sm_fs.rt_fmt[0].x;\n"
               << "                if (sm_dfc == 4u || sm_dfc == 7u || sm_dfc == 19u) sm_dc = sm_safe_f16(sm_dc);\n"
               << "                else if (sm_dfc == 6u) sm_dc.r = (isnan(sm_dc.r) || isinf(sm_dc.r)) ? 0.0 : sm_dc.r;\n"
               << "                imageStore(sm_direct_rt0, ivec2(p), sm_dc);\n"
               << "            } else {\n";
        }
        if (kfc >= 0) {
            bool need_wm = (kwm != 0xFu);
            bool need_rmw = ben || (need_wm && !hints.logic_op_en);
            if (need_rmw) {
                ss << "            vec4 dst_c;\n";
                if (reg_bacc) {
                    ss << "            if (sm_sp_blend && !sm_nanite_blay && " << bacc_v << ") {\n"
                       << "                dst_c = " << bacc_var << ";\n"
                       << "            } else {\n";
                }
                if (kfc == 4)       ss << "            dst_c = vec4(unpackHalf2x16(" << buf << "[rpidx*2u]), unpackHalf2x16(" << buf << "[rpidx*2u+1u]));\n";
                else if (kfc == 10) ss << "            dst_c = vec4(uintBitsToFloat(" << buf << "[rpidx*2u]), uintBitsToFloat(" << buf << "[rpidx*2u+1u]), 0.0, 1.0);\n";
                else if (kfc == 15) ss << "            dst_c = vec4(unpackUnorm2x16(" << buf << "[rpidx*2u]), unpackUnorm2x16(" << buf << "[rpidx*2u+1u]));\n";
                else if (kfc == 16) ss << "            dst_c = vec4(unpackSnorm2x16(" << buf << "[rpidx*2u]), unpackSnorm2x16(" << buf << "[rpidx*2u+1u]));\n";
                else if (kfc == 8)  ss << "            dst_c = vec4(uintBitsToFloat(" << buf << "[rpidx*4u]), uintBitsToFloat(" << buf << "[rpidx*4u+1u]), uintBitsToFloat(" << buf << "[rpidx*4u+2u]), uintBitsToFloat(" << buf << "[rpidx*4u+3u]));\n";
                else if (kfc == 5)  ss << "            { uint pk = " << buf << "[rpidx]; dst_c = vec4(sm_uf11_to_f32(pk&0x7FFu), sm_uf11_to_f32((pk>>11u)&0x7FFu), sm_uf10_to_f32((pk>>22u)&0x3FFu), 1.0); }\n";
                else if (kfc == 6)  ss << "            dst_c = vec4(uintBitsToFloat(" << buf << "[rpidx]), 0.0, 0.0, 1.0);\n";
                else if (kfc == 7)  ss << "            dst_c = vec4(unpackHalf2x16(" << buf << "[rpidx]), 0.0, 1.0);\n";
                else if (kfc == 9)  ss << "            { uint pk = " << buf << "[rpidx]; dst_c = vec4(float(pk&1023u)/1023.0, float((pk>>10u)&1023u)/1023.0, float((pk>>20u)&1023u)/1023.0, float((pk>>30u)&3u)/3.0); }\n";
                else if (kfc == 12) ss << "            dst_c = unpackSnorm4x8(" << buf << "[rpidx]);\n";
                else if (kfc == 13) ss << "            dst_c = vec4(unpackUnorm2x16(" << buf << "[rpidx]), 0.0, 1.0);\n";
                else if (kfc == 14) ss << "            dst_c = vec4(unpackSnorm2x16(" << buf << "[rpidx]), 0.0, 1.0);\n";
                else if (kfc == 17) ss << "            { uint b8 = (" << buf << "[rpidx >> 2u] >> ((rpidx & 3u) << 3u)) & 0xFFu; dst_c = vec4(float(b8)/255.0, 0.0, 0.0, 1.0); }\n";
                else if (kfc == 21) ss << "            { int s8 = bitfieldExtract(int(" << buf << "[rpidx >> 2u]), int((rpidx & 3u) << 3u), 8); dst_c = vec4(max(float(s8)/127.0, -1.0), 0.0, 0.0, 1.0); }\n";
                else if (kfc == 18) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(float(w16&255u)/255.0, float((w16>>8u)&255u)/255.0, 0.0, 1.0); }\n";
                else if (kfc == 22) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(max(float(bitfieldExtract(int(w16),0,8))/127.0,-1.0), max(float(bitfieldExtract(int(w16),8,8))/127.0,-1.0), 0.0, 1.0); }\n";
                else if (kfc == 19) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(unpackHalf2x16(w16).x, 0.0, 0.0, 1.0); }\n";
                else if (kfc == 20) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(float(w16)/65535.0, 0.0, 0.0, 1.0); }\n";
                else if (kfc == 23) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(max(float(bitfieldExtract(int(w16),0,16))/32767.0,-1.0), 0.0, 0.0, 1.0); }\n";
                else if (kfc == 31) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(float((w16>>11u)&31u)/31.0, float((w16>>5u)&63u)/63.0, float(w16&31u)/31.0, 1.0); }\n";
                else if (kfc == 32) ss << "            { uint w16 = (" << buf << "[rpidx >> 1u] >> ((rpidx & 1u) << 4u)) & 0xFFFFu; dst_c = vec4(float((w16>>12u)&15u)/15.0, float((w16>>8u)&15u)/15.0, float((w16>>4u)&15u)/15.0, float(w16&15u)/15.0); }\n";
                else if (kfc == 1)  ss << "            dst_c = unpackUnorm4x8(" << buf << "[rpidx]).bgra;\n";
                else if (kfc == 2)  ss << "            { dst_c = unpackUnorm4x8(" << buf << "[rpidx]); dst_c.rgb = vec3(sm_srgb_to_lin(dst_c.r), sm_srgb_to_lin(dst_c.g), sm_srgb_to_lin(dst_c.b)); }\n";
                else if (kfc == 3)  ss << "            { dst_c = unpackUnorm4x8(" << buf << "[rpidx]).bgra; dst_c.rgb = vec3(sm_srgb_to_lin(dst_c.r), sm_srgb_to_lin(dst_c.g), sm_srgb_to_lin(dst_c.b)); }\n";
                else                ss << "            dst_c = unpackUnorm4x8(" << buf << "[rpidx]);\n";
                if (reg_bacc) {
                    ss << "            }\n";
                }
                if (ben) {
                    const bool kfc_unorm = (kfc <= 3 || kfc == 9 || kfc == 13 || kfc == 15 || kfc == 17 || kfc == 18 || kfc == 20 || kfc == 31 || kfc == 32);
                    const bool kfc_snorm = (kfc == 12 || kfc == 14 || kfc == 16 || kfc == 21 || kfc == 22 || kfc == 23);
                    if (kfc_unorm) {
                        ss << "            out_c = clamp(out_c, 0.0, 1.0);\n";
                        if (rt_i == 0 && dual_src1) ss << "            src1_c = clamp(src1_c, 0.0, 1.0);\n";
                    } else if (kfc_snorm) {
                        ss << "            out_c = clamp(out_c, -1.0, 1.0);\n";
                        if (rt_i == 0 && dual_src1) ss << "            src1_c = clamp(src1_c, -1.0, 1.0);\n";
                    } else if (kfc == 4 || kfc == 7 || kfc == 19) {
                        ss << "            { vec4 _s16 = sm_safe_f16(out_c); out_c = vec4(unpackHalf2x16(sm_pack_f16x2_rtz(_s16.rg)), unpackHalf2x16(sm_pack_f16x2_rtz(_s16.ba))); }\n";
                    }
                    if (hints.has_adv_blend) {
                        ss << "            uint _bop = " << u4("rt_blend_op") << ";\n"
                           << "            if (_bop >= 16u) {\n";
                        if (kfc <= 3) ss << "                out_c = roundEven(clamp(out_c, 0.0, 1.0) * 255.0) * (1.0 / 255.0);\n";
                        ss << "                out_c = sm_adv_blend(_bop - 16u, out_c, dst_c, sm_fs.adv_blend_cfg);\n"
                           << "            } else {\n";
                    }
                    ss << "            vec3 sf_rgb = sm_blend_factor(" << u4("rt_src_blend") << ", out_c, dst_c, src1_c).rgb;\n";
                    ss << "            vec3 df_rgb = sm_blend_factor(" << u4("rt_dst_blend") << ", out_c, dst_c, src1_c).rgb;\n";
                    ss << "            float sf_a  = sm_blend_factor(" << u4("rt_src_alpha") << ", out_c, dst_c, src1_c).a;\n";
                    ss << "            float df_a  = sm_blend_factor(" << u4("rt_dst_alpha") << ", out_c, dst_c, src1_c).a;\n";
                    if (kfc_unorm) {
                        ss << "            sf_rgb = clamp(sf_rgb, 0.0, 1.0); df_rgb = clamp(df_rgb, 0.0, 1.0); sf_a = clamp(sf_a, 0.0, 1.0); df_a = clamp(df_a, 0.0, 1.0);\n";
                    } else if (kfc_snorm) {
                        ss << "            sf_rgb = clamp(sf_rgb, -1.0, 1.0); df_rgb = clamp(df_rgb, -1.0, 1.0); sf_a = clamp(sf_a, -1.0, 1.0); df_a = clamp(df_a, -1.0, 1.0);\n";
                    }
                    ss << "            out_c = vec4(sm_blend_combine3(" << u4("rt_blend_op") << ", out_c.rgb, dst_c.rgb, sf_rgb, df_rgb), "
                       << "sm_blend_combine1(" << u4("rt_alpha_op") << ", out_c.a, dst_c.a, sf_a, df_a));\n";
                    if (hints.has_adv_blend) ss << "            }\n";
                }
                if (need_wm && !hints.logic_op_en) {
                    ss << "            out_c = mix(dst_c, out_c, bvec4("
                       << ((kwm & 1u) ? "true" : "false") << ", "
                       << ((kwm & 2u) ? "true" : "false") << ", "
                       << ((kwm & 4u) ? "true" : "false") << ", "
                       << ((kwm & 8u) ? "true" : "false") << "));\n";
                }
            }
            if (reg_bacc) {
                ss << "            if (sm_sp_blend && !sm_nanite_blay) {\n";
                emit_rt_bacc_clamp(kfc, "                ");
                ss << "                " << bacc_var << " = out_c;\n"
                   << "                " << bacc_v << " = true;\n"
                   << "            } else {\n";
                emit_rt_pack_write(rt_i, kfc, kwm, buf, "                ", ben);
                ss << "            }\n";
            } else {
                emit_rt_pack_write(rt_i, kfc, kwm, buf, "            ", ben);
            }
        } else {
            ss << "            uint fc = " << u4("rt_fmt") << ";\n";
            ss << "            uint wm = " << u4("rt_write_mask") << " & 0xFu;\n";
            ss << "            if (wm != 0u) {\n";
            ss << "                bool do_bl = (" << u4("rt_blend_en") << " != 0u)" << (hints.logic_op_en ? " && false" : "") << ";\n";
            ss << "                if (do_bl || wm != 0xFu) {\n";
            ss << "                    vec4 dst_c;\n";
            if (reg_bacc) {
                ss << "                    if (sm_sp_blend && !sm_nanite_blay && " << bacc_v << ") {\n"
                   << "                        dst_c = " << bacc_var << ";\n"
                   << "                    } else {\n";
            }
            ss << "                    if (fc == 4u)       dst_c = vec4(unpackHalf2x16(" << buf << "[rpidx*2u]), unpackHalf2x16(" << buf << "[rpidx*2u+1u]));\n";
            ss << "                    else if (fc == 10u) dst_c = vec4(uintBitsToFloat(" << buf << "[rpidx*2u]), uintBitsToFloat(" << buf << "[rpidx*2u+1u]), 0.0, 1.0);\n";
            ss << "                    else if (fc == 15u) dst_c = vec4(unpackUnorm2x16(" << buf << "[rpidx*2u]), unpackUnorm2x16(" << buf << "[rpidx*2u+1u]));\n";
            ss << "                    else if (fc == 16u) dst_c = vec4(unpackSnorm2x16(" << buf << "[rpidx*2u]), unpackSnorm2x16(" << buf << "[rpidx*2u+1u]));\n";
            ss << "                    else if (fc == 8u)  dst_c = vec4(uintBitsToFloat(" << buf << "[rpidx*4u]), uintBitsToFloat(" << buf << "[rpidx*4u+1u]), uintBitsToFloat(" << buf << "[rpidx*4u+2u]), uintBitsToFloat(" << buf << "[rpidx*4u+3u]));\n";
            ss << "                    else if (fc == 17u) { uint b8 = (" << buf << "[rpidx>>2u] >> ((rpidx&3u)<<3u)) & 0xFFu; dst_c = vec4(float(b8)/255.0, 0.0, 0.0, 1.0); }\n";
            ss << "                    else if (fc == 21u) { int s8 = bitfieldExtract(int(" << buf << "[rpidx>>2u]), int((rpidx&3u)<<3u), 8); dst_c = vec4(max(float(s8)/127.0, -1.0), 0.0, 0.0, 1.0); }\n";
            ss << "                    else if (fc == 18u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(float(w16&255u)/255.0, float((w16>>8u)&255u)/255.0, 0.0, 1.0); }\n";
            ss << "                    else if (fc == 22u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(max(float(bitfieldExtract(int(w16),0,8))/127.0,-1.0), max(float(bitfieldExtract(int(w16),8,8))/127.0,-1.0), 0.0, 1.0); }\n";
            ss << "                    else if (fc == 19u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(unpackHalf2x16(w16).x, 0.0, 0.0, 1.0); }\n";
            ss << "                    else if (fc == 20u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(float(w16)/65535.0, 0.0, 0.0, 1.0); }\n";
            ss << "                    else if (fc == 23u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(max(float(bitfieldExtract(int(w16),0,16))/32767.0,-1.0), 0.0, 0.0, 1.0); }\n";
            ss << "                    else if (fc == 31u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(float((w16>>11u)&31u)/31.0, float((w16>>5u)&63u)/63.0, float(w16&31u)/31.0, 1.0); }\n";
            ss << "                    else if (fc == 32u) { uint w16 = (" << buf << "[rpidx>>1u] >> ((rpidx&1u)<<4u)) & 0xFFFFu; dst_c = vec4(float((w16>>12u)&15u)/15.0, float((w16>>8u)&15u)/15.0, float((w16>>4u)&15u)/15.0, float(w16&15u)/15.0); }\n";
            ss << "                    else dst_c = sm_unpack_u32_fmt(" << buf << "[rpidx], fc);\n";
            if (reg_bacc) {
                ss << "                    }\n";
            }
            if (ben) {
                ss << "                    if (do_bl) {\n";
                ss << "                        bool _bl_unorm = (fc <= 3u || fc == 9u || fc == 13u || fc == 15u || fc == 17u || fc == 18u || fc == 20u || fc == 31u || fc == 32u);\n";
                ss << "                        bool _bl_snorm = (!_bl_unorm) && (fc == 12u || fc == 14u || fc == 16u || fc == 21u || fc == 22u || fc == 23u);\n";
                ss << "                        if (_bl_unorm) { out_c = clamp(out_c, 0.0, 1.0);";
                if (rt_i == 0 && dual_src1) ss << " src1_c = clamp(src1_c, 0.0, 1.0);";
                ss << " }\n";
                ss << "                        else if (_bl_snorm) { out_c = clamp(out_c, -1.0, 1.0);";
                if (rt_i == 0 && dual_src1) ss << " src1_c = clamp(src1_c, -1.0, 1.0);";
                ss << " }\n";
                ss << "                        else if (fc == 4u || fc == 7u || fc == 19u) { vec4 _s16 = sm_safe_f16(out_c); out_c = vec4(unpackHalf2x16(sm_pack_f16x2_rtz(_s16.rg)), unpackHalf2x16(sm_pack_f16x2_rtz(_s16.ba))); }\n";
                if (hints.has_adv_blend) {
                    ss << "                        uint _bop = " << u4("rt_blend_op") << ";\n"
                       << "                        if (_bop >= 16u) {\n"
                       << "                            if (fc <= 3u) out_c = roundEven(clamp(out_c, 0.0, 1.0) * 255.0) * (1.0 / 255.0);\n"
                       << "                            out_c = sm_adv_blend(_bop - 16u, out_c, dst_c, sm_fs.adv_blend_cfg);\n"
                       << "                        } else {\n";
                }
                ss << "                        vec3 sf_rgb = sm_blend_factor(" << u4("rt_src_blend") << ", out_c, dst_c, src1_c).rgb;\n";
                ss << "                        vec3 df_rgb = sm_blend_factor(" << u4("rt_dst_blend") << ", out_c, dst_c, src1_c).rgb;\n";
                ss << "                        float sf_a  = sm_blend_factor(" << u4("rt_src_alpha") << ", out_c, dst_c, src1_c).a;\n";
                ss << "                        float df_a  = sm_blend_factor(" << u4("rt_dst_alpha") << ", out_c, dst_c, src1_c).a;\n";
                ss << "                        if (_bl_unorm) { sf_rgb = clamp(sf_rgb, 0.0, 1.0); df_rgb = clamp(df_rgb, 0.0, 1.0); sf_a = clamp(sf_a, 0.0, 1.0); df_a = clamp(df_a, 0.0, 1.0); }\n";
                ss << "                        else if (_bl_snorm) { sf_rgb = clamp(sf_rgb, -1.0, 1.0); df_rgb = clamp(df_rgb, -1.0, 1.0); sf_a = clamp(sf_a, -1.0, 1.0); df_a = clamp(df_a, -1.0, 1.0); }\n";
                ss << "                        out_c = vec4(sm_blend_combine3(" << u4("rt_blend_op") << ", out_c.rgb, dst_c.rgb, sf_rgb, df_rgb), "
                   << "sm_blend_combine1(" << u4("rt_alpha_op") << ", out_c.a, dst_c.a, sf_a, df_a));\n";
                if (hints.has_adv_blend) ss << "                        }\n";
                ss << "                    }\n";
            }
            if (!hints.logic_op_en)
                ss << "                    if (wm != 0xFu) out_c = mix(dst_c, out_c, bvec4((wm&1u)!=0u, (wm&2u)!=0u, (wm&4u)!=0u, (wm&8u)!=0u));\n";
            ss << "                }\n";
            if (reg_bacc) {
                ss << "                if (sm_sp_blend && !sm_nanite_blay) {\n";
                emit_rt_bacc_clamp(-1, "                    ");
                ss << "                    " << bacc_var << " = out_c;\n"
                   << "                    " << bacc_v << " = true;\n"
                   << "                } else {\n";
                emit_rt_pack_write(rt_i, -1, 0xFu, buf, "                    ", ben);
                ss << "                }\n";
            } else {
                emit_rt_pack_write(rt_i, -1, 0xFu, buf, "                ", ben);
            }
            ss << "            }\n";
        }
        if (do_direct_img0) ss << "            }\n";
        ss << "        }\n";
    };

    ss << "bool sm_is_top_left(vec2 d) { return (d.y < 0.0) || (d.y == 0.0 && d.x > 0.0); }\n";
    ss << "vec4 sm_make_edge(vec2 a, vec2 b) {\n"
       << "    if (a.y < b.y || (a.y == b.y && a.x < b.x)) { vec2 d = b - a; return vec4(a.x, a.y, d.x, d.y); }\n"
       << "    else { vec2 d = a - b; return vec4(b.x, b.y, -d.x, -d.y); }\n"
       << "}\n";
    ss << "float sm_rcp_rn(float x) {\n"
       << "    precise float r = 1.0 / x;\n"
       << "    precise float e0 = fma(-x, r, 1.0); r = fma(r, e0, r);\n"
       << "    precise float e1 = fma(-x, r, 1.0); r = fma(r, e1, r);\n"
       << "    return r;\n"
       << "}\n";
    ss << "float sm_kahan_edge(vec4 e, float fx, float fy) {\n"
       << "    precise float dx = fx - e.x, dy = fy - e.y;\n"
       << "    precise float cd = e.w * dx;\n"
       << "    return fma(e.z, dy, -cd) + fma(-e.w, dx, cd);\n"
       << "}\n";
    ss << "float sm_edge_eval(vec2 a, vec2 b, float fx, float fy) {\n"
       << "    return sm_kahan_edge(sm_make_edge(a, b), fx, fy);\n"
       << "}\n";
    ss << "bool sm_depth_cmp(float fz, float rz, uint dop) {\n"
       << "    if (dop == 0u) return false;\n"
       << "    if (dop == 1u) return (fz <  rz);\n"
       << "    if (dop == 2u) return (fz == rz);\n"
       << "    if (dop == 3u) return (fz <= rz);\n"
       << "    if (dop == 4u) return (fz >  rz);\n"
       << "    if (dop == 5u) return (fz != rz);\n"
       << "    if (dop == 6u) return (fz >= rz);\n"
       << "    return true;\n"
       << "}\n";
    const bool early_stencil = (hints.stencil_en && !has_discard && !uses_frag_depth);
    const char* comps = "xyzw";

    auto emit_shade_body = [&](const char* eff_tri_expr, bool is_quad_mode, bool is_full_cov, bool use_shared_q = false, bool in_m4 = false, bool quad_occ = false, bool in_m5 = false) {
        const bool in_m4_ded = (in_m4 && is_mode4_only);
        const bool in_m4_a2  = (in_m4 && !is_mode4_only);
        const bool fb_smem   = (in_m4_ded || in_m5);
        if (fb_smem) {
            ss << "        uvec4 _fidx = sm_fb_idx[" << eff_tri_expr << "];\n";
            ss << "        vec4  _fzi  = sm_fb_zinv[" << eff_tri_expr << "];\n";
            ss << "        vec4  _fiw  = sm_fb_invw[" << eff_tri_expr << "];\n";
        } else if (use_shared_q) {
            ss << "        SmTriSetup ts = sm_qt[" << eff_tri_expr << "];\n";
        } else {
            ss << "        SmTriSetup ts = sm_tris[" << eff_tri_expr << "];\n";
        }
        if (is_quad_mode) {
            ss << "        uint sm_draw_id = 0u;\n";
        } else if (fb_smem) {
            ss << "        uint sm_draw_id = (_fidx.w >> 16u) & 0xFFFu;\n";
        } else {
            ss << "        uint sm_draw_id = (ts.idx.w >> 16u) & 0xFFFu;\n";
        }
        if (use_bindless_set) ss << "        sm_bl_mat_base = (sm_fs.batch_push_base + sm_draw_id) * 64u;\n";
        if (batched_push)     ss << push_init_code;
        if (batched_dyn_ubo)  ss << dyn_ubo_init_code;
        if (use_bindless_bda) ss << bindless_ubo_init_code;
        if (fb_smem) {
            if ((!in_m5 && !in_m4_ded) || sm_body_uses_ident("sm_gl_PrimitiveID"))
                ss << "        sm_gl_PrimitiveID = int((_fidx.x >> 23u) | ((_fidx.y >> 23u) << 9u) | ((_fidx.z >> 23u) << 18u));\n";
            if ((!in_m5 && !in_m4_ded) || sm_body_uses_ident("sm_gl_Layer"))
                ss << "        sm_gl_Layer = int(sm_fs.view_index);\n";
            if (sm_body_uses_ident("sm_gl_FrontFacing"))
                ss << "        sm_gl_FrontFacing = (_fidx.w & 0x80000000u) != 0u;\n";
            else if (in_m4_ded)
                ss << "        if (SM_M4_STENCIL) sm_gl_FrontFacing = (_fidx.w & 0x80000000u) != 0u;\n";
            else if (!in_m5)
                ss << "        sm_gl_FrontFacing = (_fidx.w & 0x80000000u) != 0u;\n";
        } else {
            ss << "        sm_gl_PrimitiveID = int((ts.idx.x >> 23u) | ((ts.idx.y >> 23u) << 9u) | ((ts.idx.z >> 23u) << 18u));\n";
            ss << "        sm_gl_Layer = int(sm_fs.view_index);\n";
            ss << "        sm_gl_FrontFacing = (ts.idx.w & 0x80000000u) != 0u;\n";
        }
        if (in_m5) {
            ss << "        float fx = float(p.x) + 0.5, fy = float(p.y) + 0.5;\n";
            ss << "        bool sm_m2_ctr = false;\n";
            ss << "        float vfx = fx, vfy = fy;\n";
        } else if (in_m4_ded) {
            ss << "        float fx = qfx, fy = qfy;\n";
            ss << "        bool sm_m2_ctr = (SM_M4_MSAA >= 2u) && ((sm_fs.extra_cfg & 0x07000000u) == 0x05000000u);\n";
            ss << "        float vfx = fx, vfy = fy;\n";
            ss << "        if ((SM_M4_MSAA >= 2u) && sm_m2_ctr) {\n";
            ss << "            float _bx = float(p.x & ~1u), _by = float(p.y & ~1u);\n";
            ss << "            vfx = _bx + (((p.y & 1u) != 0u && (p.x & 1u) == 0u) ? 3.0 : 1.0);\n";
            ss << "            vfy = _by + (((p.y & 1u) != 0u && (p.x & 1u) != 0u) ? 3.0 : 1.0);\n";
            ss << "        }\n";
        } else {
            ss << "        float fx = float(p.x) + 0.5, fy = float(p.y) + 0.5;\n";
            ss << "        if ((sm_fs.extra_cfg2 & 2048u) != 0u) {\n";
            ss << "            if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
            ss << "                uint _sl_id = ((p.y & 1u) << 1u) | (p.x & 1u);\n";
            ss << "                vec2 _sl = sm_fs.sample_locs[_sl_id];\n";
            ss << "                fx = float(p.x & ~1u) + _sl.x * 2.0;\n";
            ss << "                fy = float(p.y & ~1u) + _sl.y * 2.0;\n";
            ss << "            } else {\n";
            ss << "                fx = float(p.x) + sm_fs.sample_locs[0].x;\n";
            ss << "                fy = float(p.y) + sm_fs.sample_locs[0].y;\n";
            ss << "            }\n";
            ss << "        } else if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
            ss << "            if ((sm_fs.extra_cfg & 0x04000000u) != 0u) {\n";
            ss << "                fx += ((p.x & 1u) == 0u) ? 1.0 : -1.0;\n";
            ss << "                fy += ((p.x & 1u) == 0u) ? (((p.y & 1u) == 0u) ? 1.0 : -1.0) : 0.0;\n";
            ss << "            } else {\n";
            ss << "                fx += ((p.y & 1u) == 0u) ? 0.25 : -0.25;\n";
            ss << "                fy += ((p.x & 1u) == 0u) ? -0.25 : 0.25;\n";
            ss << "            }\n";
            ss << "        }\n";
            if (in_m4_a2 && hints.has_vrs) {
                ss << "        float _sm_vrs_fx = fx, _sm_vrs_fy = fy;\n"
                   << "        if (sm_vrs_coarse && (sm_vrs_rw > 1u || sm_vrs_rh > 1u)) { fx = sm_vrs_cxy.x; fy = sm_vrs_cxy.y; }\n";
            }
            ss << "        bool sm_m2_ctr = ((sm_fs.extra_cfg & 0x07000000u) == 0x05000000u);\n";
            ss << "        float vfx = fx, vfy = fy;\n";
            ss << "        if (sm_m2_ctr) {\n";
            ss << "            float _bx = float(p.x & ~1u), _by = float(p.y & ~1u);\n";
            ss << "            vfx = _bx + (((p.y & 1u) != 0u && (p.x & 1u) == 0u) ? 3.0 : 1.0);\n";
            ss << "            vfy = _by + (((p.y & 1u) != 0u && (p.x & 1u) != 0u) ? 3.0 : 1.0);\n";
            ss << "        }\n";
        }
        ss << "        precise float l0, l1, l2, pz;\n";
        ss << "        precise float vl0, vl1, vl2, vpz;\n";
        if ((in_m4_ded || (!is_quad_mode && !in_m4_a2 && !in_m5)) && (hints.depth_write_en || hints.stencil_en || uses_frag_depth))
            ss << "        precise float pz1 = 0.0;\n";
        ss << "        float b0, b1, b2, wsum;\n";
        if (use_shared_q && !is_full_cov) {
            ss << "        SmTriSetup pe_b = sm_qe[" << eff_tri_expr << "];\n";
            ss << "        if ((pe_b.idx.w & 1u) != 0u) {\n";
            ss << "            vec3 _qpt = vec3(fx, fy, 1.0);\n";
            ss << "            precise float _he0 = dot(pe_b.v0.xyz, _qpt), _he1 = dot(pe_b.v1.xyz, _qpt), _he2 = dot(pe_b.v2.xyz, _qpt);\n";
            ss << "            precise float _hs = (_he0 + _he1) + _he2;\n";
            ss << "            precise float _ihs = (abs(_hs) > 1e-12) ? (1.0 / _hs) : 0.0;\n";
            ss << "            b0 = _he0 * _ihs; b1 = _he1 * _ihs; b2 = _he2 * _ihs;\n";
            ss << "            vec4 _hc0 = sm_qhom_c0[" << eff_tri_expr << "], _hc1 = sm_qhom_c1[" << eff_tri_expr << "], _hc2 = sm_qhom_c2[" << eff_tri_expr << "];\n";
            ss << "            precise float _hw = fma(b2, _hc2.w, fma(b1, _hc1.w, b0 * _hc0.w));\n";
            ss << "            precise float _ihw = (_hw > 1e-7) ? (1.0 / _hw) : 1.0;\n";
            ss << "            wsum = _ihw;\n";
            ss << "            l0 = b0 * _hc0.w * _ihw; l1 = b1 * _hc1.w * _ihw; l2 = b2 * _hc2.w * _ihw;\n";
            ss << "            precise float _hndc_z = fma(b2, _hc2.z, fma(b1, _hc1.z, b0 * _hc0.z)) * _ihw;\n";
            ss << "            pz = clamp(fma(_hndc_z, sm_fs.quad_z.y - sm_fs.quad_z.x, sm_fs.quad_z.x), 0.0, 1.0);\n";
            ss << "            if (sm_m2_ctr) {\n";
            ss << "                vec3 _vqpt = vec3(vfx, vfy, 1.0);\n";
            ss << "                precise float _vhe0 = dot(pe_b.v0.xyz, _vqpt), _vhe1 = dot(pe_b.v1.xyz, _vqpt), _vhe2 = dot(pe_b.v2.xyz, _vqpt);\n";
            ss << "                precise float _vhs = (_vhe0 + _vhe1) + _vhe2;\n";
            ss << "                precise float _vihs = (abs(_vhs) > 1e-12) ? (1.0 / _vhs) : 0.0;\n";
            ss << "                b0 = _vhe0 * _vihs; b1 = _vhe1 * _vihs; b2 = _vhe2 * _vihs;\n";
            ss << "                precise float _vhw = fma(b2, _hc2.w, fma(b1, _hc1.w, b0 * _hc0.w));\n";
            ss << "                precise float _vihw = (_vhw > 1e-7) ? (1.0 / _vhw) : 1.0;\n";
            ss << "                wsum = _vihw;\n";
            ss << "                vl0 = b0 * _hc0.w * _vihw; vl1 = b1 * _hc1.w * _vihw; vl2 = b2 * _hc2.w * _vihw;\n";
            ss << "                precise float _vhndc_z = fma(b2, _hc2.z, fma(b1, _hc1.z, b0 * _hc0.z)) * _vihw;\n";
            ss << "                vpz = clamp(fma(_vhndc_z, sm_fs.quad_z.y - sm_fs.quad_z.x, sm_fs.quad_z.x), 0.0, 1.0);\n";
            ss << "            } else { vl0 = l0; vl1 = l1; vl2 = l2; vpz = pz; }\n";
            ss << "        } else {\n";
            ss << "            precise float _ev0 = sm_kahan_edge(pe_b.v0, fx, fy);\n";
            ss << "            precise float _ev1 = sm_kahan_edge(pe_b.v1, fx, fy);\n";
            ss << "            precise float _ev2 = sm_kahan_edge(pe_b.v2, fx, fy);\n";
            ss << "            precise float _is = 1.0 / ((_ev0 + _ev1) + _ev2);\n";
            ss << "            l0 = _ev0 * _is;\n";
            ss << "            l1 = _ev1 * _is;\n";
            ss << "            l2 = _ev2 * _is;\n";
            ss << "            precise float _dz1 = ts.v1.z - ts.v0.z, _dz2 = ts.v2.z - ts.v0.z;\n";
            ss << "            pz = clamp(fma(fma(_ev2, _dz2, _ev1 * _dz1), _is, ts.v0.z), 0.0, 1.0);\n";
            ss << "            if (sm_m2_ctr) {\n";
            ss << "                precise float _ve0 = sm_kahan_edge(pe_b.v0, vfx, vfy);\n";
            ss << "                precise float _ve1 = sm_kahan_edge(pe_b.v1, vfx, vfy);\n";
            ss << "                precise float _ve2 = sm_kahan_edge(pe_b.v2, vfx, vfy);\n";
            ss << "                precise float _vis = 1.0 / ((_ve0 + _ve1) + _ve2);\n";
            ss << "                vl0 = _ve0 * _vis; vl1 = _ve1 * _vis; vl2 = _ve2 * _vis;\n";
            ss << "                vpz = clamp(fma(fma(_ve2, _dz2, _ve1 * _dz1), _vis, ts.v0.z), 0.0, 1.0);\n";
            ss << "            } else { vl0 = l0; vl1 = l1; vl2 = l2; vpz = pz; }\n";
            ss << "            if (ts.v0.w == ts.v1.w && ts.v0.w == ts.v2.w) {\n";
            ss << "                wsum = ts.v0.w; b0 = vl0; b1 = vl1; b2 = vl2;\n";
            ss << "            } else {\n";
            ss << "                float w0 = vl0 * ts.v0.w, w1 = vl1 * ts.v1.w, w2 = vl2 * ts.v2.w;\n";
            ss << "                wsum = w0 + w1 + w2;\n";
            ss << "                if (wsum > 1e-7) { float inv_wsum = 1.0 / wsum; b1 = w1 * inv_wsum; b2 = w2 * inv_wsum; b0 = 1.0 - b1 - b2; }\n";
            ss << "                else             { b0 = vl0; b1 = vl1; b2 = vl2; }\n";
            ss << "            }\n";
            ss << "        }\n";
        } else if (fb_smem) {
            ss << "        precise float _fe0 = sm_kahan_edge(sm_fb_e0[" << eff_tri_expr << "], fx, fy);\n";
            ss << "        precise float _fe1 = sm_kahan_edge(sm_fb_e1[" << eff_tri_expr << "], fx, fy);\n";
            ss << "        precise float _fe2 = sm_kahan_edge(sm_fb_e2[" << eff_tri_expr << "], fx, fy);\n";
            ss << "        precise float _fis = 1.0 / ((_fe0 + _fe1) + _fe2);\n";
            ss << "        l0 = _fe0 * _fis;\n";
            ss << "        l1 = _fe1 * _fis;\n";
            ss << "        l2 = _fe2 * _fis;\n";
            ss << "        pz = clamp(fma(fma(_fe2, _fzi.z, _fe1 * _fzi.y), _fis, _fzi.x), 0.0, 1.0);\n";
            if (!in_m5) {
                ss << "        if (" << (in_m4_ded ? "(SM_M4_MSAA >= 2u) && " : "") << "sm_m2_ctr) {\n";
                ss << "            precise float _vfe0 = sm_kahan_edge(sm_fb_e0[" << eff_tri_expr << "], vfx, vfy);\n";
                ss << "            precise float _vfe1 = sm_kahan_edge(sm_fb_e1[" << eff_tri_expr << "], vfx, vfy);\n";
                ss << "            precise float _vfe2 = sm_kahan_edge(sm_fb_e2[" << eff_tri_expr << "], vfx, vfy);\n";
                ss << "            precise float _vfis = 1.0 / ((_vfe0 + _vfe1) + _vfe2);\n";
                ss << "            vl0 = _vfe0 * _vfis; vl1 = _vfe1 * _vfis; vl2 = _vfe2 * _vfis;\n";
                ss << "            vpz = clamp(fma(fma(_vfe2, _fzi.z, _vfe1 * _fzi.y), _vfis, _fzi.x), 0.0, 1.0);\n";
                if (in_m4_ded && (hints.depth_write_en || hints.stencil_en || uses_frag_depth)) {
                    ss << "            if (SM_M4_MSAA == 2u) {\n";
                    ss << "                precise float _s1e0 = sm_kahan_edge(sm_fb_e0[" << eff_tri_expr << "], fx - 1.0, fy - 1.0);\n";
                    ss << "                precise float _s1e1 = sm_kahan_edge(sm_fb_e1[" << eff_tri_expr << "], fx - 1.0, fy - 1.0);\n";
                    ss << "                precise float _s1e2 = sm_kahan_edge(sm_fb_e2[" << eff_tri_expr << "], fx - 1.0, fy - 1.0);\n";
                    ss << "                precise float _s1is = 1.0 / ((_s1e0 + _s1e1) + _s1e2);\n";
                    ss << "                pz1 = clamp(fma(fma(_s1e2, _fzi.z, _s1e1 * _fzi.y), _s1is, _fzi.x), 0.0, 1.0);\n";
                    ss << "            }\n";
                }
                ss << "        } else { vl0 = l0; vl1 = l1; vl2 = l2; vpz = pz; }\n";
            } else {
                ss << "        vl0 = l0; vl1 = l1; vl2 = l2; vpz = pz;\n";
            }
            ss << "        if (_fiw.x == _fiw.y && _fiw.x == _fiw.z) {\n";
            ss << "            wsum = _fiw.x; b0 = vl0; b1 = vl1; b2 = vl2;\n";
            ss << "        } else {\n";
            ss << "            float w0 = vl0 * _fiw.x, w1 = vl1 * _fiw.y, w2 = vl2 * _fiw.z;\n";
            ss << "            wsum = w0 + w1 + w2;\n";
            ss << "            if (wsum > 1e-7) { float inv_wsum = 1.0 / wsum; b1 = w1 * inv_wsum; b2 = w2 * inv_wsum; b0 = 1.0 - b1 - b2; }\n";
            ss << "            else             { b0 = vl0; b1 = vl1; b2 = vl2; }\n";
            ss << "        }\n";
        } else {
            if (is_quad_mode) {
                if (use_shared_q) {
                    ss << "        SmTriSetup pe_b = sm_qe[" << eff_tri_expr << "];\n";
                } else if (is_full_cov) {
                    ss << "        SmTriSetup pe_b = sm_tris[17u];\n";
                } else {
                    ss << "        SmTriSetup pe_b = sm_tris[17u + " << eff_tri_expr << "];\n";
                }
                ss << "        precise float _ev0 = sm_kahan_edge(pe_b.v0, fx, fy);\n";
                ss << "        precise float _ev1 = sm_kahan_edge(pe_b.v1, fx, fy);\n";
                ss << "        precise float _ev2 = sm_kahan_edge(pe_b.v2, fx, fy);\n";
                ss << "        precise float _is = 1.0 / ((_ev0 + _ev1) + _ev2);\n";
                ss << "        l0 = _ev0 * _is;\n";
                ss << "        l1 = _ev1 * _is;\n";
                ss << "        l2 = _ev2 * _is;\n";
                ss << "        precise float _dz1 = ts.v1.z - ts.v0.z, _dz2 = ts.v2.z - ts.v0.z;\n";
                ss << "        pz = clamp(fma(fma(_ev2, _dz2, _ev1 * _dz1), _is, ts.v0.z), 0.0, 1.0);\n";
                if (in_m4) {
                    ss << "        if (((sm_fs.extra_cfg2 >> 12u) & 3u) == 1u) {\n"
                       << "            float _czmn = clamp(min(ts.v0.z, min(ts.v1.z, ts.v2.z)), 0.0, 1.0);\n"
                       << "            float _czmx = clamp(max(ts.v0.z, max(ts.v1.z, ts.v2.z)), 0.0, 1.0);\n"
                       << "            pz = clamp(pz, _czmn, _czmx);\n"
                       << "        }\n";
                }
                if (in_m4 && hints.has_vrs) {
                    ss << "        if (sm_vrs_coarse) {\n"
                       << "            precise float _fl0 = sm_edge_eval(s1, s2, _sm_vrs_fx, _sm_vrs_fy) * ts.area.x;\n"
                       << "            precise float _fl1 = sm_edge_eval(s2, s0, _sm_vrs_fx, _sm_vrs_fy) * ts.area.x;\n"
                       << "            precise float _fl2 = (1.0 - _fl0) - _fl1;\n"
                       << "            pz = clamp(fma(_fl2, _dz2, fma(_fl1, _dz1, ts.v0.z)), 0.0, 1.0);\n"
                       << "        }\n";
                }
                ss << "        if (sm_m2_ctr) {\n";
                ss << "            vl0 = sm_kahan_edge(pe_b.v0, vfx, vfy) * ts.area.x;\n";
                ss << "            vl1 = sm_kahan_edge(pe_b.v1, vfx, vfy) * ts.area.x;\n";
                ss << "            vl2 = (1.0 - vl0) - vl1;\n";
                ss << "            vpz = clamp(fma(vl2, _dz2, fma(vl1, _dz1, ts.v0.z)), 0.0, 1.0);\n";
                ss << "        } else { vl0 = l0; vl1 = l1; vl2 = l2; vpz = pz; }\n";
            } else {
                ss << "        vec2 s0 = ts.v0.xy, s1 = ts.v1.xy, s2 = ts.v2.xy;\n";
                ss << "        l0 = sm_edge_eval(s1, s2, fx, fy) * ts.area.x;\n";
                ss << "        l1 = sm_edge_eval(s2, s0, fx, fy) * ts.area.x;\n";
                ss << "        l2 = sm_edge_eval(s0, s1, fx, fy) * ts.area.x;\n";
                ss << "        precise float _dz1 = ts.v1.z - ts.v0.z, _dz2 = ts.v2.z - ts.v0.z;\n";
                ss << "        pz = clamp(fma(l2, _dz2, fma(l1, _dz1, ts.v0.z)), 0.0, 1.0);\n";
                if (in_m4) {
                    ss << "        if (((sm_fs.extra_cfg2 >> 12u) & 3u) == 1u) {\n"
                       << "            float _czmn = clamp(min(ts.v0.z, min(ts.v1.z, ts.v2.z)), 0.0, 1.0);\n"
                       << "            float _czmx = clamp(max(ts.v0.z, max(ts.v1.z, ts.v2.z)), 0.0, 1.0);\n"
                       << "            pz = clamp(pz, _czmn, _czmx);\n"
                       << "        }\n";
                }
                if (in_m4 && hints.has_vrs) {
                    ss << "        if (sm_vrs_coarse) {\n"
                       << "            precise float _fl0 = sm_edge_eval(s1, s2, _sm_vrs_fx, _sm_vrs_fy) * ts.area.x;\n"
                       << "            precise float _fl1 = sm_edge_eval(s2, s0, _sm_vrs_fx, _sm_vrs_fy) * ts.area.x;\n"
                       << "            precise float _fl2 = (1.0 - _fl0) - _fl1;\n"
                       << "            pz = clamp(fma(_fl2, _dz2, fma(_fl1, _dz1, ts.v0.z)), 0.0, 1.0);\n"
                       << "        }\n";
                }
                ss << "        if (sm_m2_ctr) {\n";
                ss << "            vl0 = sm_edge_eval(s1, s2, vfx, vfy) * ts.area.x;\n";
                ss << "            vl1 = sm_edge_eval(s2, s0, vfx, vfy) * ts.area.x;\n";
                ss << "            vl2 = (1.0 - vl0) - vl1;\n";
                ss << "            vpz = clamp(fma(vl2, _dz2, fma(vl1, _dz1, ts.v0.z)), 0.0, 1.0);\n";
                if (!is_quad_mode && !in_m4 && !in_m5 && (hints.depth_write_en || hints.stencil_en || uses_frag_depth)) {
                    ss << "            if (sm_pf_msaa2) {\n";
                    ss << "                precise float _l0s1 = sm_edge_eval(s1, s2, fx - 1.0, fy - 1.0) * ts.area.x;\n";
                    ss << "                precise float _l1s1 = sm_edge_eval(s2, s0, fx - 1.0, fy - 1.0) * ts.area.x;\n";
                    ss << "                precise float _l2s1 = (1.0 - _l0s1) - _l1s1;\n";
                    ss << "                pz1 = clamp(fma(_l2s1, _dz2, fma(_l1s1, _dz1, ts.v0.z)), 0.0, 1.0);\n";
                    ss << "            }\n";
                }
                ss << "        } else { vl0 = l0; vl1 = l1; vl2 = l2; vpz = pz; }\n";
            }
            ss << "        if (ts.v0.w == ts.v1.w && ts.v0.w == ts.v2.w) {\n";
            ss << "            wsum = ts.v0.w; b0 = vl0; b1 = vl1; b2 = vl2;\n";
            ss << "        } else {\n";
            ss << "            float w0 = vl0 * ts.v0.w, w1 = vl1 * ts.v1.w, w2 = vl2 * ts.v2.w;\n";
            ss << "            wsum = w0 + w1 + w2;\n";
            ss << "            if (wsum > 1e-7) { float inv_wsum = 1.0 / wsum; b1 = w1 * inv_wsum; b2 = w2 * inv_wsum; b0 = 1.0 - b1 - b2; }\n";
            ss << "            else             { b0 = vl0; b1 = vl1; b2 = vl2; }\n";
            ss << "        }\n";
        }
        if (in_m5) {
            if (sm_body_uses_ident("sm_gl_FragCoord"))
                ss << "        sm_gl_FragCoord = vec4(fx, fy, pz, wsum);\n";
        } else if (in_m4_ded) {
            const bool need_fc = sm_body_uses_ident("sm_gl_FragCoord");
            const bool need_sid = sm_body_uses_ident("sm_gl_SampleID");
            const bool need_spos = sm_body_uses_ident("sm_gl_SamplePosition");
            if (need_fc || need_sid || need_spos) {
                ss << "        if (SM_M4_MSAA != 0u && (SM_M4_MSAA != 3u || (sm_fs.extra_cfg & 0x01000000u) != 0u)) {\n";
                if (need_sid) {
                    ss << "            uint _sid = ((p.y & 1u) << 1u) | (p.x & 1u);\n";
                    ss << "            sm_gl_SampleID = int(_sid);\n";
                }
                if (need_spos)
                    ss << "            sm_gl_SamplePosition = vec2(fx * 0.5 - float(p.x >> 1u), fy * 0.5 - float(p.y >> 1u));\n";
                if (need_fc)
                    ss << "            sm_gl_FragCoord = ((SM_M4_MSAA >= 2u) && sm_m2_ctr) ? vec4(vfx * 0.5, vfy * 0.5, vpz, wsum) : (((sm_fs.extra_cfg & 0x02000000u) != 0u) ? vec4(fx * 0.5, fy * 0.5, pz, wsum) : vec4(float(p.x >> 1u) + 0.5, float(p.y >> 1u) + 0.5, pz, wsum));\n";
                ss << "        }";
                if (need_fc) ss << " else {\n            sm_gl_FragCoord = vec4(fx, fy, pz, wsum);\n        }\n";
                else         ss << "\n";
            }
        } else {
            const bool need_fc = !is_fused_vsfs || sm_body_uses_ident("sm_gl_FragCoord");
            const bool need_sid = !is_fused_vsfs || sm_body_uses_ident("sm_gl_SampleID");
            const bool need_spos = !is_fused_vsfs || sm_body_uses_ident("sm_gl_SamplePosition");
            if (need_fc || need_sid || need_spos) {
                ss << "        if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
                if (need_sid) {
                    ss << "            uint _sid = ((p.y & 1u) << 1u) | (p.x & 1u);\n";
                    ss << "            sm_gl_SampleID = int(_sid);\n";
                }
                if (need_spos)
                    ss << "            sm_gl_SamplePosition = ((sm_fs.extra_cfg2 & 2048u) != 0u) ? sm_fs.sample_locs[((p.y & 1u) << 1u) | (p.x & 1u)] : vec2(fx * 0.5 - float(p.x >> 1u), fy * 0.5 - float(p.y >> 1u));\n";
                if (need_fc)
                    ss << "            sm_gl_FragCoord = sm_m2_ctr ? vec4(vfx * 0.5, vfy * 0.5, vpz, wsum) : (((sm_fs.extra_cfg & 0x02000000u) != 0u) ? vec4(fx * 0.5, fy * 0.5, pz, wsum) : vec4(float(p.x >> 1u) + 0.5, float(p.y >> 1u) + 0.5, pz, wsum));\n";
                ss << "        }";
                if (need_fc || need_spos) {
                    ss << " else {\n";
                    if (need_spos) ss << "            sm_gl_SamplePosition = ((sm_fs.extra_cfg2 & 2048u) != 0u) ? sm_fs.sample_locs[0] : vec2(0.5);\n";
                    if (need_fc)   ss << "            sm_gl_FragCoord = vec4(fx, fy, pz, wsum);\n";
                    ss << "        }\n";
                } else {
                    ss << "\n";
                }
            }
            if (!is_fused_vsfs || uses_frag_depth || hints.depth_write_en || sm_body_uses_ident("sm_gl_FragDepth"))
                ss << "        sm_gl_FragDepth = pz;\n";
        }
        const std::string vbuf_name = is_fused_vsfs ? "sm_qv_smem" : "sm_clip_verts";
        const std::string vstr_expr = is_fused_vsfs ? (std::to_string(fused_stride) + "u") : "sm_fs.vert_stride_vec4";
        if (fb_smem) {
            ss << "        uint vi0 = (_fidx.x & 0x7FFFFFu) * " << vstr_expr << ";\n";
            ss << "        uint vi1 = (_fidx.y & 0x7FFFFFu) * " << vstr_expr << ";\n";
            ss << "        uint vi2 = (_fidx.z & 0x7FFFFFu) * " << vstr_expr << ";\n";
        } else {
            ss << "        uint vi0 = (ts.idx.x & 0x7FFFFFu) * " << vstr_expr << ";\n";
            ss << "        uint vi1 = (ts.idx.y & 0x7FFFFFu) * " << vstr_expr << ";\n";
            ss << "        uint vi2 = (ts.idx.z & 0x7FFFFFu) * " << vstr_expr << ";\n";
        }
        if ((!in_m5 && !in_m4_ded) || sm_body_uses_ident("sm_gl_BaryCoord") || sm_body_uses_ident("sm_gl_BaryCoordNoPersp") ||
            std::any_of(inputs.begin(), inputs.end(), [](const ReflectedIO& x){ return x.is_pervertex; })) {
            ss << "        bool _sm_bary_sw = (sm_gl_FrontFacing != ((sm_fs.extra_cfg2 & 1u) != 0u));\n";
            ss << "        bool _sm_bary_ur = ((sm_fs.extra_cfg2 & 32768u) != 0u);\n";
            ss << "        vec3 _sm_bp = _sm_bary_sw ? vec3(b0, b2, b1)   : vec3(b0, b1, b2);\n";
            ss << "        vec3 _sm_bn = _sm_bary_sw ? vec3(vl0, vl2, vl1) : vec3(vl0, vl1, vl2);\n";
            ss << "        sm_gl_BaryCoord        = _sm_bary_ur ? _sm_bp.yzx : _sm_bp;\n";
            ss << "        sm_gl_BaryCoordNoPersp = _sm_bary_ur ? _sm_bn.yzx : _sm_bn;\n";
        }

        if (reads_clip_dist || reads_cull_dist) {
            ss << "        if (sm_fs.vert_stride_vec4 >= 15u) {\n";
            ss << "            vec4 _ca0 = sm_clip_verts[vi0 + 13u], _cb0 = sm_clip_verts[vi0 + 14u];\n";
            ss << "            vec4 cda = _ca0 + (sm_clip_verts[vi1 + 13u] - _ca0) * b1 + (sm_clip_verts[vi2 + 13u] - _ca0) * b2;\n";
            ss << "            vec4 cdb = _cb0 + (sm_clip_verts[vi1 + 14u] - _cb0) * b1 + (sm_clip_verts[vi2 + 14u] - _cb0) * b2;\n";
            sm_emit_unpack_clip_cull(ss, "            ", "cda", "cdb", "((sm_fs.extra_cfg >> 16u) & 15u)",
                                     "sm_gl_ClipDistance", "sm_gl_CullDistance");
            ss << "        }\n";
        }

        for (const auto& io : inputs) {
            if (io.is_pervertex) {
                uint32_t pv_inner = (io.num_array_dims >= 2 && io.array_size > 0) ? io.array_size : 1u;
                bool pv_is_2d = (io.num_array_dims >= 2);
                uint32_t pv_vcount = (io.num_array_dims >= 2 && io.array_size2 > 0) ? io.array_size2 : ((io.array_size > 0) ? io.array_size : 3u);
                if (pv_vcount > 3u) pv_vcount = 3u;
                std::string s;
                if (io.component == 0) {
                    s = swiz(io.vecsize);
                } else {
                    s = ".";
                    for (uint32_t c = 0; c < io.vecsize && (io.component + c) < 4; ++c) s += comps[io.component + c];
                }
                ss << "        {\n"
                   << "            uint _pva = vi0, _pvb = _sm_bary_sw ? vi2 : vi1, _pvc = _sm_bary_sw ? vi1 : vi2;\n"
                   << "            uint _pvi[3] = _sm_bary_ur ? uint[3](_pvb, _pvc, _pva) : uint[3](_pva, _pvb, _pvc);\n";
                for (uint32_t v = 0; v < pv_vcount; ++v) {
                    for (uint32_t a = 0; a < pv_inner; ++a) {
                        uint32_t loc = io.location + a;
                        if (loc >= SM_MAX_VARYINGS) continue;
                        uint32_t off = 1u + loc;
                        std::string dst_var = pv_is_2d
                            ? (io.name + "[" + std::to_string(v) + "][" + std::to_string(a) + "]")
                            : (io.name + "[" + std::to_string(v) + "]");
                        std::string src_e = vbuf_name + "[_pvi[" + std::to_string(v) + "u] + " + std::to_string(off) + "u]" + s;
                        if (io.basetype == SPVC_BASETYPE_INT32)
                            ss << "            " << dst_var << " = floatBitsToInt(" << src_e << ");\n";
                        else if (io.basetype == SPVC_BASETYPE_UINT32)
                            ss << "            " << dst_var << " = floatBitsToUint(" << src_e << ");\n";
                        else if (io.basetype == SPVC_BASETYPE_INT16)
                            ss << "            " << dst_var << " = " << glsl_type_str(io.basetype, io.vecsize) << "(floatBitsToInt(" << src_e << "));\n";
                        else if (io.basetype == SPVC_BASETYPE_UINT16)
                            ss << "            " << dst_var << " = " << glsl_type_str(io.basetype, io.vecsize) << "(floatBitsToUint(" << src_e << "));\n";
                        else {
                            std::string cp = (io.basetype == SPVC_BASETYPE_FP16 || io.basetype == SPVC_BASETYPE_FP64)
                                ? (glsl_type_str(io.basetype, io.vecsize) + "(") : "";
                            std::string cs = cp.empty() ? "" : ")";
                            ss << "            " << dst_var << " = " << cp << src_e << cs << ";\n";
                        }
                    }
                }
                ss << "        }\n";
                continue;
            }
            if ((in_m5 || in_m4_ded || is_fused_vsfs) && !sm_body_uses_ident(io.name)) continue;
            uint32_t elems = (io.array_size > 0) ? io.array_size : std::max(1u, io.columns);
            for (uint32_t a = 0; a < elems; ++a) {
                uint32_t loc = io.location + a;
                if (loc >= SM_MAX_VARYINGS) continue;
                uint32_t off = 1u + loc;
                std::string dst_var = (io.array_size > 0 || io.columns > 1u) ? (io.name + "[" + std::to_string(a) + "]") : io.name;
                std::string s;
                if (io.component == 0) {
                    s = swiz(io.vecsize);
                } else {
                    s = ".";
                    for (uint32_t c = 0; c < io.vecsize && (io.component + c) < 4; ++c) s += comps[io.component + c];
                }
                ss << "        {\n";
                if (io.basetype == SPVC_BASETYPE_INT32) {
                    ss << "            " << dst_var << " = floatBitsToInt(" << vbuf_name << "[vi0 + " << off << "u]" << s << ");\n";
                } else if (io.basetype == SPVC_BASETYPE_UINT32) {
                    ss << "            " << dst_var << " = floatBitsToUint(" << vbuf_name << "[vi0 + " << off << "u]" << s << ");\n";
                } else if (io.basetype == SPVC_BASETYPE_INT16) {
                    ss << "            " << dst_var << " = " << glsl_type_str(io.basetype, io.vecsize) << "(floatBitsToInt(" << vbuf_name << "[vi0 + " << off << "u]" << s << "));\n";
                } else if (io.basetype == SPVC_BASETYPE_UINT16) {
                    ss << "            " << dst_var << " = " << glsl_type_str(io.basetype, io.vecsize) << "(floatBitsToUint(" << vbuf_name << "[vi0 + " << off << "u]" << s << "));\n";
                } else {
                    std::string cp = (io.basetype == SPVC_BASETYPE_FP16 || io.basetype == SPVC_BASETYPE_FP64)
                        ? (glsl_type_str(io.basetype, io.vecsize) + "(") : "";
                    std::string cs = cp.empty() ? "" : ")";
                    if (io.is_flat) {
                        ss << "            " << dst_var << " = " << cp << vbuf_name << "[vi0 + " << off << "u]" << s << cs << ";\n";
                    } else if (io.is_noperspective) {
                        ss << "            vec4 _v0 = " << vbuf_name << "[vi0 + " << off << "u];\n"
                           << "            vec4 interp = _v0 + (" << vbuf_name << "[vi1 + " << off << "u] - _v0) * vl1 + "
                           << "(" << vbuf_name << "[vi2 + " << off << "u] - _v0) * vl2;\n";
                        ss << "            " << dst_var << " = " << cp << "interp" << s << cs << ";\n";
                    } else {
                        ss << "            vec4 _v0 = " << vbuf_name << "[vi0 + " << off << "u];\n"
                           << "            vec4 interp = _v0 + (" << vbuf_name << "[vi1 + " << off << "u] - _v0) * b1 + "
                           << "(" << vbuf_name << "[vi2 + " << off << "u] - _v0) * b2;\n";
                        ss << "            " << dst_var << " = " << cp << "interp" << s << cs << ";\n";
                    }
                }
                ss << "        }\n";
            }
        }

        if (hints.has_discard_rects) {
            ss << "        if (lane_active && (sm_fs.extra_cfg2 & 4u) != 0u) {\n"
               << "            ivec2 _drp = ((sm_fs.extra_cfg & 0x01000000u) != 0u) ? ivec2(p >> 1u) : ivec2(p);\n"
               << "            uint _drn = min((sm_fs.extra_cfg2 >> 4u) & 15u, 8u);\n"
               << "            bool _dr_excl = (sm_fs.extra_cfg2 & 8u) != 0u;\n"
               << "            bool _dr_hit = false;\n"
               << "            for (uint _di = 0u; _di < _drn; ++_di) {\n"
               << "                ivec4 _dr = sm_fs.discard_rects[_di];\n"
               << "                if (_drp.x >= _dr.x && _drp.x < _dr.z && _drp.y >= _dr.y && _drp.y < _dr.w) { _dr_hit = true; break; }\n"
               << "            }\n"
               << "            bool _dr_pass = _dr_excl ? !_dr_hit : _dr_hit;\n"
               << "            if (!_dr_pass) { lane_active = false; sm_gl_HelperInvocation = true; }\n"
               << "        }\n";
        }

        if (early_stencil) {
            if (in_m4_ded) {
                ss << "        if (SM_M4_MSAA == 2u) {\n";
                ss << "            if (SM_M4_DTEST && (sm_fs.extra_cfg & 512u) != 0u) {\n";
                ss << "                if (((sm_pf_mask & 1u) != 0u) && (fb_ref_d  < sm_fs.depth_bounds.x || fb_ref_d  > sm_fs.depth_bounds.y)) sm_pf_mask &= ~1u;\n";
                ss << "                if (((sm_pf_mask & 2u) != 0u) && (fb_ref_d1 < sm_fs.depth_bounds.x || fb_ref_d1 > sm_fs.depth_bounds.y)) sm_pf_mask &= ~2u;\n";
                ss << "            }\n";
                ss << "            if (SM_M4_STENCIL && !fb_ro_stn && sm_pf_mask != 0u && (sm_fs.stencil_enable & 3u) == 3u) {\n";
                ss << "                uint scfg = sm_gl_FrontFacing ? sm_fs.stencil_front_cfg : sm_fs.stencil_back_cfg;\n";
                ss << "                uint sref = sm_gl_FrontFacing ? (sm_fs.stencil_refs & 0xFFu) : ((sm_fs.stencil_refs >> 8u) & 0xFFu);\n";
                ss << "                uint cmask = (scfg >> 16u) & 0xFFu, wmask = (scfg >> 24u) & 0xFFu;\n";
                ss << "                for (uint _es = 0u; _es < 2u; ++_es) {\n";
                ss << "                    if ((sm_pf_mask & (1u << _es)) == 0u) continue;\n";
                ss << "                    uint _epidx = pidx + _es;\n";
                ss << "                    uint old_s = sm_stencil_px[_epidx] & 0xFFu;\n";
                ss << "                    bool spass = sm_stencil_cmp(scfg & 7u, sref & cmask, old_s & cmask);\n";
                ss << "                    bool dpass = true;\n";
                ss << "                    if (spass && (sm_fs.stencil_enable & 4u) != 0u) {\n";
                ss << "                        uint dop = (sm_fs.stencil_enable >> 4u) & 7u;\n";
                ss << "                        dpass = sm_depth_cmp((_es == 0u) ? pz : pz1, uintBitsToFloat(sm_depth_px[_epidx]), dop);\n";
                ss << "                    }\n";
                ss << "                    uint sop = !spass ? ((scfg >> 3u) & 7u) : (dpass ? ((scfg >> 6u) & 7u) : ((scfg >> 9u) & 7u));\n";
                ss << "                    uint new_s = sm_stencil_apply(sop, old_s, sref) & 0xFFu;\n";
                ss << "                    if (wmask != 0u) sm_stencil_px[_epidx] = (old_s & (~wmask & 0xFFu)) | (new_s & wmask);\n";
                ss << "                    if (!spass || !dpass) sm_pf_mask &= ~(1u << _es);\n";
                ss << "                }\n";
                ss << "            }\n";
                ss << "            lane_active = (sm_pf_mask != 0u); sm_gl_HelperInvocation = !lane_active;\n";
                ss << "        } else {\n";
            } else if (!is_quad_mode && !in_m4_a2 && !in_m5) {
                ss << "        if (sm_pf_msaa2) {\n";
                ss << "            if ((sm_fs.extra_cfg & 512u) != 0u) {\n";
                ss << "                for (uint _es = 0u; _es < 2u; ++_es) {\n";
                ss << "                    if ((sm_pf_mask & (1u << _es)) == 0u) continue;\n";
                ss << "                    float db_z = uintBitsToFloat(sm_depth_px[pidx + _es]);\n";
                ss << "                    if (db_z < sm_fs.depth_bounds.x || db_z > sm_fs.depth_bounds.y) sm_pf_mask &= ~(1u << _es);\n";
                ss << "                }\n";
                ss << "            }\n";
                ss << "            if (sm_pf_mask != 0u && (sm_fs.stencil_enable & 3u) == 3u) {\n";
                ss << "                uint scfg = sm_gl_FrontFacing ? sm_fs.stencil_front_cfg : sm_fs.stencil_back_cfg;\n";
                ss << "                uint sref = sm_gl_FrontFacing ? (sm_fs.stencil_refs & 0xFFu) : ((sm_fs.stencil_refs >> 8u) & 0xFFu);\n";
                ss << "                uint cmask = (scfg >> 16u) & 0xFFu, wmask = (scfg >> 24u) & 0xFFu;\n";
                ss << "                for (uint _es = 0u; _es < 2u; ++_es) {\n";
                ss << "                    if ((sm_pf_mask & (1u << _es)) == 0u) continue;\n";
                ss << "                    uint _epidx = pidx + _es;\n";
                ss << "                    uint old_s = sm_stencil_px[_epidx] & 0xFFu;\n";
                ss << "                    bool spass = sm_stencil_cmp(scfg & 7u, sref & cmask, old_s & cmask);\n";
                ss << "                    bool dpass = true;\n";
                ss << "                    if (spass && (sm_fs.stencil_enable & 4u) != 0u) {\n";
                ss << "                        uint dop = (sm_fs.stencil_enable >> 4u) & 7u;\n";
                ss << "                        dpass = sm_depth_cmp((_es == 0u) ? pz : pz1, uintBitsToFloat(sm_depth_px[_epidx]), dop);\n";
                ss << "                    }\n";
                ss << "                    uint sop = !spass ? ((scfg >> 3u) & 7u) : (dpass ? ((scfg >> 6u) & 7u) : ((scfg >> 9u) & 7u));\n";
                ss << "                    uint new_s = sm_stencil_apply(sop, old_s, sref) & 0xFFu;\n";
                ss << "                    if (wmask != 0u) sm_stencil_px[_epidx] = (old_s & (~wmask & 0xFFu)) | (new_s & wmask);\n";
                ss << "                    if (!spass || !dpass) sm_pf_mask &= ~(1u << _es);\n";
                ss << "                }\n";
                ss << "            }\n";
                ss << "            lane_active = (sm_pf_mask != 0u); sm_gl_HelperInvocation = !lane_active;\n";
                ss << "        } else {\n";
            }
            if (in_m4_ded) ss << "        if (SM_M4_DTEST) {\n";
            ss << "        if (lane_active && (sm_fs.extra_cfg & 512u) != 0u) {\n";
            ss << "            float db_z = " << (in_m4 ? "fb_ref_d" : "uintBitsToFloat(sm_depth_px[pidx])") << ";\n";
            ss << "            if (db_z < sm_fs.depth_bounds.x || db_z > sm_fs.depth_bounds.y) { lane_active = false; sm_gl_HelperInvocation = true; }\n";
            ss << "        }\n";
            if (in_m4_ded) ss << "        }\n";
            if (in_m4_ded) ss << "        if (SM_M4_STENCIL) {\n";
            ss << "        if (lane_active && " << (in_m4_ded ? "!fb_ro_stn && " : "") << "(sm_fs.stencil_enable & 3u) == 3u) {\n";
            ss << "            uint scfg = sm_gl_FrontFacing ? sm_fs.stencil_front_cfg : sm_fs.stencil_back_cfg;\n";
            ss << "            uint sref = sm_gl_FrontFacing ? (sm_fs.stencil_refs & 0xFFu) : ((sm_fs.stencil_refs >> 8u) & 0xFFu);\n";
            ss << "            uint cmask = (scfg >> 16u) & 0xFFu;\n";
            ss << "            uint wmask = (scfg >> 24u) & 0xFFu;\n";
            ss << "            uint old_s = sm_stencil_px[pidx] & 0xFFu;\n";
            ss << "            bool spass = sm_stencil_cmp(scfg & 7u, sref & cmask, old_s & cmask);\n";
            ss << "            bool dpass = true;\n";
            ss << "            if (spass && (sm_fs.stencil_enable & 4u) != 0u) {\n";
            ss << "                uint dop = (sm_fs.stencil_enable >> 4u) & 7u;\n";
            ss << "                dpass = sm_depth_cmp(pz, uintBitsToFloat(sm_depth_px[pidx]), dop);\n";
            ss << "            }\n";
            ss << "            uint sop = !spass ? ((scfg >> 3u) & 7u) : (dpass ? ((scfg >> 6u) & 7u) : ((scfg >> 9u) & 7u));\n";
            ss << "            uint new_s = sm_stencil_apply(sop, old_s, sref) & 0xFFu;\n";
            ss << "            if (wmask != 0u) sm_stencil_px[pidx] = (old_s & (~wmask & 0xFFu)) | (new_s & wmask);\n";
            ss << "            if (!spass || !dpass) { lane_active = false; sm_gl_HelperInvocation = true; }\n";
            ss << "        }\n";
            if (in_m4_ded) ss << "        }\n";
            if (in_m4_ded || (!is_quad_mode && !in_m4_a2 && !in_m5)) ss << "        }\n";
            if (in_m4_a2) {
                ss << "        if ((sm_fs.extra_cfg2 & 1024u) != 0u && (sm_fs.extra_cfg & 0x01000000u) != 0u) {\n"
                   << "            uint _sb2 = lane_active ? (1u << sm_quad_lane) : 0u;\n"
                   << "            uint _sm2 = _sb2 | subgroupQuadSwapHorizontal(_sb2); _sm2 |= subgroupQuadSwapVertical(_sm2);\n"
                   << "            sm_gl_SampleMaskIn[0] = int(_sm2);\n"
                   << "        }\n";
            }
        }
        // v1.5 Inline Read-Only Early-Z for Fused Quad FS (skybox, deferred lighting, fog, SSAO, SSR quads!)
        if (is_quad_mode && !uses_frag_depth && hints.depth_test_en) {
            ss << "        if (lane_active && (sm_fs.extra_cfg & 32u) != 0u) {\n";
            ss << "            uint fq_dop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
            ss << "            if (!sm_depth_cmp(pz, uintBitsToFloat(sm_depth_px[pidx]), fq_dop)) { lane_active = false; sm_gl_HelperInvocation = true; }\n";
            ss << "        }\n";
        }
        // Zero-init non-array output globals to eliminate loop-carried PHI shared-mem spills on Hopper!
        if (!in_m5) {
            for (const auto& io : outputs) {
                if (io.array_size == 0 && io.columns <= 1u) {
                    if (io.location < SM_MAX_MRT && (hints.write_mask[io.location] & 0xFu) == 0u) continue;
                    ss << "        " << io.name << " = " << glsl_type_str(io.basetype, io.vecsize) << "(0);\n";
                }
            }
        }
        if (!in_m4_ded || uses_frag_depth || sm_body_uses_ident("sm_gl_FragDepth"))
            ss << "        sm_gl_FragDepth = pz;\n";
        else
            ss << "        if (SM_M4_DWRITE) sm_gl_FragDepth = pz;\n";
        ss << "        sm_discarded = false;\n";
        const char* fs_fn_call = "sm_user_fs_main();";
        if (enable_pstats_bda) {
            ss << "        if ((sm_fs.extra_cfg2 & 256u) != 0u) {\n"
               << "            uint _pfs_c = subgroupBallotBitCount(subgroupBallot(lane_active));\n"
               << "            if (subgroupElect() && _pfs_c > 0u) {\n"
               << "                SmQ64Buf _pq = SmQ64Buf(packUint2x32(uvec2(sm_fs.pstats_bda_lo, sm_fs.pstats_bda_hi)));\n"
               << "                atomicAdd(_pq.v[sm_fs.pstats_query_slot], uint64_t(_pfs_c));\n"
               << "            }\n"
               << "        }\n";
        }
        if (in_m4_a2 && hints.has_vrs) {
            ss << "        if (sm_vrs_coarse) {\n"
               << "            if (sm_vrs_is_ldr) {\n"
               << "                sm_user_fs_main();\n"
               << "                sm_vrs_ldr[sm_vrs_bid] = sm_discarded ? 0u : 1u;\n";
            if (uses_frag_depth) ss << "                sm_vrs_dep[sm_vrs_bid] = sm_gl_FragDepth;\n";
            for (const auto& io : outputs) {
                if (io.array_size == 0 && io.index == 0 && io.location < SM_MAX_MRT) {
                    ss << "                sm_vrs_out_" << io.location << "[sm_vrs_bid] = "
                       << pack_varying_to_vec4(io.name, io.basetype, io.vecsize) << ";\n";
                }
            }
            ss << "            }\n"
               << "            barrier();\n"
               << "            if (lane_active) {\n"
               << "                sm_discarded = (sm_vrs_ldr[sm_vrs_bid] == 0u);\n";
            if (uses_frag_depth) ss << "                sm_gl_FragDepth = sm_vrs_dep[sm_vrs_bid];\n";
            for (const auto& io : outputs) {
                if (io.array_size == 0 && io.index == 0 && io.location < SM_MAX_MRT) {
                    std::string sv = "sm_vrs_out_" + std::to_string(io.location) + "[sm_vrs_bid]" + swiz(io.vecsize);
                    if (io.basetype == SPVC_BASETYPE_INT32)
                        ss << "                " << io.name << " = floatBitsToInt(" << sv << ");\n";
                    else if (io.basetype == SPVC_BASETYPE_UINT32)
                        ss << "                " << io.name << " = floatBitsToUint(" << sv << ");\n";
                    else if (io.basetype == SPVC_BASETYPE_FP16)
                        ss << "                " << io.name << " = " << glsl_type_str(io.basetype, io.vecsize) << "(" << sv << ");\n";
                    else
                        ss << "                " << io.name << " = " << sv << ";\n";
                }
            }
            ss << "            }\n"
               << "            barrier();\n"
               << "        } else {\n";
            if (!fs_needs_quad_helpers) ss << "            if (lane_active) { sm_user_fs_main(); }\n";
            else                        ss << "            if (subgroupAny(lane_active)) { sm_user_fs_main(); }\n";
            ss << "        }\n";
        } else if (fb_smem) {
            if (!fs_needs_quad_helpers) {
                if (early_stencil && in_m4_ded) ss << "        if (!(SM_M4_STENCIL || SM_M4_DTEST) || lane_active) { " << fs_fn_call << " }\n";
                else if (early_stencil)     ss << "        if (lane_active) { " << fs_fn_call << " }\n";
                else                        ss << "        " << fs_fn_call << "\n";
            } else {
                if (early_stencil && in_m4_ded) {
                    ss << "        if (SM_M4_STENCIL || SM_M4_DTEST) { uint _ql2 = lane_active ? 1u : 0u; _ql2 |= subgroupQuadSwapHorizontal(_ql2); _ql2 |= subgroupQuadSwapVertical(_ql2); if (_ql2 != 0u) { " << fs_fn_call << " } } else { " << fs_fn_call << " }\n";
                } else if (early_stencil) {
                    ss << "        { uint _ql2 = lane_active ? 1u : 0u; _ql2 |= subgroupQuadSwapHorizontal(_ql2); _ql2 |= subgroupQuadSwapVertical(_ql2); if (_ql2 != 0u) { " << fs_fn_call << " } }\n";
                } else {
                    ss << "        " << fs_fn_call << "\n";
                }
            }
        } else if (!fs_needs_quad_helpers) {
            ss << "        if (lane_active) { " << fs_fn_call << " }\n";
        } else {
            ss << "        if (subgroupAny(lane_active)) { " << fs_fn_call << " }\n";
        }
        if (!is_quad_mode && hints.line_stipple) {
            ss << "        if (lane_active && !sm_discarded && (sm_fs.line_stipple_cfg & (1u << 25u)) != 0u && sm_fs.vert_stride_vec4 >= 16u) {\n"
               << "            float _u0 = sm_clip_verts[vi0 + 15u].x;\n"
               << "            float _u = _u0 + (sm_clip_verts[vi1 + 15u].x - _u0) * l1 + (sm_clip_verts[vi2 + 15u].x - _u0) * l2;\n"
               << "            uint _sf = max((sm_fs.line_stipple_cfg >> 16u) & 0x1FFu, 1u);\n"
               << "            uint _sp = sm_fs.line_stipple_cfg & 0xFFFFu;\n"
               << "            uint _sc = uint(max(_u, 0.0));\n"
               << "            uint _sb = (_sc / _sf) & 15u;\n"
               << "            if (((_sp >> _sb) & 1u) == 0u) sm_discarded = true;\n"
               << "        }\n";
        }
        if (in_m5) return;
        if (!is_quad_mode && !in_m4 && has_discard) {
            ss << "        if (lane_active && (sm_fs.mat_filter_id & 0x10000000u) != 0u) {\n";
            ss << "            sm_vis_px[pidx] = sm_discarded ? 0xFFFFFFFFFFFFFFFEul : 0xFFFFFFFFFFFFFFFFul;\n";
            ss << "        }\n";
            ss << "        if (lane_active && sm_discarded && sm_fs.peel_out_hdr != 0u) {\n";
            ss << "            sm_vis_px[pidx] = orig_vis;\n";
            ss << "            atomicOr(sm_peel_any, 1u);\n";
            ss << "        }\n";
        }
        if (in_m4_ded) {
            auto emit_m4_sample_commit = [&](bool s1) {
                const char* kvar = s1 ? "sm_keep1" : "sm_keep0";
                const char* pid_e = s1 ? "(pidx + 1u)" : "pidx";
                const char* rd_v  = s1 ? "fb_ref_d1" : "fb_ref_d";
                const char* dd_v  = s1 ? "fb_depth_dirty1" : "fb_depth_dirty";
                const char* pe_v  = s1 ? "fb_px_en1" : "fb_px_en";
                const char* pz_e  = uses_frag_depth ? "clamp(sm_gl_FragDepth, 0.0, 1.0)" : (s1 ? "pz1" : "pz");
                ss << "        bool " << kvar << " = ((sm_pf_mask & " << (s1 ? "2u" : "1u") << ") != 0u) && !sm_discarded;\n";
                if (!early_stencil) {
                    if (hints.depth_bounds_en) {
                        ss << "        if (SM_M4_DTEST && " << kvar << " && (sm_fs.extra_cfg & 512u) != 0u) {\n";
                        ss << "            if (" << rd_v << " < sm_fs.depth_bounds.x || " << rd_v << " > sm_fs.depth_bounds.y) " << kvar << " = false;\n";
                        ss << "        }\n";
                    }
                    if (hints.stencil_en) {
                        ss << "        if (SM_M4_STENCIL && " << kvar << " && !fb_ro_stn && (sm_fs.stencil_enable & 3u) == 3u) {\n";
                        ss << "            uint scfg = sm_gl_FrontFacing ? sm_fs.stencil_front_cfg : sm_fs.stencil_back_cfg;\n";
                        ss << "            uint sref = sm_gl_FrontFacing ? (sm_fs.stencil_refs & 0xFFu) : ((sm_fs.stencil_refs >> 8u) & 0xFFu);\n";
                        ss << "            uint cmask = (scfg >> 16u) & 0xFFu, wmask = (scfg >> 24u) & 0xFFu;\n";
                        ss << "            uint old_s = sm_stencil_px[" << pid_e << "] & 0xFFu;\n";
                        ss << "            bool spass = sm_stencil_cmp(scfg & 7u, sref & cmask, old_s & cmask);\n";
                        ss << "            bool dpass = true;\n";
                        ss << "            if (spass && (sm_fs.stencil_enable & 4u) != 0u) {\n";
                        ss << "                uint dop = (sm_fs.stencil_enable >> 4u) & 7u;\n";
                        ss << "                dpass = sm_depth_cmp(" << pz_e << ", uintBitsToFloat(sm_depth_px[" << pid_e << "]), dop);\n";
                        ss << "            }\n";
                        ss << "            uint sop = !spass ? ((scfg >> 3u) & 7u) : (dpass ? ((scfg >> 6u) & 7u) : ((scfg >> 9u) & 7u));\n";
                        ss << "            uint new_s = sm_stencil_apply(sop, old_s, sref) & 0xFFu;\n";
                        ss << "            if (wmask != 0u) sm_stencil_px[" << pid_e << "] = (old_s & (~wmask & 0xFFu)) | (new_s & wmask);\n";
                        ss << "            if (!spass || !dpass) " << kvar << " = false;\n";
                        ss << "        }\n";
                    }
                }
                if (uses_frag_depth && hints.depth_test_en) {
                    ss << "        if (SM_M4_DTEST && " << kvar << " && (sm_fs.extra_cfg & 32u) != 0u && (sm_fs.stencil_enable & 3u) != 3u) {\n";
                    ss << "            uint ldop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
                    ss << "            if (!sm_depth_cmp(clamp(sm_gl_FragDepth, 0.0, 1.0), " << rd_v << ", ldop)) " << kvar << " = false;\n";
                    ss << "        }\n";
                }
                ss << "        if (" << kvar << ") {\n";
                ss << "            sm_occ_cnt += 1u;\n";
                if (hints.depth_write_en) {
                    ss << "            if (SM_M4_DWRITE && sm_fs.depth_write != 0u) {\n";
                    ss << "                " << rd_v << " = " << pz_e << ";\n";
                    ss << "                m4_d_changed = true;\n";
                    ss << "                if (fb_db_en) " << pe_v << " = " << pe_v << " && (" << rd_v << " >= sm_fs.depth_bounds.x && " << rd_v << " <= sm_fs.depth_bounds.y);\n";
                    if (!fs_has_side_effects) {
                        ss << "                if (!SM_M4_STENCIL || fb_yslice) { " << dd_v << " = true; }\n";
                        ss << "                else { sm_depth_px[" << pid_e << "] = floatBitsToUint(" << rd_v << "); }\n";
                    } else {
                        ss << "                sm_depth_px[" << pid_e << "] = floatBitsToUint(" << rd_v << ");\n";
                    }
                    ss << "            }\n";
                }
                for (const auto& io : outputs) {
                    if (io.array_size == 0 && io.index == 0 && io.location < SM_MAX_MRT) emit_rt_store((int)io.location, io, !bacc_rts.empty(), s1);
                }
                ss << "        }\n";
            };
            ss << "        if (SM_M4_MSAA == 2u) {\n";
            emit_m4_sample_commit(false);
            emit_m4_sample_commit(true);
            ss << "        } else {\n";
        } else if (!is_quad_mode && !in_m4_a2) {
            ss << "        uint _pf_n = sm_pf_msaa2 ? 2u : 1u;\n";
            ss << "        uint _sav_px = p.x, _sav_pidx = pidx; float _sav_pz = pz;\n";
            ss << "        for (uint _pfs = 0u; _pfs < _pf_n; ++_pfs) {\n";
            ss << "        if (sm_pf_msaa2) { p.x = _sav_px + _pfs; pidx = _sav_pidx + _pfs; if (_pfs == 1u) pz = " << ((hints.depth_write_en || hints.stencil_en || uses_frag_depth) ? "pz1" : "_sav_pz") << "; }\n";
        }
        ss << "        bool sm_keep = " << ((!is_quad_mode && !in_m4) ? "(sm_pf_msaa2 ? ((sm_pf_mask & (1u << _pfs)) != 0u) : lane_active)" : "lane_active") << " && !sm_discarded;\n";
        if (!early_stencil) {
            if (hints.depth_bounds_en) {
                ss << "        if (" << (in_m4_ded ? "SM_M4_DTEST && " : "") << "sm_keep && (sm_fs.extra_cfg & 512u) != 0u) {\n";
                ss << "            float db_z = " << (in_m4 ? "fb_ref_d" : "uintBitsToFloat(sm_depth_px[pidx])") << ";\n";
                ss << "            if (db_z < sm_fs.depth_bounds.x || db_z > sm_fs.depth_bounds.y) sm_keep = false;\n";
                ss << "        }\n";
            }
            if (!is_mode5_only && hints.stencil_en) {
                ss << "        if (" << (in_m4_ded ? "SM_M4_STENCIL && " : "") << "sm_keep && " << (in_m4_ded ? "!fb_ro_stn && " : "") << "(sm_fs.stencil_enable & 3u) == 3u) {\n";
                ss << "            uint scfg = sm_gl_FrontFacing ? sm_fs.stencil_front_cfg : sm_fs.stencil_back_cfg;\n";
                ss << "            uint sref = sm_gl_FrontFacing ? (sm_fs.stencil_refs & 0xFFu) : ((sm_fs.stencil_refs >> 8u) & 0xFFu);\n";
                ss << "            uint cmask = (scfg >> 16u) & 0xFFu;\n";
                ss << "            uint wmask = (scfg >> 24u) & 0xFFu;\n";
                ss << "            uint old_s = sm_stencil_px[pidx] & 0xFFu;\n";
                ss << "            bool spass = sm_stencil_cmp(scfg & 7u, sref & cmask, old_s & cmask);\n";
                ss << "            bool dpass = true;\n";
                ss << "            if (spass && (sm_fs.stencil_enable & 4u) != 0u) {\n";
                ss << "                uint dop = (sm_fs.stencil_enable >> 4u) & 7u;\n";
                ss << "                float fz = " << (uses_frag_depth ? "clamp(sm_gl_FragDepth, 0.0, 1.0)" : "pz") << ";\n";
                ss << "                dpass = sm_depth_cmp(fz, uintBitsToFloat(sm_depth_px[pidx]), dop);\n";
                ss << "            }\n";
                ss << "            uint sop = !spass ? ((scfg >> 3u) & 7u) : (dpass ? ((scfg >> 6u) & 7u) : ((scfg >> 9u) & 7u));\n";
                ss << "            uint new_s = sm_stencil_apply(sop, old_s, sref) & 0xFFu;\n";
                ss << "            if (wmask != 0u) sm_stencil_px[pidx] = (old_s & (~wmask & 0xFFu)) | (new_s & wmask);\n";
                ss << "            if (!spass || !dpass) sm_keep = false;\n";
                ss << "        }\n";
            }
        }
        if (uses_frag_depth && hints.depth_test_en) {
            ss << "        if (" << (in_m4_ded ? "SM_M4_DTEST && " : "") << "sm_keep && (sm_fs.extra_cfg & 32u) != 0u && (sm_fs.stencil_enable & 3u) != 3u) {\n";
            ss << "            uint ldop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
            if (in_m4) {
                ss << "            if (!sm_depth_cmp(clamp(sm_gl_FragDepth, 0.0, 1.0), fb_ref_d, ldop)) sm_keep = false;\n";
            } else {
                ss << "            if (!sm_depth_cmp(clamp(sm_gl_FragDepth, 0.0, 1.0), uintBitsToFloat(sm_depth_px[pidx]), ldop)) sm_keep = false;\n";
            }
            ss << "        }\n";
        }
        ss << "        if (sm_keep) {\n";
        if (!is_quad_mode) {
            ss << "            sm_occ_cnt += 1u;\n";
            if (sp_peel_capable || in_m4) ss << "            sm_px_kept = true;\n";
            if (hints.depth_write_en) {
                if (in_m4_ded && !fs_has_side_effects) {
                    ss << "            if (SM_M4_DWRITE && sm_fs.depth_write != 0u) {\n";
                    ss << "                if (!SM_M4_STENCIL || fb_yslice) {\n";
                    ss << "                    fb_depth_dirty = true;\n";
                    ss << "                } else {\n";
                    ss << "                    sm_depth_px[pidx] = floatBitsToUint(" << (uses_frag_depth ? "clamp(sm_gl_FragDepth, 0.0, 1.0)" : "pz") << ");\n";
                    ss << "                }\n";
                    ss << "            }\n";
                } else if (in_m4_a2 && uses_frag_depth && !early_any_blend && !fs_has_side_effects) {
                    ss << "            if (sm_fs.depth_write != 0u) fb_depth_dirty = true;\n";
                } else {
                    ss << "            if (" << (in_m4_ded ? "SM_M4_DWRITE && " : "") << "sm_fs.depth_write != 0u) {\n";
                    ss << "                uint sm_zu = floatBitsToUint(" << (uses_frag_depth ? "clamp(sm_gl_FragDepth, 0.0, 1.0)" : "pz") << ");\n";
                    ss << "                if ((sm_fs.mat_filter_id & 0x40000000u) != 0u) {\n";
                    ss << "                    if ((sm_fs.mat_filter_id & 0x20000000u) != 0u) atomicMax(sm_depth_px[pidx], sm_zu);\n";
                    ss << "                    else                                           atomicMin(sm_depth_px[pidx], sm_zu);\n";
                    ss << "                } else {\n";
                    ss << "                    sm_depth_px[pidx] = sm_zu;\n";
                    ss << "                }\n";
                    ss << "            }\n";
                }
            }
        } else {
            if (quad_occ) ss << "            sm_passed_occ = true;\n";
            if (hints.depth_write_en) {
                ss << "            if (sm_fs.depth_write != 0u) {\n";
                ss << "                sm_depth_px[pidx] = floatBitsToUint(" << (uses_frag_depth ? "clamp(sm_gl_FragDepth, 0.0, 1.0)" : "pz") << ");\n";
                ss << "            }\n";
            }
        }
        for (const auto& io : outputs) {
            if (io.array_size == 0 && io.index == 0 && io.location < SM_MAX_MRT) emit_rt_store((int)io.location, io, !is_quad_mode && !bacc_rts.empty());
        }
        ss << "        }\n";
        if (in_m4_ded) {
            ss << "        }\n";
        } else if (!is_quad_mode && !in_m4_a2) {
            ss << "        }\n";
            ss << "        if (sm_pf_msaa2) { p.x = _sav_px; pidx = _sav_pidx; pz = _sav_pz; }\n";
        }
    };

    ss << "void main() {\n";
    ss << "    uint tid = gl_LocalInvocationIndex;\n";
    ss << "    sm_quad_lane = tid & 3u;\n";

    // =========================================================================
    // Wave 2B-2 Dedicated Mini Mode-5 Alpha-Test Module (`is_mode5_only == true`):
    //   Zero Mode 0/1/2/3/4 code, Zero color RT/blend/stencil bloat, spvtools::Optimizer
    //   backward-sliced alpha test, O(log2 N) sorted-bin slice lookup -> ~40 regs, max Hopper occupancy!
    // =========================================================================
    if (is_mode5_only) {
        // Wave 3C-2 / 3E-1: Lean-VGPR Mode 5 + Associative Interleaved-Chunk Hot-Tile Splitting (0B spill, 50% MaxOcc, 8-16x straggler speedup!)
        ss << "    uint _m5_raw_tid = sm_active_tiles[sm_fs.peel_in_base + gl_WorkGroupID.x];\n";
        ss << "    uint sm_tile_id = _m5_raw_tid & 0x3FFFFFu;\n";
        ss << "    uint fb_sub = tid >> 5u;\n";
        ss << "    uint fb_wq  = (tid >> 2u) & 7u;\n";
        ss << "    uvec2 p = uvec2((sm_tile_id % sm_fs.tiles_x) * 16u + (((fb_sub & 1u) << 3u) | ((fb_wq & 3u) << 1u) | (sm_quad_lane & 1u)),\n";
        ss << "                    (sm_tile_id / sm_fs.tiles_x) * 16u + (((fb_sub >> 1u) << 2u) | ((fb_wq >> 2u) << 1u) | ((sm_quad_lane >> 1u) & 1u)));\n";
        ss << "    bool in_bounds = (p.x < sm_fs.width && p.y < sm_fs.height);\n";
        ss << "    bool m5_mat_filt = (sm_fs.mat_filter_id & 0x80000000u) != 0u;\n";
        ss << "    uint m5_my_mat   = sm_fs.mat_filter_id & 0x7Fu;\n";
        ss << "    bool m5_vis_mode = (sm_fs.extra_cfg & 0x08000000u) != 0u;\n";
        ss << "    if (tid == 0u) {\n";
        ss << "        sm_m5_sl_idx = (_m5_raw_tid >> 22u) & 15u;\n";
        ss << "        sm_m5_sl_cnt = ((_m5_raw_tid >> 26u) & 15u) + 1u;\n";
        ss << "        SmFbU32RW _tc0 = SmFbU32RW(packUint2x32(uvec2(sm_fs.qv_vb0_lo, sm_fs.qv_vb0_hi)));\n";
        ss << "        sm_q_ntri = min(_tc0.w[sm_tile_id], sm_fs.qv_vb0_stride);\n";
        ss << "        if (!m5_mat_filt) {\n";
        ss << "            _tc0.w[sm_tile_id] = 0u;\n";
        ss << "            _tc0.w[sm_fs.qv_vb1_stride + 8u + sm_tile_id] = 0u;\n";
        ss << "        }\n";
        ss << "    }\n";
        ss << "    barrier();\n";
        ss << "    if (sm_q_ntri == 0u) return;\n";
        ss << "    bool m5_direct_slice = (!m5_mat_filt) || (sm_q_ntri <= 4096u);\n";
        ss << "    if (m5_direct_slice) {\n";
        ss << "        if (tid == 0u) {\n";
        ss << "            if (!m5_mat_filt) {\n";
        ss << "                sm_m5_lo = 0u; sm_m5_hi = sm_q_ntri;\n";
        ss << "            } else {\n";
        ss << "                SmFbU32RO _tb0 = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "                uint _bb0 = sm_tile_id * sm_fs.qv_vb0_stride;\n";
        ss << "                uint lo = 0u, hi = sm_q_ntri;\n";
        ss << "                while (lo < hi) {\n";
        ss << "                    uint mid = (lo + hi) >> 1u;\n";
        ss << "                    if ((_tb0.w[_bb0 + mid] >> 24u) < m5_my_mat) lo = mid + 1u;\n";
        ss << "                    else hi = mid;\n";
        ss << "                }\n";
        ss << "                uint slo = lo;\n";
        ss << "                hi = sm_q_ntri;\n";
        ss << "                while (lo < hi) {\n";
        ss << "                    uint mid = (lo + hi) >> 1u;\n";
        ss << "                    if ((_tb0.w[_bb0 + mid] >> 24u) <= m5_my_mat) lo = mid + 1u;\n";
        ss << "                    else hi = mid;\n";
        ss << "                }\n";
        ss << "                sm_m5_lo = slo; sm_m5_hi = lo;\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        barrier();\n";
        ss << "        if (sm_m5_lo >= sm_m5_hi) return;\n";
        ss << "    }\n";
        ss << "    bool fb_gw = (((sm_fs.qv_vcount >> 4u) & 7u) == 4u || ((sm_fs.qv_vcount >> 4u) & 7u) == 6u);\n";
        ss << "    bool fb_tie_last = (((sm_fs.qv_vcount >> 4u) & 7u) == 3u || ((sm_fs.qv_vcount >> 4u) & 7u) == 6u);\n";
        ss << "    float fb_ref_d = in_bounds ? uintBitsToFloat(sm_depth_px[p.y * sm_fs.width + p.x]) : (fb_gw ? 1.0 : 0.0);\n";
        ss << "    bool fb_px_en = in_bounds && (((sm_fs.qv_vcount & 262144u) == 0u) || (fb_ref_d >= sm_fs.depth_bounds.x && fb_ref_d <= sm_fs.depth_bounds.y));\n";
        ss << "    float fb_best_d = fb_ref_d;\n";
        ss << "    bool fb_d_hit = false;\n";
        ss << "    uint64_t fb_best_vis = 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "    float fb_w_zmin = subgroupMin(fb_px_en ? fb_ref_d : 1e30);\n";
        ss << "    float fb_w_zmax = subgroupMax(fb_px_en ? fb_ref_d : -1e30);\n";
        ss << "    if (subgroupElect()) { sm_fb_wzmin[gl_SubgroupID] = fb_w_zmin; sm_fb_wzmax[gl_SubgroupID] = fb_w_zmax; }\n";
        ss << "    barrier();\n";
        ss << "    if (tid == 0u) {\n";
        ss << "        float mn = 1e30, mx = -1e30;\n";
        ss << "        for (uint w = 0u; w < gl_NumSubgroups; ++w) { mn = min(mn, sm_fb_wzmin[w]); mx = max(mx, sm_fb_wzmax[w]); }\n";
        ss << "        sm_fb_tzmin = mn; sm_fb_tzmax = mx;\n";
        ss << "    }\n";
        ss << "    barrier();\n";
        ss << "    if (sm_fb_tzmin > sm_fb_tzmax) return;\n";
        ss << "    uint m5_wstart = m5_direct_slice ? sm_m5_lo : (sm_m5_sl_idx * 256u);\n";
        ss << "    uint m5_wend   = m5_direct_slice ? sm_m5_hi : sm_q_ntri;\n";
        ss << "    uint m5_wstep  = m5_direct_slice ? max(sm_m5_hi - sm_m5_lo, 1u) : (sm_m5_sl_cnt * 256u);\n";
        ss << "    for (uint wbase = m5_wstart; wbase < m5_wend; wbase += m5_wstep) {\n";
        ss << "        if (wbase > m5_wstart) barrier();\n";
        ss << "        uint mcnt = m5_direct_slice ? (sm_m5_hi - wbase) : min(256u, sm_q_ntri - wbase);\n";
        ss << "        if (!m5_direct_slice) {\n";
        ss << "            if (tid == 0u) sm_fb_wcnt = 0u;\n";
        ss << "            barrier();\n";
        ss << "            if (tid < mcnt) {\n";
        ss << "                SmFbU32RO _tbf = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "                uint raw = _tbf.w[sm_tile_id * sm_fs.qv_vb0_stride + wbase + tid];\n";
        ss << "                if ((raw >> 24u) == m5_my_mat) {\n";
        ss << "                    uint dst = atomicAdd(sm_fb_wcnt, 1u);\n";
        ss << "                    sm_m5_filt[dst] = raw & 0x00FFFFFFu;\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "            barrier();\n";
        ss << "            mcnt = sm_fb_wcnt;\n";
        ss << "            barrier();\n";
        ss << "            if (mcnt == 0u) continue;\n";
        ss << "        }\n";
        ss << "        uint m5_cstart = m5_direct_slice ? (sm_m5_sl_idx << 6u) : 0u;\n";
        ss << "        uint m5_cstep  = m5_direct_slice ? (sm_m5_sl_cnt << 6u) : 64u;\n";
        ss << "        for (uint cbase = m5_cstart; cbase < mcnt; cbase += m5_cstep) {\n";
        ss << "            bool m5_tightened = (wbase > m5_wstart) || (cbase > m5_cstart);\n";
        ss << "            if (m5_tightened) {\n";
        ss << "                if (subgroupElect()) { sm_fb_wzmin[gl_SubgroupID] = fb_w_zmin; sm_fb_wzmax[gl_SubgroupID] = fb_w_zmax; }\n";
        ss << "                barrier();\n";
        ss << "                if (tid == 0u) {\n";
        ss << "                    float mn = 1e30, mx = -1e30;\n";
        ss << "                    for (uint w = 0u; w < gl_NumSubgroups; ++w) { mn = min(mn, sm_fb_wzmin[w]); mx = max(mx, sm_fb_wzmax[w]); }\n";
        ss << "                    sm_fb_tzmin = mn; sm_fb_tzmax = mx;\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "            uint fb_cnt = min(64u, mcnt - cbase);\n";
        ss << "            if (tid < 16u) sm_fb_sub[tid >> 1u][tid & 1u] = 0u;\n";
        ss << "            barrier();\n";
        // Wave 3A/3C-2: Single-pass cooperative SmTriSetup load (BDA + tile Hi-Z localized to load block!)
        ss << "            if (tid < fb_cnt) {\n";
        ss << "                SmFbU32RO _tbl = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "                uint _btid = m5_direct_slice ? (_tbl.w[sm_tile_id * sm_fs.qv_vb0_stride + wbase + cbase + tid] & 0x00FFFFFFu) : sm_m5_filt[cbase + tid];\n";
        ss << "                SmTriSetup bt = sm_tris[_btid];\n";
        ss << "                bool bok = true;\n";
        ss << "                float tmn = clamp(min(bt.v0.z, min(bt.v1.z, bt.v2.z)), 0.0, 1.0);\n";
        ss << "                float tmx = clamp(max(bt.v0.z, max(bt.v1.z, bt.v2.z)), 0.0, 1.0);\n";
        ss << "                uint _dop0 = (sm_fs.qv_vcount >> 4u) & 7u;\n";
        ss << "                float _tz0 = sm_fb_tzmin, _tz1 = sm_fb_tzmax;\n";
        ss << "                if (m5_vis_mode && m5_tightened) {\n";
        ss << "                    if (fb_gw) { if (tmx < _tz0) bok = false; }\n";
        ss << "                    else       { if (tmn > _tz1) bok = false; }\n";
        ss << "                } else {\n";
        ss << "                    if (_dop0 == 1u)      { if (tmn >= _tz1) bok = false; }\n";
        ss << "                    else if (_dop0 == 3u) { if (tmn >  _tz1) bok = false; }\n";
        ss << "                    else if (_dop0 == 4u) { if (tmx <= _tz0) bok = false; }\n";
        ss << "                    else if (_dop0 == 6u) { if (tmx <  _tz0) bok = false; }\n";
        ss << "                }\n";
        ss << "                int fb_tile_x0 = int((sm_tile_id % sm_fs.tiles_x) * 16u);\n";
        ss << "                int fb_tile_y0 = int((sm_tile_id / sm_fs.tiles_x) * 16u);\n";
        ss << "                float b_x0 = bt.area.y, b_y0 = bt.area.z, b_x1 = bt.area.w + 1.0, b_y1 = float(bt.idx.w & 0xFFFFu) + 1.0;\n";
        ss << "                if (bok && !(b_x1 + 1.5 < float(fb_tile_x0) || b_x0 - 1.5 > float(fb_tile_x0 + 16) || b_y1 + 1.5 < float(fb_tile_y0) || b_y0 - 1.5 > float(fb_tile_y0 + 16))) {\n";
        ss << "                    sm_fb_chunk_tids[tid] = _btid;\n";
        ss << "                    sm_fb_idx[tid]  = bt.idx;\n";
        ss << "                    sm_fb_invw[tid] = vec4(bt.v0.w, bt.v1.w, bt.v2.w, 0.0);\n";
        ss << "                    vec2 bs0 = bt.v0.xy, bs1 = bt.v1.xy, bs2 = bt.v2.xy;\n";
        ss << "                    sm_fb_e0[tid]   = sm_make_edge(bs1, bs2);\n";
        ss << "                    sm_fb_e1[tid]   = sm_make_edge(bs2, bs0);\n";
        ss << "                    sm_fb_e2[tid]   = sm_make_edge(bs0, bs1);\n";
        ss << "                    sm_fb_zinv[tid] = vec4(bt.v0.z, bt.v1.z - bt.v0.z, bt.v2.z - bt.v0.z, bt.area.x);\n";
        ss << "                    sm_fb_bb[tid]   = vec4(b_x0, b_y0, b_x1, b_y1);\n";
        ss << "                    sm_fb_zmm[tid]  = vec2(tmn, tmx);\n";
        ss << "                    sm_fb_tl[tid]   = (sm_is_top_left(bs2 - bs1) ? 1u : 0u) | (sm_is_top_left(bs0 - bs2) ? 2u : 0u) | (sm_is_top_left(bs1 - bs0) ? 4u : 0u);\n";
        ss << "                    int rx0 = clamp(int(floor(b_x0 - 1.5)) - fb_tile_x0, 0, 15) >> 3;\n";
        ss << "                    int rx1 = clamp(int(ceil(b_x1 + 1.5)) - fb_tile_x0, 0, 15) >> 3;\n";
        ss << "                    int ry0 = clamp(int(floor(b_y0 - 1.5)) - fb_tile_y0, 0, 15) >> 2;\n";
        ss << "                    int ry1 = clamp(int(ceil(b_y1 + 1.5)) - fb_tile_y0, 0, 15) >> 2;\n";
        ss << "                    uint widx = tid >> 5u;\n";
        ss << "                    uint wbit = 1u << (tid & 31u);\n";
        ss << "                    for (int ry = ry0; ry <= ry1; ++ry)\n";
        ss << "                        for (int rx = rx0; rx <= rx1; ++rx)\n";
        ss << "                            atomicOr(sm_fb_sub[(ry << 1) | rx][widx], wbit);\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "            barrier();\n";
        ss << "            if ((sm_fb_sub[fb_sub][0] | sm_fb_sub[fb_sub][1]) != 0u) {\n";
        ss << "                uvec2 m5_hmask = uvec2(0u);\n";
        ss << "                {\n";
        ss << "                float qfx = float(p.x) + 0.5, qfy = float(p.y) + 0.5;\n";
        ss << "                uint _dop1 = (sm_fs.qv_vcount >> 4u) & 7u;\n";
        ss << "                vec2 fb_wmin = vec2(subgroupMin(qfx), subgroupMin(qfy));\n";
        ss << "                vec2 fb_wmax = vec2(subgroupMax(qfx), subgroupMax(qfy));\n";
        ss << "                for (uint fb_ph = 0u; fb_ph < 2u; ++fb_ph) {\n";
        ss << "                    uint fb_msk = sm_fb_sub[fb_sub][fb_ph];\n";
        ss << "                    uint fb_kb = fb_ph << 5u;\n";
        ss << "                    while (fb_msk != 0u) {\n";
        ss << "                        uint bk = fb_kb + uint(findLSB(fb_msk));\n";
        ss << "                        fb_msk &= (fb_msk - 1u);\n";
        ss << "                        vec2 zmm = sm_fb_zmm[bk];\n";
        ss << "                        if (m5_vis_mode && m5_tightened) {\n";
        ss << "                            if (fb_gw) { if (zmm.y < fb_w_zmin) continue; }\n";
        ss << "                            else       { if (zmm.x > fb_w_zmax) continue; }\n";
        ss << "                        } else {\n";
        ss << "                            if (_dop1 == 1u)      { if (zmm.x >= fb_w_zmax) continue; }\n";
        ss << "                            else if (_dop1 == 3u) { if (zmm.x >  fb_w_zmax) continue; }\n";
        ss << "                            else if (_dop1 == 4u) { if (zmm.y <= fb_w_zmin) continue; }\n";
        ss << "                            else if (_dop1 == 6u) { if (zmm.y <  fb_w_zmin) continue; }\n";
        ss << "                        }\n";
        ss << "                        vec4 bb = sm_fb_bb[bk];\n";
        ss << "                        if (fb_wmax.x < bb.x || fb_wmin.x > bb.z || fb_wmax.y < bb.y || fb_wmin.y > bb.w) continue;\n";
        ss << "                        if (fb_px_en && qfx >= bb.x && qfx <= bb.z && qfy >= bb.y && qfy <= bb.w) {\n";
        ss << "                            uint tlm = sm_fb_tl[bk];\n";
        ss << "                            precise float e0 = sm_kahan_edge(sm_fb_e0[bk], qfx, qfy);\n";
        ss << "                            if (((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) {\n";
        ss << "                                precise float e1 = sm_kahan_edge(sm_fb_e1[bk], qfx, qfy);\n";
        ss << "                                if (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) {\n";
        ss << "                                    precise float e2 = sm_kahan_edge(sm_fb_e2[bk], qfx, qfy);\n";
        ss << "                                    if (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)) {\n";
        ss << "                                        vec4 zi = sm_fb_zinv[bk];\n";
        ss << "                                        precise float _l0 = e0 * zi.w, _l1 = e1 * zi.w, _l2 = (1.0 - _l0) - _l1;\n";
        ss << "                                        float m5_fd = clamp(fma(_l2, zi.z, fma(_l1, zi.y, zi.x)), 0.0, 1.0);\n";
        ss << "                                        bool m5_ok = false;\n";
        ss << "                                        if (m5_vis_mode) {\n";
        ss << "                                            if (sm_depth_cmp(m5_fd, fb_ref_d, _dop1)) {\n";
        ss << "                                                uint m5_cur_tid = sm_fb_chunk_tids[bk];\n";
        ss << "                                                uint du = floatBitsToUint(m5_fd) & 0x7FFFFFFFu;\n";
        ss << "                                                uint d_u32 = fb_gw ? (0x3F800000u - du) : du;\n";
        ss << "                                                uint vis_lo = fb_tie_last ? (~m5_cur_tid) : m5_cur_tid;\n";
        ss << "                                                uint64_t m5_ckey = (uint64_t(d_u32) << 32) | uint64_t(vis_lo);\n";
        ss << "                                                m5_ok = (m5_ckey < fb_best_vis);\n";
        ss << "                                            }\n";
        ss << "                                        } else {\n";
        ss << "                                            m5_ok = fb_gw ? (m5_fd > fb_best_d) : (m5_fd < fb_best_d);\n";
        ss << "                                        }\n";
        ss << "                                        if (m5_ok) {\n";
        ss << "                                            if (bk < 32u) m5_hmask.x |= (1u << bk);\n";
        ss << "                                            else          m5_hmask.y |= (1u << (bk - 32u));\n";
        ss << "                                        }\n";
        ss << "                                    }\n";
        ss << "                                }\n";
        ss << "                            }\n";
        ss << "                        }\n";
        ss << "                    }\n";
        ss << "                }\n";
        ss << "                }\n";
            if (fs_needs_quad_helpers) {
                ss << "                bool m5_best_changed = false;\n";
                ss << "                uvec2 m5_qmask = m5_hmask;\n";
                ss << "                m5_qmask.x |= subgroupQuadSwapHorizontal(m5_qmask.x);\n";
                ss << "                m5_qmask.x |= subgroupQuadSwapVertical(m5_qmask.x);\n";
                ss << "                m5_qmask.y |= subgroupQuadSwapHorizontal(m5_qmask.y);\n";
                ss << "                m5_qmask.y |= subgroupQuadSwapVertical(m5_qmask.y);\n";
                ss << "                while (subgroupAny((m5_qmask.x | m5_qmask.y) != 0u)) {\n";
                ss << "                    bool quad_has = ((m5_qmask.x | m5_qmask.y) != 0u);\n";
                ss << "                    uint eff_tri = 0u;\n";
                ss << "                    bool lane_active = false;\n";
                ss << "                    if (quad_has) {\n";
                ss << "                        eff_tri = (m5_qmask.x != 0u) ? uint(findLSB(m5_qmask.x)) : (32u + uint(findLSB(m5_qmask.y)));\n";
                ss << "                        if (eff_tri < 32u) {\n";
                ss << "                            uint _mb = 1u << eff_tri;\n";
                ss << "                            m5_qmask.x &= ~_mb;\n";
                ss << "                            lane_active = ((m5_hmask.x & _mb) != 0u);\n";
                ss << "                        } else {\n";
                ss << "                            uint _mb = 1u << (eff_tri - 32u);\n";
                ss << "                            m5_qmask.y &= ~_mb;\n";
                ss << "                            lane_active = ((m5_hmask.y & _mb) != 0u);\n";
                ss << "                        }\n";
                ss << "                        if (lane_active && m5_best_changed) {\n";
                ss << "                            vec4 zi = sm_fb_zinv[eff_tri];\n";
                ss << "                            float _qfx = float(p.x) + 0.5, _qfy = float(p.y) + 0.5;\n";
                ss << "                            precise float e0 = sm_kahan_edge(sm_fb_e0[eff_tri], _qfx, _qfy);\n";
                ss << "                            precise float e1 = sm_kahan_edge(sm_fb_e1[eff_tri], _qfx, _qfy);\n";
                ss << "                            precise float _l0 = e0 * zi.w, _l1 = e1 * zi.w, _l2 = (1.0 - _l0) - _l1;\n";
                ss << "                            float m5_fd = clamp(fma(_l2, zi.z, fma(_l1, zi.y, zi.x)), 0.0, 1.0);\n";
                ss << "                            if (m5_vis_mode) {\n";
                ss << "                                uint ctid = sm_fb_chunk_tids[eff_tri];\n";
                ss << "                                uint du = floatBitsToUint(m5_fd) & 0x7FFFFFFFu;\n";
                ss << "                                uint d_u32 = fb_gw ? (0x3F800000u - du) : du;\n";
                ss << "                                uint64_t ckey = (uint64_t(d_u32) << 32) | uint64_t(fb_tie_last ? (~ctid) : ctid);\n";
                ss << "                                lane_active = (ckey < fb_best_vis);\n";
                ss << "                            } else {\n";
                ss << "                                lane_active = fb_gw ? (m5_fd > fb_best_d) : (m5_fd < fb_best_d);\n";
                ss << "                            }\n";
                ss << "                        }\n";
                ss << "                        uint _ql4 = lane_active ? 1u : 0u;\n";
                ss << "                        _ql4 |= subgroupQuadSwapHorizontal(_ql4);\n";
                ss << "                        _ql4 |= subgroupQuadSwapVertical(_ql4);\n";
                ss << "                        quad_has = (_ql4 != 0u);\n";
                ss << "                    }\n";
                ss << "                    if (quad_has) {\n";
                ss << "                        sm_gl_HelperInvocation = !lane_active;\n";
                ss << "                        sm_gl_SampleMask[0] = 1;\n";
                emit_shade_body("eff_tri", false, false, false, false, false, true);
                ss << "                        if (lane_active && !sm_discarded) {\n";
                ss << "                            if (m5_vis_mode) {\n";
                ss << "                                uint du = floatBitsToUint(pz) & 0x7FFFFFFFu;\n";
                ss << "                                uint d_u32 = fb_gw ? (0x3F800000u - du) : du;\n";
                ss << "                                uint ctid = sm_fb_chunk_tids[eff_tri];\n";
                ss << "                                uint64_t ckey = (uint64_t(d_u32) << 32) | uint64_t(fb_tie_last ? (~ctid) : ctid);\n";
                ss << "                                if (ckey < fb_best_vis) { fb_best_vis = ckey; fb_best_d = pz; m5_best_changed = true; }\n";
                ss << "                            } else if (fb_gw ? (pz > fb_best_d) : (pz < fb_best_d)) {\n";
                ss << "                                fb_best_d = pz; fb_d_hit = true; m5_best_changed = true;\n";
                ss << "                            }\n";
                ss << "                        }\n";
                ss << "                    }\n";
                ss << "                }\n";
            } else {
                ss << "                bool m5_best_changed = false;\n";
                ss << "                while (subgroupAny((m5_hmask.x | m5_hmask.y) != 0u)) {\n";
                ss << "                    uint my_bk = 0xFFFFFFFFu;\n";
                ss << "                    float _qfx = float(p.x) + 0.5, _qfy = float(p.y) + 0.5;\n";
                ss << "                    while ((m5_hmask.x | m5_hmask.y) != 0u) {\n";
                ss << "                        uint cand = (m5_hmask.x != 0u) ? uint(findLSB(m5_hmask.x)) : (32u + uint(findLSB(m5_hmask.y)));\n";
                ss << "                        if (cand < 32u) m5_hmask.x &= ~(1u << cand);\n";
                ss << "                        else            m5_hmask.y &= ~(1u << (cand - 32u));\n";
                ss << "                        if (!m5_best_changed) { my_bk = cand; break; }\n";
                ss << "                        vec4 zi = sm_fb_zinv[cand];\n";
                ss << "                        precise float e0 = sm_kahan_edge(sm_fb_e0[cand], _qfx, _qfy);\n";
                ss << "                        precise float e1 = sm_kahan_edge(sm_fb_e1[cand], _qfx, _qfy);\n";
                ss << "                        precise float _l0 = e0 * zi.w, _l1 = e1 * zi.w, _l2 = (1.0 - _l0) - _l1;\n";
                ss << "                        float m5_fd = clamp(fma(_l2, zi.z, fma(_l1, zi.y, zi.x)), 0.0, 1.0);\n";
                ss << "                        bool ok = false;\n";
                ss << "                        if (m5_vis_mode) {\n";
                ss << "                            uint ctid = sm_fb_chunk_tids[cand];\n";
                ss << "                            uint du = floatBitsToUint(m5_fd) & 0x7FFFFFFFu;\n";
                ss << "                            uint d_u32 = fb_gw ? (0x3F800000u - du) : du;\n";
                ss << "                            uint64_t ckey = (uint64_t(d_u32) << 32) | uint64_t(fb_tie_last ? (~ctid) : ctid);\n";
                ss << "                            ok = (ckey < fb_best_vis);\n";
                ss << "                        } else {\n";
                ss << "                            ok = fb_gw ? (m5_fd > fb_best_d) : (m5_fd < fb_best_d);\n";
                ss << "                        }\n";
                ss << "                        if (ok) { my_bk = cand; break; }\n";
                ss << "                    }\n";
                ss << "                    if (!subgroupAny(my_bk != 0xFFFFFFFFu)) break;\n";
                ss << "                    bool lane_active = (my_bk != 0xFFFFFFFFu);\n";
                ss << "                    if (lane_active) {\n";
                ss << "                        uint eff_tri = my_bk;\n";
                ss << "                        sm_gl_HelperInvocation = false;\n";
                ss << "                        sm_gl_SampleMask[0] = 1;\n";
                emit_shade_body("eff_tri", false, false, false, false, false, true);
                ss << "                        if (!sm_discarded) {\n";
                ss << "                            if (m5_vis_mode) {\n";
                ss << "                                uint du = floatBitsToUint(pz) & 0x7FFFFFFFu;\n";
                ss << "                                uint d_u32 = fb_gw ? (0x3F800000u - du) : du;\n";
                ss << "                                uint ctid = sm_fb_chunk_tids[eff_tri];\n";
                ss << "                                uint64_t ckey = (uint64_t(d_u32) << 32) | uint64_t(fb_tie_last ? (~ctid) : ctid);\n";
                ss << "                                if (ckey < fb_best_vis) { fb_best_vis = ckey; fb_best_d = pz; m5_best_changed = true; }\n";
                ss << "                            } else if (fb_gw ? (pz > fb_best_d) : (pz < fb_best_d)) {\n";
                ss << "                                fb_best_d = pz; fb_d_hit = true; m5_best_changed = true;\n";
                ss << "                            }\n";
                ss << "                        }\n";
                ss << "                    }\n";
                ss << "                }\n";
            }
            ss << "                if (fb_gw) fb_w_zmin = subgroupMin(fb_px_en ? fb_best_d : 1e30);\n";
            ss << "                else       fb_w_zmax = subgroupMax(fb_px_en ? fb_best_d : -1e30);\n";
            ss << "            }\n";
        ss << "        }\n";
        ss << "    }\n";
        ss << "    if (m5_vis_mode) {\n";
        ss << "        if (fb_best_vis != 0xFFFFFFFFFFFFFFFFul) {\n";
        ss << "            uint _opidx = p.y * sm_fs.width + p.x;\n";
        ss << "            if (m5_mat_filt || sm_m5_sl_cnt > 1u) atomicMin(sm_vis_px[_opidx], fb_best_vis);\n";
        ss << "            else                                  sm_vis_px[_opidx] = fb_best_vis;\n";
        ss << "        }\n";
        ss << "    } else {\n";
        ss << "        if (fb_d_hit) {\n";
        ss << "            uint _opidx = p.y * sm_fs.width + p.x;\n";
        ss << "            uint sm_zu = floatBitsToUint(fb_best_d) & 0x7FFFFFFFu;\n";
        ss << "            if (fb_gw) atomicMax(sm_depth_px[_opidx], sm_zu);\n";
        ss << "            else       atomicMin(sm_depth_px[_opidx], sm_zu);\n";
        ss << "        }\n";
        ss << "    }\n";
        ss << "}\n";
        return compile_glsl_to_spv(ss.str(), "fs_m5", out_comp_spv, err);
    }
    ss << "    uint quad_id = tid >> 2u;\n";
    ss << "    uint lx = ((quad_id & 7u) << 1u) | (sm_quad_lane & 1u);\n";
    ss << "    uint ly = ((quad_id >> 3u) << 1u) | ((sm_quad_lane >> 1u) & 1u);\n";

    // =========================================================================
    // SM_FS_MODE == 2u: Dedicated Ultra-Lean Fused-Quad FS (0 shared mem, 0 barriers,
    //                   0 VisBuf/WorkStealing/Peel/OccQuery/DepthWrite register bloat!)
    // =========================================================================
    if (!is_fused_vsfs && !is_mode4_only) {
    ss << "    if (SM_FS_MODE == 2u) {\n";
    ss << "        uvec2 p = gl_WorkGroupID.xy * 16u + uvec2(lx, ly);\n";
    ss << "        uvec2 qhdr = sm_tris[16u].idx.xy;\n";
    ss << "        uint ntri = qhdr.x;\n";
    ss << "        if (ntri == 0u) return;\n";
    ss << "        bool sm_m2_odd = ((sm_fs.extra_cfg & 0x05000000u) == 0x05000000u) && ((p.y & 1u) != 0u);\n";
    ss << "        if (qhdr.y == 1u) {\n";
    ss << "            bool lane_active = (p.x < sm_fs.width && p.y < sm_fs.height) && !sm_m2_odd;\n";
    ss << "            uint pidx = (p.x < sm_fs.width && p.y < sm_fs.height) ? (p.y * sm_fs.width + p.x) : 0u;\n";
    ss << "            bool sm_passed_occ = false;\n";
    ss << "            sm_gl_HelperInvocation = !lane_active;\n";
    ss << "            sm_gl_SampleMask[0] = 1;\n";
    emit_shade_body("0u", true, true, false, false, true);
    ss << "            if ((sm_fs.extra_cfg & 1024u) != 0u) {\n";
    ss << "                uint occ_c = subgroupBallotBitCount(subgroupBallot(sm_passed_occ));\n";
    ss << "                if (subgroupElect() && occ_c > 0u) atomicAdd(sm_occ_counts[sm_fs.occ_query_idx], occ_c);\n";
    ss << "            }\n";
    ss << "            return;\n";
    ss << "        }\n";
    ss << "        bool in_bounds = (p.x < sm_fs.width && p.y < sm_fs.height) && !sm_m2_odd;\n";
    ss << "        uint pidx = in_bounds ? (p.y * sm_fs.width + p.x) : 0u;\n";
    ss << "        uint my_tri = 0xFFFFFFFFu;\n";
    ss << "        if (in_bounds) {\n";
    ss << "            float qfx = float(p.x) + 0.5, qfy = float(p.y) + 0.5;\n";
    ss << "            if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
    ss << "                if ((sm_fs.extra_cfg & 0x04000000u) != 0u) {\n";
    ss << "                    qfx += ((p.x & 1u) == 0u) ? 1.0 : -1.0;\n";
    ss << "                    qfy += ((p.x & 1u) == 0u) ? (((p.y & 1u) == 0u) ? 1.0 : -1.0) : 0.0;\n";
    ss << "                } else {\n";
    ss << "                    qfx += ((p.y & 1u) == 0u) ? 0.25 : -0.25;\n";
    ss << "                    qfy += ((p.x & 1u) == 0u) ? -0.25 : 0.25;\n";
    ss << "                }\n";
    ss << "            }\n";
    ss << "            uint best_ord = 0u;\n";
    if (hints.depth_test_en && !uses_frag_depth) {
        ss << "            bool multi_dt = ((sm_fs.extra_cfg & 32u) != 0u) && (ntri > 1u);\n";
        ss << "            uint fq_dop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
        ss << "            float fq_rz = multi_dt ? uintBitsToFloat(sm_depth_px[pidx]) : 0.0;\n";
    }
    ss << "            for (uint k = 0u; k < ntri; ++k) {\n";
    ss << "                SmTriSetup pe = sm_tris[17u + k];\n";
    ss << "                if (qfx < pe.area.y || qfx > pe.area.w + 1.0 || qfy < pe.area.z || qfy > float(pe.idx.y) + 1.0) continue;\n";
    ss << "                uint tlm = pe.idx.x;\n";
    ss << "                precise float e0 = sm_kahan_edge(pe.v0, qfx, qfy);\n";
    ss << "                if (((tlm & 1u) != 0u) ? (e0 < 0.0) : (e0 <= 0.0)) continue;\n";
    ss << "                precise float e1 = sm_kahan_edge(pe.v1, qfx, qfy);\n";
    ss << "                if (((tlm & 2u) != 0u) ? (e1 < 0.0) : (e1 <= 0.0)) continue;\n";
    ss << "                precise float e2 = sm_kahan_edge(pe.v2, qfx, qfy);\n";
    ss << "                if (((tlm & 4u) != 0u) ? (e2 < 0.0) : (e2 <= 0.0)) continue;\n";
    if (hints.depth_test_en && !uses_frag_depth) {
        ss << "                if (multi_dt) {\n";
        ss << "                    SmTriSetup qt = sm_tris[k];\n";
        ss << "                    precise float ql0 = e0 * pe.area.x, ql1 = e1 * pe.area.x, ql2 = (1.0 - ql0) - ql1;\n";
        ss << "                    precise float qdz1 = qt.v1.z - qt.v0.z, qdz2 = qt.v2.z - qt.v0.z;\n";
        ss << "                    precise float qz = clamp(fma(ql2, qdz2, fma(ql1, qdz1, qt.v0.z)), 0.0, 1.0);\n";
        ss << "                    if (!sm_depth_cmp(qz, fq_rz, fq_dop)) continue;\n";
        ss << "                }\n";
    }
    ss << "                uint ord = ((pe.idx.z >> 24u) & 0x7Fu) + 1u;\n";
    ss << "                if (ord >= best_ord) { best_ord = ord; my_tri = k; }\n";
    ss << "            }\n";
    ss << "        }\n";
    ss << "        bool active_px = (my_tri != 0xFFFFFFFFu);\n";
    ss << "        uint t0 = subgroupQuadBroadcast(my_tri, 0u);\n";
    ss << "        uint t1 = subgroupQuadBroadcast(my_tri, 1u);\n";
    ss << "        uint t2 = subgroupQuadBroadcast(my_tri, 2u);\n";
    ss << "        uint t3 = subgroupQuadBroadcast(my_tri, 3u);\n";
    ss << "        uint sq0 = 0xFFFFFFFFu, sq1 = 0xFFFFFFFFu, sq2 = 0xFFFFFFFFu, sq3 = 0xFFFFFFFFu;\n";
    ss << "        uint sm_qn = 0u;\n";
    ss << "        if (t0 != 0xFFFFFFFFu) { sq0 = t0; sm_qn = 1u; }\n";
    ss << "        if (t1 != 0xFFFFFFFFu && t1 != t0) { if (sm_qn == 0u) sq0 = t1; else sq1 = t1; sm_qn++; }\n";
    ss << "        if (t2 != 0xFFFFFFFFu && t2 != t0 && t2 != t1) { if (sm_qn == 0u) sq0 = t2; else if (sm_qn == 1u) sq1 = t2; else sq2 = t2; sm_qn++; }\n";
    ss << "        if (t3 != 0xFFFFFFFFu && t3 != t0 && t3 != t1 && t3 != t2) { if (sm_qn == 0u) sq0 = t3; else if (sm_qn == 1u) sq1 = t3; else if (sm_qn == 2u) sq2 = t3; else sq3 = t3; sm_qn++; }\n";
        ss << "        bool sm_passed_occ = false;\n";
        ss << "        for (uint sm_qi = 0u; sm_qi < sm_qn; ++sm_qi) {\n";
        ss << "            uint eff_tri = (sm_qi == 0u) ? sq0 : ((sm_qi == 1u) ? sq1 : ((sm_qi == 2u) ? sq2 : sq3));\n";
        ss << "            bool lane_active = active_px && (my_tri == eff_tri);\n";
        ss << "            sm_gl_HelperInvocation = !lane_active;\n";
        ss << "            sm_gl_SampleMask[0] = 1;\n";
        emit_shade_body("eff_tri", true, false, false, false, true);
        ss << "        }\n";
        ss << "        if ((sm_fs.extra_cfg & 1024u) != 0u) {\n";
        ss << "            uint occ_c = subgroupBallotBitCount(subgroupBallot(sm_passed_occ));\n";
        ss << "            if (subgroupElect() && occ_c > 0u) atomicAdd(sm_occ_counts[sm_fs.occ_query_idx], occ_c);\n";
        ss << "        }\n";
        ss << "        return;\n";
    ss << "    }\n";
    } // !is_fused_vsfs

    // =========================================================================
    // SM_FS_MODE == 3u / v1.8 1-Dispatch Fused VS+FS Quad:
    //   Zero VS dispatch, Zero VS->FS barrier, Zero HBM3 sm_clip_verts/sm_tris traffic!
    //   When is_fused_vsfs: threads 0..qv_vcount-1 run VS into sm_qv_smem, barrier(),
    //   then thread 0 runs inline triangle setup + SAT full-cover skip + shading!
    // =========================================================================
    if (!is_mode4_only) {
    if (is_fused_vsfs) {
        ss << "    {\n";
        ss << "        uint q_vc = min(sm_fs.qv_vcount & 0xFFu, 6u);\n";
        ss << "        if (tid < q_vc) { sm_run_fused_quad_vert(tid); }\n";
        ss << "        if (gl_SubgroupSize >= 6u) { subgroupMemoryBarrierShared(); subgroupBarrier(); } else { barrier(); }\n";
    } else {
        ss << "    if (SM_FS_MODE == 3u) {\n";
    }
    ss << "        uint q_tx = gl_WorkGroupID.x + (sm_fs.peel_in_base & 0xFFFFu);\n";
    ss << "        uint q_ty = gl_WorkGroupID.y + (sm_fs.peel_in_base >> 16u);\n";
    ss << "        uvec2 p = uvec2(q_tx, q_ty) * 16u + uvec2(lx, ly);\n";
    ss << "        if (tid == 0u) {\n";
    ss << "            uint qm = sm_fs.quad_meta;\n";
    ss << "            uint ntri_in = min(qm & 15u, 2u);\n";
    ss << "            uint qtopo = (qm >> 4u) & 7u;\n";
    ss << "            bool q_cull_b = (qm & 256u) != 0u;\n";
    ss << "            bool q_cull_f = (qm & 512u) != 0u;\n";
    ss << "            bool q_fcw    = (qm & 1024u) != 0u;\n";
    ss << "            bool q_dclamp = (qm & 2048u) != 0u;\n";
    ss << "            bool q_lpv    = (qm & 4096u) != 0u;\n";
    ss << "            bool q_pre    = (qm & 8192u) != 0u;\n";
    const std::string q_vbuf = is_fused_vsfs ? "sm_qv_smem" : "sm_clip_verts";
    ss << "            uint st = " << (is_fused_vsfs ? (std::to_string(fused_stride) + "u") : "sm_fs.vert_stride_vec4") << ";\n";
    ss << "            uint tx0 = q_tx * 16u, ty0 = q_ty * 16u;\n";
    ss << "            uint tx1 = min(tx0 + 15u, max(sm_fs.width, 1u) - 1u);\n";
    ss << "            uint ty1 = min(ty0 + 15u, max(sm_fs.height, 1u) - 1u);\n";
    ss << "            int scx0 = max(sm_fs.quad_sc.x, 0), scy0 = max(sm_fs.quad_sc.y, 0);\n";
    ss << "            int scx1 = min(sm_fs.quad_sc.z, int(sm_fs.width)), scy1 = min(sm_fs.quad_sc.w, int(sm_fs.height));\n";
    ss << "            uint out_n = 0u;\n";
    ss << "            if (int(tx0) < scx1 && int(tx1) >= scx0 && int(ty0) < scy1 && int(ty1) >= scy0) {\n";
    ss << "                for (uint tk = 0u; tk < ntri_in; ++tk) {\n";
    ss << "                    uint i0, i1, i2;\n";
    ss << "                    if (qtopo == 0u) {\n";
    ss << "                        if (!q_lpv) { i0 = tk * 3u;      i1 = tk * 3u + 1u; i2 = tk * 3u + 2u; }\n";
    ss << "                        else        { i0 = tk * 3u + 2u; i1 = tk * 3u;      i2 = tk * 3u + 1u; }\n";
    ss << "                    } else if (qtopo == 1u) {\n";
    ss << "                        uint par = tk & 1u;\n";
    ss << "                        if (q_pre && tk == 1u && floatBitsToUint(" << q_vbuf << "[0u].w) == 0x7FC0DEADu) par = 0u;\n";
    ss << "                        if (par == 0u) {\n";
    ss << "                            if (!q_lpv) { i0 = tk;      i1 = tk + 1u; i2 = tk + 2u; }\n";
    ss << "                            else        { i0 = tk + 2u; i1 = tk;      i2 = tk + 1u; }\n";
    ss << "                        } else {\n";
    ss << "                            if (!q_lpv) { i0 = tk;      i1 = tk + 2u; i2 = tk + 1u; }\n";
    ss << "                            else        { i0 = tk + 2u; i1 = tk + 1u; i2 = tk;      }\n";
    ss << "                        }\n";
    ss << "                    } else {\n";
    ss << "                        if (!q_lpv) { i0 = tk + 1u; i1 = tk + 2u; i2 = 0u; }\n";
    ss << "                        else        { i0 = tk + 2u; i1 = 0u;      i2 = tk + 1u; }\n";
    ss << "                    }\n";
    ss << "                    vec4 c0 = " << q_vbuf << "[i0 * st];\n";
    ss << "                    vec4 c1 = " << q_vbuf << "[i1 * st];\n";
    ss << "                    vec4 c2 = " << q_vbuf << "[i2 * st];\n";
    ss << "                    if (q_pre && (floatBitsToUint(c0.w) == 0x7FC0DEADu || floatBitsToUint(c1.w) == 0x7FC0DEADu || floatBitsToUint(c2.w) == 0x7FC0DEADu)) continue;\n";
    ss << "                    if (any(isnan(c0)) || any(isnan(c1)) || any(isnan(c2)) || any(isinf(c0)) || any(isinf(c1)) || any(isinf(c2))) continue;\n";
    ss << "                    if (c0.w <= 1e-6 && c1.w <= 1e-6 && c2.w <= 1e-6) continue;\n";
    ss << "                    if (c0.w > 1e-6 && c1.w > 1e-6 && c2.w > 1e-6) {\n";
    ss << "                        if ((c0.x < -c0.w && c1.x < -c1.w && c2.x < -c2.w) || (c0.x > c0.w && c1.x > c1.w && c2.x > c2.w) ||\n";
    ss << "                            (c0.y < -c0.w && c1.y < -c1.w && c2.y < -c2.w) || (c0.y > c0.w && c1.y > c1.w && c2.y > c2.w) ||\n";
    ss << "                            (!q_dclamp && ((c0.z < 0.0 && c1.z < 0.0 && c2.z < 0.0) || (c0.z > c0.w && c1.z > c1.w && c2.z > c2.w)))) continue;\n";
    ss << "                        precise float iw0 = sm_rcp_rn(c0.w), iw1 = sm_rcp_rn(c1.w), iw2 = sm_rcp_rn(c2.w);\n";
    ss << "                        float q_snap = ((sm_fs.extra_cfg & 0x01000000u) != 0u) ? 128.0 : 256.0;\n";
    ss << "                        float q_isnap = ((sm_fs.extra_cfg & 0x01000000u) != 0u) ? 0.0078125 : 0.00390625;\n";
    ss << "                        precise vec2 s0 = roundEven(vec2(fma(fma(c0.x * iw0, 0.5, 0.5), sm_fs.quad_vp.z, sm_fs.quad_vp.x), fma(fma(c0.y * iw0, 0.5, 0.5), sm_fs.quad_vp.w, sm_fs.quad_vp.y)) * q_snap) * q_isnap;\n";
    ss << "                        precise vec2 s1 = roundEven(vec2(fma(fma(c1.x * iw1, 0.5, 0.5), sm_fs.quad_vp.z, sm_fs.quad_vp.x), fma(fma(c1.y * iw1, 0.5, 0.5), sm_fs.quad_vp.w, sm_fs.quad_vp.y)) * q_snap) * q_isnap;\n";
    ss << "                        precise vec2 s2 = roundEven(vec2(fma(fma(c2.x * iw2, 0.5, 0.5), sm_fs.quad_vp.z, sm_fs.quad_vp.x), fma(fma(c2.y * iw2, 0.5, 0.5), sm_fs.quad_vp.w, sm_fs.quad_vp.y)) * q_snap) * q_isnap;\n";
    ss << "                        precise float _adx1 = s1.x - s0.x, _ady2 = s2.y - s0.y, _ady1 = s1.y - s0.y, _adx2 = s2.x - s0.x;\n";
    ss << "                        precise float _acd = _ady1 * _adx2;\n";
    ss << "                        precise float area = fma(_adx1, _ady2, -_acd) + fma(-_ady1, _adx2, _acd);\n";
    ss << "                        if (!(abs(area) >= 1e-6)) continue;\n";
    ss << "                        bool is_f = q_fcw ? (area > 0.0) : (area < 0.0);\n";
    ss << "                        if ((q_cull_b && !is_f) || (q_cull_f && is_f)) continue;\n";
    ss << "                        precise float nz0 = c0.z * iw0, nz1 = c1.z * iw1, nz2 = c2.z * iw2;\n";
    ss << "                        if (area < 0.0) {\n";
    ss << "                            vec2 ts_p = s1; s1 = s2; s2 = ts_p;\n";
    ss << "                            float tnz = nz1; nz1 = nz2; nz2 = tnz;\n";
    ss << "                            float tiw = iw1; iw1 = iw2; iw2 = tiw;\n";
    ss << "                            uint tii = i1; i1 = i2; i2 = tii;\n";
    ss << "                            area = -area;\n";
    ss << "                        }\n";
    ss << "                        int mnx = max(scx0, int(floor(clamp(min(s0.x, min(s1.x, s2.x)), -1e6, 1e6))));\n";
    ss << "                        int mny = max(scy0, int(floor(clamp(min(s0.y, min(s1.y, s2.y)), -1e6, 1e6))));\n";
    ss << "                        int mxx = min(scx1 - 1, int(ceil(clamp(max(s0.x, max(s1.x, s2.x)), -1e6, 1e6))));\n";
    ss << "                        int mxy = min(scy1 - 1, int(ceil(clamp(max(s0.y, max(s1.y, s2.y)), -1e6, 1e6))));\n";
    ss << "                        if (mnx > mxx || mny > mxy || int(tx1) < mnx || int(tx0) > mxx || int(ty1) < mny || int(ty0) > mxy) continue;\n";
    ss << "                        precise float q_zs = sm_fs.quad_z.y - sm_fs.quad_z.x;\n";
    ss << "                        precise float z0 = fma(nz0, q_zs, sm_fs.quad_z.x);\n";
    ss << "                        precise float z1 = fma(nz1, q_zs, sm_fs.quad_z.x);\n";
    ss << "                        precise float z2 = fma(nz2, q_zs, sm_fs.quad_z.x);\n";
    ss << "                        precise float inv_a = sm_rcp_rn(area);\n";
    ss << "                        vec4 e0 = sm_make_edge(s1, s2), e1 = sm_make_edge(s2, s0), e2 = sm_make_edge(s0, s1);\n";
    ss << "                        uint tlm = (sm_is_top_left(s2 - s1) ? 1u : 0u) | (sm_is_top_left(s0 - s2) ? 2u : 0u) | (sm_is_top_left(s1 - s0) ? 4u : 0u);\n";
    ss << "                        bool need_zc = !q_dclamp && (min(nz0, min(nz1, nz2)) < 0.0 || max(nz0, max(nz1, nz2)) > 1.0);\n";
    ss << "                        sm_qt[out_n].v0 = vec4(s0, z0, iw0); sm_qt[out_n].v1 = vec4(s1, z1, iw1); sm_qt[out_n].v2 = vec4(s2, z2, iw2);\n";
    ss << "                        sm_qt[out_n].area = vec4(inv_a, float(mnx), float(mny), float(mxx));\n";
    ss << "                        sm_qt[out_n].idx = uvec4((i0 & 0x7FFFFFu) | ((tk & 0x1FFu) << 23u), i1 & 0x7FFFFFu, i2 & 0x7FFFFFu, (uint(mxy) & 0xFFFFu) | ((tk & 0x7Fu) << 24u) | (is_f ? 0x80000000u : 0u));\n";
    ss << "                        sm_qe[out_n].v0 = e0; sm_qe[out_n].v1 = e1; sm_qe[out_n].v2 = e2;\n";
    ss << "                        sm_qe[out_n].area = vec4(inv_a, float(mnx), float(mny), float(mxx));\n";
    ss << "                        sm_qe[out_n].idx = uvec4(tlm, uint(mxy), tk + 1u, need_zc ? 2u : 0u);\n";
    ss << "                        if (need_zc) sm_qhom_c0[out_n] = vec4(nz0, nz1, nz2, 0.0);\n";
    ss << "                        out_n++;\n";
    ss << "                    } else {\n";
    ss << "                        // Exact Olano-Greer homogeneous 3x3 adjoint rasterization when any vertex has w <= 1e-6!\n";
    ss << "                        float hcx = sm_fs.quad_vp.x + 0.5 * sm_fs.quad_vp.z, hrx = 0.5 * sm_fs.quad_vp.z;\n";
    ss << "                        float hcy = sm_fs.quad_vp.y + 0.5 * sm_fs.quad_vp.w, hry = 0.5 * sm_fs.quad_vp.w;\n";
    ss << "                        vec3 col0 = vec3(hcx * c0.w + hrx * c0.x, hcy * c0.w + hry * c0.y, c0.w);\n";
    ss << "                        vec3 col1 = vec3(hcx * c1.w + hrx * c1.x, hcy * c1.w + hry * c1.y, c1.w);\n";
    ss << "                        vec3 col2 = vec3(hcx * c2.w + hrx * c2.x, hcy * c2.w + hry * c2.y, c2.w);\n";
    ss << "                        float det = dot(cross(col1, col2), col0);\n";
    ss << "                        if (!(abs(det) >= 1e-9)) continue;\n";
    ss << "                        bool is_f = q_fcw ? (det > 0.0) : (det < 0.0);\n";
    ss << "                        if ((q_cull_b && !is_f) || (q_cull_f && is_f)) continue;\n";
    ss << "                        if (det < 0.0) {\n";
    ss << "                            vec3 tc = col1; col1 = col2; col2 = tc;\n";
    ss << "                            vec4 tv = c1; c1 = c2; c2 = tv;\n";
    ss << "                            uint tii = i1; i1 = i2; i2 = tii;\n";
    ss << "                        }\n";
    ss << "                        vec3 r0 = cross(col1, col2), r1 = cross(col2, col0), r2 = cross(col0, col1);\n";
    ss << "                        uint tlm = ((r0.x > 0.0 || (r0.x == 0.0 && r0.y > 0.0)) ? 1u : 0u) |\n";
    ss << "                                   ((r1.x > 0.0 || (r1.x == 0.0 && r1.y > 0.0)) ? 2u : 0u) |\n";
    ss << "                                   ((r2.x > 0.0 || (r2.x == 0.0 && r2.y > 0.0)) ? 4u : 0u);\n";
    ss << "                        sm_qt[out_n].v0 = vec4(0.0); sm_qt[out_n].v1 = vec4(0.0); sm_qt[out_n].v2 = vec4(0.0); sm_qt[out_n].area = vec4(0.0);\n";
    ss << "                        sm_qt[out_n].idx = uvec4((i0 & 0x7FFFFFu) | ((tk & 0x1FFu) << 23u), i1 & 0x7FFFFFu, i2 & 0x7FFFFFu, ((tk & 0x7Fu) << 24u) | (is_f ? 0x80000000u : 0u));\n";
    ss << "                        sm_qe[out_n].v0 = vec4(r0, 0.0); sm_qe[out_n].v1 = vec4(r1, 0.0); sm_qe[out_n].v2 = vec4(r2, 0.0);\n";
    ss << "                        sm_qe[out_n].area = vec4(0.0, float(scx0), float(scy0), float(scx1 - 1));\n";
    ss << "                        sm_qe[out_n].idx = uvec4(tlm, uint(scy1 - 1), tk + 1u, 1u | (q_dclamp ? 0u : 2u));\n";
    ss << "                        sm_qhom_c0[out_n] = c0; sm_qhom_c1[out_n] = c1; sm_qhom_c2[out_n] = c2;\n";
    ss << "                        out_n++;\n";
    ss << "                    }\n";
    ss << "                }\n";
    ss << "            }\n";
    ss << "            sm_q_ntri = out_n;\n";
    ss << "            uint qfull = 0u, qftri = 0u;\n";
    ss << "            bool tile_in_sc = (int(tx0) >= scx0 && int(ty0) >= scy0 && int(tx1) < scx1 && int(ty1) < scy1);\n";
    ss << "            if (out_n > 0u && tile_in_sc) {\n";
    ss << "                float fx0 = float(tx0) + 0.5, fx1 = float(tx1) + 0.5, fy0 = float(ty0) + 0.5, fy1 = float(ty1) + 0.5;\n";
    ss << "                bool cov[2] = bool[2](false, false);\n";
    ss << "                bool disj[2] = bool[2](false, false);\n";
    ss << "                for (uint k = 0u; k < out_n; ++k) {\n";
    ss << "                    if ((sm_qe[k].idx.w & 3u) != 0u) continue;\n";
    ss << "                    vec4 e0 = sm_qe[k].v0, e1 = sm_qe[k].v1, e2 = sm_qe[k].v2;\n";
    ss << "                    float mn0 = e0.z*((e0.z>0.0?fy0:fy1)-e0.y) - e0.w*((e0.w>0.0?fx1:fx0)-e0.x);\n";
    ss << "                    float mn1 = e1.z*((e1.z>0.0?fy0:fy1)-e1.y) - e1.w*((e1.w>0.0?fx1:fx0)-e1.x);\n";
    ss << "                    float mn2 = e2.z*((e2.z>0.0?fy0:fy1)-e2.y) - e2.w*((e2.w>0.0?fx1:fx0)-e2.x);\n";
    ss << "                    if (mn0 > 0.0 && mn1 > 0.0 && mn2 > 0.0) cov[k] = true;\n";
    ss << "                    float mx0 = e0.z*((e0.z>0.0?fy1:fy0)-e0.y) - e0.w*((e0.w<0.0?fx1:fx0)-e0.x);\n";
    ss << "                    float mx1 = e1.z*((e1.z>0.0?fy1:fy0)-e1.y) - e1.w*((e1.w<0.0?fx1:fx0)-e1.x);\n";
    ss << "                    float mx2 = e2.z*((e2.z>0.0?fy1:fy0)-e2.y) - e2.w*((e2.w<0.0?fx1:fx0)-e2.x);\n";
    ss << "                    if (mx0 < 0.0 || mx1 < 0.0 || mx2 < 0.0) disj[k] = true;\n";
    ss << "                }\n";
    ss << "                if (out_n == 1u) {\n";
    ss << "                    if (disj[0]) sm_q_ntri = 0u;\n";
    ss << "                    else if (cov[0]) { qfull = 1u; qftri = 0u; }\n";
    ss << "                } else {\n";
    ss << "                    bool mdt = ((sm_fs.extra_cfg & 32u) != 0u);\n";
    ss << "                    if (disj[0] && disj[1]) sm_q_ntri = 0u;\n";
    ss << "                    else if (cov[1] && (!mdt || disj[0])) { qfull = 1u; qftri = 1u; }\n";
    ss << "                    else if (cov[0] && disj[1]) { qfull = 1u; qftri = 0u; }\n";
    ss << "                }\n";
    ss << "            }\n";
    ss << "            sm_q_full = qfull; sm_q_ftri = qftri;\n";
    ss << "        }\n";
    ss << "        barrier();\n";
    ss << "        uint ntri = sm_q_ntri;\n";
    ss << "        if (ntri == 0u) return;\n";
    ss << "        bool sm_m2_odd = ((sm_fs.extra_cfg & 0x05000000u) == 0x05000000u) && ((p.y & 1u) != 0u);\n";
    ss << "        uint pidx = 0u;\n";
    ss << "        uint my_tri = 0xFFFFFFFFu;\n";
    ss << "        bool active_px = false;\n";
    ss << "        uint sq0 = 0xFFFFFFFFu, sq1 = 0xFFFFFFFFu, sq2 = 0xFFFFFFFFu, sq3 = 0xFFFFFFFFu;\n";
    ss << "        uint sm_qn = 0u;\n";
    ss << "        if (sm_q_full == 1u) {\n";
    ss << "            bool in_b = (p.x < sm_fs.width && p.y < sm_fs.height);\n";
    ss << "            pidx = in_b ? (p.y * sm_fs.width + p.x) : 0u;\n";
    ss << "            active_px = in_b && !sm_m2_odd;\n";
    ss << "            sq0 = sm_q_ftri;\n";
    ss << "            my_tri = sq0;\n";
    ss << "            sm_qn = 1u;\n";
    ss << "        } else {\n";
    ss << "        bool in_bounds = (p.x < sm_fs.width && p.y < sm_fs.height && !sm_m2_odd &&\n";
    ss << "                          int(p.x) >= sm_fs.quad_sc.x && int(p.x) < sm_fs.quad_sc.z &&\n";
    ss << "                          int(p.y) >= sm_fs.quad_sc.y && int(p.y) < sm_fs.quad_sc.w);\n";
    ss << "        pidx = in_bounds ? (p.y * sm_fs.width + p.x) : 0u;\n";
    ss << "        if (in_bounds) {\n";
    ss << "            float qfx = float(p.x) + 0.5, qfy = float(p.y) + 0.5;\n";
    ss << "            if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
    ss << "                if ((sm_fs.extra_cfg & 0x04000000u) != 0u) {\n";
    ss << "                    qfx += ((p.x & 1u) == 0u) ? 1.0 : -1.0;\n";
    ss << "                    qfy += ((p.x & 1u) == 0u) ? (((p.y & 1u) == 0u) ? 1.0 : -1.0) : 0.0;\n";
    ss << "                } else {\n";
    ss << "                    qfx += ((p.y & 1u) == 0u) ? 0.25 : -0.25;\n";
    ss << "                    qfy += ((p.x & 1u) == 0u) ? -0.25 : 0.25;\n";
    ss << "                }\n";
    ss << "            }\n";
    ss << "            uint best_ord = 0u;\n";
    if (hints.depth_test_en && !uses_frag_depth) {
        ss << "            bool multi_dt = ((sm_fs.extra_cfg & 32u) != 0u) && (ntri > 1u);\n";
        ss << "            uint fq_dop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
        ss << "            float fq_rz = multi_dt ? uintBitsToFloat(sm_depth_px[pidx]) : 0.0;\n";
    }
    ss << "            for (uint k = 0u; k < ntri; ++k) {\n";
    ss << "                SmTriSetup pe = sm_qe[k];\n";
    ss << "                uint tlm = pe.idx.x;\n";
    ss << "                if ((pe.idx.w & 1u) != 0u) {\n";
    ss << "                    vec3 qpt = vec3(qfx, qfy, 1.0);\n";
    ss << "                    float e0 = dot(pe.v0.xyz, qpt), e1 = dot(pe.v1.xyz, qpt), e2 = dot(pe.v2.xyz, qpt);\n";
    ss << "                    if (((tlm & 1u) != 0u) ? (e0 < 0.0) : (e0 <= 0.0)) continue;\n";
    ss << "                    if (((tlm & 2u) != 0u) ? (e1 < 0.0) : (e1 <= 0.0)) continue;\n";
    ss << "                    if (((tlm & 4u) != 0u) ? (e2 < 0.0) : (e2 <= 0.0)) continue;\n";
    ss << "                    float hs = e0 + e1 + e2;\n";
    ss << "                    if (!(hs > 1e-12)) continue;\n";
    ss << "                    float ihs = 1.0 / hs, hb0 = e0 * ihs, hb1 = e1 * ihs, hb2 = 1.0 - hb0 - hb1;\n";
    ss << "                    float hw = hb0 * sm_qhom_c0[k].w + hb1 * sm_qhom_c1[k].w + hb2 * sm_qhom_c2[k].w;\n";
    ss << "                    if (!(hw > 1e-7)) continue;\n";
    ss << "                    float hnz = (hb0 * sm_qhom_c0[k].z + hb1 * sm_qhom_c1[k].z + hb2 * sm_qhom_c2[k].z) / hw;\n";
    ss << "                    if ((pe.idx.w & 2u) != 0u && (hnz < 0.0 || hnz > 1.0)) continue;\n";
    if (hints.depth_test_en && !uses_frag_depth) {
        ss << "                    if (multi_dt) {\n";
        ss << "                        float qz = clamp(sm_fs.quad_z.x + hnz * (sm_fs.quad_z.y - sm_fs.quad_z.x), 0.0, 1.0);\n";
        ss << "                        if (!sm_depth_cmp(qz, fq_rz, fq_dop)) continue;\n";
        ss << "                    }\n";
    }
    ss << "                } else {\n";
    ss << "                    if (qfx < pe.area.y || qfx > pe.area.w + 1.0 || qfy < pe.area.z || qfy > float(pe.idx.y) + 1.0) continue;\n";
    ss << "                    precise float e0 = sm_kahan_edge(pe.v0, qfx, qfy);\n";
    ss << "                    if (((tlm & 1u) != 0u) ? (e0 < 0.0) : (e0 <= 0.0)) continue;\n";
    ss << "                    precise float e1 = sm_kahan_edge(pe.v1, qfx, qfy);\n";
    ss << "                    if (((tlm & 2u) != 0u) ? (e1 < 0.0) : (e1 <= 0.0)) continue;\n";
    ss << "                    precise float e2 = sm_kahan_edge(pe.v2, qfx, qfy);\n";
    ss << "                    if (((tlm & 4u) != 0u) ? (e2 < 0.0) : (e2 <= 0.0)) continue;\n";
    ss << "                    if ((pe.idx.w & 2u) != 0u) {\n";
    ss << "                        precise float ql0 = e0 * pe.area.x, ql1 = e1 * pe.area.x, ql2 = (1.0 - ql0) - ql1;\n";
    ss << "                        float qnz = sm_qhom_c0[k].x * ql0 + sm_qhom_c0[k].y * ql1 + sm_qhom_c0[k].z * ql2;\n";
    ss << "                        if (qnz < 0.0 || qnz > 1.0) continue;\n";
    ss << "                    }\n";
    if (hints.depth_test_en && !uses_frag_depth) {
        ss << "                    if (multi_dt) {\n";
        ss << "                        SmTriSetup qt = sm_qt[k];\n";
        ss << "                        precise float ql0 = e0 * pe.area.x, ql1 = e1 * pe.area.x, ql2 = (1.0 - ql0) - ql1;\n";
        ss << "                        precise float qdz1 = qt.v1.z - qt.v0.z, qdz2 = qt.v2.z - qt.v0.z;\n";
        ss << "                        precise float qz = clamp(fma(ql2, qdz2, fma(ql1, qdz1, qt.v0.z)), 0.0, 1.0);\n";
        ss << "                        if (!sm_depth_cmp(qz, fq_rz, fq_dop)) continue;\n";
        ss << "                    }\n";
    }
    ss << "                }\n";
    ss << "                uint ord = pe.idx.z;\n";
    ss << "                if (ord >= best_ord) { best_ord = ord; my_tri = k; }\n";
    ss << "            }\n";
    ss << "        }\n";
    ss << "        active_px = (my_tri != 0xFFFFFFFFu);\n";
    ss << "        uint t0 = subgroupQuadBroadcast(my_tri, 0u);\n";
    ss << "        uint t1 = subgroupQuadBroadcast(my_tri, 1u);\n";
    ss << "        uint t2 = subgroupQuadBroadcast(my_tri, 2u);\n";
    ss << "        uint t3 = subgroupQuadBroadcast(my_tri, 3u);\n";
    ss << "        if (t0 != 0xFFFFFFFFu) { sq0 = t0; sm_qn = 1u; }\n";
    ss << "        if (t1 != 0xFFFFFFFFu && t1 != t0) { if (sm_qn == 0u) sq0 = t1; else sq1 = t1; sm_qn++; }\n";
    ss << "        if (t2 != 0xFFFFFFFFu && t2 != t0 && t2 != t1) { if (sm_qn == 0u) sq0 = t2; else if (sm_qn == 1u) sq1 = t2; else sq2 = t2; sm_qn++; }\n";
    ss << "        if (t3 != 0xFFFFFFFFu && t3 != t0 && t3 != t1 && t3 != t2) { if (sm_qn == 0u) sq0 = t3; else if (sm_qn == 1u) sq1 = t3; else if (sm_qn == 2u) sq2 = t3; else sq3 = t3; sm_qn++; }\n";
    ss << "        }\n";
    ss << "        for (uint sm_qi = 0u; sm_qi < sm_qn; ++sm_qi) {\n";
    ss << "            uint eff_tri = (sm_qi == 0u) ? sq0 : ((sm_qi == 1u) ? sq1 : ((sm_qi == 2u) ? sq2 : sq3));\n";
    ss << "            bool lane_active = active_px && (my_tri == eff_tri);\n";
    ss << "            sm_gl_HelperInvocation = !lane_active;\n";
    ss << "            sm_gl_SampleMask[0] = 1;\n";
    emit_shade_body("eff_tri", true, false, true);
    ss << "        }\n";
    ss << "        return;\n";
    ss << "    }\n";
    } // !is_mode4_only

    // =========================================================================
    // SM_FS_MODE == 0u (Non-Persistent Tile/VisBuf, 0 barrier/loop/smem)
    // SM_FS_MODE == 1u (Persistent Work-Stealing Tile/VisBuf)
    // =========================================================================
    if (is_fused_vsfs) {
        ss << "}\n";
        return compile_glsl_to_spv(ss.str(), "vsfs_q", out_comp_spv, err, !g_sm_diag_en);
    }

    // =========================================================================
    // Wave 3A Dedicated Mini Mode-4 Module (`is_mode4_only == true`):
    //   Tile-SRAM Fused Raster + Inline FS for Alpha-Blend & Depth-Replacing (gl_FragDepth)!
    //   Zero Mode 0/1/2/3 dead code/SMEM -> slashes VGPR/Spill pressure on both Mode 4 AND Mode 0/1!
    // =========================================================================
    if (enable_m4 && !is_mode4_only) {
        ss << "    if (SM_FS_MODE == 4u) {\n";
        ss << "        bool fb_yslice = (gl_NumWorkGroups.y > 1u);\n";
        ss << "        uint sm_tile_id = fb_yslice ? gl_WorkGroupID.x : sm_active_tiles[sm_fs.peel_in_base + gl_WorkGroupID.x];\n";
        ss << "        uvec2 p = uvec2((sm_tile_id % sm_fs.tiles_x) * 16u + lx, (sm_tile_id / sm_fs.tiles_x) * 16u + ly);\n";
        ss << "        bool in_bounds = (p.x < sm_fs.width && p.y < sm_fs.height);\n";
        ss << "        uint pidx = in_bounds ? (p.y * sm_fs.width + p.x) : 0u;\n";
        ss << "        float qfx = float(p.x) + 0.5, qfy = float(p.y) + 0.5;\n";
        ss << "        if ((sm_fs.extra_cfg2 & 2048u) != 0u) {\n";
        ss << "            if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
        ss << "                uint _sl_id = ((p.y & 1u) << 1u) | (p.x & 1u);\n";
        ss << "                vec2 _sl = sm_fs.sample_locs[_sl_id];\n";
        ss << "                qfx = float(p.x & ~1u) + _sl.x * 2.0;\n";
        ss << "                qfy = float(p.y & ~1u) + _sl.y * 2.0;\n";
        ss << "            } else {\n";
        ss << "                qfx = float(p.x) + sm_fs.sample_locs[0].x;\n";
        ss << "                qfy = float(p.y) + sm_fs.sample_locs[0].y;\n";
        ss << "            }\n";
        ss << "        } else if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
        ss << "            if ((sm_fs.extra_cfg & 0x04000000u) != 0u) {\n";
        ss << "                qfx += ((p.x & 1u) == 0u) ? 1.0 : -1.0;\n";
        ss << "                qfy += ((p.x & 1u) == 0u) ? (((p.y & 1u) == 0u) ? 1.0 : -1.0) : 0.0;\n";
        ss << "            } else {\n";
        ss << "                qfx += ((p.y & 1u) == 0u) ? 0.25 : -0.25;\n";
        ss << "                qfy += ((p.x & 1u) == 0u) ? -0.25 : 0.25;\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        SmFbU32RW _fb_tc = SmFbU32RW(packUint2x32(uvec2(sm_fs.qv_vb0_lo, sm_fs.qv_vb0_hi)));\n";
        ss << "        SmFbU32RO _fb_tb = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "        uint fb_max_tpt = sm_fs.qv_vb0_stride;\n";
        ss << "        if (tid == 0u) {\n";
        ss << "            sm_q_ntri = min(_fb_tc.w[sm_tile_id], fb_max_tpt);\n";
        ss << "            if (!fb_yslice) {\n";
        ss << "                _fb_tc.w[sm_tile_id] = 0u;\n";
        ss << "                _fb_tc.w[sm_fs.qv_vb1_stride + 8u + sm_tile_id] = 0u;\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        barrier();\n";
        ss << "        uint sm_fb_total = sm_q_ntri;\n";
        ss << "        if (sm_fb_total == 0u) return;\n";
        ss << "        uint bin_base = sm_tile_id * fb_max_tpt;\n";
        ss << "        bool fb_depth_only_comm = " << ((uses_frag_depth && !early_any_blend && !fs_has_side_effects) ? "((sm_fs.rt_active_mask == 0u) && ((sm_fs.stencil_enable & 3u) != 3u))" : "false") << ";\n";
        ss << "        bool fb_use_sort = !fb_depth_only_comm && !fb_yslice && (sm_fb_total <= 2048u);\n";
        ss << "        if (fb_use_sort) {\n";
        ss << "            uint n_pow2 = 1u;\n";
        ss << "            while (n_pow2 < sm_fb_total) n_pow2 <<= 1u;\n";
        ss << "            for (uint idx = tid; idx < n_pow2; idx += 256u) {\n";
        ss << "                sm_fb_tids[idx] = (idx < sm_fb_total) ? _fb_tb.w[bin_base + idx] : 0xFFFFFFFFu;\n";
        ss << "            }\n";
        ss << "            barrier();\n";
        ss << "            if (sm_fb_total > 1u) {\n";
        ss << "                uint half_n = n_pow2 >> 1u;\n";
        ss << "                for (uint sk = 2u; sk <= n_pow2; sk <<= 1u) {\n";
        ss << "                    for (uint sj = sk >> 1u; sj > 0u; sj >>= 1u) {\n";
        ss << "                        for (uint sp = tid; sp < half_n; sp += 256u) {\n";
        ss << "                            uint lo = sp & (sj - 1u);\n";
        ss << "                            uint si = ((sp - lo) << 1u) | lo;\n";
        ss << "                            uint sx = si | sj;\n";
        ss << "                            uint va = sm_fb_tids[si];\n";
        ss << "                            uint vb = sm_fb_tids[sx];\n";
        ss << "                            bool asc = ((si & sk) == 0u);\n";
        ss << "                            if (asc ? (va > vb) : (va < vb)) { sm_fb_tids[si] = vb; sm_fb_tids[sx] = va; }\n";
        ss << "                        }\n";
        ss << "                        barrier();\n";
        ss << "                    }\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        uint fb_flags = sm_fs.qv_vcount;\n";
        ss << "        bool fb_dtest = " << (uses_frag_depth ? "false" : "((fb_flags & 8u) != 0u)") << ";\n";
        ss << "        uint fb_dop   = (fb_flags >> 4u) & 7u;\n";
        ss << "        bool fb_db_en = (fb_flags & 262144u) != 0u;\n";
        ss << "        bool sm_m2_odd = ((sm_fs.extra_cfg & 0x05000000u) == 0x05000000u) && ((p.y & 1u) != 0u);\n";
        ss << "        bool fb_need_ref_d = fb_dtest || fb_db_en || ((sm_fs.extra_cfg & 32u) != 0u);\n";
        ss << "        float fb_ref_d = (in_bounds && fb_need_ref_d) ? uintBitsToFloat(sm_depth_px[pidx]) : 1.0;\n";
        ss << "        bool fb_px_en = in_bounds && !sm_m2_odd && ((!fb_db_en) || (fb_ref_d >= sm_fs.depth_bounds.x && fb_ref_d <= sm_fs.depth_bounds.y));\n";
        ss << "        bool sm_sp_blend = " << (early_any_blend ? "true" : "false") << ";\n";
        ss << "        bool sm_nanite_blay = false;\n";
        ss << "        uint sm_occ_cnt = 0u;\n";
        ss << "        bool sm_px_kept = false;\n";
        ss << "        bool fb_depth_dirty = false;\n";
        ss << "        uint64_t orig_vis = 0xFFFFFFFFFFFFFFFFul;\n";
        for (int rti : bacc_rts) {
            ss << "        vec4 sm_bacc_" << rti << " = vec4(0.0);\n";
            ss << "        bool sm_bacc_v_" << rti << " = false;\n";
        }
        ss << "        vec2 fb_wmin = vec2(subgroupMin(qfx), subgroupMin(qfy));\n";
        ss << "        vec2 fb_wmax = vec2(subgroupMax(qfx), subgroupMax(qfy));\n";
        ss << "        uint fb_base_start = fb_yslice ? (gl_WorkGroupID.y * 64u) : 0u;\n";
        ss << "        uint fb_base_step  = fb_yslice ? (gl_NumWorkGroups.y * 64u) : 64u;\n";
        ss << "        for (uint fb_base = fb_base_start; fb_base < sm_fb_total; fb_base += fb_base_step) {\n";
        ss << "            uint fb_cnt = min(64u, sm_fb_total - fb_base);\n";
        ss << "            if (tid < fb_cnt) {\n";
        ss << "                uint _btid = fb_use_sort ? sm_fb_tids[fb_base + tid] : _fb_tb.w[bin_base + fb_base + tid];\n";
        ss << "                sm_fb_chunk_tids[tid] = _btid;\n";
        ss << "                SmTriSetup bt = sm_tris[_btid];\n";
        ss << "                vec2 bs0 = bt.v0.xy, bs1 = bt.v1.xy, bs2 = bt.v2.xy;\n";
        ss << "                sm_fb_e0[tid]   = sm_make_edge(bs1, bs2);\n";
        ss << "                sm_fb_e1[tid]   = sm_make_edge(bs2, bs0);\n";
        ss << "                sm_fb_e2[tid]   = sm_make_edge(bs0, bs1);\n";
        ss << "                sm_fb_zinv[tid] = vec4(bt.v0.z, bt.v1.z - bt.v0.z, bt.v2.z - bt.v0.z, bt.area.x);\n";
        ss << "                sm_fb_bb[tid]   = vec4(bt.area.y, bt.area.z, bt.area.w + 1.0, float(bt.idx.w & 0xFFFFu) + 1.0);\n";
        ss << "                sm_fb_tl[tid]   = (sm_is_top_left(bs2 - bs1) ? 1u : 0u) | (sm_is_top_left(bs0 - bs2) ? 2u : 0u) | (sm_is_top_left(bs1 - bs0) ? 4u : 0u);\n";
        ss << "            }\n";
        ss << "            barrier();\n";
        ss << "            for (uint bk = 0u; bk < fb_cnt; ++bk) {\n";
        ss << "                vec4 bb = sm_fb_bb[bk];\n";
        if (!hints.has_vrs) {
            ss << "                if (fb_wmax.x < bb.x || fb_wmin.x > bb.z || fb_wmax.y < bb.y || fb_wmin.y > bb.w) continue;\n";
        }
        ss << "                bool cov_ok = false;\n";
        ss << "                bool lane_active = false;\n";
        ss << "                sm_gl_FullyCoveredEXT = false;\n";
        ss << "                uint fb_cons = (sm_fs.extra_cfg2 >> 12u) & 3u;\n";
        ss << "                if (fb_px_en) {\n";
        ss << "                    if (qfx >= bb.x && qfx <= bb.z && qfy >= bb.y && qfy <= bb.w) {\n";
        ss << "                        uint tlm = sm_fb_tl[bk];\n";
        ss << "                        vec4 se0 = sm_fb_e0[bk], se1 = sm_fb_e1[bk], se2 = sm_fb_e2[bk];\n";
        ss << "                        precise float e0 = sm_kahan_edge(se0, qfx, qfy);\n";
        ss << "                        precise float e1 = sm_kahan_edge(se1, qfx, qfy);\n";
        ss << "                        precise float e2 = sm_kahan_edge(se2, qfx, qfy);\n";
        ss << "                        if (fb_cons == 0u) {\n";
        ss << "                            cov_ok = ((((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) &&\n";
        ss << "                                      (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) &&\n";
        ss << "                                      (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)));\n";
        ss << "                        } else {\n";
        ss << "                            bool _cms = (sm_fs.extra_cfg & 0x01000000u) != 0u;\n";
        ss << "                            float _pcx = _cms ? (float(p.x & ~1u) + 1.0) : (float(p.x) + 0.5);\n";
        ss << "                            float _pcy = _cms ? (float(p.y & ~1u) + 1.0) : (float(p.y) + 0.5);\n";
        ss << "                            float _ph  = _cms ? 1.0 : 0.5;\n";
        ss << "                            precise float ce0 = sm_kahan_edge(se0, _pcx, _pcy);\n";
        ss << "                            precise float ce1 = sm_kahan_edge(se1, _pcx, _pcy);\n";
        ss << "                            precise float ce2 = sm_kahan_edge(se2, _pcx, _pcy);\n";
        ss << "                            float m0 = abs(se0.z) + abs(se0.w), m1 = abs(se1.z) + abs(se1.w), m2 = abs(se2.z) + abs(se2.w);\n";
        ss << "                            bool _fc = (ce0 - _ph * m0 >= 0.0) && (ce1 - _ph * m1 >= 0.0) && (ce2 - _ph * m2 >= 0.0);\n";
        ss << "                            sm_gl_FullyCoveredEXT = _fc;\n";
        ss << "                            if (fb_cons == 1u) {\n";
        ss << "                                float _ch = (_cms ? 2.0 : 1.0) * (0.5 + sm_fs.cons_over_extra);\n";
        ss << "                                SmTriSetup _ct = sm_tris[sm_fb_chunk_tids[bk]];\n";
        ss << "                                vec2 _tmn = min(_ct.v0.xy, min(_ct.v1.xy, _ct.v2.xy));\n";
        ss << "                                vec2 _tmx = max(_ct.v0.xy, max(_ct.v1.xy, _ct.v2.xy));\n";
        ss << "                                bool _aabb = (_pcx + _ch >= _tmn.x) && (_pcx - _ch <= _tmx.x) && (_pcy + _ch >= _tmn.y) && (_pcy - _ch <= _tmx.y);\n";
        ss << "                                cov_ok = _aabb && (ce0 + _ch * m0 >= 0.0) && (ce1 + _ch * m1 >= 0.0) && (ce2 + _ch * m2 >= 0.0);\n";
        ss << "                            } else {\n";
        ss << "                                cov_ok = _fc;\n";
        ss << "                            }\n";
        ss << "                        }\n";
        ss << "                        if (cov_ok) {\n";
        ss << "                            if (fb_dtest) {\n";
        ss << "                                vec4 zi = sm_fb_zinv[bk];\n";
        ss << "                                precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
        ss << "                                precise float fd = clamp(fma(l2, zi.z, fma(l1, zi.y, zi.x)), 0.0, 1.0);\n";
        ss << "                                if (fb_cons == 1u) {\n";
        ss << "                                    float _z1 = zi.x + zi.y, _z2 = zi.x + zi.z;\n";
        ss << "                                    fd = clamp(fd, clamp(min(zi.x, min(_z1, _z2)), 0.0, 1.0), clamp(max(zi.x, max(_z1, _z2)), 0.0, 1.0));\n";
        ss << "                                }\n";
        ss << "                                lane_active = sm_depth_cmp(fd, fb_ref_d, fb_dop);\n";
        ss << "                            } else {\n";
        ss << "                                lane_active = true;\n";
        ss << "                            }\n";
        ss << "                        }\n";
        ss << "                    }\n";
        ss << "                }\n";
        ss << "                uint cur_tid = sm_fb_chunk_tids[bk];\n";
        if (hints.has_vrs) {
            ss << "                uvec2 _vr = uvec2(1u << ((sm_fs.vrs_comb_ops >> 10u) & 3u), 1u << ((sm_fs.vrs_comb_ops >> 8u) & 3u));\n";
            ss << "                if ((sm_fs.vrs_comb_ops & 4096u) != 0u && sm_fs.vert_stride_vec4 >= 16u) {\n";
            ss << "                    uint _pvi0 = (sm_tris[cur_tid].idx.x & 0x7FFFFFu) * sm_fs.vert_stride_vec4;\n";
            ss << "                    uint _pvr = floatBitsToUint(sm_clip_verts[_pvi0 + 15u].y);\n";
            ss << "                    _vr = sm_vrs_comb(sm_fs.vrs_comb_ops & 7u, _vr, uvec2(1u << ((_pvr >> 2u) & 3u), 1u << (_pvr & 3u)));\n";
            ss << "                }\n";
            ss << "                if ((sm_fs.vrs_comb_ops & 8192u) != 0u && in_bounds) {\n";
            ss << "                    uvec2 _ap = ((sm_fs.extra_cfg & 0x01000000u) != 0u) ? (p >> 1u) : p;\n";
            ss << "                    uint _atx = _ap.x / max(sm_fs.vrs_texel_w, 1u);\n";
            ss << "                    uint _aty = _ap.y / max(sm_fs.vrs_texel_h, 1u);\n";
            ss << "                    uint _ai = _aty * sm_fs.vrs_stride + _atx;\n";
            ss << "                    SmFbU32RO _vb = SmFbU32RO(packUint2x32(uvec2(sm_fs.vrs_img_bda_lo, sm_fs.vrs_img_bda_hi)));\n";
            ss << "                    uint _ar = (_vb.w[_ai >> 2u] >> ((_ai & 3u) << 3u)) & 0xFFu;\n";
            ss << "                    _vr = sm_vrs_comb((sm_fs.vrs_comb_ops >> 4u) & 7u, _vr, uvec2(1u << ((_ar >> 2u) & 3u), 1u << (_ar & 3u)));\n";
            ss << "                }\n";
            ss << "                uint sm_vrs_rw = clamp(_vr.x, 1u, 4u), sm_vrs_rh = clamp(_vr.y, 1u, 4u);\n";
            ss << "                sm_gl_ShadingRateEXT = int((sm_vrs_log2(sm_vrs_rw) << 2u) | sm_vrs_log2(sm_vrs_rh));\n";
            ss << "                uint _vms = ((sm_fs.extra_cfg & 0x01000000u) != 0u) ? 2u : 1u;\n";
            ss << "                uint _brw = sm_vrs_rw * _vms, _brh = sm_vrs_rh * _vms;\n";
            ss << "                if (tid == 0u) sm_vrs_any = 0u;\n";
            ss << "                sm_vrs_ldr[tid] = 0xFFFFFFFFu;\n";
            ss << "                barrier();\n";
            ss << "                uint sm_vrs_bid = (ly & ~(_brh - 1u)) * 16u + (lx & ~(_brw - 1u));\n";
            ss << "                if (lane_active) {\n";
            ss << "                    atomicOr(sm_vrs_any, (sm_vrs_rw > 1u || sm_vrs_rh > 1u) ? 2u : 1u);\n";
            ss << "                    atomicMin(sm_vrs_ldr[sm_vrs_bid], tid);\n";
            ss << "                }\n";
            ss << "                barrier();\n";
            ss << "                if (sm_vrs_any == 0u) continue;\n";
            ss << "                bool sm_vrs_coarse = ((sm_vrs_any & 2u) != 0u);\n";
            ss << "                bool sm_vrs_is_ldr = (sm_vrs_ldr[sm_vrs_bid] == tid);\n";
            ss << "                vec2 sm_vrs_cxy = vec2(float(p.x & ~(_brw - 1u)) + 0.5 * float(_brw), float(p.y & ~(_brh - 1u)) + 0.5 * float(_brh));\n";
        } else {
            ss << "                if (!subgroupAny(lane_active)) continue;\n";
        }
        ss << "                if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n";
        ss << "                    uint _sb = ((sm_fs.extra_cfg2 & 1024u) != 0u) ? (lane_active ? (1u << sm_quad_lane) : 0u)\n";
        ss << "                                                                  : (cov_ok ? (1u << sm_quad_lane) : 0u);\n";
        ss << "                    uint _sm = _sb | subgroupQuadSwapHorizontal(_sb);\n";
        ss << "                    _sm |= subgroupQuadSwapVertical(_sm);\n";
        ss << "                    sm_gl_SampleMaskIn[0] = int(_sm);\n";
        ss << "                } else {\n";
        ss << "                    sm_gl_SampleMaskIn[0] = lane_active ? 1 : 0;\n";
        ss << "                }\n";
        ss << "                sm_gl_HelperInvocation = !lane_active;\n";
        ss << "                sm_gl_SampleMask[0] = 1;\n";
        ss << "                sm_px_kept = false;\n";
        emit_shade_body("cur_tid", false, false, false, true);
        ss << "                if (sm_px_kept && sm_fs.depth_write != 0u) {\n";
        ss << "                    fb_ref_d = clamp(sm_gl_FragDepth, 0.0, 1.0);\n";
        ss << "                    if (fb_db_en) fb_px_en = in_bounds && !sm_m2_odd && (fb_ref_d >= sm_fs.depth_bounds.x && fb_ref_d <= sm_fs.depth_bounds.y);\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "            barrier();\n";
        ss << "        }\n";
        if (uses_frag_depth && !early_any_blend && !fs_has_side_effects && hints.depth_write_en) {
            ss << "        if (fb_depth_dirty && sm_fs.depth_write != 0u) {\n";
            ss << "            uint sm_zu = floatBitsToUint(fb_ref_d);\n";
            ss << "            if (fb_yslice) {\n";
            ss << "                uint ldop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
            ss << "                if (ldop == 4u || ldop == 6u) atomicMax(sm_depth_px[pidx], sm_zu);\n";
            ss << "                else                          atomicMin(sm_depth_px[pidx], sm_zu);\n";
            ss << "            } else {\n";
            ss << "                sm_depth_px[pidx] = sm_zu;\n";
            ss << "            }\n";
            ss << "        }\n";
        }
        ss << "        if (fb_yslice) {\n";
        ss << "            barrier();\n";
        ss << "            if (tid == 0u && sm_tile_id < 32u) {\n";
        ss << "                if (atomicAdd(sm_disp_cmds[4864u + sm_tile_id], 1u) + 1u == gl_NumWorkGroups.y) {\n";
        ss << "                    _fb_tc.w[sm_tile_id] = 0u;\n";
        ss << "                    _fb_tc.w[sm_fs.qv_vb1_stride + 8u + sm_tile_id] = 0u;\n";
        ss << "                    sm_disp_cmds[4864u + sm_tile_id] = 0u;\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "        }\n";
        for (int rti : bacc_rts) {
            std::string buf = "sm_col" + std::to_string(rti);
            auto u4 = [&](const char* f) -> std::string {
                return std::string("sm_fs.") + f + "[" + std::to_string(rti >> 2) + "u]." + "xyzw"[rti & 3];
            };
            int kfc = hints.rt_fmt[rti];
            uint32_t kwm = hints.write_mask[rti] & 0xFu;
            ss << "        if (sm_bacc_v_" << rti << ") {\n";
            ss << "            uint rpidx = p.y * " << u4("rt_stride") << " + p.x;\n";
            ss << "            vec4 out_c = sm_bacc_" << rti << ";\n";
            if (kfc < 0) {
                ss << "            uint fc = " << u4("rt_fmt") << ";\n";
                ss << "            uint wm = " << u4("rt_write_mask") << " & 0xFu;\n";
            }
            emit_rt_pack_write(rti, kfc, kwm, buf, "            ", true);
            ss << "        }\n";
        }
        ss << "        if ((sm_fs.extra_cfg & 1024u) != 0u) {\n";
        ss << "            uint occ_c = subgroupAdd(sm_occ_cnt);\n";
        ss << "            if (subgroupElect() && occ_c > 0u) atomicAdd(sm_occ_counts[sm_fs.occ_query_idx], occ_c);\n";
        ss << "        }\n";
        ss << "        return;\n";
        ss << "    }\n";
    }
    if (enable_m4 && is_mode4_only) {
        // Wave 3C-3: Lean-VGPR Mode 4 + Tile-Entry Read-Only Early Stencil Early-Out + Already-Sorted Fast Path + Quad-Batch SIMT!
        ss << "    {\n";
        ss << "        bool fb_yslice = (gl_NumWorkGroups.y > 1u);\n";
        ss << "        uint sm_tile_id = fb_yslice ? gl_WorkGroupID.x : sm_active_tiles[sm_fs.peel_in_base + gl_WorkGroupID.x];\n";
        ss << "        uint fb_sub = tid >> 5u;\n";
        ss << "        uint fb_wq  = (tid >> 2u) & 7u;\n";
        ss << "        uvec2 p;\n";
        ss << "        bool in_bounds;\n";
        ss << "        float qfx, qfy;\n";
        ss << "        if (SM_M4_MSAA == 2u) {\n";
        ss << "            uint _lq = (tid >> 2u) & 15u;\n";
        ss << "            uint _lx2 = ((_lq & 3u) << 1u) | (sm_quad_lane & 1u);\n";
        ss << "            uint _ly2 = ((_lq >> 2u) << 1u) | ((sm_quad_lane >> 1u) & 1u);\n";
        ss << "            p = uvec2((sm_tile_id % sm_fs.tiles_x) * 16u + (_lx2 << 1u),\n";
        ss << "                      (sm_tile_id / sm_fs.tiles_x) * 16u + (_ly2 << 1u));\n";
        ss << "            in_bounds = (tid < 64u) && (p.x < sm_fs.width && p.y < sm_fs.height);\n";
        ss << "            qfx = float(p.x) + 1.5; qfy = float(p.y) + 1.5;\n";
        ss << "        } else {\n";
        ss << "            p = uvec2((sm_tile_id % sm_fs.tiles_x) * 16u + (((fb_sub & 1u) << 3u) | ((fb_wq & 3u) << 1u) | (sm_quad_lane & 1u)),\n";
        ss << "                      (sm_tile_id / sm_fs.tiles_x) * 16u + (((fb_sub >> 1u) << 2u) | ((fb_wq >> 2u) << 1u) | ((sm_quad_lane >> 1u) & 1u)));\n";
        ss << "            in_bounds = (p.x < sm_fs.width && p.y < sm_fs.height);\n";
        ss << "            qfx = float(p.x) + 0.5; qfy = float(p.y) + 0.5;\n";
        ss << "            if (SM_M4_MSAA == 1u || (SM_M4_MSAA == 3u && (sm_fs.extra_cfg & 0x05000000u) == 0x01000000u)) {\n";
        ss << "                qfx += ((p.y & 1u) == 0u) ? 0.25 : -0.25;\n";
        ss << "                qfy += ((p.x & 1u) == 0u) ? -0.25 : 0.25;\n";
        ss << "            } else if (SM_M4_MSAA == 3u && (sm_fs.extra_cfg & 0x05000000u) == 0x05000000u) {\n";
        ss << "                qfx += ((p.x & 1u) == 0u) ? 1.0 : -1.0;\n";
        ss << "                qfy += ((p.x & 1u) == 0u) ? (((p.y & 1u) == 0u) ? 1.0 : -1.0) : 0.0;\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        uint pidx = in_bounds ? (p.y * sm_fs.width + p.x) : 0u;\n";
        ss << "        bool m4_mat_filt = (sm_fs.mat_filter_id & 0x80000000u) != 0u;\n";
        ss << "        uint m4_my_mat   = sm_fs.mat_filter_id & 0x7Fu;\n";
        ss << "        if (tid == 0u) {\n";
        ss << "            SmFbU32RW _tc0 = SmFbU32RW(packUint2x32(uvec2(sm_fs.qv_vb0_lo, sm_fs.qv_vb0_hi)));\n";
        ss << "            sm_q_ntri = min(_tc0.w[sm_tile_id], sm_fs.qv_vb0_stride);\n";
        ss << "            if (!fb_yslice && !m4_mat_filt) {\n";
        ss << "                _tc0.w[sm_tile_id] = 0u;\n";
        ss << "                _tc0.w[sm_fs.qv_vb1_stride + 8u + sm_tile_id] = 0u;\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        barrier();\n";
        ss << "        uint sm_fb_total = sm_q_ntri;\n";
        ss << "        if (sm_fb_total == 0u) return;\n";
        ss << "        bool fb_stn_en = SM_M4_STENCIL && ((sm_fs.stencil_enable & 3u) == 3u);\n";
        ss << "        bool fb_ro_stn = false;\n";
        ss << "        bool fb_depth_only_comm = " << ((uses_frag_depth && !early_any_blend && !fs_has_side_effects) ? "((sm_fs.rt_active_mask == 0u) && ((sm_fs.stencil_enable & 3u) != 3u))" : "false") << ";\n";
        ss << "        bool fb_dtest = " << (trivial_fdepth_io ? "(fb_depth_only_comm && SM_M4_MSAA == 0u && SM_M4_DTEST && ((sm_fs.qv_vcount & 8u) != 0u))" : (uses_frag_depth ? "false" : "(SM_M4_DTEST && ((sm_fs.qv_vcount & 8u) != 0u))")) << ";\n";
        ss << "        uint fb_dop   = (sm_fs.qv_vcount >> 4u) & 7u;\n";
        ss << "        bool fb_db_en = SM_M4_DTEST && ((sm_fs.qv_vcount & 262144u) != 0u);\n";
        ss << "        bool sm_m2_odd = (SM_M4_MSAA == 3u && (sm_fs.extra_cfg & 0x05000000u) == 0x05000000u) && ((p.y & 1u) != 0u);\n";
        ss << "        float fb_ref_d  = (in_bounds && SM_M4_DTEST) ? uintBitsToFloat(sm_depth_px[pidx]) : 1.0;\n";
        ss << "        float fb_ref_d1 = (SM_M4_MSAA == 2u && in_bounds && SM_M4_DTEST) ? uintBitsToFloat(sm_depth_px[pidx + 1u]) : 1.0;\n";
        ss << "        bool fb_px_en  = in_bounds && !sm_m2_odd && ((!fb_db_en) || (fb_ref_d  >= sm_fs.depth_bounds.x && fb_ref_d  <= sm_fs.depth_bounds.y));\n";
        ss << "        bool fb_px_en1 = (SM_M4_MSAA == 2u) && in_bounds && ((!fb_db_en) || (fb_ref_d1 >= sm_fs.depth_bounds.x && fb_ref_d1 <= sm_fs.depth_bounds.y));\n";
        if (hints.stencil_en && !uses_frag_depth && !fs_has_side_effects) {
            ss << "        if (SM_M4_STENCIL && !fb_yslice && fb_stn_en) {\n";
            ss << "            uint _sf = sm_fs.stencil_front_cfg, _sb = sm_fs.stencil_back_cfg, _sr = sm_fs.stencil_refs;\n";
            ss << "            bool _no_wr = (((_sf >> 24u) == 0u) || (((_sf >> 3u) & 0x1FFu) == 0u)) &&\n";
            ss << "                          (((_sb >> 24u) == 0u) || (((_sb >> 3u) & 0x1FFu) == 0u));\n";
            ss << "            bool _sym = ((_sf & 0x00FF0007u) == (_sb & 0x00FF0007u)) && ((_sr & 0xFFu) == ((_sr >> 8u) & 0xFFu));\n";
            ss << "            if (_no_wr && _sym) {\n";
            ss << "                fb_ro_stn = true;\n";
            ss << "                uint _cm = (_sf >> 16u) & 0xFFu;\n";
            ss << "                if (fb_px_en) {\n";
            ss << "                    uint _os = sm_stencil_px[pidx] & 0xFFu;\n";
            ss << "                    if (!sm_stencil_cmp(_sf & 7u, (_sr & 0xFFu) & _cm, _os & _cm)) fb_px_en = false;\n";
            ss << "                }\n";
            ss << "                if (SM_M4_MSAA == 2u && fb_px_en1) {\n";
            ss << "                    uint _os1 = sm_stencil_px[pidx + 1u] & 0xFFu;\n";
            ss << "                    if (!sm_stencil_cmp(_sf & 7u, (_sr & 0xFFu) & _cm, _os1 & _cm)) fb_px_en1 = false;\n";
            ss << "                }\n";
            ss << "                uint _wa = subgroupAny(fb_px_en || fb_px_en1) ? 1u : 0u;\n";
            ss << "                if (subgroupElect()) sm_fb_sub[gl_SubgroupID][0] = _wa;\n";
            ss << "                barrier();\n";
            ss << "                { uint _any_w = 0u; for (uint _w = 0u; _w < gl_NumSubgroups; ++_w) _any_w |= sm_fb_sub[_w][0]; if (_any_w == 0u) return; }\n";
            ss << "                barrier();\n";
            ss << "            }\n";
            ss << "        }\n";
        }
        ss << "        bool fb_eff_stn_rw = fb_stn_en && !fb_ro_stn;\n";
        ss << "        uint fb_eff_total = sm_fb_total;\n";
        ss << "        uint m4_presort_cap = m4_mat_filt ? ((sm_fs.mat_filter_id >> 8u) & 0xFFFFu) : 0u;\n";
        ss << "        bool m4_presorted = m4_mat_filt && (m4_presort_cap > 0u) && (sm_fb_total <= m4_presort_cap);\n";
        ss << "        uint fb_slice_base = 0u;\n";
        ss << "        bool fb_pre_loaded = false;\n";
        ss << "        if (m4_mat_filt) {\n";
        ss << "            SmFbU32RO _tb_mf = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "            uint _bb_mf = sm_tile_id * sm_fs.qv_vb0_stride;\n";
        ss << "            if (m4_presorted || sm_fb_total <= 4096u) {\n";
        ss << "                if (tid == 0u) {\n";
        ss << "                    uint lo = 0u, hi = sm_fb_total;\n";
        ss << "                    while (lo < hi) { uint mid = (lo + hi) >> 1u; if ((_tb_mf.w[_bb_mf + mid] >> 24u) < m4_my_mat) lo = mid + 1u; else hi = mid; }\n";
        ss << "                    uint slo = lo; hi = sm_fb_total;\n";
        ss << "                    while (lo < hi) { uint mid = (lo + hi) >> 1u; if ((_tb_mf.w[_bb_mf + mid] >> 24u) <= m4_my_mat) lo = mid + 1u; else hi = mid; }\n";
        ss << "                    sm_fb_wmin = slo; sm_fb_wmax = lo;\n";
        ss << "                }\n";
        ss << "                barrier();\n";
        ss << "                uint slo4 = sm_fb_wmin, shi4 = sm_fb_wmax;\n";
        ss << "                fb_eff_total = (shi4 > slo4) ? (shi4 - slo4) : 0u;\n";
        ss << "                if (fb_eff_total == 0u) return;\n";
        ss << "                if (m4_presorted) {\n";
        ss << "                    fb_slice_base = slo4;\n";
        ss << "                } else if (fb_eff_total <= 2048u) {\n";
        ss << "                    for (uint wi = tid; wi < fb_eff_total; wi += gl_WorkGroupSize.x) sm_fb_tids[wi] = _tb_mf.w[_bb_mf + slo4 + wi] & 0x00FFFFFFu;\n";
        ss << "                    barrier();\n";
        ss << "                    fb_pre_loaded = true;\n";
        ss << "                }\n";
        ss << "            } else {\n";
        ss << "                if (tid == 0u) sm_fb_wcnt = 0u;\n";
        ss << "                barrier();\n";
        ss << "                for (uint wi = tid; wi < sm_fb_total; wi += gl_WorkGroupSize.x) {\n";
        ss << "                    uint raw = _tb_mf.w[_bb_mf + wi];\n";
        ss << "                    if ((raw >> 24u) == m4_my_mat) {\n";
        ss << "                        uint dst = atomicAdd(sm_fb_wcnt, 1u);\n";
        ss << "                        if (dst < 2048u) sm_fb_tids[dst] = raw & 0x00FFFFFFu;\n";
        ss << "                    }\n";
        ss << "                }\n";
        ss << "                barrier();\n";
        ss << "                fb_eff_total = sm_fb_wcnt;\n";
        ss << "                if (fb_eff_total == 0u) return;\n";
        ss << "                fb_pre_loaded = (fb_eff_total <= 2048u);\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        bool fb_use_sort = !m4_presorted && !fb_depth_only_comm && !fb_yslice && (fb_eff_total <= 2048u);\n";
        ss << "        bool fb_multi_win = !m4_presorted && !fb_depth_only_comm && !fb_yslice && (fb_eff_total > 2048u);\n";
        ss << "        bool sm_sp_blend = " << (early_any_blend ? "true" : "false") << ";\n";
        ss << "        bool sm_nanite_blay = false;\n";
        ss << "        uint sm_occ_cnt = 0u;\n";
        ss << "        uint sm_pf_mask = 0u;\n";
        ss << "        bool sm_px_kept = false;\n";
        ss << "        bool fb_depth_dirty = false;\n";
        ss << "        bool fb_depth_dirty1 = false;\n";
        for (int rti : bacc_rts) {
            ss << "        vec4 sm_bacc_" << rti << " = vec4(0.0);\n";
            ss << "        bool sm_bacc_v_" << rti << " = false;\n";
            ss << "        vec4 sm_bacc1_" << rti << " = vec4(0.0);\n";
            ss << "        bool sm_bacc1_v_" << rti << " = false;\n";
        }
        // Wave 3B-1/3C-3/3E-2/3I: Monotonic dynamic Hi-Z dead-code eliminated when !SM_M4_DTEST!
        ss << "        bool fb_hiz_mono = SM_M4_DTEST && fb_dtest && !fb_eff_stn_rw && (fb_dop == 1u || fb_dop == 3u || fb_dop == 4u || fb_dop == 6u);\n";
        ss << "        bool fb_hiz_en = fb_hiz_mono || (SM_M4_DTEST && fb_dtest && !fb_eff_stn_rw && (!SM_M4_DWRITE || sm_fs.depth_write == 0u) && fb_dop == 2u);\n";
        ss << "        float fb_w_zmin = 0.0, fb_w_zmax = 1.0;\n";
        ss << "        if (fb_hiz_en) {\n";
        ss << "            float _d0mn = fb_px_en ? fb_ref_d : 1e30;\n";
        ss << "            float _d0mx = fb_px_en ? fb_ref_d : -1e30;\n";
        ss << "            if (SM_M4_MSAA == 2u && fb_px_en1) { _d0mn = min(_d0mn, fb_ref_d1); _d0mx = max(_d0mx, fb_ref_d1); }\n";
        ss << "            fb_w_zmin = subgroupMin(_d0mn);\n";
        ss << "            fb_w_zmax = subgroupMax(_d0mx);\n";
        ss << "            if (subgroupElect()) { sm_fb_wzmin[gl_SubgroupID] = fb_w_zmin; sm_fb_wzmax[gl_SubgroupID] = fb_w_zmax; }\n";
        ss << "            barrier();\n";
        ss << "            if (tid == 0u) {\n";
        ss << "                float mn = 1e30, mx = -1e30;\n";
        ss << "                for (uint w = 0u; w < gl_NumSubgroups; ++w) { mn = min(mn, sm_fb_wzmin[w]); mx = max(mx, sm_fb_wzmax[w]); }\n";
        ss << "                sm_fb_tzmin = mn; sm_fb_tzmax = mx;\n";
        ss << "            }\n";
        ss << "            barrier();\n";
        ss << "        }\n";
        ss << "        uint fb_win_lo = 0u, fb_win_max = 0u;\n";
        ss << "        if (fb_multi_win && !(fb_hiz_en && sm_fb_tzmin > sm_fb_tzmax)) {\n";
        ss << "            SmFbU32RO _tb_mw = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "            uint _bb_mw = sm_tile_id * sm_fs.qv_vb0_stride;\n";
        ss << "            uint lmn = 0xFFFFFFFFu, lmx = 0u;\n";
        ss << "            for (uint wi = tid; wi < sm_fb_total; wi += gl_WorkGroupSize.x) {\n";
        ss << "                uint raw = _tb_mw.w[_bb_mw + wi];\n";
        ss << "                if (m4_mat_filt && (raw >> 24u) != m4_my_mat) continue;\n";
        ss << "                uint wv = m4_mat_filt ? (raw & 0x00FFFFFFu) : raw;\n";
        ss << "                lmn = min(lmn, wv); lmx = max(lmx, wv);\n";
        ss << "            }\n";
        ss << "            uint wmn_u = subgroupMin(lmn), wmx_u = subgroupMax(lmx);\n";
        ss << "            if (tid == 0u) { sm_fb_wmin = 0xFFFFFFFFu; sm_fb_wmax = 0u; }\n";
        ss << "            barrier();\n";
        ss << "            if (subgroupElect()) { atomicMin(sm_fb_wmin, wmn_u); atomicMax(sm_fb_wmax, wmx_u); }\n";
        ss << "            barrier();\n";
        ss << "            fb_win_lo = sm_fb_wmin; fb_win_max = sm_fb_wmax;\n";
        ss << "        }\n";
        ss << "        uint fb_base_start = fb_yslice ? (gl_WorkGroupID.y * 64u) : 0u;\n";
        ss << "        uint fb_base_step  = fb_yslice ? (gl_NumWorkGroups.y * 64u) : 64u;\n";
        ss << "        bool fb_win_done = (fb_hiz_en && sm_fb_tzmin > sm_fb_tzmax) || (fb_multi_win && fb_win_lo > fb_win_max);\n";
        ss << "        while (!fb_win_done) {\n";
        ss << "            uint fb_win_n = fb_eff_total;\n";
        ss << "            uint fb_split_hi = fb_win_max;\n";
        ss << "            if (fb_multi_win) {\n";
        ss << "                SmFbU32RO _tb_w = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "                uint _bb_w = sm_tile_id * sm_fs.qv_vb0_stride;\n";
        ss << "                if (tid == 0u) sm_fb_wcnt = 0u;\n";
        ss << "                barrier();\n";
        ss << "                uint lc = 0u;\n";
        ss << "                for (uint wi = tid; wi < sm_fb_total; wi += gl_WorkGroupSize.x) {\n";
        ss << "                    uint raw = _tb_w.w[_bb_w + wi];\n";
        ss << "                    if (m4_mat_filt && (raw >> 24u) != m4_my_mat) continue;\n";
        ss << "                    uint wv = m4_mat_filt ? (raw & 0x00FFFFFFu) : raw;\n";
        ss << "                    if (wv >= fb_win_lo) lc++;\n";
        ss << "                }\n";
        ss << "                uint wc = subgroupAdd(lc);\n";
        ss << "                if (subgroupElect() && wc > 0u) atomicAdd(sm_fb_wcnt, wc);\n";
        ss << "                barrier();\n";
        ss << "                if (sm_fb_wcnt == 0u) { fb_win_done = true; break; }\n";
        ss << "                if (sm_fb_wcnt > 2048u) {\n";
        ss << "                    uint rlo = fb_win_lo, rhi = fb_win_max, rem_cap = 2048u, rbest = fb_win_lo;\n";
        ss << "                    for (int rpass = 0; rpass < 4; ++rpass) {\n";
        ss << "                        uint rspan = rhi - rlo;\n";
        ss << "                        uint rsh = (rspan >= 16777216u) ? 24u : ((rspan >= 65536u) ? 16u : ((rspan >= 256u) ? 8u : 0u));\n";
        ss << "                        for (uint _bi = tid; _bi < 256u; _bi += gl_WorkGroupSize.x) sm_fb_tids[_bi] = 0u;\n";
        ss << "                        barrier();\n";
        ss << "                        for (uint wi = tid; wi < sm_fb_total; wi += gl_WorkGroupSize.x) {\n";
        ss << "                            uint raw = _tb_w.w[_bb_w + wi];\n";
        ss << "                            if (m4_mat_filt && (raw >> 24u) != m4_my_mat) continue;\n";
        ss << "                            uint wv = m4_mat_filt ? (raw & 0x00FFFFFFu) : raw;\n";
        ss << "                            if (wv >= rlo && wv <= rhi) atomicAdd(sm_fb_tids[(wv - rlo) >> rsh], 1u);\n";
        ss << "                        }\n";
        ss << "                        barrier();\n";
        ss << "                        if (tid == 0u) {\n";
        ss << "                            uint acc = 0u, cb = 256u;\n";
        ss << "                            for (uint b = 0u; b < 256u; ++b) {\n";
        ss << "                                uint c = sm_fb_tids[b];\n";
        ss << "                                if (acc + c > rem_cap) { cb = b; break; }\n";
        ss << "                                acc += c;\n";
        ss << "                            }\n";
        ss << "                            if (cb == 256u) {\n";
        ss << "                                sm_fb_wmin = rhi; sm_fb_wmax = rhi; sm_fb_wcnt = 0u;\n";
        ss << "                            } else if (rsh == 0u) {\n";
        ss << "                                uint sp_hi = (cb > 0u) ? (rlo + cb - 1u) : max(rbest, rlo);\n";
        ss << "                                sm_fb_wmin = sp_hi; sm_fb_wmax = sp_hi; sm_fb_wcnt = 0u;\n";
        ss << "                            } else if (cb > 0u && acc == rem_cap) {\n";
        ss << "                                uint sp_hi = rlo + (cb << rsh) - 1u;\n";
        ss << "                                sm_fb_wmin = sp_hi; sm_fb_wmax = sp_hi; sm_fb_wcnt = 0u;\n";
        ss << "                            } else {\n";
        ss << "                                uint nlo = rlo + (cb << rsh);\n";
        ss << "                                uint nhi = min(rhi, nlo + ((1u << rsh) - 1u));\n";
        ss << "                                if (cb > 0u) rbest = nlo - 1u;\n";
        ss << "                                sm_fb_wmin = nlo; sm_fb_wmax = nhi; sm_fb_wcnt = rem_cap - acc;\n";
        ss << "                            }\n";
        ss << "                        }\n";
        ss << "                        barrier();\n";
        ss << "                        rlo = sm_fb_wmin; rhi = sm_fb_wmax; rem_cap = sm_fb_wcnt;\n";
        ss << "                        if (rem_cap == 0u) break;\n";
        ss << "                    }\n";
        ss << "                    fb_split_hi = rlo;\n";
        ss << "                }\n";
        ss << "                if (tid == 0u) sm_fb_wcnt = 0u;\n";
        ss << "                barrier();\n";
        ss << "                for (uint wi = tid; wi < sm_fb_total; wi += gl_WorkGroupSize.x) {\n";
        ss << "                    uint raw = _tb_w.w[_bb_w + wi];\n";
        ss << "                    if (m4_mat_filt && (raw >> 24u) != m4_my_mat) continue;\n";
        ss << "                    uint wv = m4_mat_filt ? (raw & 0x00FFFFFFu) : raw;\n";
        ss << "                    if (wv >= fb_win_lo && wv <= fb_split_hi) {\n";
        ss << "                        uint dst = atomicAdd(sm_fb_wcnt, 1u);\n";
        ss << "                        if (dst < 2048u) sm_fb_tids[dst] = wv;\n";
        ss << "                    }\n";
        ss << "                }\n";
        ss << "                barrier();\n";
        ss << "                fb_win_n = min(sm_fb_wcnt, 2048u);\n";
        ss << "            }\n";
        ss << "            if ((fb_use_sort || fb_multi_win) && fb_win_n > 0u) {\n";
        ss << "                uint n_pow2 = 1u;\n";
        ss << "                while (n_pow2 < fb_win_n) n_pow2 <<= 1u;\n";
        ss << "                if (fb_use_sort && !fb_pre_loaded) {\n";
        ss << "                    SmFbU32RO _tb_s = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "                    uint _bb_s = sm_tile_id * sm_fs.qv_vb0_stride;\n";
        ss << "                    for (uint idx = tid; idx < n_pow2; idx += gl_WorkGroupSize.x) {\n";
        ss << "                        sm_fb_tids[idx] = (idx < fb_win_n) ? _tb_s.w[_bb_s + idx] : 0xFFFFFFFFu;\n";
        ss << "                    }\n";
        ss << "                } else {\n";
        ss << "                    for (uint idx = fb_win_n + tid; idx < n_pow2; idx += gl_WorkGroupSize.x) sm_fb_tids[idx] = 0xFFFFFFFFu;\n";
        ss << "                }\n";
        ss << "                barrier();\n";
        ss << "                if (fb_win_n > 1u) {\n";
        // Wave 3C-3: Skip all bitonic sort barriers if sm_fb_tids is already monotonically non-decreasing!
        ss << "                    bool _uns = false;\n";
        ss << "                    for (uint idx = tid; idx + 1u < fb_win_n; idx += gl_WorkGroupSize.x) {\n";
        ss << "                        if (sm_fb_tids[idx] > sm_fb_tids[idx + 1u]) { _uns = true; break; }\n";
        ss << "                    }\n";
        ss << "                    uint _wu = subgroupAny(_uns) ? 1u : 0u;\n";
        ss << "                    if (subgroupElect()) sm_fb_sub[gl_SubgroupID][0] = _wu;\n";
        ss << "                    barrier();\n";
        ss << "                    uint _any_u = 0u; for (uint _w = 0u; _w < gl_NumSubgroups; ++_w) _any_u |= sm_fb_sub[_w][0];\n";
        ss << "                    bool _need_sort = (_any_u != 0u);\n";
        ss << "                    if (_need_sort) {\n";
        if (hints.subgroup_size == 32u) {
            // Wave 3G: Ultra-compact single-loop warp32 subgroupShuffleXor bitonic sort (eliminates 3-copy VGPR bloat!)
            ss << "                        uint _lane = gl_SubgroupInvocationID;\n";
            ss << "                        uint _sk_max = min(n_pow2, 32u);\n";
            ss << "                        for (uint _wb = gl_SubgroupID * 32u; _wb < n_pow2; _wb += gl_WorkGroupSize.x) {\n";
            ss << "                            uint _v = (_wb + _lane < n_pow2) ? sm_fb_tids[_wb + _lane] : 0xFFFFFFFFu;\n";
            ss << "                            for (uint sk = 2u; sk <= _sk_max; sk <<= 1u) {\n";
            ss << "                                bool asc = (((_wb + _lane) & sk) == 0u);\n";
            ss << "                                for (uint sj = sk >> 1u; sj > 0u; sj >>= 1u) {\n";
            ss << "                                    uint _pv = subgroupShuffleXor(_v, sj);\n";
            ss << "                                    bool _wm = (((_lane & sj) == 0u) == asc);\n";
            ss << "                                    _v = _wm ? min(_v, _pv) : max(_v, _pv);\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                            if (_wb + _lane < n_pow2) sm_fb_tids[_wb + _lane] = _v;\n";
            ss << "                        }\n";
            ss << "                        barrier();\n";
            ss << "                        uint half_n = n_pow2 >> 1u;\n";
            ss << "                        for (uint sk = 64u; sk <= n_pow2; sk <<= 1u) {\n";
            ss << "                            for (uint sj = sk >> 1u; sj >= 32u; sj >>= 1u) {\n";
            ss << "                                for (uint sp = tid; sp < half_n; sp += gl_WorkGroupSize.x) {\n";
            ss << "                                    uint lo = sp & (sj - 1u);\n";
            ss << "                                    uint si = ((sp - lo) << 1u) | lo;\n";
            ss << "                                    uint sx = si | sj;\n";
            ss << "                                    uint va = sm_fb_tids[si];\n";
            ss << "                                    uint vb = sm_fb_tids[sx];\n";
            ss << "                                    bool asc = ((si & sk) == 0u);\n";
            ss << "                                    if (asc ? (va > vb) : (va < vb)) { sm_fb_tids[si] = vb; sm_fb_tids[sx] = va; }\n";
            ss << "                                }\n";
            ss << "                                barrier();\n";
            ss << "                            }\n";
            ss << "                            for (uint _wb = gl_SubgroupID * 32u; _wb < n_pow2; _wb += gl_WorkGroupSize.x) {\n";
            ss << "                                uint _v = sm_fb_tids[_wb + _lane];\n";
            ss << "                                bool asc = (((_wb + _lane) & sk) == 0u);\n";
            ss << "                                for (uint sj = 16u; sj > 0u; sj >>= 1u) {\n";
            ss << "                                    uint _pv = subgroupShuffleXor(_v, sj);\n";
            ss << "                                    bool _wm = (((_lane & sj) == 0u) == asc);\n";
            ss << "                                    _v = _wm ? min(_v, _pv) : max(_v, _pv);\n";
            ss << "                                }\n";
            ss << "                                sm_fb_tids[_wb + _lane] = _v;\n";
            ss << "                            }\n";
            ss << "                            barrier();\n";
            ss << "                        }\n";
        } else {
            ss << "                        uint half_n = n_pow2 >> 1u;\n";
            ss << "                        for (uint sk = 2u; sk <= n_pow2; sk <<= 1u) {\n";
            ss << "                            for (uint sj = sk >> 1u; sj > 0u; sj >>= 1u) {\n";
            ss << "                                for (uint sp = tid; sp < half_n; sp += gl_WorkGroupSize.x) {\n";
            ss << "                                    uint lo = sp & (sj - 1u);\n";
            ss << "                                    uint si = ((sp - lo) << 1u) | lo;\n";
            ss << "                                    uint sx = si | sj;\n";
            ss << "                                    uint va = sm_fb_tids[si];\n";
            ss << "                                    uint vb = sm_fb_tids[sx];\n";
            ss << "                                    bool asc = ((si & sk) == 0u);\n";
            ss << "                                    if (asc ? (va > vb) : (va < vb)) { sm_fb_tids[si] = vb; sm_fb_tids[sx] = va; }\n";
            ss << "                                }\n";
            ss << "                                barrier();\n";
            ss << "                            }\n";
            ss << "                        }\n";
        }
        ss << "                    }\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "            for (uint fb_base = fb_base_start; fb_base < fb_win_n; fb_base += fb_base_step) {\n";
        ss << "                uint fb_cnt = min(64u, fb_win_n - fb_base);\n";
        ss << "                if (tid < 16u) sm_fb_sub[tid >> 1u][tid & 1u] = 0u;\n";
        ss << "                barrier();\n";
        ss << "                if (tid < fb_cnt) {\n";
        ss << "                    uint _btid;\n";
        ss << "                    if (fb_use_sort || fb_multi_win) {\n";
        ss << "                        _btid = sm_fb_tids[fb_base + tid];\n";
        ss << "                    } else {\n";
        ss << "                        SmFbU32RO _tb_c = SmFbU32RO(packUint2x32(uvec2(sm_fs.qv_vb1_lo, sm_fs.qv_vb1_hi)));\n";
        ss << "                        uint _raw_c = _tb_c.w[sm_tile_id * sm_fs.qv_vb0_stride + fb_slice_base + fb_base + tid];\n";
        ss << "                        _btid = m4_mat_filt ? (_raw_c & 0x00FFFFFFu) : _raw_c;\n";
        ss << "                    }\n";
                    ss << "                    SmTriSetup bt = sm_tris[_btid];\n";
                    ss << "                    bool bok = true;\n";
                    ss << "                    float tmn = 0.0, tmx = 1.0;\n";
                    if (trivial_fdepth_io) {
                        const char tfc = comps[tf_comp];
                        ss << "                    float _td0 = bt.v0.z, _td1 = bt.v1.z, _td2 = bt.v2.z;\n";
                        ss << "                    if (fb_depth_only_comm && SM_M4_MSAA == 0u) {\n";
                        ss << "                        _td0 = sm_clip_verts[(bt.idx.x & 0x7FFFFFu) * sm_fs.vert_stride_vec4 + " << tf_off << "u]." << tfc << ";\n";
                        ss << "                        _td1 = sm_clip_verts[(bt.idx.y & 0x7FFFFFu) * sm_fs.vert_stride_vec4 + " << tf_off << "u]." << tfc << ";\n";
                        ss << "                        _td2 = sm_clip_verts[(bt.idx.z & 0x7FFFFFu) * sm_fs.vert_stride_vec4 + " << tf_off << "u]." << tfc << ";\n";
                        ss << "                        if (fb_hiz_en && bt.v0.w > 0.0 && bt.v1.w > 0.0 && bt.v2.w > 0.0) {\n";
                        ss << "                            float _tz0 = sm_fb_tzmin, _tz1 = sm_fb_tzmax;\n";
                        ss << "                            tmn = clamp(min(_td0, min(_td1, _td2)), 0.0, 1.0);\n";
                        ss << "                            tmx = clamp(max(_td0, max(_td1, _td2)), 0.0, 1.0);\n";
                        ss << "                            if (fb_dop == 1u) { if (tmn >= _tz1) bok = false; }\n";
                        ss << "                            else if (fb_dop == 3u) { if (tmn > _tz1) bok = false; }\n";
                        ss << "                            else if (fb_dop == 4u) { if (tmx <= _tz0) bok = false; }\n";
                        ss << "                            else if (fb_dop == 6u) { if (tmx < _tz0) bok = false; }\n";
                        ss << "                            else if (fb_dop == 2u) { if (tmx < _tz0 || tmn > _tz1) bok = false; }\n";
                        ss << "                        }\n";
                        ss << "                    }\n";
                    } else {
                        ss << "                    if (fb_hiz_en) {\n";
                        ss << "                        float _tz0 = sm_fb_tzmin, _tz1 = sm_fb_tzmax;\n";
                        ss << "                        tmn = clamp(min(bt.v0.z, min(bt.v1.z, bt.v2.z)), 0.0, 1.0);\n";
                        ss << "                        tmx = clamp(max(bt.v0.z, max(bt.v1.z, bt.v2.z)), 0.0, 1.0);\n";
                        ss << "                        if (fb_dop == 1u) { if (tmn >= _tz1) bok = false; }\n";
                        ss << "                        else if (fb_dop == 3u) { if (tmn > _tz1) bok = false; }\n";
                        ss << "                        else if (fb_dop == 4u) { if (tmx <= _tz0) bok = false; }\n";
                        ss << "                        else if (fb_dop == 6u) { if (tmx < _tz0) bok = false; }\n";
                        ss << "                        else if (fb_dop == 2u) { if (tmx < _tz0 || tmn > _tz1) bok = false; }\n";
                        ss << "                    }\n";
                    }
                    ss << "                    int fb_tile_x0 = int((sm_tile_id % sm_fs.tiles_x) * 16u);\n";
                    ss << "                    int fb_tile_y0 = int((sm_tile_id / sm_fs.tiles_x) * 16u);\n";
                    ss << "                    float b_x0 = bt.area.y, b_y0 = bt.area.z, b_x1 = bt.area.w + 1.0, b_y1 = float(bt.idx.w & 0xFFFFu) + 1.0;\n";
                    ss << "                    if (bok && !(b_x1 + 1.5 < float(fb_tile_x0) || b_x0 - 1.5 > float(fb_tile_x0 + 16) || b_y1 + 1.5 < float(fb_tile_y0) || b_y0 - 1.5 > float(fb_tile_y0 + 16))) {\n";
                    ss << "                        sm_fb_chunk_tids[tid] = _btid;\n";
                    ss << "                        sm_fb_idx[tid]  = bt.idx;\n";
                    ss << "                        sm_fb_invw[tid] = vec4(bt.v0.w, bt.v1.w, bt.v2.w, 0.0);\n";
                    ss << "                        vec2 bs0 = bt.v0.xy, bs1 = bt.v1.xy, bs2 = bt.v2.xy;\n";
                    ss << "                        sm_fb_e0[tid]   = sm_make_edge(bs1, bs2);\n";
                    ss << "                        sm_fb_e1[tid]   = sm_make_edge(bs2, bs0);\n";
                    ss << "                        sm_fb_e2[tid]   = sm_make_edge(bs0, bs1);\n";
                    if (trivial_fdepth_io) {
                        ss << "                        sm_fb_zinv[tid] = vec4(_td0, _td1 - _td0, _td2 - _td0, bt.area.x);\n";
                    } else {
                        ss << "                        sm_fb_zinv[tid] = vec4(bt.v0.z, bt.v1.z - bt.v0.z, bt.v2.z - bt.v0.z, bt.area.x);\n";
                    }
                    ss << "                        sm_fb_bb[tid]   = vec4(b_x0, b_y0, b_x1, b_y1);\n";
                    ss << "                        sm_fb_zmm[tid]  = vec2(tmn, tmx);\n";
                    ss << "                        sm_fb_tl[tid]   = (sm_is_top_left(bs2 - bs1) ? 1u : 0u) | (sm_is_top_left(bs0 - bs2) ? 2u : 0u) | (sm_is_top_left(bs1 - bs0) ? 4u : 0u);\n";
                    ss << "                        uint widx = tid >> 5u;\n";
                    ss << "                        uint wbit = 1u << (tid & 31u);\n";
                    ss << "                        if (SM_M4_MSAA == 2u) {\n";
                    ss << "                            int ry0 = clamp(int(floor(b_y0 - 1.5)) - fb_tile_y0, 0, 15) >> 3;\n";
                    ss << "                            int ry1 = clamp(int(ceil(b_y1 + 1.5)) - fb_tile_y0, 0, 15) >> 3;\n";
                    ss << "                            for (int ry = ry0; ry <= ry1; ++ry) atomicOr(sm_fb_sub[ry][widx], wbit);\n";
                    ss << "                        } else {\n";
                    ss << "                            int rx0 = clamp(int(floor(b_x0 - 1.5)) - fb_tile_x0, 0, 15) >> 3;\n";
                    ss << "                            int rx1 = clamp(int(ceil(b_x1 + 1.5)) - fb_tile_x0, 0, 15) >> 3;\n";
                    ss << "                            int ry0 = clamp(int(floor(b_y0 - 1.5)) - fb_tile_y0, 0, 15) >> 2;\n";
                    ss << "                            int ry1 = clamp(int(ceil(b_y1 + 1.5)) - fb_tile_y0, 0, 15) >> 2;\n";
                    ss << "                            for (int ry = ry0; ry <= ry1; ++ry)\n";
                    ss << "                                for (int rx = rx0; rx <= rx1; ++rx)\n";
                    ss << "                                    atomicOr(sm_fb_sub[(ry << 1) | rx][widx], wbit);\n";
                    ss << "                        }\n";
                    ss << "                    }\n";
                    ss << "                }\n";
                    ss << "                barrier();\n";
        ss << "                bool m4_d_changed = false;\n";
        // Wave 3D-1/3I: Quad-Synchronized Mode 4 + PF 2x MSAA (tid < 64) + 1-pass trivial gl_FragDepth + Coplanar 2-tri fast path!
        ss << "                if ((SM_M4_MSAA != 2u || tid < 64u) && (sm_fb_sub[fb_sub][0] | sm_fb_sub[fb_sub][1]) != 0u) {\n";
        const bool kNoM4QBatch = sm_config().m4_no_qbatch;
        const bool m4_quad_batch = (!fs_needs_quad_helpers || (!kNoM4QBatch && body.size() < 32000u));
        static const bool kPipeStatsGen = (sm_config().pipe_stats);
        if (kPipeStatsGen) {
            fprintf(stderr, "[SmPipeStats] FS_M4_GEN body=%zu qh=%d qbatch=%d bl=%d dw=%d st=%d\n",
                    body.size(), (int)fs_needs_quad_helpers, (int)m4_quad_batch,
                    (int)early_any_blend, (int)hints.depth_write_en, (int)hints.stencil_en);
        }
        if (!m4_quad_batch) {
            // Wave 3H-5C / 3I-5: Simultaneous 2-triangle tile-quad + Coplanar Parallelogram 1-Pass fast path (`_q2_planar`)!
            ss << "                vec2 fb_wmin = vec2(subgroupMin(qfx) - (SM_M4_MSAA == 2u ? 1.0 : 0.0), subgroupMin(qfy) - (SM_M4_MSAA == 2u ? 1.0 : 0.0));\n";
            ss << "                vec2 fb_wmax = vec2(subgroupMax(qfx), subgroupMax(qfy));\n";
            ss << "                bool _use_q2 = (SM_M4_MSAA != 2u && fb_cnt == 2u && sm_fb_sub[fb_sub][1] == 0u && sm_fb_sub[fb_sub][0] == 3u && (!SM_M4_DWRITE || sm_fs.depth_write == 0u) && !fb_eff_stn_rw);\n";
            ss << "                uint _q2_h = 0u, _q2_m = 0u;\n";
            ss << "                bool _q2_planar = false;\n";
            ss << "                if (_use_q2) {\n";
            ss << "                    for (uint _ti = 0u; _ti < 2u; ++_ti) {\n";
            ss << "                        vec4 bb = sm_fb_bb[_ti];\n";
            ss << "                        if (fb_px_en && qfx >= bb.x && qfx <= bb.z && qfy >= bb.y && qfy <= bb.w) {\n";
            ss << "                            uint tlm = sm_fb_tl[_ti];\n";
            ss << "                            precise float e0 = sm_kahan_edge(sm_fb_e0[_ti], qfx, qfy);\n";
            ss << "                            if (((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) {\n";
            ss << "                                precise float e1 = sm_kahan_edge(sm_fb_e1[_ti], qfx, qfy);\n";
            ss << "                                if (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) {\n";
            ss << "                                    precise float e2 = sm_kahan_edge(sm_fb_e2[_ti], qfx, qfy);\n";
            ss << "                                    if (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)) {\n";
            ss << "                                        bool _la = true;\n";
            ss << "                                        if (fb_dtest) {\n";
            ss << "                                            vec4 zi = sm_fb_zinv[_ti];\n";
            ss << "                                            precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
            ss << "                                            precise float fd = clamp(fma(l2, zi.z, fma(l1, zi.y, zi.x)), 0.0, 1.0);\n";
            ss << "                                            _la = sm_depth_cmp(fd, fb_ref_d, fb_dop);\n";
            ss << "                                        }\n";
            ss << "                                        if (_la) _q2_h |= (1u << _ti);\n";
            ss << "                                    }\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                    _q2_m = _q2_h;\n";
            ss << "                    _q2_m |= subgroupQuadSwapHorizontal(_q2_m);\n";
            ss << "                    _q2_m |= subgroupQuadSwapVertical(_q2_m);\n";
            const bool kQ2Planar = sm_config().q2_planar;
            bool can_check_q2_planar = (kQ2Planar && !reads_clip_dist && !reads_cull_dist &&
                                        !sm_body_uses_ident("sm_gl_PrimitiveID"));
            std::vector<std::pair<uint32_t, bool>> q2_used_locs; // (off, is_flat)
            if (can_check_q2_planar) {
                for (const auto& io : inputs) {
                    if (!sm_body_uses_ident(io.name)) continue;
                    if (io.basetype != SPVC_BASETYPE_FP32) { can_check_q2_planar = false; break; }
                    uint32_t elems = (io.array_size > 0) ? io.array_size : std::max(1u, io.columns);
                    for (uint32_t a = 0; a < elems; ++a) {
                        if (io.location + a >= SM_MAX_VARYINGS) { can_check_q2_planar = false; break; }
                        q2_used_locs.push_back({1u + io.location + a, io.is_flat});
                    }
                    if (!can_check_q2_planar) break;
                }
            }
            if (can_check_q2_planar) {
                ss << "                    if (SM_M4_MSAA == 0u && !subgroupAny(_q2_h == 3u) && subgroupAny(_q2_m == 3u)) {\n";
                ss << "                        uvec4 _i0 = sm_fb_idx[0], _i1 = sm_fb_idx[1];\n";
                ss << "                        vec4 _w0 = sm_fb_invw[0], _w1 = sm_fb_invw[1];\n";
                ss << "                        if (((_i0.w & 0x8FFF0000u) == (_i1.w & 0x8FFF0000u)) &&\n";
                ss << "                            _w0.x == _w0.y && _w0.x == _w0.z && _w0.x == _w1.x && _w0.x == _w1.y && _w0.x == _w1.z) {\n";
                ss << "                            SmTriSetup _t0 = sm_tris[sm_fb_chunk_tids[0]], _t1 = sm_tris[sm_fb_chunk_tids[1]];\n";
                ss << "                            vec3 _p0[3] = vec3[3](_t0.v0.xyz, _t0.v1.xyz, _t0.v2.xyz);\n";
                ss << "                            vec3 _p1[3] = vec3[3](_t1.v0.xyz, _t1.v1.xyz, _t1.v2.xyz);\n";
                ss << "                            uint _v0[3] = uint[3](_i0.x & 0x7FFFFFu, _i0.y & 0x7FFFFFu, _i0.z & 0x7FFFFFu);\n";
                ss << "                            uint _v1[3] = uint[3](_i1.x & 0x7FFFFFu, _i1.y & 0x7FFFFFu, _i1.z & 0x7FFFFFu);\n";
                ss << "                            uint _sh_cnt = 0u, _m0 = 0u, _m1 = 0u, _sA = 0u, _sB = 0u;\n";
                ss << "                            for (uint _a = 0u; _a < 3u; ++_a) {\n";
                ss << "                                for (uint _b = 0u; _b < 3u; ++_b) {\n";
                ss << "                                    if ((_m1 & (1u << _b)) == 0u && _p0[_a] == _p1[_b]) {\n";
                ss << "                                        if (_sh_cnt == 0u) _sA = _a; else if (_sh_cnt == 1u) _sB = _a;\n";
                ss << "                                        _sh_cnt++; _m0 |= (1u << _a); _m1 |= (1u << _b); break;\n";
                ss << "                                    }\n";
                ss << "                                }\n";
                ss << "                            }\n";
                ss << "                            if (_sh_cnt == 2u) {\n";
                ss << "                                uint _u0 = (_m0 == 3u) ? 2u : ((_m0 == 5u) ? 1u : 0u);\n";
                ss << "                                uint _u1 = (_m1 == 3u) ? 2u : ((_m1 == 5u) ? 1u : 0u);\n";
                ss << "                                vec3 _dp = (_p0[_u0] + _p1[_u1]) - (_p0[_sA] + _p0[_sB]);\n";
                ss << "                                if (abs(_dp.x) <= 1e-4 && abs(_dp.y) <= 1e-4 && abs(_dp.z) <= 1e-6) {\n";
                ss << "                                    bool _vok = true;\n";
                if (!q2_used_locs.empty()) {
                    ss << "                                    uint _st = sm_fs.vert_stride_vec4;\n";
                    ss << "                                    uint _bA = _v0[_sA] * _st, _bB = _v0[_sB] * _st, _bC = _v0[_u0] * _st, _bD = _v1[_u1] * _st;\n";
                    for (const auto& locp : q2_used_locs) {
                        uint32_t off = locp.first;
                        if (locp.second) {
                            ss << "                                    if (_vok && sm_clip_verts[_v0[0] * _st + " << off << "u] != sm_clip_verts[_v1[0] * _st + " << off << "u]) _vok = false;\n";
                        } else {
                            ss << "                                    if (_vok) {\n";
                            ss << "                                        vec4 _va = sm_clip_verts[_bA + " << off << "u], _vb = sm_clip_verts[_bB + " << off << "u];\n";
                            ss << "                                        vec4 _vc = sm_clip_verts[_bC + " << off << "u], _vd = sm_clip_verts[_bD + " << off << "u];\n";
                            ss << "                                        if (any(greaterThan(abs((_vc + _vd) - (_va + _vb)), vec4(1e-5) * max(vec4(1.0), abs(_va) + abs(_vb))))) _vok = false;\n";
                            ss << "                                    }\n";
                        }
                    }
                }
                ss << "                                    _q2_planar = _vok;\n";
                ss << "                                }\n";
                ss << "                            }\n";
                ss << "                        }\n";
                ss << "                    }\n";
            }
            ss << "                }\n";
            ss << "                uint fb_ph = 0u;\n";
            ss << "                uint fb_msk = _use_q2 ? 0u : sm_fb_sub[fb_sub][0];\n";
            ss << "                while (true) {\n";
            ss << "                    uint bk = 0u;\n";
            ss << "                    bool lane_active = false;\n";
            ss << "                    bool do_shade = false;\n";
            ss << "                    if (_use_q2) {\n";
            ss << "                        if (!subgroupAny(_q2_m != 0u)) break;\n";
            ss << "                        if (_q2_m != 0u) {\n";
            ss << "                            if (_q2_planar) {\n";
            ss << "                                bk = ((_q2_h & 1u) != 0u) ? 0u : (((_q2_h & 2u) != 0u) ? 1u : (((_q2_m & 1u) != 0u) ? 0u : 1u));\n";
            ss << "                                lane_active = (_q2_h != 0u);\n";
            ss << "                                _q2_m = 0u;\n";
            ss << "                                do_shade = true;\n";
            ss << "                            } else {\n";
            ss << "                                bk = ((_q2_m & 1u) != 0u) ? 0u : 1u;\n";
            ss << "                                _q2_m &= ~(1u << bk);\n";
            ss << "                                lane_active = ((_q2_h & (1u << bk)) != 0u);\n";
            ss << "                                do_shade = true;\n";
            ss << "                            }\n";
            ss << "                        }\n";
            ss << "                    } else {\n";
            ss << "                        if (fb_msk == 0u && fb_ph == 0u) { fb_ph = 1u; fb_msk = sm_fb_sub[fb_sub][1]; }\n";
            ss << "                        if (fb_msk == 0u) break;\n";
            ss << "                        bk = (fb_ph << 5u) + uint(findLSB(fb_msk));\n";
            ss << "                        fb_msk &= (fb_msk - 1u);\n";
            ss << "                        vec4 bb = sm_fb_bb[bk];\n";
            ss << "                        if (fb_wmax.x < bb.x || fb_wmin.x > bb.z || fb_wmax.y < bb.y || fb_wmin.y > bb.w) continue;\n";
            ss << "                        if (fb_hiz_en) {\n";
            ss << "                            vec2 zmm = sm_fb_zmm[bk];\n";
            ss << "                            if (fb_dop == 1u) { if (zmm.x >= fb_w_zmax) continue; }\n";
            ss << "                            else if (fb_dop == 3u) { if (zmm.x > fb_w_zmax) continue; }\n";
            ss << "                            else if (fb_dop == 4u) { if (zmm.y <= fb_w_zmin) continue; }\n";
            ss << "                            else if (fb_dop == 6u) { if (zmm.y < fb_w_zmin) continue; }\n";
            ss << "                            else if (fb_dop == 2u) { if (zmm.y < fb_w_zmin || zmm.x > fb_w_zmax) continue; }\n";
            ss << "                        }\n";
            ss << "                        sm_pf_mask = 0u;\n";
            ss << "                        if (fb_px_en && qfx >= bb.x && qfx <= bb.z && qfy >= bb.y && qfy <= bb.w) {\n";
            ss << "                            uint tlm = sm_fb_tl[bk];\n";
            ss << "                            precise float e0 = sm_kahan_edge(sm_fb_e0[bk], qfx, qfy);\n";
            ss << "                            if (((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) {\n";
            ss << "                                precise float e1 = sm_kahan_edge(sm_fb_e1[bk], qfx, qfy);\n";
            ss << "                                if (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) {\n";
            ss << "                                    precise float e2 = sm_kahan_edge(sm_fb_e2[bk], qfx, qfy);\n";
            ss << "                                    if (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)) {\n";
            ss << "                                        bool _h0 = true;\n";
            ss << "                                        if (fb_dtest && !fb_eff_stn_rw) {\n";
            ss << "                                            vec4 zi = sm_fb_zinv[bk];\n";
            ss << "                                            precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
            ss << "                                            precise float fd = clamp(fma(l2, zi.z, fma(l1, zi.y, zi.x)), 0.0, 1.0);\n";
            ss << "                                            _h0 = sm_depth_cmp(fd, fb_ref_d, fb_dop);\n";
            ss << "                                        }\n";
            ss << "                                        if (_h0) sm_pf_mask |= 1u;\n";
            ss << "                                    }\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                        }\n";
            ss << "                        if (SM_M4_MSAA == 2u && fb_px_en1 && (qfx - 1.0) >= bb.x && (qfx - 1.0) <= bb.z && (qfy - 1.0) >= bb.y && (qfy - 1.0) <= bb.w) {\n";
            ss << "                            uint tlm = sm_fb_tl[bk];\n";
            ss << "                            precise float e0 = sm_kahan_edge(sm_fb_e0[bk], qfx - 1.0, qfy - 1.0);\n";
            ss << "                            if (((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) {\n";
            ss << "                                precise float e1 = sm_kahan_edge(sm_fb_e1[bk], qfx - 1.0, qfy - 1.0);\n";
            ss << "                                if (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) {\n";
            ss << "                                    precise float e2 = sm_kahan_edge(sm_fb_e2[bk], qfx - 1.0, qfy - 1.0);\n";
            ss << "                                    if (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)) {\n";
            ss << "                                        bool _h1 = true;\n";
            ss << "                                        if (fb_dtest && !fb_eff_stn_rw) {\n";
            ss << "                                            vec4 zi = sm_fb_zinv[bk];\n";
            ss << "                                            precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
            ss << "                                            precise float fd = clamp(fma(l2, zi.z, fma(l1, zi.y, zi.x)), 0.0, 1.0);\n";
            ss << "                                            _h1 = sm_depth_cmp(fd, fb_ref_d1, fb_dop);\n";
            ss << "                                        }\n";
            ss << "                                        if (_h1) sm_pf_mask |= 2u;\n";
            ss << "                                    }\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                        }\n";
            ss << "                        lane_active = (sm_pf_mask != 0u);\n";
            ss << "                        if (!subgroupAny(lane_active)) continue;\n";
            ss << "                        uint _ql4 = lane_active ? 1u : 0u;\n";
            ss << "                        _ql4 |= subgroupQuadSwapHorizontal(_ql4);\n";
            ss << "                        _ql4 |= subgroupQuadSwapVertical(_ql4);\n";
            ss << "                        do_shade = (_ql4 != 0u);\n";
            ss << "                    }\n";
            ss << "                    if (do_shade) {\n";
            ss << "                        sm_gl_HelperInvocation = !lane_active;\n";
            ss << "                        sm_gl_SampleMask[0] = 1;\n";
            ss << "                        sm_px_kept = false;\n";
            emit_shade_body("bk", false, false, false, true);
            ss << "                        if (SM_M4_MSAA != 2u && SM_M4_DWRITE && sm_px_kept && sm_fs.depth_write != 0u) {\n";
            ss << "                            fb_ref_d = clamp(sm_gl_FragDepth, 0.0, 1.0);\n";
            ss << "                            m4_d_changed = true;\n";
            ss << "                            if (fb_db_en) fb_px_en = fb_px_en && (fb_ref_d >= sm_fs.depth_bounds.x && fb_ref_d <= sm_fs.depth_bounds.y);\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                }\n";
        } else {
        if (trivial_fdepth_io) {
            // Wave 3I-6: Single-Pass Direct Depth + Live Warp Vertex-MinMax Hi-Z (zero m4_hmask, zero double edge eval!)
            ss << "                if (fb_depth_only_comm && SM_M4_MSAA == 0u) {\n";
            ss << "                    vec2 fb_wmin = vec2(subgroupMin(qfx), subgroupMin(qfy));\n";
            ss << "                    vec2 fb_wmax = vec2(subgroupMax(qfx), subgroupMax(qfy));\n";
            ss << "                    for (uint fb_ph = 0u; fb_ph < 2u; ++fb_ph) {\n";
            ss << "                        uint fb_msk = sm_fb_sub[fb_sub][fb_ph];\n";
            ss << "                        uint fb_kb = fb_ph << 5u;\n";
            ss << "                        while (fb_msk != 0u) {\n";
            ss << "                            uint bk = fb_kb + uint(findLSB(fb_msk));\n";
            ss << "                            fb_msk &= (fb_msk - 1u);\n";
            ss << "                            vec4 bb = sm_fb_bb[bk];\n";
            ss << "                            if (fb_wmax.x < bb.x || fb_wmin.x > bb.z || fb_wmax.y < bb.y || fb_wmin.y > bb.w) continue;\n";
            ss << "                            if (fb_hiz_en) {\n";
            ss << "                                vec2 zmm = sm_fb_zmm[bk];\n";
            ss << "                                if (fb_dop == 1u) { if (zmm.x >= fb_w_zmax) continue; }\n";
            ss << "                                else if (fb_dop == 3u) { if (zmm.x > fb_w_zmax) continue; }\n";
            ss << "                                else if (fb_dop == 4u) { if (zmm.y <= fb_w_zmin) continue; }\n";
            ss << "                                else if (fb_dop == 6u) { if (zmm.y < fb_w_zmin) continue; }\n";
            ss << "                                else if (fb_dop == 2u) { if (zmm.y < fb_w_zmin || zmm.x > fb_w_zmax) continue; }\n";
            ss << "                            }\n";
            ss << "                            bool _upd = false;\n";
            ss << "                            if (fb_px_en && qfx >= bb.x && qfx <= bb.z && qfy >= bb.y && qfy <= bb.w) {\n";
            ss << "                                uint tlm = sm_fb_tl[bk];\n";
            ss << "                                precise float e0 = sm_kahan_edge(sm_fb_e0[bk], qfx, qfy);\n";
            ss << "                                if (((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) {\n";
            ss << "                                    precise float e1 = sm_kahan_edge(sm_fb_e1[bk], qfx, qfy);\n";
            ss << "                                    if (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) {\n";
            ss << "                                        precise float e2 = sm_kahan_edge(sm_fb_e2[bk], qfx, qfy);\n";
            ss << "                                        if (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)) {\n";
            ss << "                                            vec4 zi = sm_fb_zinv[bk];\n";
            ss << "                                            precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
            if (tf_nopersp) {
                ss << "                                            float fd = clamp(zi.x + zi.y * l1 + zi.z * l2, 0.0, 1.0);\n";
            } else {
                ss << "                                            vec4 iw = sm_fb_invw[bk];\n";
                ss << "                                            float b1, b2;\n";
                ss << "                                            if (iw.x == iw.y && iw.x == iw.z) { b1 = l1; b2 = l2; }\n";
                ss << "                                            else {\n";
                ss << "                                                float w0 = l0 * iw.x, w1 = l1 * iw.y, w2 = l2 * iw.z;\n";
                ss << "                                                float ws = w0 + w1 + w2;\n";
                ss << "                                                if (ws > 1e-7) { float iws = 1.0 / ws; b1 = w1 * iws; b2 = w2 * iws; }\n";
                ss << "                                                else           { b1 = l1; b2 = l2; }\n";
                ss << "                                            }\n";
                ss << "                                            float fd = clamp(zi.x + zi.y * b1 + zi.z * b2, 0.0, 1.0);\n";
            }
            ss << "                                            bool dkeep = (!fb_dtest) || sm_depth_cmp(fd, fb_ref_d, fb_dop);\n";
            ss << "                                            if (dkeep) {\n";
            ss << "                                                sm_occ_cnt += 1u;\n";
            ss << "                                                if (SM_M4_DWRITE && sm_fs.depth_write != 0u) {\n";
            ss << "                                                    fb_ref_d = fd; fb_depth_dirty = true; m4_d_changed = true; _upd = true;\n";
            ss << "                                                    if (fb_db_en) fb_px_en = fb_px_en && (fb_ref_d >= sm_fs.depth_bounds.x && fb_ref_d <= sm_fs.depth_bounds.y);\n";
            ss << "                                                }\n";
            ss << "                                            }\n";
            ss << "                                        }\n";
            ss << "                                    }\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                            if (fb_hiz_mono && subgroupAny(_upd)) {\n";
            ss << "                                fb_w_zmin = subgroupMin(fb_px_en ? fb_ref_d : 1e30);\n";
            ss << "                                fb_w_zmax = subgroupMax(fb_px_en ? fb_ref_d : -1e30);\n";
            ss << "                            }\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                } else {\n";
        }
        ss << "                uvec2 m4_hmask  = uvec2(0u);\n";
        ss << "                uvec2 m4_hmask1 = uvec2(0u);\n";
        ss << "                bool m4_p1_dtest = SM_M4_DTEST && fb_dtest && !fb_eff_stn_rw && (!SM_M4_DWRITE || sm_fs.depth_write == 0u || fb_dop == 1u || fb_dop == 3u || fb_dop == 4u || fb_dop == 6u);\n";
        ss << "                bool m4_p2_dtest = SM_M4_DTEST && SM_M4_DWRITE && fb_dtest && !fb_eff_stn_rw && (sm_fs.depth_write != 0u);\n";
        ss << "                {\n";
        ss << "                vec2 fb_wmin = vec2(subgroupMin(qfx) - (SM_M4_MSAA == 2u ? 1.0 : 0.0), subgroupMin(qfy) - (SM_M4_MSAA == 2u ? 1.0 : 0.0));\n";
        ss << "                vec2 fb_wmax = vec2(subgroupMax(qfx), subgroupMax(qfy));\n";
        ss << "                for (uint fb_ph = 0u; fb_ph < 2u; ++fb_ph) {\n";
        ss << "                    uint fb_msk = sm_fb_sub[fb_sub][fb_ph];\n";
        ss << "                    uint fb_kb = fb_ph << 5u;\n";
        ss << "                    while (fb_msk != 0u) {\n";
        ss << "                        uint bk = fb_kb + uint(findLSB(fb_msk));\n";
        ss << "                        fb_msk &= (fb_msk - 1u);\n";
        ss << "                        vec4 bb = sm_fb_bb[bk];\n";
        ss << "                        if (fb_wmax.x < bb.x || fb_wmin.x > bb.z || fb_wmax.y < bb.y || fb_wmin.y > bb.w) continue;\n";
        ss << "                        if (fb_hiz_en) {\n";
        ss << "                            vec2 zmm = sm_fb_zmm[bk];\n";
        ss << "                            if (fb_dop == 1u) { if (zmm.x >= fb_w_zmax) continue; }\n";
        ss << "                            else if (fb_dop == 3u) { if (zmm.x > fb_w_zmax) continue; }\n";
        ss << "                            else if (fb_dop == 4u) { if (zmm.y <= fb_w_zmin) continue; }\n";
        ss << "                            else if (fb_dop == 6u) { if (zmm.y < fb_w_zmin) continue; }\n";
        ss << "                            else if (fb_dop == 2u) { if (zmm.y < fb_w_zmin || zmm.x > fb_w_zmax) continue; }\n";
        ss << "                        }\n";
        ss << "                        if (fb_px_en && qfx >= bb.x && qfx <= bb.z && qfy >= bb.y && qfy <= bb.w) {\n";
        ss << "                            uint tlm = sm_fb_tl[bk];\n";
        ss << "                            precise float e0 = sm_kahan_edge(sm_fb_e0[bk], qfx, qfy);\n";
        ss << "                            if (((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) {\n";
        ss << "                                precise float e1 = sm_kahan_edge(sm_fb_e1[bk], qfx, qfy);\n";
        ss << "                                if (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) {\n";
        ss << "                                    precise float e2 = sm_kahan_edge(sm_fb_e2[bk], qfx, qfy);\n";
        ss << "                                    if (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)) {\n";
        ss << "                                        bool m4_ok = true;\n";
        ss << "                                        if (m4_p1_dtest) {\n";
        ss << "                                            vec4 zi = sm_fb_zinv[bk];\n";
        ss << "                                            precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
        ss << "                                            precise float fd = clamp(fma(l2, zi.z, fma(l1, zi.y, zi.x)), 0.0, 1.0);\n";
        ss << "                                            m4_ok = sm_depth_cmp(fd, fb_ref_d, fb_dop);\n";
        ss << "                                        }\n";
        ss << "                                        if (m4_ok) {\n";
        ss << "                                            if (bk < 32u) m4_hmask.x |= (1u << bk);\n";
        ss << "                                            else          m4_hmask.y |= (1u << (bk - 32u));\n";
        ss << "                                        }\n";
        ss << "                                    }\n";
        ss << "                                }\n";
        ss << "                            }\n";
        ss << "                        }\n";
        ss << "                        if (SM_M4_MSAA == 2u && fb_px_en1 && (qfx - 1.0) >= bb.x && (qfx - 1.0) <= bb.z && (qfy - 1.0) >= bb.y && (qfy - 1.0) <= bb.w) {\n";
        ss << "                            uint tlm = sm_fb_tl[bk];\n";
        ss << "                            precise float e0 = sm_kahan_edge(sm_fb_e0[bk], qfx - 1.0, qfy - 1.0);\n";
        ss << "                            if (((tlm & 1u) != 0u) ? (e0 >= 0.0) : (e0 > 0.0)) {\n";
        ss << "                                precise float e1 = sm_kahan_edge(sm_fb_e1[bk], qfx - 1.0, qfy - 1.0);\n";
        ss << "                                if (((tlm & 2u) != 0u) ? (e1 >= 0.0) : (e1 > 0.0)) {\n";
        ss << "                                    precise float e2 = sm_kahan_edge(sm_fb_e2[bk], qfx - 1.0, qfy - 1.0);\n";
        ss << "                                    if (((tlm & 4u) != 0u) ? (e2 >= 0.0) : (e2 > 0.0)) {\n";
        ss << "                                        bool m4_ok1 = true;\n";
        ss << "                                        if (m4_p1_dtest) {\n";
        ss << "                                            vec4 zi = sm_fb_zinv[bk];\n";
        ss << "                                            precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
        ss << "                                            precise float fd = clamp(fma(l2, zi.z, fma(l1, zi.y, zi.x)), 0.0, 1.0);\n";
        ss << "                                            m4_ok1 = sm_depth_cmp(fd, fb_ref_d1, fb_dop);\n";
        ss << "                                        }\n";
        ss << "                                        if (m4_ok1) {\n";
        ss << "                                            if (bk < 32u) m4_hmask1.x |= (1u << bk);\n";
        ss << "                                            else          m4_hmask1.y |= (1u << (bk - 32u));\n";
        ss << "                                        }\n";
        ss << "                                    }\n";
        ss << "                                }\n";
        ss << "                            }\n";
        ss << "                        }\n";
        ss << "                    }\n";
        ss << "                }\n";
        ss << "                }\n";
        if (fs_needs_quad_helpers) {
            // Wave 2B-3D / 3D-1 / 3I: Quad-Synchronized q_mask Lockstep Mode 4 + PF 2x MSAA!
            ss << "                uvec2 m4_qmask = (SM_M4_MSAA == 2u) ? (m4_hmask | m4_hmask1) : m4_hmask;\n";
            ss << "                m4_qmask.x |= subgroupQuadSwapHorizontal(m4_qmask.x);\n";
            ss << "                m4_qmask.x |= subgroupQuadSwapVertical(m4_qmask.x);\n";
            ss << "                m4_qmask.y |= subgroupQuadSwapHorizontal(m4_qmask.y);\n";
            ss << "                m4_qmask.y |= subgroupQuadSwapVertical(m4_qmask.y);\n";
            ss << "                while (subgroupAny((m4_qmask.x | m4_qmask.y) != 0u)) {\n";
            ss << "                    bool quad_has = ((m4_qmask.x | m4_qmask.y) != 0u);\n";
            ss << "                    uint eff_tri = 0u;\n";
            ss << "                    bool lane_active = false;\n";
            ss << "                    sm_pf_mask = 0u;\n";
            ss << "                    if (quad_has) {\n";
            ss << "                        eff_tri = (m4_qmask.x != 0u) ? uint(findLSB(m4_qmask.x)) : (32u + uint(findLSB(m4_qmask.y)));\n";
            ss << "                        if (eff_tri < 32u) {\n";
            ss << "                            uint _mb = 1u << eff_tri;\n";
            ss << "                            m4_qmask.x &= ~_mb;\n";
            ss << "                            if (((m4_hmask.x & _mb) != 0u) && fb_px_en) sm_pf_mask |= 1u;\n";
            ss << "                            if (SM_M4_MSAA == 2u && ((m4_hmask1.x & _mb) != 0u) && fb_px_en1) sm_pf_mask |= 2u;\n";
            ss << "                        } else {\n";
            ss << "                            uint _mb = 1u << (eff_tri - 32u);\n";
            ss << "                            m4_qmask.y &= ~_mb;\n";
            ss << "                            if (((m4_hmask.y & _mb) != 0u) && fb_px_en) sm_pf_mask |= 1u;\n";
            ss << "                            if (SM_M4_MSAA == 2u && ((m4_hmask1.y & _mb) != 0u) && fb_px_en1) sm_pf_mask |= 2u;\n";
            ss << "                        }\n";
            ss << "                        if (sm_pf_mask != 0u && m4_p2_dtest && (!m4_p1_dtest || m4_d_changed)) {\n";
            ss << "                            vec2 zmm = sm_fb_zmm[eff_tri];\n";
            ss << "                            if ((sm_pf_mask & 1u) != 0u) {\n";
            ss << "                                bool zpass = !fb_hiz_en ||\n";
            ss << "                                    !((fb_dop == 1u && zmm.x >= fb_ref_d) || (fb_dop == 3u && zmm.x > fb_ref_d) ||\n";
            ss << "                                      (fb_dop == 4u && zmm.y <= fb_ref_d) || (fb_dop == 6u && zmm.y < fb_ref_d));\n";
            ss << "                                if (zpass) {\n";
            ss << "                                    vec4 zi = sm_fb_zinv[eff_tri];\n";
            ss << "                                    precise float e0 = sm_kahan_edge(sm_fb_e0[eff_tri], qfx, qfy);\n";
            ss << "                                    precise float e1 = sm_kahan_edge(sm_fb_e1[eff_tri], qfx, qfy);\n";
            ss << "                                    precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
            ss << "                                    precise float fd = clamp(fma(l2, zi.z, fma(l1, zi.y, zi.x)), 0.0, 1.0);\n";
            ss << "                                    if (!sm_depth_cmp(fd, fb_ref_d, fb_dop)) sm_pf_mask &= ~1u;\n";
            ss << "                                } else { sm_pf_mask &= ~1u; }\n";
            ss << "                            }\n";
            ss << "                            if (SM_M4_MSAA == 2u && (sm_pf_mask & 2u) != 0u) {\n";
            ss << "                                bool zpass1 = !fb_hiz_en ||\n";
            ss << "                                    !((fb_dop == 1u && zmm.x >= fb_ref_d1) || (fb_dop == 3u && zmm.x > fb_ref_d1) ||\n";
            ss << "                                      (fb_dop == 4u && zmm.y <= fb_ref_d1) || (fb_dop == 6u && zmm.y < fb_ref_d1));\n";
            ss << "                                if (zpass1) {\n";
            ss << "                                    vec4 zi = sm_fb_zinv[eff_tri];\n";
            ss << "                                    precise float e0 = sm_kahan_edge(sm_fb_e0[eff_tri], qfx - 1.0, qfy - 1.0);\n";
            ss << "                                    precise float e1 = sm_kahan_edge(sm_fb_e1[eff_tri], qfx - 1.0, qfy - 1.0);\n";
            ss << "                                    precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
            ss << "                                    precise float fd = clamp(fma(l2, zi.z, fma(l1, zi.y, zi.x)), 0.0, 1.0);\n";
            ss << "                                    if (!sm_depth_cmp(fd, fb_ref_d1, fb_dop)) sm_pf_mask &= ~2u;\n";
            ss << "                                } else { sm_pf_mask &= ~2u; }\n";
            ss << "                            }\n";
            ss << "                        }\n";
            ss << "                        lane_active = (sm_pf_mask != 0u);\n";
            ss << "                        if (m4_p2_dtest || fb_db_en) {\n";
            ss << "                            uint _ql4 = lane_active ? 1u : 0u;\n";
            ss << "                            _ql4 |= subgroupQuadSwapHorizontal(_ql4);\n";
            ss << "                            _ql4 |= subgroupQuadSwapVertical(_ql4);\n";
            ss << "                            quad_has = (_ql4 != 0u);\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                    if (quad_has) {\n";
            ss << "                        sm_gl_HelperInvocation = !lane_active;\n";
            ss << "                        sm_gl_SampleMask[0] = 1;\n";
            ss << "                        sm_px_kept = false;\n";
            emit_shade_body("eff_tri", false, false, false, true);
            ss << "                        if (SM_M4_MSAA != 2u && SM_M4_DWRITE && sm_px_kept && sm_fs.depth_write != 0u) {\n";
            ss << "                            fb_ref_d = clamp(sm_gl_FragDepth, 0.0, 1.0);\n";
            ss << "                            m4_d_changed = true;\n";
            ss << "                            if (fb_db_en) fb_px_en = fb_px_en && (fb_ref_d >= sm_fs.depth_bounds.x && fb_ref_d <= sm_fs.depth_bounds.y);\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                }\n";
        } else {
            ss << "                uvec2 m4_um = (SM_M4_MSAA == 2u) ? (m4_hmask | m4_hmask1) : m4_hmask;\n";
            ss << "                while (subgroupAny((m4_um.x | m4_um.y) != 0u)) {\n";
            ss << "                    uint my_bk = 0xFFFFFFFFu;\n";
            ss << "                    sm_pf_mask = 0u;\n";
            ss << "                    if (m4_p2_dtest && (!m4_p1_dtest || m4_d_changed)) {\n";
            ss << "                        while ((m4_um.x | m4_um.y) != 0u) {\n";
            ss << "                            uint cand = (m4_um.x != 0u) ? uint(findLSB(m4_um.x)) : (32u + uint(findLSB(m4_um.y)));\n";
            ss << "                            uint _cb = (cand < 32u) ? (1u << cand) : (1u << (cand - 32u));\n";
            ss << "                            uint _sm = 0u;\n";
            ss << "                            if (cand < 32u) {\n";
            ss << "                                m4_um.x &= ~_cb;\n";
            ss << "                                if (((m4_hmask.x & _cb) != 0u) && fb_px_en) _sm |= 1u;\n";
            ss << "                                if (SM_M4_MSAA == 2u && ((m4_hmask1.x & _cb) != 0u) && fb_px_en1) _sm |= 2u;\n";
            ss << "                            } else {\n";
            ss << "                                m4_um.y &= ~_cb;\n";
            ss << "                                if (((m4_hmask.y & _cb) != 0u) && fb_px_en) _sm |= 1u;\n";
            ss << "                                if (SM_M4_MSAA == 2u && ((m4_hmask1.y & _cb) != 0u) && fb_px_en1) _sm |= 2u;\n";
            ss << "                            }\n";
            ss << "                            if (_sm == 0u) continue;\n";
            ss << "                            vec2 zmm = sm_fb_zmm[cand];\n";
            ss << "                            vec4 zi = sm_fb_zinv[cand];\n";
            ss << "                            if ((_sm & 1u) != 0u) {\n";
            ss << "                                if (fb_hiz_en && ((fb_dop == 1u && zmm.x >= fb_ref_d) || (fb_dop == 3u && zmm.x > fb_ref_d) ||\n";
            ss << "                                                  (fb_dop == 4u && zmm.y <= fb_ref_d) || (fb_dop == 6u && zmm.y < fb_ref_d))) _sm &= ~1u;\n";
            ss << "                                else {\n";
            ss << "                                    precise float e0 = sm_kahan_edge(sm_fb_e0[cand], qfx, qfy);\n";
            ss << "                                    precise float e1 = sm_kahan_edge(sm_fb_e1[cand], qfx, qfy);\n";
            ss << "                                    precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
            ss << "                                    precise float fd = clamp(fma(l2, zi.z, fma(l1, zi.y, zi.x)), 0.0, 1.0);\n";
            ss << "                                    if (!sm_depth_cmp(fd, fb_ref_d, fb_dop)) _sm &= ~1u;\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                            if (SM_M4_MSAA == 2u && (_sm & 2u) != 0u) {\n";
            ss << "                                if (fb_hiz_en && ((fb_dop == 1u && zmm.x >= fb_ref_d1) || (fb_dop == 3u && zmm.x > fb_ref_d1) ||\n";
            ss << "                                                  (fb_dop == 4u && zmm.y <= fb_ref_d1) || (fb_dop == 6u && zmm.y < fb_ref_d1))) _sm &= ~2u;\n";
            ss << "                                else {\n";
            ss << "                                    precise float e0 = sm_kahan_edge(sm_fb_e0[cand], qfx - 1.0, qfy - 1.0);\n";
            ss << "                                    precise float e1 = sm_kahan_edge(sm_fb_e1[cand], qfx - 1.0, qfy - 1.0);\n";
            ss << "                                    precise float l0 = e0 * zi.w, l1 = e1 * zi.w, l2 = (1.0 - l0) - l1;\n";
            ss << "                                    precise float fd = clamp(fma(l2, zi.z, fma(l1, zi.y, zi.x)), 0.0, 1.0);\n";
            ss << "                                    if (!sm_depth_cmp(fd, fb_ref_d1, fb_dop)) _sm &= ~2u;\n";
            ss << "                                }\n";
            ss << "                            }\n";
            ss << "                            if (_sm != 0u) { my_bk = cand; sm_pf_mask = _sm; break; }\n";
            ss << "                        }\n";
            ss << "                    } else if ((m4_um.x | m4_um.y) != 0u) {\n";
            ss << "                        if (!fb_px_en && !fb_px_en1) { m4_um = uvec2(0u); } else {\n";
            ss << "                            my_bk = (m4_um.x != 0u) ? uint(findLSB(m4_um.x)) : (32u + uint(findLSB(m4_um.y)));\n";
            ss << "                            if (my_bk < 32u) {\n";
            ss << "                                uint _cb = 1u << my_bk; m4_um.x &= ~_cb;\n";
            ss << "                                if (((m4_hmask.x & _cb) != 0u) && fb_px_en) sm_pf_mask |= 1u;\n";
            ss << "                                if (SM_M4_MSAA == 2u && ((m4_hmask1.x & _cb) != 0u) && fb_px_en1) sm_pf_mask |= 2u;\n";
            ss << "                            } else {\n";
            ss << "                                uint _cb = 1u << (my_bk - 32u); m4_um.y &= ~_cb;\n";
            ss << "                                if (((m4_hmask.y & _cb) != 0u) && fb_px_en) sm_pf_mask |= 1u;\n";
            ss << "                                if (SM_M4_MSAA == 2u && ((m4_hmask1.y & _cb) != 0u) && fb_px_en1) sm_pf_mask |= 2u;\n";
            ss << "                            }\n";
            ss << "                            if (sm_pf_mask == 0u) my_bk = 0xFFFFFFFFu;\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                    if (!subgroupAny(my_bk != 0xFFFFFFFFu)) break;\n";
            ss << "                    bool lane_active = (my_bk != 0xFFFFFFFFu);\n";
            ss << "                    if (lane_active) {\n";
            ss << "                        uint eff_tri = my_bk;\n";
            ss << "                        sm_gl_HelperInvocation = false;\n";
            ss << "                        sm_gl_SampleMask[0] = 1;\n";
            ss << "                        sm_px_kept = false;\n";
            emit_shade_body("eff_tri", false, false, false, true);
            ss << "                        if (SM_M4_MSAA != 2u && SM_M4_DWRITE && sm_px_kept && sm_fs.depth_write != 0u) {\n";
            ss << "                            fb_ref_d = clamp(sm_gl_FragDepth, 0.0, 1.0);\n";
            ss << "                            m4_d_changed = true;\n";
            ss << "                            if (fb_db_en) fb_px_en = fb_px_en && (fb_ref_d >= sm_fs.depth_bounds.x && fb_ref_d <= sm_fs.depth_bounds.y);\n";
            ss << "                        }\n";
            ss << "                    }\n";
            ss << "                }\n";
        }
        if (trivial_fdepth_io) {
            ss << "                }\n";
        }
        }
        ss << "                }\n";
        ss << "                if (SM_M4_DWRITE && fb_hiz_mono && sm_fs.depth_write != 0u && ((fb_base + fb_base_step < fb_win_n) || (fb_multi_win && fb_split_hi < fb_win_max))) {\n";
        ss << "                    bool _wd_chg = subgroupAny(m4_d_changed);\n";
        ss << "                    if (_wd_chg) {\n";
        ss << "                        float _dmn = fb_px_en ? fb_ref_d : 1e30;\n";
        ss << "                        float _dmx = fb_px_en ? fb_ref_d : -1e30;\n";
        ss << "                        if (SM_M4_MSAA == 2u && fb_px_en1) { _dmn = min(_dmn, fb_ref_d1); _dmx = max(_dmx, fb_ref_d1); }\n";
        ss << "                        fb_w_zmin = subgroupMin(_dmn);\n";
        ss << "                        fb_w_zmax = subgroupMax(_dmx);\n";
        ss << "                        if (subgroupElect()) { sm_fb_wzmin[gl_SubgroupID] = fb_w_zmin; sm_fb_wzmax[gl_SubgroupID] = fb_w_zmax; }\n";
        ss << "                    }\n";
        ss << "                    if (subgroupElect()) sm_fb_sub[gl_SubgroupID][0] = _wd_chg ? 1u : 0u;\n";
        ss << "                    barrier();\n";
        ss << "                    uint _any_dc = 0u; for (uint _w = 0u; _w < gl_NumSubgroups; ++_w) _any_dc |= sm_fb_sub[_w][0];\n";
        ss << "                    if (_any_dc != 0u) {\n";
        ss << "                        if (tid == 0u) {\n";
        ss << "                            float mn = 1e30, mx = -1e30;\n";
        ss << "                            for (uint w = 0u; w < gl_NumSubgroups; ++w) { mn = min(mn, sm_fb_wzmin[w]); mx = max(mx, sm_fb_wzmax[w]); }\n";
        ss << "                            sm_fb_tzmin = mn; sm_fb_tzmax = mx;\n";
        ss << "                        }\n";
        ss << "                        barrier();\n";
        ss << "                    }\n";
        ss << "                } else if (fb_base + fb_base_step < fb_win_n) {\n";
        ss << "                    barrier();\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "            if (fb_multi_win && fb_split_hi < fb_win_max) {\n";
        ss << "                fb_win_lo = fb_split_hi + 1u;\n";
        ss << "                barrier();\n";
        ss << "            } else {\n";
        ss << "                fb_win_done = true;\n";
        ss << "            }\n";
        ss << "        }\n";
        if (!fs_has_side_effects && hints.depth_write_en) {
            ss << "        if (SM_M4_DWRITE && (!SM_M4_STENCIL || fb_yslice) && fb_depth_dirty && sm_fs.depth_write != 0u) {\n";
            ss << "            uint sm_zu = floatBitsToUint(fb_ref_d);\n";
            ss << "            if (fb_yslice) {\n";
            ss << "                uint ldop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
            ss << "                if (ldop == 4u || ldop == 6u) atomicMax(sm_depth_px[pidx], sm_zu);\n";
            ss << "                else                          atomicMin(sm_depth_px[pidx], sm_zu);\n";
            ss << "            } else {\n";
            ss << "                sm_depth_px[pidx] = sm_zu;\n";
            ss << "            }\n";
            ss << "        }\n";
            ss << "        if (SM_M4_MSAA == 2u && SM_M4_DWRITE && (!SM_M4_STENCIL || fb_yslice) && fb_depth_dirty1 && sm_fs.depth_write != 0u) {\n";
            ss << "            uint sm_zu1 = floatBitsToUint(fb_ref_d1);\n";
            ss << "            if (fb_yslice) {\n";
            ss << "                uint ldop = (sm_fs.extra_cfg >> 6u) & 7u;\n";
            ss << "                if (ldop == 4u || ldop == 6u) atomicMax(sm_depth_px[pidx + 1u], sm_zu1);\n";
            ss << "                else                          atomicMin(sm_depth_px[pidx + 1u], sm_zu1);\n";
            ss << "            } else {\n";
            ss << "                sm_depth_px[pidx + 1u] = sm_zu1;\n";
            ss << "            }\n";
            ss << "        }\n";
        }
        ss << "        if (fb_yslice) {\n";
        ss << "            barrier();\n";
        ss << "            if (tid == 0u && sm_tile_id < 32u) {\n";
        ss << "                if (atomicAdd(sm_disp_cmds[4864u + sm_tile_id], 1u) + 1u == gl_NumWorkGroups.y) {\n";
        ss << "                    SmFbU32RW _tc_y = SmFbU32RW(packUint2x32(uvec2(sm_fs.qv_vb0_lo, sm_fs.qv_vb0_hi)));\n";
        ss << "                    _tc_y.w[sm_tile_id] = 0u;\n";
        ss << "                    _tc_y.w[sm_fs.qv_vb1_stride + 8u + sm_tile_id] = 0u;\n";
        ss << "                    sm_disp_cmds[4864u + sm_tile_id] = 0u;\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "        }\n";
        for (int rti : bacc_rts) {
            std::string buf = "sm_col" + std::to_string(rti);
            auto u4 = [&](const char* f) -> std::string {
                return std::string("sm_fs.") + f + "[" + std::to_string(rti >> 2) + "u]." + "xyzw"[rti & 3];
            };
            int kfc = hints.rt_fmt[rti];
            uint32_t kwm = hints.write_mask[rti] & 0xFu;
            ss << "        if (sm_bacc_v_" << rti << ") {\n";
            ss << "            uint rpidx = p.y * " << u4("rt_stride") << " + p.x;\n";
            ss << "            vec4 out_c = sm_bacc_" << rti << ";\n";
            if (kfc < 0) {
                ss << "            uint fc = " << u4("rt_fmt") << ";\n";
                ss << "            uint wm = " << u4("rt_write_mask") << " & 0xFu;\n";
            }
            emit_rt_pack_write(rti, kfc, kwm, buf, "            ", true);
            ss << "        }\n";
            ss << "        if (SM_M4_MSAA == 2u && sm_bacc1_v_" << rti << ") {\n";
            ss << "            uint rpidx = p.y * " << u4("rt_stride") << " + p.x + 1u;\n";
            ss << "            vec4 out_c = sm_bacc1_" << rti << ";\n";
            if (kfc < 0) {
                ss << "            uint fc = " << u4("rt_fmt") << ";\n";
                ss << "            uint wm = " << u4("rt_write_mask") << " & 0xFu;\n";
            }
            emit_rt_pack_write(rti, kfc, kwm, buf, "            ", true);
            ss << "        }\n";
        }
        ss << "        if ((sm_fs.extra_cfg & 1024u) != 0u) {\n";
        ss << "            uint occ_c = subgroupAdd(sm_occ_cnt);\n";
        ss << "            if (subgroupElect() && occ_c > 0u) atomicAdd(sm_occ_counts[sm_fs.occ_query_idx], occ_c);\n";
        ss << "        }\n";
        ss << "        return;\n";
        ss << "    }\n";
        ss << "}\n";
        return compile_glsl_to_spv(ss.str(), "fs_m4", out_comp_spv, err);
    }
    ss << "    const bool sm_ws_en = (SM_FS_MODE == 1u);\n";
    ss << "    bool sm_is_ws = sm_ws_en && (sm_fs.ws_cursor_idx != 0u) && (sm_fs.direct_2d <= 1u);\n";
    ss << "    uint sm_ws_cur = sm_fs.ws_cursor_idx & 0xFFFFu;\n";
    ss << "    uint sm_ws_hdr = sm_fs.ws_cursor_idx >> 16u;\n";
    ss << "    uint sm_max_tiles = sm_fs.tiles_x * ((sm_fs.height + 15u) >> 4u);\n";
    ss << "    uint sm_ws_n   = sm_is_ws ? ((sm_ws_hdr == 0u) ? sm_max_tiles : min(sm_disp_cmds[sm_ws_hdr], sm_max_tiles)) : 1u;\n";
    ss << "    if (sm_is_ws && sm_ws_n == 0u) return;\n";
    // Wave 3I-3: Pixel-Frequency 2x MSAA (4x fewer FS invocations + 4 virtual tiles/WG in work-stealing!)
    ss << "    {\n";
    ss << "        bool _pf2_ok = ((sm_fs.extra_cfg & 0x17000000u) == 0x15000000u) && (sm_fs.peel_out_hdr == 0u);\n";
    if (sp_peel_capable) {
        ss << "        uint _pf2_k = ((sm_fs.extra_cfg >> 12u) & 7u) | (((sm_fs.extra_cfg >> 20u) & 7u) << 3u);\n";
        ss << "        sm_pf_msaa2 = _pf2_ok && (_pf2_k <= 1u) && ((sm_fs.extra_cfg & 32768u) == 0u) && ((sm_fs.mat_filter_id & 0x18000000u) == 0u);\n";
    } else {
        ss << "        sm_pf_msaa2 = _pf2_ok;\n";
    }
    ss << "    }\n";
    ss << "    uint _pf_lt = tid & 63u, _pf_lq = _pf_lt >> 2u;\n";
    ss << "    uint _pf_lx = (((_pf_lq & 3u) << 1u) | (sm_quad_lane & 1u)) << 1u;\n";
    ss << "    uint _pf_ly = (((_pf_lq >> 2u) << 1u) | ((sm_quad_lane >> 1u) & 1u)) << 1u;\n";
    ss << "    for (uint sm_ws_iter = 0u; sm_ws_iter < (sm_ws_en ? 65536u : 1u); ++sm_ws_iter) {\n";
    ss << "        uint sm_cur_widx = gl_WorkGroupID.x;\n";
    ss << "        if (sm_is_ws) {\n";
    ss << "            if (tid == 0u) sm_ws_idx = atomicAdd(sm_disp_cmds[sm_ws_cur], sm_pf_msaa2 ? 4u : 1u);\n";
    ss << "            barrier();\n";
    ss << "            if (sm_ws_idx >= sm_ws_n) break;\n";
    ss << "            sm_cur_widx = sm_pf_msaa2 ? (sm_ws_idx + (tid >> 6u)) : sm_ws_idx;\n";
    ss << "        } else if (sm_ws_iter > 0u) {\n";
    ss << "            break;\n";
    ss << "        }\n";
    if (has_discard) {
        ss << "        if (sm_fs.peel_out_hdr != 0u) {\n";
        ss << "            if (tid == 0u) sm_peel_any = 0u;\n";
        ss << "            barrier();\n";
        ss << "        }\n";
    }
    ss << "    bool _tile_ok = sm_pf_msaa2 ? (sm_is_ws ? (sm_cur_widx < sm_ws_n) : (tid < 64u)) : true;\n";
    ss << "    uvec2 p = uvec2(0u);\n";
    ss << "    uint sm_tile_id = 0u;\n";
    ss << "    uint _elx = sm_pf_msaa2 ? _pf_lx : lx;\n";
    ss << "    uint _ely = sm_pf_msaa2 ? _pf_ly : ly;\n";
    ss << "    if (_tile_ok) {\n";
    ss << "        if (sm_fs.direct_2d != 0u) {\n";
    ss << "            if (sm_is_ws) {\n";
    ss << "                sm_tile_id = sm_cur_widx;\n";
    ss << "                p = uvec2((sm_tile_id % sm_fs.tiles_x) * 16u + _elx, (sm_tile_id / sm_fs.tiles_x) * 16u + _ely);\n";
    ss << "            } else {\n";
    ss << "                p = gl_WorkGroupID.xy * 16u + uvec2(_elx, _ely);\n";
    ss << "                sm_tile_id = gl_WorkGroupID.y * sm_fs.tiles_x + gl_WorkGroupID.x;\n";
    ss << "            }\n";
    ss << "        } else {\n";
    ss << "            sm_tile_id = sm_active_tiles[sm_fs.peel_in_base + sm_cur_widx];\n";
    ss << "            p = uvec2((sm_tile_id % sm_fs.tiles_x) * 16u + _elx, (sm_tile_id / sm_fs.tiles_x) * 16u + _ely);\n";
    ss << "        }\n";
    ss << "    }\n";
    ss << "    bool in_bounds = _tile_ok && (p.x < sm_fs.width && p.y < sm_fs.height);\n";
    ss << "    uint pidx = in_bounds ? (p.y * sm_fs.width + p.x) : 0u;\n";
    ss << "    bool active_px;\n";
    ss << "    uint my_tri;\n";
    ss << "    uint my_tri1 = 0xFFFFFFFFu;\n";
    ss << "    uint64_t orig_vis = 0xFFFFFFFFFFFFFFFFul;\n";
    if (!sp_peel_capable) {
        ss << "    uint64_t vis = in_bounds ? sm_vis_px[pidx] : 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "    orig_vis = vis;\n";
        ss << "    active_px = in_bounds && (vis != 0xFFFFFFFFFFFFFFFFul);\n";
        ss << "    if (active_px && (sm_fs.extra_cfg & 2048u) == 0u) sm_vis_px[pidx] = 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "    uint sm_raw_lo = uint(vis & 0xFFFFFFFFul);\n";
        ss << "    my_tri = active_px ? (((sm_raw_lo & 0x80000000u) != 0u) ? (~sm_raw_lo) : sm_raw_lo) : 0xFFFFFFFFu;\n";
        ss << "    if (active_px && (sm_fs.mat_filter_id & 0x80000000u) != 0u) {\n";
        ss << "        uint sm_did_c = (sm_tris[my_tri].idx.w >> 16u) & 0xFFFu;\n";
        ss << "        uint sm_mid_c = (sm_disp_cmds[5632u + (sm_did_c >> 2u)] >> ((sm_did_c & 3u) * 8u)) & 0x7Fu;\n";
        ss << "        if (sm_mid_c != (sm_fs.mat_filter_id & 0x7Fu)) { active_px = false; my_tri = 0xFFFFFFFFu; }\n";
        ss << "    }\n";
        ss << "    if (sm_pf_msaa2 && in_bounds) {\n";
        ss << "        uint64_t vis1 = sm_vis_px[pidx + 1u];\n";
        ss << "        if (vis1 != 0xFFFFFFFFFFFFFFFFul) {\n";
        ss << "            if ((sm_fs.extra_cfg & 2048u) == 0u) sm_vis_px[pidx + 1u] = 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "            uint _rlo1 = uint(vis1 & 0xFFFFFFFFul);\n";
        ss << "            my_tri1 = ((_rlo1 & 0x80000000u) != 0u) ? (~_rlo1) : _rlo1;\n";
        ss << "            if ((sm_fs.mat_filter_id & 0x80000000u) != 0u) {\n";
        ss << "                uint _did1 = (sm_tris[my_tri1].idx.w >> 16u) & 0xFFFu;\n";
        ss << "                uint _mid1 = (sm_disp_cmds[5632u + (_did1 >> 2u)] >> ((_did1 & 3u) * 8u)) & 0x7Fu;\n";
        ss << "                if (_mid1 != (sm_fs.mat_filter_id & 0x7Fu)) my_tri1 = 0xFFFFFFFFu;\n";
        ss << "            }\n";
        ss << "            if (my_tri1 != 0xFFFFFFFFu) active_px = true;\n";
        ss << "        }\n";
        ss << "    }\n";
    }
    ss << "    uint sm_occ_cnt = 0u;\n";
    if (sp_peel_capable) {
        ss << "    uint sm_sp_k = ((sm_fs.extra_cfg >> 12u) & 7u) | (((sm_fs.extra_cfg >> 20u) & 7u) << 3u);\n";
        ss << "    bool sm_sp_blend = (sm_fs.extra_cfg & 32768u) != 0u;\n";
        ss << "    bool sm_nanite_lay  = (sm_fs.mat_filter_id & 0x10000000u) != 0u;\n";
        ss << "    bool sm_nanite_blay = (sm_fs.mat_filter_id & 0x08000000u) != 0u;\n";
        ss << "    uint sm_nl = (sm_fs.mat_filter_id >> 8u) & 7u;\n";
        ss << "    uint sm_layer_stride = sm_fs.width * sm_fs.height;\n";
        ss << "    uint sm_num_layers = (sm_sp_k > 0u) ? sm_sp_k : 1u;\n";
        ss << "    bool sm_px_done = false;\n";
        ss << "    bool sm_sp_hit0 = false;\n";
        ss << "    bool sm_sp_last_hit = false;\n";
        for (int rti : bacc_rts) {
            ss << "    vec4 sm_bacc_" << rti << " = vec4(0.0);\n";
            ss << "    bool sm_bacc_v_" << rti << " = false;\n";
        }
        ss << "    for (uint sm_pl = 0u; sm_pl < sm_num_layers; ++sm_pl) {\n";
        ss << "        my_tri1 = 0xFFFFFFFFu;\n";
        ss << "        uint64_t vis = 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "        if (!sm_px_done && in_bounds) {\n";
        ss << "            if (sm_nanite_lay) {\n";
        ss << "                uint64_t v0 = sm_vis_px[pidx];\n";
        ss << "                if (sm_nl == 0u) vis = v0;\n";
        ss << "                else if (v0 == 0xFFFFFFFFFFFFFFFEul) vis = sm_vis_px[sm_nl * sm_layer_stride + pidx];\n";
        ss << "            } else if (sm_nanite_blay) {\n";
        ss << "                vis = sm_vis_px[sm_nl * sm_layer_stride + pidx];\n";
        ss << "            } else {\n";
        ss << "                vis = sm_vis_px[sm_pl * sm_layer_stride + pidx];\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        orig_vis = vis;\n";
        ss << "        bool sm_vis_valid = !sm_px_done && in_bounds && (vis != 0xFFFFFFFFFFFFFFFFul) && (vis != 0xFFFFFFFFFFFFFFFEul);\n";
        ss << "        bool sm_mat_filt = (sm_fs.mat_filter_id & 0x80000000u) != 0u;\n";
        ss << "        if (!sm_nanite_lay && !sm_nanite_blay && sm_vis_valid && !sm_mat_filt) {\n";
        ss << "            if (sm_pl == 0u) sm_sp_hit0 = true;\n";
        ss << "            if (sm_pl + 1u == sm_sp_k) sm_sp_last_hit = true;\n";
        ss << "            if ((sm_pl == 0u || sm_sp_blend) && (sm_fs.extra_cfg & 2048u) == 0u &&\n";
        ss << "                !((sm_fs.extra_cfg & 8388608u) != 0u && sm_sp_blend && sm_pl + 1u == sm_sp_k))\n";
        ss << "                sm_vis_px[sm_pl * sm_layer_stride + pidx] = 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "        }\n";
        ss << "        active_px = sm_vis_valid;\n";
        ss << "        if ((sm_pl > 0u || sm_nanite_blay || (sm_nanite_lay && sm_nl > 0u)) && !subgroupAny(active_px)) break;\n";
        ss << "        uint sm_raw_lo = uint(vis & 0xFFFFFFFFul);\n";
        ss << "        my_tri = active_px ? (((sm_raw_lo & 0x80000000u) != 0u) ? (~sm_raw_lo) : sm_raw_lo) : 0xFFFFFFFFu;\n";
        ss << "        if (active_px && sm_mat_filt) {\n";
        ss << "            uint sm_did_c = (sm_tris[my_tri].idx.w >> 16u) & 0xFFFu;\n";
        ss << "            uint sm_mid_c = (sm_disp_cmds[5632u + (sm_did_c >> 2u)] >> ((sm_did_c & 3u) * 8u)) & 0x7Fu;\n";
        ss << "            if (sm_mid_c != (sm_fs.mat_filter_id & 0x7Fu)) {\n";
        ss << "                active_px = false; my_tri = 0xFFFFFFFFu;\n";
        ss << "            } else if (!sm_nanite_lay && !sm_nanite_blay && (sm_pl == 0u || sm_sp_blend) && (sm_fs.extra_cfg & 2048u) == 0u) {\n";
        ss << "                if (sm_pl == 0u) sm_sp_hit0 = true;\n";
        ss << "                sm_vis_px[sm_pl * sm_layer_stride + pidx] = 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        if (sm_pf_msaa2 && in_bounds) {\n";
        ss << "            uint64_t vis1 = sm_vis_px[pidx + 1u];\n";
        ss << "            if (vis1 != 0xFFFFFFFFFFFFFFFFul && vis1 != 0xFFFFFFFFFFFFFFFEul) {\n";
        ss << "                uint _rlo1 = uint(vis1 & 0xFFFFFFFFul);\n";
        ss << "                uint _t1 = ((_rlo1 & 0x80000000u) != 0u) ? (~_rlo1) : _rlo1;\n";
        ss << "                bool _ok1 = true;\n";
        ss << "                if (sm_mat_filt) {\n";
        ss << "                    uint _did1 = (sm_tris[_t1].idx.w >> 16u) & 0xFFFu;\n";
        ss << "                    uint _mid1 = (sm_disp_cmds[5632u + (_did1 >> 2u)] >> ((_did1 & 3u) * 8u)) & 0x7Fu;\n";
        ss << "                    if (_mid1 != (sm_fs.mat_filter_id & 0x7Fu)) _ok1 = false;\n";
        ss << "                }\n";
        ss << "                if (_ok1) {\n";
        ss << "                    my_tri1 = _t1; active_px = true;\n";
        ss << "                    if ((sm_fs.extra_cfg & 2048u) == 0u) sm_vis_px[pidx + 1u] = 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "                }\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "        if ((sm_nanite_lay || sm_nanite_blay) && !subgroupAny(active_px)) break;\n";
        ss << "        bool sm_px_kept = false;\n";
    }
    ss << "    uint _qr0 = my_tri;\n";
    ss << "    uint _qr1 = sm_pf_msaa2 ? my_tri1 : 0xFFFFFFFFu;\n";
    ss << "    for (uint sm_qi = 0u; sm_qi < 8u; ++sm_qi) {\n";
    ss << "        uint _qc = (_qr0 != 0xFFFFFFFFu) ? _qr0 : _qr1;\n";
    ss << "        uint _qm0 = subgroupQuadBroadcast(_qc, 0u);\n";
    ss << "        uint _qm1 = subgroupQuadBroadcast(_qc, 1u);\n";
    ss << "        uint _qm2 = subgroupQuadBroadcast(_qc, 2u);\n";
    ss << "        uint _qm3 = subgroupQuadBroadcast(_qc, 3u);\n";
    ss << "        uint eff_tri = min(min(_qm0, _qm1), min(_qm2, _qm3));\n";
    ss << "        if (eff_tri == 0xFFFFFFFFu) break;\n";
    ss << "        sm_pf_mask = ((_qr0 == eff_tri) ? 1u : 0u) | ((_qr1 == eff_tri) ? 2u : 0u);\n";
    ss << "        if (_qr0 == eff_tri) _qr0 = 0xFFFFFFFFu;\n";
    ss << "        if (_qr1 == eff_tri) _qr1 = 0xFFFFFFFFu;\n";
    ss << "        bool lane_active = (sm_pf_mask != 0u);\n";
    ss << "        sm_gl_HelperInvocation = !lane_active;\n";
    ss << "        sm_gl_SampleMask[0] = 1;\n";
    emit_shade_body("eff_tri", false, false);
    ss << "    }\n";
    if (sp_peel_capable) {
        ss << "        if (!sm_sp_blend) { if (sm_px_kept || !sm_vis_valid) sm_px_done = true; }\n";
        ss << "        else              { if (!sm_vis_valid) sm_px_done = true; }\n";
        ss << "    }\n";
        for (int rti : bacc_rts) {
            std::string buf = "sm_col" + std::to_string(rti);
            auto u4 = [&](const char* f) -> std::string {
                return std::string("sm_fs.") + f + "[" + std::to_string(rti >> 2) + "u]." + "xyzw"[rti & 3];
            };
            int kfc = hints.rt_fmt[rti];
            uint32_t kwm = hints.write_mask[rti] & 0xFu;
            ss << "    if (sm_bacc_v_" << rti << ") {\n";
            ss << "        uint rpidx = p.y * " << u4("rt_stride") << " + p.x;\n";
            ss << "        vec4 out_c = sm_bacc_" << rti << ";\n";
            if (kfc < 0) {
                ss << "        uint fc = " << u4("rt_fmt") << ";\n";
                ss << "        uint wm = " << u4("rt_write_mask") << " & 0xFu;\n";
            }
            emit_rt_pack_write(rti, kfc, kwm, buf, "        ", true);
            ss << "    }\n";
        }
        ss << "    if (!sm_sp_blend && sm_sp_hit0 && sm_sp_k > 1u && (sm_fs.extra_cfg & 2048u) == 0u) {\n";
        ss << "        if ((sm_fs.extra_cfg & 8388608u) != 0u && !sm_px_done && sm_sp_last_hit) {\n";
        ss << "            sm_vis_px[pidx] = 0xFFFFFFFFFFFFFFFEul;\n";
        ss << "            for (uint sm_cl = 1u; sm_cl + 1u < sm_sp_k; ++sm_cl) sm_vis_px[sm_cl * sm_layer_stride + pidx] = 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "        } else {\n";
        ss << "            for (uint sm_cl = 1u; sm_cl < sm_sp_k; ++sm_cl) sm_vis_px[sm_cl * sm_layer_stride + pidx] = 0xFFFFFFFFFFFFFFFFul;\n";
        ss << "        }\n";
        ss << "    }\n";
    }
    ss << "    if ((sm_fs.extra_cfg & 1024u) != 0u) {\n";
    ss << "        uint occ_c = subgroupAdd(sm_occ_cnt);\n";
    ss << "        if (subgroupElect() && occ_c > 0u) atomicAdd(sm_occ_counts[sm_fs.occ_query_idx], occ_c);\n";
    ss << "    }\n";
    if (has_discard) {
        ss << "    if (sm_fs.peel_out_hdr != 0u) {\n";
        ss << "        barrier();\n";
        ss << "        if (tid == 0u && sm_peel_any != 0u) {\n";
        ss << "            uint pslot = atomicAdd(sm_disp_cmds[sm_fs.peel_out_hdr], 1u);\n";
        ss << "            sm_active_tiles[sm_fs.peel_out_base + pslot] = sm_tile_id;\n";
        ss << "        }\n";
        ss << "    }\n";
    }
    ss << "        if (sm_is_ws) barrier();\n";
    ss << "    }\n";
    ss << "}\n";

    return compile_glsl_to_spv(ss.str(), "fs", out_comp_spv, err);
}

bool sm_lower_fragment_spirv(const std::vector<uint32_t>& in_spv,
                             const VkSpecializationInfo* spec,
                             uint32_t sm_set_idx,
                             const SmFsCompileHints& hints,
                             std::vector<uint32_t>& out_comp_spv,
                             std::string& err,
                             bool* out_fs_uses_push,
                             bool* out_fs_has_discard,
                             bool* out_fs_writes_depth,
                             const std::vector<SmDynUboDesc>* dyn_ubos,
                             bool* out_fs_batched_push_ok,
                             SmDynUboDesc* out_batched_dyn_ubo,
                             uint32_t* out_stride_vec4,
                             bool enable_bindless,
                             SmFsBindlessMeta* out_bindless,
                             bool* out_uses_flat_or_primid) {
    return sm_lower_fragment_spirv_impl(
        in_spv, spec, sm_set_idx, hints, out_comp_spv, err,
        out_fs_uses_push, out_fs_has_discard, out_fs_writes_depth,
        dyn_ubos, out_fs_batched_push_ok, out_batched_dyn_ubo,
        out_stride_vec4, enable_bindless, out_bindless, out_uses_flat_or_primid,
        nullptr, nullptr, nullptr);
}

bool sm_lower_fragment_spirv_mode4(const std::vector<uint32_t>& in_spv,
                                   const VkSpecializationInfo* spec,
                                   uint32_t sm_set_idx,
                                   const SmFsCompileHints& hints,
                                   std::vector<uint32_t>& out_comp_spv,
                                   std::string& err,
                                   const std::vector<SmDynUboDesc>* dyn_ubos,
                                   bool enable_bindless,
                                   const std::vector<SmBindlessSlot>* pinned_bl_slots,
                                   bool pinned_batched_push,
                                   const SmDynUboDesc* pinned_dyn_ubo) {
    SmMode5LowerInput m4{};
    m4.pinned_bl_slots = pinned_bl_slots;
    m4.pinned_batched_push = pinned_batched_push;
    m4.pinned_dyn_ubo = pinned_dyn_ubo;
    m4.target_mode = 4u;
    return sm_lower_fragment_spirv_impl(
        in_spv, spec, sm_set_idx, hints, out_comp_spv, err,
        nullptr, nullptr, nullptr, dyn_ubos, nullptr, nullptr, nullptr,
        enable_bindless, nullptr, nullptr, nullptr, nullptr, &m4);
}

bool sm_lower_fragment_spirv_mode5(const std::vector<uint32_t>& in_spv,
                                   const VkSpecializationInfo* spec,
                                   uint32_t sm_set_idx,
                                   const SmFsCompileHints& hints,
                                   std::vector<uint32_t>& out_comp_spv,
                                   std::string& err,
                                   const std::vector<SmDynUboDesc>* dyn_ubos,
                                   bool enable_bindless,
                                   const std::vector<SmBindlessSlot>* pinned_bl_slots,
                                   bool pinned_batched_push,
                                   const SmDynUboDesc* pinned_dyn_ubo) {
    SmMode5LowerInput m5{};
    m5.pinned_bl_slots = pinned_bl_slots;
    m5.pinned_batched_push = pinned_batched_push;
    m5.pinned_dyn_ubo = pinned_dyn_ubo;
    return sm_lower_fragment_spirv_impl(
        in_spv, spec, sm_set_idx, hints, out_comp_spv, err,
        nullptr, nullptr, nullptr, dyn_ubos, nullptr, nullptr, nullptr,
        enable_bindless, nullptr, nullptr, nullptr, nullptr, &m5);
}

bool sm_lower_fused_vsfs_quad_spirv(const std::vector<uint32_t>& vs_spv,
                                    const std::vector<uint32_t>& fs_spv,
                                    const SmVertexInputState& vtx_in,
                                    uint32_t sm_set_idx,
                                    const SmFsCompileHints& hints,
                                    std::vector<uint32_t>& out_comp_spv,
                                    std::string& err,
                                    SmFusedVsQuadMeta* out_meta,
                                    bool enable_direct_storage) {
    SmFusedVsQuadInput fin{};
    fin.vs_spv = &vs_spv;
    fin.vtx_in = &vtx_in;
    fin.enable_direct_storage = enable_direct_storage;
    return sm_lower_fragment_spirv_impl(
        fs_spv, nullptr, sm_set_idx, hints, out_comp_spv, err,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        false, nullptr, nullptr, &fin, out_meta);
}

bool sm_build_null_fs_stencil_spv(uint32_t sm_set_idx,
                                  std::vector<uint32_t>& out_comp_spv,
                                  std::string& err) {
    SmCancelDisableGuard _cancel_guard;
    std::ostringstream ss;
    ss << "#version 460\n"
       << "#extension GL_ARB_gpu_shader_int64 : require\n"
       << "#extension GL_KHR_shader_subgroup_ballot : require\n"
       << "layout(local_size_x = 16, local_size_y = 16) in;\n"
       << "struct SmTriSetup { vec4 v0; vec4 v1; vec4 v2; vec4 area; uvec4 idx; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 1)  readonly buffer SmTriSetupBuf { SmTriSetup sm_tris[]; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 2)  buffer SmVisBuf               { uint64_t sm_vis_px[]; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 11) buffer SmDepthBuf             { float sm_depth_px[]; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 12) buffer SmStencilBuf           { uint sm_stencil_px[]; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 13) readonly buffer SmFsParams {\n"
       << "    uint width; uint height; uint vert_stride_vec4; uint depth_write;\n"
       << "    uint rt_active_mask; uint stencil_enable; uint stencil_front_cfg; uint stencil_back_cfg; uint stencil_refs;\n"
       << "    uint tiles_x; uint direct_2d; uint batch_push_base;\n"
       << "    vec4 blend_const;\n"
       << "    uvec4 rt_fmt[2]; uvec4 rt_blend_en[2]; uvec4 rt_src_blend[2]; uvec4 rt_dst_blend[2];\n"
       << "    uvec4 rt_blend_op[2]; uvec4 rt_src_alpha[2]; uvec4 rt_dst_alpha[2]; uvec4 rt_alpha_op[2];\n"
       << "    uvec4 rt_write_mask[2]; uvec4 rt_stride[2];\n"
       << "    vec4 quad_vp; ivec4 quad_sc; vec2 quad_z; uint quad_meta; uint peel_in_base;\n"
       << "    uint peel_out_base; uint peel_out_hdr; uint extra_cfg; uint occ_query_idx; vec2 depth_bounds; uint view_index; uint ws_cursor_idx; uint mat_filter_id; uint line_stipple_cfg;\n"
       << "    uint qv_vb0_lo; uint qv_vb0_hi; uint qv_vb1_lo; uint qv_vb1_hi; uint qv_vb0_stride; uint qv_vb1_stride; uint qv_vcount; uint qv_fvert; uint qv_finst; uint qv_draw_id;\n"
       << "    uint extra_cfg2; uint pstats_query_slot; uint pstats_bda_lo; uint pstats_bda_hi;\n"
       << "    ivec4 discard_rects[8]; vec2 sample_locs[4]; float cons_over_extra; uint vrs_comb_ops;\n"
       << "    uint vrs_img_bda_lo; uint vrs_img_bda_hi; uint vrs_texel_w; uint vrs_texel_h; uint vrs_stride; uint adv_blend_cfg; uvec4 dyn_rt_loc_map[2]; uvec4 fs_ext_pad;\n"
       << "} sm_fs;\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 14) readonly buffer SmActiveTilesBuf { uint sm_active_tiles[]; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 18) buffer SmDispCmdBuf { uint sm_disp_cmds[]; };\n"
       << "layout(std430, set = " << sm_set_idx << ", binding = 19) buffer SmOccQueryBuf { uint sm_occ_counts[]; };\n"
       << "shared uint sm_ws_idx;\n"
       << "vec4 sm_make_edge(vec2 a, vec2 b) {\n"
       << "    if (a.y < b.y || (a.y == b.y && a.x < b.x)) { vec2 d = b - a; return vec4(a.x, a.y, d.x, d.y); }\n"
       << "    else { vec2 d = a - b; return vec4(b.x, b.y, -d.x, -d.y); }\n"
       << "}\n"
       << "float sm_edge_eval(vec2 a, vec2 b, float fx, float fy) { vec4 e = sm_make_edge(a, b); precise float dx = fx - e.x, dy = fy - e.y; precise float cd = e.w * dx; return fma(e.z, dy, -cd) + fma(-e.w, dx, cd); }\n"
       << "bool sm_stencil_cmp(uint op, uint ref_m, uint val_m) {\n"
       << "    if (op == 0u) return false; if (op == 1u) return ref_m < val_m; if (op == 2u) return ref_m == val_m;\n"
       << "    if (op == 3u) return ref_m <= val_m; if (op == 4u) return ref_m > val_m; if (op == 5u) return ref_m != val_m;\n"
       << "    if (op == 6u) return ref_m >= val_m; return true;\n"
       << "}\n"
       << "uint sm_stencil_apply(uint op, uint cur, uint ref) {\n"
       << "    if (op == 1u) return 0u; if (op == 2u) return ref; if (op == 3u) return min(cur + 1u, 255u);\n"
       << "    if (op == 4u) return (cur > 0u) ? (cur - 1u) : 0u; if (op == 5u) return (~cur) & 0xFFu;\n"
       << "    if (op == 6u) return (cur + 1u) & 0xFFu; if (op == 7u) return (cur - 1u) & 0xFFu; return cur;\n"
       << "}\n"
       << "void main() {\n"
       << "    bool sm_is_ws = (sm_fs.ws_cursor_idx != 0u) && (sm_fs.direct_2d <= 1u);\n"
       << "    uint sm_ws_cur = sm_fs.ws_cursor_idx & 0xFFFFu;\n"
       << "    uint sm_ws_hdr = sm_fs.ws_cursor_idx >> 16u;\n"
       << "    uint sm_max_tiles = sm_fs.tiles_x * ((sm_fs.height + 15u) >> 4u);\n"
       << "    uint sm_ws_n = sm_is_ws ? ((sm_ws_hdr == 0u) ? sm_max_tiles : min(sm_disp_cmds[sm_ws_hdr], sm_max_tiles)) : 1u;\n"
       << "    if (sm_is_ws && sm_ws_n == 0u) return;\n"
       << "    for (uint sm_ws_iter = 0u; sm_ws_iter < 65536u; ++sm_ws_iter) {\n"
       << "        uint sm_cur_widx = gl_WorkGroupID.x;\n"
       << "        if (sm_is_ws) {\n"
       << "            if (gl_LocalInvocationIndex == 0u) sm_ws_idx = atomicAdd(sm_disp_cmds[sm_ws_cur], 1u);\n"
       << "            barrier();\n"
       << "            sm_cur_widx = sm_ws_idx;\n"
       << "            if (sm_cur_widx >= sm_ws_n) break;\n"
       << "        } else if (sm_ws_iter > 0u) {\n"
       << "            break;\n"
       << "        }\n"
       << "    uvec2 p;\n"
       << "    if (sm_fs.direct_2d != 0u) {\n"
       << "        if (sm_is_ws) p = uvec2((sm_cur_widx % sm_fs.tiles_x) * 16u + gl_LocalInvocationID.x, (sm_cur_widx / sm_fs.tiles_x) * 16u + gl_LocalInvocationID.y);\n"
       << "        else          p = gl_GlobalInvocationID.xy;\n"
       << "    } else {\n"
       << "        uint tile_id = sm_active_tiles[sm_fs.peel_in_base + sm_cur_widx];\n"
       << "        p = uvec2((tile_id % sm_fs.tiles_x) * 16u + gl_LocalInvocationID.x, (tile_id / sm_fs.tiles_x) * 16u + gl_LocalInvocationID.y);\n"
       << "    }\n"
       << "    bool passed = false;\n"
       << "    if (p.x < sm_fs.width && p.y < sm_fs.height) {\n"
       << "        uint pidx = p.y * sm_fs.width + p.x;\n"
       << "        uint64_t vis = sm_vis_px[pidx];\n"
       << "        if (vis != 0xFFFFFFFFFFFFFFFFul) {\n"
       << "            sm_vis_px[pidx] = 0xFFFFFFFFFFFFFFFFul;\n"
       << "            uint raw_lo = uint(vis & 0xFFFFFFFFul);\n"
       << "            uint tid = ((raw_lo & 0x80000000u) != 0u) ? (~raw_lo) : raw_lo;\n"
       << "            SmTriSetup ts = sm_tris[tid];\n"
       << "            bool ff = (ts.idx.w & 0x80000000u) != 0u;\n"
       << "            float fx = float(p.x) + 0.5, fy = float(p.y) + 0.5;\n"
       << "            if ((sm_fs.extra_cfg & 0x01000000u) != 0u) {\n"
       << "                if ((sm_fs.extra_cfg & 0x04000000u) != 0u) {\n"
       << "                    fx += ((p.x & 1u) == 0u) ? 1.0 : -1.0;\n"
       << "                    fy += ((p.x & 1u) == 0u) ? (((p.y & 1u) == 0u) ? 1.0 : -1.0) : 0.0;\n"
       << "                } else {\n"
       << "                    fx += ((p.y & 1u) == 0u) ? 0.25 : -0.25;\n"
       << "                    fy += ((p.x & 1u) == 0u) ? -0.25 : 0.25;\n"
       << "                }\n"
       << "            }\n"
       << "            vec2 s0 = ts.v0.xy, s1 = ts.v1.xy, s2 = ts.v2.xy;\n"
       << "            precise float l0 = sm_edge_eval(s1, s2, fx, fy) * ts.area.x;\n"
       << "            precise float l1 = sm_edge_eval(s2, s0, fx, fy) * ts.area.x;\n"
       << "            precise float l2 = (1.0 - l0) - l1;\n"
       << "            precise float _dz1 = ts.v1.z - ts.v0.z, _dz2 = ts.v2.z - ts.v0.z;\n"
       << "            precise float pz = clamp(fma(l2, _dz2, fma(l1, _dz1, ts.v0.z)), 0.0, 1.0);\n"
       << "            bool keep = true;\n"
       << "            if ((sm_fs.extra_cfg2 & 4u) != 0u) {\n"
       << "                ivec2 _drp = ((sm_fs.extra_cfg & 0x01000000u) != 0u) ? ivec2(p >> 1u) : ivec2(p);\n"
       << "                uint _drn = min((sm_fs.extra_cfg2 >> 4u) & 15u, 8u);\n"
       << "                bool _dr_excl = (sm_fs.extra_cfg2 & 8u) != 0u;\n"
       << "                bool _dr_hit = false;\n"
       << "                for (uint _di = 0u; _di < _drn; ++_di) {\n"
       << "                    ivec4 _dr = sm_fs.discard_rects[_di];\n"
       << "                    if (_drp.x >= _dr.x && _drp.x < _dr.z && _drp.y >= _dr.y && _drp.y < _dr.w) { _dr_hit = true; break; }\n"
       << "                }\n"
       << "                if (_dr_excl ? _dr_hit : !_dr_hit) keep = false;\n"
       << "            }\n"
       << "            if (keep && (sm_fs.stencil_enable & 3u) == 3u) {\n"
       << "                uint scfg = ff ? sm_fs.stencil_front_cfg : sm_fs.stencil_back_cfg;\n"
       << "                uint sref = ff ? (sm_fs.stencil_refs & 0xFFu) : ((sm_fs.stencil_refs >> 8u) & 0xFFu);\n"
       << "                uint cmask = (scfg >> 16u) & 0xFFu;\n"
       << "                uint wmask = (scfg >> 24u) & 0xFFu;\n"
       << "                uint old_s = sm_stencil_px[pidx] & 0xFFu;\n"
       << "                bool spass = sm_stencil_cmp(scfg & 7u, sref & cmask, old_s & cmask);\n"
       << "                bool dpass = true;\n"
       << "                if (spass && (sm_fs.stencil_enable & 4u) != 0u) {\n"
       << "                    uint dop = (sm_fs.stencil_enable >> 4u) & 7u;\n"
       << "                    float rz = sm_depth_px[pidx];\n"
       << "                    if (dop == 0u) dpass = false; else if (dop == 1u) dpass = (pz < rz); else if (dop == 2u) dpass = (pz == rz);\n"
       << "                    else if (dop == 3u) dpass = (pz <= rz); else if (dop == 4u) dpass = (pz > rz); else if (dop == 5u) dpass = (pz != rz);\n"
       << "                    else if (dop == 6u) dpass = (pz >= rz); else dpass = true;\n"
       << "                }\n"
       << "                uint sop = !spass ? ((scfg >> 3u) & 7u) : (dpass ? ((scfg >> 6u) & 7u) : ((scfg >> 9u) & 7u));\n"
       << "                uint new_s = sm_stencil_apply(sop, old_s, sref) & 0xFFu;\n"
       << "                if (wmask != 0u) sm_stencil_px[pidx] = (old_s & (~wmask & 0xFFu)) | (new_s & wmask);\n"
       << "                if (!spass || !dpass) keep = false;\n"
       << "            }\n"
       << "            if (keep) {\n"
       << "                passed = true;\n"
       << "                if (sm_fs.depth_write != 0u) sm_depth_px[pidx] = pz;\n"
       << "            }\n"
       << "        }\n"
       << "    }\n"
       << "    if ((sm_fs.extra_cfg & 1024u) != 0u) {\n"
       << "        uint occ_c = subgroupBallotBitCount(subgroupBallot(passed));\n"
       << "        if (subgroupElect() && occ_c > 0u) atomicAdd(sm_occ_counts[sm_fs.occ_query_idx], occ_c);\n"
       << "    }\n"
       << "        if (sm_is_ws) barrier();\n"
       << "    }\n"
       << "}\n";
    return compile_glsl_to_spv(ss.str(), "nullfs_stn", out_comp_spv, err);
}

