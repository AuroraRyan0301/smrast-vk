// spirv_lower_frag.cpp — Fragment Shader SPIR-V -> Compute Lowering (coordinator & entrypoints)
#include "spirv/frag_lower_internal.h"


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


namespace smrast::spirv {

bool FragLowerCtx::prepare() {
    is_fused_vsfs = (fused_vs != nullptr && fused_vs->vs_spv != nullptr && fused_vs->vtx_in != nullptr);
    is_mode2_only = (m5_in != nullptr && !is_fused_vsfs && m5_in->target_mode == 2u);
    is_mode4_only = (m5_in != nullptr && !is_fused_vsfs && m5_in->target_mode == 4u);
    is_mode5_only = (m5_in != nullptr && !is_fused_vsfs && m5_in->target_mode == 5u);
    is_ded_mode   = (is_mode2_only || is_mode4_only || is_mode5_only);
    m5_was_sliced = false;
    if (is_mode5_only) {
        m5_was_sliced = sm_slice_spirv_for_alpha_test(in_spv, m5_sliced_spv);
    } else {
        m5_was_sliced = sm_slice_spirv_dead_mrt(in_spv, hints, m5_sliced_spv);
    }
    const std::vector<uint32_t>& eff_in_spv = m5_was_sliced ? m5_sliced_spv : in_spv;
    if (!decompile_spirv(eff_in_spv, glsl, inputs, outputs, err, dyn_ubos, &push_blk, &dyn_ubo_blk,
                         enable_bindless ? &all_ubos : nullptr, &used_sets,
                         &fs_bindings, nullptr)) return false;

    body = strip_version_and_stage_io(glsl, user_exts);
    fs_bi = sm_spirv_reflect_builtins(eff_in_spv);
    reads_clip_dist = fs_bi.uses_clip_distance;
    reads_cull_dist = fs_bi.uses_cull_distance;
    uses_frag_depth = fs_bi.uses_frag_depth;

    uint32_t max_slot = (reads_clip_dist || reads_cull_dist) ? SM_VERT_STRIDE_VEC4 : 2u;
    for (const auto& io : inputs) {
        uint32_t elems = io.is_pervertex
            ? ((io.num_array_dims >= 2 && io.array_size > 0) ? io.array_size : std::max(1u, io.columns))
            : ((io.array_size > 0) ? io.array_size : std::max(1u, io.columns));
        for (uint32_t a = 0; a < elems; ++a) {
            uint32_t loc = io.location + a;
            if (loc < SM_MAX_VARYINGS) max_slot = std::max(max_slot, 2u + loc);
        }
    }
    fs_req_stride = std::min<uint32_t>(SM_MAX_VERT_STRIDE_VEC4, std::max<uint32_t>(2u, max_slot));
    if (out_stride_vec4) *out_stride_vec4 = fs_req_stride;

    // v1.8 1-Dispatch Fused VS+FS Quad: decompile & validate VS with guaranteed 0 symbol/binding collisions!
    fused_stride = fs_req_stride;
    ReflectedBlock vs_push_blk{};
    bool want_fused_shared_push = false;
    if (is_fused_vsfs) {
        if (reads_clip_dist || reads_cull_dist || hints.alpha_to_one || hints.has_discard_rects ||
            hints.has_adv_blend || hints.has_wave_a2_m4 || hints.has_vrs) return false;
        if (fs_bi.uses_bary_coord || fs_bi.uses_fully_covered ||
            fs_bi.uses_shading_rate || fs_bi.uses_invocation_interlock) return false;
        if (sm_analyze_fragment_spirv(eff_in_spv).has_side_effects()) return false;
        if (!sm_spirv_vs_fused_quad_safe(*fused_vs->vs_spv)) return false;
        for (const auto& io : inputs)  if (io.basetype == SPVC_BASETYPE_STRUCT || io.is_pervertex) return false;
        for (const auto& io : outputs) if (io.basetype == SPVC_BASETYPE_STRUCT) return false;
        std::string vs_glsl;
        std::vector<uint64_t> vs_bindings;
        if (!decompile_spirv(*fused_vs->vs_spv, vs_glsl, vs_inputs, vs_outputs, err,
                             nullptr, &vs_push_blk, nullptr, nullptr, nullptr, &vs_bindings, "smv_")) return false;
        for (const auto& io : vs_inputs)  if (io.basetype == SPVC_BASETYPE_STRUCT || io.array_size > 0u) return false;
        for (const auto& io : vs_outputs) if (io.basetype == SPVC_BASETYPE_STRUCT) return false;
        // Both VS (sm_spirv_vs_fused_quad_safe) and FS (!has_side_effects) are guaranteed read-only,
        // and VS identifiers are smv_-prefixed, so shared read-only (set, binding) declarations are valid in Vulkan.
        // When both VS and FS use push constants, merge them into one std430 uint[] push_constant block.
        const SmSpirvBuiltins fused_vs_bi = sm_spirv_reflect_builtins(*fused_vs->vs_spv);
        if (fs_bi.uses_push_constant && fused_vs_bi.uses_push_constant) {
            if (!push_blk.batchable || !vs_push_blk.batchable ||
                push_blk.members.empty() || vs_push_blk.members.empty()) return false;
            want_fused_shared_push = true;
        }
        vs_body = strip_version_and_stage_io(vs_glsl, vs_user_exts);
        if (fused_vs_bi.uses_point_size ||
            fused_vs_bi.uses_cull_distance ||
            fused_vs_bi.uses_layer ||
            fused_vs_bi.uses_viewport_index) return false;
        if (fused_vs_bi.uses_clip_distance) {
            if (reads_clip_dist) return false;
            uint32_t cc = fused_vs_bi.clip_distance_len;
            if (cc == 0u || cc > 8u) return false;
            fused_vs_clip_cnt = cc;
        }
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
        if (fused_vs_clip_cnt > 0u) {
            vs_body = replace_ident(vs_body, "gl_ClipDistance", "sm_vs_gl_ClipDistance");
        }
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
        vs_body = smrast::spirv::glsl::replace_void_main(vs_body, "sm_user_vs_main");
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
    body = smrast::spirv::glsl::replace_zero_arg_call(body, "helperInvocationEXT", "sm_gl_HelperInvocation", false);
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
    body = smrast::spirv::glsl::replace_interlock_stmts(body, "{ memoryBarrierBuffer(); memoryBarrierImage(); }");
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
    body = smrast::spirv::glsl::replace_keyword_stmt(body, "demote", "{ sm_discarded = true; sm_gl_HelperInvocation = true; }");
    body = smrast::spirv::glsl::replace_keyword_stmt(body, "discard", "{ sm_discarded = true; sm_gl_HelperInvocation = true; }");
    has_discard = (body.find("sm_discarded = true;") != std::string::npos) || hints.line_stipple || hints.has_discard_rects;
    if (out_fs_has_discard)  *out_fs_has_discard  = has_discard;
    if (out_fs_writes_depth) *out_fs_writes_depth = uses_frag_depth;
    body = smrast::spirv::glsl::replace_void_main(body, "sm_user_fs_main");

    // v0.8/v1.3 Per-Draw Push-Constant, Dynamic-UBO, and Cross-Material Bindless + BDA Lowering!
    if (want_fused_shared_push) {
        auto block_bounds = [](const ReflectedBlock& b, uint32_t& lo, uint32_t& hi) {
            for (const auto& bm : b.members) {
                uint32_t esz = (bm.basetype == SPVC_BASETYPE_UINT16 || bm.basetype == SPVC_BASETYPE_INT16)
                             ? (2u * bm.vecsize) : (4u * bm.vecsize);
                uint32_t item = (bm.cols > 1u) ? ((bm.cols - 1u) * bm.matrix_stride + esz) : esz;
                uint32_t mend = bm.offset + ((bm.array_size > 0u) ? ((bm.array_size - 1u) * bm.array_stride) : 0u) + item;
                lo = std::min<uint32_t>(lo, bm.offset & ~3u);
                hi = std::max<uint32_t>(hi, (mend + 3u) & ~3u);
            }
        };
        uint32_t pc_lo = UINT32_MAX, pc_hi = 0u;
        block_bounds(vs_push_blk, pc_lo, pc_hi);
        block_bounds(push_blk, pc_lo, pc_hi);
        if (pc_hi <= pc_lo || pc_hi > 256u) return false;
        ReflectedBlock vs_pb_adj = vs_push_blk;
        for (auto& bm : vs_pb_adj.members) bm.offset -= pc_lo;
        ReflectedBlock fs_pb_adj = push_blk;
        for (auto& bm : fs_pb_adj.members) bm.offset -= pc_lo;
        if (!rewrite_block_to_ssbo_unpack(vs_body, vs_pb_adj, true, "SmFusedVsPushStruct", "sm_fpc.d",
                                          "0u", vs_push_init_code)) return false;
        if (!rewrite_block_to_ssbo_unpack(body, fs_pb_adj, true, "SmFusedFsPushStruct", "sm_fpc.d",
                                          "0u", push_init_code)) return false;
        fused_shared_push = true;
        fused_push_base_off = pc_lo;
        fused_push_words = (pc_hi - pc_lo) >> 2u;
    }
    allow_bpush = !is_fused_vsfs && (push_blk.byte_size <= 128u) && (!is_ded_mode || m5_in->pinned_batched_push);
    batched_push = allow_bpush ? rewrite_block_to_ssbo_unpack(
        body, push_blk, true, "SmBatchPushStruct", "sm_bp_raw",
        "(sm_fs.batch_push_base + sm_draw_id) * 32u", push_init_code, "", &push_inst_name) : false;
    use_nonuniform_ext = false;
    if (batched_push && !push_inst_name.empty()) {
        use_nonuniform_ext = smrast::spirv::glsl::wrap_nonuniform_descriptor_indices(body, push_inst_name);
    }
    if (out_fs_batched_push_ok) *out_fs_batched_push_ok = batched_push;

    const bool kNoBlExtFs = false;
    pinned_bl = (is_ded_mode && m5_in->pinned_bl_slots) ? m5_in->pinned_bl_slots : nullptr;
    if (enable_bindless && sm_set_idx < 15u) {
        // 1. Check if any user-defined function takes a sampler/texture/texelBuffer formal parameter (safe guard!)
        bool has_fn_sampler_param = smrast::spirv::glsl::has_sampler_formal_param(body);
        if (!has_fn_sampler_param) {
            std::istringstream iss_bl(body);
            std::ostringstream oss_bl;
            std::string ln;
            std::vector<std::pair<std::string, std::string>> replacements;
            while (std::getline(iss_bl, ln)) {
                smrast::spirv::glsl::UniformResDecl m;
                if ((pinned_bl != nullptr || bl_res_cnt < SM_BINDLESS_MAX_RES) && smrast::spirv::glsl::parse_uniform_res_decl(ln, m)) {
                    uint32_t s = m.set;
                    uint32_t b = m.binding;
                    std::string ty = std::move(m.type);
                    std::string nm = std::move(m.name);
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
            rem_sets = smrast::spirv::glsl::collect_layout_sets(body);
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

    // Fallback to legacy single-buffer batched_dyn_ubo only if the dynamic UBO wasn't already promoted to BDA
    allow_dyn_ubo = dyn_ubo_blk.batchable &&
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

    uses_subpass_input = (body.find("subpassInput") != std::string::npos) ||
                              (body.find("subpassLoad") != std::string::npos);
    if (uses_subpass_input) {
        body = smrast::spirv::glsl::rewrite_subpass_inputs(body);
    }

    fs_sem = sm_analyze_fragment_spirv(in_spv);
    fs_has_side_effects = fs_sem.has_side_effects();
    if (!is_fused_vsfs && !hints.logic_op_en && !fs_has_side_effects) {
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
    } else if (!is_fused_vsfs) {
        for (const auto& io : outputs) {
            if (io.array_size != 0 || io.index != 0 || io.location >= SM_MAX_MRT) continue;
            int rti = (int)io.location;
            if ((hints.write_mask[rti] & 0xFu) != 0u && hints.blend_en[rti]) early_any_blend = true;
        }
    }
    fs_needs_quad_helpers =
        (body.find("sm_dFdx(") != std::string::npos) ||
        (body.find("sm_dFdy(") != std::string::npos) ||
        (body.find("sm_fwidth(") != std::string::npos) ||
        (body.find("sm_dFdxFine(") != std::string::npos) ||
        (body.find("sm_dFdyFine(") != std::string::npos) ||
        (body.find("sm_fwidthFine(") != std::string::npos) ||
        (body.find("subgroup") != std::string::npos);
    is_wave_a2_shader = (hints.has_wave_a2_m4 || hints.has_adv_blend || hints.has_vrs ||
                                    fs_sem.has_fragment_interlock || fs_sem.has_post_depth_coverage);
    // Universal lossless Tile-SRAM Mode 4 (single dedicated is_mode4_only generator):
    // supports blend, discard, stipple, gl_FragDepth, logic_op, complex stencil, side-effect shaders,
    // plus Wave-A2 features (VRS, conservative raster, custom sample locations, advanced blend, interlock).
    can_general_m4 = (!is_fused_vsfs && !is_mode5_only && (hints.enable_fused_blend || is_wave_a2_shader));
    enable_m4 = is_mode4_only && can_general_m4;
    if (is_mode4_only && !enable_m4) {
        err = "shader not eligible for dedicated Mode-4 module";
        return false;
    }
    // Universal Lean Attachmentless Atomic-Only Mode-4:
    // Vulkan §7.2 guarantees no primitive-order dependency for fragment shader atomics when no
    // color/depth/stencil/depth-bounds attachments, FragDepth, SampleMaskOut, non-atomic UAV writes,
    // or fragment shader interlock are used. Omitting sm_fb_tids, bitonic sort, multi-window radix,
    // and Hi-Z reduces SMEM by >75% and trims VGPR/instruction pressure.
    m4_comm_attachless = (enable_m4 && !is_wave_a2_shader && outputs.empty() &&
                          !hints.depth_test_en && !hints.depth_write_en && !hints.depth_bounds_en &&
                          !hints.stencil_en && !uses_frag_depth && !fs_sem.writes_sample_mask &&
                          fs_has_side_effects && fs_sem.has_atomic_ops &&
                          !fs_sem.has_storage_buffer_write && !fs_sem.has_storage_image_write &&
                          !fs_sem.has_fragment_interlock);
    mode5_eligible = (!is_fused_vsfs && !is_wave_a2_shader && hints.enable_fused_blend && has_discard &&
                                 !early_any_blend && !uses_frag_depth && !fs_has_side_effects &&
                                 !hints.logic_op_en && (hints.depth_write_en || hints.depth_test_en));
    enable_m5 = is_mode5_only;
    if (out_bindless) {
        out_bindless->fused_blend_ok = can_general_m4;
        out_bindless->fused_depth_ok = can_general_m4 && uses_frag_depth;
        out_bindless->mode5_atest_ok = mode5_eligible;
    }

    return true;
}

} // namespace smrast::spirv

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
    smrast::spirv::FragLowerCtx ctx{
        in_spv, sm_set_idx, hints, out_comp_spv, err,
        out_fs_uses_push, out_fs_has_discard, out_fs_writes_depth,
        dyn_ubos, out_fs_batched_push_ok, out_batched_dyn_ubo,
        out_stride_vec4, enable_bindless, out_bindless,
        out_uses_flat_or_primid, fused_vs, out_fused_meta, m5_in
    };
    if (!ctx.prepare()) return false;
    ctx.emit_header();
    ctx.ss << "void main() {\n";
    ctx.ss << "    uint tid = gl_LocalInvocationIndex;\n";
    ctx.ss << "    sm_quad_lane = tid & 3u;\n";
    if (ctx.is_mode5_only) return ctx.emit_mode5();
    bool quads_done = false;
    if (!ctx.emit_quads(quads_done)) return false;
    if (quads_done) return true;
    if (ctx.enable_m4) return ctx.emit_mode4();
    return ctx.emit_opaque_main();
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

bool sm_lower_fragment_spirv_mode2(const std::vector<uint32_t>& in_spv,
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
    SmMode5LowerInput m2{};
    m2.pinned_bl_slots = pinned_bl_slots;
    m2.pinned_batched_push = pinned_batched_push;
    m2.pinned_dyn_ubo = pinned_dyn_ubo;
    m2.target_mode = 2u;
    return sm_lower_fragment_spirv_impl(
        in_spv, spec, sm_set_idx, hints, out_comp_spv, err,
        nullptr, nullptr, nullptr, dyn_ubos, nullptr, nullptr, nullptr,
        enable_bindless, nullptr, nullptr, nullptr, nullptr, &m2);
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

