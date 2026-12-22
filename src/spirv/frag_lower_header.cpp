// frag_lower_header.cpp — Fragment lowering GLSL header, descriptor bindings, helpers & VS-quad emit
#include "frag_lower_internal.h"

namespace smrast::spirv {

void FragLowerCtx::emit_header() {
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
    if (use_bindless_set || use_nonuniform_ext) ss << "#extension GL_EXT_nonuniform_qualifier : require\n";
    need_qvb_bda = is_fused_vsfs;
    enable_pstats_bda = (!is_fused_vsfs && !is_mode5_only && hints.enable_pstats_bda);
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
        ss << "layout(constant_id = " << SM_M4_PSTATS_SPEC_ID  << ") const bool SM_M4_PSTATS  = false;\n";
        ss << "layout(constant_id = " << SM_M4_WIN_SPEC_ID     << ") const uint SM_M4_WIN     = 2048u;\n";
        ss << "layout(constant_id = " << SM_M4_CHUNK_SPEC_ID   << ") const uint SM_M4_CHUNK   = 64u;\n";
        ss << "layout(constant_id = " << SM_M4_NWARPS_SPEC_ID  << ") const uint SM_M4_NWARPS  = 8u;\n";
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
    fs_direct_rt0_en = is_fused_vsfs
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
    const char* m4_win_dim   = is_mode4_only ? "SM_M4_WIN"   : "2048";
    const char* m4_chunk_dim = is_mode4_only ? "SM_M4_CHUNK" : "64";
    if (enable_m4) {
        if (!m4_comm_attachless) ss << "shared uint sm_fb_tids[" << m4_win_dim << "];\n";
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
        ss << "shared uint sm_fb_chunk_tids[" << m4_chunk_dim << "];\n";
        if (is_mode4_only || enable_m5) {
            ss << "shared uvec4 sm_fb_idx[" << m4_chunk_dim << "];\n";
            ss << "shared vec4 sm_fb_invw[" << m4_chunk_dim << "];\n";
        }
        ss << "shared vec4 sm_fb_e0[" << m4_chunk_dim << "];\n";
        ss << "shared vec4 sm_fb_e1[" << m4_chunk_dim << "];\n";
        ss << "shared vec4 sm_fb_e2[" << m4_chunk_dim << "];\n";
        ss << "shared vec4 sm_fb_zinv[" << m4_chunk_dim << "];\n";
        ss << "shared vec4 sm_fb_bb[" << m4_chunk_dim << "];\n";
        if (!m4_comm_attachless) ss << "shared vec2 sm_fb_zmm[" << m4_chunk_dim << "];\n";
        ss << "shared uint sm_fb_tl[" << m4_chunk_dim << "];\n";
        if (is_mode4_only && hints.has_vrs) {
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
            const char* m4_nw_dim = is_mode4_only ? "SM_M4_NWARPS" : "8";
            ss << "shared uint sm_fb_sub[" << m4_nw_dim << "][2];\n";
            if (!m4_comm_attachless) {
                ss << "shared float sm_fb_wzmin[" << m4_nw_dim << "];\n";
                ss << "shared float sm_fb_wzmax[" << m4_nw_dim << "];\n";
                ss << "shared float sm_fb_tzmin;\n";
                ss << "shared float sm_fb_tzmax;\n";
                ss << "shared uint sm_fb_wcnt;\n";
            }
        }
    }
    if (is_fused_vsfs) {
        ss << "shared vec4 sm_qv_smem[" << (6u * fused_stride) << "u];\n";
        if (fused_vs_clip_cnt > 0u) {
            ss << "shared float sm_qv_clip[6][" << fused_vs_clip_cnt << "];\n";
            ss << "float sm_vs_gl_ClipDistance[" << fused_vs_clip_cnt << "];\n";
        }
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
    if (fs_has_side_effects) {
        ss << "uint sm_se_zero(uint x) { return 0u; }\n"
           << "int sm_se_zero(int x) { return 0; }\n"
           << "float sm_se_zero(float x) { return 0.0; }\n"
           << "uint64_t sm_se_zero(uint64_t x) { return uint64_t(0); }\n"
           << "int64_t sm_se_zero(int64_t x) { return int64_t(0); }\n";
        if (user_exts.find("GL_ARB_gpu_shader_fp64") != std::string::npos) {
            ss << "double sm_se_zero(double x) { return 0.0; }\n";
        }
        ss << "\n";
    }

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
    ss << "float sm_quant_depth(float z) {\n"
       << "    uint dq = (sm_fs.extra_cfg2 >> 18u) & 3u;\n"
       << "    if (dq == 0u) return z;\n"
       << "    return roundEven(clamp(z, 0.0, 1.0) * ((dq == 1u) ? 16777215.0 : 65535.0));\n"
       << "}\n"
       << "uint sm_depth_key(float z, bool gw) {\n"
       << "    uint dq = (sm_fs.extra_cfg2 >> 18u) & 3u;\n"
       << "    if (dq == 0u) { uint du = floatBitsToUint(z) & 0x7FFFFFFFu; return gw ? (0x3F800000u - du) : du; }\n"
       << "    uint mx = (dq == 1u) ? 16777215u : 65535u;\n"
       << "    uint q = uint(roundEven(clamp(z, 0.0, 1.0) * float(mx)));\n"
       << "    return gw ? (mx - q) : q;\n"
       << "}\n\n";
    if (enable_m4) {
        ss << "bool sm_fb_hiz_cull(uint wv, uint dop, float tz0, float tz1) {\n"
           << "    SmTriSetup zt = sm_tris[wv];\n"
           << "    float tmn = sm_quant_depth(clamp(min(zt.v0.z, min(zt.v1.z, zt.v2.z)), 0.0, 1.0));\n"
           << "    float tmx = sm_quant_depth(clamp(max(zt.v0.z, max(zt.v1.z, zt.v2.z)), 0.0, 1.0));\n"
           << "    return (dop == 1u && tmn >= tz1) || (dop == 3u && tmn > tz1) ||\n"
           << "           (dop == 4u && tmx <= tz0) || (dop == 6u && tmx < tz0) ||\n"
           << "           (dop == 2u && (tmx < tz0 || tmn > tz1));\n"
           << "}\n\n";
    }

    // Determine helper requirements (zero register bloat for opaque RGBA8/BGRA8 or Mode 5!)
    need_logic_op = !is_mode5_only && hints.logic_op_en;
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
           << "}\n"
           << "// Exact silicon-verified NVIDIA CROP linear UNORM8 fixed-point blender\n"
           << "// (0/1,310,720 mismatches across 32-layer alpha blend; 0/1,835,008 across ADD/SUB/RSUB/MIN/MAX/CC):\n"
           << "// quantize src/src1/const via sm_unorm8_hw, blend in [0,255] integer, exact (clamp(p,0,65025)+127)/255.\n"
           << "ivec4 sm_u8_q4(vec4 v) { return ivec4((min(uvec4(4095u), uvec4(clamp(v, 0.0, 1.0) * 4096.0)) * 255u + 2047u) >> 12u); }\n"
           << "ivec4 sm_bf_u8(uint f, ivec4 s, ivec4 d, ivec4 s1, ivec4 bc) {\n"
           << "    if (f == 0u)  return ivec4(0);\n"
           << "    if (f == 1u)  return ivec4(255);\n"
           << "    if (f == 2u)  return s;\n"
           << "    if (f == 3u)  return ivec4(255) - s;\n"
           << "    if (f == 4u)  return d;\n"
           << "    if (f == 5u)  return ivec4(255) - d;\n"
           << "    if (f == 6u)  return ivec4(s.a);\n"
           << "    if (f == 7u)  return ivec4(255 - s.a);\n"
           << "    if (f == 8u)  return ivec4(d.a);\n"
           << "    if (f == 9u)  return ivec4(255 - d.a);\n"
           << "    if (f == 10u) return bc;\n"
           << "    if (f == 11u) return ivec4(255) - bc;\n"
           << "    if (f == 12u) return ivec4(bc.a);\n"
           << "    if (f == 13u) return ivec4(255 - bc.a);\n"
           << "    if (f == 14u) return ivec4(ivec3(min(s.a, 255 - d.a)), 255);\n"
           << "    if (f == 15u) return s1;\n"
           << "    if (f == 16u) return ivec4(255) - s1;\n"
           << "    if (f == 17u) return ivec4(s1.a);\n"
           << "    if (f == 18u) return ivec4(255 - s1.a);\n"
           << "    return ivec4(255);\n"
           << "}\n"
           << "ivec3 sm_bc3_u8(uint op, ivec3 s, ivec3 d, ivec3 sf, ivec3 df) {\n"
           << "    if (op == 3u) return min(s, d);\n"
           << "    if (op == 4u) return max(s, d);\n"
           << "    ivec3 p = (op == 1u) ? (s * sf - d * df) : ((op == 2u) ? (d * df - s * sf) : (s * sf + d * df));\n"
           << "    uvec3 c = uvec3(clamp(p, 0, 65025));\n"
           << "    return ivec3(((c + 127u) * 0x8081u) >> 23u);\n"
           << "}\n"
           << "int sm_bc1_u8(uint op, int s, int d, int sf, int df) {\n"
           << "    if (op == 3u) return min(s, d);\n"
           << "    if (op == 4u) return max(s, d);\n"
           << "    int p = (op == 1u) ? (s * sf - d * df) : ((op == 2u) ? (d * df - s * sf) : (s * sf + d * df));\n"
           << "    uint c = uint(clamp(p, 0, 65025));\n"
           << "    return int(((c + 127u) * 0x8081u) >> 23u);\n"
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

    uses_flat_or_primid = reads_clip_dist || reads_cull_dist ||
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

    // Vulkan Spec (Helper Invocations): helper lanes (and discarded/demoted lanes) must never execute side effects.
    if (fs_has_side_effects) {
        body = smrast::spirv::glsl::guard_side_effect_stmts(body);
    }
    // Wave 3I-4A: Quad-Safe Early-Return on `discard;` / `demote;` (opt-in: ACU shadow foliage discards at tail!).
    kDiscardRet = false;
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
    kNoTrivialFd = false;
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
                    std::string vnm;
                    char swch = '\0';
                    if (smrast::spirv::glsl::parse_trivial_frag_depth(main_slice, vnm, swch)) {
                        uint32_t swc = (swch == 'x') ? 0u : (swch == 'y') ? 1u : (swch == 'z') ? 2u : (swch == 'w') ? 3u : 0u;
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
        if (fused_shared_push) {
            ss << "layout(push_constant, std430) uniform SmFusedPushBlock {\n"
               << "    layout(offset = " << fused_push_base_off << ") uint d[" << fused_push_words << "];\n"
               << "} sm_fpc;\n\n";
        }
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
           << "    if ((sm_fs.mat_filter_id & 3u) != 0u) {\n"
           << "        SmQuadVbU32 _sm_qib = SmQuadVbU32(packUint2x32(uvec2(sm_fs.peel_out_base, sm_fs.peel_out_hdr)));\n"
           << "        uint _ib_tc  = sm_fs.mat_filter_id & 3u;\n"
           << "        uint _ib_sub = (sm_fs.mat_filter_id >> 2u) & 3u;\n"
           << "        uint _ib_i   = sm_fs.ws_cursor_idx + gid;\n"
           << "        uint _raw    = 0u;\n"
           << "        if (_ib_tc == 1u) {\n"
           << "            uint _bo = _ib_sub + (_ib_i << 1u);\n"
           << "            _raw = (_sm_qib.w[_bo >> 2u] >> ((_bo & 2u) << 3u)) & 0xFFFFu;\n"
           << "        } else if (_ib_tc == 2u) {\n"
           << "            _raw = _sm_qib.w[(_ib_sub >> 2u) + _ib_i];\n"
           << "        } else {\n"
           << "            uint _bo = _ib_sub + _ib_i;\n"
           << "            _raw = (_sm_qib.w[_bo >> 2u] >> ((_bo & 3u) << 3u)) & 0xFFu;\n"
           << "        }\n"
           << "        sm_vidx = int(sm_fs.qv_fvert) + int(_raw);\n"
           << "    } else {\n"
           << "        sm_vidx = int(sm_fs.qv_fvert + gid);\n"
           << "    }\n";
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
        if (fused_shared_push) ss << vs_push_init_code;
        if (fused_vs_clip_cnt > 0u) {
            for (uint32_t c = 0u; c < fused_vs_clip_cnt; ++c)
                ss << "    sm_vs_gl_ClipDistance[" << c << "u] = 0.0;\n";
        }
        ss << "    sm_user_vs_main();\n"
           << "    uint base_slot = gid * " << fused_stride << "u;\n"
           << "    sm_qv_smem[base_slot] = sm_gl_Position;\n";
        if (fused_vs_clip_cnt > 0u) {
            for (uint32_t c = 0u; c < fused_vs_clip_cnt; ++c)
                ss << "    sm_qv_clip[gid][" << c << "u] = sm_vs_gl_ClipDistance[" << c << "u];\n";
        }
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


    sp_peel_capable = (has_discard || need_any_blend);
    if ((!sp_peel_capable && !enable_m4) || !need_any_blend) bacc_rts.clear();
    dual_src1 = nullptr;
    for (const auto& io : outputs) {
        if (io.array_size == 0 && io.location == 0 && io.index == 1) { dual_src1 = &io; break; }
    }
    vsfs_can_dclr = (is_fused_vsfs && !hints.blend_en[0] && !hints.logic_op_en && (hints.write_mask[0] & 0xFu) == 0xFu);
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
    ss << "float sm_div_rn(float a, float b) {\n"
       << "    precise float r = sm_rcp_rn(b);\n"
       << "    precise float q = a * r;\n"
       << "    precise float rem = fma(-b, q, a);\n"
       << "    return fma(r, rem, q);\n"
       << "}\n";
    bool has_nopersp_in = false;
    for (const auto& _io : inputs) { if (_io.is_noperspective && !_io.is_flat) { has_nopersp_in = true; break; } }
    if (!is_mode5_only && !is_mode4_only && has_nopersp_in) {
        // Exact IEEE-754 FP32 RTZ FMA & divide via error-free transformations (0 fp64, 0 extensions),
        // matching NVIDIA HW IPA plane-equation evaluation: fma_rtz(fy, b, fma_rtz(fx, a, c)).
        ss << "float sm_fma_rtz(float a, float b, float c) {\n"
           << "    if (c == 0.0) {\n"
           << "        precise float p0 = a * b; uint up0 = floatBitsToUint(p0);\n"
           << "        if ((up0 & 0x7FFFFFFFu) == 0u || (up0 & 0x7F800000u) == 0x7F800000u) return p0;\n"
           << "        precise float pe0 = fma(a, b, -p0);\n"
           << "        if (pe0 != 0.0 && ((up0 ^ floatBitsToUint(pe0)) & 0x80000000u) != 0u) up0 -= 1u;\n"
           << "        return uintBitsToFloat(up0);\n"
           << "    }\n"
           << "    precise float r = fma(a, b, c);\n"
           << "    uint ur = floatBitsToUint(r);\n"
           << "    if ((ur & 0x7FFFFFFFu) == 0u || (ur & 0x7F800000u) == 0x7F800000u) return r;\n"
           << "    precise float p = a * b;\n"
           << "    if (isinf(p) || isnan(p)) return r;\n"
           << "    precise float pe = fma(a, b, -p);\n"
           << "    precise float s = p + c;\n"
           << "    if (isinf(s) || isnan(s)) return r;\n"
           << "    precise float bv = s - p;\n"
           << "    precise float se = (p - (s - bv)) + (c - bv);\n"
           << "    precise float sr = s - r;\n"
           << "    precise float t1 = sr + se, b1 = t1 - sr, e1 = (sr - (t1 - b1)) + (se - b1);\n"
           << "    precise float t2 = t1 + pe, b2 = t2 - t1, e2 = (t1 - (t2 - b2)) + (pe - b2);\n"
           << "    precise float err = (t2 != 0.0) ? t2 : (e1 + e2);\n"
           << "    if (err != 0.0 && ((ur ^ floatBitsToUint(err)) & 0x80000000u) != 0u) ur -= 1u;\n"
           << "    return uintBitsToFloat(ur);\n"
           << "}\n"
           << "float sm_div_rtz(float a, float b) {\n"
           << "    precise float q = sm_div_rn(a, b);\n"
           << "    uint uq = floatBitsToUint(q);\n"
           << "    if ((uq & 0x7FFFFFFFu) == 0u || (uq & 0x7F800000u) == 0x7F800000u) return q;\n"
           << "    precise float rem = fma(-b, q, a);\n"
           << "    if (rem != 0.0 && ((floatBitsToUint(rem) ^ floatBitsToUint(b) ^ uq) & 0x80000000u) != 0u) uq -= 1u;\n"
           << "    return uintBitsToFloat(uq);\n"
           << "}\n"
           << "float sm_det2_kahan(float a, float b, float c, float d) {\n"
           << "    precise float p = c * d;\n"
           << "    return fma(a, b, -p) + fma(-c, d, p);\n"
           << "}\n"
           << "float sm_sub_ipa_g1(float a, float b) {\n"
           << "    // Aligned FP32 subtraction with 1 guard bit and no sticky bit (RTZ), matching NVIDIA HW\n"
           << "    // attribute-setup 25-bit fixed-point differencer (verified 100/100 exact slope on Blackwell).\n"
           << "    uint ua = floatBitsToUint(a), ub = floatBitsToUint(b) ^ 0x80000000u;\n"
           << "    uint ea = (ua >> 23u) & 255u, eb = (ub >> 23u) & 255u;\n"
           << "    if (ea == 0u || eb == 0u || ea == 255u || eb == 255u) return a - b;\n"
           << "    int sa = ((ua >> 31u) != 0u) ? -1 : 1;\n"
           << "    int sb = ((ub >> 31u) != 0u) ? -1 : 1;\n"
           << "    uint ma = (ua & 0x7FFFFFu) | 0x800000u;\n"
           << "    uint mb = (ub & 0x7FFFFFu) | 0x800000u;\n"
           << "    uint em = max(ea, eb);\n"
           << "    uint xa = (ea == em) ? (ma << 1u) : (((em - ea) >= 26u) ? 0u : ((ma << 1u) >> (em - ea)));\n"
           << "    uint xb = (eb == em) ? (mb << 1u) : (((em - eb) >= 26u) ? 0u : ((mb << 1u) >> (em - eb)));\n"
           << "    int sum = sa * int(xa) + sb * int(xb);\n"
           << "    if (sum == 0) return 0.0;\n"
           << "    uint sgn = (sum < 0) ? 0x80000000u : 0u;\n"
           << "    uint mag = uint(abs(sum));\n"
           << "    int msb = findMSB(mag);\n"
           << "    int eo = int(em) + msb - 24;\n"
           << "    if (eo <= 0 || eo >= 255) return a - b;\n"
           << "    uint mo = (msb > 23) ? (mag >> uint(msb - 23)) : (mag << uint(23 - msb));\n"
           << "    return uintBitsToFloat(sgn | (uint(eo) << 23u) | (mo & 0x7FFFFFu));\n"
           << "}\n"
           << "float sm_fma_rtz_k27(float a, float b, float c) {\n"
           << "    // Truncate exact product a*b to K=27 significant bits (NVIDIA HW attribute-setup intercept\n"
           << "    // multiplier precision), then add c with exact FP32 RTZ.\n"
           << "    if (a == 0.0 || b == 0.0) return c;\n"
           << "    precise float p = a * b;\n"
           << "    uint up = floatBitsToUint(p);\n"
           << "    uint ep = (up >> 23u) & 255u;\n"
           << "    if (ep <= 26u || ep == 255u) return sm_fma_rtz(a, b, c);\n"
           << "    precise float pe = fma(a, b, -p);\n"
           << "    uint sgn = up & 0x80000000u;\n"
           << "    precise float ap = abs(p), ape = ((sgn != 0u) ? -pe : pe);\n"
           << "    if (ape < 0.0) {\n"
           << "        uint uap = (up & 0x7FFFFFFFu) - 1u;\n"
           << "        precise float ap2 = uintBitsToFloat(uap);\n"
           << "        ape += (ap - ap2);\n"
           << "        ap = ap2;\n"
           << "        ep = (uap >> 23u) & 255u;\n"
           << "        if (ep <= 26u) return sm_fma_rtz(a, b, c);\n"
           << "    }\n"
           << "    float step27 = uintBitsToFloat((ep - 26u) << 23u);\n"
           << "    float inv_step = uintBitsToFloat((254u - (ep - 26u)) << 23u);\n"
           << "    precise float frac27 = floor(ape * inv_step) * step27;\n"
           << "    precise float hi = uintBitsToFloat(sgn | floatBitsToUint(ap));\n"
           << "    precise float lo = (frac27 != 0.0) ? uintBitsToFloat(sgn | floatBitsToUint(frac27)) : 0.0;\n"
           << "    precise float s1 = hi + c;\n"
           << "    if (isinf(s1) || isnan(s1)) return s1;\n"
           << "    precise float b1 = s1 - hi, e1 = (hi - (s1 - b1)) + (c - b1);\n"
           << "    precise float s2 = s1 + lo, b2 = s2 - s1, e2 = (s1 - (s2 - b2)) + (lo - b2);\n"
           << "    precise float q1 = e1 + e2, b3 = q1 - e1, e3 = (e1 - (q1 - b3)) + (e2 - b3);\n"
           << "    precise float r = s2 + q1;\n"
           << "    uint ur = floatBitsToUint(r);\n"
           << "    if ((ur & 0x7FFFFFFFu) == 0u || (ur & 0x7F800000u) == 0x7F800000u) return r;\n"
           << "    precise float sr = (s2 - r) + q1, bs = sr - (s2 - r), es = ((s2 - r) - (sr - bs)) + (q1 - bs);\n"
           << "    precise float err = (sr != 0.0) ? sr : ((es != 0.0) ? es : e3);\n"
           << "    if (err != 0.0 && ((ur ^ floatBitsToUint(err)) & 0x80000000u) != 0u) ur -= 1u;\n"
           << "    return uintBitsToFloat(ur);\n"
           << "}\n"
           << "vec3 sm_ipa_rtz_plane(float v0, float v1, float v2, vec2 s0, float dx1, float dy1, float dx2, float dy2, float area) {\n"
           << "    if (v0 == v1 && v0 == v2) return vec3(0.0, 0.0, v0);\n"
           << "    precise float dv1 = sm_sub_ipa_g1(v1, v0), dv2 = sm_sub_ipa_g1(v2, v0);\n"
           << "    precise float an = sm_det2_kahan(dv1, dy2, dv2, dy1);\n"
           << "    precise float bn = sm_det2_kahan(dx1, dv2, dx2, dv1);\n"
           << "    precise float a = (an == 0.0) ? 0.0 : sm_div_rtz(an, area);\n"
           << "    precise float b = (bn == 0.0) ? 0.0 : sm_div_rtz(bn, area);\n"
           << "    precise float c = sm_fma_rtz_k27(-s0.x, a, sm_fma_rtz_k27(-s0.y, b, v0));\n"
           << "    return vec3(a, b, c);\n"
           << "}\n"
           << "float sm_ipa_rtz_eval(vec3 abc, float fx, float fy) {\n"
           << "    float t = (abc.x == 0.0) ? abc.z : sm_fma_rtz(fx, abc.x, abc.z);\n"
           << "    return (abc.y == 0.0) ? t : sm_fma_rtz(fy, abc.y, t);\n"
           << "}\n"
        ;
    }
    ss << "float sm_interp_depth_inv(float e0, float e1, float e2, float z0, float z1, float z2, float inv_den) {\n"
       << "    precise float p0 = e0 * z0, r0 = fma(e0, z0, -p0);\n"
       << "    precise float p1 = e1 * z1, r1 = fma(e1, z1, -p1);\n"
       << "    precise float p2 = e2 * z2, r2 = fma(e2, z2, -p2);\n"
       << "    precise float s01 = p0 + p1;\n"
       << "    precise float v01 = s01 - p0;\n"
       << "    precise float e01 = (p0 - (s01 - v01)) + (p1 - v01);\n"
       << "    precise float num_hi = s01 + p2;\n"
       << "    precise float v012 = num_hi - s01;\n"
       << "    precise float e012 = (s01 - (num_hi - v012)) + (p2 - v012);\n"
       << "    precise float num_lo = ((e01 + e012) + r0) + (r1 + r2);\n"
       << "    precise float d01 = e0 + e1;\n"
       << "    precise float vd01 = d01 - e0;\n"
       << "    precise float ed01 = (e0 - (d01 - vd01)) + (e1 - vd01);\n"
       << "    precise float den_hi = d01 + e2;\n"
       << "    precise float vd012 = den_hi - d01;\n"
       << "    precise float den_lo = ed01 + ((d01 - (den_hi - vd012)) + (e2 - vd012));\n"
       << "    precise float q0 = num_hi * inv_den;\n"
       << "    precise float q = fma(inv_den, fma(-den_hi, q0, num_hi), q0);\n"
       << "    precise float rem = (fma(-q, den_hi, num_hi) + num_lo) - q * den_lo;\n"
       << "    return fma(rem, inv_den, q);\n"
       << "}\n";
    ss << "float sm_interp_depth(float e0, float e1, float e2, float z0, float z1, float z2) {\n"
       << "    return sm_interp_depth_inv(e0, e1, e2, z0, z1, z2, sm_rcp_rn((e0 + e1) + e2));\n"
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
       << "    uint dq = (sm_fs.extra_cfg2 >> 18u) & 3u;\n"
       << "    if (dq != 0u) {\n"
       << "        float s = (dq == 1u) ? 16777215.0 : 65535.0;\n"
       << "        fz = roundEven(clamp(fz, 0.0, 1.0) * s);\n"
       << "        rz = roundEven(clamp(rz, 0.0, 1.0) * s);\n"
       << "    }\n"
       << "    if (dop == 0u) return false;\n"
       << "    if (dop == 1u) return (fz <  rz);\n"
       << "    if (dop == 2u) return (fz == rz);\n"
       << "    if (dop == 3u) return (fz <= rz);\n"
       << "    if (dop == 4u) return (fz >  rz);\n"
       << "    if (dop == 5u) return (fz != rz);\n"
       << "    if (dop == 6u) return (fz >= rz);\n"
       << "    return true;\n"
       << "}\n";
    early_stencil = (hints.stencil_en && !has_discard && !uses_frag_depth);
}

} // namespace smrast::spirv
