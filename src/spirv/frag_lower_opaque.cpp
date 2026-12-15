// frag_lower_opaque.cpp — Fragment lowering Mode-0/1 Opaque VisBuf & Null-FS Stencil emitters
#include "frag_lower_internal.h"

namespace smrast::spirv {

bool FragLowerCtx::emit_opaque_main() {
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

} // namespace smrast::spirv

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
       << "float sm_rcp_rn(float x) { precise float r = 1.0 / x; precise float e0 = fma(-x, r, 1.0); r = fma(r, e0, r); precise float e1 = fma(-x, r, 1.0); return fma(r, e1, r); }\n"
       << "float sm_div_rn(float a, float b) { precise float r = sm_rcp_rn(b); precise float q = a * r; precise float rem = fma(-b, q, a); return fma(r, rem, q); }\n"
       << "float sm_interp_depth(float e0, float e1, float e2, float z0, float z1, float z2) {\n"
       << "    precise float p0 = e0 * z0, r0 = fma(e0, z0, -p0), p1 = e1 * z1, r1 = fma(e1, z1, -p1), p2 = e2 * z2, r2 = fma(e2, z2, -p2);\n"
       << "    precise float s01 = p0 + p1, v01 = s01 - p0, e01 = (p0 - (s01 - v01)) + (p1 - v01);\n"
       << "    precise float num_hi = s01 + p2, v012 = num_hi - s01, e012 = (s01 - (num_hi - v012)) + (p2 - v012);\n"
       << "    precise float num_lo = ((e01 + e012) + r0) + (r1 + r2);\n"
       << "    precise float d01 = e0 + e1, vd01 = d01 - e0, ed01 = (e0 - (d01 - vd01)) + (e1 - vd01);\n"
       << "    precise float den_hi = d01 + e2, vd012 = den_hi - d01, den_lo = ed01 + ((d01 - (den_hi - vd012)) + (e2 - vd012));\n"
       << "    precise float inv_den = sm_rcp_rn(den_hi); precise float q0 = num_hi * inv_den; precise float q = fma(inv_den, fma(-den_hi, q0, num_hi), q0);\n"
       << "    precise float rem = (fma(-q, den_hi, num_hi) + num_lo) - q * den_lo;\n"
       << "    return fma(rem, inv_den, q);\n"
       << "}\n"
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
       << "            precise float _e0 = sm_edge_eval(s1, s2, fx, fy);\n"
       << "            precise float _e1 = sm_edge_eval(s2, s0, fx, fy);\n"
       << "            precise float _e2 = sm_edge_eval(s0, s1, fx, fy);\n"
       << "            precise float pz = clamp(sm_interp_depth(_e0, _e1, _e2, ts.v0.z, ts.v1.z, ts.v2.z), 0.0, 1.0);\n"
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
       << "                    float fz_c = pz, rz = sm_depth_px[pidx];\n"
       << "                    uint _dq = (sm_fs.extra_cfg2 >> 18u) & 3u;\n"
       << "                    if (_dq != 0u) { float _s = (_dq == 1u) ? 16777215.0 : 65535.0; fz_c = roundEven(clamp(fz_c, 0.0, 1.0) * _s); rz = roundEven(clamp(rz, 0.0, 1.0) * _s); }\n"
       << "                    if (dop == 0u) dpass = false; else if (dop == 1u) dpass = (fz_c < rz); else if (dop == 2u) dpass = (fz_c == rz);\n"
       << "                    else if (dop == 3u) dpass = (fz_c <= rz); else if (dop == 4u) dpass = (fz_c > rz); else if (dop == 5u) dpass = (fz_c != rz);\n"
       << "                    else if (dop == 6u) dpass = (fz_c >= rz); else dpass = true;\n"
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

