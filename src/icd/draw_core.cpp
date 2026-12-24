// draw_core.cpp — sm_execute_draw_core entrypoint, fast indirect path, and state setup
#include "draw_local.h"

namespace smrast::icd {

bool DrawCoreCtx::stn_ops_commute() const {
        if (!is_indirect && total_tris <= 1u) return true;
        uint32_t grp = 0u; // 1=wrap(INCR_WRAP/DECR_WRAP), 2=invert, 3=const(ZERO/REPLACE same ref)
        uint32_t const_val = 0xFFFFFFFFu, const_wm = 0xFFFFFFFFu;
        auto chk_face = [&](const VkStencilOpState& s) -> bool {
            uint32_t wm = s.writeMask & 0xFFu;
            if (wm == 0u) return true;
            bool cmp_indep = (s.compareOp == VK_COMPARE_OP_ALWAYS || s.compareOp == VK_COMPARE_OP_NEVER ||
                              ((wm & (s.compareMask & 0xFFu)) == 0u));
            if (!cmp_indep) return false;
            VkStencilOp ops[3] = { s.failOp, s.passOp, s.depthFailOp };
            for (int k = 0; k < 3; ++k) {
                VkStencilOp op = ops[k];
                if (op == VK_STENCIL_OP_KEEP) continue;
                if (op == VK_STENCIL_OP_INCREMENT_AND_WRAP || op == VK_STENCIL_OP_DECREMENT_AND_WRAP) {
                    if (grp != 0u && grp != 1u) return false;
                    if (const_wm != 0xFFFFFFFFu && const_wm != wm) return false;
                    grp = 1u; const_wm = wm;
                } else if (op == VK_STENCIL_OP_INVERT) {
                    if (grp != 0u && grp != 2u) return false;
                    grp = 2u;
                } else if (op == VK_STENCIL_OP_ZERO || op == VK_STENCIL_OP_REPLACE) {
                    uint32_t v = (op == VK_STENCIL_OP_ZERO) ? 0u : (s.reference & 0xFFu);
                    if (grp != 0u && grp != 3u) return false;
                    if (const_val != 0xFFFFFFFFu && (const_val != v || const_wm != wm)) return false;
                    grp = 3u; const_val = v; const_wm = wm;
                } else {
                    return false; // INCR_SAT / DECR_SAT are non-commutative across interleaved ++/--!
                }
            }
            return true;
        };
        if (!(eff_cull & VK_CULL_MODE_FRONT_BIT) && !chk_face(eff_sf)) return false;
        if (!(eff_cull & VK_CULL_MODE_BACK_BIT)  && !chk_face(eff_sb)) return false;
        return true;
}

bool DrawCoreCtx::setup_state() {
    if (is_mesh_draw) {
        if (!pipe->has_mesh || !pipe->mesh_comp_pipe) return true;
        if (!mesh_args->is_indirect && (mesh_args->gx == 0u || mesh_args->gy == 0u || mesh_args->gz == 0u)) return true;
    } else {
        if (!pipe->vs_comp_pipe && !pipe->has_dyn_vtx_input) return true;
    }
    dmask = pipe->dyn_state_mask;
    const uint32_t dmask2 = pipe->dyn_state_mask2;
    eff_rast_discard = ((dmask & (1u << 19u)) && scb->has_dyn_rast_discard) ? scb->dyn_rast_discard : pipe->rasterizer_discard;
    do_xfb = (!is_mesh_draw && scb->xfb_active && pipe->has_xfb);
    pstats_active = (scb->active_pstats_qp != nullptr && scb->active_pstats_qp->occ_bda != 0ULL);
    pstats_fs_active = (pstats_active && ((scb->active_pstats_qp->pstats_flags & VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT) != 0u));
    pgen_active = (scb->active_pgen_qp != nullptr && scb->active_pgen_qp->occ_bda != 0ULL && scb->active_pgen_stream == 0u);
    mesh_pgen_active = (scb->active_mesh_pgen_qp != nullptr && scb->active_mesh_pgen_qp->occ_bda != 0ULL);
    if (eff_rast_discard && !do_xfb && !pstats_active && !pgen_active && !mesh_pgen_active) return true;
    if (!is_mesh_draw && !is_indirect && (vert_or_idx_count == 0 || instance_count == 0)) return true;

    // VK_EXT_conditional_rendering: 100% pure-compute predicate evaluation inside ind_prep.comp
    // (orthogonal to count_buf so DrawIndexedIndirectCount + SetPredication works cleanly without Hopper Xid 13!).
    cond_real_buf = VK_NULL_HANDLE;
    eff_cond_w_off = 0xFFFFFFFFu;
    if (!is_mesh_draw && scb->cond_render_active && scb->cond_render_buf && scb->cond_render_buf->real_buf) {
        sm_flush_draw_batch(scb);
        if (!is_indirect) {
            uint32_t cmd5[5] = { vert_or_idx_count, instance_count, first_vert_or_idx,
                                 indexed ? (uint32_t)vertex_offset : first_instance, first_instance };
            auto& S0 = dev->rast.slot(0u);
            dev->fn.CmdUpdateBuffer(scb->real_cb, S0.ind_disp_buf, 16640u, 20u, cmd5);
            sm_cb_mark_xfer(scb);
            emit_compute_barrier(scb);
            is_indirect = true;
            ind_real_buf = S0.ind_disp_buf;
            indirect_offset = 16640u;
        }
        cond_real_buf = scb->cond_render_buf->real_buf;
        eff_cond_w_off = ((uint32_t)(scb->cond_render_off >> 2) & 0x3FFFFFFFu) |
                         0x80000000u | (scb->cond_render_inverted ? 0x40000000u : 0u);
    }

    dyn_lr_remapped = false;
    dep_img = nullptr;
    eff_vrs_img = nullptr;
    eff_vrs_tw = 16u; eff_vrs_th = 16u; eff_vrs_mip = 0u; eff_vrs_lay = 0u;
    W = 0; H = 0; num_col = 0;
    if (scb->in_dyn_rendering) {
        uint32_t raw_nc = std::min<uint32_t>(scb->dyn_col_count, SM_MAX_MRT);
        dyn_lr_remapped = scb->has_dyn_att_locs || pipe->has_rend_att_locs;
        if (dyn_lr_remapped) {
            if (scb->has_dyn_att_locs && !pipe->has_rend_att_locs) {
                bool non_id = false;
                for (uint32_t i = 0; i < raw_nc; ++i) if (scb->dyn_att_locs[i] != i) { non_id = true; break; }
                if (non_id) {
                    static std::atomic<bool> s_warned_lr{false};
                    if (!s_warned_lr.exchange(true, std::memory_order_relaxed))
                        fprintf(stderr, "[SmRast WARN] non-identity vkCmdSetRenderingAttachmentLocationsKHR on pipeline without VkRenderingAttachmentLocationInfo (violates VUID-09529)\n");
                }
            }
            for (uint32_t i = 0; i < SM_MAX_MRT; ++i) loc_to_att[i] = 0xFFFFFFFFu;
            const uint32_t* map_arr = scb->has_dyn_att_locs ? scb->dyn_att_locs : pipe->rend_att_locs;
            for (uint32_t att = 0; att < raw_nc; ++att) {
                uint32_t loc = map_arr[att];
                if (loc < SM_MAX_MRT) {
                    col_imgs[loc]  = scb->dyn_col_imgs[att];
                    col_views[loc] = scb->dyn_col_views[att];
                    loc_to_att[loc] = att;
                    num_col = std::max(num_col, loc + 1u);
                }
            }
        } else {
            num_col = raw_nc;
            for (uint32_t i = 0; i < num_col; ++i) {
                col_imgs[i]  = scb->dyn_col_imgs[i];
                col_views[i] = scb->dyn_col_views[i];
                loc_to_att[i] = i;
            }
        }
        dep_img = scb->dyn_dep_img;
        if (scb->dyn_vrs_img) {
            eff_vrs_img = scb->dyn_vrs_img;
            eff_vrs_tw  = scb->dyn_vrs_texel_w;
            eff_vrs_th  = scb->dyn_vrs_texel_h;
            eff_vrs_mip = scb->dyn_vrs_view ? scb->dyn_vrs_view->base_mip : 0u;
            eff_vrs_lay = scb->dyn_vrs_view ? scb->dyn_vrs_view->base_layer : 0u;
        }
        W = scb->dyn_w; H = scb->dyn_h;
    } else if (scb->cur_rp && scb->cur_fb) {
        auto* rp = scb->cur_rp;
        auto* fb = scb->cur_fb;
        W = fb->width; H = fb->height;
        const SmSubpassDesc* spd = (scb->cur_subpass < rp->subpasses.size()) ? &rp->subpasses[scb->cur_subpass] : nullptr;
        uint32_t nc = spd ? spd->color_attach_count : rp->color_attach_count;
        num_col = std::min<uint32_t>(nc, SM_MAX_MRT);
        for (uint32_t i = 0; i < num_col; ++i) {
            int idx = spd ? spd->color_attach_idxs[i] : rp->color_attach_idxs[i];
            if (idx >= 0 && idx < (int)fb->attachments.size()) {
                col_imgs[i]  = fb->attachments[idx]->image;
                col_views[i] = fb->attachments[idx];
            }
        }
        int didx = spd ? spd->depth_attach_idx : rp->depth_attach_idx;
        dep_img = (didx >= 0 && didx < (int)fb->attachments.size()) ? fb->attachments[didx]->image : nullptr;
        if (spd && spd->vrs_attach_idx >= 0 && spd->vrs_attach_idx < (int)fb->attachments.size()) {
            SmImageView* viv = fb->attachments[spd->vrs_attach_idx];
            if (viv && viv->image) {
                eff_vrs_img = viv->image;
                eff_vrs_tw  = spd->vrs_texel_w;
                eff_vrs_th  = spd->vrs_texel_h;
                eff_vrs_mip = viv->base_mip;
                eff_vrs_lay = viv->base_layer;
            }
        }
    } else {
        return true;
    }

    VkPrimitiveTopology eff_topo = ((dmask & (1u << 11u)) && scb->has_dyn_topo) ? scb->dyn_topo : pipe->topology;
    topo_code = 0;
    tris_per_inst = 0; verts_per_inst = 0; total_verts = 0; total_tris = 0;
    if (eff_topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP)               topo_code = 1;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN)            topo_code = 2;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_LINE_LIST)               topo_code = 3;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP)              topo_code = 4;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_POINT_LIST)              topo_code = 5;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY)     topo_code = 6;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY)    topo_code = 7;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY) topo_code = 8;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY)topo_code = 9;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST)                   topo_code = 10;
    if (is_mesh_draw) {
        topo_code = pipe->mesh_out_topo;
        total_verts = 65536u;
        total_tris  = 65536u;
    } else if (!is_indirect) {
        if (topo_code == 10) {
            uint32_t icp = std::max(1u, pipe->patch_control_points);
            if (vert_or_idx_count < icp) return true;
            tris_per_inst = vert_or_idx_count / icp; verts_per_inst = tris_per_inst * icp;
        } else if (topo_code == 0) {
            if (vert_or_idx_count < 3) return true;
            tris_per_inst = vert_or_idx_count / 3; verts_per_inst = tris_per_inst * 3;
        } else if (topo_code == 1 || topo_code == 2) {
            if (vert_or_idx_count < 3) return true;
            tris_per_inst = vert_or_idx_count - 2; verts_per_inst = vert_or_idx_count;
        } else if (topo_code == 3) {
            if (vert_or_idx_count < 2) return true;
            tris_per_inst = vert_or_idx_count / 2; verts_per_inst = tris_per_inst * 2;
        } else if (topo_code == 4) {
            if (vert_or_idx_count < 2) return true;
            tris_per_inst = vert_or_idx_count - 1; verts_per_inst = vert_or_idx_count;
        } else if (topo_code == 5) {
            tris_per_inst = vert_or_idx_count; verts_per_inst = vert_or_idx_count;
        } else if (topo_code == 6) {
            if (vert_or_idx_count < 4) return true;
            tris_per_inst = vert_or_idx_count / 4; verts_per_inst = tris_per_inst * 4;
        } else if (topo_code == 7) {
            if (vert_or_idx_count < 4) return true;
            tris_per_inst = vert_or_idx_count - 3; verts_per_inst = vert_or_idx_count;
        } else if (topo_code == 8) {
            if (vert_or_idx_count < 6) return true;
            tris_per_inst = vert_or_idx_count / 6; verts_per_inst = tris_per_inst * 6;
        } else { // TRIANGLE_STRIP_WITH_ADJACENCY
            if (vert_or_idx_count < 6) return true;
            tris_per_inst = (vert_or_idx_count - 4) / 2; verts_per_inst = vert_or_idx_count;
        }
        if (tris_per_inst == 0) return true;
        uint32_t max_inst_v = SM_MAX_DRAW_VERTS / verts_per_inst;
        uint32_t max_inst_t = SM_MAX_DRAW_TRIS / tris_per_inst;
        uint32_t eff_inst = std::min(instance_count, std::max(1u, std::min(max_inst_v, max_inst_t)));
        total_verts = std::min(verts_per_inst * eff_inst, SM_MAX_DRAW_VERTS);
        total_tris  = std::min(tris_per_inst  * eff_inst, SM_MAX_DRAW_TRIS);
    }

    // Wave A1: Exact GPU-ordered PipelineStatistics & PrimitivesGenerated counters (including with rasterizerDiscardEnable!)
    if (!is_mesh_draw && !is_indirect && (pstats_active || pgen_active)) {
        const bool q_use_tess = (pipe->has_tess && pipe->tes_comp_pipe != VK_NULL_HANDLE);
        const bool q_use_gs   = (pipe->has_gs && pipe->gs_comp_pipe != VK_NULL_HANDLE);
        if (pstats_active) {
            uint32_t pf = scb->active_pstats_qp->pstats_flags;
            uint32_t qvals[16] = {};
            uint32_t qmask = 0u;
            if (pf & VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT)   { qvals[0] = vert_or_idx_count * instance_count; qmask |= (1u << 0u); }
            if (pf & VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT) { qvals[1] = total_tris; qmask |= (1u << 1u); }
            if (pf & VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT) { qvals[2] = total_verts; qmask |= (1u << 2u); }
            if (q_use_gs && (pf & VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT)) { qvals[3] = total_tris * std::max(1u, pipe->gs_invocations); qmask |= (1u << 3u); }
            if (q_use_gs && (pf & VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT))  { qvals[4] = total_tris; qmask |= (1u << 4u); }
            if (!eff_rast_discard && (pf & VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT)) { qvals[5] = total_tris; qmask |= (1u << 5u); }
            if (!eff_rast_discard && (pf & VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT))  { qvals[6] = total_tris; qmask |= (1u << 6u); }
            if (q_use_tess && pipe->has_tcs && (pf & VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_CONTROL_SHADER_PATCHES_BIT)) { qvals[8] = total_tris; qmask |= (1u << 8u); }
            if (q_use_tess && (pf & VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_EVALUATION_SHADER_INVOCATIONS_BIT)) { qvals[9] = total_tris * 3u; qmask |= (1u << 9u); }
            if (qmask != 0u) {
                sm_flush_draw_batch(scb);
                sm_emit_qadd(scb, scb->active_pstats_qp->occ_bda, scb->active_pstats_idx * 16u, qmask, qvals);
            }
        }
        if (pgen_active && total_tris > 0u) {
            uint32_t qvals[16] = {};
            qvals[0] = total_tris;
            sm_flush_draw_batch(scb);
            sm_emit_qadd(scb, scb->active_pgen_qp->occ_bda, scb->active_pgen_idx * 4u, 1u, qvals);
        }
    }
    if (eff_rast_discard && !do_xfb && !(is_mesh_draw && (pstats_active || pgen_active || mesh_pgen_active))) return true;

    bool has_any_attach = (dep_img != nullptr);
    for (uint32_t r = 0; !has_any_attach && r < num_col; ++r)
        if (col_imgs[r] != nullptr) has_any_attach = true;
    pass_msaa = (dep_img && dep_img->msaa_scale > 1u) ? dep_img->msaa_scale : 1u;
    pass_msaa_2x = (dep_img && dep_img->msaa_scale > 1u && dep_img->samples == VK_SAMPLE_COUNT_2_BIT);
    for (uint32_t r = 0; pass_msaa == 1u && r < num_col; ++r) {
        if (col_imgs[r] && col_imgs[r]->msaa_scale > 1u) {
            pass_msaa = col_imgs[r]->msaa_scale;
            pass_msaa_2x = (col_imgs[r]->samples == VK_SAMPLE_COUNT_2_BIT);
        }
    }
    // Core variableMultisampleRate: attachmentless subpasses honor pipe->rasterization_samples (2x/4x)!
    if (!has_any_attach && pipe->rasterization_samples > VK_SAMPLE_COUNT_1_BIT) {
        pass_msaa = 2u;
        pass_msaa_2x = (pipe->rasterization_samples == VK_SAMPLE_COUNT_2_BIT);
        W = std::min(W * pass_msaa, 8192u);
        H = std::min(H * pass_msaa, 8192u);
    }
    bool vp_from_app = false;
    vp = {};
    if ((dmask & (1u << 0u)) || !pipe->has_static_vp) {
        if (scb->has_vp) { vp = scb->cur_vp; vp_from_app = true; }
        else if (pipe->has_static_vp) { vp = pipe->static_vp; vp_from_app = true; }
        else { vp = VkViewport{0, 0, (float)W, (float)H, 0.0f, 1.0f}; }
    } else {
        vp = pipe->static_vp; vp_from_app = true;
    }
    if (vp_from_app && pass_msaa > 1u) {
        vp.x *= (float)pass_msaa; vp.y *= (float)pass_msaa;
        vp.width *= (float)pass_msaa; vp.height *= (float)pass_msaa;
    }
    bool sc_from_app = false;
    sc = {};
    if ((dmask & (1u << 1u)) || !pipe->has_static_scissor) {
        if (scb->has_scissor) { sc = scb->cur_scissor; sc_from_app = true; }
        else if (pipe->has_static_scissor) { sc = pipe->static_scissor; sc_from_app = true; }
        else { sc = VkRect2D{{0, 0}, {W, H}}; }
    } else {
        sc = pipe->static_scissor; sc_from_app = true;
    }
    if (sc_from_app && pass_msaa > 1u) {
        sc.offset.x = (int32_t)std::clamp<int64_t>((int64_t)sc.offset.x * pass_msaa, -(int64_t)W, (int64_t)W);
        sc.offset.y = (int32_t)std::clamp<int64_t>((int64_t)sc.offset.y * pass_msaa, -(int64_t)H, (int64_t)H);
        sc.extent.width  = (uint32_t)std::min<uint64_t>((uint64_t)sc.extent.width  * pass_msaa, (uint64_t)W * 2u);
        sc.extent.height = (uint32_t)std::min<uint64_t>((uint64_t)sc.extent.height * pass_msaa, (uint64_t)H * 2u);
    }
    if (!has_any_attach) {
        double vpw = std::max((double)vp.x, (double)vp.x + (double)vp.width);
        double vph = std::max((double)vp.y, (double)vp.y + (double)vp.height);
        if (sc_from_app) {
            double scw = std::max(0.0, (double)sc.offset.x + (double)sc.extent.width);
            double sch = std::max(0.0, (double)sc.offset.y + (double)sc.extent.height);
            vpw = std::min(vpw, scw);
            vph = std::min(vph, sch);
        }
        uint32_t vw = (uint32_t)std::clamp<int64_t>((int64_t)std::ceil(vpw), 1, 16384);
        uint32_t vh = (uint32_t)std::clamp<int64_t>((int64_t)std::ceil(vph), 1, 16384);
        W = std::min(W, vw);
        H = std::min(H, vh);
    }
    use_tess = (!is_mesh_draw && pipe->has_tess && pipe->tes_comp_pipe != VK_NULL_HANDLE);
    use_gs = (!is_mesh_draw && pipe->has_gs && pipe->gs_comp_pipe != VK_NULL_HANDLE);
    use_mesh = (is_mesh_draw && pipe->has_mesh && pipe->mesh_comp_pipe != VK_NULL_HANDLE);
    static const bool kNoGsLayerBypass = (getenv("SMRAST_NO_GS_LAYER_BYPASS") != nullptr && atoi(getenv("SMRAST_NO_GS_LAYER_BYPASS")) != 0);
    const uint32_t eff_vstride_cand = std::max(pipe->vs_out_stride_vec4, pipe->vert_stride_vec4);
    const bool gs_prim_restart = ((dmask & (1u << 21u)) && scb->has_dyn_prim_restart) ? scb->dyn_prim_restart : pipe->prim_restart;
    gs_bypass_layer = (!kNoGsLayerBypass && scb->layered_stack_in_draw && use_gs && !use_tess && !use_mesh &&
pipe->gs_passthrough_layer && !is_indirect && !do_xfb && topo_code <= 1u &&
!(indexed && gs_prim_restart) && !(topo_code == 1u && pipe->fs_uses_flat_or_primid) &&
dep_img == nullptr && scb->layered_stack_h < 16384u && scb->layered_stack_lc < 512u &&
pipe->gs_layer_in_loc + 1u < eff_vstride_cand && eff_vstride_cand <= SM_MAX_VERT_STRIDE_VEC4);
    eff_vstride = gs_bypass_layer ? eff_vstride_cand : pipe->vert_stride_vec4;
    if (gs_bypass_layer) use_gs = false;
    use_emit = (use_tess || use_gs || use_mesh);
    const bool huge_attachless = (!has_any_attach && (W > 4096u || H > 4096u));
    const bool skip_huge_vis = (!has_any_attach && (W > 8192u || H > 8192u) && pipe->fs_sem.has_side_effects());
    rslot = (use_emit || scb->layered_stack_in_draw || do_xfb || scb->cond_render_active || huge_attachless) ? 0u : scb->cur_rast_slot;
    sm_ensure_slot_vis_ready(scb, W, scb->layered_stack_in_draw ? (scb->layered_stack_h * scb->layered_stack_lc) : H, 0u, !skip_huge_vis);
    const auto& S_init       = dev->rast.slot(0u);
    tx = (W + 15) / 16; ty = (H + 15) / 16;
    dep_buf = dep_img ? dep_img->attach_buf : dev->rast.dummy_buf;
    if (dep_img && dep_img->has_stencil && dep_img->stencil_buf == VK_NULL_HANDLE) sm_ensure_image_stencil_buf(dev, dep_img);
    stn_buf = (dep_img && dep_img->stencil_buf) ? dep_img->stencil_buf : dev->rast.dummy_buf;
    sc_x0 = (int)std::clamp<int64_t>((int64_t)sc.offset.x, 0, (int64_t)W);
    sc_y0 = (int)std::clamp<int64_t>((int64_t)sc.offset.y, 0, (int64_t)H);
    sc_x1 = (int)std::clamp<int64_t>((int64_t)sc.offset.x + (int64_t)sc.extent.width,  0, (int64_t)W);
    sc_y1 = (int)std::clamp<int64_t>((int64_t)sc.offset.y + (int64_t)sc.extent.height, 0, (int64_t)H);

    eff_cull = ((dmask & (1u << 9u))  && scb->has_dyn_cull)            ? scb->dyn_cull            : pipe->cull_mode;
    eff_ff = ((dmask & (1u << 10u)) && scb->has_dyn_front_face)      ? scb->dyn_front_face      : pipe->front_face;
    eff_dtest = ((dmask & (1u << 13u)) && scb->has_dyn_depth_test)      ? scb->dyn_depth_test      : pipe->depth_test;
    eff_dwrite = (((dmask & (1u << 14u)) && scb->has_dyn_depth_write)    ? scb->dyn_depth_write     : pipe->depth_write) && eff_dtest;
    eff_dop = ((dmask & (1u << 15u)) && scb->has_dyn_depth_op)        ? scb->dyn_depth_op        : pipe->depth_op;
    eff_db_en = (((dmask & (1u << 16u)) && scb->has_dyn_depth_bounds_en) ? scb->dyn_depth_bounds_en : pipe->depth_bounds_test) && (dep_img != nullptr);
    eff_min_db = ((dmask & (1u << 5u))  && scb->has_dyn_depth_bounds)    ? scb->dyn_min_depth_bounds : pipe->min_depth_bounds;
    eff_max_db = ((dmask & (1u << 5u))  && scb->has_dyn_depth_bounds)    ? scb->dyn_max_depth_bounds : pipe->max_depth_bounds;
    eff_stest = (((dmask & (1u << 17u)) && scb->has_dyn_stencil_test)   ? scb->dyn_stencil_test    : pipe->stencil_test) && (dep_img != nullptr && dep_img->has_stencil && dep_img->stencil_buf != VK_NULL_HANDLE);
    bool eff_dbias_en        = ((dmask & (1u << 20u)) && scb->has_dyn_depth_bias_en)   ? scb->dyn_depth_bias_en   : pipe->depth_bias_enable;
    eff_dbias_const = ((dmask & (1u << 3u))  && scb->has_dyn_depth_bias)      ? scb->dyn_depth_bias_const : pipe->depth_bias_const;
    eff_dbias_clamp = ((dmask & (1u << 3u))  && scb->has_dyn_depth_bias)      ? scb->dyn_depth_bias_clamp : pipe->depth_bias_clamp;
    eff_dbias_slope = ((dmask & (1u << 3u))  && scb->has_dyn_depth_bias)      ? scb->dyn_depth_bias_slope : pipe->depth_bias_slope;
    eff_dbias_repr = ((dmask & (1u << 3u)) && scb->has_dyn_depth_bias_repr)
? scb->dyn_depth_bias_repr : pipe->depth_bias_repr;
    eff_dbias_active = eff_dbias_en && (dep_img != nullptr) && (eff_dbias_const != 0.0f || eff_dbias_slope != 0.0f);
    eff_dbias_float = eff_dbias_active && (eff_dbias_repr == VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT);
    bool any_cwe_disabled = false;
    for (uint32_t r = 0; r < SM_MAX_MRT; ++r) {
        uint32_t att = loc_to_att[r];
        if (att >= SM_MAX_MRT) { eff_cwm[r] = 0u; continue; }
        bool cwe = ((dmask2 & (1u << 0u)) && scb->has_dyn_cwe)
                   ? ((att < scb->dyn_cwe_cnt) ? scb->dyn_cwe[att] : true)
                   : pipe->color_write_enable[att];
        eff_cwm[r] = cwe ? (pipe->color_write_mask[att] & 0xFu) : 0u;
        if (!cwe) any_cwe_disabled = true;
    }
    // Wave A2: Conservative Raster, Custom Sample Locations, VRS, Advanced Blend, ROV Interlock, Post-Depth Coverage
    eff_cons_mode = pipe->cons_rast_mode;
    eff_cons_extra = (eff_cons_mode == 1u) ? pipe->cons_over_extra : 0.0f;
    eff_sample_locs_en = ((dmask2 & (1u << 9u)) && scb->has_dyn_sample_locs_en) ? scb->dyn_sample_locs_en : pipe->sample_locs_en;
    if ((dmask2 & (1u << 5u)) && scb->has_dyn_sample_locs) {
        memcpy(eff_sample_locs, scb->dyn_sample_locs, sizeof(eff_sample_locs));
    } else {
        memcpy(eff_sample_locs, pipe->sample_locs, sizeof(eff_sample_locs));
    }
    eff_vrs_w = ((dmask2 & (1u << 6u)) && scb->has_dyn_vrs) ? scb->dyn_vrs_w : pipe->vrs_w;
    eff_vrs_h = ((dmask2 & (1u << 6u)) && scb->has_dyn_vrs) ? scb->dyn_vrs_h : pipe->vrs_h;
    eff_vrs_comb0 = ((dmask2 & (1u << 6u)) && scb->has_dyn_vrs) ? scb->dyn_vrs_comb[0] : pipe->vrs_comb[0];
    eff_vrs_comb1 = ((dmask2 & (1u << 6u)) && scb->has_dyn_vrs) ? scb->dyn_vrs_comb[1] : pipe->vrs_comb[1];
    if (eff_vrs_img && eff_vrs_img->real_img) {
        sm_ensure_image_attach_buf(dev, eff_vrs_img);
        if (!eff_vrs_img->linear_aliased) {
            sm_flush_draw_batch(scb);
            sm_sync_image_to_attach(scb, eff_vrs_img, VK_IMAGE_LAYOUT_GENERAL, eff_vrs_mip, eff_vrs_lay);
        }
    }
    eff_vrs_active = (eff_vrs_w > 1u || eff_vrs_h > 1u || pipe->vs_writes_prim_vrs ||
(eff_vrs_img != nullptr && eff_vrs_img->attach_bda != 0ULL));
    wave_a2_m4 = (pipe->fs_comp_pipe != VK_NULL_HANDLE && !pipe->is_null_fs_stencil &&
(eff_cons_mode != 0u || eff_sample_locs_en || eff_vrs_active ||
pipe->has_adv_blend || pipe->fs_sem.has_fragment_interlock ||
pipe->fs_sem.has_post_depth_coverage));
    cons_pad = 0u;
    if (eff_cons_mode == 1u) cons_pad = (eff_cons_extra > 0.5f) ? 3u : 2u;
    else if (eff_sample_locs_en) cons_pad = 1u;
    eff_drect_en = ((dmask2 & (1u << 2u)) && scb->has_dyn_drect_en) ? scb->dyn_drect_en : pipe->discard_rect_enable;
    eff_drect_excl = (((dmask2 & (1u << 3u)) && scb->has_dyn_drect_mode) ? scb->dyn_drect_mode : pipe->discard_rect_mode) == VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT;
    eff_drect_cnt = pipe->discard_rect_count;
    if (eff_drect_en) {
        if ((dmask2 & (1u << 1u)) && scb->has_dyn_drect) {
            if (eff_drect_cnt == 0u && scb->dyn_drect_mask != 0u)
                eff_drect_cnt = (uint32_t)(32 - __builtin_clz(scb->dyn_drect_mask));
            eff_drect_cnt = std::min(eff_drect_cnt, 8u);
            for (uint32_t k = 0; k < eff_drect_cnt; ++k)
                eff_drects[k] = (scb->dyn_drect_mask & (1u << k)) ? scb->dyn_drects[k] : pipe->discard_rects[k];
        } else {
            eff_drect_cnt = std::min(eff_drect_cnt, 8u);
            for (uint32_t k = 0; k < eff_drect_cnt; ++k) eff_drects[k] = pipe->discard_rects[k];
        }
    }
    dyn_vs = nullptr;
    if (pipe->has_dyn_vtx_input && scb->has_dyn_vtx_input) {
        dyn_vs = sm_get_dyn_vs_pipe(dev, pipe, scb->dyn_vtx_input, scb->dyn_vtx_input_hash);
    }
    if (!use_mesh && !dyn_vs && !pipe->vs_comp_pipe) return true;
    eff_used_vb_mask = dyn_vs ? dyn_vs->used_vb_mask : pipe->used_vb_mask;
    eff_vtx_inst_mask = dyn_vs ? dyn_vs->inst_mask    : pipe->vtx_inst_rate_mask;
    eff_vtx_base_strides = dyn_vs ? dyn_vs->strides      : pipe->vtx_binding_strides;
    wave_a1_no_fast = (eff_drect_en || pstats_fs_active || (dyn_vs != nullptr) || any_cwe_disabled ||
pipe->alpha_to_one || wave_a2_m4 || dyn_lr_remapped);
    eff_prim_restart = ((dmask & (1u << 21u)) && scb->has_dyn_prim_restart)    ? scb->dyn_prim_restart    : pipe->prim_restart;
    eff_line_width = ((dmask & (1u << 2u))  && scb->has_dyn_line_width)      ? scb->dyn_line_width      : pipe->line_width;
    use_late_z = (pipe->fs_writes_depth && eff_dtest && dep_img != nullptr);
    occ_active = (scb->active_occ_qp != nullptr && scb->active_occ_qp->occ_buf != VK_NULL_HANDLE);
    bin_topo_code = use_mesh ? pipe->mesh_out_topo : (use_gs ? pipe->gs_out_topo : (use_tess ? pipe->tes_out_topo : topo_code));
    poly_non_fill = ((bin_topo_code <= 2u || bin_topo_code == 8u || bin_topo_code == 9u) && pipe->polygon_mode != VK_POLYGON_MODE_FILL);
    use_prim_bin = ((bin_topo_code >= 3u && bin_topo_code <= 7u) || poly_non_fill);
    // v2.0 Step 4.1: Spec-exact viewport clip intersection for filled triangles!
    // Vulkan/DX11 frustum clipping (-w<=x,y<=w) guarantees every rasterized fragment lies inside viewport [vx0,vx1]x[vy0,vy1].
    // Intersecting scissor with viewport both eliminates guard-band bleed across shadow-atlas quadrants AND gives
    // WaveRT exact disjoint tile-bboxes (tx0..ty1) so multi-cascade shadow passes execute concurrently in WaveRT(N=3..4)!
    if (!use_prim_bin && !(vp.x == 0.0f && vp.y == 0.0f && vp.width == (float)W && vp.height == (float)H)) {
        float vx0 = std::min(vp.x, vp.x + vp.width);
        float vx1 = std::max(vp.x, vp.x + vp.width);
        float vy0 = std::min(vp.y, vp.y + vp.height);
        float vy1 = std::max(vp.y, vp.y + vp.height);
        int ivx0 = (int)std::clamp<int64_t>((int64_t)std::floor(vx0), 0, (int64_t)W);
        int ivy0 = (int)std::clamp<int64_t>((int64_t)std::floor(vy0), 0, (int64_t)H);
        int ivx1 = (int)std::clamp<int64_t>((int64_t)std::ceil(vx1),  0, (int64_t)W);
        int ivy1 = (int)std::clamp<int64_t>((int64_t)std::ceil(vy1),  0, (int64_t)H);
        sc_x0 = std::max(sc_x0, ivx0);
        sc_y0 = std::max(sc_y0, ivy0);
        sc_x1 = std::min(sc_x1, ivx1);
        sc_y1 = std::min(sc_y1, ivy1);
    }
    bin_sc_y0 = sc_y0; bin_sc_y1 = sc_y1;
    if (scb->layered_stack_in_draw) {
        H = scb->layered_stack_h * scb->layered_stack_lc;
        ty = (H + 15u) / 16u;
        sc_y0 = 0;
        sc_y1 = (int)H;
    }
    is_line_draw = (bin_topo_code == 3u || bin_topo_code == 4u || bin_topo_code == 6u || bin_topo_code == 7u ||
(poly_non_fill && pipe->polygon_mode == VK_POLYGON_MODE_LINE));
    eff_line_mode = 0u;
    if (is_line_draw) {
        if (pipe->line_rast_mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM_EXT) eff_line_mode = 1u;
        else if (pipe->line_rast_mode == VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_EXT) eff_line_mode = 2u;
    }
    eff_line_stipple_en = is_line_draw && pipe->line_stipple_enable;
    uint32_t eff_stipple_factor  = eff_line_stipple_en
        ? std::clamp(((dmask & (1u << 22u)) && scb->has_dyn_line_stipple) ? scb->dyn_line_stipple_factor : pipe->line_stipple_factor, 1u, 256u)
        : 1u;
    uint16_t eff_stipple_pattern = eff_line_stipple_en
        ? (((dmask & (1u << 22u)) && scb->has_dyn_line_stipple) ? scb->dyn_line_stipple_pattern : pipe->line_stipple_pattern)
        : 0xFFFFu;
    eff_line_stipple_cfg = (uint32_t)eff_stipple_pattern |
((eff_stipple_factor & 0x1FFu) << 16u) |
(eff_line_stipple_en ? (1u << 25u) : 0u) |
((is_line_draw && eff_line_mode == 2u) ? (1u << 26u) : 0u);

    if (!pipe->fs_comp_pipe && !occ_active && !eff_drect_en && !do_xfb && (!eff_dwrite || dep_img == nullptr)) return true;
    if (eff_dwrite && dep_img) { dep_img->attach_dirty = true; scb->pass_wrote_dep = true; }
    can_use_hiz = (dep_img != nullptr && dep_img->hiz_valid && dep_img->hiz_buf != VK_NULL_HANDLE &&
dep_img->hiz_tx == tx && dep_img->hiz_ty == ty);
    any_blend = false;
    for (uint32_t r = 0; r < num_col; ++r) {
        uint32_t att = loc_to_att[r];
        if (att < SM_MAX_MRT && col_imgs[r] && pipe->blend_enable[att] && !pipe->logic_op_enable && eff_cwm[r] != 0u) {
            bool is_adv = (sm_encode_blend_op(pipe->color_blend_op[att]) >= 16u ||
                           sm_encode_blend_op(pipe->alpha_blend_op[att]) >= 16u);
            bool noop_blend = !is_adv &&
                              (pipe->src_color_blend[att] == VK_BLEND_FACTOR_ONE &&
                               pipe->dst_color_blend[att] == VK_BLEND_FACTOR_ZERO &&
                               pipe->color_blend_op[att]  == VK_BLEND_OP_ADD &&
                               pipe->src_alpha_blend[att] == VK_BLEND_FACTOR_ONE &&
                               pipe->dst_alpha_blend[att] == VK_BLEND_FACTOR_ZERO &&
                               pipe->alpha_blend_op[att]  == VK_BLEND_OP_ADD);
            if (!noop_blend) { any_blend = true; break; }
        }
    }
    dyn_off_fit = (pipe->layout->sm_set_index <= 8u &&
scb->push_size <= ((pipe->fs_batched_push_ok || pipe->vs_batched_push_ok) ? 128u : 256u));
    for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 16u; ++s) {
        if ((scb->gfx_set_mask & (1u << s)) && scb->gfx_dyn_counts[s] > 8u) dyn_off_fit = false;
    }
    eff_sf = pipe->stencil_front;
    eff_sb = pipe->stencil_back;
    if ((dmask & (1u << 18u)) && scb->has_dyn_stencil_op[0])    { eff_sf.failOp = scb->dyn_stencil_fail[0]; eff_sf.passOp = scb->dyn_stencil_pass[0]; eff_sf.depthFailOp = scb->dyn_stencil_dfail[0]; eff_sf.compareOp = scb->dyn_stencil_cmp[0]; }
    if ((dmask & (1u << 18u)) && scb->has_dyn_stencil_op[1])    { eff_sb.failOp = scb->dyn_stencil_fail[1]; eff_sb.passOp = scb->dyn_stencil_pass[1]; eff_sb.depthFailOp = scb->dyn_stencil_dfail[1]; eff_sb.compareOp = scb->dyn_stencil_cmp[1]; }
    if ((dmask & (1u << 8u))  && scb->has_dyn_stencil_ref[0])   eff_sf.reference   = scb->dyn_stencil_ref[0];
    if ((dmask & (1u << 8u))  && scb->has_dyn_stencil_ref[1])   eff_sb.reference   = scb->dyn_stencil_ref[1];
    if ((dmask & (1u << 6u))  && scb->has_dyn_stencil_cmask[0]) eff_sf.compareMask = scb->dyn_stencil_cmask[0];
    if ((dmask & (1u << 6u))  && scb->has_dyn_stencil_cmask[1]) eff_sb.compareMask = scb->dyn_stencil_cmask[1];
    if ((dmask & (1u << 7u))  && scb->has_dyn_stencil_wmask[0]) eff_sf.writeMask   = scb->dyn_stencil_wmask[0];
    if ((dmask & (1u << 7u))  && scb->has_dyn_stencil_wmask[1]) eff_sb.writeMask   = scb->dyn_stencil_wmask[1];

    needs_stencil_dfail = eff_stest && dep_img != nullptr && dep_img->has_stencil && eff_dtest &&
(((eff_sf.writeMask & 0xFFu) != 0u &&
(eff_sf.depthFailOp != VK_STENCIL_OP_KEEP || eff_sf.failOp != VK_STENCIL_OP_KEEP)) ||
((eff_sb.writeMask & 0xFFu) != 0u &&
(eff_sb.depthFailOp != VK_STENCIL_OP_KEEP || eff_sb.failOp != VK_STENCIL_OP_KEEP)));
    use_prebin_hiz = !use_late_z && !needs_stencil_dfail && can_use_hiz && dep_img->hiz_has_occluders && eff_dtest &&
(eff_dop == VK_COMPARE_OP_LESS || eff_dop == VK_COMPARE_OP_EQUAL ||
eff_dop == VK_COMPARE_OP_LESS_OR_EQUAL ||
eff_dop == VK_COMPARE_OP_GREATER || eff_dop == VK_COMPARE_OP_GREATER_OR_EQUAL);

    auto is_non_accum_pass_op = [](VkStencilOp op) {
        return op == VK_STENCIL_OP_KEEP || op == VK_STENCIL_OP_ZERO || op == VK_STENCIL_OP_REPLACE;
    };
    auto face_batch_ok = [&](const VkStencilOpState& s) {
        if ((s.writeMask & 0xFFu) == 0u) return true;
        if (s.failOp != VK_STENCIL_OP_KEEP || s.depthFailOp != VK_STENCIL_OP_KEEP) return false;
        if (s.passOp == VK_STENCIL_OP_KEEP) return true;
        return (s.compareOp == VK_COMPARE_OP_ALWAYS && is_non_accum_pass_op(s.passOp));
    };
    stencil_batch_ok = (!eff_stest || dep_img == nullptr || !dep_img->has_stencil) ||
(face_batch_ok(eff_sf) && face_batch_ok(eff_sb));

    depth_ordered_op = eff_dtest && dep_img != nullptr &&
(eff_dop == VK_COMPARE_OP_LESS || eff_dop == VK_COMPARE_OP_LESS_OR_EQUAL ||
eff_dop == VK_COMPARE_OP_GREATER || eff_dop == VK_COMPARE_OP_GREATER_OR_EQUAL);
    equal_prepass_op = (!eff_dwrite && eff_dtest && dep_img != nullptr && eff_dop == VK_COMPARE_OP_EQUAL);

    any_col_rt = false;
    for (uint32_t r = 0; r < num_col; ++r)
        if (col_imgs[r] && eff_cwm[r] != 0u) { any_col_rt = true; break; }
    // v1.6 Effective Depth-Only Detection: when nc==0 / colorWriteMask==0 and FS has no discard/depth/sampleMask/side-effects!
    eff_no_fs = (pipe->fs_comp_pipe == nullptr)
? (!eff_drect_en && !occ_active)
: (!any_col_rt && !pipe->fs_has_discard_or_depth && !pipe->fs_sem.writes_sample_mask &&
!pipe->fs_sem.has_side_effects() && !eff_stest && !occ_active && !eff_drect_en && !pstats_fs_active && !wave_a2_m4);
    bool has_push_desc = false;
    const uint32_t fs_non_bl_mask = eff_no_fs ? 0u : (pipe->fs_used_set_mask & ~(pipe->fs_bindless_ok ? pipe->fs_bindless_set_mask : 0u));
    // vs_used_set_mask is already post-bindless (remaining non-bindless sets still declared in the lowered VS);
    // vs_bindless_set_mask is the MRU cache mask and includes partially-lowered sets, so never subtract it.
    const uint32_t vs_non_bl_mask = pipe->vs_used_set_mask;
    for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 16u; ++s) {
        if (scb->gfx_push_descs[s].active) {
            if ((fs_non_bl_mask & (1u << s)) != 0u || (vs_non_bl_mask & (1u << s)) != 0u)
                has_push_desc = true;
        }
    }
    auto stn_fq_ok = [](const VkStencilOpState& s) {
        return (s.writeMask & 0xFFu) == 0u ||
               (s.failOp == VK_STENCIL_OP_KEEP && s.depthFailOp == VK_STENCIL_OP_KEEP);
    };
    bool fq_ro_stest_ok = (!eff_stest || dep_img == nullptr || !dep_img->has_stencil) ||
                          (stn_fq_ok(eff_sf) && stn_fq_ok(eff_sb) &&
                           (eff_cull != VK_CULL_MODE_NONE ||
                            (eff_sf.compareOp == eff_sb.compareOp &&
                             (eff_sf.compareMask & 0xFFu) == (eff_sb.compareMask & 0xFFu) &&
                             (eff_sf.reference & 0xFFu) == (eff_sb.reference & 0xFFu) &&
                             (eff_sf.writeMask & 0xFFu) == (eff_sb.writeMask & 0xFFu) &&
                             eff_sf.passOp == eff_sb.passOp)));
    const uint32_t max_batch_tris = 262144u;
    direct_2d = (!is_indirect && !use_gs && !scb->layered_stack_in_draw && total_tris >= max_batch_tris);
    static const bool kNoFqDepthWrite = (false);
    bool fq_no_depth    = (!eff_dtest || dep_img == nullptr) && (!eff_dwrite || dep_img == nullptr);
    fq_ro_dtest = (eff_dtest && dep_img != nullptr && !eff_dwrite && !pipe->fs_writes_depth && fq_ro_stest_ok);
    fq_1tri_depth = (!kNoFqDepthWrite && total_tris == 1u && dep_img != nullptr && !eff_db_en && fq_ro_stest_ok);
    fq_2tri_depth = (!kNoFqDepthWrite && !fq_no_depth && !fq_ro_dtest && total_tris == 2u &&
dep_img != nullptr && !eff_db_en && fq_ro_stest_ok &&
!eff_stest && !any_blend && !pipe->logic_op_enable && !occ_active);
    const bool lay_batch_ok = (!scb->layered_stack_in_draw || (gs_bypass_layer && !is_indirect && !use_emit && !eff_db_en));
    const bool m4_hw_ready = (dev->has_bda && S_init.tile_count_bda != 0ULL && S_init.tile_bins_bda != 0ULL &&
                              (pipe->fs_fused_blend_ok || pipe->fs_fused_depth_ok) &&
                              (!eff_stest || (dep_img != nullptr && dep_img->stencil_buf != VK_NULL_HANDLE)));
    static const bool kBatchBlendPeel = (true);
    // Wave 3: Route VB-backed indexed 2-triangle blended quads (UI boxes / sprite / decal quads) into MegaBatch
    // so consecutive sub-screen quads coalesce into one tile-culled Mode-4 batch instead of N fullscreen vsfs_quad launches.
    const bool subscreen_blend_quad = (kBatchBlendPeel && any_blend && total_tris == 2u && indexed &&
                                       pipe->vsfs_vb_count > 0u && m4_hw_ready && !is_indirect && !use_emit &&
                                       lay_batch_ok && !direct_2d && !wave_a2_m4 && !poly_non_fill && topo_code <= 2u &&
                                       !use_late_z && !occ_active && !eff_no_fs && pipe->fs_comp_pipe != nullptr &&
                                       !pipe->is_null_fs_stencil && !pipe->logic_op_enable && stencil_batch_ok &&
                                       !needs_stencil_dfail && !do_xfb && !eff_rast_discard && !scb->cond_render_active &&
                                       dyn_off_fit && !has_push_desc && ((uint64_t)W * (uint64_t)H >= 512ULL * 512ULL));
    bool fused_quad_elig = (!subscreen_blend_quad && !is_indirect && !use_emit && !scb->layered_stack_in_draw && !poly_non_fill && !do_xfb &&
                            topo_code <= 2u && total_tris <= 2u &&
                            !eff_no_fs && pipe->fs_comp_pipe != nullptr && !pipe->is_null_fs_stencil &&
                            (fq_no_depth || fq_ro_dtest || fq_1tri_depth || fq_2tri_depth));
    bool blend_m4_elig = (any_blend && !fused_quad_elig && !direct_2d && !wave_a2_m4 &&
                          !poly_non_fill && !use_late_z && !occ_active && !eff_no_fs && pipe->fs_comp_pipe != nullptr &&
                          !pipe->is_null_fs_stencil && (is_indirect || use_emit || gs_bypass_layer || total_tris > 2u || subscreen_blend_quad));
    bool batchable_blend_elig = (kBatchBlendPeel && blend_m4_elig && !use_emit && lay_batch_ok && !pipe->logic_op_enable &&
                                 stencil_batch_ok && !needs_stencil_dfail && !do_xfb && !eff_rast_discard &&
                                 (!pipe->fs_writes_depth || m4_hw_ready) && !scb->cond_render_active &&
                                 (is_indirect || total_tris < max_batch_tris) && dyn_off_fit && !has_push_desc);
    // Strict-order Mode-4 batching for gl_FragDepth and non-interlock FS side-effect draws
    // (preserving EQUAL-prepass imageStore-only VisBuf path when eligible).
    const bool se_eq_vis_elig = (equal_prepass_op && pipe->fs_sem.has_early_fragment_tests &&
                                 !pipe->fs_sem.has_fragment_interlock && !pipe->fs_sem.has_storage_buffer_write &&
                                 !pipe->fs_sem.has_atomic_ops && !pipe->fs_has_discard && !pipe->fs_writes_depth &&
                                 !any_blend && !pipe->logic_op_enable && stencil_batch_ok && !needs_stencil_dfail);
    const bool m4_se_or_depth = (pipe->fs_writes_depth ||
                                 (pipe->fs_sem.has_side_effects() && !pipe->fs_sem.has_fragment_interlock && !se_eq_vis_elig));
    const bool batchable_m4_elig = (kBatchBlendPeel && m4_hw_ready && m4_se_or_depth &&
                                    !fused_quad_elig && !direct_2d && !wave_a2_m4 &&
                                    !use_emit && lay_batch_ok && !poly_non_fill && topo_code <= 2u &&
                                    !pipe->logic_op_enable && stencil_batch_ok && !needs_stencil_dfail &&
                                    !do_xfb && !eff_rast_discard && !occ_active && !scb->cond_render_active &&
                                    !eff_no_fs && pipe->fs_comp_pipe != nullptr && !pipe->is_null_fs_stencil &&
                                    (is_indirect || gs_bypass_layer || total_tris > 2u || pipe->fs_sem.has_side_effects() || pipe->fs_writes_depth) &&
                                    (is_indirect || total_tris < max_batch_tris) && dyn_off_fit && !has_push_desc);

    // Correctness-First Dual-Pipeline Dispatch (Reference Path vs Optimized Path)
    SmDrawDispatchInput disp_in{};
    disp_in.fs_sem              = pipe->fs_sem;
    disp_in.has_fs              = !eff_no_fs;
    disp_in.any_blend           = any_blend;
    disp_in.logic_op_enable     = pipe->logic_op_enable;
    disp_in.stencil_batch_ok    = stencil_batch_ok;
    disp_in.needs_stencil_dfail = needs_stencil_dfail;
    disp_in.depth_ordered_op    = depth_ordered_op;
    disp_in.equal_prepass_op    = equal_prepass_op;
    disp_in.batchable_blend     = batchable_blend_elig;
    disp_in.batchable_m4        = batchable_m4_elig;
    disp_in.use_late_z          = use_late_z;
    disp_in.use_emit            = use_emit || !lay_batch_ok;
    disp_in.poly_non_fill       = poly_non_fill;
    disp_in.do_xfb              = do_xfb;
    disp_in.rast_discard        = eff_rast_discard;
    disp_in.occ_active          = occ_active;
    disp_in.cond_render_active  = scb->cond_render_active;
    disp_in.is_indirect         = is_indirect;
    disp_in.has_push_desc       = has_push_desc;
    disp_in.dyn_off_fit         = dyn_off_fit;
    disp_in.topo_code           = topo_code;
    disp_in.total_tris          = total_tris;
    disp_in.max_batch_tris      = max_batch_tris;

    const SmRasterPathMode rmode = sm_get_raster_path_mode();
    disp = sm_evaluate_draw_dispatch_fast(disp_in, rmode);
    static const bool kDebugDispatch = (sm_config().debug_dispatch);
    if (g_sm_prof_en || kDebugDispatch) {
        if (disp.use_reference_path) {
            g_sm_prof.dispatch_reference.fetch_add(1, std::memory_order_relaxed);
            switch (disp.reason) {
                case SmDispatchFallbackReason::FORCED_REFERENCE:      g_sm_prof.fb_forced_ref.fetch_add(1, std::memory_order_relaxed); break;
                case SmDispatchFallbackReason::FRAGMENT_SIDE_EFFECTS: g_sm_prof.fb_side_effects.fetch_add(1, std::memory_order_relaxed); break;
                case SmDispatchFallbackReason::FRAGMENT_INTERLOCK:    g_sm_prof.fb_interlock.fetch_add(1, std::memory_order_relaxed); break;
                case SmDispatchFallbackReason::ALPHA_BLENDING:        g_sm_prof.fb_blend.fetch_add(1, std::memory_order_relaxed); break;
                case SmDispatchFallbackReason::COMPLEX_STENCIL:       g_sm_prof.fb_stencil.fetch_add(1, std::memory_order_relaxed); break;
                case SmDispatchFallbackReason::FRAG_DEPTH_WRITE:      g_sm_prof.fb_frag_depth.fetch_add(1, std::memory_order_relaxed); break;
                default:                                              g_sm_prof.fb_other.fetch_add(1, std::memory_order_relaxed); break;
            }
        } else {
            scb->prof_disp_opt++;
        }
    }

    const bool unorm_depth = dep_img && (dep_img->format == VK_FORMAT_D24_UNORM_S8_UINT || dep_img->format == VK_FORMAT_X8_D24_UNORM_PACK32 ||
                                         dep_img->format == VK_FORMAT_D16_UNORM || dep_img->format == VK_FORMAT_D16_UNORM_S8_UINT);
    if (!disp.allow_hiz_cull || pass_msaa > 1u || eff_drect_en || wave_a2_m4) { can_use_hiz = false; use_prebin_hiz = false; }
    if (unorm_depth && (eff_dop == VK_COMPARE_OP_EQUAL || eff_dop == VK_COMPARE_OP_NOT_EQUAL)) { use_prebin_hiz = false; }
    const bool wide_vstride = (eff_vstride > SM_VERT_STRIDE_VEC4);
    const bool is_desc_buf_pipe = (pipe && (pipe->uses_desc_buf || (pipe->layout && pipe->layout->uses_desc_buf)));
    can_batch = disp.allow_mega_batch && !use_prim_bin && !wave_a1_no_fast && lay_batch_ok && !wide_vstride && !is_desc_buf_pipe;
    fused_quad = disp.allow_fused_quad && fused_quad_elig && !can_batch && !wave_a1_no_fast && !is_desc_buf_pipe;
    static const bool kNoVsFsQuadFuse = (false);
    bool vsfs_quad_elig = (!kNoVsFsQuadFuse && eff_vstride <= SM_MAX_VERT_STRIDE_VEC4 && dev->has_bda && fused_quad && !occ_active && !use_emit && instance_count == 1u &&
                           scb->split_base_inst_delta == 0u &&
                           vert_or_idx_count <= 6u && !(indexed && eff_prim_restart) && !pipe->vs_writes_point_size &&
                           (!pipe->vs_writes_clip_dist || (pipe->vs_clip_count >= 1u && pipe->vs_clip_count <= 8u)) && !pipe->vs_writes_cull_dist &&
                           !eff_dbias_active && !wave_a1_no_fast && !(topo_code == 2u && eff_prim_restart) &&
                           !pipe->fs_sem.has_side_effects() &&
                           (!indexed || (scb->idx_buf != nullptr && scb->idx_buf->bda_addr != 0ULL)) &&
                           (pipe->depth_clip || fq_no_depth || (vp.minDepth == 0.0f && vp.maxDepth == 1.0f)));
    vsfs_pipe = vsfs_quad_elig ? sm_get_vsfs_quad_pipe(dev, pipe) : VK_NULL_HANDLE;
    vsfs_inst_mask = 0u;
    vsfs_ib_bda = 0ULL;
    vsfs_ib_tc = 0u;
    vsfs_ib_sub = 0u;
    if (vsfs_pipe != VK_NULL_HANDLE) {
        bool vb_ok = true;
        if (indexed) {
            vsfs_ib_tc = (scb->idx_type == VK_INDEX_TYPE_UINT16) ? 1u
                       : ((scb->idx_type == VK_INDEX_TYPE_UINT8_EXT) ? 3u : 2u);
            uint64_t ib_esz = (vsfs_ib_tc == 1u) ? 2ULL : ((vsfs_ib_tc == 3u) ? 1ULL : 4ULL);
            uint64_t ib_addr = scb->idx_buf->bda_addr + scb->idx_offset;
            vsfs_ib_sub = (uint32_t)(ib_addr & 3ULL);
            vsfs_ib_bda = ib_addr & ~3ULL;
            if ((vsfs_ib_tc == 2u && vsfs_ib_sub != 0u) || (vsfs_ib_tc == 1u && (vsfs_ib_sub & 1u) != 0u)) vb_ok = false;
            uint64_t ib_need = scb->idx_offset + (uint64_t)(first_vert_or_idx + vert_or_idx_count) * ib_esz + (vsfs_ib_sub ? 4ULL : 0ULL);
            if (ib_need > scb->idx_buf->size) vb_ok = false;
        }
        for (uint8_t k = 0u; vb_ok && k < pipe->vsfs_vb_count; ++k) {
            uint32_t b = pipe->vsfs_vb_binds[k];
            if (b >= SM_MAX_VTX_BINDINGS || !scb->vtx_bufs[b] || scb->vtx_bufs[b]->bda_addr == 0ULL) { vb_ok = false; break; }
            uint32_t st = ((dmask & (1u << 12u)) && scb->has_dyn_vtx_stride[b]) ? scb->dyn_vtx_strides[b] : pipe->vtx_binding_strides[b];
            bool is_inst = ((pipe->vtx_inst_rate_mask & (1u << b)) != 0u);
            if (is_inst) vsfs_inst_mask |= (1u << k);
            uint64_t base_addr = scb->vtx_bufs[b]->bda_addr + scb->vtx_offsets[b];
            uint64_t pad = ((base_addr & 3ULL) != 0ULL || (st & 3u) != 0u) ? 4ULL : 0ULL;
            if (!indexed || is_inst) {
                uint64_t elem_max = is_inst ? (uint64_t)first_instance : (uint64_t)(first_vert_or_idx + total_verts - 1u);
                uint64_t need_bytes = scb->vtx_offsets[b] + elem_max * (uint64_t)st + (uint64_t)pipe->vsfs_vb_min_elem_bytes[k] + pad;
                if (need_bytes > scb->vtx_bufs[b]->size) { vb_ok = false; break; }
            } else {
                uint64_t need_min = scb->vtx_offsets[b] + (uint64_t)pipe->vsfs_vb_min_elem_bytes[k] + pad;
                if (need_min > scb->vtx_bufs[b]->size) { vb_ok = false; break; }
            }
            vsfs_vb_bda[k]    = base_addr & ~3ULL;
            vsfs_vb_sub[k]    = (uint32_t)(base_addr & 3ULL);
            vsfs_vb_stride[k] = st;
        }
        if (!vb_ok) vsfs_pipe = VK_NULL_HANDLE;
    }
    vsfs_quad_fused = (vsfs_pipe != VK_NULL_HANDLE);
    if (fq_2tri_depth && !vsfs_quad_fused) fused_quad = false;
    uint32_t q_rej_mask = 0u;
    if (fused_quad && !vsfs_quad_fused) {
        if ((pipe->vs_writes_clip_dist && (pipe->vs_clip_count == 0u || pipe->vs_clip_count > 8u)) || pipe->vs_writes_cull_dist) q_rej_mask |= 1u;
        if (eff_dbias_active) q_rej_mask |= 2u;
        if (!pipe->depth_clip && !fq_no_depth) q_rej_mask |= 4u;
        if (indexed) q_rej_mask |= 8u;
        if (pipe->vs_writes_point_size || pipe->fs_sem.has_side_effects()) q_rej_mask |= 16u;
        if (vsfs_quad_elig && vsfs_pipe == VK_NULL_HANDLE) q_rej_mask |= 32u;
        if (q_rej_mask == 0u) q_rej_mask |= 64u;
    }
    static const bool kNoEqualKdp1S = (false);
    const bool s_equal_disc_1lay = (!kNoEqualKdp1S && !eff_dwrite && eff_dtest && dep_img != nullptr && eff_dop == VK_COMPARE_OP_EQUAL &&
                                    !any_blend && !eff_line_stipple_en && !use_late_z && !wave_a2_m4);
    // Universal lossless Tile-SRAM Mode 4 (replaces all truncating peel / stipple / gl_FragDepth paths)
    const bool has_m4_fs = (!eff_no_fs && pipe->fs_comp_pipe != VK_NULL_HANDLE && !pipe->is_null_fs_stencil);
    const bool want_blend_m4 = (disp.allow_blend_peel && !wave_a2_m4 && any_blend && !fused_quad && !poly_non_fill &&
                                !use_late_z && !occ_active && has_m4_fs && (is_indirect || use_emit || gs_bypass_layer || total_tris > 2u || subscreen_blend_quad));
    const bool want_depth_m4 = has_m4_fs && (wave_a2_m4 || (!fused_quad && use_late_z && !poly_non_fill && !want_blend_m4));
    const bool want_stipple_m4 = (eff_line_stipple_en && !want_blend_m4 && !want_depth_m4 && !fused_quad &&
                                  !poly_non_fill && !occ_active && has_m4_fs);
    batchable_blend = can_batch && (batchable_blend_elig || batchable_m4_elig);
    small_tri_coop = disp.allow_small_tri_coop && !wave_a1_no_fast && !eff_dbias_float && !wave_a2_m4 &&
(!is_indirect && !use_emit && !scb->layered_stack_in_draw && !poly_non_fill && !do_xfb && !fused_quad &&
!want_blend_m4 && !want_depth_m4 && !want_stipple_m4 && !pipe->fs_has_discard &&
topo_code <= 2u && total_tris <= 24u);
    static const bool kNoFineStencil = (sm_config().no_fine_stencil);
    ref_mode_forced = (rmode == SmRasterPathMode::REFERENCE);
    // Exact order-independence check for 1-pass inline stencil-only rasterization (supports Carmack's Reverse & bitplane marking 100% exactly!)
    // Exact unconditional-overwrite check: compareOp==ALWAYS + passOp/depthFailOp in {ZERO, REPLACE}
    // -> every covering tri overwrites writeMask independently of prior stencil, so ONLY the last covering tri (max tid) wins!
    auto stn_ow_last_ok = [&]() -> bool {
        uint32_t wm_common = 0xFFFFFFFFu;
        bool any_active = false;
        auto chk_ow = [&](const VkStencilOpState& s) -> bool {
            uint32_t wm = s.writeMask & 0xFFu;
            if (wm == 0u) return true;
            if (s.compareOp != VK_COMPARE_OP_ALWAYS) return false;
            auto is_ow = [](VkStencilOp op) { return op == VK_STENCIL_OP_ZERO || op == VK_STENCIL_OP_REPLACE; };
            if (!is_ow(s.passOp)) return false;
            if (eff_dtest && dep_img != nullptr && !is_ow(s.depthFailOp)) return false;
            if (wm_common != 0xFFFFFFFFu && wm_common != wm) return false;
            wm_common = wm;
            any_active = true;
            return true;
        };
        if (!(eff_cull & VK_CULL_MODE_FRONT_BIT) && !chk_ow(eff_sf)) return false;
        if (!(eff_cull & VK_CULL_MODE_BACK_BIT)  && !chk_ow(eff_sb)) return false;
        return any_active;
    };
    stn_comm = eff_stest ? stn_ops_commute() : true;
    stn_ow_last = (eff_stest && !stn_comm) ? stn_ow_last_ok() : false;
    stencil_only_fine = (!kNoFineStencil && !ref_mode_forced && !can_batch &&
!any_col_rt && !eff_dwrite && eff_stest &&
dep_img != nullptr && dep_img->stencil_buf != VK_NULL_HANDLE &&
!pipe->fs_has_discard_or_depth && !pipe->fs_sem.writes_sample_mask &&
!pipe->fs_sem.has_side_effects() && !occ_active && !use_late_z &&
!want_blend_m4 && !want_stipple_m4 && !fused_quad && (stn_comm || stn_ow_last));
    early_stn = (!kNoFineStencil && !ref_mode_forced && !stencil_only_fine && !eff_no_fs &&
!pipe->fs_sem.has_side_effects() &&
eff_stest && !eff_dwrite && dep_img != nullptr && dep_img->stencil_buf != VK_NULL_HANDLE &&
!use_late_z && !fused_quad && !want_stipple_m4 &&
eff_sf.failOp == VK_STENCIL_OP_KEEP && eff_sb.failOp == VK_STENCIL_OP_KEEP &&
eff_sf.depthFailOp == VK_STENCIL_OP_KEEP && eff_sb.depthFailOp == VK_STENCIL_OP_KEEP);
    const bool want_discard_m4 = (!want_blend_m4 && !want_depth_m4 && !want_stipple_m4 &&
                                  !fused_quad && !stencil_only_fine && !occ_active && has_m4_fs &&
                                  pipe->fs_has_discard && !s_equal_disc_1lay &&
                                  (is_indirect || use_emit || gs_bypass_layer || total_tris > 1u));
    // Route non-EQUAL-prepass FS side-effect draws (e.g. Nanite attachmentless imageAtomicMax) to Mode 4
    // so every covering triangle executes its side effects in order instead of only the last VisBuf winner.
    const bool s_se_equal_img_ok = (!ref_mode_forced && true && s_equal_disc_1lay &&
                                    pipe->fs_sem.has_early_fragment_tests && !pipe->fs_sem.has_fragment_interlock &&
                                    !pipe->fs_sem.has_storage_buffer_write && !pipe->fs_sem.has_atomic_ops &&
                                    !pipe->fs_has_discard && !pipe->fs_writes_depth);
    const bool want_se_m4 = (!want_blend_m4 && !want_depth_m4 && !want_stipple_m4 && !want_discard_m4 &&
                             !fused_quad && !stencil_only_fine && !occ_active && has_m4_fs &&
                             pipe->fs_sem.has_side_effects() && !s_se_equal_img_ok &&
                             (is_indirect || use_emit || gs_bypass_layer || use_prim_bin || total_tris >= 1u));
    use_mode4 = (want_blend_m4 || want_depth_m4 || want_stipple_m4 || want_discard_m4 || want_se_m4);
    if (use_mode4) direct_2d = false;
    if (skip_huge_vis && !use_mode4 && !fused_quad) {
        sm_ensure_slot_vis_ready(scb, W, H, 0u, true);
    }
    can_compact_stn = early_stn && !direct_2d && !occ_active && !use_mode4 &&
((uint64_t)2u * (uint64_t)tx * (uint64_t)ty <= (uint64_t)S_init.cap_active_tiles);
    stn_fc_packed = eff_stest ? sm_pack_stencil_cfg(eff_sf) : 0u;
    stn_bc_packed = eff_stest ? sm_pack_stencil_cfg(eff_sb) : 0u;
    stn_rf_packed = eff_stest ? ((eff_sf.reference & 0xFFu) | ((eff_sb.reference & 0xFFu) << 8u)) : 0u;
    // Opt 15.2 + Opt 20.2: Multi-Query Direct Occlusion-Count Batcher (peel_mode==7, 100% Vulkan-spec exact, 0 vis_px, 0 FS!)
    // Includes fullscreen quads: persistent 78-CTA s_cta_occ reduction cuts 28,800 contended atomics -> 78 (3.58ms -> ~0.04ms)!
    static const bool kNoOccBatch = (false);
    const bool occ_stn_ro = !eff_stest || (!stn_can_write(eff_sf) && !stn_can_write(eff_sb));
    occ_direct_ok = (!kNoOccBatch && !ref_mode_forced && occ_active && !wave_a1_no_fast && !eff_dbias_float &&
pass_msaa == 1u && !any_col_rt && !eff_dwrite &&
!pipe->fs_has_discard_or_depth && !pipe->fs_sem.has_side_effects() &&
!pipe->fs_sem.writes_sample_mask && occ_stn_ro &&
topo_code <= 2u && !use_emit && !scb->layered_stack_in_draw && !use_prim_bin && !poly_non_fill &&
!do_xfb && !eff_rast_discard && !scb->cond_render_active &&
!has_push_desc && dyn_off_fit &&
(!eff_stest || (dep_img != nullptr && dep_img->stencil_buf != VK_NULL_HANDLE)) &&
(is_indirect || total_tris < 131072u));
    static const bool kNoLightCoalesce = (false);
    static const bool kNoDpxBinL       = (sm_config().hopper_no_dpx_bin);
    static const bool kNoFipL          = (sm_config().hopper_no_fused_ip);
    const uint32_t kLightMaxPairsEnv = sm_config().light_max_pairs;
    l_vis_cap_px = S_init.vis_cap_px ? S_init.vis_cap_px : ((uint64_t)S_init.cur_w * (uint64_t)S_init.cur_h);
    const uint32_t l_kmax = (W > 0u && H > 0u) ? std::min<uint32_t>(63u, (uint32_t)(l_vis_cap_px / ((uint64_t)W * (uint64_t)H))) : 0u;
    l_max_pairs = (kLightMaxPairsEnv > 0u) ? std::min(kLightMaxPairsEnv, l_kmax) : l_kmax;
    l_cur_hits = std::max(1u, instance_count) * ((eff_cull == VK_CULL_MODE_NONE) ? 2u : 1u);
    const bool light_pre_ok = (!kNoLightCoalesce && !kNoDpxBinL && !kNoFipL && !ref_mode_forced &&
                               pass_msaa == 1u && !is_indirect && eff_stest && disp.allow_persistent_ws &&
                               pipe->layout->sm_set_index <= 8u);
    bool light_sets_fit = light_pre_ok;
    if (light_sets_fit) {
        for (uint32_t s = 0; s < pipe->layout->sm_set_index; ++s) {
            if ((scb->gfx_set_mask & (1u << s)) && scb->gfx_dyn_counts[s] > 8u) { light_sets_fit = false; break; }
        }
    }
    const bool can_light_coalesce = (!kNoLightCoalesce && !kNoDpxBinL && !kNoFipL && !ref_mode_forced && !wave_a1_no_fast && !eff_dbias_float &&
                                     pass_msaa == 1u &&
                                     disp.allow_persistent_ws && light_sets_fit &&
                                     dev->hopper.ready && dev->hopper.use_dpx_fine &&
                                     dev->hopper.fn_def_light != VK_NULL_HANDLE &&
                                     dev->hopper.fn_dpx_bin != VK_NULL_HANDLE &&
                                     dev->hopper.fn_fused_ip != VK_NULL_HANDLE &&
                                     l_kmax >= 2u && l_cur_hits <= l_max_pairs && !is_indirect && !use_emit && !use_prim_bin &&
                                     !use_gs && !use_tess && !scb->layered_stack_in_draw && !do_xfb && !occ_active && !scb->cond_render_active &&
                                     !eff_rast_discard && !eff_db_en && !eff_dwrite && eff_stest && !poly_non_fill &&
                                     !has_push_desc &&
                                     topo_code <= 2u && total_tris > 0u && total_tris <= 1024u &&
                                     !pipe->vs_writes_clip_dist && !pipe->vs_writes_cull_dist && !pipe->vs_writes_point_size &&
                                     !pipe->logic_op_enable && !pipe->fs_sem.writes_sample_mask && !pipe->fs_sem.has_side_effects() &&
                                     !pipe->fs_writes_depth &&
                                     dep_img != nullptr && dep_img->has_stencil && dep_img->stencil_bda != 0ULL &&
                                     (!dep_img->linear_aliased || dep_img->row_stride_px == W) &&
                                     (!eff_dtest || dep_img->attach_bda != 0ULL) &&
                                     ((uint64_t)2u * (uint64_t)tx * (uint64_t)ty <= (uint64_t)S_init.cap_active_tiles));
    is_light_mark = (can_light_coalesce && !any_col_rt &&
!pipe->fs_has_discard_or_depth &&
(stn_comm || stn_ow_last) &&
(stn_can_write(eff_sf) || stn_can_write(eff_sb)));
    is_light_shade_cand = (can_light_coalesce && scb->light_batch.active && scb->light_batch.has_pending_mark &&
any_col_rt && any_blend && !eff_no_fs && pipe->fs_comp_pipe != VK_NULL_HANDLE &&
!stn_can_write(eff_sf) && !stn_can_write(eff_sb) &&
scb->light_batch.W == W && scb->light_batch.H == H &&
scb->light_batch.dep_img == dep_img);
    // Fail-closed bindless material packing: if ANY bound resource cannot be represented in bindless tables
    // (table full, unsupported view type, or VS 16-bit TBUF overflow), force single-draw direct-descriptor fallback!
    has_cur_mat_entry = false;
    bool force_nobind = false;
    need_cur_mat = (!vsfs_quad_fused && (pipe->fs_bindless_ok || pipe->vs_bindless_ok));
    if (need_cur_mat) {
        SmCpuScope _cs_dm(g_sm_cpu_prof.draw_mat_ns);
        has_cur_mat_entry = sm_pack_bindless_mat_entry(dev, scb, pipe, cur_mat_entry);
        if (!has_cur_mat_entry) {
            force_nobind = true;
            can_batch = false;
            occ_direct_ok = false;
            batchable_blend = false;
            is_light_mark = false;
            is_light_shade_cand = false;
            fused_quad = false;
            sm_ensure_nobind_pipes(dev, pipe);
        }
    }
    if (wide_vstride) {
        can_batch = false;
        occ_direct_ok = false;
        batchable_blend = false;
        is_light_mark = false;
        is_light_shade_cand = false;
    }
    use_fs_nobind = (force_nobind && pipe->fs_bindless_ok && (pipe->fs_nobind_pipe != VK_NULL_HANDLE || (use_mode4 && !pipe->fs_orig_spv.empty())));
    use_vs_nobind = (force_nobind && pipe->vs_bindless_ok && pipe->vs_nobind_pipe != VK_NULL_HANDLE);
    use_mode5_single = false;
    s_m5_pipe = VK_NULL_HANDLE;
    const bool s_m5_ro_d = (!eff_dwrite && any_col_rt && !any_blend);
    if (!can_batch && want_discard_m4 && !use_fs_nobind &&
        sm_get_raster_path_mode() != SmRasterPathMode::REFERENCE && true && dev->has_bda &&
        pass_msaa == 1u && (eff_dwrite || s_m5_ro_d) && eff_dtest &&
        (eff_dop == VK_COMPARE_OP_LESS || eff_dop == VK_COMPARE_OP_LESS_OR_EQUAL ||
         eff_dop == VK_COMPARE_OP_GREATER || eff_dop == VK_COMPARE_OP_GREATER_OR_EQUAL) &&
        !eff_drect_en && !pstats_fs_active && !dyn_lr_remapped && !wave_a2_m4 &&
        pipe->fs_mode5_atest_ok && !pipe->fs_writes_depth && !pipe->fs_sem.has_side_effects() &&
        S_init.tile_count_bda != 0ULL && S_init.tile_bins_bda != 0ULL) {
        auto s_stn_idem = [](const VkStencilOpState& st) {
            return (st.writeMask & 0xFFu) == 0u ||
                   st.passOp == VK_STENCIL_OP_KEEP || st.passOp == VK_STENCIL_OP_ZERO || st.passOp == VK_STENCIL_OP_REPLACE;
        };
        const bool s_stn_wo_ok = !eff_stest ||
            (eff_sf.compareOp == VK_COMPARE_OP_ALWAYS && eff_sb.compareOp == VK_COMPARE_OP_ALWAYS &&
             eff_sf.failOp == VK_STENCIL_OP_KEEP && eff_sb.failOp == VK_STENCIL_OP_KEEP &&
             eff_sf.depthFailOp == VK_STENCIL_OP_KEEP && eff_sb.depthFailOp == VK_STENCIL_OP_KEEP &&
             (!s_m5_ro_d || (s_stn_idem(eff_sf) && s_stn_idem(eff_sb))) &&
             (any_col_rt || ((eff_sf.writeMask & 0xFFu) == 0u && (eff_sb.writeMask & 0xFFu) == 0u)));
        const uint64_t s_vis_cap_px = S_init.vis_cap_px ? S_init.vis_cap_px : ((uint64_t)S_init.cur_w * (uint64_t)S_init.cur_h);
        if (s_stn_wo_ok && (!any_col_rt || ((uint64_t)W * (uint64_t)H <= s_vis_cap_px))) {
            VkPipeline m5p = sm_get_fs_mode_pipe(dev, pipe, 5u, false);
            if (m5p != VK_NULL_HANDLE && m5p != pipe->fs_comp_pipe) {
                s_m5_pipe = m5p;
                use_mode5_single = true;
                use_mode4 = false;
            }
        }
    }
    {
        SmMeshWaveEligibilityInput mwi{};
        mwi.use_mesh              = use_mesh;
        mwi.has_task              = pipe->has_task;
        mwi.has_bda               = dev->has_bda;
        mwi.has_mesh_prep         = (dev->rast.mesh_prep_pipe != VK_NULL_HANDLE);
        mwi.num_slots             = dev->rast.num_slots;
        mwi.any_col_rt            = any_col_rt;
        mwi.eff_dwrite            = eff_dwrite;
        mwi.eff_dtest             = eff_dtest;
        mwi.eff_stest             = eff_stest;
        mwi.use_mode4             = use_mode4;
        mwi.use_mode5_single      = use_mode5_single;
        mwi.m4_yslice_ok          = false; // evaluated below; mesh_wave requires tx*ty > 16u
        mwi.m4_direct_ok          = (tx * ty <= 16u);
        mwi.use_prim_bin          = use_prim_bin;
        mwi.direct_2d             = direct_2d;
        mwi.fused_quad            = fused_quad;
        mwi.occ_active            = occ_active;
        mwi.pstats_active         = pstats_active;
        mwi.pgen_active           = pgen_active;
        mwi.mesh_pgen_active      = mesh_pgen_active;
        mwi.eff_rast_discard      = eff_rast_discard;
        mwi.do_xfb                = do_xfb;
        mwi.layered_stack_in_draw = scb->layered_stack_in_draw;
        mwi.cond_render_active    = scb->cond_render_active;
        mwi.wave_a2_m4            = wave_a2_m4;
        mwi.eff_dbias_float       = eff_dbias_float;
        mwi.uses_desc_buf         = (pipe->uses_desc_buf || pipe->layout->uses_desc_buf);
        mwi.fs_sem                = pipe->fs_sem;
        mesh_wave_elig = (!can_batch && !occ_direct_ok && !(is_light_mark || is_light_shade_cand) &&
                          (uint64_t)W * (uint64_t)H <= 4096ULL * 4096ULL &&
                          sm_mesh_wave_draw_eligible(mwi));
    }
    if (!can_batch && !occ_direct_ok && !(is_light_mark || is_light_shade_cand) && !mesh_wave_elig) {
        if (g_sm_diag_en) {
            if (scb->batch.active || scb->occ_batch.active || !scb->rp_buckets.empty() || !scb->blend_mats.empty()) g_sm_prof.brk_ext.fetch_add(1, std::memory_order_relaxed);
            if (any_blend) g_sm_prof.nb_blend.fetch_add(1, std::memory_order_relaxed);
            else if (!(depth_ordered_op || equal_prepass_op)) g_sm_prof.nb_dtest.fetch_add(1, std::memory_order_relaxed);
            else if (has_push_desc) g_sm_prof.nb_pushdesc.fetch_add(1, std::memory_order_relaxed);
            else g_sm_prof.nb_other.fetch_add(1, std::memory_order_relaxed);
        }
        sm_flush_draw_batch(scb, false);
    } else if (mesh_wave_elig) {
        if (scb->batch.active || scb->occ_batch.active || !scb->rp_buckets.empty() || !scb->blend_mats.empty() || scb->light_batch.active || scb->rp_buckets_deferred) {
            sm_flush_draw_batch(scb, false);
        }
    } else if ((is_light_mark || is_light_shade_cand) &&
               (scb->batch.active || scb->occ_batch.active || !scb->rp_buckets.empty() || !scb->blend_mats.empty() || !scb->mesh_wave.empty())) {
        sm_flush_draw_batch(scb, false);
    } else if (occ_direct_ok && (scb->batch.active || !scb->rp_buckets.empty() || !scb->blend_mats.empty() || scb->light_batch.active || !scb->mesh_wave.empty())) {
        sm_flush_draw_batch(scb, false);
    } else if (can_batch && !scb->mesh_wave.empty()) {
        sm_flush_mesh_wave(scb);
    }
    return false;
}

} // namespace smrast::icd

void sm_execute_draw_core(SmCommandBuffer* scb, uint32_t vert_or_idx_count, uint32_t instance_count,
                          uint32_t first_vert_or_idx, int32_t vertex_offset, uint32_t first_instance,
                          bool indexed, SmBuffer* indirect_buf, VkDeviceSize indirect_offset,
                          SmBuffer* count_buf, VkDeviceSize count_offset, uint32_t draw_idx,
                          const SmMeshDrawArgs* mesh_args) {
    if (scb && !scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    SmCpuScope _cs_drw(g_sm_cpu_prof.draw_ns, &g_sm_cpu_prof.draw_n);
    // VK_KHR_multiview: fan out draw across all active views in cur_view_mask!
    if (scb->cur_view_mask != 0u) {
        sm_flush_layered_stack(scb);
        uint32_t vm = scb->cur_view_mask;
        scb->cur_view_mask = 0u;
        for (uint32_t v = 0; v < 32u; ++v) {
            if (!(vm & (1u << v))) continue;
            scb->cur_view_index = v;
            sm_execute_draw_core(scb, vert_or_idx_count, instance_count, first_vert_or_idx, vertex_offset, first_instance,
                                 indexed, indirect_buf, indirect_offset, count_buf, count_offset, draw_idx, mesh_args);
            sm_flush_draw_batch(scb);
            if (scb->in_dyn_rendering) {
                for (uint32_t r = 0; r < scb->dyn_col_count && r < SM_MAX_MRT; ++r) {
                    SmImage* col = scb->dyn_col_imgs[r];
                    uint32_t mip = scb->dyn_col_views[r] ? scb->dyn_col_views[r]->base_mip : 0u;
                    if (col && col->array_layers > 1 && col->array_layers > v && !col->is_swapchain)
                        sm_sync_attach_to_image(scb, col, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, mip, v);
                }
            } else if (scb->cur_rp && scb->cur_fb) {
                const SmSubpassDesc* spd = (scb->cur_subpass < scb->cur_rp->subpasses.size()) ? &scb->cur_rp->subpasses[scb->cur_subpass] : nullptr;
                uint32_t nc = spd ? spd->color_attach_count : scb->cur_rp->color_attach_count;
                for (uint32_t r = 0; r < nc && r < SM_MAX_MRT; ++r) {
                    int idx = spd ? spd->color_attach_idxs[r] : scb->cur_rp->color_attach_idxs[r];
                    if (idx >= 0 && idx < (int)scb->cur_fb->attachments.size()) {
                        SmImageView* iv = scb->cur_fb->attachments[idx];
                        SmImage* col = iv ? iv->image : nullptr;
                        uint32_t mip = iv ? iv->base_mip : 0u;
                        if (col && col->array_layers > 1 && col->array_layers > v && !col->is_swapchain)
                            sm_sync_attach_to_image(scb, col, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, mip, v);
                    }
                }
            }
        }
        scb->cur_view_mask = vm;
        return;
    }

    // Layered Rendering (Vulkan gl_Layer in Geometry Shader: Cube Maps, 2D Arrays, 3D Slices):
    // Fan out across layers 0..cur_layer_count-1, filtering GS emitted primitives by gl_Layer == cur_target_layer
    // and syncing each layer to its exact subresource slice in real_img.
    {
        SmPipeline* lp_check = scb->cur_gfx_pipe;
        if (lp_check && !lp_check->is_compute && !lp_check->gfx_compiled.load(std::memory_order_acquire))
            sm_ensure_gfx_pipe_compiled(scb->dev, lp_check);
        if (!scb->layered_stack_in_draw && scb->cur_layer_count > 1u && scb->cur_view_mask == 0u && !scb->layer_filter_active &&
            lp_check && ((lp_check->has_gs && lp_check->gs_writes_layer) || (lp_check->has_mesh && lp_check->mesh_writes_layer))) {
            if (scb->deferred_clear_col0) sm_flush_deferred_clear_col0(scb);
            sm_flush_draw_batch(scb);
            uint32_t lc = scb->cur_layer_count;
            SmImage* l_cols[SM_MAX_MRT] = {nullptr};
            uint32_t l_cmips[SM_MAX_MRT] = {0};
            uint32_t l_clbase[SM_MAX_MRT] = {0};
            uint32_t l_nc = 0;
            SmImage* l_dep = nullptr;
            uint32_t l_dmip = 0, l_dlbase = 0;
            uint32_t l_w = 1, l_h = 1;
            if (scb->in_dyn_rendering) {
                l_nc = std::min(scb->dyn_col_count, SM_MAX_MRT);
                l_w = scb->dyn_w; l_h = scb->dyn_h;
                for (uint32_t r = 0; r < l_nc; ++r) {
                    l_cols[r] = scb->dyn_col_imgs[r];
                    if (scb->dyn_col_views[r] && l_cols[r]) {
                        l_cmips[r] = scb->dyn_col_views[r]->base_mip;
                        l_clbase[r] = (l_cols[r]->image_type == VK_IMAGE_TYPE_3D) ? scb->dyn_col_views[r]->slice_offset : scb->dyn_col_views[r]->base_layer;
                    }
                }
                l_dep = scb->dyn_dep_img;
                if (scb->dyn_dep_view && l_dep) {
                    l_dmip = scb->dyn_dep_view->base_mip;
                    l_dlbase = scb->dyn_dep_view->base_layer;
                }
            } else if (scb->cur_rp && scb->cur_fb) {
                const SmSubpassDesc* spd = (scb->cur_subpass < scb->cur_rp->subpasses.size()) ? &scb->cur_rp->subpasses[scb->cur_subpass] : nullptr;
                l_nc = std::min(spd ? spd->color_attach_count : scb->cur_rp->color_attach_count, SM_MAX_MRT);
                l_w = scb->cur_fb->width; l_h = scb->cur_fb->height;
                for (uint32_t r = 0; r < l_nc; ++r) {
                    int idx = spd ? spd->color_attach_idxs[r] : scb->cur_rp->color_attach_idxs[r];
                    if (idx >= 0 && idx < (int)scb->cur_fb->attachments.size() && scb->cur_fb->attachments[idx]) {
                        auto* iv = scb->cur_fb->attachments[idx];
                        l_cols[r] = iv->image;
                        if (l_cols[r]) {
                            l_cmips[r] = iv->base_mip;
                            l_clbase[r] = (l_cols[r]->image_type == VK_IMAGE_TYPE_3D) ? iv->slice_offset : iv->base_layer;
                        }
                    }
                }
                int didx = spd ? spd->depth_attach_idx : scb->cur_rp->depth_attach_idx;
                if (didx >= 0 && didx < (int)scb->cur_fb->attachments.size() && scb->cur_fb->attachments[didx]) {
                    auto* iv = scb->cur_fb->attachments[didx];
                    l_dep = iv->image;
                    if (l_dep) { l_dmip = iv->base_mip; l_dlbase = iv->base_layer; }
                }
            }
            // 1-Pass Vertical-Stack W x (H * lc) Layered Rendering (RP-persistent across consecutive matching GS draws).
            static const bool kNoLayeredStack = (getenv("SMRAST_NO_LAYERED_STACK") != nullptr && atoi(getenv("SMRAST_NO_LAYERED_STACK")) != 0);
            bool fast_stack = false;
            if (!kNoLayeredStack && lc > 1u && lc <= 128u && l_nc >= 1u && l_nc <= SM_MAX_MRT && l_dep == nullptr &&
                l_w > 0u && l_h > 0u && (l_h & 15u) == 0u &&
                (uint64_t)l_h * (uint64_t)lc <= 8192ULL && (uint64_t)l_w * (uint64_t)l_h * (uint64_t)lc <= 4194304ULL &&
                lp_check->has_gs && lp_check->gs_writes_layer && !lp_check->has_mesh && !lp_check->has_tess &&
                lp_check->gs_comp_pipe != VK_NULL_HANDLE && lp_check->gs_out_topo == 0u &&
                lp_check->rasterization_samples == VK_SAMPLE_COUNT_1_BIT && !lp_check->sample_shading &&
                !lp_check->discard_rect_enable && !((lp_check->dyn_state_mask2 & (1u << 2u)) && scb->has_dyn_drect_en && scb->dyn_drect_en) &&
                lp_check->polygon_mode == VK_POLYGON_MODE_FILL &&
                indirect_buf == nullptr && count_buf == nullptr && mesh_args == nullptr &&
                !scb->xfb_active && !scb->cond_render_active &&
                !(scb->active_occ_qp != nullptr && scb->active_occ_qp->occ_buf != VK_NULL_HANDLE)) {
                const uint32_t ldmask = lp_check->dyn_state_mask;
                VkPrimitiveTopology ltopo = ((ldmask & (1u << 11u)) && scb->has_dyn_topo) ? scb->dyn_topo : lp_check->topology;
                uint64_t ppi = 0ull;
                switch (ltopo) {
                    case VK_PRIMITIVE_TOPOLOGY_POINT_LIST: ppi = vert_or_idx_count; break;
                    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST: ppi = vert_or_idx_count / 2u; break;
                    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: ppi = (vert_or_idx_count >= 2u) ? (vert_or_idx_count - 1u) : 0u; break;
                    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST: ppi = vert_or_idx_count / 3u; break;
                    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
                    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN: ppi = (vert_or_idx_count >= 3u) ? (vert_or_idx_count - 2u) : 0u; break;
                    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY: ppi = vert_or_idx_count / 4u; break;
                    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY: ppi = (vert_or_idx_count >= 4u) ? (vert_or_idx_count - 3u) : 0u; break;
                    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY: ppi = vert_or_idx_count / 6u; break;
                    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY: ppi = (vert_or_idx_count >= 6u) ? ((vert_or_idx_count - 4u) / 2u) : 0u; break;
                    default: ppi = 0xFFFFFFFFull; break;
                }
                const uint64_t out_per_inv = (lp_check->gs_max_verts >= 3u) ? (lp_check->gs_max_verts - 2u) : 0u;
                const uint64_t est_out = ppi * (uint64_t)instance_count * (uint64_t)std::max(1u, lp_check->gs_invocations) * out_per_inv;
                // Per-slice scissor is enforced per pixel via TriSetup bbox (minx..maxx, miny..maxy) in bin/fine/M4/M5;
                // (l_h & 15u) == 0 ensures 16x16 tiles and 2x2 derivative quads never straddle slice boundaries.
                if (est_out <= SM_DC_LAYER_MAP_CAP) {
                    bool cols_ok = true;
                    bool has_col = false;
                    for (uint32_t r = 0; r < l_nc && cols_ok; ++r) {
                        SmImage* c = l_cols[r];
                        if (!c) continue;
                        has_col = true;
                        uint32_t mw = std::max(1u, c->extent.width >> l_cmips[r]);
                        uint32_t mh = std::max(1u, c->extent.height >> l_cmips[r]);
                        uint32_t max_l = (c->image_type == VK_IMAGE_TYPE_3D) ? std::max(1u, c->extent.depth >> l_cmips[r]) : c->array_layers;
                        if (c->is_swapchain || c->linear_aliased || !c->real_img || c->msaa_scale > 1u ||
                            !(c->array_layers > 1 || c->image_type == VK_IMAGE_TYPE_3D) ||
                            mw != l_w || mh != l_h || (uint64_t)l_clbase[r] + lc > max_l ||
                            (uint64_t)l_w * l_h * lc * sm_format_bpp(c->format) > 8ULL * 1024ULL * 1024ULL) {
                            cols_ok = false;
                        }
                        for (uint32_t q = 0; q < r && cols_ok; ++q)
                            if (l_cols[q] == c) cols_ok = false;
                    }
                    fast_stack = (cols_ok && has_col);
                }
            }
            if (fast_stack && scb->layered_stack_active) {
                bool match = (scb->layered_stack_w == l_w && scb->layered_stack_h == l_h &&
                              scb->layered_stack_lc == lc && scb->layered_stack_nc == l_nc);
                for (uint32_t r = 0; r < l_nc && match; ++r) {
                    if (scb->layered_stack_imgs[r] != l_cols[r] ||
                        scb->layered_stack_mips[r] != l_cmips[r] ||
                        scb->layered_stack_lbases[r] != l_clbase[r]) match = false;
                }
                if (!match) sm_flush_layered_stack(scb);
            } else if (!fast_stack && scb->layered_stack_active) {
                sm_flush_layered_stack(scb);
            }
            if (!scb->did_layered_sync && !scb->layered_stack_active) {
                for (uint32_t r = 0; r < l_nc; ++r) {
                    SmImage* c = l_cols[r];
                    if (c && !c->is_swapchain && c->real_img && c->attach_buf &&
                        (c->array_layers > 1 || c->image_type == VK_IMAGE_TYPE_3D) &&
                        scb->pass_wrote_col[r]) {
                        sm_sync_attach_to_image(scb, c, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, l_cmips[r], l_clbase[r]);
                        scb->layered_touched_mask |= 1ULL;
                    }
                }
                if (l_dep && l_dep->real_img && l_dep->attach_buf && l_dep->array_layers > 1 && scb->pass_wrote_dep) {
                    sm_sync_attach_to_image(scb, l_dep, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, l_dmip, l_dlbase);
                    scb->layered_touched_mask |= 1ULL;
                }
                if (l_dep && l_dep->has_stencil && l_dep->stencil_buf && l_dep->real_stencil_img && l_dep->array_layers > 1 && scb->pass_wrote_stn) {
                    sm_sync_stencil_to_image(scb, l_dep, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, l_dmip, l_dlbase);
                    scb->layered_touched_mask |= 1ULL;
                }
            }
            uint32_t saved_view = scb->cur_view_index;
            if (fast_stack) {
                if (!scb->layered_stack_active && !sm_begin_layered_stack(scb, l_w, l_h, lc, l_nc, l_cols, l_cmips, l_clbase)) {
                    fast_stack = false;
                }
            }
            if (fast_stack) {
                scb->layered_stack_in_draw = true;
                scb->cur_target_layer = 0u;
                scb->cur_view_index = 0u;
                sm_execute_draw_core(scb, vert_or_idx_count, instance_count, first_vert_or_idx, vertex_offset, first_instance,
                                     indexed, indirect_buf, indirect_offset, count_buf, count_offset, draw_idx, mesh_args);
                // Keep gs_bypass_layer single-FS batch open across consecutive layered_stack draws;
                // sm_flush_layered_stack() flushes the batch before syncing and restoring attach_buf.
                if (!scb->layered_stack_active || (scb->batch.active && !scb->batch.draws.empty() &&
                    (scb->batch.draws[0].bin_rflags2 & SM_BIN_F2_LAYER_FROM_ATTR) == 0u)) {
                    sm_flush_draw_batch(scb);
                }
                scb->layered_stack_in_draw = false;
                scb->cur_view_index = saved_view;
                return;
            }
            // Wave 3D-4 / 3H-2: 6-Face Layered Cubemap Batched Scratch-Buffer Path (supports CLEAR, DONT_CARE, AND LOAD_OP_LOAD!)
            static const bool kNoCubeBatch = (false);
            SmImage* c0_img = (l_nc == 1u) ? l_cols[0] : nullptr;
            const bool fast_cube6 = (!kNoCubeBatch && lc > 1u && lc <= 6u && l_nc == 1u && l_dep == nullptr &&
                                     c0_img && !c0_img->is_swapchain && !c0_img->linear_aliased && c0_img->real_img &&
                                     !scb->did_layered_sync && !scb->pass_wrote_col[0] &&
                                     (c0_img->array_layers > 1 || c0_img->image_type == VK_IMAGE_TYPE_3D) &&
                                     scb->dev->rast.cubemap_face_buf[lc - 1u] != VK_NULL_HANDLE &&
                                     ((uint64_t)l_w * (uint64_t)l_h * sm_format_bpp(c0_img->format) <= 65536ULL));
            if (fast_cube6) {
                auto* dev_c = scb->dev;
                if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 1u);
                sm_ensure_image_attach_buf(dev_c, c0_img);
                scb->deferred_i2a_col[0] = false;
                VkBuffer orig_abuf = c0_img->attach_buf;
                uint64_t orig_abda = c0_img->attach_bda;
                uint32_t orig_slot = scb->cur_rast_slot;
                SmSyncJob cube_jobs[6];
                uint32_t ncube = 0u;
                uint32_t max_l = (c0_img->image_type == VK_IMAGE_TYPE_3D) ? std::max(1u, c0_img->extent.depth >> l_cmips[0]) : c0_img->array_layers;
                const bool need_cube_load = ((scb->layered_clear_mask & 1u) == 0u &&
                                             scb->layered_col_load_op[0] == VK_ATTACHMENT_LOAD_OP_LOAD);
                if (need_cube_load) {
                    const bool is_3d = (c0_img->image_type == VK_IMAGE_TYPE_3D);
                    uint32_t load_cnt = 0u;
                    for (uint32_t lay = 0u; lay < lc; ++lay)
                        if (l_clbase[0] + lay < max_l) load_cnt++;
                    if (load_cnt > 0u) {
                        if (g_sm_prof_en) g_sm_prof.sync_i2a.fetch_add(load_cnt, std::memory_order_relaxed);
                        SmXrayGpuScope _xg_ci2a(scb, 5, "SyncI2A_Cube(%ux%u n=%u)", l_w, l_h, load_cnt);
                        if (sm_img_always_general(c0_img)) {
                            sm_ensure_always_general_inited(scb, c0_img);
                            emit_compute_barrier(scb);
                            for (uint32_t lay = 0u; lay < lc; ++lay) {
                                uint32_t tlay = l_clbase[0] + lay;
                                if (tlay >= max_l) continue;
                                VkBufferImageCopy bic{};
                                bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[0], is_3d ? 0u : tlay, 1};
                                bic.imageOffset = {0, 0, is_3d ? (int32_t)tlay : 0};
                                bic.imageExtent = {l_w, l_h, 1};
                                dev_c->fn.CmdCopyImageToBuffer(scb->real_cb, c0_img->real_img, VK_IMAGE_LAYOUT_GENERAL,
                                                               dev_c->rast.cubemap_face_buf[lay], 1, &bic);
                            }
                            VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_TRANSFER_WRITE_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
                            dev_c->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                         0, 1, &post_mb, 0, nullptr, 0, nullptr);
                        } else {
                            VkImageLayout src_l = scb->in_dyn_rendering ? sanitize_layout(scb->dyn_col_layout[0]) : VK_IMAGE_LAYOUT_GENERAL;
                            VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                src_l, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, c0_img->real_img,
                                {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[0], 1, is_3d ? 0u : l_clbase[0], is_3d ? 1u : load_cnt}};
                            dev_c->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bar);
                            for (uint32_t lay = 0u; lay < lc; ++lay) {
                                uint32_t tlay = l_clbase[0] + lay;
                                if (tlay >= max_l) continue;
                                VkBufferImageCopy bic{};
                                bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[0], is_3d ? 0u : tlay, 1};
                                bic.imageOffset = {0, 0, is_3d ? (int32_t)tlay : 0};
                                bic.imageExtent = {l_w, l_h, 1};
                                dev_c->fn.CmdCopyImageToBuffer(scb->real_cb, c0_img->real_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                               dev_c->rast.cubemap_face_buf[lay], 1, &bic);
                            }
                            VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_TRANSFER_WRITE_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
                            bar.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                            bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
                            bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; bar.newLayout = src_l;
                            dev_c->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                         0, 1, &post_mb, 0, nullptr, 1, &bar);
                        }
                        sm_cb_clear_xfer(scb);
                    }
                }
                for (uint32_t lay = 0; lay < lc; ++lay) {
                    uint32_t tlay = l_clbase[0] + lay;
                    if (tlay >= max_l) continue;
                    c0_img->attach_buf = dev_c->rast.cubemap_face_buf[lay];
                    c0_img->attach_bda = dev_c->rast.cubemap_face_bda[lay];
                    if (dev_c->rast.num_slots > lc) scb->cur_rast_slot = 1u + lay;
                    if (scb->layered_clear_mask & 1u) {
                        sm_begin_pass_clear_mrt(scb, l_cols, nullptr, l_w, l_h, 1u,
                                                scb->layered_clear_words, scb->layered_clear_depth, scb->layered_clear_stencil);
                    }
                    scb->layer_filter_active = true;
                    scb->cur_target_layer = lay;
                    scb->cur_view_index = lay;
                    sm_execute_draw_core(scb, vert_or_idx_count, instance_count, first_vert_or_idx, vertex_offset, first_instance,
                                         indexed, indirect_buf, indirect_offset, count_buf, count_offset, draw_idx);
                    sm_flush_draw_batch(scb, false);
                    scb->layer_filter_active = false;
                    cube_jobs[ncube++] = {dev_c->rast.cubemap_face_buf[lay], c0_img->real_img, l_w, l_h,
                                          l_cmips[0], tlay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                          c0_img->image_type == VK_IMAGE_TYPE_3D, c0_img};
                    c0_img->attach_mip = (int32_t)l_cmips[0];
                    c0_img->attach_layer = (int32_t)tlay;
                    if (lay < 64u) scb->layered_touched_mask |= (1ULL << lay);
                }
                c0_img->attach_buf = orig_abuf;
                c0_img->attach_bda = orig_abda;
                scb->cur_rast_slot = orig_slot;
                if (ncube > 0u) sm_sync_attaches_batch(scb, cube_jobs, ncube);
                scb->cur_view_index = saved_view;
                scb->cur_target_layer = 0u;
                scb->did_layered_sync = true;
                return;
            }
            for (uint32_t lay = 0; lay < lc; ++lay) {
                const bool already_touched = (lay < 64u) ? ((scb->layered_touched_mask & (1ULL << lay)) != 0ULL) : true;
                const bool need_init = !(lay == 0u && !scb->did_layered_sync);
                if (need_init) {
                    uint32_t cm = 0u;
                    for (uint32_t r = 0; r < l_nc; ++r) {
                        SmImage* c = l_cols[r];
                        if (!c || c->is_swapchain || !c->real_img || !(c->array_layers > 1 || c->image_type == VK_IMAGE_TYPE_3D)) continue;
                        uint32_t max_l = (c->image_type == VK_IMAGE_TYPE_3D) ? std::max(1u, c->extent.depth >> l_cmips[r]) : c->array_layers;
                        uint32_t tlay = l_clbase[r] + lay;
                        if (tlay >= max_l) continue;
                        if (!already_touched && ((scb->layered_clear_mask & (1u << r)) != 0u)) {
                            cm |= (1u << r);
                        } else if (already_touched || scb->layered_col_load_op[r] == VK_ATTACHMENT_LOAD_OP_LOAD) {
                            VkImageLayout src_l = already_touched ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                                  : (scb->in_dyn_rendering ? scb->dyn_col_layout[r] : VK_IMAGE_LAYOUT_GENERAL);
                            sm_sync_image_to_attach(scb, c, src_l, l_cmips[r], tlay);
                        }
                    }
                    if (l_dep && l_dep->real_img && l_dep->array_layers > 1) {
                        uint32_t tlay = l_dlbase + lay;
                        if (tlay < l_dep->array_layers) {
                            if (!already_touched && ((scb->layered_clear_mask & 256u) != 0u)) {
                                cm |= 256u;
                            } else if (already_touched || scb->layered_dep_load_op == VK_ATTACHMENT_LOAD_OP_LOAD) {
                                sm_sync_image_to_attach(scb, l_dep, already_touched ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL, l_dmip, tlay);
                            }
                            if (l_dep->has_stencil && l_dep->real_stencil_img) {
                                if (!already_touched && ((scb->layered_clear_mask & 1024u) != 0u)) {
                                    cm |= 1024u;
                                } else if (already_touched || scb->layered_stn_load_op == VK_ATTACHMENT_LOAD_OP_LOAD) {
                                    sm_sync_image_to_stencil(scb, l_dep, already_touched ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL, l_dmip, tlay);
                                }
                            }
                        }
                    }
                    if (cm != 0u) {
                        sm_begin_pass_clear_mrt(scb, l_cols, l_dep, l_w, l_h, cm,
                                                scb->layered_clear_words, scb->layered_clear_depth, scb->layered_clear_stencil);
                    }
                }
                scb->layer_filter_active = true;
                scb->cur_target_layer = lay;
                scb->cur_view_index = lay;
                sm_execute_draw_core(scb, vert_or_idx_count, instance_count, first_vert_or_idx, vertex_offset, first_instance,
                                     indexed, indirect_buf, indirect_offset, count_buf, count_offset, draw_idx, mesh_args);
                sm_flush_draw_batch(scb);
                scb->layer_filter_active = false;
                for (uint32_t r = 0; r < l_nc; ++r) {
                    SmImage* c = l_cols[r];
                    if (!c || c->is_swapchain || !c->real_img || !c->attach_buf || !(c->array_layers > 1 || c->image_type == VK_IMAGE_TYPE_3D)) continue;
                    uint32_t max_l = (c->image_type == VK_IMAGE_TYPE_3D) ? std::max(1u, c->extent.depth >> l_cmips[r]) : c->array_layers;
                    uint32_t tlay = l_clbase[r] + lay;
                    if (tlay < max_l) {
                        sm_sync_attach_to_image(scb, c, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, l_cmips[r], tlay);
                        c->attach_mip = (int32_t)l_cmips[r];
                        c->attach_layer = (int32_t)tlay;
                    }
                }
                if (l_dep && l_dep->real_img && l_dep->attach_buf && l_dep->array_layers > 1) {
                    uint32_t tlay = l_dlbase + lay;
                    if (tlay < l_dep->array_layers) {
                        if (scb->pass_wrote_dep || (scb->layered_clear_mask & 256u))
                            sm_sync_attach_to_image(scb, l_dep, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, l_dmip, tlay);
                        if (l_dep->has_stencil && l_dep->stencil_buf && l_dep->real_stencil_img &&
                            (scb->pass_wrote_stn || (scb->layered_clear_mask & 1024u)))
                            sm_sync_stencil_to_image(scb, l_dep, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, l_dmip, tlay);
                        l_dep->attach_mip = (int32_t)l_dmip;
                        l_dep->attach_layer = (int32_t)tlay;
                    }
                }
                if (lay < 64u) scb->layered_touched_mask |= (1ULL << lay);
            }
            scb->cur_view_index = saved_view;
            scb->cur_target_layer = 0u;
            scb->did_layered_sync = true;
            return;
        }
    }
    if (scb->layered_stack_active && !scb->layered_stack_in_draw) {
        sm_flush_layered_stack(scb);
    }

    auto* dev = scb->dev;
    auto* pipe = scb->cur_gfx_pipe;
    const bool is_mesh_draw = (mesh_args != nullptr);
    bool is_indirect = (!is_mesh_draw && indirect_buf != nullptr);
    // v2.0 Strike 5.9: Hot Indirect Draw Fast-Path (~15-25 ns/draw instead of ~545 ns/draw!)
    if (!is_mesh_draw && is_indirect && scb->fast_ind.valid && !scb->deferred_clear_col0 &&
        pipe == scb->fast_ind.pipe &&
        indexed == scb->fast_ind.indexed &&
        indirect_buf == scb->fast_ind.ind_buf &&
        count_buf == scb->fast_ind.cnt_buf &&
        scb->fast_ind.bk_idx < scb->rp_buckets.size() &&
        dev->rast.ds_cache_gen.load(std::memory_order_acquire) == scb->fast_ind.ds_gen &&
        dev->ds_res_gen.load(std::memory_order_acquire) == scb->fast_ind.res_gen &&
        dev->ds_dyn_ubo_gen.load(std::memory_order_acquire) == scb->fast_ind.dyn_gen) {
        auto& B = scb->rp_buckets[scb->fast_ind.bk_idx];
        if (B.active && B.draws.size() < scb->fast_ind.max_k &&
            scb->rp_pool_draws < 32768u &&
            (!scb->fast_ind.inc_dep || scb->wave_rp_op_dep_draws < SM_MEGA_MAX_DRAWS)) {
            if (scb->fast_ind.vtx_off_dirty) {
                for (uint32_t b = 0; b < 4u; ++b) {
                    scb->fast_ind.vs_tmp.vtx_offsets[b]    = (uint32_t)scb->vtx_offsets[b];
                    scb->fast_ind.vs_tmp.vtx_offsets_hi[b] = (uint32_t)scb->vtx_offsets[b + 4u];
                }
                if (__builtin_expect((pipe->used_vb_mask & 0xFF00u) != 0u, 0)) {
                    for (uint32_t b = 0; b < 8u; ++b) scb->fast_ind.vs_tmp.vtx_offsets_ext[b] = (uint32_t)scb->vtx_offsets[b + 8u];
                }
                scb->fast_ind.vtx_off_dirty = false;
            }
            if (scb->fast_ind.idx_off_dirty) {
                scb->fast_ind.vs_tmp.idx_buf_offset = (uint32_t)scb->idx_offset;
                scb->fast_ind.bd_tmpl.idx_byte_off  = (uint32_t)scb->idx_offset;
                scb->fast_ind.bd_tmpl.idx_max_elem  = (indexed && scb->idx_buf && scb->idx_buf->size > scb->idx_offset)
                    ? (uint32_t)std::min<uint64_t>((scb->idx_buf->size - scb->idx_offset) / scb->fast_ind.idx_esz, 0xFFFFFFFFULL) : 0u;
                uint32_t fi_bda_ep = 0u;
                scb->fast_ind.bd_tmpl.idx_cache_gen = indexed
                    ? sm_query_idx_cache_gen_indirect(dev, scb, pipe, scb->idx_buf, scb->idx_offset, fi_bda_ep) : 0u;
                scb->fast_ind.bd_tmpl.idx_bda_epoch = fi_bda_ep;
                scb->fast_ind.idx_off_dirty = false;
            }
            uint32_t slot = scb->draw_slab.alloc_one(dev->rast.draw_ring, 64u, sm_rings_try_reclaim, dev);
            scb->fast_ind.vs_tmp.draw_id    = draw_idx;
            scb->fast_ind.vs_tmp.vs_pad2[0] = slot;
            scb->fast_ind.vs_tmp.vs_pad2[1] = 0u;
            auto* dst_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + slot * sizeof(SmVsParamsUBO));
            memcpy(dst_ubo, &scb->fast_ind.vs_tmp, offsetof(SmVsParamsUBO, vs_pad2) + 2u * sizeof(uint32_t));
            if (__builtin_expect((pipe->used_vb_mask & 0xFF00u) != 0u, 0))
                memcpy(&dst_ubo->vtx_offsets_ext, &scb->fast_ind.vs_tmp.vtx_offsets_ext, 16u * sizeof(uint32_t));
            B.draws.push_back(scb->fast_ind.bd_tmpl);
            SmBatchedDraw& bd = B.draws.back();
            bd.vs_slot     = slot;
            bd.ind_w_off   = (uint32_t)(indirect_offset >> 2);
            bd.count_w_off = count_buf ? (uint32_t)(count_offset >> 2) : 0xFFFFFFFFu;
            bd.draw_idx    = draw_idx;
            bd.tap_global_draw_id = scb->tap_cur_draw_id;
            scb->rp_pool_draws++;
            if (scb->fast_ind.inc_dep) scb->wave_rp_op_dep_draws++;
            if (g_sm_prof_en) {
                scb->prof_draws_total++;
                scb->prof_draws_ind++;
                scb->prof_draws_batch++;
                scb->prof_disp_opt++;
                if (scb->fast_ind.is_no_fs_pipe) scb->prof_draws_dep++;
            }
            if (g_sm_cpu_prof_env) g_sm_cpu_prof.draw_fast_n.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        scb->fast_ind.valid = false;
    }
    VkBuffer ind_real_buf = is_indirect ? indirect_buf->real_buf : VK_NULL_HANDLE;
    VkBuffer cnt_real_buf = count_buf ? count_buf->real_buf : VK_NULL_HANDLE;
    uint32_t eff_count_w_off = count_buf ? (uint32_t)(count_offset >> 2) : 0xFFFFFFFFu;
    if (!pipe) return;
    if (pipe->bda_write_mode != 0u) {
        if (!is_mesh_draw || scb->batch.active || scb->occ_batch.active || !scb->rp_buckets.empty() ||
            !scb->blend_mats.empty() || scb->light_batch.active || scb->rp_buckets_deferred) {
            sm_flush_draw_batch(scb);
        }
        if (dev->idx_cache_any_bda_queried.load(std::memory_order_acquire)) {
            dev->bda_write_epoch.fetch_add(1, std::memory_order_release);
        }
    }
    sm_ensure_gfx_pipe_compiled(dev, pipe);
    smrast::icd::DrawCoreCtx ctx;
    ctx.scb = scb; ctx.vert_or_idx_count = vert_or_idx_count; ctx.instance_count = instance_count;
    ctx.first_vert_or_idx = first_vert_or_idx; ctx.vertex_offset = vertex_offset; ctx.first_instance = first_instance;
    ctx.indexed = indexed; ctx.indirect_buf = indirect_buf; ctx.indirect_offset = indirect_offset;
    ctx.count_buf = count_buf; ctx.count_offset = count_offset; ctx.draw_idx = draw_idx;
    ctx.mesh_args = mesh_args; ctx.dev = dev; ctx.pipe = pipe;
    ctx.is_mesh_draw = is_mesh_draw; ctx.is_indirect = is_indirect;
    ctx.ind_real_buf = ind_real_buf; ctx.cnt_real_buf = cnt_real_buf; ctx.eff_count_w_off = eff_count_w_off;
    if (ctx.setup_state()) return;
    if (ctx.prepare_ubos()) return;
    if (ctx.resolve_ds_and_try_batch()) return;
    ctx.execute_single_draw();
}
