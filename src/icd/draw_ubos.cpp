// draw_ubos.cpp — DrawCoreCtx RAW checks, ring slot allocation, and VS/GS/Tess/FS UBO emission
#include "draw_local.h"

namespace smrast::icd {

uint32_t DrawCoreCtx::write_fs_ubo_to_slot(uint32_t dst_slot, uint32_t p_in, uint32_t p_out, uint32_t p_hdr, bool keep_vis, uint32_t ws_cur_packed, uint32_t sp_peel_bits, SmFsParamsUBO* out_cpu) {
    auto& S = *S_ptr; (void)S;
        SmFsParamsUBO fu{};
        fu.width = W;
        fu.height = H;
        fu.vert_stride_vec4 = eff_vstride;
        fu.depth_write = (eff_dwrite && dep_img != nullptr) ? 1u : 0u;
        fu.rt_active_mask = 0;
        bool fq_stn_dtest_inline = (fused_quad && (fq_ro_dtest || (fq_1tri_depth && eff_dtest)) && eff_stest && dep_img && dep_img->stencil_buf &&
                                    (stn_can_write(eff_sf) || stn_can_write(eff_sb)));
        fu.stencil_enable = (eff_stest ? 1u : 0u) | ((dep_img && dep_img->stencil_buf) ? 2u : 0u) |
                            ((needs_stencil_dfail || fq_stn_dtest_inline) ? (4u | (((uint32_t)eff_dop & 7u) << 4u)) : 0u);
        fu.stencil_front_cfg = sm_pack_stencil_cfg(eff_sf);
        fu.stencil_back_cfg  = sm_pack_stencil_cfg(eff_sb);
        fu.stencil_refs = (eff_sf.reference & 0xFFu) | ((eff_sb.reference & 0xFFu) << 8u);
        fu.tiles_x = tx;
        fu.direct_2d = can_batch ? 0u : (fused_quad ? 2u : (direct_2d ? 1u : 0u));
        fu.batch_push_base = single_bp_slot;
        for (int k = 0; k < 4; ++k)
            fu.blend_const[k] = ((dmask & (1u << 4u)) && scb->has_dyn_blend_const) ? scb->dyn_blend_const[k] : pipe->blend_constants[k];
        for (uint32_t r = 0; r < SM_MAX_MRT; ++r) {
            uint32_t att = loc_to_att[r];
            if (col_imgs[r] && eff_cwm[r] != 0u && att < SM_MAX_MRT) {
                fu.rt_active_mask |= (1u << r);
                VkFormat rf = (col_views[r] && col_views[r]->format != VK_FORMAT_UNDEFINED)
                              ? col_views[r]->format : col_imgs[r]->format;
                fu.rt_fmt[r] = sm_format_code(rf);
            } else {
                fu.rt_fmt[r] = 0;
            }
            uint32_t ba = (att < SM_MAX_MRT) ? att : r;
            fu.rt_blend_en[r]   = (pipe->blend_enable[ba] && !pipe->logic_op_enable) ? 1u : 0u;
            fu.rt_src_blend[r]  = (uint32_t)pipe->src_color_blend[ba];
            fu.rt_dst_blend[r]  = (uint32_t)pipe->dst_color_blend[ba];
            fu.rt_blend_op[r]   = sm_encode_blend_op(pipe->color_blend_op[ba]);
            fu.rt_src_alpha[r]  = (uint32_t)pipe->src_alpha_blend[ba];
            fu.rt_dst_alpha[r]  = (uint32_t)pipe->dst_alpha_blend[ba];
            fu.rt_alpha_op[r]   = sm_encode_blend_op(pipe->alpha_blend_op[ba]);
            fu.rt_write_mask[r] = eff_cwm[r] & 0xFu;
            fu.rt_stride_px[r]  = (col_imgs[r] && col_imgs[r]->linear_aliased) ? col_imgs[r]->row_stride_px : W;
        }
        fu.extra_cfg2 = ((eff_ff == VK_FRONT_FACE_CLOCKWISE) ? 1u : 0u) |
                        (pipe->alpha_to_one ? 2u : 0u) |
                        (eff_drect_en ? (4u | (eff_drect_excl ? 8u : 0u) | ((eff_drect_cnt & 15u) << 4u)) : 0u) |
                        (pstats_fs_active ? 256u : 0u) |
                        (pipe->fs_sem.has_fragment_interlock ? 512u : 0u) |
                        (pipe->fs_sem.has_post_depth_coverage ? 1024u : 0u) |
                        (eff_sample_locs_en ? 2048u : 0u) |
                        ((eff_cons_mode & 3u) << 12u) |
                        (eff_vrs_active ? 16384u : 0u) |
                        ((pipe->last_provoking_vertex && topo_code <= 1u) ? 32768u : 0u) |
                        ((vsfs_quad_fused && absorb_dclr) ? 0x00020000u : 0u) |
                        (((dep_img && (dep_img->format == VK_FORMAT_D24_UNORM_S8_UINT || dep_img->format == VK_FORMAT_X8_D24_UNORM_PACK32)) ? 1u :
                          (dep_img && (dep_img->format == VK_FORMAT_D16_UNORM || dep_img->format == VK_FORMAT_D16_UNORM_S8_UINT)) ? 2u : 0u) << 18u);
        if (vsfs_quad_fused && absorb_dclr) memcpy(fu.blend_const, scb->deferred_clear_words0, 16u);
        if (eff_sample_locs_en) {
            memcpy(fu.sample_locs, eff_sample_locs, sizeof(fu.sample_locs));
        }
        fu.cons_over_extra = eff_cons_extra;
        if (eff_vrs_active) {
            auto vrs_l2 = [](uint32_t v) -> uint32_t { return (v >= 4u) ? 2u : ((v >= 2u) ? 1u : 0u); };
            fu.vrs_comb_ops = ((uint32_t)eff_vrs_comb0 & 7u) |
                              (((uint32_t)eff_vrs_comb1 & 7u) << 4u) |
                              ((vrs_l2(eff_vrs_h) & 3u) << 8u) |
                              ((vrs_l2(eff_vrs_w) & 3u) << 10u) |
                              (pipe->vs_writes_prim_vrs ? 4096u : 0u) |
                              ((eff_vrs_img && eff_vrs_img->attach_bda != 0ULL) ? 8192u : 0u);
            if (eff_vrs_img && eff_vrs_img->attach_bda != 0ULL) {
                fu.vrs_img_bda_lo = (uint32_t)(eff_vrs_img->attach_bda & 0xFFFFFFFFULL);
                fu.vrs_img_bda_hi = (uint32_t)(eff_vrs_img->attach_bda >> 32);
                fu.vrs_texel_w    = std::max(1u, eff_vrs_tw);
                fu.vrs_texel_h    = std::max(1u, eff_vrs_th);
                fu.vrs_stride     = eff_vrs_img->linear_aliased ? eff_vrs_img->row_stride_px
                                                                : std::max(1u, eff_vrs_img->extent.width >> eff_vrs_mip);
            }
        }
        fu.adv_blend_cfg = (pipe->adv_src_premul ? 1u : 0u) |
                           (pipe->adv_dst_premul ? 2u : 0u) |
                           (((uint32_t)pipe->adv_overlap & 3u) << 2u);
        if (pstats_fs_active) {
            fu.pstats_query_slot = scb->active_pstats_idx * 16u + 7u;
            fu.pstats_bda_lo     = (uint32_t)(scb->active_pstats_qp->occ_bda & 0xFFFFFFFFULL);
            fu.pstats_bda_hi     = (uint32_t)(scb->active_pstats_qp->occ_bda >> 32);
        }
        if (eff_drect_en) {
            for (uint32_t k = 0; k < eff_drect_cnt && k < 8u; ++k) {
                fu.discard_rects[k][0] = eff_drects[k].offset.x;
                fu.discard_rects[k][1] = eff_drects[k].offset.y;
                fu.discard_rects[k][2] = (int32_t)std::min<int64_t>((int64_t)eff_drects[k].offset.x + (int64_t)eff_drects[k].extent.width, (int64_t)INT32_MAX);
                fu.discard_rects[k][3] = (int32_t)std::min<int64_t>((int64_t)eff_drects[k].offset.y + (int64_t)eff_drects[k].extent.height, (int64_t)INT32_MAX);
            }
        }
        fu.peel_in_base  = p_in;
        fu.peel_out_base = p_out;
        fu.peel_out_hdr  = p_hdr;
        uint32_t pre_fs_cc = pipe->vs_writes_clip_dist ? pipe->vs_clip_count : 0u;
        bool fq_need_dtest = (fused_quad && (fq_ro_dtest || ((fq_1tri_depth || fq_2tri_depth) && eff_dtest)) && eff_dop != VK_COMPARE_OP_ALWAYS);
        static const bool kNoPfMsaa2 = (false);
        const bool allow_pf_msaa2 = (!pipe->sample_shading && !kNoPfMsaa2);
        const uint32_t msaa_ec = (pass_msaa > 1u)
            ? (0x01000000u | (pipe->sample_shading ? 0x02000000u : 0u) |
               (pass_msaa_2x ? (0x04000000u | (allow_pf_msaa2 ? 0x10000000u : 0u)) : 0u))
            : 0u;
        fu.extra_cfg     = (pipe->logic_op_enable ? (1u | (((uint32_t)pipe->logic_op & 15u) << 1u)) : 0u) |
                           ((use_late_z || fq_need_dtest) ? (32u | (((uint32_t)eff_dop & 7u) << 6u)) : 0u) |
                           ((eff_db_en && (fused_quad || use_late_z)) ? 512u : 0u) |
                           (occ_active ? 1024u : 0u) |
                           (keep_vis ? 2048u : 0u) |
                           ((pre_fs_cc & 15u) << 16u) |
                           msaa_ec |
                           (can_direct_img_quad ? 0x80000000u : 0u) |
                           sp_peel_bits;
        fu.occ_query_idx   = occ_active ? scb->active_occ_idx : 0u;
        fu.depth_bounds[0] = eff_min_db;
        fu.depth_bounds[1] = eff_max_db;
        fu.view_index        = scb->cur_view_index;
        fu.ws_cursor_idx     = ws_cur_packed;
        fu.mat_filter_id     = 0u;
        fu.line_stipple_cfg  = eff_line_stipple_cfg;
        if (vsfs_quad_fused) {
            fu.quad_vp[0] = vp.x; fu.quad_vp[1] = vp.y; fu.quad_vp[2] = vp.width; fu.quad_vp[3] = vp.height;
            fu.quad_sc[0] = sc_x0; fu.quad_sc[1] = sc_y0; fu.quad_sc[2] = sc_x1; fu.quad_sc[3] = sc_y1;
            fu.quad_z[0]  = vp.minDepth; fu.quad_z[1] = vp.maxDepth;
            fu.quad_meta  = (total_tris & 15u) | ((topo_code & 7u) << 4u) |
                            ((eff_cull & VK_CULL_MODE_BACK_BIT) ? 256u : 0u) |
                            ((eff_cull & VK_CULL_MODE_FRONT_BIT) ? 512u : 0u) |
                            ((eff_ff == VK_FRONT_FACE_CLOCKWISE) ? 1024u : 0u) |
                            (!pipe->depth_clip ? 2048u : 0u) |
                            (pipe->last_provoking_vertex ? 4096u : 0u) |
                            ((indexed && eff_prim_restart) ? 8192u : 0u);
        }
        if (vsfs_quad_fused) {
            fu.qv_vb0_lo     = (uint32_t)(vsfs_vb_bda[0] & 0xFFFFFFFFULL);
            fu.qv_vb0_hi     = (uint32_t)(vsfs_vb_bda[0] >> 32);
            fu.qv_vb1_lo     = (uint32_t)(vsfs_vb_bda[1] & 0xFFFFFFFFULL);
            fu.qv_vb1_hi     = (uint32_t)(vsfs_vb_bda[1] >> 32);
            fu.qv_vb0_stride = vsfs_vb_stride[0];
            fu.qv_vb1_stride = vsfs_vb_stride[1];
            fu.qv_vcount     = (total_verts & 0xFFu) | ((vsfs_inst_mask & 3u) << 8u) |
                               ((vsfs_vb_sub[0] & 3u) << 16u) | ((vsfs_vb_sub[1] & 3u) << 18u);
            if (indexed) {
                fu.peel_out_base = (uint32_t)(vsfs_ib_bda & 0xFFFFFFFFULL);
                fu.peel_out_hdr  = (uint32_t)(vsfs_ib_bda >> 32);
                fu.ws_cursor_idx = first_vert_or_idx;
                fu.mat_filter_id = (vsfs_ib_tc & 3u) | ((vsfs_ib_sub & 3u) << 2u);
                fu.qv_fvert      = (uint32_t)vertex_offset;
            } else {
                fu.mat_filter_id = 0u;
                fu.qv_fvert      = first_vert_or_idx;
            }
            fu.qv_finst      = first_instance;
            fu.qv_draw_id    = draw_idx;
        } else {
            fu.qv_vb0_lo = fu.qv_vb0_hi = fu.qv_vb1_lo = fu.qv_vb1_hi = 0u;
            fu.qv_vb0_stride = fu.qv_vb1_stride = fu.qv_vcount = fu.qv_fvert = fu.qv_finst = fu.qv_draw_id = 0u;
        }
        fu.fs_ext_pad[0] = scb->layered_stack_in_draw ? scb->layered_stack_h : 0u;
        if (out_cpu) *out_cpu = fu;
        memcpy((uint8_t*)dev->rast.fs_ubo_ptr + dst_slot * sizeof(SmFsParamsUBO), &fu, sizeof(SmFsParamsUBO));
        return fu.extra_cfg;
}

bool DrawCoreCtx::prepare_ubos() {
    // v2.0 Pillar B: Exact GFX descriptor-set RAW check (only for non-batched draws; batched draws check once at flush!)
    if (!can_batch && !scb->wave_rt_jobs.empty() && !scb->wave_gfx_sets_clean) {
        sm_wave_flush_for_ds(scb, scb->gfx_set_mask, scb->gfx_sets, scb->gfx_push_descs, false);
        scb->wave_gfx_sets_clean = true;
    }
    if (occ_direct_ok && dep_img && !scb->wave_rt_jobs.empty()) {
        sm_wave_flush_if_img(scb, dep_img);
    }
    static const bool kEnableRpReorderPre = (true);
    const bool pers_mega_pre = disp.allow_persistent_ws && ((sm_get_pers_mask(dev) & 0x01u) != 0u);
    const bool stn_writes_pre = eff_stest && dep_img && dep_img->has_stencil && (stn_can_write(eff_sf) || stn_can_write(eff_sb));
    const bool stn_reorder_ok_pre = !eff_stest || !stn_writes_pre ||
                                    (stencil_batch_ok && eff_sf.compareOp == VK_COMPARE_OP_ALWAYS && eff_sb.compareOp == VK_COMPARE_OP_ALWAYS);
    const bool reorder_ok_pre = can_batch && !scb->layered_stack_in_draw && pass_msaa == 1u && kEnableRpReorderPre && pers_mega_pre && !batchable_blend && stn_reorder_ok_pre &&
                                ((eff_dwrite && depth_ordered_op) || equal_prepass_op);
    pkey_pre = 1469598103934665603ULL;
    if (reorder_ok_pre) {
        auto pmix = [&](uint64_t v) { pkey_pre ^= v; pkey_pre *= 1099511628211ULL; };
        pmix(((uint64_t)W << 32) | H);
        pmix((uint64_t)(uintptr_t)dep_img);
        pmix(num_col);
        for (uint32_t r = 0; r < num_col; ++r) pmix((uint64_t)(uintptr_t)col_imgs[r]);
        pmix(((uint64_t)eff_dwrite << 1) | ((uint64_t)eff_dop << 2) | ((uint64_t)eff_stest << 6) |
             ((uint64_t)can_use_hiz << 7) | ((uint64_t)eff_db_en << 8) | ((uint64_t)(pass_msaa > 1u) << 9));
        if (eff_db_en) {
            uint32_t mb0 = 0, mb1 = 0; memcpy(&mb0, &eff_min_db, 4); memcpy(&mb1, &eff_max_db, 4);
            pmix(((uint64_t)mb0 << 32) | mb1);
        }
        if (scb->batch.active || !scb->blend_mats.empty()) sm_flush_draw_batch(scb, false);
        if (!scb->rp_buckets.empty() && (!scb->rp_pool_reorderable || scb->rp_pool_key != pkey_pre ||
                                         scb->rp_pool_draws >= 16384u || scb->rp_buckets.size() >= 256u)) {
            sm_flush_draw_batch(scb, false);
        }
    }
    wave_on = sm_wave_cwd_enabled(dev, scb);
    if (wave_on) {
        if (reorder_ok_pre && !use_emit && !do_xfb && !scb->cond_render_active) {
            if (scb->force_new_mdi_bucket) {
                rslot = sm_wave_alloc_slot(scb, sm_wave_rp_exclude_mask(scb));
                if (rslot == 0u && !scb->rp_buckets.empty()) {
                    sm_flush_draw_batch(scb, false);
                    rslot = sm_wave_alloc_slot(scb, sm_wave_rp_exclude_mask(scb));
                }
                if (rslot != 0u) scb->wave_rp_mdi_slot_mask |= (1u << rslot);
            } else {
                const bool is_disc_draw = (!eff_no_fs && pipe->fs_has_discard);
                if (is_disc_draw) {
                    bool need_disc_roll = (scb->wave_rp_slot_disc != 0u) &&
                                          (scb->wave_rp_disc_draws >= SM_MEGA_MAX_DRAWS || scb->wave_rp_disc_mats >= SM_NANITE_MAX_MATS);
                    if (need_disc_roll) {
                        scb->wave_rp_mdi_slot_mask |= (1u << scb->wave_rp_slot_disc);
                        uint32_t ns = sm_wave_alloc_slot(scb, sm_wave_rp_exclude_mask(scb));
                        if (ns == 0u && !scb->rp_buckets.empty()) {
                            sm_flush_draw_batch(scb, false);
                            ns = sm_wave_alloc_slot(scb, sm_wave_rp_exclude_mask(scb));
                        }
                        if (ns != 0u) {
                            scb->wave_rp_slot_disc = ns;
                            scb->wave_rp_disc_draws = 0u;
                            scb->wave_rp_disc_mats = 0u;
                        }
                    }
                    if (scb->wave_rp_slot_disc == 0u)
                        scb->wave_rp_slot_disc = sm_wave_alloc_slot(scb, sm_wave_rp_exclude_mask(scb));
                    rslot = scb->wave_rp_slot_disc;
                } else {
                    // Opt 15.0a: Count ALL opaque draws (depth-only AND color-opaque) so >2048-draw color MegaBatches roll slots cleanly!
                    bool need_op_roll = (scb->wave_rp_slot_op != 0u) &&
                                        (scb->wave_rp_op_dep_draws >= SM_MEGA_MAX_DRAWS || scb->wave_rp_op_col_mats >= SM_NANITE_MAX_MATS);
                    if (need_op_roll) {
                        scb->wave_rp_mdi_slot_mask |= (1u << scb->wave_rp_slot_op);
                        uint32_t ns = sm_wave_alloc_slot(scb, sm_wave_rp_exclude_mask(scb));
                        if (ns == 0u && !scb->rp_buckets.empty()) {
                            sm_flush_draw_batch(scb, false);
                            ns = sm_wave_alloc_slot(scb, sm_wave_rp_exclude_mask(scb));
                        }
                        if (ns != 0u) {
                            scb->wave_rp_slot_op = ns;
                            scb->wave_rp_op_dep_draws = 0u;
                            scb->wave_rp_op_col_mats = 0u;
                        }
                    }
                    if (scb->wave_rp_slot_op == 0u)
                        scb->wave_rp_slot_op = sm_wave_alloc_slot(scb, sm_wave_rp_exclude_mask(scb));
                    rslot = scb->wave_rp_slot_op;
                }
            }
        } else {
            rslot = 0u;
        }
    }
    if (is_light_mark || is_light_shade_cand || occ_direct_ok) rslot = 0u;
    if (mesh_wave_elig) {
        if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 3u);
        if (scb->mesh_wave.size() >= dev->rast.num_slots) sm_flush_mesh_wave(scb);
        rslot = (uint32_t)scb->mesh_wave.size();
    }
    bool emit_low_vram = false;
    if (use_emit && dev->pd) {
        uint64_t dev_vram = 0;
        for (uint32_t hi = 0; hi < dev->pd->mem_props.memoryHeapCount; ++hi) {
            if (dev->pd->mem_props.memoryHeaps[hi].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                dev_vram = std::max<uint64_t>(dev_vram, dev->pd->mem_props.memoryHeaps[hi].size);
        }
        emit_low_vram = (dev_vram > 0 && dev_vram < (8ULL << 30));
    }
    const uint32_t clip_buf_stride = std::max(use_emit ? pipe->vs_out_stride_vec4 : eff_vstride, eff_vstride);
    // Aux slots (rslot > 0) are intentionally sized to 2M verts / 1M tris to save ~52% VRAM;
    // do not force every aux slot to double to 4M/2.5M (and leak old buffers into retired_bufs) on indirect draws.
    uint32_t req_v_raw = is_indirect ? ((rslot > 0u) ? 2000000u : 4000000u) : (total_verts + 900000u);
    uint32_t req_v = (clip_buf_stride > SM_VERT_STRIDE_VEC4)
        ? (uint32_t)std::min<uint64_t>(((uint64_t)req_v_raw * clip_buf_stride + SM_VERT_STRIDE_VEC4 - 1u) / SM_VERT_STRIDE_VEC4, 0x800000ULL)
        : req_v_raw;
    uint32_t req_t = is_indirect ? ((rslot > 0u) ? 1000000u : SM_MAX_TRIS_PER_DRAW) : (total_tris * (use_prim_bin ? (poly_non_fill ? 6u : 2u) : 1u) + 390000u);
    if (use_emit) {
        if (use_mesh && rslot > 0u) {
            req_v = std::max(req_v, 2000000u);
            req_t = std::max(req_t, 1000000u);
        } else {
            req_t = std::max(req_t, emit_low_vram ? 1048576u : SM_MAX_TRIS_PER_DRAW);
        }
    }
    {
        auto& S_pre = dev->rast.slot(rslot);
        bool grow_vis  = (S_pre.vis_buf != VK_NULL_HANDLE && (W > S_pre.cur_w || H > S_pre.cur_h));
        bool grow_geom = (S_pre.clip_vert_buf != VK_NULL_HANDLE && (req_v > S_pre.cap_verts || req_t > S_pre.cap_tris));
        if (grow_vis || grow_geom) {
            if (scb->batch.active || scb->occ_batch.active || !scb->rp_buckets.empty() || !scb->blend_mats.empty() || scb->light_batch.active || !scb->mesh_wave.empty()) {
                sm_flush_draw_batch(scb, false);
                if (mesh_wave_elig) rslot = (uint32_t)scb->mesh_wave.size();
            }
            if ((scb->wave_busy_slot_mask & (1u << rslot)) != 0u)
                sm_wave_flush_all(scb, 3u);
            if (wave_on && reorder_ok_pre && !use_emit && !do_xfb && !scb->cond_render_active) {
                if (scb->force_new_mdi_bucket) {
                    if (rslot != 0u) scb->wave_rp_mdi_slot_mask |= (1u << rslot);
                } else if (!eff_no_fs && pipe->fs_has_discard) {
                    scb->wave_rp_slot_disc = rslot;
                } else {
                    scb->wave_rp_slot_op   = rslot;
                }
            }
        }
    }
    if (rslot != 0u) sm_ensure_slot_vis_ready(scb, W, H, rslot);
    S_ptr = &dev->rast.slot(rslot);
    auto& S = *S_ptr;
    if (req_v > S.cap_verts || req_t > S.cap_tris || S.clip_vert_buf == VK_NULL_HANDLE) {
        sm_ensure_geom_capacity(dev, req_v, req_t, rslot);
        scb->last_vs_ds = VK_NULL_HANDLE;
    }
    const uint32_t need_gs_verts = emit_low_vram ? 1500000u : 2500000u;
    if (use_emit && !use_mesh && (dev->rast.cap_gs_verts < need_gs_verts || dev->rast.gs_vert_buf == VK_NULL_HANDLE)) {
        if (!sm_ensure_gs_capacity(dev, need_gs_verts)) {
            if (need_gs_verts > 1500000u) (void)sm_ensure_gs_capacity(dev, 1500000u);
            if (dev->rast.cap_gs_verts < 1500000u) {
                fprintf(stderr, "[SmRast] WARN: sm_ensure_gs_capacity(%u) failed (cap=%u); TES/GS/Mesh output may clamp\n",
                        need_gs_verts, dev->rast.cap_gs_verts);
            }
        }
    }
    cap_tiles = S.tiles_x * S.tiles_y;
    if (!can_batch && !(is_light_mark || is_light_shade_cand) && !scb->wave_rt_jobs.empty()) {
        sm_wave_flush_if_rt_overlap(scb, dep_img, col_imgs,
                                    (int16_t)(std::max(0, sc_x0) >> 4), (int16_t)(std::max(0, sc_y0) >> 4),
                                    (int16_t)((sc_x1 + 15) >> 4), (int16_t)((sc_y1 + 15) >> 4));
    }
    if (g_sm_prof_en) {
        scb->prof_draws_total++;
        if (fused_quad || small_tri_coop) scb->prof_draws_small++;
        if (is_indirect)         scb->prof_draws_ind++;
        if (!pipe->fs_comp_pipe) scb->prof_draws_dep++;
        if (can_batch)           scb->prof_draws_batch++;
    }
    hiz_buf = can_use_hiz ? dep_img->hiz_buf : dev->rast.dummy_buf;
    if (eff_stest && dep_img && dep_img->has_stencil && (stn_can_write(eff_sf) || stn_can_write(eff_sb))) {
        dep_img->stencil_dirty = true;
        scb->pass_wrote_stn = true;
    }

    SM_XRAY("  Draw(v=%u inst=%u idx=%d ind=%d gs=%d fs=%d dt=%d dw=%d st=%d bl0=%d wm0=0x%x)",
            vert_or_idx_count, instance_count, (int)indexed, (int)is_indirect, (int)use_gs,
            pipe->fs_comp_pipe ? 1 : 0, (int)eff_dtest, (int)eff_dwrite, (int)eff_stest,
            (int)pipe->blend_enable[0], pipe->color_write_mask[0]);
    if (eff_stest && !can_batch && !stencil_only_fine) {
        SM_XRAY("    [STN-DIAG] any_col=%d wm=[0x%x,0x%x] comm=%d smask=%d fse=%d fsd=%d cull=%u sf=(op=%u,%u,%u,%u cm=0x%x wm=0x%x r=%u) sb=(op=%u,%u,%u,%u cm=0x%x wm=0x%x r=%u)",
                (int)any_col_rt, pipe->color_write_mask[0], pipe->color_write_mask[1], (int)stn_ops_commute(),
                (int)pipe->fs_sem.writes_sample_mask, (int)pipe->fs_sem.has_side_effects(), (int)pipe->fs_has_discard_or_depth,
                (unsigned)eff_cull,
                (unsigned)eff_sf.compareOp, (unsigned)eff_sf.failOp, (unsigned)eff_sf.passOp, (unsigned)eff_sf.depthFailOp,
                eff_sf.compareMask & 0xFFu, eff_sf.writeMask & 0xFFu, eff_sf.reference & 0xFFu,
                (unsigned)eff_sb.compareOp, (unsigned)eff_sb.failOp, (unsigned)eff_sb.passOp, (unsigned)eff_sb.depthFailOp,
                eff_sb.compareMask & 0xFFu, eff_sb.writeMask & 0xFFu, eff_sb.reference & 0xFFu);
    }

    // Geometry capacity already ensured above (with flush-before-grow safety); compute clip reserve bases
    const uint32_t eff_clip_cap_verts = (clip_buf_stride > SM_VERT_STRIDE_VEC4)
        ? (uint32_t)std::min<uint64_t>((uint64_t)S.cap_verts * SM_VERT_STRIDE_VEC4 / clip_buf_stride, 0x800000ULL)
        : S.cap_verts;
    if (use_mesh) {
        const uint64_t mv_vec4s = (uint64_t)S.cap_verts * (uint64_t)SM_VERT_STRIDE_VEC4;
        const uint32_t eff_mv_cap = (uint32_t)std::min<uint64_t>(mv_vec4s / std::max(1u, eff_vstride), 0x800000ULL);
        extra_v_base = (eff_mv_cap > 1000000u) ? (eff_mv_cap - 900000u) : (eff_mv_cap / 4u);
    } else {
        extra_v_base = (eff_clip_cap_verts > 1000000u) ? (eff_clip_cap_verts - 900000u) : (eff_clip_cap_verts * 3u / 4u);
    }
    extra_t_base = (S.cap_tris  > 500000u)  ? (S.cap_tris  - 390000u) : (S.cap_tris  * 3u / 4u);

    auto alloc_draw_slot = [&]() -> uint32_t {
        return scb->draw_slab.alloc_one(dev->rast.draw_ring, 64u, sm_rings_try_reclaim, dev);
    };
    slot = alloc_draw_slot();
    fs_dyn_ubo_byte_off = 0; vs_dyn_ubo_byte_off = 0;
    fs_dyn_ubo_real_buf = dev->rast.dummy_buf;
    vs_dyn_ubo_real_buf = dev->rast.dummy_buf;
    bool need_fs_du = (pipe->fs_batched_dyn_ubo_ok && pipe->fs_dyn_ubo_set < 16u && (scb->gfx_set_mask & (1u << pipe->fs_dyn_ubo_set)));
    bool need_vs_du = (pipe->vs_batched_dyn_ubo_ok && pipe->vs_dyn_ubo_set < 16u && (scb->gfx_set_mask & (1u << pipe->vs_dyn_ubo_set)));
    if (need_fs_du || need_vs_du) {
        // v2.0 Lock-free per-CB 2-entry MRU dynamic UBO lookup (eliminates per-draw dev->mtx contention!)
        uint64_t du_gen = dev->ds_dyn_ubo_gen.load(std::memory_order_acquire);
        if (scb->dyn_ubo_mru_gen != du_gen) {
            scb->dyn_ubo_mru_gen = du_gen;
            scb->dyn_ubo_mru_key[0] = scb->dyn_ubo_mru_key[1] = 0;
            scb->dyn_ubo_mru_buf[0] = scb->dyn_ubo_mru_buf[1] = VK_NULL_HANDLE;
            scb->dyn_ubo_mru_off[0] = scb->dyn_ubo_mru_off[1] = 0;
        }
        uint64_t fk = need_fs_du ? sm_ds_bind_key(scb->gfx_sets[pipe->fs_dyn_ubo_set], pipe->fs_dyn_ubo_binding) : 0;
        uint64_t vk = need_vs_du ? sm_ds_bind_key(scb->gfx_sets[pipe->vs_dyn_ubo_set], pipe->vs_dyn_ubo_binding) : 0;
        bool f_hit = !need_fs_du || (scb->dyn_ubo_mru_key[0] == fk && scb->dyn_ubo_mru_buf[0] != VK_NULL_HANDLE);
        bool v_hit = !need_vs_du || (scb->dyn_ubo_mru_key[1] == vk && scb->dyn_ubo_mru_buf[1] != VK_NULL_HANDLE);
        if (!f_hit || !v_hit) {
            std::lock_guard<std::mutex> lk(dev->mtx);
            if (!f_hit) {
                auto mit = dev->ds_meta_map.find(scb->gfx_sets[pipe->fs_dyn_ubo_set]);
                if (mit != dev->ds_meta_map.end() && mit->second) {
                    for (const auto& e : mit->second->dyn) {
                        if (e.binding == pipe->fs_dyn_ubo_binding && e.rec.real_buf != VK_NULL_HANDLE) {
                            auto bit = dev->live_buf_id.find(e.rec.real_buf);
                            if (bit != dev->live_buf_id.end() && bit->second == e.rec.res_id) {
                                mit->second->dyn_cached = true;
                                scb->dyn_ubo_mru_key[0] = fk;
                                scb->dyn_ubo_mru_buf[0] = e.rec.real_buf;
                                scb->dyn_ubo_mru_off[0] = e.rec.base_offset;
                                f_hit = true;
                            }
                            break;
                        }
                    }
                }
            }
            if (!v_hit) {
                auto mit = dev->ds_meta_map.find(scb->gfx_sets[pipe->vs_dyn_ubo_set]);
                if (mit != dev->ds_meta_map.end() && mit->second) {
                    for (const auto& e : mit->second->dyn) {
                        if (e.binding == pipe->vs_dyn_ubo_binding && e.rec.real_buf != VK_NULL_HANDLE) {
                            auto bit = dev->live_buf_id.find(e.rec.real_buf);
                            if (bit != dev->live_buf_id.end() && bit->second == e.rec.res_id) {
                                mit->second->dyn_cached = true;
                                scb->dyn_ubo_mru_key[1] = vk;
                                scb->dyn_ubo_mru_buf[1] = e.rec.real_buf;
                                scb->dyn_ubo_mru_off[1] = e.rec.base_offset;
                                v_hit = true;
                            }
                            break;
                        }
                    }
                }
            }
        }
        if (need_fs_du && f_hit) {
            fs_dyn_ubo_real_buf = scb->dyn_ubo_mru_buf[0];
            uint32_t dyn_off = (pipe->fs_dyn_ubo_slot < scb->gfx_dyn_counts[pipe->fs_dyn_ubo_set])
                               ? scb->gfx_dyn_offs[pipe->fs_dyn_ubo_set][pipe->fs_dyn_ubo_slot] : 0u;
            fs_dyn_ubo_byte_off = (uint32_t)scb->dyn_ubo_mru_off[0] + dyn_off;
        }
        if (need_vs_du && v_hit) {
            vs_dyn_ubo_real_buf = scb->dyn_ubo_mru_buf[1];
            uint32_t dyn_off = (pipe->vs_dyn_ubo_slot < scb->gfx_dyn_counts[pipe->vs_dyn_ubo_set])
                               ? scb->gfx_dyn_offs[pipe->vs_dyn_ubo_set][pipe->vs_dyn_ubo_slot] : 0u;
            vs_dyn_ubo_byte_off = (uint32_t)scb->dyn_ubo_mru_off[1] + dyn_off;
        }
    }
    single_bp_slot = 0;
    if (!vsfs_quad_fused && !can_batch && (pipe->fs_batched_push_ok || pipe->fs_batched_dyn_ubo_ok || (pipe->fs_bindless_ok && !use_fs_nobind) || pipe->vs_batched_push_ok || (pipe->vs_bindless_ok && !use_vs_nobind))) {
        single_bp_slot = sm_ring_alloc_one(dev, dev->rast.batch_meta_ring);
        if ((pipe->fs_batched_push_ok || pipe->vs_batched_push_ok) && scb->push_size > 0)
            memcpy((uint8_t*)dev->rast.batch_push_ptr + (size_t)single_bp_slot * 128u, scb->push_data, std::min(scb->push_size, 128u));
        if (pipe->fs_batched_dyn_ubo_ok)
            dev->rast.batch_dyn_off_ptr[single_bp_slot] = fs_dyn_ubo_byte_off;
        if (has_cur_mat_entry && pipe->vs_bindless_ok && !use_vs_nobind) {
            memcpy(dev->rast.bindless_mat_ptr + single_bp_slot, &cur_mat_entry, sizeof(SmBindlessMatEntry));
        } else if (has_cur_mat_entry && pipe->fs_bindless_ok && !use_fs_nobind) {
            memcpy(dev->rast.bindless_mat_ptr + single_bp_slot, &cur_mat_entry, offsetof(SmBindlessMatEntry, vs_ubo_lo));
        } else if (!has_cur_mat_entry && ((pipe->vs_bindless_ok && !use_vs_nobind) || (pipe->fs_bindless_ok && !use_fs_nobind))) {
            // Fail-closed: if nobind pipe fallback was unavailable, never leave zero/null BDA pointers in bindless_mat_ptr.
            SmBindlessMatEntry safe_entry{};
            uint32_t dlo = (uint32_t)(dev->rast.dummy_buf_bda & 0xFFFFFFFFULL);
            uint32_t dhi = (uint32_t)(dev->rast.dummy_buf_bda >> 32u);
            for (uint32_t k = 0; k < SM_BINDLESS_MAX_UBOS; ++k) {
                safe_entry.ubo_lo[k] = dlo; safe_entry.ubo_hi[k] = dhi;
                safe_entry.vs_ubo_lo[k] = dlo; safe_entry.vs_ubo_hi[k] = dhi;
            }
            memcpy(dev->rast.bindless_mat_ptr + single_bp_slot, &safe_entry, sizeof(SmBindlessMatEntry));
        }
    }

    // L1-buffered VS UBO build + single contiguous memcpy into Write-Combined PCIe BAR (skipped 100% on vsfs_quad_fused!)
    vs_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + slot * sizeof(SmVsParamsUBO));
    if (!vsfs_quad_fused) {
    SmCpuScope _cs_du(g_sm_cpu_prof.draw_ubo_ns);
    vs_tmp.vertex_count       = total_verts;
    vs_tmp.first_vertex       = indexed ? 0 : first_vert_or_idx;
    vs_tmp.instance_idx       = first_instance;
    vs_tmp.indexed            = indexed ? (scb->idx_type == VK_INDEX_TYPE_UINT16 ? 1u : (scb->idx_type == VK_INDEX_TYPE_UINT8_EXT ? 3u : 2u)) : 0u;
    vs_tmp.first_index        = indexed ? first_vert_or_idx : 0;
    vs_tmp.vertex_offset      = vertex_offset;
    vs_tmp.vert_stride_vec4   = use_emit ? pipe->vs_out_stride_vec4 : eff_vstride;
    vs_tmp.idx_buf_offset     = (uint32_t)scb->idx_offset;
    vs_tmp.verts_per_instance = verts_per_inst;
    vs_tmp.vtx_inst_rate_mask = eff_vtx_inst_mask;
    vs_tmp.prim_restart_en    = (indexed && eff_prim_restart) ? 1u : 0u;
    vs_tmp.clip_vert_base     = 0u;
    vs_tmp.view_index         = scb->cur_view_index;
    vs_tmp.draw_id            = draw_idx;
    vs_tmp.vs_pad[0]          = 0u;
    vs_tmp.vs_pad[1]          = single_bp_slot;
    vs_tmp.vs_dyn_ubo_off     = vs_dyn_ubo_byte_off;
    vs_tmp.vs_pad2[0]         = slot;
    vs_tmp.vs_pad2[1]         = scb->split_base_inst_delta;
    for (uint32_t b = 0; b < 4u; ++b) {
        vs_tmp.vtx_offsets[b]    = (uint32_t)scb->vtx_offsets[b];
        vs_tmp.vtx_strides[b]    = ((dmask & (1u << 12u)) && scb->has_dyn_vtx_stride[b]) ? scb->dyn_vtx_strides[b] : eff_vtx_base_strides[b];
        vs_tmp.vtx_offsets_hi[b] = (uint32_t)scb->vtx_offsets[b + 4u];
        vs_tmp.vtx_strides_hi[b] = ((dmask & (1u << 12u)) && scb->has_dyn_vtx_stride[b + 4u]) ? scb->dyn_vtx_strides[b + 4u] : eff_vtx_base_strides[b + 4u];
    }
    if (__builtin_expect((eff_used_vb_mask & 0xFF00u) != 0u, 0)) {
        for (uint32_t b = 0; b < 8u; ++b) {
            const uint32_t bi = b + 8u;
            vs_tmp.vtx_offsets_ext[b] = (uint32_t)scb->vtx_offsets[bi];
            vs_tmp.vtx_strides_ext[b] = ((dmask & (1u << 12u)) && scb->has_dyn_vtx_stride[bi]) ? scb->dyn_vtx_strides[bi] : eff_vtx_base_strides[bi];
        }
        memcpy(vs_ubo, &vs_tmp, offsetof(SmVsParamsUBO, vs_pad2) + 2u * sizeof(uint32_t));
        memcpy(&vs_ubo->vtx_offsets_ext, &vs_tmp.vtx_offsets_ext, 16u * sizeof(uint32_t));
    } else {
        memcpy(vs_ubo, &vs_tmp, offsetof(SmVsParamsUBO, vs_pad2) + 2u * sizeof(uint32_t));
    }
    }

    use_tess_gs = (use_tess && use_gs);
    uint32_t emit_out_topo     = use_mesh ? pipe->mesh_out_topo : (use_gs ? pipe->gs_out_topo : (use_tess ? pipe->tes_out_topo : 0u));
    gs_verts_per_prim = (emit_out_topo == 5u) ? 1u : ((emit_out_topo == 3u) ? 2u : 3u);
    // gs_vert_buf is allocated in SM_VERT_STRIDE_VEC4 (16) vec4 units, while MeshEXT/TES/GS pipelines
    // commonly emit narrow strides (e.g. 2-3 vec4s for VisBuffer/Z-prepass). Compute stride-aware capacity
    // clamped to 0x800000 (8,388,608) so smrast_bin.comp's 23-bit ts.idx (& 0x7FFFFFu) + 900K clip reserve
    // never wraps or overflows gs_vert_buf.
    const uint32_t gs_buf_stride    = std::max(1u, use_tess_gs ? pipe->tes_out_stride_vec4 : eff_vstride);
    const uint64_t gs_buf_vec4s     = (uint64_t)dev->rast.cap_gs_verts * (uint64_t)SM_VERT_STRIDE_VEC4;
    const uint32_t eff_gs_cap_verts = (uint32_t)std::min<uint64_t>(gs_buf_vec4s / gs_buf_stride, 0x800000ULL);
    gs_extra_v_base = (eff_gs_cap_verts > 1000000u) ? (eff_gs_cap_verts - 900000u) : (eff_gs_cap_verts / 4u);
    tes_vpp = (pipe->tes_out_topo == 5u) ? 1u : ((pipe->tes_out_topo == 3u) ? 2u : 3u);
    tes_max_out_prims = std::min(extra_t_base, gs_extra_v_base / tes_vpp);
    gs_max_out_prims = (use_tess_gs || use_mesh) ? std::min(extra_t_base, extra_v_base / gs_verts_per_prim)
: std::min(extra_t_base, gs_extra_v_base / gs_verts_per_prim);
    if (use_tess) {
        uint32_t icp = std::max(1u, pipe->patch_control_points);
        uint32_t ocp = pipe->has_tcs ? std::max(1u, pipe->tcs_out_cp) : icp;
        uint32_t psz = pipe->tcs_patch_stride_vec4 + ocp * pipe->tcs_vert_stride_vec4;
        if (!is_indirect && total_tris > 0u) {
            uint64_t need_v4 = (uint64_t)total_tris * (uint64_t)std::max(1u, psz);
            if (need_v4 > dev->rast.cap_tess_patch_vec4) {
                uint32_t req_v4 = (uint32_t)std::min<uint64_t>(need_v4, 0xFFFFFFFFULL);
                if (!sm_ensure_tess_patch_capacity(dev, req_v4)) {
                    static std::atomic<uint32_t> s_tp_err{0};
                    if (s_tp_err.fetch_add(1, std::memory_order_relaxed) < 8u) {
                        fprintf(stderr, "[SmRast] ERROR: tess_patch_buf capacity exhausted (patches=%u, need_vec4=%llu, cap_vec4=%u); excess patches will be clipped!\n",
                                total_tris, (unsigned long long)need_v4, dev->rast.cap_tess_patch_vec4);
                    }
                }
            }
        }
        auto* ts_ubo = reinterpret_cast<SmTessParamsUBO*>((uint8_t*)dev->rast.tess_ubo_ptr + slot * sizeof(SmTessParamsUBO));
        ts_ubo->num_patches           = is_indirect ? 0xFFFFFFFFu : total_tris;
        ts_ubo->in_cp                 = icp;
        ts_ubo->out_cp                = ocp;
        ts_ubo->vs_stride_vec4        = pipe->vs_out_stride_vec4;
        ts_ubo->tcs_vert_stride_vec4  = pipe->tcs_vert_stride_vec4;
        ts_ubo->tcs_patch_stride_vec4 = pipe->tcs_patch_stride_vec4;
        ts_ubo->tes_out_stride_vec4   = use_gs ? pipe->tes_out_stride_vec4 : pipe->vert_stride_vec4;
        ts_ubo->max_out_prims         = tes_max_out_prims;
        ts_ubo->clip_vert_base        = 0u;
        ts_ubo->domain                = pipe->tes_domain;
        ts_ubo->spacing               = pipe->tes_spacing;
        // CHWTessellator (geom_tessellator.cpp) bit 0 is CCW in lower-left (v-up) domain space,
        // which is the opposite winding of Vulkan's default VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT (v-down).
        const bool tes_ll_ccw         = pipe->tes_domain_lower_left ? (pipe->tes_ccw != 0u) : (pipe->tes_ccw == 0u);
        ts_ubo->flags                 = (tes_ll_ccw ? 1u : 0u) | (pipe->tes_point_mode ? 2u : 0u) | (pipe->has_tcs ? 4u : 0u);
        ts_ubo->view_index            = scb->cur_view_index;
        ts_ubo->max_patch_slots       = std::max(1u, dev->rast.cap_tess_patch_vec4 / std::max(1u, psz));
        ts_ubo->pad0                  = (pipe->vs_stage_clip_count & 15u) | ((pipe->tcs_clip_count & 15u) << 4u);
        ts_ubo->pad1                  = 0u;
    }
    if (use_gs) {
        auto* gs_ubo = reinterpret_cast<SmGsParamsUBO*>((uint8_t*)dev->rast.gs_ubo_ptr + slot * sizeof(SmGsParamsUBO));
        gs_ubo->prim_count     = (is_indirect || use_tess) ? 0xFFFFFFFFu : total_tris;
        gs_ubo->prims_per_inst = tris_per_inst;
        gs_ubo->verts_per_inst = verts_per_inst;
        gs_ubo->topo_code      = use_tess ? pipe->tes_out_topo : topo_code;
        gs_ubo->vs_stride_vec4 = use_tess ? pipe->tes_out_stride_vec4 : pipe->vs_out_stride_vec4;
        gs_ubo->gs_stride_vec4 = pipe->vert_stride_vec4;
        gs_ubo->max_out_prims  = gs_max_out_prims;
        gs_ubo->invocations    = pipe->gs_invocations;
        gs_ubo->meta_idx       = cap_tiles;
        gs_ubo->clip_vert_base = 0u;
        gs_ubo->last_pv        = pipe->last_provoking_vertex ? 1u : 0u;
        uint32_t gs_in_cc      = use_tess ? (pipe->tes_writes_clip_dist ? pipe->tes_clip_count : 0u) : pipe->vs_stage_clip_count;
        uint32_t gs_layer_bits = scb->layered_stack_in_draw
                                 ? (0x200u | ((scb->layered_stack_lc & 0xFFFFu) << 16u))
                                 : (scb->layer_filter_active ? (0x100u | ((scb->cur_target_layer & 0xFFFFu) << 16u)) : 0u);
        gs_ubo->flags          = ((!use_tess && indexed && eff_prim_restart) ? 1u : 0u) | ((gs_in_cc & 15u) << 4u) | gs_layer_bits;
        if (scb->layered_stack_in_draw && !gs_bypass_layer && !is_indirect && !use_tess && total_tris > 16384u) {
            static std::atomic<uint32_t> s_lay_err{0};
            if (s_lay_err.fetch_add(1, std::memory_order_relaxed) < 8u) {
                fprintf(stderr, "[SmRast] ERROR: GS layered_stack input prims=%u exceeds 16384 layer table slots; prims >= 16384 lose per-prim gl_Layer!\n",
                        total_tris);
            }
        }
    }
    if (use_mesh) {
        if (pipe->has_task && !is_indirect && mesh_args) {
            uint64_t need_tasks = (uint64_t)mesh_args->gx * (uint64_t)mesh_args->gy * (uint64_t)mesh_args->gz;
            if (need_tasks > dev->rast.cap_mesh_tasks) {
                uint32_t req_t = (uint32_t)std::min<uint64_t>(need_tasks, 0xFFFFFFFFULL);
                if (!sm_ensure_mesh_task_capacity(dev, req_t)) {
                    static std::atomic<uint32_t> s_mt_err{0};
                    if (s_mt_err.fetch_add(1, std::memory_order_relaxed) < 8u) {
                        fprintf(stderr, "[SmRast] ERROR: mesh_task_buf capacity exhausted (tasks=%llu, cap=%u); excess task payloads will be dropped!\n",
                                (unsigned long long)need_tasks, dev->rast.cap_mesh_tasks);
                    }
                }
            }
        }
        auto* gs_ubo = reinterpret_cast<SmGsParamsUBO*>((uint8_t*)dev->rast.gs_ubo_ptr + slot * sizeof(SmGsParamsUBO));
        SmGsParamsUBO mu{};
        const bool q_layer_ok = (!scb->layer_filter_active || scb->cur_target_layer == 0u);
        const bool q_pstats   = q_layer_ok && pstats_active;
        const bool q_pgen     = q_layer_ok && pgen_active;
        const bool q_mpgen    = q_layer_ok && mesh_pgen_active;
        mu.topo_code      = pipe->mesh_out_topo;
        mu.gs_stride_vec4 = pipe->vert_stride_vec4;
        mu.max_out_prims  = gs_max_out_prims;
        mu.meta_idx       = cap_tiles;
        mu.last_pv        = pipe->last_provoking_vertex ? 1u : 0u;
        mu.flags          = (pipe->has_task ? 1u : 0u) |
                            (q_pstats ? 2u : 0u) |
                            (q_pgen   ? 4u : 0u) |
                            (q_mpgen  ? 8u : 0u) |
                            (eff_rast_discard ? 16u : 0u) |
                            (scb->layer_filter_active ? (0x100u | ((scb->cur_target_layer & 0xFFFFu) << 16u)) : 0u);
        mu.task_pay_bda_lo = (uint32_t)(dev->rast.mesh_task_bda & 0xFFFFFFFFULL);
        mu.task_pay_bda_hi = (uint32_t)(dev->rast.mesh_task_bda >> 32);
        if (q_pstats) {
            uint64_t pa = scb->active_pstats_qp->occ_bda + (uint64_t)scb->active_pstats_idx * 16ULL * 8ULL;
            mu.pstats_bda_lo = (uint32_t)(pa & 0xFFFFFFFFULL);
            mu.pstats_bda_hi = (uint32_t)(pa >> 32);
        }
        if (q_pgen) {
            uint64_t ga = scb->active_pgen_qp->occ_bda + (uint64_t)scb->active_pgen_idx * 4ULL * 8ULL;
            mu.pgen_bda_lo = (uint32_t)(ga & 0xFFFFFFFFULL);
            mu.pgen_bda_hi = (uint32_t)(ga >> 32);
        }
        if (q_mpgen) {
            uint64_t ma = scb->active_mesh_pgen_qp->occ_bda + (uint64_t)scb->active_mesh_pgen_idx * 8ULL;
            mu.mesh_pgen_bda_lo = (uint32_t)(ma & 0xFFFFFFFFULL);
            mu.mesh_pgen_bda_hi = (uint32_t)(ma >> 32);
        }
        mu.draw_id    = mesh_args->draw_idx;
        mu.view_index = scb->cur_view_index;
        mu.max_tasks  = dev->rast.cap_mesh_tasks;
        memcpy(gs_ubo, &mu, sizeof(SmGsParamsUBO));
    }

    // v2.0/v4/v5 Zero-Copy Direct imageStore Fast-Path (0 SyncI2A + 0 SyncA2I + 0 TRANSFER drains on OPTIMAL RTs!)
    direct_rt0_view = VK_NULL_HANDLE;
    can_direct_img_quad = false;
    const bool direct_rt0_mode_ok = vsfs_quad_fused ||
        (pass_msaa == 1u && !can_batch && !use_mode4 && !stencil_only_fine && !eff_no_fs && pipe->fs_comp_pipe != VK_NULL_HANDLE);
    if (direct_rt0_mode_ok && dev->has_storage_write_no_fmt && dev->rast.dummy_storage_view != VK_NULL_HANDLE &&
        !any_blend && !pipe->logic_op_enable && !eff_stest &&
        scb->in_dyn_rendering && scb->dyn_col_count == 1u && scb->cur_view_mask == 0u && scb->cur_layer_count == 1u && !scb->layered_stack_active &&
        scb->dyn_res_imgs[0] == nullptr && !scb->col_attach_authoritative[0] &&
        col_imgs[0] != nullptr && col_imgs[0]->direct_storage_ok &&
        !col_imgs[0]->linear_aliased && !col_imgs[0]->is_swapchain &&
        col_imgs[0]->image_type == VK_IMAGE_TYPE_2D && col_imgs[0]->real_img != VK_NULL_HANDLE &&
        (eff_cwm[0] & 0xFu) == 0xFu && !eff_drect_en && !pstats_fs_active && !dyn_lr_remapped && !wave_a2_m4) {
        VkFormat dfmt = (col_views[0] && col_views[0]->format != VK_FORMAT_UNDEFINED)
                        ? col_views[0]->format : col_imgs[0]->format;
        if (sm_is_direct_storage_fmt(dfmt) &&
            (sm_get_optimal_fmt_feats(dev, dfmt) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0u) {
            direct_rt0_view = sm_get_direct_storage_view(dev, col_imgs[0], dfmt, scb->dyn_col_mip[0], scb->dyn_col_lay[0]);
            if (direct_rt0_view != VK_NULL_HANDLE) can_direct_img_quad = true;
        }
    }
    absorb_dclr = (scb->deferred_clear_col0 && !can_batch && !is_light_mark && !occ_direct_ok &&
!is_light_shade_cand && vsfs_quad_fused && !any_blend && !pipe->logic_op_enable &&
(eff_cwm[0] & 0xFu) == 0xFu && !pipe->fs_hints_copy.blend_en[0] &&
!pipe->fs_hints_copy.logic_op_en && (pipe->fs_hints_copy.write_mask[0] & 0xFu) == 0xFu &&
!can_direct_img_quad && !dyn_lr_remapped && !eff_drect_en && !occ_active &&
!eff_rast_discard && !pipe->fs_sem.has_side_effects() && pass_msaa == 1u &&
scb->in_dyn_rendering && col_imgs[0] != nullptr && col_imgs[0] == scb->dyn_col_imgs[0] &&
W == scb->deferred_clear_w && H == scb->deferred_clear_h &&
std::max<int32_t>(sc_x0, 0) < std::min<int32_t>(sc_x1, (int32_t)W) &&
std::max<int32_t>(sc_y0, 0) < std::min<int32_t>(sc_y1, (int32_t)H));
    if (scb->deferred_clear_col0 && !absorb_dclr) {
        sm_flush_deferred_clear_col0(scb);
    }
    if (!can_direct_img_quad) {
        sm_flush_deferred_i2a(scb);
        // Mark color attachments dirty (cheap), and defer 480B WC PCIe fs_ubo write so batched draws #1..K-1 skip it 100%!
        for (uint32_t r = 0; r < num_col; ++r) {
            uint32_t att = loc_to_att[r];
            if (col_imgs[r] && eff_cwm[r] != 0u) {
                col_imgs[r]->attach_dirty = true;
                if (att < SM_MAX_MRT) {
                    scb->pass_wrote_col[att] = true;
                    scb->col_attach_authoritative[att] = true;
                }
            }
        }
    } else {
        // Direct imageStore writes straight into real_img: keep attach_buf non-authoritative (0 SyncI2A & 0 SyncA2I!)
        // Mark deferred_i2a_col[0]=true so if a later blended draw enters the same RP, it pulls our pixels first!
        col_imgs[0]->attach_dirty = false;
        scb->deferred_i2a_col[0] = true;
        col_imgs[0]->real_img_dirty_external = true;
        scb->pass_wrote_direct_img[0] = true;
        scb->deferred_i2a_col[0] = true;
    }
    // v2.0 Zero-Atomic 64-bit 8x8 Bitmask Painter64 / Depth64 Fast-Path (W<=64, H<=64!)
    static const bool kNoPainter64 = (sm_config().hopper_no_painter64);
    static const bool kNoDepth64   = (sm_config().hopper_no_depth64);
    const bool s_painter_only_pre = (!eff_dtest || dep_img == nullptr || use_late_z || eff_dop == VK_COMPARE_OP_ALWAYS);
    s_depth64_ok = (!kNoDepth64 && !s_painter_only_pre && eff_dtest && dep_img != nullptr && dep_img->attach_bda != 0ULL && !use_late_z &&
dev->hopper.fn_depth64_fine != VK_NULL_HANDLE &&
(eff_dop == VK_COMPARE_OP_LESS || eff_dop == VK_COMPARE_OP_LESS_OR_EQUAL ||
eff_dop == VK_COMPARE_OP_GREATER || eff_dop == VK_COMPARE_OP_GREATER_OR_EQUAL));
    const bool s_p64_ok = (s_painter_only_pre && dev->hopper.fn_painter64_fine != VK_NULL_HANDLE);
    const uint64_t p64_need_bytes = (uint64_t)(((total_tris + 31u) >> 5) * 32u +
                                               ((((total_tris + 31u) >> 5) + 31u) & ~31u) + 8192u) * 8ULL;
    use_painter64 = (!kNoPainter64 && pass_msaa == 1u && !ref_mode_forced && !can_batch && !use_mode4 && !wave_a1_no_fast && !eff_dbias_float &&
!(is_light_mark || is_light_shade_cand) &&
dev->hopper.ready && dev->hopper.fn_painter64_bin != VK_NULL_HANDLE &&
W > 0u && H > 0u && W <= 64u && H <= 64u && tx > 0u && ty > 0u && tx <= 4u && ty <= 4u &&
(s_p64_ok || s_depth64_ok) && !eff_stest &&
!stencil_only_fine && !early_stn && !occ_active && !scb->cond_render_active &&
!is_indirect && !use_emit && !scb->layered_stack_in_draw && !use_prim_bin && !use_gs && !use_tess && !do_xfb &&
!eff_rast_discard && !fused_quad && !small_tri_coop && !poly_non_fill &&
!pipe->vs_writes_clip_dist && !pipe->vs_writes_cull_dist && !pipe->vs_writes_point_size &&
(!eff_db_en || (dep_img != nullptr && dep_img->attach_bda != 0ULL)) &&
topo_code <= 2u && !(topo_code == 2u && eff_prim_restart) &&
total_tris >= 64u && total_tris <= 65536u &&
S.clip_vert_bda != 0ULL && S.tri_setup_bda != 0ULL &&
S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL &&
S.vis_bda != 0ULL && S.ind_disp_bda != 0ULL &&
p64_need_bytes <= S.cap_tile_bins * 4ULL);
    if (use_painter64) direct_2d = true;

    const uint32_t pmask = disp.allow_persistent_ws ? sm_get_pers_mask(dev) : 0u;
    pers_mega = (pmask & 0x01u) != 0u;
    pers_fs = (pmask & 0x04u) != 0u;
    single_compact_stn = (!can_batch && can_compact_stn);
    const bool s_ws_rst_ok = (is_indirect || S.direct_reset_ds != VK_NULL_HANDLE);
    small_pers_fine = (!can_batch && !use_mode4 && !use_mode5_single && !direct_2d && !fused_quad && !use_prim_bin &&
((pmask & 0x02u) != 0u) && (small_tri_coop || s_ws_rst_ok));
    m4_yslice_ok = (!wave_a2_m4 && !can_batch && !is_light_mark && use_mode4 &&
!any_col_rt && !any_blend && eff_dwrite && !eff_stest &&
!pipe->fs_sem.has_side_effects() && !is_indirect &&
(eff_dop == VK_COMPARE_OP_LESS || eff_dop == VK_COMPARE_OP_LESS_OR_EQUAL ||
eff_dop == VK_COMPARE_OP_GREATER || eff_dop == VK_COMPARE_OP_GREATER_OR_EQUAL) &&
tx * ty > 0u && tx * ty <= 64u && total_tris >= 1024u);
    const bool s_pers_fs_elig  = (!can_batch && !is_light_mark && !use_fs_nobind && !eff_no_fs &&
                                  pipe->fs_comp_pipe != VK_NULL_HANDLE && pers_fs && !single_compact_stn && !direct_2d &&
                                  !fused_quad && !use_prim_bin && !use_mode4 && !use_mode5_single && !stencil_only_fine &&
                                  small_pers_fine);
    s_fs_p1 = VK_NULL_HANDLE;
    small_pers_fs = false;
    if (s_pers_fs_elig) {
        VkPipeline p1 = sm_get_fs_mode_pipe(dev, pipe, 1u, false);
        if (p1 != VK_NULL_HANDLE && p1 != pipe->fs_comp_pipe) {
            s_fs_p1 = p1;
            small_pers_fs = true;
        }
    } else if (!use_fs_nobind && small_pers_fine && pipe->is_null_fs_stencil && !can_compact_stn) {
        VkPipeline p1 = sm_get_fs_mode_pipe(dev, pipe, 1u, false);
        if (p1 != VK_NULL_HANDLE && p1 != pipe->fs_comp_pipe) {
            s_fs_p1 = p1;
            small_pers_fs = true;
        }
    }
    // v2.0 Exact scissor tile-origin tightening for vsfs_quad_fused
    static const bool kEnableQuadTighten = (true);
    int32_t  q_ex0 = std::max<int32_t>(sc_x0, 0);
    int32_t  q_ey0 = std::max<int32_t>(sc_y0, 0);
    int32_t  q_ex1 = std::min<int32_t>(sc_x1, (int32_t)W);
    int32_t  q_ey1 = std::min<int32_t>(sc_y1, (int32_t)H);
    q_tx0 = 0u; q_ty0 = 0u; q_tnx = tx; q_tny = ty; q_tile_org = 0u;
    if (!can_batch && !is_light_mark && vsfs_quad_fused) {
        if (q_ex0 >= q_ex1 || q_ey0 >= q_ey1) return true; // empty scissor -> 0 pixels
        if (kEnableQuadTighten && !absorb_dclr) {
            q_tx0 = (uint32_t)(q_ex0 / 16);
            q_ty0 = (uint32_t)(q_ey0 / 16);
            q_tnx = (uint32_t)((q_ex1 - 1) / 16) - q_tx0 + 1u;
            q_tny = (uint32_t)((q_ey1 - 1) / 16) - q_ty0 + 1u;
            q_tile_org = (q_tx0 & 0xFFFFu) | ((q_ty0 & 0xFFFFu) << 16u);
        }
    }
    s_slot_fs_cpu = {};
    s_slot_extra_cfg = 0u;
    if (!can_batch && !is_light_mark) {
        uint32_t p_in_val = vsfs_quad_fused ? q_tile_org : (single_compact_stn ? (tx * ty) : 0u);
        s_slot_extra_cfg = write_fs_ubo_to_slot(slot, p_in_val, 0u, 0u, false, small_pers_fs ? (SM_DC_WS_FS_0 | (8u << 16u)) : 0u, 0u, &s_slot_fs_cpu);
        if (absorb_dclr) { scb->deferred_clear_col0 = false; scb->deferred_clear_img0 = nullptr; }
    }

    return false;
}

} // namespace smrast::icd
