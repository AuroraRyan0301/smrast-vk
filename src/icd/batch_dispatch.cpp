// batch_dispatch.cpp — Deferred light batch flush and top-level draw batch dispatch
#include "batch_local.h"

void sm_flush_light_batch(SmCommandBuffer* scb) {
    auto& L = scb->light_batch;
    if (!L.active || (L.pairs.empty() && !L.has_pending_mark)) {
        L.active = false;
        L.has_pending_mark = false;
        L.fs_mats.clear();
        L.pairs.clear();
        L.accum_verts = 0;
        L.accum_tris = 0;
        return;
    }
    if (!scb->wave_rt_jobs.empty()) {
        if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 200u)
            fprintf(stderr, "[WaveDiag] FLUSH_DEF_LIGHT cb=%p jobs=%zu N=%zu\n", (void*)scb, scb->wave_rt_jobs.size(), L.pairs.size());
        sm_wave_flush_all(scb, 1u);
    }
    auto* dev = scb->dev;
    auto& S = dev->rast.slot(L.slot_id);
    const uint32_t N_pairs = (uint32_t)L.pairs.size();
    const bool has_um = L.has_pending_mark;
    const uint32_t N_total = N_pairs + (has_um ? 1u : 0u);
    const uint32_t K = N_total + N_pairs;
    const uint32_t M_light = (uint32_t)L.fs_mats.size();

    std::vector<const SmBatchedDraw*> draws;
    draws.reserve(K);
    for (uint32_t p = 0; p < N_pairs; ++p) draws.push_back(&L.pairs[p].mark);
    if (has_um) draws.push_back(&L.pending_mark);
    for (uint32_t p = 0; p < N_pairs; ++p) draws.push_back(&L.pairs[p].shade);

    const uint32_t common_stride = (N_pairs > 0u) ? std::max(L.mark_vert_stride, L.shade_vert_stride) : L.mark_vert_stride;
    const uint32_t cap_tiles = S.tiles_x * S.tiles_y;
    const uint32_t num_tiles = L.tx * L.ty;
    const uint32_t max_pers_wgs = sm_get_persistent_wgs(dev);
    const uint64_t vis_cap_px = S.vis_cap_px ? S.vis_cap_px : ((uint64_t)S.cur_w * (uint64_t)S.cur_h);
    const uint32_t K_MAX = std::max<uint32_t>(1u, std::min<uint32_t>(63u, (uint32_t)(vis_cap_px / std::max<uint64_t>(1ULL, (uint64_t)L.W * (uint64_t)L.H))));

    uint32_t bp_base   = sm_ring_alloc_range(dev, dev->rast.batch_meta_ring, K);
    uint32_t meta_base = sm_ring_alloc_range(dev, dev->rast.mega_meta_ring, K);

    uint32_t cv_cur = 0u, ts_cur = 0u;
    for (uint32_t i = 0; i < K; ++i) {
        const auto& d = *draws[i];
        const auto* vp = d.vs_owner_pipe;
        if (d.push_size > 0 && vp && (vp->vs_batched_push_ok || vp->fs_batched_push_ok)) {
            if (const uint8_t* pd = sm_bd_push_ptr(scb, d))
                memcpy((uint8_t*)dev->rast.batch_push_ptr + (size_t)(bp_base + i) * 128u, pd, std::min(d.push_size, 128u));
        }
        if (vp && vp->fs_batched_dyn_ubo_ok) {
            dev->rast.batch_dyn_off_ptr[bp_base + i] = d.fs_dyn_ubo_byte_off;
        }
        if (const SmBindlessMatEntry* mp = sm_bd_mat_ptr(scb, d)) {
            if (vp && vp->vs_bindless_ok)
                memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), mp, sizeof(SmBindlessMatEntry));
            else if (vp && vp->fs_bindless_ok)
                memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), mp, offsetof(SmBindlessMatEntry, vs_ubo_lo));
        }
        auto* vup = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO));
        vup->vert_stride_vec4 = common_stride;
        vup->clip_vert_base   = cv_cur;
        vup->vs_pad[1]        = bp_base + i;

        SmMegaDrawMeta mm{};
        mm.ind_w_off       = 0xFFFFFFFFu;
        mm.count_w_off     = 0xFFFFFFFFu;
        mm.draw_idx        = d.draw_idx;
        mm.vs_ubo_slot     = d.vs_slot;
        mm.indexed         = d.indexed;
        uint32_t mat_tag   = (i >= N_total && M_light >= 2u) ? ((uint32_t)(L.pairs[i - N_total].mat_id & 0x7Fu) << 16u) : 0u;
        mm.topo_code       = (d.topo_code & 0xFFFFu) | mat_tag;
        mm.bin_rflags      = d.bin_rflags & ~(8192u | 32768u); // no Pre-Bin Hi-Z, no direct_2d
        mm.bin_rflags2     = d.bin_rflags2 | 4u;               // always disable CuRast bypass
        mm.vp_x            = d.vp.x;       mm.vp_y     = d.vp.y;
        mm.vp_w            = d.vp.width;   mm.vp_h     = d.vp.height;
        mm.vp_min_d        = d.vp.minDepth; mm.vp_max_d = d.vp.maxDepth;
        mm.sc_x0           = d.sc_x0;      mm.sc_y0    = d.sc_y0;
        mm.sc_x1           = d.sc_x1;      mm.sc_y1    = d.sc_y1;
        mm.dbias_const     = d.dbias_const; mm.dbias_slope = d.dbias_slope; mm.dbias_clamp = d.dbias_clamp;
        mm.min_db          = d.min_db;     mm.max_db   = d.max_db;
        mm.total_verts     = d.total_verts;
        mm.total_tris      = d.total_tris;
        mm.tris_per_inst   = std::max(d.tris_per_inst, 1u);
        mm.verts_per_inst  = std::max(d.verts_per_inst, 1u);
        mm.clip_vert_base  = cv_cur;
        mm.tri_setup_base  = ts_cur;
        mm.tri_prefix_end  = ts_cur + d.total_tris;
        mm.vert_prefix_end = cv_cur + d.total_verts;
        mm.mat_meta_slot   = bp_base + i;
        memcpy(dev->rast.mega_meta_ptr + (meta_base + i), &mm, sizeof(SmMegaDrawMeta));
        cv_cur += d.total_verts;
        ts_cur += d.total_tris;
    }

    auto same_vs_run = [&](const SmBatchedDraw& a, const SmBatchedDraw& b) -> bool { return sm_vs_run_same(a, b, scb->batch_push_pool.empty() ? nullptr : scb->batch_push_pool.data()); };
    struct SmVsRun { uint32_t r0, len, verts, ws_vs_idx; };
    std::vector<SmVsRun> vs_runs;
    vs_runs.reserve(8);
    uint32_t num_ws_vs_runs = 0u;
    for (uint32_t i = 0; i < K; ) {
        uint32_t j = i + 1u;
        uint32_t rv = draws[i]->total_verts;
        while (j < K && same_vs_run(*draws[i], *draws[j])) { rv += draws[j]->total_verts; ++j; }
        uint32_t len = j - i;
        uint32_t ws_idx = (len >= 2u && num_ws_vs_runs < SM_DC_WS_MEGA_VS_MAX) ? num_ws_vs_runs++ : 0xFFFFFFFFu;
        vs_runs.push_back({i, len, rv, ws_idx});
        i = j;
    }

    emit_compute_ready_barrier(scb);
    SM_GRAPH("FLUSH_LIGHT(cb=%p slot=%u N=%u M=%u um=%d %ux%u dep=%p)",
             (void*)scb, L.slot_id, N_pairs, M_light, (int)has_um, L.W, L.H, (void*)L.dep_img);
    SmXrayGpuScope _xg_dl(scb, 0, "DeferredLightBatch(N=%u M=%u um=%d K=%u vsr=%zu tris=%u %ux%u)",
                          N_pairs, M_light, (int)has_um, K, vs_runs.size(), ts_cur, L.W, L.H);

    static const bool kXraySubDL = (sm_config().xray_sub);
    SmCommandBuffer* sub_cb_dl = kXraySubDL ? scb : nullptr;
    // PASS 0: Single-CTA Reset + Prefix Sum (mode_flags = 2u -> reset peel headers + WS cursors + VS cursors;
    //         when M_light >= 2, nanite_topo_packed = M_light populates d2m table at ind_disp_buf[5632..]!)
    {
        SmXrayGpuScope _xg_dl_fip(sub_cb_dl, 7, "  -> L.FusedIP(K=%u M=%u)", K, M_light);
        uint32_t dl_nanite_pk = (M_light >= 2u) ? (M_light & 0xFFu) : 0u;
        bool fip_ok = sm_hopper_try_fused_indprep_idxscan(
            scb, meta_base, K, L.extra_v_base, L.extra_t_base, cap_tiles, num_ws_vs_runs, dl_nanite_pk, 2u, L.slot_id);
        (void)fip_ok;
    }
    emit_bin_to_indirect_barrier(scb);

    // PASS 1: Persistent Mega-VS (typically 2 dispatches total: 1 for all Mark A_p, 1 for all Shade B_p!)
    {
        SmXrayGpuScope _xg_dl_vs(sub_cb_dl, 7, "  -> L.VS(vsr=%zu)", vs_runs.size());
        VkPipeline last_vp = VK_NULL_HANDLE;
        VkPipelineLayout last_vpl = VK_NULL_HANDLE;
        VkDescriptorSet last_sets[8] = {VK_NULL_HANDLE};
        auto bind_vs_draw_state = [&](const SmBatchedDraw& d) {
            if (d.vs_pipe != last_vp) { dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_pipe); last_vp = d.vs_pipe; }
            bool lc = (d.vs_layout != last_vpl);
            if (lc) {
                last_vpl = d.vs_layout;
                for (int s = 0; s < 8; ++s) last_sets[s] = VK_NULL_HANDLE;
                if (d.vs_owner_pipe && d.vs_owner_pipe->vs_uses_bindless_heap && dev->rast.bindless_ds && d.sm_set_index < 15u) {
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                                  d.sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
                }
            }
            uint32_t vs_umask = d.vs_owner_pipe ? d.vs_owner_pipe->vs_used_set_mask : 0xFFFFFFFFu;
            for (uint32_t s = 0; s < d.sm_set_index && s < 8u; ++s) {
                if ((d.app_set_mask & (1u << s)) && (vs_umask & (1u << s))) {
                    if (lc || d.app_sets[s] != last_sets[s] || d.app_dyn_cnt[s] > 0) {
                        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                                      s, 1, &d.app_sets[s], d.app_dyn_cnt[s],
                                                      d.app_dyn_cnt[s] ? d.app_dyn_off[s] : nullptr);
                        last_sets[s] = d.app_sets[s];
                    }
                }
            }
            bool vs_upush = (!d.vs_owner_pipe || d.vs_owner_pipe->vs_uses_push_constants);
            bool vs_bpush = (d.vs_owner_pipe && d.vs_owner_pipe->vs_batched_push_ok);
            if (vs_upush && !vs_bpush && d.push_size > 0 && d.vs_pl && !d.vs_pl->push_ranges.empty()) {
                if (const uint8_t* pd = sm_bd_push_ptr(scb, d)) {
                    for (const auto& pr : d.vs_pl->push_ranges) {
                        if (pr.offset < d.push_size) {
                            uint32_t sz = std::min(pr.size, d.push_size - pr.offset);
                            if (sz > 0) dev->fn.CmdPushConstants(scb->real_cb, d.vs_layout, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, pd + pr.offset);
                        }
                    }
                }
            }
        };
        for (const auto& run : vs_runs) {
            const auto& d0 = *draws[run.r0];
            bind_vs_draw_state(d0);
            if (run.ws_vs_idx != 0xFFFFFFFFu) {
                uint32_t ctrl_slot = sm_ring_alloc_one(dev, dev->rast.draw_ring);
                auto* ctrl_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + ctrl_slot * sizeof(SmVsParamsUBO));
                SmVsParamsUBO tmp{};
                tmp.vs_pad[0] = (run.len & 0xFFFFu) | (run.ws_vs_idx << 16u);
                tmp.vs_pad[1] = meta_base + run.r0;
                memcpy(ctrl_ubo, &tmp, offsetof(SmVsParamsUBO, vs_dyn_ubo_off) + sizeof(tmp.vs_dyn_ubo_off));
                uint32_t vs_dyn_off = ctrl_slot * (uint32_t)sizeof(SmVsParamsUBO);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d0.vs_layout,
                                              d0.sm_set_index, 1, &d0.vs_ds, 1, &vs_dyn_off);
                uint32_t vs_wgs = std::min<uint32_t>(max_pers_wgs * 2u, std::max<uint32_t>(1u, (run.verts + 127u) / 128u));
                dev->fn.CmdDispatch(scb->real_cb, vs_wgs, 1, 1);
            } else {
                for (uint32_t i = run.r0; i < run.r0 + run.len; ++i) {
                    const auto& d = *draws[i];
                    if (i > run.r0) bind_vs_draw_state(d);
                    uint32_t vs_dyn_off = d.vs_slot * (uint32_t)sizeof(SmVsParamsUBO);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                                  d.sm_set_index, 1, &d.vs_ds, 1, &vs_dyn_off);
                    dev->fn.CmdDispatch(scb->real_cb, std::max<uint32_t>(1u, (d.total_verts + 127u) / 128u), 1, 1);
                }
            }
        }
    }
    emit_pure_compute_barrier(scb);

    // PASS 2: Hopper Native DPX Mega-Bin (per-draw state from mega_meta, CuRast & Pre-Bin Hi-Z disabled!)
    const auto& d0 = *draws[0];
    const uint64_t dep_bda = (L.dep_img && L.dep_img->attach_bda) ? L.dep_img->attach_bda : dev->rast.dummy_buf_bda;
    const uint32_t b_fl  = d0.bin_rflags & ~(8192u | 32768u);
    const bool use_l_small_chunk1  = (ts_cur <= 384u);
    const bool use_l_small_chunk8  = (!use_l_small_chunk1 && ts_cur <= 4096u);
    const bool use_l_small_chunk16 = (!use_l_small_chunk1 && !use_l_small_chunk8 && ts_cur <= 16384u);
    const uint32_t b_fl2 = 32768u | 4u | (use_l_small_chunk1 ? 0x48000000u :
                                         (use_l_small_chunk8 ? 0x40000000u :
                                         (use_l_small_chunk16 ? 0x08000000u : 0u)));
    const uint32_t hbin_ctas = std::min<uint32_t>(
        std::max(1u, dev->hopper.sm_count * 5u),
        std::max<uint32_t>(1u, use_l_small_chunk1 ? ts_cur :
                               (use_l_small_chunk8 ? ((ts_cur + 7u) / 8u) :
                               (use_l_small_chunk16 ? ((ts_cur + 15u) / 16u) : ((ts_cur + 127u) / 128u)))));
    const uint32_t l_max_tpt = sm_slot_max_tris_per_tile(S, L.tx, L.ty);
    {
        SmXrayGpuScope _xg_dl_bin(sub_cb_dl, 7, "  -> L.Bin(tris=%u)", ts_cur);
        sm_hopper_try_dpx_bin(
            scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
            S.tile_bins_bda, S.vis_bda, dep_bda, S.active_tiles_bda,
            S.ind_disp_bda, dev->rast.dummy_buf_bda, dev->rast.mega_meta_bda, 0ULL,
            0u, common_stride, L.W, L.H, L.tx, L.ty, l_max_tpt,
            b_fl, b_fl2, d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
            d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1, 1u, 1u, L.extra_v_base, L.extra_t_base,
            d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.min_db, d0.max_db,
            meta_base, K, cap_tiles, hbin_ctas);
    }
    emit_pure_compute_barrier(scb);

    // PASS 3: Hopper Coalesced Deferred-Light In-Register Stencil + Multi-Layer VisBuf Fine
    const uint32_t dop_packed = (L.mark_dop & 7u) | ((L.shade_dop & 7u) << 4u) |
                                (L.mark_dtest ? 256u : 0u) | (L.shade_dtest ? 512u : 0u) |
                                (L.mark_comm_mode ? 2048u : 0u);
    const uint32_t fine_wgs = std::min<uint32_t>(max_pers_wgs, std::max<uint32_t>(1u, num_tiles));
    {
        SmXrayGpuScope _xg_dl_fn(sub_cb_dl, 7, "  -> L.Fine(N=%u)", N_pairs);
        sm_hopper_try_deferred_light_fine(
            scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
            S.vis_bda, dep_bda, L.dep_img->stencil_bda,
            S.active_tiles_bda, S.ind_disp_bda,
            L.W, L.H, L.tx, L.ty, l_max_tpt, cap_tiles,
            N_total, K_MAX, dop_packed,
            L.mark_stn_front_cfg, L.mark_stn_back_cfg, L.mark_stn_refs,
            L.shade_stn_front_cfg, L.shade_stn_back_cfg, L.shade_stn_refs,
            L.shade_dtest_mask,
            fine_wgs);
    }

    // PASS 4: Persistent Multi-Layer sp_bpeel Shade Dispatch(es) (only if N_pairs > 0!)
    //   v2.0 Strike 5.8: When M_light >= 2, pairs have monotonically non-decreasing mat_id (0..M_light-1).
    //   Iterating in REVERSE order (mi = M_light-1 .. 0) ensures every mat_id forms a contiguous suffix of
    //   each pixel's vis_buf stack, so clearing matching layers truncates cleanly with ZERO holes and 100% clean vis_buf!
    if (N_pairs > 0u && M_light > 0u) {
        emit_pure_compute_barrier(scb);
        SmXrayGpuScope _xg_dl_fs(sub_cb_dl, 7, "  -> L.FS(N=%u M=%u)", N_pairs, M_light);
        const uint32_t fs_wgs = std::min<uint32_t>(max_pers_wgs, std::max<uint32_t>(1u, num_tiles));
        for (int mi = (int)M_light - 1; mi >= 0; --mi) {
            const auto& fm = L.fs_mats[(size_t)mi];
            if (!fm.fs_owner_pipe || !fm.fs_owner_pipe->fs_comp_pipe) continue;
            auto* fp = const_cast<SmPipeline*>(fm.fs_owner_pipe);
            SmFsParamsUBO fu = fm.fs_ubo_cpu;
            fu.vert_stride_vec4 = common_stride;
            fu.depth_write      = 0u;
            fu.stencil_enable   = 0u; // already evaluated per-pair in hopper_deferred_light_fine!
            fu.direct_2d        = 0u;
            fu.batch_push_base  = bp_base;
            fu.peel_in_base     = num_tiles;
            fu.peel_out_base    = 0u;
            fu.peel_out_hdr     = 0u;
            if (M_light == 1u) {
                fu.ws_cursor_idx = SM_DC_WS_FS_0 | (SM_DC_PEEL_HDR_BASE << 16u);
                fu.mat_filter_id = 0u;
            } else {
                // SM_DC_WS_PEEL_FINE (4232) + 0..7 are all zeroed by FusedIP P0_WS and unused by DeferredLight!
                fu.ws_cursor_idx = (SM_DC_WS_PEEL_FINE + (uint32_t)mi) | (SM_DC_PEEL_HDR_BASE << 16u);
                fu.mat_filter_id = 0x80000000u | ((uint32_t)mi & 0x7Fu);
            }
            uint32_t ec = fm.fs_ubo_cpu.extra_cfg & ~((7u << 12u) | (7u << 20u) | 32u | 512u | 2048u);
            fu.extra_cfg = ec | 32768u | ((K_MAX & 7u) << 12u) | (((K_MAX >> 3u) & 7u) << 20u);
            memcpy((uint8_t*)dev->rast.fs_ubo_ptr + fm.fs_slot * sizeof(SmFsParamsUBO), &fu, sizeof(SmFsParamsUBO));

            VkPipeline fs_exec_pipe = sm_get_fs_mode_pipe(dev, fp, 1u);
            VkPipelineLayout fpl = fm.fs_layout;
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fs_exec_pipe);
            uint32_t non_bl = fp->fs_used_set_mask & ~fp->fs_bindless_set_mask;
            for (uint32_t s = 0; s < fm.fs_sm_set_index && s < 8u; ++s) {
                if ((fm.fs_app_set_mask & (1u << s)) && (non_bl & (1u << s))) {
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                  s, 1, &fm.fs_app_sets[s], fm.fs_app_dyn_cnt[s],
                                                  fm.fs_app_dyn_cnt[s] ? fm.fs_app_dyn_off[s] : nullptr);
                }
            }
            uint32_t fs_dyn_off = fm.fs_slot * (uint32_t)sizeof(SmFsParamsUBO);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                          fm.fs_sm_set_index, 1, &fm.fs_ds, 1, &fs_dyn_off);
            if (fp->fs_bindless_ok && dev->rast.bindless_ds) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                              fm.fs_sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
            }
            if (fp->fs_uses_push_constants && !fp->fs_batched_push_ok && fm.fs_push_size > 0 && !fp->layout->push_ranges.empty()) {
                for (const auto& pr : fp->layout->push_ranges) {
                    if (pr.offset < fm.fs_push_size) {
                        uint32_t sz = std::min(pr.size, fm.fs_push_size - pr.offset);
                        if (sz > 0) dev->fn.CmdPushConstants(scb->real_cb, fpl, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, fm.fs_push_data + pr.offset);
                    }
                }
            }
            dev->fn.CmdDispatch(scb->real_cb, fs_wgs, 1, 1);
            if (mi > 0) emit_pure_compute_barrier(scb);
        }
    }

    sm_cb_mark_comp(scb);
    scb->comp_state_dirty = true;
    L.active = false;
    L.has_pending_mark = false;
    L.shade_dtest = false;
    L.shade_dtest_mask = 0ULL;
    L.fs_mats.clear();
    L.pairs.clear();
    L.accum_verts = 0;
    L.accum_tris = 0;
    L.accum_hits = 0;
}

static void sm_mark_deferred_rp_pending_syncs(SmCommandBuffer* scb) {
    if (!scb->deferred_rp_has_opt_sync) return;
    scb->deferred_rp_has_opt_sync = false;
    for (uint32_t i = 0; i < scb->deferred_rp_col_cnt && i < SM_MAX_MRT; ++i) {
        SmImage* col = scb->deferred_rp_cols[i];
        if (scb->deferred_rp_col_sync[i] && col && !col->linear_aliased && !col->is_swapchain && col->real_img && col->attach_buf) {
            sm_mark_pending_sync(scb, col, true, false, scb->deferred_rp_col_mips[i], scb->deferred_rp_col_lays[i],
                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, true);
        }
        scb->deferred_rp_col_sync[i] = false;
        scb->deferred_rp_col_wrote[i] = false;
    }
    if (scb->deferred_rp_dep_sync && scb->deferred_rp_dep && !scb->deferred_rp_dep->linear_aliased &&
        scb->deferred_rp_dep->real_img && scb->deferred_rp_dep->attach_buf) {
        sm_mark_pending_sync(scb, scb->deferred_rp_dep, true, false, scb->deferred_rp_dep_mip, scb->deferred_rp_dep_lay,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, true);
    }
    scb->deferred_rp_dep_sync = false;
    scb->deferred_rp_dep_wrote = false;
}
void sm_flush_draw_batch(SmCommandBuffer* scb, bool rotate_slot) {
    scb->fast_ind.valid = false;
    if (!scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    if (!scb->light_batch.active && !scb->batch.active && !scb->occ_batch.active && scb->rp_buckets.empty() && scb->blend_mats.empty() && !scb->rp_buckets_deferred && scb->mesh_wave.empty()) {
        sm_mark_deferred_rp_pending_syncs(scb);
        return;
    }
    SmCpuScope _cs_fl(g_sm_cpu_prof.flush_ns, &g_sm_cpu_prof.flush_n);
    if (scb->rp_buckets_deferred) {
        if (g_sm_prof_en) g_sm_prof.wave_xrp_other.fetch_add(1, std::memory_order_relaxed);
        scb->rp_buckets_deferred = false;
    }
    bool did_flush = false;
    if (scb->light_batch.active) {
        sm_flush_light_batch(scb);
        did_flush = true;
    }
    if (!scb->mesh_wave.empty()) {
        sm_flush_mesh_wave(scb);
        did_flush = true;
    }
    if (scb->occ_batch.active && !scb->occ_batch.draws.empty()) {
        sm_flush_one_batch(scb, scb->occ_batch);
        did_flush = true;
    } else if (scb->occ_batch.active) {
        scb->occ_batch.active = false;
        scb->occ_batch.is_occ_direct = false;
        scb->occ_batch.occ_qp = nullptr;
        scb->occ_batch.draws.clear();
    }
    if (scb->batch.active && !scb->batch.draws.empty()) {
        sm_flush_one_batch(scb, scb->batch);
        did_flush = true;
    } else {
        scb->batch.active = false;
        scb->batch.draws.clear();
    }
    if (!scb->rp_buckets.empty()) {
        did_flush = true;
        static const bool kEnableNanite = (true);
        static const bool kEnableNaniteDiscard = (true);
        constexpr uint32_t kFineMask = SM_RFLAG_FINE_KEY_MASK;
        const uint32_t pmask = sm_get_pers_mask(scb->dev);
        const bool pers_mega = (pmask & 0x01u) != 0u;
        const bool wave_on = sm_wave_cwd_enabled(scb->dev, scb);

        struct SmRpGroup {
            bool is_nanite = false;
            SmDrawBatch* single = nullptr;
            std::vector<SmDrawBatch*> mats;
            uint32_t slot_id = 0u;
        };
        std::vector<SmRpGroup> groups;
        groups.reserve(8);
        std::vector<uint8_t> claimed(scb->rp_buckets.size(), 0u);

        // 1) Opaque geometry FIRST: coalesce depth-only opaque buckets & Nanite Multi-FS color buckets!
        if (kEnableNanite && pers_mega && scb->rp_buckets.size() >= 2u) {
            // Exact lossless stencil-write-only check for Opaque Nanite Multi-FS coalescing:
            //   mode 0: no stencil test/write (or compareOp==ALWAYS + all ops KEEP / writeMask==0)
            //   mode 1: compareOp==ALWAYS, failOp==KEEP, depthFailOp==KEEP on both faces (Fine never tests/mutates stencil;
            //           ONLY the winning frontmost triangle executes FS with its own per-material stencil cfg/ref!)
            //   mode -1: actual stencil test / RMW op / depthFailOp!=KEEP -> never coalesce into Opaque Nanite.
            auto stn_opaque_nanite_info = [](const SmDrawBatch& b, uint32_t& out_wm, bool& out_uncond_ow) -> int {
                out_wm = 0u; out_uncond_ow = false;
                if (!b.eff_stest) return 0;
                auto chk_face = [](uint32_t cfg, uint32_t& wm, bool& ow, bool& noop) -> bool {
                    uint32_t cmp   = cfg & 7u;
                    uint32_t sfail = (cfg >> 3u) & 7u;
                    uint32_t pass  = (cfg >> 6u) & 7u;
                    uint32_t dfail = (cfg >> 9u) & 7u;
                    wm = (cfg >> 24u) & 0xFFu;
                    if (cmp != (uint32_t)VK_COMPARE_OP_ALWAYS ||
                        sfail != (uint32_t)VK_STENCIL_OP_KEEP ||
                        dfail != (uint32_t)VK_STENCIL_OP_KEEP) return false;
                    noop = (wm == 0u || pass == (uint32_t)VK_STENCIL_OP_KEEP);
                    ow   = noop || (pass == (uint32_t)VK_STENCIL_OP_REPLACE || pass == (uint32_t)VK_STENCIL_OP_ZERO);
                    return true;
                };
                uint32_t fwm = 0u, bwm = 0u;
                bool fow = false, bow = false, fnoop = false, bnoop = false;
                if (!chk_face(b.stn_front_cfg, fwm, fow, fnoop) || !chk_face(b.stn_back_cfg, bwm, bow, bnoop)) return -1;
                if (fnoop && bnoop) return 0;
                out_wm = fwm;
                out_uncond_ow = fow && bow && (fwm == bwm) && !fnoop && !bnoop;
                return 1;
            };
            std::vector<SmDrawBatch*> grp;
            grp.reserve(SM_NANITE_MAX_MATS);
            for (size_t i = 0; i < scb->rp_buckets.size(); ++i) {
                if (claimed[i]) continue;
                auto& bi = scb->rp_buckets[i];
                if (!bi.active || bi.fs_has_discard || bi.is_blend_peel || bi.is_mdi_gpu_compact || bi.draws.empty()) continue;
                if (!bi.fs_owner_pipe || !bi.fs_owner_pipe->fs_comp_pipe) {
                    uint32_t sum_k = (uint32_t)bi.draws.size();
                    uint32_t sum_v = bi.accum_verts, sum_t = bi.accum_tris;
                    bool any_ind = bi.is_indirect;
                    uint32_t common_stride = bi.vert_stride_vec4;
                    std::vector<size_t> dgrp_idx;
                    dgrp_idx.push_back(i);
                    for (size_t j = i + 1; j < scb->rp_buckets.size(); ++j) {
                        if (claimed[j]) continue;
                        auto& bj = scb->rp_buckets[j];
                        if (!bj.active || bj.fs_has_discard || bj.is_blend_peel || bj.is_mdi_gpu_compact || bj.draws.empty()) continue;
                        if (bj.fs_owner_pipe && bj.fs_owner_pipe->fs_comp_pipe) continue;
                        if (bj.slot_id != bi.slot_id ||
                            bj.W != bi.W || bj.H != bi.H || bj.bin_ds != bi.bin_ds || bj.fine_ds != bi.fine_ds ||
                            bj.dep_ds != bi.dep_ds || bj.hiz_ds != bi.hiz_ds || bj.dep_img != bi.dep_img ||
                            (bj.fine_rflags & kFineMask) != (bi.fine_rflags & kFineMask) ||
                            bj.fine_rflags2 != bi.fine_rflags2 || bj.min_db != bi.min_db || bj.max_db != bi.max_db ||
                            bj.eff_dwrite != bi.eff_dwrite || bj.can_use_hiz != bi.can_use_hiz) continue;
                        bool next_ind = any_ind || bj.is_indirect;
                        if (sum_k + bj.draws.size() > sm_max_coalesced_draws(next_ind, SM_MEGA_MAX_DRAWS)) continue;
                        if (!next_ind && (sum_v + bj.accum_verts > std::min(bi.extra_v_base, 2800000u) ||
                                          sum_t + bj.accum_tris  > std::min(bi.extra_t_base, 1200000u))) continue;
                        dgrp_idx.push_back(j);
                        sum_k += (uint32_t)bj.draws.size();
                        sum_v += bj.accum_verts; sum_t += bj.accum_tris;
                        any_ind = next_ind;
                        common_stride = std::max(common_stride, bj.vert_stride_vec4);
                    }
                    if (dgrp_idx.size() >= 2u) {
                        auto* dev = scb->dev;
                        if (bi.vert_stride_vec4 != common_stride) {
                            for (const auto& d : bi.draws)
                                reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->vert_stride_vec4 = common_stride;
                        }
                        uint32_t cv_cur = bi.accum_verts, ts_cur = bi.accum_tris;
                        bi.draws.reserve(sum_k);
                        for (size_t g = 1; g < dgrp_idx.size(); ++g) {
                            auto& bj = scb->rp_buckets[dgrp_idx[g]];
                            claimed[dgrp_idx[g]] = 1u;
                            for (auto& d : bj.draws) {
                                auto* vup = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO));
                                if (bj.vert_stride_vec4 != common_stride) vup->vert_stride_vec4 = common_stride;
                                if (!any_ind) {
                                    if (cv_cur != d.clip_vert_base) vup->clip_vert_base = cv_cur;
                                    d.clip_vert_base = cv_cur;
                                    d.tri_setup_base = ts_cur;
                                    cv_cur += d.total_verts;
                                    ts_cur += d.total_tris;
                                }
                                bi.draws.push_back(std::move(d));
                            }
                            bj.active = false; bj.draws.clear(); bj.accum_verts = 0; bj.accum_tris = 0;
                        }
                        bi.vert_stride_vec4 = common_stride;
                        bi.is_indirect = any_ind;
                        bi.accum_verts = sum_v;
                        bi.accum_tris = sum_t;
                    }
                    claimed[i] = 1u;
                    groups.push_back({false, &bi, {}, bi.slot_id});
                    continue;
                }
                uint32_t i_stn_wm = 0u;
                bool i_stn_ow = false;
                const int i_stn_mode = stn_opaque_nanite_info(bi, i_stn_wm, i_stn_ow);
                if (!bi.hiz_ds || i_stn_mode < 0) {
                    claimed[i] = 1u;
                    groups.push_back({false, &bi, {}, bi.slot_id});
                    continue;
                }
                const auto& Si = scb->dev->rast.slot(bi.slot_id);
                const uint32_t num_tiles = bi.tx * bi.ty;
                const uint32_t max_mats = (num_tiles > 0u && Si.cap_active_tiles > num_tiles)
                                          ? std::min<uint32_t>(SM_NANITE_MAX_MATS, (Si.cap_active_tiles / num_tiles) - 1u) : 0u;
                if (max_mats < 2u) { claimed[i] = 1u; groups.push_back({false, &bi, {}, bi.slot_id}); continue; }
                grp.clear();
                grp.push_back(&bi);
                claimed[i] = 1u;
                uint32_t sum_k = (uint32_t)bi.draws.size();
                uint32_t sum_v = bi.accum_verts, sum_t = bi.accum_tris;
                bool any_ind = bi.is_indirect;
                for (size_t j = i + 1; j < scb->rp_buckets.size() && grp.size() < max_mats; ++j) {
                    if (claimed[j]) continue;
                    auto& bj = scb->rp_buckets[j];
                    if (!bj.active || bj.fs_has_discard || bj.is_blend_peel || bj.is_mdi_gpu_compact || bj.draws.empty()) continue;
                    if (!bj.fs_owner_pipe || !bj.fs_owner_pipe->fs_comp_pipe) continue;
                    uint32_t j_stn_wm = 0u;
                    bool j_stn_ow = false;
                    const int j_stn_mode = stn_opaque_nanite_info(bj, j_stn_wm, j_stn_ow);
                    const bool stn_compat = (j_stn_mode == i_stn_mode) &&
                        (i_stn_mode == 0 ||
                         (bj.stn_front_cfg == bi.stn_front_cfg && bj.stn_back_cfg == bi.stn_back_cfg && bj.stn_refs == bi.stn_refs) ||
                         (i_stn_ow && j_stn_ow && j_stn_wm == i_stn_wm));
                    if (bj.slot_id != bi.slot_id || !stn_compat ||
                        bj.W != bi.W || bj.H != bi.H || bj.bin_ds != bi.bin_ds || bj.fine_ds != bi.fine_ds ||
                        bj.hiz_ds != bi.hiz_ds || bj.dep_img != bi.dep_img ||
                        (bj.fine_rflags & kFineMask) != (bi.fine_rflags & kFineMask) ||
                        bj.fine_rflags2 != bi.fine_rflags2 || bj.min_db != bi.min_db || bj.max_db != bi.max_db ||
                        bj.eff_dwrite != bi.eff_dwrite || bj.can_use_hiz != bi.can_use_hiz) continue;
                    bool next_ind = any_ind || bj.is_indirect;
                    if (sum_k + bj.draws.size() > sm_max_coalesced_draws(next_ind, SM_MEGA_MAX_DRAWS)) continue;
                    if (!next_ind && (sum_v + bj.accum_verts > std::min(bi.extra_v_base, 2800000u) ||
                                      sum_t + bj.accum_tris  > std::min(bi.extra_t_base, 1200000u))) continue;
                    claimed[j] = 1u;
                    grp.push_back(&bj);
                    sum_k += (uint32_t)bj.draws.size();
                    sum_v += bj.accum_verts; sum_t += bj.accum_tris;
                    any_ind = next_ind;
                }
                if (grp.size() >= 2u) groups.push_back({true, nullptr, grp, bi.slot_id});
                else                  groups.push_back({false, &bi, {}, bi.slot_id});
            }
        }
        for (size_t i = 0; i < scb->rp_buckets.size(); ++i) {
            if (claimed[i]) continue;
            auto& b = scb->rp_buckets[i];
            if (b.active && !b.fs_has_discard && !b.draws.empty()) {
                claimed[i] = 1u;
                groups.push_back({false, &b, {}, b.slot_id});
            }
        }

        // 2) Alpha-tested discard; geometry SECOND: coalesce compatible equal-prepass OR Mode-5 discard buckets via Nanite Multi-FS!
        if (kEnableNanite && kEnableNaniteDiscard && pers_mega && scb->rp_buckets.size() >= 2u) {
            static const bool kNoEqualKdp1Rp = (false);
            const bool m5_rp_ok = (sm_mode5_enabled() && scb->dev->has_bda);
            std::vector<SmDrawBatch*> dgrp;
            dgrp.reserve(SM_NANITE_MAX_MATS);
            for (size_t i = 0; i < scb->rp_buckets.size(); ++i) {
                if (claimed[i]) continue;
                auto& bi = scb->rp_buckets[i];
                if (!bi.active || !bi.fs_has_discard || bi.is_blend_peel || bi.is_mdi_gpu_compact || bi.draws.empty()) continue;
                if (!bi.fs_owner_pipe || !bi.fs_owner_pipe->fs_comp_pipe || !bi.hiz_ds) {
                    claimed[i] = 1u;
                    groups.push_back({false, &bi, {}, bi.slot_id});
                    continue;
                }
                const auto& Si = scb->dev->rast.slot(bi.slot_id);
                const uint64_t vis_cap_px = Si.vis_cap_px ? Si.vis_cap_px : ((uint64_t)Si.cur_w * (uint64_t)Si.cur_h);
                const uint32_t dop = sm_rflag_depth_op(bi.fine_rflags);
                const bool dop_ok  = ((bi.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && (dop == 1u || dop == 3u || dop == 4u || dop == 6u);
                const bool eq_1lay_i = (!kNoEqualKdp1Rp && !bi.eff_dwrite && ((bi.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && dop == 2u);
                const int stn_wo_i = sm_stn_writeonly_mode(bi.eff_stest, bi.stn_front_cfg, bi.stn_back_cfg);
                const bool m5_ok_i = (m5_rp_ok && !eq_1lay_i && bi.eff_dwrite && dop_ok &&
                                      (bi.fine_rflags & SM_RFLAG_MSAA_2X_PACKED) == 0u &&
                                      (bi.fs_extra_cfg & 1024u) == 0u &&
                                      Si.tile_count_bda != 0ULL && Si.tile_bins_bda != 0ULL &&
                                      bi.fs_owner_pipe->fs_mode5_atest_ok && !bi.fs_owner_pipe->fs_writes_depth &&
                                      !bi.fs_owner_pipe->fs_sem.has_side_effects() &&
                                      (bi.has_col_rt ? ((stn_wo_i == 0 || stn_wo_i == 1) && ((uint64_t)bi.W * (uint64_t)bi.H <= vis_cap_px))
                                                     : (stn_wo_i == 0)));
                const uint32_t num_tiles = bi.tx * bi.ty;
                const uint32_t max_mats = (num_tiles > 0u && Si.cap_active_tiles > num_tiles)
                                          ? std::min<uint32_t>(SM_NANITE_MAX_MATS,
                                                               (m5_ok_i && bi.has_col_rt)
                                                                   ? (((Si.cap_active_tiles / num_tiles) - 1u) / 2u)
                                                                   : ((Si.cap_active_tiles / num_tiles) - 1u))
                                          : 0u;
                const bool cap_ok_i = (max_mats >= 2u);
                if ((!eq_1lay_i && !m5_ok_i) || !cap_ok_i) {
                    claimed[i] = 1u;
                    groups.push_back({false, &bi, {}, bi.slot_id});
                    continue;
                }
                dgrp.clear();
                dgrp.push_back(&bi);
                claimed[i] = 1u;
                uint32_t sum_k = (uint32_t)bi.draws.size();
                uint32_t sum_v = bi.accum_verts, sum_t = bi.accum_tris;
                bool any_ind = bi.is_indirect;
                for (size_t j = i + 1; j < scb->rp_buckets.size() && dgrp.size() < max_mats; ++j) {
                    if (claimed[j]) continue;
                    auto& bj = scb->rp_buckets[j];
                    if (!bj.active || !bj.fs_has_discard || bj.is_blend_peel || bj.is_mdi_gpu_compact || bj.draws.empty()) continue;
                    if (!bj.fs_owner_pipe || !bj.fs_owner_pipe->fs_comp_pipe) continue;
                    if (m5_ok_i) {
                        const int stn_wo_j = sm_stn_writeonly_mode(bj.eff_stest, bj.stn_front_cfg, bj.stn_back_cfg);
                        if ((bj.fs_extra_cfg & 1024u) != 0u ||
                            !bj.fs_owner_pipe->fs_mode5_atest_ok || bj.fs_owner_pipe->fs_writes_depth ||
                            bj.fs_owner_pipe->fs_sem.has_side_effects() ||
                            (bj.has_col_rt ? (stn_wo_j < 0) : (stn_wo_j != 0))) continue;
                    }
                    if (bj.slot_id != bi.slot_id ||
                        bj.has_col_rt != bi.has_col_rt || bj.eff_stest != bi.eff_stest ||
                        bj.W != bi.W || bj.H != bi.H || bj.bin_ds != bi.bin_ds || bj.fine_ds != bi.fine_ds ||
                        bj.hiz_ds != bi.hiz_ds || bj.dep_img != bi.dep_img ||
                        (bj.fine_rflags & kFineMask) != (bi.fine_rflags & kFineMask) ||
                        bj.fine_rflags2 != bi.fine_rflags2 || bj.min_db != bi.min_db || bj.max_db != bi.max_db ||
                        bj.eff_dwrite != bi.eff_dwrite || bj.can_use_hiz != bi.can_use_hiz) continue;
                    bool next_ind = any_ind || bj.is_indirect;
                    if (sum_k + bj.draws.size() > sm_max_coalesced_draws(next_ind, SM_MEGA_MAX_DRAWS)) continue;
                    if (!next_ind && (sum_v + bj.accum_verts > std::min(bi.extra_v_base, 2800000u) ||
                                      sum_t + bj.accum_tris  > std::min(bi.extra_t_base, 1200000u))) continue;
                    claimed[j] = 1u;
                    dgrp.push_back(&bj);
                    sum_k += (uint32_t)bj.draws.size();
                    sum_v += bj.accum_verts; sum_t += bj.accum_tris;
                    any_ind = next_ind;
                }
                if (dgrp.size() >= 2u) groups.push_back({true, nullptr, dgrp, bi.slot_id});
                else                   groups.push_back({false, &bi, {}, bi.slot_id});
            }
        }
        for (size_t i = 0; i < scb->rp_buckets.size(); ++i) {
            if (claimed[i]) continue;
            auto& b = scb->rp_buckets[i];
            if (b.active && b.fs_has_discard && !b.draws.empty()) {
                claimed[i] = 1u;
                groups.push_back({false, &b, {}, b.slot_id});
            }
        }

        // 3) Execute groups: Pillar B1 (Lockstep Interleaved Stage 1 across distinct wave slots)
        //    + Pillar B2 (Defer Stage 2 into single-queue barrierless scb->wave_rt_jobs[]!)
        if (wave_on) {
            size_t gi = 0u;
            while (gi < groups.size()) {
                std::vector<SmWaveStage1State> states;
                std::vector<size_t> run_gidxs;
                uint32_t run_slot_mask = 0u;
                bool any_xfer = false;
                bool emitted_ready_bar = false;
                std::vector<VkDescriptorSet> vs_img_ds;
                while (gi < groups.size()) {
                    auto& g = groups[gi];
                    if (g.slot_id == 0u || (run_slot_mask & (1u << g.slot_id)) != 0u) break;
                    if ((scb->wave_busy_slot_mask & (1u << g.slot_id)) != 0u) {
                        if (!states.empty()) break;
                        while ((scb->wave_busy_slot_mask & (1u << g.slot_id)) != 0u && !scb->wave_rt_jobs.empty())
                            sm_wave_flush_one_wave(scb, 3u);
                    }
                    if (!emitted_ready_bar) {
                        emit_compute_ready_barrier(scb);
                        emitted_ready_bar = true;
                    }
                    SmWaveStage1State st{};
                    bool ok = false;
                    {
                        uint32_t fip_k = 0u;
                        if (g.is_nanite) {
                            for (auto* bp : g.mats) fip_k += (uint32_t)bp->draws.size();
                        } else if (g.single) {
                            fip_k = (uint32_t)g.single->draws.size();
                        }
                        SmXrayGpuScope _xg_fip;
                        _xg_fip.begin(scb, 0, "FusedIP(K=%u n=%d)", fip_k, (int)g.is_nanite);
                        ok = g.is_nanite
                             ? sm_wave_prep_fip_nanite(scb, g.mats, st, vs_img_ds)
                             : sm_wave_prep_fip_one(scb, *g.single, st, vs_img_ds);
                    }
                    if (!ok) break;
                    if (st.used_xfer) any_xfer = true;
                    run_slot_mask |= (1u << g.slot_id);
                    states.push_back(std::move(st));
                    run_gidxs.push_back(gi);
                    ++gi;
                }
                if (!states.empty()) {
                    if (any_xfer) emit_compute_barrier(scb);
                    else          emit_bin_to_indirect_barrier(scb);
                    {
                        uint32_t sum_k = 0u;
                        for (const auto& st : states) sum_k += st.K;
                        SmXrayGpuScope _xg_s1;
                        if (states.size() >= 2u) _xg_s1.begin(scb, 1, "WaveVS(N=%zu K=%u)", states.size(), sum_k);
                        else                     _xg_s1.begin(scb, states[0].any_ind ? 1 : 0, "MegaVS(K=%u n=%d)", states[0].K, (int)states[0].is_nanite);
                        VkPipeline last_vp = VK_NULL_HANDLE;
                        VkPipelineLayout last_vpl = VK_NULL_HANDLE;
                        VkDescriptorSet last_sets[8] = {VK_NULL_HANDLE};
                        for (const auto& st : states) {
                            sm_wave_emit_vs_runs(scb, st, last_vp, last_vpl, last_sets);
                        }
                    }
                    scb->comp_state_dirty = true;
                    emit_pure_compute_barrier(scb);
                    if (states.size() >= 2u && g_sm_prof_en)
                        g_sm_prof.wave_stage1_paired.fetch_add(1, std::memory_order_relaxed);
                    for (size_t k = 0; k < states.size(); ++k) {
                        auto& st = states[k];
                        if (st.can_defer_rt && (scb->wave_busy_slot_mask & (1u << st.slot_id)) == 0u) {
                            scb->wave_rt_jobs.push_back(std::move(st.rt_job));
                            scb->wave_busy_slot_mask |= (1u << st.slot_id);
                            scb->wave_gfx_sets_clean = false;
                            if (g_sm_prof_en) g_sm_prof.wave_rt_deferred.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            sm_wave_flush_if_rt_overlap(scb, st.rt_job.dep_img, st.rt_job.col_imgs,
                                                        st.rt_job.tx0, st.rt_job.ty0, st.rt_job.tx1, st.rt_job.ty1);
                            std::vector<SmWaveRtJob*> single{&st.rt_job};
                            sm_wave_exec_stage2_wave(scb, single);
                        }
                        auto& g = groups[run_gidxs[k]];
                        if (g.is_nanite) {
                            for (auto* bp : g.mats) { bp->active = false; bp->draws.clear(); bp->accum_verts = 0; bp->accum_tris = 0; }
                        } else if (g.single) {
                            g.single->active = false; g.single->draws.clear(); g.single->accum_verts = 0; g.single->accum_tris = 0;
                        }
                    }
                    continue;
                }
                auto& g = groups[gi++];
                if (g.is_nanite) sm_flush_nanite_multi_fs(scb, g.mats);
                else if (g.single) sm_flush_one_batch(scb, *g.single);
            }
        } else {
            for (auto& g : groups) {
                if (g.is_nanite) sm_flush_nanite_multi_fs(scb, g.mats);
                else if (g.single) sm_flush_one_batch(scb, *g.single);
            }
        }
        sm_recycle_batch_vec(scb->rp_buckets, scb->rp_bucket_pool);
        scb->rp_last_bk = 0u;
        scb->rp_pool_key = 0;
        scb->rp_pool_reorderable = false;
        scb->rp_pool_draws = 0;
        scb->wave_rp_slot_op = 0u;
        scb->wave_rp_slot_op2 = 0u;
        scb->wave_rp_slot_disc = 0u;
        scb->wave_rp_mdi_slot_mask = 0u;
        scb->wave_rp_op_dep_draws = 0u;
        scb->wave_rp_op_col_mats = 0u;
        scb->wave_rp_disc_draws = 0u;
        scb->wave_rp_disc_mats = 0u;
    }
    if (!scb->blend_mats.empty()) {
        did_flush = true;
        if (scb->blend_mats.size() == 1u) {
            sm_flush_one_batch(scb, scb->blend_mats[0]);
        } else {
            std::vector<SmDrawBatch*> bmats;
            bmats.reserve(scb->blend_mats.size());
            for (auto& bm : scb->blend_mats) bmats.push_back(&bm);
            sm_flush_nanite_multi_fs(scb, bmats, &scb->blend_order);
        }
        sm_recycle_batch_vec(scb->blend_mats, scb->blend_mat_pool);
        scb->blend_order.clear();
        scb->blend_pool_key = 0;
        scb->blend_accum_verts = 0;
        scb->blend_accum_tris = 0;
        scb->blend_run_count = 0;
        scb->blend_any_ind = false;
        scb->blend_all_attachless_atomic = true;
    }
    if (!scb->batch.active && !scb->occ_batch.active && scb->rp_buckets.empty() && scb->blend_mats.empty() && !scb->light_batch.active && scb->mesh_wave.empty()) {
        scb->batch_mat_pool.clear();
        scb->batch_push_pool.clear();
    }
    sm_mark_deferred_rp_pending_syncs(scb);
    if (did_flush && rotate_slot) {
        sm_advance_rast_slot(scb);
    }
}

