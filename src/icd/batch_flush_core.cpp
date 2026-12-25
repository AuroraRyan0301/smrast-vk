// batch_flush_core.cpp — Single-batch flush and DAG lane helpers
#include "batch_local.h"

void sm_flush_one_batch(SmCommandBuffer* scb, SmDrawBatch& B) {
    if (!B.active || B.draws.empty()) { B.active = false; B.draws.clear(); return; }
    if (!scb->wave_rt_jobs.empty()) {
        if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 200u)
            fprintf(stderr, "[WaveDiag] FLUSH_ONE_BATCH cb=%p jobs=%zu K=%zu %ux%u bl=%d\n", (void*)scb, scb->wave_rt_jobs.size(), B.draws.size(), B.W, B.H, (int)B.is_blend_peel);
        sm_wave_flush_all(scb, 1u);
    }
    B.active = false;
    auto* dev = scb->dev;
    auto& S = dev->rast.slot(B.slot_id);
    const uint32_t cap_tiles = S.tiles_x * S.tiles_y;
    const uint32_t K = (uint32_t)B.draws.size();
    const uint32_t max_pers_wgs = sm_get_persistent_wgs(dev);
    const uint32_t pmask = sm_get_pers_mask(dev);
    const bool batch_has_fs = (!B.is_occ_direct && B.fs_owner_pipe && B.fs_owner_pipe->fs_comp_pipe != VK_NULL_HANDLE);
    // Pure, GPU-free batch planning decision phase (unit-tested in tests/test_unit.cpp)
    SmBatchPlanInput plan_in{};
    plan_in.draw_count         = K;
    plan_in.first_draw_tris    = B.draws[0].total_tris;
    plan_in.accum_tris         = B.accum_tris;
    plan_in.width              = B.W;
    plan_in.height             = B.H;
    plan_in.tx                 = B.tx;
    plan_in.ty                 = B.ty;
    plan_in.cap_active_tiles   = S.cap_active_tiles;
    plan_in.vis_cap_px         = S.vis_cap_px ? S.vis_cap_px : ((uint64_t)S.cur_w * (uint64_t)S.cur_h);
    plan_in.fine_rflags        = B.fine_rflags;
    plan_in.fine_rflags2       = B.fine_rflags2;
    plan_in.stn_flags          = B.stn_flags;
    plan_in.pers_mask          = pmask;
    plan_in.is_reference_path  = (sm_get_raster_path_mode() == SmRasterPathMode::REFERENCE);
    plan_in.is_indirect        = B.is_indirect;
    plan_in.is_occ_direct      = B.is_occ_direct;
    plan_in.is_blend_peel      = B.is_blend_peel;
    plan_in.fs_has_discard     = B.fs_has_discard;
    plan_in.batch_has_fs       = batch_has_fs;
    plan_in.eff_stest          = B.eff_stest;
    plan_in.eff_dwrite         = B.eff_dwrite;
    plan_in.has_depth_img      = (B.dep_img != nullptr);
    plan_in.depth_img_stride_ok = (B.dep_img == nullptr || !B.dep_img->linear_aliased || B.dep_img->row_stride_px == B.W);
    plan_in.can_use_hiz        = B.can_use_hiz;
    const SmBatchPlanDecision plan = sm_plan_one_batch(plan_in, sm_config());
    const bool pers_fine         = plan.pers_fine;
    const bool pers_fs           = plan.pers_fs;
    const bool pers_dh           = plan.pers_dh;
    const bool is_single_small   = plan.is_single_small;
    const bool use_mega_pipe     = plan.use_mega_pipe;
    const bool direct_depth_only = plan.direct_depth_only;
    // Check whether native Hopper PTX Fused IndPrep+IdxScan can handle this batch (BDA indirect -> zero ind_prep_ds splits!)
    bool can_hopper_fip = use_mega_pipe && dev->hopper.ready && dev->hopper.fn_fused_ip &&
                          dev->rast.mega_ind_bda_ptr != nullptr && K <= 2048u;
    if (can_hopper_fip && B.is_indirect) {
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = B.draws[i];
            if (d.ind_w_off != 0xFFFFFFFFu &&
                (d.ind_buf_bda == 0ULL || (d.count_w_off != 0xFFFFFFFFu && d.cnt_buf_bda == 0ULL))) {
                can_hopper_fip = false; break;
            }
        }
    }
    // Coalesce IndPrep runs AND VS runs
    const uint8_t* pbase_fb = scb->batch_push_pool.empty() ? nullptr : scb->batch_push_pool.data();
    if (plan.should_sort_vs) {
        std::stable_sort(B.draws.begin(), B.draws.end(), [can_hopper_fip, pbase_fb](const SmBatchedDraw& a, const SmBatchedDraw& b) {
            if (!can_hopper_fip && a.ind_prep_ds != b.ind_prep_ds) return a.ind_prep_ds < b.ind_prep_ds;
            return sm_vs_run_less(a, b, pbase_fb);
        });
        if (!B.is_indirect) {
            uint32_t cv_cur = 0u, ts_cur = 0u;
            for (uint32_t i = 0; i < K; ++i) {
                auto& d = B.draws[i];
                if (d.clip_vert_base != cv_cur) {
                    d.clip_vert_base = cv_cur;
                    reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->clip_vert_base = cv_cur;
                }
                d.tri_setup_base = ts_cur;
                cv_cur += d.total_verts;
                ts_cur += d.total_tris;
            }
        }
    }
    const bool batch_early_stn   = plan.batch_early_stn;
    const bool batch_compact_stn = plan.batch_compact_stn;
    emit_compute_ready_barrier(scb); // flush any deferred compute/transfer hazard without duplicating draw-end barrier!
    SM_GRAPH("FLUSH_MEGA(cb=%p slot=%u K=%u %ux%u dep=%p ind=%d hasFS=%d peel=%d ddo=%d vp=[%.0f,%.0f,%.0f,%.0f] sc=[%d,%d..%d,%d] ind0=0x%llx+%u cnt0=0x%llx)",
             (void*)scb, B.slot_id, K, B.W, B.H, (void*)B.dep_img, (int)B.is_indirect,
             (int)batch_has_fs, (int)B.fs_has_discard, (int)direct_depth_only,
             B.draws[0].vp.x, B.draws[0].vp.y, B.draws[0].vp.width, B.draws[0].vp.height,
             B.draws[0].sc_x0, B.draws[0].sc_y0, B.draws[0].sc_x1, B.draws[0].sc_y1,
             (unsigned long long)B.draws[0].ind_buf_bda, B.draws[0].ind_w_off, (unsigned long long)B.draws[0].cnt_buf_bda);
    SmXrayGpuScope _xg_bat(scb, B.is_indirect ? 1 : 0,
                           "MegaBatch(K=%u ind=%d peel=%d pers=%d ddo=%d stnc=%d dw=%d st=%d bl=%d occ=%d dop=%u %ux%u tris=%u)",
                           K, (int)B.is_indirect, (int)B.fs_has_discard, (int)use_mega_pipe, (int)direct_depth_only, (int)batch_compact_stn,
                           (int)B.eff_dwrite, (int)B.eff_stest, (int)B.is_blend_peel, (int)B.is_occ_direct,
                           sm_rflag_depth_op(B.fine_rflags), B.W, B.H, B.accum_tris);
    if (B.is_occ_direct) {
        // Opt 15.2: Upload K 32-bit query indices into disp_cmds[5632..5632+K-1] (overlaps async with VS+Bin!)
        uint32_t occ_qids[512];
        const uint32_t n_q = std::min<uint32_t>(K, 512u);
        for (uint32_t i = 0u; i < n_q; ++i) occ_qids[i] = B.draws[i].occ_query_idx;
        dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)5632u * 4u, (VkDeviceSize)n_q * 4u, occ_qids);
        sm_cb_mark_xfer(scb);
    }
    if (g_sm_prof_en) {
        g_sm_prof.mega_batches.fetch_add(1, std::memory_order_relaxed);
        g_sm_prof.mega_draws_merged.fetch_add(K, std::memory_order_relaxed);
        if (B.fs_owner_pipe && B.fs_owner_pipe->fs_bindless_ok)
            g_sm_prof.bindless_draws.fetch_add(K, std::memory_order_relaxed);
        if (g_sm_diag_en && B.fs_owner_pipe && B.fs_owner_pipe->fs_bindless_ok &&
            (B.fs_owner_pipe->fs_used_set_mask & ~B.fs_owner_pipe->fs_bindless_set_mask) == 0u)
            g_sm_prof.bl_full_set_draws.fetch_add(K, std::memory_order_relaxed);
    }

    // 1. Upload K per-draw Push-Constant + Dynamic-UBO-Offset + Bindless Material metadata entries in 1 contiguous ring slice!
    bool need_fs_mat = (B.fs_owner_pipe && (B.fs_owner_pipe->fs_batched_push_ok ||
                                            B.fs_owner_pipe->fs_batched_dyn_ubo_ok ||
                                            B.fs_owner_pipe->fs_bindless_ok));
    bool any_vs_push = false;
    bool any_vs_bl = false;
    for (uint32_t i = 0; i < K; ++i) {
        const SmPipeline* vp = B.draws[i].vs_owner_pipe;
        if (vp && vp->vs_batched_push_ok) any_vs_push = true;
        if (vp && vp->vs_bindless_ok) any_vs_bl = true;
        if (any_vs_push && any_vs_bl) break;
    }
    bool need_mat_slots = need_fs_mat || any_vs_push || any_vs_bl;
    uint32_t bp_base = 0;
    if (need_mat_slots) {
        bp_base = sm_ring_alloc_range(dev, dev->rast.batch_meta_ring, K);
        bool copy_push = any_vs_push || (B.fs_owner_pipe && B.fs_owner_pipe->fs_batched_push_ok);
        bool copy_dyn  = (B.fs_owner_pipe && B.fs_owner_pipe->fs_batched_dyn_ubo_ok);
        bool copy_fs_bl = (B.fs_owner_pipe && B.fs_owner_pipe->fs_bindless_ok);
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = B.draws[i];
            if (copy_push && d.push_size > 0) {
                if (const uint8_t* dp = sm_bd_push_ptr(scb, d))
                    memcpy((uint8_t*)dev->rast.batch_push_ptr + (size_t)(bp_base + i) * 128u, dp, std::min(d.push_size, 128u));
            }
            if (copy_dyn)
                dev->rast.batch_dyn_off_ptr[bp_base + i] = d.fs_dyn_ubo_byte_off;
            bool copy_vs_bl = (d.vs_owner_pipe && d.vs_owner_pipe->vs_bindless_ok);
            if (const SmBindlessMatEntry* mp = sm_bd_mat_ptr(scb, d)) {
                if (copy_vs_bl)
                    memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), mp, sizeof(SmBindlessMatEntry));
                else if (copy_fs_bl)
                    memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), mp, offsetof(SmBindlessMatEntry, vs_ubo_lo));
            }
        }
        if (B.fs_owner_pipe) {
            reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO))->batch_push_base = bp_base;
        }
    }

    // Normalize per-draw VS stride + FS stride when draws with different VS strides merged into the same FS bucket!
    for (uint32_t i = 0; i < K; ++i) {
        const auto& d = B.draws[i];
        if (d.vs_owner_pipe && d.vs_owner_pipe->vert_stride_vec4 != B.vert_stride_vec4) {
            reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->vert_stride_vec4 = B.vert_stride_vec4;
        }
    }
    if (B.fs_owner_pipe && B.fs_ubo_cpu.vert_stride_vec4 != B.vert_stride_vec4) {
        reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO))->vert_stride_vec4 = B.vert_stride_vec4;
        B.fs_ubo_cpu.vert_stride_vec4 = B.vert_stride_vec4;
    }

    // 2. Pack K SmMegaDrawMeta entries + group homogeneous VS runs for 1-Dispatch Persistent Mega-VS & Mega-Bin!
    struct SmVsRun { uint32_t r0, len, verts, ws_vs_idx; };
    std::vector<SmVsRun> vs_runs;
    uint32_t meta_base = 0;
    uint32_t num_ws_vs_runs = 0;
    bool use_mega_idx_reuse = false;
    if (use_mega_pipe) {
        meta_base = sm_ring_alloc_range(dev, dev->rast.mega_meta_ring, K);
        const bool can_idx_reuse = sm_idx_reuse_enabled(dev, B.slot_id);
        bool any_idx_elig = false;
        uint32_t idx_elig_tris = 0u;
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = B.draws[i];
            SmMegaDrawMeta mm{};
            mm.ind_w_off       = d.ind_w_off;
            mm.count_w_off     = d.count_w_off;
            mm.draw_idx        = d.draw_idx;
            mm.vs_ubo_slot     = d.vs_slot;
            mm.indexed         = d.indexed;
            mm.topo_code       = d.topo_code;
            mm.bin_rflags      = d.bin_rflags;
            mm.bin_rflags2     = d.bin_rflags2 | ((B.fs_has_discard || B.is_blend_peel || batch_early_stn || B.is_occ_direct) ? 4u : 0u);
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
            mm.clip_vert_base  = d.clip_vert_base;
            mm.tri_setup_base  = d.tri_setup_base;
            mm.tri_prefix_end  = d.tri_setup_base + d.total_tris;
            mm.vert_prefix_end = d.clip_vert_base + d.total_verts;
            mm.mat_meta_slot   = bp_base + i;
            memcpy(dev->rast.mega_meta_ptr + (meta_base + i), &mm, sizeof(SmMegaDrawMeta));
            if (dev->rast.mega_ind_bda_ptr) {
                dev->rast.mega_ind_bda_ptr[(size_t)(meta_base + i) * 2u + 0u] = d.ind_buf_bda;
                dev->rast.mega_ind_bda_ptr[(size_t)(meta_base + i) * 2u + 1u] = d.cnt_buf_bda;
            }
            if (can_idx_reuse) {
                bool d_elig = (d.indexed != 0u && d.idx_bda != 0ULL && d.idx_type_code != 0u &&
                               d.topo_code <= 2u && !(d.topo_code == 2u && d.idx_prim_restart));
                if (d_elig) { any_idx_elig = true; idx_elig_tris += d.total_tris; }
                SmMegaIdxMeta im{};
                im.idx_bda_lo   = (uint32_t)(d.idx_bda & 0xFFFFFFFFULL);
                im.idx_bda_hi   = (uint32_t)(d.idx_bda >> 32);
                im.idx_byte_off = d.idx_byte_off;
                im.first_index  = d.idx_first;
                im.flags        = ((uint32_t)d.idx_type_code & 3u) | (d.idx_prim_restart ? 4u : 0u) | (d_elig ? 8u : 0u);
                im.min_idx      = d.idx_bda_epoch;
                im.span         = d.idx_cache_gen;
                im.max_elem     = d.idx_max_elem;
                memcpy(dev->rast.mega_idx_ptr + (meta_base + i), &im, sizeof(SmMegaIdxMeta));
            }
        }
        use_mega_idx_reuse = can_idx_reuse && any_idx_elig && (B.is_indirect || idx_elig_tris >= 128u);

        auto same_vs_run = [&](const SmBatchedDraw& a, const SmBatchedDraw& b) -> bool { return sm_vs_run_same(a, b, scb->batch_push_pool.empty() ? nullptr : scb->batch_push_pool.data()); };
        vs_runs.reserve(16);
        for (uint32_t i = 0; i < K; ) {
            uint32_t j = i + 1u;
            uint32_t rv = B.draws[i].total_verts;
            while (j < K && same_vs_run(B.draws[i], B.draws[j])) { rv += B.draws[j].total_verts; ++j; }
            uint32_t len = j - i;
            uint32_t ws_idx = 0xFFFFFFFFu;
            if ((B.is_indirect || use_mega_idx_reuse || len >= 2u) && num_ws_vs_runs < SM_DC_WS_MEGA_VS_MAX) ws_idx = num_ws_vs_runs++;
            vs_runs.push_back({i, len, rv, ws_idx});
            i = j;
        }
    }

    // --- PASS 0 / 0.5 / 0.75: v1.7 Hopper Single-Launch Fused Reset + BDA IndPrep + redux.sync IdxScan ---
    static const bool kXraySubM = (sm_config().xray_sub);
    static const bool kM5XrayM  = (sm_config().m5_xray);
    SmCommandBuffer* sub_cb = (kXraySubM && (K >= 100u || B.is_blend_peel || B.is_occ_direct || (kM5XrayM && K >= 10u))) ? scb : nullptr;
    bool hopper_fip_done = false;
    if (can_hopper_fip && (B.is_indirect || use_mega_idx_reuse)) {
        uint32_t fip_flags = (use_mega_idx_reuse ? 1u : 0u) |
                             ((B.is_blend_peel || B.fs_has_discard || batch_compact_stn) ? 2u : 0u) |
                             (B.is_indirect ? 4u : 0u);
        {
            SmXrayGpuScope _xg_fip(sub_cb, 7, "  -> M.FusedIP(K=%u ir=%d)", K, (int)use_mega_idx_reuse);
            hopper_fip_done = sm_hopper_try_fused_indprep_idxscan(
                scb, meta_base, K, B.extra_v_base, B.extra_t_base, cap_tiles, num_ws_vs_runs, 0u, fip_flags, B.slot_id);
        }
        if (hopper_fip_done) {
            emit_bin_to_indirect_barrier(scb);
        }
    }

    // --- PASS 0: 100% Pure-Compute Reset (0 vkCmdUpdateBuffer DMA handoffs on Direct & Indirect MegaBatches!) ---
    bool inline_ind_reset = (B.is_indirect && use_mega_pipe);
    bool pure_comp_reset  = false;
    if (!hopper_fip_done && !is_single_small && !inline_ind_reset) {
        if (S.direct_reset_ds) {
            uint32_t rflags_rst = ((B.is_blend_peel || B.fs_has_discard || batch_compact_stn) ? 1u : 0u) |
                                  ((use_mega_pipe || pers_fine || pers_fs || pers_dh) ? 2u : 0u);
            struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } rpc = {
                0u, 0u, cap_tiles, rflags_rst, 0u,
                (use_mega_pipe && !B.is_indirect) ? B.accum_verts : 0u,
                (use_mega_pipe && !B.is_indirect) ? B.accum_tris  : 0u,
                0xFFFFFFFFu, 0u, 0xFFFFFFF9u, (use_mega_pipe ? num_ws_vs_runs : 0u)
            };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &S.direct_reset_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
            dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
            pure_comp_reset = true;
        } else {
            static const uint32_t kZeroMeta[2] = {0u, 0u};
            static const uint32_t kZeroActiveAndBatch[8] = {0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.tile_count_buf, (VkDeviceSize)cap_tiles * 4, 8, kZeroMeta);
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, 32, 32, kZeroActiveAndBatch);
            if (use_mega_pipe || pers_fine || pers_fs || pers_dh) {
                uint32_t ws_init[32] = {0u};
                if (use_mega_pipe && !B.is_indirect) {
                    ws_init[SM_DC_MEGA_TOTAL_TRIS  - SM_DC_WS_BASE] = B.accum_tris;
                    ws_init[SM_DC_MEGA_TOTAL_VERTS - SM_DC_WS_BASE] = B.accum_verts;
                }
                ws_init[SM_DC_PERS_TILE_IND - SM_DC_WS_BASE + 1u] = 1u;
                ws_init[SM_DC_PERS_TILE_IND - SM_DC_WS_BASE + 2u] = 1u;
                dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_BASE * 4u, 128u, ws_init);
                if (use_mega_pipe && num_ws_vs_runs > 0u) {
                    static const uint32_t kZeroVsCurs[SM_DC_WS_MEGA_VS_MAX] = {0u};
                    dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_MEGA_VS_BASE * 4u,
                                            num_ws_vs_runs * 4u, kZeroVsCurs);
                }
            }
            if (batch_compact_stn) {
                sm_zero_peel_hdrs_buf(dev, scb->real_cb, S.ind_disp_buf);
            }
            sm_cb_mark_xfer(scb);
        }
    }

    bool m_any_clip_dist = false;
    bool m_any_small_or_fq = false;
    uint32_t m_ind_stripe_cfg = 0xFFFFFFFFu;
    if (use_mega_pipe) {
        const auto& md0 = B.draws[0];
        bool m_uni = true;
        for (uint32_t i = 0u; i < K; ++i) {
            const auto& di = B.draws[i];
            if ((di.bin_rflags2 & 8u) != 0u) m_any_clip_dist = true;
            if ((di.bin_rflags & (65536u | 131072u)) != 0u) m_any_small_or_fq = true;
            if (i > 0u && m_uni) {
                if (di.bin_rflags != md0.bin_rflags || di.bin_rflags2 != md0.bin_rflags2 ||
                    di.sc_x0 != md0.sc_x0 || di.sc_y0 != md0.sc_y0 || di.sc_x1 != md0.sc_x1 || di.sc_y1 != md0.sc_y1 ||
                    di.vp.x != md0.vp.x || di.vp.y != md0.vp.y || di.vp.width != md0.vp.width || di.vp.height != md0.vp.height ||
                    di.vp.minDepth != md0.vp.minDepth || di.vp.maxDepth != md0.vp.maxDepth ||
                    di.dbias_const != md0.dbias_const || di.dbias_slope != md0.dbias_slope || di.dbias_clamp != md0.dbias_clamp ||
                    di.min_db != md0.min_db || di.max_db != md0.max_db) { m_uni = false; }
            }
        }
        if (!hopper_fip_done && B.is_indirect) {
            const uint32_t pre_fl  = (m_uni ? md0.bin_rflags : B.fine_rflags) | (m_any_small_or_fq ? 65536u : 0u);
            const uint32_t pre_fl2 = (m_uni ? (md0.bin_rflags2 | 65536u) : 0u) | 32768u |
                                     (m_any_clip_dist ? 8u : 0u) |
                                     (use_mega_idx_reuse ? 4194304u : 0u);
            m_ind_stripe_cfg = sm_bin_ind_stripe_cfg(dev->rast, S, use_mega_idx_reuse, B.tx, B.ty,
                                                     pre_fl, pre_fl2, B.extra_v_base, B.extra_t_base);
        }
    }

    // --- PASS 0.5 (Indirect Mega-IndPrep): 1 single 256-thread parallel dispatch per unique indirect buffer! ---
    //   Supports mixed Indirect + Direct draws seamlessly (direct draws have ind_w_off == 0xFFFFFFFFu)!
    if (!hopper_fip_done && B.is_indirect) {
        if (!inline_ind_reset) { if (pure_comp_reset) emit_pure_compute_barrier(scb); else emit_compute_barrier(scb); }
        uint32_t ind_runs = 0u;
        {
            SmXrayGpuScope _xg_ip(sub_cb, 7, "  -> M.IndPrep(K=%u)", K);
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
            if (use_mega_pipe) {
                for (uint32_t r0 = 0; r0 < K; ) {
                    VkDescriptorSet run_ds = VK_NULL_HANDLE;
                    uint32_t r1 = r0;
                    while (r1 < K) {
                        VkDescriptorSet ds_i = B.draws[r1].ind_prep_ds;
                        if (ds_i != VK_NULL_HANDLE) {
                            if (run_ds == VK_NULL_HANDLE) run_ds = ds_i;
                            else if (ds_i != run_ds) break;
                        }
                        ++r1;
                    }
                    if (run_ds == VK_NULL_HANDLE) {
                        for (uint32_t q = 0; q < K; ++q) if (B.draws[q].ind_prep_ds) { run_ds = B.draws[q].ind_prep_ds; break; }
                    }
                    if (r0 > 0u) emit_pure_compute_barrier(scb);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &run_ds, 0, nullptr);
                    struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } ipc = {
                        meta_base, r1 - r0, cap_tiles, 0u, 0u, B.extra_v_base, B.extra_t_base,
                        m_ind_stripe_cfg, r0, 0xFFFFFFFAu, (r0 == 0u) ? num_ws_vs_runs : 0u
                    };
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
                    dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
                    ind_runs++;
                    r0 = r1;
                }
                emit_bin_to_indirect_barrier(scb); // syncs SM_DC_MEGA_VS_IND & SM_DC_MEGA_BIN_IND for zero-waste indirect launch!
            } else {
                VkDescriptorSet last_ids = VK_NULL_HANDLE;
                for (uint32_t i = 0; i < K; ++i) {
                    const auto& d = B.draws[i];
                    if (d.ind_prep_ds != last_ids) {
                        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &d.ind_prep_ds, 0, nullptr);
                        last_ids = d.ind_prep_ds;
                    }
                    struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } ipc = {
                        d.ind_w_off, (uint32_t)((d.vs_slot * sizeof(SmVsParamsUBO)) >> 2),
                        cap_tiles, d.indexed, d.topo_code, B.extra_v_base, B.extra_t_base,
                        d.count_w_off, d.draw_idx, i, 0xFFFFFFFFu
                    };
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
                    dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
                }
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT};
                dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            }
        }
        (void)ind_runs;
    }

    // --- PASS 0.75 (v1.5 GPU-Driven Indexed VS Vertex Reuse): Parallel index scan + vertex compaction! ---
    bool pass0_synced = hopper_fip_done || B.is_indirect;
    if (!hopper_fip_done && use_mega_idx_reuse) {
        if (!pass0_synced) {
            if (pure_comp_reset) emit_pure_compute_barrier(scb);
            else                 emit_compute_barrier(scb);
        }
        SmXrayGpuScope _xg_is(sub_cb, 7, "  -> M.IdxScan(K=%u)", K);
        uint32_t scan_wgs = std::clamp<uint32_t>(K, 1u, max_pers_wgs);
        SmIdxScanPC spc = { 1u, meta_base, K, scan_wgs, B.extra_v_base, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pl, 0, 1, &S.idx_scan_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.idx_scan_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
        dev->fn.CmdDispatch(scb->real_cb, scan_wgs, 1, 1);
        emit_bin_to_indirect_barrier(scb);
        pass0_synced = true;
    }

    // --- PASS 1: Persistent Work-Stealing Mega-VS (1 dispatch per homogeneous VS run, ZERO barriers between runs!) ---
    if (!pass0_synced && use_mega_pipe && num_ws_vs_runs > 0u) {
        if (pure_comp_reset) emit_pure_compute_barrier(scb);
        else                 emit_compute_barrier(scb);
        pass0_synced = true;
    }
    VkPipeline last_vp = VK_NULL_HANDLE;
    VkPipelineLayout last_vpl = VK_NULL_HANDLE;
    bool last_vbl_bound = false;
    VkDescriptorSet last_sets[8] = {VK_NULL_HANDLE};
    auto bind_vs_draw_state = [&](const SmBatchedDraw& d) {
        if (d.vs_pipe != last_vp) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_pipe);
            last_vp = d.vs_pipe;
        }
        bool layout_changed = (d.vs_layout != last_vpl);
        if (layout_changed) {
            last_vpl = d.vs_layout;
            last_vbl_bound = false;
            for (int s = 0; s < 8; ++s) last_sets[s] = VK_NULL_HANDLE;
        }
        if ((layout_changed || !last_vbl_bound) && d.vs_owner_pipe && d.vs_owner_pipe->vs_uses_bindless_heap && dev->rast.bindless_ds && d.sm_set_index < 15u) {
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                          d.sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
            last_vbl_bound = true;
        }
        uint32_t vs_umask = d.vs_owner_pipe ? d.vs_owner_pipe->vs_used_set_mask : 0xFFFFFFFFu;
        for (uint32_t s = 0; s < d.sm_set_index && s < 8u; ++s) {
            if ((d.app_set_mask & (1u << s)) && (vs_umask & (1u << s))) {
                if (layout_changed || d.app_sets[s] != last_sets[s] || d.app_dyn_cnt[s] > 0) {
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
            if (const uint8_t* dp = sm_bd_push_ptr(scb, d)) {
                for (const auto& pr : d.vs_pl->push_ranges) {
                    if (pr.offset < d.push_size) {
                        uint32_t sz = std::min(pr.size, d.push_size - pr.offset);
                        if (sz > 0)
                            dev->fn.CmdPushConstants(scb->real_cb, d.vs_layout, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, dp + pr.offset);
                    }
                }
            }
        }
    };
    if (use_mega_pipe) {
        SmXrayGpuScope _xg_vs(sub_cb, 7, "  -> M.VS(runs=%zu idxr=%d)", vs_runs.size(), (int)use_mega_idx_reuse);
        if (g_sm_diag_en) g_sm_prof.vs_runs_total.fetch_add(vs_runs.size(), std::memory_order_relaxed);
        for (const auto& run : vs_runs) {
            const auto& d0 = B.draws[run.r0];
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
                if ((B.is_indirect || use_mega_idx_reuse) && vs_runs.size() == 1u) {
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_MEGA_VS_IND * 4u);
                } else {
                    uint32_t vs_cap = max_pers_wgs * 2u;
                    uint32_t min_run_wgs = (vs_runs.size() >= 16u) ? 32u :
                                           (vs_runs.size() >= 6u)  ? 64u : std::max<uint32_t>(64u, max_pers_wgs / 2u);
                    uint32_t ind_cap = std::min<uint32_t>(vs_cap, std::max<uint32_t>(min_run_wgs, run.len * 16u));
                    uint32_t vs_wgs = B.is_indirect ? ind_cap
                                                    : std::min<uint32_t>(vs_cap, std::max<uint32_t>(1u, (run.verts + 127u) / 128u));
                    dev->fn.CmdDispatch(scb->real_cb, vs_wgs, 1, 1);
                }
            } else if (B.is_indirect) {
                // Overflow fallback when >512 distinct VS runs occur in a single indirect Mega-Batch:
                // reuse shared cursor SM_DC_WS_MEGA_VS (4228 -> offset from 4256 is negative, so zero cursor 0 safely!)
                emit_pure_compute_barrier(scb);
                static const uint32_t kZ = 0u;
                dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_MEGA_VS_BASE * 4u, 4u, &kZ);
                sm_cb_mark_xfer(scb);
                emit_compute_barrier(scb);
                uint32_t ctrl_slot = sm_ring_alloc_one(dev, dev->rast.draw_ring);
                auto* ctrl_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + ctrl_slot * sizeof(SmVsParamsUBO));
                SmVsParamsUBO tmp{};
                tmp.vs_pad[0] = (run.len & 0xFFFFu);
                tmp.vs_pad[1] = meta_base + run.r0;
                memcpy(ctrl_ubo, &tmp, offsetof(SmVsParamsUBO, vs_dyn_ubo_off) + sizeof(tmp.vs_dyn_ubo_off));
                uint32_t vs_dyn_off = ctrl_slot * (uint32_t)sizeof(SmVsParamsUBO);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d0.vs_layout,
                                              d0.sm_set_index, 1, &d0.vs_ds, 1, &vs_dyn_off);
                dev->fn.CmdDispatch(scb->real_cb, std::min(max_pers_wgs, sm_get_effective_sm_count(dev)), 1, 1);
            } else {
                for (uint32_t i = run.r0; i < run.r0 + run.len; ++i) {
                    const auto& d = B.draws[i];
                    if (i > run.r0) bind_vs_draw_state(d);
                    if (need_mat_slots && d.vs_owner_pipe && (d.vs_owner_pipe->vs_batched_push_ok || d.vs_owner_pipe->vs_bindless_ok)) {
                        reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->vs_pad[1] = bp_base + i;
                    }
                    uint32_t vs_dyn_off = d.vs_slot * (uint32_t)sizeof(SmVsParamsUBO);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                                  d.sm_set_index, 1, &d.vs_ds, 1, &vs_dyn_off);
                    dev->fn.CmdDispatch(scb->real_cb, (d.total_verts + 127u) / 128u, 1, 1);
                }
            }
        }
    } else {
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = B.draws[i];
            bind_vs_draw_state(d);
            if (need_mat_slots && d.vs_owner_pipe && (d.vs_owner_pipe->vs_batched_push_ok || d.vs_owner_pipe->vs_bindless_ok)) {
                reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->vs_pad[1] = bp_base + i;
            }
            uint32_t vs_dyn_off = d.vs_slot * (uint32_t)sizeof(SmVsParamsUBO);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                          d.sm_set_index, 1, &d.vs_ds, 1, &vs_dyn_off);
            if (B.is_indirect) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(16u + i * 16u) * 4u);
            else               dev->fn.CmdDispatch(scb->real_cb, (d.total_verts + 127u) / 128u, 1, 1);
        }
    }
    if (is_single_small || pass0_synced || pure_comp_reset) emit_pure_compute_barrier(scb);
    else { sm_cb_mark_comp(scb); emit_compute_barrier(scb); }

    // --- PASS 2 + PASS 3: Hopper Native sm_90a Mega-Uber / 4-SM Cluster DSMEM / Vulkan Mega-Bin ---
    bool has_fs = (B.fs_owner_pipe && B.fs_owner_pipe->fs_comp_pipe != VK_NULL_HANDLE);
    uint32_t fine_dop = sm_rflag_depth_op(B.fine_rflags);
    bool can_fuse_dep = (!has_fs && !is_single_small && B.eff_dwrite && B.dep_img != nullptr &&
                         (B.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u && (fine_dop == 1u || fine_dop == 3u || fine_dop == 4u || fine_dop == 6u));
    uint32_t fuse_bits = sm_fine_fuse_depth_bits(can_fuse_dep, B.can_use_hiz);
    uint64_t dep_bda = B.dep_img ? B.dep_img->attach_bda : dev->rast.dummy_buf_bda;
    uint64_t hiz_bda = (B.dep_img && B.dep_img->hiz_bda) ? B.dep_img->hiz_bda : dev->rast.dummy_buf_bda;
    bool hopper_uber_mega_done = false;
    bool hopper_cluster_done   = false;
    bool m_bin_direct_depth    = false;
    bool occ_small_coop        = false;
    const bool b_is_msaa       = (B.fine_rflags & SM_RFLAG_MSAA_PACKED) != 0u;
    const uint32_t b_max_tpt   = sm_slot_max_tris_per_tile(S, B.tx, B.ty);

    if (use_mega_pipe) {
        const auto& d0 = B.draws[0];
        bool uni_state = true;
        bool uber_draws_ok = (!B.is_blend_peel && !B.fs_has_discard && !B.is_occ_direct && !is_single_small && !batch_early_stn && !direct_depth_only);
        bool dpx_bin_ok = (!is_single_small && !direct_depth_only);
        bool all_dd_ok = true;
        for (uint32_t i = 0u; i < K; ++i) {
            const auto& di = B.draws[i];
            if (i > 0u && uni_state) {
                if (di.bin_rflags != d0.bin_rflags || di.bin_rflags2 != d0.bin_rflags2 ||
                    di.sc_x0 != d0.sc_x0 || di.sc_y0 != d0.sc_y0 || di.sc_x1 != d0.sc_x1 || di.sc_y1 != d0.sc_y1 ||
                    di.vp.x != d0.vp.x || di.vp.y != d0.vp.y || di.vp.width != d0.vp.width || di.vp.height != d0.vp.height ||
                    di.vp.minDepth != d0.vp.minDepth || di.vp.maxDepth != d0.vp.maxDepth ||
                    di.dbias_const != d0.dbias_const || di.dbias_slope != d0.dbias_slope || di.dbias_clamp != d0.dbias_clamp ||
                    di.min_db != d0.min_db || di.max_db != d0.max_db) { uni_state = false; }
            }
            uint32_t topo = (di.bin_rflags >> 8u) & 7u;
            if (dpx_bin_ok) {
                if (topo > 2u || (di.bin_rflags & (65536u | 131072u)) != 0u ||
                    (di.bin_rflags2 & (8u | 16u | 131072u | 262144u | SM_BIN_F2_LAYER_FROM_ATTR)) != 0u) {
                    dpx_bin_ok = false;
                }
            }
            if (uber_draws_ok) {
                if (topo > 2u || (di.bin_rflags & (65536u | 131072u)) != 0u ||
                    ((di.bin_rflags2 >> 5u) & 0xFu) != 0u || ((di.bin_rflags2 >> 19u) & 7u) != 0u ||
                    (di.bin_rflags2 & (131072u | SM_BIN_F2_LAYER_FROM_ATTR)) != 0u) {
                    uber_draws_ok = false;
                }
            }
            if (all_dd_ok && ((di.bin_rflags & 8u) == 0u || ((di.bin_rflags >> 4u) & 7u) != fine_dop ||
                              (di.bin_rflags2 & (1u | 2048u | SM_BIN_F2_LAYER_FROM_ATTR)) != 0u)) all_dd_ok = false;
        }
        static const bool kNoDirectDepthCurastM = (false);
        occ_small_coop = (B.is_occ_direct && !B.is_indirect && uni_state && B.accum_tris > 0u && B.accum_tris <= 128u &&
                          !B.eff_stest && !b_is_msaa && (B.fine_rflags & SM_RFLAG_DEPTH_BOUNDS_EN) == 0u &&
                          (d0.bin_rflags & (65536u | 131072u)) == 0u && b_max_tpt >= 256u);
        if (occ_small_coop) dpx_bin_ok = false;
        uint32_t b_fl  = (uni_state ? d0.bin_rflags : B.fine_rflags) | (occ_small_coop ? SM_RFLAG_SMALL_TRI_DIRECT : 0u);
        bool skip_curast_ts = (can_fuse_dep && !B.eff_stest && !B.is_blend_peel && !B.fs_has_discard && !B.is_occ_direct && !batch_early_stn);
        bool direct_depth_curast = (!kNoDirectDepthCurastM && skip_curast_ts && all_dd_ok &&
                                    (B.fine_rflags & SM_RFLAG_DEPTH_BOUNDS_EN) == 0u && (B.fine_rflags2 & SM_FINE_F2_LATE_Z) == 0u);
        uint32_t b_fl2 = (uni_state ? (d0.bin_rflags2 | 65536u) : 0u) | 32768u |
                         ((B.fs_has_discard || B.is_blend_peel || batch_early_stn || B.is_occ_direct) ? 4u : 0u) |
                         (use_mega_idx_reuse ? 4194304u : 0u) |
                         (direct_depth_only ? 16777216u : 0u) |
                         (skip_curast_ts ? 67108864u : 0u) |
                         (direct_depth_curast ? (0x10000000u | ((B.eff_dwrite && B.can_use_hiz) ? 0x20000000u : 0u)) : 0u);

        // Path A (Opt-in SMRAST_HOPPER_CLUSTER=1): Real VK_KHR_external_memory_fd + VK_KHR_external_semaphore_fd
        //   4-SM Thread Block Cluster + TMA + Cross-SM DSMEM Super-Tile Rasterizer (ZERO tile_bins HBM3 traffic!)
        const uint32_t kClusterMaxTris = sm_config().hopper_cluster_max_tris;
        bool want_cluster = (B.slot_id == 0u && dev->hopper.cluster_ext_ready && dev->hopper.use_cluster_dsmem &&
                             uber_draws_ok && !scb->is_secondary && scb->owner_real_pool != VK_NULL_HANDLE &&
                             !B.is_indirect && B.accum_tris > 0u && B.accum_tris <= kClusterMaxTris &&
                             S.tri_setup_cu_ptr != 0 && S.vis_cu_ptr != 0 &&
                             B.dep_img != nullptr && B.dep_img->attach_cu_ptr != 0 &&
                             (!can_fuse_dep || !B.can_use_hiz || B.dep_img->hiz_cu_ptr != 0));
        if (want_cluster) {
            // Run TriSetup-only (flags2 |= 33554432u: ZERO tile_counts atomics, ZERO tile_bins HBM3 writes!)
            SmBinPC bpc = { 0u, B.vert_stride_vec4, B.W, B.H, B.tx, B.ty, b_max_tpt, b_fl,
                            d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
                            d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1,
                            1u, 1u, B.extra_v_base, B.extra_t_base,
                            d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.line_width,
                            meta_base, K, b_fl2 | 33554432u, d0.min_db, d0.max_db, cap_tiles };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    sm_select_bin_pipe(dev->rast, use_mega_idx_reuse, b_fl, b_fl2 | 33554432u));
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.bin_pl, 0, 1, &B.bin_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.bin_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
            uint32_t bin_wgs = std::min<uint32_t>(max_pers_wgs * 2u, std::max<uint32_t>(1u, (B.accum_tris + 63u) / 64u));
            dev->fn.CmdDispatch(scb->real_cb, bin_wgs, 1, 1);

            // Split CB cleanly: pre_cb -> external semaphore -> 4-SM Cluster DSMEM -> external semaphore -> next_cb!
            VkCommandBuffer next_cb = VK_NULL_HANDLE;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                             scb->owner_real_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (dev->fn.AllocateCommandBuffers(dev->real_dev, &cbai, &next_cb) == VK_SUCCESS) {
                VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                              VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                if (dev->fn.EndCommandBuffer(scb->real_cb) == VK_SUCCESS &&
                    dev->fn.BeginCommandBuffer(next_cb, &cbbi) == VK_SUCCESS) {
                    SmClusterSegment seg{};
                    seg.pre_cb = scb->real_cb;
                    seg.cu_tris_ptr = S.tri_setup_cu_ptr;
                    seg.cu_vis_ptr  = S.vis_cu_ptr;
                    seg.cu_depth_ptr = B.dep_img->attach_cu_ptr;
                    seg.cu_hiz_ptr   = B.dep_img->hiz_cu_ptr;
                    seg.total_tris   = B.accum_tris;
                    seg.W = B.W; seg.H = B.H; seg.tx = B.tx; seg.ty = B.ty;
                    seg.fine_flags  = B.fine_rflags;
                    seg.fine_flags2 = B.fine_rflags2 | fuse_bits;
                    seg.min_db = B.min_db; seg.max_db = B.max_db;
                    scb->cluster_segs.push_back(seg);
                    scb->extra_real_cbs.push_back(scb->real_cb);
                    scb->real_cb = next_cb;
                    hopper_cluster_done = true;
                } else {
                    dev->fn.FreeCommandBuffers(dev->real_dev, scb->owner_real_pool, 1, &next_cb);
                }
            }
        }

        // Path B (Default on Hopper H20/H100/H200): Single-Launch Co-Resident Persistent Mega-Bin +
        //   Sense-Reversing GPU Grid Barrier + Fine (+ Fused DepthOnly+HiZ) Uber-Kernel!
        //   Eliminates the Mega-Bin -> Fine Vulkan pipeline barrier & launch gap completely!
        if (!hopper_cluster_done && uber_draws_ok) {
            uint32_t u_fine_f2 = B.fine_rflags2 | fuse_bits;
            hopper_uber_mega_done = !sm_needs_unorm_depth_eq(B.fine_rflags, u_fine_f2) && sm_hopper_try_uber_mega_bin_fine(
                scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
                S.tile_bins_bda, S.vis_bda, dep_bda, S.active_tiles_bda,
                hiz_bda, S.ind_disp_bda, dev->rast.mega_meta_bda,
                use_mega_idx_reuse ? dev->rast.mega_idx_bda : 0ULL,
                meta_base, K, B.vert_stride_vec4, B.W, B.H, B.tx, B.ty, b_max_tpt,
                b_fl, b_fl2 & ~0x30000000u, B.fine_rflags, u_fine_f2,
                d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
                d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1,
                d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.min_db, d0.max_db,
                B.extra_v_base, B.extra_t_base, cap_tiles, S.sync_bda);
        }

        if (!hopper_cluster_done && !hopper_uber_mega_done) {
            SmXrayGpuScope _xg_bn(sub_cb, 7, "  -> M.Bin(K=%u)", K);
            uint32_t hbin_ctas = B.is_indirect
                ? std::min<uint32_t>(std::max(1u, dev->hopper.sm_count * 5u), 1024u)
                : std::min<uint32_t>(std::max(1u, dev->hopper.sm_count * 5u), std::max<uint32_t>(1u, (B.accum_tris + 127u) / 128u));
            bool m_hopper_bin_ok = dpx_bin_ok && sm_hopper_try_dpx_bin(
                scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
                S.tile_bins_bda, S.vis_bda, dep_bda, S.active_tiles_bda,
                S.ind_disp_bda, hiz_bda, dev->rast.mega_meta_bda,
                use_mega_idx_reuse ? dev->rast.mega_idx_bda : 0ULL,
                0u, B.vert_stride_vec4, B.W, B.H, B.tx, B.ty, b_max_tpt,
                b_fl, b_fl2, d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
                d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1, 1u, 1u, B.extra_v_base, B.extra_t_base,
                d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.min_db, d0.max_db,
                meta_base, K, cap_tiles, hbin_ctas);
            m_bin_direct_depth = (m_hopper_bin_ok && (b_fl2 & 0x10000000u) != 0u);
            if (!m_hopper_bin_ok) {
                const uint32_t req_wgs = std::max<uint32_t>(1u, (B.accum_tris + 63u) / 64u);
                const uint32_t bin_wgs = occ_small_coop ? 1u : std::min<uint32_t>(max_pers_wgs * 2u, req_wgs);
                const uint32_t bin_f2 = b_fl2 & ~0x30000000u;
                const uint32_t bin_by = (!B.is_indirect && !occ_small_coop && req_wgs == bin_wgs)
                    ? sm_bin_stripe_y(dev->rast, S, use_mega_idx_reuse, B.accum_tris, B.tx, B.ty,
                                      b_fl | (m_any_small_or_fq ? 65536u : 0u),
                                      bin_f2 | (m_any_clip_dist ? 8u : 0u), B.extra_v_base, B.extra_t_base) : 1u;
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        sm_select_bin_pipe(dev->rast, use_mega_idx_reuse, b_fl, b_fl2, bin_by > 1u));
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.bin_pl, 0, 1, &B.bin_ds, 0, nullptr);
                SmBinPC bpc = { 0u, B.vert_stride_vec4, B.W, B.H, B.tx, B.ty, b_max_tpt, b_fl,
                                d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
                                d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1,
                                1u, 1u, B.extra_v_base, B.extra_t_base,
                                d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.line_width,
                                meta_base, K, bin_f2, d0.min_db, d0.max_db, cap_tiles };
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.bin_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
                if (B.is_indirect) {
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_MEGA_BIN_IND * 4u);
                    if (m_ind_stripe_cfg != 0xFFFFFFFFu) {
                        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                sm_select_bin_pipe(dev->rast, use_mega_idx_reuse, b_fl, b_fl2, true));
                        dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_MEGA_BIN_STR_IND * 4u);
                    }
                } else {
                    dev->fn.CmdDispatch(scb->real_cb, bin_wgs, bin_by, 1u);
                }
            }
        }
    } else {
        SmXrayGpuScope _xg_bn(sub_cb, 7, "  -> M.Bin(K=%u)", K);
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                sm_select_bin_pipe(dev->rast, use_mega_idx_reuse, 0u, 0u));
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.bin_pl, 0, 1, &B.bin_ds, 0, nullptr);
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = B.draws[i];
            uint32_t dflags = d.bin_rflags | ((i & 0x7Fu) << 21u) | (((i >> 7u) & 3u) << 30u) | (is_single_small ? 65536u : 0u);
            uint32_t df2 = d.bin_rflags2 | ((B.fs_has_discard || B.is_blend_peel || batch_early_stn || B.is_occ_direct) ? 4u : 0u) |
                           (direct_depth_only ? 16777216u : 0u);
            uint32_t tc = B.is_indirect ? (0xFFFFFF00u | i) : d.total_tris;
            SmBinPC bpc = { tc, B.vert_stride_vec4, B.W, B.H, B.tx, B.ty, b_max_tpt, dflags,
                            d.vp.x, d.vp.y, d.vp.width, d.vp.height, d.vp.minDepth, d.vp.maxDepth,
                            d.sc_x0, d.sc_y0, d.sc_x1, d.sc_y1,
                            d.tris_per_inst, d.verts_per_inst, B.extra_v_base, B.extra_t_base,
                            d.dbias_const, d.dbias_slope, d.dbias_clamp, d.line_width,
                            d.clip_vert_base, d.tri_setup_base, df2, d.min_db, d.max_db, cap_tiles };
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.bin_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
            if (B.is_indirect) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(20u + i * 16u) * 4u);
            else               dev->fn.CmdDispatch(scb->real_cb, is_single_small ? 1u : ((d.total_tris + 63u) / 64u), 1, 1);
        }
    }
    if (direct_depth_only) {
        if (B.dep_img) B.dep_img->hiz_valid = false;
        sm_cb_mark_comp(scb);
        scb->comp_state_dirty = true;
        B.draws.clear();
        B.accum_verts = 0;
        B.accum_tris = 0;
        return;
    }
    bool m_ind_bar_done = true;
    auto ensure_m_ind_bar = [&]() {
        if (!m_ind_bar_done) {
            emit_bin_to_indirect_barrier(scb);
            m_ind_bar_done = true;
        }
    };
    if (!hopper_cluster_done && !hopper_uber_mega_done) {
        if (pers_fine) {
            emit_pure_compute_barrier(scb);
            m_ind_bar_done = false;
        } else {
            emit_bin_to_indirect_barrier(scb);
            m_ind_bar_done = true;
        }
    }

    const uint32_t tile_wgs = std::min<uint32_t>(max_pers_wgs, std::max<uint32_t>(1u, B.tx * B.ty));
    const VkDeviceSize pers_tile_ind_off = (VkDeviceSize)SM_DC_PERS_TILE_IND * 4u;
    const uint32_t b_stn_fl = batch_compact_stn ? 3u : (batch_early_stn ? 1u : 0u);
    if (batch_compact_stn && B.fs_owner_pipe) {
        auto* fup = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO));
        fup->peel_in_base  = B.tx * B.ty;
        fup->ws_cursor_idx = 0u;
    }
    SmBatchRasterCtx rctx{};
    rctx.scb                   = scb;
    rctx.sub_cb                = sub_cb;
    rctx.dev                   = dev;
    rctx.B                     = &B;
    rctx.S                     = &S;
    rctx.plan                  = &plan;
    rctx.K                     = K;
    rctx.cap_tiles             = cap_tiles;
    rctx.max_pers_wgs          = max_pers_wgs;
    rctx.tile_wgs              = tile_wgs;
    rctx.b_max_tpt             = b_max_tpt;
    rctx.b_stn_fl              = b_stn_fl;
    rctx.bp_base               = bp_base;
    rctx.fuse_bits             = fuse_bits;
    rctx.pers_tile_ind_off     = pers_tile_ind_off;
    rctx.dep_bda               = dep_bda;
    rctx.hiz_bda               = hiz_bda;
    rctx.pers_fine             = pers_fine;
    rctx.pers_fs               = pers_fs;
    rctx.pers_dh               = pers_dh;
    rctx.is_single_small       = is_single_small;
    rctx.occ_small_coop        = occ_small_coop;
    rctx.b_is_msaa             = b_is_msaa;
    rctx.has_fs                = has_fs;
    rctx.batch_early_stn       = batch_early_stn;
    rctx.batch_compact_stn     = batch_compact_stn;
    rctx.need_mat_slots        = need_mat_slots;
    rctx.can_fuse_dep          = can_fuse_dep;
    rctx.m_bin_direct_depth    = m_bin_direct_depth;
    rctx.hopper_uber_mega_done = hopper_uber_mega_done;
    rctx.hopper_cluster_done   = hopper_cluster_done;
    rctx.m_ind_bar_done        = m_ind_bar_done;
    if (B.is_occ_direct) {
        sm_batch_emit_occ_direct(rctx);
        return;
    } else if (B.is_blend_peel && B.fs_owner_pipe && B.fs_owner_pipe->fs_comp_pipe) {
        sm_batch_emit_blend_peel(rctx);
    } else if (B.fs_has_discard && B.fs_owner_pipe && B.fs_owner_pipe->fs_comp_pipe && !plan.equal_disc_1lay) {
        sm_batch_emit_discard_peel(rctx);
    } else {
        sm_batch_emit_standard_fine_fs(rctx);
    }
    m_ind_bar_done = rctx.m_ind_bar_done;
    const bool fused_dep_hiz_done = rctx.fused_dep_hiz_done;

    // --- PASS 5: ONE single Capped Persistent Incremental Hi-Z Refresh for ALL K draws (skipped when fused into Fine!) ---
    if (!fused_dep_hiz_done && B.eff_dwrite && B.can_use_hiz) {
        struct { uint32_t w, h, tx, d2d, ty, ws_cursor; } hpc = {
            B.W, B.H, B.tx, 0u, B.ty, pers_dh ? SM_DC_WS_HIZ : 0u
        };
        uint64_t dep_bda = B.dep_img ? B.dep_img->attach_bda : dev->rast.dummy_buf_bda;
        uint64_t hiz_bda = (B.dep_img && B.dep_img->hiz_bda) ? B.dep_img->hiz_bda : dev->rast.dummy_buf_bda;
        if (b_is_msaa || !sm_hopper_try_hiz_update(scb, S.active_tiles_bda, dep_bda, hiz_bda,
                                      S.ind_disp_bda, S.vis_bda,
                                      hpc.w, hpc.h, hpc.tx, hpc.ty, hpc.d2d, hpc.ws_cursor, tile_wgs)) {
            ensure_m_ind_bar();
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.hiz_update_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.hiz_update_pl, 0, 1, &B.hiz_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.hiz_update_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hpc), &hpc);
            dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_dh ? pers_tile_ind_off : 32u);
        }
        if (B.dep_img) B.dep_img->hiz_has_occluders = true;
    } else if (!fused_dep_hiz_done && B.eff_dwrite && B.dep_img) {
        B.dep_img->hiz_valid = false;
        B.dep_img->hiz_has_occluders = false;
    }
    sm_cb_mark_comp(scb);
    scb->comp_state_dirty = true;
    B.draws.clear();
    B.accum_verts = 0;
    B.accum_tris = 0;
}

// v1.9 Multi-Queue Async Compute DAG Fork/Join Helper (opt-in via SMRAST_ASYNC_DAG=1; Hopper single-queue CWD beats cross-queue vkQueueSubmit2 fork/join on intra-pass N.VS/N.FS)
bool sm_dag_enabled(SmDevice* dev, SmCommandBuffer* scb) {
    static const bool kEnableAsyncDag = (sm_config().async_dag && true);
    return kEnableAsyncDag && dev && scb &&
           dev->dag_lane_sem[0] != VK_NULL_HANDLE && dev->dag_lane_sem[1] != VK_NULL_HANDLE &&
           !dev->dag_async_queues.empty() &&
           dev->fn.QueueSubmit2 != nullptr &&
           scb->one_time_submit && !scb->is_secondary &&
           scb->owner_real_pool != VK_NULL_HANDLE && scb->cluster_segs.empty();
}


// v1.4 True Nanite Deferred Visibility-Buffer Material Classification:
//   Merges M (2..64) heterogeneous opaque Fragment Shader buckets (up to 2,048 mixed Direct+Indirect draws)
//   into ONE single IndPrep -> Mega-VS -> Mega-Bin -> Fine(+64-bit inline tile classifier) ->
//   M CONCURRENT BARRIER-FREE Indirect FS dispatches -> ONE HiZUpdate+VisClear!
//   Eliminates M*(5 barriers) -> 6 barriers, removes 100% inter-material overdraw shading, saturates all 78 H20 SMs!
