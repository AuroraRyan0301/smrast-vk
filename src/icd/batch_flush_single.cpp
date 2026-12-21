// batch_flush_single.cpp — Nanite FIP wave prep, SmBatchRasterCtx, and batch pass emitters
#include "batch_local.h"

bool sm_wave_prep_fip_nanite(SmCommandBuffer* scb, const std::vector<SmDrawBatch*>& mats, SmWaveStage1State& st,
                                    std::vector<VkDescriptorSet>& out_vs_img_ds) {
    const uint32_t M = (uint32_t)mats.size();
    if (M < 2u || M > SM_NANITE_MAX_MATS) return false;
    auto* dev = scb->dev;
    auto& B0 = *mats[0];
    if (B0.slot_id == 0u || B0.is_blend_peel) return false;
    auto& S = dev->rast.slot(B0.slot_id);
    const uint32_t cap_tiles = S.tiles_x * S.tiles_y;
    const uint32_t num_tiles = B0.tx * B0.ty;
    const uint32_t max_pers_wgs = sm_get_persistent_wgs(dev);
    const bool is_discard = B0.fs_has_discard;
    static const bool kNoEqualKdp1 = (false);
    const uint32_t fine_dop = sm_rflag_depth_op(B0.fine_rflags);
    const bool equal_disc_1lay = (!kNoEqualKdp1 && is_discard && !B0.eff_dwrite &&
                                  ((B0.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && fine_dop == 2u);
    const uint64_t vis_cap_px_wn = S.vis_cap_px ? S.vis_cap_px : ((uint64_t)S.cur_w * (uint64_t)S.cur_h);
    const bool m5_dop_ok = ((B0.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && (fine_dop == 1u || fine_dop == 3u || fine_dop == 4u || fine_dop == 6u);
    const bool m5_vis_nan = B0.has_col_rt;
    bool use_mode5_atest = (sm_mode5_enabled() && dev->has_bda && is_discard && !equal_disc_1lay &&
                            B0.eff_dwrite && m5_dop_ok && (B0.fine_rflags & SM_RFLAG_MSAA_2X_PACKED) == 0u &&
                            S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL &&
                            (B0.extra_t_base + 390000u <= 0x00FFFFFFu) &&
                            (!m5_vis_nan || (((uint64_t)(1u + 2u * M) * (uint64_t)num_tiles <= (uint64_t)S.cap_active_tiles) &&
                                             ((uint64_t)B0.W * (uint64_t)B0.H <= vis_cap_px_wn))));
    if (use_mode5_atest) {
        for (uint32_t m = 0; m < M; ++m) {
            const auto& Bm = *mats[m];
            auto* fp = Bm.fs_owner_pipe;
            int sm = sm_stn_writeonly_mode(Bm.eff_stest, Bm.stn_front_cfg, Bm.stn_back_cfg);
            if ((Bm.fs_extra_cfg & 1024u) != 0u ||
                (m5_vis_nan ? (sm < 0) : (sm != 0)) ||
                !fp || !fp->fs_mode5_atest_ok || fp->fs_writes_depth || fp->fs_sem.has_side_effects()) {
                use_mode5_atest = false; break;
            }
            VkPipeline m5p = sm_get_fs_mode_pipe(dev, fp, 5u, false);
            if (m5p == VK_NULL_HANDLE || m5p == fp->fs_comp_pipe) {
                use_mode5_atest = false; break;
            }
        }
    }
    if (is_discard && !equal_disc_1lay && !use_mode5_atest) return false;

    bool any_ind = false;
    uint32_t K = 0u, common_stride = B0.vert_stride_vec4;
    bool any_side_fx = false;
    int32_t min_x = INT32_MAX, min_y = INT32_MAX, max_x = 0, max_y = 0;
    thread_local std::vector<VkDescriptorSet> fs_ds_list;
    thread_local std::vector<SmWaveFsDsRef> fs_buf_refs;
    fs_ds_list.clear();
    fs_buf_refs.clear();
    for (uint32_t m = 0; m < M; ++m) {
        const auto& Bm = *mats[m];
        if (Bm.is_indirect) any_ind = true;
        common_stride = std::max(common_stride, Bm.vert_stride_vec4);
        K += (uint32_t)Bm.draws.size();
        const SmPipeline* fp = Bm.fs_owner_pipe;
        if (fp && fp->fs_sem.has_side_effects()) any_side_fx = true;
        uint32_t nbl = fp ? (fp->fs_used_set_mask & ~fp->fs_bindless_set_mask) : 0xFFu;
        const bool mat_per_draw_du = (fp && fp->fs_batched_dyn_ubo_ok && fp->fs_dyn_ubo_set < 8u &&
                                      (Bm.fs_app_set_mask & (1u << fp->fs_dyn_ubo_set)) != 0u &&
                                      (fp->fs_bindless_set_mask & (1u << fp->fs_dyn_ubo_set)) == 0u);
        for (uint32_t s = 0; s < 8u; ++s) {
            if ((Bm.fs_app_set_mask & (1u << s)) && (nbl & (1u << s))) {
                sm_wave_push_u_ds(fs_ds_list, Bm.fs_app_sets[s]);
                if (!(mat_per_draw_du && s == fp->fs_dyn_ubo_set))
                    sm_wave_push_fs_ds_ref(fs_buf_refs, Bm.fs_app_sets[s], s, fp, Bm.fs_app_dyn_cnt[s], Bm.fs_app_dyn_off[s]);
            }
        }
        for (const auto& d : Bm.draws) {
            if (d.sc_x0 < min_x) min_x = d.sc_x0;
            if (d.sc_y0 < min_y) min_y = d.sc_y0;
            if (d.sc_x1 > max_x) max_x = d.sc_x1;
            if (d.sc_y1 > max_y) max_y = d.sc_y1;
            if (d.vs_owner_pipe) {
                if (d.vs_owner_pipe->vs_reads_img) {
                    uint32_t vm = d.vs_owner_pipe->vs_used_set_mask & d.app_set_mask;
                    for (uint32_t s = 0; s < 8u && vm; ++s)
                        if (vm & (1u << s)) sm_wave_push_u_ds(out_vs_img_ds, d.app_sets[s]);
                }
                if (d.vs_owner_pipe->vs_has_side_effects || d.vs_owner_pipe->bda_write_mode != 0u) any_side_fx = true;
            }
            if (mat_per_draw_du) {
                uint32_t du_s = fp->fs_dyn_ubo_set;
                if (d.app_set_mask & (1u << du_s))
                    sm_wave_push_fs_ds_ref(fs_buf_refs, Bm.fs_app_sets[du_s], du_s, fp, d.app_dyn_cnt[du_s], d.app_dyn_off[du_s]);
            }
            if (fp && fp->fs_bindless_ok) {
                uint32_t bm = fp->fs_bindless_set_mask & d.app_set_mask;
                for (uint32_t s = 0; s < 8u && bm; ++s) {
                    if (bm & (1u << s)) {
                        sm_wave_push_u_ds(fs_ds_list, d.app_sets[s]);
                        sm_wave_push_fs_ds_ref(fs_buf_refs, d.app_sets[s], s, fp, d.app_dyn_cnt[s], d.app_dyn_off[s]);
                    }
                }
            }
        }
    }
    if (K == 0u || K > SM_MEGA_MAX_DRAWS || any_side_fx) return false;
    sm_wave_check_vs_img_hazards(scb, out_vs_img_ds);
    if (!scb->wave_rt_jobs.empty()) sm_wave_check_vs_img_hazards(scb, fs_ds_list);

    thread_local std::vector<const SmBatchedDraw*> dptrs;
    thread_local std::vector<uint8_t> dmats;
    dptrs.clear(); dmats.clear();
    if (dptrs.capacity() < K) { dptrs.reserve(K); dmats.reserve(K); }
    for (uint32_t m = 0; m < M; ++m) {
        for (const auto& d : mats[m]->draws) {
            dptrs.push_back(&d);
            dmats.push_back((uint8_t)m);
        }
    }
    bool can_hopper_fip = dev->hopper.ready && dev->hopper.fn_fused_ip &&
                          dev->rast.mega_ind_bda_ptr != nullptr && K <= 2048u;
    if (can_hopper_fip && any_ind) {
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = *dptrs[i];
            if (d.ind_w_off != 0xFFFFFFFFu &&
                (d.ind_buf_bda == 0ULL || (d.count_w_off != 0xFFFFFFFFu && d.cnt_buf_bda == 0ULL))) {
                can_hopper_fip = false; break;
            }
        }
    }
    static const bool kNoVsSortNanite = (sm_config().no_vs_sort);
    const bool nanite_vs_sort_ok = !B0.has_col_rt ||
        (((B0.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && (fine_dop == 1u || fine_dop == 4u));
    if (!kNoVsSortNanite && nanite_vs_sort_ok && K >= 4u) {
        bool already_sorted = true;
        if (can_hopper_fip) {
            uint64_t prev_k = dptrs[0]->vs_run_key;
            for (uint32_t i = 1u; i < K; ++i) {
                uint64_t cur_k = dptrs[i]->vs_run_key;
                if (cur_k < prev_k) { already_sorted = false; break; }
                prev_k = cur_k;
            }
        } else {
            already_sorted = false;
        }
        if (!already_sorted) {
            thread_local std::vector<const SmBatchedDraw*> ndp;
            thread_local std::vector<uint8_t> ndm;
            ndp.resize(K); ndm.resize(K);
            if (can_hopper_fip) {
                struct KeyIdx { uint64_t key; uint32_t idx; };
                thread_local std::vector<KeyIdx> ki;
                ki.resize(K);
                for (uint32_t i = 0; i < K; ++i) ki[i] = {dptrs[i]->vs_run_key, i};
                std::stable_sort(ki.begin(), ki.end(), [](const KeyIdx& a, const KeyIdx& b) { return a.key < b.key; });
                for (uint32_t i = 0; i < K; ++i) { uint32_t oi = ki[i].idx; ndp[i] = dptrs[oi]; ndm[i] = dmats[oi]; }
            } else {
                const uint8_t* pbase_wn = scb->batch_push_pool.empty() ? nullptr : scb->batch_push_pool.data();
                thread_local std::vector<uint32_t> perm;
                perm.resize(K);
                for (uint32_t i = 0; i < K; ++i) perm[i] = i;
                std::stable_sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t b) {
                    if (dptrs[a]->ind_prep_ds != dptrs[b]->ind_prep_ds)
                        return dptrs[a]->ind_prep_ds < dptrs[b]->ind_prep_ds;
                    return sm_vs_run_less(*dptrs[a], *dptrs[b], pbase_wn);
                });
                for (uint32_t i = 0; i < K; ++i) { ndp[i] = dptrs[perm[i]]; ndm[i] = dmats[perm[i]]; }
            }
            dptrs.swap(ndp); dmats.swap(ndm);
        }
    }

    if (g_sm_prof_en) {
        g_sm_prof.mega_batches.fetch_add(1, std::memory_order_relaxed);
        g_sm_prof.mega_draws_merged.fetch_add(K, std::memory_order_relaxed);
    }

    uint32_t bp_base   = sm_ring_alloc_range(dev, dev->rast.batch_meta_ring, K);
    uint32_t meta_base = sm_ring_alloc_range(dev, dev->rast.mega_meta_ring, K);
    uint32_t cv_cur = 0u, ts_cur = 0u;
    const bool can_idx_reuse = sm_idx_reuse_enabled(dev, B0.slot_id);
    bool any_idx_elig = false;
    uint32_t idx_elig_tris = 0u;
    bool any_mat_bl = false, any_mat_dyn_ubo = false, any_mat_push = false;
    for (uint32_t m = 0; m < M; ++m) {
        const SmPipeline* fp = mats[m]->fs_owner_pipe;
        if (fp) {
            if (fp->fs_bindless_ok) any_mat_bl = true;
            if (fp->fs_batched_dyn_ubo_ok) any_mat_dyn_ubo = true;
            if (fp->fs_batched_push_ok) any_mat_push = true;
        }
    }
    const bool has_push_pool = !scb->batch_push_pool.empty();
    // v2.0 Step 4.3 / Strike 5.9: Skip empty WC streams & hoist random vs_ubo_ptr patches!
    if (any_mat_bl || !scb->batch_mat_pool.empty()) {
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = *dptrs[i];
            const SmBindlessMatEntry* mp = sm_bd_mat_ptr(scb, d);
            if (!mp) continue;
            const SmPipeline* fp = mats[dmats[i]]->fs_owner_pipe;
            bool copy_fs_bl = (fp && fp->fs_bindless_ok);
            bool copy_vs_bl = (d.vs_owner_pipe && d.vs_owner_pipe->vs_bindless_ok);
            if (copy_vs_bl) memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), mp, sizeof(SmBindlessMatEntry));
            else if (copy_fs_bl) memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), mp, offsetof(SmBindlessMatEntry, vs_ubo_lo));
        }
    }
    if (any_mat_dyn_ubo) {
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = *dptrs[i];
            const SmPipeline* fp = mats[dmats[i]]->fs_owner_pipe;
            if (fp && fp->fs_batched_dyn_ubo_ok) dev->rast.batch_dyn_off_ptr[bp_base + i] = d.fs_dyn_ubo_byte_off;
        }
    }
    if (has_push_pool) {
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = *dptrs[i];
            if (d.push_size == 0u) continue;
            const SmPipeline* fp = mats[dmats[i]]->fs_owner_pipe;
            bool copy_push = (d.vs_owner_pipe && d.vs_owner_pipe->vs_batched_push_ok) || (any_mat_push && fp && fp->fs_batched_push_ok);
            if (copy_push) {
                if (const uint8_t* dp = sm_bd_push_ptr(scb, d))
                    memcpy((uint8_t*)dev->rast.batch_push_ptr + (size_t)(bp_base + i) * 128u, dp, std::min(d.push_size, 128u));
            }
        }
    }
    // Hoist random vs_ubo_ptr updates out of sequential WC mega_meta_ptr writes!
    {
        uint32_t cv_p = 0u;
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = *dptrs[i];
            uint32_t m = dmats[i];
            const bool need_vstride = (mats[m]->vert_stride_vec4 != common_stride) ||
                                      (d.vs_owner_pipe && d.vs_owner_pipe->vert_stride_vec4 != common_stride);
            if (need_vstride || (!any_ind && cv_p != d.clip_vert_base)) {
                auto* vup = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO));
                if (need_vstride) vup->vert_stride_vec4 = common_stride;
                if (!any_ind && cv_p != d.clip_vert_base) vup->clip_vert_base = cv_p;
            }
            if (!any_ind) cv_p += d.total_verts;
        }
    }
    for (uint32_t i = 0; i < K; ++i) {
        const auto& d = *dptrs[i];
        uint32_t m = dmats[i];
        uint32_t cv_b = any_ind ? 0u : cv_cur;
        uint32_t ts_b = any_ind ? 0u : ts_cur;
        if (!any_ind) { cv_cur += d.total_verts; ts_cur += d.total_tris; }
        SmMegaDrawMeta mm{};
        mm.ind_w_off = d.ind_w_off; mm.count_w_off = d.count_w_off; mm.draw_idx = d.draw_idx;
        mm.vs_ubo_slot = d.vs_slot; mm.indexed = d.indexed;
        mm.topo_code = (d.topo_code & 0xFFFFu) | ((m & 0x7Fu) << 16u);
        mm.bin_rflags = d.bin_rflags; mm.bin_rflags2 = d.bin_rflags2 | (is_discard ? SM_BIN_F2_NO_CURAST_BYPASS : 0u);
        mm.vp_x = d.vp.x; mm.vp_y = d.vp.y; mm.vp_w = d.vp.width; mm.vp_h = d.vp.height;
        mm.vp_min_d = d.vp.minDepth; mm.vp_max_d = d.vp.maxDepth;
        mm.sc_x0 = d.sc_x0; mm.sc_y0 = d.sc_y0; mm.sc_x1 = d.sc_x1; mm.sc_y1 = d.sc_y1;
        mm.dbias_const = d.dbias_const; mm.dbias_slope = d.dbias_slope; mm.dbias_clamp = d.dbias_clamp;
        mm.min_db = d.min_db; mm.max_db = d.max_db;
        mm.total_verts = d.total_verts; mm.total_tris = d.total_tris;
        mm.tris_per_inst = std::max(d.tris_per_inst, 1u); mm.verts_per_inst = std::max(d.verts_per_inst, 1u);
        mm.clip_vert_base = cv_b; mm.tri_setup_base = ts_b;
        mm.tri_prefix_end = ts_b + d.total_tris; mm.vert_prefix_end = cv_b + d.total_verts;
        mm.mat_meta_slot = bp_base + i;
        memcpy(dev->rast.mega_meta_ptr + (meta_base + i), &mm, sizeof(SmMegaDrawMeta));
    }
    if (dev->rast.mega_ind_bda_ptr) {
        uint64_t* bda_dst = dev->rast.mega_ind_bda_ptr + (size_t)meta_base * 2u;
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = *dptrs[i];
            bda_dst[(size_t)i * 2u + 0u] = d.ind_buf_bda;
            bda_dst[(size_t)i * 2u + 1u] = d.cnt_buf_bda;
        }
    }
    if (can_idx_reuse) {
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = *dptrs[i];
            bool d_elig = (d.indexed != 0u && d.idx_bda != 0ULL && d.idx_type_code != 0u &&
                           d.topo_code <= 2u && !(d.topo_code == 2u && d.idx_prim_restart) &&
                           (!d.vs_owner_pipe || (!d.vs_owner_pipe->vs_has_side_effects && d.vs_owner_pipe->bda_write_mode == 0u)));
            if (d_elig) { any_idx_elig = true; idx_elig_tris += d.total_tris; }
            SmMegaIdxMeta im{};
            im.idx_bda_lo = (uint32_t)(d.idx_bda & 0xFFFFFFFFULL); im.idx_bda_hi = (uint32_t)(d.idx_bda >> 32);
            im.idx_byte_off = d.idx_byte_off; im.first_index = d.idx_first;
            im.flags = ((uint32_t)d.idx_type_code & 3u) | (d.idx_prim_restart ? 4u : 0u) | (d_elig ? 8u : 0u);
            im.min_idx = d.idx_bda_epoch; im.span = d.idx_cache_gen; im.max_elem = d.idx_max_elem;
            memcpy(dev->rast.mega_idx_ptr + (meta_base + i), &im, sizeof(SmMegaIdxMeta));
        }
    }
    const bool use_mega_idx_reuse = can_idx_reuse && any_idx_elig && (any_ind || idx_elig_tris >= 128u);
    const uint32_t total_v = cv_cur, total_t = ts_cur;

    const bool per_layer_nanite = use_mode5_atest ? m5_vis_nan : false;
    const uint32_t num_lay_passes = (use_mode5_atest && m5_vis_nan) ? 2u : 1u;

    auto& J = st.rt_job;
    J = SmWaveRtJob{};
    J.mats.resize(M);
    static const bool kNoM5Split = (false);
    const bool m5_split = (use_mode5_atest && !kNoM5Split &&
                           (!m5_vis_nan || M <= (SM_NANITE_MAX_MATS / 2u)) &&
                           ((uint64_t)num_tiles * (1ULL + 2ULL * (uint64_t)M) <= (uint64_t)S.cap_active_tiles));
    const uint32_t topo_kdp = (use_mode5_atest && m5_vis_nan) ? 2u : 1u;
    const uint32_t nanite_topo_packed = (M & 0xFFu) | (per_layer_nanite ? ((topo_kdp & 0xFu) << 8u) : 0u);
    const uint32_t n_max_tpt = sm_slot_max_tris_per_tile(S, B0.tx, B0.ty);
    for (uint32_t m = 0; m < M; ++m) {
        const auto& Bm = *mats[m];
        auto& mr = J.mats[m];
        mr.fs_owner_pipe = Bm.fs_owner_pipe;
        mr.fs_ds = Bm.fs_ds;
        mr.fs_app_set_mask = Bm.fs_app_set_mask;
        for (uint32_t s = 0; s < 8u; ++s) {
            mr.fs_app_sets[s] = Bm.fs_app_sets[s];
            mr.fs_app_dyn_cnt[s] = Bm.fs_app_dyn_cnt[s];
            for (uint32_t k = 0; k < SmBatchedDraw::MAX_DYN; ++k) mr.fs_app_dyn_off[s][k] = Bm.fs_app_dyn_off[s][k];
        }
        mr.fs_push_size = std::min<uint32_t>(Bm.fs_push_size, (uint32_t)sizeof(mr.fs_push_data));
        if (mr.fs_push_size > 0u) memcpy(mr.fs_push_data, Bm.fs_push_data, mr.fs_push_size);
        if (use_mode5_atest) {
            SmFsParamsUBO fu0 = Bm.fs_ubo_cpu;
            fu0.vert_stride_vec4 = common_stride;
            fu0.batch_push_base  = bp_base;
            fu0.peel_in_base     = m5_split ? (num_tiles + m * (2u * num_tiles)) : ((m + 1u) * num_tiles);
            fu0.ws_cursor_idx    = 0u;
            fu0.extra_cfg        = (Bm.fs_extra_cfg & ~(SM_FS_SP_K_MASK | 32768u | 8388608u | 0x08000000u)) |
                                   (m5_vis_nan ? 0x08000000u : 0u);
            fu0.mat_filter_id    = 0x80000000u | (m & 0x7Fu);
            fu0.qv_vb0_lo        = (uint32_t)(S.tile_count_bda & 0xFFFFFFFFULL);
            fu0.qv_vb0_hi        = (uint32_t)(S.tile_count_bda >> 32);
            fu0.qv_vb1_lo        = (uint32_t)(S.tile_bins_bda & 0xFFFFFFFFULL);
            fu0.qv_vb1_hi        = (uint32_t)(S.tile_bins_bda >> 32);
            fu0.qv_vb0_stride    = n_max_tpt;
            fu0.qv_vb1_stride    = cap_tiles;
            fu0.qv_vcount        = B0.fine_rflags;
            memcpy((uint8_t*)dev->rast.fs_ubo_ptr + Bm.fs_slot * sizeof(SmFsParamsUBO), &fu0, sizeof(SmFsParamsUBO));
            mr.lay_slots[0] = Bm.fs_slot;
            if (m5_vis_nan) {
                uint32_t s_b = sm_ring_alloc_one(dev, dev->rast.draw_ring);
                SmFsParamsUBO fu1 = Bm.fs_ubo_cpu;
                fu1.vert_stride_vec4 = common_stride;
                fu1.batch_push_base  = bp_base;
                fu1.peel_in_base     = (1u + M + m) * num_tiles;
                fu1.ws_cursor_idx    = 0u;
                fu1.extra_cfg        = (Bm.fs_extra_cfg & ~(SM_FS_SP_K_MASK | 32768u | 8388608u | 0x08000000u)) | 2048u;
                fu1.mat_filter_id    = 0x80000000u | (m & 0x7Fu);
                memcpy((uint8_t*)dev->rast.fs_ubo_ptr + s_b * sizeof(SmFsParamsUBO), &fu1, sizeof(SmFsParamsUBO));
                mr.lay_slots[1] = s_b;
            }
        } else {
            auto* fup = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + Bm.fs_slot * sizeof(SmFsParamsUBO));
            if (Bm.fs_ubo_cpu.vert_stride_vec4 != common_stride) fup->vert_stride_vec4 = common_stride;
            fup->batch_push_base = bp_base;
            fup->peel_in_base = (m + 1u) * num_tiles;
            fup->ws_cursor_idx = 0u;
            fup->extra_cfg = (Bm.fs_extra_cfg & ~SM_FS_SP_K_MASK) | 2048u;
            fup->mat_filter_id = 0x80000000u | (m & 0x7Fu);
            mr.lay_slots[0] = Bm.fs_slot;
        }
    }

    auto same_vs_run = [&](const SmBatchedDraw& a, const SmBatchedDraw& b) -> bool { return sm_vs_run_same(a, b, scb->batch_push_pool.empty() ? nullptr : scb->batch_push_pool.data()); };
    uint32_t num_ws_vs_runs = 0u;
    st.vs_runs.clear();
    st.vs_runs.reserve(32);
    for (uint32_t i = 0; i < K; ) {
        uint32_t j = i + 1u;
        uint32_t rv = dptrs[i]->total_verts;
        while (j < K && same_vs_run(*dptrs[i], *dptrs[j])) { rv += dptrs[j]->total_verts; ++j; }
        uint32_t len = j - i;
        uint32_t ws_idx = 0xFFFFFFFFu;
        if ((any_ind || use_mega_idx_reuse || len >= 2u) && num_ws_vs_runs < SM_DC_WS_MEGA_VS_MAX) ws_idx = num_ws_vs_runs++;
        st.vs_runs.push_back({i, len, rv, ws_idx});
        i = j;
    }

    // Emit Stage 1A (FusedIP / IndPrep / Reset / IdxScan) WITHOUT trailing barrier!
    bool hopper_fip_done = false;
    bool used_xfer = false;
    if (can_hopper_fip && (any_ind || use_mega_idx_reuse)) {
        uint32_t fip_flags = (use_mega_idx_reuse ? 1u : 0u) | (any_ind ? 4u : 0u);
        hopper_fip_done = sm_hopper_try_fused_indprep_idxscan(
            scb, meta_base, K, B0.extra_v_base, B0.extra_t_base, cap_tiles, num_ws_vs_runs, nanite_topo_packed, fip_flags, B0.slot_id);
    }
    if (!hopper_fip_done) {
        if (any_ind) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
            for (uint32_t r0 = 0; r0 < K; ) {
                VkDescriptorSet run_ds = VK_NULL_HANDLE;
                uint32_t r1 = r0;
                while (r1 < K) {
                    VkDescriptorSet ds_i = dptrs[r1]->ind_prep_ds;
                    if (ds_i != VK_NULL_HANDLE) { if (!run_ds) run_ds = ds_i; else if (ds_i != run_ds) break; }
                    ++r1;
                }
                if (!run_ds) for (uint32_t q = 0; q < K; ++q) if (dptrs[q]->ind_prep_ds) { run_ds = dptrs[q]->ind_prep_ds; break; }
                if (r0 > 0u) emit_pure_compute_barrier(scb);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &run_ds, 0, nullptr);
                struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } ipc = {
                    meta_base, r1 - r0, cap_tiles, (r0 == 0u) ? K : 0u, (r0 == 0u) ? nanite_topo_packed : 0u, B0.extra_v_base, B0.extra_t_base,
                    0xFFFFFFFFu, r0, 0xFFFFFFFAu, (r0 == 0u) ? num_ws_vs_runs : 0u
                };
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
                dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
                r0 = r1;
            }
        } else if (S.direct_reset_ds) {
            struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } rpc = {
                meta_base, K, cap_tiles, 2u, nanite_topo_packed, total_v, total_t,
                0xFFFFFFFFu, 0u, 0xFFFFFFF9u, num_ws_vs_runs
            };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &S.direct_reset_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
            dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
        } else {
            uint32_t n_d2m = (K + 3u) >> 2u;
            uint32_t d2m_words[512];
            memset(d2m_words, 0, n_d2m * 4u);
            for (uint32_t i = 0; i < K; ++i) d2m_words[i >> 2u] |= ((uint32_t)dmats[i] << ((i & 3u) * 8u));
            uint32_t mdisp_init[SM_NANITE_MAX_MATS * 4u];
            for (uint32_t m = 0; m < M; ++m) { mdisp_init[m*4+0]=0u; mdisp_init[m*4+1]=1u; mdisp_init[m*4+2]=1u; mdisp_init[m*4+3]=0u; }
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)5120u * 4u, M * 16u, mdisp_init);
            if (per_layer_nanite) {
                for (uint32_t lay = 1u; lay < topo_kdp; ++lay)
                    dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(SM_DC_NANITE_LAY_BASE + (lay - 1u) * SM_DC_NANITE_LAY_STRIDE) * 4u, M * 16u, mdisp_init);
            }
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)5632u * 4u, n_d2m * 4u, d2m_words);
            static const uint32_t kZeroMeta[2] = {0u, 0u};
            static const uint32_t kZeroActiveAndBatch[8] = {0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.tile_count_buf, (VkDeviceSize)cap_tiles * 4, 8, kZeroMeta);
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, 32, 32, kZeroActiveAndBatch);
            uint32_t ws_init[32] = {0u};
            ws_init[SM_DC_MEGA_TOTAL_TRIS - SM_DC_WS_BASE] = total_t;
            ws_init[SM_DC_MEGA_TOTAL_VERTS - SM_DC_WS_BASE] = total_v;
            ws_init[SM_DC_PERS_TILE_IND - SM_DC_WS_BASE + 1u] = 1u;
            ws_init[SM_DC_PERS_TILE_IND - SM_DC_WS_BASE + 2u] = 1u;
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_BASE * 4u, 128u, ws_init);
            if (num_ws_vs_runs > 0u) {
                static const uint32_t kZeroVsCurs[SM_DC_WS_MEGA_VS_MAX] = {0u};
                dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_MEGA_VS_BASE * 4u, num_ws_vs_runs * 4u, kZeroVsCurs);
            }
            sm_cb_mark_xfer(scb);
            used_xfer = true;
        }
        if (use_mega_idx_reuse) {
            if (used_xfer) { emit_compute_barrier(scb); used_xfer = false; }
            else emit_pure_compute_barrier(scb);
            uint32_t scan_wgs = std::clamp<uint32_t>((K + 3u) / 4u, 1u, max_pers_wgs);
            SmIdxScanPC spc = { 1u, meta_base, K, scan_wgs, B0.extra_v_base, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pl, 0, 1, &S.idx_scan_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.idx_scan_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
            dev->fn.CmdDispatch(scb->real_cb, scan_wgs, 1, 1);
        }
    }

    st.is_nanite = true;
    st.any_ind = any_ind;
    st.use_mega_idx_reuse = use_mega_idx_reuse;
    st.need_mat_slots = true;
    st.used_xfer = used_xfer;
    bool any_se_fs = false;
    for (auto* bp : mats) {
        if (bp && bp->fs_owner_pipe && bp->fs_owner_pipe->fs_sem.has_side_effects()) { any_se_fs = true; break; }
    }
    st.can_defer_rt = !any_se_fs;
    st.slot_id = B0.slot_id;
    st.meta_base = meta_base;
    st.bp_base = bp_base;
    st.K = K;
    st.dptrs = std::move(dptrs);

    const auto& d0 = *st.dptrs[0];
    bool uni_state = true;
    bool nanite_uber_ok = !is_discard;
    bool nanite_dpx_bin_ok = true;
    for (uint32_t i = 0; i < K; ++i) {
        const auto& di = *st.dptrs[i];
        if (i > 0u && uni_state) {
            if (di.bin_rflags != d0.bin_rflags || di.bin_rflags2 != d0.bin_rflags2 ||
                di.sc_x0 != d0.sc_x0 || di.sc_y0 != d0.sc_y0 || di.sc_x1 != d0.sc_x1 || di.sc_y1 != d0.sc_y1 ||
                di.vp.x != d0.vp.x || di.vp.y != d0.vp.y || di.vp.width != d0.vp.width || di.vp.height != d0.vp.height ||
                di.vp.minDepth != d0.vp.minDepth || di.vp.maxDepth != d0.vp.maxDepth ||
                di.dbias_const != d0.dbias_const || di.dbias_slope != d0.dbias_slope || di.dbias_clamp != d0.dbias_clamp ||
                di.min_db != d0.min_db || di.max_db != d0.max_db) uni_state = false;
        }
        uint32_t topo = (di.bin_rflags >> 8u) & 7u;
        if (nanite_dpx_bin_ok && (topo > 2u || (di.bin_rflags & (65536u | 131072u)) != 0u ||
                                  (di.bin_rflags & 1572864u) == 1572864u ||
                                  (di.bin_rflags2 & (8u | 16u | 131072u | 262144u | SM_BIN_F2_LAYER_FROM_ATTR)) != 0u)) nanite_dpx_bin_ok = false;
        if (nanite_uber_ok && (topo > 2u || (di.bin_rflags & (65536u | 131072u)) != 0u ||
                               (di.bin_rflags & 1572864u) == 1572864u ||
                               ((di.bin_rflags2 >> 5u) & 0xFu) != 0u || ((di.bin_rflags2 >> 19u) & 7u) != 0u ||
                               (di.bin_rflags2 & (131072u | SM_BIN_F2_LAYER_FROM_ATTR)) != 0u)) nanite_uber_ok = false;
    }
    J.is_nanite = true;
    J.is_indirect = any_ind;
    J.is_discard = is_discard;
    J.use_mega_idx_reuse = use_mega_idx_reuse;
    J.can_fuse_dep = false;
    J.do_hiz = B0.eff_dwrite && B0.can_use_hiz;
    J.eff_dwrite = B0.eff_dwrite;
    J.can_use_hiz = B0.can_use_hiz;
    J.has_fs = true;
    J.dpx_bin_ok = nanite_dpx_bin_ok;
    J.uber_ok = nanite_uber_ok;
    J.slot_id = B0.slot_id;
    J.meta_base = meta_base;
    J.K = K;
    J.M = M;
    J.total_tris = total_t;
    J.vert_stride_vec4 = common_stride;
    J.W = B0.W; J.H = B0.H; J.tx = B0.tx; J.ty = B0.ty; J.cap_tiles = cap_tiles;
    J.extra_v_base = B0.extra_v_base; J.extra_t_base = B0.extra_t_base;
    J.b_fl  = uni_state ? d0.bin_rflags : B0.fine_rflags;
    J.b_fl2 = (uni_state ? (d0.bin_rflags2 | 65536u) : 0u) | 32768u |
              (is_discard ? 4u : 0u) | (use_mode5_atest ? 8192u : 0u) | (use_mega_idx_reuse ? 4194304u : 0u);
    J.fine_rflags = B0.fine_rflags;
    J.fine_rflags2 = B0.fine_rflags2;
    J.fine_pm = use_mode5_atest ? 7u : 0u;
    J.kDP = 1u;
    J.mode5_atest = use_mode5_atest;
    J.mode5_vis   = use_mode5_atest && m5_vis_nan;
    J.m5_split_tiles = m5_split;
    J.num_lay_passes = num_lay_passes;
    J.min_db = B0.min_db; J.max_db = B0.max_db;
    J.vp0 = d0.vp;
    J.sc_x0 = d0.sc_x0; J.sc_y0 = d0.sc_y0; J.sc_x1 = d0.sc_x1; J.sc_y1 = d0.sc_y1;
    J.dbias_const = d0.dbias_const; J.dbias_slope = d0.dbias_slope; J.dbias_clamp = d0.dbias_clamp; J.line_width = d0.line_width;
    J.d0_min_db = d0.min_db; J.d0_max_db = d0.max_db;
    J.bin_ds = B0.bin_ds; J.fine_ds = B0.fine_ds; J.dep_ds = B0.dep_ds; J.hiz_ds = B0.hiz_ds;
    J.dep_img = B0.dep_img;
    for (uint32_t r = 0; r < SM_MAX_MRT; ++r) J.col_imgs[r] = B0.col_imgs[r];
    if (max_x > min_x && max_y > min_y) {
        J.tx0 = (int16_t)(std::max(0, min_x) >> 4);
        J.ty0 = (int16_t)(std::max(0, min_y) >> 4);
        J.tx1 = (int16_t)((max_x + 15) >> 4);
        J.ty1 = (int16_t)((max_y + 15) >> 4);
    } else {
        J.tx0 = 0; J.ty0 = 0; J.tx1 = (int16_t)B0.tx; J.ty1 = (int16_t)B0.ty;
    }
    sm_wave_collect_job_fs_read_bufs(dev, J, fs_buf_refs);
    scb->comp_state_dirty = true;
    return true;
}


void sm_batch_emit_occ_direct(SmBatchRasterCtx& ctx) {
    SmCommandBuffer* scb = ctx.scb;
    SmCommandBuffer* sub_cb = ctx.sub_cb;
    SmDevice* dev = ctx.dev;
    SmDrawBatch& B = *ctx.B;
    SmRasterSlot& S = *ctx.S;
    const uint32_t K = ctx.K;
    const uint32_t cap_tiles = ctx.cap_tiles;
    const uint32_t b_max_tpt = ctx.b_max_tpt;
    const bool pers_fine = ctx.pers_fine;
    const VkDeviceSize pers_tile_ind_off = ctx.pers_tile_ind_off;
    auto ensure_m_ind_bar = [&]() { ctx.ensure_m_ind_bar(); };
        // Opt 15.2 + Opt 19.1b: Multi-Query Direct Occlusion Count (peel_mode==7, 0 vis_px, 0 FS, 0 HiZ!)
        // Single-query batches accumulate into s_cta_occ (1 atomic/CTA); multi-query batches (K<=512) accumulate into
        // s_m7_tmp[0..K-1] (0 extra SMEM; unused in mode 7) and flush once per persistent CTA (78*K atomics vs millions).
        bool occ_single_q = (K >= 1u);
        const uint32_t q0 = (K >= 1u) ? B.draws[0].occ_query_idx : 0u;
        for (uint32_t i = 1u; i < K && occ_single_q; ++i)
            if (B.draws[i].occ_query_idx != q0) occ_single_q = false;
        const bool occ_multi_q = (!occ_single_q && K >= 2u && K <= 512u);
        if (scb->barriers.xfer_for(smrast::icd::kStageCompute)) emit_xfer_to_compute_barrier(scb);
        uint32_t ws_f2 = sm_fine_ws_flags2(pers_fine, SM_DC_WS_FINE_0, SM_DC_WS_BASE);
        uint32_t occ_f2 = occ_single_q
            ? SM_FINE_F2_RO_PAINTER_OCC_ONE
            : (occ_multi_q ? (SM_FINE_F2_OCC_MULTI_Q | ((K & 0x3FFu) << SM_FINE_F2_OCC_NQ_SHIFT)) : 0u);
        SmFinePC fpc = { B.W, B.H, B.tx, b_max_tpt, B.fine_rflags | (ctx.occ_small_coop ? SM_RFLAG_SMALL_TRI_DIRECT : 0u), B.ty,
                         7u, 0u, B.min_db, B.max_db,
                         (B.fine_rflags2 & ~SM_FINE_F2_OCC_FIELD_MASK) | ws_f2 | occ_f2, cap_tiles,
                         B.stn_front_cfg, B.stn_back_cfg, B.stn_refs, B.eff_stest ? 1u : 0u };
        {
            const bool use_occ_fine = (dev->rast.occ_fine_pipe != VK_NULL_HANDLE && !B.eff_stest &&
                                       (B.fine_rflags & (262144u | 0x10000000u)) == 0u && (B.fine_rflags2 & 1u) == 0u);
            SmXrayGpuScope _xg_fn(sub_cb, 7, "  -> Occ.Fine(K=%u st=%d)", K, (int)B.eff_stest);
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, use_occ_fine ? dev->rast.occ_fine_pipe : dev->rast.fine_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B.fine_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
            if ((occ_single_q || occ_multi_q) && pers_fine) {
                uint32_t occ_mult = use_occ_fine ? 4u : 2u;
                uint32_t occ_wgs = std::min<uint32_t>(sm_get_effective_sm_count(dev) * occ_mult,
                                                      std::max<uint32_t>(1u, B.tx * B.ty));
                dev->fn.CmdDispatch(scb->real_cb, occ_wgs, 1, 1);
            } else {
                ensure_m_ind_bar();
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
            }
        }
        sm_cb_mark_comp(scb);
        scb->comp_state_dirty = true;
        B.active = false;
        B.is_occ_direct = false;
        B.occ_qp = nullptr;
        B.draws.clear();
        B.accum_verts = 0;
        B.accum_tris = 0;
        return;
}

void sm_batch_emit_blend_peel(SmBatchRasterCtx& ctx) {
    SmCommandBuffer* scb = ctx.scb;
    SmCommandBuffer* sub_cb = ctx.sub_cb;
    SmDevice* dev = ctx.dev;
    SmDrawBatch& B = *ctx.B;
    SmRasterSlot& S = *ctx.S;
    const uint32_t K = ctx.K;
    const uint32_t cap_tiles = ctx.cap_tiles;
    const uint32_t b_max_tpt = ctx.b_max_tpt;
    const uint32_t bp_base = ctx.bp_base;
    const bool is_single_small = ctx.is_single_small;
    const bool need_mat_slots = ctx.need_mat_slots;
    auto ensure_m_ind_bar = [&]() { ctx.ensure_m_ind_bar(); };
    auto bind_batch_fs = [&](uint32_t s, bool p, VkPipeline ov = VK_NULL_HANDLE) { ctx.bind_batch_fs(s, p, ov); };
    (void)K;
        // --- v2.0 Tile-SRAM Fused Raster + Inline FS (SM_FS_MODE == 4) for Homogeneous Alpha-Blend! ---
        //   0 Fine dispatch, 0 Fine->FS barrier, 0 vis_px traffic, UNLIMITED exact layers (<=2048/tile via SMEM Bitonic sort)!
        const bool can_fused_m4 = (dev->has_bda && !is_single_small &&
                                   (!B.eff_stest || (B.dep_img != nullptr && B.dep_img->stencil_buf != VK_NULL_HANDLE)) &&
                                   (B.fs_owner_pipe->fs_fused_blend_ok || B.fs_owner_pipe->fs_fused_depth_ok) &&
                                   S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL);
        const uint32_t b_m4_vm = sm_m4_var_mask(B.eff_stest, (B.dep_img != nullptr && B.dep_img->stencil_buf != VK_NULL_HANDLE),
                                                B.eff_dwrite, B.eff_dtest,
                                                ((B.fine_rflags & SM_RFLAG_DEPTH_BOUNDS_EN) != 0u) || ((B.fs_ubo_cpu.extra_cfg & 512u) != 0u),
                                                B.dep_img != nullptr, B.fs_ubo_cpu.extra_cfg,
                                                (B.fs_ubo_cpu.extra_cfg2 & 256u) != 0u);
        VkPipeline m4_pipe = can_fused_m4 ? sm_get_fs_m4_pipe(dev, B.fs_owner_pipe, b_m4_vm, false) : VK_NULL_HANDLE;
        if (m4_pipe != VK_NULL_HANDLE && m4_pipe != B.fs_owner_pipe->fs_comp_pipe) {
            auto* fup = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO));
            if (need_mat_slots) fup->batch_push_base = bp_base;
            fup->vert_stride_vec4 = B.vert_stride_vec4;
            fup->peel_in_base  = 0u;
            fup->ws_cursor_idx = 0u;
            fup->mat_filter_id = 0u;
            fup->extra_cfg     = (B.fs_ubo_cpu.extra_cfg & ~8388608u) | 32768u;
            if (B.eff_stest && ((B.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u)) {
                fup->stencil_enable = (B.fs_ubo_cpu.stencil_enable & ~0x74u) | 4u | ((sm_rflag_depth_op(B.fine_rflags)) << 4u);
            }
            fup->qv_vb0_lo     = (uint32_t)(S.tile_count_bda & 0xFFFFFFFFULL);
            fup->qv_vb0_hi     = (uint32_t)(S.tile_count_bda >> 32);
            fup->qv_vb1_lo     = (uint32_t)(S.tile_bins_bda & 0xFFFFFFFFULL);
            fup->qv_vb1_hi     = (uint32_t)(S.tile_bins_bda >> 32);
            fup->qv_vb0_stride = b_max_tpt;
            fup->qv_vb1_stride = cap_tiles;
            fup->qv_vcount     = B.fine_rflags;
            fup->qv_fvert      = B.ty;
            fup->qv_finst      = B.fine_rflags2;
            ensure_m_ind_bar();
            {
                auto* _fp4 = B.fs_owner_pipe;
                uint32_t _bm = 0u, _br = 0u;
                for (uint32_t _r = 0u; _r < SM_MAX_MRT; ++_r) {
                    if (_fp4->blend_enable[_r] && (_fp4->color_write_mask[_r] & 0xFu)) {
                        if (_bm == 0u) _br = _r;
                        _bm |= (1u << _r);
                    }
                }
                SmXrayGpuScope _xg_m4(sub_cb, 7, "  -> M.M4(tris=%u p=#%u bm=%x bl=%u/%u/%u/%u/%u/%u wm=%x d=%d)",
                    B.accum_tris, _fp4->seq_id, _bm,
                    (unsigned)_fp4->src_color_blend[_br], (unsigned)_fp4->dst_color_blend[_br], (unsigned)_fp4->color_blend_op[_br],
                    (unsigned)_fp4->src_alpha_blend[_br], (unsigned)_fp4->dst_alpha_blend[_br], (unsigned)_fp4->alpha_blend_op[_br],
                    (unsigned)_fp4->color_write_mask[_br], (int)_fp4->fs_has_discard);
                bind_batch_fs(B.fs_slot, false, m4_pipe);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
            }
            if (B.eff_dwrite && B.can_use_hiz) emit_pure_compute_barrier(scb);
        } else {
            fprintf(stderr, "[SmRast ERROR] Mode-4 untruncated shader unavailable for batched blend draw (pipe=#%u tris=%u bda=%d is_ss=%d stest=%d dep=%d stnbuf=%d fok=%d/%d tbda=%d/%d m4p=%p m4_eq_base=%d)\n",
                    B.fs_owner_pipe ? B.fs_owner_pipe->seq_id : 0u, B.accum_tris, (int)dev->has_bda,
                    (int)is_single_small, (int)B.eff_stest, (int)(B.dep_img != nullptr),
                    (int)(B.dep_img && B.dep_img->stencil_buf != VK_NULL_HANDLE),
                    (int)(B.fs_owner_pipe && B.fs_owner_pipe->fs_fused_blend_ok),
                    (int)(B.fs_owner_pipe && B.fs_owner_pipe->fs_fused_depth_ok),
                    (int)(S.tile_count_bda != 0ULL), (int)(S.tile_bins_bda != 0ULL),
                    (void*)m4_pipe, (int)(m4_pipe != VK_NULL_HANDLE && B.fs_owner_pipe && m4_pipe == B.fs_owner_pipe->fs_comp_pipe));
            sm_record_dropped_draw(dev, "batched_blend_mode4_unavailable");
        }
}

void sm_batch_emit_discard_peel(SmBatchRasterCtx& ctx) {
    SmCommandBuffer* scb = ctx.scb;
    SmCommandBuffer* sub_cb = ctx.sub_cb;
    SmDevice* dev = ctx.dev;
    SmDrawBatch& B = *ctx.B;
    SmRasterSlot& S = *ctx.S;
    const SmBatchPlanDecision& plan = *ctx.plan;
    const uint32_t K = ctx.K;
    const uint32_t cap_tiles = ctx.cap_tiles;
    const uint32_t b_max_tpt = ctx.b_max_tpt;
    const uint32_t bp_base = ctx.bp_base;
    const VkDeviceSize pers_tile_ind_off = ctx.pers_tile_ind_off;
    const bool pers_dh = ctx.pers_dh;
    const bool is_single_small = ctx.is_single_small;
    const bool b_is_msaa = ctx.b_is_msaa;
    const bool batch_compact_stn = ctx.batch_compact_stn;
    const bool need_mat_slots = ctx.need_mat_slots;
    bool& fused_dep_hiz_done = ctx.fused_dep_hiz_done;
    auto ensure_m_ind_bar = [&]() { ctx.ensure_m_ind_bar(); };
    auto bind_batch_fs = [&](uint32_t s, bool p, VkPipeline ov = VK_NULL_HANDLE) { ctx.bind_batch_fs(s, p, ov); };
    (void)K;
        // --- Wave 2A: SM_FS_MODE == 5 Tile-SRAM Commutative Inline Alpha-Test (non-wave direct path) ---
        const uint64_t vis_cap_px = S.vis_cap_px ? S.vis_cap_px : ((uint64_t)S.cur_w * (uint64_t)S.cur_h);
        const int b_stn_wo = sm_stn_writeonly_mode(B.eff_stest, B.stn_front_cfg, B.stn_back_cfg);
        const bool b_m5_dop_ok = plan.m5_dop_ok;
        const bool b_m5_vis = B.has_col_rt;
        const bool b_m5_ro_d = (!B.eff_dwrite && b_m5_vis && !B.is_blend_peel);
        const bool b_m5_stn_ok = b_m5_ro_d ? sm_stn_ro_depth_ok(B.eff_stest, B.stn_front_cfg, B.stn_back_cfg)
                                           : (b_m5_vis ? (b_stn_wo == 0 || b_stn_wo == 1) : (b_stn_wo == 0));
        const bool can_b_m5 = (sm_mode5_enabled() && dev->has_bda && !is_single_small && !b_is_msaa &&
                               !batch_compact_stn && (B.eff_dwrite || b_m5_ro_d) && b_m5_dop_ok &&
                               (B.fs_extra_cfg & 1024u) == 0u &&
                               S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL &&
                               B.fs_owner_pipe->fs_mode5_atest_ok && !B.fs_owner_pipe->fs_writes_depth &&
                               !B.fs_owner_pipe->fs_sem.has_side_effects() &&
                               b_m5_stn_ok && (!b_m5_vis || ((uint64_t)B.W * (uint64_t)B.H <= vis_cap_px)));
        VkPipeline b_m5_pipe = can_b_m5 ? sm_get_fs_mode_pipe(dev, B.fs_owner_pipe, 5u, false) : VK_NULL_HANDLE;
        if (b_m5_pipe != VK_NULL_HANDLE && b_m5_pipe != B.fs_owner_pipe->fs_comp_pipe) {
            SmFsParamsUBO fu0 = B.fs_ubo_cpu;
            fu0.vert_stride_vec4 = B.vert_stride_vec4;
            if (need_mat_slots) fu0.batch_push_base = bp_base;
            fu0.peel_in_base  = 0u;
            fu0.ws_cursor_idx = 0u;
            fu0.mat_filter_id = 0u;
            fu0.extra_cfg     = (B.fs_extra_cfg & ~((7u << 12u) | 32768u | 8388608u | 0x08000000u)) |
                                (b_m5_vis ? 0x08000000u : 0u) | (b_m5_ro_d ? 8388608u : 0u);
            fu0.qv_vb0_lo     = (uint32_t)(S.tile_count_bda & 0xFFFFFFFFULL);
            fu0.qv_vb0_hi     = (uint32_t)(S.tile_count_bda >> 32);
            fu0.qv_vb1_lo     = (uint32_t)(S.tile_bins_bda & 0xFFFFFFFFULL);
            fu0.qv_vb1_hi     = (uint32_t)(S.tile_bins_bda >> 32);
            fu0.qv_vb0_stride = b_max_tpt;
            fu0.qv_vb1_stride = cap_tiles;
            fu0.qv_vcount     = B.fine_rflags;
            memcpy((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO), &fu0, sizeof(SmFsParamsUBO));
            ensure_m_ind_bar();
            {
                SmXrayGpuScope _xg_m5(sub_cb, 7, "  -> M.M5(vis=%d)", (int)b_m5_vis);
                bind_batch_fs(B.fs_slot, false, b_m5_pipe);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
            }
            if (b_m5_vis) {
                emit_pure_compute_barrier(scb);
                uint32_t s_b = sm_ring_alloc_one(dev, dev->rast.draw_ring);
                SmFsParamsUBO fu1 = B.fs_ubo_cpu;
                fu1.vert_stride_vec4 = B.vert_stride_vec4;
                if (need_mat_slots) fu1.batch_push_base = bp_base;
                fu1.peel_in_base  = 0u;
                fu1.ws_cursor_idx = 0u;
                fu1.mat_filter_id = 0u;
                fu1.extra_cfg     = (B.fs_extra_cfg & ~((7u << 12u) | 32768u | 8388608u | 0x08000000u | 2048u));
                memcpy((uint8_t*)dev->rast.fs_ubo_ptr + s_b * sizeof(SmFsParamsUBO), &fu1, sizeof(SmFsParamsUBO));
                bind_batch_fs(s_b, false);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
            }
            emit_pure_compute_barrier(scb);
            {
                const bool m5_do_hiz = (B.eff_dwrite && B.can_use_hiz);
                bool cleared_m5_ptx = (!m5_do_hiz) && sm_hopper_try_clear_active_tiles(
                    scb, S.tile_count_bda, S.active_tiles_bda, S.ind_disp_bda,
                    cap_tiles, (B.fine_rflags & SM_RFLAG_DIRECT_2D) != 0u ? 1u : 0u, B.tx * B.ty);
                if (!cleared_m5_ptx) {
                    const uint32_t ws_f2 = pers_dh ? (4u | ((SM_DC_WS_PEEL_CLEAN - SM_DC_WS_BASE) << 3u)) : 0u;
                    SmFinePC clrpc = { B.W, B.H, B.tx, b_max_tpt, B.fine_rflags, B.ty,
                                       9u, 0u, B.min_db, B.max_db, (m5_do_hiz ? 4096u : 0u) | ws_f2, cap_tiles };
                    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B.fine_ds, 0, nullptr);
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(clrpc), &clrpc);
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_dh ? pers_tile_ind_off : 32u);
                }
                if (m5_do_hiz && B.dep_img) B.dep_img->hiz_has_occluders = true;
                fused_dep_hiz_done = true;
            }
        } else {
            const uint32_t d_m4_vm = sm_m4_var_mask(B.eff_stest, (B.dep_img != nullptr && B.dep_img->stencil_buf != VK_NULL_HANDLE),
                                                    B.eff_dwrite, B.eff_dtest,
                                                    ((B.fine_rflags & SM_RFLAG_DEPTH_BOUNDS_EN) != 0u) || ((B.fs_ubo_cpu.extra_cfg & 512u) != 0u),
                                                    B.dep_img != nullptr, B.fs_ubo_cpu.extra_cfg,
                                                    (B.fs_ubo_cpu.extra_cfg2 & 256u) != 0u);
            VkPipeline m4_pipe = (dev->has_bda && S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL)
                                 ? sm_get_fs_m4_pipe(dev, B.fs_owner_pipe, d_m4_vm, false) : VK_NULL_HANDLE;
            if (m4_pipe != VK_NULL_HANDLE && m4_pipe != B.fs_owner_pipe->fs_comp_pipe) {
                auto* fup = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO));
                if (need_mat_slots) fup->batch_push_base = bp_base;
                fup->vert_stride_vec4 = B.vert_stride_vec4;
                fup->peel_in_base  = 0u;
                fup->ws_cursor_idx = 0u;
                fup->mat_filter_id = 0u;
                fup->extra_cfg     = (B.fs_ubo_cpu.extra_cfg & ~(SM_FS_SP_K_MASK | 32768u | 8388608u));
                if (B.eff_stest && ((B.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u)) {
                    fup->stencil_enable = (B.fs_ubo_cpu.stencil_enable & ~0x74u) | 4u | ((sm_rflag_depth_op(B.fine_rflags)) << 4u);
                }
                fup->qv_vb0_lo     = (uint32_t)(S.tile_count_bda & 0xFFFFFFFFULL);
                fup->qv_vb0_hi     = (uint32_t)(S.tile_count_bda >> 32);
                fup->qv_vb1_lo     = (uint32_t)(S.tile_bins_bda & 0xFFFFFFFFULL);
                fup->qv_vb1_hi     = (uint32_t)(S.tile_bins_bda >> 32);
                fup->qv_vb0_stride = b_max_tpt;
                fup->qv_vb1_stride = cap_tiles;
                fup->qv_vcount     = B.fine_rflags;
                fup->qv_fvert      = B.ty;
                fup->qv_finst      = B.fine_rflags2;
                ensure_m_ind_bar();
                {
                    SmXrayGpuScope _xg_m4d(sub_cb, 7, "  -> M.M4Disc(tris=%u p=#%u)", B.accum_tris, B.fs_owner_pipe->seq_id);
                    bind_batch_fs(B.fs_slot, false, m4_pipe);
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
                }
                if (B.eff_dwrite && B.can_use_hiz) emit_pure_compute_barrier(scb);
            } else {
                fprintf(stderr, "[SmRast ERROR] Mode-4 untruncated shader unavailable for batched discard draw (pipe=#%u dw=%d st=%d bda=%d)\n",
                        B.fs_owner_pipe->seq_id, (int)B.eff_dwrite, (int)B.eff_stest, (int)dev->has_bda);
                sm_record_dropped_draw(dev, "batched_discard_mode4_unavailable");
            }
        }
}

void sm_batch_emit_standard_fine_fs(SmBatchRasterCtx& ctx) {
    SmCommandBuffer* scb = ctx.scb;
    SmCommandBuffer* sub_cb = ctx.sub_cb;
    SmDevice* dev = ctx.dev;
    SmDrawBatch& B = *ctx.B;
    SmRasterSlot& S = *ctx.S;
    const uint32_t K = ctx.K;
    const uint32_t cap_tiles = ctx.cap_tiles;
    const uint32_t tile_wgs = ctx.tile_wgs;
    const uint32_t b_max_tpt = ctx.b_max_tpt;
    const uint32_t b_stn_fl = ctx.b_stn_fl;
    const uint32_t fuse_bits = ctx.fuse_bits;
    const VkDeviceSize pers_tile_ind_off = ctx.pers_tile_ind_off;
    const uint64_t dep_bda = ctx.dep_bda;
    const uint64_t hiz_bda = ctx.hiz_bda;
    const bool pers_fine = ctx.pers_fine;
    const bool pers_fs = ctx.pers_fs;
    const bool pers_dh = ctx.pers_dh;
    const bool is_single_small = ctx.is_single_small;
    const bool b_is_msaa = ctx.b_is_msaa;
    const bool has_fs = ctx.has_fs;
    const bool batch_compact_stn = ctx.batch_compact_stn;
    const bool can_fuse_dep = ctx.can_fuse_dep;
    const bool m_bin_direct_depth = ctx.m_bin_direct_depth;
    const bool hopper_uber_mega_done = ctx.hopper_uber_mega_done;
    const bool hopper_cluster_done = ctx.hopper_cluster_done;
    bool& m_ind_bar_done = ctx.m_ind_bar_done;
    bool& fused_dep_hiz_done = ctx.fused_dep_hiz_done;
    auto ensure_m_ind_bar = [&]() { ctx.ensure_m_ind_bar(); };
    auto bind_batch_fs = [&](uint32_t s, bool p, VkPipeline ov = VK_NULL_HANDLE) { ctx.bind_batch_fs(s, p, ov); };
        // --- PASS 3: ONE single GPU-Driven Capped Persistent Fine Rasterizer (+ Fused DepthOnly+HiZ when depth-only!) ---
        if (!hopper_uber_mega_done && !hopper_cluster_done) {
            uint32_t fine_ws_f2 = sm_fine_ws_flags2(pers_fine, SM_DC_WS_FINE_0, SM_DC_WS_BASE);
            uint32_t m_zvis_bit = (m_bin_direct_depth && can_fuse_dep) ? 0x08000000u : 0u;
            SmFinePC fpc = { B.W, B.H, B.tx, b_max_tpt,
                             B.fine_rflags | (is_single_small ? SM_RFLAG_SMALL_TRI_DIRECT : 0u), B.ty,
                             0u, 0u, B.min_db, B.max_db, B.fine_rflags2 | fine_ws_f2 | fuse_bits | m_zvis_bit, cap_tiles,
                             B.stn_front_cfg, B.stn_back_cfg, B.stn_refs, b_stn_fl };
            SmXrayGpuScope _xg_fn(sub_cb, 7, "  -> M.Fine(fuse=%d hasFS=%d)", (int)can_fuse_dep, (int)has_fs);
            bool b_painter_only = sm_fine_is_painter_only(fpc.flags, fpc.flags2);
            bool m_hopper_fine_ok = false;
            uint64_t b_stn_bda = B.dep_img ? B.dep_img->stencil_bda : 0ULL;
            if (!b_is_msaa && b_stn_fl == 0u && b_painter_only && !can_fuse_dep && !is_single_small && B.tx * B.ty <= 64u) {
                m_hopper_fine_ok = sm_hopper_try_painter_subtile_fine(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, dep_bda, B.W, B.H, B.tx, B.ty, b_max_tpt,
                    fpc.flags, fpc.flags2, B.min_db, B.max_db, cap_tiles, S.sync_bda);
            }
            if (!b_is_msaa && !m_hopper_fine_ok) {
                m_hopper_fine_ok = !sm_needs_unorm_depth_eq(fpc.flags, fpc.flags2) && sm_hopper_try_fine_v17(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, dep_bda, S.active_tiles_bda, hiz_bda, S.ind_disp_bda, b_stn_bda,
                    B.W, B.H, B.tx, B.ty, b_max_tpt,
                    fpc.flags, fpc.flags2, B.min_db, B.max_db, cap_tiles,
                    fpc.stn_front_cfg, fpc.stn_back_cfg, fpc.stn_refs, fpc.stn_flags, tile_wgs);
            }
            if (!b_is_msaa && !m_hopper_fine_ok && b_stn_fl == 0u && !b_painter_only && !is_single_small && !sm_needs_unorm_depth_eq(fpc.flags, fpc.flags2)) {
                m_hopper_fine_ok = sm_hopper_try_fine(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, dep_bda, S.active_tiles_bda, hiz_bda, S.ind_disp_bda,
                    B.W, B.H, B.tx, B.ty, b_max_tpt,
                    fpc.flags, fpc.flags2 & ~SM_FINE_F2_ZVIS_ONLY, B.min_db, B.max_db, cap_tiles, tile_wgs);
            }
            if (!m_hopper_fine_ok) {
                ensure_m_ind_bar();
                fpc.flags2 &= ~SM_FINE_F2_ZVIS_ONLY;
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B.fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
            }
        }
        if (can_fuse_dep) {
            fused_dep_hiz_done = true;
            if (B.can_use_hiz && B.dep_img) B.dep_img->hiz_has_occluders = true;
        } else {
            if (hopper_uber_mega_done || batch_compact_stn || (has_fs && !hopper_cluster_done && !pers_fs && !m_ind_bar_done)) {
                emit_bin_to_indirect_barrier(scb);
                m_ind_bar_done = true;
            } else if (!hopper_cluster_done) {
                emit_pure_compute_barrier(scb);
            }
            if (__builtin_expect(g_sm_tap_enabled && scb->tap_in_gbuf_rp, 0) && has_fs) {
                uint32_t max_di = 0;
                for (uint32_t i = 0; i < K; ++i) if (B.draws[i].draw_idx < 4096u) max_di = std::max(max_di, B.draws[i].draw_idx + 1u);
                std::vector<uint32_t> dmap(max_di, 0xFFFFFFFFu);
                for (uint32_t i = 0; i < K; ++i) if (B.draws[i].draw_idx < max_di) dmap[B.draws[i].draw_idx] = B.draws[i].tap_global_draw_id;
                sm_tap_stamp_vis_ids(scb, B.slot_id, B.W, B.H, dmap.data(), max_di, 0xFFFFFFFFu);
            }
            // --- PASS 4: ONE single Bindless Quad-FS OR Capped Persistent Depth-Only Dispatch for ALL K draws! ---
            if (has_fs) {
                if (hopper_cluster_done) {
                    // Cluster DSMEM bypassed active_tiles -> run FS directly in coherent 2D tile grid!
                    auto* fubo = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO));
                    fubo->direct_2d = 1u;
                    fubo->ws_cursor_idx = 0u;
                    bind_batch_fs(B.fs_slot, false);
                    dev->fn.CmdDispatch(scb->real_cb, B.tx, B.ty, 1);
                } else {
                    bool use_pfs = pers_fs && !batch_compact_stn;
                    bind_batch_fs(B.fs_slot, use_pfs);
                    if (use_pfs) dev->fn.CmdDispatch(scb->real_cb, tile_wgs, 1, 1);
                    else         dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf,
                                                             batch_compact_stn ? ((VkDeviceSize)SM_DC_PEEL_HDR_BASE * 4u) : 32u);
                }
                if (B.eff_dwrite && B.can_use_hiz) emit_pure_compute_barrier(scb);
            } else {
                struct { uint32_t w, h, dwrite, tx, ty, ws_cursor; } dpc = {
                    B.W, B.H,
                    ((B.eff_dwrite && B.dep_img != nullptr) ? 1u : 0u) |
                    (b_is_msaa ? (2u | ((B.fine_rflags & SM_RFLAG_MSAA_2X) ? 4u : 0u)) : 0u),
                    B.tx | (hopper_cluster_done ? 0x80000000u : 0u), B.ty,
                    (pers_dh && !hopper_cluster_done) ? SM_DC_WS_FS_0 : 0u
                };
                if (b_is_msaa || !sm_hopper_try_depth_only(scb, S.tri_setup_bda, S.vis_bda, dep_bda,
                                              S.active_tiles_bda, S.ind_disp_bda,
                                              dpc.w, dpc.h, dpc.dwrite, B.tx, dpc.ty, hopper_cluster_done, dpc.ws_cursor, tile_wgs)) {
                    if (!hopper_cluster_done) ensure_m_ind_bar();
                    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.depth_only_pipe);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.depth_only_pl, 0, 1, &B.dep_ds, 0, nullptr);
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.depth_only_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
                    if (hopper_cluster_done) dev->fn.CmdDispatch(scb->real_cb, B.tx, B.ty, 1);
                    else                     dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_dh ? pers_tile_ind_off : 32u);
                }
                if (B.eff_dwrite && B.can_use_hiz) emit_pure_compute_barrier(scb);
            }
        }
}

