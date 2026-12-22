// batch_flush_nanite.cpp — Nanite multi-FS material binding and flush
#include "batch_local.h"
#include <future>

static void sm_nanite_bind_fs_mat(SmDevice* dev, VkCommandBuffer target_cb, const SmDrawBatch& Bm,
                                  uint32_t fs_ubo_slot,
                                  VkPipeline& last_fpipe, VkPipelineLayout& last_fpl,
                                  VkDescriptorSet last_fsets[8], uint32_t& last_bl_set) {
    auto* fp = Bm.fs_owner_pipe;
    VkPipelineLayout fpl = fp->fs_canon_layout ? fp->fs_canon_layout : fp->layout->sm_fs_layout;
    bool lc = (fpl != last_fpl);
    if (lc) {
        last_fpl = fpl;
        for (int s = 0; s < 8; ++s) last_fsets[s] = VK_NULL_HANDLE;
        last_bl_set = 0xFFFFFFFFu;
    }
    uint32_t fs_dyn_off = fs_ubo_slot * (uint32_t)sizeof(SmFsParamsUBO);
    if (fp->fs_comp_pipe != last_fpipe) {
        dev->fn.CmdBindPipeline(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fp->fs_comp_pipe);
        last_fpipe = fp->fs_comp_pipe;
    }
    uint32_t non_bl = fp->fs_used_set_mask & ~fp->fs_bindless_set_mask;
    for (uint32_t s = 0u; s < fp->layout->sm_set_index && s < 8u; ++s) {
        if ((Bm.fs_app_set_mask & (1u << s)) && (non_bl & (1u << s))) {
            if (lc || Bm.fs_app_sets[s] != last_fsets[s] || Bm.fs_app_dyn_cnt[s] > 0u) {
                dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                              s, 1, &Bm.fs_app_sets[s], Bm.fs_app_dyn_cnt[s],
                                              Bm.fs_app_dyn_cnt[s] ? Bm.fs_app_dyn_off[s] : nullptr);
                last_fsets[s] = Bm.fs_app_sets[s];
            }
        }
    }
    dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                  fp->layout->sm_set_index, 1, &Bm.fs_ds, 1, &fs_dyn_off);
    if (fp->fs_bindless_ok && dev->rast.bindless_ds) {
        uint32_t bl_idx = fp->layout->sm_set_index + 1u;
        if (lc || last_bl_set != bl_idx) {
            dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                          bl_idx, 1, &dev->rast.bindless_ds, 0, nullptr);
            last_bl_set = bl_idx;
        }
    }
    if (fp->fs_uses_push_constants && !fp->fs_batched_push_ok && Bm.fs_push_size > 0u && !fp->layout->push_ranges.empty()) {
        for (const auto& pr : fp->layout->push_ranges) {
            if (pr.offset < Bm.fs_push_size) {
                uint32_t sz = std::min(pr.size, Bm.fs_push_size - pr.offset);
                if (sz > 0u)
                    dev->fn.CmdPushConstants(target_cb, fpl, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, Bm.fs_push_data + pr.offset);
            }
        }
    }
}

void sm_flush_nanite_multi_fs(SmCommandBuffer* scb, const std::vector<SmDrawBatch*>& mats,
                                     const std::vector<std::pair<uint16_t, uint16_t>>* order) {
    const uint32_t M = (uint32_t)mats.size();
    if (M < 2u || M > SM_NANITE_MAX_MATS) return;
    if (!scb->wave_rt_jobs.empty()) {
        if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 200u)
            fprintf(stderr, "[WaveDiag] FLUSH_NANITE_MFS cb=%p jobs=%zu M=%u ord=%d %ux%u\n", (void*)scb, scb->wave_rt_jobs.size(), M, (int)(order != nullptr), mats[0]->W, mats[0]->H);
        sm_wave_flush_all(scb, 1u);
    }
    auto* dev = scb->dev;
    auto& B0 = *mats[0];
    auto& S = dev->rast.slot(B0.slot_id);
    const uint32_t cap_tiles = S.tiles_x * S.tiles_y;
    const uint32_t num_tiles = B0.tx * B0.ty;
    const uint32_t max_pers_wgs = sm_get_persistent_wgs(dev);
    const uint32_t pmask = sm_get_pers_mask(dev);
    const bool pers_fine = (pmask & 0x02u) != 0u;
    const bool pers_dh   = (pmask & 0x08u) != 0u;
    const bool is_blend_peel = B0.is_blend_peel && (order != nullptr);
    const bool is_ro_m5      = (!B0.is_blend_peel && B0.fs_has_discard && order != nullptr);
    const bool is_ro_painter = (!B0.is_blend_peel && !B0.fs_has_discard && order != nullptr);
    const bool is_discard    = !is_blend_peel && !is_ro_painter && B0.fs_has_discard;
    static const bool kNoEqualKdp1N = (false);
    const uint32_t fine_dop = sm_rflag_depth_op(B0.fine_rflags);
    const bool equal_disc_1lay = (!kNoEqualKdp1N && is_discard && !B0.eff_dwrite &&
                                  ((B0.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && fine_dop == 2u);

    bool any_ind = false;
    uint32_t K = 0;
    uint32_t total_v = 0, total_t = 0;
    uint32_t common_stride = B0.vert_stride_vec4;
    for (uint32_t m = 0; m < M; ++m) {
        if (mats[m]->is_indirect) any_ind = true;
        common_stride = std::max(common_stride, mats[m]->vert_stride_vec4);
        K += (uint32_t)mats[m]->draws.size();
    }
    if (order) K = (uint32_t)order->size();
    if (K == 0u || K > SM_MEGA_MAX_DRAWS) return;

    emit_compute_ready_barrier(scb); // flush any deferred compute/transfer hazard without duplicating draw-end barrier!
    SM_GRAPH("FLUSH_NANITE(cb=%p slot=%u M=%u K=%u %ux%u dep=%p ind=%d peel=%d bl=%d vp=[%.0f,%.0f,%.0f,%.0f] sc=[%d,%d..%d,%d] ind0=0x%llx+%u cnt0=0x%llx)",
             (void*)scb, B0.slot_id, M, K, B0.W, B0.H, (void*)B0.dep_img, (int)any_ind, (int)is_discard, (int)is_blend_peel,
             B0.draws[0].vp.x, B0.draws[0].vp.y, B0.draws[0].vp.width, B0.draws[0].vp.height,
             B0.draws[0].sc_x0, B0.draws[0].sc_y0, B0.draws[0].sc_x1, B0.draws[0].sc_y1,
             (unsigned long long)B0.draws[0].ind_buf_bda, B0.draws[0].ind_w_off, (unsigned long long)B0.draws[0].cnt_buf_bda);
    SmXrayGpuScope _xg_nan(scb, any_ind ? 1 : 0, "NaniteMultiFS(M=%u K=%u ind=%d peel=%d bl=%d ro=%d %ux%u)",
                           M, K, (int)any_ind, (int)is_discard, (int)is_blend_peel, (int)is_ro_painter, B0.W, B0.H);
    if (g_sm_prof_en) {
        g_sm_prof.mega_batches.fetch_add(1, std::memory_order_relaxed);
        g_sm_prof.mega_draws_merged.fetch_add(K, std::memory_order_relaxed);
        for (uint32_t m = 0; m < M; ++m) {
            if (mats[m]->fs_owner_pipe && mats[m]->fs_owner_pipe->fs_bindless_ok)
                g_sm_prof.bindless_draws.fetch_add(mats[m]->draws.size(), std::memory_order_relaxed);
        }
    }

    // Flatten draw pointers & material IDs (exact API order when order != nullptr for Strict-Order Multi-FS BlendPeel!)
    std::vector<const SmBatchedDraw*> dptrs;
    std::vector<uint8_t> dmats;
    dptrs.reserve(K);
    dmats.reserve(K);
    if (order) {
        for (const auto& entry : *order) {
            uint16_t m = entry.first, li = entry.second;
            dptrs.push_back(&mats[m]->draws[li]);
            dmats.push_back((uint8_t)m);
        }
    } else {
        for (uint32_t m = 0; m < M; ++m) {
            for (const auto& d : mats[m]->draws) {
                dptrs.push_back(&d);
                dmats.push_back((uint8_t)m);
            }
        }
    }
    // v1.7 Check whether native Hopper PTX Fused IndPrep+IdxScan can handle this Nanite batch (BDA indirect -> zero ind_prep_ds splits!)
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
    if (!order) {
        // v1.6/v1.7 Cross-Material Coalescing Sort (pure sm_vs_run_less when Hopper BDA FusedIP is active!)
        static const bool kNoVsSortNanite = (sm_config().no_vs_sort);
        const uint8_t* pbase_nm = scb->batch_push_pool.empty() ? nullptr : scb->batch_push_pool.data();
        const bool nanite_vs_sort_ok = !B0.has_col_rt ||
            (((B0.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && (fine_dop == 1u || fine_dop == 4u));
        if (!kNoVsSortNanite && nanite_vs_sort_ok && K >= 4u) {
            std::vector<uint32_t> perm(K);
            for (uint32_t i = 0; i < K; ++i) perm[i] = i;
            std::stable_sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t b) {
                if (!can_hopper_fip && dptrs[a]->ind_prep_ds != dptrs[b]->ind_prep_ds)
                    return dptrs[a]->ind_prep_ds < dptrs[b]->ind_prep_ds;
                return sm_vs_run_less(*dptrs[a], *dptrs[b], pbase_nm);
            });
            std::vector<const SmBatchedDraw*> ndp(K);
            std::vector<uint8_t> ndm(K);
            for (uint32_t i = 0; i < K; ++i) { ndp[i] = dptrs[perm[i]]; ndm[i] = dmats[perm[i]]; }
            dptrs.swap(ndp);
            dmats.swap(ndm);
        }
    }

    // Wave 2B: Run-Filtered Multi-FS Mode 4 for Blended Pools (`is_blend_peel`)!
    // Groups `dmats[0..K-1]` into R contiguous same-material runs in strict ascending API order.
    // Replaces 6-layer Fine(bpeel) + 8 OVF rounds (62 serial barriers!) with 1 Bin(bin_mat_pack) + 1 M5BinCls + R Mode-4 dispatches + 1 Clear!
    std::vector<uint8_t> druns;
    std::vector<uint8_t> run_mat;
    bool use_m4_runs = false;
    if (is_blend_peel && dev->has_bda && S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL &&
        (B0.extra_t_base + 390000u <= 0x00FFFFFFu)) {
        druns.resize(K);
        // Pure attachmentless atomic-only batches have no cross-draw ordering requirement within a Vulkan subpass:
        // coalesce by material m (R = M) instead of contiguous runs so all M runs execute concurrently with 0 barriers.
        bool all_attachless_atomic = (M >= 1u && M <= 64u);
        for (uint32_t m = 0u; m < M && all_attachless_atomic; ++m) {
            const auto& Bm = *mats[m];
            const auto* fp = Bm.fs_owner_pipe;
            if (Bm.has_col_rt || Bm.eff_dwrite || Bm.eff_stest || !fp ||
                !fp->fs_sem.has_atomic_ops || fp->fs_sem.has_storage_image_write ||
                fp->fs_sem.has_storage_buffer_write || fp->fs_sem.has_fragment_interlock) {
                all_attachless_atomic = false;
            }
        }
        if (all_attachless_atomic) {
            run_mat.resize(M);
            for (uint32_t m = 0u; m < M; ++m) run_mat[m] = (uint8_t)m;
            for (uint32_t i = 0u; i < K; ++i) druns[i] = dmats[i];
        } else {
            for (uint32_t i = 0; i < K; ++i) {
                if (run_mat.empty() || run_mat.back() != dmats[i]) run_mat.push_back(dmats[i]);
                druns[i] = (uint8_t)(run_mat.size() - 1u);
            }
        }
        const uint32_t R = (uint32_t)run_mat.size();
        if (R >= 1u && R <= 64u && (num_tiles <= S.cap_active_tiles)) {
            use_m4_runs = true;
            struct M4Need { SmPipeline* fp; uint32_t vm; };
            std::vector<M4Need> m4_needs;
            m4_needs.reserve(M);
            std::vector<M4Need> m4_missing;
            for (uint32_t m = 0; m < M; ++m) {
                const auto& Bm = *mats[m];
                auto* fp = Bm.fs_owner_pipe;
                if (!fp || !fp->fs_comp_pipe || !(fp->fs_fused_blend_ok || fp->fs_fused_depth_ok) ||
                    fp->fs_sem.has_fragment_interlock ||
                    (Bm.eff_stest && (!Bm.dep_img || Bm.dep_img->stencil_buf == VK_NULL_HANDLE))) { use_m4_runs = false; break; }
                const uint32_t nm_vm = sm_m4_var_mask(Bm.eff_stest, (Bm.dep_img != nullptr && Bm.dep_img->stencil_buf != VK_NULL_HANDLE),
                                                      Bm.eff_dwrite, Bm.eff_dtest,
                                                      ((Bm.fine_rflags & SM_RFLAG_DEPTH_BOUNDS_EN) != 0u) || ((Bm.fs_ubo_cpu.extra_cfg & 512u) != 0u),
                                                      Bm.dep_img != nullptr, Bm.fs_ubo_cpu.extra_cfg,
                                                      (Bm.fs_ubo_cpu.extra_cfg2 & 256u) != 0u);
                m4_needs.push_back({fp, nm_vm});
                if (__atomic_load_n(&fp->fs_m4_vars[nm_vm & 63u], __ATOMIC_ACQUIRE) == VK_NULL_HANDLE) {
                    bool dup = false;
                    for (const auto& ex : m4_missing) {
                        if (ex.fp == fp && ex.vm == nm_vm) { dup = true; break; }
                    }
                    if (!dup) m4_missing.push_back({fp, nm_vm});
                }
            }
            if (use_m4_runs && m4_missing.size() >= 2u && !sm_config().no_async_compile) {
                const size_t n_par = std::min<size_t>(m4_missing.size(), 8u);
                std::atomic<size_t> next_idx{0u};
                std::vector<std::future<void>> futs;
                futs.reserve(n_par);
                for (size_t t = 0; t < n_par; ++t) {
                    futs.emplace_back(std::async(std::launch::async, [dev, &m4_missing, &next_idx]() {
                        for (;;) {
                            const size_t i = next_idx.fetch_add(1u, std::memory_order_relaxed);
                            if (i >= m4_missing.size()) break;
                            sm_get_fs_m4_pipe(dev, m4_missing[i].fp, m4_missing[i].vm, false);
                        }
                    }));
                }
                for (auto& f : futs) f.get();
            }
            if (use_m4_runs) {
                for (const auto& need : m4_needs) {
                    VkPipeline m4p = sm_get_fs_m4_pipe(dev, need.fp, need.vm, false);
                    if (m4p == VK_NULL_HANDLE || m4p == need.fp->fs_comp_pipe) { use_m4_runs = false; break; }
                }
            }
        }
    }
    const bool m4_compact_stride = use_m4_runs && ((uint64_t)(1u + (uint32_t)run_mat.size()) * (uint64_t)num_tiles > (uint64_t)S.cap_active_tiles);
    if (!use_m4_runs && ((uint64_t)(1u + M) * (uint64_t)num_tiles > (uint64_t)S.cap_active_tiles)) {
        for (uint32_t m = 0u; m < M; ++m) sm_flush_one_batch(scb, *mats[m]);
        return;
    }
    const bool m5_vis_nan  = B0.has_col_rt;
    const bool m5_ro_d_nan = is_ro_m5 && !B0.eff_dwrite && m5_vis_nan;
    const bool m5_dop_ok   = ((B0.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && (fine_dop == 1u || fine_dop == 3u || fine_dop == 4u || fine_dop == 6u);
    const uint64_t vis_cap_px_n = S.vis_cap_px ? S.vis_cap_px : ((uint64_t)S.cur_w * (uint64_t)S.cur_h);
    bool use_m5_multi = (sm_mode5_enabled() && dev->has_bda && is_discard && !equal_disc_1lay &&
                         (B0.eff_dwrite || m5_ro_d_nan) && m5_dop_ok && (B0.fine_rflags & SM_RFLAG_MSAA_2X_PACKED) == 0u &&
                         S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL &&
                         (B0.extra_t_base + 390000u <= 0x00FFFFFFu) &&
                         ((uint64_t)(1u + (m5_vis_nan ? 2u * M : M)) * (uint64_t)num_tiles <= (uint64_t)S.cap_active_tiles) &&
                         (!m5_vis_nan || ((uint64_t)B0.W * (uint64_t)B0.H <= vis_cap_px_n)));
    if (use_m5_multi) {
        for (uint32_t m = 0; m < M; ++m) {
            const auto& Bm = *mats[m];
            auto* fp = Bm.fs_owner_pipe;
            int sm = sm_stn_writeonly_mode(Bm.eff_stest, Bm.stn_front_cfg, Bm.stn_back_cfg);
            const bool m5_stn_ok = m5_ro_d_nan ? sm_stn_ro_depth_ok(Bm.eff_stest, Bm.stn_front_cfg, Bm.stn_back_cfg)
                                               : (m5_vis_nan ? (sm >= 0) : (sm == 0));
            if ((Bm.fs_extra_cfg & 1024u) != 0u || !m5_stn_ok ||
                !fp || !fp->fs_mode5_atest_ok || fp->fs_writes_depth || fp->fs_sem.has_side_effects()) {
                use_m5_multi = false; break;
            }
            VkPipeline m5p = sm_get_fs_mode_pipe(dev, fp, 5u, false);
            if (m5p == VK_NULL_HANDLE || m5p == fp->fs_comp_pipe) {
                use_m5_multi = false; break;
            }
        }
    }
    // Safe untruncated fallback: if blended or non-equal discard runs cannot use Mode 4/5 Nanite runs, flush each contiguous run sequentially via Mode 4!
    if ((is_blend_peel && !use_m4_runs) || (is_discard && !equal_disc_1lay && !use_m5_multi)) {
        for (uint32_t i = 0; i < K; ) {
            uint32_t j = i + 1u;
            while (j < K && dmats[j] == dmats[i]) ++j;
            SmDrawBatch tmp = *mats[dmats[i]];
            tmp.draws.clear();
            tmp.accum_verts = 0u; tmp.accum_tris = 0u; tmp.is_indirect = false;
            for (uint32_t k = i; k < j; ++k) {
                tmp.draws.push_back(*dptrs[k]);
                tmp.accum_verts += dptrs[k]->total_verts;
                tmp.accum_tris  += dptrs[k]->total_tris;
                if (dptrs[k]->ind_buf_bda != 0ULL) tmp.is_indirect = true;
            }
            sm_flush_one_batch(scb, tmp);
            i = j;
        }
        return;
    }
    const uint32_t eff_M = use_m4_runs ? (uint32_t)run_mat.size() : M;

    // 1. Allocate contiguous material metadata & mega_meta ring slices (lock-free CAS!)
    uint32_t bp_base   = sm_ring_alloc_range(dev, dev->rast.batch_meta_ring, K);
    uint32_t meta_base = sm_ring_alloc_range(dev, dev->rast.mega_meta_ring, K);

    uint32_t cv_cur = 0, ts_cur = 0;
    const bool can_idx_reuse = sm_idx_reuse_enabled(dev, B0.slot_id);
    bool any_idx_elig = false;
    uint32_t idx_elig_tris = 0u;
    // v2.0 Strike 5.8: Contiguous per-buffer WC PCIe BAR streams (eliminates 6-stream WC buffer thrashing!)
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
    for (uint32_t i = 0; i < K; ++i) {
        const auto& d = *dptrs[i];
        const SmPipeline* fp = mats[dmats[i]]->fs_owner_pipe;
        if (fp && fp->fs_batched_dyn_ubo_ok) dev->rast.batch_dyn_off_ptr[bp_base + i] = d.fs_dyn_ubo_byte_off;
    }
    for (uint32_t i = 0; i < K; ++i) {
        const auto& d = *dptrs[i];
        if (d.push_size == 0u) continue;
        const SmPipeline* fp = mats[dmats[i]]->fs_owner_pipe;
        bool copy_push = (d.vs_owner_pipe && d.vs_owner_pipe->vs_batched_push_ok) || (fp && fp->fs_batched_push_ok);
        if (copy_push) {
            if (const uint8_t* dp = sm_bd_push_ptr(scb, d))
                memcpy((uint8_t*)dev->rast.batch_push_ptr + (size_t)(bp_base + i) * 128u, dp, std::min(d.push_size, 128u));
        }
    }
    bool seen_m4_dwrite = false;
    bool m4_hiz_stripped = false;
    for (uint32_t i = 0; i < K; ++i) {
        const auto& d = *dptrs[i];
        uint32_t m = dmats[i];
        uint32_t cv_b = any_ind ? 0u : cv_cur;
        uint32_t ts_b = any_ind ? 0u : ts_cur;
        const uint32_t d_vstride = d.vs_owner_pipe ? d.vs_owner_pipe->vert_stride_vec4 : mats[m]->vert_stride_vec4;
        if (d_vstride != common_stride || (!any_ind && cv_b != d.clip_vert_base)) {
            auto* vup = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO));
            if (d_vstride != common_stride) vup->vert_stride_vec4 = common_stride;
            if (!any_ind && cv_b != d.clip_vert_base) vup->clip_vert_base = cv_b;
        }
        if (!any_ind) { cv_cur += d.total_verts; ts_cur += d.total_tris; }
        uint32_t eff_bin_rf = d.bin_rflags;
        if (use_m4_runs && seen_m4_dwrite && (eff_bin_rf & 8192u) != 0u) {
            eff_bin_rf &= ~8192u;
            m4_hiz_stripped = true;
        }
        if (use_m4_runs && mats[m]->eff_dwrite) seen_m4_dwrite = true;
        SmMegaDrawMeta mm{};
        mm.ind_w_off       = d.ind_w_off;
        mm.count_w_off     = d.count_w_off;
        mm.draw_idx        = d.draw_idx;
        mm.vs_ubo_slot     = d.vs_slot;
        mm.indexed         = d.indexed;
        mm.topo_code       = (d.topo_code & 0xFFFFu) | (((use_m4_runs ? (uint32_t)druns[i] : m) & 0x7Fu) << 16u);
        mm.bin_rflags      = eff_bin_rf;
        mm.bin_rflags2     = d.bin_rflags2 | ((is_discard || is_blend_peel || is_ro_painter) ? 4u : 0u);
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
        mm.clip_vert_base  = cv_b;
        mm.tri_setup_base  = ts_b;
        mm.tri_prefix_end  = ts_b + d.total_tris;
        mm.vert_prefix_end = cv_b + d.total_verts;
        mm.mat_meta_slot   = bp_base + i;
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
    const bool use_mega_idx_reuse = can_idx_reuse && any_idx_elig && (any_ind || idx_elig_tris >= 128u);
    total_v = cv_cur;
    total_t = ts_cur;

    // Pure-write patch of each material's SmFsParamsUBO (0 WC BAR1 readbacks; ws_cursor_idx=0 -> exact per-mat indirect!)
    // v1.5 / v2.0 Per-Layer Active-Tile Compaction: Layer L material m reads active_tiles[(1 + L*128 + m)*num_tiles]
    // and dispatches from its own indirect header (5120 / 6144+...), skipping 70-90% empty Layer 1..5 tiles!
    const uint32_t nanite_topo_packed = (eff_M & 0xFFu) | ((use_m5_multi && m5_vis_nan) ? (2u << 8u) : 0u);
    uint32_t lay_slots[SM_NANITE_MAX_MATS];
    if (!use_m4_runs && !use_m5_multi) {
    for (uint32_t m = 0; m < M; ++m) {
        auto* fup = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + mats[m]->fs_slot * sizeof(SmFsParamsUBO));
        if (mats[m]->fs_ubo_cpu.vert_stride_vec4 != common_stride) fup->vert_stride_vec4 = common_stride;
        fup->batch_push_base = bp_base;
        fup->peel_in_base    = (m + 1u) * num_tiles;
        fup->ws_cursor_idx   = 0u;
        fup->extra_cfg       = (mats[m]->fs_extra_cfg & ~SM_FS_SP_K_MASK) | 2048u; // keep_vis=1 -> 100% read-only VisBuf during concurrent M FS!
        fup->mat_filter_id   = 0x80000000u | (m & 0x7Fu);
        lay_slots[m] = mats[m]->fs_slot;
    }
    } // !use_m4_runs && !use_m5_multi

    // Group homogeneous VS runs across all K draws
    struct SmVsRun { uint32_t r0, len, verts, ws_vs_idx; };
    std::vector<SmVsRun> vs_runs;
    uint32_t num_ws_vs_runs = 0;
    auto same_vs_run = [&](const SmBatchedDraw& a, const SmBatchedDraw& b) -> bool { return sm_vs_run_same(a, b, scb->batch_push_pool.empty() ? nullptr : scb->batch_push_pool.data()); };
    vs_runs.reserve(32);
    for (uint32_t i = 0; i < K; ) {
        uint32_t j = i + 1u;
        uint32_t rv = dptrs[i]->total_verts;
        while (j < K && same_vs_run(*dptrs[i], *dptrs[j])) { rv += dptrs[j]->total_verts; ++j; }
        uint32_t len = j - i;
        uint32_t ws_idx = 0xFFFFFFFFu;
        if ((any_ind || use_mega_idx_reuse || len >= 2u) && num_ws_vs_runs < SM_DC_WS_MEGA_VS_MAX) ws_idx = num_ws_vs_runs++;
        vs_runs.push_back({i, len, rv, ws_idx});
        i = j;
    }

    // PASS 0 / 0.5 / 0.75: v1.7 Hopper Single-Launch Fused Nanite Reset + LUT Pack + BDA IndPrep + redux.sync IdxScan!
    static const bool kXraySubN = (sm_config().xray_sub);
    static const bool kM5XrayN = (sm_config().m5_xray);
    SmCommandBuffer* sub_cb = (kXraySubN && (K >= 100u || (kM5XrayN && K >= 10u))) ? scb : nullptr;
    bool hopper_fip_done = false;
    if (can_hopper_fip && (any_ind || use_mega_idx_reuse)) {
        uint32_t fip_flags = (use_mega_idx_reuse ? 1u : 0u) | (any_ind ? 4u : 0u);
        {
            SmXrayGpuScope _xg_fip(sub_cb, 7, "  -> N.FusedIP(K=%u ir=%d)", K, (int)use_mega_idx_reuse);
            hopper_fip_done = sm_hopper_try_fused_indprep_idxscan(
                scb, meta_base, K, B0.extra_v_base, B0.extra_t_base, cap_tiles, num_ws_vs_runs, nanite_topo_packed, fip_flags, B0.slot_id);
        }
        if (hopper_fip_done) {
            emit_bin_to_indirect_barrier(scb);
        }
    }
    const auto& n_d0 = *dptrs[0];
    bool n_uni_state = true;
    bool n_any_clip_dist = false;
    bool n_any_small_or_fq = false;
    for (uint32_t i = 0u; i < K; ++i) {
        const auto& di = *dptrs[i];
        if ((di.bin_rflags2 & 8u) != 0u) n_any_clip_dist = true;
        if ((di.bin_rflags & (65536u | 131072u)) != 0u) n_any_small_or_fq = true;
        if (i > 0u && n_uni_state) {
            if (di.bin_rflags != n_d0.bin_rflags || di.bin_rflags2 != n_d0.bin_rflags2 ||
                di.sc_x0 != n_d0.sc_x0 || di.sc_y0 != n_d0.sc_y0 || di.sc_x1 != n_d0.sc_x1 || di.sc_y1 != n_d0.sc_y1 ||
                di.vp.x != n_d0.vp.x || di.vp.y != n_d0.vp.y || di.vp.width != n_d0.vp.width || di.vp.height != n_d0.vp.height ||
                di.vp.minDepth != n_d0.vp.minDepth || di.vp.maxDepth != n_d0.vp.maxDepth ||
                di.dbias_const != n_d0.dbias_const || di.dbias_slope != n_d0.dbias_slope || di.dbias_clamp != n_d0.dbias_clamp ||
                di.min_db != n_d0.min_db || di.max_db != n_d0.max_db) { n_uni_state = false; }
        }
    }
    const uint32_t n_pre_bfl  = n_uni_state ? n_d0.bin_rflags : B0.fine_rflags;
    const uint32_t n_pre_bfl2 = (n_uni_state ? (n_d0.bin_rflags2 | 65536u) : 0u) | 32768u |
                                ((is_discard || is_blend_peel || is_ro_painter) ? 4u : 0u) |
                                ((use_m4_runs || use_m5_multi) ? 8192u : 0u) |
                                (use_mega_idx_reuse ? 4194304u : 0u);
    const uint32_t n_stripe_fl  = n_pre_bfl  | (n_any_small_or_fq ? 65536u : 0u);
    const uint32_t n_stripe_fl2 = n_pre_bfl2 | (n_any_clip_dist ? 8u : 0u);
    const uint32_t n_ind_stripe_cfg = (!hopper_fip_done && any_ind)
        ? sm_bin_ind_stripe_cfg(dev->rast, S, use_mega_idx_reuse, B0.tx, B0.ty,
                                n_stripe_fl, n_stripe_fl2, B0.extra_v_base, B0.extra_t_base)
        : 0xFFFFFFFFu;
    if (!hopper_fip_done && any_ind) {
        uint32_t n_ind_runs = 0u;
        for (uint32_t r0 = 0; r0 < K; ) {
            VkDescriptorSet rds = VK_NULL_HANDLE; uint32_t r1 = r0;
            while (r1 < K) { VkDescriptorSet di = dptrs[r1]->ind_prep_ds; if (di) { if (!rds) rds = di; else if (di != rds) break; } ++r1; }
            n_ind_runs++; r0 = r1;
        }
        SmXrayGpuScope _xg_ip(sub_cb, 7, "  -> N.IndPrep(K=%u ir=%u)", K, n_ind_runs);
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
        for (uint32_t r0 = 0; r0 < K; ) {
            VkDescriptorSet run_ds = VK_NULL_HANDLE;
            uint32_t r1 = r0;
            while (r1 < K) {
                VkDescriptorSet ds_i = dptrs[r1]->ind_prep_ds;
                if (ds_i != VK_NULL_HANDLE) {
                    if (run_ds == VK_NULL_HANDLE) run_ds = ds_i;
                    else if (ds_i != run_ds) break;
                }
                ++r1;
            }
            if (run_ds == VK_NULL_HANDLE) {
                for (uint32_t q = 0; q < K; ++q) if (dptrs[q]->ind_prep_ds) { run_ds = dptrs[q]->ind_prep_ds; break; }
            }
            if (r0 > 0u) emit_pure_compute_barrier(scb);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &run_ds, 0, nullptr);
            struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } ipc = {
                meta_base, r1 - r0, cap_tiles, (r0 == 0u) ? K : 0u, (r0 == 0u) ? nanite_topo_packed : 0u, B0.extra_v_base, B0.extra_t_base,
                n_ind_stripe_cfg, r0, 0xFFFFFFFAu, (r0 == 0u) ? num_ws_vs_runs : 0u
            };
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
            dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
            r0 = r1;
        }
        emit_bin_to_indirect_barrier(scb);
    } else if (!hopper_fip_done && S.direct_reset_ds) {
        struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } rpc = {
            meta_base, K, cap_tiles, 2u, nanite_topo_packed, total_v, total_t,
            0xFFFFFFFFu, 0u, 0xFFFFFFF9u, num_ws_vs_runs
        };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &S.direct_reset_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
        dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
        emit_pure_compute_barrier(scb);
    } else if (!hopper_fip_done) {
        uint32_t n_d2m = (K + 3u) >> 2u;
        uint32_t d2m_words[512];
        memset(d2m_words, 0, n_d2m * 4u);
        for (uint32_t i = 0; i < K; ++i) d2m_words[i >> 2u] |= ((uint32_t)(use_m4_runs ? druns[i] : dmats[i]) << ((i & 3u) * 8u));
        uint32_t mdisp_init[SM_NANITE_MAX_MATS * 4u];
        for (uint32_t m = 0; m < eff_M; ++m) {
            mdisp_init[m * 4u + 0u] = 0u; mdisp_init[m * 4u + 1u] = 1u;
            mdisp_init[m * 4u + 2u] = 1u; mdisp_init[m * 4u + 3u] = 0u;
        }
        dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)5120u * 4u, eff_M * 16u, mdisp_init);
        if (use_m5_multi && m5_vis_nan) {
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_NANITE_LAY_BASE * 4u, eff_M * 16u, mdisp_init);
        }
        dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)5632u * 4u, n_d2m * 4u, d2m_words);
        static const uint32_t kZeroMeta[2] = {0u, 0u};
        static const uint32_t kZeroActiveAndBatch[8] = {0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
        dev->fn.CmdUpdateBuffer(scb->real_cb, S.tile_count_buf, (VkDeviceSize)cap_tiles * 4, 8, kZeroMeta);
        dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, 32, 32, kZeroActiveAndBatch);
        uint32_t ws_init[32] = {0u};
        ws_init[SM_DC_MEGA_TOTAL_TRIS  - SM_DC_WS_BASE] = total_t;
        ws_init[SM_DC_MEGA_TOTAL_VERTS - SM_DC_WS_BASE] = total_v;
        ws_init[SM_DC_PERS_TILE_IND - SM_DC_WS_BASE + 1u] = 1u;
        ws_init[SM_DC_PERS_TILE_IND - SM_DC_WS_BASE + 2u] = 1u;
        dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_BASE * 4u, 128u, ws_init);
        if (num_ws_vs_runs > 0u) {
            static const uint32_t kZeroVsCurs[SM_DC_WS_MEGA_VS_MAX] = {0u};
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_MEGA_VS_BASE * 4u,
                                    num_ws_vs_runs * 4u, kZeroVsCurs);
        }
        sm_cb_mark_xfer(scb);
        emit_compute_barrier(scb);
    }

    // PASS 0.75 (v1.5 GPU-Driven Indexed VS Vertex Reuse): Parallel index scan + vertex compaction across all K draws!
    if (!hopper_fip_done && use_mega_idx_reuse) {
        SmXrayGpuScope _xg_is(sub_cb, 7, "  -> N.IdxScan(K=%u)", K);
        uint32_t scan_wgs = std::clamp<uint32_t>(K, 1u, max_pers_wgs);
        SmIdxScanPC spc = { 1u, meta_base, K, scan_wgs, B0.extra_v_base, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pl, 0, 1, &S.idx_scan_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.idx_scan_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
        dev->fn.CmdDispatch(scb->real_cb, scan_wgs, 1, 1);
        emit_bin_to_indirect_barrier(scb);
    }

    // PASS 1: Parallel Barrier-Free Persistent Mega-VS across all K draws (Multi-Queue DAG Fan-Out on H20 qf[2]!)
    auto record_vs_run_on_cb = [&](VkCommandBuffer target_cb, const SmVsRun& run,
                                   VkPipeline& last_vp, VkPipelineLayout& last_vpl, VkDescriptorSet last_sets[8]) {
        auto bind_vs_draw_state = [&](const SmBatchedDraw& d) {
            if (d.vs_pipe != last_vp) { dev->fn.CmdBindPipeline(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_pipe); last_vp = d.vs_pipe; }
            bool lc = (d.vs_layout != last_vpl);
            if (lc) {
                last_vpl = d.vs_layout;
                for (int s = 0; s < 8; ++s) last_sets[s] = VK_NULL_HANDLE;
                if (d.vs_owner_pipe && d.vs_owner_pipe->vs_uses_bindless_heap && dev->rast.bindless_ds && d.sm_set_index < 15u) {
                    dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                                  d.sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
                }
            }
            uint32_t vs_umask = d.vs_owner_pipe ? d.vs_owner_pipe->vs_used_set_mask : 0xFFFFFFFFu;
            for (uint32_t s = 0; s < d.sm_set_index && s < 8u; ++s) {
                if ((d.app_set_mask & (1u << s)) && (vs_umask & (1u << s))) {
                    if (lc || d.app_sets[s] != last_sets[s] || d.app_dyn_cnt[s] > 0) {
                        dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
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
                            if (sz > 0) dev->fn.CmdPushConstants(target_cb, d.vs_layout, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, dp + pr.offset);
                        }
                    }
                }
            }
        };
        const auto& d0 = *dptrs[run.r0];
        bind_vs_draw_state(d0);
        if (run.ws_vs_idx != 0xFFFFFFFFu) {
            uint32_t ctrl_slot = sm_ring_alloc_one(dev, dev->rast.draw_ring);
            auto* ctrl_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + ctrl_slot * sizeof(SmVsParamsUBO));
            SmVsParamsUBO tmp{};
            tmp.vs_pad[0] = (run.len & 0xFFFFu) | (run.ws_vs_idx << 16u);
            tmp.vs_pad[1] = meta_base + run.r0;
            memcpy(ctrl_ubo, &tmp, offsetof(SmVsParamsUBO, vs_dyn_ubo_off) + sizeof(tmp.vs_dyn_ubo_off));
            uint32_t vs_dyn_off = ctrl_slot * (uint32_t)sizeof(SmVsParamsUBO);
            dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d0.vs_layout,
                                          d0.sm_set_index, 1, &d0.vs_ds, 1, &vs_dyn_off);
            if ((any_ind || use_mega_idx_reuse) && vs_runs.size() == 1u) {
                dev->fn.CmdDispatchIndirect(target_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_MEGA_VS_IND * 4u);
            } else {
                uint32_t vs_cap = max_pers_wgs * 2u;
                uint32_t min_run_wgs = (vs_runs.size() >= 16u) ? 32u :
                                       (vs_runs.size() >= 6u)  ? 64u : std::max<uint32_t>(64u, max_pers_wgs / 2u);
                uint32_t ind_cap = std::min<uint32_t>(vs_cap, std::max<uint32_t>(min_run_wgs, run.len * 16u));
                uint32_t vs_wgs = any_ind ? ind_cap : std::min<uint32_t>(vs_cap, std::max<uint32_t>(1u, (run.verts + 127u) / 128u));
                dev->fn.CmdDispatch(target_cb, vs_wgs, 1, 1);
            }
        } else if (any_ind) {
            emit_pure_compute_barrier(scb);
            static const uint32_t kZ = 0u;
            dev->fn.CmdUpdateBuffer(target_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_MEGA_VS_BASE * 4u, 4u, &kZ);
            sm_cb_mark_xfer(scb);
            emit_compute_barrier(scb);
            uint32_t ctrl_slot = sm_ring_alloc_one(dev, dev->rast.draw_ring);
            auto* ctrl_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + ctrl_slot * sizeof(SmVsParamsUBO));
            SmVsParamsUBO tmp{};
            tmp.vs_pad[0] = (run.len & 0xFFFFu);
            tmp.vs_pad[1] = meta_base + run.r0;
            memcpy(ctrl_ubo, &tmp, offsetof(SmVsParamsUBO, vs_dyn_ubo_off) + sizeof(tmp.vs_dyn_ubo_off));
            uint32_t vs_dyn_off = ctrl_slot * (uint32_t)sizeof(SmVsParamsUBO);
            dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d0.vs_layout,
                                          d0.sm_set_index, 1, &d0.vs_ds, 1, &vs_dyn_off);
            dev->fn.CmdDispatch(target_cb, std::min(max_pers_wgs, sm_get_effective_sm_count(dev)), 1, 1);
        } else {
            for (uint32_t i = run.r0; i < run.r0 + run.len; ++i) {
                const auto& d = *dptrs[i];
                if (i > run.r0) bind_vs_draw_state(d);
                if (d.vs_owner_pipe && (d.vs_owner_pipe->vs_batched_push_ok || d.vs_owner_pipe->vs_bindless_ok))
                    reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->vs_pad[1] = bp_base + i;
                uint32_t vs_dyn_off = d.vs_slot * (uint32_t)sizeof(SmVsParamsUBO);
                dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                              d.sm_set_index, 1, &d.vs_ds, 1, &vs_dyn_off);
                dev->fn.CmdDispatch(target_cb, (d.total_verts + 127u) / 128u, 1, 1);
            }
        }
    };
    if (g_sm_diag_en) g_sm_prof.vs_runs_total.fetch_add(vs_runs.size(), std::memory_order_relaxed);
    {
    SmXrayGpuScope _xg_vs(sub_cb, 7, "  -> N.VS(runs=%zu idxr=%d)", vs_runs.size(), (int)use_mega_idx_reuse);
    const uint32_t kDagVsLanes = sm_config().dag_vs_lanes;
    const uint32_t kDagVsMinRuns = sm_config().dag_vs_min_runs;
    bool all_vs_ws_ok = true;
    for (const auto& r : vs_runs) if (r.ws_vs_idx == 0xFFFFFFFFu && any_ind) { all_vs_ws_ok = false; break; }
    bool did_dag_vs = false;
    if (kDagVsLanes >= 2u && vs_runs.size() >= kDagVsMinRuns && all_vs_ws_ok && sm_dag_enabled(dev, scb)) {
        did_dag_vs = sm_dag_fork_and_join(scb, kDagVsLanes, [&](uint32_t lane, uint32_t nlanes, VkCommandBuffer wcb) {
            VkPipeline l_vp = VK_NULL_HANDLE;
            VkPipelineLayout l_vpl = VK_NULL_HANDLE;
            VkDescriptorSet l_sets[8] = {VK_NULL_HANDLE};
            for (size_t ri = lane; ri < vs_runs.size(); ri += nlanes) {
                record_vs_run_on_cb(wcb, vs_runs[ri], l_vp, l_vpl, l_sets);
            }
        });
    }
    if (!did_dag_vs) {
        VkPipeline last_vp = VK_NULL_HANDLE;
        VkPipelineLayout last_vpl = VK_NULL_HANDLE;
        VkDescriptorSet last_sets[8] = {VK_NULL_HANDLE};
        for (const auto& run : vs_runs) record_vs_run_on_cb(scb->real_cb, run, last_vp, last_vpl, last_sets);
    }
    } // end N.VS scope
    emit_pure_compute_barrier(scb);

    // PASS 2 + PASS 3: Hopper Native sm_90a Mega-Uber (Mega-Bin + GridBarrier + Fine + 64-Mat Nanite Classifier) or Bin -> Fine
    const auto& d0 = *dptrs[0];
    bool uni_state = !m4_hiz_stripped;
    bool nanite_uber_ok = (!is_discard && !is_blend_peel && !is_ro_painter);
    bool nanite_dpx_bin_ok = true;
    for (uint32_t i = 0u; i < K; ++i) {
        const auto& di = *dptrs[i];
        if (i > 0u && uni_state) {
            if (di.bin_rflags != d0.bin_rflags || di.bin_rflags2 != d0.bin_rflags2 ||
                di.sc_x0 != d0.sc_x0 || di.sc_y0 != d0.sc_y0 || di.sc_x1 != d0.sc_x1 || di.sc_y1 != d0.sc_y1 ||
                di.vp.x != d0.vp.x || di.vp.y != d0.vp.y || di.vp.width != d0.vp.width || di.vp.height != d0.vp.height ||
                di.vp.minDepth != d0.vp.minDepth || di.vp.maxDepth != d0.vp.maxDepth ||
                di.dbias_const != d0.dbias_const || di.dbias_slope != d0.dbias_slope || di.dbias_clamp != d0.dbias_clamp ||
                di.min_db != d0.min_db || di.max_db != d0.max_db) { uni_state = false; }
        }
        uint32_t topo = (di.bin_rflags >> 8u) & 7u;
        if (nanite_dpx_bin_ok) {
            if (topo > 2u || (di.bin_rflags & (65536u | 131072u)) != 0u ||
                (di.bin_rflags2 & (8u | 16u | 131072u | 262144u | SM_BIN_F2_LAYER_FROM_ATTR)) != 0u) {
                nanite_dpx_bin_ok = false;
            }
        }
        if (nanite_uber_ok) {
            if (topo > 2u || (di.bin_rflags & (65536u | 131072u)) != 0u ||
                ((di.bin_rflags2 >> 5u) & 0xFu) != 0u || ((di.bin_rflags2 >> 19u) & 7u) != 0u ||
                (di.bin_rflags2 & (131072u | SM_BIN_F2_LAYER_FROM_ATTR)) != 0u) {
                nanite_uber_ok = false;
            }
        }
    }
    if (use_m4_runs || use_m5_multi) nanite_uber_ok = false;
    uint32_t b_fl  = uni_state ? d0.bin_rflags : B0.fine_rflags;
    uint32_t b_fl2 = (uni_state ? (d0.bin_rflags2 | 65536u) : 0u) | 32768u |
                     ((is_discard || is_blend_peel || is_ro_painter) ? 4u : 0u) |
                     ((use_m4_runs || use_m5_multi) ? 8192u : 0u) |
                     (use_mega_idx_reuse ? 4194304u : 0u);
    uint64_t n_dep_bda = B0.dep_img ? B0.dep_img->attach_bda : dev->rast.dummy_buf_bda;
    uint64_t n_hiz_bda = (B0.dep_img && B0.dep_img->hiz_bda) ? B0.dep_img->hiz_bda : dev->rast.dummy_buf_bda;
    bool nanite_uber_done = false;
    const uint32_t n_max_tpt = sm_slot_max_tris_per_tile(S, B0.tx, B0.ty);
    if (nanite_uber_ok) {
        uint32_t u_fine_f2 = B0.fine_rflags2 | SM_FINE_F2_NANITE_CLASSIFY;
        SmXrayGpuScope _xg_ub(sub_cb, 7, "  -> N.Uber(K=%u)", K);
        nanite_uber_done = !sm_needs_unorm_depth_eq(B0.fine_rflags, u_fine_f2) && sm_hopper_try_uber_mega_bin_fine(
            scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
            S.tile_bins_bda, S.vis_bda, n_dep_bda, S.active_tiles_bda,
            n_hiz_bda, S.ind_disp_bda, dev->rast.mega_meta_bda,
            use_mega_idx_reuse ? dev->rast.mega_idx_bda : 0ULL,
            meta_base, K, common_stride, B0.W, B0.H, B0.tx, B0.ty, n_max_tpt,
            b_fl, b_fl2, B0.fine_rflags, u_fine_f2,
            d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
            d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1,
            d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.min_db, d0.max_db,
            B0.extra_v_base, B0.extra_t_base, cap_tiles, S.sync_bda);
    }
    const VkDeviceSize pers_tile_ind_off = (VkDeviceSize)SM_DC_PERS_TILE_IND * 4u;
    if (!nanite_uber_done) {
        {
            SmXrayGpuScope _xg_bn(sub_cb, 7, "  -> N.Bin(K=%u)", K);
            uint32_t hbin_ctas = any_ind
                ? std::min<uint32_t>(std::max(1u, dev->hopper.sm_count * 5u), 1024u)
                : std::min<uint32_t>(std::max(1u, dev->hopper.sm_count * 5u), std::max<uint32_t>(1u, (total_t + 127u) / 128u));
            bool n_hopper_bin_ok = nanite_dpx_bin_ok && sm_hopper_try_dpx_bin(
                scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
                S.tile_bins_bda, S.vis_bda, n_dep_bda, S.active_tiles_bda,
                S.ind_disp_bda, n_hiz_bda, dev->rast.mega_meta_bda,
                use_mega_idx_reuse ? dev->rast.mega_idx_bda : 0ULL,
                0u, common_stride, B0.W, B0.H, B0.tx, B0.ty, n_max_tpt,
                b_fl, b_fl2, d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
                d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1, 1u, 1u, B0.extra_v_base, B0.extra_t_base,
                d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.min_db, d0.max_db,
                meta_base, K, cap_tiles, hbin_ctas);
            if (!n_hopper_bin_ok) {
                SmBinPC bpc = { 0u, common_stride, B0.W, B0.H, B0.tx, B0.ty, n_max_tpt, b_fl,
                                d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
                                d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1,
                                1u, 1u, B0.extra_v_base, B0.extra_t_base,
                                d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.line_width,
                                meta_base, K, b_fl2, d0.min_db, d0.max_db, cap_tiles };
                const uint32_t req_wgs = std::max<uint32_t>(1u, (total_t + 63u) / 64u);
                const uint32_t bin_wgs = std::min<uint32_t>(max_pers_wgs * 2u, req_wgs);
                const uint32_t bin_by = (!any_ind && req_wgs == bin_wgs)
                    ? sm_bin_stripe_y(dev->rast, S, use_mega_idx_reuse, total_t, B0.tx, B0.ty,
                                      b_fl | (n_any_small_or_fq ? 65536u : 0u),
                                      bpc.flags2 | (n_any_clip_dist ? 8u : 0u), B0.extra_v_base, B0.extra_t_base) : 1u;
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        sm_select_bin_pipe(dev->rast, use_mega_idx_reuse, b_fl, b_fl2, bin_by > 1u));
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.bin_pl, 0, 1, &B0.bin_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.bin_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
                if (any_ind) {
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_MEGA_BIN_IND * 4u);
                    if (n_ind_stripe_cfg != 0xFFFFFFFFu) {
                        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                sm_select_bin_pipe(dev->rast, use_mega_idx_reuse, b_fl, b_fl2, true));
                        dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_MEGA_BIN_STR_IND * 4u);
                    }
                } else {
                    dev->fn.CmdDispatch(scb->real_cb, bin_wgs, bin_by, 1u);
                }
            }
        }
        bool n_bin_ind_bar = false;
        if (pers_fine) {
            emit_pure_compute_barrier(scb);
        } else {
            emit_bin_to_indirect_barrier(scb);
            n_bin_ind_bar = true;
        }

        if (use_m4_runs) {
            // Wave 2B/3G: Run-Filtered Multi-FS Mode 4 (0 Fine(bpeel), 0 VisBuf, 0 OVF rounds, unlimited exact layers!)
            bool any_dwrite_m4 = false, all_hiz_m4 = true;
            for (uint32_t m = 0; m < M; ++m) {
                if (mats[m]->eff_dwrite) {
                    any_dwrite_m4 = true;
                    if (!mats[m]->can_use_hiz) all_hiz_m4 = false;
                }
            }
            const bool do_hiz_m4 = any_dwrite_m4 && all_hiz_m4;
            bool m4_presort_ok = false;
            bool m4_hopper_presort = false;
            {
                SmXrayGpuScope _xg_cls(sub_cb, 7, "  -> N.M4BinCls(R=%u)", eff_M);
                static const bool kNoM4Presort = (false);
                uint32_t m4_cls_f2 = kNoM4Presort ? 0u : 8192u;
                m4_hopper_presort = !m4_compact_stride &&
                                    sm_hopper_try_m5_bin_cls(scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                                                             S.active_tiles_bda, S.ind_disp_bda,
                                                             B0.tx, B0.ty, n_max_tpt, B0.fine_rflags, m4_cls_f2,
                                                             SM_DC_WS_FINE_0, max_pers_wgs);
                if (m4_hopper_presort) {
                    m4_presort_ok = !kNoM4Presort;
                } else {
                    if (!n_bin_ind_bar) { emit_bin_to_indirect_barrier(scb); n_bin_ind_bar = true; }
                    SmFinePC clspc = { B0.W, B0.H, B0.tx, n_max_tpt, B0.fine_rflags, B0.ty,
                                       8u, 0u, B0.min_db, B0.max_db, m4_cls_f2, cap_tiles,
                                       m4_compact_stride ? S.cap_active_tiles : 0u,
                                       m4_compact_stride ? eff_M : 0u,
                                       0u,
                                       m4_compact_stride ? 0x80000000u : 0u };
                    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B0.fine_ds, 0, nullptr);
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(clspc), &clspc);
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
                    m4_presort_ok = !kNoM4Presort;
                }
            }
            uint32_t m4_presort_cap = 0u;
            if (m4_presort_ok) {
                if (m4_hopper_presort) {
                    if (n_max_tpt >= 2u) {
                        uint32_t p2 = 1u;
                        while ((p2 << 1u) <= n_max_tpt && (p2 << 1u) <= 16384u) p2 <<= 1u;
                        m4_presort_cap = p2;
                    }
                } else {
                    m4_presort_cap = std::min<uint32_t>(n_max_tpt, 4096u);
                }
            }
            emit_bin_to_indirect_barrier(scb);
            {
                SmXrayGpuScope _xg_m4r(sub_cb, 7, "  -> N.M4Runs(R=%u)", eff_M);
                // Wave 3C-3: Precompute per-run scissor union + RT write mask + DS-write flag for lossless barrier elision!
                int32_t r_sx0[64], r_sy0[64], r_sx1[64], r_sy1[64];
                uint8_t r_wm[64] = {};
                bool    r_ds[64] = {};
                bool    r_se_any[64] = {};
                bool    r_se_nonatom[64] = {};
                for (uint32_t r = 0u; r < eff_M && r < 64u; ++r) {
                    r_sx0[r] = INT32_MAX; r_sy0[r] = INT32_MAX; r_sx1[r] = INT32_MIN; r_sy1[r] = INT32_MIN;
                    const auto& Bm = *mats[run_mat[r]];
                    const auto* fp = Bm.fs_owner_pipe;
                    if (fp) {
                        for (uint32_t rt = 0u; rt < SM_MAX_MRT; ++rt)
                            if (Bm.col_imgs[rt] && (fp->color_write_mask[rt] & 0xFu)) r_wm[r] |= (uint8_t)(1u << rt);
                        r_se_any[r] = fp->fs_sem.has_side_effects();
                        r_se_nonatom[r] = fp->fs_sem.has_storage_buffer_write || fp->fs_sem.has_storage_image_write || fp->fs_sem.has_fragment_interlock;
                    } else {
                        r_wm[r] = 0xFFu;
                    }
                    bool stn_wr = Bm.eff_stest && ((((Bm.stn_front_cfg >> 24u) != 0u) && (((Bm.stn_front_cfg >> 3u) & 0x1FFu) != 0u)) ||
                                                   (((Bm.stn_back_cfg >> 24u) != 0u) && (((Bm.stn_back_cfg >> 3u) & 0x1FFu) != 0u)));
                    r_ds[r] = Bm.eff_dwrite || stn_wr;
                }
                for (uint32_t i = 0u; i < K; ++i) {
                    uint32_t r = druns[i];
                    if (r >= 64u) continue;
                    const auto& di = *dptrs[i];
                    int32_t x0 = std::max<int32_t>(di.sc_x0, (int32_t)std::floor(std::min(di.vp.x, di.vp.x + di.vp.width)));
                    int32_t y0 = std::max<int32_t>(di.sc_y0, (int32_t)std::floor(std::min(di.vp.y, di.vp.y + di.vp.height)));
                    int32_t x1 = std::min<int32_t>(di.sc_x1, (int32_t)std::ceil(std::max(di.vp.x, di.vp.x + di.vp.width)));
                    int32_t y1 = std::min<int32_t>(di.sc_y1, (int32_t)std::ceil(std::max(di.vp.y, di.vp.y + di.vp.height)));
                    if (x0 < r_sx0[r]) r_sx0[r] = x0;
                    if (y0 < r_sy0[r]) r_sy0[r] = y0;
                    if (x1 > r_sx1[r]) r_sx1[r] = x1;
                    if (y1 > r_sy1[r]) r_sy1[r] = y1;
                }
                uint64_t wave_runs_mask = 0ULL;
                VkPipeline last_fpipe = VK_NULL_HANDLE;
                VkPipelineLayout last_fpl = VK_NULL_HANDLE;
                VkDescriptorSet last_fsets[8] = {VK_NULL_HANDLE};
                uint32_t last_bl = 0xFFFFFFFFu;
                for (uint32_t r = 0u; r < eff_M; ++r) {
                    const uint32_t m = run_mat[r];
                    auto& Bm = *mats[m];
                    auto* fp = Bm.fs_owner_pipe;
                    if (!fp || !fp->fs_comp_pipe) continue;
                    // Check if run r conflicts with any active run in the current barrier-free wave
                    bool need_bar = false;
                    if (r < 64u && wave_runs_mask != 0ULL) {
                        uint64_t wm_iter = wave_runs_mask;
                        while (wm_iter) {
                            uint32_t pr = (uint32_t)__builtin_ctzll(wm_iter);
                            wm_iter &= (wm_iter - 1ULL);
                            if ((r_se_nonatom[r] && r_se_any[pr]) || (r_se_nonatom[pr] && r_se_any[r])) {
                                need_bar = true; break;
                            }
                            bool sc_ov = (r_sx0[r] < r_sx1[pr] && r_sx0[pr] < r_sx1[r] &&
                                          r_sy0[r] < r_sy1[pr] && r_sy0[pr] < r_sy1[r]);
                            if (!sc_ov) continue;
                            bool ds_conf = (r_ds[r] && (r_ds[pr] || ((mats[run_mat[pr]]->fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) || mats[run_mat[pr]]->eff_stest)) ||
                                           (r_ds[pr] && (r_ds[r] || ((Bm.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) || Bm.eff_stest));
                            if (ds_conf || (r_wm[r] & r_wm[pr]) != 0u) { need_bar = true; break; }
                        }
                    } else if (r >= 64u && wave_runs_mask != 0ULL) {
                        need_bar = true;
                    }
                    if (need_bar) {
                        emit_pure_compute_barrier(scb);
                        wave_runs_mask = 0ULL;
                    }
                    uint32_t r_slot = (r == 0u) ? Bm.fs_slot
                                                : (sm_ring_alloc_one(dev, dev->rast.draw_ring));
                    SmFsParamsUBO fu = Bm.fs_ubo_cpu;
                    fu.vert_stride_vec4 = common_stride;
                    fu.batch_push_base  = bp_base;
                    fu.peel_in_base     = m4_compact_stride ? 0xFFFFFFFFu : ((1u + r) * num_tiles);
                    fu.ws_cursor_idx    = 0u;
                    fu.mat_filter_id    = 0x80000000u | ((m4_presort_cap & 0xFFFFu) << 8u) | (r & 0x7Fu);
                    fu.extra_cfg        = (Bm.fs_ubo_cpu.extra_cfg & ~8388608u) | 32768u;
                    if (Bm.eff_stest && ((Bm.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u)) {
                        fu.stencil_enable = (Bm.fs_ubo_cpu.stencil_enable & ~0x74u) | 4u | ((sm_rflag_depth_op(Bm.fine_rflags)) << 4u);
                    }
                    fu.qv_vb0_lo        = (uint32_t)(S.tile_count_bda & 0xFFFFFFFFULL);
                    fu.qv_vb0_hi        = (uint32_t)(S.tile_count_bda >> 32);
                    fu.qv_vb1_lo        = (uint32_t)(S.tile_bins_bda & 0xFFFFFFFFULL);
                    fu.qv_vb1_hi        = (uint32_t)(S.tile_bins_bda >> 32);
                    fu.qv_vb0_stride    = n_max_tpt;
                    fu.qv_vb1_stride    = cap_tiles;
                    fu.qv_vcount        = Bm.fine_rflags;
                    fu.qv_fvert         = B0.ty;
                    fu.qv_finst         = Bm.fine_rflags2;
                    memcpy((uint8_t*)dev->rast.fs_ubo_ptr + r_slot * sizeof(SmFsParamsUBO), &fu, sizeof(SmFsParamsUBO));

                    VkPipelineLayout fpl = fp->fs_canon_layout ? fp->fs_canon_layout : fp->layout->sm_fs_layout;
                    bool lc = (fpl != last_fpl);
                    if (lc) { last_fpl = fpl; for (int s = 0; s < 8; ++s) last_fsets[s] = VK_NULL_HANDLE; last_bl = 0xFFFFFFFFu; }
                    const uint32_t r_m4_vm = sm_m4_var_mask(Bm.eff_stest, (Bm.dep_img != nullptr && Bm.dep_img->stencil_buf != VK_NULL_HANDLE),
                                                            Bm.eff_dwrite, Bm.eff_dtest,
                                                            ((Bm.fine_rflags & SM_RFLAG_DEPTH_BOUNDS_EN) != 0u) || ((Bm.fs_ubo_cpu.extra_cfg & 512u) != 0u),
                                                            Bm.dep_img != nullptr, Bm.fs_ubo_cpu.extra_cfg,
                                                            (Bm.fs_ubo_cpu.extra_cfg2 & 256u) != 0u);
                    VkPipeline m4p = sm_get_fs_m4_pipe(dev, fp, r_m4_vm, false);
                    if (m4p != last_fpipe) {
                        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, m4p);
                        last_fpipe = m4p;
                    }
                    uint32_t non_bl = fp->fs_used_set_mask & ~fp->fs_bindless_set_mask;
                    for (uint32_t s = 0; s < fp->layout->sm_set_index && s < 8u; ++s) {
                        if ((Bm.fs_app_set_mask & (1u << s)) && (non_bl & (1u << s))) {
                            if (lc || Bm.fs_app_sets[s] != last_fsets[s] || Bm.fs_app_dyn_cnt[s] > 0) {
                                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                              s, 1, &Bm.fs_app_sets[s], Bm.fs_app_dyn_cnt[s],
                                                              Bm.fs_app_dyn_cnt[s] ? Bm.fs_app_dyn_off[s] : nullptr);
                                last_fsets[s] = Bm.fs_app_sets[s];
                            }
                        }
                    }
                    uint32_t fs_dyn_off = r_slot * (uint32_t)sizeof(SmFsParamsUBO);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                  fp->layout->sm_set_index, 1, &Bm.fs_ds, 1, &fs_dyn_off);
                    if (fp->fs_bindless_ok && dev->rast.bindless_ds) {
                        uint32_t bl_idx = fp->layout->sm_set_index + 1u;
                        if (lc || last_bl != bl_idx) {
                            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                          bl_idx, 1, &dev->rast.bindless_ds, 0, nullptr);
                            last_bl = bl_idx;
                        }
                    }
                    if (fp->fs_uses_push_constants && !fp->fs_batched_push_ok && Bm.fs_push_size > 0 && !fp->layout->push_ranges.empty()) {
                        for (const auto& pr : fp->layout->push_ranges) {
                            if (pr.offset < Bm.fs_push_size) {
                                uint32_t sz = std::min(pr.size, Bm.fs_push_size - pr.offset);
                                if (sz > 0)
                                    dev->fn.CmdPushConstants(scb->real_cb, fpl, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, Bm.fs_push_data + pr.offset);
                            }
                        }
                    }
                    SmXrayGpuScope _xg_m4i;
                    if (kM5XrayN) _xg_m4i.begin(scb, 7, "    -> M4Run(r=%u/%u p=#%u dw=%d st=%d)", r, eff_M, fp->seq_id, (int)Bm.eff_dwrite, (int)Bm.eff_stest);
                    static const bool kM4Inspect = (sm_config().m4_inspect);
                    if (kM4Inspect) {
                        static std::mutex s_insp_mtx;
                        static std::unordered_set<uint64_t> s_insp_seen;
                        uint64_t ik = ((uint64_t)fp->seq_id << 32) | ((uint64_t)r << 24) | ((uint64_t)eff_M << 16) | (B0.W & 0xFFFFu);
                        bool do_log = false;
                        { std::lock_guard<std::mutex> lk(s_insp_mtx); if (s_insp_seen.insert(ik).second) do_log = true; }
                        if (do_log) {
                            uint32_t rk = 0u, rt = 0u;
                            for (uint32_t ii = 0u; ii < K; ++ii) if (druns[ii] == r) { rk++; rt += dptrs[ii]->total_tris; }
                            fprintf(stderr, "[SmM4Inspect] M=%u K=%u R=%u %ux%u r=%u p=#%u vm=%u rk=%u rt=%u dw=%d dt=%d dop=%u st=%d disc=%d wdep=%d nbl=0x%x bl_en=[%d,%d,%d,%d] srcC=[%d,%d] dstC=[%d,%d] opC=[%d,%d] wm=[%x,%x,%x,%x] presort=%u\n",
                                    M, K, eff_M, B0.W, B0.H, r, fp->seq_id, r_m4_vm, rk, rt,
                                    (int)Bm.eff_dwrite, (int)Bm.eff_dtest, sm_rflag_depth_op(Bm.fine_rflags), (int)Bm.eff_stest,
                                    (int)fp->fs_has_discard, (int)fp->fs_writes_depth, non_bl,
                                    (int)fp->blend_enable[0], (int)fp->blend_enable[1], (int)fp->blend_enable[2], (int)fp->blend_enable[3],
                                    (int)fp->src_color_blend[0], (int)fp->src_color_blend[1],
                                    (int)fp->dst_color_blend[0], (int)fp->dst_color_blend[1],
                                    (int)fp->color_blend_op[0], (int)fp->color_blend_op[1],
                                    fp->color_write_mask[0], fp->color_write_mask[1], fp->color_write_mask[2], fp->color_write_mask[3],
                                    m4_presort_cap);
                        }
                    }
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(5120u + r * 4u) * 4u);
                    if (r < 64u) wave_runs_mask |= (1ULL << r);
                    else         { emit_pure_compute_barrier(scb); wave_runs_mask = 0ULL; }
                }
                if (wave_runs_mask != 0ULL) emit_pure_compute_barrier(scb);
            }
            bool cleared_m4_ptx = (!do_hiz_m4) && sm_hopper_try_clear_active_tiles(
                scb, S.tile_count_bda, S.active_tiles_bda, S.ind_disp_bda,
                cap_tiles, (B0.fine_rflags & SM_RFLAG_DIRECT_2D) != 0u ? 1u : 0u, num_tiles);
            if (!cleared_m4_ptx) {
                SmFinePC clrpc = { B0.W, B0.H, B0.tx, n_max_tpt, B0.fine_rflags, B0.ty,
                                   9u, 0u, B0.min_db, B0.max_db, do_hiz_m4 ? 4096u : 0u, cap_tiles };
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B0.fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(clrpc), &clrpc);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
            }
            if (B0.dep_img) {
                if (do_hiz_m4) B0.dep_img->hiz_has_occluders = true;
                else if (any_dwrite_m4) { B0.dep_img->hiz_valid = false; B0.dep_img->hiz_has_occluders = false; }
            }
            sm_cb_mark_comp(scb);
            scb->comp_state_dirty = true;
            for (auto* bp : mats) {
                bp->active = false;
                bp->draws.clear();
                bp->accum_verts = 0;
                bp->accum_tris = 0;
            }
            return;
        }

        if (use_m5_multi) {
            // Synchronous Multi-FS Mode 5 (1 Mega-Bin -> M5BinCls -> M Mode-5 -> optional M5VisCls + N.FS -> Hi-Z/Clear)
            const bool m5_split_tiles = (!m5_vis_nan && true &&
                                         ((uint64_t)num_tiles * (1ULL + 2ULL * (uint64_t)M) <= (uint64_t)S.cap_active_tiles));
            {
                SmXrayGpuScope _xg_m5c(sub_cb, 7, "  -> N.M5BinCls(M=%u)", M);
                const uint32_t cls_f2 = (m5_ro_d_nan ? 0u : 2048u) | (m5_split_tiles ? 4096u : 0u);
                if (!sm_hopper_try_m5_bin_cls(scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                                              S.active_tiles_bda, S.ind_disp_bda,
                                              B0.tx, B0.ty, n_max_tpt, B0.fine_rflags, cls_f2,
                                              pers_fine ? SM_DC_WS_FINE_0 : 0u, max_pers_wgs)) {
                    if (!n_bin_ind_bar) { emit_bin_to_indirect_barrier(scb); n_bin_ind_bar = true; }
                    const uint32_t ws_f2 = sm_fine_ws_flags2(pers_fine, SM_DC_WS_FINE_0, SM_DC_WS_BASE);
                    SmFinePC clspc = { B0.W, B0.H, B0.tx, n_max_tpt, B0.fine_rflags, B0.ty,
                                       8u, 0u, B0.min_db, B0.max_db, ws_f2 | cls_f2, cap_tiles };
                    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B0.fine_ds, 0, nullptr);
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(clspc), &clspc);
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
                }
            }
            emit_bin_to_indirect_barrier(scb);
            {
                SmXrayGpuScope _xg_m5(sub_cb, 7, "  -> N.M5(M=%u vis=%d)", M, (int)m5_vis_nan);
                VkPipeline last_fpipe = VK_NULL_HANDLE;
                VkPipelineLayout last_fpl = VK_NULL_HANDLE;
                VkDescriptorSet last_fsets[8] = {VK_NULL_HANDLE};
                uint32_t last_bl = 0xFFFFFFFFu;
                for (uint32_t m = 0u; m < M; ++m) {
                    auto& Bm = *mats[m];
                    auto* fp = Bm.fs_owner_pipe;
                    if (!fp || !fp->fs_comp_pipe) continue;
                    SmFsParamsUBO fu0 = Bm.fs_ubo_cpu;
                    fu0.vert_stride_vec4 = common_stride;
                    fu0.batch_push_base  = bp_base;
                    fu0.peel_in_base     = m5_split_tiles ? (num_tiles + m * (2u * num_tiles)) : ((1u + m) * num_tiles);
                    fu0.ws_cursor_idx    = 0u;
                    fu0.extra_cfg        = (Bm.fs_extra_cfg & ~(SM_FS_SP_K_MASK | 32768u | 8388608u | 0x08000000u)) |
                                           (m5_vis_nan ? 0x08000000u : 0u) | (m5_ro_d_nan ? 8388608u : 0u);
                    fu0.mat_filter_id    = 0x80000000u | (m & 0x7Fu);
                    fu0.qv_vb0_lo        = (uint32_t)(S.tile_count_bda & 0xFFFFFFFFULL);
                    fu0.qv_vb0_hi        = (uint32_t)(S.tile_count_bda >> 32);
                    fu0.qv_vb1_lo        = (uint32_t)(S.tile_bins_bda & 0xFFFFFFFFULL);
                    fu0.qv_vb1_hi        = (uint32_t)(S.tile_bins_bda >> 32);
                    fu0.qv_vb0_stride    = n_max_tpt;
                    fu0.qv_vb1_stride    = cap_tiles;
                    fu0.qv_vcount        = B0.fine_rflags;
                    memcpy((uint8_t*)dev->rast.fs_ubo_ptr + Bm.fs_slot * sizeof(SmFsParamsUBO), &fu0, sizeof(SmFsParamsUBO));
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
                        lay_slots[m] = s_b;
                    }
                    VkPipeline m5p = sm_get_fs_mode_pipe(dev, fp, 5u, false);
                    VkPipelineLayout fpl = fp->fs_canon_layout ? fp->fs_canon_layout : fp->layout->sm_fs_layout;
                    bool lc = (fpl != last_fpl);
                    if (lc) { last_fpl = fpl; for (int s = 0; s < 8; ++s) last_fsets[s] = VK_NULL_HANDLE; last_bl = 0xFFFFFFFFu; }
                    if (m5p != last_fpipe) { dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, m5p); last_fpipe = m5p; }
                    uint32_t non_bl = fp->fs_used_set_mask & ~fp->fs_bindless_set_mask;
                    for (uint32_t s = 0; s < fp->layout->sm_set_index && s < 8u; ++s) {
                        if ((Bm.fs_app_set_mask & (1u << s)) && (non_bl & (1u << s))) {
                            if (lc || Bm.fs_app_sets[s] != last_fsets[s] || Bm.fs_app_dyn_cnt[s] > 0) {
                                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                              s, 1, &Bm.fs_app_sets[s], Bm.fs_app_dyn_cnt[s],
                                                              Bm.fs_app_dyn_cnt[s] ? Bm.fs_app_dyn_off[s] : nullptr);
                                last_fsets[s] = Bm.fs_app_sets[s];
                            }
                        }
                    }
                    uint32_t fs_dyn_off = Bm.fs_slot * (uint32_t)sizeof(SmFsParamsUBO);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                  fp->layout->sm_set_index, 1, &Bm.fs_ds, 1, &fs_dyn_off);
                    if (fp->fs_bindless_ok && dev->rast.bindless_ds) {
                        uint32_t bl_idx = fp->layout->sm_set_index + 1u;
                        if (lc || last_bl != bl_idx) {
                            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                          bl_idx, 1, &dev->rast.bindless_ds, 0, nullptr);
                            last_bl = bl_idx;
                        }
                    }
                    if (fp->fs_uses_push_constants && !fp->fs_batched_push_ok && Bm.fs_push_size > 0 && !fp->layout->push_ranges.empty()) {
                        for (const auto& pr : fp->layout->push_ranges) {
                            if (pr.offset < Bm.fs_push_size) {
                                uint32_t sz = std::min(pr.size, Bm.fs_push_size - pr.offset);
                                if (sz > 0) dev->fn.CmdPushConstants(scb->real_cb, fpl, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, Bm.fs_push_data + pr.offset);
                            }
                        }
                    }
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(5120u + m * 4u) * 4u);
                }
            }
            emit_pure_compute_barrier(scb);
            if (!m5_vis_nan) {
                const bool do_hiz_m5 = (B0.eff_dwrite && B0.can_use_hiz);
                bool cleared_m5_ptx = (!do_hiz_m5) && sm_hopper_try_clear_active_tiles(
                    scb, S.tile_count_bda, S.active_tiles_bda, S.ind_disp_bda,
                    cap_tiles, (B0.fine_rflags & SM_RFLAG_DIRECT_2D) != 0u ? 1u : 0u, num_tiles);
                if (!cleared_m5_ptx) {
                    const uint32_t ws_f2 = pers_dh ? (4u | ((SM_DC_WS_PEEL_CLEAN - SM_DC_WS_BASE) << 3u)) : 0u;
                    SmFinePC clrpc = { B0.W, B0.H, B0.tx, n_max_tpt, B0.fine_rflags, B0.ty,
                                       9u, 0u, B0.min_db, B0.max_db, (do_hiz_m5 ? 4096u : 0u) | ws_f2, cap_tiles };
                    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B0.fine_ds, 0, nullptr);
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(clrpc), &clrpc);
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_dh ? pers_tile_ind_off : 32u);
                }
                if (do_hiz_m5 && B0.dep_img) B0.dep_img->hiz_has_occluders = true;
                sm_cb_mark_comp(scb);
                scb->comp_state_dirty = true;
                for (auto* bp : mats) {
                    bp->active = false;
                    bp->draws.clear();
                    bp->accum_verts = 0;
                    bp->accum_tris = 0;
                }
                return;
            }
            {
                SmXrayGpuScope _xg_vc(sub_cb, 7, "  -> N.M5VisCls(M=%u)", M);
                const uint32_t ws_f2 = sm_fine_ws_flags2(pers_fine, SM_DC_WS_PEEL_CLEAN, SM_DC_WS_BASE);
                SmFinePC vcpc = { B0.W, B0.H, B0.tx, n_max_tpt, B0.fine_rflags, B0.ty,
                                  9u, 0u, B0.min_db, B0.max_db, 65536u | ws_f2, cap_tiles, M };
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B0.fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(vcpc), &vcpc);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
            }
        } else {
        // PASS 3: ONE Persistent Fine + Inline 64-Bit Nanite Per-Material Tile Classifier!
        uint32_t fine_ws_f2 = sm_fine_ws_flags2(pers_fine, SM_DC_WS_FINE_0, SM_DC_WS_BASE);
        uint32_t fine_f2    = B0.fine_rflags2 | fine_ws_f2 | SM_FINE_F2_NANITE_CLASSIFY |
                              (is_ro_painter ? 0x04000000u : 0u);
        SmFinePC fpc = { B0.W, B0.H, B0.tx, n_max_tpt, B0.fine_rflags, B0.ty,
                         0u, 0u, B0.min_db, B0.max_db, fine_f2, cap_tiles };
        uint32_t n_fine_wgs = std::min<uint32_t>(max_pers_wgs, std::max<uint32_t>(1u, num_tiles));
        SmXrayGpuScope _xg_fn(sub_cb, 7, "  -> N.Fine");
        const bool n_allow_ptx_fine = !sm_needs_unorm_depth_eq(fpc.flags, fpc.flags2);
        bool n_hopper_fine_ok = n_allow_ptx_fine && sm_hopper_try_fine_v17(
            scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
            S.vis_bda, n_dep_bda, S.active_tiles_bda, n_hiz_bda, S.ind_disp_bda, 0ULL,
            B0.W, B0.H, B0.tx, B0.ty, n_max_tpt,
            fpc.flags, fpc.flags2, B0.min_db, B0.max_db, cap_tiles,
            0u, 0u, 0u, 0u, n_fine_wgs);
        if (n_allow_ptx_fine && !n_hopper_fine_ok && !is_ro_painter) {
            n_hopper_fine_ok = sm_hopper_try_fine(
                scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                S.vis_bda, n_dep_bda, S.active_tiles_bda, n_hiz_bda, S.ind_disp_bda,
                B0.W, B0.H, B0.tx, B0.ty, n_max_tpt,
                fpc.flags, fpc.flags2, B0.min_db, B0.max_db, cap_tiles, n_fine_wgs);
        }
        if (!n_hopper_fine_ok) {
            if (!n_bin_ind_bar) emit_bin_to_indirect_barrier(scb);
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B0.fine_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
            dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
        }
        } // !use_m5_multi
    }
    emit_bin_to_indirect_barrier(scb);

    // PASS 4: M CONCURRENT BARRIER-FREE Indirect FS Dispatches (Multi-Queue DAG Fan-Out + Descriptor Bind Dedup!)
    if (__builtin_expect(g_sm_tap_enabled && scb->tap_in_gbuf_rp, 0)) {
        uint32_t max_di = 0;
        for (uint32_t m = 0; m < M; ++m)
            for (const auto& di : mats[m]->draws)
                if (di.draw_idx < 4096u) max_di = std::max(max_di, di.draw_idx + 1u);
        std::vector<uint32_t> dmap(max_di, 0xFFFFFFFFu);
        for (uint32_t m = 0; m < M; ++m)
            for (const auto& di : mats[m]->draws)
                if (di.draw_idx < max_di) dmap[di.draw_idx] = di.tap_global_draw_id;
        sm_tap_stamp_vis_ids(scb, B0.slot_id, B0.W, B0.H, dmap.data(), max_di, 0xFFFFFFFFu);
    }
    {
    SmXrayGpuScope _xg_fs(sub_cb, 7, "  -> N.FS(M=%u)", M);
    const uint32_t kDagFsLanes = sm_config().dag_fs_lanes;
    const uint32_t kDagFsMinM = sm_config().dag_fs_min_m;
    uint32_t disp_ord[SM_NANITE_MAX_MATS];
    for (uint32_t i = 0u; i < M; ++i) disp_ord[i] = i;
    if (M >= 2u) {
        std::stable_sort(disp_ord, disp_ord + M, [&](uint32_t a, uint32_t b) {
            const auto* pa = mats[a]->fs_owner_pipe;
            const auto* pb = mats[b]->fs_owner_pipe;
            VkPipeline ca = pa ? pa->fs_comp_pipe : VK_NULL_HANDLE;
            VkPipeline cb = pb ? pb->fs_comp_pipe : VK_NULL_HANDLE;
            if (ca != cb) return ca < cb;
            VkPipelineLayout la = pa ? (pa->fs_canon_layout ? pa->fs_canon_layout : (pa->layout ? pa->layout->sm_fs_layout : VK_NULL_HANDLE)) : VK_NULL_HANDLE;
            VkPipelineLayout lb = pb ? (pb->fs_canon_layout ? pb->fs_canon_layout : (pb->layout ? pb->layout->sm_fs_layout : VK_NULL_HANDLE)) : VK_NULL_HANDLE;
            if (la != lb) return la < lb;
            return mats[a]->fs_app_sets[0] < mats[b]->fs_app_sets[0];
        });
    }
    const uint32_t fs_hdr_base = use_m5_multi ? SM_DC_NANITE_LAY_BASE : 5120u;
    auto record_fs_mat = [&](VkCommandBuffer target_cb, uint32_t m,
                             VkPipeline& last_fpipe, VkPipelineLayout& last_fpl, VkDescriptorSet last_fsets[8], uint32_t& last_bl_set) {
        sm_nanite_bind_fs_mat(dev, target_cb, *mats[m], lay_slots[m],
                              last_fpipe, last_fpl, last_fsets, last_bl_set);
        dev->fn.CmdDispatchIndirect(target_cb, S.ind_disp_buf, (VkDeviceSize)(fs_hdr_base + m * 4u) * 4u);
    };
    bool did_dag_fs = false;
    if (kDagFsLanes >= 2u && M >= kDagFsMinM && sm_dag_enabled(dev, scb)) {
        did_dag_fs = sm_dag_fork_and_join(scb, kDagFsLanes, [&](uint32_t lane, uint32_t nlanes, VkCommandBuffer wcb) {
            VkPipeline l_fpipe = VK_NULL_HANDLE;
            VkPipelineLayout l_fpl = VK_NULL_HANDLE;
            VkDescriptorSet l_fsets[8] = {VK_NULL_HANDLE};
            uint32_t l_bl = 0xFFFFFFFFu;
            for (uint32_t oi = lane; oi < M; oi += nlanes) {
                record_fs_mat(wcb, disp_ord[oi], l_fpipe, l_fpl, l_fsets, l_bl);
            }
        });
    }
    if (!did_dag_fs) {
        VkPipeline last_fpipe = VK_NULL_HANDLE;
        VkPipelineLayout last_fpl = VK_NULL_HANDLE;
        VkDescriptorSet last_fsets[8] = {VK_NULL_HANDLE};
        uint32_t last_bl = 0xFFFFFFFFu;
        for (uint32_t oi = 0; oi < M; ++oi) record_fs_mat(scb->real_cb, disp_ord[oi], last_fpipe, last_fpl, last_fsets, last_bl);
    }
    emit_pure_compute_barrier(scb);
    } // end N.FS scope

    // PASS 5: ONE Hi-Z Refresh + Inline VisBuf Clear
    bool do_hiz = (B0.eff_dwrite && B0.can_use_hiz);
    struct { uint32_t w, h, tx, d2d, ty, ws_cursor; } hpc = {
        B0.W, B0.H, B0.tx, 2u | (do_hiz ? 0u : 4u) | (1u << 3u), B0.ty, pers_dh ? SM_DC_WS_HIZ : 0u
    };
    {
        SmXrayGpuScope _xg_hz(sub_cb, 7, "  -> N.HiZ(do=%d)", (int)do_hiz);
        uint32_t n_tile_wgs = std::min<uint32_t>(max_pers_wgs, std::max<uint32_t>(1u, num_tiles));
        if (!sm_hopper_try_hiz_update(scb, S.active_tiles_bda, n_dep_bda, n_hiz_bda,
                                      S.ind_disp_bda, S.vis_bda,
                                      hpc.w, hpc.h, hpc.tx, hpc.ty, hpc.d2d, hpc.ws_cursor, n_tile_wgs)) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.hiz_update_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.hiz_update_pl, 0, 1, &B0.hiz_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.hiz_update_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hpc), &hpc);
            dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_dh ? pers_tile_ind_off : 32u);
        }
    }
    if (do_hiz && B0.dep_img) B0.dep_img->hiz_has_occluders = true;

    sm_cb_mark_comp(scb);
    scb->comp_state_dirty = true;
    for (auto* bp : mats) {
        bp->active = false;
        bp->draws.clear();
        bp->accum_verts = 0;
        bp->accum_tris = 0;
    }
}

