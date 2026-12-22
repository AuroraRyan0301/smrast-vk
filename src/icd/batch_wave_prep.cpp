// batch_wave_prep.cpp — WaveRT queue flushing and FIP batch preparation
#include "batch_local.h"

void sm_wave_flush_one_wave(SmCommandBuffer* scb, uint32_t reason_code) {
    if (!scb || scb->wave_rt_jobs.empty() || scb->wave_in_flush) return;
    if (!scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    scb->wave_in_flush = true;
    if (g_sm_prof_en) {
        g_sm_prof.wave_flushes.fetch_add(1, std::memory_order_relaxed);
        if (reason_code == 1u)      g_sm_prof.wave_flush_img.fetch_add(1, std::memory_order_relaxed);
        else if (reason_code == 2u) g_sm_prof.wave_flush_buf.fetch_add(1, std::memory_order_relaxed);
        else if (reason_code == 3u) g_sm_prof.wave_flush_slot.fetch_add(1, std::memory_order_relaxed);
        else if (reason_code == 4u) g_sm_prof.wave_flush_end.fetch_add(1, std::memory_order_relaxed);
    }
    emit_compute_ready_barrier(scb);
    static const bool kNoAtomicDepWave = (false);
    static const bool kNoFineV17W      = (sm_config().hopper_no_fine_v17);
    const bool allow_atomic_dep = (!kNoAtomicDepWave && !kNoFineV17W &&
                                   scb->dev->hopper.ready && scb->dev->hopper.use_dpx_fine &&
                                   scb->dev->hopper.fn_dpx_fine_v17 != VK_NULL_HANDLE &&
                                   ((sm_get_pers_mask(scb->dev) & 0x02u) != 0u));
    const size_t total = scb->wave_rt_jobs.size();
    // Opt 19.4: Opaque-First Reordering in sm_wave_flush_one_wave (matching sm_wave_flush_all!)
    // Groups contiguous same-RT opaque & discard depth-only jobs so slot-full waves pop N=2..8 instead of N=1!
    static const bool kNoWaveOpFirstOne = (false);
    if (!kNoWaveOpFirstOne && total >= 2u) {
        auto can_group_op_first = [](const SmWaveRtJob& a, const SmWaveRtJob& b) -> bool {
            if (!a.dep_img || a.dep_img != b.dep_img || a.W != b.W || a.H != b.H) return false;
            if (!a.eff_dwrite || !b.eff_dwrite || a.is_blend_peel || b.is_blend_peel) return false;
            if ((a.fine_rflags & SM_RFLAG_DEPTH_TEST) == 0u || (b.fine_rflags & SM_RFLAG_DEPTH_TEST) == 0u) return false;
            if ((a.fine_rflags2 & SM_FINE_F2_LATE_Z) != 0u || (b.fine_rflags2 & SM_FINE_F2_LATE_Z) != 0u) return false;
            uint32_t dop_a = sm_rflag_depth_op(a.fine_rflags);
            uint32_t dop_b = sm_rflag_depth_op(b.fine_rflags);
            if (dop_a != dop_b || !(dop_a == 1u || dop_a == 3u || dop_a == 4u || dop_a == 6u)) return false;
            for (uint32_t r = 0; r < SM_MAX_MRT; ++r)
                if (a.col_imgs[r] != b.col_imgs[r]) return false;
            return true;
        };
        size_t g0 = 0u;
        while (g0 < total) {
            size_t g1 = g0 + 1u;
            while (g1 < total && can_group_op_first(scb->wave_rt_jobs[g0], scb->wave_rt_jobs[g1])) ++g1;
            if (g1 - g0 >= 2u) {
                std::stable_partition(scb->wave_rt_jobs.begin() + g0, scb->wave_rt_jobs.begin() + g1,
                                      [](const SmWaveRtJob& j) { return !j.is_discard; });
            }
            g0 = g1;
        }
    }
    std::vector<uint8_t> picked(total, 0u);
    std::vector<SmWaveRtJob*> wave;
    wave.reserve(total);
    for (size_t i = 0; i < total; ++i) {
        bool blocked = false;
        for (size_t j = 0; j < i && !blocked; ++j) {
            if (sm_wave_jobs_conflict(scb->wave_rt_jobs[j], scb->wave_rt_jobs[i], allow_atomic_dep))
                blocked = true;
        }
        if (!blocked) {
            picked[i] = 1u;
            wave.push_back(&scb->wave_rt_jobs[i]);
        }
    }
    if (wave.empty()) {
        picked[0] = 1u;
        wave.push_back(&scb->wave_rt_jobs[0]);
    }
    const bool wdiag = sm_wave_diag_enabled();
    if (wdiag && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 120u) {
        fprintf(stderr, "[WaveDiag] FLUSH_ONE_WAVE(reason=%u total=%zu cb=%p) -> WAVE N=%zu jobs=[",
                reason_code, total, (void*)scb, wave.size());
        for (size_t wi = 0; wi < wave.size(); ++wi) {
            const auto& j = *wave[wi];
            fprintf(stderr, "%s%zu(s%u,K=%u,tb=[%d..%d,%d..%d])", wi ? "," : "",
                    (size_t)(wave[wi] - scb->wave_rt_jobs.data()), j.slot_id, j.K,
                    (int)j.tx0, (int)j.tx1, (int)j.ty0, (int)j.ty1);
        }
        fprintf(stderr, "]\n");
    }
    if (g_sm_prof_en) {
        if (wave.size() >= 2u) {
            g_sm_prof.wave_waves_n2p.fetch_add(1, std::memory_order_relaxed);
            g_sm_prof.wave_jobs_in_n2p.fetch_add(wave.size(), std::memory_order_relaxed);
        } else {
            g_sm_prof.wave_waves_n1.fetch_add(1, std::memory_order_relaxed);
        }
    }
    // Wave 3F/3H/3I: Skip 37M-pixel depth Hi-Z rebuild on Depth-Only Mode 5 shadow passes when no LATER (non-picked) job uses Hi-Z on dep_img!
    for (auto* wj : wave) {
        if (wj->mode5_atest && !wj->mode5_vis && wj->do_hiz && wj->dep_img) {
            bool later_hiz_user = false;
            for (size_t k = 0; k < total; ++k) {
                if (picked[k]) continue;
                const auto& Q = scb->wave_rt_jobs[k];
                if (&Q == wj || Q.dep_img != wj->dep_img) continue;
                if (Q.can_use_hiz) { later_hiz_user = true; break; }
            }
            if (!later_hiz_user) wj->do_hiz = false;
        }
    }
    sm_wave_exec_stage2_wave(scb, wave);
    size_t write_idx = 0u;
    uint32_t new_mask = 0u;
    for (size_t i = 0; i < total; ++i) {
        if (!picked[i]) {
            if (write_idx != i) scb->wave_rt_jobs[write_idx] = std::move(scb->wave_rt_jobs[i]);
            new_mask |= (1u << scb->wave_rt_jobs[write_idx].slot_id);
            ++write_idx;
        }
    }
    scb->wave_rt_jobs.resize(write_idx);
    if (scb->wave_rt_jobs.empty()) scb->wave_ring_writes.clear();
    scb->wave_busy_slot_mask = new_mask;
    scb->wave_gfx_sets_clean = false;
    scb->wave_in_flush = false;
}

void sm_wave_flush_all(SmCommandBuffer* scb, uint32_t reason_code) {
    if (!scb || scb->wave_rt_jobs.empty() || scb->wave_in_flush) return;
    SmCpuScope _cs_wfl(g_sm_cpu_prof.wave_fl_ns, &g_sm_cpu_prof.wave_fl_n);
    scb->wave_in_flush = true;
    if (g_sm_prof_en) {
        g_sm_prof.wave_flushes.fetch_add(1, std::memory_order_relaxed);
        if (reason_code == 1u)      g_sm_prof.wave_flush_img.fetch_add(1, std::memory_order_relaxed);
        else if (reason_code == 2u) g_sm_prof.wave_flush_buf.fetch_add(1, std::memory_order_relaxed);
        else if (reason_code == 3u) g_sm_prof.wave_flush_slot.fetch_add(1, std::memory_order_relaxed);
        else if (reason_code == 4u) g_sm_prof.wave_flush_end.fetch_add(1, std::memory_order_relaxed);
    }
    emit_compute_ready_barrier(scb);
    static const bool kNoAtomicDepWaveAll = (false);
    static const bool kNoFineV17WAll      = (sm_config().hopper_no_fine_v17);
    static const bool kNoWaveOpFirst      = (false);
    const bool allow_atomic_dep = (!kNoAtomicDepWaveAll && !kNoFineV17WAll &&
                                   scb->dev->hopper.ready && scb->dev->hopper.use_dpx_fine &&
                                   scb->dev->hopper.fn_dpx_fine_v17 != VK_NULL_HANDLE &&
                                   ((sm_get_pers_mask(scb->dev) & 0x02u) != 0u));
    const size_t total = scb->wave_rt_jobs.size();
    // v2.0 Strike 5.6: Opaque-First Reordering across contiguous same-RT early-Z jobs!
    // Populates full opaque depth + Hi-Z BEFORE alpha-tested peel=1 jobs, AND unblocks N=4 atomic-depth WaveRT!
    if (!kNoWaveOpFirst && total >= 2u) {
        auto can_group_op_first = [](const SmWaveRtJob& a, const SmWaveRtJob& b) -> bool {
            if (!a.dep_img || a.dep_img != b.dep_img || a.W != b.W || a.H != b.H) return false;
            if (!a.eff_dwrite || !b.eff_dwrite || a.is_blend_peel || b.is_blend_peel) return false;
            if ((a.fine_rflags & SM_RFLAG_DEPTH_TEST) == 0u || (b.fine_rflags & SM_RFLAG_DEPTH_TEST) == 0u) return false;
            if ((a.fine_rflags2 & SM_FINE_F2_LATE_Z) != 0u || (b.fine_rflags2 & SM_FINE_F2_LATE_Z) != 0u) return false;
            uint32_t dop_a = sm_rflag_depth_op(a.fine_rflags);
            uint32_t dop_b = sm_rflag_depth_op(b.fine_rflags);
            if (dop_a != dop_b || !(dop_a == 1u || dop_a == 3u || dop_a == 4u || dop_a == 6u)) return false;
            for (uint32_t r = 0; r < SM_MAX_MRT; ++r)
                if (a.col_imgs[r] != b.col_imgs[r]) return false;
            return true;
        };
        size_t g0 = 0u;
        while (g0 < total) {
            size_t g1 = g0 + 1u;
            while (g1 < total && can_group_op_first(scb->wave_rt_jobs[g0], scb->wave_rt_jobs[g1])) ++g1;
            if (g1 - g0 >= 2u) {
                std::stable_partition(scb->wave_rt_jobs.begin() + g0, scb->wave_rt_jobs.begin() + g1,
                                      [](const SmWaveRtJob& j) { return !j.is_discard; });
            }
            g0 = g1;
        }
    }
    const bool wdiag = sm_wave_diag_enabled();
    if (wdiag && total >= 1u && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 200u) {
        fprintf(stderr, "[WaveDiag] FLUSH_ALL(reason=%u total=%zu cb=%p):\n", reason_code, total, (void*)scb);
        for (size_t i = 0; i < total; ++i) {
            const auto& j = scb->wave_rt_jobs[i];
            fprintf(stderr, "  job[%zu] slot=%u %ux%u K=%u M=%u nan=%d disc=%d dep=%p col0=%p vp=[%.0f,%.0f,%.0f,%.0f] sc=[%d,%d..%d,%d] tb=[%d..%d,%d..%d]\n",
                    i, j.slot_id, j.W, j.H, j.K, j.M, (int)j.is_nanite, (int)j.is_discard,
                    (void*)j.dep_img, (void*)j.col_imgs[0],
                    j.vp0.x, j.vp0.y, j.vp0.width, j.vp0.height,
                    j.sc_x0, j.sc_y0, j.sc_x1, j.sc_y1,
                    (int)j.tx0, (int)j.tx1, (int)j.ty0, (int)j.ty1);
        }
    }
    static const bool kNoWaveBinHoist  = (false);
    static const bool kNoWaveHizDefer  = (false);
    const uint32_t kBinCtasPerSmAll = sm_config().bin_ctas_per_sm;
    const uint32_t kWaveSplitCtasAll = sm_config().wave_split_ctas;
    const uint32_t max_pers_wgs_all = sm_get_persistent_wgs(scb->dev);
    const bool pers_dh_all = (sm_get_pers_mask(scb->dev) & 0x08u) != 0u;
    std::vector<uint8_t> done(total, 0u);
    std::vector<uint8_t> bin_hoisted(total, 0u);
    std::vector<SmWaveRtJob*> deferred_hiz_jobs;
    deferred_hiz_jobs.reserve(total);
    size_t remaining = total;
    std::vector<SmWaveRtJob*> wave;
    wave.reserve(total);
    while (remaining > 0u) {
        wave.clear();
        for (size_t i = 0; i < total; ++i) {
            if (done[i]) continue;
            bool blocked = false;
            // Strict API FIFO preservation: never jump ahead of an earlier conflicting job!
            for (size_t j = 0; j < i && !blocked; ++j) {
                if (!done[j] && sm_wave_jobs_conflict(scb->wave_rt_jobs[j], scb->wave_rt_jobs[i], allow_atomic_dep))
                    blocked = true;
            }
            for (auto* wj : wave) {
                if (blocked) break;
                if (sm_wave_jobs_conflict(*wj, scb->wave_rt_jobs[i], allow_atomic_dep)) blocked = true;
            }
            if (!blocked) wave.push_back(&scb->wave_rt_jobs[i]);
        }
        if (wave.empty()) {
            for (size_t i = 0; i < total; ++i)
                if (!done[i]) { wave.push_back(&scb->wave_rt_jobs[i]); break; }
        }
        // v2.0 Strike 5.8: Concurrent W.Bin Wave Hoisting across multi-wave same-RT NaniteRT/Shadow jobs!
        // W.Bin ONLY reads clip_verts + conservative hiz_buf and writes per-slot tile_bins/tri_setup!
        if (!kNoWaveBinHoist && remaining > wave.size()) {
            std::vector<size_t> hoist_idxs;
            std::vector<uint8_t> hoist_no_curast;
            hoist_idxs.reserve(remaining);
            hoist_no_curast.reserve(remaining);
            for (size_t i = 0; i < total; ++i) {
                if (done[i] || bin_hoisted[i]) continue;
                const auto& J = scb->wave_rt_jobs[i];
                if (!J.dpx_bin_ok || (J.b_fl2 & 0x10000000u) != 0u) continue;
                bool prebin_hiz = (J.b_fl & 8192u) != 0u;
                if (prebin_hiz && (!J.dep_img || !J.dep_img->hiz_has_occluders)) continue;
                // Ensure no earlier un-done job on same dep_img uses a non-monotonic or opposite depth op,
                // AND track whether any earlier un-done job writes J.dep_img (so hoisted Bin MUST disable CuRast
                // instead of committing micro-tris against stale pre-wave depth_buf into vis_px!).
                bool hiz_safe = true;
                bool has_earlier_dep_write = false;
                if (J.dep_img) {
                    uint32_t jdop = sm_rflag_depth_op(J.fine_rflags);
                    bool jmono = (jdop == 1u || jdop == 3u || jdop == 4u || jdop == 6u);
                    for (size_t j = 0; j < i; ++j) {
                        if (done[j]) continue;
                        const auto& P = scb->wave_rt_jobs[j];
                        bool p_writes_j_dep = (P.dep_img == J.dep_img && P.eff_dwrite);
                        for (uint32_t r = 0; !p_writes_j_dep && r < SM_MAX_MRT; ++r)
                            if (P.col_imgs[r] == J.dep_img) p_writes_j_dep = true;
                        if (!p_writes_j_dep) continue;
                        has_earlier_dep_write = true;
                        if (prebin_hiz && hiz_safe) {
                            uint32_t pdop = sm_rflag_depth_op(P.fine_rflags);
                            if (P.dep_img != J.dep_img || !jmono || (P.fine_rflags & SM_RFLAG_DEPTH_TEST) == 0u ||
                                ((pdop == 1u || pdop == 3u) != (jdop == 1u || jdop == 3u)) ||
                                !(pdop == 1u || pdop == 3u || pdop == 4u || pdop == 6u))
                                hiz_safe = false;
                        }
                    }
                }
                if (hiz_safe) {
                    hoist_idxs.push_back(i);
                    hoist_no_curast.push_back(has_earlier_dep_write ? 1u : 0u);
                }
            }
            // Only hoist if it actually spans >= 2 jobs AND includes at least 1 job outside current wave!
            bool any_in_wave = false, any_after_wave = false;
            for (size_t idx : hoist_idxs) {
                bool in_w = false;
                for (auto* wj : wave) if (wj == &scb->wave_rt_jobs[idx]) { in_w = true; break; }
                if (in_w) any_in_wave = true;
                else      any_after_wave = true;
            }
            if (hoist_idxs.size() >= 2u && any_in_wave && any_after_wave) {
                uint32_t h_sum_k = 0u;
                for (size_t idx : hoist_idxs) h_sum_k += scb->wave_rt_jobs[idx].K;
                {
                    SmXrayGpuScope _xg_hb(scb, 1, "WaveBinHoist(N=%zu K=%u %ux%u)",
                                          hoist_idxs.size(), h_sum_k,
                                          scb->wave_rt_jobs[hoist_idxs[0]].W, scb->wave_rt_jobs[hoist_idxs[0]].H);
                    for (size_t hi = 0; hi < hoist_idxs.size(); ++hi) {
                        size_t idx = hoist_idxs[hi];
                        bool ok = false;
                        sm_wave_emit_one_bin(scb, scb->wave_rt_jobs[idx], hoist_idxs.size(),
                                             max_pers_wgs_all, kBinCtasPerSmAll, kWaveSplitCtasAll, ok,
                                             hoist_no_curast[hi] != 0u);
                        bin_hoisted[idx] = 1u;
                    }
                }
                if (((sm_get_pers_mask(scb->dev) & 0x02u) != 0u)) emit_pure_compute_barrier(scb);
                else                                               emit_bin_to_indirect_barrier(scb);
            }
        }
        bool wave_all_hoisted = true;
        for (auto* wj : wave) {
            if (!bin_hoisted[(size_t)(wj - scb->wave_rt_jobs.data())]) { wave_all_hoisted = false; break; }
        }
        // Check if W.HiZ/VisClear can be safely deferred to one concurrent tail wave (eliminates N-1 FS->HiZ barriers!).
        // CRITICAL: smrast_hiz_update only refreshes each job's sparse `active_tiles`, so skipping or concurrently racing
        // multiple deferred Hi-Z updates targeting the SAME `dep_img` leaves earlier waves' 16x16 tiles with stale tile_hiz!
        // Therefore only defer when each deferred Hi-Z job targets a unique `dep_img` not shared with any other deferred/remaining job.
        bool can_defer_wave_hiz = (!kNoWaveHizDefer && (remaining > wave.size() || !deferred_hiz_jobs.empty()));
        if (can_defer_wave_hiz) {
            for (size_t wi = 0; wi < wave.size(); ++wi) {
                auto* wj = wave[wi];
                if (wj->can_fuse_dep) continue;
                if (!(wj->is_nanite || wj->mode5_atest || (wj->eff_dwrite && wj->can_use_hiz))) continue;
                if (!wj->dep_img || !wj->dep_img->hiz_has_occluders) { can_defer_wave_hiz = false; break; }
                uint32_t wdop = sm_rflag_depth_op(wj->fine_rflags);
                bool wmono = ((wj->fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && (wdop == 1u || wdop == 3u || wdop == 4u || wdop == 6u);
                if (!wmono) { can_defer_wave_hiz = false; break; }
                // Disallow deferral if this wave's dep_img already has a deferred Hi-Z job or appears in another job of this/later wave!
                for (const auto* dj : deferred_hiz_jobs) {
                    if (dj->dep_img == wj->dep_img && dj->do_hiz) { can_defer_wave_hiz = false; break; }
                }
                if (!can_defer_wave_hiz) break;
                for (size_t k = 0; k < total; ++k) {
                    if (done[k]) continue;
                    const auto& Q = scb->wave_rt_jobs[k];
                    if (&Q == wj || Q.dep_img != wj->dep_img) continue;
                    if (wj->do_hiz) { can_defer_wave_hiz = false; break; }
                }
                if (!can_defer_wave_hiz) break;
            }
        }
        if (wdiag && total >= 2u) {
            fprintf(stderr, "  -> WAVE N=%zu jobs=[", wave.size());
            for (size_t wi = 0; wi < wave.size(); ++wi)
                fprintf(stderr, "%s%zu", wi ? "," : "", (size_t)(wave[wi] - scb->wave_rt_jobs.data()));
            fprintf(stderr, "]\n");
        }
        if (g_sm_prof_en) {
            if (wave.size() >= 2u) {
                g_sm_prof.wave_waves_n2p.fetch_add(1, std::memory_order_relaxed);
                g_sm_prof.wave_jobs_in_n2p.fetch_add(wave.size(), std::memory_order_relaxed);
            } else {
                g_sm_prof.wave_waves_n1.fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Wave 3F/3H/3I: Skip 37M-pixel depth Hi-Z rebuild on Depth-Only Mode 5 shadow passes when no LATER-WAVE job uses Hi-Z on dep_img!
        for (auto* wj : wave) {
            size_t idx = (size_t)(wj - scb->wave_rt_jobs.data());
            done[idx] = 1u;
            remaining--;
        }
        for (auto* wj : wave) {
            bool is_m5_do = (wj->mode5_atest && !wj->mode5_vis);
            bool is_end_do = (reason_code == 4u && !wj->has_fs && wj->col_imgs[0] == nullptr);
            if ((is_m5_do || is_end_do) && wj->do_hiz && wj->dep_img) {
                bool later_hiz_user = false;
                for (size_t k = 0; k < total; ++k) {
                    if (done[k]) continue;
                    const auto& Q = scb->wave_rt_jobs[k];
                    if (&Q == wj || Q.dep_img != wj->dep_img) continue;
                    if (Q.can_use_hiz) { later_hiz_user = true; break; }
                }
                if (!later_hiz_user) wj->do_hiz = false;
            }
        }
        sm_wave_exec_stage2_wave(scb, wave, wave_all_hoisted, can_defer_wave_hiz ? &deferred_hiz_jobs : nullptr);
    }
    if (!deferred_hiz_jobs.empty()) {
        // Run ALL deferred VisClears + HiZ updates (each with distinct dep_img) concurrently in a single tail wave!
        SmXrayGpuScope _xg_dh(scb, 7, "WaveHiZTail(N=%zu)", deferred_hiz_jobs.size());
        for (size_t i = 0; i < deferred_hiz_jobs.size(); ++i) {
            const auto* jp = deferred_hiz_jobs[i];
            sm_wave_emit_one_hiz(scb, *jp, deferred_hiz_jobs.size(), max_pers_wgs_all, pers_dh_all, kWaveSplitCtasAll, jp->do_hiz);
        }
        emit_draw_end_barrier(scb);
    }
    scb->wave_rt_jobs.clear();
    scb->wave_ring_writes.clear();
    scb->wave_busy_slot_mask = 0u;
    scb->wave_gfx_sets_clean = false;
    scb->wave_in_flush = false;
}


void sm_wave_push_fs_ds_ref(std::vector<SmWaveFsDsRef>& v, VkDescriptorSet ds, uint32_t set_idx,
                                          const SmPipeline* pipe, uint32_t dyn_cnt, const uint32_t* dyn_offs) {
    if (ds == VK_NULL_HANDLE) return;
    const bool unk = (dyn_cnt > SmBatchedDraw::MAX_DYN) || (dyn_cnt > 0u && dyn_offs == nullptr);
    const uint32_t n = unk ? 0u : dyn_cnt;
    // Fast-path: check last entry first (consecutive draws overwhelmingly share the same DS!)
    if (!v.empty()) {
        auto& b = v.back();
        if (b.ds == ds && b.set_idx == set_idx && b.pipe == pipe && b.dyn_cnt == dyn_cnt && b.dyn_unknown == unk) {
            if (n == 0u) return;
            bool near_ok = true;
            for (uint32_t k = 0; k < n; ++k) {
                uint32_t o = dyn_offs[k];
                uint32_t nmin = std::min(b.dyn_min[k], o);
                uint32_t nmax = std::max(b.dyn_max[k], o);
                if (nmax - nmin > 262144u) { near_ok = false; break; }
            }
            if (near_ok) {
                for (uint32_t k = 0; k < n; ++k) {
                    if (dyn_offs[k] < b.dyn_min[k]) b.dyn_min[k] = dyn_offs[k];
                    if (dyn_offs[k] > b.dyn_max[k]) b.dyn_max[k] = dyn_offs[k];
                }
                return;
            }
        }
    }
    for (auto& e : v) {
        if (e.ds != ds || e.set_idx != set_idx || e.pipe != pipe || e.dyn_cnt != dyn_cnt || e.dyn_unknown != unk) continue;
        if (n == 0u) return;
        bool near_ok = true;
        for (uint32_t k = 0; k < n; ++k) {
            uint32_t o = dyn_offs[k];
            uint32_t nmin = std::min(e.dyn_min[k], o);
            uint32_t nmax = std::max(e.dyn_max[k], o);
            if (nmax - nmin > 262144u) { near_ok = false; break; }
        }
        if (near_ok) {
            for (uint32_t k = 0; k < n; ++k) {
                if (dyn_offs[k] < e.dyn_min[k]) e.dyn_min[k] = dyn_offs[k];
                if (dyn_offs[k] > e.dyn_max[k]) e.dyn_max[k] = dyn_offs[k];
            }
            return;
        }
    }
    SmWaveFsDsRef nr{};
    nr.ds = ds; nr.set_idx = set_idx; nr.pipe = pipe; nr.dyn_cnt = dyn_cnt; nr.dyn_unknown = unk;
    for (uint32_t k = 0; k < n; ++k) { nr.dyn_min[k] = dyn_offs[k]; nr.dyn_max[k] = dyn_offs[k]; }
    v.push_back(nr);
}
void sm_wave_collect_job_fs_read_bufs(SmDevice* dev, SmWaveRtJob& job, const std::vector<SmWaveFsDsRef>& fs_refs) {
    if (!job.has_fs || fs_refs.empty()) return;
    const bool dx12_bar = sm_dx12_barrier_sync_enabled();
    // Opt 10.1: Fast-skip DX12 global bindless sets (bufs_overflow = 0x02u) via lock-free ds_fast_cache without locking dev->mtx!
    if (dx12_bar) {
        bool need_lock = false;
        for (const auto& ref : fs_refs) {
            uint32_t fl = 0u; uint64_t pm = 0ULL; bool ue = false, me = false;
            int r = sm_ds_fast_lookup(dev, ref.ds, fl, pm, ue, me);
            if (r == 0 && me) continue;
            if (r == 1 && (fl & 0x02u) != 0u) continue;
            need_lock = true; break;
        }
        if (!need_lock) return;
    }
    std::lock_guard<std::mutex> lk(dev->mtx);
    for (const auto& ref : fs_refs) {
        const auto* dm = sm_find_ds_meta_locked(dev, ref.ds);
        if (!dm) continue;
        if (dm->bufs_overflow) {
            if (!dx12_bar) job.fs_reads_any_buf = true;
            continue;
        }
        const SmPipeline* fp = ref.pipe;
        const SmPipelineLayout* fpl = fp ? fp->layout : nullptr;
        bool check_all = (!fp || !fp->fs_has_used_bindings);
        for (const auto& br : dm->bufs) {
            if (!check_all) {
                uint64_t bkey = ((uint64_t)ref.set_idx << 32) | (uint64_t)br.binding;
                if (!std::binary_search(fp->fs_used_bindings.begin(), fp->fs_used_bindings.end(), bkey)) continue;
            }
            if (!br.is_dyn) {
                const bool is_tslab = (!br.writable && !br.is_ubo && br.end != UINT64_MAX &&
                                       br.end >= br.off && (br.end - br.off) >= 33554432ULL);
                static std::atomic<uint32_t> g_wave_huge_cnt{0};
                if ((br.end == UINT64_MAX || (br.end > br.off && (br.end - br.off) >= 16777216ULL)) &&
                    sm_wave_diag_enabled() && g_wave_huge_cnt.fetch_add(1, std::memory_order_relaxed) < 8u) {
                    fprintf(stderr, "[WaveDiag] HUGE_BUF(static) buf=%p s=%u b=%u wr=%u ubo=%u arr=%u tslab=%d [%llu..%llu) check_all=%d\n",
                            (void*)br.buf, ref.set_idx, br.binding, br.writable, br.is_ubo, br.is_array, (int)is_tslab,
                            (unsigned long long)br.off, (unsigned long long)br.end, (int)check_all);
                }
                sm_wave_add_fs_read_buf(job, br.buf, br.off, br.end, is_tslab);
            } else {
                bool resolved = false;
                if (!br.is_array && !ref.dyn_unknown && br.end != UINT64_MAX && br.end >= br.off &&
                    fpl && ref.set_idx < fpl->app_dsl_dyn_slots.size()) {
                    for (const auto& ds : fpl->app_dsl_dyn_slots[ref.set_idx]) {
                        if (ds.binding == br.binding && ds.count == 1u && ds.dslot < ref.dyn_cnt && ds.dslot < SmBatchedDraw::MAX_DYN) {
                            VkDeviceSize r_off = br.off + (VkDeviceSize)ref.dyn_min[ds.dslot];
                            VkDeviceSize r_end = br.end + (VkDeviceSize)ref.dyn_max[ds.dslot];
                            sm_wave_add_fs_read_buf(job, br.buf, r_off, r_end, false);
                            resolved = true;
                            break;
                        }
                    }
                }
                if (!resolved) {
                    if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 80u) {
                        fprintf(stderr, "[WaveDiag] WHOLE_BUF(dyn) buf=%p s=%u b=%u arr=%u unk=%d dcnt=%u br=[%llu..%llu) nslots=%zu\n",
                                (void*)br.buf, ref.set_idx, br.binding, br.is_array, (int)ref.dyn_unknown, ref.dyn_cnt,
                                (unsigned long long)br.off, (unsigned long long)br.end,
                                (fpl && ref.set_idx < fpl->app_dsl_dyn_slots.size()) ? fpl->app_dsl_dyn_slots[ref.set_idx].size() : 0u);
                    }
                    sm_wave_add_fs_read_buf(job, br.buf, 0ULL, UINT64_MAX, false);
                }
            }
        }
    }
}

void sm_wave_push_u_ds(std::vector<VkDescriptorSet>& v, VkDescriptorSet ds) {
    if (ds == VK_NULL_HANDLE) return;
    if (!v.empty() && v.back() == ds) return;
    for (VkDescriptorSet x : v) if (x == ds) return;
    v.push_back(ds);
}

void sm_wave_check_vs_img_hazards(SmCommandBuffer* scb, const std::vector<VkDescriptorSet>& vs_img_ds) {
    if (vs_img_ds.empty() || scb->wave_rt_jobs.empty() || scb->wave_in_flush) return;
    auto* dev = scb->dev;
    const bool dx12_bar = sm_dx12_barrier_sync_enabled();
    if (dx12_bar) {
        bool need_lock = false;
        for (VkDescriptorSet ds : vs_img_ds) {
            uint32_t fl = 0u; uint64_t pm = 0ULL; bool ue = false, me = false;
            int r = sm_ds_fast_lookup(dev, ds, fl, pm, ue, me);
            if (r == 0 && me) continue;
            if (r == 1 && (fl & 0x01u) != 0u) continue;
            need_lock = true; break;
        }
        if (!need_lock) return;
    }
    bool hit = false;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        for (VkDescriptorSet ds : vs_img_ds) {
            const auto* dm = sm_find_ds_meta_locked(dev, ds);
            if (!dm) continue;
            if (dm->imgs_overflow) {
                if (!dx12_bar) { hit = true; break; }
                continue;
            }
            for (SmImage* im : dm->imgs) {
                for (const auto& j : scb->wave_rt_jobs)
                    if (sm_wave_job_writes_img(j, im)) { hit = true; break; }
                if (hit) break;
            }
            if (hit) break;
        }
    }
    if (hit) {
        if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 200u)
            fprintf(stderr, "[WaveDiag] FLUSH_VS_IMG cb=%p jobs=%zu\n", (void*)scb, scb->wave_rt_jobs.size());
        sm_wave_flush_all(scb, 1u);
    }
}

void sm_wave_emit_vs_runs(SmCommandBuffer* scb, const SmWaveStage1State& st,
                                 VkPipeline& last_vp, VkPipelineLayout& last_vpl, VkDescriptorSet last_sets[8]) {
    auto* dev = scb->dev;
    auto& S = dev->rast.slot(st.slot_id);
    const uint32_t max_pers_wgs = sm_get_persistent_wgs(dev);
    auto bind_vs_draw_state = [&](const SmBatchedDraw& d) {
        if (d.vs_pipe != last_vp) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_pipe);
            last_vp = d.vs_pipe;
        }
        bool layout_changed = (d.vs_layout != last_vpl);
        if (layout_changed) {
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
    if (g_sm_diag_en) g_sm_prof.vs_runs_total.fetch_add(st.vs_runs.size(), std::memory_order_relaxed);
    for (const auto& run : st.vs_runs) {
        const auto& d0 = *st.dptrs[run.r0];
        bind_vs_draw_state(d0);
        if (run.ws_vs_idx != 0xFFFFFFFFu) {
            uint32_t ctrl_slot = sm_ring_alloc_one(dev, dev->rast.draw_ring);
            auto* ctrl_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + ctrl_slot * sizeof(SmVsParamsUBO));
            SmVsParamsUBO tmp{};
            tmp.vs_pad[0] = (run.len & 0xFFFFu) | (run.ws_vs_idx << 16u);
            tmp.vs_pad[1] = st.meta_base + run.r0;
            memcpy(ctrl_ubo, &tmp, offsetof(SmVsParamsUBO, vs_dyn_ubo_off) + sizeof(tmp.vs_dyn_ubo_off));
            uint32_t vs_dyn_off = ctrl_slot * (uint32_t)sizeof(SmVsParamsUBO);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d0.vs_layout,
                                          d0.sm_set_index, 1, &d0.vs_ds, 1, &vs_dyn_off);
            if ((st.any_ind || st.use_mega_idx_reuse) && st.vs_runs.size() == 1u) {
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_MEGA_VS_IND * 4u);
            } else {
                uint32_t vs_cap = max_pers_wgs * 2u;
                uint32_t min_run_wgs = (st.vs_runs.size() >= 16u) ? 32u :
                                       ((st.vs_runs.size() >= 6u) ? 64u : std::max<uint32_t>(sm_get_effective_sm_count(dev), max_pers_wgs / 2u));
                uint32_t ind_cap = std::min<uint32_t>(vs_cap, std::max<uint32_t>(min_run_wgs, run.len * 16u));
                uint32_t vs_wgs = st.any_ind ? ind_cap : std::min<uint32_t>(vs_cap, std::max<uint32_t>(1u, (run.verts + 127u) / 128u));
                dev->fn.CmdDispatch(scb->real_cb, vs_wgs, 1, 1);
            }
        } else if (st.any_ind) {
            emit_pure_compute_barrier(scb);
            static const uint32_t kZ = 0u;
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_MEGA_VS_BASE * 4u, 4u, &kZ);
            sm_cb_mark_xfer(scb);
            emit_compute_barrier(scb);
            uint32_t ctrl_slot = sm_ring_alloc_one(dev, dev->rast.draw_ring);
            auto* ctrl_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + ctrl_slot * sizeof(SmVsParamsUBO));
            SmVsParamsUBO tmp{};
            tmp.vs_pad[0] = (run.len & 0xFFFFu);
            tmp.vs_pad[1] = st.meta_base + run.r0;
            memcpy(ctrl_ubo, &tmp, offsetof(SmVsParamsUBO, vs_dyn_ubo_off) + sizeof(tmp.vs_dyn_ubo_off));
            uint32_t vs_dyn_off = ctrl_slot * (uint32_t)sizeof(SmVsParamsUBO);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d0.vs_layout,
                                          d0.sm_set_index, 1, &d0.vs_ds, 1, &vs_dyn_off);
            dev->fn.CmdDispatch(scb->real_cb, std::min(max_pers_wgs, sm_get_effective_sm_count(dev)), 1, 1);
        } else {
            for (uint32_t i = run.r0; i < run.r0 + run.len; ++i) {
                const auto& d = *st.dptrs[i];
                if (i > run.r0) bind_vs_draw_state(d);
                if ((st.is_nanite || st.need_mat_slots) && d.vs_owner_pipe &&
                    (d.vs_owner_pipe->vs_batched_push_ok || d.vs_owner_pipe->vs_bindless_ok)) {
                    reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->vs_pad[1] = st.bp_base + i;
                }
                uint32_t vs_dyn_off = d.vs_slot * (uint32_t)sizeof(SmVsParamsUBO);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                              d.sm_set_index, 1, &d.vs_ds, 1, &vs_dyn_off);
                dev->fn.CmdDispatch(scb->real_cb, (d.total_verts + 127u) / 128u, 1, 1);
            }
        }
    }
    scb->comp_state_dirty = true;
}

bool sm_wave_prep_fip_one(SmCommandBuffer* scb, SmDrawBatch& B, SmWaveStage1State& st,
                                 std::vector<VkDescriptorSet>& out_vs_img_ds) {
    if (!B.active || B.draws.empty() || B.slot_id == 0u) return false;
    auto* dev = scb->dev;
    auto& S = dev->rast.slot(B.slot_id);
    const bool mdi_compact = (B.is_mdi_gpu_compact && B.draws.size() == 1u && B.mdi_draw_count > 1u &&
                              dev->rast.mdi_compact_pipe != VK_NULL_HANDLE);
    const uint32_t K = mdi_compact ? B.mdi_draw_count : (uint32_t)B.draws.size();
    const uint32_t K_cpu = (uint32_t)B.draws.size();
    const uint32_t cap_tiles = S.tiles_x * S.tiles_y;
    const uint32_t max_pers_wgs = sm_get_persistent_wgs(dev);
    const uint32_t pmask = sm_get_pers_mask(dev);
    const bool pers_mega = (pmask & 0x01u) != 0u;
    const bool is_single_small = (!B.is_indirect && !B.fs_has_discard && K == 1u && B.draws[0].total_tris <= 24u);
    const bool batch_has_fs = (B.fs_owner_pipe && B.fs_owner_pipe->fs_comp_pipe != VK_NULL_HANDLE);
    const uint32_t fine_dop = sm_rflag_depth_op(B.fine_rflags);
    static const bool kNoDirectDepth = (sm_config().no_direct_depth);
    const bool direct_depth_only = (!kNoDirectDepth && sm_get_raster_path_mode() != SmRasterPathMode::REFERENCE &&
                                    !is_single_small && (B.is_indirect || B.accum_tris >= 64u) &&
                                    !batch_has_fs && !B.is_blend_peel && !B.fs_has_discard &&
                                    !B.eff_stest && B.eff_dwrite && B.dep_img != nullptr &&
                                    (!B.dep_img->linear_aliased || B.dep_img->row_stride_px == B.W) &&
                                    (B.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u && (B.fine_rflags2 & SM_FINE_F2_DIRECT_DEPTH_WRITE) == 0u &&
                                    (fine_dop == 1u || fine_dop == 3u || fine_dop == 4u || fine_dop == 6u) &&
                                    (uint64_t)B.W * (uint64_t)B.H <= 16384ULL);
    const bool batch_early_stn = ((B.stn_flags & 1u) != 0u) && !direct_depth_only && batch_has_fs;
    if (!pers_mega || is_single_small || direct_depth_only || B.is_blend_peel || batch_early_stn) return false;

    static const bool kNoEqualKdp1    = (false);
    const bool equal_disc_1lay = (!kNoEqualKdp1 && B.fs_has_discard && batch_has_fs &&
                                  !B.eff_dwrite && ((B.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && fine_dop == 2u);
    const uint64_t vis_cap_px = S.vis_cap_px ? S.vis_cap_px : ((uint64_t)S.cur_w * (uint64_t)S.cur_h);
    const int stn_wo_mode = sm_stn_writeonly_mode(B.eff_stest, B.stn_front_cfg, B.stn_back_cfg);
    const bool m5_dop_ok = ((B.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && (fine_dop == 1u || fine_dop == 3u || fine_dop == 4u || fine_dop == 6u);
    const bool m5_vis_one = B.has_col_rt;
    const bool m5_ro_d_one = (!B.eff_dwrite && m5_vis_one && !B.is_blend_peel);
    const bool m5_stn_ok_one = m5_ro_d_one ? sm_stn_ro_depth_ok(B.eff_stest, B.stn_front_cfg, B.stn_back_cfg)
                                           : (m5_vis_one ? (stn_wo_mode == 0 || stn_wo_mode == 1) : (stn_wo_mode == 0));
    bool use_mode5_atest = (sm_mode5_enabled() && dev->has_bda && B.fs_has_discard && batch_has_fs && !equal_disc_1lay &&
                            (B.eff_dwrite || m5_ro_d_one) && m5_dop_ok && (B.fine_rflags & SM_RFLAG_MSAA_2X_PACKED) == 0u &&
                            (B.fs_extra_cfg & 1024u) == 0u &&
                            S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL &&
                            B.fs_owner_pipe->fs_mode5_atest_ok && !B.fs_owner_pipe->fs_writes_depth &&
                            !B.fs_owner_pipe->fs_sem.has_side_effects() &&
                            m5_stn_ok_one && (!m5_vis_one || ((uint64_t)B.W * (uint64_t)B.H <= vis_cap_px)));
    if (use_mode5_atest) {
        VkPipeline m5p = sm_get_fs_mode_pipe(dev, B.fs_owner_pipe, 5u, false);
        if (m5p == VK_NULL_HANDLE || m5p == B.fs_owner_pipe->fs_comp_pipe) use_mode5_atest = false;
    }
    bool use_mode4_single = false;
    uint32_t w_m4_vm = 0u;
    if (B.fs_has_discard && batch_has_fs && !equal_disc_1lay && !use_mode5_atest) {
        if (dev->has_bda && S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL &&
            (!B.eff_stest || (B.dep_img != nullptr && B.dep_img->stencil_buf != VK_NULL_HANDLE)) &&
            (B.fs_owner_pipe->fs_fused_blend_ok || B.fs_owner_pipe->fs_fused_depth_ok)) {
            w_m4_vm = sm_m4_var_mask(B.eff_stest, (B.dep_img != nullptr && B.dep_img->stencil_buf != VK_NULL_HANDLE),
                                     B.eff_dwrite, B.eff_dtest,
                                     ((B.fine_rflags & SM_RFLAG_DEPTH_BOUNDS_EN) != 0u) || ((B.fs_ubo_cpu.extra_cfg & 512u) != 0u),
                                     B.dep_img != nullptr, B.fs_ubo_cpu.extra_cfg,
                                     (B.fs_ubo_cpu.extra_cfg2 & 256u) != 0u);
            VkPipeline m4p = sm_get_fs_m4_pipe(dev, B.fs_owner_pipe, w_m4_vm, false);
            if (m4p != VK_NULL_HANDLE && m4p != B.fs_owner_pipe->fs_comp_pipe) use_mode4_single = true;
        }
        if (!use_mode4_single) return false;
    }

    bool any_side_fx = (B.fs_owner_pipe && B.fs_owner_pipe->fs_sem.has_side_effects());
    int32_t min_x = INT32_MAX, min_y = INT32_MAX, max_x = 0, max_y = 0;
    thread_local std::vector<VkDescriptorSet> fs_ds_list;
    thread_local std::vector<SmWaveFsDsRef> fs_buf_refs;
    fs_ds_list.clear();
    fs_buf_refs.clear();
    if (batch_has_fs) {
        const SmPipeline* fp = B.fs_owner_pipe;
        uint32_t fmask = fp ? fp->fs_used_set_mask : 0xFFu;
        uint32_t nbl = fp ? (fp->fs_used_set_mask & ~fp->fs_bindless_set_mask) : 0xFFu;
        for (uint32_t s = 0; s < 8u; ++s) {
            if ((B.fs_app_set_mask & (1u << s)) && (fmask & (1u << s))) {
                if (nbl & (1u << s)) {
                    sm_wave_push_u_ds(fs_ds_list, B.fs_app_sets[s]);
                    if (!(fp && fp->fs_batched_dyn_ubo_ok && s == fp->fs_dyn_ubo_set))
                        sm_wave_push_fs_ds_ref(fs_buf_refs, B.fs_app_sets[s], s, fp, B.fs_app_dyn_cnt[s], B.fs_app_dyn_off[s]);
                }
            }
        }
    }
    const bool fip_one_per_draw_du = (batch_has_fs && B.fs_owner_pipe && B.fs_owner_pipe->fs_batched_dyn_ubo_ok &&
                                      B.fs_owner_pipe->fs_dyn_ubo_set < 8u &&
                                      (B.fs_app_set_mask & (1u << B.fs_owner_pipe->fs_dyn_ubo_set)) != 0u &&
                                      (B.fs_owner_pipe->fs_bindless_set_mask & (1u << B.fs_owner_pipe->fs_dyn_ubo_set)) == 0u);
    for (uint32_t i = 0; i < K_cpu; ++i) {
        const auto& d = B.draws[i];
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
        if (fip_one_per_draw_du) {
            uint32_t du_s = B.fs_owner_pipe->fs_dyn_ubo_set;
            if (d.app_set_mask & (1u << du_s))
                sm_wave_push_fs_ds_ref(fs_buf_refs, B.fs_app_sets[du_s], du_s, B.fs_owner_pipe, d.app_dyn_cnt[du_s], d.app_dyn_off[du_s]);
        }
        if (batch_has_fs && B.fs_owner_pipe->fs_bindless_ok) {
            uint32_t bm = B.fs_owner_pipe->fs_bindless_set_mask & d.app_set_mask;
            for (uint32_t s = 0; s < 8u && bm; ++s) {
                if (bm & (1u << s)) {
                    sm_wave_push_u_ds(fs_ds_list, d.app_sets[s]);
                    sm_wave_push_fs_ds_ref(fs_buf_refs, d.app_sets[s], s, B.fs_owner_pipe, d.app_dyn_cnt[s], d.app_dyn_off[s]);
                }
            }
        }
    }
    if (any_side_fx) return false;
    sm_wave_check_vs_img_hazards(scb, out_vs_img_ds);
    if (batch_has_fs && !scb->wave_rt_jobs.empty()) sm_wave_check_vs_img_hazards(scb, fs_ds_list);

    bool can_hopper_fip = !mdi_compact && dev->hopper.ready && dev->hopper.fn_fused_ip &&
                          dev->rast.mega_ind_bda_ptr != nullptr && K <= 2048u;
    if (can_hopper_fip && B.is_indirect) {
        for (uint32_t i = 0; i < K_cpu; ++i) {
            const auto& d = B.draws[i];
            if (d.ind_w_off != 0xFFFFFFFFu &&
                (d.ind_buf_bda == 0ULL || (d.count_w_off != 0xFFFFFFFFu && d.cnt_buf_bda == 0ULL))) {
                can_hopper_fip = false; break;
            }
        }
    }
    // v2.0 Step 4.2 / Strike 5.9: O(K) already-sorted check + 16B key-pair sort (10x faster than field-by-field compare!)
    static const bool kNoVsSort = (sm_config().no_vs_sort);
    st.dptrs.resize(K_cpu);
    for (uint32_t i = 0; i < K_cpu; ++i) st.dptrs[i] = &B.draws[i];
    if (!mdi_compact && !kNoVsSort && K >= 4u && (!batch_has_fs || fine_dop == 1u || fine_dop == 4u)) {
        bool already_sorted = true;
        if (can_hopper_fip) {
            uint64_t prev_k = st.dptrs[0]->vs_run_key;
            for (uint32_t i = 1u; i < K; ++i) {
                uint64_t cur_k = st.dptrs[i]->vs_run_key;
                if (cur_k < prev_k) { already_sorted = false; break; }
                prev_k = cur_k;
            }
        } else {
            already_sorted = false;
        }
        if (!already_sorted) {
            if (can_hopper_fip) {
                struct KeyIdx { uint64_t key; uint32_t idx; };
                thread_local std::vector<KeyIdx> ki;
                ki.resize(K);
                for (uint32_t i = 0; i < K; ++i) ki[i] = {st.dptrs[i]->vs_run_key, i};
                std::stable_sort(ki.begin(), ki.end(), [](const KeyIdx& a, const KeyIdx& b) { return a.key < b.key; });
                for (uint32_t i = 0; i < K; ++i) st.dptrs[i] = &B.draws[ki[i].idx];
            } else {
                const uint8_t* pbase_w1 = scb->batch_push_pool.empty() ? nullptr : scb->batch_push_pool.data();
                std::stable_sort(st.dptrs.begin(), st.dptrs.end(), [pbase_w1](const SmBatchedDraw* a, const SmBatchedDraw* b) {
                    if (a->ind_prep_ds != b->ind_prep_ds) return a->ind_prep_ds < b->ind_prep_ds;
                    return sm_vs_run_less(*a, *b, pbase_w1);
                });
            }
        }
        if (!B.is_indirect) {
            uint32_t cv_cur = 0u, ts_cur = 0u;
            for (uint32_t i = 0; i < K; ++i) {
                auto& d = *const_cast<SmBatchedDraw*>(st.dptrs[i]);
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

    if (g_sm_prof_en) {
        g_sm_prof.mega_batches.fetch_add(1, std::memory_order_relaxed);
        g_sm_prof.mega_draws_merged.fetch_add(K, std::memory_order_relaxed);
        if (B.fs_owner_pipe && B.fs_owner_pipe->fs_bindless_ok)
            g_sm_prof.bindless_draws.fetch_add(K, std::memory_order_relaxed);
    }

    bool need_fs_mat = (B.fs_owner_pipe && (B.fs_owner_pipe->fs_batched_push_ok ||
                                            B.fs_owner_pipe->fs_batched_dyn_ubo_ok ||
                                            B.fs_owner_pipe->fs_bindless_ok));
    bool any_vs_push = false, any_vs_bl = false;
    for (uint32_t i = 0; i < K_cpu; ++i) {
        const SmPipeline* vp = st.dptrs[i]->vs_owner_pipe;
        if (vp && vp->vs_batched_push_ok) any_vs_push = true;
        if (vp && vp->vs_bindless_ok) any_vs_bl = true;
        if (any_vs_push && any_vs_bl) break;
    }
    bool need_mat_slots = need_fs_mat || any_vs_push || any_vs_bl;
    const bool mdi_shared_bp = (mdi_compact && !batch_has_fs && need_mat_slots);
    uint32_t bp_base = 0u;
    bool copy_push_cfg = false, copy_dyn_cfg = false, copy_bl_mat_cfg = false;
    if (need_mat_slots) {
        bp_base = sm_ring_alloc_range(dev, dev->rast.batch_meta_ring, mdi_shared_bp ? 1u : K);
        bool copy_push = any_vs_push || (B.fs_owner_pipe && B.fs_owner_pipe->fs_batched_push_ok);
        bool copy_dyn  = (B.fs_owner_pipe && B.fs_owner_pipe->fs_batched_dyn_ubo_ok);
        bool copy_fs_bl = (B.fs_owner_pipe && B.fs_owner_pipe->fs_bindless_ok);
        copy_push_cfg = copy_push;
        copy_dyn_cfg = copy_dyn;
        copy_bl_mat_cfg = (copy_fs_bl || any_vs_bl);
        for (uint32_t i = 0; i < K_cpu; ++i) {
            const auto& d = *st.dptrs[i];
            if (copy_push && d.push_size > 0) {
                if (const uint8_t* dp = sm_bd_push_ptr(scb, d))
                    memcpy((uint8_t*)dev->rast.batch_push_ptr + (size_t)(bp_base + i) * 128u, dp, std::min(d.push_size, 128u));
            }
            if (copy_dyn)
                dev->rast.batch_dyn_off_ptr[bp_base + i] = d.fs_dyn_ubo_byte_off;
            bool copy_vs_bl = (d.vs_owner_pipe && d.vs_owner_pipe->vs_bindless_ok);
            if (const SmBindlessMatEntry* mp = sm_bd_mat_ptr(scb, d)) {
                if (copy_vs_bl) memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), mp, sizeof(SmBindlessMatEntry));
                else if (copy_fs_bl) memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), mp, offsetof(SmBindlessMatEntry, vs_ubo_lo));
            }
        }
        if (B.fs_owner_pipe) {
            auto* fup = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO));
            fup->batch_push_base = bp_base;
            if (B.fs_ubo_cpu.vert_stride_vec4 != B.vert_stride_vec4) {
                fup->vert_stride_vec4 = B.vert_stride_vec4;
                B.fs_ubo_cpu.vert_stride_vec4 = B.vert_stride_vec4;
            }
        }
    } else if (B.fs_owner_pipe && B.fs_ubo_cpu.vert_stride_vec4 != B.vert_stride_vec4) {
        reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO))->vert_stride_vec4 = B.vert_stride_vec4;
        B.fs_ubo_cpu.vert_stride_vec4 = B.vert_stride_vec4;
    }

    uint32_t meta_base = sm_ring_alloc_range(dev, dev->rast.mega_meta_ring, K);
    const bool can_idx_reuse = !mdi_compact && sm_idx_reuse_enabled(dev, B.slot_id);
    bool any_idx_elig = false;
    uint32_t idx_elig_tris = 0u;
    // v2.0 Step 4.3 / Strike 5.9: Hoist random vs_ubo_ptr stride patches OUT of sequential WC mega_meta_ptr stream!
    for (uint32_t i = 0; i < K_cpu; ++i) {
        const auto& d = *st.dptrs[i];
        if (d.vs_owner_pipe && d.vs_owner_pipe->vert_stride_vec4 != B.vert_stride_vec4) {
            reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->vert_stride_vec4 = B.vert_stride_vec4;
        }
    }
    for (uint32_t i = 0; i < K_cpu; ++i) {
        const auto& d = *st.dptrs[i];
        SmMegaDrawMeta mm{};
        mm.ind_w_off       = d.ind_w_off;      mm.count_w_off     = d.count_w_off;
        mm.draw_idx        = d.draw_idx;       mm.vs_ubo_slot     = d.vs_slot;
        mm.indexed         = d.indexed;        mm.topo_code       = d.topo_code;
        mm.bin_rflags      = d.bin_rflags;
        mm.bin_rflags2     = d.bin_rflags2 | (B.fs_has_discard ? 4u : 0u);
        mm.vp_x            = d.vp.x;           mm.vp_y            = d.vp.y;
        mm.vp_w            = d.vp.width;       mm.vp_h            = d.vp.height;
        mm.vp_min_d        = d.vp.minDepth;    mm.vp_max_d        = d.vp.maxDepth;
        mm.sc_x0           = d.sc_x0;          mm.sc_y0           = d.sc_y0;
        mm.sc_x1           = d.sc_x1;          mm.sc_y1           = d.sc_y1;
        mm.dbias_const     = d.dbias_const;    mm.dbias_slope     = d.dbias_slope; mm.dbias_clamp = d.dbias_clamp;
        mm.min_db          = d.min_db;         mm.max_db          = d.max_db;
        mm.total_verts     = d.total_verts;    mm.total_tris      = d.total_tris;
        mm.tris_per_inst   = std::max(d.tris_per_inst, 1u);
        mm.verts_per_inst  = std::max(d.verts_per_inst, 1u);
        mm.clip_vert_base  = d.clip_vert_base; mm.tri_setup_base  = d.tri_setup_base;
        mm.tri_prefix_end  = d.tri_setup_base + d.total_tris;
        mm.vert_prefix_end = d.clip_vert_base + d.total_verts;
        mm.mat_meta_slot   = bp_base + i;
        memcpy(dev->rast.mega_meta_ptr + (meta_base + i), &mm, sizeof(SmMegaDrawMeta));
    }
    if (!mdi_compact && dev->rast.mega_ind_bda_ptr) {
        uint64_t* bda_dst = dev->rast.mega_ind_bda_ptr + (size_t)meta_base * 2u;
        for (uint32_t i = 0; i < K_cpu; ++i) {
            const auto& d = *st.dptrs[i];
            bda_dst[(size_t)i * 2u + 0u] = d.ind_buf_bda;
            bda_dst[(size_t)i * 2u + 1u] = d.cnt_buf_bda;
        }
    }
    if (can_idx_reuse) {
        for (uint32_t i = 0; i < K_cpu; ++i) {
            const auto& d = *st.dptrs[i];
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
    const bool use_mega_idx_reuse = can_idx_reuse && any_idx_elig && (B.is_indirect || idx_elig_tris >= 128u);

    auto same_vs_run = [&](const SmBatchedDraw& a, const SmBatchedDraw& b) -> bool { return sm_vs_run_same(a, b, scb->batch_push_pool.empty() ? nullptr : scb->batch_push_pool.data()); };
    uint32_t num_ws_vs_runs = 0u;
    st.vs_runs.clear();
    st.vs_runs.reserve(16);
    if (mdi_compact) {
        st.vs_runs.push_back({0u, K, 0u, 0u});
        num_ws_vs_runs = 1u;
    } else {
        for (uint32_t i = 0; i < K; ) {
            uint32_t j = i + 1u;
            uint32_t rv = st.dptrs[i]->total_verts;
            while (j < K && same_vs_run(*st.dptrs[i], *st.dptrs[j])) { rv += st.dptrs[j]->total_verts; ++j; }
            uint32_t len = j - i;
            uint32_t ws_idx = 0xFFFFFFFFu;
            if ((B.is_indirect || use_mega_idx_reuse || len >= 2u) && num_ws_vs_runs < SM_DC_WS_MEGA_VS_MAX) ws_idx = num_ws_vs_runs++;
            st.vs_runs.push_back({i, len, rv, ws_idx});
            i = j;
        }
    }

    // Emit Stage 1A (GPU MDI Compaction / FusedIP / Reset+IndPrep+IdxScan) WITHOUT trailing barrier!
    bool hopper_fip_done = false;
    bool used_xfer = false;
    if (mdi_compact) {
        const auto& d0_c = *st.dptrs[0];
        uint32_t topo_c = d0_c.topo_code & 0xFFu;
        uint32_t icp_c  = (d0_c.topo_code >> 8u) & 0xFFu;
        uint32_t pcfg   = (B.mdi_indexed ? 1u : 0u) |
                          ((topo_c & 0xFFu) << 1u) |
                          ((icp_c & 0xFFu) << 9u) |
                          ((copy_push_cfg && !mdi_shared_bp) ? (1u << 17u) : 0u) |
                          ((copy_dyn_cfg && !mdi_shared_bp) ? (1u << 18u) : 0u) |
                          ((copy_bl_mat_cfg && !mdi_shared_bp) ? (1u << 19u) : 0u) |
                          (B.fs_has_discard ? (1u << 20u) : 0u) |
                          (mdi_shared_bp ? (1u << 21u) : 0u);
        uint32_t mdi_gen = dev->rast.mdi_gen_cursor.fetch_add(1u, std::memory_order_relaxed);
        if (mdi_gen == 0u) mdi_gen = dev->rast.mdi_gen_cursor.fetch_add(1u, std::memory_order_relaxed);
        struct {
            uint64_t ind_bda, count_bda, mega_meta_bda, vs_ubo_bda, tile_count_bda, disp_cmds_bda;
            uint64_t batch_push_bda, batch_dyn_bda, bindless_mat_bda;
            uint32_t meta_base, vslot_base, bp_base, mdi_count, mdi_base_draw_id, ind_stride_words;
            uint32_t packed_cfg, max_draw_verts, max_draw_tris, meta_idx, mdi_gen;
        } mpc = {
            B.mdi_ind_bda, B.mdi_cnt_bda, dev->rast.mega_meta_bda, dev->rast.vs_ubo_bda,
            S.tile_count_bda, S.ind_disp_bda,
            dev->rast.batch_push_bda, dev->rast.batch_dyn_off_bda, dev->rast.bindless_mat_bda,
            meta_base, B.mdi_vslot_base, bp_base, K, B.mdi_base_draw_id, B.mdi_stride_words,
            pcfg, B.extra_v_base, B.extra_t_base, cap_tiles, mdi_gen
        };
        uint32_t mdi_ctas = (K >= 256u && dev->pd && dev->pd->profile.persistent_wgs >= 32u)
                          ? std::min<uint32_t>((K + 255u) >> 8u, 8u) : 1u;
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.mdi_compact_pipe);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.mdi_compact_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
        dev->fn.CmdDispatch(scb->real_cb, mdi_ctas, 1u, 1u);
        hopper_fip_done = true;
    } else if (can_hopper_fip && (B.is_indirect || use_mega_idx_reuse)) {
        uint32_t fip_flags = (use_mega_idx_reuse ? 1u : 0u) | (B.is_indirect ? 4u : 0u);
        hopper_fip_done = sm_hopper_try_fused_indprep_idxscan(
            scb, meta_base, K, B.extra_v_base, B.extra_t_base, cap_tiles, num_ws_vs_runs, 0u, fip_flags, B.slot_id);
    }
    if (!hopper_fip_done) {
        if (!B.is_indirect) {
            if (S.direct_reset_ds) {
                uint32_t rflags_rst = 2u;
                struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } rpc = {
                    0u, 0u, cap_tiles, rflags_rst, 0u, B.accum_verts, B.accum_tris,
                    0xFFFFFFFFu, 0u, 0xFFFFFFF9u, num_ws_vs_runs
                };
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &S.direct_reset_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
                dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
            } else {
                if (scb->barriers.comp_for(smrast::icd::kStageTransfer)) emit_compute_barrier(scb);
                static const uint32_t kZeroMeta[2] = {0u, 0u};
                static const uint32_t kZeroActiveAndBatch[8] = {0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
                dev->fn.CmdUpdateBuffer(scb->real_cb, S.tile_count_buf, (VkDeviceSize)cap_tiles * 4, 8, kZeroMeta);
                dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, 32, 32, kZeroActiveAndBatch);
                uint32_t ws_init[32] = {0u};
                ws_init[SM_DC_MEGA_TOTAL_TRIS - SM_DC_WS_BASE] = B.accum_tris;
                ws_init[SM_DC_MEGA_TOTAL_VERTS - SM_DC_WS_BASE] = B.accum_verts;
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
        } else {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
            for (uint32_t r0 = 0; r0 < K; ) {
                VkDescriptorSet run_ds = VK_NULL_HANDLE;
                uint32_t r1 = r0;
                while (r1 < K) {
                    VkDescriptorSet ds_i = st.dptrs[r1]->ind_prep_ds;
                    if (ds_i != VK_NULL_HANDLE) { if (!run_ds) run_ds = ds_i; else if (ds_i != run_ds) break; }
                    ++r1;
                }
                if (!run_ds) for (uint32_t q = 0; q < K; ++q) if (st.dptrs[q]->ind_prep_ds) { run_ds = st.dptrs[q]->ind_prep_ds; break; }
                if (r0 > 0u) emit_pure_compute_barrier(scb);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &run_ds, 0, nullptr);
                struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } ipc = {
                    meta_base, r1 - r0, cap_tiles, 0u, 0u, B.extra_v_base, B.extra_t_base,
                    0xFFFFFFFFu, r0, 0xFFFFFFFAu, (r0 == 0u) ? num_ws_vs_runs : 0u
                };
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
                dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
                r0 = r1;
            }
        }
        if (use_mega_idx_reuse) {
            if (used_xfer) { emit_compute_barrier(scb); used_xfer = false; }
            else emit_pure_compute_barrier(scb);
            uint32_t scan_wgs = std::clamp<uint32_t>(K, 1u, max_pers_wgs);
            SmIdxScanPC spc = { 1u, meta_base, K, scan_wgs, B.extra_v_base, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pl, 0, 1, &S.idx_scan_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.idx_scan_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
            dev->fn.CmdDispatch(scb->real_cb, scan_wgs, 1, 1);
        }
    }

    // Build Stage 2 SmWaveRtJob
    st.is_nanite = false;
    st.any_ind = B.is_indirect;
    st.use_mega_idx_reuse = use_mega_idx_reuse;
    st.need_mat_slots = need_mat_slots;
    st.used_xfer = used_xfer;
    st.can_defer_rt = !(B.fs_owner_pipe && B.fs_owner_pipe->fs_sem.has_side_effects());
    st.slot_id = B.slot_id;
    st.meta_base = meta_base;
    st.bp_base = bp_base;
    st.K = K;

    const auto& d0 = *st.dptrs[0];
    bool uni_state = true;
    bool uber_ok = !B.fs_has_discard;
    bool dpx_bin_ok = true;
    bool all_dd_ok = true;
    for (uint32_t i = 0; i < K_cpu; ++i) {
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
        if (dpx_bin_ok && (topo > 2u || (di.bin_rflags & (65536u | 131072u)) != 0u ||
                           (di.bin_rflags & 1572864u) == 1572864u ||
                           (di.bin_rflags2 & (8u | 16u | 131072u | 262144u | SM_BIN_F2_LAYER_FROM_ATTR)) != 0u)) dpx_bin_ok = false;
        if (uber_ok && (topo > 2u || (di.bin_rflags & (65536u | 131072u)) != 0u ||
                        (di.bin_rflags & 1572864u) == 1572864u ||
                        ((di.bin_rflags2 >> 5u) & 0xFu) != 0u || ((di.bin_rflags2 >> 19u) & 7u) != 0u ||
                        (di.bin_rflags2 & (131072u | SM_BIN_F2_LAYER_FROM_ATTR)) != 0u)) uber_ok = false;
        if (all_dd_ok && ((di.bin_rflags & 8u) == 0u || ((di.bin_rflags >> 4u) & 7u) != fine_dop ||
                          (di.bin_rflags2 & (1u | 2048u | SM_BIN_F2_LAYER_FROM_ATTR)) != 0u)) all_dd_ok = false;
    }
    static const bool kNoDirectDepthCurast = (false);
    bool can_fuse_dep = (!batch_has_fs && B.eff_dwrite && B.dep_img != nullptr &&
                         (B.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u && (fine_dop == 1u || fine_dop == 3u || fine_dop == 4u || fine_dop == 6u));
    uint32_t fuse_bits = sm_fine_fuse_depth_bits(can_fuse_dep, B.can_use_hiz);
    bool skip_curast_ts = (can_fuse_dep && !B.eff_stest && !B.fs_has_discard);
    bool direct_depth_curast = (!kNoDirectDepthCurast && skip_curast_ts && all_dd_ok &&
                                (B.fine_rflags & SM_RFLAG_DEPTH_BOUNDS_EN) == 0u && (B.fine_rflags2 & SM_FINE_F2_LATE_Z) == 0u);
    auto& J = st.rt_job;
    J = SmWaveRtJob{};
    J.is_nanite = false;
    J.is_indirect = B.is_indirect;
    J.is_discard = B.fs_has_discard;
    J.use_mega_idx_reuse = use_mega_idx_reuse;
    J.can_fuse_dep = can_fuse_dep;
    J.do_hiz = B.eff_dwrite && B.can_use_hiz;
    J.eff_dwrite = B.eff_dwrite;
    J.can_use_hiz = B.can_use_hiz;
    J.has_fs = batch_has_fs;
    J.dpx_bin_ok = dpx_bin_ok;
    J.uber_ok = uber_ok && !use_mode5_atest && !use_mode4_single;
    J.slot_id = B.slot_id;
    J.meta_base = meta_base;
    J.K = K;
    J.M = 1u;
    J.total_tris = B.accum_tris;
    J.vert_stride_vec4 = B.vert_stride_vec4;
    J.W = B.W; J.H = B.H; J.tx = B.tx; J.ty = B.ty; J.cap_tiles = cap_tiles;
    J.extra_v_base = B.extra_v_base; J.extra_t_base = B.extra_t_base;
    J.b_fl  = uni_state ? d0.bin_rflags : B.fine_rflags;
    J.b_fl2 = (uni_state ? (d0.bin_rflags2 | 65536u) : 0u) | 32768u |
              (B.fs_has_discard ? 4u : 0u) |
              (use_mega_idx_reuse ? 4194304u : 0u) |
              (skip_curast_ts ? 67108864u : 0u) |
              (direct_depth_curast ? (0x10000000u | (J.do_hiz ? 0x20000000u : 0u)) : 0u);
    J.fine_rflags = B.fine_rflags;
    J.fine_rflags2 = B.fine_rflags2;
    J.fuse_bits = fuse_bits;
    J.fine_pm = 0u;
    J.kDP = 1u;
    J.mode5_atest = use_mode5_atest;
    J.mode5_vis   = use_mode5_atest && m5_vis_one;
    J.mode4_single = use_mode4_single;
    J.m4_var_mask  = w_m4_vm;
    J.num_lay_passes = (use_mode5_atest && m5_vis_one) ? 2u : 1u;
    J.min_db = B.min_db; J.max_db = B.max_db;
    J.vp0 = d0.vp;
    J.sc_x0 = d0.sc_x0; J.sc_y0 = d0.sc_y0; J.sc_x1 = d0.sc_x1; J.sc_y1 = d0.sc_y1;
    J.dbias_const = d0.dbias_const; J.dbias_slope = d0.dbias_slope; J.dbias_clamp = d0.dbias_clamp; J.line_width = d0.line_width;
    J.d0_min_db = d0.min_db; J.d0_max_db = d0.max_db;
    J.bin_ds = B.bin_ds; J.fine_ds = B.fine_ds; J.dep_ds = B.dep_ds; J.hiz_ds = B.hiz_ds;
    J.dep_img = B.dep_img;
    for (uint32_t r = 0; r < SM_MAX_MRT; ++r) J.col_imgs[r] = B.col_imgs[r];
    if (max_x > min_x && max_y > min_y) {
        J.tx0 = (int16_t)(std::max(0, min_x) >> 4);
        J.ty0 = (int16_t)(std::max(0, min_y) >> 4);
        J.tx1 = (int16_t)((max_x + 15) >> 4);
        J.ty1 = (int16_t)((max_y + 15) >> 4);
    } else {
        J.tx0 = 0; J.ty0 = 0; J.tx1 = (int16_t)B.tx; J.ty1 = (int16_t)B.ty;
    }
    if (batch_has_fs) {
        SmWaveMatRec mr{};
        mr.fs_owner_pipe = B.fs_owner_pipe;
        mr.fs_ds = B.fs_ds;
        mr.fs_app_set_mask = B.fs_app_set_mask;
        for (uint32_t s = 0; s < 8u; ++s) {
            mr.fs_app_sets[s] = B.fs_app_sets[s];
            mr.fs_app_dyn_cnt[s] = B.fs_app_dyn_cnt[s];
            for (uint32_t k = 0; k < SmBatchedDraw::MAX_DYN; ++k) mr.fs_app_dyn_off[s][k] = B.fs_app_dyn_off[s][k];
        }
        mr.fs_push_size = std::min<uint32_t>(B.fs_push_size, (uint32_t)sizeof(mr.fs_push_data));
        if (mr.fs_push_size > 0u) memcpy(mr.fs_push_data, B.fs_push_data, mr.fs_push_size);
        mr.lay_slots[0] = B.fs_slot;
        if (use_mode5_atest) {
            const uint32_t j_max_tpt = sm_slot_max_tris_per_tile(S, B.tx, B.ty);
            SmFsParamsUBO fu0 = B.fs_ubo_cpu;
            fu0.vert_stride_vec4 = B.vert_stride_vec4;
            if (need_mat_slots) fu0.batch_push_base = bp_base;
            fu0.peel_in_base  = 0u;
            fu0.ws_cursor_idx = 0u;
            fu0.mat_filter_id = 0u;
            fu0.extra_cfg     = (B.fs_extra_cfg & ~((7u << 12u) | 32768u | 8388608u | 0x08000000u)) |
                                (m5_vis_one ? 0x08000000u : 0u) | (m5_ro_d_one ? 8388608u : 0u);
            fu0.qv_vb0_lo     = (uint32_t)(S.tile_count_bda & 0xFFFFFFFFULL);
            fu0.qv_vb0_hi     = (uint32_t)(S.tile_count_bda >> 32);
            fu0.qv_vb1_lo     = (uint32_t)(S.tile_bins_bda & 0xFFFFFFFFULL);
            fu0.qv_vb1_hi     = (uint32_t)(S.tile_bins_bda >> 32);
            fu0.qv_vb0_stride = j_max_tpt;
            fu0.qv_vb1_stride = cap_tiles;
            fu0.qv_vcount     = B.fine_rflags;
            memcpy((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO), &fu0, sizeof(SmFsParamsUBO));
            if (m5_vis_one) {
                uint32_t s_b = sm_ring_alloc_one(dev, dev->rast.draw_ring);
                SmFsParamsUBO fu1 = B.fs_ubo_cpu;
                fu1.vert_stride_vec4 = B.vert_stride_vec4;
                if (need_mat_slots) fu1.batch_push_base = bp_base;
                fu1.peel_in_base  = 0u;
                fu1.ws_cursor_idx = 0u;
                fu1.mat_filter_id = 0u;
                fu1.extra_cfg     = (B.fs_extra_cfg & ~((7u << 12u) | 32768u | 8388608u | 0x08000000u | 2048u));
                memcpy((uint8_t*)dev->rast.fs_ubo_ptr + s_b * sizeof(SmFsParamsUBO), &fu1, sizeof(SmFsParamsUBO));
                mr.lay_slots[1] = s_b;
            }
        } else if (use_mode4_single) {
            const uint32_t j_max_tpt = sm_slot_max_tris_per_tile(S, B.tx, B.ty);
            SmFsParamsUBO fu0 = B.fs_ubo_cpu;
            fu0.vert_stride_vec4 = B.vert_stride_vec4;
            if (need_mat_slots) fu0.batch_push_base = bp_base;
            fu0.peel_in_base  = 0u;
            fu0.ws_cursor_idx = 0u;
            fu0.mat_filter_id = 0u;
            fu0.extra_cfg     = (B.fs_ubo_cpu.extra_cfg & ~(SM_FS_SP_K_MASK | 32768u | 8388608u));
            if (B.eff_stest && ((B.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u)) {
                fu0.stencil_enable = (B.fs_ubo_cpu.stencil_enable & ~0x74u) | 4u | ((sm_rflag_depth_op(B.fine_rflags)) << 4u);
            }
            fu0.qv_vb0_lo     = (uint32_t)(S.tile_count_bda & 0xFFFFFFFFULL);
            fu0.qv_vb0_hi     = (uint32_t)(S.tile_count_bda >> 32);
            fu0.qv_vb1_lo     = (uint32_t)(S.tile_bins_bda & 0xFFFFFFFFULL);
            fu0.qv_vb1_hi     = (uint32_t)(S.tile_bins_bda >> 32);
            fu0.qv_vb0_stride = j_max_tpt;
            fu0.qv_vb1_stride = cap_tiles;
            fu0.qv_vcount     = B.fine_rflags;
            fu0.qv_fvert      = B.ty;
            fu0.qv_finst      = B.fine_rflags2;
            memcpy((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO), &fu0, sizeof(SmFsParamsUBO));
        }
        J.mats.push_back(mr);
        sm_wave_collect_job_fs_read_bufs(dev, J, fs_buf_refs);
    }
    scb->comp_state_dirty = true;
    return true;
}

