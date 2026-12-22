// icd_queue_submit.cpp — DestroyDevice, queues, WaitIdle, and QueueSubmit/QueueSubmit2
#include "icd_local.h"

VKAPI_ATTR void VKAPI_CALL sm_DestroyDevice(VkDevice device, const VkAllocationCallbacks*) {
    if (g_sm_cpu_prof_env && g_sm_cpu_prof.frames.load(std::memory_order_relaxed) == 0u) {
        auto tk = [](std::atomic<uint64_t>& a) { return a.exchange(0, std::memory_order_relaxed); };
        double ms = 1.0 / 1.0e6;
        uint64_t dn = tk(g_sm_cpu_prof.draw_n);
        if (dn > 0u) {
            fprintf(stderr,
                "[SmCpuProf-Total] draw=%.1fms(%llu fast=%llu | ds=%.1f mat=%.1f[h=%llu m=%llu nm=%llu] ubo=%.1f) flush=%.1fms(%llu | wfl=%.1f/%llu) updDS=%.1fms(%llu real=%.1f) bindDS=%.1fms(%llu) bar2=%.1fms(%llu) rp=%.1fms(%llu) endCB=%.1fms(%llu)\n",
                tk(g_sm_cpu_prof.draw_ns) * ms, (unsigned long long)dn, (unsigned long long)tk(g_sm_cpu_prof.draw_fast_n),
                tk(g_sm_cpu_prof.draw_ds_ns) * ms, tk(g_sm_cpu_prof.draw_mat_ns) * ms,
                (unsigned long long)tk(g_sm_cpu_prof.mat_hit_n), (unsigned long long)tk(g_sm_cpu_prof.mat_miss_n), (unsigned long long)tk(g_sm_cpu_prof.mat_nomru_n),
                tk(g_sm_cpu_prof.draw_ubo_ns) * ms,
                tk(g_sm_cpu_prof.flush_ns) * ms, (unsigned long long)tk(g_sm_cpu_prof.flush_n),
                tk(g_sm_cpu_prof.wave_fl_ns) * ms, (unsigned long long)tk(g_sm_cpu_prof.wave_fl_n),
                tk(g_sm_cpu_prof.upd_ds_ns) * ms, (unsigned long long)tk(g_sm_cpu_prof.upd_ds_n), tk(g_sm_cpu_prof.upd_ds_real_ns) * ms,
                tk(g_sm_cpu_prof.bind_ds_ns) * ms, (unsigned long long)tk(g_sm_cpu_prof.bind_ds_n),
                tk(g_sm_cpu_prof.bar_ns) * ms, (unsigned long long)tk(g_sm_cpu_prof.bar_n),
                tk(g_sm_cpu_prof.rp_ns) * ms, (unsigned long long)tk(g_sm_cpu_prof.rp_n),
                tk(g_sm_cpu_prof.endcb_ns) * ms, (unsigned long long)tk(g_sm_cpu_prof.endcb_n));
            fflush(stderr);
        }
    }
    auto* dev = reinterpret_cast<SmDevice*>(device);
    if (!dev) return;
    sm_stop_async_compiler(dev);
    if (dev->fn.DeviceWaitIdle && dev->real_dev) dev->fn.DeviceWaitIdle(dev->real_dev);
    sm_rt_destroy(dev);
    sm_tap_destroy_device(dev);
    sm_save_internal_pipe_cache(dev);
    sm_write_icd_telemetry(dev);
    sm_print_shader_stats_summary();
    if (sm_config().ring_stats || sm_rings_any_overflow(dev)) sm_rings_print_summary(dev);
    if (sm_config().debug_dispatch) {
        fprintf(stderr,
                "[SmRast][DispatchSummary] mode=%s opt=%llu ref=%llu (forced_ref=%llu side_fx=%llu interlock=%llu blend=%llu stencil=%llu frag_depth=%llu other=%llu)\n",
                sm_raster_path_mode_name(sm_get_raster_path_mode()),
                (unsigned long long)g_sm_prof.dispatch_optimized.load(),
                (unsigned long long)g_sm_prof.dispatch_reference.load(),
                (unsigned long long)g_sm_prof.fb_forced_ref.load(),
                (unsigned long long)g_sm_prof.fb_side_effects.load(),
                (unsigned long long)g_sm_prof.fb_interlock.load(),
                (unsigned long long)g_sm_prof.fb_blend.load(),
                (unsigned long long)g_sm_prof.fb_stencil.load(),
                (unsigned long long)g_sm_prof.fb_frag_depth.load(),
                (unsigned long long)g_sm_prof.fb_other.load());
    }
    for (auto& kv : dev->vs_pipe_cache) {
        if (kv.second) dev->fn.DestroyPipeline(dev->real_dev, kv.second, nullptr);
    }
    dev->vs_pipe_cache.clear();
    for (auto& kv : dev->vs_layout_cache) {
        if (kv.second) dev->fn.DestroyPipelineLayout(dev->real_dev, kv.second, nullptr);
    }
    dev->vs_layout_cache.clear();
    for (auto& kv : dev->fs_pipe_cache) {
        if (kv.second) {
            for (int m = 0; m < 6; ++m)
                if (kv.second->pipe[m]) dev->fn.DestroyPipeline(dev->real_dev, kv.second->pipe[m], nullptr);
            for (int v = 0; v < 64; ++v)
                if (kv.second->m4_vars[v]) dev->fn.DestroyPipeline(dev->real_dev, kv.second->m4_vars[v], nullptr);
            if (kv.second->m4_mod) dev->fn.DestroyShaderModule(dev->real_dev, kv.second->m4_mod, nullptr);
            if (kv.second->mod) dev->fn.DestroyShaderModule(dev->real_dev, kv.second->mod, nullptr);
            delete kv.second;
        }
    }
    dev->fs_pipe_cache.clear();
    dev->fs_cached_by_pipe.clear();
    for (auto& kv : dev->fs_layout_cache) {
        if (kv.second) dev->fn.DestroyPipelineLayout(dev->real_dev, kv.second, nullptr);
    }
    dev->fs_layout_cache.clear();
    if (dev->empty_dsl) {
        dev->fn.DestroyDescriptorSetLayout(dev->real_dev, dev->empty_dsl, nullptr);
        dev->empty_dsl = VK_NULL_HANDLE;
    }
    if (dev->internal_pipe_cache) {
        dev->fn.DestroyPipelineCache(dev->real_dev, dev->internal_pipe_cache, nullptr);
        dev->internal_pipe_cache = VK_NULL_HANDLE;
    }
    sm_destroy_raster_engine(dev);
    for (uint32_t L = 0; L < 8u; ++L) {
        if (dev->dag_lane_sem[L]) {
            dev->fn.DestroySemaphore(dev->real_dev, dev->dag_lane_sem[L], nullptr);
            dev->dag_lane_sem[L] = VK_NULL_HANDLE;
        }
    }
    dev->dag_async_queues.clear();
    for (auto& kv : dev->ds_meta_map) delete kv.second;
    dev->ds_meta_map.clear();
    for (auto* m : dev->ds_meta_free) delete m;
    dev->ds_meta_free.clear();
    sm_uninstall_backend_cb_filter(dev);
    dev->fn.DestroyDevice(dev->real_dev, nullptr);
    for (auto* sq : dev->queues) delete sq;
    dev->queues.clear();
    dev->main_queue = nullptr;
    delete dev;
}

VKAPI_ATTR void VKAPI_CALL sm_GetDeviceQueue(VkDevice device, uint32_t queueFamilyIndex, uint32_t queueIndex, VkQueue* pQueue) {
    auto* dev = reinterpret_cast<SmDevice*>(device);
    SmQueue* sq = dev->main_queue;
    if (queueFamilyIndex < 3u && !dev->qf_queues[queueFamilyIndex].empty()) {
        const auto& qv = dev->qf_queues[queueFamilyIndex];
        sq = qv[queueIndex % qv.size()];
    } else if (!dev->queues.empty()) {
        sq = dev->queues[queueIndex % dev->queues.size()];
    }
    *pQueue = reinterpret_cast<VkQueue>(sq);
}

VKAPI_ATTR VkResult VKAPI_CALL sm_DeviceWaitIdle(VkDevice device) {
    if (sm_config().debug_cb_filter) sm_cb_filter_print_summary(true);
    SM_TRACE_SYNC("DeviceWaitIdle enter");
    auto* dev = reinterpret_cast<SmDevice*>(device);
    VkResult r = dev->fn.DeviceWaitIdle(dev->real_dev);
    if (r == VK_SUCCESS) sm_rings_on_device_idle(dev);
    if (r == VK_ERROR_DEVICE_LOST) sm_dump_device_fault(dev, nullptr, "DeviceWaitIdle", r);
    SM_TRACE_SYNC("DeviceWaitIdle -> %d", (int)r);
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_QueueWaitIdle(VkQueue queue) {
    SM_TRACE_SYNC("QueueWaitIdle(q=%p) enter", (void*)queue);
    auto* q = reinterpret_cast<SmQueue*>(queue);
    std::lock_guard<std::mutex> qlk(q->mtx);
    VkResult r = q->dev->fn.QueueWaitIdle(q->real_q);
    if (r == VK_SUCCESS) sm_rings_on_queue_idle(q->dev, q);
    if (r == VK_ERROR_DEVICE_LOST) sm_dump_device_fault(q->dev, q, "QueueWaitIdle", r);
    SM_TRACE_SYNC("QueueWaitIdle(q=%p) -> %d", (void*)queue, (int)r);
    return r;
}

// v1.9 Multi-Queue Async Compute DAG Submission Engine (H20 8x qf[2] + Hardware Timeline Semaphore!)
VkResult sm_dag_execute_submit2(SmQueue* q, uint32_t count, const VkSubmitInfo2* submits, VkFence fence) {
    SmDevice* dev = q->dev;
    constexpr uint32_t MAX_DAG_LANES = 8u;
    const uint32_t num_lanes = 1u + (uint32_t)std::min<size_t>(dev->dag_async_queues.size(), MAX_DAG_LANES - 1u);
    std::lock_guard<std::mutex> dlk(dev->dag_submit_mtx);

    std::vector<VkSubmitInfo2> lane_subs[MAX_DAG_LANES];
    std::deque<std::vector<VkSemaphoreSubmitInfo>> all_waits, all_sigs;
    std::deque<VkCommandBufferSubmitInfo> all_cbs;

    for (uint32_t si = 0; si < count; ++si) {
        const auto& S = submits[si];
        std::vector<VkSemaphoreSubmitInfo> app_waits, app_sigs;
        const bool widen_xfer = sm_has_compute_bda_copy(dev);
        constexpr VkPipelineStageFlags2 kXfer2 = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        if (S.waitSemaphoreInfoCount > 0 && S.pWaitSemaphoreInfos) {
            app_waits.assign(S.pWaitSemaphoreInfos, S.pWaitSemaphoreInfos + S.waitSemaphoreInfoCount);
            for (auto& ws : app_waits) {
                ws.stageMask = sanitize_stage_mask2(ws.stageMask);
                if (widen_xfer && (ws.stageMask & kXfer2)) ws.stageMask |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            }
        }
        if (S.signalSemaphoreInfoCount > 0 && S.pSignalSemaphoreInfos) {
            app_sigs.assign(S.pSignalSemaphoreInfos, S.pSignalSemaphoreInfos + S.signalSemaphoreInfoCount);
            for (auto& ss : app_sigs) {
                ss.stageMask = sanitize_stage_mask2(ss.stageMask);
                if (widen_xfer && (ss.stageMask & kXfer2)) ss.stageMask |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            }
        }
        if (S.commandBufferInfoCount == 0u || !S.pCommandBufferInfos) {
            all_waits.push_back(std::move(app_waits));
            all_sigs.push_back(std::move(app_sigs));
            const auto& wv = all_waits.back();
            const auto& sv = all_sigs.back();
            lane_subs[0].push_back(VkSubmitInfo2{
                VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, S.flags,
                (uint32_t)wv.size(), wv.empty() ? nullptr : wv.data(),
                0u, nullptr,
                (uint32_t)sv.size(), sv.empty() ? nullptr : sv.data()
            });
            continue;
        }
        for (uint32_t ci = 0; ci < S.commandBufferInfoCount; ++ci) {
            auto* scb = reinterpret_cast<SmCommandBuffer*>(S.pCommandBufferInfos[ci].commandBuffer);
            const bool is_first_cb = (ci == 0u);
            const bool is_last_cb  = (ci + 1u == S.commandBufferInfoCount);
            const uint32_t dmask   = S.pCommandBufferInfos[ci].deviceMask;
            if (scb->dag_segs.empty()) {
                all_waits.emplace_back();
                all_sigs.emplace_back();
                if (is_first_cb) all_waits.back() = app_waits;
                if (is_last_cb)  all_sigs.back()  = app_sigs;
                all_cbs.push_back(VkCommandBufferSubmitInfo{
                    VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, scb->real_cb, dmask
                });
                const auto& wv = all_waits.back();
                const auto& sv = all_sigs.back();
                lane_subs[0].push_back(VkSubmitInfo2{
                    VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, S.flags,
                    (uint32_t)wv.size(), wv.empty() ? nullptr : wv.data(),
                    1u, &all_cbs.back(),
                    (uint32_t)sv.size(), sv.empty() ? nullptr : sv.data()
                });
                continue;
            }
            const uint32_t M = (uint32_t)scb->dag_segs.size();
            const uint32_t N = M + 1u;
            std::vector<SmDagSeg> segs(N);
            for (uint32_t k = 0; k < M; ++k) {
                segs[k] = scb->dag_segs[k];
                if (segs[k].lane >= num_lanes) segs[k].lane = 0u;
            }
            segs[M].cb = scb->real_cb;
            segs[M].lane = 0u;
            segs[M].pred_cnt = scb->dag_cur_pred_cnt;
            for (uint32_t p = 0; p < scb->dag_cur_pred_cnt && p < 8u; ++p) segs[M].preds[p] = scb->dag_cur_preds[p];

            std::vector<uint8_t> need_sig(N, 0u);
            for (uint32_t k = 0; k < N; ++k) {
                for (uint32_t pi = 0; pi < segs[k].pred_cnt && pi < 8u; ++pi) {
                    uint32_t p = segs[k].preds[pi];
                    if (p < k && segs[p].lane != segs[k].lane) need_sig[p] = 1u;
                }
            }
            std::vector<uint64_t> tv(N, 0ULL);
            for (uint32_t k = 0; k < N; ++k) {
                if (need_sig[k]) {
                    const uint32_t Lk = segs[k].lane;
                    tv[k] = dev->dag_lane_seq[Lk].fetch_add(1, std::memory_order_relaxed) + 1ULL;
                }
            }
            for (uint32_t k = 0; k < N; ++k) {
                const uint32_t L = segs[k].lane;
                all_waits.emplace_back();
                auto& wv = all_waits.back();
                if (is_first_cb && k == 0u && !app_waits.empty())
                    wv.insert(wv.end(), app_waits.begin(), app_waits.end());
                for (uint32_t pi = 0; pi < segs[k].pred_cnt && pi < 8u; ++pi) {
                    uint32_t p = segs[k].preds[pi];
                    if (p < k && segs[p].lane != L && tv[p] != 0ULL) {
                        wv.push_back(VkSemaphoreSubmitInfo{
                            VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                            dev->dag_lane_sem[segs[p].lane], tv[p],
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                            0u
                        });
                    }
                }
                all_sigs.emplace_back();
                auto& sv = all_sigs.back();
                if (need_sig[k] && tv[k] != 0ULL) {
                    sv.push_back(VkSemaphoreSubmitInfo{
                        VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                        dev->dag_lane_sem[L], tv[k],
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                        0u
                    });
                }
                if (is_last_cb && k == M && !app_sigs.empty())
                    sv.insert(sv.end(), app_sigs.begin(), app_sigs.end());
                all_cbs.push_back(VkCommandBufferSubmitInfo{
                    VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, segs[k].cb, dmask
                });
                lane_subs[L].push_back(VkSubmitInfo2{
                    VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, S.flags,
                    (uint32_t)wv.size(), wv.empty() ? nullptr : wv.data(),
                    1u, &all_cbs.back(),
                    (uint32_t)sv.size(), sv.empty() ? nullptr : sv.data()
                });
            }
        }
    }

    VkResult r = VK_SUCCESS;
    {
        std::lock_guard<std::mutex> qlk(q->mtx);
        r = dev->fn.QueueSubmit2(q->real_q, (uint32_t)lane_subs[0].size(),
                                 lane_subs[0].empty() ? nullptr : lane_subs[0].data(), fence);
    }
    if (r != VK_SUCCESS) {
        if (r == VK_ERROR_DEVICE_LOST) { dev->device_lost.store(true, std::memory_order_release); sm_dump_device_fault(dev, q, "DAG_QueueSubmit2_L0", r); }
        fprintf(stderr, "[SmRast] ERROR: DAG QueueSubmit2(lane=0, n=%zu) failed: %d\n", lane_subs[0].size(), (int)r);
        return r;
    }
    for (uint32_t L = 1u; L < num_lanes; ++L) {
        if (lane_subs[L].empty()) continue;
        SmQueue* aq = dev->dag_async_queues[L - 1u];
        std::lock_guard<std::mutex> aqlk(aq->mtx);
        VkResult ar = dev->fn.QueueSubmit2(aq->real_q, (uint32_t)lane_subs[L].size(), lane_subs[L].data(), VK_NULL_HANDLE);
        if (ar != VK_SUCCESS) {
            if (ar == VK_ERROR_DEVICE_LOST) { dev->device_lost.store(true, std::memory_order_release); sm_dump_device_fault(dev, aq, "DAG_QueueSubmit2_LA", ar); }
            fprintf(stderr, "[SmRast] ERROR: DAG QueueSubmit2(lane=%u, n=%zu) failed: %d\n", L, lane_subs[L].size(), (int)ar);
            return ar;
        }
    }
    return VK_SUCCESS;
}

void sm_xray_on_submit(SmQueue* q) {
    if (!__builtin_expect(g_sm_xray_env, 0) || !q || !q->dev) return;
    const int kXraySubStart = sm_config().xray_sub_start;
    const int kXraySubEnd   = sm_config().xray_sub_end;
    if (kXraySubEnd <= kXraySubStart || kXraySubStart <= 0) return;
    static std::atomic<int> s_sub_seq{0};
    int seq = s_sub_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    if (seq == kXraySubStart) {
        { std::lock_guard<std::mutex> qlk(q->mtx); q->dev->fn.QueueWaitIdle(q->real_q); }
        {
            std::lock_guard<std::mutex> lk(g_xray_gpu.mtx);
            g_xray_gpu.next_q = 0; g_xray_gpu.dump_start_evt = 0; g_xray_gpu.evts.clear();
        }
        g_sm_xray_frames.store(1, std::memory_order_relaxed);
    } else if (seq == kXraySubEnd && g_sm_xray_frames.load(std::memory_order_relaxed) > 0) {
        g_sm_xray_frames.store(0, std::memory_order_relaxed);
        { std::lock_guard<std::mutex> qlk(q->mtx); q->dev->fn.QueueWaitIdle(q->real_q); }
        sm_xray_gpu_dump(q->dev, true);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL sm_QueueSubmit(
        VkQueue queue, uint32_t submitCount, const VkSubmitInfo* pSubmits, VkFence fence) {
    SM_TRACE_SYNC("QueueSubmit(q=%p, n=%u, fence=%p) enter", (void*)queue, submitCount, (void*)fence);
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_sfence(); // Flush CPU Write-Combining buffers to HBM3 BAR1 before GPU doorbell!
#endif
    auto* q = reinterpret_cast<SmQueue*>(queue);
    if (sm_graph_dump_active()) {
        for (uint32_t i = 0; i < submitCount; ++i) {
            fprintf(stderr, "[SmGraph] SUBMIT1(sub=%u/%u ncb=%u wait=%u sig=%u fence=%p cbs=",
                    i, submitCount, pSubmits[i].commandBufferCount, pSubmits[i].waitSemaphoreCount,
                    pSubmits[i].signalSemaphoreCount, (void*)fence);
            for (uint32_t j = 0; j < pSubmits[i].commandBufferCount; ++j)
                fprintf(stderr, "%s%p", j ? "," : "", (void*)pSubmits[i].pCommandBuffers[j]);
            fprintf(stderr, ")\n");
        }
    }
    bool has_cluster_segs = false;
    bool has_dag_segs = false;
    if (__builtin_expect(g_sm_tap_enabled, 0)) {
        for (uint32_t i = 0; i < submitCount; ++i) {
            if (pSubmits[i].commandBufferCount > 0 && pSubmits[i].pCommandBuffers) {
                sm_tap_on_submit(reinterpret_cast<SmCommandBuffer* const*>(pSubmits[i].pCommandBuffers),
                                 pSubmits[i].commandBufferCount);
            }
        }
    }
    if (__builtin_expect(g_sm_calllog_enabled, 0)) {
        for (uint32_t i = 0; i < submitCount; ++i) {
            if (pSubmits[i].commandBufferCount > 0 && pSubmits[i].pCommandBuffers) {
                sm_calllog_on_submit(reinterpret_cast<void* const*>(pSubmits[i].pCommandBuffers),
                                     pSubmits[i].commandBufferCount);
            }
        }
    }
    for (uint32_t i = 0; i < submitCount; ++i) {
        for (uint32_t j = 0; j < pSubmits[i].commandBufferCount; ++j) {
            auto* scb = reinterpret_cast<SmCommandBuffer*>(pSubmits[i].pCommandBuffers[j]);
            if (!scb->cluster_segs.empty()) has_cluster_segs = true;
            if (!scb->dag_segs.empty())     has_dag_segs = true;
        }
    }
    if (has_dag_segs && !has_cluster_segs && q->dev->fn.QueueSubmit2 != nullptr) {
        std::vector<VkSubmitInfo2> s2(submitCount);
        std::deque<std::vector<VkSemaphoreSubmitInfo>> ws2, ss2;
        std::deque<std::vector<VkCommandBufferSubmitInfo>> cb2;
        for (uint32_t i = 0; i < submitCount; ++i) {
            const auto& S = pSubmits[i];
            const VkTimelineSemaphoreSubmitInfo* tsi = nullptr;
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(S.pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                    tsi = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(n);
                    break;
                }
            }
            ws2.emplace_back();
            for (uint32_t w = 0; w < S.waitSemaphoreCount; ++w) {
                uint64_t val = (tsi && w < tsi->waitSemaphoreValueCount && tsi->pWaitSemaphoreValues) ? tsi->pWaitSemaphoreValues[w] : 0ULL;
                VkPipelineStageFlags2 st = S.pWaitDstStageMask ? sanitize_stage_mask2((VkPipelineStageFlags2)S.pWaitDstStageMask[w]) : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                if (sm_has_compute_bda_copy(q->dev) && (st & VK_PIPELINE_STAGE_2_TRANSFER_BIT)) st |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                ws2.back().push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, S.pWaitSemaphores[w], val, st, 0u});
            }
            cb2.emplace_back();
            for (uint32_t c = 0; c < S.commandBufferCount; ++c)
                cb2.back().push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, S.pCommandBuffers[c], 0u});
            ss2.emplace_back();
            for (uint32_t s = 0; s < S.signalSemaphoreCount; ++s) {
                uint64_t val = (tsi && s < tsi->signalSemaphoreValueCount && tsi->pSignalSemaphoreValues) ? tsi->pSignalSemaphoreValues[s] : 0ULL;
                ss2.back().push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, S.pSignalSemaphores[s], val, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0u});
            }
            s2[i] = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0u,
                     (uint32_t)ws2.back().size(), ws2.back().empty() ? nullptr : ws2.back().data(),
                     (uint32_t)cb2.back().size(), cb2.back().empty() ? nullptr : cb2.back().data(),
                     (uint32_t)ss2.back().size(), ss2.back().empty() ? nullptr : ss2.back().data()};
        }
        VkResult r = sm_dag_execute_submit2(q, submitCount, s2.data(), fence);
        if (r == VK_SUCCESS) {
            VkSemaphore tl_s = VK_NULL_HANDLE; uint64_t tl_v = 0ull;
            for (uint32_t si = submitCount; si > 0u && !tl_s; --si) {
                const auto& sb = s2[si - 1u];
                for (uint32_t k = 0u; k < sb.signalSemaphoreInfoCount && sb.pSignalSemaphoreInfos; ++k) {
                    if (sb.pSignalSemaphoreInfos[k].semaphore && sb.pSignalSemaphoreInfos[k].value > 0ull) {
                        tl_s = sb.pSignalSemaphoreInfos[k].semaphore; tl_v = sb.pSignalSemaphoreInfos[k].value;
                    }
                }
            }
            sm_rings_record_submit(q->dev, q, fence, tl_s, tl_v);
        }
        if (g_sm_prof_en) g_sm_prof.submits.fetch_add(1, std::memory_order_relaxed);
        sm_xray_on_submit(q);
        return r;
    }
    if (has_cluster_segs) {
        std::lock_guard<std::mutex> qlk(q->mtx);
        VkResult r = VK_SUCCESS;
        for (uint32_t i = 0; i < submitCount; ++i) {
            const auto& S = pSubmits[i];
            std::vector<VkSemaphore> cur_waits(S.pWaitSemaphores, S.pWaitSemaphores + S.waitSemaphoreCount);
            std::vector<VkPipelineStageFlags> cur_stages;
            cur_stages.reserve(S.waitSemaphoreCount);
            const bool widen_xfer_c = sm_has_compute_bda_copy(q->dev);
            for (uint32_t w = 0; w < S.waitSemaphoreCount; ++w) {
                VkPipelineStageFlags st = S.pWaitDstStageMask ? sanitize_stage_mask(S.pWaitDstStageMask[w]) : (VkPipelineStageFlags)VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                if (widen_xfer_c && (st & VK_PIPELINE_STAGE_TRANSFER_BIT)) st |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                cur_stages.push_back(st);
            }
            for (uint32_t j = 0; j < S.commandBufferCount; ++j) {
                auto* scb = reinterpret_cast<SmCommandBuffer*>(S.pCommandBuffers[j]);
                for (const auto& seg : scb->cluster_segs) {
                    VkSemaphore cu_done = VK_NULL_HANDLE;
                    if (!sm_hopper_cluster_exec_supertile_bin_fine(
                            q->dev, q->real_q, seg.pre_cb,
                            seg.cu_tris_ptr, seg.cu_vis_ptr, seg.cu_depth_ptr, seg.cu_hiz_ptr,
                            seg.total_tris, seg.W, seg.H, seg.tx, seg.ty,
                            seg.fine_flags, seg.fine_flags2, seg.min_db, seg.max_db,
                            &cu_done, (uint32_t)cur_waits.size(),
                            cur_waits.empty() ? nullptr : cur_waits.data(),
                            cur_stages.empty() ? nullptr : cur_stages.data())) {
                        return VK_ERROR_DEVICE_LOST;
                    }
                    cur_waits.clear(); cur_stages.clear();
                    if (cu_done != VK_NULL_HANDLE) {
                        cur_waits.push_back(cu_done);
                        cur_stages.push_back(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    }
                }
                bool is_last_cb = (j + 1u == S.commandBufferCount);
                bool is_last_sub = (i + 1u == submitCount);
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr,
                                (uint32_t)cur_waits.size(),
                                cur_waits.empty() ? nullptr : cur_waits.data(),
                                cur_stages.empty() ? nullptr : cur_stages.data(),
                                1, &scb->real_cb,
                                is_last_cb ? S.signalSemaphoreCount : 0u,
                                is_last_cb ? S.pSignalSemaphores : nullptr};
                r = q->dev->fn.QueueSubmit(q->real_q, 1, &si, (is_last_cb && is_last_sub) ? fence : VK_NULL_HANDLE);
                if (r != VK_SUCCESS) return r;
                cur_waits.clear(); cur_stages.clear();
            }
            if (S.commandBufferCount == 0u) {
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr,
                                (uint32_t)cur_waits.size(),
                                cur_waits.empty() ? nullptr : cur_waits.data(),
                                cur_stages.empty() ? nullptr : cur_stages.data(),
                                0, nullptr, S.signalSemaphoreCount, S.pSignalSemaphores};
                r = q->dev->fn.QueueSubmit(q->real_q, 1, &si, (i + 1u == submitCount) ? fence : VK_NULL_HANDLE);
                if (r != VK_SUCCESS) return r;
            }
        }
        if (r == VK_SUCCESS) sm_rings_record_submit(q->dev, q, fence, VK_NULL_HANDLE, 0ull);
        if (g_sm_prof_en) g_sm_prof.submits.fetch_add(1, std::memory_order_relaxed);
        return r;
    }
    std::vector<VkSubmitInfo> mod(submitCount);
    std::vector<std::vector<VkCommandBuffer>> cbs(submitCount);
    std::vector<std::vector<VkPipelineStageFlags>> stages(submitCount);
    for (uint32_t i = 0; i < submitCount; ++i) {
        mod[i] = pSubmits[i];
        cbs[i].resize(pSubmits[i].commandBufferCount);
        for (uint32_t j = 0; j < pSubmits[i].commandBufferCount; ++j)
            cbs[i][j] = reinterpret_cast<SmCommandBuffer*>(pSubmits[i].pCommandBuffers[j])->real_cb;
        mod[i].pCommandBuffers = cbs[i].data();
        if (pSubmits[i].waitSemaphoreCount && pSubmits[i].pWaitDstStageMask) {
            stages[i].resize(pSubmits[i].waitSemaphoreCount);
            const bool widen_xfer_q = sm_has_compute_bda_copy(q->dev);
            for (uint32_t j = 0; j < pSubmits[i].waitSemaphoreCount; ++j) {
                VkPipelineStageFlags st = sanitize_stage_mask(pSubmits[i].pWaitDstStageMask[j]);
                if (widen_xfer_q && (st & VK_PIPELINE_STAGE_TRANSFER_BIT)) st |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                stages[i][j] = st;
            }
            mod[i].pWaitDstStageMask = stages[i].data();
        }
    }
    if (__builtin_expect(sm_config().ring_strict && sm_rings_any_overflow(q->dev), 0)) {
        sm_rings_print_summary(q->dev);
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    VkResult r;
    {
        std::lock_guard<std::mutex> qlk(q->mtx);
        r = q->dev->fn.QueueSubmit(q->real_q, submitCount, mod.data(), fence);
    }
    if (r == VK_SUCCESS) {
        VkSemaphore tl_s = VK_NULL_HANDLE; uint64_t tl_v = 0ull;
        for (uint32_t si = submitCount; si > 0u && !tl_s; --si) {
            const auto& sb = pSubmits[si - 1u];
            if (!sb.signalSemaphoreCount || !sb.pSignalSemaphores) continue;
            for (const auto* pn = reinterpret_cast<const VkBaseInStructure*>(sb.pNext); pn; pn = pn->pNext) {
                if (pn->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                    const auto* tsi = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(pn);
                    for (uint32_t k = 0u; k < sb.signalSemaphoreCount && k < tsi->signalSemaphoreValueCount && tsi->pSignalSemaphoreValues; ++k) {
                        if (sb.pSignalSemaphores[k] && tsi->pSignalSemaphoreValues[k] > 0ull) {
                            tl_s = sb.pSignalSemaphores[k]; tl_v = tsi->pSignalSemaphoreValues[k];
                        }
                    }
                    break;
                }
            }
        }
        sm_rings_record_submit(q->dev, q, fence, tl_s, tl_v);
    }
    if (g_sm_prof_en) g_sm_prof.submits.fetch_add(1, std::memory_order_relaxed);
    sm_xray_on_submit(q);
    SM_TRACE("QueueSubmit(n=%u, fence=%p) -> %d", submitCount, (void*)fence, (int)r);
    if (r == VK_ERROR_DEVICE_LOST) { q->dev->device_lost.store(true, std::memory_order_release); sm_dump_device_fault(q->dev, q, "QueueSubmit", r); }
    if (r != VK_SUCCESS) fprintf(stderr, "[SmRast] ERROR: QueueSubmit returned %d\n", (int)r);
    return r;
}

