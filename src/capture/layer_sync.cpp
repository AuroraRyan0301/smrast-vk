// Part of VkLayer_SMRAST_calllog (layer_sync)
#include "layer_internal.h"

#pragma GCC visibility push(hidden)
namespace smrast::capture::layer {

VKAPI_ATTR VkResult VKAPI_CALL hk_AllocateCommandBuffers(VkDevice d, const VkCommandBufferAllocateInfo* ai, VkCommandBuffer* cbs) {
    DevData* dd = get_dev(d);
    VkResult r = dd->AllocateCommandBuffers(d, ai, cbs);
    if (r == VK_SUCCESS && ai && cbs) {
        std::unique_lock<std::shared_mutex> lk(dd->cb_mtx);
        for (uint32_t i = 0; i < ai->commandBufferCount; ++i) {
            auto* rec = new CbRec();
            rec->pool = ai->commandPool;
            rec->is_secondary = (ai->level == VK_COMMAND_BUFFER_LEVEL_SECONDARY);
            rec->sr_is_reusable = rec->is_secondary;
            dd->cb_map[cbs[i]] = rec;
        }
    }
    return r;
}
VKAPI_ATTR void VKAPI_CALL hk_FreeCommandBuffers(VkDevice d, VkCommandPool pool, uint32_t cnt, const VkCommandBuffer* cbs) {
    DevData* dd = get_dev(d);
    if (cbs) {
        std::unique_lock<std::shared_mutex> lk(dd->cb_mtx);
        dd->cb_epoch.fetch_add(1u, std::memory_order_acq_rel);
        for (uint32_t i = 0; i < cnt; ++i) {
            if (!cbs[i]) continue;
            if (g_sm_calllog_enabled) sm_calllog_on_reset_cb((void*)cbs[i]);
            auto it = dd->cb_map.find(cbs[i]);
            if (it != dd->cb_map.end()) { delete it->second; dd->cb_map.erase(it); }
        }
    }
    dd->FreeCommandBuffers(d, pool, cnt, cbs);
}
VKAPI_ATTR void VKAPI_CALL hk_DestroyCommandPool(VkDevice d, VkCommandPool pool, const VkAllocationCallbacks* c) {
    DevData* dd = get_dev(d);
    if (pool) {
        std::unique_lock<std::shared_mutex> lk(dd->cb_mtx);
        dd->cb_epoch.fetch_add(1u, std::memory_order_acq_rel);
        for (auto it = dd->cb_map.begin(); it != dd->cb_map.end(); ) {
            if (it->second->pool == pool) {
                if (g_sm_calllog_enabled) sm_calllog_on_reset_cb((void*)it->first);
                delete it->second;
                it = dd->cb_map.erase(it);
            } else ++it;
        }
    }
    dd->DestroyCommandPool(d, pool, c);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_ResetCommandPool(VkDevice d, VkCommandPool pool, VkCommandPoolResetFlags fl) {
    DevData* dd = get_dev(d);
    {
        std::shared_lock<std::shared_mutex> lk(dd->cb_mtx);
        for (auto& kv : dd->cb_map) {
            if (kv.second->pool == pool) {
                kv.second->cmds.clear();
                kv.second->snap_ops.clear();
                kv.second->active_rps.clear();
                kv.second->reset_depth_tracking();
                kv.second->has_exec_cmds = false;
                kv.second->sr_is_reusable = kv.second->is_secondary;
                kv.second->sr_bound_gfx_keep_reason = smrast::capture::PipelineKeepReason::Drop;
                kv.second->sr_active_occ_queries = 0u;
                kv.second->sr_rp_keep_live = false;
                if (g_sm_calllog_enabled) sm_calllog_on_reset_cb((void*)kv.first);
            }
        }
    }
    return dd->ResetCommandPool(d, pool, fl);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_ResetCommandBuffer(VkCommandBuffer cb, VkCommandBufferResetFlags fl) {
    DevData* dd = get_dev(cb);
    if (CbRec* rec = get_cb(dd, cb)) {
        rec->cmds.clear();
        rec->snap_ops.clear();
        rec->active_rps.clear();
        rec->reset_depth_tracking();
        rec->has_exec_cmds = false;
        rec->sr_is_reusable = rec->is_secondary;
        rec->sr_bound_gfx_keep_reason = smrast::capture::PipelineKeepReason::Drop;
        rec->sr_active_occ_queries = 0u;
        rec->sr_rp_keep_live = false;
    }
    if (g_sm_calllog_enabled) sm_calllog_on_reset_cb((void*)cb);
    return dd->ResetCommandBuffer(cb, fl);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_BeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo* bi) {
    DevData* dd = get_dev(cb);
    if (CbRec* rec = get_cb(dd, cb)) {
        rec->cmds.clear();
        rec->snap_ops.clear();
        rec->active_rps.clear();
        rec->reset_depth_tracking();
        rec->has_exec_cmds = false;
        const VkCommandBufferUsageFlags uflags = bi ? bi->flags : 0u;
        rec->sr_is_reusable = smrast::capture::skip_render_cb_is_reusable(rec->is_secondary, uflags);
        rec->sr_bound_gfx_keep_reason = smrast::capture::PipelineKeepReason::Drop;
        rec->sr_active_occ_queries = (rec->is_secondary && bi && bi->pInheritanceInfo &&
                                      bi->pInheritanceInfo->occlusionQueryEnable == VK_TRUE)
                                         ? 1u : 0u;
        rec->sr_rp_keep_live = (rec->is_secondary && bi && bi->pInheritanceInfo &&
                                bi->pInheritanceInfo->framebuffer != VK_NULL_HANDLE &&
                                smrast::capture::skip_render().is_enabled())
                                   ? smrast::capture::skip_render().framebuffer_targets_readback_rt(
                                         dd->device, bi->pInheritanceInfo->framebuffer)
                                   : false;
    }
    return dd->BeginCommandBuffer(cb, bi);
}
static void register_primary_cb_cmds(DevData* dd, VkCommandBuffer cb, CbRec* rec) {
    if (!rec || rec->is_secondary) return;
    if (!rec->has_exec_cmds) {
        sm_calllog_register_cb((void*)cb, rec->cmds);
        return;
    }
    thread_local std::vector<SmSecCmd> flat;
    flat.clear();
    if (flat.capacity() < rec->cmds.size() * 2u) flat.reserve(rec->cmds.size() * 2u);
    {
        std::shared_lock<std::shared_mutex> lk(dd->cb_mtx);
        for (const auto& c : rec->cmds) {
            if (c.type == SmSecCmd::EXEC_CMDS && c.u[0] > 0 && c.blob.size() >= c.u[0] * 8u) {
                const uint64_t* scbs = reinterpret_cast<const uint64_t*>(c.blob.data());
                for (uint32_t k = 0; k < c.u[0]; ++k) {
                    auto it = dd->cb_map.find((VkCommandBuffer)(uintptr_t)scbs[k]);
                    if (it != dd->cb_map.end())
                        flat.insert(flat.end(), it->second->cmds.begin(), it->second->cmds.end());
                }
            } else {
                flat.push_back(c);
            }
        }
    }
    sm_calllog_register_cb((void*)cb, flat);
}

static bool snapshot_cb_ref_lazy(DevData* dd, VkCommandBuffer cb, SmClCbRef& out_ref) {
    if (sm_calllog_snapshot_cb_ref((void*)cb, out_ref)) return true;
    if (sm_calllog_is_snapshot_mode()) {
        if (CbRec* rec = get_cb(dd, cb)) {
            register_primary_cb_cmds(dd, cb, rec);
            return sm_calllog_snapshot_cb_ref((void*)cb, out_ref);
        }
    }
    return false;
}

static void apply_cb_snap_ops_submit(DevData* dd,
                                     const uint64_t* wait_bin, uint32_t wait_cnt,
                                     const VkCommandBuffer* cbs, uint32_t cb_cnt,
                                     const uint64_t* sig_bin, uint32_t sig_cnt) {
    if (!sm_calllog_is_snapshot_mode()) return;
    std::vector<const std::vector<smrast::capture::CbSnapOp>*> op_ptrs;
    std::vector<smrast::capture::DepthPassHit> sub_depth_hits;
    bool sub_wrote_zsnap = false;
    uint32_t sub_zsnap_w = 0u, sub_zsnap_h = 0u;
    VkFormat sub_zsnap_fmt = VK_FORMAT_UNDEFINED;
    float sub_zsnap_clear_z = 0.0f;
    bool sub_zsnap_has_clear = false;
    {
        std::shared_lock<std::shared_mutex> clk(dd->cb_mtx);
        if (cbs && cb_cnt > 0u) {
            op_ptrs.reserve(cb_cnt);
            for (uint32_t j = 0; j < cb_cnt; ++j) {
                auto it = dd->cb_map.find(cbs[j]);
                if (it != dd->cb_map.end()) {
                    if (!it->second->snap_ops.empty()) {
                        op_ptrs.push_back(&it->second->snap_ops);
                    }
                    if (!it->second->depth_passes.empty()) {
                        sub_depth_hits.insert(sub_depth_hits.end(),
                                              it->second->depth_passes.begin(),
                                              it->second->depth_passes.end());
                    }
                    if (it->second->wrote_zsnap_mid) {
                        const bool same_shape = sub_wrote_zsnap &&
                            sub_zsnap_w == it->second->zsnap_mid_w &&
                            sub_zsnap_h == it->second->zsnap_mid_h &&
                            sub_zsnap_fmt == it->second->zsnap_mid_fmt;
                        sub_wrote_zsnap = true;
                        sub_zsnap_w = it->second->zsnap_mid_w;
                        sub_zsnap_h = it->second->zsnap_mid_h;
                        sub_zsnap_fmt = it->second->zsnap_mid_fmt;
                        if (it->second->zsnap_mid_has_clear || !same_shape) {
                            sub_zsnap_clear_z = it->second->zsnap_mid_clear_z;
                            sub_zsnap_has_clear = it->second->zsnap_mid_has_clear;
                        }
                    }
                }
            }
        }
        smrast::capture::mid_session_tracker().on_submit_apply(
            wait_bin, wait_cnt,
            op_ptrs.empty() ? nullptr : op_ptrs.data(), (uint32_t)op_ptrs.size(),
            sig_bin, sig_cnt);
    }
    if (!sub_depth_hits.empty() || sub_wrote_zsnap) {
        std::lock_guard<std::mutex> dlk(dd->depth_cand_mtx);
        for (const auto& h : sub_depth_hits) {
            if (!h.img || h.draws == 0u) continue;
            auto it = dd->frame_depth_cands.find(h.img);
            if (it == dd->frame_depth_cands.end()) {
                dd->frame_depth_cands.emplace(h.img, h);
            } else {
                auto& dst = it->second;
                const uint64_t h_area = static_cast<uint64_t>(h.max_area_w) * static_cast<uint64_t>(h.max_area_h);
                const uint64_t d_area = static_cast<uint64_t>(dst.max_area_w) * static_cast<uint64_t>(dst.max_area_h);
                if (h.has_clear && (!dst.has_clear || (h_area >= d_area && h.draws >= dst.draws))) {
                    dst.clear_z = h.clear_z;
                    dst.has_clear = true;
                }
                if (h.max_area_w > dst.max_area_w) dst.max_area_w = h.max_area_w;
                if (h.max_area_h > dst.max_area_h) dst.max_area_h = h.max_area_h;
                dst.draws += h.draws;
            }
        }
        if (sub_wrote_zsnap) {
            const bool same_shape = dd->frame_wrote_zsnap_mid &&
                dd->frame_zsnap_mid_w == sub_zsnap_w &&
                dd->frame_zsnap_mid_h == sub_zsnap_h &&
                dd->frame_zsnap_mid_fmt == sub_zsnap_fmt;
            dd->frame_wrote_zsnap_mid = true;
            dd->frame_zsnap_mid_w = sub_zsnap_w;
            dd->frame_zsnap_mid_h = sub_zsnap_h;
            dd->frame_zsnap_mid_fmt = sub_zsnap_fmt;
            if (sub_zsnap_has_clear || !same_shape) {
                dd->frame_zsnap_mid_clear_z = sub_zsnap_clear_z;
                dd->frame_zsnap_mid_has_clear = sub_zsnap_has_clear;
            }
        }
    }
}

VKAPI_ATTR VkResult VKAPI_CALL hk_EndCommandBuffer(VkCommandBuffer cb) {
    DevData* dd = get_dev(cb);
    VkResult r = dd->EndCommandBuffer(cb);
    if (r == VK_SUCCESS && g_sm_calllog_enabled) {
        uint64_t t0 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
        if (CbRec* rec = get_cb(dd, cb)) {
            if (!rec->is_secondary) {
                if (sm_calllog_is_snapshot_mode() && rec->has_exec_cmds && !rec->snap_ops.empty()) {
                    std::vector<smrast::capture::CbSnapOp> flat_ops;
                    flat_ops.reserve(rec->snap_ops.size() * 2u);
                    {
                        std::shared_lock<std::shared_mutex> lk(dd->cb_mtx);
                        for (const auto& op : rec->snap_ops) {
                            if (op.kind == smrast::capture::CbSnapOp::Kind::ExecSecondary) {
                                auto it = dd->cb_map.find((VkCommandBuffer)(uintptr_t)op.obj_id);
                                if (it != dd->cb_map.end()) {
                                    flat_ops.insert(flat_ops.end(), it->second->snap_ops.begin(), it->second->snap_ops.end());
                                }
                            } else {
                                flat_ops.push_back(op);
                            }
                        }
                    }
                    rec->snap_ops = std::move(flat_ops);
                }
                if (!sm_calllog_is_snapshot_mode() || sm_calllog_is_recording()) {
                    register_primary_cb_cmds(dd, cb, rec);
                }
            }
        }
        if (__builtin_expect(dd->profile_cap, 0)) {
            dd->prof_end_cb_ns.fetch_add(layer_now_ns() - t0, std::memory_order_relaxed);
            dd->prof_end_cb_cnt.fetch_add(1u, std::memory_order_relaxed);
        }
    }
    return r;
}

void flush_ready_submits_locked(DevData* dd) {
    bool progress = true;
    while (progress && !dd->pending_submits.empty()) {
        progress = false;
        for (size_t i = 0; i < dd->pending_submits.size(); ) {
            const auto& ps = dd->pending_submits[i];
            bool ready = true;
            for (const auto& w : ps.waits) {
                auto it = dd->sem_val.find(w.first);
                if (it != dd->sem_val.end() && it->second < w.second) { ready = false; break; }
            }
            if (ready) {
                if (!ps.raw_ops.empty()) sm_calllog_emit_raw_ops(ps.raw_ops.data(), ps.raw_ops.size());
                if (!ps.cbs.empty()) {
                    sm_calllog_harvest_dirty();
                    sm_calllog_emit_cb_refs(ps.cbs.data(), (uint32_t)ps.cbs.size());
                }
                for (const auto& sg : ps.signals) {
                    if (sg.second > dd->sem_val[sg.first]) dd->sem_val[sg.first] = sg.second;
                }
                dd->pending_submits.erase(dd->pending_submits.begin() + (ptrdiff_t)i);
                progress = true;
            } else {
                ++i;
            }
        }
    }
}

void record_submit_entry_locked(DevData* dd, DevData::PendingSubmit&& ps) {
    bool ready = true;
    for (const auto& w : ps.waits) {
        auto it = dd->sem_val.find(w.first);
        if (it != dd->sem_val.end() && it->second < w.second) { ready = false; break; }
    }
    if (ready) {
        if (!ps.raw_ops.empty()) sm_calllog_emit_raw_ops(ps.raw_ops.data(), ps.raw_ops.size());
        if (!ps.cbs.empty()) sm_calllog_emit_cb_refs(ps.cbs.data(), (uint32_t)ps.cbs.size());
        for (const auto& sg : ps.signals) {
            if (sg.second > dd->sem_val[sg.first]) dd->sem_val[sg.first] = sg.second;
        }
        flush_ready_submits_locked(dd);
    } else {
        dd->stat_parked_submits++;
        ps.parked_fid = sm_calllog_next_frame_id();
        dd->pending_submits.push_back(std::move(ps));
    }
}

VKAPI_ATTR VkResult VKAPI_CALL hk_QueueWaitIdle(VkQueue q) {
    DevData* dd = get_dev(q);
    if (!dd || !dd->QueueWaitIdle) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = dd->QueueWaitIdle(q);
    if (g_sm_calllog_enabled && dd->record_host_wait) {
        sm_calllog_on_host_wait_sync(SMCL_HOST_WAIT_QUEUE_IDLE, (uint64_t)(uintptr_t)q, 0ull, (int32_t)r);
    }
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL hk_DeviceWaitIdle(VkDevice d) {
    DevData* dd = get_dev(d);
    if (!dd || !dd->DeviceWaitIdle) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = dd->DeviceWaitIdle(d);
    if (g_sm_calllog_enabled && dd->record_host_wait) {
        sm_calllog_on_host_wait_sync(SMCL_HOST_WAIT_DEVICE_IDLE, (uint64_t)(uintptr_t)d, 0ull, (int32_t)r);
    }
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL hk_WaitForFences(VkDevice d, uint32_t fenceCount, const VkFence* pFences, VkBool32 waitAll, uint64_t timeout) {
    DevData* dd = get_dev(d);
    if (!dd || !dd->WaitForFences) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = dd->WaitForFences(d, fenceCount, pFences, waitAll, timeout);
    if (g_sm_calllog_enabled && dd->record_host_wait && r == VK_SUCCESS) {
        uint64_t f0 = (fenceCount > 0u && pFences) ? (uint64_t)(uintptr_t)pFences[0] : 0ull;
        uint64_t packed = ((uint64_t)(waitAll ? 1u : 0u) << 32) | (uint64_t)fenceCount;
        sm_calllog_on_host_wait_sync(SMCL_HOST_WAIT_FENCES, f0, packed, (int32_t)r);
    }
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL hk_WaitSemaphores(VkDevice d, const VkSemaphoreWaitInfo* pWaitInfo, uint64_t timeout) {
    DevData* dd = get_dev(d);
    if (!dd || !dd->WaitSemaphores) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = dd->WaitSemaphores(d, pWaitInfo, timeout);
    if (g_sm_calllog_enabled && dd->record_host_wait && r == VK_SUCCESS && pWaitInfo && pWaitInfo->pSemaphores) {
        for (uint32_t i = 0; i < pWaitInfo->semaphoreCount; ++i) {
            uint64_t sh = (uint64_t)(uintptr_t)pWaitInfo->pSemaphores[i];
            uint64_t val = pWaitInfo->pValues ? pWaitInfo->pValues[i] : 0ull;
            sm_calllog_on_host_wait_sync(SMCL_HOST_WAIT_SEMAPHORE, sh, val, (int32_t)r);
        }
    }
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL hk_WaitSemaphoresKHR(VkDevice d, const VkSemaphoreWaitInfo* pWaitInfo, uint64_t timeout) {
    DevData* dd = get_dev(d);
    if (!dd || !dd->WaitSemaphoresKHR) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = dd->WaitSemaphoresKHR(d, pWaitInfo, timeout);
    if (g_sm_calllog_enabled && dd->record_host_wait && r == VK_SUCCESS && pWaitInfo && pWaitInfo->pSemaphores) {
        for (uint32_t i = 0; i < pWaitInfo->semaphoreCount; ++i) {
            uint64_t sh = (uint64_t)(uintptr_t)pWaitInfo->pSemaphores[i];
            uint64_t val = pWaitInfo->pValues ? pWaitInfo->pValues[i] : 0ull;
            sm_calllog_on_host_wait_sync(SMCL_HOST_WAIT_SEMAPHORE, sh, val, (int32_t)r);
        }
    }
    return r;
}

VKAPI_ATTR VkResult VKAPI_CALL hk_SignalSemaphore(VkDevice d, const VkSemaphoreSignalInfo* si) {
    DevData* dd = get_dev(d);
    VkResult r = dd->SignalSemaphore(d, si);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && si && si->semaphore && si->value > 0) {
        std::lock_guard<std::mutex> lk(dd->submit_mtx);
        uint64_t sh = (uint64_t)(uintptr_t)si->semaphore;
        if (dd->mq_mode) {
            if (dd->sem_is_timeline.count(sh)) {
                sm_calllog_on_host_signal_sem(si->semaphore, si->value);
            }
        } else {
            if (si->value > dd->sem_val[sh]) dd->sem_val[sh] = si->value;
            flush_ready_submits_locked(dd);
        }
    }
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL hk_SignalSemaphoreKHR(VkDevice d, const VkSemaphoreSignalInfo* si) {
    DevData* dd = get_dev(d);
    VkResult r = dd->SignalSemaphoreKHR(d, si);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && si && si->semaphore && si->value > 0) {
        std::lock_guard<std::mutex> lk(dd->submit_mtx);
        uint64_t sh = (uint64_t)(uintptr_t)si->semaphore;
        if (dd->mq_mode) {
            if (dd->sem_is_timeline.count(sh)) {
                sm_calllog_on_host_signal_sem(si->semaphore, si->value);
            }
        } else {
            if (si->value > dd->sem_val[sh]) dd->sem_val[sh] = si->value;
            flush_ready_submits_locked(dd);
        }
    }
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateSemaphore(VkDevice d, const VkSemaphoreCreateInfo* ci, const VkAllocationCallbacks* c, VkSemaphore* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateSemaphore(d, ci, c, out);
    if (r == VK_SUCCESS && out && *out && ci) {
        bool is_tl = false;
        uint64_t init_val = 0ull;
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO) {
                const auto* tci = reinterpret_cast<const VkSemaphoreTypeCreateInfo*>(n);
                if (tci->semaphoreType == VK_SEMAPHORE_TYPE_TIMELINE) {
                    is_tl = true;
                    init_val = tci->initialValue;
                }
                break;
            }
        }
        uint64_t sh = (uint64_t)(uintptr_t)*out;
        if (is_tl) {
            std::lock_guard<std::mutex> lk(dd->submit_mtx);
            dd->sem_val[sh] = init_val;
            dd->sem_is_timeline.insert(sh);
        }
        if (g_sm_calllog_enabled && (dd->mq_mode || sm_calllog_is_snapshot_mode())) {
            sm_calllog_on_create_semaphore(*out, is_tl ? 1u : 0u, init_val);
            if (sm_calllog_is_snapshot_mode()) {
                smrast::capture::mid_session_tracker().on_create_sem_meta(*out, is_tl);
            }
        }
    }
    return r;
}
VKAPI_ATTR void VKAPI_CALL hk_DestroySemaphore(VkDevice d, VkSemaphore sem, const VkAllocationCallbacks* c) {
    DevData* dd = get_dev(d);
    if (sem) {
        uint64_t sh = (uint64_t)(uintptr_t)sem;
        {
            std::lock_guard<std::mutex> lk(dd->submit_mtx);
            dd->sem_val.erase(sh);
            dd->sem_is_timeline.erase(sh);
        }
        if (g_sm_calllog_enabled && (dd->mq_mode || sm_calllog_is_snapshot_mode())) {
            sm_calllog_on_destroy_obj(SMCL_DESTROY_SEM, sh);
        }
    }
    dd->DestroySemaphore(d, sem, c);
}

VKAPI_ATTR VkResult VKAPI_CALL hk_QueueSubmit(VkQueue q, uint32_t cnt, const VkSubmitInfo* ps, VkFence f) {
    DevData* dd = get_dev(q);
    if (g_sm_calllog_enabled && cnt > 0 && ps) {
        if (dd->mq_mode) {
            uint8_t qslot = get_queue_slot(dd, q);
            std::vector<uint64_t> submit_ids;
            submit_ids.reserve(cnt);
            uint64_t ts1 = 0ull;
            {
                std::lock_guard<std::mutex> lk(dd->submit_mtx);
                uint64_t ts0 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
                const bool snap_idle = sm_calllog_is_snapshot_mode() && !sm_calllog_is_recording();
                if (!snap_idle) {
                    std::vector<void*> submit_cbs;
                    for (uint32_t i = 0; i < cnt; ++i) {
                        if (!ps[i].pCommandBuffers) continue;
                        for (uint32_t j = 0; j < ps[i].commandBufferCount; ++j) {
                            submit_cbs.push_back((void*)ps[i].pCommandBuffers[j]);
                        }
                    }
                    if (!submit_cbs.empty()) sm_calllog_harvest_dirty(submit_cbs.data(), (uint32_t)submit_cbs.size());
                    else if (sm_calllog_has_shadowed_slabs()) sm_calllog_harvest_dirty();
                } else if (sm_calllog_has_shadowed_slabs()) {
                    sm_calllog_flush_shadow_writebacks_idle();
                }
                ts1 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
                if (__builtin_expect(dd->profile_cap, 0)) {
                    dd->prof_sub_dirty_ns.fetch_add(ts1 - ts0, std::memory_order_relaxed);
                    dd->prof_sub_cnt.fetch_add(1u, std::memory_order_relaxed);
                }
                for (uint32_t i = 0; i < cnt; ++i) {
                    const VkTimelineSemaphoreSubmitInfo* tsi = nullptr;
                    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ps[i].pNext); n; n = n->pNext) {
                        if (n->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                            tsi = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(n);
                            break;
                        }
                    }
                    std::vector<uint64_t> bin_waits, bin_sigs;
                    std::vector<SmClSemOpV2> waits, sigs;
                    if (ps[i].pWaitSemaphores) {
                        for (uint32_t w = 0; w < ps[i].waitSemaphoreCount; ++w) {
                            uint64_t sh = (uint64_t)(uintptr_t)ps[i].pWaitSemaphores[w];
                            if (!sh) continue;
                            const bool is_tl = (dd->sem_is_timeline.count(sh) != 0);
                            if (!is_tl && sm_calllog_is_snapshot_mode()) bin_waits.push_back(sh);
                            if (!snap_idle) {
                                const uint64_t val = (is_tl && tsi && tsi->pWaitSemaphoreValues && w < tsi->waitSemaphoreValueCount)
                                    ? tsi->pWaitSemaphoreValues[w] : 0ull;
                                const uint64_t stg = ps[i].pWaitDstStageMask ? (uint64_t)ps[i].pWaitDstStageMask[w] : 0ull;
                                waits.push_back({sh, val, stg, is_tl ? (uint8_t)1u : (uint8_t)0u});
                            }
                        }
                    }
                    if (ps[i].pSignalSemaphores) {
                        for (uint32_t s = 0; s < ps[i].signalSemaphoreCount; ++s) {
                            uint64_t sh = (uint64_t)(uintptr_t)ps[i].pSignalSemaphores[s];
                            if (!sh) continue;
                            const bool is_tl = (dd->sem_is_timeline.count(sh) != 0);
                            if (!is_tl && sm_calllog_is_snapshot_mode()) bin_sigs.push_back(sh);
                            if (!snap_idle) {
                                const uint64_t val = (is_tl && tsi && tsi->pSignalSemaphoreValues && s < tsi->signalSemaphoreValueCount)
                                    ? tsi->pSignalSemaphoreValues[s] : 0ull;
                                sigs.push_back({sh, val, (uint64_t)VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, is_tl ? (uint8_t)1u : (uint8_t)0u});
                            }
                        }
                    }
                    if (sm_calllog_is_snapshot_mode()) {
                        apply_cb_snap_ops_submit(dd,
                            bin_waits.empty() ? nullptr : bin_waits.data(), (uint32_t)bin_waits.size(),
                            ps[i].pCommandBuffers, ps[i].commandBufferCount,
                            bin_sigs.empty() ? nullptr : bin_sigs.data(), (uint32_t)bin_sigs.size());
                    }
                    if (!snap_idle) {
                        std::vector<SmClCbRef> cbs;
                        cbs.reserve(ps[i].commandBufferCount);
                        for (uint32_t j = 0; j < ps[i].commandBufferCount; ++j) {
                            SmClCbRef ref{};
                            if (snapshot_cb_ref_lazy(dd, ps[i].pCommandBuffers[j], ref)) {
                                cbs.push_back(ref);
                            } else {
                                fprintf(stderr, "[SmCallLog-Layer] ERROR: CB snapshot failed on QueueSubmit (cb=%p)\n",
                                        (void*)ps[i].pCommandBuffers[j]);
                            }
                        }
                        if (!cbs.empty() || !waits.empty() || !sigs.empty()) {
                            uint64_t sid = sm_calllog_emit_submit_mq_v2(
                                (uint64_t)(uintptr_t)q, qslot, 0u,
                                waits.data(), (uint32_t)waits.size(),
                                cbs.data(), (uint32_t)cbs.size(),
                                sigs.data(), (uint32_t)sigs.size());
                            if (sid) submit_ids.push_back(sid);
                            dd->stat_mq_submits++;
                        }
                    }
                }
            }
            // Unlock submit_mtx BEFORE driver submit -> true multi-queue GPU concurrency!
            uint64_t td0 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
            if (__builtin_expect(dd->profile_cap, 0)) {
                dd->prof_sub_rest_ns.fetch_add(td0 - ts1, std::memory_order_relaxed);
            }
            VkResult r = VK_SUCCESS;
            {
                std::unique_lock<std::mutex> hlk(dd->headless_q_mtx, std::defer_lock);
                if (dd->headless_wsi) hlk.lock();
                r = dd->QueueSubmit(q, cnt, ps, f);
            }
            uint64_t td1 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
            for (uint64_t sid : submit_ids) sm_calllog_emit_submit_commit(sid, (int32_t)r);
            if (__builtin_expect(dd->profile_cap, 0)) {
                dd->prof_sub_drv_ns.fetch_add(td1 - td0, std::memory_order_relaxed);
                dd->prof_sub_rest_ns.fetch_add(layer_now_ns() - td1, std::memory_order_relaxed);
            }
            if (r == VK_SUCCESS && dd->lockstep_submit && dd->QueueWaitIdle) dd->QueueWaitIdle(q);
            return r;
        }
        std::unique_lock<std::mutex> lk(dd->submit_mtx);
        uint64_t parked_before = dd->stat_parked_submits;
        std::vector<void*> submit_cbs;
        for (uint32_t i = 0; i < cnt; ++i) {
            if (!ps[i].pCommandBuffers) continue;
            for (uint32_t j = 0; j < ps[i].commandBufferCount; ++j) {
                submit_cbs.push_back((void*)ps[i].pCommandBuffers[j]);
            }
        }
        if (!submit_cbs.empty()) sm_calllog_harvest_dirty(submit_cbs.data(), (uint32_t)submit_cbs.size());
        else if (sm_calllog_has_shadowed_slabs()) sm_calllog_harvest_dirty();
        for (uint32_t i = 0; i < cnt; ++i) {
            const VkTimelineSemaphoreSubmitInfo* tsi = nullptr;
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ps[i].pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                    tsi = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(n);
                    break;
                }
            }
            DevData::PendingSubmit entry;
            entry.cbs.reserve(ps[i].commandBufferCount);
            if (sm_calllog_is_snapshot_mode()) {
                std::vector<uint64_t> bw, bs;
                for (uint32_t w = 0; w < ps[i].waitSemaphoreCount && ps[i].pWaitSemaphores; ++w) {
                    uint64_t sh = (uint64_t)(uintptr_t)ps[i].pWaitSemaphores[w];
                    if (sh && dd->sem_is_timeline.count(sh) == 0) bw.push_back(sh);
                }
                for (uint32_t s = 0; s < ps[i].signalSemaphoreCount && ps[i].pSignalSemaphores; ++s) {
                    uint64_t sh = (uint64_t)(uintptr_t)ps[i].pSignalSemaphores[s];
                    if (sh && dd->sem_is_timeline.count(sh) == 0) bs.push_back(sh);
                }
                apply_cb_snap_ops_submit(dd,
                    bw.empty() ? nullptr : bw.data(), (uint32_t)bw.size(),
                    ps[i].pCommandBuffers, ps[i].commandBufferCount,
                    bs.empty() ? nullptr : bs.data(), (uint32_t)bs.size());
            }
            if (!sm_calllog_is_snapshot_mode() || sm_calllog_is_recording()) {
                for (uint32_t j = 0; j < ps[i].commandBufferCount; ++j) {
                    SmClCbRef ref{};
                    if (snapshot_cb_ref_lazy(dd, ps[i].pCommandBuffers[j], ref)) entry.cbs.push_back(ref);
                }
            }
            if (tsi && tsi->pWaitSemaphoreValues) {
                uint32_t wc = std::min(ps[i].waitSemaphoreCount, tsi->waitSemaphoreValueCount);
                for (uint32_t w = 0; w < wc; ++w) {
                    if (tsi->pWaitSemaphoreValues[w] > 0 && ps[i].pWaitSemaphores && ps[i].pWaitSemaphores[w])
                        entry.waits.push_back({(uint64_t)(uintptr_t)ps[i].pWaitSemaphores[w], tsi->pWaitSemaphoreValues[w]});
                }
            }
            if (tsi && tsi->pSignalSemaphoreValues) {
                uint32_t sc = std::min(ps[i].signalSemaphoreCount, tsi->signalSemaphoreValueCount);
                for (uint32_t s = 0; s < sc; ++s) {
                    if (tsi->pSignalSemaphoreValues[s] > 0 && ps[i].pSignalSemaphores && ps[i].pSignalSemaphores[s])
                        entry.signals.push_back({(uint64_t)(uintptr_t)ps[i].pSignalSemaphores[s], tsi->pSignalSemaphoreValues[s]});
                }
            }
            if (!entry.cbs.empty() || !entry.signals.empty()) record_submit_entry_locked(dd, std::move(entry));
        }
        bool any_parked_now = (dd->stat_parked_submits > parked_before);
        bool hold_lock = dd->lockstep_submit && !any_parked_now && dd->pending_submits.empty();
        if (!hold_lock) lk.unlock();
        VkResult r = dd->QueueSubmit(q, cnt, ps, f);
        if (r == VK_SUCCESS && dd->lockstep_submit && !any_parked_now && dd->QueueWaitIdle) dd->QueueWaitIdle(q);
        return r;
    }
    VkResult r = dd->QueueSubmit(q, cnt, ps, f);
    if (r == VK_SUCCESS && dd->lockstep_submit && dd->QueueWaitIdle) dd->QueueWaitIdle(q);
    return r;
}
static VkResult do_QueueSubmit2(PFN_vkQueueSubmit2 fn, VkQueue q, uint32_t cnt, const VkSubmitInfo2* ps, VkFence f) {
    DevData* dd = get_dev(q);
    if (g_sm_calllog_enabled && cnt > 0 && ps && dd) {
        if (dd->mq_mode) {
            uint8_t qslot = get_queue_slot(dd, q);
            std::vector<uint64_t> submit_ids;
            submit_ids.reserve(cnt);
            uint64_t ts1 = 0ull;
            {
                std::lock_guard<std::mutex> lk(dd->submit_mtx);
                uint64_t ts0 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
                const bool snap_idle = sm_calllog_is_snapshot_mode() && !sm_calllog_is_recording();
                if (!snap_idle) {
                    std::vector<void*> submit_cbs;
                    for (uint32_t i = 0; i < cnt; ++i) {
                        if (!ps[i].pCommandBufferInfos) continue;
                        for (uint32_t j = 0; j < ps[i].commandBufferInfoCount; ++j) {
                            submit_cbs.push_back((void*)ps[i].pCommandBufferInfos[j].commandBuffer);
                        }
                    }
                    if (!submit_cbs.empty()) sm_calllog_harvest_dirty(submit_cbs.data(), (uint32_t)submit_cbs.size());
                    else if (sm_calllog_has_shadowed_slabs()) sm_calllog_harvest_dirty();
                } else if (sm_calllog_has_shadowed_slabs()) {
                    sm_calllog_flush_shadow_writebacks_idle();
                }
                ts1 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
                if (__builtin_expect(dd->profile_cap, 0)) {
                    dd->prof_sub_dirty_ns.fetch_add(ts1 - ts0, std::memory_order_relaxed);
                    dd->prof_sub_cnt.fetch_add(1u, std::memory_order_relaxed);
                }
                for (uint32_t i = 0; i < cnt; ++i) {
                    std::vector<uint64_t> bin_waits, bin_sigs;
                    std::vector<SmClSemOpV2> waits, sigs;
                    for (uint32_t w = 0; w < ps[i].waitSemaphoreInfoCount; ++w) {
                        const auto& wi = ps[i].pWaitSemaphoreInfos[w];
                        uint64_t sh = (uint64_t)(uintptr_t)wi.semaphore;
                        if (!sh) continue;
                        const bool is_tl = (dd->sem_is_timeline.count(sh) != 0);
                        if (!is_tl && sm_calllog_is_snapshot_mode()) bin_waits.push_back(sh);
                        if (!snap_idle) {
                            waits.push_back({sh, is_tl ? wi.value : 0ull, (uint64_t)wi.stageMask, is_tl ? (uint8_t)1u : (uint8_t)0u});
                        }
                    }
                    for (uint32_t s = 0; s < ps[i].signalSemaphoreInfoCount; ++s) {
                        const auto& si = ps[i].pSignalSemaphoreInfos[s];
                        uint64_t sh = (uint64_t)(uintptr_t)si.semaphore;
                        if (!sh) continue;
                        const bool is_tl = (dd->sem_is_timeline.count(sh) != 0);
                        if (!is_tl && sm_calllog_is_snapshot_mode()) bin_sigs.push_back(sh);
                        if (!snap_idle) {
                            sigs.push_back({sh, is_tl ? si.value : 0ull, (uint64_t)si.stageMask, is_tl ? (uint8_t)1u : (uint8_t)0u});
                        }
                    }
                    if (sm_calllog_is_snapshot_mode()) {
                        std::vector<VkCommandBuffer> sub_cbs;
                        if (ps[i].pCommandBufferInfos && ps[i].commandBufferInfoCount > 0u) {
                            sub_cbs.reserve(ps[i].commandBufferInfoCount);
                            for (uint32_t j = 0; j < ps[i].commandBufferInfoCount; ++j)
                                sub_cbs.push_back(ps[i].pCommandBufferInfos[j].commandBuffer);
                        }
                        apply_cb_snap_ops_submit(dd,
                            bin_waits.empty() ? nullptr : bin_waits.data(), (uint32_t)bin_waits.size(),
                            sub_cbs.empty() ? nullptr : sub_cbs.data(), (uint32_t)sub_cbs.size(),
                            bin_sigs.empty() ? nullptr : bin_sigs.data(), (uint32_t)bin_sigs.size());
                    }
                    if (!snap_idle) {
                        std::vector<SmClCbRef> cbs;
                        cbs.reserve(ps[i].commandBufferInfoCount);
                        for (uint32_t j = 0; j < ps[i].commandBufferInfoCount; ++j) {
                            SmClCbRef ref{};
                            if (snapshot_cb_ref_lazy(dd, ps[i].pCommandBufferInfos[j].commandBuffer, ref)) {
                                cbs.push_back(ref);
                            } else {
                                fprintf(stderr, "[SmCallLog-Layer] ERROR: CB snapshot failed on QueueSubmit2 (cb=%p)\n",
                                        (void*)ps[i].pCommandBufferInfos[j].commandBuffer);
                            }
                        }
                        if (!cbs.empty() || !waits.empty() || !sigs.empty()) {
                            uint64_t sid = sm_calllog_emit_submit_mq_v2(
                                (uint64_t)(uintptr_t)q, qslot, (uint8_t)(ps[i].flags & 0xFFu),
                                waits.data(), (uint32_t)waits.size(),
                                cbs.data(), (uint32_t)cbs.size(),
                                sigs.data(), (uint32_t)sigs.size());
                            if (sid) submit_ids.push_back(sid);
                            dd->stat_mq_submits++;
                        }
                    }
                }
            }
            uint64_t td0 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
            if (__builtin_expect(dd->profile_cap, 0)) {
                dd->prof_sub_rest_ns.fetch_add(td0 - ts1, std::memory_order_relaxed);
            }
            VkResult r = VK_SUCCESS;
            {
                std::unique_lock<std::mutex> hlk(dd->headless_q_mtx, std::defer_lock);
                if (dd->headless_wsi) hlk.lock();
                r = fn(q, cnt, ps, f);
            }
            uint64_t td1 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
            for (uint64_t sid : submit_ids) sm_calllog_emit_submit_commit(sid, (int32_t)r);
            if (__builtin_expect(dd->profile_cap, 0)) {
                dd->prof_sub_drv_ns.fetch_add(td1 - td0, std::memory_order_relaxed);
                dd->prof_sub_rest_ns.fetch_add(layer_now_ns() - td1, std::memory_order_relaxed);
            }
            if (r == VK_SUCCESS && dd->lockstep_submit && dd->QueueWaitIdle) dd->QueueWaitIdle(q);
            return r;
        }
        std::unique_lock<std::mutex> lk(dd->submit_mtx);
        uint64_t parked_before = dd->stat_parked_submits;
        std::vector<void*> submit_cbs;
        for (uint32_t i = 0; i < cnt; ++i) {
            if (!ps[i].pCommandBufferInfos) continue;
            for (uint32_t j = 0; j < ps[i].commandBufferInfoCount; ++j) {
                submit_cbs.push_back((void*)ps[i].pCommandBufferInfos[j].commandBuffer);
            }
        }
        if (!submit_cbs.empty()) sm_calllog_harvest_dirty(submit_cbs.data(), (uint32_t)submit_cbs.size());
        else if (sm_calllog_has_shadowed_slabs()) sm_calllog_harvest_dirty();
        for (uint32_t i = 0; i < cnt; ++i) {
            DevData::PendingSubmit entry;
            entry.cbs.reserve(ps[i].commandBufferInfoCount);
            if (sm_calllog_is_snapshot_mode()) {
                std::vector<uint64_t> bw, bs;
                for (uint32_t w = 0; w < ps[i].waitSemaphoreInfoCount && ps[i].pWaitSemaphoreInfos; ++w) {
                    uint64_t sh = (uint64_t)(uintptr_t)ps[i].pWaitSemaphoreInfos[w].semaphore;
                    if (sh && dd->sem_is_timeline.count(sh) == 0) bw.push_back(sh);
                }
                for (uint32_t s = 0; s < ps[i].signalSemaphoreInfoCount && ps[i].pSignalSemaphoreInfos; ++s) {
                    uint64_t sh = (uint64_t)(uintptr_t)ps[i].pSignalSemaphoreInfos[s].semaphore;
                    if (sh && dd->sem_is_timeline.count(sh) == 0) bs.push_back(sh);
                }
                std::vector<VkCommandBuffer> sub_cbs;
                if (ps[i].pCommandBufferInfos && ps[i].commandBufferInfoCount > 0u) {
                    sub_cbs.reserve(ps[i].commandBufferInfoCount);
                    for (uint32_t j = 0; j < ps[i].commandBufferInfoCount; ++j)
                        sub_cbs.push_back(ps[i].pCommandBufferInfos[j].commandBuffer);
                }
                apply_cb_snap_ops_submit(dd,
                    bw.empty() ? nullptr : bw.data(), (uint32_t)bw.size(),
                    sub_cbs.empty() ? nullptr : sub_cbs.data(), (uint32_t)sub_cbs.size(),
                    bs.empty() ? nullptr : bs.data(), (uint32_t)bs.size());
            }
            if (!sm_calllog_is_snapshot_mode() || sm_calllog_is_recording()) {
                for (uint32_t j = 0; j < ps[i].commandBufferInfoCount; ++j) {
                    SmClCbRef ref{};
                    if (snapshot_cb_ref_lazy(dd, ps[i].pCommandBufferInfos[j].commandBuffer, ref)) entry.cbs.push_back(ref);
                }
            }
            for (uint32_t w = 0; w < ps[i].waitSemaphoreInfoCount; ++w) {
                const auto& wi = ps[i].pWaitSemaphoreInfos[w];
                if (wi.semaphore && wi.value > 0)
                    entry.waits.push_back({(uint64_t)(uintptr_t)wi.semaphore, wi.value});
            }
            for (uint32_t s = 0; s < ps[i].signalSemaphoreInfoCount; ++s) {
                const auto& si = ps[i].pSignalSemaphoreInfos[s];
                if (si.semaphore && si.value > 0)
                    entry.signals.push_back({(uint64_t)(uintptr_t)si.semaphore, si.value});
            }
            if (!entry.cbs.empty() || !entry.signals.empty()) record_submit_entry_locked(dd, std::move(entry));
        }
        bool any_parked_now = (dd->stat_parked_submits > parked_before);
        bool hold_lock = dd->lockstep_submit && !any_parked_now && dd->pending_submits.empty();
        if (!hold_lock) lk.unlock();
        VkResult r = fn(q, cnt, ps, f);
        if (r == VK_SUCCESS && dd->lockstep_submit && !any_parked_now && dd->QueueWaitIdle) dd->QueueWaitIdle(q);
        return r;
    }
    VkResult r = fn(q, cnt, ps, f);
    if (r == VK_SUCCESS && dd && dd->lockstep_submit && dd->QueueWaitIdle) dd->QueueWaitIdle(q);
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL hk_QueueSubmit2(VkQueue q, uint32_t c, const VkSubmitInfo2* ps, VkFence f) { return do_QueueSubmit2(get_dev(q)->QueueSubmit2, q, c, ps, f); }
VKAPI_ATTR VkResult VKAPI_CALL hk_QueueSubmit2KHR(VkQueue q, uint32_t c, const VkSubmitInfo2* ps, VkFence f) { return do_QueueSubmit2(get_dev(q)->QueueSubmit2KHR, q, c, ps, f); }


} // namespace smrast::capture::layer
#pragma GCC visibility pop
