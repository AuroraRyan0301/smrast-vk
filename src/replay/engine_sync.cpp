// Part of libsmrast_replay (engine_sync)
#include "smrast/replay/replay_engine.h"
#include "smrast_scatter_copy_spv.h"

namespace smrast::replay {

bool VkReplayEngine::has_gpu_work_inflight() const {
    if (sync_mode) return cb_used > 0;
    if (slots[cur_slot].cb_used > 0 || !pending_upds.empty() || !pending_copy_groups.empty() || !pending_qresets.empty()) return true;
    for (size_t s = 0; s < NUM_SLOTS; ++s) {
        if (slots[s].in_flight || mq_present_inflight[s]) return true;
    }
    if (coal_active) return true;
    if (seen_mq) {
        for (int l = 0; l < 5; ++l) if (!mq_inflight[l].empty()) return true;
    }
    return false;
}

bool VkReplayEngine::ensure_staging_ring() {
    if (staging_ring_ptr) return true;
    if (staging_ring_failed || !CreateBuffer || !AllocateMemory || !BindBufferMemory || !MapMemory || !CmdCopyBuffer) {
        staging_ring_failed = true;
        return false;
    }
    const uint64_t kCap = (!seen_mq && caps.vram_total_bytes >= (16ull << 30)) ? (256ull * 1024ull * 1024ull) : (64ull * 1024ull * 1024ull);
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, kCap,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    if (CreateBuffer(dev, &bci, nullptr, &staging_ring_buf) != VK_SUCCESS || !staging_ring_buf) {
        staging_ring_failed = true;
        return false;
    }
    VkMemoryRequirements mr{};
    GetBufferMemoryRequirements(dev, staging_ring_buf, &mr);
    uint32_t mti = find_mem_type_readback(mr.memoryTypeBits);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mti};
    if (AllocateMemory(dev, &mai, nullptr, &staging_ring_mem) != VK_SUCCESS || !staging_ring_mem ||
        BindBufferMemory(dev, staging_ring_buf, staging_ring_mem, 0) != VK_SUCCESS) {
        if (staging_ring_buf) { DestroyBuffer(dev, staging_ring_buf, nullptr); staging_ring_buf = VK_NULL_HANDLE; }
        if (staging_ring_mem) { FreeMemory(dev, staging_ring_mem, nullptr); staging_ring_mem = VK_NULL_HANDLE; }
        staging_ring_failed = true;
        return false;
    }
    void* ptr = nullptr;
    if (MapMemory(dev, staging_ring_mem, 0, kCap, 0, &ptr) != VK_SUCCESS || !ptr) {
        DestroyBuffer(dev, staging_ring_buf, nullptr); staging_ring_buf = VK_NULL_HANDLE;
        FreeMemory(dev, staging_ring_mem, nullptr); staging_ring_mem = VK_NULL_HANDLE;
        staging_ring_failed = true;
        return false;
    }
    staging_ring_ptr = reinterpret_cast<uint8_t*>(ptr);
    staging_ring_cap = kCap;
    staging_head = 0;
    staging_tail = 0;
    return true;
}

void VkReplayEngine::reclaim_staging_ring() {
    if (staging_inflight.empty()) {
        if (can_reset_staging_ring(true, has_staging_in_batch, coal_active, coal_inline_had_staging)) {
            staging_head = 0; staging_tail = 0; scatter_desc_head = 0u; scatter_desc_tail = 0u;
        }
        return;
    }
    if (GetSemaphoreCounterValue) {
        while (!staging_inflight.empty()) {
            const auto& fr = staging_inflight.front();
            VkSemaphore s = fr.sem ? fr.sem : upload_sem;
            if (!s) break;
            uint64_t done_val = 0;
            if (GetSemaphoreCounterValue(dev, s, &done_val) != VK_SUCCESS) break;
            if (fr.sem_val > done_val) break;
            staging_tail = fr.new_tail;
            if (fr.new_scatter_tail != UINT32_MAX) scatter_desc_tail = fr.new_scatter_tail;
            staging_inflight.pop_front();
        }
        if (can_reset_staging_ring(staging_inflight.empty(), has_staging_in_batch, coal_active, coal_inline_had_staging)) {
            staging_head = 0;
            staging_tail = 0;
            scatter_desc_head = 0u;
            scatter_desc_tail = 0u;
        }
    }
}

bool VkReplayEngine::alloc_staging_slice(size_t bytes, uint64_t& out_off) {
    if (bytes == 0 || sync_mode || !upload_sem || !ensure_staging_ring()) return false;
    const uint64_t need = (static_cast<uint64_t>(bytes) + 15ull) & ~15ull;
    if (need > staging_ring_cap / 2ull) return false;
    reclaim_staging_ring();
    for (int iter = 0; iter < 64 && !device_lost; ++iter) {
        if (can_reset_staging_ring(staging_inflight.empty(), has_staging_in_batch, coal_active, coal_inline_had_staging)) {
            staging_head = 0;
            staging_tail = 0;
            scatter_desc_head = 0u;
            scatter_desc_tail = 0u;
        }
        if (try_alloc_staging_ring_slice(staging_head, staging_tail, staging_ring_cap, bytes, out_off)) {
            return true;
        }
        if (has_staging_in_batch) {
            if (seen_mq) {
                flush_mq_uploads();
                reclaim_staging_ring();
                continue;
            } else if (!in_suspended_rp) {
                submit_current_batch(false);
                reclaim_staging_ring();
                continue;
            } else {
                return false;
            }
        }
        if (coal_active && coal_inline_had_staging && !in_coal_recording) {
            flush_coalesced_mq();
            reclaim_staging_ring();
            continue;
        }
        if (!staging_inflight.empty()) {
            VkSemaphore wsem = staging_inflight.front().sem ? staging_inflight.front().sem : upload_sem;
            uint64_t wv = staging_inflight.front().sem_val;
            auto wt0 = std::chrono::steady_clock::now();
            if (WaitSemaphores && wsem) {
                VkSemaphoreWaitInfo swi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &wsem, &wv};
                VkResult wr = WaitSemaphores(dev, &swi, 10000000000ull); // 10s safety timeout
                if (wr != VK_SUCCESS) {
                    fprintf(stderr, "[replay] ERROR: alloc_staging_slice WaitSemaphores r=%d (wv=%llu)\n",
                            (int)wr, (unsigned long long)wv);
                    if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
                    return false;
                }
            } else {
                QueueWaitIdle(seen_mq ? q_slots[3] : q);
            }
            prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
            staging_tail = staging_inflight.front().new_tail;
            if (staging_inflight.front().new_scatter_tail != UINT32_MAX) scatter_desc_tail = staging_inflight.front().new_scatter_tail;
            staging_inflight.pop_front();
            reclaim_staging_ring();
            continue;
        }
        break;
    }
    return false;
}

void VkReplayEngine::ensure_lazy_retire_for_hazard() {
    if (!pending_lazy_retire || sync_mode || !seen_mq) return;
    pending_lazy_retire = false;
    // Compiled traces with Pass 5 (2-Bank Ping-Pong DS Renaming) emit safe_depth=2 ONLY when
    // Frame F uses Bank B and Frame F-1 uses Bank (1-B) with zero lifecycle/non-pingpong DS hazards.
    // In that case we retire F-2 (freeing Bank B) while letting F-1 execute concurrently on Bank (1-B)!
    size_t dist = std::min<size_t>(std::max<uint16_t>(1u, cur_frame_safe_depth), NUM_SLOTS);
    size_t target_slot = (cur_slot + NUM_SLOTS - dist) % NUM_SLOTS;
    if (mq_present_inflight[target_slot]) {
        stat_drain_frame++;
        retire_slot(target_slot);
    }
}

void VkReplayEngine::exec_destroys(DeferredDestroys& d) {
    // Destroy dependent objects (AS/Micromap/views/FBs) BEFORE backing buffers/images/memory!
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    if (DestroyAccelerationStructureKHR) for (auto h : d.asses) if (h) DestroyAccelerationStructureKHR(dev, h, nullptr);
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
    if (DestroyMicromapEXT) for (auto h : d.micromaps) if (h) DestroyMicromapEXT(dev, h, nullptr);
#endif
    if (DestroyFramebuffer) for (auto h : d.fbs) if (h) DestroyFramebuffer(dev, h, nullptr);
    if (DestroyRenderPass) for (auto h : d.rpasses) if (h) DestroyRenderPass(dev, h, nullptr);
    if (DestroyImageView) for (auto h : d.iviews) if (h) DestroyImageView(dev, h, nullptr);
    if (DestroyBufferView) for (auto h : d.bviews) if (h) DestroyBufferView(dev, h, nullptr);
    if (DestroyBuffer) for (auto h : d.bufs) if (h) DestroyBuffer(dev, h, nullptr);
    if (DestroyImage) for (auto h : d.imgs) if (h) DestroyImage(dev, h, nullptr);
    if (DestroySampler) for (auto h : d.samps) if (h) DestroySampler(dev, h, nullptr);
    if (DestroyPipeline) for (auto h : d.pipes) if (h) DestroyPipeline(dev, h, nullptr);
    if (DestroyDescriptorSetLayout) for (auto h : d.dsls) if (h) DestroyDescriptorSetLayout(dev, h, nullptr);
    if (DestroyQueryPool) for (auto h : d.qpools) if (h) DestroyQueryPool(dev, h, nullptr);
    if (DestroySemaphore) for (auto h : d.sems) if (h) DestroySemaphore(dev, h, nullptr);
    for (const auto& mp : d.mems) {
        if (mp.first) {
            if (mp.second && UnmapMemory) UnmapMemory(dev, mp.first);
            if (FreeMemory) FreeMemory(dev, mp.first, nullptr);
        }
    }
    d.bufs.clear(); d.imgs.clear(); d.iviews.clear(); d.bviews.clear();
    d.samps.clear(); d.pipes.clear(); d.dsls.clear(); d.fbs.clear(); d.rpasses.clear();
    d.qpools.clear(); d.sems.clear(); d.mems.clear();
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    d.asses.clear();
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
    d.micromaps.clear();
#endif
}

void VkReplayEngine::reap_mq_slot(uint8_t lane) {
    if (!GetFenceStatus || !ResetFences || !ResetCommandPool) return;
    bool advanced = false;
    bool cp_advanced = false;
    while (!mq_inflight[lane].empty()) {
        auto& front = mq_inflight[lane].front();
        if (GetFenceStatus(dev, front.fence) != VK_SUCCESS) break;
        const uint32_t np = front.ts_active_pairs;
        if (np > 0u && front.ts_pool && GetQueryPoolResults && timestamp_period_ns > 0.0f && timestamp_valid_bits > 0u) {
            uint64_t stack_ts[32]{};
            std::vector<uint64_t> heap_ts;
            const uint32_t nq = np * 2u;
            uint64_t* ts = stack_ts;
            if (nq > 32u) { heap_ts.assign(nq, 0ull); ts = heap_ts.data(); }
            if (GetQueryPoolResults(dev, front.ts_pool, 0u, nq, nq * sizeof(uint64_t), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                const uint64_t mask = (timestamp_valid_bits >= 64u) ? ~0ull : ((1ull << timestamp_valid_bits) - 1ull);
                for (uint32_t k = 0u; k < np; ++k) {
                    bench_gpu_ts_raw.push_back({front.ts_fid, ts[2u * k] & mask, ts[2u * k + 1u] & mask, lane});
                }
            }
        }
        front.ts_active_pairs = 0u;
        front.ts_fid = 0ull;
        if (lane < 3u && front.lane_seq > lane_completed_val[lane]) {
            lane_completed_val[lane] = front.lane_seq;
            advanced = true;
        }
        const uint64_t reset_seq = front.lane_seq;
        ResetFences(dev, 1, &front.fence);
        ResetCommandPool(dev, front.cp, 0);
        if (lane < 3u && reset_seq > lane_cp_reset_val[lane]) {
            lane_cp_reset_val[lane] = reset_seq;
            cp_advanced = true;
        }
        mq_free[lane].push_back(std::move(front));
        mq_inflight[lane].pop_front();
    }
    if (advanced) {
        hazard_tracker.retire_completed(lane_completed_val);
        ds_renamer.reap(retired_submit_seq, lane_completed_val);
        if (!has_gpu_work_inflight()) bound_non_uab_ds.clear();
    }
    if (cp_advanced && ds_recycler.retired_count() > 0u) {
        reap_ds_recycler();
    }
}

bool VkReplayEngine::prepare_slot_gpu_ts(MqExecSlot& ms, uint64_t fid, uint32_t num_pairs) {
    if (!gpu_ts_enabled || num_pairs == 0u || !ms.cp || !CreateQueryPool || !AllocateCommandBuffers ||
        !BeginCommandBuffer || !EndCommandBuffer || !CmdResetQueryPool || !CmdWriteTimestamp) return false;
    if (ms.ts_pool == VK_NULL_HANDLE || ms.ts_pool_pairs < num_pairs) {
        if (ms.ts_pool != VK_NULL_HANDLE && DestroyQueryPool) {
            DestroyQueryPool(dev, ms.ts_pool, nullptr);
            ms.ts_pool = VK_NULL_HANDLE;
            ms.ts_pool_pairs = 0u;
        } else if (ms.ts_pool != VK_NULL_HANDLE) {
            abandoned_ts_pools.push_back(ms.ts_pool);
            ms.ts_pool = VK_NULL_HANDLE;
            ms.ts_pool_pairs = 0u;
        }
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, num_pairs * 2u, 0};
        if (CreateQueryPool(dev, &qpci, nullptr, &ms.ts_pool) != VK_SUCCESS || !ms.ts_pool) {
            ms.ts_pool = VK_NULL_HANDLE;
            ms.ts_pool_pairs = 0u;
            return false;
        }
        ms.ts_pool_pairs = num_pairs;
    }
    const size_t need_cbs = static_cast<size_t>(num_pairs) * 2u;
    if (ms.ts_cbs.size() < need_cbs) {
        const size_t add = need_cbs - ms.ts_cbs.size();
        std::vector<VkCommandBuffer> extra(add, VK_NULL_HANDLE);
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
            ms.cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, static_cast<uint32_t>(add)};
        if (AllocateCommandBuffers(dev, &cbai, extra.data()) != VK_SUCCESS) return false;
        for (VkCommandBuffer c : extra) if (!c) return false;
        ms.ts_cbs.insert(ms.ts_cbs.end(), extra.begin(), extra.end());
    }
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    for (uint32_t k = 0u; k < num_pairs; ++k) {
        VkCommandBuffer bcb = ms.ts_cbs[2u * k];
        VkCommandBuffer ecb = ms.ts_cbs[2u * k + 1u];
        BeginCommandBuffer(bcb, &bi);
        CmdResetQueryPool(bcb, ms.ts_pool, 2u * k, 2u);
        CmdWriteTimestamp(bcb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ms.ts_pool, 2u * k);
        EndCommandBuffer(bcb);
        BeginCommandBuffer(ecb, &bi);
        CmdWriteTimestamp(ecb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ms.ts_pool, 2u * k + 1u);
        EndCommandBuffer(ecb);
    }
    ms.ts_active_pairs = num_pairs;
    ms.ts_fid = fid;
    return true;
}

void VkReplayEngine::flush_gpu_ts_samples() {
    for (uint8_t l = 0u; l < 3u; ++l) {
        if (WaitForFences && !mq_inflight[l].empty() && mq_inflight[l].back().fence && !device_lost) {
            (void)WaitForFences(dev, 1u, &mq_inflight[l].back().fence, VK_TRUE, 5000000000ull);
        }
        reap_mq_slot(l);
    }
    smrast::common::sm_normalize_gpu_ts_raw_ticks(
        bench_gpu_ts_raw, timestamp_valid_bits, static_cast<double>(timestamp_period_ns), bench_gpu_ts_intervals);
}

VkResult VkReplayEngine::submit_aux_cb_wait(VkQueue target_q) {
    if (device_lost) return VK_ERROR_DEVICE_LOST;
    if (!aux_fence && CreateFence) {
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        CreateFence(dev, &fci, nullptr, &aux_fence);
    }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &aux_cb;
    VkResult sr = QueueSubmit(target_q, 1u, &si, aux_fence);
    if (sr != VK_SUCCESS) {
        stat_submit_fail++;
        sync_faulted = true;
        if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
        return sr;
    }
    VkResult wr = VK_SUCCESS;
    if (aux_fence && WaitForFences && ResetFences) {
        wr = WaitForFences(dev, 1u, &aux_fence, VK_TRUE, 30000000000ull);
        if (wr == VK_SUCCESS) ResetFences(dev, 1u, &aux_fence);
    } else {
        wr = QueueWaitIdle(target_q);
    }
    if (wr != VK_SUCCESS) {
        stat_submit_fail++;
        sync_faulted = true;
        if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
    }
    return wr;
}

VkReplayEngine::MqExecSlot VkReplayEngine::acquire_mq_slot(uint8_t lane, size_t need_cbs) {
    reap_mq_slot(lane);
    MqExecSlot ms{};
    if (!mq_free[lane].empty()) {
        ms = std::move(mq_free[lane].back());
        mq_free[lane].pop_back();
    } else {
        VkCommandPoolCreateInfo spci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, qf_idx};
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        CreateCommandPool(dev, &spci, nullptr, &ms.cp);
        CreateFence(dev, &fci, nullptr, &ms.fence);
    }
    while (ms.cbs.size() < need_cbs) {
        VkCommandBuffer ncb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, ms.cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        if (AllocateCommandBuffers(dev, &cbai, &ncb) != VK_SUCCESS || !ncb) break;
        ms.cbs.push_back(ncb);
    }
    return ms;
}

VkResult VkReplayEngine::wait_resolved_mq_lanes() {
    stat_wait_mq_lanes++;
    if (device_lost) return VK_ERROR_DEVICE_LOST;
    if (coal_active) flush_coalesced_mq();
    auto wt0 = std::chrono::steady_clock::now();
    const uint64_t snap_upload_val = upload_sem_val;
    const uint64_t snap_rb_val = tap_rb_sem_val;
    VkResult wr = VK_SUCCESS;
    if (WaitSemaphores) {
        VkSemaphore wsems[5];
        uint64_t wvals[5];
        const char* wtags[5] = {};
        static const char* kLaneTags[3] = {"lane0", "lane1", "lane2"};
        uint32_t wcnt = 0;
        if (upload_sem && upload_sem_val > 0) {
            wsems[wcnt] = upload_sem; wvals[wcnt] = upload_sem_val; wtags[wcnt] = "upload"; wcnt++;
        }
        if (tap_rb_sem && snap_rb_val > 0) {
            wsems[wcnt] = tap_rb_sem; wvals[wcnt] = snap_rb_val; wtags[wcnt] = "tap_rb"; wcnt++;
        }
        for (int l = 0; l < 3; ++l) {
            const uint64_t rv = lane_resolved_val(static_cast<uint8_t>(l));
            if (lane_done_sem[l] && rv > 0) {
                wsems[wcnt] = lane_done_sem[l]; wvals[wcnt] = rv; wtags[wcnt] = kLaneTags[l]; wcnt++;
            }
        }
        if (wcnt > 0) {
            VkSemaphoreWaitInfo swi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, wcnt, wsems, wvals};
            wr = WaitSemaphores(dev, &swi, 30000000000ull);
            if (wr != VK_SUCCESS) {
                stat_submit_fail++;
                sync_faulted = true;
                fprintf(stderr, "[replay] ERROR: wait_resolved_mq_lanes WaitSemaphores r=%d (unresolved_dag=%zu pending_reord=%zu)",
                        (int)wr, dag_tracker.unresolved_count(), mq_reorderer.pending_count());
                for (uint32_t i = 0; i < wcnt; ++i) {
                    uint64_t cur = 0;
                    VkResult gr = GetSemaphoreCounterValue ? GetSemaphoreCounterValue(dev, wsems[i], &cur) : VK_ERROR_FEATURE_NOT_PRESENT;
                    fprintf(stderr, " %s=%llu/%llu(gr=%d)", wtags[i], (unsigned long long)cur, (unsigned long long)wvals[i], (int)gr);
                }
                fprintf(stderr, "\n");
                if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
            }
        }
    } else {
        wr = QueueWaitIdle(q_slots[3]);
        if (wr == VK_SUCCESS && q_slots[0] != q_slots[3]) wr = QueueWaitIdle(q_slots[0]);
        if (wr == VK_SUCCESS && has_dedicated_rb_queue && q_readback) wr = QueueWaitIdle(q_readback);
        if (wr != VK_SUCCESS) {
            stat_submit_fail++;
            sync_faulted = true;
            if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
        }
    }
    if (wr == VK_SUCCESS && snap_upload_val > upload_completed_val) upload_completed_val = snap_upload_val;
    if (wr == VK_SUCCESS && tap_rb_sem && snap_rb_val > last_present_waited_val) {
        last_present_waited_val = snap_rb_val;
        for (auto it = present_img_rb_ticket.begin(); it != present_img_rb_ticket.end(); ) {
            if (it->second <= last_present_waited_val) it = present_img_rb_ticket.erase(it);
            else ++it;
        }
    }
    prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
    for (uint8_t l = 0; l < 5u; ++l) reap_mq_slot(l);
    return wr;
}

void VkReplayEngine::flush_mq_uploads() {
    if (pending_upds.empty() && pending_copy_groups.empty() && pending_qresets.empty()) return;
    if (coal_active) flush_coalesced_mq();
    if (device_lost) {
        pending_upds.clear(); pending_upd_bytes.clear();
        pending_copy_groups.clear(); pending_qresets.clear();
        pending_upload_spans.clear();
        has_staging_in_batch = false; pending_war_lane_mask = 0u;
        return;
    }
    static bool war_sync = (getenv("SMRAST_MQ_WAR_SYNC") == nullptr || atoi(getenv("SMRAST_MQ_WAR_SYNC")) != 0);
    const bool had_staging = has_staging_in_batch;
    const uint64_t batch_staging_end = staging_head;
    has_staging_in_batch = false;
    pending_war_lane_mask = 0u;
    std::vector<smrast::sync::IntervalHazardTracker::MemSpan> batch_spans;
    batch_spans.swap(pending_upload_spans);

    MqExecSlot ms = acquire_mq_slot(3u, 1u);
    if (ms.cbs.empty()) return;
    VkCommandBuffer cb = ms.cbs[0];
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    BeginCommandBuffer(cb, &bi);
    emit_pending_preamble(cb);
    EndCommandBuffer(cb);
    const uint64_t cand_val = upload_sem_val + 1ull;
    uint64_t cand_waited[3] = {last_lane_waited_by_upload[0], last_lane_waited_by_upload[1], last_lane_waited_by_upload[2]};
    auto st0 = std::chrono::steady_clock::now();
    VkResult sr = VK_SUCCESS;
    if (QueueSubmit2 && upload_sem) {
        VkSemaphoreSubmitInfo w_infos[4];
        uint32_t wcnt = 0;
        const uint64_t want_rb_w = (tap_rb_sem && pending_upload_rb_wait > last_rb_waited[3] && pending_upload_rb_wait > last_present_waited_val)
            ? pending_upload_rb_wait : 0ull;
        if (want_rb_w > 0ull) {
            w_infos[wcnt++] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                tap_rb_sem, want_rb_w, VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0};
        }
        if (war_sync || last_inline_upload_lane0_val > cand_waited[0]) {
            uint64_t war_req[3] = {0, 0, 0};
            if (war_sync) hazard_tracker.query_war(batch_spans, war_req);
            if (last_inline_upload_lane0_val > war_req[0]) war_req[0] = last_inline_upload_lane0_val;
            for (int l = 0; l < 3; ++l) {
                const uint64_t rv = std::min(lane_resolved_val(static_cast<uint8_t>(l)), war_req[l]);
                if (lane_done_sem[l] && rv > cand_waited[l]) {
                    w_infos[wcnt++] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                        lane_done_sem[l], rv, VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0};
                    cand_waited[l] = rv;
                }
            }
        }
        VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cb, 0};
        VkSemaphoreSubmitInfo sigi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, upload_sem, cand_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
        VkSubmitInfo2 si2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, wcnt, wcnt ? w_infos : nullptr, 1, &cbsi, 1, &sigi};
        sr = QueueSubmit2(q_slots[3], 1, &si2, ms.fence);
    } else {
        VkSemaphore w_sems[4]; uint64_t w_vals[4]; VkPipelineStageFlags w_stages[4];
        uint32_t wcnt = 0;
        if (tap_rb_sem && pending_upload_rb_wait > last_rb_waited[3] && pending_upload_rb_wait > last_present_waited_val) {
            w_sems[wcnt] = tap_rb_sem; w_vals[wcnt] = pending_upload_rb_wait;
            w_stages[wcnt] = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            wcnt++;
        }
        if (war_sync || last_inline_upload_lane0_val > cand_waited[0]) {
            uint64_t war_req[3] = {0, 0, 0};
            if (war_sync) hazard_tracker.query_war(batch_spans, war_req);
            if (last_inline_upload_lane0_val > war_req[0]) war_req[0] = last_inline_upload_lane0_val;
            for (int l = 0; l < 3; ++l) {
                const uint64_t rv = std::min(lane_resolved_val(static_cast<uint8_t>(l)), war_req[l]);
                if (lane_done_sem[l] && rv > cand_waited[l]) {
                    w_sems[wcnt] = lane_done_sem[l];
                    w_vals[wcnt] = rv;
                    w_stages[wcnt] = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                    wcnt++;
                    cand_waited[l] = rv;
                }
            }
        }
        VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, nullptr,
            wcnt, wcnt ? w_vals : nullptr,
            upload_sem ? 1u : 0u, upload_sem ? &cand_val : nullptr};
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, (upload_sem || wcnt) ? (void*)&tsi : nullptr,
            wcnt, wcnt ? w_sems : nullptr, wcnt ? w_stages : nullptr,
            1, &cb, upload_sem ? 1u : 0u, upload_sem ? &upload_sem : nullptr};
        sr = QueueSubmit(q_slots[3], 1, &si, ms.fence);
    }
    prof_submit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st0).count();
    if (sr == VK_SUCCESS) {
        upload_sem_val = cand_val;
        for (int l = 0; l < 3; ++l) last_lane_waited_by_upload[l] = cand_waited[l];
        if (tap_rb_sem && pending_upload_rb_wait > last_rb_waited[3]) last_rb_waited[3] = pending_upload_rb_wait;
        stat_batches_submitted++;
        if (had_staging) {
            staging_inflight.push_back({upload_sem, cand_val, batch_staging_end, scatter_desc_head});
        }
        mq_inflight[3].push_back(std::move(ms));
    } else {
        stat_submit_fail++;
        sync_faulted = true;
        fprintf(stderr, "[replay] ERROR: flush_mq_uploads QueueSubmit failed r=%d\n", (int)sr);
        if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
        if (ms.cp && ResetCommandPool) ResetCommandPool(dev, ms.cp, 0);
        mq_free[3].push_back(std::move(ms));
    }
}

void VkReplayEngine::retire_slot(size_t s) {
    FrameSlot& sl = slots[s];
    bool proven_complete = true;
    bool waited_mq_lanes = false;
    if (mq_present_inflight[s] && !device_lost && mq_present_fences[s]) {
        if (mq_reorderer.pending_count() > 0u || dag_tracker.unresolved_count() > 0u || !pending_v2_commits.empty()) {
            // Bounded non-blocking poll when cross-frame future producers are still pending
            if (GetFenceStatus && GetFenceStatus(dev, mq_present_fences[s]) == VK_SUCCESS) {
                ResetFences(dev, 1, &mq_present_fences[s]);
                mq_present_inflight[s] = false;
            } else {
                proven_complete = false;
            }
            for (uint8_t l = 0; l < 5u; ++l) reap_mq_slot(l);
        } else {
            if (coal_active) flush_coalesced_mq();
            auto wt0 = std::chrono::steady_clock::now();
            VkResult wr = WaitForFences(dev, 1, &mq_present_fences[s], VK_TRUE, 30000000000ull);
            prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
            if (wr != VK_SUCCESS) {
                stat_submit_fail++;
                sync_faulted = true;
                proven_complete = false;
                fprintf(stderr, "[replay] ERROR: retire_slot(%zu) mq_present WaitForFences r=%d "
                        "(cur_slot=%zu safe_depth=%u v2_pend=%zu reord=%zu dag_unres=%zu "
                        "inflight=[%zu,%zu,%zu,%zu] coal=%d copy_grps=%zu destroys=%d)\n",
                        s, (int)wr, cur_slot, (unsigned)cur_frame_safe_depth,
                        pending_v2_commits.size(), mq_reorderer.pending_count(), dag_tracker.unresolved_count(),
                        mq_inflight[0].size(), mq_inflight[1].size(), mq_inflight[2].size(), mq_inflight[3].size(),
                        (int)coal_active, pending_copy_groups.size(), (int)!sl.destroys.empty());
                if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
            } else {
                ResetFences(dev, 1, &mq_present_fences[s]);
                mq_present_inflight[s] = false;
                if (mq_present_lane_val[s][0] > lane_completed_val[0]) {
                    lane_completed_val[0] = mq_present_lane_val[s][0];
                }
                // Wait only on slot `s`'s own recorded async-lane watermarks (plus slot `s`'s upload
                // watermark when executing deferred destroys), never draining newer in-flight frames.
                for (uint8_t l = 1u; l < 3u && !device_lost; ++l) {
                    const uint64_t req = mq_present_lane_val[s][l];
                    if (req <= lane_completed_val[l]) continue;
                    if (lane_done_sem[l] && WaitSemaphores && req <= lane_resolved_val(l)) {
                        auto wt1 = std::chrono::steady_clock::now();
                        VkResult lwr = wait_timeline_sem_bounded(WaitSemaphores, dev, lane_done_sem[l], req,
                                                                 sync_faulted, device_lost, stat_submit_fail,
                                                                 "retire_slot async lane");
                        prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt1).count();
                        if (lwr == VK_SUCCESS && req > lane_completed_val[l]) lane_completed_val[l] = req;
                        else if (lwr != VK_SUCCESS) proven_complete = false;
                    } else {
                        proven_complete = false;
                    }
                }
                if (!sl.destroys.empty() && !device_lost) {
                    const uint64_t ureq = mq_present_upload_val[s];
                    if (ureq > upload_completed_val) {
                        if (upload_sem && WaitSemaphores) {
                            auto wt2 = std::chrono::steady_clock::now();
                            VkResult uwr = wait_upload_ticket_bounded(ureq, "retire_slot upload");
                            prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt2).count();
                            if (uwr != VK_SUCCESS) proven_complete = false;
                        } else {
                            proven_complete = false;
                        }
                    }
                    const uint64_t rreq = mq_present_rb_val[s];
                    if (tap_rb_sem && rreq > last_present_waited_val && !device_lost) {
                        if (WaitSemaphores) {
                            auto wt3 = std::chrono::steady_clock::now();
                            VkResult rwr = wait_rb_ticket_bounded(rreq, "retire_slot readback");
                            prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt3).count();
                            if (rwr != VK_SUCCESS) proven_complete = false;
                        } else {
                            proven_complete = false;
                        }
                    }
                    if (dag_tracker.unresolved_count() > 0u || !pending_v2_commits.empty() || mq_reorderer.pending_count() > 0u) {
                        proven_complete = false;
                    } else if (proven_complete) {
                        waited_mq_lanes = true;
                    }
                }
                hazard_tracker.retire_completed(lane_completed_val);
                for (uint8_t l = 0; l < 5u; ++l) reap_mq_slot(l);
                for (int _l = 0; _l < 3; ++_l) mq_present_lane_val[s][_l] = 0ull;
                mq_present_upload_val[s] = 0ull;
                mq_present_rb_val[s] = 0ull;
            }
        }
    }
    if (seen_mq && !mq_present_inflight[s] && !waited_mq_lanes && !sl.destroys.empty() && !device_lost) {
        if (mq_reorderer.pending_count() > 0u || dag_tracker.unresolved_count() > 0u || !pending_v2_commits.empty()) {
            proven_complete = false;
        } else if (wait_resolved_mq_lanes() != VK_SUCCESS || dag_tracker.unresolved_count() > 0u) {
            proven_complete = false;
        } else {
            waited_mq_lanes = true;
        }
    }
    if (sl.in_flight && !device_lost) {
        auto wt0 = std::chrono::steady_clock::now();
        VkResult wr = WaitForFences(dev, 1, &sl.fence, VK_TRUE, 30000000000ull);
        prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
        if (wr != VK_SUCCESS) {
            stat_submit_fail++;
            sync_faulted = true;
            proven_complete = false;
            fprintf(stderr, "[replay] ERROR: retire_slot(%zu) WaitForFences r=%d (seq=%llu)\n",
                    s, (int)wr, (unsigned long long)sl.submit_seq);
            if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
        } else {
            ResetFences(dev, 1, &sl.fence);
            sl.in_flight = false;
            if (sl.submit_seq > retired_submit_seq) retired_submit_seq = sl.submit_seq;
        }
    }
    if (!proven_complete) return; // Fail-closed: NEVER reset pools or destroy objects without CompletionProof!
    if (sl.cb_used > 0 || sl.cb_submitted > 0) {
        if (!device_lost && sl.cp && ResetCommandPool) ResetCommandPool(dev, sl.cp, 0);
        sl.cb_used = 0;
        sl.cb_submitted = 0;
    }
    sl.has_staging = false;
    sl.staging_start = 0;
    sl.staging_end = 0;
    if (!sl.destroys.empty()) exec_destroys(sl.destroys);
    ds_renamer.reap(retired_submit_seq, lane_completed_val);
    reap_ds_recycler();
    if (!has_gpu_work_inflight()) bound_non_uab_ds.clear();
}

void VkReplayEngine::begin_frame() {
    {
        auto& wm = frame_watermarks[replay_frame_seq & 15u];
        wm.frame_seq = replay_frame_seq;
        wm.single_q_seq = global_submit_seq;
        wm.mq_lane_val[0] = lane_done_val[0];
        wm.mq_lane_val[1] = lane_done_val[1];
        wm.mq_lane_val[2] = lane_done_val[2];
    }
    replay_frame_seq++;
    if (static_cast<uint32_t>(replay_frame_seq) == 0u || static_cast<uint32_t>(replay_frame_seq + 1ull) == 0u) {
        uab_slot_write_gen.clear();
        if (static_cast<uint32_t>(replay_frame_seq) == 0u) replay_frame_seq++;
    }
    if (sync_mode) return;
    cur_slot = (cur_slot + 1) % NUM_SLOTS;
    retire_slot(cur_slot);
    if (tap_rb_sem && taint_rb_ticket > 0ull) {
        if (taint_rb_ticket > last_present_waited_val) {
            require_render_rb_wait(taint_rb_ticket);
            require_upload_rb_wait(taint_rb_ticket);
        }
        taint_rb_ticket = 0ull;
    }
}

VkCommandBuffer VkReplayEngine::acquire_cb() {
    if (sync_mode) {
        if (cb_used >= cb_pool.size()) {
            VkCommandBuffer ncb = VK_NULL_HANDLE;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (AllocateCommandBuffers(dev, &cbai, &ncb) != VK_SUCCESS || !ncb) return aux_cb;
            cb_pool.push_back(ncb);
        }
        VkCommandBuffer out = cb_pool[cb_used++];
        ResetCommandBuffer(out, 0);
        return out;
    }
    FrameSlot& sl = slots[cur_slot];
    if (sl.cb_used >= sl.cbs.size()) {
        VkCommandBuffer ncb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, sl.cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        if (AllocateCommandBuffers(dev, &cbai, &ncb) != VK_SUCCESS || !ncb) return aux_cb;
        sl.cbs.push_back(ncb);
    }
    return sl.cbs[sl.cb_used++];
}

bool VkReplayEngine::ensure_scatter_copy_pipe() {
    if (scatter_pipe != VK_NULL_HANDLE) return true;
    if (scatter_init_tried) return false;
    scatter_init_tried = true;
    if (!dev || !CmdPushDescriptorSetKHR || !CmdDispatch || !CmdBindPipeline || !CmdPushConstants ||
        !CreateDescriptorSetLayout || !CreatePipelineLayout || !CreateShaderModule || !CreateComputePipelines ||
        !CreateBuffer || !AllocateMemory || !BindBufferMemory || !MapMemory || !GetBufferMemoryRequirements) {
        return false;
    }
    VkDescriptorSetLayoutBinding bs[3]{};
    for (uint32_t i = 0; i < 3u; ++i) {
        bs[i].binding = i;
        bs[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bs[i].descriptorCount = 1u;
        bs[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
        VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, 3u, bs};
    if (CreateDescriptorSetLayout(dev, &dci, nullptr, &scatter_dsl) != VK_SUCCESS || !scatter_dsl) return false;

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, 4u};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1u, &scatter_dsl, 1u, &pcr};
    if (CreatePipelineLayout(dev, &plci, nullptr, &scatter_pl) != VK_SUCCESS || !scatter_pl) return false;

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
        sizeof(kSmRastScatterCopySpv), kSmRastScatterCopySpv};
    VkShaderModule sm = VK_NULL_HANDLE;
    if (CreateShaderModule(dev, &smci, nullptr, &sm) != VK_SUCCESS || !sm) return false;

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                  VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", nullptr};
    cpci.layout = scatter_pl;
    VkResult pr = CreateComputePipelines(dev, pcache, 1u, &cpci, nullptr, &scatter_pipe);
    if (DestroyShaderModule) DestroyShaderModule(dev, sm, nullptr);
    if (pr != VK_SUCCESS || !scatter_pipe) { scatter_pipe = VK_NULL_HANDLE; return false; }

    constexpr uint32_t kCapChunks = 1u << 20; // 16 MiB = 1,048,576 chunks
    const VkDeviceSize cap_bytes = static_cast<VkDeviceSize>(kCapChunks) * sizeof(ScatterCopyChunk);
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, cap_bytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    if (CreateBuffer(dev, &bci, nullptr, &scatter_desc_buf) != VK_SUCCESS || !scatter_desc_buf) {
        DestroyPipeline(dev, scatter_pipe, nullptr); scatter_pipe = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements mr{};
    GetBufferMemoryRequirements(dev, scatter_desc_buf, &mr);
    uint32_t mti = find_mem_type_readback(mr.memoryTypeBits);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mti};
    if (AllocateMemory(dev, &mai, nullptr, &scatter_desc_mem) != VK_SUCCESS || !scatter_desc_mem ||
        BindBufferMemory(dev, scatter_desc_buf, scatter_desc_mem, 0) != VK_SUCCESS) {
        if (scatter_desc_buf) { DestroyBuffer(dev, scatter_desc_buf, nullptr); scatter_desc_buf = VK_NULL_HANDLE; }
        if (scatter_desc_mem) { FreeMemory(dev, scatter_desc_mem, nullptr); scatter_desc_mem = VK_NULL_HANDLE; }
        DestroyPipeline(dev, scatter_pipe, nullptr); scatter_pipe = VK_NULL_HANDLE;
        return false;
    }
    void* ptr = nullptr;
    if (MapMemory(dev, scatter_desc_mem, 0, cap_bytes, 0, &ptr) != VK_SUCCESS || !ptr) {
        DestroyBuffer(dev, scatter_desc_buf, nullptr); scatter_desc_buf = VK_NULL_HANDLE;
        FreeMemory(dev, scatter_desc_mem, nullptr); scatter_desc_mem = VK_NULL_HANDLE;
        DestroyPipeline(dev, scatter_pipe, nullptr); scatter_pipe = VK_NULL_HANDLE;
        return false;
    }
    scatter_desc_ptr = reinterpret_cast<ScatterCopyChunk*>(ptr);
    scatter_desc_cap = kCapChunks;
    scatter_desc_head = 0u;
    scatter_desc_tail = 0u;
    return true;
}

void VkReplayEngine::emit_pending_preamble(VkCommandBuffer cb) {
    if (!pending_qresets.empty()) {
        for (const auto& qr : pending_qresets) {
            if (CmdResetQueryPool && qr.qp && qr.count > 0) {
                CmdResetQueryPool(cb, qr.qp, qr.first, qr.count);
            }
        }
        pending_qresets.clear();
    }
    if (pending_upds.empty() && pending_copy_groups.empty()) return;
    bool want_scatter = false;
    if (!pending_copy_groups.empty() && staging_ring_buf) {
        for (const auto& g : pending_copy_groups) {
            if (g.regions.size() >= 8u && ssbo_capable_bufs.count(g.dst) != 0u) {
                want_scatter = true;
                break;
            }
        }
    }
    const bool use_scatter = want_scatter && ensure_scatter_copy_pipe();
    const VkPipelineStageFlags copy_stages = use_scatter
        ? (VkPipelineStageFlags)(VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
        : (VkPipelineStageFlags)VK_PIPELINE_STAGE_TRANSFER_BIT;
    const VkAccessFlags copy_write_acc = use_scatter
        ? (VkAccessFlags)(VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT)
        : (VkAccessFlags)VK_ACCESS_TRANSFER_WRITE_BIT;

    // 1. Pre-update barrier: finish all prior reads/writes on destination buffers
    VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        copy_write_acc | (use_scatter ? (VkAccessFlags)VK_ACCESS_SHADER_READ_BIT : (VkAccessFlags)0u)};
    CmdPipelineBarrier(cb,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        copy_stages,
        0, 1, &pre_mb, 0, nullptr, 0, nullptr);

    // 2a. Fast batched copies from persistent 64 MB staging ring (compute scatter-copy for >=8 regions, else CmdCopyBuffer)
    bool scatter_bound = false;
    auto alloc_scatter_chunks = [&](uint32_t nchunks, uint32_t& out_base) -> bool {
        if (nchunks == 0u || nchunks >= scatter_desc_cap / 2u) return false;
        const uint32_t head = scatter_desc_head;
        const uint32_t tail = scatter_desc_tail;
        if (head >= tail) {
            if (scatter_desc_cap - head >= nchunks && (head + nchunks < scatter_desc_cap || tail > 0u)) {
                out_base = head;
                scatter_desc_head = (head + nchunks == scatter_desc_cap) ? 0u : (head + nchunks);
                return true;
            }
            if (tail > nchunks) {
                out_base = 0u;
                scatter_desc_head = nchunks;
                return true;
            }
            return false;
        }
        if (tail - head > nchunks) {
            out_base = head;
            scatter_desc_head = head + nchunks;
            return true;
        }
        return false;
    };
    if (!pending_copy_groups.empty() && staging_ring_buf && CmdCopyBuffer) {
        constexpr size_t kSmallDsts = 16u;
        VkBuffer small_dsts[kSmallDsts];
        size_t small_cnt = 0u;
        std::unordered_set<VkBuffer> written_dsts;
        const bool use_set = pending_copy_groups.size() > kSmallDsts;
        if (use_set) written_dsts.reserve(pending_copy_groups.size());
        auto has_dst = [&](VkBuffer b) -> bool {
            if (use_set) return written_dsts.count(b) != 0u;
            for (size_t i = 0u; i < small_cnt; ++i) if (small_dsts[i] == b) return true;
            return false;
        };
        auto add_dst = [&](VkBuffer b) {
            if (use_set) written_dsts.insert(b);
            else small_dsts[small_cnt++] = b;
        };
        auto clr_dst = [&]() {
            if (use_set) written_dsts.clear();
            else small_cnt = 0u;
        };
        bool emitted_any = false;
        const uint64_t ssbo_lim = std::min<uint64_t>(max_ssbo_range, 0xFFFFFFFCull);
        for (size_t gi = 0; gi < pending_copy_groups.size(); ++gi) {
            const auto& grp = pending_copy_groups[gi];
            if (!grp.dst || grp.regions.empty()) continue;
            if (emitted_any && (!grp.disjoint || has_dst(grp.dst))) {
                VkMemoryBarrier waw{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, copy_write_acc, copy_write_acc};
                CmdPipelineBarrier(cb, copy_stages, copy_stages, 0, 1, &waw, 0, nullptr, 0, nullptr);
                clr_dst();
            }
            bool did_scatter = false;
            if (use_scatter && grp.regions.size() >= 8u && ssbo_capable_bufs.count(grp.dst) != 0u) {
                scratch_scatter_chunks.clear();
                scratch_scatter_fb_regs.clear();
                constexpr uint32_t kMaxChunkDwords = 1024u;
                for (const auto& r : grp.regions) {
                    if (r.size == 0u) continue;
                    if (((r.srcOffset | r.dstOffset | r.size) & 3ull) == 0ull &&
                        r.srcOffset + r.size <= staging_ring_cap &&
                        r.srcOffset + r.size <= ssbo_lim &&
                        r.dstOffset + r.size <= ssbo_lim) {
                        uint32_t s_dw = static_cast<uint32_t>(r.srcOffset >> 2);
                        uint32_t d_dw = static_cast<uint32_t>(r.dstOffset >> 2);
                        uint32_t rem  = static_cast<uint32_t>(r.size >> 2);
                        while (rem > 0u) {
                            const uint32_t take = std::min<uint32_t>(rem, kMaxChunkDwords);
                            scratch_scatter_chunks.push_back({s_dw, d_dw, take, 0u});
                            s_dw += take;
                            d_dw += take;
                            rem  -= take;
                        }
                    } else {
                        scratch_scatter_fb_regs.push_back(r);
                    }
                }
                const uint32_t nchunks = static_cast<uint32_t>(scratch_scatter_chunks.size());
                uint32_t base_chunk = 0u;
                if (nchunks > 0u && nchunks <= max_comp_wg_x && alloc_scatter_chunks(nchunks, base_chunk)) {
                    std::memcpy(scatter_desc_ptr + base_chunk, scratch_scatter_chunks.data(),
                                static_cast<size_t>(nchunks) * sizeof(ScatterCopyChunk));
                    if (!scatter_bound) {
                        CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, scatter_pipe);
                        scatter_bound = true;
                    }
                    VkDescriptorBufferInfo dbis[3] = {
                        {staging_ring_buf, 0, VK_WHOLE_SIZE},
                        {grp.dst, 0, VK_WHOLE_SIZE},
                        {scatter_desc_buf, 0, VK_WHOLE_SIZE},
                    };
                    VkWriteDescriptorSet ws[3]{};
                    for (uint32_t wi = 0; wi < 3u; ++wi) {
                        ws[wi].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        ws[wi].dstBinding = wi;
                        ws[wi].descriptorCount = 1u;
                        ws[wi].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        ws[wi].pBufferInfo = &dbis[wi];
                    }
                    CmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_COMPUTE, scatter_pl, 0u, 3u, ws);
                    CmdPushConstants(cb, scatter_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 4u, &base_chunk);
                    CmdDispatch(cb, nchunks, 1u, 1u);
                    if (!scratch_scatter_fb_regs.empty()) {
                        CmdCopyBuffer(cb, staging_ring_buf, grp.dst,
                                      static_cast<uint32_t>(scratch_scatter_fb_regs.size()),
                                      scratch_scatter_fb_regs.data());
                    }
                    did_scatter = true;
                }
            }
            if (!did_scatter) {
                CmdCopyBuffer(cb, staging_ring_buf, grp.dst, static_cast<uint32_t>(grp.regions.size()), grp.regions.data());
            }
            add_dst(grp.dst);
            emitted_any = true;
        }
        if (!pending_upds.empty()) {
            VkMemoryBarrier waw{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, copy_write_acc, VK_ACCESS_TRANSFER_WRITE_BIT};
            CmdPipelineBarrier(cb, copy_stages, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &waw, 0, nullptr, 0, nullptr);
        }
        pending_copy_groups.clear();
    }

    // 2b. Legacy inline vkCmdUpdateBuffer path (raw uncompiled traces / fallback)
    // Track written ranges per buffer within this batch so overlapping writes get a WAW barrier.
    std::vector<std::pair<VkDeviceSize, VkDeviceSize>> cur_ranges;
    VkBuffer cur_dst = VK_NULL_HANDLE;
    for (const auto& pu : pending_upds) {
        if (pu.dst != cur_dst) {
            cur_dst = pu.dst;
            cur_ranges.clear();
        } else {
            bool overlap = false;
            for (const auto& rg : cur_ranges) {
                if (pu.dst_off < rg.second && (pu.dst_off + pu.size) > rg.first) { overlap = true; break; }
            }
            if (overlap) {
                VkMemoryBarrier waw{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
                CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, 1, &waw, 0, nullptr, 0, nullptr);
                cur_ranges.clear();
            }
        }
        cur_ranges.push_back({pu.dst_off, pu.dst_off + pu.size});
        const uint8_t* p = pending_upd_bytes.data() + pu.data_off;
        VkDeviceSize rem = pu.size;
        VkDeviceSize off = pu.dst_off;
        while (rem > 0) {
            VkDeviceSize chunk = std::min<VkDeviceSize>(rem, 65536ull);
            CmdUpdateBuffer(cb, pu.dst, off, chunk, p);
            p += chunk;
            off += chunk;
            rem -= chunk;
        }
    }
    pending_upds.clear();
    pending_upd_bytes.clear();
    pending_upload_spans.clear();

    // 3. Post-update barrier: make written bytes visible to ALL subsequent GPU commands
    VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        copy_write_acc,
        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
    CmdPipelineBarrier(cb,
        copy_stages,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        0, 1, &post_mb, 0, nullptr, 0, nullptr);
}

void VkReplayEngine::submit_current_batch(bool with_fence) {
    if (sync_mode) {
        flush_pending_cbs();
        return;
    }
    FrameSlot& sl = slots[cur_slot];
    if (!in_suspended_rp && (!pending_upds.empty() || !pending_copy_groups.empty() || !pending_qresets.empty())) {
        VkCommandBuffer cb = acquire_cb();
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        BeginCommandBuffer(cb, &bi);
        emit_pending_preamble(cb);
        EndCommandBuffer(cb);
    }
    size_t cnt = sl.cb_used - sl.cb_submitted;
    if (cnt == 0 && !with_fence) return;
    const bool sig_staging = (!device_lost && !seen_mq && has_staging_in_batch && pending_copy_groups.empty() && upload_sem != VK_NULL_HANDLE && cnt > 0);
    const uint64_t cand_uval = sig_staging ? (upload_sem_val + 1ull) : 0ull;
    const uint64_t batch_staging_end = staging_head;
    if (!device_lost) {
        auto st0 = std::chrono::steady_clock::now();
        VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, nullptr,
            0u, nullptr, sig_staging ? 1u : 0u, sig_staging ? &cand_uval : nullptr};
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        if (sig_staging) {
            si.pNext = &tsi;
            si.signalSemaphoreCount = 1u;
            si.pSignalSemaphores = &upload_sem;
        }
        si.commandBufferCount = (uint32_t)cnt;
        si.pCommandBuffers = cnt ? (sl.cbs.data() + sl.cb_submitted) : nullptr;
        VkFence f = with_fence ? sl.fence : VK_NULL_HANDLE;
        VkResult sr = QueueSubmit(q, 1, &si, f);
        prof_submit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st0).count();
        stat_batches_submitted++;
        if (sr == VK_SUCCESS) {
            if (sig_staging) {
                upload_sem_val = cand_uval;
                staging_inflight.push_back({upload_sem, cand_uval, batch_staging_end, scatter_desc_head});
                has_staging_in_batch = false;
            }
        } else {
            stat_submit_fail++;
            if (stat_submit_fail <= 5) {
                fprintf(stderr, "[replay] ERROR: submit_current_batch submit=%d (cnt=%zu, fence=%d)\n",
                        (int)sr, cnt, (int)with_fence);
            }
            if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
        }
    }
    sl.cb_submitted = sl.cb_used;
    in_suspended_rp = false;
    if (with_fence) {
        sl.in_flight = true;
        sl.submit_seq = ++global_submit_seq;
    }
}

void VkReplayEngine::resolve_ds_hazards(const std::vector<uint64_t>& mutated_ds, bool prev_frame_only) {
    if (sync_mode || mutated_ds.empty() || bound_non_uab_ds.empty()) return;
    auto clear_retired = [&]() {
        for (uint64_t dsid : mutated_ds) {
            auto it = bound_non_uab_ds.find(dsid);
            if (it == bound_non_uab_ds.end()) continue;
            if (prev_frame_only) {
                it->second.prev_single_q_seq = 0ull;
                it->second.prev_mq_lane_val[0] = it->second.prev_mq_lane_val[1] = it->second.prev_mq_lane_val[2] = 0ull;
                DsHazardPlan rem{};
                accumulate_ds_hazard(it->second, it->second.live_ds, retired_submit_seq, lane_completed_val, rem, false);
                if (!rem.any_wait()) bound_non_uab_ds.erase(it);
            } else {
                bound_non_uab_ds.erase(it);
            }
        }
    };
    auto build_plan = [&]() -> DsHazardPlan {
        DsHazardPlan plan{};
        for (uint64_t dsid : mutated_ds) {
            auto it = bound_non_uab_ds.find(dsid);
            if (it == bound_non_uab_ds.end()) continue;
            VkDescriptorSet live_ds = lookup(dss, dsid);
            if (it->second.live_ds != live_ds) {
                bound_non_uab_ds.erase(it);
                continue;
            }
            accumulate_ds_hazard(it->second, live_ds, retired_submit_seq, lane_completed_val, plan, prev_frame_only, replay_frame_seq);
        }
        return plan;
    };
    DsHazardPlan plan = build_plan();
    if (!plan.any_wait()) {
        clear_retired();
        return;
    }
    // Step 1: Non-blocking reap of completed MQ lanes before waiting
    if (seen_mq) {
        for (uint8_t l = 0u; l < 3u; ++l) {
            if (plan.req_mq_lane_val[l] > lane_completed_val[l]) reap_mq_slot(l);
        }
        plan = build_plan();
        if (!plan.any_wait()) {
            clear_retired();
            return;
        }
    }
    // Step 2: Targeted MQ per-lane timeline semaphore wait (ZERO vkQueueWaitIdle / global drain!)
    if (coal_active) {
        flush_coalesced_mq();
    }
    bool need_fallback_drain = false;
    bool all_waits_ok = true;
    if (seen_mq) {
        for (uint8_t l = 0u; l < 3u; ++l) {
            const uint64_t req = plan.req_mq_lane_val[l];
            if (req <= lane_completed_val[l]) continue;
            if (lane_done_sem[l] && WaitSemaphores && req <= lane_done_val[l] && req <= lane_resolved_val(l) && !device_lost) {
                auto wt0 = std::chrono::steady_clock::now();
                VkResult wr = wait_timeline_sem_bounded(WaitSemaphores, dev, lane_done_sem[l], req,
                                                        sync_faulted, device_lost, stat_submit_fail,
                                                        "resolve_ds_hazards lane_done_sem");
                prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
                if (wr == VK_SUCCESS) {
                    if (req > lane_completed_val[l]) lane_completed_val[l] = req;
                    reap_mq_slot(l);
                } else {
                    all_waits_ok = false;
                    uint64_t lcur[3] = {0,0,0}, ucur = 0;
                    if (GetSemaphoreCounterValue) {
                        for (int _k = 0; _k < 3; ++_k) if (lane_done_sem[_k]) GetSemaphoreCounterValue(dev, lane_done_sem[_k], &lcur[_k]);
                        if (upload_sem) GetSemaphoreCounterValue(dev, upload_sem, &ucur);
                    }
                    fprintf(stderr, "[replay]   ds_wait lane=%u req=%llu done=%llu res=%llu lcur=[%llu/%llu,%llu/%llu,%llu/%llu] up=%llu/%llu v2=%zu reord=%zu unres=%zu\n",
                            (unsigned)l, (unsigned long long)req, (unsigned long long)lane_done_val[l], (unsigned long long)lane_resolved_val(l),
                            (unsigned long long)lcur[0], (unsigned long long)lane_done_val[0],
                            (unsigned long long)lcur[1], (unsigned long long)lane_done_val[1],
                            (unsigned long long)lcur[2], (unsigned long long)lane_done_val[2],
                            (unsigned long long)ucur, (unsigned long long)upload_sem_val,
                            pending_v2_commits.size(), mq_reorderer.pending_count(), dag_tracker.unresolved_count());
                    const auto& ld = last_lane_sub[l];
                    VkResult fstat = (GetFenceStatus && !mq_inflight[l].empty() && mq_inflight[l].back().fence)
                                     ? GetFenceStatus(dev, mq_inflight[l].back().fence) : VK_NOT_READY;
                    fprintf(stderr, "[replay]   last_sub[%u] kind=%s val=%llu mq=%llu sp=%llu subs=%u cbs=%u fstat=%d waits=%zu sigs=%zu\n",
                            (unsigned)l, ld.kind, (unsigned long long)ld.val, (unsigned long long)ld.mq_seq,
                            (unsigned long long)ld.sparse_seq, ld.n_subs, ld.n_cbs, (int)fstat, ld.waits.size(), ld.sigs.size());
                    for (size_t wi = 0; wi < ld.waits.size() && wi < 16u; ++wi) {
                        uint64_t cv = 0;
                        if (ld.waits[wi].is_tl && GetSemaphoreCounterValue && ld.waits[wi].sem)
                            GetSemaphoreCounterValue(dev, ld.waits[wi].sem, &cv);
                        fprintf(stderr, "[replay]     w[%zu] id=0x%llx tl=%u req=%llu cur=%llu up=%d\n",
                                wi, (unsigned long long)ld.waits[wi].id, (unsigned)ld.waits[wi].is_tl,
                                (unsigned long long)ld.waits[wi].val, (unsigned long long)cv,
                                (int)(ld.waits[wi].sem == upload_sem));
                    }
                    for (size_t si = 0; si < ld.sigs.size() && si < 16u; ++si) {
                        uint64_t cv = 0;
                        if (ld.sigs[si].is_tl && GetSemaphoreCounterValue && ld.sigs[si].sem)
                            GetSemaphoreCounterValue(dev, ld.sigs[si].sem, &cv);
                        fprintf(stderr, "[replay]     s[%zu] id=0x%llx tl=%u val=%llu cur=%llu\n",
                                si, (unsigned long long)ld.sigs[si].id, (unsigned)ld.sigs[si].is_tl,
                                (unsigned long long)ld.sigs[si].val, (unsigned long long)cv);
                    }
                }
            } else {
                need_fallback_drain = true;
            }
        }
    }
    // Step 3: Targeted single-queue FrameSlot fence retirement (ZERO vkQueueWaitIdle!)
    if (plan.req_single_q_seq > retired_submit_seq && !need_fallback_drain) {
        if (plan.req_single_q_seq <= global_submit_seq) {
            size_t best_slot = NUM_SLOTS;
            uint64_t best_seq = UINT64_MAX;
            for (size_t s = 0; s < NUM_SLOTS; ++s) {
                if (slots[s].in_flight && slots[s].submit_seq >= plan.req_single_q_seq && slots[s].submit_seq < best_seq) {
                    best_seq = slots[s].submit_seq;
                    best_slot = s;
                }
            }
            if (best_slot < NUM_SLOTS) {
                retire_slot(best_slot);
            } else {
                need_fallback_drain = true;
            }
        } else {
            // Bound inside current unsubmitted cur_slot -> must flush & wait
            need_fallback_drain = true;
        }
    }
    if (need_fallback_drain && has_gpu_work_inflight()) {
        stat_drain_ds++;
        drain_all_gpu(DrainReason::DsHazard);
    } else if (all_waits_ok && !device_lost) {
        clear_retired();
    }
}

void VkReplayEngine::wait_frame_epoch_watermark(uint64_t target_frame_seq) {
    if (sync_mode || target_frame_seq == 0ull || device_lost) return;
    const auto& wm = frame_watermarks[target_frame_seq & 15u];
    if (wm.frame_seq != target_frame_seq) return;
    DsHazardPlan plan{};
    accumulate_watermark_hazard(wm, retired_submit_seq, lane_completed_val, plan);
    if (!plan.any_wait()) return;
    if (seen_mq) {
        for (uint8_t l = 0u; l < 3u; ++l) {
            if (plan.req_mq_lane_val[l] > lane_completed_val[l]) reap_mq_slot(l);
        }
        plan = DsHazardPlan{};
        accumulate_watermark_hazard(wm, retired_submit_seq, lane_completed_val, plan);
        if (!plan.any_wait()) return;
        if (coal_active) flush_coalesced_mq();
        for (uint8_t l = 0u; l < 3u; ++l) {
            const uint64_t req = plan.req_mq_lane_val[l];
            if (req <= lane_completed_val[l]) continue;
            if (lane_done_sem[l] && WaitSemaphores && req <= lane_done_val[l] && req <= lane_resolved_val(l) && !device_lost) {
                auto wt0 = std::chrono::steady_clock::now();
                VkResult wr = wait_timeline_sem_bounded(WaitSemaphores, dev, lane_done_sem[l], req,
                                                        sync_faulted, device_lost, stat_submit_fail,
                                                        "wait_frame_epoch_watermark lane_done_sem");
                prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
                if (wr == VK_SUCCESS) {
                    if (req > lane_completed_val[l]) lane_completed_val[l] = req;
                    reap_mq_slot(l);
                } else {
                    uint64_t lcur[3] = {0, 0, 0}, ucur = 0;
                    if (GetSemaphoreCounterValue) {
                        for (int _k = 0; _k < 3; ++_k) if (lane_done_sem[_k]) GetSemaphoreCounterValue(dev, lane_done_sem[_k], &lcur[_k]);
                        if (upload_sem) GetSemaphoreCounterValue(dev, upload_sem, &ucur);
                    }
                    fprintf(stderr, "[replay]   wm_wait target_f=%llu cur_f=%llu lane=%u req=%llu done=%llu res=%llu lcur=[%llu/%llu,%llu/%llu,%llu/%llu] up=%llu/%llu\n",
                            (unsigned long long)target_frame_seq, (unsigned long long)replay_frame_seq, (unsigned)l,
                            (unsigned long long)req, (unsigned long long)lane_done_val[l], (unsigned long long)lane_resolved_val(l),
                            (unsigned long long)lcur[0], (unsigned long long)lane_done_val[0],
                            (unsigned long long)lcur[1], (unsigned long long)lane_done_val[1],
                            (unsigned long long)lcur[2], (unsigned long long)lane_done_val[2],
                            (unsigned long long)ucur, (unsigned long long)upload_sem_val);
                }
            }
        }
    }
    if (plan.req_single_q_seq > retired_submit_seq && plan.req_single_q_seq <= global_submit_seq) {
        size_t best_slot = NUM_SLOTS;
        uint64_t best_seq = UINT64_MAX;
        for (size_t sl_i = 0; sl_i < NUM_SLOTS; ++sl_i) {
            if (slots[sl_i].in_flight && slots[sl_i].submit_seq >= plan.req_single_q_seq && slots[sl_i].submit_seq < best_seq) {
                best_seq = slots[sl_i].submit_seq;
                best_slot = sl_i;
            }
        }
        if (best_slot < NUM_SLOTS) retire_slot(best_slot);
    }
}

void VkReplayEngine::resolve_or_rename_ds_hazards(bool is_copy) {
    if (sync_mode || scratch_mutated_ds.empty() || bound_non_uab_ds.empty()) return;
    if (!ds_rename_enabled() || asset_tag_active || tap_frame.active || taint_ready || device_lost) {
        resolve_ds_hazards(scratch_mutated_ds);
        return;
    }
    if (scratch_mutated_ds.size() > 1u) {
        std::sort(scratch_mutated_ds.begin(), scratch_mutated_ds.end());
        scratch_mutated_ds.erase(std::unique(scratch_mutated_ds.begin(), scratch_mutated_ds.end()),
                                 scratch_mutated_ds.end());
    }
    if (seen_mq) {
        DsHazardPlan probe{};
        for (uint64_t dsid : scratch_mutated_ds) {
            auto bit = bound_non_uab_ds.find(dsid);
            if (bit == bound_non_uab_ds.end()) continue;
            auto dit = dss.find(dsid);
            if (dit == dss.end() || bit->second.live_ds != dit->second) {
                bound_non_uab_ds.erase(bit);
                continue;
            }
            accumulate_ds_hazard(bit->second, dit->second, retired_submit_seq, lane_completed_val, probe);
        }
        if (!probe.any_wait()) {
            for (uint64_t dsid : scratch_mutated_ds) bound_non_uab_ds.erase(dsid);
            return;
        }
        for (uint8_t l = 0u; l < 3u; ++l) {
            if (probe.req_mq_lane_val[l] > lane_completed_val[l]) reap_mq_slot(l);
        }
    }
    ds_renamer.reap(retired_submit_seq, lane_completed_val);
    scratch_still_mut_ds.clear();
    scratch_rename_copies.clear();
    for (uint64_t dsid : scratch_mutated_ds) {
        auto bit = bound_non_uab_ds.find(dsid);
        if (bit == bound_non_uab_ds.end()) continue;
        auto dit = dss.find(dsid);
        if (dit == dss.end() || !dit->second || bit->second.live_ds != dit->second) {
            bound_non_uab_ds.erase(bit);
            continue;
        }
        DsHazardPlan p{};
        accumulate_ds_hazard(bit->second, dit->second, retired_submit_seq, lane_completed_val, p);
        if (!p.any_wait()) {
            bound_non_uab_ds.erase(bit);
            continue;
        }
        const DsInitSet* meta = ds_renamer.find_meta(dsid);
        bool can_rename = (meta != nullptr && !meta->non_renameable &&
                           meta->total <= DsRenameTracker::kMaxRenameDescriptors);
        if (can_rename) {
            auto mit = dsl_metas.find(meta->dsl_id);
            if (mit == dsl_metas.end() || mit->second.has_mutable || mit->second.has_inline_uniform) {
                can_rename = false;
            }
        }
        VkDescriptorSet new_ds = VK_NULL_HANDLE;
        if (can_rename) {
            const uint64_t recycled = ds_renamer.try_pop_free(meta->dsl_id, meta->var_cnt);
            if (recycled != 0ull) {
                new_ds = reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(recycled));
            } else if (ds_renamer.can_alloc_new(meta->dsl_id, meta->var_cnt)) {
                new_ds = alloc_ds(meta->dsl_id, meta->var_cnt);
                if (new_ds) ds_renamer.note_alloc_new(meta->dsl_id, meta->var_cnt);
            }
        }
        if (!new_ds) {
            ds_renamer.stat_fallbacks++;
            scratch_still_mut_ds.push_back(dsid);
            continue;
        }
        VkDescriptorSet old_ds = dit->second;
        scratch_ds_ovw.clear();
        if (!is_copy) {
            for (size_t k = 0u; k < scratch_ws.size(); ++k) {
                if (scratch_w_dsids[k] == dsid) {
                    const auto& w = scratch_ws[k];
                    scratch_ds_ovw.push_back(DsInitSpan{w.dstBinding, w.dstArrayElement, w.descriptorCount});
                    scratch_ws[k].dstSet = new_ds;
                }
            }
        } else {
            for (size_t k = 0u; k < scratch_cps.size(); ++k) {
                if (scratch_cp_dst_dsids[k] == dsid) {
                    const auto& cp = scratch_cps[k];
                    scratch_ds_ovw.push_back(DsInitSpan{cp.dstBinding, cp.dstArrayElement, cp.descriptorCount});
                    scratch_cps[k].dstSet = new_ds; // cp.srcSet stays old_ds for self-copies
                }
            }
        }
        ds_renamer.collect_unmodified(dsid, scratch_ds_ovw, scratch_ds_unmod);
        for (const auto& u : scratch_ds_unmod) {
            VkCopyDescriptorSet cpy{VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET};
            cpy.srcSet = old_ds;
            cpy.srcBinding = u.binding;
            cpy.srcArrayElement = u.start;
            cpy.dstSet = new_ds;
            cpy.dstBinding = u.binding;
            cpy.dstArrayElement = u.start;
            cpy.descriptorCount = u.count;
            scratch_rename_copies.push_back(cpy);
        }
        dit->second = new_ds;
        ds_recycler.on_rename(dsid, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(old_ds)), static_cast<uint64_t>(reinterpret_cast<uintptr_t>(new_ds)));
        const DsBindEpoch ep = bit->second;
        ds_renamer.retire(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(old_ds)),
                          meta->dsl_id, meta->var_cnt, ep.single_q_seq, ep.mq_lane_val);
        bound_non_uab_ds.erase(bit);
    }
    if (!scratch_still_mut_ds.empty()) {
        resolve_ds_hazards(scratch_still_mut_ds);
    }
    if (!scratch_rename_copies.empty() && !device_lost) {
        UpdateDescriptorSets(dev, 0u, nullptr,
                             static_cast<uint32_t>(scratch_rename_copies.size()),
                             scratch_rename_copies.data());
    }
}

bool VkReplayEngine::drain_all_gpu(DrainReason reason) {
    stat_drains++;
    const size_t ridx = static_cast<size_t>(reason);
    if (ridx < 11u) stat_drains_by_reason[ridx]++;
    const bool is_boundary = (reason == DrainReason::InitBoundary ||
                              reason == DrainReason::BenchBegin ||
                              reason == DrainReason::BenchEnd ||
                              reason == DrainReason::Eof);
    if (in_steady_state && !is_boundary) {
        stat_drains_steady++;
    }
    if (sync_mode) {
        flush_pending_cbs();
        if (!device_lost && !sync_faulted && !slots[cur_slot].destroys.empty()) {
            exec_destroys(slots[cur_slot].destroys);
        }
        bound_non_uab_ds.clear();
        return !device_lost && !sync_faulted;
    }
    if (seen_mq) {
        if (coal_active) flush_coalesced_mq();
        flush_mq_uploads();
        FrameSlot& cur = slots[cur_slot];
        if (cur.cb_used > cur.cb_submitted) submit_current_batch(false);
        bool all_queues_idle = false;
        if (!device_lost) {
            VkResult wr = wait_resolved_mq_lanes();
            if (wr == VK_SUCCESS && dag_tracker.unresolved_count() == 0u) {
                auto wt0 = std::chrono::steady_clock::now();
                VkResult qwr = QueueWaitIdle(q_slots[3]);
                for (int l = 0; l < 3 && qwr == VK_SUCCESS; ++l) {
                    if (q_slots[l] != q_slots[3]) qwr = QueueWaitIdle(q_slots[l]);
                }
                if (qwr == VK_SUCCESS && has_dedicated_rb_queue && q_readback) qwr = QueueWaitIdle(q_readback);
                prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
                if (qwr == VK_SUCCESS) {
                    all_queues_idle = true;
                } else {
                    stat_submit_fail++;
                    sync_faulted = true;
                    fprintf(stderr, "[replay] ERROR: drain_all_gpu(mq) QueueWaitIdle r=%d\n", (int)qwr);
                    if (qwr == VK_ERROR_DEVICE_LOST) device_lost = true;
                }
            }
        }
        for (uint8_t l = 0; l < 5u; ++l) reap_mq_slot(l);
        // P0-01 FAIL-CLOSED LIFETIME INVARIANT:
        // NEVER reset in-flight staging, fences, command pools, or deferred destroys unless
        // GPU completion is strictly proven (`all_queues_idle == true`, VUID-01123).
        if (!all_queues_idle) {
            retirement_queue.quarantine_on_fault();
            if (!device_lost) {
                fprintf(stderr, "[replay] WARN: drain_all_gpu(mq) completion unproven (unresolved_dag=%zu); skipping unsafe resource retirement\n",
                        dag_tracker.unresolved_count());
            }
            return false;
        }
        retirement_queue.retire_all_if_healthy();
        staging_inflight.clear();
        hazard_tracker.retire_completed(lane_done_val);
        staging_head = 0;
        staging_tail = 0;
        has_staging_in_batch = false;
        pending_war_lane_mask = 0u;
        pending_lazy_retire = false;
        for (size_t s = 0; s < NUM_SLOTS; ++s) {
            if (mq_present_inflight[s] && !device_lost && mq_present_fences[s]) {
                ResetFences(dev, 1, &mq_present_fences[s]);
            }
            mq_present_inflight[s] = false;
            for (int _l = 0; _l < 3; ++_l) mq_present_lane_val[s][_l] = 0ull;
            mq_present_upload_val[s] = 0ull;
            mq_present_rb_val[s] = 0ull;
            FrameSlot& sl = slots[s];
            if (sl.in_flight && !device_lost && sl.fence) ResetFences(dev, 1, &sl.fence);
            sl.in_flight = false;
            if (sl.cb_used > 0 || sl.cb_submitted > 0) {
                if (!device_lost && sl.cp && ResetCommandPool) ResetCommandPool(dev, sl.cp, 0);
                sl.cb_used = 0; sl.cb_submitted = 0;
            }
            if (!sl.destroys.empty()) exec_destroys(sl.destroys);
        }
        in_suspended_rp = false;
        if (global_submit_seq > retired_submit_seq) retired_submit_seq = global_submit_seq;
        for (uint8_t l = 0u; l < 3u; ++l) {
            if (lane_done_val[l] > lane_completed_val[l]) lane_completed_val[l] = lane_done_val[l];
            if (mq_inflight[l].empty() && lane_done_val[l] > lane_cp_reset_val[l]) lane_cp_reset_val[l] = lane_done_val[l];
        }
        if (upload_sem_val > upload_completed_val) upload_completed_val = upload_sem_val;
        ds_renamer.reap_all();
        reap_all_ds_recycler();
        bound_non_uab_ds.clear();
        return true;
    }
    FrameSlot& cur = slots[cur_slot];
    if (cur.cb_used > cur.cb_submitted || !pending_upds.empty() || !pending_copy_groups.empty() || !pending_qresets.empty()) {
        submit_current_batch(false);
    }
    bool idle_ok = false;
    if (!device_lost) {
        auto wt0 = std::chrono::steady_clock::now();
        VkResult wr = QueueWaitIdle(q);
        prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
        if (wr == VK_SUCCESS) {
            idle_ok = true;
        } else {
            stat_submit_fail++;
            sync_faulted = true;
            fprintf(stderr, "[replay] ERROR: drain_all_gpu QueueWaitIdle r=%d\n", (int)wr);
            if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
        }
    }
    if (!idle_ok) {
        retirement_queue.quarantine_on_fault();
        return false;
    }
    retirement_queue.retire_all_if_healthy();
    if (pending_copy_groups.empty()) {
        staging_inflight.clear();
        staging_head = 0;
        staging_tail = 0;
        has_staging_in_batch = false;
    }
    if (upload_sem_val > upload_completed_val) upload_completed_val = upload_sem_val;
    for (size_t s = 0; s < NUM_SLOTS; ++s) {
        FrameSlot& sl = slots[s];
        if (sl.in_flight && !device_lost && sl.fence) {
            ResetFences(dev, 1, &sl.fence);
        }
        sl.in_flight = false;
        if (sl.cb_used > 0 || sl.cb_submitted > 0) {
            if (!device_lost && sl.cp && ResetCommandPool) ResetCommandPool(dev, sl.cp, 0);
            sl.cb_used = 0;
            sl.cb_submitted = 0;
        }
        sl.has_staging = false;
        sl.staging_start = 0;
        sl.staging_end = 0;
        if (!sl.destroys.empty()) exec_destroys(sl.destroys);
    }
    in_suspended_rp = false;
    if (global_submit_seq > retired_submit_seq) retired_submit_seq = global_submit_seq;
    ds_renamer.reap_all();
    reap_all_ds_recycler();
    bound_non_uab_ds.clear();
    return true;
}

void VkReplayEngine::flush_pending_cbs() {
    if (!sync_mode) {
        drain_all_gpu(DrainReason::MemHazard);
        return;
    }
    if (cb_used == 0) return;
    if (cb_used > 1) stat_suspended_batches++;
    if (!device_lost) {
        auto st0 = std::chrono::steady_clock::now();
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = (uint32_t)cb_used;
        si.pCommandBuffers = cb_pool.data();
        VkResult sr = QueueSubmit(q, 1, &si, VK_NULL_HANDLE);
        auto wt0 = std::chrono::steady_clock::now();
        prof_submit_ms += std::chrono::duration<double, std::milli>(wt0 - st0).count();
        VkResult wr = (sr == VK_SUCCESS) ? QueueWaitIdle(q) : sr;
        prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
        if (sr != VK_SUCCESS || wr != VK_SUCCESS) {
            stat_submit_fail++;
            if (stat_submit_fail <= 5) {
                fprintf(stderr, "[replay] ERROR: flush_pending_cbs submit=%d wait=%d (cb_used=%zu)\n",
                        (int)sr, (int)wr, cb_used);
            }
            if (sr == VK_ERROR_DEVICE_LOST || wr == VK_ERROR_DEVICE_LOST) device_lost = true;
        } else if (!slots[cur_slot].destroys.empty()) {
            exec_destroys(slots[cur_slot].destroys);
        }
    }
    cb_used = 0;
    in_suspended_rp = false;
}

} // namespace smrast::replay
