// Part of libsmrast_replay (engine_core)
#include "smrast/replay/replay_engine.h"

namespace smrast::replay {

VkImageAspectFlags VkReplayEngine::tap_full_aspect(VkFormat fmt, bool is_depth) {
    if (!is_depth) return VK_IMAGE_ASPECT_COLOR_BIT;
    if (fmt == VK_FORMAT_D16_UNORM_S8_UINT || fmt == VK_FORMAT_D24_UNORM_S8_UINT || fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
        return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    return VK_IMAGE_ASPECT_DEPTH_BIT;
}

void VkReplayEngine::signal_binary_sem_gpu(uint64_t sem_id, uint8_t lane) {
    if (coal_active) flush_coalesced_mq();
    if (device_lost || sem_id == 0ull || bin_sem_gpu_signaled.count(sem_id) != 0u) return;
    VkSemaphore s = lookup(sems, sem_id);
    if (!s) return;
    uint8_t l = (lane < 3u) ? lane : 0u;
    VkResult sr = VK_SUCCESS;
    if (QueueSubmit2) {
        VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, s, 0ull, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0u};
        VkSubmitInfo2 si2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0u, 0u, nullptr, 0u, nullptr, 1u, &ssi};
        sr = QueueSubmit2(q_slots[l], 1u, &si2, VK_NULL_HANDLE);
    } else if (QueueSubmit) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.signalSemaphoreCount = 1u;
        si.pSignalSemaphores = &s;
        sr = QueueSubmit(q_slots[l], 1u, &si, VK_NULL_HANDLE);
    }
    if (sr == VK_SUCCESS) {
        bin_sem_gpu_signaled.insert(sem_id);
    } else {
        stat_submit_fail++;
        if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
    }
}

void VkReplayEngine::consume_binary_sems_gpu(const std::vector<uint64_t>& sem_ids, uint8_t lane) {
    if (coal_active) flush_coalesced_mq();
    if (device_lost || sem_ids.empty()) return;
    std::vector<uint64_t> active_ids;
    std::vector<VkSemaphore> active_sems;
    active_ids.reserve(sem_ids.size());
    active_sems.reserve(sem_ids.size());
    for (uint64_t id : sem_ids) {
        if (id == 0ull || bin_sem_gpu_signaled.count(id) == 0u) continue;
        VkSemaphore s = lookup(sems, id);
        if (!s) { bin_sem_gpu_signaled.erase(id); continue; }
        active_ids.push_back(id);
        active_sems.push_back(s);
    }
    if (active_sems.empty()) return;
    uint8_t l = (lane < 3u) ? lane : 0u;
    VkResult sr = VK_SUCCESS;
    if (QueueSubmit2) {
        std::vector<VkSemaphoreSubmitInfo> w_infos;
        w_infos.reserve(active_sems.size());
        for (VkSemaphore s : active_sems) {
            w_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, s, 0ull, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0u});
        }
        VkSubmitInfo2 si2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0u,
            (uint32_t)w_infos.size(), w_infos.data(), 0u, nullptr, 0u, nullptr};
        sr = QueueSubmit2(q_slots[l], 1u, &si2, VK_NULL_HANDLE);
    } else if (QueueSubmit) {
        std::vector<VkPipelineStageFlags> w_stages(active_sems.size(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.waitSemaphoreCount = (uint32_t)active_sems.size();
        si.pWaitSemaphores = active_sems.data();
        si.pWaitDstStageMask = w_stages.data();
        sr = QueueSubmit(q_slots[l], 1u, &si, VK_NULL_HANDLE);
    }
    if (sr == VK_SUCCESS) {
        for (uint64_t id : active_ids) bin_sem_gpu_signaled.erase(id);
    } else {
        stat_submit_fail++;
        if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
    }
}

void VkReplayEngine::flush_coalesced_mq() {
    if (!coal_active) return;
    const uint8_t lane = coal_lane;
    const uint64_t cand_lane_val = coal_cand_lane_val;
    const uint64_t new_upload_waited = coal_new_upload_waited;
    const uint64_t new_lane0_up_waited = coal_new_lane0_up_waited;
    const bool inline_had_pre = coal_inline_had_pre;
    const bool inline_had_staging = coal_inline_had_staging;
    const uint64_t inline_staging_end = coal_inline_staging_end;
    MqExecSlot ms = std::move(coal_ms);
    coal_ms = MqExecSlot{};
    auto subs = std::move(coal_subs);
    coal_subs.clear();
    coal_total_cbs = 0u;
    coal_inline_had_pre = false;
    coal_inline_had_staging = false;
    coal_inline_staging_end = 0ull;
    coal_active = false;
    if (subs.empty() || device_lost) {
        if (ms.cp && ResetCommandPool && !device_lost) ResetCommandPool(dev, ms.cp, 0);
        if (ms.cp) mq_free[lane].push_back(std::move(ms));
        return;
    }
    if (lane_done_sem[lane] && cand_lane_val > 0) {
        subs.back().s_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                                       lane_done_sem[lane], cand_lane_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
    }
    ms.ts_active_pairs = 0u;
    if (gpu_ts_enabled && in_steady_state && lane < 3u) {
        // Bracket each contiguous CB-bearing submit span without crossing intermediate semaphore waits,
        // so cross-queue wait stalls are not counted as GPU-active time.
        struct TsSpan { size_t first_cb; size_t last_cb; };
        std::vector<TsSpan> spans;
        for (size_t i = 0u; i < subs.size(); ) {
            size_t j = i;
            size_t first_cb = SIZE_MAX, last_cb = SIZE_MAX;
            while (j < subs.size()) {
                if (j > i && !subs[j].w_infos.empty()) break;
                if (!subs[j].cb_infos.empty()) {
                    if (first_cb == SIZE_MAX) first_cb = j;
                    last_cb = j;
                }
                ++j;
            }
            if (first_cb != SIZE_MAX) spans.push_back({first_cb, last_cb});
            i = j;
        }
        if (!spans.empty() && spans.size() <= 64u &&
            prepare_slot_gpu_ts(ms, cur_bench_fid, static_cast<uint32_t>(spans.size()))) {
            for (size_t k = 0u; k < spans.size(); ++k) {
                VkCommandBufferSubmitInfo binfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, ms.ts_cbs[2u * k], 0u};
                VkCommandBufferSubmitInfo einfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, ms.ts_cbs[2u * k + 1u], 0u};
                subs[spans[k].first_cb].cb_infos.insert(subs[spans[k].first_cb].cb_infos.begin(), binfo);
                subs[spans[k].last_cb].cb_infos.push_back(einfo);
            }
        }
    }
    std::vector<VkSubmitInfo2> si2s(subs.size());
    for (size_t i = 0; i < subs.size(); ++i) {
        si2s[i] = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0,
                   (uint32_t)subs[i].w_infos.size(), subs[i].w_infos.empty() ? nullptr : subs[i].w_infos.data(),
                   (uint32_t)subs[i].cb_infos.size(), subs[i].cb_infos.empty() ? nullptr : subs[i].cb_infos.data(),
                   (uint32_t)subs[i].s_infos.size(), subs[i].s_infos.empty() ? nullptr : subs[i].s_infos.data()};
    }
    auto st0 = std::chrono::steady_clock::now();
    uint64_t new_rb_waited = last_rb_waited[lane];
    if (tap_rb_sem && pending_render_rb_wait > new_rb_waited && pending_render_rb_wait > last_present_waited_val) {
        subs[0].w_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, tap_rb_sem, pending_render_rb_wait, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
        si2s[0].waitSemaphoreInfoCount = (uint32_t)subs[0].w_infos.size();
        si2s[0].pWaitSemaphoreInfos = subs[0].w_infos.data();
        new_rb_waited = pending_render_rb_wait;
    }
    VkResult sr = QueueSubmit2(q_slots[lane], (uint32_t)si2s.size(), si2s.data(), ms.fence);
    prof_submit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st0).count();
    stat_batches_submitted++;
    if (sr == VK_SUCCESS) {
        last_upload_waited[lane] = new_upload_waited;
        if (lane < 4u) last_lane0_upload_waited[lane] = new_lane0_up_waited;
        last_rb_waited[lane] = new_rb_waited;
        if (cand_lane_val > 0) lane_done_val[lane] = cand_lane_val;
        if (inline_had_pre && lane == 0u && cand_lane_val > last_inline_upload_lane0_val) {
            last_inline_upload_lane0_val = cand_lane_val;
        }
        if (inline_had_staging && lane_done_sem[lane] && cand_lane_val > 0) {
            staging_inflight.push_back({lane_done_sem[lane], cand_lane_val, inline_staging_end, scatter_desc_head});
        }
        if (cand_lane_val > 0) {
            // Only subs.back() signals lane_done_sem[lane] = cand_lane_val.
            // Passing cand_lane_val to earlier entries would prematurely advance
            // lane_resolved_[lane] if subs[0] is satisfied while subs[k>0] awaits
            // an unresolved cross-queue semaphore, deadlocking wait_frame_epoch_watermark.
            for (size_t i = 0; i < subs.size(); ++i) {
                const uint64_t node_lane_val = (i + 1u == subs.size()) ? cand_lane_val : 0ull;
                dag_tracker.on_submit(lane, node_lane_val, subs[i].dag_w, subs[i].dag_s);
            }
            hazard_tracker.record_opaque_read(lane, cand_lane_val);
        }
        if (lane < 3u && cand_lane_val > 0) {
            auto& ld = last_lane_sub[lane];
            ld.kind = "coal"; ld.val = cand_lane_val; ld.mq_seq = stat_mq_submits; ld.sparse_seq = stat_sparse_binds;
            ld.n_subs = (uint32_t)subs.size(); ld.n_cbs = 0;
            ld.waits.clear(); ld.sigs.clear();
            for (const auto& sub : subs) {
                ld.n_cbs += (uint32_t)sub.cb_infos.size();
                for (const auto& w : sub.w_infos) ld.waits.push_back({w.semaphore, 0, w.value, 1});
                for (const auto& s : sub.s_infos) ld.sigs.push_back({s.semaphore, 0, s.value, 1});
            }
        }
        ms.lane_seq = cand_lane_val;
        mq_inflight[lane].push_back(std::move(ms));
    } else {
        stat_submit_fail++;
        sync_faulted = true;
        if (stat_submit_fail <= 5) {
            fprintf(stderr, "[replay] ERROR: flush_coalesced_mq(lane=%u, subs=%zu) r=%d\n",
                    (unsigned)lane, subs.size(), (int)sr);
        }
        ms.ts_active_pairs = 0u;
        if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
        if (ms.cp && ResetCommandPool && !device_lost) ResetCommandPool(dev, ms.cp, 0);
        if (ms.cp && !device_lost) mq_free[lane].push_back(std::move(ms));
        else if (ms.ts_pool != VK_NULL_HANDLE) abandoned_ts_pools.push_back(ms.ts_pool);
    }
}

void VkReplayEngine::submit_mq_batch(uint8_t qslot, const std::vector<SmClSemOpV2>& waits, const std::vector<const std::vector<uint8_t>*>& cb_blobs, const std::vector<SmClSemOpV2>& sigs) {
    if (device_lost) return;
    const bool sq_override = schedule_single_queue;
    uint8_t lane = sq_override ? 0u : ((qslot < 3u) ? qslot : 0u);
    const bool sq_need_barrier = (sq_override && !waits.empty());
    static const bool kNoCoalesce = (getenv("SMRAST_NO_COALESCE_SUBMIT") != nullptr && atoi(getenv("SMRAST_NO_COALESCE_SUBMIT")) != 0);
    static const bool kWaitEveryMq = (getenv("SMRAST_MQ_WAIT_EVERY_SUBMIT") != nullptr && atoi(getenv("SMRAST_MQ_WAIT_EVERY_SUBMIT")) != 0);
    bool has_bin_sem = false;
    if (!sq_override) {
        for (const auto& w : waits) if (!w.is_timeline && w.sem_id != 0ull) { has_bin_sem = true; break; }
        if (!has_bin_sem) for (const auto& s : sigs) if (!s.is_timeline && s.sem_id != 0ull) { has_bin_sem = true; break; }
    }
    static const bool kNoSplitSubmit = (getenv("SMRAST_NO_SPLIT_SUBMIT") != nullptr && atoi(getenv("SMRAST_NO_SPLIT_SUBMIT")) != 0);
    const size_t max_cbs = std::max<size_t>(1u, static_cast<size_t>(resource_plan.max_coalesce_cbs));
    const size_t max_subs = std::max<size_t>(1u, static_cast<size_t>(resource_plan.max_coalesce_subs));
    const bool can_coalesce = (!kNoCoalesce && !sync_mode && !kWaitEveryMq && !tap_frame.active &&
                               QueueSubmit2 != nullptr && !has_bin_sem &&
                               (cb_blobs.size() + 1u <= max_cbs));
    if (can_coalesce) {
        if (coal_active && coal_lane != lane) {
            flush_coalesced_mq();
        }
        const bool has_pending_pre = (!pending_upds.empty() || !pending_copy_groups.empty() || !pending_qresets.empty());
        if (lane == 0u && has_pending_pre) {
            if (!mq_inflight[1].empty()) reap_mq_slot(1u);
            if (!mq_inflight[2].empty()) reap_mq_slot(2u);
            if (!mq_inflight[3].empty()) reap_mq_slot(3u);
        }
        const bool async_lanes_idle = (mq_inflight[1].empty() && mq_inflight[2].empty() &&
                                       lane_completed_val[1] >= lane_done_val[1] &&
                                       lane_completed_val[2] >= lane_done_val[2]);
        const bool inline_pre_q0 = (lane == 0u && (has_pending_pre || sq_need_barrier) &&
                                    async_lanes_idle &&
                                    (mq_inflight[3].empty() || upload_sem != VK_NULL_HANDLE));
        if (inline_pre_q0 && tap_rb_sem && pending_upload_rb_wait > pending_render_rb_wait) {
            require_render_rb_wait(pending_upload_rb_wait);
        }
        const size_t pre_cnt = (inline_pre_q0 || sq_need_barrier) ? 1u : 0u;
        const size_t need_more = cb_blobs.size() + pre_cnt;
        if (coal_active && (coal_lane != lane || coal_subs.size() >= max_subs ||
                            coal_total_cbs + need_more > max_cbs ||
                            (!inline_pre_q0 && has_pending_pre) ||
                            (inline_pre_q0 && pending_upd_bytes.size() > (8ull << 20)))) {
            flush_coalesced_mq();
        }
        if (!inline_pre_q0 && has_pending_pre) {
            flush_mq_uploads();
        }
        if (!coal_active || coal_ms.cbs.size() < coal_total_cbs + need_more) {
            if (coal_active) flush_coalesced_mq();
            const size_t alloc_cbs = std::max<size_t>(max_cbs, need_more);
            coal_ms = acquire_mq_slot(lane, alloc_cbs);
            coal_lane = lane;
            coal_cand_lane_val = lane_done_sem[lane] ? (lane_done_val[lane] + 1ull) : 0ull;
            coal_new_upload_waited = last_upload_waited[lane];
            coal_new_lane0_up_waited = (lane < 4u) ? last_lane0_upload_waited[lane] : 0ull;
            coal_inline_had_pre = false;
            coal_inline_had_staging = false;
            coal_inline_staging_end = 0ull;
            coal_total_cbs = 0u;
            coal_subs.clear();
            coal_active = true;
        }
        CoalescedMqSub ent{};
        if (upload_sem && upload_sem_val > coal_new_upload_waited) {
            ent.w_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, upload_sem, upload_sem_val,
                                   VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
            coal_new_upload_waited = upload_sem_val;
        }
        if (lane != 0u && lane < 3u && lane_done_sem[0] && last_inline_upload_lane0_val > coal_new_lane0_up_waited) {
            ent.w_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, lane_done_sem[0], last_inline_upload_lane0_val,
                                   VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
            coal_new_lane0_up_waited = last_inline_upload_lane0_val;
        }
        if (!sq_override) {
            for (const auto& w : waits) {
                VkSemaphore s = lookup(sems, w.sem_id);
                if (!s) continue;
                ent.w_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, s,
                                       w.is_timeline ? w.value : 0ull,
                                       w.stage_mask ? (VkPipelineStageFlags2)w.stage_mask : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
                ent.dag_w.push_back(w);
            }
        }
        if (inline_pre_q0) {
            if (has_pending_pre) coal_inline_had_pre = true;
            if (has_staging_in_batch) {
                coal_inline_had_staging = true;
                coal_inline_staging_end = staging_head;
            }
            has_staging_in_batch = false;
            pending_war_lane_mask = 0u;
            pending_upload_spans.clear();
        }
        if (pre_cnt > 0u && coal_total_cbs < coal_ms.cbs.size()) {
            VkCommandBuffer pcb = coal_ms.cbs[coal_total_cbs++];
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            BeginCommandBuffer(pcb, &bi);
            in_coal_recording = true;
            if (inline_pre_q0) emit_pending_preamble(pcb);
            if (sq_need_barrier) {
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                CmdPipelineBarrier(pcb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   0, 1, &mb, 0, nullptr, 0, nullptr);
            }
            in_coal_recording = false;
            EndCommandBuffer(pcb);
            ent.cb_infos.push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, pcb, 0});
        }
        cur_rec_is_mq = true;
        cur_rec_mq_lane = lane;
        cur_rec_mq_target_val = coal_cand_lane_val ? coal_cand_lane_val : (lane_done_val[lane] + 1ull);
        for (size_t i = 0; i < cb_blobs.size() && coal_total_cbs < coal_ms.cbs.size(); ++i) {
            if (cb_blobs[i]) {
                VkCommandBuffer rcb = coal_ms.cbs[coal_total_cbs++];
                record_cb_blob_into(rcb, *cb_blobs[i], false);
                ent.cb_infos.push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, rcb, 0});
            }
        }
        cur_rec_is_mq = false;
        for (const auto& sg : sigs) {
            if (sq_override && !sg.is_timeline) continue;
            VkSemaphore s = lookup(sems, sg.sem_id);
            if (!s) continue;
            ent.s_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, s,
                                   sg.is_timeline ? sg.value : 0ull,
                                   sg.stage_mask ? (VkPipelineStageFlags2)sg.stage_mask : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
            ent.dag_s.push_back(sg);
        }
        stat_mq_submits++;
        if (!coal_subs.empty() && ent.w_infos.empty() && coal_subs.back().s_infos.empty()) {
            auto& prev = coal_subs.back();
            prev.cb_infos.insert(prev.cb_infos.end(), ent.cb_infos.begin(), ent.cb_infos.end());
            prev.s_infos.insert(prev.s_infos.end(), ent.s_infos.begin(), ent.s_infos.end());
            prev.dag_s.insert(prev.dag_s.end(), ent.dag_s.begin(), ent.dag_s.end());
        } else {
            coal_subs.push_back(std::move(ent));
        }
        return;
    }
    if (coal_active) flush_coalesced_mq();
    // Pure single-queue DX11-style inline upload fast-path:
    // When only lane 0 has ever been used (e.g., --flatten-single-queue or --schedule=single-queue),
    // record pending staging copies directly into the leading CB on q_slots[0] — ZERO q_slots[3]
    // queue switch and ZERO multi-writer upload_sem mutation!
    const bool has_pending_pre = (!pending_upds.empty() || !pending_copy_groups.empty() || !pending_qresets.empty());
    if (lane == 0u && has_pending_pre) {
        if (!mq_inflight[1].empty()) reap_mq_slot(1u);
        if (!mq_inflight[2].empty()) reap_mq_slot(2u);
        if (!mq_inflight[3].empty()) reap_mq_slot(3u);
    }
    const bool inline_pre_q0 = (lane == 0u && (has_pending_pre || sq_need_barrier) &&
                                mq_inflight[1].empty() && mq_inflight[2].empty() &&
                                lane_completed_val[1] >= lane_done_val[1] &&
                                lane_completed_val[2] >= lane_done_val[2] &&
                                (mq_inflight[3].empty() || upload_sem != VK_NULL_HANDLE));
    bool inline_had_staging = false;
    uint64_t inline_staging_end = 0;
    if (!inline_pre_q0) {
        // Multi-queue path: flush pending uploads onto dedicated q_upload (q_slots[3])
        flush_mq_uploads();
    } else {
        inline_had_staging = has_staging_in_batch;
        inline_staging_end = staging_head;
        has_staging_in_batch = false;
        pending_war_lane_mask = 0u;
        pending_upload_spans.clear();
    }
    const size_t pre_cnt = (inline_pre_q0 || sq_need_barrier) ? 1u : 0u;
    MqExecSlot ms = acquire_mq_slot(lane, cb_blobs.size() + pre_cnt);
    std::vector<VkCommandBuffer> rec_cbs;
    rec_cbs.reserve(cb_blobs.size() + pre_cnt);
    if (pre_cnt > 0u && !ms.cbs.empty()) {
        VkCommandBuffer pcb = ms.cbs[0];
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        BeginCommandBuffer(pcb, &bi);
        if (inline_pre_q0) emit_pending_preamble(pcb);
        if (sq_need_barrier) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
            CmdPipelineBarrier(pcb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               0, 1, &mb, 0, nullptr, 0, nullptr);
        }
        EndCommandBuffer(pcb);
        rec_cbs.push_back(pcb);
    }
    const uint64_t cand_lane_val = lane_done_sem[lane] ? (lane_done_val[lane] + 1ull) : 0ull;
    cur_rec_is_mq = true;
    cur_rec_mq_lane = lane;
    cur_rec_mq_target_val = cand_lane_val ? cand_lane_val : (lane_done_val[lane] + 1ull);
    for (size_t i = 0; i < cb_blobs.size() && (i + pre_cnt) < ms.cbs.size(); ++i) {
        if (cb_blobs[i]) {
            record_cb_blob_into(ms.cbs[i + pre_cnt], *cb_blobs[i], false);
            rec_cbs.push_back(ms.cbs[i + pre_cnt]);
        }
    }
    cur_rec_is_mq = false;
    ms.ts_active_pairs = 0u;
    const size_t payload_cbs = rec_cbs.size();
    const bool do_chunk_split = (!kNoSplitSubmit && !has_bin_sem && payload_cbs > max_cbs);
    if (gpu_ts_enabled && in_steady_state && lane < 3u && payload_cbs > 0u && prepare_slot_gpu_ts(ms, cur_bench_fid, 1u)) {
        rec_cbs.insert(rec_cbs.begin(), ms.ts_cbs[0]);
        rec_cbs.push_back(ms.ts_cbs[1]);
    }
    std::vector<smrast::common::SmCbChunk> chunks;
    if (do_chunk_split) {
        smrast::common::sm_compute_cb_chunks(rec_cbs.size(), max_cbs, chunks);
    } else {
        chunks.push_back({0u, rec_cbs.size()});
    }
    size_t chunks_submitted = 0u;
    auto st0 = std::chrono::steady_clock::now();
    VkResult sr = VK_SUCCESS;
    const uint64_t prev_upload_waited = last_upload_waited[lane];
    uint64_t new_upload_waited = prev_upload_waited;
    uint64_t new_lane0_up_waited = (lane < 4u) ? last_lane0_upload_waited[lane] : 0ull;
    // Prevent VUID-vkQueueSubmit-pSignalSemaphores-00067 double-signal on binary semaphores:
    // if a binary semaphore is still signaled on GPU (e.g. legacy trace without PRESENT_SYNC), consume it first.
    if (!sq_override) {
        std::vector<uint64_t> already_sig_bins;
        for (const auto& sg : sigs) {
            if (!sg.is_timeline && sg.sem_id != 0ull && bin_sem_gpu_signaled.count(sg.sem_id) != 0u) {
                bool also_waited = false;
                for (const auto& w : waits) {
                    if (!w.is_timeline && w.sem_id == sg.sem_id) { also_waited = true; break; }
                }
                if (!also_waited) already_sig_bins.push_back(sg.sem_id);
            }
        }
        if (!already_sig_bins.empty()) consume_binary_sems_gpu(already_sig_bins, lane);
    }
    std::vector<uint64_t> consumed_bin_waits;
    std::vector<uint64_t> produced_bin_sigs;
    if (QueueSubmit2) {
        std::vector<VkSemaphoreSubmitInfo> w_infos;
        w_infos.reserve(waits.size() + 1);
        if (upload_sem && upload_sem_val > new_upload_waited) {
            w_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, upload_sem, upload_sem_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
            new_upload_waited = upload_sem_val;
        }
        if (lane != 0u && lane < 3u && lane_done_sem[0] && last_inline_upload_lane0_val > new_lane0_up_waited) {
            w_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, lane_done_sem[0], last_inline_upload_lane0_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
            new_lane0_up_waited = last_inline_upload_lane0_val;
        }
        if (tap_rb_sem && pending_render_rb_wait > last_rb_waited[lane] && pending_render_rb_wait > last_present_waited_val) {
            w_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, tap_rb_sem, pending_render_rb_wait, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
        }
        if (!sq_override) {
            for (const auto& w : waits) {
                VkSemaphore s = lookup(sems, w.sem_id);
                if (!s) continue;
                if (!w.is_timeline) {
                    if (bin_sem_gpu_signaled.count(w.sem_id) == 0u) continue;
                    consumed_bin_waits.push_back(w.sem_id);
                }
                w_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, s,
                                   w.is_timeline ? w.value : 0ull,
                                   w.stage_mask ? (VkPipelineStageFlags2)w.stage_mask : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
            }
        }
        std::vector<VkCommandBufferSubmitInfo> cb_infos(rec_cbs.size());
        for (size_t i = 0; i < rec_cbs.size(); ++i) {
            cb_infos[i] = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, rec_cbs[i], 0};
        }
        std::vector<VkSemaphoreSubmitInfo> s_infos;
        s_infos.reserve(sigs.size() + 1);
        if (lane_done_sem[lane] && cand_lane_val > 0) {
            s_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, lane_done_sem[lane], cand_lane_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
        }
        for (const auto& sg : sigs) {
            if (sq_override && !sg.is_timeline) continue;
            VkSemaphore s = lookup(sems, sg.sem_id);
            if (!s) continue;
            if (!sg.is_timeline) produced_bin_sigs.push_back(sg.sem_id);
            s_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, s,
                               sg.is_timeline ? sg.value : 0ull,
                               sg.stage_mask ? (VkPipelineStageFlags2)sg.stage_mask : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
        }
        for (size_t ci = 0u; ci < chunks.size(); ++ci) {
            const bool is_last = (ci + 1u == chunks.size());
            const auto& ch = chunks[ci];
            VkSubmitInfo2 si2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0,
                (uint32_t)w_infos.size(), w_infos.empty() ? nullptr : w_infos.data(),
                (uint32_t)ch.count, ch.count ? (cb_infos.data() + ch.offset) : nullptr,
                is_last ? (uint32_t)s_infos.size() : 0u, (is_last && !s_infos.empty()) ? s_infos.data() : nullptr};
            sr = QueueSubmit2(q_slots[lane], 1u, &si2, is_last ? ms.fence : VK_NULL_HANDLE);
            if (sr != VK_SUCCESS) break;
            chunks_submitted++;
        }
    } else {
        std::vector<VkSemaphore> w_sems, s_sems;
        std::vector<uint64_t> w_vals, s_vals;
        std::vector<VkPipelineStageFlags> w_stages;
        if (upload_sem && upload_sem_val > new_upload_waited) {
            w_sems.push_back(upload_sem); w_vals.push_back(upload_sem_val);
            w_stages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            new_upload_waited = upload_sem_val;
        }
        if (lane != 0u && lane < 3u && lane_done_sem[0] && last_inline_upload_lane0_val > new_lane0_up_waited) {
            w_sems.push_back(lane_done_sem[0]); w_vals.push_back(last_inline_upload_lane0_val);
            w_stages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            new_lane0_up_waited = last_inline_upload_lane0_val;
        }
        if (tap_rb_sem && pending_render_rb_wait > last_rb_waited[lane] && pending_render_rb_wait > last_present_waited_val) {
            w_sems.push_back(tap_rb_sem); w_vals.push_back(pending_render_rb_wait);
            w_stages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        }
        if (!sq_override) {
            for (const auto& w : waits) {
                VkSemaphore s = lookup(sems, w.sem_id);
                if (!s) continue;
                if (!w.is_timeline) {
                    if (bin_sem_gpu_signaled.count(w.sem_id) == 0u) continue;
                    consumed_bin_waits.push_back(w.sem_id);
                }
                w_sems.push_back(s); w_vals.push_back(w.is_timeline ? w.value : 0ull);
                VkPipelineStageFlags st = (VkPipelineStageFlags)(w.stage_mask & 0xFFFFu);
                w_stages.push_back(st ? st : (VkPipelineStageFlags)VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            }
        }
        if (lane_done_sem[lane] && cand_lane_val > 0) {
            s_sems.push_back(lane_done_sem[lane]); s_vals.push_back(cand_lane_val);
        }
        for (const auto& sg : sigs) {
            if (sq_override && !sg.is_timeline) continue;
            VkSemaphore s = lookup(sems, sg.sem_id);
            if (!s) continue;
            if (!sg.is_timeline) produced_bin_sigs.push_back(sg.sem_id);
            s_sems.push_back(s); s_vals.push_back(sg.is_timeline ? sg.value : 0ull);
        }
        for (size_t ci = 0u; ci < chunks.size(); ++ci) {
            const bool is_last = (ci + 1u == chunks.size());
            const auto& ch = chunks[ci];
            VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, nullptr,
                (uint32_t)w_vals.size(), w_vals.empty() ? nullptr : w_vals.data(),
                is_last ? (uint32_t)s_vals.size() : 0u, (is_last && !s_vals.empty()) ? s_vals.data() : nullptr};
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, &tsi,
                (uint32_t)w_sems.size(), w_sems.empty() ? nullptr : w_sems.data(), w_stages.empty() ? nullptr : w_stages.data(),
                (uint32_t)ch.count, ch.count ? (rec_cbs.data() + ch.offset) : nullptr,
                is_last ? (uint32_t)s_sems.size() : 0u, (is_last && !s_sems.empty()) ? s_sems.data() : nullptr};
            sr = QueueSubmit(q_slots[lane], 1u, &si, is_last ? ms.fence : VK_NULL_HANDLE);
            if (sr != VK_SUCCESS) break;
            chunks_submitted++;
        }
    }
    prof_submit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st0).count();
    stat_mq_submits += std::max<size_t>(1u, chunks_submitted);
    if (chunks_submitted > 1u) stat_submit_chunks_split += (chunks_submitted - 1u);
    stat_batches_submitted++;
    if (sr == VK_SUCCESS) {
        for (uint64_t id : consumed_bin_waits) bin_sem_gpu_signaled.erase(id);
        for (uint64_t id : produced_bin_sigs) bin_sem_gpu_signaled.insert(id);
        last_upload_waited[lane] = new_upload_waited;
        if (lane < 4u) last_lane0_upload_waited[lane] = new_lane0_up_waited;
        if (tap_rb_sem && pending_render_rb_wait > last_rb_waited[lane]) last_rb_waited[lane] = pending_render_rb_wait;
        if (cand_lane_val > 0) lane_done_val[lane] = cand_lane_val;
        if (inline_pre_q0 && has_pending_pre && lane == 0u && cand_lane_val > last_inline_upload_lane0_val) {
            last_inline_upload_lane0_val = cand_lane_val;
        }
        // Single-writer staging retirement: inline uploads on lane 0 retire on lane_done_sem[0] (NEVER multi-writer upload_sem!)
        if (inline_had_staging && lane_done_sem[lane] && cand_lane_val > 0) {
            staging_inflight.push_back({lane_done_sem[lane], cand_lane_val, inline_staging_end, scatter_desc_head});
        }
        if (cand_lane_val > 0) {
            std::vector<SmClSemOpV2> dag_w, dag_s;
            if (!sq_override) {
                for (const auto& w : waits) {
                    if (!lookup(sems, w.sem_id)) continue;
                    if (!w.is_timeline && std::find(consumed_bin_waits.begin(), consumed_bin_waits.end(), w.sem_id) == consumed_bin_waits.end()) continue;
                    dag_w.push_back(w);
                }
            }
            for (const auto& sg : sigs) {
                if (sq_override && !sg.is_timeline) continue;
                if (lookup(sems, sg.sem_id)) dag_s.push_back(sg);
            }
            dag_tracker.on_submit(lane, cand_lane_val, dag_w, dag_s);
            hazard_tracker.record_opaque_read(lane, cand_lane_val);
        }
        if (lane < 3u && cand_lane_val > 0) {
            auto& ld = last_lane_sub[lane];
            ld.kind = "batch"; ld.val = cand_lane_val; ld.mq_seq = stat_mq_submits; ld.sparse_seq = stat_sparse_binds;
            ld.n_subs = 1; ld.n_cbs = (uint32_t)rec_cbs.size();
            ld.waits.clear(); ld.sigs.clear();
            if (upload_sem && new_upload_waited > prev_upload_waited)
                ld.waits.push_back({upload_sem, 0, new_upload_waited, 1});
            for (const auto& w : waits) ld.waits.push_back({lookup(sems, w.sem_id), w.sem_id, w.value, w.is_timeline ? (uint8_t)1 : (uint8_t)0});
            for (const auto& sg : sigs) ld.sigs.push_back({lookup(sems, sg.sem_id), sg.sem_id, sg.value, sg.is_timeline ? (uint8_t)1 : (uint8_t)0});
        }
        ms.lane_seq = cand_lane_val;
        mq_inflight[lane].push_back(std::move(ms));
    } else {
        stat_submit_fail++;
        sync_faulted = true;
        if (stat_submit_fail <= 5) {
            fprintf(stderr, "[replay] ERROR: submit_mq_batch(lane=%u, cbs=%zu, w=%zu, s=%zu) r=%d\n",
                    (unsigned)lane, rec_cbs.size(), waits.size(), sigs.size(), (int)sr);
        }
        ms.ts_active_pairs = 0u;
        if (sr == VK_ERROR_DEVICE_LOST) {
            device_lost = true;
        } else if (chunks_submitted > 0u && QueueWaitIdle) {
            (void)QueueWaitIdle(q_slots[lane]);
        }
        if (ms.cp && ResetCommandPool && !device_lost) ResetCommandPool(dev, ms.cp, 0);
        if (ms.cp && !device_lost) mq_free[lane].push_back(std::move(ms));
        else if (ms.ts_pool != VK_NULL_HANDLE) abandoned_ts_pools.push_back(ms.ts_pool);
    }
    static bool wait_every_mq = (getenv("SMRAST_MQ_WAIT_EVERY_SUBMIT") != nullptr && atoi(getenv("SMRAST_MQ_WAIT_EVERY_SUBMIT")) != 0);
    if ((sync_mode || wait_every_mq) && !device_lost) {
        wait_resolved_mq_lanes();
    }
}

void VkReplayEngine::poll_completed_present_readbacks() {
    VkSemaphore rsem = readback_sem();
    if (!GetSemaphoreCounterValue || !rsem || device_lost) return;
    bool any_pending = false;
    for (uint32_t s = 0u; s < kPresentRbSlots; ++s) {
        if (present_pending[s].pending && !present_pending[s].faulted) { any_pending = true; break; }
    }
    if (!any_pending) return;
    uint64_t cur = 0ull;
    if (GetSemaphoreCounterValue(dev, rsem, &cur) != VK_SUCCESS) return;
    if (cur > last_present_waited_val) last_present_waited_val = cur;
    uint32_t order[kPresentRbSlots];
    uint32_t cnt = 0u;
    for (uint32_t s = 0u; s < kPresentRbSlots; ++s) {
        const auto& pp = present_pending[s];
        if (pp.pending && !pp.faulted && pp.wait_sem_val <= cur) order[cnt++] = s;
    }
    for (uint32_t i = 1u; i < cnt; ++i) {
        const uint32_t key = order[i];
        uint32_t j = i;
        while (j > 0u && (present_pending[key].fid < present_pending[order[j - 1u]].fid ||
                          (present_pending[key].fid == present_pending[order[j - 1u]].fid &&
                           present_pending[key].wait_sem_val < present_pending[order[j - 1u]].wait_sem_val))) {
            order[j] = order[j - 1u];
            --j;
        }
        order[j] = key;
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        (void)harvest_pending_present_readback(order[i], nullptr);
    }
}

bool VkReplayEngine::harvest_pending_present_readback(uint32_t slot, double* opt_out_mean) {
    if (slot >= kPresentRbSlots) return false;
    PendingPresentReadback& pp = present_pending[slot];
    if (pp.faulted) return false;
    if (!pp.pending) return true;
    if (VkSemaphore rsem = readback_sem(); pp.wait_sem_val > 0ull && pp.wait_sem_val > last_present_waited_val && WaitSemaphores && rsem) {
        if (device_lost) {
            pp.faulted = true;
            sync_faulted = true;
            return false;
        }
        uint64_t tv = pp.wait_sem_val;
        VkSemaphoreWaitInfo swi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &rsem, &tv};
        VkResult wr = WaitSemaphores(dev, &swi, 10000000000ull);
        if (wr != VK_SUCCESS) {
            // Quarantine slot permanently: never reuse or destroy a buffer the GPU may still write (N01).
            pp.faulted = true;
            sync_faulted = true;
            fprintf(stderr, "[replay] ERROR: dump_present_ppm WaitSemaphores(slot=%u fid=%llu) r=%d (slot quarantined)\n",
                    slot, (unsigned long long)pp.fid, (int)wr);
            if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
            return false;
        }
        last_present_waited_val = tv;
    }
    const uint8_t* p = present_rb_ring[slot].ptr;
    double mean = 0.0;
    if (p && pp.w > 0u && pp.h > 0u && pp.bytes > 0u) {
        const uint32_t pw = pp.w, ph = pp.h;
        const uint32_t pfmt = (uint32_t)pp.fmt;
        const size_t pbpp = pp.bpp, pbytes = pp.bytes;
        const uint64_t pfid = pp.fid;
        const bool do_log = pp.log_frame;
        std::string path = std::move(pp.out_path);
        const bool compute_mean_sync = (opt_out_mean != nullptr);
        if (compute_mean_sync && pbpp == 4u) {
            const size_t npix = (size_t)pw * (size_t)ph;
            uint64_t sum_rgb = 0ull;
            for (size_t i = 0; i < npix; ++i) {
                sum_rgb += (uint64_t)p[i * 4u + 0u] + (uint64_t)p[i * 4u + 1u] + (uint64_t)p[i * 4u + 2u];
            }
            mean = (double)sum_rgb / (3.0 * (double)npix);
        }
        std::shared_ptr<void> guard = acquire_present_slot_guard(slot);
        const size_t acct = (size_t)pw * (size_t)ph * 3u;
        const bool log_in_worker = do_log && !compute_mean_sync;
        tap_writer.enqueue_custom(
            path, acct,
            [this, path, pw, ph, pfmt, pbpp, p, pbytes, pfid, log_in_worker, guard = std::move(guard)](
                std::string& err, uint64_t& out_b) mutable -> bool {
                double wmean = 0.0;
                if (log_in_worker && pbpp == 4u) {
                    const size_t npix = (size_t)pw * (size_t)ph;
                    uint64_t sum_rgb = 0ull;
                    for (size_t i = 0; i < npix; ++i) {
                        sum_rgb += (uint64_t)p[i * 4u + 0u] + (uint64_t)p[i * 4u + 1u] + (uint64_t)p[i * 4u + 2u];
                    }
                    wmean = (double)sum_rgb / (3.0 * (double)npix);
                }
                const bool ok = smrast::tap::write_rgba_ppm_atomic(
                    path, pw, ph, pfmt, p, pbytes, tap_writer.next_seq(), out_b, err);
                guard.reset();
                if (ok && log_in_worker) {
                    printf("[smrast_replay --render] Frame %llu -> %s (%ux%u, mean=%.2f)\n",
                           (unsigned long long)pfid, path.c_str(), pw, ph, wmean);
                    fflush(stdout);
                }
                return ok;
            });
        if (do_log && compute_mean_sync) {
            printf("[smrast_replay --render] Frame %llu -> %s (%ux%u, mean=%.2f)\n",
                   (unsigned long long)pfid, path.c_str(), pw, ph, mean);
            fflush(stdout);
        }
    }
    if (opt_out_mean) *opt_out_mean = mean;
    pp.pending = false;
    pp.wait_sem_val = 0ull;
    pp.log_frame = false;
    pp.out_path.clear();
    return true;
}

bool VkReplayEngine::flush_all_pending_present_readbacks() {
    uint32_t order[kPresentRbSlots];
    uint32_t cnt = 0u;
    bool ok = true;
    for (uint32_t s = 0u; s < kPresentRbSlots; ++s) {
        if (present_pending[s].faulted) { ok = false; continue; }
        if (present_pending[s].pending) order[cnt++] = s;
    }
    auto comes_before = [&](uint32_t a, uint32_t b) noexcept {
        if (present_pending[a].fid != present_pending[b].fid) {
            return present_pending[a].fid < present_pending[b].fid;
        }
        return present_pending[a].wait_sem_val < present_pending[b].wait_sem_val;
    };
    for (uint32_t i = 1u; i < cnt; ++i) {
        const uint32_t key = order[i];
        uint32_t j = i;
        while (j > 0u && comes_before(key, order[j - 1u])) {
            order[j] = order[j - 1u];
            --j;
        }
        order[j] = key;
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (!harvest_pending_present_readback(order[i])) ok = false;
    }
    for (uint32_t s = 0u; s < kPresentRbSlots; ++s) {
        wait_present_slot_cpu_idle(s);
    }
    return ok;
}

bool VkReplayEngine::dump_present_ppm(uint64_t rec_img, uint32_t w, uint32_t h, VkFormat fmt,
                                      const std::string& out_path, double& out_mean,
                                      bool sync_wait, uint64_t fid, bool log_frame) {
    out_mean = 0.0;
    if (!seen_mq || sync_mode || schedule_single_queue) flush_pending_cbs();
    VkImage im = lookup(imgs, rec_img);
    if (!im || w == 0 || h == 0) {
        fprintf(stderr, "[replay] WARN: dump_present_ppm skipped rec_img=0x%llx im=%p %ux%u\n",
                (unsigned long long)rec_img, (void*)im, w, h);
        return false;
    }
    poll_completed_present_readbacks();
    uint32_t slot = kPresentRbSlots;
    {
        std::lock_guard<std::mutex> lk(tap_slot_mtx_);
        for (uint32_t k = 0u; k < kPresentRbSlots; ++k) {
            const uint32_t cand = (present_rb_idx + k) % kPresentRbSlots;
            if (present_rb_ring[cand].buf != VK_NULL_HANDLE &&
                !present_pending[cand].faulted && !present_pending[cand].pending && present_refs[cand] == 0u) {
                slot = cand;
                break;
            }
        }
        if (slot >= kPresentRbSlots) {
            for (uint32_t k = 0u; k < kPresentRbSlots; ++k) {
                const uint32_t cand = (present_rb_idx + k) % kPresentRbSlots;
                if (!present_pending[cand].faulted && !present_pending[cand].pending && present_refs[cand] == 0u) {
                    slot = cand;
                    break;
                }
            }
        }
        if (slot >= kPresentRbSlots) {
            uint32_t best_refs = UINT32_MAX;
            for (uint32_t k = 0u; k < kPresentRbSlots; ++k) {
                const uint32_t cand = (present_rb_idx + k) % kPresentRbSlots;
                if (!present_pending[cand].faulted && !present_pending[cand].pending && present_refs[cand] < best_refs) {
                    best_refs = present_refs[cand];
                    slot = cand;
                }
            }
        }
    }
    if (slot >= kPresentRbSlots) {
        for (uint32_t k = 0u; k < kPresentRbSlots; ++k) {
            const uint32_t cand = (present_rb_idx + k) % kPresentRbSlots;
            if (present_pending[cand].faulted) continue;
            if (slot >= kPresentRbSlots ||
                present_pending[cand].wait_sem_val < present_pending[slot].wait_sem_val ||
                (present_pending[cand].wait_sem_val == present_pending[slot].wait_sem_val &&
                 present_pending[cand].fid < present_pending[slot].fid)) {
                slot = cand;
            }
        }
    }
    if (slot >= kPresentRbSlots) {
        fprintf(stderr, "[replay] ERROR: dump_present_ppm all present readback slots quarantined\n");
        return false;
    }
    const size_t bpp = (fmt == VK_FORMAT_R16G16B16A16_SFLOAT) ? 8u : 4u;
    const VkDeviceSize bytes = (VkDeviceSize)w * (VkDeviceSize)h * (VkDeviceSize)bpp;
    // Use dedicated present_rb_ring (NEVER touches asset rb_ring_idx / rb_ring[2]; N01!)
    if (!ensure_present_readback(slot, bytes)) {
        fprintf(stderr, "[replay] WARN: dump_present_ppm ensure_present_readback(slot=%u, %llu) failed\n",
                slot, (unsigned long long)bytes);
        return false;
    }
    VkBuffer dst_buf = present_rb_ring[slot].buf;

    const VkImageLayout orig_lay = get_img_layout_subres(im, 0u, 0u, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    auto record_readback = [&](VkCommandBuffer cbuf) {
        VkImageLayout cur_lay = orig_lay;
        if (cur_lay != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            VkImageMemoryBarrier to_src{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                cur_lay, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im,
                {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &to_src);
        }
        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {w, h, 1};
        CmdCopyImageToBuffer(cbuf, im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_buf, 1, &reg);
        if (cur_lay != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            VkImageMemoryBarrier restore{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cur_lay,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im,
                {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &restore);
        }
    };
    if (seen_mq && !schedule_single_queue && WaitSemaphores && readback_sem()) {
        auto ticket = submit_mq_readback_cmd(record_readback, /*wait_all_lanes=*/true);
        if (!ticket) return false;
        if (tap_rb_sem) {
            auto& prev_t = present_img_rb_ticket[im];
            if (*ticket > prev_t) prev_t = *ticket;
            if (orig_lay != VK_IMAGE_LAYOUT_PRESENT_SRC_KHR && orig_lay != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
                require_render_rb_wait(*ticket);
                require_upload_rb_wait(*ticket);
            }
        }
        last_present_fid = fid;
        last_present_sem_val = *ticket;
        PendingPresentReadback& pp = present_pending[slot];
        pp.pending = true;
        pp.log_frame = log_frame;
        pp.fid = fid;
        pp.wait_sem_val = *ticket;
        pp.w = w;
        pp.h = h;
        pp.fmt = fmt;
        pp.bpp = bpp;
        pp.bytes = (size_t)bytes;
        pp.out_path = out_path;
        present_rb_idx = (slot + 1u) % kPresentRbSlots;
        if (sync_wait) {
            return harvest_pending_present_readback(slot, &out_mean);
        }
        return true;
    }

    ResetCommandBuffer(aux_cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    BeginCommandBuffer(aux_cb, &bi);
    debug_label_begin(aux_cb, "smrast/present_readback", 0.2f, 0.9f, 0.4f);
    record_readback(aux_cb);
    debug_label_end(aux_cb);
    EndCommandBuffer(aux_cb);
    if (submit_aux_cb_wait(q) != VK_SUCCESS) return false;

    const uint8_t* p = present_rb_ring[slot].ptr;
    if ((log_frame || sync_wait) && bpp == 4u) {
        const size_t npix = (size_t)w * (size_t)h;
        uint64_t sum_rgb = 0ull;
        for (size_t i = 0; i < npix; ++i) {
            sum_rgb += (uint64_t)p[i * 4u + 0u] + (uint64_t)p[i * 4u + 1u] + (uint64_t)p[i * 4u + 2u];
        }
        out_mean = (double)sum_rgb / (3.0 * (double)npix);
    }
    std::shared_ptr<void> guard = acquire_present_slot_guard(slot);
    const size_t pbytes = (size_t)bytes;
    const uint32_t pfmt = (uint32_t)fmt;
    tap_writer.enqueue_custom(
        out_path, (size_t)w * (size_t)h * 3u,
        [this, out_path, w, h, pfmt, p, pbytes, guard = std::move(guard)](
            std::string& err, uint64_t& out_b) mutable -> bool {
            const bool ok = smrast::tap::write_rgba_ppm_atomic(
                out_path, w, h, pfmt, p, pbytes, tap_writer.next_seq(), out_b, err);
            guard.reset();
            return ok;
        });
    if (log_frame) {
        printf("[smrast_replay --render] Frame %llu -> %s (%ux%u, mean=%.2f)\n",
               (unsigned long long)fid, out_path.c_str(), w, h, out_mean);
        fflush(stdout);
    }
    return true;
}

bool VkReplayEngine::export_gop_checkpoint(const std::string& path, uint64_t fid, std::string* err_out) {
    if (!drain_all_gpu()) {
        if (err_out) *err_out = "drain_all_gpu failed before checkpoint export";
        return false;
    }
    ReplayCheckpoint ckpt{};
    ckpt.frame_id = fid;
    ckpt.generation = 2u;
    ckpt.trace_digest_sha256 = !trace_content_sha256.empty() ? trace_content_sha256 : active_trace_dir;
    ckpt.backend_fingerprint = active_device_name;

    if (init_watermark_recorded) {
        uint64_t delta = post_init_lifecycle_ops;
        auto diff = [](size_t a, size_t b) -> uint64_t { return (a > b) ? (a - b) : (b - a); };
        const uint64_t wm_diff = diff(mems.size(), init_watermark_mems)
                               + diff(bufs.size(), init_watermark_bufs)
                               + diff(imgs.size(), init_watermark_imgs)
                               + diff(pipes.size(), init_watermark_pipes)
                               + diff(dss.size(), init_watermark_dss);
        if (wm_diff > delta) delta = wm_diff;
        ckpt.post_init_object_count = delta;
        ckpt.has_post_init_dynamic_objects = (delta > 0u);
    }

    std::vector<uint64_t> sorted_mids;
    sorted_mids.reserve(mem_shadows.size());
    for (const auto& kv : mem_shadows) sorted_mids.push_back(kv.first);
    std::sort(sorted_mids.begin(), sorted_mids.end());
    for (uint64_t mid : sorted_mids) {
        const auto& bytes = mem_shadows[mid];
        CheckpointMemEntry ent{};
        ent.mem_id = mid;
        ent.bytes = bytes;
        ckpt.memories.push_back(std::move(ent));
    }

    // Export BDA relocation table
    for (const auto& br : bda_reloc.ranges()) {
        CheckpointBdaEntry be{};
        be.rec_bda = br.rec_start;
        be.size = (br.rec_end > br.rec_start) ? (br.rec_end - br.rec_start) : 0u;
        be.live_bda = br.live_start;
        ckpt.bda_relocs.push_back(be);
    }

    // Export tracked VkImage subresource layouts (reverse-mapped to recorded img_id)
    std::unordered_map<VkImage, uint64_t> live_img_to_rec;
    live_img_to_rec.reserve(imgs.size());
    for (const auto& kv : imgs) {
        if (kv.second != VK_NULL_HANDLE) live_img_to_rec[kv.second] = kv.first;
    }
    layout_tracker.for_each_tracked_layout([&](VkImage im, uint32_t mip, uint32_t lay, VkImageLayout ly) {
        auto it = live_img_to_rec.find(im);
        if (it == live_img_to_rec.end()) return;
        CheckpointLayoutEntry le{};
        le.img_id = it->second;
        le.mip = mip;
        le.layer = lay;
        le.vk_layout = static_cast<uint32_t>(ly);
        ckpt.image_layouts.push_back(le);
    });
    std::sort(ckpt.image_layouts.begin(), ckpt.image_layouts.end(), [](const auto& a, const auto& b) {
        if (a.img_id != b.img_id) return a.img_id < b.img_id;
        if (a.mip != b.mip) return a.mip < b.mip;
        return a.layer < b.layer;
    });

    for (uint8_t l = 0; l < 3u; ++l) {
        ckpt.timeline_sems.push_back({static_cast<uint64_t>(l), lane_done_val[l]});
    }
    ckpt.timeline_sems.push_back({3ull, upload_sem_val});
    return save_replay_checkpoint(path, ckpt, err_out);
}

bool VkReplayEngine::restore_gop_checkpoint(const std::string& path, uint64_t& out_fid, std::string* err_out,
                                            bool allow_partial_checkpoint) {
    ReplayCheckpoint ckpt{};
    if (!load_replay_checkpoint(path, ckpt, err_out)) return false;
    // R3-17: Verify trace content digest BEFORE restoring so cross-trace checkpoints (e.g. Paris -> Iga) fail closed!
    if (!trace_content_sha256.empty() && !ckpt.trace_digest_sha256.empty() &&
        ckpt.trace_digest_sha256 != trace_content_sha256) {
        if (err_out) {
            *err_out = "checkpoint trace_digest mismatch (ckpt=" + ckpt.trace_digest_sha256 +
                       " current=" + trace_content_sha256 + "); refusing cross-trace restore";
        }
        return false;
    }
    if ((ckpt.version < 2u || ckpt.has_post_init_dynamic_objects) && !allow_partial_checkpoint) {
        if (err_out) {
            *err_out = "checkpoint at fid=" + std::to_string(ckpt.frame_id) +
                       " (v" + std::to_string(ckpt.version) + ", post_init_ops=" +
                       std::to_string(ckpt.post_init_object_count) +
                       ") cannot safely skip post-init Vulkan object creation; "
                       "refusing partial restore (replay from init.smcl or pass --allow-partial-checkpoint)";
        }
        return false;
    }
    // Verify EVERY checkpoint memory ID exists in the restored live registry before mutating state!
    for (const auto& ent : ckpt.memories) {
        if (!ent.bytes.empty() && !mems.count(ent.mem_id)) {
            if (err_out) {
                *err_out = "checkpoint references missing mem_id=" + std::to_string(ent.mem_id) +
                           " not created by init.smcl; refusing incomplete restore";
            }
            return false;
        }
    }
    if (!drain_all_gpu()) {
        if (err_out) *err_out = "drain_all_gpu failed before checkpoint restore";
        return false;
    }
    for (const auto& ent : ckpt.memories) {
        if (!ent.bytes.empty()) {
            apply_host_mem_write(ent.mem_id, 0u, ent.bytes.data(), ent.bytes.size());
        }
    }
    for (const auto& le : ckpt.image_layouts) {
        auto iit = imgs.find(le.img_id);
        if (iit != imgs.end() && iit->second != VK_NULL_HANDLE) {
            VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, le.mip, 1u, le.layer, 1u};
            layout_tracker.set_range(iit->second, r, static_cast<VkImageLayout>(le.vk_layout));
        }
    }
    out_fid = ckpt.frame_id;
    return true;
}

} // namespace smrast::replay
