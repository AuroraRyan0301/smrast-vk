// Part of libsmrast_replay (exec_submit)
#include "smrast/replay/replay_engine.h"

namespace smrast::replay {

bool VkReplayEngine::exec_op_submit(uint8_t op, Cursor& c, const std::string& pool_dir, const ZstdDec& zstd,
                                    const std::string& render_out, uint64_t fid, size_t& rendered_cnt,
                                    uint64_t dump_from, const std::unordered_set<uint64_t>* dump_set,
                                    double* out_dump_ms) {
    switch (op) {
    case SMCL_OP_SUBMIT_CB_POOL: {
        if (__builtin_expect(cur_exec_is_init && !lazy_pipes.empty() && !init_chunk_bind_pipes.empty(), 0))
            precompile_init_chunk_pipes(pool_dir, zstd);
        uint64_t h0 = c.u64(), h1 = c.u64(); uint32_t raw_len = c.u32();
        (void)raw_len;
        uint64_t ck = pool_cache_key(h0, h1);
        std::shared_ptr<const std::vector<uint8_t>> blob_ptr;
        if (cur_prefetched) {
            auto pfit = cur_prefetched->blobs.find(ck);
            if (pfit != cur_prefetched->blobs.end()) blob_ptr = pfit->second;
        }
        if (!blob_ptr && shared_cb_cache) {
            blob_ptr = shared_cb_cache->get_or_load(pool_dir, zstd, h0, h1, "cb");
        }
        if (blob_ptr) {
            if (__builtin_expect(tap_frame.active && tap_frame.pass_mode == TapPassMode::NORMAL &&
                                 (tap_cfg.id_pass_enabled || tap_cfg.dual_hide_enabled || tap_cfg.auto_roi_enabled || tap_cfg.asset_mrt_enabled), 0)) {
                tap_frame.frame_submits.push_back({{blob_ptr}});
            }
            replay_cb_blob(*blob_ptr);
        } else {
            auto it = cb_cache.find(ck);
            if (it == cb_cache.end()) {
                std::string pf = find_pool_file(pool_dir, h0, h1, "cb");
                std::vector<uint8_t> bin;
                if (!pf.empty() && zstd.read_file(pf, bin)) it = cb_cache.emplace(ck, std::move(bin)).first;
            }
            if (it != cb_cache.end()) {
                if (__builtin_expect(tap_frame.active && tap_frame.pass_mode == TapPassMode::NORMAL &&
                                     (tap_cfg.id_pass_enabled || tap_cfg.dual_hide_enabled || tap_cfg.auto_roi_enabled || tap_cfg.asset_mrt_enabled), 0)) {
                    auto cp = std::make_shared<std::vector<uint8_t>>(it->second);
                    tap_frame.frame_submits.push_back({{cp}});
                }
                replay_cb_blob(it->second);
            }
        }
        break;
    }
    case SMCL_OP_CREATE_SEMAPHORE: {
        uint64_t sid = c.u64();
        uint8_t stype = c.u8();
        uint64_t init_val = c.u64();
        if (!c.ok) { stat_decode_errors++; break; }
        if (CreateSemaphore) {
            VkSemaphoreTypeCreateInfo stci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr,
                stype ? VK_SEMAPHORE_TYPE_TIMELINE : VK_SEMAPHORE_TYPE_BINARY, init_val};
            VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, stype ? (void*)&stci : nullptr, 0};
            VkSemaphore s = VK_NULL_HANDLE;
            if (CreateSemaphore(dev, &sci, nullptr, &s) == VK_SUCCESS && s) {
                auto old = sems.find(sid);
                if (old != sems.end() && old->second) {
                    if (!sync_mode && has_gpu_work_inflight()) slots[cur_slot].destroys.sems.push_back(old->second);
                    else if (DestroySemaphore) DestroySemaphore(dev, old->second, nullptr);
                }
                sems[sid] = s;
                sem_is_timeline[sid] = (stype != 0u);
                bin_sem_gpu_signaled.erase(sid);
                dag_tracker.on_create_semaphore(sid, stype != 0u, init_val);
                mq_reorderer.on_create_semaphore(sid, stype != 0u, init_val);
            }
        }
        break;
    }
    case SMCL_OP_HOST_SIGNAL_SEM: {
        if (coal_active) flush_coalesced_mq();
        // N03 / R3-01: validate full 16B payload AND SignalSemaphore VkResult BEFORE mutating DAG/reorderer!
        uint64_t sid = c.u64(), val = c.u64();
        if (!c.ok) { stat_decode_errors++; break; }
        VkSemaphore s = lookup(sems, sid);
        if (s && SignalSemaphore) {
            VkSemaphoreSignalInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, nullptr, s, val};
            VkResult sr = SignalSemaphore(dev, &ssi);
            if (sr != VK_SUCCESS) {
                stat_submit_fail++;
                sync_faulted = true;
                if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
                fprintf(stderr, "[replay] ERROR: vkSignalSemaphore(sid=0x%llx, val=%llu) failed r=%d; NOT advancing sync graph\n",
                        (unsigned long long)sid, (unsigned long long)val, (int)sr);
                break;
            }
        }
        dag_tracker.on_host_signal(sid, val);
        // N02: ALWAYS record host signal into mq_reorderer even when pending_count() == 0!
        if (mq_dynamic_reorder) {
            std::vector<smrast::sync::BufferedMqSubmit> ready_subs;
            mq_reorderer.on_host_signal(sid, val, ready_subs);
            for (auto& rs : ready_subs) {
                std::vector<const std::vector<uint8_t>*> ptrs;
                ptrs.reserve(rs.cb_blobs.size());
                for (const auto& b : rs.cb_blobs) ptrs.push_back(b.get());
                submit_mq_batch(rs.qslot, rs.waits, ptrs, rs.sigs);
            }
        }
        if (sync_mode && seen_mq && !device_lost) wait_resolved_mq_lanes();
        break;
    }
    case SMCL_OP_REGISTER_QUEUE: {
        const size_t snap_op_start = c.off;
        // Wire layout: queue_id(8), family(4), index(4), qslot(1), flags(8) = 25B
        const uint64_t qid = c.u64();
        const uint32_t qf  = c.u32();
        const uint32_t qi  = c.u32();
        const uint8_t qs   = c.u8();
        (void)c.u64();
        if (!c.ok) { stat_decode_errors++; break; }
        registered_queues[qid] = {qf, qi, qs};
        if (__builtin_expect(snapshot_recording && c.ok, 0)) {
            snap_tracker.record_create(SnapObjKind::Queue, qid, op, c.p + snap_op_start, c.off - snap_op_start);
        }
        break;
    }
    case SMCL_OP_SUBMIT_COMMIT: {
        const uint64_t sid = c.u64();
        const int32_t vr = static_cast<int32_t>(c.u32());
        if (!c.ok) { stat_decode_errors++; break; }
        auto it = pending_v2_commits.find(sid);
        if (it != pending_v2_commits.end()) {
            PendingV2Commit pc = std::move(it->second);
            pending_v2_commits.erase(it);
            if (vr == VK_SUCCESS) {
                dispatch_v2_submit(std::move(pc));
            } else {
                // N02: failed driver submit is discarded cleanly with ZERO GPU side effects!
                fprintf(stderr, "[replay] INFO: discarded failed SubmitCommit(id=%llu, r=%d)\n",
                        (unsigned long long)sid, (int)vr);
            }
        } else if (vr != VK_SUCCESS) {
            fprintf(stderr, "[replay] WARN: trace recorded failed SubmitCommit(id=%llu, r=%d)\n",
                    (unsigned long long)sid, (int)vr);
        }
        break;
    }
    case SMCL_OP_HOST_WAIT_SYNC: {
        if (!c.bytes(21)) { stat_decode_errors++; break; }
        break;
    }
    case SMCL_OP_ACQUIRE_SYNC: {
        // Wire layout: swapchain(8), img_idx(4), sem(8), fence(8), vk_result(4) = 32B
        (void)c.u64(); (void)c.u32();
        const uint64_t acq_sem = c.u64();
        (void)c.u64();
        const int32_t vr = static_cast<int32_t>(c.u32());
        if (!c.ok) { stat_decode_errors++; break; }
        if (vr == VK_SUCCESS && acq_sem != 0ull) {
            // Acquired binary semaphore transitions unsignaled -> signaled on GPU & DAG tracker
            dag_tracker.on_binary_signal(acq_sem);
            if (!schedule_single_queue) signal_binary_sem_gpu(acq_sem, 0u);
            if (mq_dynamic_reorder) {
                std::vector<smrast::sync::BufferedMqSubmit> ready_subs;
                smrast::sync::BufferedMqSubmit synth{};
                synth.frame_id = fid;
                synth.qslot = 0u;
                synth.sigs.push_back({acq_sem, 0ull, 0ull, 0u});
                mq_reorderer.enqueue_or_dispatch(std::move(synth), ready_subs);
                for (auto& rs : ready_subs) {
                    if (rs.cb_blobs.empty()) continue;
                    std::vector<const std::vector<uint8_t>*> ptrs;
                    ptrs.reserve(rs.cb_blobs.size());
                    for (const auto& b : rs.cb_blobs) ptrs.push_back(b.get());
                    submit_mq_batch(rs.qslot, rs.waits, ptrs, rs.sigs);
                }
            }
        }
        break;
    }
    case SMCL_OP_PRESENT_SYNC: {
        if (coal_active) flush_coalesced_mq();
        // Wire layout: queue_id(8), swapchain_id(8), img_idx(4), vk_result(4), wc(4), wait_sems[wc](8*wc)
        if (!c.bytes(24)) { stat_decode_errors++; break; }
        uint32_t wc = c.u32();
        if (!c.ok || wc > (c.len - c.off) / 8u) { c.ok = false; stat_decode_errors++; break; }
        std::vector<uint64_t> wait_sems;
        wait_sems.reserve(wc);
        for (uint32_t i = 0; i < wc; ++i) {
            uint64_t ws = c.u64();
            if (ws != 0ull) {
                wait_sems.push_back(ws);
                dag_tracker.on_binary_consume(ws);
            }
        }
        if (!c.ok) { stat_decode_errors++; break; }
        if (!schedule_single_queue && !wait_sems.empty()) {
            consume_binary_sems_gpu(wait_sems, 0u);
        }
        break;
    }
    case SMCL_OP_SUBMIT_MQ:
    case SMCL_OP_SUBMIT_MQ_V2: {
        const bool is_v2 = (op == SMCL_OP_SUBMIT_MQ_V2);
        const size_t sem_stride = is_v2 ? 25u : 24u;
        uint64_t rec_submit_id = 0ull, rec_queue_id = 0ull;
        uint8_t qslot = 0u;
        if (is_v2) {
            rec_submit_id = c.u64();
            rec_queue_id = c.u64();
            qslot = c.u8();
            (void)c.u8(); // flags
        } else {
            qslot = c.u8();
        }
        // N03: validate all record counts & remaining bytes BEFORE any reserve()/allocation/GPU side effect!
        uint32_t wc = c.u32();
        if (!c.ok || static_cast<size_t>(wc) > (c.len - c.off) / sem_stride) {
            c.ok = false; stat_decode_errors++; break;
        }
        std::vector<SmClSemOpV2> waits;
        waits.reserve(wc);
        for (uint32_t i = 0; i < wc; ++i) {
            uint64_t sh = c.u64(), val = c.u64(), stg = c.u64();
            uint8_t is_tl = is_v2 ? c.u8() : 1u;
            if (sh && (!is_tl || val > 0)) waits.push_back({sh, val, stg ? stg : (uint64_t)VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, is_tl});
        }
        uint32_t cc = c.u32();
        if (!c.ok || static_cast<size_t>(cc) > (c.len - c.off) / 20u) {
            c.ok = false; stat_decode_errors++; break;
        }
        struct CbRef { uint64_t h0; uint64_t h1; uint32_t raw_len; };
        std::vector<CbRef> cb_refs;
        cb_refs.reserve(cc);
        for (uint32_t i = 0; i < cc; ++i) {
            uint64_t h0 = c.u64(), h1 = c.u64();
            uint32_t rl = c.u32();
            cb_refs.push_back({h0, h1, rl});
        }
        uint32_t sc = c.u32();
        if (!c.ok || static_cast<size_t>(sc) > (c.len - c.off) / sem_stride) {
            c.ok = false; stat_decode_errors++; break;
        }
        std::vector<SmClSemOpV2> sigs;
        sigs.reserve(sc);
        for (uint32_t i = 0; i < sc; ++i) {
            uint64_t sh = c.u64(), val = c.u64(), stg = c.u64();
            uint8_t is_tl = is_v2 ? c.u8() : 1u;
            if (sh && (!is_tl || val > 0)) sigs.push_back({sh, val, stg ? stg : (uint64_t)VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, is_tl});
        }
        if (!c.ok) { stat_decode_errors++; break; }

        if (__builtin_expect(cur_exec_is_init && !lazy_pipes.empty() && !init_chunk_bind_pipes.empty(), 0))
            precompile_init_chunk_pipes(pool_dir, zstd);
        // Wire record fully validated! Now resolve CB blobs and apply state/submission.
        if (is_v2 && rec_queue_id != 0ull) {
            auto rqit = registered_queues.find(rec_queue_id);
            if (rqit != registered_queues.end() && qslot >= 3u) qslot = rqit->second.qslot;
        }
        if (!seen_mq && !sync_mode && slots[cur_slot].cb_used > slots[cur_slot].cb_submitted) {
            drain_all_gpu(DrainReason::InitBoundary);
        }
        seen_mq = true;
        std::vector<std::shared_ptr<const std::vector<uint8_t>>> held_blobs;
        held_blobs.reserve(cc);
        for (const auto& cr : cb_refs) {
            uint64_t ck = pool_cache_key(cr.h0, cr.h1);
            std::shared_ptr<const std::vector<uint8_t>> blob_ptr;
            if (cur_prefetched) {
                auto pfit = cur_prefetched->blobs.find(ck);
                if (pfit != cur_prefetched->blobs.end()) blob_ptr = pfit->second;
            }
            if (!blob_ptr && shared_cb_cache) {
                blob_ptr = shared_cb_cache->get_or_load(pool_dir, zstd, cr.h0, cr.h1, "cb");
            }
            if (blob_ptr) {
                held_blobs.push_back(std::move(blob_ptr));
            } else {
                auto it = cb_cache.find(ck);
                if (it == cb_cache.end()) {
                    std::string pf = find_pool_file(pool_dir, cr.h0, cr.h1, "cb");
                    std::vector<uint8_t> bin;
                    if (!pf.empty() && zstd.read_file(pf, bin)) it = cb_cache.emplace(ck, std::move(bin)).first;
                }
                if (it != cb_cache.end()) held_blobs.push_back(std::make_shared<const std::vector<uint8_t>>(it->second));
                else { stat_decode_errors++; fprintf(stderr, "[replay] ERROR: missing CB blob %016llx%016llx\n", (unsigned long long)cr.h0, (unsigned long long)cr.h1); }
            }
        }

        PendingV2Commit pc{};
        pc.submit_id = rec_submit_id;
        pc.fid = fid;
        pc.qslot = qslot;
        pc.waits = std::move(waits);
        pc.sigs = std::move(sigs);
        pc.blobs = std::move(held_blobs);

        // N02: SUBMIT_MQ_V2 with non-zero submit_id waits for SMCL_OP_SUBMIT_COMMIT so
        // driver-failed submits (e.g. VK_ERROR_DEVICE_LOST) are cleanly discarded!
        if (is_v2 && rec_submit_id != 0ull) {
            pending_v2_commits[rec_submit_id] = std::move(pc);
            pending_v2_order.push_back(rec_submit_id);
        } else {
            dispatch_v2_submit(std::move(pc));
        }
        break;
    }
    case SMCL_OP_BIND_SPARSE_MQ: {
        if (coal_active) flush_coalesced_mq();
        ensure_lazy_retire_for_hazard();
        seen_mq = true;
        uint8_t qslot = c.u8();
        uint8_t lane = schedule_single_queue ? 0u : ((qslot < 3u) ? qslot : 0u);
        uint32_t wc = c.u32();
        std::vector<VkSemaphore> w_sems; std::vector<uint64_t> w_vals;
        std::vector<SmClSemOpV2> dag_waits, dag_sigs;
        for (uint32_t i = 0; i < wc; ++i) {
            uint64_t sid = c.u64(), val = c.u64();
            VkSemaphore s = lookup(sems, sid);
            if (s && !schedule_single_queue) {
                w_sems.push_back(s); w_vals.push_back(val);
                dag_waits.push_back({sid, val, 0ull, 1u});
            }
        }
        uint32_t sc = c.u32();
        std::vector<VkSemaphore> s_sems; std::vector<uint64_t> s_vals;
        for (uint32_t i = 0; i < sc; ++i) {
            uint64_t sid = c.u64(), val = c.u64();
            VkSemaphore s = lookup(sems, sid);
            if (s) {
                s_sems.push_back(s); s_vals.push_back(val);
                dag_sigs.push_back({sid, val, 0ull, 1u});
            }
        }
        uint32_t info_cnt = c.u32();
        std::vector<VkBindSparseInfo> infos(info_cnt);
        std::vector<std::vector<VkSparseBufferMemoryBindInfo>> sbb_vec(info_cnt);
        std::vector<std::vector<std::vector<VkSparseMemoryBind>>> sbb_binds(info_cnt);
        std::vector<std::vector<VkSparseImageOpaqueMemoryBindInfo>> sio_vec(info_cnt);
        std::vector<std::vector<std::vector<VkSparseMemoryBind>>> sio_binds(info_cnt);
        std::vector<std::vector<VkSparseImageMemoryBindInfo>> sib_vec(info_cnt);
        std::vector<std::vector<std::vector<VkSparseImageMemoryBind>>> sib_binds(info_cnt);
        for (uint32_t i = 0; i < info_cnt; ++i) {
            infos[i] = {VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
            uint32_t bbc = c.u32();
            sbb_binds[i].resize(bbc);
            for (uint32_t j = 0; j < bbc; ++j) {
                uint64_t bid = c.u64(); uint32_t bc = c.u32();
                VkBuffer lb = lookup(bufs, bid);
                sbb_binds[i][j].resize(bc);
                for (uint32_t k = 0; k < bc; ++k) {
                    auto& b = sbb_binds[i][j][k];
                    b.resourceOffset = c.u64(); b.size = c.u64();
                    uint64_t mid = c.u64(); b.memory = mid ? lookup(mems, mid) : VK_NULL_HANDLE;
                    b.memoryOffset = c.u64(); b.flags = (VkSparseMemoryBindFlags)c.u32();
                    if (__builtin_expect(snapshot_recording && c.ok && lb, 0)) {
                        snap_tracker.record_sparse_buf_bind(bid, {b.resourceOffset, b.size, mid, b.memoryOffset, (uint32_t)b.flags, 0ull});
                    }
                }
                if (lb && bc > 0) sbb_vec[i].push_back({lb, bc, sbb_binds[i][j].data()});
            }
            uint32_t ioc = c.u32();
            sio_binds[i].resize(ioc);
            for (uint32_t j = 0; j < ioc; ++j) {
                uint64_t iid = c.u64(); uint32_t bc = c.u32();
                VkImage li = lookup(imgs, iid);
                sio_binds[i][j].resize(bc);
                for (uint32_t k = 0; k < bc; ++k) {
                    auto& b = sio_binds[i][j][k];
                    b.resourceOffset = c.u64(); b.size = c.u64();
                    uint64_t mid = c.u64(); b.memory = mid ? lookup(mems, mid) : VK_NULL_HANDLE;
                    b.memoryOffset = c.u64(); b.flags = (VkSparseMemoryBindFlags)c.u32();
                    if (__builtin_expect(snapshot_recording && c.ok && li, 0)) {
                        snap_tracker.record_sparse_img_opaque_bind(iid, {b.resourceOffset, b.size, mid, b.memoryOffset, (uint32_t)b.flags, 0ull});
                    }
                }
                if (li && bc > 0) sio_vec[i].push_back({li, bc, sio_binds[i][j].data()});
            }
            uint32_t ibc = c.u32();
            sib_binds[i].resize(ibc);
            for (uint32_t j = 0; j < ibc; ++j) {
                uint64_t iid = c.u64(); uint32_t bc = c.u32();
                VkImage li = lookup(imgs, iid);
                sib_binds[i][j].resize(bc);
                for (uint32_t k = 0; k < bc; ++k) {
                    auto& b = sib_binds[i][j][k];
                    c.pod(b.subresource); c.pod(b.offset); c.pod(b.extent);
                    uint64_t mid = c.u64(); b.memory = mid ? lookup(mems, mid) : VK_NULL_HANDLE;
                    b.memoryOffset = c.u64(); b.flags = (VkSparseMemoryBindFlags)c.u32();
                    if (__builtin_expect(snapshot_recording && c.ok && li, 0)) {
                        snap_tracker.record_sparse_img_tile_bind(iid, {b.subresource, b.offset, b.extent, mid, b.memoryOffset, (uint32_t)b.flags, 0ull});
                    }
                }
                if (li && bc > 0) sib_vec[i].push_back({li, bc, sib_binds[i][j].data()});
            }
            infos[i].bufferBindCount = (uint32_t)sbb_vec[i].size();
            infos[i].pBufferBinds = sbb_vec[i].empty() ? nullptr : sbb_vec[i].data();
            infos[i].imageOpaqueBindCount = (uint32_t)sio_vec[i].size();
            infos[i].pImageOpaqueBinds = sio_vec[i].empty() ? nullptr : sio_vec[i].data();
            infos[i].imageBindCount = (uint32_t)sib_vec[i].size();
            infos[i].pImageBinds = sib_vec[i].empty() ? nullptr : sib_vec[i].data();
        }
        if (QueueBindSparse && info_cnt > 0) {
            flush_mq_uploads();
            if (upload_sem && upload_sem_val > last_upload_waited[lane]) {
                w_sems.push_back(upload_sem);
                w_vals.push_back(upload_sem_val);
                last_upload_waited[lane] = upload_sem_val;
            }
            uint64_t my_lane_val = lane_done_sem[lane] ? ++lane_done_val[lane] : 0ull;
            if (lane_done_sem[lane] && my_lane_val > 0) {
                s_sems.push_back(lane_done_sem[lane]);
                s_vals.push_back(my_lane_val);
            }
            VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, nullptr,
                (uint32_t)w_vals.size(), w_vals.empty() ? nullptr : w_vals.data(),
                (uint32_t)s_vals.size(), s_vals.empty() ? nullptr : s_vals.data()};
            if (!w_sems.empty() || !s_sems.empty()) {
                infos[0].pNext = &tsi;
                infos[0].waitSemaphoreCount = (uint32_t)w_sems.size();
                infos[0].pWaitSemaphores = w_sems.empty() ? nullptr : w_sems.data();
                infos[0].signalSemaphoreCount = (uint32_t)s_sems.size();
                infos[0].pSignalSemaphores = s_sems.empty() ? nullptr : s_sems.data();
            }
            VkResult sr = QueueBindSparse(q_slots[lane], info_cnt, infos.data(), VK_NULL_HANDLE);
            if (sr == VK_SUCCESS) {
                stat_sparse_binds++;
                if (lane < 3u && my_lane_val > 0) {
                    auto& ld = last_lane_sub[lane];
                    ld.kind = "sparse"; ld.val = my_lane_val; ld.mq_seq = stat_mq_submits; ld.sparse_seq = stat_sparse_binds;
                    ld.n_subs = info_cnt; ld.n_cbs = 0;
                    ld.waits.clear(); ld.sigs.clear();
                    for (size_t wi = 0; wi < w_sems.size(); ++wi) ld.waits.push_back({w_sems[wi], 0, wi < w_vals.size() ? w_vals[wi] : 0, 1});
                    for (size_t si = 0; si < s_sems.size(); ++si) ld.sigs.push_back({s_sems[si], 0, si < s_vals.size() ? s_vals[si] : 0, 1});
                }
                if (my_lane_val > 0) {
                    dag_tracker.on_submit(lane, my_lane_val, dag_waits, dag_sigs);
                }
                if (mq_dynamic_reorder && !schedule_single_queue && !dag_sigs.empty()) {
                    std::vector<smrast::sync::BufferedMqSubmit> ready_subs;
                    for (const auto& sg : dag_sigs) {
                        mq_reorderer.on_host_signal(sg.sem_id, sg.value, ready_subs);
                    }
                    for (auto& rs : ready_subs) {
                        std::vector<const std::vector<uint8_t>*> ptrs;
                        ptrs.reserve(rs.cb_blobs.size());
                        for (const auto& b : rs.cb_blobs) ptrs.push_back(b.get());
                        submit_mq_batch(rs.qslot, rs.waits, ptrs, rs.sigs);
                    }
                }
            } else {
                stat_sparse_fail++;
                if (stat_sparse_fail <= 10) fprintf(stderr, "[replay] WARN: QueueBindSparse(mq) failed r=%d\n", (int)sr);
            }
        }
        break;
    }
    case SMCL_OP_PRESENT:
    case SMCL_OP_PRESENT_V2: {
        if (coal_active) flush_coalesced_mq();
        uint64_t iid = c.u64(); uint32_t w = c.u32(), h = c.u32(), fmt = c.u32();
        if (op == SMCL_OP_PRESENT_V2) { (void)c.u64(); (void)c.u64(); (void)c.u32(); }
        if (!c.ok) { stat_decode_errors++; break; }
        // R3-01: In strict mode, any SUBMIT_MQ_V2 lacking a paired SUBMIT_COMMIT is a protocol violation -> fail closed!
    if (!pending_v2_commits.empty()) {
std::vector<uint64_t> stale_ids;
for (uint64_t sid : pending_v2_order) {
    auto pit = pending_v2_commits.find(sid);
    if (pit != pending_v2_commits.end() && is_pending_v2_commit_stale(fid, pit->second.fid)) {
        stale_ids.push_back(sid);
    }
}
if (!stale_ids.empty()) {
    if (strict_replay) {
        fprintf(stderr, "[replay] ERROR: %zu stale SUBMIT_MQ_V2 record(s) missing paired SUBMIT_COMMIT (fid=%llu)\n",
                stale_ids.size(), (unsigned long long)fid);
        pending_v2_commits.clear();
        pending_v2_order.clear();
        stat_decode_errors++;
        sync_faulted = true;
        c.ok = false;
        return false;
    }
    for (uint64_t sid : stale_ids) {
        auto pit = pending_v2_commits.find(sid);
        if (pit != pending_v2_commits.end()) {
            PendingV2Commit pc = std::move(pit->second);
            pending_v2_commits.erase(pit);
            dispatch_v2_submit(std::move(pc));
        }
    }
}
while (!pending_v2_order.empty() && pending_v2_commits.find(pending_v2_order.front()) == pending_v2_commits.end()) {
    pending_v2_order.pop_front();
}
    }
        bool want_dump = false;
        if (!render_out.empty()) {
            if (dump_set && !dump_set->empty()) want_dump = (dump_set->count(fid) != 0);
            else if (dump_from != UINT64_MAX && fid >= dump_from) want_dump = true;
        }
        if (want_dump) {
            auto dt0 = std::chrono::steady_clock::now();
            // N01: On MQ path, dump_present_ppm & tap_finish_frame synchronize via timeline semaphore tickets
            // with ZERO global drain_all_gpu() stalls!
            if (!seen_mq || sync_mode || schedule_single_queue) {
                drain_all_gpu(DrainReason::TapBoundary);
            }
            char opath[512];
            snprintf(opath, sizeof(opath), "%s/replay_f%06llu.ppm", render_out.c_str(), (unsigned long long)fid);
            double mean = 0.0;
            const bool want_log = (rendered_cnt < 10u || ((rendered_cnt + 1u) % 15u) == 0u ||
                                   (dump_set && !dump_set->empty()));
            if (dump_present_ppm(iid, w, h, (VkFormat)fmt, opath, mean, /*sync_wait=*/false, fid, want_log)) {
                rendered_cnt++;
            }
            if (__builtin_expect(tap_frame.active && tap_frame.fid == fid, 0)) {
                tap_finish_frame(fid, iid, w, h, (VkFormat)fmt, render_out);
            }
            if (out_dump_ms) {
                *out_dump_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dt0).count();
            }
        } else if (sync_mode) {
            flush_pending_cbs();
        }
        break;
    }
    case SMCL_OP_FRAME_PIPELINE_HINT: {
        (void)c.u8(); // flags
        (void)c.u8(); // pad
        uint16_t sdepth = 1u;
        c.pod(sdepth);
        (void)c.u32(); // reserved
        if (fid == 0 && !sync_mode) {
            // Prefix-trimmed init_p*.smcl.zst packs multiple frames per chunk:
            // close previous sub-frame with its fence and rotate slot so Ping-Pong & deferred destroys work identically!
            if (seen_mq) {
                if (coal_active) flush_coalesced_mq();
                flush_mq_uploads();
                const bool has_cf_pending = (mq_reorderer.pending_count() > 0u || dag_tracker.unresolved_count() > 0u || !pending_v2_commits.empty());
                if (!device_lost && mq_present_fences[cur_slot] && !mq_present_inflight[cur_slot] && !has_cf_pending) {
                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                    VkResult sr = QueueSubmit(q_slots[0], 1, &si, mq_present_fences[cur_slot]);
                    if (sr == VK_SUCCESS) { mq_present_inflight[cur_slot] = true; for (int _l = 0; _l < 3; ++_l) mq_present_lane_val[cur_slot][_l] = lane_done_val[_l]; mq_present_upload_val[cur_slot] = upload_sem_val; mq_present_rb_val[cur_slot] = tap_rb_sem_val; }
                    else if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
                }
            }
            begin_frame();
        }
        seen_compiled_hint = true;
        cur_frame_safe_depth = std::max<uint16_t>(1u, sdepth);
        pending_lazy_retire = true;
        break;
    }
        default: return false;
    }
    return true;
}

} // namespace smrast::replay
