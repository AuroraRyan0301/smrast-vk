// Part of libsmrast_replay (stream_executor)
#include "smrast/replay/replay_engine.h"

namespace smrast::replay {

void VkReplayEngine::dispatch_v2_submit(PendingV2Commit&& pc) {
    if (__builtin_expect(tap_frame.active && tap_frame.pass_mode == TapPassMode::NORMAL &&
                         (tap_cfg.id_pass_enabled || tap_cfg.dual_hide_enabled || tap_cfg.auto_roi_enabled || tap_cfg.asset_mrt_enabled), 0)) {
        TapSubmitRec tsr;
        tsr.cbs = pc.blobs;
        tap_frame.frame_submits.push_back(std::move(tsr));
    }
    if (mq_dynamic_reorder && !schedule_single_queue) {
        smrast::sync::BufferedMqSubmit bsub{};
        bsub.frame_id = pc.fid;
        bsub.qslot = pc.qslot;
        bsub.waits = std::move(pc.waits);
        bsub.sigs = std::move(pc.sigs);
        bsub.cb_blobs = std::move(pc.blobs);
        std::vector<smrast::sync::BufferedMqSubmit> ready_subs;
        mq_reorderer.enqueue_or_dispatch(std::move(bsub), ready_subs);
        for (auto& rs : ready_subs) {
            std::vector<const std::vector<uint8_t>*> ptrs;
            ptrs.reserve(rs.cb_blobs.size());
            for (const auto& b : rs.cb_blobs) ptrs.push_back(b.get());
            submit_mq_batch(rs.qslot, rs.waits, ptrs, rs.sigs);
        }
    } else {
        std::vector<const std::vector<uint8_t>*> ptrs;
        ptrs.reserve(pc.blobs.size());
        for (const auto& b : pc.blobs) ptrs.push_back(b.get());
        submit_mq_batch(pc.qslot, pc.waits, ptrs, pc.sigs);
    }
}

void VkReplayEngine::flush_uncommitted_v2_submits() {
    while (!pending_v2_order.empty()) {
        const uint64_t sid = pending_v2_order.front();
        pending_v2_order.pop_front();
        auto it = pending_v2_commits.find(sid);
        if (it == pending_v2_commits.end()) continue;
        PendingV2Commit pc = std::move(it->second);
        pending_v2_commits.erase(it);
        dispatch_v2_submit(std::move(pc));
    }
}

bool VkReplayEngine::exec_stream(Cursor& c, const std::string& pool_dir, const ZstdDec& zstd, const std::string& render_out, uint64_t fid, size_t& rendered_cnt, uint64_t dump_from, const std::unordered_set<uint64_t>* dump_set, double* out_dump_ms) {
    cur_exec_is_init = (fid == 0ull);
    cur_frame_last_submit_off = 0u;
    cur_pool_dir = pool_dir;
    cur_zstd = &zstd;
    if (warmup_metadata_only) {
        while (c.ok && c.off < c.len && !device_lost) {
            uint8_t op = c.u8();
            if (op == SMCL_OP_CREATE_SAMPLER || op == SMCL_OP_CREATE_SAMPLER_V2) {
                (void)exec_op_resources(op, c, fid);
                continue;
            }
            if (op == SMCL_OP_SHADER_MODULE || op == SMCL_OP_CREATE_DSL || op == SMCL_OP_CREATE_DSL_V2 ||
                op == SMCL_OP_CREATE_PIPE_LAYOUT || op == SMCL_OP_CREATE_RENDER_PASS || op == SMCL_OP_CREATE_RENDER_PASS_V2 ||
                op == SMCL_OP_CREATE_GFX_PIPE || op == SMCL_OP_CREATE_GFX_PIPE_V2 ||
                op == SMCL_OP_CREATE_COMP_PIPE) {
                (void)exec_op_pipelines(op, c, pool_dir, zstd);
                continue;
            }
            if (op == SMCL_OP_CREATE_RT_PIPE || op == SMCL_OP_CREATE_RT_PIPE_V2) {
                uint64_t peek_pid = 0ull;
                if (c.off + 8u <= c.len) std::memcpy(&peek_pid, c.p + c.off, 8u);
                if (!warmup_live_pipe_filter || warmup_live_pipe_filter->count(peek_pid) != 0) {
                    (void)exec_op_pipelines(op, c, pool_dir, zstd);
                    continue;
                }
            }
            if (!smrast::replay::skip_smcl_op_payload(op, c.p, c.len, c.off)) {
                fprintf(stderr, "[replay --warmup] ERROR: unknown/truncated op 0x%02x at off=%zu/%zu\n", op, c.off, c.len);
                c.ok = false;
                return false;
            }
        }
        return c.ok;
    }
    if (!cur_exec_is_init) {
        if (cur_prefetched && cur_prefetched->valid && cur_prefetched->data() == c.p && cur_prefetched->size() == c.len) {
            cur_frame_last_submit_off = cur_prefetched->last_submit_off;
        } else {
            cur_frame_last_submit_off = scan_stream_last_submit_off(c.p, c.len, c.off);
        }
    }
    while (c.ok && c.off < c.len && !device_lost) {
        uint8_t op = c.u8();
        note_post_init_op(op);
        if (sync_mode && op != SMCL_OP_SUBMIT_CB_POOL && cb_used > 0) flush_pending_cbs();
        if (exec_op_descriptors(op, c, pool_dir, zstd, fid)) continue;
        if (exec_op_submit(op, c, pool_dir, zstd, render_out, fid, rendered_cnt, dump_from, dump_set, out_dump_ms)) continue;
        if (exec_op_resources(op, c, fid)) continue;
        if (exec_op_pipelines(op, c, pool_dir, zstd)) continue;
        switch (op) {
            // Skip legacy summary-only telemetry opcodes cleanly
            case SMCL_OP_COPY_BUF: { (void)c.u64(); (void)c.u64(); uint32_t rc = c.u32(); c.bytes(rc * 24); break; }
            case SMCL_OP_COPY_BUF_TO_IMG: { (void)c.u64(); (void)c.u64(); uint32_t rc = c.u32(); c.bytes(rc * 20); break; }
            case SMCL_OP_BEGIN_RENDERING: c.bytes(12); break;
            case SMCL_OP_END_RENDERING: break;
            case SMCL_OP_BIND_PIPE: c.bytes(9); break;
            case SMCL_OP_DRAW: case SMCL_OP_DRAW_IDX: c.bytes(20); break;
            case SMCL_OP_DRAW_IND: case SMCL_OP_DRAW_IDX_IND: c.bytes(36); break;
            case SMCL_OP_DISPATCH: c.bytes(12); break;
            case SMCL_OP_DISPATCH_IND: c.bytes(16); break;
            case SMCL_OP_REPEAT_RP_BLOCK: c.bytes(12); break;
            default:
                fprintf(stderr, "[replay] ERROR: unknown op 0x%02x at off=%zu/%zu\n", op, c.off, c.len);
                c.ok = false;
                return false;
        }
    }
    cur_frame_last_submit_off = 0u;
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
    if (sync_mode) {
        flush_pending_cbs();
    } else if (fid == 0) {
        // init.smcl: drain once so all init heaps/images/uploads are 100% ready before Frame 1
        drain_all_gpu(DrainReason::InitBoundary);
    } else if (seen_mq) {
        // Multi-queue v4.1+: flush coalesced submits & pending uploads before submitting frame fence or reaping slots!
        if (coal_active) flush_coalesced_mq();
        flush_mq_uploads();
        const bool has_cross_frame_pending = (mq_reorderer.pending_count() > 0u || dag_tracker.unresolved_count() > 0u || !pending_v2_commits.empty());
        if (!device_lost && mq_present_fences[cur_slot] && !mq_present_inflight[cur_slot] && !has_cross_frame_pending) {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            VkResult sr = QueueSubmit(q_slots[0], 1, &si, mq_present_fences[cur_slot]);
            if (sr == VK_SUCCESS) { mq_present_inflight[cur_slot] = true; for (int _l = 0; _l < 3; ++_l) mq_present_lane_val[cur_slot][_l] = lane_done_val[_l]; mq_present_upload_val[cur_slot] = upload_sem_val; mq_present_rb_val[cur_slot] = tap_rb_sem_val; }
            else if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
        }
        const char* env_sync_frame = getenv("SMRAST_MQ_SYNC_FRAME");
        bool mq_sync_frame = (env_sync_frame != nullptr) ? (atoi(env_sync_frame) != 0) : (!seen_compiled_hint && !has_cross_frame_pending);
        if (mq_sync_frame && !has_cross_frame_pending) {
            stat_drain_frame++;
            retire_slot(cur_slot);
        } else {
            for (uint8_t l = 0; l < 5u; ++l) reap_mq_slot(l);
        }
    } else {
        // Normal legacy v4.0 single-queue frame: submit remaining CBs with this slot's fence;
        // default frame-end sync prevents v4.0 LOCKSTEP traces from clobbering UAB bindless descriptors of frame N-1.
        submit_current_batch(true);
        static bool sync_frame = (getenv("SMRAST_PIPE_SYNC_FRAME") == nullptr || atoi(getenv("SMRAST_PIPE_SYNC_FRAME")) != 0);
        if (sync_frame) { stat_drain_frame++; drain_all_gpu(DrainReason::FrameSlot); }
    }
    return c.ok;
}

} // namespace smrast::replay
