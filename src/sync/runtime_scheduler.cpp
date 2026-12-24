#include "smrast/sync/runtime_scheduler.h"

#include <algorithm>
#include <cstdio>

namespace smrast::sync {

// ===========================================================================
// 1. IncrementalDagTracker
// ===========================================================================
void IncrementalDagTracker::reset() {
    for (uint32_t l = 0; l < kMaxLanes; ++l) {
        lane_resolved_[l] = 0ull;
        lane_queue_[l].clear();
    }
    pool_.clear();
    ready_.clear();
    tl_val_.clear();
    bin_tok_.clear();
    tl_waiters_.clear();
    bin_waiters_.clear();
    unresolved_count_ = 0;
}

void IncrementalDagTracker::on_create_semaphore(uint64_t sem_id, bool is_timeline, uint64_t initial_val) {
    if (is_timeline) {
        tl_val_[sem_id] = initial_val;
    } else {
        bin_tok_[sem_id] = 0u;
    }
}

void IncrementalDagTracker::on_host_signal(uint64_t sem_id, uint64_t value) {
    publish_signal(sem_id, true, value);
    drain_ready();
}

void IncrementalDagTracker::on_binary_signal(uint64_t sem_id) {
    publish_signal(sem_id, false, 0ull);
    drain_ready();
}

void IncrementalDagTracker::on_binary_consume(uint64_t sem_id) {
    auto it = bin_tok_.find(sem_id);
    if (it != bin_tok_.end() && it->second > 0u) it->second--;
}

void IncrementalDagTracker::on_submit(uint8_t lane,
                                      uint64_t lane_val,
                                      const std::vector<SmClSemOpV2>& waits,
                                      const std::vector<SmClSemOpV2>& sigs) {
    if (lane >= kMaxLanes) lane = 0u;
    const uint64_t idx = pool_.size();
    Node n{};
    n.lane = lane;
    n.lane_val = lane_val;
    n.waits = waits;
    n.sigs = sigs;
    pool_.push_back(std::move(n));
    lane_queue_[lane].push_back(idx);
    unresolved_count_++;
    if (lane_queue_[lane].size() == 1u) {
        arm_lane_head(lane);
        drain_ready();
    }
}

void IncrementalDagTracker::arm_lane_head(uint8_t lane) {
    if (lane_queue_[lane].empty()) return;
    const uint64_t idx = lane_queue_[lane].front();
    Node& n = pool_[idx];
    if (n.resolved || n.armed) return;
    n.armed = true;
    uint32_t rem = 0u;
    for (const auto& w : n.waits) {
        if (w.is_timeline) {
            auto it = tl_val_.find(w.sem_id);
            const uint64_t cur = (it != tl_val_.end()) ? it->second : 0ull;
            if (cur < w.value) {
                rem++;
                tl_waiters_[w.sem_id].push({w.value, idx});
            }
        } else {
            auto it = bin_tok_.find(w.sem_id);
            const uint32_t tok = (it != bin_tok_.end()) ? it->second : 0u;
            if (tok == 0u) {
                rem++;
                bin_waiters_[w.sem_id].push_back(idx);
            }
        }
    }
    n.unsatisfied = rem;
    if (rem == 0u) ready_.push_back(idx);
}

void IncrementalDagTracker::publish_signal(uint64_t sem_id, bool is_timeline, uint64_t value) {
    if (is_timeline) {
        auto& cur = tl_val_[sem_id];
        if (value <= cur) return;
        cur = value;
        auto wit = tl_waiters_.find(sem_id);
        if (wit != tl_waiters_.end()) {
            auto& pq = wit->second;
            while (!pq.empty() && pq.top().req_val <= cur) {
                const uint64_t widx = pq.top().node_idx;
                pq.pop();
                Node& wn = pool_[widx];
                if (!wn.resolved && wn.unsatisfied > 0u) {
                    if (--wn.unsatisfied == 0u) ready_.push_back(widx);
                }
            }
        }
    } else {
        bin_tok_[sem_id]++;
        auto wit = bin_waiters_.find(sem_id);
        if (wit != bin_waiters_.end() && !wit->second.empty()) {
            std::vector<uint64_t> woken;
            woken.swap(wit->second);
            for (uint64_t widx : woken) {
                Node& wn = pool_[widx];
                if (!wn.resolved && wn.unsatisfied > 0u) {
                    if (--wn.unsatisfied == 0u) ready_.push_back(widx);
                }
            }
        }
    }
}

void IncrementalDagTracker::drain_ready() {
    while (!ready_.empty()) {
        const uint64_t idx = ready_.front();
        ready_.pop_front();
        Node& n = pool_[idx];
        if (n.resolved) continue;
        // Re-verify binary tokens at consumption time (one-shot semantics)
        bool bin_short = false;
        for (const auto& w : n.waits) {
            if (!w.is_timeline && bin_tok_[w.sem_id] == 0u) { bin_short = true; break; }
        }
        if (bin_short) {
            n.armed = false;
            arm_lane_head(n.lane);
            continue;
        }
        for (const auto& w : n.waits) {
            if (!w.is_timeline && bin_tok_[w.sem_id] > 0u) bin_tok_[w.sem_id]--;
        }
        n.resolved = true;
        if (n.lane_val > lane_resolved_[n.lane]) lane_resolved_[n.lane] = n.lane_val;
        if (!lane_queue_[n.lane].empty() && lane_queue_[n.lane].front() == idx) {
            lane_queue_[n.lane].pop_front();
        }
        if (unresolved_count_ > 0u) unresolved_count_--;
        const auto sigs_copy = n.sigs;
        const uint8_t done_lane = n.lane;
        // Clear vectors on resolved node to bound memory
        n.waits.clear();
        n.sigs.clear();
        for (const auto& sg : sigs_copy) {
            publish_signal(sg.sem_id, sg.is_timeline != 0u, sg.value);
        }
        arm_lane_head(done_lane);
    }
    // Compact pool when completely drained to avoid unbounded growth over 100k+ submits
    if (unresolved_count_ == 0u && pool_.size() > 4096u) {
        pool_.clear();
        tl_waiters_.clear();
        bin_waiters_.clear();
    }
}

// ===========================================================================
// 2. PendingMqReorderQueue
// ===========================================================================
void PendingMqReorderQueue::reset() {
    submitted_tl_.clear();
    submitted_bin_.clear();
    tl_waiters_.clear();
    bin_waiters_.clear();
    for (int l = 0; l < 3; ++l) lane_pending_[l].clear();
    entries_.clear();
    while (!ready_heap_.empty()) ready_heap_.pop();
    pending_count_ = 0;
    next_seq_ = 1;
    stat_reordered_ = 0;
}

void PendingMqReorderQueue::on_create_semaphore(uint64_t sem_id, bool is_timeline, uint64_t initial_val) {
    if (is_timeline) submitted_tl_[sem_id] = initial_val;
    else submitted_bin_[sem_id] = 0u;
}

uint32_t PendingMqReorderQueue::binary_token_count(uint64_t sem_id) const noexcept {
    auto it = submitted_bin_.find(sem_id);
    return (it != submitted_bin_.end()) ? it->second : 0u;
}

void PendingMqReorderQueue::set_binary_tokens(uint64_t sem_id, uint32_t tokens) {
    submitted_bin_[sem_id] = tokens;
}

bool PendingMqReorderQueue::waits_satisfied_now(const std::vector<SmClSemOpV2>& waits) const {
    for (const auto& w : waits) {
        if (w.is_timeline) {
            auto it = submitted_tl_.find(w.sem_id);
            const uint64_t cur = (it != submitted_tl_.end()) ? it->second : 0ull;
            if (cur < w.value) return false;
        } else {
            auto it = submitted_bin_.find(w.sem_id);
            if (it == submitted_bin_.end() || it->second == 0u) return false;
        }
    }
    return true;
}

void PendingMqReorderQueue::on_host_signal(uint64_t sem_id, uint64_t value, std::vector<BufferedMqSubmit>& out_ready) {
    SmClSemOpV2 op{sem_id, value, 0ull, 1u};
    apply_signals_and_wake({op}, out_ready);
}

void PendingMqReorderQueue::enqueue_or_dispatch(BufferedMqSubmit&& sub, std::vector<BufferedMqSubmit>& out_ready) {
    const uint8_t lane = (sub.qslot < 3u) ? sub.qslot : 0u;
    if (sub.capture_seq == 0ull) sub.capture_seq = next_seq_++;

    // Fast path: 0 pending items on this lane and all waits already satisfied -> dispatch immediately with 0 buffering!
    if (lane_pending_[lane].empty() && waits_satisfied_now(sub.waits)) {
        for (const auto& w : sub.waits) {
            if (!w.is_timeline && submitted_bin_[w.sem_id] > 0u) submitted_bin_[w.sem_id]--;
        }
        auto sigs_copy = sub.sigs;
        out_ready.push_back(std::move(sub));
        apply_signals_and_wake(sigs_copy, out_ready);
        return;
    }

    // Slow path: buffer until future producer satisfies wait (preserves strict per-lane FIFO!)
    stat_reordered_++;
    const uint64_t idx = entries_.size();
    Entry e{};
    e.sub = std::move(sub);
    entries_.push_back(std::move(e));
    lane_pending_[lane].push_back(idx);
    pending_count_++;
    if (lane_pending_[lane].size() == 1u) {
        arm_lane_head(lane, out_ready);
        drain_ready(out_ready);
    }
}

void PendingMqReorderQueue::arm_lane_head(uint8_t lane, std::vector<BufferedMqSubmit>&) {
    if (lane_pending_[lane].empty()) return;
    const uint64_t idx = lane_pending_[lane].front();
    Entry& e = entries_[idx];
    if (e.dispatched || e.armed) return;
    e.armed = true;
    uint32_t rem = 0u;
    for (const auto& w : e.sub.waits) {
        if (w.is_timeline) {
            auto it = submitted_tl_.find(w.sem_id);
            const uint64_t cur = (it != submitted_tl_.end()) ? it->second : 0ull;
            if (cur < w.value) {
                rem++;
                tl_waiters_[w.sem_id].push({w.value, idx});
            }
        } else {
            auto it = submitted_bin_.find(w.sem_id);
            const uint32_t tok = (it != submitted_bin_.end()) ? it->second : 0u;
            if (tok == 0u) {
                rem++;
                bin_waiters_[w.sem_id].push_back(idx);
            }
        }
    }
    e.unsatisfied = rem;
    if (rem == 0u) ready_heap_.push(idx);
}

void PendingMqReorderQueue::apply_signals_and_wake(const std::vector<SmClSemOpV2>& sigs,
                                                   std::vector<BufferedMqSubmit>& out_ready) {
    for (const auto& sg : sigs) {
        if (sg.is_timeline) {
            auto& cur = submitted_tl_[sg.sem_id];
            if (sg.value > cur) {
                cur = sg.value;
                auto wit = tl_waiters_.find(sg.sem_id);
                if (wit != tl_waiters_.end()) {
                    auto& pq = wit->second;
                    while (!pq.empty() && pq.top().req_val <= cur) {
                        const uint64_t eidx = pq.top().entry_idx;
                        pq.pop();
                        Entry& en = entries_[eidx];
                        if (!en.dispatched && en.unsatisfied > 0u) {
                            if (--en.unsatisfied == 0u) ready_heap_.push(eidx);
                        }
                    }
                }
            }
        } else {
            submitted_bin_[sg.sem_id]++;
            auto wit = bin_waiters_.find(sg.sem_id);
            if (wit != bin_waiters_.end() && !wit->second.empty()) {
                std::vector<uint64_t> woken;
                woken.swap(wit->second);
                for (uint64_t eidx : woken) {
                    Entry& en = entries_[eidx];
                    if (!en.dispatched && en.unsatisfied > 0u) {
                        if (--en.unsatisfied == 0u) ready_heap_.push(eidx);
                    }
                }
            }
        }
    }
    drain_ready(out_ready);
}

void PendingMqReorderQueue::drain_ready(std::vector<BufferedMqSubmit>& out_ready) {
    while (!ready_heap_.empty()) {
        const uint64_t idx = ready_heap_.top();
        ready_heap_.pop();
        Entry& e = entries_[idx];
        if (e.dispatched) continue;
        const uint8_t lane = (e.sub.qslot < 3u) ? e.sub.qslot : 0u;
        bool bin_short = false;
        for (const auto& w : e.sub.waits) {
            if (!w.is_timeline && submitted_bin_[w.sem_id] == 0u) { bin_short = true; break; }
        }
        if (bin_short) {
            e.armed = false;
            arm_lane_head(lane, out_ready);
            continue;
        }
        for (const auto& w : e.sub.waits) {
            if (!w.is_timeline && submitted_bin_[w.sem_id] > 0u) submitted_bin_[w.sem_id]--;
        }
        e.dispatched = true;
        if (!lane_pending_[lane].empty() && lane_pending_[lane].front() == idx) {
            lane_pending_[lane].pop_front();
        }
        if (pending_count_ > 0u) pending_count_--;
        auto sigs_copy = e.sub.sigs;
        out_ready.push_back(std::move(e.sub));
        arm_lane_head(lane, out_ready);
        apply_signals_and_wake(sigs_copy, out_ready);
    }
    if (pending_count_ == 0u && entries_.size() > 1024u) {
        entries_.clear();
        tl_waiters_.clear();
        bin_waiters_.clear();
    }
}

std::vector<std::string> PendingMqReorderQueue::diagnose_stuck() const {
    std::vector<std::string> out;
    for (int l = 0; l < 3; ++l) {
        if (lane_pending_[l].empty()) continue;
        const Entry& e = entries_[lane_pending_[l].front()];
        char buf[256];
        for (const auto& w : e.sub.waits) {
            if (w.is_timeline) {
                auto it = submitted_tl_.find(w.sem_id);
                const uint64_t cur = (it != submitted_tl_.end()) ? it->second : 0ull;
                if (cur < w.value) {
                    std::snprintf(buf, sizeof(buf),
                                  "lane=%d frame=%llu seq=%llu stuck on timeline sem=0x%llx wait=%llu cur=%llu",
                                  l, (unsigned long long)e.sub.frame_id, (unsigned long long)e.sub.capture_seq,
                                  (unsigned long long)w.sem_id, (unsigned long long)w.value, (unsigned long long)cur);
                    out.emplace_back(buf);
                }
            } else {
                auto it = submitted_bin_.find(w.sem_id);
                const uint32_t tok = (it != submitted_bin_.end()) ? it->second : 0u;
                if (tok == 0u) {
                    std::snprintf(buf, sizeof(buf),
                                  "lane=%d frame=%llu seq=%llu stuck on binary sem=0x%llx (unsignaled)",
                                  l, (unsigned long long)e.sub.frame_id, (unsigned long long)e.sub.capture_seq,
                                  (unsigned long long)w.sem_id);
                    out.emplace_back(buf);
                }
            }
        }
    }
    return out;
}

// ===========================================================================
// 3. IntervalHazardTracker
// ===========================================================================
void IntervalHazardTracker::clear() {
    mem_reads_.clear();
    opaque_lane_seq_[0] = opaque_lane_seq_[1] = opaque_lane_seq_[2] = 0ull;
}

void IntervalHazardTracker::record_read(uint64_t mem_id, uint64_t off, uint64_t len, uint8_t lane, uint64_t lane_seq) {
    if (len == 0ull || lane >= 3u || lane_seq == 0ull) return;
    if (len > UINT64_MAX - off) return;
    const uint64_t new_lo = off;
    const uint64_t new_hi = off + len;
    auto& m = mem_reads_[mem_id];
    uint64_t merged_lo = new_lo;
    uint64_t merged_hi = new_hi;
    uint64_t merged_seq[3] = {0ull, 0ull, 0ull};
    merged_seq[lane] = lane_seq;

    auto it = m.lower_bound(new_lo);
    if (it != m.begin()) {
        auto prev = std::prev(it);
        if (prev->second.hi >= new_lo) it = prev;
    }
    while (it != m.end() && it->first <= merged_hi) {
        if (it->first < merged_lo) merged_lo = it->first;
        if (it->second.hi > merged_hi) merged_hi = it->second.hi;
        for (int l = 0; l < 3; ++l) {
            if (it->second.lane_seq[l] > merged_seq[l]) merged_seq[l] = it->second.lane_seq[l];
        }
        it = m.erase(it);
    }
    ReadIv r{};
    r.hi = merged_hi;
    for (int l = 0; l < 3; ++l) r.lane_seq[l] = merged_seq[l];
    m.emplace(merged_lo, r);
}

void IntervalHazardTracker::record_opaque_read(uint8_t lane, uint64_t lane_seq) {
    if (lane < 3u && lane_seq > opaque_lane_seq_[lane]) {
        opaque_lane_seq_[lane] = lane_seq;
    }
}

void IntervalHazardTracker::query_war(const std::vector<MemSpan>& spans, uint64_t out_lane_seq[3]) const {
    for (int l = 0; l < 3; ++l) out_lane_seq[l] = opaque_lane_seq_[l];
    for (const auto& sp : spans) {
        if (sp.len == 0ull || sp.len > UINT64_MAX - sp.off) continue;
        auto mit = mem_reads_.find(sp.mem_id);
        if (mit == mem_reads_.end() || mit->second.empty()) continue;
        const auto& m = mit->second;
        const uint64_t slo = sp.off;
        const uint64_t shi = sp.off + sp.len;
        auto it = m.lower_bound(slo);
        if (it != m.begin()) {
            auto prev = std::prev(it);
            if (prev->second.hi > slo) it = prev;
        }
        for (; it != m.end() && it->first < shi; ++it) {
            if (it->second.hi > slo) {
                for (int l = 0; l < 3; ++l) {
                    if (it->second.lane_seq[l] > out_lane_seq[l]) out_lane_seq[l] = it->second.lane_seq[l];
                }
            }
        }
    }
}

void IntervalHazardTracker::retire_completed(const uint64_t completed_lane_seq[3]) {
    for (int l = 0; l < 3; ++l) {
        if (opaque_lane_seq_[l] <= completed_lane_seq[l]) opaque_lane_seq_[l] = 0ull;
    }
    for (auto mit = mem_reads_.begin(); mit != mem_reads_.end(); ) {
        auto& m = mit->second;
        for (auto it = m.begin(); it != m.end(); ) {
            bool any_live = false;
            for (int l = 0; l < 3; ++l) {
                if (it->second.lane_seq[l] <= completed_lane_seq[l]) it->second.lane_seq[l] = 0ull;
                else any_live = true;
            }
            if (!any_live) it = m.erase(it);
            else ++it;
        }
        if (m.empty()) mit = mem_reads_.erase(mit);
        else ++mit;
    }
}

} // namespace smrast::sync
