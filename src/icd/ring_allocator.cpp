#include "smrast/icd/ring_allocator.h"
#include <algorithm>
#include <cstdio>

namespace smrast::icd {

void MonotonicRing::init(const char* ring_name, uint32_t cap, bool strict_mode) noexcept {
    name = ring_name ? ring_name : "ring";
    capacity = cap;
    pow2_mask = (cap > 0u && (cap & (cap - 1u)) == 0u) ? (cap - 1u) : 0u;
    strict = strict_mode;
    reset();
}

void MonotonicRing::reset() noexcept {
    head.store(0ull, std::memory_order_release);
    retired_tail.store(0ull, std::memory_order_release);
    wrap_count.store(0ull, std::memory_order_relaxed);
    overflow_count.store(0ull, std::memory_order_relaxed);
    peak_in_flight.store(0ull, std::memory_order_relaxed);
    log_count.store(0u, std::memory_order_relaxed);
}

RingAllocResult MonotonicRing::alloc(uint32_t count, bool contiguous,
                                     void (*reclaim_fn)(void*),
                                     void* reclaim_ctx) noexcept {
    RingAllocResult res{};
    if (capacity == 0u || count > capacity) {
        res.overflow = true;
        res.ticket = head.load(std::memory_order_acquire);
        overflow_count.fetch_add(1ull, std::memory_order_acq_rel);
        const uint32_t lc = log_count.fetch_add(1u, std::memory_order_relaxed);
        if (lc < 8u || strict) {
            fprintf(stderr, "[SmRast] ERROR: Ring '%s' invalid alloc count=%u > cap=%u\n",
                    name, count, capacity);
        }
        return res;
    }
    if (count == 0u) {
        res.ticket = head.load(std::memory_order_acquire);
        res.offset = mod_cap(res.ticket);
        return res;
    }

    bool tried_reclaim = false;
    uint64_t cur = head.load(std::memory_order_relaxed);
    for (;;) {
        uint32_t off = mod_cap(cur);
        uint32_t pad = 0u;
        bool wrapped = false;
        if (contiguous && off + count > capacity) {
            pad = capacity - off;
            off = 0u;
            wrapped = true;
        } else if (!contiguous && off + count > capacity) {
            wrapped = true;
        }
        const uint64_t next = cur + pad + count;
        if (reclaim_fn && !tried_reclaim) {
            const uint64_t tail = retired_tail.load(std::memory_order_acquire);
            if (next > tail + capacity) {
                tried_reclaim = true;
                reclaim_fn(reclaim_ctx);
                cur = head.load(std::memory_order_relaxed);
                continue;
            }
        }
        if (head.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            if (wrapped) wrap_count.fetch_add(1ull, std::memory_order_relaxed);
            const uint64_t tail = retired_tail.load(std::memory_order_acquire);
            const uint64_t inf = (next >= tail) ? (next - tail) : 0ull;
            uint64_t prev_peak = peak_in_flight.load(std::memory_order_relaxed);
            while (inf > prev_peak &&
                   !peak_in_flight.compare_exchange_weak(prev_peak, inf,
                                                         std::memory_order_relaxed,
                                                         std::memory_order_relaxed)) {
            }
            res.offset = off;
            res.ticket = next;
            res.wrapped = wrapped;
            if (inf > capacity) {
                res.overflow = true;
                overflow_count.fetch_add(1ull, std::memory_order_acq_rel);
                const uint32_t lc = log_count.fetch_add(1u, std::memory_order_relaxed);
                if (lc < 8u || strict) {
                    fprintf(stderr,
                            "[SmRast] ERROR: Ring '%s' overflow: count=%u in_flight=%llu cap=%u "
                            "(head=%llu tail=%llu wraps=%llu strict=%d)\n",
                            name, count, (unsigned long long)inf, capacity,
                            (unsigned long long)next, (unsigned long long)tail,
                            (unsigned long long)wrap_count.load(std::memory_order_relaxed),
                            (int)strict);
                }
            }
            return res;
        }
    }
}

void MonotonicRing::retire_up_to(uint64_t new_tail) noexcept {
    uint64_t cur = retired_tail.load(std::memory_order_acquire);
    while (new_tail > cur &&
           !retired_tail.compare_exchange_weak(cur, new_tail,
                                               std::memory_order_release,
                                               std::memory_order_acquire)) {
    }
}

void RingRetirementTracker::record(uint64_t queue_key, uint64_t fence_key,
                                   uint64_t sem_key, uint64_t sem_val,
                                   const RingWatermark& wm) {
    if (queue_key == 0ull && fence_key == 0ull && sem_key == 0ull) return;
    std::lock_guard<std::mutex> lk(mtx);
    RingWatermark unused{};
    drain_prefix_locked(unused);
    // Coalesce consecutive unsignaled submits on the same queue so QueueWaitIdle
    // or a later signaled submit on that queue retires them without growing the deque.
    if (fence_key == 0ull && sem_key == 0ull) {
        for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
            if (!it->done && it->queue_key == queue_key) {
                if (it->fence_key == 0ull && it->sem_key == 0ull) {
                    it->wm.draw = std::max(it->wm.draw, wm.draw);
                    it->wm.batch_meta = std::max(it->wm.batch_meta, wm.batch_meta);
                    it->wm.mega_meta = std::max(it->wm.mega_meta, wm.mega_meta);
                    it->wm.xfb_meta = std::max(it->wm.xfb_meta, wm.xfb_meta);
                    it->wm.copy_desc = std::max(it->wm.copy_desc, wm.copy_desc);
                    it->wm.rt_dispatch = std::max(it->wm.rt_dispatch, wm.rt_dispatch);
                    return;
                }
                break;
            }
        }
    }
    if (entries.size() >= kMaxEntries) {
        // Coalesce onto the newest entry of the same queue, preserving conservative retirement.
        for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
            if (!it->done && it->queue_key == queue_key) {
                if (fence_key != 0ull || sem_key != 0ull) {
                    it->fence_key = fence_key;
                    it->sem_key = sem_key;
                    it->sem_val = sem_val;
                }
                it->wm.draw = std::max(it->wm.draw, wm.draw);
                it->wm.batch_meta = std::max(it->wm.batch_meta, wm.batch_meta);
                it->wm.mega_meta = std::max(it->wm.mega_meta, wm.mega_meta);
                it->wm.xfb_meta = std::max(it->wm.xfb_meta, wm.xfb_meta);
                it->wm.copy_desc = std::max(it->wm.copy_desc, wm.copy_desc);
                    it->wm.rt_dispatch = std::max(it->wm.rt_dispatch, wm.rt_dispatch);
                return;
            }
        }
        return;
    }
    entries.push_back(Entry{queue_key, fence_key, sem_key, sem_val, wm, false});
}

void RingRetirementTracker::mark_queue_prefix_locked(uint64_t queue_key, size_t up_to_idx) {
    for (size_t i = 0u; i <= up_to_idx && i < entries.size(); ++i) {
        if (entries[i].queue_key == queue_key) entries[i].done = true;
    }
}

bool RingRetirementTracker::drain_prefix_locked(RingWatermark& out_wm) {
    bool any = false;
    while (!entries.empty() && entries.front().done) {
        const auto& w = entries.front().wm;
        out_wm.draw = std::max(out_wm.draw, w.draw);
        out_wm.batch_meta = std::max(out_wm.batch_meta, w.batch_meta);
        out_wm.mega_meta = std::max(out_wm.mega_meta, w.mega_meta);
        out_wm.xfb_meta = std::max(out_wm.xfb_meta, w.xfb_meta);
        out_wm.copy_desc = std::max(out_wm.copy_desc, w.copy_desc);
        out_wm.rt_dispatch = std::max(out_wm.rt_dispatch, w.rt_dispatch);
        entries.pop_front();
        any = true;
    }
    return any;
}

bool RingRetirementTracker::complete_fence(uint64_t fence_key, RingWatermark& out_wm) {
    if (fence_key == 0ull) return false;
    std::lock_guard<std::mutex> lk(mtx);
    bool matched = false;
    for (size_t i = 0u; i < entries.size(); ++i) {
        if (entries[i].fence_key == fence_key && !entries[i].done) {
            mark_queue_prefix_locked(entries[i].queue_key, i);
            matched = true;
        }
    }
    return matched ? drain_prefix_locked(out_wm) : false;
}

bool RingRetirementTracker::complete_timeline(uint64_t sem_key, uint64_t completed_val, RingWatermark& out_wm) {
    if (sem_key == 0ull) return false;
    std::lock_guard<std::mutex> lk(mtx);
    bool matched = false;
    for (size_t i = 0u; i < entries.size(); ++i) {
        if (entries[i].sem_key == sem_key && !entries[i].done && entries[i].sem_val <= completed_val) {
            mark_queue_prefix_locked(entries[i].queue_key, i);
            matched = true;
        }
    }
    return matched ? drain_prefix_locked(out_wm) : false;
}

bool RingRetirementTracker::complete_queue(uint64_t queue_key, RingWatermark& out_wm) {
    if (queue_key == 0ull) return false;
    std::lock_guard<std::mutex> lk(mtx);
    bool matched = false;
    for (size_t i = 0u; i < entries.size(); ++i) {
        if (entries[i].queue_key == queue_key && !entries[i].done) {
            entries[i].done = true;
            matched = true;
        }
    }
    return matched ? drain_prefix_locked(out_wm) : false;
}

bool RingRetirementTracker::poll_and_drain(bool (*fence_done_fn)(void*, uint64_t),
                                           bool (*sem_done_fn)(void*, uint64_t, uint64_t),
                                           void* ctx, RingWatermark& out_wm) {
    std::unique_lock<std::mutex> lk(mtx, std::try_to_lock);
    if (!lk.owns_lock() || entries.empty()) return false;
    const uint64_t front_q = entries.front().queue_key;
    size_t probed = 0u;
    for (size_t i = 0u; i < entries.size() && probed < 64u; ++i) {
        auto& e = entries[i];
        if (e.done) continue;
        if (e.fence_key == 0ull && e.sem_key == 0ull) continue;
        ++probed;
        bool finished = false;
        if (e.fence_key != 0ull && fence_done_fn) finished = fence_done_fn(ctx, e.fence_key);
        if (!finished && e.sem_key != 0ull && sem_done_fn) finished = sem_done_fn(ctx, e.sem_key, e.sem_val);
        if (finished) {
            mark_queue_prefix_locked(e.queue_key, i);
        } else if (e.queue_key == front_q && !entries.front().done) {
            break; // front queue has an uncompleted signaled entry; later entries cannot unblock front
        }
    }
    return drain_prefix_locked(out_wm);
}

void RingRetirementTracker::detach_semaphore(uint64_t sem_key) {
    if (sem_key == 0ull) return;
    std::lock_guard<std::mutex> lk(mtx);
    for (auto& e : entries) {
        if (e.sem_key == sem_key) e.sem_key = 0ull;
    }
}

} // namespace smrast::icd
