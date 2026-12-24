#pragma once
// Runtime Multi-Queue Scheduler Components (P0-06 / P0-07 / P2-02):
//   1. IncrementalDagTracker: O(log N) min-heap wakeup per timeline semaphore + binary one-shot tokens
//      (replaces O(N^2) unresolved_dag linear scan in smrast_replay).
//   2. PendingMqReorderQueue: True cross-frame wait-before-signal dynamic reorderer.
//      Buffers MQ submits waiting on future-frame producers and drains them in deterministic FIFO
//      order the instant their producers arrive (0 Vulkan dependency, unit-tested GPU-free).
//   3. IntervalHazardTracker: Per-memory interval WAR tracker (mem_id, [off, end)) -> exact lane tickets.

#include "smrast_calllog.h"

#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>

namespace smrast::sync {

// ---------------------------------------------------------------------------
// 1. Incremental O(log N) Runtime DAG Tracker
// ---------------------------------------------------------------------------
class IncrementalDagTracker {
public:
    static constexpr uint32_t kMaxLanes = 3u;

    void reset();
    void on_create_semaphore(uint64_t sem_id, bool is_timeline, uint64_t initial_val);
    void on_host_signal(uint64_t sem_id, uint64_t value);
    void on_binary_signal(uint64_t sem_id);
    void on_binary_consume(uint64_t sem_id);

    // Record a submitted batch on `lane` with monotonic `lane_val` (1-based) and advance resolved frontier.
    void on_submit(uint8_t lane,
                   uint64_t lane_val,
                   const std::vector<SmClSemOpV2>& waits,
                   const std::vector<SmClSemOpV2>& sigs);

    uint64_t lane_resolved(uint8_t lane) const noexcept {
        return (lane < kMaxLanes) ? lane_resolved_[lane] : 0ull;
    }
    size_t unresolved_count() const noexcept { return unresolved_count_; }

private:
    struct Node {
        uint8_t lane = 0;
        uint64_t lane_val = 0;
        uint32_t unsatisfied = 0;
        bool resolved = false;
        bool armed = false;
        std::vector<SmClSemOpV2> waits;
        std::vector<SmClSemOpV2> sigs;
    };

    struct TlWaiter {
        uint64_t req_val = 0;
        uint64_t node_idx = 0;
        bool operator>(const TlWaiter& o) const noexcept { return req_val > o.req_val; }
    };
    using TlMinHeap = std::priority_queue<TlWaiter, std::vector<TlWaiter>, std::greater<TlWaiter>>;

    void arm_lane_head(uint8_t lane);
    void drain_ready();
    void publish_signal(uint64_t sem_id, bool is_timeline, uint64_t value);

    uint64_t lane_resolved_[kMaxLanes]{};
    std::deque<uint64_t> lane_queue_[kMaxLanes];
    std::vector<Node> pool_;
    std::deque<uint64_t> ready_;
    std::unordered_map<uint64_t, uint64_t> tl_val_;
    std::unordered_map<uint64_t, uint32_t> bin_tok_;
    std::unordered_map<uint64_t, TlMinHeap> tl_waiters_;
    std::unordered_map<uint64_t, std::vector<uint64_t>> bin_waiters_;
    size_t unresolved_count_ = 0;
};

// ---------------------------------------------------------------------------
// 2. Dynamic Cross-Frame Wait-Before-Signal Reorderer
// ---------------------------------------------------------------------------
struct BufferedMqSubmit {
    uint64_t capture_seq = 0;
    uint64_t frame_id = 0;
    uint8_t  qslot = 0;
    std::vector<SmClSemOpV2> waits;
    std::vector<SmClSemOpV2> sigs;
    std::vector<std::shared_ptr<const std::vector<uint8_t>>> cb_blobs;
};

class PendingMqReorderQueue {
public:
    void reset();
    void on_create_semaphore(uint64_t sem_id, bool is_timeline, uint64_t initial_val);

    // Notify host signal; appends any newly unblocked buffered submits in deterministic capture order.
    void on_host_signal(uint64_t sem_id, uint64_t value, std::vector<BufferedMqSubmit>& out_ready);

    // Enqueue a submit. If its lane has no earlier blocked submit AND all its waits are satisfied by
    // already-submitted signals, it is returned immediately in `out_ready` (0 buffering overhead!).
    // Otherwise it is buffered until future-frame producer signals satisfy it.
    uint32_t binary_token_count(uint64_t sem_id) const noexcept;
    void set_binary_tokens(uint64_t sem_id, uint32_t tokens);
    void enqueue_or_dispatch(BufferedMqSubmit&& sub, std::vector<BufferedMqSubmit>& out_ready);

    size_t pending_count() const noexcept { return pending_count_; }
    uint64_t reordered_count() const noexcept { return stat_reordered_; }

    // Diagnose any still-blocked submits at trace EOF (fail-closed MissingProducer / Cycle report).
    std::vector<std::string> diagnose_stuck() const;

private:
    struct Entry {
        BufferedMqSubmit sub;
        uint32_t unsatisfied = 0;
        bool dispatched = false;
        bool armed = false;
    };

    struct TlWaiter {
        uint64_t req_val = 0;
        uint64_t entry_idx = 0;
        bool operator>(const TlWaiter& o) const noexcept { return req_val > o.req_val; }
    };
    using TlMinHeap = std::priority_queue<TlWaiter, std::vector<TlWaiter>, std::greater<TlWaiter>>;

    bool waits_satisfied_now(const std::vector<SmClSemOpV2>& waits) const;
    void apply_signals_and_wake(const std::vector<SmClSemOpV2>& sigs,
                                std::vector<BufferedMqSubmit>& out_ready);
    void arm_lane_head(uint8_t lane, std::vector<BufferedMqSubmit>& out_ready);
    void drain_ready(std::vector<BufferedMqSubmit>& out_ready);

    std::unordered_map<uint64_t, uint64_t> submitted_tl_;
    std::unordered_map<uint64_t, uint32_t> submitted_bin_;
    std::unordered_map<uint64_t, TlMinHeap> tl_waiters_;
    std::unordered_map<uint64_t, std::vector<uint64_t>> bin_waiters_;
    std::deque<uint64_t> lane_pending_[3];
    std::vector<Entry> entries_;
    std::priority_queue<uint64_t, std::vector<uint64_t>, std::greater<uint64_t>> ready_heap_;
    size_t pending_count_ = 0;
    uint64_t next_seq_ = 1;
    uint64_t stat_reordered_ = 0;
};

// ---------------------------------------------------------------------------
// 3. Per-Memory Interval WAR Hazard Tracker (P0-06 / P2-02)
// ---------------------------------------------------------------------------
class IntervalHazardTracker {
public:
    struct MemSpan {
        uint64_t mem_id = 0;
        uint64_t off = 0;
        uint64_t len = 0;
    };

    void clear();

    // Record that `lane` at `lane_seq` reads `[off, off + len)` of `mem_id`.
    void record_read(uint64_t mem_id, uint64_t off, uint64_t len, uint8_t lane, uint64_t lane_seq);

    // Record an opaque (BDA / indirect) read by `lane` at `lane_seq` (conservatively covers all memory).
    void record_opaque_read(uint8_t lane, uint64_t lane_seq);

    // Query exact minimum required completion sequence per lane [0..2] before writing `spans`.
    void query_war(const std::vector<MemSpan>& spans, uint64_t out_lane_seq[3]) const;

    // Retire all intervals older than or equal to completed_lane_seq[0..2].
    void retire_completed(const uint64_t completed_lane_seq[3]);

private:
    struct ReadIv {
        uint64_t hi = 0;
        uint64_t lane_seq[3]{};
    };
    // Disjoint sorted intervals keyed by `lo` (O(log K) insert, merge & query; P2-02)
    std::unordered_map<uint64_t, std::map<uint64_t, ReadIv>> mem_reads_;
    uint64_t opaque_lane_seq_[3]{};
};

} // namespace smrast::sync
