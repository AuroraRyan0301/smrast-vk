#pragma once

// ============================================================================
// ring_allocator.h — Lock-Free Monotonic Ring Allocator & Per-CB Slab
//
// Replaces raw modular `std::atomic<uint32_t>` cursors with 64-bit monotonic
// head/tail watermarks, wrap counters, peak in-flight tracking, and fail-closed
// overflow detection so huge frames can never silently overwrite in-flight GPU
// descriptors/UBOs without diagnostics or strict rejection.
// ============================================================================

#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>

namespace smrast::icd {

struct RingAllocResult {
    uint32_t offset   = 0u;    // slot index in [0, capacity)
    uint64_t ticket   = 0ull;  // monotonic head value after allocation
    bool     wrapped  = false; // true if ring wrapped or padded to index 0
    bool     overflow = false; // true if (head - retired_tail) > capacity or invalid count
};

struct MonotonicRing {
    const char*           name = "ring";
    uint32_t              capacity = 0u;
    uint32_t              pow2_mask = 0u; // non-zero iff capacity is power of 2
    bool                  strict = false;
    std::atomic<uint64_t> head{0ull};
    std::atomic<uint64_t> retired_tail{0ull};
    std::atomic<uint64_t> wrap_count{0ull};
    std::atomic<uint64_t> overflow_count{0ull};
    std::atomic<uint64_t> peak_in_flight{0ull};
    std::atomic<uint32_t> log_count{0u};

    MonotonicRing() = default;
    MonotonicRing(const MonotonicRing&) = delete;
    MonotonicRing& operator=(const MonotonicRing&) = delete;

    void init(const char* ring_name, uint32_t cap, bool strict_mode = false) noexcept;
    void reset() noexcept;

    // Allocates `count` slots. When `contiguous` is true, pads to 0 if the
    // requested range would cross `capacity` so [offset, offset + count) lies
    // strictly inside [0, capacity). Optional `reclaim_fn(reclaim_ctx)` is called
    // ONLY on the slow path when (head + count - retired_tail) > capacity.
    RingAllocResult alloc(uint32_t count, bool contiguous = true,
                          void (*reclaim_fn)(void*) = nullptr,
                          void* reclaim_ctx = nullptr) noexcept;

    uint32_t alloc_single(bool* out_overflow = nullptr,
                          void (*reclaim_fn)(void*) = nullptr,
                          void* reclaim_ctx = nullptr) noexcept {
        RingAllocResult r = alloc(1u, false, reclaim_fn, reclaim_ctx);
        if (out_overflow) *out_overflow = r.overflow;
        return r.offset;
    }

    // Advances retired_tail monotonically (never regresses).
    void retire_up_to(uint64_t new_tail) noexcept;

    // Marks every allocation up to current head as retired (e.g. DeviceWaitIdle).
    void retire_all() noexcept {
        retire_up_to(head.load(std::memory_order_acquire));
    }

    uint32_t mod_cap(uint64_t v) const noexcept {
        if (pow2_mask != 0u) return static_cast<uint32_t>(v & pow2_mask);
        return capacity ? static_cast<uint32_t>(v % capacity) : 0u;
    }

    uint64_t current_head() const noexcept { return head.load(std::memory_order_acquire); }
    uint64_t current_tail() const noexcept { return retired_tail.load(std::memory_order_acquire); }
    uint32_t current_offset() const noexcept { return mod_cap(head.load(std::memory_order_relaxed)); }
    uint64_t in_flight() const noexcept {
        const uint64_t h = current_head();
        const uint64_t t = current_tail();
        return (h >= t) ? (h - t) : 0ull;
    }
    bool has_overflowed() const noexcept {
        return overflow_count.load(std::memory_order_acquire) != 0ull;
    }
};

// Per-command-buffer slab sub-allocator backed by a MonotonicRing.
// Always reset() on Begin/End/ResetCommandBuffer so slabs never persist across
// CB reuse boundaries (prevents cross-frame stale-slot bugs like b7ba3e2).
struct CbRingSlab {
    static constexpr uint32_t kDefaultSlab = 64u;

    uint32_t cur = 0u;
    uint32_t end = 0u;
    uint32_t cb_allocated = 0u;
    uint64_t max_ticket = 0ull;
    bool     cb_overflow = false;

    void reset() noexcept {
        cur = 0u;
        end = 0u;
        cb_allocated = 0u;
        max_ticket = 0ull;
        cb_overflow = false;
    }

    uint32_t alloc_one(MonotonicRing& ring, uint32_t slab_size = kDefaultSlab,
                       void (*reclaim_fn)(void*) = nullptr,
                       void* reclaim_ctx = nullptr) noexcept {
        if (cur >= end) {
            const uint32_t want = (ring.capacity > 0u && slab_size > ring.capacity)
                                      ? ring.capacity
                                      : slab_size;
            if (want == 0u || ring.capacity == 0u) {
                cb_overflow = true;
                return 0u;
            }
            const RingAllocResult r = ring.alloc(want, true, reclaim_fn, reclaim_ctx);
            if (r.overflow) cb_overflow = true;
            if (r.ticket > max_ticket) max_ticket = r.ticket;
            cur = r.offset;
            end = r.offset + want;
        }
        const uint32_t slot = cur++;
        ++cb_allocated;
        if (ring.capacity > 0u && cb_allocated > ring.capacity) cb_overflow = true;
        return slot;
    }
};

// Externally synchronized monotonic cyclic index for internal descriptor pools.
struct LockedIndexRing {
    uint32_t capacity = 0u;
    uint64_t head = 0ull;

    void init(uint32_t cap) noexcept { capacity = cap; head = 0ull; }
    void reset() noexcept { head = 0ull; }
    uint32_t next() noexcept {
        if (capacity == 0u) return 0u;
        return static_cast<uint32_t>((head++) % capacity);
    }
};

// Snapshot of monotonic heads across the primary device-wide UBO/metadata rings.
struct RingWatermark {
    uint64_t draw = 0ull;
    uint64_t batch_meta = 0ull;
    uint64_t mega_meta = 0ull;
    uint64_t xfb_meta = 0ull;
    uint64_t copy_desc = 0ull;
    uint64_t rt_dispatch = 0ull;
};

// In-order retirement ledger supporting out-of-order queue/fence/timeline
// completions: an entry only advances the ring tail once all strictly earlier
// submissions have completed.
struct RingRetirementTracker {
    struct Entry {
        uint64_t      queue_key = 0ull; // opaque VkQueue/SmQueue handle
        uint64_t      fence_key = 0ull; // opaque VkFence (0 if none)
        uint64_t      sem_key   = 0ull; // opaque timeline VkSemaphore (0 if none)
        uint64_t      sem_val   = 0ull; // timeline signal value
        RingWatermark wm{};
        bool          done = false;
    };

    static constexpr size_t kMaxEntries = 4096u;
    std::mutex        mtx;
    std::deque<Entry> entries;

    void clear() {
        std::lock_guard<std::mutex> lk(mtx);
        entries.clear();
    }

    // Records a submission with its ring watermark snapshot.
    void record(uint64_t queue_key, uint64_t fence_key,
                uint64_t sem_key, uint64_t sem_val,
                const RingWatermark& wm);

    // Marks the submission carrying `fence_key` (and all earlier entries on the
    // same queue) complete, returning true + merged retired watermark if any
    // prefix of the queue drained.
    bool complete_fence(uint64_t fence_key, RingWatermark& out_wm);

    // Marks all submissions targeting `sem_key` with `sem_val <= completed_val`
    // (and earlier entries on the same queue) complete.
    bool complete_timeline(uint64_t sem_key, uint64_t completed_val, RingWatermark& out_wm);

    // Marks all submissions on `queue_key` complete (QueueWaitIdle).
    bool complete_queue(uint64_t queue_key, RingWatermark& out_wm);

    // Polls front uncompleted entries via callbacks (slow-path reclaim).
    // Callbacks return true if the fence/semaphore has completed.
    bool poll_and_drain(bool (*fence_done_fn)(void*, uint64_t fence_key),
                        bool (*sem_done_fn)(void*, uint64_t sem_key, uint64_t sem_val),
                        void* ctx, RingWatermark& out_wm);

    // Detaches a semaphore before vkDestroySemaphore so slow-path polling never touches a freed handle.
    void detach_semaphore(uint64_t sem_key);

    size_t pending_count() {
        std::lock_guard<std::mutex> lk(mtx);
        return entries.size();
    }

private:
    bool drain_prefix_locked(RingWatermark& out_wm);
    void mark_queue_prefix_locked(uint64_t queue_key, size_t up_to_idx);
};

} // namespace smrast::icd
