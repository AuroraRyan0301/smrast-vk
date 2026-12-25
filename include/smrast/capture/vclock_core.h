#pragma once
// Deterministic Virtual QPC Clock Core with Intra-Frame Spin-Wait Unblocking.
// Shared between libsmrast_vclock.so (src/smrast_vclock_audio.cpp) and tests/test_unit.cpp.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>

namespace smrast::capture {

struct VClockConfig {
    uint32_t vfps = 0u;
    uint64_t lock_start_frame = 1ull;
    uint64_t stall_unlock_ns = 3000ull * 1000000ull;    // SMRAST_VCLOCK_STALL_MS (default 3000 ms)
    uint64_t spin_unblock_ns = 2ull * 1000000ull;       // SMRAST_VCLOCK_SPIN_UNBLOCK_MS (default 2 ms; 0 = off)
    uint32_t spin_qpc_thresh = 8192u;                   // SMRAST_VCLOCK_SPIN_QPC_THRESH (per-thread calls/frame; 0 = off)
    uint64_t spin_step_ns    = 100000ull;               // SMRAST_VCLOCK_SPIN_STEP_US * 1000 (default 100 us per 64 spin calls)
};

class VClockCore {
public:
    static constexpr uint64_t kMaxBaseBumpNs = 20000ull; // 20 us normal intra-frame monotonic bump

    void configure(const VClockConfig& cfg) {
        std::lock_guard<std::mutex> lk(mtx_);
        cfg_ = cfg;
    }

    const VClockConfig& config() const noexcept { return cfg_; }

    bool is_locked() const noexcept {
        return atomic_locked_.load(std::memory_order_acquire);
    }

    bool is_snapshot_paused() const noexcept {
        return snapshot_paused_.load(std::memory_order_acquire);
    }

    // Pause spin-unblock & stall-unlock accumulation during mid-session snapshot export (2-5s),
    // and reset real-clock anchor on unpause so the first post-snapshot frame starts with 0 stall time.
    template <typename RealNowFn>
    void set_snapshot_paused(bool paused, RealNowFn&& real_now_ns) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (paused) {
            snapshot_paused_.store(true, std::memory_order_release);
        } else {
            const uint64_t rnow = real_now_ns();
            last_present_real_ = rnow;
            last_real_ns_ = rnow;
            atomic_last_present_real_.store(rnow, std::memory_order_release);
            // Advance frame_seq by 2 (even -> odd -> even) so per-thread tl_burst resets cleanly.
            atomic_frame_seq_.fetch_add(1ull, std::memory_order_acq_rel);
            atomic_frame_seq_.fetch_add(1ull, std::memory_order_release);
            snapshot_paused_.store(false, std::memory_order_release);
        }
    }

    uint64_t locked_frame() const noexcept { return locked_frame_.load(std::memory_order_relaxed); }
    uint64_t stall_unlock_count() const noexcept { return stall_unlock_count_.load(std::memory_order_relaxed); }
    uint64_t spin_unblock_count() const noexcept { return spin_unblock_count_.load(std::memory_order_relaxed); }
    uint64_t qpc_intercepts() const noexcept {
        return qpc_intercepts_locked_ + atomic_qpc_cnt_.load(std::memory_order_relaxed);
    }
    uint64_t rt_intercepts() const noexcept {
        return rt_intercepts_locked_ + atomic_rt_cnt_.load(std::memory_order_relaxed);
    }

    // Query virtual monotonic or realtime clock (lock-free fast path while locked).
    // RealNowFn: uint64_t() returning real CLOCK_MONOTONIC ns.
    // RtNowFn:   uint64_t() returning real CLOCK_REALTIME ns (only called once at init).
    // OnUnlockFn: void(uint64_t stall_count, uint64_t elapsed_ns, uint64_t locked_f) optional callback on STALL_UNLOCK.
    // OnKusdFn:   void(uint64_t vns) optional callback when virtual time advances >= 1 ms (FREE or spin-unblock).
    template <typename RealNowFn, typename RtNowFn, typename OnUnlockFn, typename OnKusdFn>
    uint64_t query_ns(bool is_rt, RealNowFn&& real_now_ns, RtNowFn&& real_rt_ns,
                      OnUnlockFn&& on_stall_unlock, OnKusdFn&& on_kusd_update) {
        if (atomic_locked_.load(std::memory_order_acquire)) {
            uint32_t intra = atomic_intra_qpc_.fetch_add(1u, std::memory_order_relaxed);

            // Track per-thread intra-frame QPC burst to catch tight RHI/swapchain spin loops
            // (`while (QPC() - t0 < target_ms) {}`) in <1-3 ms instead of waiting for STALL_UNLOCK!
            uint64_t seq1 = atomic_frame_seq_.load(std::memory_order_acquire);
            while (seq1 & 1ull) {
                cpu_pause();
                seq1 = atomic_frame_seq_.load(std::memory_order_acquire);
            }

            thread_local const VClockCore* tl_owner = nullptr;
            thread_local uint64_t tl_seq = 0ull;
            thread_local uint32_t tl_burst = 0u;
            if (tl_owner != this || tl_seq != seq1) {
                tl_owner = this;
                tl_seq = seq1;
                tl_burst = 0u;
            }
            const bool snap_paused = snapshot_paused_.load(std::memory_order_acquire);
            const uint32_t burst = snap_paused ? 0u : ++tl_burst;

            // 1. Tight-spin detector: >spin_qpc_thresh QPC calls on one thread in one frame without Present
            if (!snap_paused && cfg_.spin_qpc_thresh > 0u && burst >= cfg_.spin_qpc_thresh && ((burst & 63u) == 0u)) {
                if (burst == cfg_.spin_qpc_thresh) {
                    spin_unblock_count_.fetch_add(1ull, std::memory_order_relaxed);
                }
                if (atomic_frame_seq_.load(std::memory_order_acquire) == seq1) {
                    const uint64_t prev_b = atomic_spin_bonus_ns_.fetch_add(cfg_.spin_step_ns, std::memory_order_acq_rel);
                    const uint64_t new_b = prev_b + cfg_.spin_step_ns;
                    if ((new_b / 1000000ull) != (prev_b / 1000000ull)) {
                        const uint64_t base_v = atomic_cur_vns_.load(std::memory_order_acquire);
                        on_kusd_update(base_v + new_b);
                    }
                }
            }

            // 2. Periodic wall-clock check (every 32 calls via fast vDSO) to handle BOTH:
            //    - Sleep/yield polling loops (`while (QPC() < deadline) Sleep(1);`) via spin_unblock_ns
            //    - Long loading screens / shader compiles via stall_unlock_ns
            bool stall_trip = false;
            if (!snap_paused && (intra & 31u) == 0u) {
                const uint64_t rnow = real_now_ns();
                const uint64_t lp = atomic_last_present_real_.load(std::memory_order_acquire);
                if (lp > 0ull && rnow > lp) {
                    const uint64_t elapsed = rnow - lp;
                    if (elapsed > cfg_.stall_unlock_ns) {
                        stall_trip = true;
                    } else if (cfg_.spin_unblock_ns > 0ull && elapsed > cfg_.spin_unblock_ns) {
                        const uint64_t want_bonus = elapsed - cfg_.spin_unblock_ns;
                        uint64_t cur_b = atomic_spin_bonus_ns_.load(std::memory_order_acquire);
                        if (want_bonus > cur_b && atomic_frame_seq_.load(std::memory_order_acquire) == seq1) {
                            const bool first_trip = (cur_b == 0ull);
                            while (want_bonus > cur_b &&
                                   atomic_frame_seq_.load(std::memory_order_acquire) == seq1 &&
                                   !atomic_spin_bonus_ns_.compare_exchange_weak(
                                       cur_b, want_bonus, std::memory_order_acq_rel, std::memory_order_acquire)) {
                            }
                            if (first_trip && want_bonus > 0ull) {
                                spin_unblock_count_.fetch_add(1ull, std::memory_order_relaxed);
                            }
                            if ((want_bonus / 1000000ull) != (cur_b / 1000000ull)) {
                                const uint64_t base_v = atomic_cur_vns_.load(std::memory_order_acquire);
                                on_kusd_update(base_v + want_bonus);
                            }
                        }
                    }
                }
            }

            if (!stall_trip) {
                // Consistent seqlock read of (cur_vns, spin_bonus_ns) + global monotonic watermark
                uint64_t v = 0ull;
                for (int tries = 0; tries < 8; ++tries) {
                    uint64_t s1 = atomic_frame_seq_.load(std::memory_order_acquire);
                    if (s1 & 1ull) { cpu_pause(); continue; }
                    const uint64_t base_v = atomic_cur_vns_.load(std::memory_order_acquire);
                    const uint64_t bonus  = atomic_spin_bonus_ns_.load(std::memory_order_acquire);
                    const uint32_t cur_i  = atomic_intra_qpc_.load(std::memory_order_relaxed);
                    const uint64_t s2 = atomic_frame_seq_.load(std::memory_order_acquire);
                    if (s1 == s2) {
                        const uint64_t bump = std::min<uint64_t>(static_cast<uint64_t>(cur_i) >> 4, kMaxBaseBumpNs);
                        v = base_v + bump + bonus;
                        break;
                    }
                }
                if (v == 0ull) {
                    // Fallback under contention: read under lock
                    std::lock_guard<std::mutex> lk(mtx_);
                    return query_locked(is_rt, real_now_ns, real_rt_ns, on_stall_unlock, on_kusd_update);
                }
                v = advance_watermark(v);
                thread_local uint32_t tl_q = 0u, tl_r = 0u;
                if (is_rt) {
                    if ((++tl_r & 255u) == 0u) atomic_rt_cnt_.fetch_add(256ull, std::memory_order_relaxed);
                } else {
                    if ((++tl_q & 255u) == 0u) atomic_qpc_cnt_.fetch_add(256ull, std::memory_order_relaxed);
                }
                return is_rt ? static_cast<uint64_t>(static_cast<int64_t>(v) + atomic_rt_offset_.load(std::memory_order_acquire)) : v;
            }
        }
        std::lock_guard<std::mutex> lk(mtx_);
        return query_locked(is_rt, real_now_ns, real_rt_ns, on_stall_unlock, on_kusd_update);
    }

    template <typename RealNowFn, typename RtNowFn, typename OnKusdFn>
    void disarm_to_free(RealNowFn&& real_now_ns, RtNowFn&& real_rt_ns, OnKusdFn&& on_kusd_update) {
        std::lock_guard<std::mutex> lk(mtx_);
        const uint64_t rnow = real_now_ns();
        ensure_init_locked(rnow, real_rt_ns);
        if (locked_) {
            atomic_frame_seq_.fetch_add(1ull, std::memory_order_acq_rel);
            const uint64_t hi = current_locked_hi_locked();
            if (hi > last_vns_) last_vns_ = hi;
            locked_ = false;
            atomic_locked_.store(false, std::memory_order_release);
            atomic_spin_bonus_ns_.store(0ull, std::memory_order_release);
            atomic_intra_qpc_.store(0u, std::memory_order_release);
            last_real_ns_ = rnow;
            segment_locked_frame_ = 0ull;
            atomic_frame_seq_.fetch_add(1ull, std::memory_order_release);
            on_kusd_update(last_vns_);
        }
    }

    // Called once per Present when armed. Returns new virtual monotonic ns.
    // OnFrameStepFn: void(uint64_t vns, bool just_locked, uint64_t total_locked_f)
    template <typename RealNowFn, typename RtNowFn, typename OnFrameStepFn>
    uint64_t step_present(RealNowFn&& real_now_ns, RtNowFn&& real_rt_ns, OnFrameStepFn&& on_frame_step) {
        std::lock_guard<std::mutex> lk(mtx_);
        const uint64_t rnow = real_now_ns();
        ensure_init_locked(rnow, real_rt_ns);
        present_count_++;
        last_present_real_ = rnow;
        atomic_last_present_real_.store(rnow, std::memory_order_release);
        atomic_rt_offset_.store(rt_offset_ns_, std::memory_order_release);
        if (cfg_.vfps == 0u) return last_vns_;

        if (!locked_) {
            if (present_count_ >= cfg_.lock_start_frame) {
                atomic_frame_seq_.fetch_add(1ull, std::memory_order_acq_rel);
                locked_ = true;
                const uint64_t wm = atomic_max_vns_.load(std::memory_order_acquire);
                if (wm > last_vns_) last_vns_ = wm;
                base_vns_ = last_vns_;
                segment_locked_frame_ = 1ull;
                const uint64_t lf = locked_frame_.fetch_add(1ull, std::memory_order_relaxed) + 1ull;
                cur_frame_vns_ = base_vns_ + (segment_locked_frame_ * 1000000000ull) / static_cast<uint64_t>(cfg_.vfps);
                if (cur_frame_vns_ <= last_vns_) cur_frame_vns_ = last_vns_ + 1000ull;
                last_vns_ = cur_frame_vns_;
                intra_calls_ = 0u;
                atomic_cur_vns_.store(cur_frame_vns_, std::memory_order_release);
                atomic_intra_qpc_.store(0u, std::memory_order_release);
                atomic_spin_bonus_ns_.store(0ull, std::memory_order_release);
                advance_watermark(cur_frame_vns_);
                atomic_locked_.store(true, std::memory_order_release);
                atomic_frame_seq_.fetch_add(1ull, std::memory_order_release);
                on_frame_step(cur_frame_vns_, true, lf);
            }
            return last_vns_;
        }

        atomic_frame_seq_.fetch_add(1ull, std::memory_order_acq_rel);
        segment_locked_frame_++;
        const uint64_t lf = locked_frame_.fetch_add(1ull, std::memory_order_relaxed) + 1ull;
        const uint64_t prev_hi = current_locked_hi_locked();
        uint64_t next_vns = base_vns_ + (segment_locked_frame_ * 1000000000ull) / static_cast<uint64_t>(cfg_.vfps);
        if (next_vns <= prev_hi) {
            // Intra-frame spin-unblock pushed past nominal frame boundary: advance monotonically and re-anchor!
            next_vns = prev_hi + 1000ull;
            base_vns_ = next_vns;
            segment_locked_frame_ = 0ull;
        }
        if (next_vns <= last_vns_) {
            next_vns = last_vns_ + 1000ull;
            base_vns_ = next_vns;
            segment_locked_frame_ = 0ull;
        }
        cur_frame_vns_ = next_vns;
        last_vns_ = next_vns;
        intra_calls_ = 0u;
        atomic_cur_vns_.store(next_vns, std::memory_order_release);
        atomic_intra_qpc_.store(0u, std::memory_order_release);
        atomic_spin_bonus_ns_.store(0ull, std::memory_order_release);
        advance_watermark(next_vns);
        atomic_locked_.store(true, std::memory_order_release);
        atomic_frame_seq_.fetch_add(1ull, std::memory_order_release);
        on_frame_step(cur_frame_vns_, false, lf);
        return cur_frame_vns_;
    }

private:
    static inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
    }

    uint64_t advance_watermark(uint64_t v) noexcept {
        uint64_t wm = atomic_max_vns_.load(std::memory_order_acquire);
        while (v > wm) {
            if (atomic_max_vns_.compare_exchange_weak(wm, v, std::memory_order_acq_rel, std::memory_order_acquire)) {
                return v;
            }
        }
        return wm;
    }

    uint64_t current_locked_hi_locked() const noexcept {
        const uint64_t bump = std::min<uint64_t>(
            static_cast<uint64_t>(atomic_intra_qpc_.load(std::memory_order_acquire)) >> 4, kMaxBaseBumpNs);
        const uint64_t bonus = atomic_spin_bonus_ns_.load(std::memory_order_acquire);
        const uint64_t calc = cur_frame_vns_ + bump + bonus;
        const uint64_t wm = atomic_max_vns_.load(std::memory_order_acquire);
        return std::max(calc, wm);
    }

    template <typename RtNowFn>
    void ensure_init_locked(uint64_t rnow, RtNowFn&& real_rt_ns) {
        if (last_real_ns_ == 0ull) {
            last_real_ns_ = rnow;
            last_vns_ = rnow;
            advance_watermark(rnow);
        }
        if (!rt_init_) {
            rt_init_ = true;
            const uint64_t rrt = real_rt_ns();
            rt_offset_ns_ = static_cast<int64_t>(rrt) - static_cast<int64_t>(last_vns_);
            atomic_rt_offset_.store(rt_offset_ns_, std::memory_order_release);
        }
    }

    template <typename RealNowFn, typename RtNowFn, typename OnUnlockFn, typename OnKusdFn>
    uint64_t query_locked(bool is_rt, RealNowFn&& real_now_ns, RtNowFn&& real_rt_ns,
                          OnUnlockFn&& on_stall_unlock, OnKusdFn&& on_kusd_update) {
        const uint64_t rnow = real_now_ns();
        ensure_init_locked(rnow, real_rt_ns);
        if (is_rt) rt_intercepts_locked_++;
        else qpc_intercepts_locked_++;

        const bool snap_paused = snapshot_paused_.load(std::memory_order_acquire);
        if (locked_) {
            if (!snap_paused && rnow > last_present_real_ && (rnow - last_present_real_) > cfg_.stall_unlock_ns) {
                atomic_frame_seq_.fetch_add(1ull, std::memory_order_acq_rel);
                const uint64_t hi = current_locked_hi_locked();
                if (hi > last_vns_) last_vns_ = hi;
                locked_ = false;
                atomic_locked_.store(false, std::memory_order_release);
                atomic_spin_bonus_ns_.store(0ull, std::memory_order_release);
                atomic_intra_qpc_.store(0u, std::memory_order_release);
                last_real_ns_ = rnow;
                const uint64_t sc = stall_unlock_count_.fetch_add(1ull, std::memory_order_relaxed) + 1ull;
                atomic_frame_seq_.fetch_add(1ull, std::memory_order_release);
                on_stall_unlock(sc, rnow - last_present_real_, locked_frame_.load(std::memory_order_relaxed));
            } else {
                const uint64_t bump = std::min<uint64_t>(static_cast<uint64_t>(intra_calls_) >> 4, kMaxBaseBumpNs);
                intra_calls_++;
                const uint64_t bonus = atomic_spin_bonus_ns_.load(std::memory_order_acquire);
                uint64_t v = cur_frame_vns_ + bump + bonus;
                if (v < last_vns_) v = last_vns_;
                v = advance_watermark(v);
                last_vns_ = v;
                return is_rt ? static_cast<uint64_t>(static_cast<int64_t>(v) + rt_offset_ns_) : v;
            }
        }
        // FREE state: advance smoothly from last_vns_ by real delta (frozen while snapshot_paused)
        const uint64_t dt = (!snap_paused && rnow > last_real_ns_) ? (rnow - last_real_ns_) : 0ull;
        last_real_ns_ = rnow;
        last_vns_ += dt;
        const uint64_t v = advance_watermark(last_vns_);
        last_vns_ = v;
        if (v >= kusd_last_hint_vns_ + 1000000ull) {
            kusd_last_hint_vns_ = v;
            on_kusd_update(v);
        }
        return is_rt ? static_cast<uint64_t>(static_cast<int64_t>(v) + rt_offset_ns_) : v;
    }

    VClockConfig cfg_{};
    std::mutex mtx_;
    bool locked_ = false;
    bool rt_init_ = false;
    int64_t rt_offset_ns_ = 0;
    uint64_t present_count_ = 0ull;
    uint64_t segment_locked_frame_ = 0ull;
    uint64_t base_vns_ = 0ull;
    uint64_t cur_frame_vns_ = 0ull;
    uint64_t last_vns_ = 0ull;
    uint64_t last_real_ns_ = 0ull;
    uint64_t last_present_real_ = 0ull;
    uint64_t kusd_last_hint_vns_ = 0ull;
    uint32_t intra_calls_ = 0u;
    uint64_t qpc_intercepts_locked_ = 0ull;
    uint64_t rt_intercepts_locked_ = 0ull;

    std::atomic<bool> atomic_locked_{false};
    std::atomic<bool> snapshot_paused_{false};
    std::atomic<uint64_t> atomic_frame_seq_{0ull}; // even = stable, odd = Present/disarm updating
    std::atomic<uint64_t> atomic_cur_vns_{0ull};
    std::atomic<uint64_t> atomic_spin_bonus_ns_{0ull};
    std::atomic<uint64_t> atomic_max_vns_{0ull};
    std::atomic<uint64_t> atomic_last_present_real_{0ull};
    std::atomic<int64_t> atomic_rt_offset_{0};
    std::atomic<uint32_t> atomic_intra_qpc_{0u};
    std::atomic<uint64_t> atomic_qpc_cnt_{0ull};
    std::atomic<uint64_t> atomic_rt_cnt_{0ull};
    std::atomic<uint64_t> locked_frame_{0ull};
    std::atomic<uint64_t> stall_unlock_count_{0ull};
    std::atomic<uint64_t> spin_unblock_count_{0ull};
};

} // namespace smrast::capture
