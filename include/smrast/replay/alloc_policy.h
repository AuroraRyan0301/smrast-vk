#pragma once
#include <vulkan/vulkan.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <utility>

namespace smrast::replay {

inline uint32_t select_replay_alloc_mti(const VkPhysicalDeviceMemoryProperties& mp,
                                        uint32_t rec_mti, uint32_t hv, uint64_t sz,
                                        bool& out_cross_heap) {
    out_cross_heap = false;
    auto find_mt = [&](VkMemoryPropertyFlags req) -> uint32_t {
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((mp.memoryTypes[i].propertyFlags & req) == req) return i;
        }
        return 0u;
    };
    auto find_sysram_hv = [&]() -> uint32_t {
        const VkMemoryPropertyFlags req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            const auto f = mp.memoryTypes[i].propertyFlags;
            if ((f & req) == req && !(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) return i;
        }
        return find_mt(req);
    };
    const bool mti_ok = (rec_mti < mp.memoryTypeCount) &&
        (hv ? ((mp.memoryTypes[rec_mti].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0)
            : ((mp.memoryTypes[rec_mti].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0));
    uint32_t use_mti = mti_ok ? rec_mti :
        (hv ? find_sysram_hv() : find_mt(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
    if (hv && use_mti < mp.memoryTypeCount) {
        const auto flags = mp.memoryTypes[use_mti].propertyFlags;
        const uint32_t hi = mp.memoryTypes[use_mti].heapIndex;
        const uint64_t hsz = (hi < mp.memoryHeapCount) ? mp.memoryHeaps[hi].size : 0ull;
        // Guard tiny BAR1 (e.g., 246 MiB on RTX A400): avoid putting large host-visible slabs into BAR1.
        if ((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && hsz > 0ull && hsz <= (512ull << 20) && sz >= (hsz / 4ull)) {
            uint32_t sys_mti = find_sysram_hv();
            if (sys_mti < mp.memoryTypeCount && sys_mti != use_mti) {
                use_mti = sys_mti;
            }
        }
    }
    if (use_mti != rec_mti) out_cross_heap = true;
    return use_mti;
}

inline bool oca_range_overlaps(const std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>>& live,
                               uint64_t addr, uint64_t sz) {
    if (addr == 0ull || sz == 0ull) return false;
    const uint64_t end = (UINT64_MAX - addr < sz) ? UINT64_MAX : (addr + sz);
    for (const auto& kv : live) {
        const uint64_t a0 = kv.second.first;
        const uint64_t s0 = kv.second.second;
        if (a0 == 0ull || s0 == 0ull) continue;
        const uint64_t e0 = (UINT64_MAX - a0 < s0) ? UINT64_MAX : (a0 + s0);
        if (addr < e0 && a0 < end) return true;
    }
    return false;
}

inline uint64_t replay_bounded_wait_timeout_ns() {
    uint64_t timeout_ns = 10000000000ull; // 10s fail-closed default
    if (const char* env = std::getenv("SMRAST_WAIT_TIMEOUT_NS")) {
        unsigned long long v = std::strtoull(env, nullptr, 10);
        if (v > 0ull) timeout_ns = (uint64_t)v;
    }
    return timeout_ns;
}

inline VkResult wait_timeline_sem_bounded(PFN_vkWaitSemaphores wait_fn, VkDevice dev,
                                          VkSemaphore sem, uint64_t val,
                                          bool& sync_faulted, bool& device_lost,
                                          uint64_t& stat_submit_fail, const char* tag) {
    if (device_lost) return VK_ERROR_DEVICE_LOST;
    if (!wait_fn || !sem || val == 0ull) return VK_SUCCESS;
    const uint64_t timeout_ns = replay_bounded_wait_timeout_ns();
    VkSemaphoreWaitInfo swi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &sem, &val};
    VkResult wr = wait_fn(dev, &swi, timeout_ns);
    if (wr != VK_SUCCESS) {
        stat_submit_fail++;
        sync_faulted = true;
        std::fprintf(stderr, "[replay] ERROR: %s WaitSemaphores r=%d (val=%llu timeout_ns=%llu)\n",
                     tag ? tag : "upload", (int)wr, (unsigned long long)val, (unsigned long long)timeout_ns);
        if (wr == VK_ERROR_DEVICE_LOST || wr == VK_TIMEOUT) device_lost = true;
    }
    return wr;
}


enum class PlacedImageBindDecision : uint8_t {
    DirectBind = 0,
    IsolatedDedicatedFallback = 1,
    StrictAliasBroken = 2,
};

inline PlacedImageBindDecision classify_placed_image_bind(bool force_ded, bool ok_sz, bool ok_al, bool ok_mt,
                                                          bool overlap, bool strict_replay) {
    if (!force_ded && ok_sz && ok_al && ok_mt) return PlacedImageBindDecision::DirectBind;
    if (!force_ded && overlap && strict_replay) return PlacedImageBindDecision::StrictAliasBroken;
    return PlacedImageBindDecision::IsolatedDedicatedFallback;
}


struct DsBindEpoch {
    VkDescriptorSet live_ds = VK_NULL_HANDLE;
    uint64_t single_q_seq = 0ull;
    uint64_t mq_lane_val[3] = {0ull, 0ull, 0ull};
    // For UPDATE_AFTER_BIND sets outside init: track prior-frame watermarks separately
    // so same-frame disjoint ring writes never stall on earlier submits of the same frame,
    // while cross-frame writes remain protected against prior-frame dynamic access (VUID-03047).
    uint64_t cur_frame_seq = 0ull;
    uint64_t prev_single_q_seq = 0ull;
    uint64_t prev_mq_lane_val[3] = {0ull, 0ull, 0ull};
};

struct DsHazardPlan {
    uint64_t req_single_q_seq = 0ull;
    uint64_t req_mq_lane_val[3] = {0ull, 0ull, 0ull};
    bool any_wait() const noexcept {
        return req_single_q_seq > 0ull || req_mq_lane_val[0] > 0ull ||
               req_mq_lane_val[1] > 0ull || req_mq_lane_val[2] > 0ull;
    }
};

struct FrameEpochWatermark {
    uint64_t frame_seq = 0ull;
    uint64_t single_q_seq = 0ull;
    uint64_t mq_lane_val[3] = {0ull, 0ull, 0ull};
};

enum class UabWaitKind : uint8_t {
    NoWait = 0,        // Slot never written (g == 0) or already authored for an unbound consumer epoch
    FrameMinus2 = 1,   // Slot written in C-2, C-3+, or init: retire consumer epoch C-2 (2-in-flight swapchain)
    PrevFrame = 2,     // Slot written in C-1 when C == F: wait for F-1 on DsBindEpoch
    CurFrame = 3,      // Slot written in active consumer epoch (or C-1 when C == F+1, or out-of-range): wait on CurFrame
};

// Consumer frame epoch for a UAB descriptor write during replay_frame_seq (F).
// Writes before/between submits of frame F author descriptors consumed by F.
// Writes strictly after the final CB submit of frame F cannot be read by F; they author
// descriptors for the next frame (F + 1), e.g. DX12/vkd3d engines that begin frame F+1
// CPU descriptor updates before vkQueuePresentKHR(F).
inline uint64_t uab_write_consumer_epoch(uint64_t replay_frame_seq, bool post_final_submit) noexcept {
    return post_final_submit ? (replay_frame_seq + 1ull) : replay_frame_seq;
}

// Target frame-epoch watermark to retire for a FrameMinus2 UAB hazard (consumer_epoch - 2).
// Pre/mid-frame (consumer F): retire F - 2. Post-final-submit (consumer F + 1): retire F - 1.
inline uint64_t uab_watermark_target_frame(uint64_t replay_frame_seq, bool post_final_submit) noexcept {
    const uint64_t consumer_epoch = uab_write_consumer_epoch(replay_frame_seq, post_final_submit);
    return (consumer_epoch >= 3ull) ? (consumer_epoch - 2ull) : 0ull;
}

inline UabWaitKind classify_uab_slot_write_hazard(uint32_t max_prev_gen, uint32_t cur_consumer_gen,
                                                  bool out_of_range,
                                                  bool post_final_submit = false,
                                                  bool ds_bound_this_frame = true) noexcept {
    if (out_of_range) return UabWaitKind::CurFrame;
    if (max_prev_gen == 0u) return UabWaitKind::NoWait;
    if (cur_consumer_gen <= 1u) return UabWaitKind::CurFrame;
    if (max_prev_gen > cur_consumer_gen) return UabWaitKind::CurFrame;
    if (max_prev_gen == cur_consumer_gen) {
        // If consumer C has not bound this descriptor set yet (post-final-submit authoring F+1,
        // or pre-first-bind of frame F), the earlier write for C already retired prior consumers.
        return (post_final_submit || !ds_bound_this_frame) ? UabWaitKind::NoWait : UabWaitKind::CurFrame;
    }
    if (max_prev_gen + 1u == cur_consumer_gen) {
        // Slot was authored for consumer (C - 1). When post_final_submit is true (C = F + 1),
        // consumer (C - 1) is the current frame F in st.mq_lane_val (CurFrame), not prev_mq_lane_val.
        return post_final_submit ? UabWaitKind::CurFrame : UabWaitKind::PrevFrame;
    }
    return UabWaitKind::FrameMinus2;
}

inline void accumulate_ds_hazard(const DsBindEpoch& st, VkDescriptorSet cur_live_ds,
                                 uint64_t retired_sq_seq, const uint64_t lane_completed[3],
                                 DsHazardPlan& plan, bool prev_frame_only = false,
                                 uint64_t cur_replay_frame_seq = 0ull) {
    if (st.live_ds == VK_NULL_HANDLE || st.live_ds != cur_live_ds) return;
    // If prev_frame_only is requested BEFORE this set has been bound in cur_replay_frame_seq,
    // st.mq_lane_val already holds the previous frame's epoch (not yet promoted into prev_mq_lane_val).
    const bool use_prev = prev_frame_only &&
                          (cur_replay_frame_seq == 0ull || st.cur_frame_seq == cur_replay_frame_seq);
    const uint64_t sq = use_prev ? st.prev_single_q_seq : st.single_q_seq;
    const uint64_t* lv = use_prev ? st.prev_mq_lane_val : st.mq_lane_val;
    if (sq > retired_sq_seq && sq > plan.req_single_q_seq) {
        plan.req_single_q_seq = sq;
    }
    for (uint32_t l = 0u; l < 3u; ++l) {
        if (lv[l] > lane_completed[l] && lv[l] > plan.req_mq_lane_val[l]) {
            plan.req_mq_lane_val[l] = lv[l];
        }
    }
}

inline void accumulate_watermark_hazard(const FrameEpochWatermark& wm,
                                        uint64_t retired_sq_seq, const uint64_t lane_completed[3],
                                        DsHazardPlan& plan) noexcept {
    if (wm.single_q_seq > retired_sq_seq && wm.single_q_seq > plan.req_single_q_seq) {
        plan.req_single_q_seq = wm.single_q_seq;
    }
    for (uint32_t l = 0u; l < 3u; ++l) {
        if (wm.mq_lane_val[l] > lane_completed[l] && wm.mq_lane_val[l] > plan.req_mq_lane_val[l]) {
            plan.req_mq_lane_val[l] = wm.mq_lane_val[l];
        }
    }
}


// P1-4: When an SW ICD image is already backed by private SmRast-owned memory
// (linear_aliased or spatial-packed MSAA4, where sm_BindImageMemory ignores caller (mem, off)),
// report the original image's size/alignment/memoryTypeBits unioned with all DEVICE_LOCAL types
// so apps and replay never fail ok_sz/ok_mt and allocate wasted dedicated fallback slabs.
inline void adjust_private_image_mem_reqs(const VkPhysicalDeviceMemoryProperties& mem_props,
                                          const VkMemoryRequirements& orig_mr,
                                          VkMemoryRequirements& mr) noexcept {
    if (orig_mr.size > 0u) {
        mr.size = orig_mr.size;
        mr.alignment = orig_mr.alignment;
        mr.memoryTypeBits |= orig_mr.memoryTypeBits;
    }
    uint32_t dl_bits = 0u;
    for (uint32_t ti = 0u; ti < mem_props.memoryTypeCount && ti < 32u; ++ti) {
        if ((mem_props.memoryTypes[ti].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u) {
            dl_bits |= (1u << ti);
        }
    }
    mr.memoryTypeBits |= dl_bits;
}

// Pure 16-byte-aligned ring-buffer slice allocator matching VkReplayEngine's
// wrapped [0, cap) staging_head/staging_tail invariants (never overwrites tail).
inline bool try_alloc_staging_ring_slice(uint64_t& head, uint64_t tail, uint64_t cap,
                                         uint64_t bytes, uint64_t& out_off) noexcept {
    if (bytes == 0ull || cap == 0ull) return false;
    const uint64_t need = (bytes + 15ull) & ~15ull;
    if (need > cap / 2ull) return false;
    if (head >= tail) {
        if (cap - head >= need && (head + need < cap || tail > 0ull)) {
            out_off = head;
            head += need;
            return true;
        }
        if (tail > need) {
            out_off = 0ull;
            head = need;
            return true;
        }
    } else {
        if (tail - head > need) {
            out_off = head;
            head += need;
            return true;
        }
    }
    return false;
}

// Ring head/tail may only be reset to 0 when no submitted, staged, or unsubmitted
// coalesced inline-preamble copy references the ring.
inline bool can_reset_staging_ring(bool inflight_empty, bool has_staging_in_batch,
                                   bool coal_active, bool coal_inline_had_staging) noexcept {
    return inflight_empty && !has_staging_in_batch && !(coal_active && coal_inline_had_staging);
}

// Multi-threaded DX12 (LOCKSTEP=0) capture can emit SMCL_OP_SUBMIT_MQ_V2 at the tail of frame N
// on an async queue thread while Present cuts frame N, landing SMCL_OP_SUBMIT_COMMIT at the head
// of frame N+1. Keep pending V2 commits alive across a bounded 2-frame window; fail closed at
// init.smcl (cur_fid==0) or once stale (> max_lag frames) or at true trace EOF.
inline bool is_pending_v2_commit_stale(uint64_t cur_fid, uint64_t rec_fid,
                                       uint64_t max_lag = 2ull) noexcept {
    if (cur_fid == 0ull) return true;
    return (cur_fid > rec_fid) && ((cur_fid - rec_fid) > max_lag);
}

} // namespace smrast::replay
