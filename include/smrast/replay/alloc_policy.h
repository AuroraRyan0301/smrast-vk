#pragma once
#include <vulkan/vulkan.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <unordered_map>
#include <utility>
#include <vector>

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
};

struct DsHazardPlan {
    uint64_t req_single_q_seq = 0ull;
    uint64_t req_mq_lane_val[3] = {0ull, 0ull, 0ull};
    bool any_wait() const noexcept {
        return req_single_q_seq > 0ull || req_mq_lane_val[0] > 0ull ||
               req_mq_lane_val[1] > 0ull || req_mq_lane_val[2] > 0ull;
    }
};

inline void accumulate_ds_hazard(const DsBindEpoch& st, VkDescriptorSet cur_live_ds,
                                 uint64_t retired_sq_seq, const uint64_t lane_completed[3],
                                 DsHazardPlan& plan) {
    if (st.live_ds == VK_NULL_HANDLE || st.live_ds != cur_live_ds) return;
    if (st.single_q_seq > retired_sq_seq && st.single_q_seq > plan.req_single_q_seq) {
        plan.req_single_q_seq = st.single_q_seq;
    }
    for (uint32_t l = 0u; l < 3u; ++l) {
        if (st.mq_lane_val[l] > lane_completed[l] && st.mq_lane_val[l] > plan.req_mq_lane_val[l]) {
            plan.req_mq_lane_val[l] = st.mq_lane_val[l];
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

inline bool is_ds_epoch_retired(const DsBindEpoch& st, uint64_t retired_sq_seq,
                                const uint64_t lane_completed[3]) noexcept {
    if (st.single_q_seq > retired_sq_seq) return false;
    for (uint32_t l = 0u; l < 3u; ++l) {
        if (st.mq_lane_val[l] > lane_completed[l]) return false;
    }
    return true;
}

struct StagedCopyGroup {
    VkBuffer dst = VK_NULL_HANDLE;
    std::vector<VkBufferCopy> regions; // strictly sorted by dstOffset and pairwise disjoint within group
    bool disjoint = false;             // true iff pairwise disjoint with all earlier groups in the current wave
};

// Enqueue (src_off, dst_off, size) into dst with overlap-free wave merging and contiguous span coalescing.
// Invariant: all groups in [wave_start, groups.size()) are pairwise disjoint in (dst, [dstOffset, dstOffset+size)),
// so emit_pending_preamble only needs a TRANSFER->TRANSFER WAW barrier before a group with disjoint == false (gi > 0).
inline void enqueue_staged_copy_group(std::vector<StagedCopyGroup>& groups, size_t& wave_start,
                                      VkBuffer dst, VkDeviceSize src_off, VkDeviceSize dst_off, VkDeviceSize size,
                                      size_t max_regions_per_group = 1024u) {
    if (!dst || size == 0ull) return;
    if (wave_start > groups.size()) wave_start = groups.size();
    const VkDeviceSize dst_end = dst_off + size;
    size_t target_gi = SIZE_MAX;
    size_t target_pos = 0u;
    for (size_t gi = wave_start; gi < groups.size(); ++gi) {
        auto& g = groups[gi];
        if (g.dst != dst) continue;
        auto& regs = g.regions;
        if (!regs.empty()) {
            const auto& back = regs.back();
            const VkDeviceSize back_end = back.dstOffset + back.size;
            if (dst_off >= back_end) {
                if (dst_off == back_end && back.srcOffset + back.size == src_off) {
                    // Contiguous in both src and dst; safe only after confirming no later group in wave overlaps.
                    if (target_gi == SIZE_MAX) { target_gi = gi; target_pos = SIZE_MAX; }
                } else if (target_gi == SIZE_MAX && regs.size() < max_regions_per_group) {
                    target_gi = gi; target_pos = regs.size();
                }
                continue;
            }
        }
        auto it = std::lower_bound(regs.begin(), regs.end(), dst_off,
                                   [](const VkBufferCopy& r, VkDeviceSize v) { return r.dstOffset < v; });
        if (it != regs.end() && it->dstOffset < dst_end) {
            // Overlap -> start new wave (disjoint=false emits WAW barrier when gi > 0)
            wave_start = groups.size();
            groups.push_back(StagedCopyGroup{dst, {{src_off, dst_off, size}}, false});
            return;
        }
        if (it != regs.begin()) {
            auto prev = it - 1;
            if (prev->dstOffset + prev->size > dst_off) {
                wave_start = groups.size();
                groups.push_back(StagedCopyGroup{dst, {{src_off, dst_off, size}}, false});
                return;
            }
        }
        if (target_gi == SIZE_MAX && regs.size() < max_regions_per_group) {
            target_gi = gi;
            target_pos = static_cast<size_t>(it - regs.begin());
        }
    }
    if (target_gi != SIZE_MAX) {
        auto& regs = groups[target_gi].regions;
        if (target_pos == SIZE_MAX) {
            regs.back().size += size;
            return;
        }
        if (target_pos > 0u) {
            auto& prev = regs[target_pos - 1u];
            if (prev.dstOffset + prev.size == dst_off && prev.srcOffset + prev.size == src_off) {
                prev.size += size;
                if (target_pos < regs.size()) {
                    const auto& nxt = regs[target_pos];
                    if (prev.dstOffset + prev.size == nxt.dstOffset && prev.srcOffset + prev.size == nxt.srcOffset) {
                        prev.size += nxt.size;
                        regs.erase(regs.begin() + static_cast<ptrdiff_t>(target_pos));
                    }
                }
                return;
            }
        }
        if (target_pos < regs.size()) {
            auto& nxt = regs[target_pos];
            if (dst_end == nxt.dstOffset && src_off + size == nxt.srcOffset) {
                nxt.srcOffset = src_off;
                nxt.dstOffset = dst_off;
                nxt.size += size;
                return;
            }
        }
        regs.insert(regs.begin() + static_cast<ptrdiff_t>(target_pos), VkBufferCopy{src_off, dst_off, size});
        return;
    }
    const bool disjoint_in_wave = (groups.size() > wave_start);
    StagedCopyGroup g{};
    g.dst = dst;
    g.regions.push_back(VkBufferCopy{src_off, dst_off, size});
    g.disjoint = disjoint_in_wave;
    groups.push_back(std::move(g));
}

struct DsInitSpan {
    uint32_t binding = 0u;
    uint32_t first = 0u;
    uint32_t count = 0u;
};

// Merge [first, first+count) into sorted disjoint init_spans and update total_init.
// Returns false (and clears spans) if total_init would exceed max_total.
inline bool record_ds_init_span(std::vector<DsInitSpan>& spans, uint32_t& total_init,
                                uint32_t binding, uint32_t first, uint32_t count,
                                uint32_t max_total = 256u) {
    if (count == 0u) return true;
    if (count > max_total) { spans.clear(); total_init = 0u; return false; }
    uint64_t end = static_cast<uint64_t>(first) + count;
    size_t i = 0u;
    while (i < spans.size() && (spans[i].binding < binding ||
           (spans[i].binding == binding && static_cast<uint64_t>(spans[i].first) + spans[i].count < first))) {
        ++i;
    }
    uint64_t nfirst = first;
    uint64_t nend = end;
    uint32_t removed = 0u;
    size_t j = i;
    while (j < spans.size() && spans[j].binding == binding && spans[j].first <= nend) {
        if (spans[j].first < nfirst) nfirst = spans[j].first;
        uint64_t je = static_cast<uint64_t>(spans[j].first) + spans[j].count;
        if (je > nend) nend = je;
        removed += spans[j].count;
        ++j;
    }
    const uint64_t ncount64 = nend - nfirst;
    const uint64_t new_total = static_cast<uint64_t>(total_init - removed) + ncount64;
    if (new_total > max_total) { spans.clear(); total_init = 0u; return false; }
    DsInitSpan merged{binding, static_cast<uint32_t>(nfirst), static_cast<uint32_t>(ncount64)};
    if (j == i) {
        spans.insert(spans.begin() + static_cast<ptrdiff_t>(i), merged);
    } else {
        spans[i] = merged;
        if (j > i + 1u) spans.erase(spans.begin() + static_cast<ptrdiff_t>(i + 1u), spans.begin() + static_cast<ptrdiff_t>(j));
    }
    total_init = static_cast<uint32_t>(new_total);
    return true;
}

// Compute init_spans minus overwritten spans so shadow DS cloning never copies stale/destroyed descriptors
// that are about to be replaced by the current UPDATE_DS / COPY_DS call.
inline void build_shadow_ds_clone_spans(const std::vector<DsInitSpan>& init_spans,
                                        const std::vector<DsInitSpan>& overwrites,
                                        std::vector<DsInitSpan>& out) {
    out.clear();
    if (init_spans.empty()) return;
    out = init_spans;
    for (const auto& ow : overwrites) {
        if (ow.count == 0u || out.empty()) continue;
        const uint64_t o0 = ow.first;
        const uint64_t o1 = o0 + ow.count;
        for (size_t i = 0u; i < out.size(); ) {
            if (out[i].binding != ow.binding) { ++i; continue; }
            const uint64_t s0 = out[i].first;
            const uint64_t s1 = s0 + out[i].count;
            if (o1 <= s0 || o0 >= s1) { ++i; continue; }
            if (o0 <= s0 && o1 >= s1) {
                out.erase(out.begin() + static_cast<ptrdiff_t>(i));
            } else if (o0 <= s0) {
                out[i].first = static_cast<uint32_t>(o1);
                out[i].count = static_cast<uint32_t>(s1 - o1);
                ++i;
            } else if (o1 >= s1) {
                out[i].count = static_cast<uint32_t>(o0 - s0);
                ++i;
            } else {
                DsInitSpan right{ow.binding, static_cast<uint32_t>(o1), static_cast<uint32_t>(s1 - o1)};
                out[i].count = static_cast<uint32_t>(o0 - s0);
                out.insert(out.begin() + static_cast<ptrdiff_t>(i + 1u), right);
                i += 2u;
            }
        }
    }
}

} // namespace smrast::replay

