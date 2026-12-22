#pragma once

// ============================================================================
// bda_copy_queue.h — Cross-Call BDA Buffer-Copy Coalescing Queue
//
// Coalesces consecutive small/medium vkCmdCopyBuffer calls (across any src/dst
// buffers) into a single batched BDA compute scatter dispatch while enforcing
// exact physical-memory (VkDeviceMemory, byte_offset..byte_end) RAW/WAR/WAW
// hazard detection across aliased buffers.
// ============================================================================

#include <cstdint>
#include <vector>

namespace smrast::icd {

struct PendingBdaCopy {
    uint64_t src_va      = 0ULL;
    uint64_t dst_va      = 0ULL;
    uint64_t size        = 0ULL;
    uint64_t src_mem_key = 0ULL;
    uint64_t src_m0      = 0ULL;
    uint64_t src_m1      = 0ULL;
    uint64_t dst_mem_key = 0ULL;
    uint64_t dst_m0      = 0ULL;
    uint64_t dst_m1      = 0ULL;
};

static inline bool bda_copy_spans_overlap(uint64_t mem_a, uint64_t a0, uint64_t a1, uint64_t va_a0, uint64_t va_a1,
                                          uint64_t mem_b, uint64_t b0, uint64_t b1, uint64_t va_b0, uint64_t va_b1) noexcept {
    if (mem_a != 0ULL && mem_b != 0ULL) {
        if (mem_a == mem_b && a0 < b1 && b0 < a1) return true;
        // Also guard against distinct mem handles aliasing the same VA (defensive)
        return (va_a0 < va_b1 && va_b0 < va_a1);
    }
    return true; // Conservative when physical backing memory is unknown (e.g. sparse)
}

static inline bool bda_copy_self_overlaps(const PendingBdaCopy& c) noexcept {
    return bda_copy_spans_overlap(c.src_mem_key, c.src_m0, c.src_m1, c.src_va, c.src_va + c.size,
                                  c.dst_mem_key, c.dst_m0, c.dst_m1, c.dst_va, c.dst_va + c.size);
}

static inline bool bda_copy_pair_conflicts(const PendingBdaCopy& prev, const PendingBdaCopy& next) noexcept {
    // RAW: next reads prev's dst
    if (bda_copy_spans_overlap(next.src_mem_key, next.src_m0, next.src_m1, next.src_va, next.src_va + next.size,
                               prev.dst_mem_key, prev.dst_m0, prev.dst_m1, prev.dst_va, prev.dst_va + prev.size))
        return true;
    // WAR: next writes prev's src
    if (bda_copy_spans_overlap(next.dst_mem_key, next.dst_m0, next.dst_m1, next.dst_va, next.dst_va + next.size,
                               prev.src_mem_key, prev.src_m0, prev.src_m1, prev.src_va, prev.src_va + prev.size))
        return true;
    // WAW: next writes prev's dst
    if (bda_copy_spans_overlap(next.dst_mem_key, next.dst_m0, next.dst_m1, next.dst_va, next.dst_va + next.size,
                               prev.dst_mem_key, prev.dst_m0, prev.dst_m1, prev.dst_va, prev.dst_va + prev.size))
        return true;
    return false;
}

static inline bool bda_copy_conflicts_with_queue(const std::vector<PendingBdaCopy>& q, const PendingBdaCopy& next) noexcept {
    for (const auto& prev : q) {
        if (bda_copy_pair_conflicts(prev, next)) return true;
    }
    return false;
}

} // namespace smrast::icd
