#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace smrast::replay {

inline bool upload_ranges_overlap(uint64_t a0, uint64_t alen, uint64_t b0, uint64_t blen) noexcept {
    if (alen == 0ull || blen == 0ull) return false;
    return a0 < b0 + blen && b0 < a0 + alen;
}

template <typename Region>
inline bool upload_regions_self_disjoint(const Region* regs, size_t cnt) {
    if (cnt <= 1u) return true;
    if (cnt <= 32u) {
        for (size_t i = 0u; i < cnt; ++i) {
            for (size_t j = i + 1u; j < cnt; ++j) {
                if (upload_ranges_overlap(static_cast<uint64_t>(regs[i].dstOffset),
                                          static_cast<uint64_t>(regs[i].size),
                                          static_cast<uint64_t>(regs[j].dstOffset),
                                          static_cast<uint64_t>(regs[j].size))) {
                    return false;
                }
            }
        }
        return true;
    }
    if (cnt > 1024u) return false;
    std::vector<std::pair<uint64_t, uint64_t>> sorted(cnt);
    for (size_t i = 0u; i < cnt; ++i) {
        sorted[i] = {static_cast<uint64_t>(regs[i].dstOffset),
                     static_cast<uint64_t>(regs[i].dstOffset) + static_cast<uint64_t>(regs[i].size)};
    }
    std::sort(sorted.begin(), sorted.end());
    for (size_t i = 1u; i < cnt; ++i) {
        if (sorted[i].first < sorted[i - 1u].second) return false;
    }
    return true;
}

// Appends copy regions targeting `dst` into `groups`, merging into the newest prior
// disjoint group for the same `dst` whenever no non-disjoint barrier or overlapping
// write to `dst` intervenes. Caller must guarantee distinct `dst` handles do not alias
// overlapping device memory (true for 1:1 per-VkDeviceMemory alias buffers).
// Returns true if merged into an existing group, false if a new group was appended.
template <typename Group, typename DstHandle, typename Region>
inline bool append_merged_copy_group(std::vector<Group>& groups, DstHandle dst,
                                     bool caller_disjoint, const Region* regs, size_t reg_cnt,
                                     size_t max_group_regions = 4096u) {
    if (reg_cnt == 0u) return true;
    const bool self_disjoint = caller_disjoint || upload_regions_self_disjoint(regs, reg_cnt);
    if (self_disjoint) {
        for (size_t ri = groups.size(); ri > 0u; --ri) {
            Group& g = groups[ri - 1u];
            if (!g.disjoint) break;
            if (g.dst != dst) continue;
            if (g.regions.size() + reg_cnt > max_group_regions) break;
            bool ovl = false;
            if (g.regions.size() * reg_cnt <= 16384u) {
                for (size_t a = 0u; a < g.regions.size() && !ovl; ++a) {
                    const uint64_t a0 = static_cast<uint64_t>(g.regions[a].dstOffset);
                    const uint64_t al = static_cast<uint64_t>(g.regions[a].size);
                    for (size_t b = 0u; b < reg_cnt; ++b) {
                        if (upload_ranges_overlap(a0, al,
                                                  static_cast<uint64_t>(regs[b].dstOffset),
                                                  static_cast<uint64_t>(regs[b].size))) {
                            ovl = true;
                            break;
                        }
                    }
                }
            } else {
                ovl = true; // avoid quadratic scan on huge batches
            }
            if (!ovl) {
                g.regions.insert(g.regions.end(), regs, regs + reg_cnt);
                return true;
            }
            break;
        }
    }
    Group ng{};
    ng.dst = dst;
    ng.disjoint = self_disjoint;
    ng.regions.assign(regs, regs + reg_cnt);
    groups.push_back(std::move(ng));
    return false;
}

} // namespace smrast::replay
