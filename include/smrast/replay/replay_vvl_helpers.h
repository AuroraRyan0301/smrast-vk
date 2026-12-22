#pragma once
// Universal Vulkan Spec / VVL Compliance Helpers for Replay (Track A).
// Header-only and unit-testable without a live Vulkan device.

#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace smrast::replay {

// VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT (1000620000) is only valid when
// VK_EXT_zero_initialize_device_memory is enabled on the replay device.
// Map it to VK_IMAGE_LAYOUT_UNDEFINED so barriers & render passes are spec-legal
// on any replay device regardless of capture-side Proton/VKD3D extensions.
inline VkImageLayout sanitize_replay_img_layout(VkImageLayout lay) noexcept {
    return (static_cast<uint32_t>(lay) == 1000620000u) ? VK_IMAGE_LAYOUT_UNDEFINED : lay;
}

// D3D12-on-Vulkan (VKD3D-Proton) splits CBV/SRV/UAV heaps into separate buffer/view
// mutable bindings, yet writes null/aliased descriptors across the unified CBV/SRV/UAV
// type set. Under VK_EXT_mutable_descriptor_type, expanding any CBV/SRV/UAV mutable
// binding's allowed list to include the full 6-type union is spec-legal and prevents
// VUID-VkWriteDescriptorSet-dstSet-04611 while leaving sampler-only lists untouched.
inline bool expand_mutable_cbv_srv_uav_types(std::vector<VkDescriptorType>& types) {
    static constexpr VkDescriptorType kCbvSrvUavUnion[6] = {
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
    };
    bool has_any = false;
    for (VkDescriptorType t : types) {
        for (VkDescriptorType u : kCbvSrvUavUnion) {
            if (t == u) { has_any = true; break; }
        }
        if (has_any) break;
    }
    if (!has_any) return false;
    bool changed = false;
    for (VkDescriptorType u : kCbvSrvUavUnion) {
        if (std::find(types.begin(), types.end(), u) == types.end()) {
            types.push_back(u);
            changed = true;
        }
    }
    return changed;
}

// Per-QueryPool dirty-slot tracker for trimmed / multi-frame traces where queries
// written in an earlier frame are reused without a preceding CmdResetQueryPool
// (eliminates VUID-vkCmdBeginQuery-None-00807 & VUID-vkCmdWriteTimestamp2-None-03864).
class QueryPoolDirtyTracker {
public:
    struct ResetRange {
        uint64_t qid = 0ull;
        uint32_t first = 0u;
        uint32_t count = 0u;
    };

    void clear() {
        pools_.clear();
        total_dirty_ = 0u;
    }

    void on_create(uint64_t qid, uint32_t query_count) {
        on_destroy(qid);
        if (query_count == 0u) return;
        PoolState st;
        st.count = query_count;
        st.bits.assign((static_cast<size_t>(query_count) + 63u) / 64u, 0ull);
        st.dirty_cnt = 0u;
        pools_[qid] = std::move(st);
    }

    void on_destroy(uint64_t qid) {
        auto it = pools_.find(qid);
        if (it == pools_.end()) return;
        total_dirty_ -= it->second.dirty_cnt;
        pools_.erase(it);
    }

    void mark_dirty(uint64_t qid, uint32_t query) {
        auto it = pools_.find(qid);
        if (it == pools_.end() || query >= it->second.count) return;
        uint64_t& w = it->second.bits[query >> 6u];
        const uint64_t m = 1ull << (query & 63u);
        if ((w & m) == 0ull) {
            w |= m;
            it->second.dirty_cnt++;
            total_dirty_++;
        }
    }

    void mark_clean(uint64_t qid, uint32_t first, uint32_t count) {
        auto it = pools_.find(qid);
        if (it == pools_.end() || count == 0u || first >= it->second.count || it->second.dirty_cnt == 0u) return;
        const uint32_t end = (count > it->second.count - first) ? it->second.count : (first + count);
        for (uint32_t q = first; q < end; ) {
            const uint32_t wi = q >> 6u;
            const uint32_t bit = q & 63u;
            const uint32_t take = std::min<uint32_t>(64u - bit, end - q);
            const uint64_t mask = (take == 64u) ? ~0ull : (((1ull << take) - 1ull) << bit);
            uint64_t& w = it->second.bits[wi];
            const uint64_t cleared = w & mask;
            if (cleared != 0ull) {
                const uint32_t pc = static_cast<uint32_t>(__builtin_popcountll(cleared));
                w &= ~mask;
                it->second.dirty_cnt -= pc;
                total_dirty_ -= pc;
            }
            q += take;
        }
    }

    bool is_dirty(uint64_t qid, uint32_t query) const noexcept {
        auto it = pools_.find(qid);
        if (it == pools_.end() || query >= it->second.count || it->second.dirty_cnt == 0u) return false;
        return ((it->second.bits[query >> 6u] >> (query & 63u)) & 1ull) != 0ull;
    }

    bool has_pool_dirty(uint64_t qid) const noexcept {
        auto it = pools_.find(qid);
        return (it != pools_.end() && it->second.dirty_cnt > 0u);
    }

    bool any_dirty() const noexcept { return total_dirty_ > 0u; }
    uint32_t total_dirty() const noexcept { return total_dirty_; }

    // Coalesce raw (qid, query) reset requests into minimal contiguous [first, count) ranges.
    static void coalesce_resets(std::vector<std::pair<uint64_t, uint32_t>>& hits,
                                std::vector<ResetRange>& out) {
        out.clear();
        if (hits.empty()) return;
        std::sort(hits.begin(), hits.end());
        hits.erase(std::unique(hits.begin(), hits.end()), hits.end());
        ResetRange cur{hits[0].first, hits[0].second, 1u};
        for (size_t i = 1; i < hits.size(); ++i) {
            if (hits[i].first == cur.qid && hits[i].second == cur.first + cur.count) {
                cur.count++;
            } else {
                out.push_back(cur);
                cur = {hits[i].first, hits[i].second, 1u};
            }
        }
        out.push_back(cur);
    }

    // Per-CB pre-reset planner: inspects query ops in command order before recording
    // so dirty queries reused inside a RenderPass are safely reset at CB entry (outside RP),
    // without clobbering queries that are read by COPY_QPOOL_RES or already reset by RESET_QPOOL.
    class CbPreResetPlanner {
    public:
        explicit CbPreResetPlanner(const QueryPoolDirtyTracker& tr) : tr_(tr) {}

        void note_reset(uint64_t qid, uint32_t first, uint32_t count) {
            if (!tr_.has_pool_dirty(qid) || count == 0u) return;
            auto it = tr_.pools_.find(qid);
            if (it == tr_.pools_.end() || first >= it->second.count) return;
            const uint32_t end = (count > it->second.count - first) ? it->second.count : (first + count);
            auto& s = settled_[qid];
            for (uint32_t q = first; q < end; ++q) {
                if (tr_.is_dirty(qid, q)) s.insert(q);
            }
        }

        void note_copy_read(uint64_t qid, uint32_t first, uint32_t count) {
            // Do NOT pre-reset a query at CB entry if this CB reads it via COPY_QPOOL_RES first!
            note_reset(qid, first, count);
        }

        void note_write(uint64_t qid, uint32_t query) {
            if (!tr_.is_dirty(qid, query)) return;
            auto& s = settled_[qid];
            if (s.insert(query).second) {
                hits_.push_back({qid, query});
            }
        }

        void finalize(std::vector<ResetRange>& out) {
            coalesce_resets(hits_, out);
        }

    private:
        const QueryPoolDirtyTracker& tr_;
        std::unordered_map<uint64_t, std::unordered_set<uint32_t>> settled_;
        std::vector<std::pair<uint64_t, uint32_t>> hits_;
    };

private:
    struct PoolState {
        uint32_t count = 0u;
        uint32_t dirty_cnt = 0u;
        std::vector<uint64_t> bits;
    };
    std::unordered_map<uint64_t, PoolState> pools_;
    uint32_t total_dirty_ = 0u;
};

} // namespace smrast::replay
