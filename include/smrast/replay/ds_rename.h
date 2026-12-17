#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace smrast::replay {

struct DsInitSpan {
    uint32_t binding = 0u;
    uint32_t start   = 0u;
    uint32_t count   = 0u;
};

struct DsInitSet {
    uint64_t dsl_id = 0ull;
    uint32_t var_cnt = 0u;
    uint32_t total = 0u;
    bool non_renameable = false;
    std::vector<DsInitSpan> spans; // sorted by (binding, start), disjoint & non-adjacent
};

struct DsShadowPoolKey {
    uint64_t dsl_id = 0ull;
    uint32_t var_cnt = 0u;
    bool operator==(const DsShadowPoolKey& o) const noexcept {
        return dsl_id == o.dsl_id && var_cnt == o.var_cnt;
    }
};

struct DsShadowPoolKeyHash {
    size_t operator()(const DsShadowPoolKey& k) const noexcept {
        uint64_t h = k.dsl_id * 0x9E3779B97F4A7C15ull;
        h ^= static_cast<uint64_t>(k.var_cnt) + 0x9E3779B97F4A7C15ull + (h << 6u) + (h >> 2u);
        return static_cast<size_t>(h);
    }
};

struct DsRetiredShadow {
    uint64_t handle = 0ull;
    DsShadowPoolKey key{};
    uint64_t single_q_seq = 0ull;
    uint64_t lane_val[3] = {0ull, 0ull, 0ull};
};

// Pure, Vulkan-independent tracker for copy-on-write descriptor set renaming.
// Tracks initialized (binding, arrayElement, count) spans so only unmodified,
// previously written descriptors are copied into a shadow VkDescriptorSet,
// and retires replaced handles until their last binding epoch completes.
class DsRenameTracker {
public:
    static constexpr uint32_t kMaxRenameDescriptors = 256u;
    static constexpr uint32_t kMaxShadowsPerKey     = 128u;
    static constexpr uint32_t kMaxShadowsTotal      = 4096u;

    uint64_t stat_renames   = 0ull;
    uint64_t stat_reuses    = 0ull;
    uint64_t stat_allocs    = 0ull;
    uint64_t stat_fallbacks = 0ull;

    void on_alloc(uint64_t dsid, uint64_t dsl_id, uint32_t var_cnt) {
        live_dsls_.insert(dsl_id);
        DsInitSet& st = metas_[dsid];
        st.dsl_id = dsl_id;
        st.var_cnt = var_cnt;
        st.total = 0u;
        st.non_renameable = false;
        st.spans.clear();
    }

    void mark_non_renameable(uint64_t dsid) {
        auto it = metas_.find(dsid);
        if (it == metas_.end()) return;
        it->second.non_renameable = true;
        it->second.spans.clear();
        it->second.spans.shrink_to_fit();
    }

    void on_destroy_dsl(uint64_t dsl_id) {
        live_dsls_.erase(dsl_id);
        for (auto it = free_pools_.begin(); it != free_pools_.end(); ) {
            if (it->first.dsl_id == dsl_id) {
                const size_t n = it->second.size();
                total_live_shadows_ = (total_live_shadows_ > n) ? (total_live_shadows_ - n) : 0u;
                live_per_key_.erase(it->first);
                it = free_pools_.erase(it);
            } else {
                ++it;
            }
        }
    }

    const DsInitSet* find_meta(uint64_t dsid) const noexcept {
        auto it = metas_.find(dsid);
        return (it != metas_.end()) ? &it->second : nullptr;
    }

    void record_write(uint64_t dsid, uint32_t binding, uint32_t start, uint32_t count) {
        if (count == 0u) return;
        auto it = metas_.find(dsid);
        if (it == metas_.end()) return;
        DsInitSet& st = it->second;
        if (st.non_renameable) return;
        const uint64_t end64 = static_cast<uint64_t>(start) + static_cast<uint64_t>(count);
        if (count > kMaxRenameDescriptors || end64 > UINT32_MAX) {
            st.non_renameable = true;
            st.spans.clear();
            st.spans.shrink_to_fit();
            return;
        }
        const uint32_t end = static_cast<uint32_t>(end64);
        auto& v = st.spans;
        size_t pos = 0u;
        while (pos < v.size() && (v[pos].binding < binding || (v[pos].binding == binding && v[pos].start + v[pos].count < start))) {
            ++pos;
        }
        uint32_t ns = start;
        uint32_t ne = end;
        uint32_t removed_cnt = 0u;
        size_t first = pos;
        while (pos < v.size() && v[pos].binding == binding && v[pos].start <= ne) {
            ns = std::min(ns, v[pos].start);
            ne = std::max(ne, v[pos].start + v[pos].count);
            removed_cnt += v[pos].count;
            ++pos;
        }
        const uint32_t added_cnt = ne - ns;
        st.total = st.total - removed_cnt + added_cnt;
        if (first == pos) {
            v.insert(v.begin() + static_cast<ptrdiff_t>(first), DsInitSpan{binding, ns, added_cnt});
        } else {
            v[first] = DsInitSpan{binding, ns, added_cnt};
            if (pos > first + 1u) {
                v.erase(v.begin() + static_cast<ptrdiff_t>(first + 1u), v.begin() + static_cast<ptrdiff_t>(pos));
            }
        }
        if (st.total > kMaxRenameDescriptors || v.size() > kMaxRenameDescriptors) {
            st.non_renameable = true;
            v.clear();
            v.shrink_to_fit();
        }
    }

    // Emits all initialized spans of `dsid` not covered by `overwrites` (which may be unsorted/overlapping).
    void collect_unmodified(uint64_t dsid, std::vector<DsInitSpan>& overwrites,
                            std::vector<DsInitSpan>& out) const {
        out.clear();
        auto it = metas_.find(dsid);
        if (it == metas_.end() || it->second.spans.empty()) return;
        std::sort(overwrites.begin(), overwrites.end(), [](const DsInitSpan& a, const DsInitSpan& b) {
            return (a.binding != b.binding) ? (a.binding < b.binding) : (a.start < b.start);
        });
        size_t oi = 0u;
        for (const auto& sp : it->second.spans) {
            uint32_t cur = sp.start;
            const uint32_t sp_end = sp.start + sp.count;
            while (oi < overwrites.size() &&
                   (overwrites[oi].binding < sp.binding ||
                    (overwrites[oi].binding == sp.binding && overwrites[oi].start + overwrites[oi].count <= cur))) {
                ++oi;
            }
            size_t j = oi;
            while (j < overwrites.size() && overwrites[j].binding == sp.binding && overwrites[j].start < sp_end && cur < sp_end) {
                const uint32_t os = overwrites[j].start;
                const uint32_t oe = os + overwrites[j].count;
                if (os > cur) {
                    out.push_back(DsInitSpan{sp.binding, cur, os - cur});
                }
                if (oe > cur) cur = oe;
                ++j;
            }
            if (cur < sp_end) {
                out.push_back(DsInitSpan{sp.binding, cur, sp_end - cur});
            }
        }
    }

    uint64_t try_pop_free(uint64_t dsl_id, uint32_t var_cnt) {
        auto it = free_pools_.find(DsShadowPoolKey{dsl_id, var_cnt});
        if (it == free_pools_.end() || it->second.empty()) return 0ull;
        uint64_t h = it->second.back();
        it->second.pop_back();
        stat_reuses++;
        return h;
    }

    bool can_alloc_new(uint64_t dsl_id, uint32_t var_cnt) const noexcept {
        if (total_live_shadows_ >= kMaxShadowsTotal) return false;
        auto it = live_per_key_.find(DsShadowPoolKey{dsl_id, var_cnt});
        const size_t pk = (it != live_per_key_.end()) ? it->second : 0u;
        return pk < kMaxShadowsPerKey;
    }

    void note_alloc_new(uint64_t dsl_id, uint32_t var_cnt) {
        live_dsls_.insert(dsl_id);
        live_per_key_[DsShadowPoolKey{dsl_id, var_cnt}]++;
        total_live_shadows_++;
        stat_allocs++;
    }

    void retire(uint64_t handle, uint64_t dsl_id, uint32_t var_cnt,
                uint64_t single_q_seq, const uint64_t lane_val[3]) {
        if (handle == 0ull) return;
        DsRetiredShadow r{};
        r.handle = handle;
        r.key = DsShadowPoolKey{dsl_id, var_cnt};
        r.single_q_seq = single_q_seq;
        r.lane_val[0] = lane_val[0];
        r.lane_val[1] = lane_val[1];
        r.lane_val[2] = lane_val[2];
        retired_.push_back(r);
        stat_renames++;
    }

    size_t reap(uint64_t retired_sq_seq, const uint64_t lane_completed[3]) {
        size_t reaped = 0u;
        size_t i = 0u;
        while (i < retired_.size()) {
            const auto& r = retired_[i];
            if (r.single_q_seq <= retired_sq_seq &&
                r.lane_val[0] <= lane_completed[0] &&
                r.lane_val[1] <= lane_completed[1] &&
                r.lane_val[2] <= lane_completed[2]) {
                recycle_or_drop(r);
                retired_[i] = retired_.back();
                retired_.pop_back();
                reaped++;
            } else {
                ++i;
            }
        }
        return reaped;
    }

    void reap_all() {
        for (const auto& r : retired_) recycle_or_drop(r);
        retired_.clear();
    }

    size_t retired_count() const noexcept { return retired_.size(); }
    size_t total_live_shadows() const noexcept { return total_live_shadows_; }
    size_t free_count(uint64_t dsl_id, uint32_t var_cnt) const noexcept {
        auto it = free_pools_.find(DsShadowPoolKey{dsl_id, var_cnt});
        return (it != free_pools_.end()) ? it->second.size() : 0u;
    }

private:
    void recycle_or_drop(const DsRetiredShadow& r) {
        if (live_dsls_.count(r.key.dsl_id) != 0u) {
            auto& fp = free_pools_[r.key];
            if (fp.size() < kMaxShadowsPerKey) {
                fp.push_back(r.handle);
                return;
            }
        }
        if (total_live_shadows_ > 0u) total_live_shadows_--;
        auto it = live_per_key_.find(r.key);
        if (it != live_per_key_.end()) {
            if (it->second > 1u) it->second--;
            else live_per_key_.erase(it);
        }
    }

    std::unordered_map<uint64_t, DsInitSet> metas_;
    std::unordered_set<uint64_t> live_dsls_;
    std::unordered_map<DsShadowPoolKey, std::vector<uint64_t>, DsShadowPoolKeyHash> free_pools_;
    std::unordered_map<DsShadowPoolKey, size_t, DsShadowPoolKeyHash> live_per_key_;
    std::vector<DsRetiredShadow> retired_;
    size_t total_live_shadows_ = 0u;
};

// Returns true if any copy's dstSet is read as srcSet by a strictly later copy
// in the same pDescriptorCopies array (e.g. X->A, A->B), so callers must wait
// rather than renaming A and leaving A->B reading the stale descriptor set.
template <typename CopyDesc>
inline bool has_chained_descriptor_copy(const CopyDesc* cps, size_t count) noexcept {
    if (!cps || count < 2u) return false;
    // O(N) check with zero heap allocations: track distinct prior dstSet handles in a small
    // stack table; return true conservatively if more than 48 distinct destination sets appear.
    constexpr size_t kCap = 64u;
    constexpr size_t kMask = kCap - 1u;
    uint64_t keys[kCap]{};
    bool used[kCap]{};
    size_t n_used = 0u;
    auto to_u64 = [](auto h) noexcept -> uint64_t {
        if constexpr (std::is_pointer_v<std::decay_t<decltype(h)>>) {
            return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h));
        } else {
            return static_cast<uint64_t>(h);
        }
    };
    uint64_t last_dst = 0ull;
    bool has_last_dst = false;
    for (size_t i = 0u; i < count; ++i) {
        const uint64_t s = to_u64(cps[i].srcSet);
        if (i > 0u) {
            if (n_used == 1u && has_last_dst) {
                if (s == last_dst) return true;
            } else {
                size_t p = static_cast<size_t>((s ^ (s >> 17u) ^ (s >> 33u)) * 11400714819323198485ull) & kMask;
                while (used[p]) {
                    if (keys[p] == s) return true;
                    p = (p + 1u) & kMask;
                }
            }
        }
        const uint64_t d = to_u64(cps[i].dstSet);
        if (has_last_dst && d == last_dst) continue;
        size_t p = static_cast<size_t>((d ^ (d >> 17u) ^ (d >> 33u)) * 11400714819323198485ull) & kMask;
        bool found = false;
        while (used[p]) {
            if (keys[p] == d) { found = true; break; }
            p = (p + 1u) & kMask;
        }
        if (!found) {
            if (n_used >= 48u) return true;
            used[p] = true;
            keys[p] = d;
            n_used++;
        }
        last_dst = d;
        has_last_dst = true;
    }
    return false;
}


struct DsRecycleLiveEntry {
    uint64_t handle  = 0ull;
    uint64_t dsl_id  = 0ull;
    uint64_t dsl_gen = 0ull;
};

struct DsRecycleRetiredEntry {
    uint64_t handle      = 0ull;
    uint64_t dsl_id      = 0ull;
    uint64_t dsl_gen     = 0ull;
    uint64_t sq_seq      = 0ull;
    uint64_t lane_val[3] = {0ull, 0ull, 0ull};
    bool     needs_drain = false;
};

// Pure, Vulkan-independent deferred recycler for overwritten non-UAB, non-mutable,
// fixed-count (var_cnt == 0, non-inline-uniform) VkDescriptorSet handles.
// Prevents unbounded VkDescriptorPool growth when DX11/DXVK traces reset a pool and
// reuse the raw VkDescriptorSet pointer as `dsid` on SMCL_OP_ALLOC_DS.
// Keys free lists by a monotonic per-creation `dsl_gen` so destroyed/recreated
// VkDescriptorSetLayout IDs or recycled driver layout pointers can never alias.
class DsRecyclePool {
public:
    static constexpr size_t kMaxFreePerKey = 4096u;
    static constexpr size_t kMaxFreeTotal  = 65536u;
    static constexpr size_t kMaxRetired    = 131072u;

    uint64_t stat_reuses  = 0ull;
    uint64_t stat_retired = 0ull;
    uint64_t stat_reaped  = 0ull;
    uint64_t stat_dropped = 0ull;

    uint64_t on_create_dsl(uint64_t dsl_id) {
        if (active_dsl_gen_.find(dsl_id) != active_dsl_gen_.end()) {
            on_destroy_dsl(dsl_id);
        }
        const uint64_t gen = next_dsl_gen_++;
        active_dsl_gen_[dsl_id] = gen;
        return gen;
    }

    void on_destroy_dsl(uint64_t dsl_id) {
        auto it = active_dsl_gen_.find(dsl_id);
        if (it == active_dsl_gen_.end()) return;
        const uint64_t old_gen = it->second;
        active_dsl_gen_.erase(it);
        auto fit = free_by_gen_.find(old_gen);
        if (fit != free_by_gen_.end()) {
            const size_t n = fit->second.size();
            total_free_ = (total_free_ > n) ? (total_free_ - n) : 0u;
            stat_dropped += n;
            free_by_gen_.erase(fit);
        }
    }

    uint64_t try_pop_free(uint64_t dsl_id) {
        auto git = active_dsl_gen_.find(dsl_id);
        if (git == active_dsl_gen_.end()) return 0ull;
        auto fit = free_by_gen_.find(git->second);
        if (fit == free_by_gen_.end() || fit->second.empty()) return 0ull;
        const uint64_t h = fit->second.back();
        fit->second.pop_back();
        if (total_free_ > 0u) total_free_--;
        stat_reuses++;
        return h;
    }

    void retire_live(uint64_t dsid, uint64_t sq_seq, const uint64_t lane_val[3], bool needs_drain) {
        auto lit = live_.find(dsid);
        if (lit == live_.end()) return;
        const DsRecycleLiveEntry old = lit->second;
        live_.erase(lit);
        if (old.handle == 0ull || !is_gen_live(old.dsl_id, old.dsl_gen)) {
            if (old.handle != 0ull) stat_dropped++;
            return;
        }
        if (retired_.size() >= kMaxRetired) {
            stat_dropped++;
            return;
        }
        DsRecycleRetiredEntry r{};
        r.handle = old.handle;
        r.dsl_id = old.dsl_id;
        r.dsl_gen = old.dsl_gen;
        r.sq_seq = sq_seq;
        r.lane_val[0] = lane_val[0];
        r.lane_val[1] = lane_val[1];
        r.lane_val[2] = lane_val[2];
        r.needs_drain = needs_drain;
        retired_.push_back(r);
        stat_retired++;
    }

    void track_live(uint64_t dsid, uint64_t handle, uint64_t dsl_id) {
        if (handle == 0ull) { live_.erase(dsid); return; }
        auto git = active_dsl_gen_.find(dsl_id);
        if (git == active_dsl_gen_.end()) { live_.erase(dsid); return; }
        live_[dsid] = DsRecycleLiveEntry{handle, dsl_id, git->second};
    }

    void on_rename(uint64_t dsid, uint64_t old_handle, uint64_t new_handle) {
        auto lit = live_.find(dsid);
        if (lit == live_.end() || lit->second.handle != old_handle) return;
        if (new_handle == 0ull) { live_.erase(lit); return; }
        lit->second.handle = new_handle;
    }

    size_t reap(uint64_t retired_sq_seq, const uint64_t lane_cp_reset[3]) {
        size_t reaped = 0u;
        size_t i = 0u;
        while (i < retired_.size()) {
            const auto& r = retired_[i];
            if (!is_gen_live(r.dsl_id, r.dsl_gen)) {
                stat_dropped++;
                retired_[i] = retired_.back();
                retired_.pop_back();
                continue;
            }
            if (!r.needs_drain &&
                r.sq_seq <= retired_sq_seq &&
                r.lane_val[0] <= lane_cp_reset[0] &&
                r.lane_val[1] <= lane_cp_reset[1] &&
                r.lane_val[2] <= lane_cp_reset[2]) {
                push_free_or_drop(r);
                retired_[i] = retired_.back();
                retired_.pop_back();
                reaped++;
            } else {
                ++i;
            }
        }
        stat_reaped += reaped;
        return reaped;
    }

    size_t reap_all() {
        size_t reaped = 0u;
        for (const auto& r : retired_) {
            if (!is_gen_live(r.dsl_id, r.dsl_gen)) {
                stat_dropped++;
            } else {
                push_free_or_drop(r);
                reaped++;
            }
        }
        retired_.clear();
        stat_reaped += reaped;
        return reaped;
    }

    size_t retired_count() const noexcept { return retired_.size(); }
    size_t total_free() const noexcept { return total_free_; }
    size_t live_count() const noexcept { return live_.size(); }
    size_t free_count(uint64_t dsl_id) const noexcept {
        auto git = active_dsl_gen_.find(dsl_id);
        if (git == active_dsl_gen_.end()) return 0u;
        auto fit = free_by_gen_.find(git->second);
        return (fit != free_by_gen_.end()) ? fit->second.size() : 0u;
    }

private:
    bool is_gen_live(uint64_t dsl_id, uint64_t dsl_gen) const noexcept {
        auto git = active_dsl_gen_.find(dsl_id);
        return git != active_dsl_gen_.end() && git->second == dsl_gen;
    }

    void push_free_or_drop(const DsRecycleRetiredEntry& r) {
        if (total_free_ >= kMaxFreeTotal) { stat_dropped++; return; }
        auto& fp = free_by_gen_[r.dsl_gen];
        if (fp.size() >= kMaxFreePerKey) { stat_dropped++; return; }
        fp.push_back(r.handle);
        total_free_++;
    }

    uint64_t next_dsl_gen_ = 1ull;
    std::unordered_map<uint64_t, uint64_t> active_dsl_gen_;
    std::unordered_map<uint64_t, DsRecycleLiveEntry> live_;
    std::unordered_map<uint64_t, std::vector<uint64_t>> free_by_gen_;
    std::vector<DsRecycleRetiredEntry> retired_;
    size_t total_free_ = 0u;
};

} // namespace smrast::replay
