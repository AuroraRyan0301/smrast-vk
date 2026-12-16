#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace smrast::replay {

// Single-writer, multi-reader intrusive copy-on-write pointer.
// Readers only hold immutable copies and decrement refs with acq_rel; the single writer
// checks unique() with acquire before mutating in place, giving strict C++17 happens-before.
template <typename T>
class CowPtr {
    struct Box {
        std::atomic<uint32_t> refs{1u};
        T val;
        Box() : val() {}
        explicit Box(const T& v) : val(v) {}
    };
    Box* p_ = nullptr;

public:
    CowPtr() noexcept = default;
    CowPtr(const CowPtr& o) noexcept : p_(o.p_) {
        if (p_) p_->refs.fetch_add(1u, std::memory_order_relaxed);
    }
    CowPtr(CowPtr&& o) noexcept : p_(o.p_) { o.p_ = nullptr; }
    CowPtr& operator=(const CowPtr& o) noexcept {
        if (this == &o) return *this;
        if (o.p_) o.p_->refs.fetch_add(1u, std::memory_order_relaxed);
        reset();
        p_ = o.p_;
        return *this;
    }
    CowPtr& operator=(CowPtr&& o) noexcept {
        if (this == &o) return *this;
        reset();
        p_ = o.p_;
        o.p_ = nullptr;
        return *this;
    }
    ~CowPtr() noexcept { reset(); }

    void reset() noexcept {
        if (p_) {
            if (p_->refs.fetch_sub(1u, std::memory_order_acq_rel) == 1u) delete p_;
            p_ = nullptr;
        }
    }
    bool unique() const noexcept {
        return p_ && p_->refs.load(std::memory_order_acquire) == 1u;
    }
    const T* get() const noexcept { return p_ ? &p_->val : nullptr; }
    explicit operator bool() const noexcept { return p_ != nullptr; }

    T* mutate() {
        if (!p_) {
            p_ = new Box();
        } else if (!unique()) {
            Box* np = new Box(p_->val);
            reset();
            p_ = np;
        }
        return &p_->val;
    }
};

// Sparse persistent paged array of uint64_t (256 entries = 2 KiB per page).
// Untouched pages remain null; snapshotting is a single atomic increment.
class CowPagedU64 {
public:
    static constexpr size_t kPageShift = 8u;
    static constexpr size_t kPageSize  = 1u << kPageShift;
    static constexpr size_t kPageMask  = kPageSize - 1u;

    struct Page {
        uint64_t v[kPageSize]{};
    };
    struct Dir {
        std::vector<CowPtr<Page>> pages;
        size_t len = 0u;
    };

private:
    CowPtr<Dir> dir_;

public:
    size_t size() const noexcept {
        const Dir* d = dir_.get();
        return d ? d->len : 0u;
    }
    bool empty() const noexcept { return size() == 0u; }
    void clear() noexcept { dir_.reset(); }

    uint64_t get(size_t idx) const noexcept {
        const Dir* d = dir_.get();
        if (!d || idx >= d->len) return 0ull;
        const size_t pi = idx >> kPageShift;
        if (pi >= d->pages.size()) return 0ull;
        const Page* pg = d->pages[pi].get();
        return pg ? pg->v[idx & kPageMask] : 0ull;
    }

    void set(size_t idx, uint64_t val) {
        if (get(idx) == val) return;
        Dir* d = dir_.mutate();
        const size_t need = idx + 1u;
        if (need > d->len) d->len = need;
        const size_t pi = idx >> kPageShift;
        if (pi >= d->pages.size()) d->pages.resize(pi + 1u);
        Page* pg = d->pages[pi].mutate();
        pg->v[idx & kPageMask] = val;
    }

    void set_range(size_t start, const uint64_t* vals, size_t cnt) {
        if (!vals || cnt == 0u) return;
        Dir* d = dir_.mutate();
        const size_t need = start + cnt;
        if (need > d->len) d->len = need;
        const size_t need_pages = (need + kPageMask) >> kPageShift;
        if (need_pages > d->pages.size()) d->pages.resize(need_pages);
        size_t rem = cnt, pos = start, src = 0u;
        while (rem > 0u) {
            const size_t pi = pos >> kPageShift;
            const size_t off = pos & kPageMask;
            const size_t take = std::min(rem, kPageSize - off);
            const Page* cpg = d->pages[pi].get();
            bool diff = false;
            if (!cpg) {
                for (size_t k = 0u; k < take; ++k) {
                    if (vals[src + k] != 0ull) { diff = true; break; }
                }
            } else {
                diff = (std::memcmp(cpg->v + off, vals + src, take * sizeof(uint64_t)) != 0);
            }
            if (diff) {
                Page* pg = d->pages[pi].mutate();
                std::memcpy(pg->v + off, vals + src, take * sizeof(uint64_t));
            }
            pos += take;
            src += take;
            rem -= take;
        }
    }

    // Iterate non-zero entries in [lo, hi); return false from fn(idx, val) to stop early.
    template <typename Fn>
    bool for_each_nonzero(size_t lo, size_t hi, Fn&& fn) const {
        const Dir* d = dir_.get();
        if (!d) return true;
        const size_t end = std::min(hi, d->len);
        if (lo >= end) return true;
        size_t pi = lo >> kPageShift;
        const size_t end_pi = (end + kPageMask) >> kPageShift;
        for (; pi < end_pi && pi < d->pages.size(); ++pi) {
            const Page* pg = d->pages[pi].get();
            if (!pg) continue;
            const size_t base = pi << kPageShift;
            const size_t s0 = (base < lo) ? (lo - base) : 0u;
            const size_t s1 = std::min(kPageSize, end - base);
            for (size_t s = s0; s < s1; ++s) {
                const uint64_t val = pg->v[s];
                if (val != 0ull) {
                    if (!fn(base + s, val)) return false;
                }
            }
        }
        return true;
    }
};

// Persistent binding list for a single descriptor set (typically 1..8 image bindings).
class CowDsBindings {
public:
    struct Entry {
        uint32_t binding = 0u;
        CowPagedU64 arr;
    };

private:
    CowPtr<std::vector<Entry>> list_;

public:
    const CowPagedU64* find(uint32_t binding) const noexcept {
        const auto* v = list_.get();
        if (!v) return nullptr;
        for (const auto& e : *v) {
            if (e.binding == binding) return &e.arr;
        }
        return nullptr;
    }

    CowPagedU64& get_or_add(uint32_t binding) {
        auto* v = list_.mutate();
        for (auto& e : *v) {
            if (e.binding == binding) return e.arr;
        }
        v->push_back(Entry{binding, CowPagedU64{}});
        return v->back().arr;
    }

    template <typename Fn>
    void for_each(Fn&& fn) const {
        const auto* v = list_.get();
        if (!v) return;
        for (const auto& e : *v) fn(e.binding, e.arr);
    }

    bool empty() const noexcept {
        const auto* v = list_.get();
        return !v || v->empty();
    }
    void clear() noexcept { list_.reset(); }
};

// Persistent 2-level 64x64 (4096-leaf) hash trie keyed by uint64_t.
// snapshot() copies a single CowPtr (O(1)). Mutations only clone the single path from root to leaf
// if shared with an outstanding snapshot; once cloned, further mutations in the same epoch are in-place.
template <typename V>
class CowHashMap {
    struct Leaf {
        std::vector<std::pair<uint64_t, V>> items;
    };
    struct L2 {
        std::array<CowPtr<Leaf>, 64> ch{};
    };
    struct L1 {
        std::array<CowPtr<L2>, 64> ch{};
    };
    CowPtr<L1> root_;

    static inline uint64_t hash_k(uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    }

public:
    void clear() noexcept { root_.reset(); }
    bool empty() const noexcept { return !root_; }
    CowHashMap snapshot() const noexcept { return *this; }

    const V* find(uint64_t k) const noexcept {
        const L1* l1 = root_.get();
        if (!l1) return nullptr;
        const uint64_t h = hash_k(k);
        const L2* l2 = l1->ch[h & 63u].get();
        if (!l2) return nullptr;
        const Leaf* lf = l2->ch[(h >> 6) & 63u].get();
        if (!lf) return nullptr;
        for (const auto& kv : lf->items) {
            if (kv.first == k) return &kv.second;
        }
        return nullptr;
    }

    void set(uint64_t k, const V& v) {
        const uint64_t h = hash_k(k);
        Leaf* lf = root_.mutate()->ch[h & 63u].mutate()->ch[(h >> 6) & 63u].mutate();
        for (auto& kv : lf->items) {
            if (kv.first == k) { kv.second = v; return; }
        }
        lf->items.emplace_back(k, v);
    }

    V& get_or_emplace(uint64_t k, const V& def = V{}) {
        const uint64_t h = hash_k(k);
        Leaf* lf = root_.mutate()->ch[h & 63u].mutate()->ch[(h >> 6) & 63u].mutate();
        for (auto& kv : lf->items) {
            if (kv.first == k) return kv.second;
        }
        lf->items.emplace_back(k, def);
        return lf->items.back().second;
    }

    void erase(uint64_t k) {
        if (!find(k)) return;
        const uint64_t h = hash_k(k);
        Leaf* lf = root_.mutate()->ch[h & 63u].mutate()->ch[(h >> 6) & 63u].mutate();
        for (size_t i = 0u; i < lf->items.size(); ++i) {
            if (lf->items[i].first == k) {
                if (i + 1u < lf->items.size()) lf->items[i] = std::move(lf->items.back());
                lf->items.pop_back();
                return;
            }
        }
    }
};

} // namespace smrast::replay
