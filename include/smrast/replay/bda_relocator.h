#pragma once
// Cross-GPU Buffer Device Address (BDA) & Ray-Tracing SBT Handle Relocator (P1-01).
// Extracted from tools/smrast_replay.cpp so address/handle relocation can be unit-tested
// independently of Vulkan ICD initialization.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace smrast::replay {

struct BdaRange {
    uint64_t rec_start = 0;
    uint64_t rec_end = 0;
    uint64_t live_start = 0;
};

class BdaRelocator {
public:
    void clear() {
        ranges_.clear();
        min_rec_ = UINT64_MAX;
        max_rec_ = 0;
        sbt_remap_.clear();
        sbt_handle_sz_ = 32u;
    }

    bool empty() const noexcept { return ranges_.empty(); }
    bool sbt_empty() const noexcept { return sbt_remap_.empty(); }
    bool has_any() const noexcept { return !ranges_.empty() || !sbt_remap_.empty(); }
    size_t bda_count() const noexcept { return ranges_.size(); }
    const std::vector<BdaRange>& ranges() const noexcept { return ranges_; }

    void set_sbt_handle_size(uint32_t sz) noexcept { sbt_handle_sz_ = sz; }
    uint32_t sbt_handle_size() const noexcept { return sbt_handle_sz_; }

    void register_sbt_remap(const std::string& rec_handle, std::vector<uint8_t> live_handle) {
        sbt_remap_[rec_handle] = std::move(live_handle);
    }

    void register_bda(uint64_t rec_bda, uint64_t sz, uint64_t live_bda) {
        if (rec_bda == 0 || live_bda == 0) return;
        const uint64_t eff_sz = sz ? sz : 65536ull;
        const uint64_t rec_end = rec_bda + eff_sz;
        for (auto& r : ranges_) {
            if (r.rec_start == rec_bda) {
                r.rec_end = std::max(r.rec_end, rec_end);
                r.live_start = live_bda;
                max_rec_ = std::max(max_rec_, r.rec_end);
                return;
            }
        }
        ranges_.push_back({rec_bda, rec_end, live_bda});
        min_rec_ = std::min(min_rec_, rec_bda);
        max_rec_ = std::max(max_rec_, rec_end);
    }

    uint64_t translate_addr(uint64_t a) const noexcept {
        if (a == 0ull || ranges_.empty() || a < min_rec_ || a >= max_rec_) return a;
        for (const auto& r : ranges_) {
            if (a >= r.rec_start && a < r.rec_end) return r.live_start + (a - r.rec_start);
        }
        return a;
    }

    // Copy src -> dst while scanning only cached src (never reads dst, safe & fast for WC BAR mappings).
    uint64_t copy_and_relocate_bda_bytes(uint8_t* dst, const uint8_t* src, size_t len) const {
        if (len == 0) return 0ull;
        if (dst != src) std::memcpy(dst, src, len);
        if (ranges_.empty() || len < 8 || min_rec_ >= max_rec_) return 0ull;
        const uint64_t span = max_rec_ - min_rec_;
        uint64_t patched = 0ull;
        for (size_t off = 0; off + 8 <= len; off += 4) {
            uint64_t v = 0;
            std::memcpy(&v, src + off, 8);
            if (v - min_rec_ >= span) continue;
            for (const auto& r : ranges_) {
                if (v >= r.rec_start && v < r.rec_end) {
                    uint64_t nv = r.live_start + (v - r.rec_start);
                    std::memcpy(dst + off, &nv, 8);
                    patched++;
                    off += 4;
                    break;
                }
            }
        }
        return patched;
    }

    uint64_t relocate_bda_bytes(uint8_t* data, size_t len) const {
        return copy_and_relocate_bda_bytes(data, data, len);
    }

    uint64_t patch_sbt_handles(uint8_t* data, size_t len) const {
        if (sbt_remap_.empty() || sbt_handle_sz_ == 0 || len < sbt_handle_sz_) return 0ull;
        uint64_t patched = 0ull;
        const size_t hsz = sbt_handle_sz_;
        for (size_t off = 0; off + hsz <= len; off += 16u) {
            std::string key(reinterpret_cast<const char*>(data + off), hsz);
            auto it = sbt_remap_.find(key);
            if (it != sbt_remap_.end() && it->second.size() == hsz) {
                std::memcpy(data + off, it->second.data(), hsz);
                patched++;
                if (hsz > 16u) off += (hsz - 16u);
            }
        }
        return patched;
    }

private:
    std::vector<BdaRange> ranges_;
    uint64_t min_rec_ = UINT64_MAX;
    uint64_t max_rec_ = 0;
    uint32_t sbt_handle_sz_ = 32u;
    std::unordered_map<std::string, std::vector<uint8_t>> sbt_remap_;
};

} // namespace smrast::replay
