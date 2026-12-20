#pragma once

#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace smrast {

struct ShaderExecRecord {
    std::string tag;
    std::string name;
    uint32_t seq_id = 0u;
    uint32_t mode = 0u;
    uint32_t subgroup_size = 32u;
    uint64_t register_count = 0ull;
    uint64_t local_mem_bytes = 0ull;
    uint64_t shared_mem_bytes = 0ull;
    uint64_t binary_size_bytes = 0ull;
    uint64_t max_occ_warps = 0ull;
    double   max_occ_pct = 0.0;
};

struct ShaderOccEstimate {
    uint64_t warps = 0ull;
    double   pct = 0.0;
};

// Compute theoretical SM warp occupancy for a 256-thread (8-warp) compute CTA given
// per-thread register count, total SM register file (65536 on Ampere/Ada/Hopper/Blackwell),
// and max resident warps per SM (48 on Ampere GA10x/Ada AD10x, 64 on Hopper/Blackwell).
inline ShaderOccEstimate estimate_cta_occupancy(uint64_t regs,
                                                uint64_t wg_threads = 256ull,
                                                uint64_t shared_mem_bytes = 0ull,
                                                uint64_t max_warps_per_sm = 48ull,
                                                uint64_t max_smem_per_sm = 101376ull,
                                                uint64_t max_ctas_per_sm = 16ull) noexcept {
    const uint64_t warps_per_cta = (wg_threads + 31ull) / 32ull;
    if (regs == 0u || warps_per_cta == 0u || max_warps_per_sm < warps_per_cta) return {0ull, 0.0};
    const uint64_t r_al = ((regs + 7u) / 8u) * 8u;
    const uint64_t w_reg = 65536ull / (r_al * 32ull);
    uint64_t ctas = std::min<uint64_t>(max_ctas_per_sm, max_warps_per_sm / warps_per_cta);
    ctas = std::min<uint64_t>(ctas, w_reg / warps_per_cta);
    if (shared_mem_bytes > 0ull && max_smem_per_sm > 0ull) {
        const uint64_t sm_al = ((shared_mem_bytes + 127ull) / 128ull) * 128ull;
        ctas = std::min<uint64_t>(ctas, max_smem_per_sm / sm_al);
    }
    const uint64_t warps = ctas * warps_per_cta;
    const double pct = 100.0 * (double)warps / (double)max_warps_per_sm;
    return {warps, pct};
}

inline ShaderOccEstimate estimate_cta256_occupancy(uint64_t regs, uint64_t max_warps_per_sm = 48ull) noexcept {
    return estimate_cta_occupancy(regs, 256ull, 0ull, max_warps_per_sm, 0ull, 16ull);
}

inline std::string json_escape_str(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 4u);
    for (char ch : in) {
        if (ch == '"' || ch == '\\') { out.push_back('\\'); out.push_back(ch); }
        else if (ch >= 0x20) out.push_back(ch);
    }
    return out;
}

class ShaderTelemetryCollector {
public:
    void set_json_path(const std::string& path) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (fp_) { std::fclose(fp_); fp_ = nullptr; }
        json_path_ = path;
        if (!json_path_.empty()) {
            fp_ = std::fopen(json_path_.c_str(), "wb");
        }
    }

    ~ShaderTelemetryCollector() {
        std::lock_guard<std::mutex> lk(mtx_);
        if (fp_) { std::fclose(fp_); fp_ = nullptr; }
    }

    void record(const ShaderExecRecord& rec) {
        std::lock_guard<std::mutex> lk(mtx_);
        recs_.push_back(rec);
        if (fp_) {
            std::fprintf(fp_,
                "{\"tag\":\"%s\",\"name\":\"%s\",\"seq\":%u,\"mode\":%u,\"sg\":%u,\"regs\":%llu,\"local_mem\":%llu,\"shared_mem\":%llu,\"bin_bytes\":%llu,\"occ_warps\":%llu,\"occ_pct\":%.1f}\n",
                json_escape_str(rec.tag).c_str(), json_escape_str(rec.name).c_str(),
                rec.seq_id, rec.mode, rec.subgroup_size,
                (unsigned long long)rec.register_count,
                (unsigned long long)rec.local_mem_bytes,
                (unsigned long long)rec.shared_mem_bytes,
                (unsigned long long)rec.binary_size_bytes,
                (unsigned long long)rec.max_occ_warps,
                rec.max_occ_pct);
            std::fflush(fp_);
        }
    }

    struct Summary {
        size_t total_shaders = 0u;
        size_t spilling_shaders = 0u;
        uint64_t max_regs = 0ull;
        uint64_t total_local_mem = 0ull;
        std::string worst_name;
    };

    Summary summarize() const {
        std::lock_guard<std::mutex> lk(mtx_);
        Summary s{};
        s.total_shaders = recs_.size();
        for (const auto& r : recs_) {
            if (r.local_mem_bytes > 0ull) {
                s.spilling_shaders++;
                s.total_local_mem += r.local_mem_bytes;
            }
            if (r.register_count > s.max_regs) {
                s.max_regs = r.register_count;
                s.worst_name = r.tag + ":" + (r.name.empty() ? ("#" + std::to_string(r.seq_id)) : r.name);
            }
        }
        return s;
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mtx_);
        recs_.clear();
    }

private:
    mutable std::mutex mtx_;
    std::vector<ShaderExecRecord> recs_;
    std::string json_path_;
    FILE* fp_ = nullptr;
};

} // namespace smrast
