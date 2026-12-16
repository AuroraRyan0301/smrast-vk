#pragma once
// ts_interval.h — Pure GPU-free helpers for oversized CB chunk splitting and
// CmdWriteTimestamp interval merging (GPU-active vs scheduling-bubble telemetry).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace smrast::common {

struct SmCbChunk {
    size_t offset = 0u;
    size_t count = 0u;
};

inline void sm_compute_cb_chunks(size_t total, size_t max_chunk, std::vector<SmCbChunk>& out) {
    out.clear();
    if (total == 0u) return;
    const size_t cap = std::max<size_t>(1u, max_chunk);
    out.reserve((total + cap - 1u) / cap);
    for (size_t off = 0u; off < total; off += cap) {
        out.push_back({off, std::min(cap, total - off)});
    }
}

struct SmGpuTsRawTick {
    uint64_t fid = 0ull;
    uint64_t t0 = 0ull;
    uint64_t t1 = 0ull;
    uint8_t lane = 0u;
};

struct SmGpuTsInterval {
    uint64_t fid = 0ull;
    uint64_t start_ns = 0ull;
    uint64_t end_ns = 0ull;
    uint8_t lane = 0u;
};

// Normalize raw GPU timestamp ticks relative to the earliest t0 in modular order so
// out-of-order cross-lane fence reaping never wraps and drops earlier intervals.
inline void sm_normalize_gpu_ts_raw_ticks(const std::vector<SmGpuTsRawTick>& raw,
                                          uint32_t valid_bits,
                                          double timestamp_period_ns,
                                          std::vector<SmGpuTsInterval>& out) {
    out.clear();
    if (raw.empty() || valid_bits == 0u || timestamp_period_ns <= 0.0) return;
    const uint64_t mask = (valid_bits >= 64u) ? ~0ull : ((1ull << valid_bits) - 1ull);
    const uint64_t half = (valid_bits >= 64u) ? (1ull << 63) : (1ull << (valid_bits - 1u));
    struct ValidTick { uint64_t fid, t0, dt; uint8_t lane; };
    std::vector<ValidTick> vt;
    vt.reserve(raw.size());
    for (const auto& r : raw) {
        const uint64_t t0 = r.t0 & mask;
        const uint64_t t1 = r.t1 & mask;
        const uint64_t dt = (t1 - t0) & mask;
        if (dt >= half) continue;
        vt.push_back({r.fid, t0, dt, r.lane});
    }
    if (vt.empty()) return;
    const uint64_t anchor = vt[0].t0;
    uint64_t max_back = 0ull;
    for (const auto& v : vt) {
        const uint64_t fwd = (v.t0 - anchor) & mask;
        if (fwd >= half) {
            const uint64_t back = (anchor - v.t0) & mask;
            if (back > max_back) max_back = back;
        }
    }
    const uint64_t origin = (anchor - max_back) & mask;
    out.reserve(vt.size());
    for (const auto& v : vt) {
        const uint64_t rel0 = (v.t0 - origin) & mask;
        const uint64_t ns0 = static_cast<uint64_t>(static_cast<double>(rel0) * timestamp_period_ns);
        const uint64_t ns1 = static_cast<uint64_t>(static_cast<double>(rel0 + v.dt) * timestamp_period_ns);
        out.push_back({v.fid, ns0, ns1, v.lane});
    }
}

struct SmGpuTsSummary {
    bool valid = false;
    size_t samples = 0u;
    double active_total_ms = 0.0;
    double span_total_ms = 0.0;
    double bubble_total_ms = 0.0;
    double active_ms = 0.0;        // Per-frame mean merged GPU-active time (ms)
    double active_median_ms = 0.0; // Per-frame median merged GPU-active time (ms)
    double bubble_ms = 0.0;        // Per-frame mean GPU scheduling bubble (span - active, ms)
    double bubble_median_ms = 0.0; // Per-frame median GPU scheduling bubble (ms)
    double span_ms = 0.0;          // Per-frame mean GPU timeline span (ms)
};

namespace detail {
inline void merge_intervals_ns(std::vector<std::pair<uint64_t, uint64_t>>& ivs,
                               uint64_t& out_active_ns,
                               uint64_t& out_span_ns) {
    out_active_ns = 0ull;
    out_span_ns = 0ull;
    if (ivs.empty()) return;
    std::sort(ivs.begin(), ivs.end());
    uint64_t cur_s = ivs[0].first;
    uint64_t cur_e = ivs[0].second;
    const uint64_t min_s = cur_s;
    uint64_t max_e = cur_e;
    for (size_t i = 1u; i < ivs.size(); ++i) {
        if (ivs[i].first <= cur_e) {
            if (ivs[i].second > cur_e) cur_e = ivs[i].second;
        } else {
            out_active_ns += (cur_e - cur_s);
            cur_s = ivs[i].first;
            cur_e = ivs[i].second;
        }
        if (cur_e > max_e) max_e = cur_e;
    }
    out_active_ns += (cur_e - cur_s);
    out_span_ns = (max_e >= min_s) ? (max_e - min_s) : 0ull;
}

inline double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}
} // namespace detail

inline SmGpuTsSummary sm_summarize_gpu_ts_intervals(const std::vector<SmGpuTsInterval>& intervals,
                                                    size_t frame_count) {
    SmGpuTsSummary s{};
    std::vector<std::pair<uint64_t, uint64_t>> all;
    all.reserve(intervals.size());
    std::unordered_map<uint64_t, std::vector<std::pair<uint64_t, uint64_t>>> by_fid;
    for (const auto& iv : intervals) {
        if (iv.end_ns < iv.start_ns) continue;
        all.emplace_back(iv.start_ns, iv.end_ns);
        if (iv.fid != 0ull) by_fid[iv.fid].emplace_back(iv.start_ns, iv.end_ns);
    }
    if (all.empty()) return s;
    uint64_t tot_act = 0ull, tot_span = 0ull;
    detail::merge_intervals_ns(all, tot_act, tot_span);
    const uint64_t tot_bub = (tot_span > tot_act) ? (tot_span - tot_act) : 0ull;
    const double nf = static_cast<double>(std::max<size_t>(1u, frame_count ? frame_count : std::max<size_t>(1u, by_fid.size())));
    s.valid = true;
    s.samples = all.size();
    s.active_total_ms = static_cast<double>(tot_act) * 1e-6;
    s.span_total_ms = static_cast<double>(tot_span) * 1e-6;
    s.bubble_total_ms = static_cast<double>(tot_bub) * 1e-6;
    s.active_ms = s.active_total_ms / nf;
    s.span_ms = s.span_total_ms / nf;
    s.bubble_ms = s.bubble_total_ms / nf;

    if (!by_fid.empty()) {
        std::vector<double> fa, fb;
        fa.reserve(by_fid.size());
        fb.reserve(by_fid.size());
        for (auto& kv : by_fid) {
            uint64_t a = 0ull, sp = 0ull;
            detail::merge_intervals_ns(kv.second, a, sp);
            const uint64_t b = (sp > a) ? (sp - a) : 0ull;
            fa.push_back(static_cast<double>(a) * 1e-6);
            fb.push_back(static_cast<double>(b) * 1e-6);
        }
        s.active_median_ms = detail::median_of(std::move(fa));
        s.bubble_median_ms = detail::median_of(std::move(fb));
    } else {
        s.active_median_ms = s.active_ms;
        s.bubble_median_ms = s.bubble_ms;
    }
    return s;
}

} // namespace smrast::common
