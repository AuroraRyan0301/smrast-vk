#pragma once
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_set>

namespace smrast::replay {

// Parses a comma-separated list of unsigned frame IDs and inclusive A-B ranges
// (e.g. "10,20-25,100-100") into `out`. Updates `*out_max` if provided (using a
// non-empty `out` precondition: pass `had_existing = !out.empty()` implicitly).
// Rejects malformed tokens, reversed ranges (B < A), uint64 overflow, and specs
// whose expanded total would exceed `max_total`.
inline bool parse_dump_frames_spec(const std::string& spec,
                                   std::unordered_set<uint64_t>& out,
                                   uint64_t* out_max = nullptr,
                                   std::string* err = nullptr,
                                   size_t max_total = 4u * 1024u * 1024u) {
    auto parse_u64 = [](const std::string& s, uint64_t& val) noexcept -> bool {
        if (s.empty()) return false;
        for (char ch : s) {
            if (ch < '0' || ch > '9') return false;
        }
        errno = 0;
        char* end = nullptr;
        unsigned long long v = std::strtoull(s.c_str(), &end, 10);
        if (errno == ERANGE || end != s.c_str() + s.size()) return false;
        val = static_cast<uint64_t>(v);
        return true;
    };

    bool has_max = !out.empty();
    uint64_t cur_max = (out_max && has_max) ? *out_max : 0ull;
    if (has_max && !out_max) {
        cur_max = 0ull;
    }

    std::stringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        const size_t dash = tok.find('-');
        uint64_t lo = 0ull, hi = 0ull;
        if (dash == std::string::npos) {
            if (!parse_u64(tok, lo)) {
                if (err) *err = "invalid frame id '" + tok + "'";
                return false;
            }
            hi = lo;
        } else {
            if (tok.find('-', dash + 1u) != std::string::npos) {
                if (err) *err = "invalid range '" + tok + "'";
                return false;
            }
            if (!parse_u64(tok.substr(0u, dash), lo) || !parse_u64(tok.substr(dash + 1u), hi)) {
                if (err) *err = "invalid range '" + tok + "'";
                return false;
            }
            if (hi < lo) {
                if (err) *err = "reversed range '" + tok + "'";
                return false;
            }
        }
        if (lo == hi && out.find(lo) != out.end()) {
            if (!has_max || hi > cur_max) { cur_max = hi; has_max = true; }
            continue;
        }
        const uint64_t span_m1 = hi - lo;
        const uint64_t budget = (out.size() <= max_total) ? static_cast<uint64_t>(max_total - out.size()) : 0ull;
        if (span_m1 >= budget) {
            if (err) *err = "dump-frames range '" + tok + "' exceeds limit of " + std::to_string(max_total) + " frames";
            return false;
        }
        out.reserve(out.size() + static_cast<size_t>(span_m1 + 1ull));
        for (uint64_t f = lo; ; ++f) {
            out.insert(f);
            if (f == hi) break;
        }
        if (!has_max || hi > cur_max) {
            cur_max = hi;
            has_max = true;
        }
    }
    if (out_max && has_max) *out_max = cur_max;
    return true;
}

// Returns true when `fid` is the final frame of a contiguous --dump-frames
// segment (i.e. `fid + 1` is not requested), so pending present/tap readbacks
// and AsyncTapWriter jobs should be flushed instead of staying queued across
// an arbitrarily long non-dumped gap.
inline bool should_flush_dump_segment(bool dumped_this_frame,
                                      uint64_t fid,
                                      const std::unordered_set<uint64_t>& dump_set,
                                      bool device_lost,
                                      bool in_steady_state) noexcept {
    if (!dumped_this_frame || dump_set.empty() || device_lost || in_steady_state) return false;
    if (fid == std::numeric_limits<uint64_t>::max()) return true;
    return dump_set.find(fid + 1ull) == dump_set.end();
}

} // namespace smrast::replay
