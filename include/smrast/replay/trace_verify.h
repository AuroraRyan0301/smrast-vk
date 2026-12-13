#pragma once
// Offline SMCL trace directory decoder & integrity verifier extracted from smrast_replay.cpp (P1-01/P1-02).

#include <cstdint>
#include <string>
#include <vector>

namespace smrast::replay {

struct TraceVerifyStats {
    uint64_t frames = 0;
    uint64_t gops = 0;
    uint64_t raw_bytes = 0;
    uint64_t draws = 0;
    uint64_t dispatches = 0;
    uint64_t copies = 0;
    uint64_t buf_deltas = 0;
    uint64_t buf_delta_bytes = 0;
    uint64_t pool_refs = 0;
    uint64_t pool_missing = 0;
    uint64_t rp_begins = 0;
    uint64_t rp_repeats = 0;
    uint64_t cb_submits = 0;
    uint64_t presents = 0;
    uint64_t sparse_binds = 0;
    uint64_t copy_ds = 0;
    uint64_t destroys = 0;
    uint64_t decode_errors = 0;
};

int run_trace_verify(const std::string& dir,
                     const std::string& pool_dir,
                     const std::vector<std::string>& init_chunk_files,
                     const std::vector<std::string>& frame_files,
                     const std::vector<std::string>& gop_files,
                     bool verify_mem,
                     uint64_t max_frames,
                     TraceVerifyStats* out_stats = nullptr);

} // namespace smrast::replay
