#pragma once
// Validated SMCL Wire Reader & Metadata Pre-Scanner (P0-03 / P0-05 / P1-02).
// Single canonical checked reader shared by smrast_trace_graph, smrast_trace_compile, and smrast_replay.

#include "smrast/sync/sync_graph.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace smrast::trace {

struct CheckedCursor {
    const uint8_t* p = nullptr;
    size_t len = 0;
    size_t off = 0;
    bool ok = true;

    size_t remaining() const noexcept { return (ok && off <= len) ? (len - off) : 0u; }

    bool need(size_t n) noexcept {
        if (!ok || n > remaining()) { ok = false; return false; }
        return true;
    }

    bool skip(size_t n) noexcept {
        if (!need(n)) return false;
        off += n;
        return true;
    }

    bool skip_array(uint64_t count, uint64_t stride) noexcept {
        if (!ok) return false;
        if (stride != 0u && count > UINT64_MAX / stride) { ok = false; return false; }
        const uint64_t bytes = count * stride;
        if (bytes > remaining()) { ok = false; return false; }
        off += static_cast<size_t>(bytes);
        return true;
    }

    const uint8_t* bytes(size_t n) noexcept {
        if (!need(n)) return nullptr;
        const uint8_t* r = p + off;
        off += n;
        return r;
    }

    template <typename T>
    T read_le() noexcept {
        T v{};
        if (!ok || sizeof(T) > remaining()) { ok = false; return v; }
        std::memcpy(&v, p + off, sizeof(T));
        off += sizeof(T);
        return v;
    }

    template <typename T>
    bool pod(T& dst) noexcept {
        const uint8_t* b = bytes(sizeof(T));
        if (!b) return false;
        std::memcpy(&dst, b, sizeof(T));
        return true;
    }

    uint8_t  u8()  noexcept { return read_le<uint8_t>(); }
    uint32_t u32() noexcept { return read_le<uint32_t>(); }
    int32_t  i32() noexcept { return read_le<int32_t>(); }
    uint64_t u64() noexcept { return read_le<uint64_t>(); }

    std::string str() {
        uint32_t n = u32();
        const uint8_t* s = bytes(n);
        return (s && n) ? std::string(reinterpret_cast<const char*>(s), n) : std::string();
    }
};

struct TraceScanSummary {
    bool ok = false;
    uint64_t init_files = 0;
    uint64_t frame_files = 0;
    uint64_t gop_files = 0;
    uint64_t frames_scanned = 0;
    uint64_t total_records = 0;
    uint64_t mq_submits = 0;
    uint64_t mq_v2_submits = 0;
    uint64_t sq_submits = 0;
    uint64_t sparse_mq_submits = 0;
    uint64_t host_signals = 0;
    uint64_t host_waits = 0;
    uint64_t acquire_syncs = 0;
    uint64_t present_syncs = 0;
    uint64_t semaphores_created = 0;
    uint64_t queues_registered = 0;
    uint64_t decode_errors = 0;
    std::string error_detail;
};

// Scan a single raw SMCL stream buffer (starting at byte 0, 28-byte header already validated or skipped)
// and populate `graph` with all queue registrations, semaphore lifecycles, host signals, and submits.
bool scan_smcl_stream_into_sync_graph(const uint8_t* data, size_t len, uint64_t frame_id,
                                      smrast::sync::SyncGraph& graph, TraceScanSummary& summary);

// Read-only metadata pre-scan of an entire trace directory (init + init_chunks + frames or GOPs).
bool scan_trace_dir_to_sync_graph(const std::string& trace_dir,
                                  smrast::sync::SyncGraph& graph,
                                  TraceScanSummary& summary);

} // namespace smrast::trace
