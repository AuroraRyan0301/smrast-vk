#pragma once
// Validated FrameIR Builder & Decoder (Section 5.6 — libsmrast_trace).
// Canonical typed summary + slice table over SMCL packets, shared by
// trace_verify, trace_compiler, compile_verify, and the versioned C ABI.

#include "smrast/trace/trace_scanner.h"
#include "smrast/trace/wire_decoder.h"

#include <cstdint>
#include <string>
#include <vector>

namespace smrast::trace {

struct FrameIrOp {
    uint8_t opcode = 0u;
    size_t byte_offset = 0u;
    size_t byte_length = 0u;
};

inline constexpr uint64_t kSmclPacketMagic = 0x0031304C434D53ull; // "SMCL01\0\0"
inline constexpr size_t   kSmclHeaderBytes = 28u;

struct FrameIrSummary {
    bool valid = false;
    uint64_t magic = 0u;
    uint32_t version = 1u;
    uint32_t flags = 0u;
    uint64_t frame_id = 0u;
    size_t header_bytes = 0u;
    size_t total_bytes = 0u;
    uint64_t record_count = 0u;
    uint64_t pool_ref_count = 0u;
    uint64_t buf_delta_count = 0u;
    uint64_t copy_ds_batches = 0u;
    uint64_t submit_mq_count = 0u;
    uint64_t submit_commit_ok = 0u;
    uint64_t submit_commit_err = 0u;
    uint64_t cb_submit_count = 0u;
    uint64_t destroy_count = 0u;
    std::string error_message;
    std::vector<FrameIrOp> ops;
};

// Decode and structurally validate a raw SMCL packet (magic + header + all records).
// If `record_ops` is true, populates `out.ops` with per-record opcode & byte span.
bool decode_frame_ir(const uint8_t* data, size_t len, FrameIrSummary& out, bool record_ops = false);

// Re-encode a subset of validated FrameIrOps from `src_pkt` into a new valid SMCL packet,
// preserving the original packet header verbatim.
bool reencode_frame_ir_subset(const uint8_t* src_pkt, size_t src_len,
                              const FrameIrSummary& ir,
                              const std::vector<size_t>& keep_op_indices,
                              std::vector<uint8_t>& out_pkt);

} // namespace smrast::trace
