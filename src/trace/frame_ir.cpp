#include "smrast/trace/frame_ir.h"

#include <cstring>

namespace smrast::trace {

namespace {

struct FrameIrCollector final : SmclWireCallbacks {
    FrameIrSummary& out;
    const CheckedCursor& cur;
    bool record_ops = false;
    size_t last_off = 0u;

    FrameIrCollector(FrameIrSummary& s, const CheckedCursor& c, bool rec)
        : out(s), cur(c), record_ops(rec), last_off(c.off) {}

    void on_record(uint8_t op) override {
        out.record_count++;
        if (record_ops) {
            if (!out.ops.empty()) {
                out.ops.back().byte_length = last_off - out.ops.back().byte_offset;
            }
            FrameIrOp item{};
            item.opcode = op;
            item.byte_offset = last_off;
            item.byte_length = 0u;
            out.ops.push_back(item);
        }
        last_off = cur.off;
    }

    void on_pool_ref(const char*, uint64_t, uint64_t) override { out.pool_ref_count++; }
    void on_pool_mem_ref(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, const char*) override { out.pool_ref_count++; }
    void on_buf_delta(uint64_t, uint64_t, const uint8_t*, uint32_t, bool) override { out.buf_delta_count++; }
    void on_destroy(uint8_t, uint64_t) override { out.destroy_count++; }
    void on_copy_ds(uint32_t) override { out.copy_ds_batches++; }
    void on_cb_submit(uint64_t, uint64_t, uint32_t) override { out.cb_submit_count++; }
    void on_sq_cb_submit(uint64_t, uint64_t, uint32_t) override { out.cb_submit_count++; }
    void on_submit_mq(uint64_t, uint64_t, uint8_t, bool,
                      const std::vector<SmClSemOpV2>&,
                      const std::vector<SmClSemOpV2>&, uint32_t) override {
        out.submit_mq_count++;
    }
    void on_submit_commit(uint64_t, int32_t vk_result) override {
        if (vk_result == 0) out.submit_commit_ok++;
        else out.submit_commit_err++;
    }
    void on_unknown_op(uint8_t op, size_t offset) override {
        out.error_message = "unknown SMCL opcode 0x" + std::to_string(static_cast<unsigned>(op)) +
                            " at offset " + std::to_string(offset);
    }
};

} // namespace

bool decode_frame_ir(const uint8_t* data, size_t len, FrameIrSummary& out, bool record_ops) {
    out = FrameIrSummary{};
    out.total_bytes = len;
    if (!data || len < kSmclHeaderBytes) {
        out.error_message = "packet shorter than 28-byte SMCL01 header";
        return false;
    }
    CheckedCursor c{data, len, 0u};
    const uint64_t magic = c.u64();
    const uint64_t fid = c.u64();
    const uint32_t flags = c.u32();
    (void)c.u32();
    (void)c.u32();
    if (!c.ok) {
        out.error_message = "truncated SMCL01 header";
        return false;
    }
    if (magic != kSmclPacketMagic) {
        out.error_message = "bad SMCL01 magic";
        return false;
    }
    out.magic = magic;
    out.version = 1u;
    out.flags = flags;
    out.frame_id = fid;
    out.header_bytes = c.off;

    // Decode record stream; note on_record fires immediately after consuming opcode byte,
    // so op start offset is cur.off - 1.
    struct ExactOffsetCollector final : SmclWireCallbacks {
        FrameIrSummary& out;
        const CheckedCursor& cur;
        bool record_ops = false;
        ExactOffsetCollector(FrameIrSummary& s, const CheckedCursor& c, bool rec)
            : out(s), cur(c), record_ops(rec) {}
        void on_record(uint8_t op) override {
            out.record_count++;
            if (record_ops) {
                const size_t op_start = (cur.off > 0u) ? (cur.off - 1u) : 0u;
                if (!out.ops.empty()) {
                    out.ops.back().byte_length = op_start - out.ops.back().byte_offset;
                }
                out.ops.push_back(FrameIrOp{op, op_start, 0u});
            }
        }
        void on_pool_ref(const char*, uint64_t, uint64_t) override { out.pool_ref_count++; }
        void on_pool_mem_ref(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, const char*) override { out.pool_ref_count++; }
        void on_buf_delta(uint64_t, uint64_t, const uint8_t*, uint32_t, bool) override { out.buf_delta_count++; }
        void on_destroy(uint8_t, uint64_t) override { out.destroy_count++; }
        void on_copy_ds(uint32_t) override { out.copy_ds_batches++; }
        void on_cb_submit(uint64_t, uint64_t, uint32_t) override { out.cb_submit_count++; }
        void on_sq_cb_submit(uint64_t, uint64_t, uint32_t) override { out.cb_submit_count++; }
        void on_submit_mq(uint64_t, uint64_t, uint8_t, bool,
                          const std::vector<SmClSemOpV2>&,
                          const std::vector<SmClSemOpV2>&, uint32_t) override {
            out.submit_mq_count++;
        }
        void on_submit_commit(uint64_t, int32_t vk_result) override {
            if (vk_result == 0) out.submit_commit_ok++;
            else out.submit_commit_err++;
        }
        void on_unknown_op(uint8_t op, size_t offset) override {
            out.error_message = "unknown SMCL opcode " + std::to_string(static_cast<unsigned>(op)) +
                                " at offset " + std::to_string(offset);
        }
    };

    ExactOffsetCollector collector(out, c, record_ops);
    if (!decode_smcl_stream(c, collector)) {
        if (out.error_message.empty()) {
            out.error_message = "truncated or malformed SMCL record near offset " + std::to_string(c.off);
        }
        return false;
    }
    if (record_ops && !out.ops.empty()) {
        out.ops.back().byte_length = c.off - out.ops.back().byte_offset;
    }
    out.valid = true;
    return true;
}

bool reencode_frame_ir_subset(const uint8_t* src_pkt, size_t src_len,
                              const FrameIrSummary& ir,
                              const std::vector<size_t>& keep_op_indices,
                              std::vector<uint8_t>& out_pkt) {
    out_pkt.clear();
    if (!src_pkt || !ir.valid || ir.header_bytes > src_len) return false;
    out_pkt.insert(out_pkt.end(), src_pkt, src_pkt + ir.header_bytes);
    for (size_t idx : keep_op_indices) {
        if (idx >= ir.ops.size()) return false;
        const FrameIrOp& op = ir.ops[idx];
        if (op.byte_offset > src_len || op.byte_length > src_len - op.byte_offset) return false;
        out_pkt.insert(out_pkt.end(), src_pkt + op.byte_offset, src_pkt + op.byte_offset + op.byte_length);
    }
    return true;
}

} // namespace smrast::trace
