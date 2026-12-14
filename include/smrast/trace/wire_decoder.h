#pragma once
// Canonical Checked-Math SMCL Wire Decoder & Typed Event Visitor (P1-02).
// Single source of truth for SMCL opcode framing (0x01..0x76), shared across
// trace_verify, trace_scanner, and trace_compiler diagnostics.

#include "smrast/trace/trace_scanner.h"
#include "smrast_calllog.h"

#include <cstdint>
#include <string>
#include <vector>

namespace smrast::trace {

struct SmclWireCallbacks {
    virtual ~SmclWireCallbacks() = default;

    // Optional hooks — override only what the consumer cares about!
    virtual void on_record(uint8_t /*op*/) {}
    virtual void on_alloc_mem(uint64_t /*mem*/, uint64_t /*size*/, uint32_t /*host_visible*/) {}
    virtual void on_pool_ref(const char* /*ext*/, uint64_t /*h0*/, uint64_t /*h1*/) {}
    virtual void on_pool_mem_ref(uint64_t /*mem*/, uint64_t /*off*/, uint64_t /*len*/,
                                 uint64_t /*h0*/, uint64_t /*h1*/, const char* /*ext*/) {}
    virtual void on_buf_delta(uint64_t /*mem*/, uint64_t /*off*/, const uint8_t* /*data*/,
                              uint32_t /*len*/, bool /*is_xor*/) {}
    virtual void on_destroy(uint8_t /*kind*/, uint64_t /*handle*/) {}
    virtual void on_copy_ds(uint32_t /*count*/) {}
    virtual void on_copy_ds_entry(uint64_t /*src_ds*/, uint32_t /*src_binding*/, uint32_t /*src_elem*/,
                                  uint64_t /*dst_ds*/, uint32_t /*dst_binding*/, uint32_t /*dst_elem*/,
                                  uint32_t /*count*/) {}
    virtual void on_update_ds_entry(uint64_t /*dst_ds*/, uint32_t /*binding*/, uint32_t /*elem*/,
                                    uint32_t /*count*/, uint32_t /*desc_type*/, uint8_t /*kind*/,
                                    const uint8_t* /*payload*/, size_t /*payload_bytes*/) {}
    virtual void on_alloc_ds(uint64_t /*ds_id*/, uint64_t /*dsl_id*/) {}
    virtual void on_create_pipeline(uint64_t /*pipe_id*/, uint8_t /*kind*/) {}
    virtual void on_create_shader_module(uint64_t /*mod_id*/, uint64_t /*h0*/, uint64_t /*h1*/) {}
    virtual void on_sparse_bind(uint8_t /*qslot*/, bool /*is_mq*/) {}
    virtual void on_bind_sparse_mq(uint8_t /*qslot*/,
                                   const std::vector<SmClSemOpV2>& /*waits*/,
                                   const std::vector<SmClSemOpV2>& /*sigs*/) {}
    virtual void on_cb_submit(uint64_t /*h0*/, uint64_t /*h1*/, uint32_t /*raw_len*/) {}
    virtual void on_sq_cb_submit(uint64_t /*h0*/, uint64_t /*h1*/, uint32_t /*raw_len*/) {}
    virtual void on_register_queue(uint64_t /*qid*/, uint32_t /*fam*/, uint32_t /*idx*/,
                                   uint32_t /*cflags*/, uint32_t /*qflags*/, uint8_t /*cslot*/) {}
    virtual void on_create_semaphore(uint64_t /*sid*/, uint8_t /*stype*/, uint64_t /*init_val*/) {}
    virtual void on_host_signal_sem(uint64_t /*sid*/, uint64_t /*val*/) {}
    virtual void on_submit_mq(uint64_t /*submit_id*/, uint64_t /*queue_id*/, uint8_t /*qslot*/, bool /*is_v2*/,
                              const std::vector<SmClSemOpV2>& /*waits*/,
                              const std::vector<SmClSemOpV2>& /*sigs*/,
                              uint32_t /*cb_count*/) {}
    virtual void on_submit_commit(uint64_t /*submit_id*/, int32_t /*vk_result*/) {}
    virtual void on_host_wait_sync(uint8_t /*kind*/, uint64_t /*obj_id*/, uint64_t /*val*/, int32_t /*vk_result*/) {}
    virtual void on_acquire_sync(uint64_t /*sw*/, uint32_t /*img_idx*/, uint64_t /*sem*/, uint64_t /*fence*/, int32_t /*res*/) {}
    virtual void on_present_sync(uint64_t /*qid*/, uint64_t /*sw*/, uint32_t /*img_idx*/,
                                 const std::vector<uint64_t>& /*wait_sems*/, int32_t /*res*/) {}
    virtual void on_present(uint64_t /*img_id*/, uint32_t /*w*/, uint32_t /*h*/, uint32_t /*fmt*/, bool /*is_v2*/) {}
    virtual void on_inline_cmd(uint8_t /*op*/) {}
    virtual void on_unknown_op(uint8_t /*op*/, size_t /*offset*/) {}
};

// Decode an entire SMCL stream chunk using checked arithmetic.
// Returns true iff every opcode and payload length in [0..len) was valid and in-bounds.
bool decode_smcl_stream(CheckedCursor& c, SmclWireCallbacks& cb);

} // namespace smrast::trace
