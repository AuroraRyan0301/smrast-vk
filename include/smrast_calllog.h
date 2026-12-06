#pragma once
#include <cstdint>
#include <cstddef>
#include <vulkan/vulkan.h>

struct SmDevice;
struct SmCommandBuffer;
struct SmQueue;
struct SmBuffer;
struct SmImage;
struct SmPipeline;

// Zero-overhead global toggle: false unless SMRAST_CALLLOG_DIR is set.
extern bool g_sm_calllog_enabled;

// Compact binary record opcodes for .smcl (SmRast Call-Log v1)
enum SmClOp : uint8_t {
    SMCL_OP_FRAME_BEGIN     = 0x01,
    SMCL_OP_FRAME_END       = 0x02,
    SMCL_OP_POOL_BLOB_REF   = 0x03, // 128-bit content hash ref into global deduplicated pool
    SMCL_OP_BUF_DELTA       = 0x04, // exact changed [offset, len, bytes] of host-visible memory
    SMCL_OP_SHADER_MODULE   = 0x05, // obj_id + 128-bit pool hash
    SMCL_OP_CREATE_BUFFER   = 0x06,
    SMCL_OP_CREATE_IMAGE    = 0x07,
    SMCL_OP_COPY_BUF        = 0x08,
    SMCL_OP_COPY_BUF_TO_IMG = 0x09,
    SMCL_OP_BUF_DELTA_XOR   = 0x0A, // exact XOR delta (new ^ old) of host-visible memory span for 2-3x better zstd ratio
    SMCL_OP_BEGIN_RENDERING = 0x10,
    SMCL_OP_END_RENDERING   = 0x11,
    SMCL_OP_BIND_PIPE       = 0x12,
    SMCL_OP_BIND_DS         = 0x13,
    SMCL_OP_BIND_VB         = 0x14,
    SMCL_OP_BIND_IB         = 0x15,
    SMCL_OP_PUSH_CONST      = 0x16,
    SMCL_OP_DRAW            = 0x20,
    SMCL_OP_DRAW_IDX        = 0x21,
    SMCL_OP_DRAW_IND        = 0x22,
    SMCL_OP_DRAW_IDX_IND    = 0x23,
    SMCL_OP_DISPATCH        = 0x24,
    SMCL_OP_DISPATCH_IND    = 0x25,
    SMCL_OP_REPEAT_RP_BLOCK = 0x30, // inter-frame delta: repeat identical RP command block from prev frame
};

// Lifecycle
void sm_calllog_init_env();
void sm_calllog_shutdown();

// Resource Pool deduplication hooks
void sm_calllog_on_alloc_memory(VkDeviceMemory mem, VkDeviceSize size);
void sm_calllog_on_free_memory(VkDeviceMemory mem);
void sm_calllog_on_bind_buffer_mem(VkDeviceMemory mem, VkBufferUsageFlags usage, VkDeviceSize offset, VkDeviceSize size);
void sm_calllog_on_shader_module(uint64_t mod_handle, const uint32_t* code, size_t code_bytes);
void sm_calllog_on_map_memory(VkDeviceMemory mem, void* host_ptr, VkDeviceSize offset, VkDeviceSize size);
void sm_calllog_on_unmap_memory(VkDeviceMemory mem);
void sm_calllog_on_copy_buf(SmCommandBuffer* scb, SmBuffer* src, SmBuffer* dst, uint32_t region_cnt, const VkBufferCopy* regions);
void sm_calllog_on_copy_buf_to_img(SmCommandBuffer* scb, SmBuffer* src, SmImage* dst, uint32_t region_cnt, const VkBufferImageCopy* regions);

// Command stream recording hooks (per-CB, merged on submit, delta-compressed on present)
void sm_calllog_on_begin_rendering(SmCommandBuffer* scb, const VkRenderingInfo* ri);
void sm_calllog_on_end_rendering(SmCommandBuffer* scb);
void sm_calllog_on_bind_pipe(SmCommandBuffer* scb, VkPipelineBindPoint bp, VkPipeline pipe);
void sm_calllog_on_draw(SmCommandBuffer* scb, uint8_t op, uint32_t a, uint32_t b, uint32_t c, int32_t d, uint32_t e, uint64_t ind_buf, uint64_t ind_off);
void sm_calllog_on_dispatch(SmCommandBuffer* scb, uint32_t gx, uint32_t gy, uint32_t gz, uint64_t ind_buf, uint64_t ind_off);

// Submit & Present hooks: capture exact dirty byte ranges of mapped buffers, deduplicate RP blocks, flush .smcl
void sm_calllog_on_submit(SmDevice* dev, SmCommandBuffer* const* cbs, uint32_t count);
void sm_calllog_on_present(SmDevice* dev, uint64_t frame_id);
