#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>
#include <vulkan/vulkan.h>

struct SmDevice;
struct SmCommandBuffer;
struct SmQueue;
struct SmBuffer;
struct SmImage;
struct SmPipeline;
struct SmSecCmd;

// Zero-overhead global toggle: false unless SMRAST_CALLLOG_DIR is set.
extern bool g_sm_calllog_enabled;

// Compact binary record opcodes for .smcl v2 (SmRast Call-Log: 100% offline replayable)
enum SmClOp : uint8_t {
    SMCL_OP_FRAME_BEGIN         = 0x01,
    SMCL_OP_FRAME_END           = 0x02,
    SMCL_OP_POOL_BLOB_REF       = 0x03, // 128-bit content hash ref into global deduplicated pool
    SMCL_OP_BUF_DELTA           = 0x04, // exact changed [offset, len, bytes] of host-visible memory
    SMCL_OP_SHADER_MODULE       = 0x05, // obj_id + code_bytes + 128-bit pool hash
    SMCL_OP_COPY_BUF            = 0x08,
    SMCL_OP_COPY_BUF_TO_IMG     = 0x09,
    SMCL_OP_BUF_DELTA_XOR       = 0x0A, // exact XOR delta (new ^ old) of host-visible memory span
    SMCL_OP_BEGIN_RENDERING     = 0x10,
    SMCL_OP_END_RENDERING       = 0x11,
    SMCL_OP_BIND_PIPE           = 0x12,
    SMCL_OP_DRAW                = 0x20,
    SMCL_OP_DRAW_IDX            = 0x21,
    SMCL_OP_DRAW_IND            = 0x22,
    SMCL_OP_DRAW_IDX_IND        = 0x23,
    SMCL_OP_DISPATCH            = 0x24,
    SMCL_OP_DISPATCH_IND        = 0x25,
    SMCL_OP_REPEAT_RP_BLOCK     = 0x30, // inter-frame delta: repeat identical RP command block

    // .smcl v2 object creation records (stored once in <dir>/init.smcl.zst + <pool>)
    SMCL_OP_ALLOC_MEM           = 0x40, // mem_id, size, mem_type_idx, host_visible_flag
    SMCL_OP_CREATE_BUFFER       = 0x41, // buf_id, size, usage, sharing
    SMCL_OP_BIND_BUF_MEM        = 0x42, // buf_id, mem_id, offset
    SMCL_OP_CREATE_IMAGE        = 0x43, // img_id, type, fmt, w, h, d, mips, layers, samples, tiling, usage, flags
    SMCL_OP_BIND_IMG_MEM        = 0x44, // img_id, mem_id, offset
    SMCL_OP_CREATE_IMG_VIEW     = 0x45, // view_id, img_id, viewType, fmt, aspect, baseMip, lvlCnt, baseLayer, layCnt
    SMCL_OP_CREATE_SAMPLER      = 0x46, // samp_id, VkSamplerCreateInfo POD
    SMCL_OP_CREATE_DSL          = 0x47, // dsl_id, cnt, bindings[]
    SMCL_OP_CREATE_PIPE_LAYOUT  = 0x48, // pl_id, set_cnt, set_ids[], pc_cnt, pc_ranges[]
    SMCL_OP_CREATE_RENDER_PASS  = 0x49, // rp_id, atts[], subpasses[]
    SMCL_OP_CREATE_FRAMEBUFFER  = 0x4A, // fb_id, rp_id, w, h, layers, views[]
    SMCL_OP_CREATE_GFX_PIPE     = 0x4B, // pipe_id, full pipeline state + shader modules
    SMCL_OP_CREATE_COMP_PIPE    = 0x4C, // pipe_id, layout_id, cs_mod_id, entry_name
    SMCL_OP_ALLOC_DS            = 0x4D, // ds_id, dsl_id
    SMCL_OP_UPDATE_DS           = 0x4E, // VkWriteDescriptorSet[] (buffer/image/sampler bindings)
    SMCL_OP_CREATE_SWAPCHAIN_IMG= 0x4F, // img_id, fmt, w, h (offscreen replay target for swapchain image)

    // .smcl v2 complete command buffer execution + present records
    SMCL_OP_SUBMIT_CB_INLINE    = 0x50, // raw_len + serialized SmSecCmd[]
    SMCL_OP_SUBMIT_CB_POOL      = 0x51, // 128-bit pool hash (.cb.zst) + raw_len (content-addressed CB dedup!)
    SMCL_OP_PRESENT             = 0x52, // present_img_id, w, h, fmt
    SMCL_OP_CREATE_BUF_VIEW     = 0x53, // bv_id, buf_id, fmt, offset, range
    SMCL_OP_FREE_MEM            = 0x54, // mem_id (prevents zombie VRAM + pointer-reuse aliasing!)
    SMCL_OP_GET_BDA             = 0x55, // buf_id, rec_bda, buf_size (cross-GPU BDA relocation!)
    SMCL_OP_CREATE_IMAGE_V2     = 0x56, // SMCL_OP_CREATE_IMAGE + VkImageFormatListCreateInfo
    SMCL_OP_CREATE_IMG_VIEW_V2  = 0x57, // SMCL_OP_CREATE_IMG_VIEW + Usage / MinLod / Sliced pNext
    SMCL_OP_CREATE_SAMPLER_V2   = 0x58, // SMCL_OP_CREATE_SAMPLER + CustomBorderColor / ReductionMode pNext
    SMCL_OP_CREATE_GFX_PIPE_V2  = 0x59, // SMCL_OP_CREATE_GFX_PIPE + MSAA / Tess / VertexDivisor / Rast/VP pNext / ConsRast / VRS
    // .smcl v3 DX12 / vkd3d-proton lossless records (exact BDA capture-replay, Sparse, MutableDS, CopyDS, Destroy)
    SMCL_OP_ALLOC_MEM_V2        = 0x5A, // mem_id, size, mti, hv, alloc_flags, opaque_addr, ded_img, ded_buf
    SMCL_OP_CREATE_BUFFER_V2    = 0x5B, // buf_id, size, merged_usage, sharing, flags, opaque_addr
    SMCL_OP_QUEUE_BIND_SPARSE   = 0x5C, // VkBindSparseInfo[] (sparse buffer / image opaque / image tile binds)
    SMCL_OP_CREATE_DSL_V2       = 0x5D, // dsl_id, flags, bindings (+ immutable samplers), bindingFlags, mutableLists
    SMCL_OP_ALLOC_DS_V2         = 0x5E, // ds_id, dsl_id, variable_descriptor_count
    SMCL_OP_COPY_DS             = 0x5F, // VkCopyDescriptorSet[]
    SMCL_OP_CREATE_BUF_VIEW_V2  = 0x60, // bv_id, buf_id, fmt, offset, range, usage2 (VK_KHR_maintenance5)
    SMCL_OP_DESTROY_OBJ         = 0x61, // obj_kind(u8), obj_id(u64) (zero leak + zero handle-reuse collision)
};

enum SmClDestroyKind : uint8_t {
    SMCL_DESTROY_BUF    = 1,
    SMCL_DESTROY_IMG    = 2,
    SMCL_DESTROY_IVIEW  = 3,
    SMCL_DESTROY_BVIEW  = 4,
    SMCL_DESTROY_MOD    = 5,
    SMCL_DESTROY_PIPE   = 6,
    SMCL_DESTROY_SAMP   = 7,
    SMCL_DESTROY_DSL    = 8,
    SMCL_DESTROY_PL     = 9,
    SMCL_DESTROY_FB     = 10,
    SMCL_DESTROY_RP     = 11,
};

// Lifecycle
void sm_calllog_init_env();
void sm_calllog_shutdown();
bool sm_calllog_is_recording();

// Resource Pool & Object Creation hooks (always active when g_sm_calllog_enabled)
void sm_calllog_on_alloc_memory(VkDeviceMemory mem, VkDeviceSize size, uint32_t mem_type_idx = 0, uint32_t host_visible = 0,
                                uint32_t alloc_flags = 0, uint64_t opaque_addr = 0, VkImage ded_img = VK_NULL_HANDLE, VkBuffer ded_buf = VK_NULL_HANDLE);
void sm_calllog_on_free_memory(VkDeviceMemory mem);
void sm_calllog_on_destroy_obj(SmClDestroyKind kind, uint64_t handle_id);
void sm_calllog_on_create_buffer(VkBuffer buf, const VkBufferCreateInfo* ci, VkBufferUsageFlags merged_usage = 0, uint64_t opaque_addr = 0);
void sm_calllog_on_bind_buffer_mem(VkBuffer buf, VkDeviceMemory mem, VkBufferUsageFlags usage, VkDeviceSize offset, VkDeviceSize size);
void sm_calllog_on_bind_sparse(uint32_t bind_info_cnt, const VkBindSparseInfo* infos);
void sm_calllog_on_get_bda(VkBuffer buf, VkDeviceAddress bda = 0);
void sm_calllog_on_create_image(VkImage img, const VkImageCreateInfo* ci);
void sm_calllog_on_bind_image_mem(VkImage img, VkDeviceMemory mem, VkDeviceSize offset);
void sm_calllog_on_swapchain_image(VkImage img, VkFormat fmt, uint32_t w, uint32_t h);
void sm_calllog_on_create_image_view(VkImageView view, const VkImageViewCreateInfo* ci);
void sm_calllog_on_create_buffer_view(VkBufferView bv, const VkBufferViewCreateInfo* ci);
void sm_calllog_on_create_sampler(VkSampler samp, const VkSamplerCreateInfo* ci);
void sm_calllog_on_shader_module(uint64_t mod_handle, const uint32_t* code, size_t code_bytes);
void sm_calllog_on_create_dsl(VkDescriptorSetLayout dsl, const VkDescriptorSetLayoutCreateInfo* ci);
void sm_calllog_on_create_pipe_layout(VkPipelineLayout pl, const VkPipelineLayoutCreateInfo* ci);
void sm_calllog_on_create_render_pass(VkRenderPass rp, const VkRenderPassCreateInfo* ci);
void sm_calllog_on_create_framebuffer(VkFramebuffer fb, const VkFramebufferCreateInfo* ci);
void sm_calllog_on_create_gfx_pipe(VkPipeline pipe, const VkGraphicsPipelineCreateInfo* ci);
void sm_calllog_on_create_comp_pipe(VkPipeline pipe, const VkComputePipelineCreateInfo* ci);
void sm_calllog_on_alloc_ds(VkDescriptorSet ds, VkDescriptorSetLayout dsl, uint32_t var_desc_cnt = 0);
void sm_calllog_on_update_ds(uint32_t write_cnt, const VkWriteDescriptorSet* writes, uint32_t copy_cnt = 0, const VkCopyDescriptorSet* copies = nullptr);

// Memory map/unmap & transfer hooks
void sm_calllog_on_map_memory(VkDeviceMemory mem, void* host_ptr, VkDeviceSize offset, VkDeviceSize size);
void sm_calllog_on_unmap_memory(VkDeviceMemory mem);
void sm_calllog_on_copy_buf(SmCommandBuffer* scb, SmBuffer* src, SmBuffer* dst, uint32_t region_cnt, const VkBufferCopy* regions);
void sm_calllog_on_copy_buf_to_img(SmCommandBuffer* scb, SmBuffer* src, SmImage* dst, uint32_t region_cnt, const VkBufferImageCopy* regions);

// Command stream recording hooks (per-CB, merged on submit, delta-compressed on present)
void sm_calllog_register_cb(SmCommandBuffer* scb, const std::vector<SmSecCmd>& cmds);
void sm_calllog_on_reset_cb(SmCommandBuffer* scb);
void sm_calllog_on_begin_rendering(SmCommandBuffer* scb, const VkRenderingInfo* ri);
void sm_calllog_on_end_rendering(SmCommandBuffer* scb);
void sm_calllog_on_bind_pipe(SmCommandBuffer* scb, VkPipelineBindPoint bp, VkPipeline pipe);
void sm_calllog_on_draw(SmCommandBuffer* scb, uint8_t op, uint32_t a, uint32_t b, uint32_t c, int32_t d, uint32_t e, uint64_t ind_buf, uint64_t ind_off);
void sm_calllog_on_dispatch(SmCommandBuffer* scb, uint32_t gx, uint32_t gy, uint32_t gz, uint64_t ind_buf, uint64_t ind_off);

// Submit & Present hooks
void sm_calllog_on_submit(SmDevice* dev, SmCommandBuffer* const* cbs, uint32_t count);
void sm_calllog_on_present(SmDevice* dev, uint64_t frame_id, SmImage* present_img = nullptr);
