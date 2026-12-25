#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>

struct SmSecCmd;

// Zero-overhead global toggle: false unless SMRAST_CALLLOG_DIR is set.
extern bool g_sm_calllog_enabled;

// Compact binary record opcodes for .smcl v2 / v3 / v4 (SmRast Call-Log: 100% offline replayable)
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
    SMCL_OP_UPDATE_DS           = 0x4E, // VkWriteDescriptorSet[] (buffer/image/sampler/AS bindings)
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

    // .smcl v4 Universal HW+SW Layer: FastCDC chunk pool, QueryPool, Ray Tracing (AS/Pipeline/SBT), Micromap, VClock+Audio
    SMCL_OP_POOL_CHUNKS_REF     = 0x62, // mem_id, base_off, chunk_cnt, [chunk_len(u32), h0(u64), h1(u64)]*
    SMCL_OP_CREATE_QUERY_POOL   = 0x63, // qp_id, flags, queryType, queryCount, pipelineStatistics
    SMCL_OP_HOST_RESET_QPOOL    = 0x64, // qp_id, firstQuery, queryCount
    SMCL_OP_CREATE_AS           = 0x65, // as_id, flags, buf_id, offset, size, type, deviceAddress
    SMCL_OP_GET_AS_BDA          = 0x66, // as_id, rec_bda, size
    SMCL_OP_CREATE_RT_PIPE      = 0x67, // pipe_id, flags, layout, maxDepth, stages[], groups[], dynStates[]
    SMCL_OP_RT_GROUP_HANDLES    = 0x68, // pipe_id, firstGroup, groupCount, handleSize, raw_bytes[]
    SMCL_OP_CREATE_MICROMAP     = 0x69, // mm_id, flags, buf_id, offset, size, type, deviceAddress
    SMCL_OP_PRESENT_V2          = 0x6A, // present_img_id, w, h, fmt, vclock_ns, audio_sample_start, audio_sample_count

    // .smcl v4.1 Native Multi-Queue 1:1 Capture & Replay (Graphics/Transfer/AsyncCompute + Timeline Semaphores)
    SMCL_OP_CREATE_SEMAPHORE    = 0x6B, // sem_id(u64), sem_type(u8: 0=binary, 1=timeline), initial_val(u64)
    SMCL_OP_HOST_SIGNAL_SEM     = 0x6C, // sem_id(u64), value(u64)
    SMCL_OP_SUBMIT_MQ           = 0x6D, // queue_slot(u8), wait_cnt(u32), [(sem,val,stage)*], cb_cnt(u32), [(h0,h1,len)*], sig_cnt(u32), [(sem,val,stage)*]
    SMCL_OP_BIND_SPARSE_MQ      = 0x6E, // queue_slot(u8), wait_cnt(u32), [(sem,val)*], sig_cnt(u32), [(sem,val)*], bind_sparse_info_cnt + payload

    // .smcl v4.2 Offline Trace Compiler (DX12 -> DX11-style deterministic compiled fast-path opcodes)
    // SMCL_OP_UPLOAD_BATCH: flags(u8), war_lane_mask(u8), pad(u8), mem_cnt(u32), total_payload(u32),
    //   mem_cnt * { mem_id(u64), span_cnt(u32), span_cnt * { dst_off(u64), len(u32) } }, raw_payload[total_payload]
    SMCL_OP_UPLOAD_BATCH        = 0x6F,
    // SMCL_OP_FRAME_PIPELINE_HINT: flags(u8), pad(u8), safe_depth(u16), reserved(u32)
    SMCL_OP_FRAME_PIPELINE_HINT = 0x70,

    // .smcl v4.3 Canonical Multi-Queue Sync IR (P0-04): exact QueueKey, Binary+Timeline sync, SubmitIntent/Commit
    // SMCL_OP_REGISTER_QUEUE: queue_id(u64), family(u32), index(u32), create_flags(u32), qfam_flags(u32), compat_slot(u8)
    SMCL_OP_REGISTER_QUEUE      = 0x71,
    // SMCL_OP_SUBMIT_MQ_V2: submit_id(u64), queue_id(u64), compat_slot(u8), flags(u8),
    //   wait_cnt(u32), [(sem(u64), val(u64), stage(u64), is_timeline(u8))*],
    //   cb_cnt(u32), [(h0(u64), h1(u64), len(u32))*],
    //   sig_cnt(u32), [(sem(u64), val(u64), stage(u64), is_timeline(u8))*]
    SMCL_OP_SUBMIT_MQ_V2        = 0x72,
    // SMCL_OP_SUBMIT_COMMIT: submit_id(u64), vk_result(i32)
    SMCL_OP_SUBMIT_COMMIT       = 0x73,
    // .smcl v4.4 Host-GPU Synchronization Capture (P0-04):
    // SMCL_OP_HOST_WAIT_SYNC: wait_kind(u8), obj_id(u64), value_or_count(u64), vk_result(i32)
    SMCL_OP_HOST_WAIT_SYNC      = 0x74,
    // SMCL_OP_ACQUIRE_SYNC: swapchain_id(u64), img_idx(u32), sem_id(u64), fence_id(u64), vk_result(i32) (32B)
    SMCL_OP_ACQUIRE_SYNC        = 0x75,
    // SMCL_OP_PRESENT_SYNC: queue_id(u64), swapchain_id(u64), img_idx(u32), vk_result(i32), wait_cnt(u32), wait_sems[wait_cnt](u64)
    SMCL_OP_PRESENT_SYNC        = 0x76,
    // SMCL_OP_CREATE_RT_PIPE_V2: SMCL_OP_CREATE_RT_PIPE + has_lib_iface(u8)[+maxPayload(u32),maxHitAttr(u32)] + lib_cnt(u32) + lib_ids[lib_cnt](u64)
    SMCL_OP_CREATE_RT_PIPE_V2   = 0x77,
    // SMCL_OP_CREATE_RENDER_PASS_V2: rp_id, atts[], subpasses[](+has_res/resolve_atts), dependencies[]
    SMCL_OP_CREATE_RENDER_PASS_V2 = 0x78,
};

enum SmClHostWaitKind : uint8_t {
    SMCL_HOST_WAIT_QUEUE_IDLE  = 1,
    SMCL_HOST_WAIT_DEVICE_IDLE = 2,
    SMCL_HOST_WAIT_FENCES      = 3,
    SMCL_HOST_WAIT_SEMAPHORE   = 4,
};

enum SmClDestroyKind : uint8_t {
    SMCL_DESTROY_BUF      = 1,
    SMCL_DESTROY_IMG      = 2,
    SMCL_DESTROY_IVIEW    = 3,
    SMCL_DESTROY_BVIEW    = 4,
    SMCL_DESTROY_MOD      = 5,
    SMCL_DESTROY_PIPE     = 6,
    SMCL_DESTROY_SAMP     = 7,
    SMCL_DESTROY_DSL      = 8,
    SMCL_DESTROY_PL       = 9,
    SMCL_DESTROY_FB       = 10,
    SMCL_DESTROY_RP       = 11,
    SMCL_DESTROY_QPOOL    = 12,
    SMCL_DESTROY_AS       = 13,
    SMCL_DESTROY_MICROMAP = 14,
    SMCL_DESTROY_SEM      = 15,
};

// Explicit CaptureSession lifecycle state (Section 7.2)
enum class SmCaptureSessionState : uint8_t {
    Uninitialized = 0,
    Initializing  = 1,
    Recording     = 2,
    Sealing       = 3,
    Flushing      = 4,
    Closed        = 5,
    Failed        = 6,
};

// Lifecycle
void sm_calllog_set_standalone_layer(bool standalone);
void sm_calllog_init_env();
void sm_calllog_shutdown();
bool sm_calllog_is_recording();
bool sm_calllog_is_snapshot_mode();
void sm_calllog_on_free_ds(uint64_t ds_id);
void sm_calllog_on_reset_or_destroy_ds_pool(VkDescriptorPool pool);
SmCaptureSessionState sm_calllog_session_state();
uint64_t sm_calllog_capture_errors();
uint64_t sm_calllog_next_frame_id();
bool sm_calllog_should_dump_live_frame(uint64_t mono_fid, std::string& out_path);
bool sm_calllog_should_dump_live_frame_ex(uint64_t mono_fid, std::string& out_rgb_path, std::string& out_depth_path);
std::string sm_calllog_get_dir();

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
void sm_calllog_on_alloc_ds(VkDescriptorSet ds, VkDescriptorSetLayout dsl, uint32_t var_desc_cnt = 0, VkDescriptorPool pool = VK_NULL_HANDLE);
void sm_calllog_on_update_ds(uint32_t write_cnt, const VkWriteDescriptorSet* writes, uint32_t copy_cnt = 0, const VkCopyDescriptorSet* copies = nullptr);

// v4.0 QueryPool, Acceleration Structure, RT Pipeline, SBT & Micromap hooks
void sm_calllog_on_create_query_pool(VkQueryPool qp, const VkQueryPoolCreateInfo* ci);
void sm_calllog_on_host_reset_query_pool(VkQueryPool qp, uint32_t first_query, uint32_t query_count);
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
void sm_calllog_on_create_as(VkAccelerationStructureKHR as, const VkAccelerationStructureCreateInfoKHR* ci, uint64_t as_bda = 0);
void sm_calllog_on_get_as_bda(VkAccelerationStructureKHR as, VkDeviceAddress bda);
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
void sm_calllog_on_create_rt_pipe(VkPipeline pipe, const VkRayTracingPipelineCreateInfoKHR* ci);
void sm_calllog_on_rt_group_handles(VkPipeline pipe, uint32_t first_group, uint32_t group_count, uint32_t handle_size, const void* data);
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
void sm_calllog_on_create_micromap(VkMicromapEXT mm, const VkMicromapCreateInfoEXT* ci, uint64_t mm_bda = 0);
#endif

// Memory map/unmap & transfer hooks
void sm_calllog_on_map_memory(VkDeviceMemory mem, void* host_ptr, VkDeviceSize offset, VkDeviceSize size,
                              bool is_device_local = false, uint32_t mem_prop_flags = 0, void** out_app_ptr = nullptr);
void sm_calllog_on_unmap_memory(VkDeviceMemory mem);
void sm_calllog_on_copy_buf(void* cb_key, VkBuffer src, VkBuffer dst, uint32_t region_cnt, const VkBufferCopy* regions);
void sm_calllog_on_copy_buf_to_img(void* cb_key, VkBuffer src, VkImage dst, uint32_t region_cnt, const VkBufferImageCopy* regions);

// Command stream recording hooks (per-CB, merged on submit, delta-compressed on present)
void sm_calllog_register_cb(void* cb_key, const std::vector<SmSecCmd>& cmds);
void sm_calllog_on_reset_cb(void* cb_key);
void sm_calllog_on_begin_rendering(void* cb_key, const VkRenderingInfo* ri);
void sm_calllog_on_end_rendering(void* cb_key);
void sm_calllog_on_bind_pipe(void* cb_key, VkPipelineBindPoint bp, VkPipeline pipe);
void sm_calllog_on_draw(void* cb_key, uint8_t op, uint32_t a, uint32_t b, uint32_t c, int32_t d, uint32_t e, uint64_t ind_buf, uint64_t ind_off);
void sm_calllog_on_dispatch(void* cb_key, uint32_t gx, uint32_t gy, uint32_t gz, uint64_t ind_buf, uint64_t ind_off);

// Submit & Present hooks
void sm_calllog_on_app_info(const VkApplicationInfo* ai);
struct SmClCbRef {
    uint64_t h0 = 0;
    uint64_t h1 = 0;
    uint32_t raw_len = 0;
    uint32_t draws = 0;
    uint32_t dispatches = 0;
};
struct SmClSemOp {
    uint64_t sem_id = 0;
    uint64_t value = 0;
    uint64_t stage_mask = 0;
};
struct SmClSemOpV2 {
    uint64_t sem_id = 0;
    uint64_t value = 0;
    uint64_t stage_mask = 0;
    uint8_t  is_timeline = 1; // 0 = binary semaphore, 1 = timeline semaphore
};
void sm_calllog_on_register_queue(uint64_t queue_id, uint32_t family, uint32_t index,
                                  uint32_t create_flags, uint32_t qfam_flags, uint8_t compat_slot);
void sm_calllog_on_create_semaphore(VkSemaphore sem, uint8_t sem_type, uint64_t initial_val);
void sm_calllog_on_host_signal_sem(VkSemaphore sem, uint64_t value);
void sm_calllog_emit_submit_mq(uint8_t queue_slot,
                               const SmClSemOp* waits, uint32_t wait_cnt,
                               const SmClCbRef* cbs, uint32_t cb_cnt,
                               const SmClSemOp* sigs, uint32_t sig_cnt);
uint64_t sm_calllog_emit_submit_mq_v2(uint64_t queue_id, uint8_t compat_slot, uint8_t flags,
                                      const SmClSemOpV2* waits, uint32_t wait_cnt,
                                      const SmClCbRef* cbs, uint32_t cb_cnt,
                                      const SmClSemOpV2* sigs, uint32_t sig_cnt);
void sm_calllog_emit_submit_commit(uint64_t submit_id, int32_t vk_result);
void sm_calllog_on_host_wait_sync(uint8_t wait_kind, uint64_t obj_id, uint64_t value_or_count, int32_t vk_result);
void sm_calllog_on_acquire_sync(uint64_t swapchain_id, uint32_t img_idx, uint64_t sem_id, uint64_t fence_id, int32_t vk_result);
void sm_calllog_on_present_sync(uint64_t queue_id, uint64_t swapchain_id, uint32_t img_idx,
                                const uint64_t* wait_sems, uint32_t wait_cnt, int32_t vk_result);
void sm_calllog_emit_bind_sparse_mq(uint8_t queue_slot,
                                    const SmClSemOp* waits, uint32_t wait_cnt,
                                    const SmClSemOp* sigs, uint32_t sig_cnt,
                                    uint32_t bind_info_cnt, const VkBindSparseInfo* infos);
void sm_calllog_harvest_dirty(void* const* cb_keys = nullptr, uint32_t cb_cnt = 0);
bool sm_calllog_has_shadowed_slabs();
void sm_calllog_flush_shadow_writebacks_idle();
void sm_calllog_on_flush_mapped_memory_ranges(uint32_t range_cnt, const VkMappedMemoryRange* ranges);
bool sm_calllog_snapshot_cb_ref(void* cb_key, SmClCbRef& out_ref);
void sm_calllog_emit_cb_refs(const SmClCbRef* refs, uint32_t count);
bool sm_calllog_serialize_bind_sparse(uint32_t bind_info_cnt, const VkBindSparseInfo* infos, std::vector<uint8_t>& out_pkt);
void sm_calllog_emit_raw_ops(const uint8_t* data, size_t len);
void sm_calllog_on_submit(void* const* cb_keys, uint32_t count);
void sm_calllog_on_present(uint64_t frame_id, VkImage present_img = VK_NULL_HANDLE, uint32_t w = 0, uint32_t h = 0, VkFormat fmt = VK_FORMAT_UNDEFINED,
                           uint64_t vclock_ns = 0, uint64_t audio_sample_start = 0, uint32_t audio_sample_count = 0);
