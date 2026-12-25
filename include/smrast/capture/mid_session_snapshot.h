#pragma once
// Live Mid-Session GPU & Vulkan State Snapshot Tracker ("SMSN01") for VkLayer_SMRAST_calllog.
// Maintains strictly O(live) Vulkan object, descriptor, sparse, BDA, semaphore, query-pool,
// acceleration-structure, and per-subresource VkImageLayout state across unlimited idle &
// multi-clip arm/disarm cycles with zero idle disk writes and zero idle SIGSEGV faults.

#include "smrast/replay/image_layout_tracker.h"
#include "smrast/replay/snapshot.h"

#include <vulkan/vulkan.h>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace smrast::capture {

// Lightweight per-CB GPU state mutation op recorded during command buffer recording
// and applied to MidSessionTracker in submission order at vkQueueSubmit / vkQueueSubmit2.
struct CbSnapOp {
    enum class Kind : uint8_t {
        ImageBarrier  = 0,
        AsBuild       = 1,
        QueryReset    = 2,
        QueryWrite    = 3,
        ExecSecondary = 4,
        ImageUse      = 5,
    };
    Kind kind = Kind::ImageBarrier;
    VkImage image = VK_NULL_HANDLE;
    VkImageSubresourceRange range{};
    VkImageLayout new_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    uint64_t obj_id = 0ull; // as_id / qpool_id / secondary VkCommandBuffer
    uint32_t u0 = 0u;       // first_query / query
    uint32_t u1 = 0u;       // query_count
};

inline VkImageAspectFlags format_aspect_mask(VkFormat fmt) noexcept {
    switch (fmt) {
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_X8_D24_UNORM_PACK32:
        case VK_FORMAT_D32_SFLOAT:
            return VK_IMAGE_ASPECT_DEPTH_BIT;
        case VK_FORMAT_S8_UINT:
            return VK_IMAGE_ASPECT_STENCIL_BIT;
        case VK_FORMAT_D16_UNORM_S8_UINT:
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        default:
            return VK_IMAGE_ASPECT_COLOR_BIT;
    }
}

struct RpAttFinalLayout {
    VkImageAspectFlags aspect_mask = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageLayout final_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool has_separate_stencil = false;
    VkImageLayout stencil_final_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool load_clear = false;
    bool store_dont_care = false;
};

struct DepthPassHit {
    VkImage img = VK_NULL_HANDLE;
    uint32_t draws = 0u;
    float clear_z = 0.0f;
    bool has_clear = false;
    uint32_t max_area_w = 0u;
    uint32_t max_area_h = 0u;
};

struct ActiveDepthAttInfo {
    VkImage img = VK_NULL_HANDLE;
    uint32_t w = 0u;
    uint32_t h = 0u;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    VkImageLayout end_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageAspectFlags barrier_aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
    float clear_z = 0.0f;
    bool has_clear = false;
    bool store_dont_care = false;
    bool can_mid_capture = false;
};

struct MainDepthSnapInfo {
    VkImage img = VK_NULL_HANDLE;
    uint32_t w = 0u;
    uint32_t h = 0u;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    VkImageLayout depth_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout stencil_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageAspectFlags barrier_aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
    float clear_z = 0.0f;
    bool has_clear = false;
    uint32_t draws = 0u;
};

struct MidSnapDeviceCtx {
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkQueue gfx_q = VK_NULL_HANDLE;
    uint32_t gfx_qfam = 0u;
    VkPhysicalDeviceMemoryProperties mem_props{};
    bool has_bda = false;
    bool mq_mode = true;
    bool is_sw_icd = false;
    std::string gpu_name;
    std::string device_uuid_hex;
    uint8_t driver_uuid[VK_UUID_SIZE]{};
    bool has_driver_uuid = false;
    std::string driver_version_str;
    uint32_t driver_version = 0u;
    std::mutex* headless_q_mtx = nullptr;

    // Next-layer device PFNs (NEVER layer hk_* functions — zero re-entrancy!)
    PFN_vkDeviceWaitIdle DeviceWaitIdle = nullptr;
    PFN_vkQueueSubmit QueueSubmit = nullptr;
    PFN_vkCreateCommandPool CreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool DestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers = nullptr;
    PFN_vkFreeCommandBuffers FreeCommandBuffers = nullptr;
    PFN_vkResetCommandBuffer ResetCommandBuffer = nullptr;
    PFN_vkBeginCommandBuffer BeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer EndCommandBuffer = nullptr;
    PFN_vkCreateFence CreateFence = nullptr;
    PFN_vkDestroyFence DestroyFence = nullptr;
    PFN_vkResetFences ResetFences = nullptr;
    PFN_vkWaitForFences WaitForFences = nullptr;
    PFN_vkCreateBuffer CreateBuffer = nullptr;
    PFN_vkDestroyBuffer DestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements = nullptr;
    PFN_vkBindBufferMemory BindBufferMemory = nullptr;
    PFN_vkGetBufferDeviceAddress GetBufferDeviceAddress = nullptr;
    PFN_vkAllocateMemory AllocateMemory = nullptr;
    PFN_vkFreeMemory FreeMemory = nullptr;
    PFN_vkMapMemory MapMemory = nullptr;
    PFN_vkUnmapMemory UnmapMemory = nullptr;
    PFN_vkInvalidateMappedMemoryRanges InvalidateMappedMemoryRanges = nullptr;
    PFN_vkFlushMappedMemoryRanges FlushMappedMemoryRanges = nullptr;
    PFN_vkCreateImage CreateImage = nullptr;
    PFN_vkDestroyImage DestroyImage = nullptr;
    PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements = nullptr;
    PFN_vkBindImageMemory BindImageMemory = nullptr;
    PFN_vkCreateImageView CreateImageView = nullptr;
    PFN_vkDestroyImageView DestroyImageView = nullptr;
    PFN_vkCreateSampler CreateSampler = nullptr;
    PFN_vkDestroySampler DestroySampler = nullptr;
    PFN_vkCreateShaderModule CreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule DestroyShaderModule = nullptr;
    PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout = nullptr;
    PFN_vkCreatePipelineLayout CreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout DestroyPipelineLayout = nullptr;
    PFN_vkCreateDescriptorPool CreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool DestroyDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets AllocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets UpdateDescriptorSets = nullptr;
    PFN_vkCreateRenderPass CreateRenderPass = nullptr;
    PFN_vkDestroyRenderPass DestroyRenderPass = nullptr;
    PFN_vkCreateFramebuffer CreateFramebuffer = nullptr;
    PFN_vkDestroyFramebuffer DestroyFramebuffer = nullptr;
    PFN_vkCreateGraphicsPipelines CreateGraphicsPipelines = nullptr;
    PFN_vkDestroyPipeline DestroyPipeline = nullptr;
    PFN_vkCreateQueryPool CreateQueryPool = nullptr;
    PFN_vkDestroyQueryPool DestroyQueryPool = nullptr;
    PFN_vkGetQueryPoolResults GetQueryPoolResults = nullptr;
    PFN_vkGetSemaphoreCounterValue GetSemaphoreCounterValue = nullptr;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier = nullptr;
    PFN_vkCmdCopyBuffer CmdCopyBuffer = nullptr;
    PFN_vkCmdCopyImageToBuffer CmdCopyImageToBuffer = nullptr;
    PFN_vkCmdBeginRenderPass CmdBeginRenderPass = nullptr;
    PFN_vkCmdEndRenderPass CmdEndRenderPass = nullptr;
    PFN_vkCmdBindPipeline CmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets CmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants CmdPushConstants = nullptr;
    PFN_vkCmdSetViewport CmdSetViewport = nullptr;
    PFN_vkCmdSetScissor CmdSetScissor = nullptr;
    PFN_vkCmdDraw CmdDraw = nullptr;
    PFN_vkCmdResetQueryPool CmdResetQueryPool = nullptr;
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    PFN_vkCmdWriteAccelerationStructuresPropertiesKHR CmdWriteAccelerationStructuresPropertiesKHR = nullptr;
    PFN_vkCmdCopyAccelerationStructureToMemoryKHR CmdCopyAccelerationStructureToMemoryKHR = nullptr;
    PFN_vkGetDeviceAccelerationStructureCompatibilityKHR GetDeviceAccelerationStructureCompatibilityKHR = nullptr;
#endif
};

struct MidSnapMappedView {
    bool is_mapped = false;
    const uint8_t* ptr = nullptr;
    VkDeviceSize offset = 0ull;
    VkDeviceSize size = 0ull;
};

// Validate vkCmdWriteAccelerationStructuresPropertiesKHR(SERIALIZATION_SIZE_KHR) output.
// Unbuilt AS handles or aliased D3D12/vkd3d-proton placed-heap AS buffers overwritten by
// non-AS data can return 0 or multi-exabyte garbage (e.g. 0x99f3376900000022 in Silent Hill 2).
inline bool mid_snap_as_serialization_size_valid(bool built, uint64_t as_size, uint64_t ser_size) noexcept {
    return smrast::replay::snap_as_serialization_size_valid(built, as_size, ser_size);
}

class MidSessionTracker {
public:
    void set_active_device(const MidSnapDeviceCtx& ctx);
    void update_gfx_queue(VkDevice dev, VkQueue q, uint32_t qfam);
    void on_device_destroyed(VkDevice dev, bool no_devices_left);

    // Object graph hooks invoked from CallLogState (via MidSessionHook)
    void on_obj_create(smrast::replay::SnapObjKind kind, uint64_t obj_id, uint8_t op,
                       const uint8_t* payload, size_t len,
                       const uint8_t* dep_kinds, const uint64_t* dep_ids, size_t dep_cnt);
    void on_obj_attach(smrast::replay::SnapObjKind kind, uint64_t obj_id, uint8_t op,
                       const uint8_t* payload, size_t len,
                       const uint8_t* dep_kinds, const uint64_t* dep_ids, size_t dep_cnt);
    void on_obj_destroy(smrast::replay::SnapObjKind kind, uint64_t obj_id, uint8_t destroy_op,
                        const uint8_t* destroy_payload, size_t destroy_len);

    // Descriptor & sparse hooks
    void on_ds_clear(uint64_t ds_id);
    void on_ds_write(uint64_t ds_id, uint32_t binding, uint32_t elem,
                     const smrast::replay::SnapDsSlot& slot);
    void on_ds_copy(uint64_t src_ds, uint32_t sb, uint32_t sae,
                    uint64_t dst_ds, uint32_t db, uint32_t dae, uint32_t count);
    void on_ds_update_batch(uint32_t write_cnt, const VkWriteDescriptorSet* writes,
                            uint32_t copy_cnt, const VkCopyDescriptorSet* copies);
    void on_sparse_bind(uint32_t bind_info_cnt, const VkBindSparseInfo* infos);

    // Idle SPIR-V cache (0 disk writes while recording=0; flushed on start!)
    void cache_spv_blob(uint64_t h0, uint64_t h1, const void* code, size_t code_bytes);

    // Detailed resource metadata hooks invoked from layer_*.cpp
    void on_alloc_mem_meta(VkDeviceMemory mem, VkDeviceSize size, uint32_t mti,
                           bool is_hv, VkImage ded_img, VkBuffer ded_buf);
    void on_create_buf_meta(VkBuffer buf, VkDeviceSize size, bool can_xfer_src,
                            VkDeviceAddress opaque_addr);
    void on_bind_buf_meta(VkBuffer buf, VkDeviceMemory mem, VkDeviceSize offset);
    void on_get_buf_bda_meta(VkBuffer buf, VkDeviceAddress bda);
    void on_create_img_meta(VkImage img, const VkImageCreateInfo& ci);
    void on_swapchain_img_meta(VkImage img, VkFormat fmt, uint32_t w, uint32_t h,
                               bool can_xfer_src);
    void on_bind_img_meta(VkImage img, VkDeviceMemory mem, VkDeviceSize offset, VkDeviceSize mem_req_size = 0ull);
    void on_create_iview_meta(VkImageView view, VkImage img, const VkImageSubresourceRange& range);
    void on_create_rp_meta(VkRenderPass rp, std::vector<RpAttFinalLayout> finals);
    void on_create_fb_meta(VkFramebuffer fb, std::vector<VkImageView> atts);
    void on_create_qpool_meta(VkQueryPool qp, VkQueryType type, uint32_t count,
                              VkQueryPipelineStatisticFlags pstats);
    void on_host_reset_qpool(VkQueryPool qp, uint32_t first_q, uint32_t q_cnt);
    void on_create_sem_meta(VkSemaphore sem, bool is_timeline);
    void on_create_as_meta(VkAccelerationStructureKHR as, VkDeviceSize size, VkDeviceAddress bda,
                           VkBuffer buf = VK_NULL_HANDLE, VkDeviceSize buf_offset = 0ull,
                           uint32_t as_type = smrast::replay::kSnapAsTypeGeneric);
    void on_get_as_bda_meta(VkAccelerationStructureKHR as, VkDeviceAddress bda);
    void on_alloc_ds_pool(VkDescriptorPool pool, VkDescriptorSet ds);
    void on_free_ds_pool(VkDescriptorPool pool, uint32_t count, const VkDescriptorSet* sets);
    void on_reset_or_destroy_ds_pool(VkDescriptorPool pool);

    // Render pass final-layout op resolver (called while recording CmdEndRenderPass)
    void resolve_render_pass_end_ops(VkRenderPass rp, VkFramebuffer fb,
                                     const VkImageView* imageless_views, uint32_t imageless_cnt,
                                     std::vector<CbSnapOp>& out_ops);
    void resolve_rendering_use_ops(const VkRenderingInfo* ri, std::vector<CbSnapOp>& out_ops) const;

    // Submission-order state mutation (called at vkQueueSubmit / vkQueueSubmit2 / Present / Acquire)
    void on_submit_apply(const uint64_t* wait_bin_sems, uint32_t wait_cnt,
                         const std::vector<CbSnapOp>* const* cb_ops, uint32_t cb_cnt,
                         const uint64_t* sig_bin_sems, uint32_t sig_cnt);
    void on_binary_sem_signal(VkSemaphore sem);
    void on_present_apply(VkImage pimg, const VkSemaphore* wait_sems, uint32_t wait_cnt);

    // Per-frame main scene depth attachment resolution & scoring for hardware Z-Buffer snap.
    bool resolve_rp_depth_att_ex(VkRenderPass rp, VkFramebuffer fb,
                                 const VkImageView* imageless_views, uint32_t imageless_cnt,
                                 uint32_t clear_cnt, const VkClearValue* clears,
                                 ActiveDepthAttInfo& out) const;
    bool resolve_rp_depth_att(VkRenderPass rp, VkFramebuffer fb,
                              const VkImageView* imageless_views, uint32_t imageless_cnt,
                              uint32_t clear_cnt, const VkClearValue* clears,
                              VkImage& out_img, float& out_clear_z, bool& out_has_clear) const;
    bool resolve_iview_depth_info(VkImageView iv, VkImageLayout depth_layout,
                                  bool has_stencil_att, VkImageLayout stencil_layout,
                                  bool store_dont_care, ActiveDepthAttInfo& out) const;
    VkImage resolve_iview_depth_img(VkImageView iv) const;
    bool pick_main_scene_depth(const std::unordered_map<VkImage, DepthPassHit>& cands,
                               uint32_t sw_w, uint32_t sw_h,
                               MainDepthSnapInfo& out) const;

    // Bit-exact SMSN01 live GPU state snapshot export (fail-closed, atomic .tmp -> rename + SHA-256).
    using ShadowSyncFn = std::function<void(VkDeviceMemory mem, uint64_t total_sz,
                                            uint64_t off, const uint8_t* data, uint64_t len)>;
    using MappedLookupFn = std::function<MidSnapMappedView(VkDeviceMemory mem)>;
    using SpvFlushFn = std::function<void(uint64_t h0, uint64_t h1, const uint8_t* data, size_t len)>;

    bool export_snapshot(const std::string& snap_path,
                         const ShadowSyncFn& shadow_sync,
                         const MappedLookupFn& mapped_lookup,
                         const SpvFlushFn& spv_flush,
                         std::string* err_out);

private:
    struct MemMeta {
        VkDeviceMemory handle = VK_NULL_HANDLE;
        VkDeviceSize size = 0ull;
        uint32_t mti = 0u;
        bool is_hv = false;
        bool is_ded_img = false;
        uint64_t ded_buf_id = 0ull;
    };
    struct BufMeta {
        VkBuffer handle = VK_NULL_HANDLE;
        VkDeviceSize size = 0ull;
        bool can_xfer_src = false;
        uint64_t bound_mem_id = 0ull;
        VkDeviceSize bound_off = 0ull;
    };
    struct ImgMeta {
        VkImage handle = VK_NULL_HANDLE;
        VkImageType image_type = VK_IMAGE_TYPE_2D;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        uint32_t w = 1u, h = 1u, d = 1u, mips = 1u, layers = 1u, samples = 1u;
        VkImageCreateFlags orig_flags = 0u;
        bool can_xfer_src = false;
        bool can_sample = false;
        bool is_swapchain = false;
        uint64_t bound_mem_id = 0ull;
        VkDeviceSize bind_offset = 0ull;
        VkDeviceSize mem_req_size = 0ull;
        uint64_t last_use_seq = 0ull;
    };
    struct ViewMeta {
        VkImage img = VK_NULL_HANDLE;
        VkImageSubresourceRange range{};
    };
    struct QPoolMeta {
        VkQueryPool handle = VK_NULL_HANDLE;
        VkQueryType type = VK_QUERY_TYPE_OCCLUSION;
        uint32_t count = 0u;
        VkQueryPipelineStatisticFlags pstats = 0u;
        std::vector<uint8_t> dirty_bits; // 1 bit per query slot (byte-packed)
        bool has_any_dirty = false;
    };
    struct SemMeta {
        VkSemaphore handle = VK_NULL_HANDLE;
        bool is_timeline = false;
        bool binary_signaled = false;
    };
    struct AsMeta {
        VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
        uint64_t buf_id = 0ull;
        VkDeviceSize buf_offset = 0ull;
        VkDeviceSize size = 0ull;
        uint32_t as_type = smrast::replay::kSnapAsTypeGeneric;
        bool built = false;
        uint64_t build_seq = 0ull;
    };
    struct SpvKey {
        uint64_t h0 = 0ull, h1 = 0ull;
        bool operator==(const SpvKey& o) const noexcept { return h0 == o.h0 && h1 == o.h1; }
    };
    struct SpvKeyHash {
        size_t operator()(const SpvKey& k) const noexcept {
            return static_cast<size_t>(k.h0 ^ (k.h1 * 0x9E3779B97F4A7C15ull));
        }
    };

    void clear_locked();
    void on_destroy_meta_locked(smrast::replay::SnapObjKind kind, uint64_t obj_id);

    mutable std::mutex mtx_;
    std::mutex ds_mtx_; // Lock order: mtx_ -> ds_mtx_ (keeps vkUpdateDescriptorSets off mtx_!)
    MidSnapDeviceCtx dev_ctx_{};
    bool has_dev_ = false;

    smrast::replay::SnapshotObjectTracker snap_tracker_;
    smrast::replay::ImageLayoutTracker layout_tracker_;

    std::unordered_map<uint64_t, MemMeta> mems_;
    std::unordered_map<uint64_t, BufMeta> bufs_;
    std::unordered_map<uint64_t, ImgMeta> imgs_;
    std::unordered_map<uint64_t, ViewMeta> views_;
    std::unordered_set<uint64_t> bviews_;
    std::unordered_set<uint64_t> samps_;
    std::unordered_set<uint64_t> mods_;
    std::unordered_set<uint64_t> dsls_;
    std::unordered_set<uint64_t> pls_;
    std::unordered_map<uint64_t, std::vector<RpAttFinalLayout>> rps_;
    std::unordered_map<uint64_t, std::vector<VkImageView>> fbs_;
    std::unordered_set<uint64_t> pipes_;
    std::unordered_set<uint64_t> dss_;
    std::unordered_map<VkDescriptorPool, std::unordered_set<uint64_t>> ds_by_pool_;
    std::unordered_map<uint64_t, QPoolMeta> qpools_;
    std::unordered_map<uint64_t, SemMeta> sems_;
    std::unordered_map<uint64_t, AsMeta> asses_;
    uint64_t as_build_seq_ = 0ull;
    uint64_t img_use_seq_ = 0ull;
    std::unordered_set<uint64_t> micromaps_;

    // Track which memories have optimal images bound (for mixed-heap buffer readback safety)
    std::unordered_map<uint64_t, std::unordered_set<uint64_t>> mem_imgs_;

    // BDA verification table entries
    std::unordered_map<uint64_t, smrast::replay::SnapBdaVerifyEntry> buf_bdas_;
    std::unordered_map<uint64_t, smrast::replay::SnapBdaVerifyEntry> as_bdas_;

    // Idle SPIR-V cache (flushed & cleared on snapshot start!)
    std::unordered_map<SpvKey, std::vector<uint8_t>, SpvKeyHash> pending_spv_;
};

MidSessionTracker& mid_session_tracker();
void install_mid_session_hooks();

} // namespace smrast::capture
