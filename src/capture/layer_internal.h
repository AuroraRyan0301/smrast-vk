#pragma once
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>
#include "smrast_calllog.h"
#include "smrast_seccmd.h"
#include "smrast/capture/mid_session_snapshot.h"
#include "skip_render.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <memory>
#include <mutex>
#include "smrast/capture/live_dump_writer.h"
#include <thread>
#include <deque>
#include <condition_variable>
#include <shared_mutex>
#include <atomic>
#include <algorithm>
#include <chrono>
#include <dlfcn.h>
#include <unistd.h>

// =============================================================================
// VkLayer_SMRAST_calllog v4.0 — Hardware + Software Agnostic Vulkan Explicit Layer
// Works identically on Native NVIDIA RTX HW (nvidia_icd.json) AND SmRast-VK
// (RTX SmRast / H20 SmRast smrast_icd.json) with zero coupling to ICD internals.
// =============================================================================

#pragma GCC visibility push(hidden)
namespace smrast::capture::layer {

using PfnVclockOnPresent = void(*)(uint64_t fid, uint64_t* out_vclock_ns, uint64_t* out_aud_start, uint32_t* out_aud_cnt);

inline void* dkey(void* h) { return *(void**)h; }
inline uint64_t layer_now_ns() {
    using namespace std::chrono;
    return (uint64_t)duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

inline void append_u8(std::vector<uint8_t>& v, uint8_t x) { v.push_back(x); }
inline void append_u32(std::vector<uint8_t>& v, uint32_t x) {
    size_t n = v.size(); v.resize(n + 4); std::memcpy(v.data() + n, &x, 4);
}
inline void append_u64(std::vector<uint8_t>& v, uint64_t x) {
    size_t n = v.size(); v.resize(n + 8); std::memcpy(v.data() + n, &x, 8);
}
inline void append_bytes(std::vector<uint8_t>& v, const void* p, size_t n) {
    if (!n) return;
    size_t old = v.size(); v.resize(old + n); std::memcpy(v.data() + old, p, n);
}

struct InstData {
    VkInstance inst = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkDestroyInstance DestroyInstance = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 GetPhysicalDeviceFeatures2 = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2KHR GetPhysicalDeviceFeatures2KHR = nullptr;
    PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices = nullptr;
    PFN_vkEnumeratePhysicalDeviceGroups EnumeratePhysicalDeviceGroups = nullptr;
    PFN_vkEnumeratePhysicalDeviceGroupsKHR EnumeratePhysicalDeviceGroupsKHR = nullptr;
    PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2 = nullptr;
    PFN_vkGetPhysicalDeviceProperties2KHR GetPhysicalDeviceProperties2KHR = nullptr;
    PFN_vkGetPhysicalDeviceImageFormatProperties GetPhysicalDeviceImageFormatProperties = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties2 GetPhysicalDeviceQueueFamilyProperties2 = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties2KHR GetPhysicalDeviceQueueFamilyProperties2KHR = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceSupportKHR GetPhysicalDeviceSurfaceSupportKHR = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR GetPhysicalDeviceSurfaceCapabilitiesKHR = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR GetPhysicalDeviceSurfaceCapabilities2KHR = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceFormatsKHR GetPhysicalDeviceSurfaceFormatsKHR = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceFormats2KHR GetPhysicalDeviceSurfaceFormats2KHR = nullptr;
    PFN_vkGetPhysicalDeviceSurfacePresentModesKHR GetPhysicalDeviceSurfacePresentModesKHR = nullptr;
    bool headless_wsi = false;
    bool gpu_filter_active = false;
    bool gpu_filter_by_uuid = false;
    bool gpu_filter_invalid = false;
    uint8_t gpu_filter_uuid[VK_UUID_SIZE]{};
    int32_t gpu_filter_index = -1;
    std::string gpu_filter_raw;
    std::atomic<bool> gpu_filter_logged{false};
    bool has_app_info = false;
    std::string app_name, engine_name;
    uint32_t app_ver = 0, engine_ver = 0, api_ver = 0;
};

// Filter ONLY vendor-opaque binary cache & non-portable raw-descriptor/heap shortcut extensions.
// NEVER strips rendering/quality/RT/RayQuery/AS/RTPipeline/Micromap/Mesh/DynamicRendering/BDA/Maintenance5!
static bool is_opaque_nonportable_ext(const char* name) {
    if (!name) return false;
    static const char* const kBlocked[] = {
        "VK_KHR_pipeline_binary",
        "VK_EXT_shader_module_identifier",
        "VK_EXT_graphics_pipeline_library",
        "VK_KHR_pipeline_library",
        "VK_EXT_descriptor_buffer",
        "VK_EXT_descriptor_heap",
        "VK_EXT_shader_object",
        "VK_NV_device_generated_commands",
        "VK_NV_device_generated_commands_compute",
        "VK_EXT_device_generated_commands",
        "VK_NV_descriptor_pool_overallocation",
        "VK_NV_ray_tracing_invocation_reorder",
        "VK_NV_cluster_acceleration_structure",
        "VK_NV_partitioned_acceleration_structure",
        "VK_NV_linear_color_attachment",
        "VK_NV_raw_access_chains",
        "VK_NV_copy_memory_indirect",
        "VK_KHR_copy_memory_indirect",
        "VK_NV_memory_decompression",
        "VK_NVX_binary_import",
        "VK_NVX_image_view_handle",
        "VK_NV_cuda_kernel_launch",
        "VK_EXT_nested_command_buffer",
        "VK_KHR_maintenance10",
        "VK_EXT_extended_dynamic_state3",
        "VK_EXT_multi_draw",
    };
    for (const char* b : kBlocked) {
        if (strcmp(name, b) == 0) return true;
    }
    return false;
}

struct CbRec {
    VkCommandPool pool = VK_NULL_HANDLE;
    bool is_secondary = false;
    bool has_exec_cmds = false;
    bool sr_is_reusable = false;
    smrast::capture::PipelineKeepReason sr_bound_gfx_keep_reason = smrast::capture::PipelineKeepReason::Drop;
    uint32_t sr_active_occ_queries = 0u;
    bool sr_rp_keep_live = false;
    std::vector<SmSecCmd> cmds;
    std::vector<smrast::capture::CbSnapOp> snap_ops;
    struct ActiveRp {
        VkRenderPass rp = VK_NULL_HANDLE;
        VkFramebuffer fb = VK_NULL_HANDLE;
        std::vector<VkImageView> imageless_views;
    };
    std::vector<ActiveRp> active_rps;
    uint32_t total_draws = 0u;
    smrast::capture::ActiveDepthAttInfo active_depth{};
    uint32_t active_depth_draws = 0u;
    uint32_t active_depth_area_w = 0u;
    uint32_t active_depth_area_h = 0u;
    bool active_depth_suspending = false;
    std::vector<smrast::capture::DepthPassHit> depth_passes;
    bool wrote_zsnap_mid = false;
    bool wrote_zsnap_mid_exact = false;
    uint32_t zsnap_mid_w = 0u;
    uint32_t zsnap_mid_h = 0u;
    VkFormat zsnap_mid_fmt = VK_FORMAT_UNDEFINED;
    float zsnap_mid_clear_z = 0.0f;
    bool zsnap_mid_has_clear = false;

    void reset_depth_tracking() {
        total_draws = 0u;
        active_depth = {};
        active_depth_draws = 0u;
        active_depth_area_w = 0u;
        active_depth_area_h = 0u;
        active_depth_suspending = false;
        depth_passes.clear();
        wrote_zsnap_mid = false;
        wrote_zsnap_mid_exact = false;
        zsnap_mid_w = 0u;
        zsnap_mid_h = 0u;
        zsnap_mid_fmt = VK_FORMAT_UNDEFINED;
        zsnap_mid_clear_z = 0.0f;
        zsnap_mid_has_clear = false;
    }
};

struct ScInfo {
    VkFormat format = VK_FORMAT_B8G8R8A8_UNORM;
    uint32_t width = 0;
    uint32_t height = 0;
    bool has_transfer_src = false;
    bool is_virtual = false;
    uint32_t v_next_idx = 0;
    std::vector<VkImage> images;
    std::vector<VkDeviceMemory> v_mems;
    std::vector<VkFence> v_slot_fences;
    std::unordered_map<uint64_t, uint32_t> v_pid_to_slot;
    uint64_t v_last_present_id = 0;
};

struct DevData {
    VkDevice device = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    PFN_vkGetDeviceProcAddr gdpa = nullptr;
    VkPhysicalDeviceMemoryProperties mem_props{};
    bool has_bda = false;
    bool has_bda_cr = false;
    bool has_as_cr = false;
    bool lockstep = false;
    bool lockstep_submit = false;
    bool record_host_wait = false;
    bool profile_cap = false;
    bool mq_mode = false;
    // Per-120-frame capture hot-path profiler (active ONLY when SMRAST_CALLLOG_PROFILE=1)
    std::atomic<uint64_t> prof_upd_ds_ns{0};
    std::atomic<uint64_t> prof_upd_ds_cnt{0};
    std::atomic<uint64_t> prof_end_cb_ns{0};
    std::atomic<uint64_t> prof_end_cb_cnt{0};
    std::atomic<uint64_t> prof_sub_dirty_ns{0};
    std::atomic<uint64_t> prof_sub_rest_ns{0};
    std::atomic<uint64_t> prof_sub_drv_ns{0};
    std::atomic<uint64_t> prof_sub_cnt{0};
    std::atomic<uint64_t> prof_pres_cl_ns{0};
    std::atomic<uint64_t> prof_pres_drv_ns{0};
    std::atomic<uint64_t> prof_last_pres_ns{0};
    std::atomic<uint64_t> prof_win_start_ns{0};
    bool want_live_dump = false;
    bool headless_wsi = false;
    std::mutex headless_q_mtx;
    VkQueue default_gfx_q = VK_NULL_HANDLE;
    bool has_app_info = false;
    std::string app_name, engine_name;
    uint32_t app_ver = 0, engine_ver = 0, api_ver = 0;
    uint32_t graphics_qfam = 0;
    uint32_t rt_handle_size = 32;
    std::string gpu_name;
    std::string device_uuid_hex;
    uint8_t driver_uuid[VK_UUID_SIZE]{};
    bool has_driver_uuid = false;
    std::string driver_version_str;
    uint32_t driver_version = 0u;
    bool is_sw_icd = false;
    std::atomic<uint64_t> present_seq{0};

    // Per-device tracking
    std::mutex res_mtx;
    std::unordered_map<VkDeviceMemory, uint32_t> mem_mti;
    std::unordered_map<VkBuffer, VkDeviceSize> buf_sizes;
    std::unordered_map<VkBuffer, VkBufferUsageFlags> buf_usages;
    std::unordered_map<VkSwapchainKHR, ScInfo> swapchains;
    std::unordered_map<VkQueue, uint32_t> queue_fam;
    std::unordered_map<uint32_t, uint8_t> qfam_to_slot;
    std::unordered_map<uint32_t, VkQueueFlags> qfam_flags;
    std::unordered_map<VkQueue, uint8_t> queue_slot;

    // Per-CB lock-free recording map (thread_local cache on vkCmd*, exclusive lock on alloc/free/resetPool)
    std::shared_mutex cb_mtx;
    std::unordered_map<VkCommandBuffer, CbRec*> cb_map;
    std::atomic<uint64_t> cb_epoch{1u};

    // Multi-queue Timeline Semaphore topological ordering (legacy v4.0) + native v4.1 timeline tracking
    struct PendingSubmit {
        std::vector<SmClCbRef> cbs;
        std::vector<uint8_t> raw_ops; // serialized QueueBindSparse when parked
        std::vector<std::pair<uint64_t, uint64_t>> waits;   // (semaphore, timeline_value > 0)
        std::vector<std::pair<uint64_t, uint64_t>> signals; // (semaphore, timeline_value > 0)
        uint64_t parked_fid = 0;
    };
    std::mutex submit_mtx;
    std::unordered_map<uint64_t, uint64_t> sem_val;
    std::unordered_set<uint64_t> sem_is_timeline;
    std::vector<PendingSubmit> pending_submits;
    uint64_t stat_parked_submits = 0;
    uint64_t stat_sparse_parked = 0;
    uint64_t stat_forced_drains = 0;
    uint64_t stat_mq_submits = 0;

    // DescriptorUpdateTemplate registry (Vulkan 1.1 core / KHR — heavily used by DXVK)
    struct DescTemplateRec {
        VkDescriptorUpdateTemplateType type = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
        VkPipelineBindPoint bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        uint32_t set = 0;
        std::vector<VkDescriptorUpdateTemplateEntry> entries;
    };
    std::shared_mutex desc_tpl_mtx;
    std::unordered_map<uint64_t, std::shared_ptr<const DescTemplateRec>> desc_templates;

    // P2-1: 4-slot rotating async live frame readback ring + background PPM writer
    // (4 slots space binary done_sem reuse past WSI present consumption; buffers allocate lazily per used slot)
    // Per-frame main scene depth attachment candidates (merged at QueueSubmit, consumed at QueuePresent)
    std::mutex depth_cand_mtx;
    std::unordered_map<VkImage, smrast::capture::DepthPassHit> frame_depth_cands;
    std::unordered_map<VkImage, smrast::capture::DepthPassHit> last_frame_depth_cands;
    bool frame_wrote_zsnap_mid = false;
    uint32_t frame_zsnap_mid_w = 0u;
    uint32_t frame_zsnap_mid_h = 0u;
    VkFormat frame_zsnap_mid_fmt = VK_FORMAT_UNDEFINED;
    float frame_zsnap_mid_clear_z = 0.0f;
    bool frame_zsnap_mid_has_clear = false;
    bool zsnap_pending_valid = false;
    std::string zsnap_pending_rgb_path;
    std::string zsnap_pending_depth_path;

    // Mid-frame EndRenderPass/EndRendering Z-Buffer capture (immune to post-pass RDG aliasing & subrect overwrites)
    static constexpr VkDeviceSize kZsnapMidBufSize = 16ull * 1024ull * 1024ull;
    static constexpr uint32_t kZsnapRecentTargetCap = 4u;
    std::atomic<bool> zsnap_mid_active{false};
    std::atomic<uint64_t> zsnap_active_until_frame{0};
    std::mutex zsnap_mid_mtx;
    VkBuffer zsnap_mid_buf = VK_NULL_HANDLE;
    VkDeviceMemory zsnap_mid_mem = VK_NULL_HANDLE;
    bool zsnap_mid_alloc_failed = false;
    VkImage zsnap_recent_targets[kZsnapRecentTargetCap]{};
    uint32_t zsnap_recent_target_cnt = 0u;
    uint32_t zsnap_target_w = 0u;
    uint32_t zsnap_target_h = 0u;
    VkFormat zsnap_target_fmt = VK_FORMAT_UNDEFINED;
    uint32_t zsnap_target_prev_draws = 0u;
    float zsnap_target_clear_z = 0.0f;
    bool zsnap_target_has_clear = false;

    struct LiveDumpSlot {
        VkCommandBuffer cb = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkSemaphore done_sem = VK_NULL_HANDLE;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkDeviceSize cap = 0;
        uint8_t* ptr = nullptr;
        smrast::capture::LiveDumpSlotBookkeeping state{};
        uint32_t w = 0, h = 0;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        bool coherent = false;
        std::string path;
        uint32_t depth_w = 0, depth_h = 0;
        VkFormat depth_fmt = VK_FORMAT_UNDEFINED;
        VkDeviceSize depth_offset = 0;
        float depth_clear_z = 0.0f;
        bool depth_has_clear = false;
        std::string depth_path;
    };
    std::mutex live_mtx;
    std::condition_variable live_cv;
    VkCommandPool live_pool = VK_NULL_HANDLE;
    uint32_t live_pool_qfam = UINT32_MAX;
    LiveDumpSlot live_slots[smrast::capture::kLiveDumpSlotCount];
    uint32_t live_next_slot = 0u;
    std::deque<uint32_t> live_write_q;
    std::thread live_writer_thread;
    bool live_writer_started = false;
    bool live_writer_stop = false;
    bool live_dump_sync = false;
    std::atomic<uint32_t> live_inflight_cnt{0};

    // Next-layer device dispatch table
    PFN_vkDestroyDevice DestroyDevice = nullptr;
    PFN_vkGetDeviceQueue GetDeviceQueue = nullptr;
    PFN_vkGetDeviceQueue2 GetDeviceQueue2 = nullptr;
    PFN_vkQueueWaitIdle QueueWaitIdle = nullptr;
    PFN_vkDeviceWaitIdle DeviceWaitIdle = nullptr;
    PFN_vkAllocateMemory AllocateMemory = nullptr;
    PFN_vkFreeMemory FreeMemory = nullptr;
    PFN_vkMapMemory MapMemory = nullptr;
    PFN_vkUnmapMemory UnmapMemory = nullptr;
#ifdef VK_KHR_MAP_MEMORY_2_EXTENSION_NAME
    PFN_vkMapMemory2KHR MapMemory2KHR = nullptr;
    PFN_vkUnmapMemory2KHR UnmapMemory2KHR = nullptr;
#endif
    PFN_vkGetDeviceMemoryOpaqueCaptureAddress GetDeviceMemoryOpaqueCaptureAddress = nullptr;
    PFN_vkGetDeviceMemoryOpaqueCaptureAddressKHR GetDeviceMemoryOpaqueCaptureAddressKHR = nullptr;
    PFN_vkCreateBuffer CreateBuffer = nullptr;
    PFN_vkDestroyBuffer DestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements = nullptr;
    PFN_vkBindBufferMemory BindBufferMemory = nullptr;
    PFN_vkBindBufferMemory2 BindBufferMemory2 = nullptr;
    PFN_vkBindBufferMemory2KHR BindBufferMemory2KHR = nullptr;
    PFN_vkGetBufferDeviceAddress GetBufferDeviceAddress = nullptr;
    PFN_vkGetBufferDeviceAddressKHR GetBufferDeviceAddressKHR = nullptr;
    PFN_vkGetBufferDeviceAddressEXT GetBufferDeviceAddressEXT = nullptr;
    PFN_vkGetBufferOpaqueCaptureAddress GetBufferOpaqueCaptureAddress = nullptr;
    PFN_vkGetBufferOpaqueCaptureAddressKHR GetBufferOpaqueCaptureAddressKHR = nullptr;
    PFN_vkQueueBindSparse QueueBindSparse = nullptr;
    PFN_vkCreateImage CreateImage = nullptr;
    PFN_vkDestroyImage DestroyImage = nullptr;
    PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements = nullptr;
    PFN_vkBindImageMemory BindImageMemory = nullptr;
    PFN_vkBindImageMemory2 BindImageMemory2 = nullptr;
    PFN_vkBindImageMemory2KHR BindImageMemory2KHR = nullptr;
    PFN_vkCreateImageView CreateImageView = nullptr;
    PFN_vkDestroyImageView DestroyImageView = nullptr;
    PFN_vkCreateBufferView CreateBufferView = nullptr;
    PFN_vkDestroyBufferView DestroyBufferView = nullptr;
    PFN_vkCreateSampler CreateSampler = nullptr;
    PFN_vkDestroySampler DestroySampler = nullptr;
    PFN_vkCreateShaderModule CreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule DestroyShaderModule = nullptr;
    PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout = nullptr;
    PFN_vkCreatePipelineLayout CreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout DestroyPipelineLayout = nullptr;
    PFN_vkCreateRenderPass CreateRenderPass = nullptr;
    PFN_vkCreateRenderPass2 CreateRenderPass2 = nullptr;
    PFN_vkCreateRenderPass2KHR CreateRenderPass2KHR = nullptr;
    PFN_vkDestroyRenderPass DestroyRenderPass = nullptr;
    PFN_vkCreateFramebuffer CreateFramebuffer = nullptr;
    PFN_vkDestroyFramebuffer DestroyFramebuffer = nullptr;
    PFN_vkCreateGraphicsPipelines CreateGraphicsPipelines = nullptr;
    PFN_vkCreateComputePipelines CreateComputePipelines = nullptr;
    PFN_vkDestroyPipeline DestroyPipeline = nullptr;
    PFN_vkInvalidateMappedMemoryRanges InvalidateMappedMemoryRanges = nullptr;
    PFN_vkFlushMappedMemoryRanges FlushMappedMemoryRanges = nullptr;
    PFN_vkCreateDescriptorPool CreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool DestroyDescriptorPool = nullptr;
    PFN_vkResetDescriptorPool ResetDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets AllocateDescriptorSets = nullptr;
    PFN_vkFreeDescriptorSets FreeDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets UpdateDescriptorSets = nullptr;
    PFN_vkCreateDescriptorUpdateTemplate CreateDescriptorUpdateTemplate = nullptr;
    PFN_vkCreateDescriptorUpdateTemplateKHR CreateDescriptorUpdateTemplateKHR = nullptr;
    PFN_vkDestroyDescriptorUpdateTemplate DestroyDescriptorUpdateTemplate = nullptr;
    PFN_vkDestroyDescriptorUpdateTemplateKHR DestroyDescriptorUpdateTemplateKHR = nullptr;
    PFN_vkUpdateDescriptorSetWithTemplate UpdateDescriptorSetWithTemplate = nullptr;
    PFN_vkUpdateDescriptorSetWithTemplateKHR UpdateDescriptorSetWithTemplateKHR = nullptr;
    PFN_vkCreateQueryPool CreateQueryPool = nullptr;
    PFN_vkDestroyQueryPool DestroyQueryPool = nullptr;
    PFN_vkResetQueryPool ResetQueryPool = nullptr;
    PFN_vkResetQueryPoolEXT ResetQueryPoolEXT = nullptr;
    PFN_vkGetQueryPoolResults GetQueryPoolResults = nullptr;
    PFN_vkCreateSwapchainKHR CreateSwapchainKHR = nullptr;
    PFN_vkDestroySwapchainKHR DestroySwapchainKHR = nullptr;
    PFN_vkGetSwapchainImagesKHR GetSwapchainImagesKHR = nullptr;
    PFN_vkAcquireNextImageKHR AcquireNextImageKHR = nullptr;
    PFN_vkAcquireNextImage2KHR AcquireNextImage2KHR = nullptr;
    PFN_vkQueuePresentKHR QueuePresentKHR = nullptr;
#ifdef VK_KHR_present_wait
    PFN_vkWaitForPresentKHR WaitForPresentKHR = nullptr;
    PFN_vkVoidFunction WaitForPresent2KHR = nullptr;
    PFN_vkVoidFunction AcquireFullScreenExclusiveModeEXT = nullptr;
    PFN_vkVoidFunction ReleaseFullScreenExclusiveModeEXT = nullptr;
#endif
#ifdef VK_EXT_swapchain_maintenance1
    PFN_vkReleaseSwapchainImagesEXT ReleaseSwapchainImagesEXT = nullptr;
#endif
#ifdef VK_KHR_shared_presentable_image
    PFN_vkGetSwapchainStatusKHR GetSwapchainStatusKHR = nullptr;
#endif
#ifdef VK_NV_low_latency2
    PFN_vkSetLatencySleepModeNV SetLatencySleepModeNV = nullptr;
    PFN_vkLatencySleepNV LatencySleepNV = nullptr;
    PFN_vkSetLatencyMarkerNV SetLatencyMarkerNV = nullptr;
    PFN_vkGetLatencyTimingsNV GetLatencyTimingsNV = nullptr;
#endif
#ifdef VK_EXT_hdr_metadata
    PFN_vkSetHdrMetadataEXT SetHdrMetadataEXT = nullptr;
#endif
#ifdef VK_GOOGLE_display_timing
    PFN_vkGetRefreshCycleDurationGOOGLE GetRefreshCycleDurationGOOGLE = nullptr;
    PFN_vkGetPastPresentationTimingGOOGLE GetPastPresentationTimingGOOGLE = nullptr;
#endif
#ifdef VK_EXT_debug_utils
    PFN_vkSetDebugUtilsObjectNameEXT SetDebugUtilsObjectNameEXT = nullptr;
    PFN_vkSetDebugUtilsObjectTagEXT SetDebugUtilsObjectTagEXT = nullptr;
#endif
    PFN_vkCreateCommandPool CreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool DestroyCommandPool = nullptr;
    PFN_vkResetCommandPool ResetCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers = nullptr;
    PFN_vkFreeCommandBuffers FreeCommandBuffers = nullptr;
    PFN_vkResetCommandBuffer ResetCommandBuffer = nullptr;
    PFN_vkBeginCommandBuffer BeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer EndCommandBuffer = nullptr;
    PFN_vkCreateFence CreateFence = nullptr;
    PFN_vkDestroyFence DestroyFence = nullptr;
    PFN_vkResetFences ResetFences = nullptr;
    PFN_vkWaitForFences WaitForFences = nullptr;
    PFN_vkQueueSubmit QueueSubmit = nullptr;
    PFN_vkQueueSubmit2 QueueSubmit2 = nullptr;
    PFN_vkQueueSubmit2KHR QueueSubmit2KHR = nullptr;
    PFN_vkSignalSemaphore SignalSemaphore = nullptr;
    PFN_vkSignalSemaphoreKHR SignalSemaphoreKHR = nullptr;
    PFN_vkGetSemaphoreCounterValue GetSemaphoreCounterValue = nullptr;
    PFN_vkGetSemaphoreCounterValueKHR GetSemaphoreCounterValueKHR = nullptr;
    PFN_vkWaitSemaphores WaitSemaphores = nullptr;
    PFN_vkWaitSemaphoresKHR WaitSemaphoresKHR = nullptr;
    PFN_vkCreateSemaphore CreateSemaphore = nullptr;
    PFN_vkDestroySemaphore DestroySemaphore = nullptr;

    // Command buffer dispatch pointers
    PFN_vkCmdBindPipeline CmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets CmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants CmdPushConstants = nullptr;
#ifdef VK_KHR_MAINTENANCE_6_EXTENSION_NAME
    PFN_vkCmdBindDescriptorSets2KHR CmdBindDescriptorSets2KHR = nullptr;
    PFN_vkCmdPushConstants2KHR CmdPushConstants2KHR = nullptr;
    PFN_vkCmdPushDescriptorSet2KHR CmdPushDescriptorSet2KHR = nullptr;
    PFN_vkCmdPushDescriptorSetWithTemplate2KHR CmdPushDescriptorSetWithTemplate2KHR = nullptr;
#endif
    PFN_vkCmdSetViewport CmdSetViewport = nullptr;
    PFN_vkCmdSetViewportWithCount CmdSetViewportWithCount = nullptr;
    PFN_vkCmdSetViewportWithCountEXT CmdSetViewportWithCountEXT = nullptr;
    PFN_vkCmdSetScissor CmdSetScissor = nullptr;
    PFN_vkCmdSetScissorWithCount CmdSetScissorWithCount = nullptr;
    PFN_vkCmdSetScissorWithCountEXT CmdSetScissorWithCountEXT = nullptr;
    PFN_vkCmdSetCullMode CmdSetCullMode = nullptr;
    PFN_vkCmdSetCullModeEXT CmdSetCullModeEXT = nullptr;
    PFN_vkCmdSetFrontFace CmdSetFrontFace = nullptr;
    PFN_vkCmdSetFrontFaceEXT CmdSetFrontFaceEXT = nullptr;
    PFN_vkCmdSetPrimitiveTopology CmdSetPrimitiveTopology = nullptr;
    PFN_vkCmdSetPrimitiveTopologyEXT CmdSetPrimitiveTopologyEXT = nullptr;
    PFN_vkCmdSetDepthTestEnable CmdSetDepthTestEnable = nullptr;
    PFN_vkCmdSetDepthTestEnableEXT CmdSetDepthTestEnableEXT = nullptr;
    PFN_vkCmdSetDepthWriteEnable CmdSetDepthWriteEnable = nullptr;
    PFN_vkCmdSetDepthWriteEnableEXT CmdSetDepthWriteEnableEXT = nullptr;
    PFN_vkCmdSetDepthCompareOp CmdSetDepthCompareOp = nullptr;
    PFN_vkCmdSetDepthCompareOpEXT CmdSetDepthCompareOpEXT = nullptr;
    PFN_vkCmdSetDepthBoundsTestEnable CmdSetDepthBoundsTestEnable = nullptr;
    PFN_vkCmdSetDepthBoundsTestEnableEXT CmdSetDepthBoundsTestEnableEXT = nullptr;
    PFN_vkCmdSetDepthBounds CmdSetDepthBounds = nullptr;
    PFN_vkCmdSetStencilTestEnable CmdSetStencilTestEnable = nullptr;
    PFN_vkCmdSetStencilTestEnableEXT CmdSetStencilTestEnableEXT = nullptr;
    PFN_vkCmdSetStencilOp CmdSetStencilOp = nullptr;
    PFN_vkCmdSetStencilOpEXT CmdSetStencilOpEXT = nullptr;
    PFN_vkCmdSetStencilReference CmdSetStencilReference = nullptr;
    PFN_vkCmdSetStencilCompareMask CmdSetStencilCompareMask = nullptr;
    PFN_vkCmdSetStencilWriteMask CmdSetStencilWriteMask = nullptr;
    PFN_vkCmdSetDepthBiasEnable CmdSetDepthBiasEnable = nullptr;
    PFN_vkCmdSetDepthBiasEnableEXT CmdSetDepthBiasEnableEXT = nullptr;
    PFN_vkCmdSetDepthBias CmdSetDepthBias = nullptr;
    PFN_vkCmdSetDepthBias2EXT CmdSetDepthBias2EXT = nullptr;
    PFN_vkCmdSetRasterizerDiscardEnable CmdSetRasterizerDiscardEnable = nullptr;
    PFN_vkCmdSetRasterizerDiscardEnableEXT CmdSetRasterizerDiscardEnableEXT = nullptr;
    PFN_vkCmdSetPrimitiveRestartEnable CmdSetPrimitiveRestartEnable = nullptr;
    PFN_vkCmdSetPrimitiveRestartEnableEXT CmdSetPrimitiveRestartEnableEXT = nullptr;
    PFN_vkCmdSetLineWidth CmdSetLineWidth = nullptr;
    PFN_vkCmdSetLineStippleEXT CmdSetLineStippleEXT = nullptr;
    PFN_vkCmdSetBlendConstants CmdSetBlendConstants = nullptr;
    PFN_vkCmdSetColorWriteEnableEXT CmdSetColorWriteEnableEXT = nullptr;
    PFN_vkCmdSetDiscardRectangleEXT CmdSetDiscardRectangleEXT = nullptr;
    PFN_vkCmdSetDiscardRectangleEnableEXT CmdSetDiscardRectangleEnableEXT = nullptr;
    PFN_vkCmdSetDiscardRectangleModeEXT CmdSetDiscardRectangleModeEXT = nullptr;
    PFN_vkCmdSetVertexInputEXT CmdSetVertexInputEXT = nullptr;
    PFN_vkCmdSetSampleLocationsEXT CmdSetSampleLocationsEXT = nullptr;
    PFN_vkCmdSetSampleLocationsEnableEXT CmdSetSampleLocationsEnableEXT = nullptr;
    PFN_vkCmdSetPatchControlPointsEXT CmdSetPatchControlPointsEXT = nullptr;
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
    PFN_vkCmdSetRasterizationSamplesEXT CmdSetRasterizationSamplesEXT = nullptr;
#endif
    PFN_vkCmdSetFragmentShadingRateKHR CmdSetFragmentShadingRateKHR = nullptr;
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
    PFN_vkCmdSetRenderingAttachmentLocationsKHR CmdSetRenderingAttachmentLocationsKHR = nullptr;
    PFN_vkCmdSetRenderingInputAttachmentIndicesKHR CmdSetRenderingInputAttachmentIndicesKHR = nullptr;
#endif
    PFN_vkCmdBindVertexBuffers CmdBindVertexBuffers = nullptr;
    PFN_vkCmdBindVertexBuffers2 CmdBindVertexBuffers2 = nullptr;
    PFN_vkCmdBindVertexBuffers2EXT CmdBindVertexBuffers2EXT = nullptr;
    PFN_vkCmdBindIndexBuffer CmdBindIndexBuffer = nullptr;
#ifdef VK_KHR_MAINTENANCE_5_EXTENSION_NAME
    PFN_vkCmdBindIndexBuffer2KHR CmdBindIndexBuffer2KHR = nullptr;
#endif
    PFN_vkCmdDraw CmdDraw = nullptr;
    PFN_vkCmdDrawIndexed CmdDrawIndexed = nullptr;
    PFN_vkCmdDrawIndirect CmdDrawIndirect = nullptr;
    PFN_vkCmdDrawIndexedIndirect CmdDrawIndexedIndirect = nullptr;
    PFN_vkCmdDrawIndirectCount CmdDrawIndirectCount = nullptr;
    PFN_vkCmdDrawIndirectCountKHR CmdDrawIndirectCountKHR = nullptr;
    PFN_vkCmdDrawIndexedIndirectCount CmdDrawIndexedIndirectCount = nullptr;
    PFN_vkCmdDrawIndexedIndirectCountKHR CmdDrawIndexedIndirectCountKHR = nullptr;
    PFN_vkCmdDrawMeshTasksEXT CmdDrawMeshTasksEXT = nullptr;
    PFN_vkCmdDrawMeshTasksIndirectEXT CmdDrawMeshTasksIndirectEXT = nullptr;
    PFN_vkCmdDrawMeshTasksIndirectCountEXT CmdDrawMeshTasksIndirectCountEXT = nullptr;
    PFN_vkCmdBeginConditionalRenderingEXT CmdBeginConditionalRenderingEXT = nullptr;
    PFN_vkCmdEndConditionalRenderingEXT CmdEndConditionalRenderingEXT = nullptr;
    PFN_vkCmdDispatch CmdDispatch = nullptr;
    PFN_vkCmdDispatchIndirect CmdDispatchIndirect = nullptr;
    PFN_vkCmdBeginRenderPass CmdBeginRenderPass = nullptr;
    PFN_vkCmdBeginRenderPass2 CmdBeginRenderPass2 = nullptr;
    PFN_vkCmdBeginRenderPass2KHR CmdBeginRenderPass2KHR = nullptr;
    PFN_vkCmdEndRenderPass CmdEndRenderPass = nullptr;
    PFN_vkCmdEndRenderPass2 CmdEndRenderPass2 = nullptr;
    PFN_vkCmdEndRenderPass2KHR CmdEndRenderPass2KHR = nullptr;
    PFN_vkCmdNextSubpass CmdNextSubpass = nullptr;
    PFN_vkCmdNextSubpass2 CmdNextSubpass2 = nullptr;
    PFN_vkCmdNextSubpass2KHR CmdNextSubpass2KHR = nullptr;
    PFN_vkCmdBeginRendering CmdBeginRendering = nullptr;
    PFN_vkCmdBeginRenderingKHR CmdBeginRenderingKHR = nullptr;
    PFN_vkCmdEndRendering CmdEndRendering = nullptr;
    PFN_vkCmdEndRenderingKHR CmdEndRenderingKHR = nullptr;
    PFN_vkCmdCopyBuffer CmdCopyBuffer = nullptr;
    PFN_vkCmdCopyBuffer2 CmdCopyBuffer2 = nullptr;
    PFN_vkCmdCopyBuffer2KHR CmdCopyBuffer2KHR = nullptr;
    PFN_vkCmdCopyBufferToImage CmdCopyBufferToImage = nullptr;
    PFN_vkCmdCopyBufferToImage2 CmdCopyBufferToImage2 = nullptr;
    PFN_vkCmdCopyBufferToImage2KHR CmdCopyBufferToImage2KHR = nullptr;
    PFN_vkCmdCopyImageToBuffer CmdCopyImageToBuffer = nullptr;
    PFN_vkCmdCopyImageToBuffer2 CmdCopyImageToBuffer2 = nullptr;
    PFN_vkCmdCopyImageToBuffer2KHR CmdCopyImageToBuffer2KHR = nullptr;
    PFN_vkCmdFillBuffer CmdFillBuffer = nullptr;
    PFN_vkCmdUpdateBuffer CmdUpdateBuffer = nullptr;
    PFN_vkCmdClearAttachments CmdClearAttachments = nullptr;
    PFN_vkCmdClearColorImage CmdClearColorImage = nullptr;
    PFN_vkCmdClearDepthStencilImage CmdClearDepthStencilImage = nullptr;
    PFN_vkCmdBlitImage CmdBlitImage = nullptr;
    PFN_vkCmdBlitImage2 CmdBlitImage2 = nullptr;
    PFN_vkCmdBlitImage2KHR CmdBlitImage2KHR = nullptr;
    PFN_vkCmdCopyImage CmdCopyImage = nullptr;
    PFN_vkCmdCopyImage2 CmdCopyImage2 = nullptr;
    PFN_vkCmdCopyImage2KHR CmdCopyImage2KHR = nullptr;
    PFN_vkCmdResolveImage CmdResolveImage = nullptr;
    PFN_vkCmdResolveImage2 CmdResolveImage2 = nullptr;
    PFN_vkCmdResolveImage2KHR CmdResolveImage2KHR = nullptr;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier = nullptr;
    PFN_vkCmdPipelineBarrier2 CmdPipelineBarrier2 = nullptr;
    PFN_vkCmdPipelineBarrier2KHR CmdPipelineBarrier2KHR = nullptr;
    PFN_vkCmdWaitEvents CmdWaitEvents = nullptr;
    PFN_vkCmdWaitEvents2 CmdWaitEvents2 = nullptr;
    PFN_vkCmdWaitEvents2KHR CmdWaitEvents2KHR = nullptr;
    PFN_vkCmdPushDescriptorSetKHR CmdPushDescriptorSetKHR = nullptr;
    PFN_vkCmdPushDescriptorSetWithTemplateKHR CmdPushDescriptorSetWithTemplateKHR = nullptr;
    PFN_vkCmdExecuteCommands CmdExecuteCommands = nullptr;

    // Query commands
    PFN_vkCmdResetQueryPool CmdResetQueryPool = nullptr;
    PFN_vkCmdBeginQuery CmdBeginQuery = nullptr;
    PFN_vkCmdEndQuery CmdEndQuery = nullptr;
    PFN_vkCmdBeginQueryIndexedEXT CmdBeginQueryIndexedEXT = nullptr;
    PFN_vkCmdEndQueryIndexedEXT CmdEndQueryIndexedEXT = nullptr;
    PFN_vkCmdCopyQueryPoolResults CmdCopyQueryPoolResults = nullptr;
    PFN_vkCmdWriteTimestamp CmdWriteTimestamp = nullptr;
    PFN_vkCmdWriteTimestamp2 CmdWriteTimestamp2 = nullptr;
    PFN_vkCmdWriteTimestamp2KHR CmdWriteTimestamp2KHR = nullptr;

    // Ray Tracing & Micromap commands
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    PFN_vkCreateAccelerationStructureKHR CreateAccelerationStructureKHR = nullptr;
    PFN_vkDestroyAccelerationStructureKHR DestroyAccelerationStructureKHR = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR GetAccelerationStructureDeviceAddressKHR = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR CmdBuildAccelerationStructuresKHR = nullptr;
    PFN_vkCmdBuildAccelerationStructuresIndirectKHR CmdBuildAccelerationStructuresIndirectKHR = nullptr;
    PFN_vkCmdCopyAccelerationStructureKHR CmdCopyAccelerationStructureKHR = nullptr;
    PFN_vkCmdCopyAccelerationStructureToMemoryKHR CmdCopyAccelerationStructureToMemoryKHR = nullptr;
    PFN_vkCmdWriteAccelerationStructuresPropertiesKHR CmdWriteAccelerationStructuresPropertiesKHR = nullptr;
    PFN_vkGetDeviceAccelerationStructureCompatibilityKHR GetDeviceAccelerationStructureCompatibilityKHR = nullptr;
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
    PFN_vkCreateRayTracingPipelinesKHR CreateRayTracingPipelinesKHR = nullptr;
    PFN_vkGetRayTracingShaderGroupHandlesKHR GetRayTracingShaderGroupHandlesKHR = nullptr;
    PFN_vkCmdTraceRaysKHR CmdTraceRaysKHR = nullptr;
    PFN_vkCmdTraceRaysIndirectKHR CmdTraceRaysIndirectKHR = nullptr;
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
    PFN_vkCmdTraceRaysIndirect2KHR CmdTraceRaysIndirect2KHR = nullptr;
#endif
    PFN_vkCmdSetRayTracingPipelineStackSizeKHR CmdSetRayTracingPipelineStackSizeKHR = nullptr;
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
    PFN_vkCreateMicromapEXT CreateMicromapEXT = nullptr;
    PFN_vkDestroyMicromapEXT DestroyMicromapEXT = nullptr;
    PFN_vkCmdBuildMicromapsEXT CmdBuildMicromapsEXT = nullptr;
#endif
};


extern std::shared_mutex g_tbl_mtx;
extern std::unordered_map<void*, InstData*> g_inst_map;
extern std::unordered_map<void*, DevData*> g_dev_map;
extern std::atomic<void*> g_fast_dev_key;
extern std::atomic<DevData*> g_fast_dev_ptr;
extern PfnVclockOnPresent g_vclock_on_present;
extern std::once_flag g_vclock_resolve_once;

inline InstData* get_inst(void* h) {
    std::shared_lock<std::shared_mutex> lk(g_tbl_mtx);
    auto it = g_inst_map.find(dkey(h));
    return it != g_inst_map.end() ? it->second : nullptr;
}
inline DevData* get_dev(void* h) {
    void* k = dkey(h);
    if (__builtin_expect(k != nullptr && k == g_fast_dev_key.load(std::memory_order_acquire), 1)) {
        DevData* fd = g_fast_dev_ptr.load(std::memory_order_acquire);
        if (__builtin_expect(fd != nullptr, 1)) return fd;
    }
    std::shared_lock<std::shared_mutex> lk(g_tbl_mtx);
    auto it = g_dev_map.find(k);
    return it != g_dev_map.end() ? it->second : nullptr;
}
inline CbRec* get_cb(DevData* dd, VkCommandBuffer cb) {
    struct TlCbSlot { DevData* dd = nullptr; VkCommandBuffer cb = VK_NULL_HANDLE; CbRec* rec = nullptr; uint64_t epoch = 0; };
    static thread_local TlCbSlot cache[4];
    static thread_local uint32_t next_slot = 0u;
    const uint64_t ep = dd->cb_epoch.load(std::memory_order_acquire);
    for (uint32_t i = 0; i < 4u; ++i) {
        if (__builtin_expect(cache[i].cb == cb && cache[i].dd == dd && cache[i].epoch == ep, 1)) {
            return cache[i].rec;
        }
    }
    std::shared_lock<std::shared_mutex> lk(dd->cb_mtx);
    auto it = dd->cb_map.find(cb);
    CbRec* rec = (it != dd->cb_map.end()) ? it->second : nullptr;
    if (rec) {
        cache[next_slot & 3u] = {dd, cb, rec, ep};
        next_slot++;
    }
    return rec;
}


inline uint8_t f16_to_u8(uint16_t h) {
    uint32_t sign = (h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    float f = 0.0f;
    if (exp == 0) f = std::ldexp((float)mant, -24);
    else if (exp < 31) f = std::ldexp((float)(mant | 0x400u), (int)exp - 25);
    if (sign) f = -f;
    float v = std::max(0.0f, std::min(1.0f, f));
    return (uint8_t)std::lround(v * 255.0f);
}


struct ExpandedDescWrites {
    std::vector<VkWriteDescriptorSet> writes;
    std::vector<VkDescriptorImageInfo> imgs;
    std::vector<VkDescriptorBufferInfo> bufs;
    std::vector<VkBufferView> bviews;
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    std::vector<VkAccelerationStructureKHR> ases;
    std::vector<VkWriteDescriptorSetAccelerationStructureKHR> as_writes;
#endif
#ifdef VK_EXT_INLINE_UNIFORM_BLOCK_EXTENSION_NAME
    std::vector<VkWriteDescriptorSetInlineUniformBlock> iub_writes;
#endif
    void clear() noexcept {
        writes.clear();
        imgs.clear();
        bufs.clear();
        bviews.clear();
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        ases.clear();
        as_writes.clear();
#endif
#ifdef VK_EXT_INLINE_UNIFORM_BLOCK_EXTENSION_NAME
        iub_writes.clear();
#endif
    }
};

uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req);
void drain_live_dumps(DevData* dd);
void stop_and_destroy_live_dumps(DevData* dd, VkDevice d);
bool ensure_zsnap_mid_buf(DevData* dd);
bool enqueue_live_frame_dump(DevData* dd, VkQueue q, VkImage img, uint32_t w, uint32_t h,
                                    VkFormat fmt, const std::string& path,
                                    uint32_t wait_cnt, const VkSemaphore* wait_sems,
                                    VkSemaphore* out_done_sem,
                                    const smrast::capture::MainDepthSnapInfo* depth_info = nullptr,
                                    const std::string& depth_path = {},
                                    bool depth_from_mid_buf = false);
uint8_t get_queue_slot(DevData* dd, VkQueue q);
VKAPI_ATTR void VKAPI_CALL hk_GetDeviceQueue(VkDevice d, uint32_t qf, uint32_t qi, VkQueue* q);
VKAPI_ATTR void VKAPI_CALL hk_GetDeviceQueue2(VkDevice d, const VkDeviceQueueInfo2* info, VkQueue* q);
VKAPI_ATTR VkResult VKAPI_CALL hk_AllocateMemory(
    VkDevice d, const VkMemoryAllocateInfo* a, const VkAllocationCallbacks* c, VkDeviceMemory* m);
VKAPI_ATTR void VKAPI_CALL hk_FreeMemory(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks* c);
VKAPI_ATTR VkResult VKAPI_CALL hk_MapMemory(
    VkDevice d, VkDeviceMemory m, VkDeviceSize off, VkDeviceSize sz, VkMemoryMapFlags fl, void** pp);
VKAPI_ATTR void VKAPI_CALL hk_UnmapMemory(VkDevice d, VkDeviceMemory m);
VKAPI_ATTR VkResult VKAPI_CALL hk_FlushMappedMemoryRanges(
    VkDevice d, uint32_t cnt, const VkMappedMemoryRange* ranges);
#ifdef VK_KHR_MAP_MEMORY_2_EXTENSION_NAME
VKAPI_ATTR VkResult VKAPI_CALL hk_MapMemory2KHR(VkDevice d, const VkMemoryMapInfoKHR* info, void** pp);
#endif
#ifdef VK_KHR_MAP_MEMORY_2_EXTENSION_NAME
VKAPI_ATTR VkResult VKAPI_CALL hk_UnmapMemory2KHR(VkDevice d, const VkMemoryUnmapInfoKHR* info);
#endif
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateBuffer(
    VkDevice d, const VkBufferCreateInfo* ci, const VkAllocationCallbacks* c, VkBuffer* out);
VKAPI_ATTR void VKAPI_CALL hk_DestroyBuffer(VkDevice d, VkBuffer b, const VkAllocationCallbacks* c);
VKAPI_ATTR VkResult VKAPI_CALL hk_BindBufferMemory(VkDevice d, VkBuffer b, VkDeviceMemory m, VkDeviceSize off);
VKAPI_ATTR VkResult VKAPI_CALL hk_BindBufferMemory2(VkDevice d, uint32_t c, const VkBindBufferMemoryInfo* i);
VKAPI_ATTR VkResult VKAPI_CALL hk_BindBufferMemory2KHR(VkDevice d, uint32_t c, const VkBindBufferMemoryInfo* i);
VKAPI_ATTR VkDeviceAddress VKAPI_CALL hk_GetBufferDeviceAddress(VkDevice d, const VkBufferDeviceAddressInfo* i);
VKAPI_ATTR VkDeviceAddress VKAPI_CALL hk_GetBufferDeviceAddressKHR(VkDevice d, const VkBufferDeviceAddressInfo* i);
VKAPI_ATTR VkDeviceAddress VKAPI_CALL hk_GetBufferDeviceAddressEXT(VkDevice d, const VkBufferDeviceAddressInfo* i);
VKAPI_ATTR VkResult VKAPI_CALL hk_QueueBindSparse(VkQueue q, uint32_t cnt, const VkBindSparseInfo* infos, VkFence f);
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateImage(VkDevice d, const VkImageCreateInfo* ci, const VkAllocationCallbacks* c, VkImage* out);
VKAPI_ATTR void VKAPI_CALL hk_DestroyImage(VkDevice d, VkImage im, const VkAllocationCallbacks* c);
VKAPI_ATTR VkResult VKAPI_CALL hk_BindImageMemory(VkDevice d, VkImage im, VkDeviceMemory m, VkDeviceSize off);
VKAPI_ATTR VkResult VKAPI_CALL hk_BindImageMemory2(VkDevice d, uint32_t c, const VkBindImageMemoryInfo* i);
VKAPI_ATTR VkResult VKAPI_CALL hk_BindImageMemory2KHR(VkDevice d, uint32_t c, const VkBindImageMemoryInfo* i);
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateImageView(VkDevice d, const VkImageViewCreateInfo* ci, const VkAllocationCallbacks* c, VkImageView* out);
VKAPI_ATTR void VKAPI_CALL hk_DestroyImageView(VkDevice d, VkImageView v, const VkAllocationCallbacks* c);
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateBufferView(VkDevice d, const VkBufferViewCreateInfo* ci, const VkAllocationCallbacks* c, VkBufferView* out);
VKAPI_ATTR void VKAPI_CALL hk_DestroyBufferView(VkDevice d, VkBufferView v, const VkAllocationCallbacks* c);
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateSampler(VkDevice d, const VkSamplerCreateInfo* ci, const VkAllocationCallbacks* c, VkSampler* out);
VKAPI_ATTR void VKAPI_CALL hk_DestroySampler(VkDevice d, VkSampler s, const VkAllocationCallbacks* c);
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateShaderModule(VkDevice d, const VkShaderModuleCreateInfo* ci, const VkAllocationCallbacks* c, VkShaderModule* out);
VKAPI_ATTR void VKAPI_CALL hk_DestroyShaderModule(VkDevice d, VkShaderModule m, const VkAllocationCallbacks* c);
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateDescriptorSetLayout(VkDevice d, const VkDescriptorSetLayoutCreateInfo* ci, const VkAllocationCallbacks* c, VkDescriptorSetLayout* out);
VKAPI_ATTR void VKAPI_CALL hk_DestroyDescriptorSetLayout(VkDevice d, VkDescriptorSetLayout l, const VkAllocationCallbacks* c);
VKAPI_ATTR VkResult VKAPI_CALL hk_CreatePipelineLayout(VkDevice d, const VkPipelineLayoutCreateInfo* ci, const VkAllocationCallbacks* c, VkPipelineLayout* out);
VKAPI_ATTR void VKAPI_CALL hk_DestroyPipelineLayout(VkDevice d, VkPipelineLayout l, const VkAllocationCallbacks* c);
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateRenderPass(VkDevice d, const VkRenderPassCreateInfo* ci, const VkAllocationCallbacks* c, VkRenderPass* out);
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateRenderPass2(VkDevice d, const VkRenderPassCreateInfo2* ci, const VkAllocationCallbacks* c, VkRenderPass* o);
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateRenderPass2KHR(VkDevice d, const VkRenderPassCreateInfo2* ci, const VkAllocationCallbacks* c, VkRenderPass* o);
VKAPI_ATTR void VKAPI_CALL hk_DestroyRenderPass(VkDevice d, VkRenderPass rp, const VkAllocationCallbacks* c);
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateFramebuffer(VkDevice d, const VkFramebufferCreateInfo* ci, const VkAllocationCallbacks* c, VkFramebuffer* out);
VKAPI_ATTR void VKAPI_CALL hk_DestroyFramebuffer(VkDevice d, VkFramebuffer fb, const VkAllocationCallbacks* c);
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateGraphicsPipelines(
    VkDevice d, VkPipelineCache pc, uint32_t cnt, const VkGraphicsPipelineCreateInfo* cis, const VkAllocationCallbacks* c, VkPipeline* outs);
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateComputePipelines(
    VkDevice d, VkPipelineCache pc, uint32_t cnt, const VkComputePipelineCreateInfo* cis, const VkAllocationCallbacks* c, VkPipeline* outs);
VKAPI_ATTR void VKAPI_CALL hk_DestroyPipeline(VkDevice d, VkPipeline p, const VkAllocationCallbacks* c);
VKAPI_ATTR VkResult VKAPI_CALL hk_AllocateDescriptorSets(VkDevice d, const VkDescriptorSetAllocateInfo* ai, VkDescriptorSet* outs);
VKAPI_ATTR VkResult VKAPI_CALL hk_FreeDescriptorSets(VkDevice d, VkDescriptorPool pool, uint32_t cnt, const VkDescriptorSet* sets);
VKAPI_ATTR VkResult VKAPI_CALL hk_ResetDescriptorPool(VkDevice d, VkDescriptorPool pool, VkDescriptorPoolResetFlags fl);
VKAPI_ATTR void VKAPI_CALL hk_DestroyDescriptorPool(VkDevice d, VkDescriptorPool pool, const VkAllocationCallbacks* c);
VKAPI_ATTR void VKAPI_CALL hk_UpdateDescriptorSets(
    VkDevice d, uint32_t wc, const VkWriteDescriptorSet* ws, uint32_t cc, const VkCopyDescriptorSet* cs);
void expand_desc_template(const DevData::DescTemplateRec& tpl,
                                 VkDescriptorSet dst_set,
                                 const void* pData,
                                 ExpandedDescWrites& out);
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateDescriptorUpdateTemplate(
    VkDevice d, const VkDescriptorUpdateTemplateCreateInfo* ci, const VkAllocationCallbacks* c, VkDescriptorUpdateTemplate* out);
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateDescriptorUpdateTemplateKHR(
    VkDevice d, const VkDescriptorUpdateTemplateCreateInfo* ci, const VkAllocationCallbacks* c, VkDescriptorUpdateTemplate* out);
VKAPI_ATTR void VKAPI_CALL hk_DestroyDescriptorUpdateTemplate(
    VkDevice d, VkDescriptorUpdateTemplate tpl, const VkAllocationCallbacks* c);
VKAPI_ATTR void VKAPI_CALL hk_DestroyDescriptorUpdateTemplateKHR(
    VkDevice d, VkDescriptorUpdateTemplate tpl, const VkAllocationCallbacks* c);
VKAPI_ATTR void VKAPI_CALL hk_UpdateDescriptorSetWithTemplate(
    VkDevice d, VkDescriptorSet ds, VkDescriptorUpdateTemplate tpl, const void* pData);
VKAPI_ATTR void VKAPI_CALL hk_UpdateDescriptorSetWithTemplateKHR(
    VkDevice d, VkDescriptorSet ds, VkDescriptorUpdateTemplate tpl, const void* pData);
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateQueryPool(VkDevice d, const VkQueryPoolCreateInfo* ci, const VkAllocationCallbacks* c, VkQueryPool* out);
VKAPI_ATTR void VKAPI_CALL hk_DestroyQueryPool(VkDevice d, VkQueryPool qp, const VkAllocationCallbacks* c);
VKAPI_ATTR void VKAPI_CALL hk_ResetQueryPool(VkDevice d, VkQueryPool qp, uint32_t fq, uint32_t qc);
VKAPI_ATTR void VKAPI_CALL hk_ResetQueryPoolEXT(VkDevice d, VkQueryPool qp, uint32_t fq, uint32_t qc);
VKAPI_ATTR VkResult VKAPI_CALL hk_GetQueryPoolResults(
    VkDevice d, VkQueryPool qp, uint32_t fq, uint32_t qc, size_t dataSize, void* pData, VkDeviceSize stride, VkQueryResultFlags fl);
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateAccelerationStructureKHR(
    VkDevice d, const VkAccelerationStructureCreateInfoKHR* ci, const VkAllocationCallbacks* c, VkAccelerationStructureKHR* out);
#endif
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_DestroyAccelerationStructureKHR(VkDevice d, VkAccelerationStructureKHR as, const VkAllocationCallbacks* c);
#endif
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
VKAPI_ATTR VkDeviceAddress VKAPI_CALL hk_GetAccelerationStructureDeviceAddressKHR(VkDevice d, const VkAccelerationStructureDeviceAddressInfoKHR* info);
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateRayTracingPipelinesKHR(
    VkDevice d, VkDeferredOperationKHR dop, VkPipelineCache pc, uint32_t cnt,
    const VkRayTracingPipelineCreateInfoKHR* cis, const VkAllocationCallbacks* c, VkPipeline* outs);
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
VKAPI_ATTR VkResult VKAPI_CALL hk_GetRayTracingShaderGroupHandlesKHR(
    VkDevice d, VkPipeline pipe, uint32_t firstGroup, uint32_t groupCount, size_t dataSize, void* pData);
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateMicromapEXT(VkDevice d, const VkMicromapCreateInfoEXT* ci, const VkAllocationCallbacks* c, VkMicromapEXT* out);
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_DestroyMicromapEXT(VkDevice d, VkMicromapEXT mm, const VkAllocationCallbacks* c);
#endif
void destroy_virtual_swapchain_resources(DevData* dd, VkDevice d, VkSwapchainKHR sc, ScInfo& si);
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateSwapchainKHR(
    VkDevice d, const VkSwapchainCreateInfoKHR* ci, const VkAllocationCallbacks* c, VkSwapchainKHR* out);
VKAPI_ATTR void VKAPI_CALL hk_DestroySwapchainKHR(VkDevice d, VkSwapchainKHR sc, const VkAllocationCallbacks* c);
VKAPI_ATTR VkResult VKAPI_CALL hk_GetSwapchainImagesKHR(VkDevice d, VkSwapchainKHR sc, uint32_t* cnt, VkImage* imgs);
VKAPI_ATTR VkResult VKAPI_CALL hk_AcquireNextImageKHR(
    VkDevice d, VkSwapchainKHR sc, uint64_t timeout, VkSemaphore sem, VkFence fence, uint32_t* pImgIdx);
VKAPI_ATTR VkResult VKAPI_CALL hk_AcquireNextImage2KHR(
    VkDevice d, const VkAcquireNextImageInfoKHR* info, uint32_t* pImgIdx);
#ifdef VK_KHR_present_wait
VKAPI_ATTR VkResult VKAPI_CALL hk_WaitForPresentKHR(
    VkDevice d, VkSwapchainKHR sc, uint64_t presentId, uint64_t timeout);
struct SmPresentWait2InfoKHR {
    VkStructureType sType;
    const void*     pNext;
    uint64_t        presentId;
    uint64_t        timeout;
};
VKAPI_ATTR VkResult VKAPI_CALL hk_WaitForPresent2KHR(
    VkDevice d, VkSwapchainKHR sc, const SmPresentWait2InfoKHR* pPresentWait2Info);
VKAPI_ATTR VkResult VKAPI_CALL hk_AcquireFullScreenExclusiveModeEXT(VkDevice d, VkSwapchainKHR sc);
VKAPI_ATTR VkResult VKAPI_CALL hk_ReleaseFullScreenExclusiveModeEXT(VkDevice d, VkSwapchainKHR sc);
#endif
#ifdef VK_EXT_swapchain_maintenance1
VKAPI_ATTR VkResult VKAPI_CALL hk_ReleaseSwapchainImagesEXT(
    VkDevice d, const VkReleaseSwapchainImagesInfoEXT* info);
#endif
#ifdef VK_KHR_shared_presentable_image
VKAPI_ATTR VkResult VKAPI_CALL hk_GetSwapchainStatusKHR(VkDevice d, VkSwapchainKHR sc);
#endif
#ifdef VK_NV_low_latency2
VKAPI_ATTR VkResult VKAPI_CALL hk_SetLatencySleepModeNV(
    VkDevice d, VkSwapchainKHR sc, const VkLatencySleepModeInfoNV* info);
#endif
#ifdef VK_NV_low_latency2
VKAPI_ATTR VkResult VKAPI_CALL hk_LatencySleepNV(
    VkDevice d, VkSwapchainKHR sc, const VkLatencySleepInfoNV* info);
#endif
#ifdef VK_NV_low_latency2
VKAPI_ATTR void VKAPI_CALL hk_SetLatencyMarkerNV(
    VkDevice d, VkSwapchainKHR sc, const VkSetLatencyMarkerInfoNV* info);
#endif
#ifdef VK_NV_low_latency2
VKAPI_ATTR void VKAPI_CALL hk_GetLatencyTimingsNV(
    VkDevice d, VkSwapchainKHR sc, VkGetLatencyMarkerInfoNV* info);
#endif
#ifdef VK_EXT_hdr_metadata
VKAPI_ATTR void VKAPI_CALL hk_SetHdrMetadataEXT(
    VkDevice d, uint32_t scCnt, const VkSwapchainKHR* scs, const VkHdrMetadataEXT* meta);
#endif
#ifdef VK_GOOGLE_display_timing
VKAPI_ATTR VkResult VKAPI_CALL hk_GetRefreshCycleDurationGOOGLE(
    VkDevice d, VkSwapchainKHR sc, VkRefreshCycleDurationGOOGLE* props);
#endif
#ifdef VK_GOOGLE_display_timing
VKAPI_ATTR VkResult VKAPI_CALL hk_GetPastPresentationTimingGOOGLE(
    VkDevice d, VkSwapchainKHR sc, uint32_t* cnt, VkPastPresentationTimingGOOGLE* timings);
#endif
#ifdef VK_EXT_debug_utils
VKAPI_ATTR VkResult VKAPI_CALL hk_SetDebugUtilsObjectNameEXT(
    VkDevice d, const VkDebugUtilsObjectNameInfoEXT* info);
#endif
#ifdef VK_EXT_debug_utils
VKAPI_ATTR VkResult VKAPI_CALL hk_SetDebugUtilsObjectTagEXT(
    VkDevice d, const VkDebugUtilsObjectTagInfoEXT* info);
#endif
VKAPI_ATTR VkResult VKAPI_CALL hk_QueuePresentKHR(VkQueue q, const VkPresentInfoKHR* pi);
VKAPI_ATTR VkResult VKAPI_CALL hk_AllocateCommandBuffers(VkDevice d, const VkCommandBufferAllocateInfo* ai, VkCommandBuffer* cbs);
VKAPI_ATTR void VKAPI_CALL hk_FreeCommandBuffers(VkDevice d, VkCommandPool pool, uint32_t cnt, const VkCommandBuffer* cbs);
VKAPI_ATTR void VKAPI_CALL hk_DestroyCommandPool(VkDevice d, VkCommandPool pool, const VkAllocationCallbacks* c);
VKAPI_ATTR VkResult VKAPI_CALL hk_ResetCommandPool(VkDevice d, VkCommandPool pool, VkCommandPoolResetFlags fl);
VKAPI_ATTR VkResult VKAPI_CALL hk_ResetCommandBuffer(VkCommandBuffer cb, VkCommandBufferResetFlags fl);
VKAPI_ATTR VkResult VKAPI_CALL hk_BeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo* bi);
VKAPI_ATTR VkResult VKAPI_CALL hk_EndCommandBuffer(VkCommandBuffer cb);
void flush_ready_submits_locked(DevData* dd);
void record_submit_entry_locked(DevData* dd, DevData::PendingSubmit&& ps);
VKAPI_ATTR VkResult VKAPI_CALL hk_QueueWaitIdle(VkQueue q);
VKAPI_ATTR VkResult VKAPI_CALL hk_DeviceWaitIdle(VkDevice d);
VKAPI_ATTR VkResult VKAPI_CALL hk_WaitForFences(VkDevice d, uint32_t fenceCount, const VkFence* pFences, VkBool32 waitAll, uint64_t timeout);
VKAPI_ATTR VkResult VKAPI_CALL hk_WaitSemaphores(VkDevice d, const VkSemaphoreWaitInfo* pWaitInfo, uint64_t timeout);
VKAPI_ATTR VkResult VKAPI_CALL hk_WaitSemaphoresKHR(VkDevice d, const VkSemaphoreWaitInfo* pWaitInfo, uint64_t timeout);
VKAPI_ATTR VkResult VKAPI_CALL hk_SignalSemaphore(VkDevice d, const VkSemaphoreSignalInfo* si);
VKAPI_ATTR VkResult VKAPI_CALL hk_SignalSemaphoreKHR(VkDevice d, const VkSemaphoreSignalInfo* si);
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateSemaphore(VkDevice d, const VkSemaphoreCreateInfo* ci, const VkAllocationCallbacks* c, VkSemaphore* out);
VKAPI_ATTR void VKAPI_CALL hk_DestroySemaphore(VkDevice d, VkSemaphore sem, const VkAllocationCallbacks* c);
VKAPI_ATTR VkResult VKAPI_CALL hk_QueueSubmit(VkQueue q, uint32_t cnt, const VkSubmitInfo* ps, VkFence f);
VKAPI_ATTR VkResult VKAPI_CALL hk_QueueSubmit2(VkQueue q, uint32_t c, const VkSubmitInfo2* ps, VkFence f);
VKAPI_ATTR VkResult VKAPI_CALL hk_QueueSubmit2KHR(VkQueue q, uint32_t c, const VkSubmitInfo2* ps, VkFence f);
VKAPI_ATTR void VKAPI_CALL hk_CmdBindPipeline(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipeline p);
VKAPI_ATTR void VKAPI_CALL hk_CmdBindDescriptorSets(
    VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout pl, uint32_t first,
    uint32_t cnt, const VkDescriptorSet* sets, uint32_t dcnt, const uint32_t* doffs);
VKAPI_ATTR void VKAPI_CALL hk_CmdPushConstants(
    VkCommandBuffer cb, VkPipelineLayout pl, VkShaderStageFlags st, uint32_t off, uint32_t sz, const void* vals);
#ifdef VK_KHR_MAINTENANCE_6_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdBindDescriptorSets2KHR(
    VkCommandBuffer cb, const VkBindDescriptorSetsInfoKHR* info);
#endif
#ifdef VK_KHR_MAINTENANCE_6_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdPushConstants2KHR(
    VkCommandBuffer cb, const VkPushConstantsInfoKHR* info);
#endif
VKAPI_ATTR void VKAPI_CALL hk_CmdSetViewport(VkCommandBuffer cb, uint32_t first, uint32_t cnt, const VkViewport* vps);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetViewportWithCount(VkCommandBuffer cb, uint32_t c, const VkViewport* v);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetViewportWithCountEXT(VkCommandBuffer cb, uint32_t c, const VkViewport* v);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetScissor(VkCommandBuffer cb, uint32_t first, uint32_t cnt, const VkRect2D* scs);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetScissorWithCount(VkCommandBuffer cb, uint32_t c, const VkRect2D* s);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetScissorWithCountEXT(VkCommandBuffer cb, uint32_t c, const VkRect2D* s);
#define DECL_CMD_U1(Name, Ext, Enum, ArgT) VKAPI_ATTR void VKAPI_CALL hk_Cmd##Name##Ext(VkCommandBuffer cb, ArgT v);
DECL_CMD_U1(SetCullMode, , SET_CULL, VkCullModeFlags)
DECL_CMD_U1(SetCullMode, EXT, SET_CULL, VkCullModeFlags)
DECL_CMD_U1(SetFrontFace, , SET_FF, VkFrontFace)
DECL_CMD_U1(SetFrontFace, EXT, SET_FF, VkFrontFace)
DECL_CMD_U1(SetPrimitiveTopology, , SET_TOPO, VkPrimitiveTopology)
DECL_CMD_U1(SetPrimitiveTopology, EXT, SET_TOPO, VkPrimitiveTopology)
DECL_CMD_U1(SetDepthTestEnable, , SET_DTEST, VkBool32)
DECL_CMD_U1(SetDepthTestEnable, EXT, SET_DTEST, VkBool32)
DECL_CMD_U1(SetDepthWriteEnable, , SET_DWRITE, VkBool32)
DECL_CMD_U1(SetDepthWriteEnable, EXT, SET_DWRITE, VkBool32)
DECL_CMD_U1(SetDepthCompareOp, , SET_DOP, VkCompareOp)
DECL_CMD_U1(SetDepthCompareOp, EXT, SET_DOP, VkCompareOp)
DECL_CMD_U1(SetDepthBoundsTestEnable, , SET_DB_EN, VkBool32)
DECL_CMD_U1(SetDepthBoundsTestEnable, EXT, SET_DB_EN, VkBool32)
DECL_CMD_U1(SetStencilTestEnable, , SET_STEST, VkBool32)
DECL_CMD_U1(SetStencilTestEnable, EXT, SET_STEST, VkBool32)
DECL_CMD_U1(SetDepthBiasEnable, , SET_DBIAS_EN, VkBool32)
DECL_CMD_U1(SetDepthBiasEnable, EXT, SET_DBIAS_EN, VkBool32)
DECL_CMD_U1(SetRasterizerDiscardEnable, , SET_RDISC, VkBool32)
DECL_CMD_U1(SetRasterizerDiscardEnable, EXT, SET_RDISC, VkBool32)
DECL_CMD_U1(SetPrimitiveRestartEnable, , SET_PREST, VkBool32)
DECL_CMD_U1(SetPrimitiveRestartEnable, EXT, SET_PREST, VkBool32)
#undef DECL_CMD_U1
VKAPI_ATTR void VKAPI_CALL hk_CmdSetDepthBounds(VkCommandBuffer cb, float mn, float mx);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetStencilOp(VkCommandBuffer cb, VkStencilFaceFlags fm, VkStencilOp a, VkStencilOp b, VkStencilOp c, VkCompareOp d);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetStencilOpEXT(VkCommandBuffer cb, VkStencilFaceFlags fm, VkStencilOp a, VkStencilOp b, VkStencilOp c, VkCompareOp d);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetStencilReference(VkCommandBuffer cb, VkStencilFaceFlags fm, uint32_t v);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetStencilCompareMask(VkCommandBuffer cb, VkStencilFaceFlags fm, uint32_t v);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetStencilWriteMask(VkCommandBuffer cb, VkStencilFaceFlags fm, uint32_t v);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetDepthBias(VkCommandBuffer cb, float cf, float cl, float sf);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetDepthBias2EXT(VkCommandBuffer cb, const VkDepthBiasInfoEXT* info);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetLineWidth(VkCommandBuffer cb, float lw);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetLineStippleEXT(VkCommandBuffer cb, uint32_t fac, uint16_t pat);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetBlendConstants(VkCommandBuffer cb, const float bc[4]);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetColorWriteEnableEXT(VkCommandBuffer cb, uint32_t cnt, const VkBool32* en);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetDiscardRectangleEXT(VkCommandBuffer cb, uint32_t first, uint32_t cnt, const VkRect2D* r);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetDiscardRectangleEnableEXT(VkCommandBuffer cb, VkBool32 en);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetDiscardRectangleModeEXT(VkCommandBuffer cb, VkDiscardRectangleModeEXT m);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetVertexInputEXT(
    VkCommandBuffer cb, uint32_t bc, const VkVertexInputBindingDescription2EXT* bs,
    uint32_t ac, const VkVertexInputAttributeDescription2EXT* as);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetSampleLocationsEXT(VkCommandBuffer cb, const VkSampleLocationsInfoEXT* info);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetSampleLocationsEnableEXT(VkCommandBuffer cb, VkBool32 en);
VKAPI_ATTR void VKAPI_CALL hk_CmdSetPatchControlPointsEXT(VkCommandBuffer cb, uint32_t cp);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdSetRasterizationSamplesEXT(VkCommandBuffer cb, VkSampleCountFlagBits samples);
#endif
VKAPI_ATTR void VKAPI_CALL hk_CmdSetFragmentShadingRateKHR(VkCommandBuffer cb, const VkExtent2D* fs, const VkFragmentShadingRateCombinerOpKHR ops[2]);
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdSetRenderingAttachmentLocationsKHR(VkCommandBuffer cb, const VkRenderingAttachmentLocationInfoKHR* info);
#endif
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdSetRenderingInputAttachmentIndicesKHR(VkCommandBuffer cb, const VkRenderingInputAttachmentIndexInfoKHR* info);
#endif
VKAPI_ATTR void VKAPI_CALL hk_CmdBindVertexBuffers(VkCommandBuffer cb, uint32_t first, uint32_t cnt, const VkBuffer* bs, const VkDeviceSize* offs);
VKAPI_ATTR void VKAPI_CALL hk_CmdBindVertexBuffers2(VkCommandBuffer cb, uint32_t f, uint32_t c, const VkBuffer* b, const VkDeviceSize* o, const VkDeviceSize* sz, const VkDeviceSize* st);
VKAPI_ATTR void VKAPI_CALL hk_CmdBindVertexBuffers2EXT(VkCommandBuffer cb, uint32_t f, uint32_t c, const VkBuffer* b, const VkDeviceSize* o, const VkDeviceSize* sz, const VkDeviceSize* st);
VKAPI_ATTR void VKAPI_CALL hk_CmdBindIndexBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkIndexType it);
#ifdef VK_KHR_MAINTENANCE_5_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdBindIndexBuffer2KHR(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkDeviceSize sz, VkIndexType it);
#endif
VKAPI_ATTR void VKAPI_CALL hk_CmdDraw(VkCommandBuffer cb, uint32_t vc, uint32_t ic, uint32_t fv, uint32_t fi);
VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndexed(VkCommandBuffer cb, uint32_t ic, uint32_t inst, uint32_t fi, int32_t vo, uint32_t finst);
VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, uint32_t dc, uint32_t st);
VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndexedIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, uint32_t dc, uint32_t st);
VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndirectCount(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t m, uint32_t s);
VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndirectCountKHR(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t m, uint32_t s);
VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndexedIndirectCount(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t m, uint32_t s);
VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndexedIndirectCountKHR(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t m, uint32_t s);
VKAPI_ATTR void VKAPI_CALL hk_CmdDrawMeshTasksEXT(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z);
VKAPI_ATTR void VKAPI_CALL hk_CmdDrawMeshTasksIndirectEXT(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, uint32_t dc, uint32_t st);
VKAPI_ATTR void VKAPI_CALL hk_CmdDrawMeshTasksIndirectCountEXT(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer cntb, VkDeviceSize co, uint32_t m, uint32_t st);
VKAPI_ATTR void VKAPI_CALL hk_CmdBeginConditionalRenderingEXT(VkCommandBuffer cb, const VkConditionalRenderingBeginInfoEXT* info);
VKAPI_ATTR void VKAPI_CALL hk_CmdEndConditionalRenderingEXT(VkCommandBuffer cb);
VKAPI_ATTR void VKAPI_CALL hk_CmdDispatch(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z);
VKAPI_ATTR void VKAPI_CALL hk_CmdDispatchIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off);
VKAPI_ATTR void VKAPI_CALL hk_CmdBeginRenderPass(VkCommandBuffer cb, const VkRenderPassBeginInfo* rbi, VkSubpassContents sc);
VKAPI_ATTR void VKAPI_CALL hk_CmdBeginRenderPass2(VkCommandBuffer cb, const VkRenderPassBeginInfo* rbi, const VkSubpassBeginInfo* sbi);
VKAPI_ATTR void VKAPI_CALL hk_CmdBeginRenderPass2KHR(VkCommandBuffer cb, const VkRenderPassBeginInfo* rbi, const VkSubpassBeginInfo* sbi);
VKAPI_ATTR void VKAPI_CALL hk_CmdEndRenderPass(VkCommandBuffer cb);
VKAPI_ATTR void VKAPI_CALL hk_CmdEndRenderPass2(VkCommandBuffer cb, const VkSubpassEndInfo* ei);
VKAPI_ATTR void VKAPI_CALL hk_CmdEndRenderPass2KHR(VkCommandBuffer cb, const VkSubpassEndInfo* ei);
VKAPI_ATTR void VKAPI_CALL hk_CmdNextSubpass(VkCommandBuffer cb, VkSubpassContents sc);
VKAPI_ATTR void VKAPI_CALL hk_CmdNextSubpass2(VkCommandBuffer cb, const VkSubpassBeginInfo* sbi, const VkSubpassEndInfo* sei);
VKAPI_ATTR void VKAPI_CALL hk_CmdNextSubpass2KHR(VkCommandBuffer cb, const VkSubpassBeginInfo* sbi, const VkSubpassEndInfo* sei);
VKAPI_ATTR void VKAPI_CALL hk_CmdBeginRendering(VkCommandBuffer cb, const VkRenderingInfo* ri);
VKAPI_ATTR void VKAPI_CALL hk_CmdBeginRenderingKHR(VkCommandBuffer cb, const VkRenderingInfo* ri);
VKAPI_ATTR void VKAPI_CALL hk_CmdEndRendering(VkCommandBuffer cb);
VKAPI_ATTR void VKAPI_CALL hk_CmdEndRenderingKHR(VkCommandBuffer cb);
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyBuffer(VkCommandBuffer cb, VkBuffer s, VkBuffer d, uint32_t rc, const VkBufferCopy* r);
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyBuffer2(VkCommandBuffer cb, const VkCopyBufferInfo2* i);
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyBuffer2KHR(VkCommandBuffer cb, const VkCopyBufferInfo2* i);
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyBufferToImage(VkCommandBuffer cb, VkBuffer s, VkImage d, VkImageLayout dl, uint32_t rc, const VkBufferImageCopy* r);
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyBufferToImage2(VkCommandBuffer cb, const VkCopyBufferToImageInfo2* i);
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyBufferToImage2KHR(VkCommandBuffer cb, const VkCopyBufferToImageInfo2* i);
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyImageToBuffer(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkBuffer d, uint32_t rc, const VkBufferImageCopy* r);
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyImageToBuffer2(VkCommandBuffer cb, const VkCopyImageToBufferInfo2* i);
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyImageToBuffer2KHR(VkCommandBuffer cb, const VkCopyImageToBufferInfo2* i);
VKAPI_ATTR void VKAPI_CALL hk_CmdFillBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkDeviceSize sz, uint32_t d);
VKAPI_ATTR void VKAPI_CALL hk_CmdUpdateBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkDeviceSize sz, const void* d);
VKAPI_ATTR void VKAPI_CALL hk_CmdClearAttachments(VkCommandBuffer cb, uint32_t ac, const VkClearAttachment* atts, uint32_t rc, const VkClearRect* rects);
VKAPI_ATTR void VKAPI_CALL hk_CmdClearColorImage(VkCommandBuffer cb, VkImage im, VkImageLayout l, const VkClearColorValue* col, uint32_t rc, const VkImageSubresourceRange* rgs);
VKAPI_ATTR void VKAPI_CALL hk_CmdClearDepthStencilImage(VkCommandBuffer cb, VkImage im, VkImageLayout l, const VkClearDepthStencilValue* ds, uint32_t rc, const VkImageSubresourceRange* rgs);
VKAPI_ATTR void VKAPI_CALL hk_CmdBlitImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t rc, const VkImageBlit* r, VkFilter flt);
VKAPI_ATTR void VKAPI_CALL hk_CmdBlitImage2(VkCommandBuffer cb, const VkBlitImageInfo2* i);
VKAPI_ATTR void VKAPI_CALL hk_CmdBlitImage2KHR(VkCommandBuffer cb, const VkBlitImageInfo2* i);
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t rc, const VkImageCopy* r);
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyImage2(VkCommandBuffer cb, const VkCopyImageInfo2* i);
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyImage2KHR(VkCommandBuffer cb, const VkCopyImageInfo2* i);
VKAPI_ATTR void VKAPI_CALL hk_CmdResolveImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t rc, const VkImageResolve* r);
VKAPI_ATTR void VKAPI_CALL hk_CmdResolveImage2(VkCommandBuffer cb, const VkResolveImageInfo2* i);
VKAPI_ATTR void VKAPI_CALL hk_CmdResolveImage2KHR(VkCommandBuffer cb, const VkResolveImageInfo2* i);
VKAPI_ATTR void VKAPI_CALL hk_CmdPipelineBarrier(
    VkCommandBuffer cb, VkPipelineStageFlags ss, VkPipelineStageFlags ds, VkDependencyFlags dep,
    uint32_t mbc, const VkMemoryBarrier* mbs, uint32_t bbc, const VkBufferMemoryBarrier* bbs,
    uint32_t ibc, const VkImageMemoryBarrier* ibs);
VKAPI_ATTR void VKAPI_CALL hk_CmdPipelineBarrier2(VkCommandBuffer cb, const VkDependencyInfo* di);
VKAPI_ATTR void VKAPI_CALL hk_CmdPipelineBarrier2KHR(VkCommandBuffer cb, const VkDependencyInfo* di);
VKAPI_ATTR void VKAPI_CALL hk_CmdWaitEvents(
    VkCommandBuffer cb, uint32_t ec, const VkEvent* evs, VkPipelineStageFlags ss, VkPipelineStageFlags ds,
    uint32_t mbc, const VkMemoryBarrier* mbs, uint32_t bbc, const VkBufferMemoryBarrier* bbs,
    uint32_t ibc, const VkImageMemoryBarrier* ibs);
VKAPI_ATTR void VKAPI_CALL hk_CmdWaitEvents2(VkCommandBuffer cb, uint32_t ec, const VkEvent* evs, const VkDependencyInfo* dis);
VKAPI_ATTR void VKAPI_CALL hk_CmdWaitEvents2KHR(VkCommandBuffer cb, uint32_t ec, const VkEvent* evs, const VkDependencyInfo* dis);
VKAPI_ATTR void VKAPI_CALL hk_CmdPushDescriptorSetKHR(
    VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout pl, uint32_t set, uint32_t wc, const VkWriteDescriptorSet* ws);
VKAPI_ATTR void VKAPI_CALL hk_CmdPushDescriptorSetWithTemplateKHR(
    VkCommandBuffer cb, VkDescriptorUpdateTemplate tpl, VkPipelineLayout pl, uint32_t set, const void* pData);
#ifdef VK_KHR_MAINTENANCE_6_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdPushDescriptorSet2KHR(
    VkCommandBuffer cb, const VkPushDescriptorSetInfoKHR* info);
#endif
#ifdef VK_KHR_MAINTENANCE_6_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdPushDescriptorSetWithTemplate2KHR(
    VkCommandBuffer cb, const VkPushDescriptorSetWithTemplateInfoKHR* info);
#endif
VKAPI_ATTR void VKAPI_CALL hk_CmdExecuteCommands(VkCommandBuffer cb, uint32_t cnt, const VkCommandBuffer* scbs);
VKAPI_ATTR void VKAPI_CALL hk_CmdResetQueryPool(VkCommandBuffer cb, VkQueryPool qp, uint32_t fq, uint32_t qc);
VKAPI_ATTR void VKAPI_CALL hk_CmdBeginQuery(VkCommandBuffer cb, VkQueryPool qp, uint32_t q, VkQueryControlFlags fl);
VKAPI_ATTR void VKAPI_CALL hk_CmdEndQuery(VkCommandBuffer cb, VkQueryPool qp, uint32_t q);
VKAPI_ATTR void VKAPI_CALL hk_CmdBeginQueryIndexedEXT(VkCommandBuffer cb, VkQueryPool qp, uint32_t q, VkQueryControlFlags fl, uint32_t idx);
VKAPI_ATTR void VKAPI_CALL hk_CmdEndQueryIndexedEXT(VkCommandBuffer cb, VkQueryPool qp, uint32_t q, uint32_t idx);
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyQueryPoolResults(
    VkCommandBuffer cb, VkQueryPool qp, uint32_t fq, uint32_t qc, VkBuffer dst, VkDeviceSize doff, VkDeviceSize stride, VkQueryResultFlags fl);
VKAPI_ATTR void VKAPI_CALL hk_CmdWriteTimestamp(VkCommandBuffer cb, VkPipelineStageFlagBits st, VkQueryPool qp, uint32_t q);
VKAPI_ATTR void VKAPI_CALL hk_CmdWriteTimestamp2(VkCommandBuffer cb, VkPipelineStageFlags2 st, VkQueryPool qp, uint32_t q);
VKAPI_ATTR void VKAPI_CALL hk_CmdWriteTimestamp2KHR(VkCommandBuffer cb, VkPipelineStageFlags2 st, VkQueryPool qp, uint32_t q);
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdBuildAccelerationStructuresKHR(
    VkCommandBuffer cb, uint32_t infoCount, const VkAccelerationStructureBuildGeometryInfoKHR* pInfos,
    const VkAccelerationStructureBuildRangeInfoKHR* const* ppBuildRangeInfos);
#endif
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdBuildAccelerationStructuresIndirectKHR(
    VkCommandBuffer cb, uint32_t infoCount, const VkAccelerationStructureBuildGeometryInfoKHR* pInfos,
    const VkDeviceAddress* pIndAddrs, const uint32_t* pIndStrides, const uint32_t* const* ppMaxPrims);
#endif
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdCopyAccelerationStructureKHR(VkCommandBuffer cb, const VkCopyAccelerationStructureInfoKHR* info);
#endif
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdWriteAccelerationStructuresPropertiesKHR(
    VkCommandBuffer cb, uint32_t cnt, const VkAccelerationStructureKHR* pAS, VkQueryType qt, VkQueryPool qp, uint32_t fq);
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdTraceRaysKHR(
    VkCommandBuffer cb, const VkStridedDeviceAddressRegionKHR* rgen, const VkStridedDeviceAddressRegionKHR* miss,
    const VkStridedDeviceAddressRegionKHR* hit, const VkStridedDeviceAddressRegionKHR* call, uint32_t w, uint32_t h, uint32_t d);
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdTraceRaysIndirectKHR(
    VkCommandBuffer cb, const VkStridedDeviceAddressRegionKHR* rgen, const VkStridedDeviceAddressRegionKHR* miss,
    const VkStridedDeviceAddressRegionKHR* hit, const VkStridedDeviceAddressRegionKHR* call, VkDeviceAddress ind);
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdTraceRaysIndirect2KHR(VkCommandBuffer cb, VkDeviceAddress ind);
#endif
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdSetRayTracingPipelineStackSizeKHR(VkCommandBuffer cb, uint32_t sz);
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
VKAPI_ATTR void VKAPI_CALL hk_CmdBuildMicromapsEXT(VkCommandBuffer cb, uint32_t cnt, const VkMicromapBuildInfoEXT* infos);
#endif

} // namespace smrast::capture::layer
#pragma GCC visibility pop
