#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>
#include "smrast_calllog.h"
#include "smrast_seccmd.h"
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

namespace {

using PfnVclockOnPresent = void(*)(uint64_t fid, uint64_t* out_vclock_ns, uint64_t* out_aud_start, uint32_t* out_aud_cnt);

static inline void* dkey(void* h) { return *(void**)h; }
static inline uint64_t layer_now_ns() {
    using namespace std::chrono;
    return (uint64_t)duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

static void append_u8(std::vector<uint8_t>& v, uint8_t x) { v.push_back(x); }
static void append_u32(std::vector<uint8_t>& v, uint32_t x) {
    size_t n = v.size(); v.resize(n + 4); std::memcpy(v.data() + n, &x, 4);
}
static void append_u64(std::vector<uint8_t>& v, uint64_t x) {
    size_t n = v.size(); v.resize(n + 8); std::memcpy(v.data() + n, &x, 8);
}
static void append_bytes(std::vector<uint8_t>& v, const void* p, size_t n) {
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
    PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties = nullptr;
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
    std::vector<SmSecCmd> cmds;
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
        std::string path;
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
    PFN_vkAllocateDescriptorSets AllocateDescriptorSets = nullptr;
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
    PFN_vkCreateSwapchainKHR CreateSwapchainKHR = nullptr;
    PFN_vkDestroySwapchainKHR DestroySwapchainKHR = nullptr;
    PFN_vkGetSwapchainImagesKHR GetSwapchainImagesKHR = nullptr;
    PFN_vkAcquireNextImageKHR AcquireNextImageKHR = nullptr;
    PFN_vkAcquireNextImage2KHR AcquireNextImage2KHR = nullptr;
    PFN_vkQueuePresentKHR QueuePresentKHR = nullptr;
#ifdef VK_KHR_present_wait
    PFN_vkWaitForPresentKHR WaitForPresentKHR = nullptr;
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
    PFN_vkCmdWriteAccelerationStructuresPropertiesKHR CmdWriteAccelerationStructuresPropertiesKHR = nullptr;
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

static std::shared_mutex g_tbl_mtx;
static std::unordered_map<void*, InstData*> g_inst_map;
static std::unordered_map<void*, DevData*> g_dev_map;
static std::atomic<void*> g_fast_dev_key{nullptr};
static std::atomic<DevData*> g_fast_dev_ptr{nullptr};
static PfnVclockOnPresent g_vclock_on_present = nullptr;
static std::once_flag g_vclock_resolve_once;

static InstData* get_inst(void* h) {
    std::shared_lock<std::shared_mutex> lk(g_tbl_mtx);
    auto it = g_inst_map.find(dkey(h));
    return it != g_inst_map.end() ? it->second : nullptr;
}
static inline DevData* get_dev(void* h) {
    void* k = dkey(h);
    if (__builtin_expect(k != nullptr && k == g_fast_dev_key.load(std::memory_order_acquire), 1)) {
        DevData* fd = g_fast_dev_ptr.load(std::memory_order_acquire);
        if (__builtin_expect(fd != nullptr, 1)) return fd;
    }
    std::shared_lock<std::shared_mutex> lk(g_tbl_mtx);
    auto it = g_dev_map.find(k);
    return it != g_dev_map.end() ? it->second : nullptr;
}
static inline CbRec* get_cb(DevData* dd, VkCommandBuffer cb) {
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

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & req) == req)) return i;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if (bits & (1u << i)) return i;
    return 0u;
}

// =============================================================================
// Live Frame Verification Readback (writes <dir>/live_frames/live_fXXXXXX.ppm)
// =============================================================================
static inline uint8_t f16_to_u8(uint16_t h) {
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

static void live_writer_thread_fn(DevData* dd) {
    std::vector<uint8_t> rgb_scratch;
    for (;;) {
        uint32_t sidx = 0u;
        VkFence fence = VK_NULL_HANDLE;
        const uint8_t* ptr = nullptr;
        uint32_t w = 0u, h = 0u;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        std::string path;
        {
            std::unique_lock<std::mutex> lk(dd->live_mtx);
            dd->live_cv.wait(lk, [&]() { return dd->live_writer_stop || !dd->live_write_q.empty(); });
            if (dd->live_write_q.empty() && dd->live_writer_stop) break;
            sidx = dd->live_write_q.front();
            dd->live_write_q.pop_front();
            auto& sl = dd->live_slots[sidx];
            fence = sl.fence;
            ptr = sl.ptr;
            w = sl.w;
            h = sl.h;
            fmt = sl.fmt;
            path = sl.path;
        }
        VkResult wr = VK_SUCCESS;
        if (fence && ptr && w > 0u && h > 0u) {
            wr = dd->WaitForFences(dd->device, 1u, &fence, VK_TRUE, 5000000000ULL);
            if (wr == VK_SUCCESS) {
                smrast::capture::convert_live_pixels_to_rgb24(ptr, w, h, fmt, rgb_scratch);
                smrast::capture::write_live_ppm_atomic(path, w, h, rgb_scratch.data());
            } else {
                fprintf(stderr, "[SmCallLog-Layer] WARN: async live_dump WaitForFences failed/timed out (r=%d) for %s; poisoning slot %u\n",
                        (int)wr, path.c_str(), sidx);
            }
        }
        {
            std::lock_guard<std::mutex> lk(dd->live_mtx);
            smrast::capture::finish_live_dump_slot_wait(dd->live_slots[sidx].state, wr);
            dd->live_inflight_cnt.fetch_sub(1u, std::memory_order_release);
        }
        dd->live_cv.notify_all();
    }
}

static void drain_live_dumps(DevData* dd) {
    if (!dd) return;
    std::unique_lock<std::mutex> lk(dd->live_mtx);
    dd->live_cv.wait(lk, [&]() {
        smrast::capture::LiveDumpSlotBookkeeping st[smrast::capture::kLiveDumpSlotCount];
        for (uint32_t i = 0u; i < smrast::capture::kLiveDumpSlotCount; ++i) st[i] = dd->live_slots[i].state;
        return smrast::capture::live_dump_ring_drained(st, dd->live_write_q.empty());
    });
}

static void stop_and_destroy_live_dumps(DevData* dd, VkDevice d) {
    if (!dd) return;
    std::thread joiner;
    {
        std::lock_guard<std::mutex> lk(dd->live_mtx);
        dd->live_writer_stop = true;
        if (dd->live_writer_started && dd->live_writer_thread.joinable()) {
            joiner = std::move(dd->live_writer_thread);
            dd->live_writer_started = false;
        }
    }
    dd->live_cv.notify_all();
    if (joiner.joinable()) joiner.join();
    std::lock_guard<std::mutex> lk(dd->live_mtx);
    bool any_active_or_poisoned = false;
    for (uint32_t i = 0u; i < smrast::capture::kLiveDumpSlotCount; ++i) {
        if (dd->live_slots[i].state.in_flight || dd->live_slots[i].state.poisoned) {
            any_active_or_poisoned = true;
            break;
        }
    }
    if (any_active_or_poisoned && dd->DeviceWaitIdle) {
        dd->DeviceWaitIdle(d);
    }
    for (uint32_t i = 0u; i < smrast::capture::kLiveDumpSlotCount; ++i) {
        auto& sl = dd->live_slots[i];
        if (sl.ptr && sl.mem) { dd->UnmapMemory(d, sl.mem); sl.ptr = nullptr; }
        if (sl.buf) { dd->DestroyBuffer(d, sl.buf, nullptr); sl.buf = VK_NULL_HANDLE; }
        if (sl.mem) { dd->FreeMemory(d, sl.mem, nullptr); sl.mem = VK_NULL_HANDLE; }
        if (sl.fence) { dd->DestroyFence(d, sl.fence, nullptr); sl.fence = VK_NULL_HANDLE; }
        if (sl.done_sem) { dd->DestroySemaphore(d, sl.done_sem, nullptr); sl.done_sem = VK_NULL_HANDLE; }
        sl.cb = VK_NULL_HANDLE;
        sl.cap = 0;
        sl.state = {};
    }
    if (dd->live_pool) { dd->DestroyCommandPool(d, dd->live_pool, nullptr); dd->live_pool = VK_NULL_HANDLE; }
    dd->live_pool_qfam = UINT32_MAX;
}

static bool enqueue_live_frame_dump(DevData* dd, VkQueue q, VkImage img, uint32_t w, uint32_t h,
                                    VkFormat fmt, const std::string& path,
                                    uint32_t wait_cnt, const VkSemaphore* wait_sems,
                                    VkSemaphore* out_done_sem) {
    if (!dd || !img || w == 0u || h == 0u || !out_done_sem) return false;
    *out_done_sem = VK_NULL_HANDLE;
    uint32_t qf = dd->graphics_qfam;
    {
        std::lock_guard<std::mutex> rlk(dd->res_mtx);
        auto qit = dd->queue_fam.find(q);
        if (qit != dd->queue_fam.end()) qf = qit->second;
    }
    std::unique_lock<std::mutex> lk(dd->live_mtx);
    const uint32_t bpp = (fmt == VK_FORMAT_R16G16B16A16_SFLOAT) ? 8u : 4u;
    const VkDeviceSize bytes = (VkDeviceSize)w * (VkDeviceSize)h * bpp;
    if (!dd->live_pool) {
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf};
        VkCommandPool pool = VK_NULL_HANDLE;
        if (dd->CreateCommandPool(dd->device, &cpci, nullptr, &pool) != VK_SUCCESS) return false;
        VkCommandBuffer cbs[smrast::capture::kLiveDumpSlotCount] = {};
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, smrast::capture::kLiveDumpSlotCount};
        if (dd->AllocateCommandBuffers(dd->device, &cbai, cbs) != VK_SUCCESS) {
            dd->DestroyCommandPool(dd->device, pool, nullptr);
            return false;
        }
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, nullptr, 0};
        bool init_ok = true;
        for (uint32_t i = 0u; i < smrast::capture::kLiveDumpSlotCount; ++i) {
            dd->live_slots[i].cb = cbs[i];
            if (dd->CreateFence(dd->device, &fci, nullptr, &dd->live_slots[i].fence) != VK_SUCCESS ||
                dd->CreateSemaphore(dd->device, &sci, nullptr, &dd->live_slots[i].done_sem) != VK_SUCCESS) {
                init_ok = false;
                break;
            }
        }
        if (!init_ok) {
            for (uint32_t i = 0u; i < smrast::capture::kLiveDumpSlotCount; ++i) {
                if (dd->live_slots[i].fence) { dd->DestroyFence(dd->device, dd->live_slots[i].fence, nullptr); dd->live_slots[i].fence = VK_NULL_HANDLE; }
                if (dd->live_slots[i].done_sem) { dd->DestroySemaphore(dd->device, dd->live_slots[i].done_sem, nullptr); dd->live_slots[i].done_sem = VK_NULL_HANDLE; }
                dd->live_slots[i].cb = VK_NULL_HANDLE;
            }
            dd->DestroyCommandPool(dd->device, pool, nullptr);
            return false;
        }
        dd->live_pool = pool;
        dd->live_pool_qfam = qf;
        dd->live_writer_stop = false;
        dd->live_writer_thread = std::thread(live_writer_thread_fn, dd);
        dd->live_writer_started = true;
    } else if (dd->live_pool_qfam != qf) {
        return false;
    }

    uint32_t sidx = 0u;
    for (;;) {
        smrast::capture::LiveDumpSlotBookkeeping st[smrast::capture::kLiveDumpSlotCount];
        for (uint32_t i = 0u; i < smrast::capture::kLiveDumpSlotCount; ++i) st[i] = dd->live_slots[i].state;
        if (!smrast::capture::pick_live_dump_slot(st, dd->live_next_slot, sidx)) return false;
        if (!dd->live_slots[sidx].state.in_flight) break;
        dd->live_cv.wait(lk, [&]() {
            return !dd->live_slots[sidx].state.in_flight || dd->live_slots[sidx].state.poisoned;
        });
    }
    auto& sl = dd->live_slots[sidx];

    if (sl.cap < bytes) {
        if (sl.ptr && sl.mem) { dd->UnmapMemory(dd->device, sl.mem); sl.ptr = nullptr; }
        if (sl.buf) { dd->DestroyBuffer(dd->device, sl.buf, nullptr); sl.buf = VK_NULL_HANDLE; }
        if (sl.mem) { dd->FreeMemory(dd->device, sl.mem, nullptr); sl.mem = VK_NULL_HANDLE; }
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        if (dd->CreateBuffer(dd->device, &bci, nullptr, &sl.buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        dd->GetBufferMemoryRequirements(dd->device, sl.buf, &mr);
        uint32_t mti = find_mem_type(dd->mem_props, mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if ((dd->mem_props.memoryTypes[mti].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0)
            mti = find_mem_type(dd->mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mti};
        if (dd->AllocateMemory(dd->device, &mai, nullptr, &sl.mem) != VK_SUCCESS) return false;
        if (dd->BindBufferMemory(dd->device, sl.buf, sl.mem, 0) != VK_SUCCESS) return false;
        void* mp = nullptr;
        if (dd->MapMemory(dd->device, sl.mem, 0, bytes, 0, &mp) != VK_SUCCESS || !mp) return false;
        sl.ptr = reinterpret_cast<uint8_t*>(mp);
        sl.cap = bytes;
    }

    dd->ResetCommandBuffer(sl.cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    dd->BeginCommandBuffer(sl.cb, &bi);
    VkImageMemoryBarrier to_src{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
        VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img,
        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    dd->CmdPipelineBarrier(sl.cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           0, 0, nullptr, 0, nullptr, 1, &to_src);
    VkBufferImageCopy reg{};
    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    reg.imageExtent = {w, h, 1};
    dd->CmdCopyImageToBuffer(sl.cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sl.buf, 1, &reg);
    VkImageMemoryBarrier to_pres{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img,
        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    dd->CmdPipelineBarrier(sl.cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                           0, 0, nullptr, 0, nullptr, 1, &to_pres);
    dd->EndCommandBuffer(sl.cb);
    dd->ResetFences(dd->device, 1u, &sl.fence);

    VkPipelineStageFlags wstages_stack[8];
    std::vector<VkPipelineStageFlags> wstages_heap;
    const VkPipelineStageFlags* wstages_ptr = nullptr;
    if (wait_cnt > 0u && wait_sems) {
        if (wait_cnt <= 8u) {
            for (uint32_t i = 0; i < wait_cnt; ++i) wstages_stack[i] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            wstages_ptr = wstages_stack;
        } else {
            wstages_heap.assign(wait_cnt, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            wstages_ptr = wstages_heap.data();
        }
    }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, nullptr,
                    (wait_sems ? wait_cnt : 0u), wait_sems, wstages_ptr,
                    1u, &sl.cb, 1u, &sl.done_sem};
    VkResult sub_r = VK_SUCCESS;
    {
        std::unique_lock<std::mutex> hlk(dd->headless_q_mtx, std::defer_lock);
        if (dd->headless_wsi) hlk.lock();
        sub_r = dd->QueueSubmit(q, 1u, &si, sl.fence);
    }
    if (sub_r != VK_SUCCESS) return false;

    sl.w = w;
    sl.h = h;
    sl.fmt = fmt;
    sl.path = path;
    sl.state.in_flight = true;
    dd->live_inflight_cnt.fetch_add(1u, std::memory_order_release);
    dd->live_write_q.push_back(sidx);
    dd->live_next_slot = (sidx + 1u) % smrast::capture::kLiveDumpSlotCount;
    *out_done_sem = sl.done_sem;
    lk.unlock();
    dd->live_cv.notify_one();
    if (dd->live_dump_sync) {
        drain_live_dumps(dd);
    }
    return true;
}

// =============================================================================
// Resource & Object Lifecycle Hooks
// =============================================================================
static uint8_t get_queue_slot(DevData* dd, VkQueue q) {
    std::lock_guard<std::mutex> lk(dd->res_mtx);
    auto it = dd->queue_slot.find(q);
    return (it != dd->queue_slot.end()) ? it->second : 0u;
}

static VKAPI_ATTR void VKAPI_CALL hk_GetDeviceQueue(VkDevice d, uint32_t qf, uint32_t qi, VkQueue* q) {
    DevData* dd = get_dev(d);
    dd->GetDeviceQueue(d, qf, qi, q);
    if (q && *q) {
        uint8_t slot = 0u;
        VkQueueFlags qfl = 0u;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            dd->queue_fam[*q] = qf;
            auto sit = dd->qfam_to_slot.find(qf);
            slot = (sit != dd->qfam_to_slot.end()) ? sit->second : 0u;
            dd->queue_slot[*q] = slot;
            auto fit = dd->qfam_flags.find(qf);
            if (fit != dd->qfam_flags.end()) qfl = fit->second;
            if (!dd->default_gfx_q && (slot == 0u || (qfl & VK_QUEUE_GRAPHICS_BIT))) dd->default_gfx_q = *q;
        }
        sm_calllog_on_register_queue((uint64_t)(uintptr_t)*q, qf, qi, 0u, (uint32_t)qfl, slot);
    }
}
static VKAPI_ATTR void VKAPI_CALL hk_GetDeviceQueue2(VkDevice d, const VkDeviceQueueInfo2* info, VkQueue* q) {
    DevData* dd = get_dev(d);
    dd->GetDeviceQueue2(d, info, q);
    if (q && *q && info) {
        uint8_t slot = 0u;
        VkQueueFlags qfl = 0u;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            dd->queue_fam[*q] = info->queueFamilyIndex;
            auto sit = dd->qfam_to_slot.find(info->queueFamilyIndex);
            slot = (sit != dd->qfam_to_slot.end()) ? sit->second : 0u;
            dd->queue_slot[*q] = slot;
            auto fit = dd->qfam_flags.find(info->queueFamilyIndex);
            if (fit != dd->qfam_flags.end()) qfl = fit->second;
            if (!dd->default_gfx_q && (slot == 0u || (qfl & VK_QUEUE_GRAPHICS_BIT))) dd->default_gfx_q = *q;
        }
        sm_calllog_on_register_queue((uint64_t)(uintptr_t)*q, info->queueFamilyIndex, info->queueIndex,
                                     (uint32_t)info->flags, (uint32_t)qfl, slot);
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_AllocateMemory(
    VkDevice d, const VkMemoryAllocateInfo* a, const VkAllocationCallbacks* c, VkDeviceMemory* m) {
    DevData* dd = get_dev(d);
    if (!g_sm_calllog_enabled || !a) return dd->AllocateMemory(d, a, c, m);

    // Inspect original pNext & optionally inject CAPTURE_REPLAY_BIT for 1:1 BDA VA preservation!
    VkMemoryAllocateInfo mai = *a;
    VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, 0, 0};
    const VkMemoryAllocateFlagsInfo* orig_afi = nullptr;
    const VkMemoryDedicatedAllocateInfo* orig_dai = nullptr;
    bool has_imp = false;
    bool has_oca = false;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(a->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO) orig_afi = (const VkMemoryAllocateFlagsInfo*)n;
        else if (n->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO) orig_dai = (const VkMemoryDedicatedAllocateInfo*)n;
        else if (n->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR) has_imp = true;
        else if (n->sType == VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO) has_oca = true;
    }

    // Upgrade pure uncached HOST_VISIBLE (pf=0x6) -> HOST_CACHED (pf=0xe) ONLY in pure MEMCMP mode;
    // under UFFD_WP / shadowed WRITEWATCH, keeping pf=0x6 uncached lets upload heaps use zero-fault
    // cached DDR5 shadow tracking without snoop overhead or losing UFFD_WP eligibility.
    static const bool s_upgrade_cached = []() {
        if (const char* uc = getenv("SMRAST_CALLLOG_UPGRADE_CACHED"); uc && *uc) return atoi(uc) != 0;
        // Default ON: keeps sysmem HOST_VISIBLE (!DEVICE_LOCAL) unshadowed HOST_CACHED (zero GPU->CPU readback
        // loss, ~0.7ms SLRU WW), while DEVICE_LOCAL BAR1 (pf=0x7) stays uncached -> UFFD_WP / ww_shadow (~10x faster!).
        return true;
    }();
    uint32_t orig_mti = mai.memoryTypeIndex;
    if (s_upgrade_cached && orig_mti < dd->mem_props.memoryTypeCount) {
        VkMemoryPropertyFlags pf = dd->mem_props.memoryTypes[orig_mti].propertyFlags;
        if ((pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && !(pf & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) && !(pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            for (uint32_t i = 0; i < dd->mem_props.memoryTypeCount; ++i) {
                if ((dd->mem_props.memoryTypes[i].propertyFlags & want) == want &&
                    !(dd->mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                    mai.memoryTypeIndex = i;
                    break;
                }
            }
        }
    }

    bool injected_cr = false;
    VkMemoryAllocateFlags eff_flags = orig_afi ? orig_afi->flags : 0u;
    if (dd->has_bda_cr && !has_imp && !has_oca && (eff_flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT)) {
        if (!(eff_flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT)) {
            if (orig_afi) {
                // Safe non-mutating: splice a shallow copy of afi only if afi is head, else prepend/patch via const_cast?
                // Even cleaner: rebuild pNext ONLY if orig_afi is not present; if orig_afi IS present, clone chain nodes we know or temporarily add bit!
                // Note: Vulkan pNext chains for VkMemoryAllocateInfo are short; copy known structs safely onto stack!
                afi = *orig_afi;
                afi.flags |= VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
                // Preserve any unknown pNext nodes after orig_afi by only replacing orig_afi if it's the head!
                if (a->pNext == orig_afi) {
                    mai.pNext = &afi;
                    injected_cr = true;
                } else {
                    // Temporarily patch flags on copy-free path? Never mutate caller const memory; instead check if chain is just DAI+AFI.
                    // In vkd3d-proton & dxvk, chain is at most {AFI, DAI, Priority}. Rebuild safely if all nodes are known!
                    bool all_known = true;
                    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(a->pNext); n; n = n->pNext) {
                        if (n->sType != VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO &&
                            n->sType != VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO &&
                            n->sType != VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT) {
                            all_known = false; break;
                        }
                    }
                    if (all_known) {
                        VkMemoryDedicatedAllocateInfo dai_cp{};
                        VkMemoryPriorityAllocateInfoEXT prio_cp{};
                        bool use_dai = false, use_prio = false;
                        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(a->pNext); n; n = n->pNext) {
                            if (n->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO) { dai_cp = *(const VkMemoryDedicatedAllocateInfo*)n; dai_cp.pNext = nullptr; use_dai = true; }
                            else if (n->sType == VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT) { prio_cp = *(const VkMemoryPriorityAllocateInfoEXT*)n; prio_cp.pNext = nullptr; use_prio = true; }
                        }
                        afi.pNext = nullptr;
                        mai.pNext = &afi;
                        if (use_dai) { dai_cp.pNext = mai.pNext; mai.pNext = &dai_cp; }
                        if (use_prio) { prio_cp.pNext = mai.pNext; mai.pNext = &prio_cp; }
                        VkResult r = dd->AllocateMemory(d, &mai, c, m);
                        if (r != VK_SUCCESS && mai.memoryTypeIndex != orig_mti) { mai.memoryTypeIndex = orig_mti; r = dd->AllocateMemory(d, &mai, c, m); }
                        if (r != VK_SUCCESS) r = dd->AllocateMemory(d, a, c, m);
                        if (r == VK_SUCCESS && m && *m) {
                            VkMemoryPropertyFlags pf = (mai.memoryTypeIndex < dd->mem_props.memoryTypeCount) ? dd->mem_props.memoryTypes[mai.memoryTypeIndex].propertyFlags : 0u;
                            uint64_t oca = 0ULL;
                            auto fn_oca = dd->GetDeviceMemoryOpaqueCaptureAddress ? dd->GetDeviceMemoryOpaqueCaptureAddress : dd->GetDeviceMemoryOpaqueCaptureAddressKHR;
                            if (fn_oca) {
                                VkDeviceMemoryOpaqueCaptureAddressInfo oai{VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO, nullptr, *m};
                                oca = fn_oca(d, &oai);
                            }
                            { std::lock_guard<std::mutex> lk(dd->res_mtx); dd->mem_mti[*m] = mai.memoryTypeIndex; }
                            sm_calllog_on_alloc_memory(*m, mai.allocationSize, mai.memoryTypeIndex,
                                (pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? 1u : 0u, afi.flags, oca,
                                orig_dai ? orig_dai->image : VK_NULL_HANDLE, orig_dai ? orig_dai->buffer : VK_NULL_HANDLE);
                        }
                        return r;
                    }
                }
            }
        }
    }

    VkResult r = dd->AllocateMemory(d, &mai, c, m);
    if (r != VK_SUCCESS && mai.memoryTypeIndex != orig_mti) {
        mai.memoryTypeIndex = orig_mti;
        r = dd->AllocateMemory(d, &mai, c, m);
    }
    if (r != VK_SUCCESS && injected_cr) {
        injected_cr = false;
        mai.pNext = a->pNext;
        r = dd->AllocateMemory(d, &mai, c, m);
    }
    if (r == VK_SUCCESS && m && *m) {
        VkMemoryPropertyFlags pf = (mai.memoryTypeIndex < dd->mem_props.memoryTypeCount) ? dd->mem_props.memoryTypes[mai.memoryTypeIndex].propertyFlags : 0u;
        VkMemoryAllocateFlags rec_flags = injected_cr ? afi.flags : eff_flags;
        uint64_t oca = 0ULL;
        auto fn_oca = dd->GetDeviceMemoryOpaqueCaptureAddress ? dd->GetDeviceMemoryOpaqueCaptureAddress : dd->GetDeviceMemoryOpaqueCaptureAddressKHR;
        if (fn_oca && (rec_flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT)) {
            VkDeviceMemoryOpaqueCaptureAddressInfo oai{VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO, nullptr, *m};
            oca = fn_oca(d, &oai);
        }
        { std::lock_guard<std::mutex> lk(dd->res_mtx); dd->mem_mti[*m] = mai.memoryTypeIndex; }
        sm_calllog_on_alloc_memory(*m, mai.allocationSize, mai.memoryTypeIndex,
            (pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? 1u : 0u, rec_flags, oca,
            orig_dai ? orig_dai->image : VK_NULL_HANDLE, orig_dai ? orig_dai->buffer : VK_NULL_HANDLE);
    }
    return r;
}

static VKAPI_ATTR void VKAPI_CALL hk_FreeMemory(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks* c) {
    DevData* dd = get_dev(d);
    if (g_sm_calllog_enabled && m) {
        sm_calllog_on_free_memory(m); // unprotects & drops write-watch BEFORE kernel unmaps!
        std::lock_guard<std::mutex> lk(dd->res_mtx);
        dd->mem_mti.erase(m);
    }
    dd->FreeMemory(d, m, c);
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_MapMemory(
    VkDevice d, VkDeviceMemory m, VkDeviceSize off, VkDeviceSize sz, VkMemoryMapFlags fl, void** pp) {
    DevData* dd = get_dev(d);
    VkResult r = dd->MapMemory(d, m, off, sz, fl, pp);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && pp && *pp) {
        uint32_t prop_flags = 0;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto it = dd->mem_mti.find(m);
            if (it != dd->mem_mti.end() && it->second < dd->mem_props.memoryTypeCount)
                prop_flags = dd->mem_props.memoryTypes[it->second].propertyFlags;
        }
        bool is_dl = (prop_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        sm_calllog_on_map_memory(m, *pp, off, sz, is_dl, prop_flags, pp);
    }
    return r;
}

static VKAPI_ATTR void VKAPI_CALL hk_UnmapMemory(VkDevice d, VkDeviceMemory m) {
    DevData* dd = get_dev(d);
    if (g_sm_calllog_enabled && m) sm_calllog_on_unmap_memory(m);
    dd->UnmapMemory(d, m);
}

#ifdef VK_KHR_MAP_MEMORY_2_EXTENSION_NAME
static VKAPI_ATTR VkResult VKAPI_CALL hk_MapMemory2KHR(VkDevice d, const VkMemoryMapInfoKHR* info, void** pp) {
    DevData* dd = get_dev(d);
    VkResult r = dd->MapMemory2KHR(d, info, pp);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && info && pp && *pp) {
        uint32_t prop_flags = 0;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto it = dd->mem_mti.find(info->memory);
            if (it != dd->mem_mti.end() && it->second < dd->mem_props.memoryTypeCount)
                prop_flags = dd->mem_props.memoryTypes[it->second].propertyFlags;
        }
        bool is_dl = (prop_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        sm_calllog_on_map_memory(info->memory, *pp, info->offset, info->size, is_dl, prop_flags, pp);
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_UnmapMemory2KHR(VkDevice d, const VkMemoryUnmapInfoKHR* info) {
    DevData* dd = get_dev(d);
    if (g_sm_calllog_enabled && info && info->memory) sm_calllog_on_unmap_memory(info->memory);
    return dd->UnmapMemory2KHR(d, info);
}
#endif

static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateBuffer(
    VkDevice d, const VkBufferCreateInfo* ci, const VkAllocationCallbacks* c, VkBuffer* out) {
    DevData* dd = get_dev(d);
    if (!g_sm_calllog_enabled || !ci) return dd->CreateBuffer(d, ci, c, out);
    VkBufferCreateInfo bci = *ci;
    VkBufferUsageFlags u = ci->usage;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR)
            u |= (VkBufferUsageFlags)reinterpret_cast<const VkBufferUsageFlags2CreateInfoKHR*>(n)->usage;
    }
    bool injected_cr = false;
    if (dd->has_bda_cr && (u & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) &&
        !(bci.flags & VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT)) {
        bci.flags |= VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        injected_cr = true;
    }
    VkResult r = dd->CreateBuffer(d, &bci, c, out);
    if (r != VK_SUCCESS && injected_cr) {
        injected_cr = false;
        bci.flags = ci->flags;
        r = dd->CreateBuffer(d, &bci, c, out);
    }
    if (r == VK_SUCCESS && out && *out) {
        uint64_t oca = 0ULL;
        auto fn_boca = dd->GetBufferOpaqueCaptureAddress ? dd->GetBufferOpaqueCaptureAddress : dd->GetBufferOpaqueCaptureAddressKHR;
        if (fn_boca && (bci.flags & VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT)) {
            VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, *out};
            oca = fn_boca(d, &ai);
        }
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            dd->buf_sizes[*out] = bci.size;
            dd->buf_usages[*out] = u;
        }
        sm_calllog_on_create_buffer(*out, &bci, u, oca);
    }
    return r;
}

static VKAPI_ATTR void VKAPI_CALL hk_DestroyBuffer(VkDevice d, VkBuffer b, const VkAllocationCallbacks* c) {
    DevData* dd = get_dev(d);
    std::unique_lock<std::mutex> slk(dd->submit_mtx, std::defer_lock);
    if (dd->lockstep_submit) slk.lock();
    if (g_sm_calllog_enabled && b) {
        sm_calllog_on_destroy_obj(SMCL_DESTROY_BUF, (uint64_t)(uintptr_t)b);
        std::lock_guard<std::mutex> lk(dd->res_mtx);
        dd->buf_sizes.erase(b);
        dd->buf_usages.erase(b);
    }
    dd->DestroyBuffer(d, b, c);
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_BindBufferMemory(VkDevice d, VkBuffer b, VkDeviceMemory m, VkDeviceSize off) {
    DevData* dd = get_dev(d);
    VkResult r = dd->BindBufferMemory(d, b, m, off);
    if (r == VK_SUCCESS && g_sm_calllog_enabled) {
        VkDeviceSize sz = 0; VkBufferUsageFlags u = 0;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto sit = dd->buf_sizes.find(b); if (sit != dd->buf_sizes.end()) sz = sit->second;
            auto uit = dd->buf_usages.find(b); if (uit != dd->buf_usages.end()) u = uit->second;
        }
        sm_calllog_on_bind_buffer_mem(b, m, u, off, sz);
    }
    return r;
}

static VkResult do_BindBufferMemory2(PFN_vkBindBufferMemory2 fn, VkDevice d, uint32_t cnt, const VkBindBufferMemoryInfo* infos) {
    DevData* dd = get_dev(d);
    VkResult r = fn(d, cnt, infos);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && infos) {
        for (uint32_t i = 0; i < cnt; ++i) {
            VkDeviceSize sz = 0; VkBufferUsageFlags u = 0;
            {
                std::lock_guard<std::mutex> lk(dd->res_mtx);
                auto sit = dd->buf_sizes.find(infos[i].buffer); if (sit != dd->buf_sizes.end()) sz = sit->second;
                auto uit = dd->buf_usages.find(infos[i].buffer); if (uit != dd->buf_usages.end()) u = uit->second;
            }
            sm_calllog_on_bind_buffer_mem(infos[i].buffer, infos[i].memory, u, infos[i].memoryOffset, sz);
        }
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_BindBufferMemory2(VkDevice d, uint32_t c, const VkBindBufferMemoryInfo* i) { return do_BindBufferMemory2(get_dev(d)->BindBufferMemory2, d, c, i); }
static VKAPI_ATTR VkResult VKAPI_CALL hk_BindBufferMemory2KHR(VkDevice d, uint32_t c, const VkBindBufferMemoryInfo* i) { return do_BindBufferMemory2(get_dev(d)->BindBufferMemory2KHR, d, c, i); }

static VkDeviceAddress do_GetBDA(PFN_vkGetBufferDeviceAddress fn, VkDevice d, const VkBufferDeviceAddressInfo* info) {
    VkDeviceAddress bda = fn(d, info);
    if (g_sm_calllog_enabled && info && info->buffer && bda) sm_calllog_on_get_bda(info->buffer, bda);
    return bda;
}
static VKAPI_ATTR VkDeviceAddress VKAPI_CALL hk_GetBufferDeviceAddress(VkDevice d, const VkBufferDeviceAddressInfo* i) { return do_GetBDA(get_dev(d)->GetBufferDeviceAddress, d, i); }
static VKAPI_ATTR VkDeviceAddress VKAPI_CALL hk_GetBufferDeviceAddressKHR(VkDevice d, const VkBufferDeviceAddressInfo* i) { return do_GetBDA(get_dev(d)->GetBufferDeviceAddressKHR, d, i); }
static VKAPI_ATTR VkDeviceAddress VKAPI_CALL hk_GetBufferDeviceAddressEXT(VkDevice d, const VkBufferDeviceAddressInfo* i) { return do_GetBDA(get_dev(d)->GetBufferDeviceAddressEXT, d, i); }

static void flush_ready_submits_locked(DevData* dd);
static void record_submit_entry_locked(DevData* dd, DevData::PendingSubmit&& ps);

static VKAPI_ATTR VkResult VKAPI_CALL hk_QueueBindSparse(VkQueue q, uint32_t cnt, const VkBindSparseInfo* infos, VkFence f) {
    DevData* dd = get_dev(q);
    if (g_sm_calllog_enabled && cnt > 0 && infos) {
        if (dd->mq_mode) {
            uint8_t qslot = get_queue_slot(dd, q);
            {
                std::lock_guard<std::mutex> lk(dd->submit_mtx);
                for (uint32_t i = 0; i < cnt; ++i) {
                    const VkTimelineSemaphoreSubmitInfo* tsi = nullptr;
                    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(infos[i].pNext); n; n = n->pNext) {
                        if (n->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                            tsi = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(n);
                            break;
                        }
                    }
                    std::vector<SmClSemOp> waits, sigs;
                    if (tsi && tsi->pWaitSemaphoreValues && infos[i].pWaitSemaphores) {
                        uint32_t wc = std::min(infos[i].waitSemaphoreCount, tsi->waitSemaphoreValueCount);
                        for (uint32_t w = 0; w < wc; ++w) {
                            uint64_t sh = (uint64_t)(uintptr_t)infos[i].pWaitSemaphores[w];
                            if (sh && tsi->pWaitSemaphoreValues[w] > 0 && dd->sem_is_timeline.count(sh)) {
                                waits.push_back({sh, tsi->pWaitSemaphoreValues[w], (uint64_t)VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT});
                            }
                        }
                    }
                    if (tsi && tsi->pSignalSemaphoreValues && infos[i].pSignalSemaphores) {
                        uint32_t sc = std::min(infos[i].signalSemaphoreCount, tsi->signalSemaphoreValueCount);
                        for (uint32_t s = 0; s < sc; ++s) {
                            uint64_t sh = (uint64_t)(uintptr_t)infos[i].pSignalSemaphores[s];
                            if (sh && tsi->pSignalSemaphoreValues[s] > 0 && dd->sem_is_timeline.count(sh)) {
                                sigs.push_back({sh, tsi->pSignalSemaphoreValues[s], (uint64_t)VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT});
                            }
                        }
                    }
                    sm_calllog_emit_bind_sparse_mq(qslot, waits.data(), (uint32_t)waits.size(),
                                                   sigs.data(), (uint32_t)sigs.size(), 1u, &infos[i]);
                }
            }
            VkResult r = dd->QueueBindSparse(q, cnt, infos, f);
            if (r == VK_SUCCESS && dd->lockstep_submit && dd->QueueWaitIdle) dd->QueueWaitIdle(q);
            return r;
        }
        std::unique_lock<std::mutex> lk(dd->submit_mtx);
        bool all_ready = true;
        for (uint32_t i = 0; i < cnt; ++i) {
            const VkTimelineSemaphoreSubmitInfo* tsi = nullptr;
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(infos[i].pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                    tsi = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(n);
                    break;
                }
            }
            DevData::PendingSubmit entry;
            if (tsi && tsi->pWaitSemaphoreValues && infos[i].pWaitSemaphores) {
                uint32_t wc = std::min(infos[i].waitSemaphoreCount, tsi->waitSemaphoreValueCount);
                for (uint32_t w = 0; w < wc; ++w) {
                    if (tsi->pWaitSemaphoreValues[w] > 0 && infos[i].pWaitSemaphores[w]) {
                        uint64_t sh = (uint64_t)(uintptr_t)infos[i].pWaitSemaphores[w];
                        entry.waits.push_back({sh, tsi->pWaitSemaphoreValues[w]});
                        auto it = dd->sem_val.find(sh);
                        if (it != dd->sem_val.end() && it->second < tsi->pWaitSemaphoreValues[w]) all_ready = false;
                    }
                }
            }
            if (tsi && tsi->pSignalSemaphoreValues && infos[i].pSignalSemaphores) {
                uint32_t sc = std::min(infos[i].signalSemaphoreCount, tsi->signalSemaphoreValueCount);
                for (uint32_t s = 0; s < sc; ++s) {
                    if (tsi->pSignalSemaphoreValues[s] > 0 && infos[i].pSignalSemaphores[s])
                        entry.signals.push_back({(uint64_t)(uintptr_t)infos[i].pSignalSemaphores[s], tsi->pSignalSemaphoreValues[s]});
                }
            }
            std::vector<uint8_t> sp_pkt;
            if (sm_calllog_serialize_bind_sparse(1u, &infos[i], sp_pkt)) entry.raw_ops = std::move(sp_pkt);
            if (!entry.raw_ops.empty() || !entry.signals.empty()) {
                uint64_t p_before = dd->stat_parked_submits;
                record_submit_entry_locked(dd, std::move(entry));
                if (dd->stat_parked_submits > p_before) dd->stat_sparse_parked++;
            }
        }
        bool hold_lock = dd->lockstep_submit && all_ready && dd->pending_submits.empty();
        if (!hold_lock) lk.unlock();
        VkResult r = dd->QueueBindSparse(q, cnt, infos, f);
        if (r == VK_SUCCESS && hold_lock && dd->QueueWaitIdle) dd->QueueWaitIdle(q);
        return r;
    }
    VkResult r = dd->QueueBindSparse(q, cnt, infos, f);
    if (r == VK_SUCCESS && dd->lockstep_submit && dd->QueueWaitIdle) dd->QueueWaitIdle(q);
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateImage(VkDevice d, const VkImageCreateInfo* ci, const VkAllocationCallbacks* c, VkImage* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateImage(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out) sm_calllog_on_create_image(*out, ci);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL hk_DestroyImage(VkDevice d, VkImage im, const VkAllocationCallbacks* c) {
    DevData* dd = get_dev(d);
    std::unique_lock<std::mutex> slk(dd->submit_mtx, std::defer_lock);
    if (dd->lockstep_submit) slk.lock();
    if (g_sm_calllog_enabled && im) sm_calllog_on_destroy_obj(SMCL_DESTROY_IMG, (uint64_t)(uintptr_t)im);
    dd->DestroyImage(d, im, c);
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_BindImageMemory(VkDevice d, VkImage im, VkDeviceMemory m, VkDeviceSize off) {
    DevData* dd = get_dev(d);
    VkResult r = dd->BindImageMemory(d, im, m, off);
    if (r == VK_SUCCESS && g_sm_calllog_enabled) sm_calllog_on_bind_image_mem(im, m, off);
    return r;
}
static VkResult do_BindImageMemory2(PFN_vkBindImageMemory2 fn, VkDevice d, uint32_t cnt, const VkBindImageMemoryInfo* infos) {
    VkResult r = fn(d, cnt, infos);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && infos) {
        for (uint32_t i = 0; i < cnt; ++i) sm_calllog_on_bind_image_mem(infos[i].image, infos[i].memory, infos[i].memoryOffset);
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_BindImageMemory2(VkDevice d, uint32_t c, const VkBindImageMemoryInfo* i) { return do_BindImageMemory2(get_dev(d)->BindImageMemory2, d, c, i); }
static VKAPI_ATTR VkResult VKAPI_CALL hk_BindImageMemory2KHR(VkDevice d, uint32_t c, const VkBindImageMemoryInfo* i) { return do_BindImageMemory2(get_dev(d)->BindImageMemory2KHR, d, c, i); }

static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateImageView(VkDevice d, const VkImageViewCreateInfo* ci, const VkAllocationCallbacks* c, VkImageView* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateImageView(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out) sm_calllog_on_create_image_view(*out, ci);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL hk_DestroyImageView(VkDevice d, VkImageView v, const VkAllocationCallbacks* c) {
    DevData* dd = get_dev(d);
    std::unique_lock<std::mutex> slk(dd->submit_mtx, std::defer_lock);
    if (dd->lockstep_submit) slk.lock();
    if (g_sm_calllog_enabled && v) sm_calllog_on_destroy_obj(SMCL_DESTROY_IVIEW, (uint64_t)(uintptr_t)v);
    dd->DestroyImageView(d, v, c);
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateBufferView(VkDevice d, const VkBufferViewCreateInfo* ci, const VkAllocationCallbacks* c, VkBufferView* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateBufferView(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out) sm_calllog_on_create_buffer_view(*out, ci);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL hk_DestroyBufferView(VkDevice d, VkBufferView v, const VkAllocationCallbacks* c) {
    if (g_sm_calllog_enabled && v) sm_calllog_on_destroy_obj(SMCL_DESTROY_BVIEW, (uint64_t)(uintptr_t)v);
    get_dev(d)->DestroyBufferView(d, v, c);
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateSampler(VkDevice d, const VkSamplerCreateInfo* ci, const VkAllocationCallbacks* c, VkSampler* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateSampler(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out) sm_calllog_on_create_sampler(*out, ci);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL hk_DestroySampler(VkDevice d, VkSampler s, const VkAllocationCallbacks* c) {
    if (g_sm_calllog_enabled && s) sm_calllog_on_destroy_obj(SMCL_DESTROY_SAMP, (uint64_t)(uintptr_t)s);
    get_dev(d)->DestroySampler(d, s, c);
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateShaderModule(VkDevice d, const VkShaderModuleCreateInfo* ci, const VkAllocationCallbacks* c, VkShaderModule* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateShaderModule(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out && ci)
        sm_calllog_on_shader_module((uint64_t)(uintptr_t)*out, ci->pCode, ci->codeSize);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL hk_DestroyShaderModule(VkDevice d, VkShaderModule m, const VkAllocationCallbacks* c) {
    if (g_sm_calllog_enabled && m) sm_calllog_on_destroy_obj(SMCL_DESTROY_MOD, (uint64_t)(uintptr_t)m);
    get_dev(d)->DestroyShaderModule(d, m, c);
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateDescriptorSetLayout(VkDevice d, const VkDescriptorSetLayoutCreateInfo* ci, const VkAllocationCallbacks* c, VkDescriptorSetLayout* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateDescriptorSetLayout(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out) sm_calllog_on_create_dsl(*out, ci);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL hk_DestroyDescriptorSetLayout(VkDevice d, VkDescriptorSetLayout l, const VkAllocationCallbacks* c) {
    if (g_sm_calllog_enabled && l) sm_calllog_on_destroy_obj(SMCL_DESTROY_DSL, (uint64_t)(uintptr_t)l);
    get_dev(d)->DestroyDescriptorSetLayout(d, l, c);
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_CreatePipelineLayout(VkDevice d, const VkPipelineLayoutCreateInfo* ci, const VkAllocationCallbacks* c, VkPipelineLayout* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreatePipelineLayout(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out) sm_calllog_on_create_pipe_layout(*out, ci);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL hk_DestroyPipelineLayout(VkDevice d, VkPipelineLayout l, const VkAllocationCallbacks* c) {
    if (g_sm_calllog_enabled && l) sm_calllog_on_destroy_obj(SMCL_DESTROY_PL, (uint64_t)(uintptr_t)l);
    get_dev(d)->DestroyPipelineLayout(d, l, c);
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateRenderPass(VkDevice d, const VkRenderPassCreateInfo* ci, const VkAllocationCallbacks* c, VkRenderPass* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateRenderPass(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out) sm_calllog_on_create_render_pass(*out, ci);
    return r;
}
static VkResult do_CreateRenderPass2(PFN_vkCreateRenderPass2 fn, VkDevice d, const VkRenderPassCreateInfo2* ci, const VkAllocationCallbacks* c, VkRenderPass* out) {
    VkResult r = fn(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out && ci) {
        std::vector<VkAttachmentDescription> atts(ci->attachmentCount);
        for (uint32_t i = 0; i < ci->attachmentCount; ++i) {
            const auto& a = ci->pAttachments[i];
            atts[i] = {a.flags, a.format, a.samples, a.loadOp, a.storeOp, a.stencilLoadOp, a.stencilStoreOp, a.initialLayout, a.finalLayout};
        }
        std::vector<VkSubpassDescription> sps(ci->subpassCount);
        std::vector<std::vector<VkAttachmentReference>> cols(ci->subpassCount), ins(ci->subpassCount);
        std::vector<VkAttachmentReference> deps(ci->subpassCount);
        for (uint32_t s = 0; s < ci->subpassCount; ++s) {
            const auto& sp = ci->pSubpasses[s];
            cols[s].resize(sp.colorAttachmentCount);
            for (uint32_t k = 0; k < sp.colorAttachmentCount; ++k) cols[s][k] = {sp.pColorAttachments[k].attachment, sp.pColorAttachments[k].layout};
            ins[s].resize(sp.inputAttachmentCount);
            for (uint32_t k = 0; k < sp.inputAttachmentCount; ++k) ins[s][k] = {sp.pInputAttachments[k].attachment, sp.pInputAttachments[k].layout};
            sps[s] = {};
            sps[s].flags = sp.flags;
            sps[s].pipelineBindPoint = sp.pipelineBindPoint;
            sps[s].colorAttachmentCount = sp.colorAttachmentCount;
            sps[s].pColorAttachments = cols[s].empty() ? nullptr : cols[s].data();
            sps[s].inputAttachmentCount = sp.inputAttachmentCount;
            sps[s].pInputAttachments = ins[s].empty() ? nullptr : ins[s].data();
            if (sp.pDepthStencilAttachment) {
                deps[s] = {sp.pDepthStencilAttachment->attachment, sp.pDepthStencilAttachment->layout};
                sps[s].pDepthStencilAttachment = &deps[s];
            }
        }
        VkRenderPassCreateInfo rp1{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, ci->flags,
            (uint32_t)atts.size(), atts.empty() ? nullptr : atts.data(),
            (uint32_t)sps.size(), sps.empty() ? nullptr : sps.data(), 0, nullptr};
        sm_calllog_on_create_render_pass(*out, &rp1);
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateRenderPass2(VkDevice d, const VkRenderPassCreateInfo2* ci, const VkAllocationCallbacks* c, VkRenderPass* o) { return do_CreateRenderPass2(get_dev(d)->CreateRenderPass2, d, ci, c, o); }
static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateRenderPass2KHR(VkDevice d, const VkRenderPassCreateInfo2* ci, const VkAllocationCallbacks* c, VkRenderPass* o) { return do_CreateRenderPass2(get_dev(d)->CreateRenderPass2KHR, d, ci, c, o); }
static VKAPI_ATTR void VKAPI_CALL hk_DestroyRenderPass(VkDevice d, VkRenderPass rp, const VkAllocationCallbacks* c) {
    if (g_sm_calllog_enabled && rp) sm_calllog_on_destroy_obj(SMCL_DESTROY_RP, (uint64_t)(uintptr_t)rp);
    get_dev(d)->DestroyRenderPass(d, rp, c);
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateFramebuffer(VkDevice d, const VkFramebufferCreateInfo* ci, const VkAllocationCallbacks* c, VkFramebuffer* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateFramebuffer(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out) sm_calllog_on_create_framebuffer(*out, ci);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL hk_DestroyFramebuffer(VkDevice d, VkFramebuffer fb, const VkAllocationCallbacks* c) {
    if (g_sm_calllog_enabled && fb) sm_calllog_on_destroy_obj(SMCL_DESTROY_FB, (uint64_t)(uintptr_t)fb);
    get_dev(d)->DestroyFramebuffer(d, fb, c);
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateGraphicsPipelines(
    VkDevice d, VkPipelineCache pc, uint32_t cnt, const VkGraphicsPipelineCreateInfo* cis, const VkAllocationCallbacks* c, VkPipeline* outs) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateGraphicsPipelines(d, pc, cnt, cis, c, outs);
    if ((r == VK_SUCCESS || r == VK_PIPELINE_COMPILE_REQUIRED) && g_sm_calllog_enabled && cis && outs) {
        for (uint32_t i = 0; i < cnt; ++i) if (outs[i]) sm_calllog_on_create_gfx_pipe(outs[i], &cis[i]);
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateComputePipelines(
    VkDevice d, VkPipelineCache pc, uint32_t cnt, const VkComputePipelineCreateInfo* cis, const VkAllocationCallbacks* c, VkPipeline* outs) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateComputePipelines(d, pc, cnt, cis, c, outs);
    if ((r == VK_SUCCESS || r == VK_PIPELINE_COMPILE_REQUIRED) && g_sm_calllog_enabled && cis && outs) {
        for (uint32_t i = 0; i < cnt; ++i) if (outs[i]) sm_calllog_on_create_comp_pipe(outs[i], &cis[i]);
    }
    return r;
}
static VKAPI_ATTR void VKAPI_CALL hk_DestroyPipeline(VkDevice d, VkPipeline p, const VkAllocationCallbacks* c) {
    if (g_sm_calllog_enabled && p) sm_calllog_on_destroy_obj(SMCL_DESTROY_PIPE, (uint64_t)(uintptr_t)p);
    get_dev(d)->DestroyPipeline(d, p, c);
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_AllocateDescriptorSets(VkDevice d, const VkDescriptorSetAllocateInfo* ai, VkDescriptorSet* outs) {
    DevData* dd = get_dev(d);
    VkResult r = dd->AllocateDescriptorSets(d, ai, outs);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && ai && outs) {
        const VkDescriptorSetVariableDescriptorCountAllocateInfo* vdc = nullptr;
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ai->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO) {
                vdc = reinterpret_cast<const VkDescriptorSetVariableDescriptorCountAllocateInfo*>(n);
                break;
            }
        }
        for (uint32_t i = 0; i < ai->descriptorSetCount; ++i) {
            uint32_t vc = (vdc && i < vdc->descriptorSetCount && vdc->pDescriptorCounts) ? vdc->pDescriptorCounts[i] : 0u;
            sm_calllog_on_alloc_ds(outs[i], ai->pSetLayouts[i], vc);
        }
    }
    return r;
}
static VKAPI_ATTR void VKAPI_CALL hk_UpdateDescriptorSets(
    VkDevice d, uint32_t wc, const VkWriteDescriptorSet* ws, uint32_t cc, const VkCopyDescriptorSet* cs) {
    DevData* dd = get_dev(d);
    std::unique_lock<std::mutex> slk(dd->submit_mtx, std::defer_lock);
    if (dd->lockstep_submit) slk.lock();
    if (g_sm_calllog_enabled) {
        uint64_t t0 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
        sm_calllog_on_update_ds(wc, ws, cc, cs);
        if (__builtin_expect(dd->profile_cap, 0)) {
            dd->prof_upd_ds_ns.fetch_add(layer_now_ns() - t0, std::memory_order_relaxed);
            dd->prof_upd_ds_cnt.fetch_add(1u, std::memory_order_relaxed);
        }
    }
    dd->UpdateDescriptorSets(d, wc, ws, cc, cs);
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

static void expand_desc_template(const DevData::DescTemplateRec& tpl,
                                 VkDescriptorSet dst_set,
                                 const void* pData,
                                 ExpandedDescWrites& out) {
    out.clear();
    if (!pData || tpl.entries.empty()) return;
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(pData);
    // Pass 1: count exact capacities so backing vectors never reallocate.
    size_t n_img = 0, n_buf = 0, n_bv = 0, n_as = 0, n_asw = 0, n_iub = 0;
    for (const auto& e : tpl.entries) {
        if (e.descriptorCount == 0) continue;
        switch (e.descriptorType) {
            case VK_DESCRIPTOR_TYPE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
                n_img += e.descriptorCount; break;
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
                n_buf += e.descriptorCount; break;
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
                n_bv += e.descriptorCount; break;
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
            case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
                n_as += e.descriptorCount; n_asw += 1; break;
#endif
#ifdef VK_EXT_INLINE_UNIFORM_BLOCK_EXTENSION_NAME
            case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
                n_iub += 1; break;
#endif
            default: break;
        }
    }
    out.writes.reserve(tpl.entries.size());
    out.imgs.reserve(n_img);
    out.bufs.reserve(n_buf);
    out.bviews.reserve(n_bv);
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    out.ases.reserve(n_as);
    out.as_writes.reserve(n_asw);
#endif
#ifdef VK_EXT_INLINE_UNIFORM_BLOCK_EXTENSION_NAME
    out.iub_writes.reserve(n_iub);
#endif

    // Pass 2: materialize VkWriteDescriptorSet entries with stable backing pointers.
    for (const auto& e : tpl.entries) {
        if (e.descriptorCount == 0) continue;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = dst_set;
        w.dstBinding = e.dstBinding;
        w.dstArrayElement = e.dstArrayElement;
        w.descriptorCount = e.descriptorCount;
        w.descriptorType = e.descriptorType;
        const uint8_t* base = raw + e.offset;
        bool handled = true;
        switch (e.descriptorType) {
            case VK_DESCRIPTOR_TYPE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
                size_t start = out.imgs.size();
                for (uint32_t j = 0; j < e.descriptorCount; ++j) {
                    VkDescriptorImageInfo info{};
                    memcpy(&info, base + (size_t)j * e.stride, sizeof(info));
                    out.imgs.push_back(info);
                }
                w.pImageInfo = out.imgs.data() + start;
                break;
            }
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
                size_t start = out.bufs.size();
                for (uint32_t j = 0; j < e.descriptorCount; ++j) {
                    VkDescriptorBufferInfo info{};
                    memcpy(&info, base + (size_t)j * e.stride, sizeof(info));
                    out.bufs.push_back(info);
                }
                w.pBufferInfo = out.bufs.data() + start;
                break;
            }
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
                size_t start = out.bviews.size();
                for (uint32_t j = 0; j < e.descriptorCount; ++j) {
                    VkBufferView bv = VK_NULL_HANDLE;
                    memcpy(&bv, base + (size_t)j * e.stride, sizeof(bv));
                    out.bviews.push_back(bv);
                }
                w.pTexelBufferView = out.bviews.data() + start;
                break;
            }
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
            case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
                size_t start = out.ases.size();
                for (uint32_t j = 0; j < e.descriptorCount; ++j) {
                    VkAccelerationStructureKHR as = VK_NULL_HANDLE;
                    memcpy(&as, base + (size_t)j * e.stride, sizeof(as));
                    out.ases.push_back(as);
                }
                VkWriteDescriptorSetAccelerationStructureKHR asw{};
                asw.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
                asw.accelerationStructureCount = e.descriptorCount;
                asw.pAccelerationStructures = out.ases.data() + start;
                out.as_writes.push_back(asw);
                w.pNext = &out.as_writes.back();
                break;
            }
#endif
#ifdef VK_EXT_INLINE_UNIFORM_BLOCK_EXTENSION_NAME
            case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK: {
                VkWriteDescriptorSetInlineUniformBlock iub{};
                iub.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK;
                iub.dataSize = e.descriptorCount;
                iub.pData = base;
                out.iub_writes.push_back(iub);
                w.pNext = &out.iub_writes.back();
                break;
            }
#endif
            default:
                handled = false;
                break;
        }
        if (handled) out.writes.push_back(w);
    }
}

static VkResult do_CreateDescTemplate(PFN_vkCreateDescriptorUpdateTemplate fn,
                                      VkDevice d,
                                      const VkDescriptorUpdateTemplateCreateInfo* ci,
                                      const VkAllocationCallbacks* c,
                                      VkDescriptorUpdateTemplate* out) {
    DevData* dd = get_dev(d);
    VkResult r = fn(d, ci, c, out);
    if (r == VK_SUCCESS && ci && out && *out) {
        auto rec = std::make_shared<DevData::DescTemplateRec>();
        rec->type = ci->templateType;
        rec->bind_point = ci->pipelineBindPoint;
        rec->layout = ci->pipelineLayout;
        rec->set = ci->set;
        if (ci->descriptorUpdateEntryCount && ci->pDescriptorUpdateEntries) {
            rec->entries.assign(ci->pDescriptorUpdateEntries,
                                ci->pDescriptorUpdateEntries + ci->descriptorUpdateEntryCount);
        }
        std::unique_lock<std::shared_mutex> lk(dd->desc_tpl_mtx);
        dd->desc_templates[(uint64_t)(uintptr_t)*out] = std::move(rec);
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateDescriptorUpdateTemplate(
    VkDevice d, const VkDescriptorUpdateTemplateCreateInfo* ci, const VkAllocationCallbacks* c, VkDescriptorUpdateTemplate* out) {
    return do_CreateDescTemplate(get_dev(d)->CreateDescriptorUpdateTemplate, d, ci, c, out);
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateDescriptorUpdateTemplateKHR(
    VkDevice d, const VkDescriptorUpdateTemplateCreateInfo* ci, const VkAllocationCallbacks* c, VkDescriptorUpdateTemplate* out) {
    return do_CreateDescTemplate(get_dev(d)->CreateDescriptorUpdateTemplateKHR, d, ci, c, out);
}

static void do_DestroyDescTemplate(PFN_vkDestroyDescriptorUpdateTemplate fn,
                                   VkDevice d, VkDescriptorUpdateTemplate tpl, const VkAllocationCallbacks* c) {
    DevData* dd = get_dev(d);
    if (tpl) {
        std::unique_lock<std::shared_mutex> lk(dd->desc_tpl_mtx);
        dd->desc_templates.erase((uint64_t)(uintptr_t)tpl);
    }
    fn(d, tpl, c);
}
static VKAPI_ATTR void VKAPI_CALL hk_DestroyDescriptorUpdateTemplate(
    VkDevice d, VkDescriptorUpdateTemplate tpl, const VkAllocationCallbacks* c) {
    do_DestroyDescTemplate(get_dev(d)->DestroyDescriptorUpdateTemplate, d, tpl, c);
}
static VKAPI_ATTR void VKAPI_CALL hk_DestroyDescriptorUpdateTemplateKHR(
    VkDevice d, VkDescriptorUpdateTemplate tpl, const VkAllocationCallbacks* c) {
    do_DestroyDescTemplate(get_dev(d)->DestroyDescriptorUpdateTemplateKHR, d, tpl, c);
}

static void do_UpdateDescWithTemplate(PFN_vkUpdateDescriptorSetWithTemplate fn,
                                      VkDevice d, VkDescriptorSet ds, VkDescriptorUpdateTemplate tpl, const void* pData) {
    DevData* dd = get_dev(d);
    std::unique_lock<std::mutex> slk(dd->submit_mtx, std::defer_lock);
    if (dd->lockstep_submit) slk.lock();
    if (g_sm_calllog_enabled && ds && tpl && pData) {
        uint64_t t0 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
        std::shared_ptr<const DevData::DescTemplateRec> tpl_rec;
        {
            std::shared_lock<std::shared_mutex> lk(dd->desc_tpl_mtx);
            auto it = dd->desc_templates.find((uint64_t)(uintptr_t)tpl);
            if (it != dd->desc_templates.end()) tpl_rec = it->second;
        }
        if (tpl_rec) {
            static thread_local ExpandedDescWrites exp;
            expand_desc_template(*tpl_rec, ds, pData, exp);
            if (!exp.writes.empty()) {
                sm_calllog_on_update_ds((uint32_t)exp.writes.size(), exp.writes.data(), 0, nullptr);
            }
        }
        if (__builtin_expect(dd->profile_cap, 0)) {
            dd->prof_upd_ds_ns.fetch_add(layer_now_ns() - t0, std::memory_order_relaxed);
            dd->prof_upd_ds_cnt.fetch_add(1u, std::memory_order_relaxed);
        }
    }
    fn(d, ds, tpl, pData);
}
static VKAPI_ATTR void VKAPI_CALL hk_UpdateDescriptorSetWithTemplate(
    VkDevice d, VkDescriptorSet ds, VkDescriptorUpdateTemplate tpl, const void* pData) {
    do_UpdateDescWithTemplate(get_dev(d)->UpdateDescriptorSetWithTemplate, d, ds, tpl, pData);
}
static VKAPI_ATTR void VKAPI_CALL hk_UpdateDescriptorSetWithTemplateKHR(
    VkDevice d, VkDescriptorSet ds, VkDescriptorUpdateTemplate tpl, const void* pData) {
    do_UpdateDescWithTemplate(get_dev(d)->UpdateDescriptorSetWithTemplateKHR, d, ds, tpl, pData);
}

// Queries
static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateQueryPool(VkDevice d, const VkQueryPoolCreateInfo* ci, const VkAllocationCallbacks* c, VkQueryPool* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateQueryPool(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out) sm_calllog_on_create_query_pool(*out, ci);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL hk_DestroyQueryPool(VkDevice d, VkQueryPool qp, const VkAllocationCallbacks* c) {
    if (g_sm_calllog_enabled && qp) sm_calllog_on_destroy_obj(SMCL_DESTROY_QPOOL, (uint64_t)(uintptr_t)qp);
    get_dev(d)->DestroyQueryPool(d, qp, c);
}
static VKAPI_ATTR void VKAPI_CALL hk_ResetQueryPool(VkDevice d, VkQueryPool qp, uint32_t fq, uint32_t qc) {
    if (g_sm_calllog_enabled) sm_calllog_on_host_reset_query_pool(qp, fq, qc);
    get_dev(d)->ResetQueryPool(d, qp, fq, qc);
}
static VKAPI_ATTR void VKAPI_CALL hk_ResetQueryPoolEXT(VkDevice d, VkQueryPool qp, uint32_t fq, uint32_t qc) {
    if (g_sm_calllog_enabled) sm_calllog_on_host_reset_query_pool(qp, fq, qc);
    get_dev(d)->ResetQueryPoolEXT(d, qp, fq, qc);
}

// Ray Tracing & Micromap Object Hooks
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateAccelerationStructureKHR(
    VkDevice d, const VkAccelerationStructureCreateInfoKHR* ci, const VkAllocationCallbacks* c, VkAccelerationStructureKHR* out) {
    DevData* dd = get_dev(d);
    if (!g_sm_calllog_enabled || !ci) return dd->CreateAccelerationStructureKHR(d, ci, c, out);
    VkAccelerationStructureCreateInfoKHR asci = *ci;
    bool injected = false;
    if (dd->has_as_cr && !(asci.createFlags & VK_ACCELERATION_STRUCTURE_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT_KHR)) {
        asci.createFlags |= VK_ACCELERATION_STRUCTURE_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT_KHR;
        injected = true;
    }
    VkResult r = dd->CreateAccelerationStructureKHR(d, &asci, c, out);
    if (r != VK_SUCCESS && injected) {
        asci.createFlags = ci->createFlags;
        r = dd->CreateAccelerationStructureKHR(d, &asci, c, out);
    }
    if (r == VK_SUCCESS && out && *out) {
        uint64_t as_bda = 0ULL;
        if (dd->GetAccelerationStructureDeviceAddressKHR) {
            VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, nullptr, *out};
            as_bda = dd->GetAccelerationStructureDeviceAddressKHR(d, &ai);
        }
        sm_calllog_on_create_as(*out, &asci, as_bda);
    }
    return r;
}
static VKAPI_ATTR void VKAPI_CALL hk_DestroyAccelerationStructureKHR(VkDevice d, VkAccelerationStructureKHR as, const VkAllocationCallbacks* c) {
    if (g_sm_calllog_enabled && as) sm_calllog_on_destroy_obj(SMCL_DESTROY_AS, (uint64_t)(uintptr_t)as);
    get_dev(d)->DestroyAccelerationStructureKHR(d, as, c);
}
static VKAPI_ATTR VkDeviceAddress VKAPI_CALL hk_GetAccelerationStructureDeviceAddressKHR(VkDevice d, const VkAccelerationStructureDeviceAddressInfoKHR* info) {
    DevData* dd = get_dev(d);
    VkDeviceAddress bda = dd->GetAccelerationStructureDeviceAddressKHR(d, info);
    if (g_sm_calllog_enabled && info && info->accelerationStructure && bda)
        sm_calllog_on_get_as_bda(info->accelerationStructure, bda);
    return bda;
}
#endif

#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateRayTracingPipelinesKHR(
    VkDevice d, VkDeferredOperationKHR dop, VkPipelineCache pc, uint32_t cnt,
    const VkRayTracingPipelineCreateInfoKHR* cis, const VkAllocationCallbacks* c, VkPipeline* outs) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateRayTracingPipelinesKHR(d, dop, pc, cnt, cis, c, outs);
    if ((r == VK_SUCCESS || r == VK_OPERATION_DEFERRED_KHR || r == VK_OPERATION_NOT_DEFERRED_KHR) && g_sm_calllog_enabled && cis && outs) {
        for (uint32_t i = 0; i < cnt; ++i) if (outs[i]) sm_calllog_on_create_rt_pipe(outs[i], &cis[i]);
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_GetRayTracingShaderGroupHandlesKHR(
    VkDevice d, VkPipeline pipe, uint32_t firstGroup, uint32_t groupCount, size_t dataSize, void* pData) {
    DevData* dd = get_dev(d);
    VkResult r = dd->GetRayTracingShaderGroupHandlesKHR(d, pipe, firstGroup, groupCount, dataSize, pData);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && groupCount > 0 && pData && dataSize >= groupCount) {
        uint32_t hsz = (uint32_t)(dataSize / groupCount);
        sm_calllog_on_rt_group_handles(pipe, firstGroup, groupCount, hsz, pData);
    }
    return r;
}
#endif

#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateMicromapEXT(VkDevice d, const VkMicromapCreateInfoEXT* ci, const VkAllocationCallbacks* c, VkMicromapEXT* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateMicromapEXT(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out && ci) sm_calllog_on_create_micromap(*out, ci, ci->deviceAddress);
    return r;
}
static VKAPI_ATTR void VKAPI_CALL hk_DestroyMicromapEXT(VkDevice d, VkMicromapEXT mm, const VkAllocationCallbacks* c) {
    if (g_sm_calllog_enabled && mm) sm_calllog_on_destroy_obj(SMCL_DESTROY_MICROMAP, (uint64_t)(uintptr_t)mm);
    get_dev(d)->DestroyMicromapEXT(d, mm, c);
}
#endif

// =============================================================================
// Swapchain & Present Hooks (with Live Frame Dump & VClock/Audio Sync!)
// =============================================================================
static void destroy_virtual_swapchain_resources(DevData* dd, VkDevice d, VkSwapchainKHR sc, ScInfo& si) {
    if (dd->DeviceWaitIdle) dd->DeviceWaitIdle(d);
    for (VkFence f : si.v_slot_fences) { if (f && dd->DestroyFence) dd->DestroyFence(d, f, nullptr); }
    for (VkImage im : si.images) { if (im && dd->DestroyImage) dd->DestroyImage(d, im, nullptr); }
    for (VkDeviceMemory m : si.v_mems) { if (m && dd->FreeMemory) dd->FreeMemory(d, m, nullptr); }
    si.v_slot_fences.clear(); si.images.clear(); si.v_mems.clear();
    delete reinterpret_cast<uint64_t*>(sc);
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateSwapchainKHR(
    VkDevice d, const VkSwapchainCreateInfoKHR* ci, const VkAllocationCallbacks* c, VkSwapchainKHR* out) {
    DevData* dd = get_dev(d);
    if (!g_sm_calllog_enabled || !ci) return dd->CreateSwapchainKHR(d, ci, c, out);

    // Zero-Xvfb-overhead GPU-only Virtual Headless Swapchain (SMRAST_CALLLOG_HEADLESS_WSI=1):
    // Eliminates the ~40ms/frame Xvfb software framebuffer readback stall in vkQueuePresentKHR
    // while keeping 100% identical DEVICE_LOCAL swapchain images, 3-frame GPU fence pacing,
    // ground-truth live_frames PPM readback, and identical SmCallLog replay records!
    if (dd->headless_wsi && out && dd->CreateImage && dd->GetImageMemoryRequirements &&
        dd->AllocateMemory && dd->BindImageMemory && dd->CreateFence) {
        const uint32_t img_cnt = std::max<uint32_t>(3u, std::min<uint32_t>(ci->minImageCount, 6u));
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        if (ci->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR) {
            ici.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        }
        VkImageFormatListCreateInfo fmt_list{};
        std::vector<VkFormat> fmt_vec;
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
                const auto* src_fl = reinterpret_cast<const VkImageFormatListCreateInfo*>(n);
                if (src_fl->viewFormatCount > 0 && src_fl->pViewFormats) {
                    fmt_vec.assign(src_fl->pViewFormats, src_fl->pViewFormats + src_fl->viewFormatCount);
                    fmt_list.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
                    fmt_list.viewFormatCount = (uint32_t)fmt_vec.size();
                    fmt_list.pViewFormats = fmt_vec.data();
                    ici.pNext = &fmt_list;
                }
                break;
            }
        }
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = ci->imageFormat;
        ici.extent = {ci->imageExtent.width, ci->imageExtent.height, 1u};
        ici.mipLevels = 1u;
        ici.arrayLayers = std::max<uint32_t>(1u, ci->imageArrayLayers);
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = ci->imageUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ici.sharingMode = ci->imageSharingMode;
        ici.queueFamilyIndexCount = ci->queueFamilyIndexCount;
        ici.pQueueFamilyIndices = ci->pQueueFamilyIndices;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        ScInfo vsi;
        vsi.format = ci->imageFormat;
        vsi.width = ci->imageExtent.width;
        vsi.height = ci->imageExtent.height;
        vsi.has_transfer_src = true;
        vsi.is_virtual = true;
        vsi.v_next_idx = 0u;
        bool ok = true;
        for (uint32_t i = 0; i < img_cnt && ok; ++i) {
            VkImage im = VK_NULL_HANDLE;
            VkDeviceMemory mem = VK_NULL_HANDLE;
            VkFence fn = VK_NULL_HANDLE;
            if (dd->CreateImage(d, &ici, nullptr, &im) != VK_SUCCESS) { ok = false; break; }
            VkMemoryRequirements mr{};
            dd->GetImageMemoryRequirements(d, im, &mr);
            uint32_t mti = find_mem_type(dd->mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mti};
            if (dd->AllocateMemory(d, &mai, nullptr, &mem) != VK_SUCCESS ||
                dd->BindImageMemory(d, im, mem, 0) != VK_SUCCESS) {
                if (mem) dd->FreeMemory(d, mem, nullptr);
                dd->DestroyImage(d, im, nullptr);
                ok = false; break;
            }
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, VK_FENCE_CREATE_SIGNALED_BIT};
            if (dd->CreateFence(d, &fci, nullptr, &fn) != VK_SUCCESS) {
                dd->DestroyImage(d, im, nullptr);
                dd->FreeMemory(d, mem, nullptr);
                ok = false; break;
            }
            vsi.images.push_back(im);
            vsi.v_mems.push_back(mem);
            vsi.v_slot_fences.push_back(fn);
        }
        if (ok) {
            uint64_t* tag = new uint64_t(0x534D575356495254ull);
            VkSwapchainKHR vsc = reinterpret_cast<VkSwapchainKHR>(tag);
            *out = vsc;
            if (dd->has_app_info) {
                VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr,
                    dd->app_name.empty() ? nullptr : dd->app_name.c_str(), dd->app_ver,
                    dd->engine_name.empty() ? nullptr : dd->engine_name.c_str(), dd->engine_ver, dd->api_ver};
                sm_calllog_on_app_info(&ai);
            }
            {
                std::lock_guard<std::mutex> lk(dd->res_mtx);
                dd->swapchains[vsc] = std::move(vsi);
            }
            fprintf(stderr, "[SmCallLog-Layer] Virtual Headless Swapchain created (%ux%u fmt=%d imgs=%u)\n",
                    ci->imageExtent.width, ci->imageExtent.height, (int)ci->imageFormat, img_cnt);
            return VK_SUCCESS;
        }
        for (VkFence f : vsi.v_slot_fences) dd->DestroyFence(d, f, nullptr);
        for (VkImage im : vsi.images) dd->DestroyImage(d, im, nullptr);
        for (VkDeviceMemory m : vsi.v_mems) dd->FreeMemory(d, m, nullptr);
    }

    VkSwapchainCreateInfoKHR sci = *ci;
    if (sci.oldSwapchain != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lk(dd->res_mtx);
        auto it = dd->swapchains.find(sci.oldSwapchain);
        if (it != dd->swapchains.end() && it->second.is_virtual) {
            sci.oldSwapchain = VK_NULL_HANDLE;
        }
    }
    bool added_tsrc = false;
    if (dd->want_live_dump && !(sci.imageUsage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
        sci.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        added_tsrc = true;
    }
    VkResult r = dd->CreateSwapchainKHR(d, &sci, c, out);
    if (r != VK_SUCCESS && added_tsrc) {
        added_tsrc = false;
        sci.imageUsage = ci->imageUsage;
        r = dd->CreateSwapchainKHR(d, &sci, c, out);
    }
    if (r == VK_SUCCESS && out && *out) {
        if (dd->has_app_info) {
            VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr,
                dd->app_name.empty() ? nullptr : dd->app_name.c_str(), dd->app_ver,
                dd->engine_name.empty() ? nullptr : dd->engine_name.c_str(), dd->engine_ver, dd->api_ver};
            sm_calllog_on_app_info(&ai);
        }
        std::lock_guard<std::mutex> lk(dd->res_mtx);
        ScInfo& si = dd->swapchains[*out];
        si.format = sci.imageFormat;
        si.width = sci.imageExtent.width;
        si.height = sci.imageExtent.height;
        si.has_transfer_src = (sci.imageUsage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
        si.is_virtual = false;
        si.images.clear();
    }
    return r;
}

static VKAPI_ATTR void VKAPI_CALL hk_DestroySwapchainKHR(VkDevice d, VkSwapchainKHR sc, const VkAllocationCallbacks* c) {
    DevData* dd = get_dev(d);
    if (sc) {
        ScInfo removed;
        bool was_virtual = false;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto it = dd->swapchains.find(sc);
            if (it != dd->swapchains.end()) {
                was_virtual = it->second.is_virtual;
                if (was_virtual) removed = std::move(it->second);
                dd->swapchains.erase(it);
            }
        }
        if (was_virtual) {
            destroy_virtual_swapchain_resources(dd, d, sc, removed);
            return;
        }
    }
    dd->DestroySwapchainKHR(d, sc, c);
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_GetSwapchainImagesKHR(VkDevice d, VkSwapchainKHR sc, uint32_t* cnt, VkImage* imgs) {
    DevData* dd = get_dev(d);
    {
        bool is_virt = false;
        VkFormat fmt = VK_FORMAT_B8G8R8A8_UNORM;
        uint32_t w = 0, h = 0;
        std::vector<VkImage> vimgs;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto it = dd->swapchains.find(sc);
            if (it != dd->swapchains.end() && it->second.is_virtual) {
                is_virt = true;
                fmt = it->second.format; w = it->second.width; h = it->second.height;
                vimgs = it->second.images;
            }
        }
        if (is_virt) {
            const uint32_t total = (uint32_t)vimgs.size();
            if (!imgs) { *cnt = total; return VK_SUCCESS; }
            const uint32_t n = std::min<uint32_t>(*cnt, total);
            for (uint32_t i = 0; i < n; ++i) imgs[i] = vimgs[i];
            *cnt = n;
            if (g_sm_calllog_enabled) {
                for (uint32_t i = 0; i < n; ++i) sm_calllog_on_swapchain_image(imgs[i], fmt, w, h);
            }
            return (n < total) ? VK_INCOMPLETE : VK_SUCCESS;
        }
    }
    VkResult r = dd->GetSwapchainImagesKHR(d, sc, cnt, imgs);
    if ((r == VK_SUCCESS || r == VK_INCOMPLETE) && g_sm_calllog_enabled && cnt && imgs) {
        VkFormat fmt = VK_FORMAT_B8G8R8A8_UNORM; uint32_t w = 0, h = 0;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto it = dd->swapchains.find(sc);
            if (it != dd->swapchains.end()) {
                fmt = it->second.format; w = it->second.width; h = it->second.height;
                it->second.images.assign(imgs, imgs + *cnt);
            }
        }
        for (uint32_t i = 0; i < *cnt; ++i) sm_calllog_on_swapchain_image(imgs[i], fmt, w, h);
    }
    return r;
}

static VkResult virtual_acquire_next_image(DevData* dd, VkDevice d, VkSwapchainKHR sc,
                                           VkSemaphore sem, VkFence fence, uint32_t* pImgIdx) {
    uint32_t idx = 0u;
    VkFence slot_fence = VK_NULL_HANDLE;
    VkQueue acq_q = VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> lk(dd->res_mtx);
        auto it = dd->swapchains.find(sc);
        if (it == dd->swapchains.end() || !it->second.is_virtual || it->second.images.empty()) {
            return VK_ERROR_OUT_OF_DATE_KHR;
        }
        idx = it->second.v_next_idx;
        it->second.v_next_idx = (idx + 1u) % (uint32_t)it->second.images.size();
        if (idx < it->second.v_slot_fences.size()) slot_fence = it->second.v_slot_fences[idx];
        acq_q = dd->default_gfx_q;
    }
    if (slot_fence && dd->WaitForFences) {
        dd->WaitForFences(d, 1, &slot_fence, VK_TRUE, UINT64_MAX);
    }
    if ((sem || fence) && acq_q && dd->QueueSubmit) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        if (sem) {
            si.signalSemaphoreCount = 1u;
            si.pSignalSemaphores = &sem;
        }
        std::lock_guard<std::mutex> hlk(dd->headless_q_mtx);
        dd->QueueSubmit(acq_q, 1u, &si, fence);
    }
    if (pImgIdx) *pImgIdx = idx;
    if (g_sm_calllog_enabled) {
        sm_calllog_on_acquire_sync((uint64_t)(uintptr_t)sc, idx,
                                   (uint64_t)(uintptr_t)sem, (uint64_t)(uintptr_t)fence, (int32_t)VK_SUCCESS);
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_AcquireNextImageKHR(
    VkDevice d, VkSwapchainKHR sc, uint64_t timeout, VkSemaphore sem, VkFence fence, uint32_t* pImgIdx) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (dd->headless_wsi) {
        bool is_virt = false;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto it = dd->swapchains.find(sc);
            is_virt = (it != dd->swapchains.end() && it->second.is_virtual);
        }
        if (is_virt) return virtual_acquire_next_image(dd, d, sc, sem, fence, pImgIdx);
    }
    if (!dd->AcquireNextImageKHR) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = dd->AcquireNextImageKHR(d, sc, timeout, sem, fence, pImgIdx);
    if (g_sm_calllog_enabled) {
        sm_calllog_on_acquire_sync((uint64_t)(uintptr_t)sc, pImgIdx ? *pImgIdx : 0u,
                                   (uint64_t)(uintptr_t)sem, (uint64_t)(uintptr_t)fence, (int32_t)r);
    }
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_AcquireNextImage2KHR(
    VkDevice d, const VkAcquireNextImageInfoKHR* info, uint32_t* pImgIdx) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (dd->headless_wsi && info) {
        bool is_virt = false;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto it = dd->swapchains.find(info->swapchain);
            is_virt = (it != dd->swapchains.end() && it->second.is_virtual);
        }
        if (is_virt) return virtual_acquire_next_image(dd, d, info->swapchain, info->semaphore, info->fence, pImgIdx);
    }
    if (!dd->AcquireNextImage2KHR) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = dd->AcquireNextImage2KHR(d, info, pImgIdx);
    if (g_sm_calllog_enabled && info) {
        sm_calllog_on_acquire_sync((uint64_t)(uintptr_t)info->swapchain, pImgIdx ? *pImgIdx : 0u,
                                   (uint64_t)(uintptr_t)info->semaphore, (uint64_t)(uintptr_t)info->fence, (int32_t)r);
    }
    return r;
}

#ifdef VK_KHR_present_wait
static VKAPI_ATTR VkResult VKAPI_CALL hk_WaitForPresentKHR(
    VkDevice d, VkSwapchainKHR sc, uint64_t presentId, uint64_t timeout) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (dd->headless_wsi) {
        bool is_virt = false;
        VkFence wait_fn = VK_NULL_HANDLE;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto it = dd->swapchains.find(sc);
            if (it != dd->swapchains.end() && it->second.is_virtual) {
                is_virt = true;
                auto pit = it->second.v_pid_to_slot.find(presentId);
                if (pit != it->second.v_pid_to_slot.end() && pit->second < it->second.v_slot_fences.size()) {
                    wait_fn = it->second.v_slot_fences[pit->second];
                }
            }
        }
        if (is_virt) {
            if (wait_fn && dd->WaitForFences) return dd->WaitForFences(d, 1u, &wait_fn, VK_TRUE, timeout);
            return VK_SUCCESS;
        }
    }
    return dd->WaitForPresentKHR ? dd->WaitForPresentKHR(d, sc, presentId, timeout) : VK_SUCCESS;
}
#endif

#ifdef VK_EXT_swapchain_maintenance1
static VKAPI_ATTR VkResult VKAPI_CALL hk_ReleaseSwapchainImagesEXT(
    VkDevice d, const VkReleaseSwapchainImagesInfoEXT* info) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (dd->headless_wsi && info) {
        std::lock_guard<std::mutex> lk(dd->res_mtx);
        auto it = dd->swapchains.find(info->swapchain);
        if (it != dd->swapchains.end() && it->second.is_virtual) return VK_SUCCESS;
    }
    return dd->ReleaseSwapchainImagesEXT ? dd->ReleaseSwapchainImagesEXT(d, info) : VK_SUCCESS;
}
#endif

#ifdef VK_KHR_shared_presentable_image
static VKAPI_ATTR VkResult VKAPI_CALL hk_GetSwapchainStatusKHR(VkDevice d, VkSwapchainKHR sc) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (dd->headless_wsi) {
        std::lock_guard<std::mutex> lk(dd->res_mtx);
        auto it = dd->swapchains.find(sc);
        if (it != dd->swapchains.end() && it->second.is_virtual) return VK_SUCCESS;
    }
    return dd->GetSwapchainStatusKHR ? dd->GetSwapchainStatusKHR(d, sc) : VK_SUCCESS;
}
#endif

static bool is_virtual_swapchain_locked_check(DevData* dd, VkSwapchainKHR sc) {
    if (!dd || !dd->headless_wsi || sc == VK_NULL_HANDLE) return false;
    std::lock_guard<std::mutex> lk(dd->res_mtx);
    auto it = dd->swapchains.find(sc);
    return (it != dd->swapchains.end() && it->second.is_virtual);
}

#ifdef VK_NV_low_latency2
static VKAPI_ATTR VkResult VKAPI_CALL hk_SetLatencySleepModeNV(
    VkDevice d, VkSwapchainKHR sc, const VkLatencySleepModeInfoNV* info) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (is_virtual_swapchain_locked_check(dd, sc)) return VK_SUCCESS;
    return dd->SetLatencySleepModeNV ? dd->SetLatencySleepModeNV(d, sc, info) : VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_LatencySleepNV(
    VkDevice d, VkSwapchainKHR sc, const VkLatencySleepInfoNV* info) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (is_virtual_swapchain_locked_check(dd, sc)) {
        if (info && info->signalSemaphore != VK_NULL_HANDLE) {
            VkSemaphoreSignalInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, nullptr, info->signalSemaphore, info->value};
            if (dd->SignalSemaphore) dd->SignalSemaphore(d, &ssi);
            else if (dd->SignalSemaphoreKHR) dd->SignalSemaphoreKHR(d, &ssi);
        }
        return VK_SUCCESS;
    }
    return dd->LatencySleepNV ? dd->LatencySleepNV(d, sc, info) : VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL hk_SetLatencyMarkerNV(
    VkDevice d, VkSwapchainKHR sc, const VkSetLatencyMarkerInfoNV* info) {
    DevData* dd = get_dev(d);
    if (!dd || is_virtual_swapchain_locked_check(dd, sc)) return;
    if (dd->SetLatencyMarkerNV) dd->SetLatencyMarkerNV(d, sc, info);
}
static VKAPI_ATTR void VKAPI_CALL hk_GetLatencyTimingsNV(
    VkDevice d, VkSwapchainKHR sc, VkGetLatencyMarkerInfoNV* info) {
    DevData* dd = get_dev(d);
    if (!dd) return;
    if (is_virtual_swapchain_locked_check(dd, sc)) {
        if (info) info->timingCount = 0u;
        return;
    }
    if (dd->GetLatencyTimingsNV) dd->GetLatencyTimingsNV(d, sc, info);
}
#endif

#ifdef VK_EXT_hdr_metadata
static VKAPI_ATTR void VKAPI_CALL hk_SetHdrMetadataEXT(
    VkDevice d, uint32_t scCnt, const VkSwapchainKHR* scs, const VkHdrMetadataEXT* meta) {
    DevData* dd = get_dev(d);
    if (!dd) return;
    if (dd->headless_wsi && scs) {
        for (uint32_t i = 0; i < scCnt; ++i) {
            if (is_virtual_swapchain_locked_check(dd, scs[i])) return;
        }
    }
    if (dd->SetHdrMetadataEXT) dd->SetHdrMetadataEXT(d, scCnt, scs, meta);
}
#endif

#ifdef VK_GOOGLE_display_timing
static VKAPI_ATTR VkResult VKAPI_CALL hk_GetRefreshCycleDurationGOOGLE(
    VkDevice d, VkSwapchainKHR sc, VkRefreshCycleDurationGOOGLE* props) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (is_virtual_swapchain_locked_check(dd, sc)) {
        if (props) props->refreshDuration = 8333333ull; // 120 Hz nominal
        return VK_SUCCESS;
    }
    return dd->GetRefreshCycleDurationGOOGLE ? dd->GetRefreshCycleDurationGOOGLE(d, sc, props) : VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_GetPastPresentationTimingGOOGLE(
    VkDevice d, VkSwapchainKHR sc, uint32_t* cnt, VkPastPresentationTimingGOOGLE* timings) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (is_virtual_swapchain_locked_check(dd, sc)) {
        if (cnt) *cnt = 0u;
        return VK_SUCCESS;
    }
    return dd->GetPastPresentationTimingGOOGLE ? dd->GetPastPresentationTimingGOOGLE(d, sc, cnt, timings) : VK_SUCCESS;
}
#endif

#ifdef VK_EXT_debug_utils
static VKAPI_ATTR VkResult VKAPI_CALL hk_SetDebugUtilsObjectNameEXT(
    VkDevice d, const VkDebugUtilsObjectNameInfoEXT* info) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (dd->headless_wsi && info && info->objectType == VK_OBJECT_TYPE_SWAPCHAIN_KHR) {
        if (is_virtual_swapchain_locked_check(dd, (VkSwapchainKHR)(uintptr_t)info->objectHandle)) return VK_SUCCESS;
    }
    return dd->SetDebugUtilsObjectNameEXT ? dd->SetDebugUtilsObjectNameEXT(d, info) : VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_SetDebugUtilsObjectTagEXT(
    VkDevice d, const VkDebugUtilsObjectTagInfoEXT* info) {
    DevData* dd = get_dev(d);
    if (!dd) return VK_ERROR_INITIALIZATION_FAILED;
    if (dd->headless_wsi && info && info->objectType == VK_OBJECT_TYPE_SWAPCHAIN_KHR) {
        if (is_virtual_swapchain_locked_check(dd, (VkSwapchainKHR)(uintptr_t)info->objectHandle)) return VK_SUCCESS;
    }
    return dd->SetDebugUtilsObjectTagEXT ? dd->SetDebugUtilsObjectTagEXT(d, info) : VK_SUCCESS;
}
#endif

static VKAPI_ATTR VkResult VKAPI_CALL hk_QueuePresentKHR(VkQueue q, const VkPresentInfoKHR* pi) {
    DevData* dd = get_dev(q);
    if (!g_sm_calllog_enabled || !pi || pi->swapchainCount == 0) return dd->QueuePresentKHR(q, pi);

    VkImage pimg = VK_NULL_HANDLE;
    uint32_t pw = 0, ph = 0;
    VkFormat pfmt = VK_FORMAT_B8G8R8A8_UNORM;
    bool can_tsrc = false;
    bool is_virtual_sc = false;
    VkFence v_slot_fence = VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> lk(dd->res_mtx);
        auto it = dd->swapchains.find(pi->pSwapchains[0]);
        if (it != dd->swapchains.end()) {
            pw = it->second.width; ph = it->second.height; pfmt = it->second.format;
            can_tsrc = it->second.has_transfer_src;
            is_virtual_sc = it->second.is_virtual;
            uint32_t idx = pi->pImageIndices[0];
            if (idx < it->second.images.size()) pimg = it->second.images[idx];
            if (is_virtual_sc && idx < it->second.v_slot_fences.size()) v_slot_fence = it->second.v_slot_fences[idx];
        }
    }

    std::string live_path;
    uint64_t next_fid = sm_calllog_next_frame_id();
    const bool do_live_dump = (pimg && can_tsrc && sm_calllog_should_dump_live_frame(next_fid, live_path));

    uint64_t tp_drv0 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
    VkResult r = VK_SUCCESS;
    if (is_virtual_sc) {
        std::vector<VkFence> app_present_fences;
        uint64_t app_present_id = 0ull;
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(pi->pNext); n; n = n->pNext) {
#ifdef VK_EXT_swapchain_maintenance1
            if (n->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT) {
                const auto* pf = reinterpret_cast<const VkSwapchainPresentFenceInfoEXT*>(n);
                if (pf->pFences) {
                    for (uint32_t i = 0; i < pf->swapchainCount; ++i) {
                        if (pf->pFences[i]) app_present_fences.push_back(pf->pFences[i]);
                    }
                }
            }
#endif
#ifdef VK_KHR_present_id
            if (n->sType == VK_STRUCTURE_TYPE_PRESENT_ID_KHR) {
                const auto* pid = reinterpret_cast<const VkPresentIdKHR*>(n);
                if (pid->swapchainCount > 0 && pid->pPresentIds && pid->pPresentIds[0] != 0ull) {
                    app_present_id = pid->pPresentIds[0];
                }
            }
#endif
        }
        if (app_present_id != 0ull) {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto it = dd->swapchains.find(pi->pSwapchains[0]);
            if (it != dd->swapchains.end() && it->second.is_virtual) {
                uint32_t slot_idx = pi->pImageIndices ? pi->pImageIndices[0] : 0u;
                it->second.v_pid_to_slot[app_present_id] = slot_idx;
                if (app_present_id > it->second.v_last_present_id) it->second.v_last_present_id = app_present_id;
                if (it->second.v_pid_to_slot.size() > 32u) {
                    uint64_t cutoff = (it->second.v_last_present_id > 16u) ? (it->second.v_last_present_id - 16u) : 0ull;
                    for (auto mit = it->second.v_pid_to_slot.begin(); mit != it->second.v_pid_to_slot.end(); ) {
                        if (mit->first < cutoff) mit = it->second.v_pid_to_slot.erase(mit);
                        else ++mit;
                    }
                }
            }
        }
        if (v_slot_fence && dd->ResetFences) dd->ResetFences(dd->device, 1u, &v_slot_fence);
        VkSemaphore live_done_sem = VK_NULL_HANDLE;
        const bool dumped_async = do_live_dump &&
            enqueue_live_frame_dump(dd, q, pimg, pw, ph, pfmt, live_path,
                                    pi->waitSemaphoreCount, pi->pWaitSemaphores, &live_done_sem);
        VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        VkPipelineStageFlags live_wstage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        std::vector<VkPipelineStageFlags> wstages;
        if (dumped_async && live_done_sem) {
            sub.waitSemaphoreCount = 1u;
            sub.pWaitSemaphores = &live_done_sem;
            sub.pWaitDstStageMask = &live_wstage;
        } else if (pi->waitSemaphoreCount > 0 && pi->pWaitSemaphores) {
            wstages.assign(pi->waitSemaphoreCount, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            sub.waitSemaphoreCount = pi->waitSemaphoreCount;
            sub.pWaitSemaphores = pi->pWaitSemaphores;
            sub.pWaitDstStageMask = wstages.data();
        }
        {
            std::lock_guard<std::mutex> hlk(dd->headless_q_mtx);
            r = dd->QueueSubmit(q, 1u, &sub, v_slot_fence);
            if (r == VK_SUCCESS) {
                for (VkFence af : app_present_fences) {
                    VkSubmitInfo empty_sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                    dd->QueueSubmit(q, 1u, &empty_sub, af);
                }
            }
        }
        if (pi->pResults) {
            for (uint32_t i = 0; i < pi->swapchainCount; ++i) pi->pResults[i] = r;
        }
    } else {
        VkSemaphore live_done_sem = VK_NULL_HANDLE;
        const bool dumped_async = do_live_dump &&
            enqueue_live_frame_dump(dd, q, pimg, pw, ph, pfmt, live_path,
                                    pi->waitSemaphoreCount, pi->pWaitSemaphores, &live_done_sem);
        if (dumped_async && live_done_sem) {
            VkPresentInfoKHR pi2 = *pi;
            pi2.waitSemaphoreCount = 1u;
            pi2.pWaitSemaphores = &live_done_sem;
            r = dd->QueuePresentKHR(q, &pi2);
        } else {
            r = dd->QueuePresentKHR(q, pi);
        }
    }
    uint64_t tp_drv1 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
    if (__builtin_expect(dd->profile_cap, 0)) {
        dd->prof_pres_drv_ns.fetch_add(tp_drv1 - tp_drv0, std::memory_order_relaxed);
    }

    // Emit canonical binary-semaphore Present sync record (P0-04)
    {
        std::vector<uint64_t> wsems;
        if (pi->waitSemaphoreCount > 0 && pi->pWaitSemaphores) {
            wsems.reserve(pi->waitSemaphoreCount);
            for (uint32_t i = 0; i < pi->waitSemaphoreCount; ++i)
                wsems.push_back((uint64_t)(uintptr_t)pi->pWaitSemaphores[i]);
        }
        sm_calllog_on_present_sync((uint64_t)(uintptr_t)q, (uint64_t)(uintptr_t)pi->pSwapchains[0],
                                   pi->pImageIndices ? pi->pImageIndices[0] : 0u,
                                   wsems.empty() ? nullptr : wsems.data(), (uint32_t)wsems.size(), (int32_t)r);
    }

    if (dd->lockstep) {
        dd->QueueWaitIdle(q);
    }

    // Flush any timeline-parked submits whose dependencies are now satisfied; only force-drain stale orphans (>=4 frames old)
    {
        std::lock_guard<std::mutex> slk(dd->submit_mtx);
        flush_ready_submits_locked(dd);
        if (!dd->pending_submits.empty()) {
            bool any_forced = false;
            for (size_t i = 0; i < dd->pending_submits.size(); ) {
                const auto& ps = dd->pending_submits[i];
                if (next_fid >= ps.parked_fid + 4u) {
                    dd->stat_forced_drains++;
                    any_forced = true;
                    if (!ps.raw_ops.empty()) sm_calllog_emit_raw_ops(ps.raw_ops.data(), ps.raw_ops.size());
                    if (!ps.cbs.empty()) {
                        sm_calllog_harvest_dirty();
                        sm_calllog_emit_cb_refs(ps.cbs.data(), (uint32_t)ps.cbs.size());
                    }
                    for (const auto& sg : ps.signals) {
                        if (sg.second > dd->sem_val[sg.first]) dd->sem_val[sg.first] = sg.second;
                    }
                    dd->pending_submits.erase(dd->pending_submits.begin() + (ptrdiff_t)i);
                } else {
                    ++i;
                }
            }
            if (any_forced) {
                flush_ready_submits_locked(dd);
                if (dd->stat_forced_drains <= 10 || (dd->stat_forced_drains % 50) == 0) {
                    fprintf(stderr, "[SmCallLog-Layer] Timeline parked=%llu sparse_parked=%llu forced_drains=%llu rem=%zu at fid=%llu\n",
                            (unsigned long long)dd->stat_parked_submits, (unsigned long long)dd->stat_sparse_parked,
                            (unsigned long long)dd->stat_forced_drains, dd->pending_submits.size(), (unsigned long long)next_fid);
                }
            }
        }
        if ((next_fid % 300u) == 0u) {
            fprintf(stderr, "[SmCallLog-Layer] SyncStats fid=%llu parked=%llu sparse_parked=%llu forced_drains=%llu rem=%zu\n",
                    (unsigned long long)next_fid, (unsigned long long)dd->stat_parked_submits,
                    (unsigned long long)dd->stat_sparse_parked, (unsigned long long)dd->stat_forced_drains, dd->pending_submits.size());
        }
    }

    std::call_once(g_vclock_resolve_once, []() {
        g_vclock_on_present = (PfnVclockOnPresent)dlsym(RTLD_DEFAULT, "smrast_vclock_on_present");
        if (!g_vclock_on_present) {
            if (const char* cb = getenv("SMRAST_VCLOCK_CB_PTR"); cb && *cb) {
                int pid = 0;
                unsigned long long ptr = 0;
                if (sscanf(cb, "%d:%llx", &pid, &ptr) == 2 && pid == (int)getpid() && ptr != 0ULL) {
                    g_vclock_on_present = reinterpret_cast<PfnVclockOnPresent>((uintptr_t)ptr);
                }
            }
        }
        if (g_vclock_on_present) {
            fprintf(stderr, "[SmCallLog-Layer] Linked smrast_vclock_on_present=%p (pid=%d)\n",
                    (void*)g_vclock_on_present, (int)getpid());
        }
    });

    uint64_t seq = dd->present_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
    uint64_t vclock_ns = 0, aud_start = 0;
    uint32_t aud_cnt = 0;
    if (g_vclock_on_present) {
        g_vclock_on_present(next_fid, &vclock_ns, &aud_start, &aud_cnt);
    }
    sm_calllog_on_present(seq, pimg, pw, ph, pfmt, vclock_ns, aud_start, aud_cnt);
    if (__builtin_expect(dd->live_inflight_cnt.load(std::memory_order_acquire) > 0u && !sm_calllog_is_recording(), 0)) {
        drain_live_dumps(dd);
    }
    if (__builtin_expect(dd->profile_cap, 0)) {
        uint64_t now_ns = layer_now_ns();
        dd->prof_pres_cl_ns.fetch_add(now_ns - tp_drv1, std::memory_order_relaxed);
        uint64_t w0 = dd->prof_win_start_ns.load(std::memory_order_relaxed);
        if (w0 == 0ull) {
            dd->prof_win_start_ns.store(now_ns, std::memory_order_relaxed);
        } else if ((seq % 120u) == 0u) {
            double win_ms = (double)(now_ns - w0) / 1e6;
            double fps = (win_ms > 0.0) ? (120000.0 / win_ms) : 0.0;
            auto take_ms = [](std::atomic<uint64_t>& a) { return (double)a.exchange(0ull, std::memory_order_relaxed) / 120e6; };
            auto take_cnt = [](std::atomic<uint64_t>& a) { return (double)a.exchange(0ull, std::memory_order_relaxed) / 120.0; };
            double upd_ms = take_ms(dd->prof_upd_ds_ns), upd_c = take_cnt(dd->prof_upd_ds_cnt);
            double cb_ms  = take_ms(dd->prof_end_cb_ns), cb_c  = take_cnt(dd->prof_end_cb_cnt);
            double sd_ms  = take_ms(dd->prof_sub_dirty_ns), sr_ms = take_ms(dd->prof_sub_rest_ns);
            double drv_ms = take_ms(dd->prof_sub_drv_ns), sub_c = take_cnt(dd->prof_sub_cnt);
            double pcl_ms = take_ms(dd->prof_pres_cl_ns), pdr_ms = take_ms(dd->prof_pres_drv_ns);
            dd->prof_win_start_ns.store(now_ns, std::memory_order_relaxed);
            fprintf(stderr, "[SmCallLog-Prof] seq=%llu fps=%.2f frame=%.2fms | sub_dirty=%.2fms sub_rest=%.2fms drv_sub=%.2fms end_cb=%.2fms upd_ds=%.2fms pres_cl=%.2fms pres_drv=%.2fms | sub=%.1f/f cb=%.1f/f upd_ds=%.1f/f\n",
                    (unsigned long long)seq, fps, win_ms / 120.0,
                    sd_ms, sr_ms, drv_ms, cb_ms, upd_ms, pcl_ms, pdr_ms,
                    sub_c, cb_c, upd_c);
        }
    }
    return r;
}

// =============================================================================
// Command Buffer Lifecycle & Lock-Free SmSecCmd Recording Hooks
// =============================================================================
static VKAPI_ATTR VkResult VKAPI_CALL hk_AllocateCommandBuffers(VkDevice d, const VkCommandBufferAllocateInfo* ai, VkCommandBuffer* cbs) {
    DevData* dd = get_dev(d);
    VkResult r = dd->AllocateCommandBuffers(d, ai, cbs);
    if (r == VK_SUCCESS && ai && cbs) {
        std::unique_lock<std::shared_mutex> lk(dd->cb_mtx);
        for (uint32_t i = 0; i < ai->commandBufferCount; ++i) {
            auto* rec = new CbRec();
            rec->pool = ai->commandPool;
            rec->is_secondary = (ai->level == VK_COMMAND_BUFFER_LEVEL_SECONDARY);
            dd->cb_map[cbs[i]] = rec;
        }
    }
    return r;
}
static VKAPI_ATTR void VKAPI_CALL hk_FreeCommandBuffers(VkDevice d, VkCommandPool pool, uint32_t cnt, const VkCommandBuffer* cbs) {
    DevData* dd = get_dev(d);
    if (cbs) {
        std::unique_lock<std::shared_mutex> lk(dd->cb_mtx);
        dd->cb_epoch.fetch_add(1u, std::memory_order_acq_rel);
        for (uint32_t i = 0; i < cnt; ++i) {
            if (!cbs[i]) continue;
            if (g_sm_calllog_enabled) sm_calllog_on_reset_cb((void*)cbs[i]);
            auto it = dd->cb_map.find(cbs[i]);
            if (it != dd->cb_map.end()) { delete it->second; dd->cb_map.erase(it); }
        }
    }
    dd->FreeCommandBuffers(d, pool, cnt, cbs);
}
static VKAPI_ATTR void VKAPI_CALL hk_DestroyCommandPool(VkDevice d, VkCommandPool pool, const VkAllocationCallbacks* c) {
    DevData* dd = get_dev(d);
    if (pool) {
        std::unique_lock<std::shared_mutex> lk(dd->cb_mtx);
        dd->cb_epoch.fetch_add(1u, std::memory_order_acq_rel);
        for (auto it = dd->cb_map.begin(); it != dd->cb_map.end(); ) {
            if (it->second->pool == pool) {
                if (g_sm_calllog_enabled) sm_calllog_on_reset_cb((void*)it->first);
                delete it->second;
                it = dd->cb_map.erase(it);
            } else ++it;
        }
    }
    dd->DestroyCommandPool(d, pool, c);
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_ResetCommandPool(VkDevice d, VkCommandPool pool, VkCommandPoolResetFlags fl) {
    DevData* dd = get_dev(d);
    {
        std::shared_lock<std::shared_mutex> lk(dd->cb_mtx);
        for (auto& kv : dd->cb_map) {
            if (kv.second->pool == pool) {
                kv.second->cmds.clear();
                kv.second->has_exec_cmds = false;
                if (g_sm_calllog_enabled) sm_calllog_on_reset_cb((void*)kv.first);
            }
        }
    }
    return dd->ResetCommandPool(d, pool, fl);
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_ResetCommandBuffer(VkCommandBuffer cb, VkCommandBufferResetFlags fl) {
    DevData* dd = get_dev(cb);
    if (CbRec* rec = get_cb(dd, cb)) {
        rec->cmds.clear();
        rec->has_exec_cmds = false;
    }
    if (g_sm_calllog_enabled) sm_calllog_on_reset_cb((void*)cb);
    return dd->ResetCommandBuffer(cb, fl);
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_BeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo* bi) {
    DevData* dd = get_dev(cb);
    if (CbRec* rec = get_cb(dd, cb)) {
        rec->cmds.clear();
        rec->has_exec_cmds = false;
    }
    return dd->BeginCommandBuffer(cb, bi);
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_EndCommandBuffer(VkCommandBuffer cb) {
    DevData* dd = get_dev(cb);
    VkResult r = dd->EndCommandBuffer(cb);
    if (r == VK_SUCCESS && g_sm_calllog_enabled) {
        uint64_t t0 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
        if (CbRec* rec = get_cb(dd, cb)) {
            if (!rec->is_secondary) {
                if (!rec->has_exec_cmds) {
                    sm_calllog_register_cb((void*)cb, rec->cmds);
                } else {
                    thread_local std::vector<SmSecCmd> flat;
                    flat.clear();
                    if (flat.capacity() < rec->cmds.size() * 2u) flat.reserve(rec->cmds.size() * 2u);
                    std::shared_lock<std::shared_mutex> lk(dd->cb_mtx);
                    for (const auto& c : rec->cmds) {
                        if (c.type == SmSecCmd::EXEC_CMDS && c.u[0] > 0 && c.blob.size() >= c.u[0] * 8u) {
                            const uint64_t* scbs = reinterpret_cast<const uint64_t*>(c.blob.data());
                            for (uint32_t k = 0; k < c.u[0]; ++k) {
                                auto it = dd->cb_map.find((VkCommandBuffer)(uintptr_t)scbs[k]);
                                if (it != dd->cb_map.end())
                                    flat.insert(flat.end(), it->second->cmds.begin(), it->second->cmds.end());
                            }
                        } else {
                            flat.push_back(c);
                        }
                    }
                    lk.unlock();
                    sm_calllog_register_cb((void*)cb, flat);
                }
            }
        }
        if (__builtin_expect(dd->profile_cap, 0)) {
            dd->prof_end_cb_ns.fetch_add(layer_now_ns() - t0, std::memory_order_relaxed);
            dd->prof_end_cb_cnt.fetch_add(1u, std::memory_order_relaxed);
        }
    }
    return r;
}

static void flush_ready_submits_locked(DevData* dd) {
    bool progress = true;
    while (progress && !dd->pending_submits.empty()) {
        progress = false;
        for (size_t i = 0; i < dd->pending_submits.size(); ) {
            const auto& ps = dd->pending_submits[i];
            bool ready = true;
            for (const auto& w : ps.waits) {
                auto it = dd->sem_val.find(w.first);
                if (it != dd->sem_val.end() && it->second < w.second) { ready = false; break; }
            }
            if (ready) {
                if (!ps.raw_ops.empty()) sm_calllog_emit_raw_ops(ps.raw_ops.data(), ps.raw_ops.size());
                if (!ps.cbs.empty()) {
                    sm_calllog_harvest_dirty();
                    sm_calllog_emit_cb_refs(ps.cbs.data(), (uint32_t)ps.cbs.size());
                }
                for (const auto& sg : ps.signals) {
                    if (sg.second > dd->sem_val[sg.first]) dd->sem_val[sg.first] = sg.second;
                }
                dd->pending_submits.erase(dd->pending_submits.begin() + (ptrdiff_t)i);
                progress = true;
            } else {
                ++i;
            }
        }
    }
}

static void record_submit_entry_locked(DevData* dd, DevData::PendingSubmit&& ps) {
    bool ready = true;
    for (const auto& w : ps.waits) {
        auto it = dd->sem_val.find(w.first);
        if (it != dd->sem_val.end() && it->second < w.second) { ready = false; break; }
    }
    if (ready) {
        if (!ps.raw_ops.empty()) sm_calllog_emit_raw_ops(ps.raw_ops.data(), ps.raw_ops.size());
        if (!ps.cbs.empty()) sm_calllog_emit_cb_refs(ps.cbs.data(), (uint32_t)ps.cbs.size());
        for (const auto& sg : ps.signals) {
            if (sg.second > dd->sem_val[sg.first]) dd->sem_val[sg.first] = sg.second;
        }
        flush_ready_submits_locked(dd);
    } else {
        dd->stat_parked_submits++;
        ps.parked_fid = sm_calllog_next_frame_id();
        dd->pending_submits.push_back(std::move(ps));
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_QueueWaitIdle(VkQueue q) {
    DevData* dd = get_dev(q);
    if (!dd || !dd->QueueWaitIdle) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = dd->QueueWaitIdle(q);
    if (g_sm_calllog_enabled && dd->record_host_wait) {
        sm_calllog_on_host_wait_sync(SMCL_HOST_WAIT_QUEUE_IDLE, (uint64_t)(uintptr_t)q, 0ull, (int32_t)r);
    }
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_DeviceWaitIdle(VkDevice d) {
    DevData* dd = get_dev(d);
    if (!dd || !dd->DeviceWaitIdle) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = dd->DeviceWaitIdle(d);
    if (g_sm_calllog_enabled && dd->record_host_wait) {
        sm_calllog_on_host_wait_sync(SMCL_HOST_WAIT_DEVICE_IDLE, (uint64_t)(uintptr_t)d, 0ull, (int32_t)r);
    }
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_WaitForFences(VkDevice d, uint32_t fenceCount, const VkFence* pFences, VkBool32 waitAll, uint64_t timeout) {
    DevData* dd = get_dev(d);
    if (!dd || !dd->WaitForFences) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = dd->WaitForFences(d, fenceCount, pFences, waitAll, timeout);
    if (g_sm_calllog_enabled && dd->record_host_wait && r == VK_SUCCESS) {
        uint64_t f0 = (fenceCount > 0u && pFences) ? (uint64_t)(uintptr_t)pFences[0] : 0ull;
        uint64_t packed = ((uint64_t)(waitAll ? 1u : 0u) << 32) | (uint64_t)fenceCount;
        sm_calllog_on_host_wait_sync(SMCL_HOST_WAIT_FENCES, f0, packed, (int32_t)r);
    }
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_WaitSemaphores(VkDevice d, const VkSemaphoreWaitInfo* pWaitInfo, uint64_t timeout) {
    DevData* dd = get_dev(d);
    if (!dd || !dd->WaitSemaphores) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = dd->WaitSemaphores(d, pWaitInfo, timeout);
    if (g_sm_calllog_enabled && dd->record_host_wait && r == VK_SUCCESS && pWaitInfo && pWaitInfo->pSemaphores) {
        for (uint32_t i = 0; i < pWaitInfo->semaphoreCount; ++i) {
            uint64_t sh = (uint64_t)(uintptr_t)pWaitInfo->pSemaphores[i];
            uint64_t val = pWaitInfo->pValues ? pWaitInfo->pValues[i] : 0ull;
            sm_calllog_on_host_wait_sync(SMCL_HOST_WAIT_SEMAPHORE, sh, val, (int32_t)r);
        }
    }
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_WaitSemaphoresKHR(VkDevice d, const VkSemaphoreWaitInfo* pWaitInfo, uint64_t timeout) {
    DevData* dd = get_dev(d);
    if (!dd || !dd->WaitSemaphoresKHR) return VK_ERROR_INITIALIZATION_FAILED;
    VkResult r = dd->WaitSemaphoresKHR(d, pWaitInfo, timeout);
    if (g_sm_calllog_enabled && dd->record_host_wait && r == VK_SUCCESS && pWaitInfo && pWaitInfo->pSemaphores) {
        for (uint32_t i = 0; i < pWaitInfo->semaphoreCount; ++i) {
            uint64_t sh = (uint64_t)(uintptr_t)pWaitInfo->pSemaphores[i];
            uint64_t val = pWaitInfo->pValues ? pWaitInfo->pValues[i] : 0ull;
            sm_calllog_on_host_wait_sync(SMCL_HOST_WAIT_SEMAPHORE, sh, val, (int32_t)r);
        }
    }
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_SignalSemaphore(VkDevice d, const VkSemaphoreSignalInfo* si) {
    DevData* dd = get_dev(d);
    VkResult r = dd->SignalSemaphore(d, si);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && si && si->semaphore && si->value > 0) {
        std::lock_guard<std::mutex> lk(dd->submit_mtx);
        uint64_t sh = (uint64_t)(uintptr_t)si->semaphore;
        if (dd->mq_mode) {
            if (dd->sem_is_timeline.count(sh)) {
                sm_calllog_on_host_signal_sem(si->semaphore, si->value);
            }
        } else {
            if (si->value > dd->sem_val[sh]) dd->sem_val[sh] = si->value;
            flush_ready_submits_locked(dd);
        }
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_SignalSemaphoreKHR(VkDevice d, const VkSemaphoreSignalInfo* si) {
    DevData* dd = get_dev(d);
    VkResult r = dd->SignalSemaphoreKHR(d, si);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && si && si->semaphore && si->value > 0) {
        std::lock_guard<std::mutex> lk(dd->submit_mtx);
        uint64_t sh = (uint64_t)(uintptr_t)si->semaphore;
        if (dd->mq_mode) {
            if (dd->sem_is_timeline.count(sh)) {
                sm_calllog_on_host_signal_sem(si->semaphore, si->value);
            }
        } else {
            if (si->value > dd->sem_val[sh]) dd->sem_val[sh] = si->value;
            flush_ready_submits_locked(dd);
        }
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateSemaphore(VkDevice d, const VkSemaphoreCreateInfo* ci, const VkAllocationCallbacks* c, VkSemaphore* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateSemaphore(d, ci, c, out);
    if (r == VK_SUCCESS && out && *out && ci) {
        bool is_tl = false;
        uint64_t init_val = 0ull;
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO) {
                const auto* tci = reinterpret_cast<const VkSemaphoreTypeCreateInfo*>(n);
                if (tci->semaphoreType == VK_SEMAPHORE_TYPE_TIMELINE) {
                    is_tl = true;
                    init_val = tci->initialValue;
                }
                break;
            }
        }
        uint64_t sh = (uint64_t)(uintptr_t)*out;
        if (is_tl) {
            std::lock_guard<std::mutex> lk(dd->submit_mtx);
            dd->sem_val[sh] = init_val;
            dd->sem_is_timeline.insert(sh);
        }
        if (g_sm_calllog_enabled && dd->mq_mode) {
            sm_calllog_on_create_semaphore(*out, is_tl ? 1u : 0u, init_val);
        }
    }
    return r;
}
static VKAPI_ATTR void VKAPI_CALL hk_DestroySemaphore(VkDevice d, VkSemaphore sem, const VkAllocationCallbacks* c) {
    DevData* dd = get_dev(d);
    if (sem) {
        uint64_t sh = (uint64_t)(uintptr_t)sem;
        {
            std::lock_guard<std::mutex> lk(dd->submit_mtx);
            dd->sem_val.erase(sh);
            dd->sem_is_timeline.erase(sh);
        }
        if (g_sm_calllog_enabled && dd->mq_mode) {
            sm_calllog_on_destroy_obj(SMCL_DESTROY_SEM, sh);
        }
    }
    dd->DestroySemaphore(d, sem, c);
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_QueueSubmit(VkQueue q, uint32_t cnt, const VkSubmitInfo* ps, VkFence f) {
    DevData* dd = get_dev(q);
    if (g_sm_calllog_enabled && cnt > 0 && ps) {
        if (dd->mq_mode) {
            uint8_t qslot = get_queue_slot(dd, q);
            std::vector<uint64_t> submit_ids;
            submit_ids.reserve(cnt);
            uint64_t ts1 = 0ull;
            {
                std::lock_guard<std::mutex> lk(dd->submit_mtx);
                uint64_t ts0 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
                std::vector<void*> submit_cbs;
                for (uint32_t i = 0; i < cnt; ++i) {
                    if (!ps[i].pCommandBuffers) continue;
                    for (uint32_t j = 0; j < ps[i].commandBufferCount; ++j) {
                        submit_cbs.push_back((void*)ps[i].pCommandBuffers[j]);
                    }
                }
                if (!submit_cbs.empty()) sm_calllog_harvest_dirty(submit_cbs.data(), (uint32_t)submit_cbs.size());
                ts1 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
                if (__builtin_expect(dd->profile_cap, 0)) {
                    dd->prof_sub_dirty_ns.fetch_add(ts1 - ts0, std::memory_order_relaxed);
                    dd->prof_sub_cnt.fetch_add(1u, std::memory_order_relaxed);
                }
                for (uint32_t i = 0; i < cnt; ++i) {
                    const VkTimelineSemaphoreSubmitInfo* tsi = nullptr;
                    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ps[i].pNext); n; n = n->pNext) {
                        if (n->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                            tsi = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(n);
                            break;
                        }
                    }
                    std::vector<SmClCbRef> cbs;
                    cbs.reserve(ps[i].commandBufferCount);
                    for (uint32_t j = 0; j < ps[i].commandBufferCount; ++j) {
                        SmClCbRef ref{};
                        if (sm_calllog_snapshot_cb_ref((void*)ps[i].pCommandBuffers[j], ref)) {
                            cbs.push_back(ref);
                        } else {
                            fprintf(stderr, "[SmCallLog-Layer] ERROR: CB snapshot failed on QueueSubmit (cb=%p)\n",
                                    (void*)ps[i].pCommandBuffers[j]);
                        }
                    }
                    std::vector<SmClSemOpV2> waits, sigs;
                    if (ps[i].pWaitSemaphores) {
                        for (uint32_t w = 0; w < ps[i].waitSemaphoreCount; ++w) {
                            uint64_t sh = (uint64_t)(uintptr_t)ps[i].pWaitSemaphores[w];
                            if (!sh) continue;
                            const bool is_tl = (dd->sem_is_timeline.count(sh) != 0);
                            const uint64_t val = (is_tl && tsi && tsi->pWaitSemaphoreValues && w < tsi->waitSemaphoreValueCount)
                                ? tsi->pWaitSemaphoreValues[w] : 0ull;
                            const uint64_t stg = ps[i].pWaitDstStageMask ? (uint64_t)ps[i].pWaitDstStageMask[w] : 0ull;
                            waits.push_back({sh, val, stg, is_tl ? (uint8_t)1u : (uint8_t)0u});
                        }
                    }
                    if (ps[i].pSignalSemaphores) {
                        for (uint32_t s = 0; s < ps[i].signalSemaphoreCount; ++s) {
                            uint64_t sh = (uint64_t)(uintptr_t)ps[i].pSignalSemaphores[s];
                            if (!sh) continue;
                            const bool is_tl = (dd->sem_is_timeline.count(sh) != 0);
                            const uint64_t val = (is_tl && tsi && tsi->pSignalSemaphoreValues && s < tsi->signalSemaphoreValueCount)
                                ? tsi->pSignalSemaphoreValues[s] : 0ull;
                            sigs.push_back({sh, val, (uint64_t)VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, is_tl ? (uint8_t)1u : (uint8_t)0u});
                        }
                    }
                    if (!cbs.empty() || !waits.empty() || !sigs.empty()) {
                        uint64_t sid = sm_calllog_emit_submit_mq_v2(
                            (uint64_t)(uintptr_t)q, qslot, 0u,
                            waits.data(), (uint32_t)waits.size(),
                            cbs.data(), (uint32_t)cbs.size(),
                            sigs.data(), (uint32_t)sigs.size());
                        if (sid) submit_ids.push_back(sid);
                        dd->stat_mq_submits++;
                    }
                }
            }
            // Unlock submit_mtx BEFORE driver submit -> true multi-queue GPU concurrency!
            uint64_t td0 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
            if (__builtin_expect(dd->profile_cap, 0)) {
                dd->prof_sub_rest_ns.fetch_add(td0 - ts1, std::memory_order_relaxed);
            }
            VkResult r = VK_SUCCESS;
            {
                std::unique_lock<std::mutex> hlk(dd->headless_q_mtx, std::defer_lock);
                if (dd->headless_wsi) hlk.lock();
                r = dd->QueueSubmit(q, cnt, ps, f);
            }
            uint64_t td1 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
            for (uint64_t sid : submit_ids) sm_calllog_emit_submit_commit(sid, (int32_t)r);
            if (__builtin_expect(dd->profile_cap, 0)) {
                dd->prof_sub_drv_ns.fetch_add(td1 - td0, std::memory_order_relaxed);
                dd->prof_sub_rest_ns.fetch_add(layer_now_ns() - td1, std::memory_order_relaxed);
            }
            if (r == VK_SUCCESS && dd->lockstep_submit && dd->QueueWaitIdle) dd->QueueWaitIdle(q);
            return r;
        }
        std::unique_lock<std::mutex> lk(dd->submit_mtx);
        uint64_t parked_before = dd->stat_parked_submits;
        std::vector<void*> submit_cbs;
        for (uint32_t i = 0; i < cnt; ++i) {
            if (!ps[i].pCommandBuffers) continue;
            for (uint32_t j = 0; j < ps[i].commandBufferCount; ++j) {
                submit_cbs.push_back((void*)ps[i].pCommandBuffers[j]);
            }
        }
        if (!submit_cbs.empty()) sm_calllog_harvest_dirty(submit_cbs.data(), (uint32_t)submit_cbs.size());
        for (uint32_t i = 0; i < cnt; ++i) {
            const VkTimelineSemaphoreSubmitInfo* tsi = nullptr;
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ps[i].pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                    tsi = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(n);
                    break;
                }
            }
            DevData::PendingSubmit entry;
            entry.cbs.reserve(ps[i].commandBufferCount);
            for (uint32_t j = 0; j < ps[i].commandBufferCount; ++j) {
                SmClCbRef ref{};
                if (sm_calllog_snapshot_cb_ref((void*)ps[i].pCommandBuffers[j], ref)) entry.cbs.push_back(ref);
            }
            if (tsi && tsi->pWaitSemaphoreValues) {
                uint32_t wc = std::min(ps[i].waitSemaphoreCount, tsi->waitSemaphoreValueCount);
                for (uint32_t w = 0; w < wc; ++w) {
                    if (tsi->pWaitSemaphoreValues[w] > 0 && ps[i].pWaitSemaphores && ps[i].pWaitSemaphores[w])
                        entry.waits.push_back({(uint64_t)(uintptr_t)ps[i].pWaitSemaphores[w], tsi->pWaitSemaphoreValues[w]});
                }
            }
            if (tsi && tsi->pSignalSemaphoreValues) {
                uint32_t sc = std::min(ps[i].signalSemaphoreCount, tsi->signalSemaphoreValueCount);
                for (uint32_t s = 0; s < sc; ++s) {
                    if (tsi->pSignalSemaphoreValues[s] > 0 && ps[i].pSignalSemaphores && ps[i].pSignalSemaphores[s])
                        entry.signals.push_back({(uint64_t)(uintptr_t)ps[i].pSignalSemaphores[s], tsi->pSignalSemaphoreValues[s]});
                }
            }
            if (!entry.cbs.empty() || !entry.signals.empty()) record_submit_entry_locked(dd, std::move(entry));
        }
        bool any_parked_now = (dd->stat_parked_submits > parked_before);
        bool hold_lock = dd->lockstep_submit && !any_parked_now && dd->pending_submits.empty();
        if (!hold_lock) lk.unlock();
        VkResult r = dd->QueueSubmit(q, cnt, ps, f);
        if (r == VK_SUCCESS && dd->lockstep_submit && !any_parked_now && dd->QueueWaitIdle) dd->QueueWaitIdle(q);
        return r;
    }
    VkResult r = dd->QueueSubmit(q, cnt, ps, f);
    if (r == VK_SUCCESS && dd->lockstep_submit && dd->QueueWaitIdle) dd->QueueWaitIdle(q);
    return r;
}
static VkResult do_QueueSubmit2(PFN_vkQueueSubmit2 fn, VkQueue q, uint32_t cnt, const VkSubmitInfo2* ps, VkFence f) {
    DevData* dd = get_dev(q);
    if (g_sm_calllog_enabled && cnt > 0 && ps && dd) {
        if (dd->mq_mode) {
            uint8_t qslot = get_queue_slot(dd, q);
            std::vector<uint64_t> submit_ids;
            submit_ids.reserve(cnt);
            uint64_t ts1 = 0ull;
            {
                std::lock_guard<std::mutex> lk(dd->submit_mtx);
                uint64_t ts0 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
                std::vector<void*> submit_cbs;
                for (uint32_t i = 0; i < cnt; ++i) {
                    if (!ps[i].pCommandBufferInfos) continue;
                    for (uint32_t j = 0; j < ps[i].commandBufferInfoCount; ++j) {
                        submit_cbs.push_back((void*)ps[i].pCommandBufferInfos[j].commandBuffer);
                    }
                }
                if (!submit_cbs.empty()) sm_calllog_harvest_dirty(submit_cbs.data(), (uint32_t)submit_cbs.size());
                ts1 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
                if (__builtin_expect(dd->profile_cap, 0)) {
                    dd->prof_sub_dirty_ns.fetch_add(ts1 - ts0, std::memory_order_relaxed);
                    dd->prof_sub_cnt.fetch_add(1u, std::memory_order_relaxed);
                }
                for (uint32_t i = 0; i < cnt; ++i) {
                    std::vector<SmClCbRef> cbs;
                    cbs.reserve(ps[i].commandBufferInfoCount);
                    for (uint32_t j = 0; j < ps[i].commandBufferInfoCount; ++j) {
                        SmClCbRef ref{};
                        if (sm_calllog_snapshot_cb_ref((void*)ps[i].pCommandBufferInfos[j].commandBuffer, ref)) {
                            cbs.push_back(ref);
                        } else {
                            fprintf(stderr, "[SmCallLog-Layer] ERROR: CB snapshot failed on QueueSubmit2 (cb=%p)\n",
                                    (void*)ps[i].pCommandBufferInfos[j].commandBuffer);
                        }
                    }
                    std::vector<SmClSemOpV2> waits, sigs;
                    for (uint32_t w = 0; w < ps[i].waitSemaphoreInfoCount; ++w) {
                        const auto& wi = ps[i].pWaitSemaphoreInfos[w];
                        uint64_t sh = (uint64_t)(uintptr_t)wi.semaphore;
                        if (!sh) continue;
                        const bool is_tl = (dd->sem_is_timeline.count(sh) != 0);
                        waits.push_back({sh, is_tl ? wi.value : 0ull, (uint64_t)wi.stageMask, is_tl ? (uint8_t)1u : (uint8_t)0u});
                    }
                    for (uint32_t s = 0; s < ps[i].signalSemaphoreInfoCount; ++s) {
                        const auto& si = ps[i].pSignalSemaphoreInfos[s];
                        uint64_t sh = (uint64_t)(uintptr_t)si.semaphore;
                        if (!sh) continue;
                        const bool is_tl = (dd->sem_is_timeline.count(sh) != 0);
                        sigs.push_back({sh, is_tl ? si.value : 0ull, (uint64_t)si.stageMask, is_tl ? (uint8_t)1u : (uint8_t)0u});
                    }
                    if (!cbs.empty() || !waits.empty() || !sigs.empty()) {
                        uint64_t sid = sm_calllog_emit_submit_mq_v2(
                            (uint64_t)(uintptr_t)q, qslot, (uint8_t)(ps[i].flags & 0xFFu),
                            waits.data(), (uint32_t)waits.size(),
                            cbs.data(), (uint32_t)cbs.size(),
                            sigs.data(), (uint32_t)sigs.size());
                        if (sid) submit_ids.push_back(sid);
                        dd->stat_mq_submits++;
                    }
                }
            }
            uint64_t td0 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
            if (__builtin_expect(dd->profile_cap, 0)) {
                dd->prof_sub_rest_ns.fetch_add(td0 - ts1, std::memory_order_relaxed);
            }
            VkResult r = VK_SUCCESS;
            {
                std::unique_lock<std::mutex> hlk(dd->headless_q_mtx, std::defer_lock);
                if (dd->headless_wsi) hlk.lock();
                r = fn(q, cnt, ps, f);
            }
            uint64_t td1 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
            for (uint64_t sid : submit_ids) sm_calllog_emit_submit_commit(sid, (int32_t)r);
            if (__builtin_expect(dd->profile_cap, 0)) {
                dd->prof_sub_drv_ns.fetch_add(td1 - td0, std::memory_order_relaxed);
                dd->prof_sub_rest_ns.fetch_add(layer_now_ns() - td1, std::memory_order_relaxed);
            }
            if (r == VK_SUCCESS && dd->lockstep_submit && dd->QueueWaitIdle) dd->QueueWaitIdle(q);
            return r;
        }
        std::unique_lock<std::mutex> lk(dd->submit_mtx);
        uint64_t parked_before = dd->stat_parked_submits;
        std::vector<void*> submit_cbs;
        for (uint32_t i = 0; i < cnt; ++i) {
            if (!ps[i].pCommandBufferInfos) continue;
            for (uint32_t j = 0; j < ps[i].commandBufferInfoCount; ++j) {
                submit_cbs.push_back((void*)ps[i].pCommandBufferInfos[j].commandBuffer);
            }
        }
        if (!submit_cbs.empty()) sm_calllog_harvest_dirty(submit_cbs.data(), (uint32_t)submit_cbs.size());
        for (uint32_t i = 0; i < cnt; ++i) {
            DevData::PendingSubmit entry;
            entry.cbs.reserve(ps[i].commandBufferInfoCount);
            for (uint32_t j = 0; j < ps[i].commandBufferInfoCount; ++j) {
                SmClCbRef ref{};
                if (sm_calllog_snapshot_cb_ref((void*)ps[i].pCommandBufferInfos[j].commandBuffer, ref)) entry.cbs.push_back(ref);
            }
            for (uint32_t w = 0; w < ps[i].waitSemaphoreInfoCount; ++w) {
                const auto& wi = ps[i].pWaitSemaphoreInfos[w];
                if (wi.semaphore && wi.value > 0)
                    entry.waits.push_back({(uint64_t)(uintptr_t)wi.semaphore, wi.value});
            }
            for (uint32_t s = 0; s < ps[i].signalSemaphoreInfoCount; ++s) {
                const auto& si = ps[i].pSignalSemaphoreInfos[s];
                if (si.semaphore && si.value > 0)
                    entry.signals.push_back({(uint64_t)(uintptr_t)si.semaphore, si.value});
            }
            if (!entry.cbs.empty() || !entry.signals.empty()) record_submit_entry_locked(dd, std::move(entry));
        }
        bool any_parked_now = (dd->stat_parked_submits > parked_before);
        bool hold_lock = dd->lockstep_submit && !any_parked_now && dd->pending_submits.empty();
        if (!hold_lock) lk.unlock();
        VkResult r = fn(q, cnt, ps, f);
        if (r == VK_SUCCESS && dd->lockstep_submit && !any_parked_now && dd->QueueWaitIdle) dd->QueueWaitIdle(q);
        return r;
    }
    VkResult r = fn(q, cnt, ps, f);
    if (r == VK_SUCCESS && dd && dd->lockstep_submit && dd->QueueWaitIdle) dd->QueueWaitIdle(q);
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_QueueSubmit2(VkQueue q, uint32_t c, const VkSubmitInfo2* ps, VkFence f) { return do_QueueSubmit2(get_dev(q)->QueueSubmit2, q, c, ps, f); }
static VKAPI_ATTR VkResult VKAPI_CALL hk_QueueSubmit2KHR(VkQueue q, uint32_t c, const VkSubmitInfo2* ps, VkFence f) { return do_QueueSubmit2(get_dev(q)->QueueSubmit2KHR, q, c, ps, f); }

// --- Individual vkCmd* recorders (lock-free append to CbRec::cmds, direct pass-through to dd->Cmd*) ---
#define REC_BEGIN(cb) DevData* dd = get_dev(cb); if (g_sm_calllog_enabled) { if (CbRec* rec = get_cb(dd, cb)) {
#define REC_END() } }

static VKAPI_ATTR void VKAPI_CALL hk_CmdBindPipeline(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipeline p) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::BIND_PIPE; c.u[0] = (uint32_t)bp; c.h[0] = (uint64_t)(uintptr_t)p;
    rec->cmds.push_back(std::move(c));
    REC_END()
    dd->CmdBindPipeline(cb, bp, p);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdBindDescriptorSets(
    VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout pl, uint32_t first,
    uint32_t cnt, const VkDescriptorSet* sets, uint32_t dcnt, const uint32_t* doffs) {
    REC_BEGIN(cb)
    if (cnt && sets) {
        SmSecCmd c{}; c.type = SmSecCmd::BIND_DS;
        c.u[0] = (uint32_t)bp; c.u[1] = first; c.u[2] = cnt; c.h[0] = (uint64_t)(uintptr_t)pl;
        c.blob.resize(cnt * 8u);
        uint64_t* dst = reinterpret_cast<uint64_t*>(c.blob.data());
        for (uint32_t k = 0; k < cnt; ++k) dst[k] = (uint64_t)(uintptr_t)sets[k];
        if (dcnt && doffs) c.dyn_offs.assign(doffs, doffs + dcnt);
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdBindDescriptorSets(cb, bp, pl, first, cnt, sets, dcnt, doffs);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdPushConstants(
    VkCommandBuffer cb, VkPipelineLayout pl, VkShaderStageFlags st, uint32_t off, uint32_t sz, const void* vals) {
    REC_BEGIN(cb)
    if (sz && vals) {
        SmSecCmd c{}; c.type = SmSecCmd::PUSH_CONST;
        c.h[0] = (uint64_t)(uintptr_t)pl; c.u[0] = (uint32_t)st; c.u[1] = off; c.u[2] = sz;
        c.blob.resize(sz); std::memcpy(c.blob.data(), vals, sz);
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdPushConstants(cb, pl, st, off, sz, vals);
}
#ifdef VK_KHR_MAINTENANCE_6_EXTENSION_NAME
static VkPipelineBindPoint stage_flags_to_bind_point(VkShaderStageFlags st) {
    if ((st & VK_SHADER_STAGE_COMPUTE_BIT) && !(st & VK_SHADER_STAGE_ALL_GRAPHICS))
        return VK_PIPELINE_BIND_POINT_COMPUTE;
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
    if ((st & (VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
               VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR |
               VK_SHADER_STAGE_INTERSECTION_BIT_KHR | VK_SHADER_STAGE_CALLABLE_BIT_KHR)) &&
        !(st & VK_SHADER_STAGE_ALL_GRAPHICS))
        return VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR;
#endif
    return VK_PIPELINE_BIND_POINT_GRAPHICS;
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdBindDescriptorSets2KHR(
    VkCommandBuffer cb, const VkBindDescriptorSetsInfoKHR* info) {
    REC_BEGIN(cb)
    if (info && info->descriptorSetCount && info->pDescriptorSets) {
        SmSecCmd c{}; c.type = SmSecCmd::BIND_DS;
        c.u[0] = (uint32_t)stage_flags_to_bind_point(info->stageFlags);
        c.u[1] = info->firstSet; c.u[2] = info->descriptorSetCount;
        c.h[0] = (uint64_t)(uintptr_t)info->layout;
        c.blob.resize(info->descriptorSetCount * 8u);
        uint64_t* dst = reinterpret_cast<uint64_t*>(c.blob.data());
        for (uint32_t k = 0; k < info->descriptorSetCount; ++k) dst[k] = (uint64_t)(uintptr_t)info->pDescriptorSets[k];
        if (info->dynamicOffsetCount && info->pDynamicOffsets)
            c.dyn_offs.assign(info->pDynamicOffsets, info->pDynamicOffsets + info->dynamicOffsetCount);
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdBindDescriptorSets2KHR(cb, info);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdPushConstants2KHR(
    VkCommandBuffer cb, const VkPushConstantsInfoKHR* info) {
    REC_BEGIN(cb)
    if (info && info->size && info->pValues) {
        SmSecCmd c{}; c.type = SmSecCmd::PUSH_CONST;
        c.h[0] = (uint64_t)(uintptr_t)info->layout;
        c.u[0] = (uint32_t)info->stageFlags; c.u[1] = info->offset; c.u[2] = info->size;
        c.blob.resize(info->size); std::memcpy(c.blob.data(), info->pValues, info->size);
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdPushConstants2KHR(cb, info);
}
#endif
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetViewport(VkCommandBuffer cb, uint32_t first, uint32_t cnt, const VkViewport* vps) {
    REC_BEGIN(cb)
    if (cnt && vps) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_VP; c.u[0] = first; c.u[1] = cnt; c.u[2] = 0u;
        append_bytes(c.blob, vps, cnt * sizeof(VkViewport));
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdSetViewport(cb, first, cnt, vps);
}
static void do_SetVpWithCount(PFN_vkCmdSetViewportWithCount fn, VkCommandBuffer cb, uint32_t cnt, const VkViewport* vps) {
    REC_BEGIN(cb)
    if (cnt && vps) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_VP; c.u[0] = 0u; c.u[1] = cnt; c.u[2] = 1u;
        append_bytes(c.blob, vps, cnt * sizeof(VkViewport));
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    fn(cb, cnt, vps);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetViewportWithCount(VkCommandBuffer cb, uint32_t c, const VkViewport* v) { do_SetVpWithCount(get_dev(cb)->CmdSetViewportWithCount, cb, c, v); }
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetViewportWithCountEXT(VkCommandBuffer cb, uint32_t c, const VkViewport* v) { do_SetVpWithCount(get_dev(cb)->CmdSetViewportWithCountEXT, cb, c, v); }

static VKAPI_ATTR void VKAPI_CALL hk_CmdSetScissor(VkCommandBuffer cb, uint32_t first, uint32_t cnt, const VkRect2D* scs) {
    REC_BEGIN(cb)
    if (cnt && scs) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_SC; c.u[0] = first; c.u[1] = cnt; c.u[2] = 0u;
        append_bytes(c.blob, scs, cnt * sizeof(VkRect2D));
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdSetScissor(cb, first, cnt, scs);
}
static void do_SetScWithCount(PFN_vkCmdSetScissorWithCount fn, VkCommandBuffer cb, uint32_t cnt, const VkRect2D* scs) {
    REC_BEGIN(cb)
    if (cnt && scs) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_SC; c.u[0] = 0u; c.u[1] = cnt; c.u[2] = 1u;
        append_bytes(c.blob, scs, cnt * sizeof(VkRect2D));
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    fn(cb, cnt, scs);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetScissorWithCount(VkCommandBuffer cb, uint32_t c, const VkRect2D* s) { do_SetScWithCount(get_dev(cb)->CmdSetScissorWithCount, cb, c, s); }
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetScissorWithCountEXT(VkCommandBuffer cb, uint32_t c, const VkRect2D* s) { do_SetScWithCount(get_dev(cb)->CmdSetScissorWithCountEXT, cb, c, s); }

#define DEF_CMD_U1(Name, Ext, Enum, ArgT) \
static VKAPI_ATTR void VKAPI_CALL hk_Cmd##Name##Ext(VkCommandBuffer cb, ArgT v) { \
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::Enum; c.u[0] = (uint32_t)v; rec->cmds.push_back(std::move(c)); REC_END() \
    dd->Cmd##Name##Ext(cb, v); \
}
DEF_CMD_U1(SetCullMode, , SET_CULL, VkCullModeFlags)
DEF_CMD_U1(SetCullMode, EXT, SET_CULL, VkCullModeFlags)
DEF_CMD_U1(SetFrontFace, , SET_FF, VkFrontFace)
DEF_CMD_U1(SetFrontFace, EXT, SET_FF, VkFrontFace)
DEF_CMD_U1(SetPrimitiveTopology, , SET_TOPO, VkPrimitiveTopology)
DEF_CMD_U1(SetPrimitiveTopology, EXT, SET_TOPO, VkPrimitiveTopology)
DEF_CMD_U1(SetDepthTestEnable, , SET_DTEST, VkBool32)
DEF_CMD_U1(SetDepthTestEnable, EXT, SET_DTEST, VkBool32)
DEF_CMD_U1(SetDepthWriteEnable, , SET_DWRITE, VkBool32)
DEF_CMD_U1(SetDepthWriteEnable, EXT, SET_DWRITE, VkBool32)
DEF_CMD_U1(SetDepthCompareOp, , SET_DOP, VkCompareOp)
DEF_CMD_U1(SetDepthCompareOp, EXT, SET_DOP, VkCompareOp)
DEF_CMD_U1(SetDepthBoundsTestEnable, , SET_DB_EN, VkBool32)
DEF_CMD_U1(SetDepthBoundsTestEnable, EXT, SET_DB_EN, VkBool32)
DEF_CMD_U1(SetStencilTestEnable, , SET_STEST, VkBool32)
DEF_CMD_U1(SetStencilTestEnable, EXT, SET_STEST, VkBool32)
DEF_CMD_U1(SetDepthBiasEnable, , SET_DBIAS_EN, VkBool32)
DEF_CMD_U1(SetDepthBiasEnable, EXT, SET_DBIAS_EN, VkBool32)
DEF_CMD_U1(SetRasterizerDiscardEnable, , SET_RDISC, VkBool32)
DEF_CMD_U1(SetRasterizerDiscardEnable, EXT, SET_RDISC, VkBool32)
DEF_CMD_U1(SetPrimitiveRestartEnable, , SET_PREST, VkBool32)
DEF_CMD_U1(SetPrimitiveRestartEnable, EXT, SET_PREST, VkBool32)
#undef DEF_CMD_U1

static VKAPI_ATTR void VKAPI_CALL hk_CmdSetDepthBounds(VkCommandBuffer cb, float mn, float mx) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_DB; c.f[0] = mn; c.f[1] = mx; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetDepthBounds(cb, mn, mx);
}
static void do_SetStencilOp(PFN_vkCmdSetStencilOp fn, VkCommandBuffer cb, VkStencilFaceFlags fm, VkStencilOp fop, VkStencilOp pop, VkStencilOp dfop, VkCompareOp cop) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_SOP; c.u[0] = fm; c.u[1] = fop; c.u[2] = pop; c.u[3] = dfop; c.u[4] = cop; rec->cmds.push_back(std::move(c)); REC_END()
    fn(cb, fm, fop, pop, dfop, cop);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetStencilOp(VkCommandBuffer cb, VkStencilFaceFlags fm, VkStencilOp a, VkStencilOp b, VkStencilOp c, VkCompareOp d) { do_SetStencilOp(get_dev(cb)->CmdSetStencilOp, cb, fm, a, b, c, d); }
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetStencilOpEXT(VkCommandBuffer cb, VkStencilFaceFlags fm, VkStencilOp a, VkStencilOp b, VkStencilOp c, VkCompareOp d) { do_SetStencilOp(get_dev(cb)->CmdSetStencilOpEXT, cb, fm, a, b, c, d); }

static VKAPI_ATTR void VKAPI_CALL hk_CmdSetStencilReference(VkCommandBuffer cb, VkStencilFaceFlags fm, uint32_t v) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_SREF; c.u[0] = fm; c.u[1] = v; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetStencilReference(cb, fm, v);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetStencilCompareMask(VkCommandBuffer cb, VkStencilFaceFlags fm, uint32_t v) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_SCMASK; c.u[0] = fm; c.u[1] = v; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetStencilCompareMask(cb, fm, v);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetStencilWriteMask(VkCommandBuffer cb, VkStencilFaceFlags fm, uint32_t v) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_SWMASK; c.u[0] = fm; c.u[1] = v; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetStencilWriteMask(cb, fm, v);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetDepthBias(VkCommandBuffer cb, float cf, float cl, float sf) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_DBIAS; c.f[0] = cf; c.f[1] = cl; c.f[2] = sf; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetDepthBias(cb, cf, cl, sf);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetDepthBias2EXT(VkCommandBuffer cb, const VkDepthBiasInfoEXT* info) {
    REC_BEGIN(cb)
    if (info) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_DBIAS2;
        c.f[0] = info->depthBiasConstantFactor; c.f[1] = info->depthBiasClamp; c.f[2] = info->depthBiasSlopeFactor;
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(info->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT) {
                auto* ri = (const VkDepthBiasRepresentationInfoEXT*)n;
                c.u[0] = (uint32_t)ri->depthBiasRepresentation; c.u[1] = ri->depthBiasExact ? 1u : 0u;
                break;
            }
        }
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdSetDepthBias2EXT(cb, info);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetLineWidth(VkCommandBuffer cb, float lw) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_LW; c.f[0] = lw; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetLineWidth(cb, lw);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetLineStippleEXT(VkCommandBuffer cb, uint32_t fac, uint16_t pat) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_LSTIP; c.u[0] = fac; c.u[1] = pat; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetLineStippleEXT(cb, fac, pat);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetBlendConstants(VkCommandBuffer cb, const float bc[4]) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_BCONST; std::memcpy(c.f, bc, 16); rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetBlendConstants(cb, bc);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetColorWriteEnableEXT(VkCommandBuffer cb, uint32_t cnt, const VkBool32* en) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::SET_CWE; c.u[0] = cnt;
    uint32_t mask = 0; for (uint32_t k = 0; k < std::min(cnt, 16u); ++k) if (en && en[k]) mask |= (1u << k);
    c.u[1] = mask; rec->cmds.push_back(std::move(c));
    REC_END()
    dd->CmdSetColorWriteEnableEXT(cb, cnt, en);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetDiscardRectangleEXT(VkCommandBuffer cb, uint32_t first, uint32_t cnt, const VkRect2D* r) {
    REC_BEGIN(cb)
    if (cnt && r) { SmSecCmd c{}; c.type = SmSecCmd::SET_DRECT; c.u[0] = first; c.u[1] = cnt; append_bytes(c.blob, r, cnt * sizeof(VkRect2D)); rec->cmds.push_back(std::move(c)); }
    REC_END()
    dd->CmdSetDiscardRectangleEXT(cb, first, cnt, r);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetDiscardRectangleEnableEXT(VkCommandBuffer cb, VkBool32 en) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_DRECT_EN; c.u[0] = en ? 1u : 0u; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetDiscardRectangleEnableEXT(cb, en);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetDiscardRectangleModeEXT(VkCommandBuffer cb, VkDiscardRectangleModeEXT m) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_DRECT_MODE; c.u[0] = (uint32_t)m; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetDiscardRectangleModeEXT(cb, m);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetVertexInputEXT(
    VkCommandBuffer cb, uint32_t bc, const VkVertexInputBindingDescription2EXT* bs,
    uint32_t ac, const VkVertexInputAttributeDescription2EXT* as) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::SET_VTX_IN; c.u[0] = bc; c.u[1] = ac;
    if (bc && bs) append_bytes(c.blob, bs, bc * sizeof(VkVertexInputBindingDescription2EXT));
    if (ac && as) append_bytes(c.blob, as, ac * sizeof(VkVertexInputAttributeDescription2EXT));
    rec->cmds.push_back(std::move(c));
    REC_END()
    dd->CmdSetVertexInputEXT(cb, bc, bs, ac, as);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetSampleLocationsEXT(VkCommandBuffer cb, const VkSampleLocationsInfoEXT* info) {
    REC_BEGIN(cb)
    if (info) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_SAMPLE_LOCS;
        c.u[0] = info->sampleLocationsCount; c.u[1] = (uint32_t)info->sampleLocationsPerPixel;
        if (info->sampleLocationsCount && info->pSampleLocations)
            append_bytes(c.blob, info->pSampleLocations, info->sampleLocationsCount * sizeof(VkSampleLocationEXT));
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdSetSampleLocationsEXT(cb, info);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetSampleLocationsEnableEXT(VkCommandBuffer cb, VkBool32 en) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_SAMPLE_LOCS; c.u[0] = 0xFFFFFFFFu; c.u[1] = en ? 1u : 0u; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetSampleLocationsEnableEXT(cb, en);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetPatchControlPointsEXT(VkCommandBuffer cb, uint32_t cp) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_PATCH_CP; c.u[0] = cp; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetPatchControlPointsEXT(cb, cp);
}
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetRasterizationSamplesEXT(VkCommandBuffer cb, VkSampleCountFlagBits samples) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_RAST_SAMPLES; c.u[0] = (uint32_t)samples; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetRasterizationSamplesEXT(cb, samples);
}
#endif
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetFragmentShadingRateKHR(VkCommandBuffer cb, const VkExtent2D* fs, const VkFragmentShadingRateCombinerOpKHR ops[2]) {
    REC_BEGIN(cb)
    if (fs && ops) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_VRS;
        c.u[0] = fs->width; c.u[1] = fs->height; c.u[2] = (uint32_t)ops[0]; c.u[3] = (uint32_t)ops[1];
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdSetFragmentShadingRateKHR(cb, fs, ops);
}
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetRenderingAttachmentLocationsKHR(VkCommandBuffer cb, const VkRenderingAttachmentLocationInfoKHR* info) {
    REC_BEGIN(cb)
    if (info) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_REND_ATT_LOCS;
        c.u[0] = info->colorAttachmentCount; c.u[1] = info->pColorAttachmentLocations ? 1u : 0u;
        if (info->colorAttachmentCount && info->pColorAttachmentLocations)
            append_bytes(c.blob, info->pColorAttachmentLocations, info->colorAttachmentCount * sizeof(uint32_t));
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdSetRenderingAttachmentLocationsKHR(cb, info);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetRenderingInputAttachmentIndicesKHR(VkCommandBuffer cb, const VkRenderingInputAttachmentIndexInfoKHR* info) {
    REC_BEGIN(cb)
    if (info) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_REND_IN_ATT_IDXS;
        c.u[0] = info->colorAttachmentCount; c.u[1] = info->pColorAttachmentInputIndices ? 1u : 0u;
        if (info->colorAttachmentCount && info->pColorAttachmentInputIndices)
            append_bytes(c.blob, info->pColorAttachmentInputIndices, info->colorAttachmentCount * sizeof(uint32_t));
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdSetRenderingInputAttachmentIndicesKHR(cb, info);
}
#endif

static void rec_bind_vb(CbRec* rec, uint32_t first, uint32_t cnt, const VkBuffer* bs, const VkDeviceSize* offs) {
    if (!cnt || !bs || !offs) return;
    SmSecCmd c{}; c.type = SmSecCmd::BIND_VB; c.u[0] = first; c.u[1] = cnt;
    c.blob.resize(cnt * 16u);
    uint64_t* dst_b = reinterpret_cast<uint64_t*>(c.blob.data());
    VkDeviceSize* dst_o = reinterpret_cast<VkDeviceSize*>(c.blob.data() + cnt * 8u);
    for (uint32_t k = 0; k < cnt; ++k) { dst_b[k] = (uint64_t)(uintptr_t)bs[k]; dst_o[k] = offs[k]; }
    rec->cmds.push_back(std::move(c));
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdBindVertexBuffers(VkCommandBuffer cb, uint32_t first, uint32_t cnt, const VkBuffer* bs, const VkDeviceSize* offs) {
    REC_BEGIN(cb) rec_bind_vb(rec, first, cnt, bs, offs); REC_END()
    dd->CmdBindVertexBuffers(cb, first, cnt, bs, offs);
}
static void do_BindVB2(PFN_vkCmdBindVertexBuffers2 fn, VkCommandBuffer cb, uint32_t first, uint32_t cnt,
                       const VkBuffer* bs, const VkDeviceSize* offs, const VkDeviceSize* sizes, const VkDeviceSize* strides) {
    REC_BEGIN(cb)
    rec_bind_vb(rec, first, cnt, bs, offs);
    if (cnt && (strides || sizes)) {
        SmSecCmd c{}; c.type = SmSecCmd::BIND_VB2_STRIDE;
        c.u[0] = first; c.u[1] = cnt; c.u[2] = strides ? 1u : 0u; c.u[3] = sizes ? 1u : 0u;
        if (strides) append_bytes(c.blob, strides, cnt * sizeof(VkDeviceSize));
        if (sizes) append_bytes(c.blob, sizes, cnt * sizeof(VkDeviceSize));
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    fn(cb, first, cnt, bs, offs, sizes, strides);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdBindVertexBuffers2(VkCommandBuffer cb, uint32_t f, uint32_t c, const VkBuffer* b, const VkDeviceSize* o, const VkDeviceSize* sz, const VkDeviceSize* st) { do_BindVB2(get_dev(cb)->CmdBindVertexBuffers2, cb, f, c, b, o, sz, st); }
static VKAPI_ATTR void VKAPI_CALL hk_CmdBindVertexBuffers2EXT(VkCommandBuffer cb, uint32_t f, uint32_t c, const VkBuffer* b, const VkDeviceSize* o, const VkDeviceSize* sz, const VkDeviceSize* st) { do_BindVB2(get_dev(cb)->CmdBindVertexBuffers2EXT, cb, f, c, b, o, sz, st); }

static VKAPI_ATTR void VKAPI_CALL hk_CmdBindIndexBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkIndexType it) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::BIND_IB; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = off; c.u[0] = (uint32_t)it; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdBindIndexBuffer(cb, b, off, it);
}
#ifdef VK_KHR_MAINTENANCE_5_EXTENSION_NAME
static VKAPI_ATTR void VKAPI_CALL hk_CmdBindIndexBuffer2KHR(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkDeviceSize sz, VkIndexType it) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::BIND_IB; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = off; c.u[0] = (uint32_t)it; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdBindIndexBuffer2KHR(cb, b, off, sz, it);
}
#endif

static VKAPI_ATTR void VKAPI_CALL hk_CmdDraw(VkCommandBuffer cb, uint32_t vc, uint32_t ic, uint32_t fv, uint32_t fi) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::DRAW; c.u[0] = vc; c.u[1] = ic; c.u[2] = fv; c.u[3] = fi; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdDraw(cb, vc, ic, fv, fi);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndexed(VkCommandBuffer cb, uint32_t ic, uint32_t inst, uint32_t fi, int32_t vo, uint32_t finst) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::DRAW_IDX; c.u[0] = ic; c.u[1] = inst; c.u[2] = fi; c.i[0] = vo; c.u[3] = finst; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdDrawIndexed(cb, ic, inst, fi, vo, finst);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, uint32_t dc, uint32_t st) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::DRAW_IND; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = off; c.u[0] = dc; c.u[1] = st; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdDrawIndirect(cb, b, off, dc, st);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndexedIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, uint32_t dc, uint32_t st) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::DRAW_IDX_IND; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = off; c.u[0] = dc; c.u[1] = st; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdDrawIndexedIndirect(cb, b, off, dc, st);
}
static void do_DrawIndCnt(PFN_vkCmdDrawIndirectCount fn, SmSecCmd::Type t, VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkBuffer cntb, VkDeviceSize cntoff, uint32_t mdc, uint32_t st) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = t; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = off; c.h[1] = (uint64_t)(uintptr_t)cntb; c.off[1] = cntoff; c.u[0] = mdc; c.u[1] = st; rec->cmds.push_back(std::move(c)); REC_END()
    fn(cb, b, off, cntb, cntoff, mdc, st);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndirectCount(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t m, uint32_t s) { do_DrawIndCnt(get_dev(cb)->CmdDrawIndirectCount, SmSecCmd::DRAW_IND_CNT, cb, b, o, c, co, m, s); }
static VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndirectCountKHR(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t m, uint32_t s) { do_DrawIndCnt(get_dev(cb)->CmdDrawIndirectCountKHR, SmSecCmd::DRAW_IND_CNT, cb, b, o, c, co, m, s); }
static VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndexedIndirectCount(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t m, uint32_t s) { do_DrawIndCnt(get_dev(cb)->CmdDrawIndexedIndirectCount, SmSecCmd::DRAW_IDX_IND_CNT, cb, b, o, c, co, m, s); }
static VKAPI_ATTR void VKAPI_CALL hk_CmdDrawIndexedIndirectCountKHR(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer c, VkDeviceSize co, uint32_t m, uint32_t s) { do_DrawIndCnt(get_dev(cb)->CmdDrawIndexedIndirectCountKHR, SmSecCmd::DRAW_IDX_IND_CNT, cb, b, o, c, co, m, s); }

static VKAPI_ATTR void VKAPI_CALL hk_CmdDrawMeshTasksEXT(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::DRAW_MESH_TASKS; c.u[0] = x; c.u[1] = y; c.u[2] = z; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdDrawMeshTasksEXT(cb, x, y, z);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdDrawMeshTasksIndirectEXT(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, uint32_t dc, uint32_t st) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::DRAW_MESH_TASKS_IND; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = off; c.u[0] = dc; c.u[1] = st; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdDrawMeshTasksIndirectEXT(cb, b, off, dc, st);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdDrawMeshTasksIndirectCountEXT(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkBuffer cntb, VkDeviceSize co, uint32_t m, uint32_t st) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::DRAW_MESH_TASKS_IND_CNT; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = o; c.h[1] = (uint64_t)(uintptr_t)cntb; c.off[1] = co; c.u[0] = m; c.u[1] = st; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdDrawMeshTasksIndirectCountEXT(cb, b, o, cntb, co, m, st);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdBeginConditionalRenderingEXT(VkCommandBuffer cb, const VkConditionalRenderingBeginInfoEXT* info) {
    REC_BEGIN(cb) if (info) { SmSecCmd c{}; c.type = SmSecCmd::BEGIN_COND_REND; c.h[0] = (uint64_t)(uintptr_t)info->buffer; c.off[0] = info->offset; c.u[0] = (uint32_t)info->flags; rec->cmds.push_back(std::move(c)); } REC_END()
    dd->CmdBeginConditionalRenderingEXT(cb, info);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdEndConditionalRenderingEXT(VkCommandBuffer cb) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::END_COND_REND; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdEndConditionalRenderingEXT(cb);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdDispatch(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::DISPATCH; c.u[0] = x; c.u[1] = y; c.u[2] = z; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdDispatch(cb, x, y, z);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdDispatchIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::DISPATCH_IND; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = off; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdDispatchIndirect(cb, b, off);
}

static void rec_begin_rp(CbRec* rec, const VkRenderPassBeginInfo* rbi) {
    if (!rbi) return;
    SmSecCmd c{}; c.type = SmSecCmd::BEGIN_RP;
    c.h[0] = (uint64_t)(uintptr_t)rbi->renderPass; c.h[1] = (uint64_t)(uintptr_t)rbi->framebuffer;
    c.i[0] = rbi->renderArea.offset.x; c.i[1] = rbi->renderArea.offset.y;
    c.u[0] = rbi->renderArea.extent.width; c.u[1] = rbi->renderArea.extent.height;
    c.u[2] = rbi->clearValueCount;
    if (rbi->clearValueCount && rbi->pClearValues)
        append_bytes(c.blob, rbi->pClearValues, rbi->clearValueCount * sizeof(VkClearValue));
    rec->cmds.push_back(std::move(c));
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdBeginRenderPass(VkCommandBuffer cb, const VkRenderPassBeginInfo* rbi, VkSubpassContents sc) {
    REC_BEGIN(cb) rec_begin_rp(rec, rbi); REC_END()
    dd->CmdBeginRenderPass(cb, rbi, sc);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdBeginRenderPass2(VkCommandBuffer cb, const VkRenderPassBeginInfo* rbi, const VkSubpassBeginInfo* sbi) {
    REC_BEGIN(cb) rec_begin_rp(rec, rbi); REC_END()
    dd->CmdBeginRenderPass2(cb, rbi, sbi);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdBeginRenderPass2KHR(VkCommandBuffer cb, const VkRenderPassBeginInfo* rbi, const VkSubpassBeginInfo* sbi) {
    REC_BEGIN(cb) rec_begin_rp(rec, rbi); REC_END()
    dd->CmdBeginRenderPass2KHR(cb, rbi, sbi);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdEndRenderPass(VkCommandBuffer cb) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::END_RP; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdEndRenderPass(cb);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdEndRenderPass2(VkCommandBuffer cb, const VkSubpassEndInfo* ei) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::END_RP; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdEndRenderPass2(cb, ei);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdEndRenderPass2KHR(VkCommandBuffer cb, const VkSubpassEndInfo* ei) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::END_RP; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdEndRenderPass2KHR(cb, ei);
}

static void do_BeginRendering(PFN_vkCmdBeginRendering fn, VkCommandBuffer cb, const VkRenderingInfo* ri) {
    REC_BEGIN(cb)
    if (ri) {
        SmSecCmd c{}; c.type = SmSecCmd::BEGIN_REND;
        uint32_t nc = (ri->pColorAttachments) ? ri->colorAttachmentCount : 0u;
        uint32_t hd = ri->pDepthAttachment ? 1u : 0u;
        uint32_t hs = ri->pStencilAttachment ? 1u : 0u;
        const VkRenderingFragmentShadingRateAttachmentInfoKHR* fsr_att = nullptr;
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ri->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR) {
                fsr_att = reinterpret_cast<const VkRenderingFragmentShadingRateAttachmentInfoKHR*>(n);
                break;
            }
        }
        uint32_t hfsr = (fsr_att && fsr_att->imageView != VK_NULL_HANDLE) ? 1u : 0u;
        c.u[0] = nc; c.u[1] = hd; c.u[2] = hs; c.u[3] = hfsr;
        VkRenderingInfo r_pod = *ri; r_pod.pNext = nullptr;
        append_bytes(c.blob, &r_pod, sizeof(r_pod));
        for (uint32_t k = 0; k < nc; ++k) {
            VkRenderingAttachmentInfo a = ri->pColorAttachments[k]; a.pNext = nullptr;
            append_bytes(c.blob, &a, sizeof(a));
        }
        if (hd) { VkRenderingAttachmentInfo a = *ri->pDepthAttachment; a.pNext = nullptr; append_bytes(c.blob, &a, sizeof(a)); }
        if (hs) { VkRenderingAttachmentInfo a = *ri->pStencilAttachment; a.pNext = nullptr; append_bytes(c.blob, &a, sizeof(a)); }
        if (hfsr) {
            VkRenderingFragmentShadingRateAttachmentInfoKHR f = *fsr_att; f.pNext = nullptr;
            append_bytes(c.blob, &f, sizeof(f));
        }
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    fn(cb, ri);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdBeginRendering(VkCommandBuffer cb, const VkRenderingInfo* ri) { do_BeginRendering(get_dev(cb)->CmdBeginRendering, cb, ri); }
static VKAPI_ATTR void VKAPI_CALL hk_CmdBeginRenderingKHR(VkCommandBuffer cb, const VkRenderingInfo* ri) { do_BeginRendering(get_dev(cb)->CmdBeginRenderingKHR, cb, ri); }
static VKAPI_ATTR void VKAPI_CALL hk_CmdEndRendering(VkCommandBuffer cb) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::END_REND; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdEndRendering(cb);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdEndRenderingKHR(VkCommandBuffer cb) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::END_REND; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdEndRenderingKHR(cb);
}

// Transfers & Clears
static VKAPI_ATTR void VKAPI_CALL hk_CmdCopyBuffer(VkCommandBuffer cb, VkBuffer s, VkBuffer d, uint32_t rc, const VkBufferCopy* r) {
    REC_BEGIN(cb) if (rc && r) { SmSecCmd c{}; c.type = SmSecCmd::COPY_BUF; c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d; c.u[0] = rc; append_bytes(c.blob, r, rc * sizeof(VkBufferCopy)); rec->cmds.push_back(std::move(c)); } REC_END()
    dd->CmdCopyBuffer(cb, s, d, rc, r);
}
static void do_CopyBuf2(PFN_vkCmdCopyBuffer2 fn, VkCommandBuffer cb, const VkCopyBufferInfo2* info) {
    REC_BEGIN(cb)
    if (info && info->regionCount && info->pRegions) {
        SmSecCmd c{}; c.type = SmSecCmd::COPY_BUF;
        c.h[0] = (uint64_t)(uintptr_t)info->srcBuffer; c.h[1] = (uint64_t)(uintptr_t)info->dstBuffer; c.u[0] = info->regionCount;
        for (uint32_t k = 0; k < info->regionCount; ++k) {
            VkBufferCopy bc{info->pRegions[k].srcOffset, info->pRegions[k].dstOffset, info->pRegions[k].size};
            append_bytes(c.blob, &bc, sizeof(bc));
        }
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    fn(cb, info);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdCopyBuffer2(VkCommandBuffer cb, const VkCopyBufferInfo2* i) { do_CopyBuf2(get_dev(cb)->CmdCopyBuffer2, cb, i); }
static VKAPI_ATTR void VKAPI_CALL hk_CmdCopyBuffer2KHR(VkCommandBuffer cb, const VkCopyBufferInfo2* i) { do_CopyBuf2(get_dev(cb)->CmdCopyBuffer2KHR, cb, i); }

static VKAPI_ATTR void VKAPI_CALL hk_CmdCopyBufferToImage(VkCommandBuffer cb, VkBuffer s, VkImage d, VkImageLayout dl, uint32_t rc, const VkBufferImageCopy* r) {
    REC_BEGIN(cb) if (rc && r) { SmSecCmd c{}; c.type = SmSecCmd::COPY_BUF_TO_IMG; c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d; c.u[0] = (uint32_t)dl; c.u[1] = rc; append_bytes(c.blob, r, rc * sizeof(VkBufferImageCopy)); rec->cmds.push_back(std::move(c)); } REC_END()
    dd->CmdCopyBufferToImage(cb, s, d, dl, rc, r);
}
static void do_CopyB2I2(PFN_vkCmdCopyBufferToImage2 fn, VkCommandBuffer cb, const VkCopyBufferToImageInfo2* info) {
    REC_BEGIN(cb)
    if (info && info->regionCount && info->pRegions) {
        SmSecCmd c{}; c.type = SmSecCmd::COPY_BUF_TO_IMG;
        c.h[0] = (uint64_t)(uintptr_t)info->srcBuffer; c.h[1] = (uint64_t)(uintptr_t)info->dstImage;
        c.u[0] = (uint32_t)info->dstImageLayout; c.u[1] = info->regionCount;
        for (uint32_t k = 0; k < info->regionCount; ++k) {
            const auto& x = info->pRegions[k];
            VkBufferImageCopy r{x.bufferOffset, x.bufferRowLength, x.bufferImageHeight, x.imageSubresource, x.imageOffset, x.imageExtent};
            append_bytes(c.blob, &r, sizeof(r));
        }
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    fn(cb, info);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdCopyBufferToImage2(VkCommandBuffer cb, const VkCopyBufferToImageInfo2* i) { do_CopyB2I2(get_dev(cb)->CmdCopyBufferToImage2, cb, i); }
static VKAPI_ATTR void VKAPI_CALL hk_CmdCopyBufferToImage2KHR(VkCommandBuffer cb, const VkCopyBufferToImageInfo2* i) { do_CopyB2I2(get_dev(cb)->CmdCopyBufferToImage2KHR, cb, i); }

static VKAPI_ATTR void VKAPI_CALL hk_CmdCopyImageToBuffer(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkBuffer d, uint32_t rc, const VkBufferImageCopy* r) {
    REC_BEGIN(cb) if (rc && r) { SmSecCmd c{}; c.type = SmSecCmd::COPY_IMG_TO_BUF; c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d; c.u[0] = (uint32_t)sl; c.u[1] = rc; append_bytes(c.blob, r, rc * sizeof(VkBufferImageCopy)); rec->cmds.push_back(std::move(c)); } REC_END()
    dd->CmdCopyImageToBuffer(cb, s, sl, d, rc, r);
}
static void do_CopyI2B2(PFN_vkCmdCopyImageToBuffer2 fn, VkCommandBuffer cb, const VkCopyImageToBufferInfo2* info) {
    REC_BEGIN(cb)
    if (info && info->regionCount && info->pRegions) {
        SmSecCmd c{}; c.type = SmSecCmd::COPY_IMG_TO_BUF;
        c.h[0] = (uint64_t)(uintptr_t)info->srcImage; c.h[1] = (uint64_t)(uintptr_t)info->dstBuffer;
        c.u[0] = (uint32_t)info->srcImageLayout; c.u[1] = info->regionCount;
        for (uint32_t k = 0; k < info->regionCount; ++k) {
            const auto& x = info->pRegions[k];
            VkBufferImageCopy r{x.bufferOffset, x.bufferRowLength, x.bufferImageHeight, x.imageSubresource, x.imageOffset, x.imageExtent};
            append_bytes(c.blob, &r, sizeof(r));
        }
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    fn(cb, info);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdCopyImageToBuffer2(VkCommandBuffer cb, const VkCopyImageToBufferInfo2* i) { do_CopyI2B2(get_dev(cb)->CmdCopyImageToBuffer2, cb, i); }
static VKAPI_ATTR void VKAPI_CALL hk_CmdCopyImageToBuffer2KHR(VkCommandBuffer cb, const VkCopyImageToBufferInfo2* i) { do_CopyI2B2(get_dev(cb)->CmdCopyImageToBuffer2KHR, cb, i); }

static VKAPI_ATTR void VKAPI_CALL hk_CmdFillBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkDeviceSize sz, uint32_t d) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::FILL_BUF; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = off; c.off[1] = sz; c.u[0] = d; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdFillBuffer(cb, b, off, sz, d);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdUpdateBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize off, VkDeviceSize sz, const void* d) {
    REC_BEGIN(cb) if (sz && d) { SmSecCmd c{}; c.type = SmSecCmd::UPD_BUF; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = off; c.off[1] = sz; append_bytes(c.blob, d, (size_t)sz); rec->cmds.push_back(std::move(c)); } REC_END()
    dd->CmdUpdateBuffer(cb, b, off, sz, d);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdClearAttachments(VkCommandBuffer cb, uint32_t ac, const VkClearAttachment* atts, uint32_t rc, const VkClearRect* rects) {
    REC_BEGIN(cb) if (ac && rc && atts && rects) { SmSecCmd c{}; c.type = SmSecCmd::CLEAR_ATT; c.u[0] = ac; c.u[1] = rc; append_bytes(c.blob, atts, ac * sizeof(VkClearAttachment)); append_bytes(c.blob, rects, rc * sizeof(VkClearRect)); rec->cmds.push_back(std::move(c)); } REC_END()
    dd->CmdClearAttachments(cb, ac, atts, rc, rects);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdClearColorImage(VkCommandBuffer cb, VkImage im, VkImageLayout l, const VkClearColorValue* col, uint32_t rc, const VkImageSubresourceRange* rgs) {
    REC_BEGIN(cb) if (col && rc && rgs) { SmSecCmd c{}; c.type = SmSecCmd::CLR_COL; c.h[0] = (uint64_t)(uintptr_t)im; c.u[0] = (uint32_t)l; c.u[1] = rc; append_bytes(c.blob, col, sizeof(*col)); append_bytes(c.blob, rgs, rc * sizeof(VkImageSubresourceRange)); rec->cmds.push_back(std::move(c)); } REC_END()
    dd->CmdClearColorImage(cb, im, l, col, rc, rgs);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdClearDepthStencilImage(VkCommandBuffer cb, VkImage im, VkImageLayout l, const VkClearDepthStencilValue* ds, uint32_t rc, const VkImageSubresourceRange* rgs) {
    REC_BEGIN(cb) if (ds && rc && rgs) { SmSecCmd c{}; c.type = SmSecCmd::CLR_DEP; c.h[0] = (uint64_t)(uintptr_t)im; c.u[0] = (uint32_t)l; c.u[1] = rc; append_bytes(c.blob, ds, sizeof(*ds)); append_bytes(c.blob, rgs, rc * sizeof(VkImageSubresourceRange)); rec->cmds.push_back(std::move(c)); } REC_END()
    dd->CmdClearDepthStencilImage(cb, im, l, ds, rc, rgs);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdBlitImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t rc, const VkImageBlit* r, VkFilter flt) {
    REC_BEGIN(cb) if (rc && r) { SmSecCmd c{}; c.type = SmSecCmd::BLIT_IMG; c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d; c.u[0] = (uint32_t)sl; c.u[1] = (uint32_t)dl; c.u[2] = rc; c.u[3] = (uint32_t)flt; append_bytes(c.blob, r, rc * sizeof(VkImageBlit)); rec->cmds.push_back(std::move(c)); } REC_END()
    dd->CmdBlitImage(cb, s, sl, d, dl, rc, r, flt);
}
static void do_Blit2(PFN_vkCmdBlitImage2 fn, VkCommandBuffer cb, const VkBlitImageInfo2* info) {
    REC_BEGIN(cb)
    if (info && info->regionCount && info->pRegions) {
        SmSecCmd c{}; c.type = SmSecCmd::BLIT_IMG;
        c.h[0] = (uint64_t)(uintptr_t)info->srcImage; c.h[1] = (uint64_t)(uintptr_t)info->dstImage;
        c.u[0] = (uint32_t)info->srcImageLayout; c.u[1] = (uint32_t)info->dstImageLayout;
        c.u[2] = info->regionCount; c.u[3] = (uint32_t)info->filter;
        for (uint32_t k = 0; k < info->regionCount; ++k) {
            const auto& x = info->pRegions[k];
            VkImageBlit r{x.srcSubresource, {x.srcOffsets[0], x.srcOffsets[1]}, x.dstSubresource, {x.dstOffsets[0], x.dstOffsets[1]}};
            append_bytes(c.blob, &r, sizeof(r));
        }
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    fn(cb, info);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdBlitImage2(VkCommandBuffer cb, const VkBlitImageInfo2* i) { do_Blit2(get_dev(cb)->CmdBlitImage2, cb, i); }
static VKAPI_ATTR void VKAPI_CALL hk_CmdBlitImage2KHR(VkCommandBuffer cb, const VkBlitImageInfo2* i) { do_Blit2(get_dev(cb)->CmdBlitImage2KHR, cb, i); }

static VKAPI_ATTR void VKAPI_CALL hk_CmdCopyImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t rc, const VkImageCopy* r) {
    REC_BEGIN(cb) if (rc && r) { SmSecCmd c{}; c.type = SmSecCmd::COPY_IMG; c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d; c.u[0] = (uint32_t)sl; c.u[1] = (uint32_t)dl; c.u[2] = rc; append_bytes(c.blob, r, rc * sizeof(VkImageCopy)); rec->cmds.push_back(std::move(c)); } REC_END()
    dd->CmdCopyImage(cb, s, sl, d, dl, rc, r);
}
static void do_CopyImg2(PFN_vkCmdCopyImage2 fn, VkCommandBuffer cb, const VkCopyImageInfo2* info) {
    REC_BEGIN(cb)
    if (info && info->regionCount && info->pRegions) {
        SmSecCmd c{}; c.type = SmSecCmd::COPY_IMG;
        c.h[0] = (uint64_t)(uintptr_t)info->srcImage; c.h[1] = (uint64_t)(uintptr_t)info->dstImage;
        c.u[0] = (uint32_t)info->srcImageLayout; c.u[1] = (uint32_t)info->dstImageLayout; c.u[2] = info->regionCount;
        for (uint32_t k = 0; k < info->regionCount; ++k) {
            const auto& x = info->pRegions[k];
            VkImageCopy r{x.srcSubresource, x.srcOffset, x.dstSubresource, x.dstOffset, x.extent};
            append_bytes(c.blob, &r, sizeof(r));
        }
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    fn(cb, info);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdCopyImage2(VkCommandBuffer cb, const VkCopyImageInfo2* i) { do_CopyImg2(get_dev(cb)->CmdCopyImage2, cb, i); }
static VKAPI_ATTR void VKAPI_CALL hk_CmdCopyImage2KHR(VkCommandBuffer cb, const VkCopyImageInfo2* i) { do_CopyImg2(get_dev(cb)->CmdCopyImage2KHR, cb, i); }

static VKAPI_ATTR void VKAPI_CALL hk_CmdResolveImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t rc, const VkImageResolve* r) {
    REC_BEGIN(cb) if (rc && r) { SmSecCmd c{}; c.type = SmSecCmd::RESOLVE_IMG; c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d; c.u[0] = (uint32_t)sl; c.u[1] = (uint32_t)dl; c.u[2] = rc; append_bytes(c.blob, r, rc * sizeof(VkImageResolve)); rec->cmds.push_back(std::move(c)); } REC_END()
    dd->CmdResolveImage(cb, s, sl, d, dl, rc, r);
}
static void do_ResolveImg2(PFN_vkCmdResolveImage2 fn, VkCommandBuffer cb, const VkResolveImageInfo2* info) {
    REC_BEGIN(cb)
    if (info && info->regionCount && info->pRegions) {
        SmSecCmd c{}; c.type = SmSecCmd::RESOLVE_IMG;
        c.h[0] = (uint64_t)(uintptr_t)info->srcImage; c.h[1] = (uint64_t)(uintptr_t)info->dstImage;
        c.u[0] = (uint32_t)info->srcImageLayout; c.u[1] = (uint32_t)info->dstImageLayout; c.u[2] = info->regionCount;
        for (uint32_t k = 0; k < info->regionCount; ++k) {
            const auto& x = info->pRegions[k];
            VkImageResolve r{x.srcSubresource, x.srcOffset, x.dstSubresource, x.dstOffset, x.extent};
            append_bytes(c.blob, &r, sizeof(r));
        }
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    fn(cb, info);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdResolveImage2(VkCommandBuffer cb, const VkResolveImageInfo2* i) { do_ResolveImg2(get_dev(cb)->CmdResolveImage2, cb, i); }
static VKAPI_ATTR void VKAPI_CALL hk_CmdResolveImage2KHR(VkCommandBuffer cb, const VkResolveImageInfo2* i) { do_ResolveImg2(get_dev(cb)->CmdResolveImage2KHR, cb, i); }

static VKAPI_ATTR void VKAPI_CALL hk_CmdPipelineBarrier(
    VkCommandBuffer cb, VkPipelineStageFlags ss, VkPipelineStageFlags ds, VkDependencyFlags dep,
    uint32_t mbc, const VkMemoryBarrier* mbs, uint32_t bbc, const VkBufferMemoryBarrier* bbs,
    uint32_t ibc, const VkImageMemoryBarrier* ibs) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::BARRIER;
    uint32_t m = mbs ? mbc : 0u, b = bbs ? bbc : 0u, im = ibs ? ibc : 0u;
    c.u[0] = (uint32_t)ss; c.u[1] = (uint32_t)ds; c.u[2] = (uint32_t)dep;
    c.u[3] = m; c.u[4] = b; c.u[5] = im; c.u[6] = 1u;
    for (uint32_t k = 0; k < m; ++k) { VkMemoryBarrier x = mbs[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
    for (uint32_t k = 0; k < b; ++k) { VkBufferMemoryBarrier x = bbs[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
    for (uint32_t k = 0; k < im; ++k) { VkImageMemoryBarrier x = ibs[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
    rec->cmds.push_back(std::move(c));
    REC_END()
    dd->CmdPipelineBarrier(cb, ss, ds, dep, mbc, mbs, bbc, bbs, ibc, ibs);
}
static void do_Barrier2(PFN_vkCmdPipelineBarrier2 fn, VkCommandBuffer cb, const VkDependencyInfo* di) {
    REC_BEGIN(cb)
    if (di) {
        SmSecCmd c{}; c.type = SmSecCmd::BARRIER;
        uint32_t m = di->pMemoryBarriers ? di->memoryBarrierCount : 0u;
        uint32_t b = di->pBufferMemoryBarriers ? di->bufferMemoryBarrierCount : 0u;
        uint32_t im = di->pImageMemoryBarriers ? di->imageMemoryBarrierCount : 0u;
        c.u[2] = (uint32_t)di->dependencyFlags; c.u[3] = m; c.u[4] = b; c.u[5] = im; c.u[6] = 2u;
        for (uint32_t k = 0; k < m; ++k) { VkMemoryBarrier2 x = di->pMemoryBarriers[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
        for (uint32_t k = 0; k < b; ++k) { VkBufferMemoryBarrier2 x = di->pBufferMemoryBarriers[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
        for (uint32_t k = 0; k < im; ++k) { VkImageMemoryBarrier2 x = di->pImageMemoryBarriers[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    fn(cb, di);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdPipelineBarrier2(VkCommandBuffer cb, const VkDependencyInfo* di) { do_Barrier2(get_dev(cb)->CmdPipelineBarrier2, cb, di); }
static VKAPI_ATTR void VKAPI_CALL hk_CmdPipelineBarrier2KHR(VkCommandBuffer cb, const VkDependencyInfo* di) { do_Barrier2(get_dev(cb)->CmdPipelineBarrier2KHR, cb, di); }

// DX12 Split Barriers (BEGIN_ONLY / END_ONLY) translate to vkCmdSetEvent2 + vkCmdWaitEvents2 in vkd3d-proton!
// Recording the exact VkDependencyInfo / image layout transitions & cache flushes from WaitEvents[2] as BARRIER
// preserves 100% of split-barrier memory visibility and hardware DCC/ROP decompression flushes on replay.
static VKAPI_ATTR void VKAPI_CALL hk_CmdWaitEvents(
    VkCommandBuffer cb, uint32_t ec, const VkEvent* evs, VkPipelineStageFlags ss, VkPipelineStageFlags ds,
    uint32_t mbc, const VkMemoryBarrier* mbs, uint32_t bbc, const VkBufferMemoryBarrier* bbs,
    uint32_t ibc, const VkImageMemoryBarrier* ibs) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::BARRIER;
    uint32_t m = mbs ? mbc : 0u, b = bbs ? bbc : 0u, im = ibs ? ibc : 0u;
    c.u[0] = (uint32_t)ss; c.u[1] = (uint32_t)ds; c.u[2] = 0u;
    c.u[3] = m; c.u[4] = b; c.u[5] = im; c.u[6] = 1u;
    for (uint32_t k = 0; k < m; ++k) { VkMemoryBarrier x = mbs[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
    for (uint32_t k = 0; k < b; ++k) { VkBufferMemoryBarrier x = bbs[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
    for (uint32_t k = 0; k < im; ++k) { VkImageMemoryBarrier x = ibs[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
    rec->cmds.push_back(std::move(c));
    REC_END()
    dd->CmdWaitEvents(cb, ec, evs, ss, ds, mbc, mbs, bbc, bbs, ibc, ibs);
}
static void do_WaitEvents2(PFN_vkCmdWaitEvents2 fn, VkCommandBuffer cb, uint32_t ec, const VkEvent* evs, const VkDependencyInfo* dis) {
    REC_BEGIN(cb)
    if (ec && dis) {
        for (uint32_t e = 0; e < ec; ++e) {
            const VkDependencyInfo& di = dis[e];
            SmSecCmd c{}; c.type = SmSecCmd::BARRIER;
            uint32_t m = di.pMemoryBarriers ? di.memoryBarrierCount : 0u;
            uint32_t b = di.pBufferMemoryBarriers ? di.bufferMemoryBarrierCount : 0u;
            uint32_t im = di.pImageMemoryBarriers ? di.imageMemoryBarrierCount : 0u;
            c.u[2] = (uint32_t)di.dependencyFlags; c.u[3] = m; c.u[4] = b; c.u[5] = im; c.u[6] = 2u;
            for (uint32_t k = 0; k < m; ++k) { VkMemoryBarrier2 x = di.pMemoryBarriers[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
            for (uint32_t k = 0; k < b; ++k) { VkBufferMemoryBarrier2 x = di.pBufferMemoryBarriers[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
            for (uint32_t k = 0; k < im; ++k) { VkImageMemoryBarrier2 x = di.pImageMemoryBarriers[k]; x.pNext = nullptr; append_bytes(c.blob, &x, sizeof(x)); }
            rec->cmds.push_back(std::move(c));
        }
    }
    REC_END()
    fn(cb, ec, evs, dis);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdWaitEvents2(VkCommandBuffer cb, uint32_t ec, const VkEvent* evs, const VkDependencyInfo* dis) { do_WaitEvents2(get_dev(cb)->CmdWaitEvents2, cb, ec, evs, dis); }
static VKAPI_ATTR void VKAPI_CALL hk_CmdWaitEvents2KHR(VkCommandBuffer cb, uint32_t ec, const VkEvent* evs, const VkDependencyInfo* dis) { do_WaitEvents2(get_dev(cb)->CmdWaitEvents2KHR, cb, ec, evs, dis); }

static void record_push_desc_writes(CbRec* rec, VkPipelineBindPoint bp, VkPipelineLayout pl,
                                    uint32_t set, uint32_t wc, const VkWriteDescriptorSet* ws) {
    if (!wc || !ws) return;
    SmSecCmd c{}; c.type = SmSecCmd::PUSH_DESC;
    c.h[0] = (uint64_t)(uintptr_t)pl; c.u[0] = (uint32_t)bp; c.u[1] = set; c.u[2] = wc;
    for (uint32_t k = 0; k < wc; ++k) {
        VkWriteDescriptorSet w = ws[k];
        w.pNext = nullptr;
        // Mark AS descriptor writes via sentinel in pNext so replay knows to read VkAccelerationStructureKHR[dc]
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        if (w.descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
            w.pImageInfo = nullptr; w.pBufferInfo = nullptr; w.pTexelBufferView = nullptr;
            w.pNext = (const void*)(uintptr_t)1u;
        }
#endif
        append_bytes(c.blob, &w, sizeof(w));
    }
    for (uint32_t k = 0; k < wc; ++k) {
        const auto& w = ws[k];
        uint32_t dc = w.descriptorCount;
        if (w.pImageInfo && dc) append_bytes(c.blob, w.pImageInfo, dc * sizeof(VkDescriptorImageInfo));
        else if (w.pBufferInfo && dc) append_bytes(c.blob, w.pBufferInfo, dc * sizeof(VkDescriptorBufferInfo));
        else if (w.pTexelBufferView && dc) append_bytes(c.blob, w.pTexelBufferView, dc * sizeof(VkBufferView));
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        else if (w.descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR && dc) {
            const VkWriteDescriptorSetAccelerationStructureKHR* asw = nullptr;
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(w.pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR) {
                    asw = reinterpret_cast<const VkWriteDescriptorSetAccelerationStructureKHR*>(n);
                    break;
                }
            }
            for (uint32_t j = 0; j < dc; ++j) {
                uint64_t ash = (asw && asw->pAccelerationStructures && j < asw->accelerationStructureCount)
                    ? (uint64_t)(uintptr_t)asw->pAccelerationStructures[j] : 0ULL;
                append_u64(c.blob, ash);
            }
        }
#endif
    }
    rec->cmds.push_back(std::move(c));
}

static VKAPI_ATTR void VKAPI_CALL hk_CmdPushDescriptorSetKHR(
    VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout pl, uint32_t set, uint32_t wc, const VkWriteDescriptorSet* ws) {
    REC_BEGIN(cb)
    record_push_desc_writes(rec, bp, pl, set, wc, ws);
    REC_END()
    dd->CmdPushDescriptorSetKHR(cb, bp, pl, set, wc, ws);
}

static VKAPI_ATTR void VKAPI_CALL hk_CmdPushDescriptorSetWithTemplateKHR(
    VkCommandBuffer cb, VkDescriptorUpdateTemplate tpl, VkPipelineLayout pl, uint32_t set, const void* pData) {
    REC_BEGIN(cb)
    if (tpl && pData) {
        std::shared_ptr<const DevData::DescTemplateRec> tpl_rec;
        {
            std::shared_lock<std::shared_mutex> lk(dd->desc_tpl_mtx);
            auto it = dd->desc_templates.find((uint64_t)(uintptr_t)tpl);
            if (it != dd->desc_templates.end()) tpl_rec = it->second;
        }
        if (tpl_rec) {
            static thread_local ExpandedDescWrites exp;
            expand_desc_template(*tpl_rec, VK_NULL_HANDLE, pData, exp);
            record_push_desc_writes(rec, tpl_rec->bind_point, pl, set,
                                    (uint32_t)exp.writes.size(), exp.writes.data());
        }
    }
    REC_END()
    dd->CmdPushDescriptorSetWithTemplateKHR(cb, tpl, pl, set, pData);
}
#ifdef VK_KHR_MAINTENANCE_6_EXTENSION_NAME
static VKAPI_ATTR void VKAPI_CALL hk_CmdPushDescriptorSet2KHR(
    VkCommandBuffer cb, const VkPushDescriptorSetInfoKHR* info) {
    REC_BEGIN(cb)
    if (info && info->descriptorWriteCount && info->pDescriptorWrites) {
        record_push_desc_writes(rec, stage_flags_to_bind_point(info->stageFlags),
                                info->layout, info->set, info->descriptorWriteCount, info->pDescriptorWrites);
    }
    REC_END()
    dd->CmdPushDescriptorSet2KHR(cb, info);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdPushDescriptorSetWithTemplate2KHR(
    VkCommandBuffer cb, const VkPushDescriptorSetWithTemplateInfoKHR* info) {
    REC_BEGIN(cb)
    if (info && info->descriptorUpdateTemplate && info->pData) {
        std::shared_ptr<const DevData::DescTemplateRec> tpl_rec;
        {
            std::shared_lock<std::shared_mutex> lk(dd->desc_tpl_mtx);
            auto it = dd->desc_templates.find((uint64_t)(uintptr_t)info->descriptorUpdateTemplate);
            if (it != dd->desc_templates.end()) tpl_rec = it->second;
        }
        if (tpl_rec) {
            static thread_local ExpandedDescWrites exp;
            expand_desc_template(*tpl_rec, VK_NULL_HANDLE, info->pData, exp);
            record_push_desc_writes(rec, tpl_rec->bind_point, info->layout, info->set,
                                    (uint32_t)exp.writes.size(), exp.writes.data());
        }
    }
    REC_END()
    dd->CmdPushDescriptorSetWithTemplate2KHR(cb, info);
}
#endif

static VKAPI_ATTR void VKAPI_CALL hk_CmdExecuteCommands(VkCommandBuffer cb, uint32_t cnt, const VkCommandBuffer* scbs) {
    REC_BEGIN(cb)
    if (cnt && scbs) {
        SmSecCmd c{}; c.type = SmSecCmd::EXEC_CMDS; c.u[0] = cnt;
        for (uint32_t k = 0; k < cnt; ++k) append_u64(c.blob, (uint64_t)(uintptr_t)scbs[k]);
        rec->has_exec_cmds = true;
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdExecuteCommands(cb, cnt, scbs);
}

// Query Commands
static VKAPI_ATTR void VKAPI_CALL hk_CmdResetQueryPool(VkCommandBuffer cb, VkQueryPool qp, uint32_t fq, uint32_t qc) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::RESET_QPOOL; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = fq; c.u[1] = qc; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdResetQueryPool(cb, qp, fq, qc);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdBeginQuery(VkCommandBuffer cb, VkQueryPool qp, uint32_t q, VkQueryControlFlags fl) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::BEGIN_Q; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = q; c.u[1] = (uint32_t)fl; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdBeginQuery(cb, qp, q, fl);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdEndQuery(VkCommandBuffer cb, VkQueryPool qp, uint32_t q) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::END_Q; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = q; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdEndQuery(cb, qp, q);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdBeginQueryIndexedEXT(VkCommandBuffer cb, VkQueryPool qp, uint32_t q, VkQueryControlFlags fl, uint32_t idx) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::BEGIN_Q_IDX; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = q; c.u[1] = (uint32_t)fl; c.u[2] = idx; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdBeginQueryIndexedEXT(cb, qp, q, fl, idx);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdEndQueryIndexedEXT(VkCommandBuffer cb, VkQueryPool qp, uint32_t q, uint32_t idx) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::END_Q_IDX; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = q; c.u[1] = idx; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdEndQueryIndexedEXT(cb, qp, q, idx);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdCopyQueryPoolResults(
    VkCommandBuffer cb, VkQueryPool qp, uint32_t fq, uint32_t qc, VkBuffer dst, VkDeviceSize doff, VkDeviceSize stride, VkQueryResultFlags fl) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::COPY_QPOOL_RES;
    c.h[0] = (uint64_t)(uintptr_t)qp; c.h[1] = (uint64_t)(uintptr_t)dst;
    c.off[0] = doff; c.off[1] = stride; c.u[0] = fq; c.u[1] = qc; c.u[2] = (uint32_t)fl;
    rec->cmds.push_back(std::move(c));
    REC_END()
    dd->CmdCopyQueryPoolResults(cb, qp, fq, qc, dst, doff, stride, fl);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdWriteTimestamp(VkCommandBuffer cb, VkPipelineStageFlagBits st, VkQueryPool qp, uint32_t q) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::WRITE_TS; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = (uint32_t)st; c.u[1] = q; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdWriteTimestamp(cb, st, qp, q);
}
static void do_WriteTS2(PFN_vkCmdWriteTimestamp2 fn, VkCommandBuffer cb, VkPipelineStageFlags2 st, VkQueryPool qp, uint32_t q) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::WRITE_TS2; c.h[0] = (uint64_t)(uintptr_t)qp; c.off[0] = (uint64_t)st; c.u[0] = q; rec->cmds.push_back(std::move(c)); REC_END()
    fn(cb, st, qp, q);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdWriteTimestamp2(VkCommandBuffer cb, VkPipelineStageFlags2 st, VkQueryPool qp, uint32_t q) { do_WriteTS2(get_dev(cb)->CmdWriteTimestamp2, cb, st, qp, q); }
static VKAPI_ATTR void VKAPI_CALL hk_CmdWriteTimestamp2KHR(VkCommandBuffer cb, VkPipelineStageFlags2 st, VkQueryPool qp, uint32_t q) { do_WriteTS2(get_dev(cb)->CmdWriteTimestamp2KHR, cb, st, qp, q); }

// Ray Tracing & Micromap Commands
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
static void serialize_as_build_geom(std::vector<uint8_t>& blob, const VkAccelerationStructureBuildGeometryInfoKHR& bi) {
    append_u32(blob, (uint32_t)bi.type);
    append_u32(blob, (uint32_t)bi.flags);
    append_u32(blob, (uint32_t)bi.mode);
    append_u64(blob, (uint64_t)(uintptr_t)bi.srcAccelerationStructure);
    append_u64(blob, (uint64_t)(uintptr_t)bi.dstAccelerationStructure);
    append_u64(blob, bi.scratchData.deviceAddress);
    append_u32(blob, bi.geometryCount);
    for (uint32_t g = 0; g < bi.geometryCount; ++g) {
        const VkAccelerationStructureGeometryKHR& gm = bi.pGeometries ? bi.pGeometries[g] : *bi.ppGeometries[g];
        append_u32(blob, (uint32_t)gm.geometryType);
        append_u32(blob, (uint32_t)gm.flags);
        if (gm.geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
            const auto& t = gm.geometry.triangles;
            append_u32(blob, (uint32_t)t.vertexFormat);
            append_u64(blob, t.vertexData.deviceAddress);
            append_u64(blob, t.vertexStride);
            append_u32(blob, t.maxVertex);
            append_u32(blob, (uint32_t)t.indexType);
            append_u64(blob, t.indexData.deviceAddress);
            append_u64(blob, t.transformData.deviceAddress);
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
            const VkAccelerationStructureTrianglesOpacityMicromapEXT* omm = nullptr;
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(t.pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT) {
                    omm = reinterpret_cast<const VkAccelerationStructureTrianglesOpacityMicromapEXT*>(n);
                    break;
                }
            }
            if (omm) {
                append_u8(blob, 1u);
                append_u64(blob, (uint64_t)(uintptr_t)omm->micromap);
                append_u32(blob, (uint32_t)omm->indexType);
                append_u64(blob, omm->indexBuffer.deviceAddress);
                append_u64(blob, omm->indexStride);
                append_u32(blob, omm->baseTriangle);
            } else {
                append_u8(blob, 0u);
            }
#else
            append_u8(blob, 0u);
#endif
        } else if (gm.geometryType == VK_GEOMETRY_TYPE_AABBS_KHR) {
            const auto& a = gm.geometry.aabbs;
            append_u64(blob, a.data.deviceAddress);
            append_u64(blob, a.stride);
        } else if (gm.geometryType == VK_GEOMETRY_TYPE_INSTANCES_KHR) {
            const auto& in = gm.geometry.instances;
            append_u32(blob, in.arrayOfPointers ? 1u : 0u);
            append_u64(blob, in.data.deviceAddress);
        }
    }
}

static VKAPI_ATTR void VKAPI_CALL hk_CmdBuildAccelerationStructuresKHR(
    VkCommandBuffer cb, uint32_t infoCount, const VkAccelerationStructureBuildGeometryInfoKHR* pInfos,
    const VkAccelerationStructureBuildRangeInfoKHR* const* ppBuildRangeInfos) {
    REC_BEGIN(cb)
    if (infoCount && pInfos && ppBuildRangeInfos) {
        SmSecCmd c{}; c.type = SmSecCmd::BUILD_AS; c.u[0] = infoCount;
        for (uint32_t i = 0; i < infoCount; ++i) {
            serialize_as_build_geom(c.blob, pInfos[i]);
            if (pInfos[i].geometryCount && ppBuildRangeInfos[i])
                append_bytes(c.blob, ppBuildRangeInfos[i], pInfos[i].geometryCount * sizeof(VkAccelerationStructureBuildRangeInfoKHR));
        }
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdBuildAccelerationStructuresKHR(cb, infoCount, pInfos, ppBuildRangeInfos);
}

static VKAPI_ATTR void VKAPI_CALL hk_CmdBuildAccelerationStructuresIndirectKHR(
    VkCommandBuffer cb, uint32_t infoCount, const VkAccelerationStructureBuildGeometryInfoKHR* pInfos,
    const VkDeviceAddress* pIndAddrs, const uint32_t* pIndStrides, const uint32_t* const* ppMaxPrims) {
    REC_BEGIN(cb)
    if (infoCount && pInfos && pIndAddrs && pIndStrides && ppMaxPrims) {
        SmSecCmd c{}; c.type = SmSecCmd::BUILD_AS_IND; c.u[0] = infoCount;
        for (uint32_t i = 0; i < infoCount; ++i) {
            serialize_as_build_geom(c.blob, pInfos[i]);
            append_u64(c.blob, pIndAddrs[i]);
            append_u32(c.blob, pIndStrides[i]);
            if (pInfos[i].geometryCount && ppMaxPrims[i])
                append_bytes(c.blob, ppMaxPrims[i], pInfos[i].geometryCount * sizeof(uint32_t));
        }
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdBuildAccelerationStructuresIndirectKHR(cb, infoCount, pInfos, pIndAddrs, pIndStrides, ppMaxPrims);
}

static VKAPI_ATTR void VKAPI_CALL hk_CmdCopyAccelerationStructureKHR(VkCommandBuffer cb, const VkCopyAccelerationStructureInfoKHR* info) {
    REC_BEGIN(cb)
    if (info) {
        SmSecCmd c{}; c.type = SmSecCmd::COPY_AS;
        c.h[0] = (uint64_t)(uintptr_t)info->src; c.h[1] = (uint64_t)(uintptr_t)info->dst; c.u[0] = (uint32_t)info->mode;
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdCopyAccelerationStructureKHR(cb, info);
}

static VKAPI_ATTR void VKAPI_CALL hk_CmdWriteAccelerationStructuresPropertiesKHR(
    VkCommandBuffer cb, uint32_t cnt, const VkAccelerationStructureKHR* pAS, VkQueryType qt, VkQueryPool qp, uint32_t fq) {
    REC_BEGIN(cb)
    if (cnt && pAS) {
        SmSecCmd c{}; c.type = SmSecCmd::WRITE_AS_PROPS;
        c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = cnt; c.u[1] = (uint32_t)qt; c.u[2] = fq;
        for (uint32_t i = 0; i < cnt; ++i) append_u64(c.blob, (uint64_t)(uintptr_t)pAS[i]);
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdWriteAccelerationStructuresPropertiesKHR(cb, cnt, pAS, qt, qp, fq);
}
#endif

#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
static VKAPI_ATTR void VKAPI_CALL hk_CmdTraceRaysKHR(
    VkCommandBuffer cb, const VkStridedDeviceAddressRegionKHR* rgen, const VkStridedDeviceAddressRegionKHR* miss,
    const VkStridedDeviceAddressRegionKHR* hit, const VkStridedDeviceAddressRegionKHR* call, uint32_t w, uint32_t h, uint32_t d) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::TRACE_RAYS; c.u[0] = w; c.u[1] = h; c.u[2] = d;
    VkStridedDeviceAddressRegionKHR zero{};
    append_bytes(c.blob, rgen ? rgen : &zero, sizeof(zero));
    append_bytes(c.blob, miss ? miss : &zero, sizeof(zero));
    append_bytes(c.blob, hit  ? hit  : &zero, sizeof(zero));
    append_bytes(c.blob, call ? call : &zero, sizeof(zero));
    rec->cmds.push_back(std::move(c));
    REC_END()
    dd->CmdTraceRaysKHR(cb, rgen, miss, hit, call, w, h, d);
}
static VKAPI_ATTR void VKAPI_CALL hk_CmdTraceRaysIndirectKHR(
    VkCommandBuffer cb, const VkStridedDeviceAddressRegionKHR* rgen, const VkStridedDeviceAddressRegionKHR* miss,
    const VkStridedDeviceAddressRegionKHR* hit, const VkStridedDeviceAddressRegionKHR* call, VkDeviceAddress ind) {
    REC_BEGIN(cb)
    SmSecCmd c{}; c.type = SmSecCmd::TRACE_RAYS_IND; c.off[0] = ind;
    VkStridedDeviceAddressRegionKHR zero{};
    append_bytes(c.blob, rgen ? rgen : &zero, sizeof(zero));
    append_bytes(c.blob, miss ? miss : &zero, sizeof(zero));
    append_bytes(c.blob, hit  ? hit  : &zero, sizeof(zero));
    append_bytes(c.blob, call ? call : &zero, sizeof(zero));
    rec->cmds.push_back(std::move(c));
    REC_END()
    dd->CmdTraceRaysIndirectKHR(cb, rgen, miss, hit, call, ind);
}
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
static VKAPI_ATTR void VKAPI_CALL hk_CmdTraceRaysIndirect2KHR(VkCommandBuffer cb, VkDeviceAddress ind) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::TRACE_RAYS_IND2; c.off[0] = ind; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdTraceRaysIndirect2KHR(cb, ind);
}
#endif
static VKAPI_ATTR void VKAPI_CALL hk_CmdSetRayTracingPipelineStackSizeKHR(VkCommandBuffer cb, uint32_t sz) {
    REC_BEGIN(cb) SmSecCmd c{}; c.type = SmSecCmd::SET_RT_STACK_SIZE; c.u[0] = sz; rec->cmds.push_back(std::move(c)); REC_END()
    dd->CmdSetRayTracingPipelineStackSizeKHR(cb, sz);
}
#endif

#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
static VKAPI_ATTR void VKAPI_CALL hk_CmdBuildMicromapsEXT(VkCommandBuffer cb, uint32_t cnt, const VkMicromapBuildInfoEXT* infos) {
    REC_BEGIN(cb)
    if (cnt && infos) {
        SmSecCmd c{}; c.type = SmSecCmd::BUILD_MICROMAP; c.u[0] = cnt;
        for (uint32_t i = 0; i < cnt; ++i) {
            const auto& m = infos[i];
            append_u32(c.blob, (uint32_t)m.type);
            append_u32(c.blob, (uint32_t)m.flags);
            append_u32(c.blob, (uint32_t)m.mode);
            append_u64(c.blob, (uint64_t)(uintptr_t)m.dstMicromap);
            append_u32(c.blob, m.usageCountsCount);
            if (m.usageCountsCount && m.pUsageCounts)
                append_bytes(c.blob, m.pUsageCounts, m.usageCountsCount * sizeof(VkMicromapUsageEXT));
            append_u64(c.blob, m.data.deviceAddress);
            append_u64(c.blob, m.scratchData.deviceAddress);
            append_u64(c.blob, m.triangleArray.deviceAddress);
            append_u64(c.blob, m.triangleArrayStride);
        }
        rec->cmds.push_back(std::move(c));
    }
    REC_END()
    dd->CmdBuildMicromapsEXT(cb, cnt, infos);
}
#endif

#undef REC_BEGIN
#undef REC_END

// =============================================================================
// Device & Instance Creation / Destruction
// =============================================================================
static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateDevice(
    VkPhysicalDevice pd, const VkDeviceCreateInfo* ci, const VkAllocationCallbacks* a, VkDevice* dev) {
    auto* ch = (VkLayerDeviceCreateInfo*)ci->pNext;
    while (ch && !(ch->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && ch->function == VK_LAYER_LINK_INFO))
        ch = (VkLayerDeviceCreateInfo*)ch->pNext;
    if (!ch) return VK_ERROR_INITIALIZATION_FAILED;
    auto gipa = ch->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    auto gdpa = ch->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    ch->u.pLayerInfo = ch->u.pLayerInfo->pNext;

    InstData* id = get_inst(pd);
    bool pd_has_bda_cr = false, pd_has_as_cr = false;
    if (id) {
        auto fn_f2 = id->GetPhysicalDeviceFeatures2 ? id->GetPhysicalDeviceFeatures2 : id->GetPhysicalDeviceFeatures2KHR;
        if (fn_f2) {
            VkPhysicalDeviceBufferDeviceAddressFeatures bdaf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES, nullptr};
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
            VkPhysicalDeviceAccelerationStructureFeaturesKHR asf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &bdaf};
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &asf};
#else
            VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &bdaf};
#endif
            fn_f2(pd, &f2);
            pd_has_bda_cr = (bdaf.bufferDeviceAddressCaptureReplay == VK_TRUE);
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
            pd_has_as_cr = (asf.accelerationStructureCaptureReplay == VK_TRUE);
#endif
        }
    }

    // Enable bufferDeviceAddressCaptureReplay & accelerationStructureCaptureReplay when BDA/AS is already requested by app!
    bool enabled_bda = false, enabled_bda_cr = false, enabled_as_cr = false;
    VkDeviceCreateInfo mod_ci = *ci;
    bool patched_v12 = false, patched_bda = false, patched_as = false;
    VkBool32* v12_cr_ptr = nullptr;
    VkBool32* bda_cr_ptr = nullptr;
    VkBool32* as_cr_ptr = nullptr;
    for (auto* n = reinterpret_cast<VkBaseOutStructure*>(const_cast<void*>(ci->pNext)); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
            auto* f = reinterpret_cast<VkPhysicalDeviceVulkan12Features*>(n);
            if (f->bufferDeviceAddress) {
                enabled_bda = true;
                if (f->bufferDeviceAddressCaptureReplay) enabled_bda_cr = true;
                else if (g_sm_calllog_enabled && pd_has_bda_cr) { f->bufferDeviceAddressCaptureReplay = VK_TRUE; v12_cr_ptr = &f->bufferDeviceAddressCaptureReplay; patched_v12 = true; enabled_bda_cr = true; }
            }
        } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES) {
            auto* f = reinterpret_cast<VkPhysicalDeviceBufferDeviceAddressFeatures*>(n);
            if (f->bufferDeviceAddress) {
                enabled_bda = true;
                if (f->bufferDeviceAddressCaptureReplay) enabled_bda_cr = true;
                else if (g_sm_calllog_enabled && pd_has_bda_cr) { f->bufferDeviceAddressCaptureReplay = VK_TRUE; bda_cr_ptr = &f->bufferDeviceAddressCaptureReplay; patched_bda = true; enabled_bda_cr = true; }
            }
        }
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR) {
            auto* f = reinterpret_cast<VkPhysicalDeviceAccelerationStructureFeaturesKHR*>(n);
            if (f->accelerationStructure) {
                if (f->accelerationStructureCaptureReplay) enabled_as_cr = true;
                else if (g_sm_calllog_enabled && pd_has_as_cr) { f->accelerationStructureCaptureReplay = VK_TRUE; as_cr_ptr = &f->accelerationStructureCaptureReplay; patched_as = true; enabled_as_cr = true; }
            }
        }
#endif
    }

    auto fn_CreateDevice = (PFN_vkCreateDevice)gipa(VK_NULL_HANDLE, "vkCreateDevice");
    VkResult r = fn_CreateDevice(pd, &mod_ci, a, dev);
    // Restore caller's feature flags if we patched them in-place
    if (patched_v12 && v12_cr_ptr) *v12_cr_ptr = VK_FALSE;
    if (patched_bda && bda_cr_ptr) *bda_cr_ptr = VK_FALSE;
    if (patched_as && as_cr_ptr) *as_cr_ptr = VK_FALSE;
    if (r != VK_SUCCESS && (patched_v12 || patched_bda || patched_as)) {
        enabled_bda_cr = false; enabled_as_cr = false;
        r = fn_CreateDevice(pd, ci, a, dev);
    }
    if (r != VK_SUCCESS) return r;

    auto* dd = new DevData();
    dd->device = *dev;
    dd->pd = pd;
    dd->gdpa = gdpa;
    dd->has_bda = enabled_bda;
    dd->has_bda_cr = enabled_bda_cr;
    if (id && id->has_app_info) {
        dd->has_app_info = true;
        dd->app_name = id->app_name; dd->app_ver = id->app_ver;
        dd->engine_name = id->engine_name; dd->engine_ver = id->engine_ver;
        dd->api_ver = id->api_ver;
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr,
            dd->app_name.empty() ? nullptr : dd->app_name.c_str(), dd->app_ver,
            dd->engine_name.empty() ? nullptr : dd->engine_name.c_str(), dd->engine_ver, dd->api_ver};
        sm_calllog_on_app_info(&ai);
    }
    dd->has_as_cr = enabled_as_cr;
    const char* sq_env = getenv("SMRAST_CALLLOG_SINGLE_QUEUE");
    bool is_sq = (sq_env && atoi(sq_env) != 0);
    if (const char* mq_env = getenv("SMRAST_CALLLOG_MQ"); mq_env && *mq_env) {
        dd->mq_mode = (atoi(mq_env) != 0);
    } else {
        dd->mq_mode = !is_sq;
    }
    if (const char* ls = getenv("SMRAST_CALLLOG_LOCKSTEP"); ls && *ls) {
        int lv = atoi(ls);
        dd->lockstep = (lv != 0);
        dd->lockstep_submit = (lv >= 2);
    } else if (!dd->mq_mode) {
        if (const char* vf = getenv("SMRAST_VIRTUAL_FPS"); vf && atoi(vf) > 0) dd->lockstep = true;
    }
    if (const char* hw = getenv("SMRAST_CALLLOG_HOST_WAIT"); hw && *hw) dd->record_host_wait = (atoi(hw) != 0);
    if (const char* pf = getenv("SMRAST_CALLLOG_PROFILE"); pf && atoi(pf) != 0) dd->profile_cap = true;
    if (const char* hwsi = getenv("SMRAST_CALLLOG_HEADLESS_WSI"); hwsi && atoi(hwsi) != 0) dd->headless_wsi = true;
    if (const char* ld = getenv("SMRAST_CALLLOG_LIVE_DUMP"); ld && *ld) dd->want_live_dump = true;
    if (const char* lds = getenv("SMRAST_CALLLOG_LIVE_DUMP_SYNC"); lds && atoi(lds) != 0) dd->live_dump_sync = true;
    if (ci->queueCreateInfoCount > 0 && ci->pQueueCreateInfos) dd->graphics_qfam = ci->pQueueCreateInfos[0].queueFamilyIndex;

    if (id && id->GetPhysicalDeviceQueueFamilyProperties) {
        uint32_t qfc = 0;
        id->GetPhysicalDeviceQueueFamilyProperties(pd, &qfc, nullptr);
        if (qfc > 0) {
            std::vector<VkQueueFamilyProperties> qfps(qfc);
            id->GetPhysicalDeviceQueueFamilyProperties(pd, &qfc, qfps.data());
            for (uint32_t qi = 0; qi < qfc; ++qi) {
                VkQueueFlags fl = qfps[qi].queueFlags;
                uint8_t slot = 0u;
                if (fl & VK_QUEUE_GRAPHICS_BIT) slot = 0u;
                else if (fl & VK_QUEUE_COMPUTE_BIT) slot = 2u;
                else if (fl & VK_QUEUE_TRANSFER_BIT) slot = 1u;
                dd->qfam_to_slot[qi] = slot;
                dd->qfam_flags[qi] = fl;
            }
        }
    }
    if (id && id->GetPhysicalDeviceMemoryProperties) {
        id->GetPhysicalDeviceMemoryProperties(pd, &dd->mem_props);
    }
    if (id && id->GetPhysicalDeviceProperties && g_sm_calllog_enabled) {
        VkPhysicalDeviceProperties props{};
        id->GetPhysicalDeviceProperties(pd, &props);
        fprintf(stderr, "[SmCallLog-Layer] Attached device='%s' bda=%d bda_cr=%d as_cr=%d mq=%d sq=%d lockstep=%d/%d live_dump=%d headless_wsi=%d\n",
                props.deviceName, (int)dd->has_bda, (int)dd->has_bda_cr, (int)dd->has_as_cr,
                (int)dd->mq_mode, (int)is_sq, (int)dd->lockstep, (int)dd->lockstep_submit, (int)dd->want_live_dump, (int)dd->headless_wsi);
    }

    #define LD(n) dd->n = (PFN_vk##n)gdpa(*dev, "vk" #n)
    LD(DestroyDevice); LD(GetDeviceQueue); LD(GetDeviceQueue2); LD(QueueWaitIdle); LD(DeviceWaitIdle);
    LD(AllocateMemory); LD(FreeMemory); LD(MapMemory); LD(UnmapMemory);
#ifdef VK_KHR_MAP_MEMORY_2_EXTENSION_NAME
    LD(MapMemory2KHR); LD(UnmapMemory2KHR);
#endif
    LD(GetDeviceMemoryOpaqueCaptureAddress); LD(GetDeviceMemoryOpaqueCaptureAddressKHR);
    LD(CreateBuffer); LD(DestroyBuffer); LD(GetBufferMemoryRequirements);
    LD(BindBufferMemory); LD(BindBufferMemory2); LD(BindBufferMemory2KHR);
    LD(GetBufferDeviceAddress); LD(GetBufferDeviceAddressKHR); LD(GetBufferDeviceAddressEXT);
    LD(GetBufferOpaqueCaptureAddress); LD(GetBufferOpaqueCaptureAddressKHR);
    LD(QueueBindSparse);
    LD(CreateImage); LD(DestroyImage); LD(GetImageMemoryRequirements); LD(BindImageMemory); LD(BindImageMemory2); LD(BindImageMemory2KHR);
    LD(CreateImageView); LD(DestroyImageView); LD(CreateBufferView); LD(DestroyBufferView);
    LD(CreateSampler); LD(DestroySampler); LD(CreateShaderModule); LD(DestroyShaderModule);
    LD(CreateDescriptorSetLayout); LD(DestroyDescriptorSetLayout);
    LD(CreatePipelineLayout); LD(DestroyPipelineLayout);
    LD(CreateRenderPass); LD(CreateRenderPass2); LD(CreateRenderPass2KHR); LD(DestroyRenderPass);
    LD(CreateFramebuffer); LD(DestroyFramebuffer);
    LD(CreateGraphicsPipelines); LD(CreateComputePipelines); LD(DestroyPipeline);
    LD(AllocateDescriptorSets); LD(UpdateDescriptorSets);
    LD(CreateDescriptorUpdateTemplate); LD(CreateDescriptorUpdateTemplateKHR);
    LD(DestroyDescriptorUpdateTemplate); LD(DestroyDescriptorUpdateTemplateKHR);
    LD(UpdateDescriptorSetWithTemplate); LD(UpdateDescriptorSetWithTemplateKHR);
    LD(CreateQueryPool); LD(DestroyQueryPool); LD(ResetQueryPool); LD(ResetQueryPoolEXT);
    LD(CreateSwapchainKHR); LD(DestroySwapchainKHR); LD(GetSwapchainImagesKHR);
    LD(AcquireNextImageKHR); LD(AcquireNextImage2KHR); LD(QueuePresentKHR);
#ifdef VK_KHR_present_wait
    LD(WaitForPresentKHR);
#endif
#ifdef VK_EXT_swapchain_maintenance1
    LD(ReleaseSwapchainImagesEXT);
#endif
#ifdef VK_KHR_shared_presentable_image
    LD(GetSwapchainStatusKHR);
#endif
#ifdef VK_NV_low_latency2
    LD(SetLatencySleepModeNV); LD(LatencySleepNV); LD(SetLatencyMarkerNV); LD(GetLatencyTimingsNV);
#endif
#ifdef VK_EXT_hdr_metadata
    LD(SetHdrMetadataEXT);
#endif
#ifdef VK_GOOGLE_display_timing
    LD(GetRefreshCycleDurationGOOGLE); LD(GetPastPresentationTimingGOOGLE);
#endif
#ifdef VK_EXT_debug_utils
    LD(SetDebugUtilsObjectNameEXT); LD(SetDebugUtilsObjectTagEXT);
#endif
    LD(CreateCommandPool); LD(DestroyCommandPool); LD(ResetCommandPool);
    LD(AllocateCommandBuffers); LD(FreeCommandBuffers); LD(ResetCommandBuffer);
    LD(BeginCommandBuffer); LD(EndCommandBuffer);
    LD(CreateFence); LD(DestroyFence); LD(ResetFences); LD(WaitForFences);
    LD(QueueSubmit); LD(QueueSubmit2); LD(QueueSubmit2KHR);
    LD(SignalSemaphore); LD(SignalSemaphoreKHR); LD(WaitSemaphores); LD(WaitSemaphoresKHR); LD(CreateSemaphore); LD(DestroySemaphore);

    LD(CmdBindPipeline); LD(CmdBindDescriptorSets); LD(CmdPushConstants);
#ifdef VK_KHR_MAINTENANCE_6_EXTENSION_NAME
    LD(CmdBindDescriptorSets2KHR); LD(CmdPushConstants2KHR);
    LD(CmdPushDescriptorSet2KHR); LD(CmdPushDescriptorSetWithTemplate2KHR);
#endif
    LD(CmdSetViewport); LD(CmdSetViewportWithCount); LD(CmdSetViewportWithCountEXT);
    LD(CmdSetScissor); LD(CmdSetScissorWithCount); LD(CmdSetScissorWithCountEXT);
    LD(CmdSetCullMode); LD(CmdSetCullModeEXT); LD(CmdSetFrontFace); LD(CmdSetFrontFaceEXT);
    LD(CmdSetPrimitiveTopology); LD(CmdSetPrimitiveTopologyEXT);
    LD(CmdSetDepthTestEnable); LD(CmdSetDepthTestEnableEXT);
    LD(CmdSetDepthWriteEnable); LD(CmdSetDepthWriteEnableEXT);
    LD(CmdSetDepthCompareOp); LD(CmdSetDepthCompareOpEXT);
    LD(CmdSetDepthBoundsTestEnable); LD(CmdSetDepthBoundsTestEnableEXT); LD(CmdSetDepthBounds);
    LD(CmdSetStencilTestEnable); LD(CmdSetStencilTestEnableEXT);
    LD(CmdSetStencilOp); LD(CmdSetStencilOpEXT);
    LD(CmdSetStencilReference); LD(CmdSetStencilCompareMask); LD(CmdSetStencilWriteMask);
    LD(CmdSetDepthBiasEnable); LD(CmdSetDepthBiasEnableEXT); LD(CmdSetDepthBias); LD(CmdSetDepthBias2EXT);
    LD(CmdSetRasterizerDiscardEnable); LD(CmdSetRasterizerDiscardEnableEXT);
    LD(CmdSetPrimitiveRestartEnable); LD(CmdSetPrimitiveRestartEnableEXT);
    LD(CmdSetLineWidth); LD(CmdSetLineStippleEXT); LD(CmdSetBlendConstants);
    LD(CmdSetColorWriteEnableEXT); LD(CmdSetDiscardRectangleEXT); LD(CmdSetDiscardRectangleEnableEXT); LD(CmdSetDiscardRectangleModeEXT);
    LD(CmdSetVertexInputEXT); LD(CmdSetSampleLocationsEXT); LD(CmdSetSampleLocationsEnableEXT);
    LD(CmdSetPatchControlPointsEXT);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
    LD(CmdSetRasterizationSamplesEXT);
#endif
    LD(CmdSetFragmentShadingRateKHR);
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
    LD(CmdSetRenderingAttachmentLocationsKHR); LD(CmdSetRenderingInputAttachmentIndicesKHR);
#endif
    LD(CmdBindVertexBuffers); LD(CmdBindVertexBuffers2); LD(CmdBindVertexBuffers2EXT);
    LD(CmdBindIndexBuffer);
#ifdef VK_KHR_MAINTENANCE_5_EXTENSION_NAME
    LD(CmdBindIndexBuffer2KHR);
#endif
    LD(CmdDraw); LD(CmdDrawIndexed); LD(CmdDrawIndirect); LD(CmdDrawIndexedIndirect);
    LD(CmdDrawIndirectCount); LD(CmdDrawIndirectCountKHR);
    LD(CmdDrawIndexedIndirectCount); LD(CmdDrawIndexedIndirectCountKHR);
    LD(CmdDrawMeshTasksEXT); LD(CmdDrawMeshTasksIndirectEXT); LD(CmdDrawMeshTasksIndirectCountEXT);
    LD(CmdBeginConditionalRenderingEXT); LD(CmdEndConditionalRenderingEXT);
    LD(CmdDispatch); LD(CmdDispatchIndirect);
    LD(CmdBeginRenderPass); LD(CmdBeginRenderPass2); LD(CmdBeginRenderPass2KHR);
    LD(CmdEndRenderPass); LD(CmdEndRenderPass2); LD(CmdEndRenderPass2KHR);
    LD(CmdBeginRendering); LD(CmdBeginRenderingKHR); LD(CmdEndRendering); LD(CmdEndRenderingKHR);
    LD(CmdCopyBuffer); LD(CmdCopyBuffer2); LD(CmdCopyBuffer2KHR);
    LD(CmdCopyBufferToImage); LD(CmdCopyBufferToImage2); LD(CmdCopyBufferToImage2KHR);
    LD(CmdCopyImageToBuffer); LD(CmdCopyImageToBuffer2); LD(CmdCopyImageToBuffer2KHR);
    LD(CmdFillBuffer); LD(CmdUpdateBuffer);
    LD(CmdClearAttachments); LD(CmdClearColorImage); LD(CmdClearDepthStencilImage);
    LD(CmdBlitImage); LD(CmdBlitImage2); LD(CmdBlitImage2KHR);
    LD(CmdCopyImage); LD(CmdCopyImage2); LD(CmdCopyImage2KHR);
    LD(CmdResolveImage); LD(CmdResolveImage2); LD(CmdResolveImage2KHR);
    LD(CmdPipelineBarrier); LD(CmdPipelineBarrier2); LD(CmdPipelineBarrier2KHR);
    LD(CmdWaitEvents); LD(CmdWaitEvents2); LD(CmdWaitEvents2KHR);
    LD(CmdPushDescriptorSetKHR); LD(CmdPushDescriptorSetWithTemplateKHR); LD(CmdExecuteCommands);

    LD(CmdResetQueryPool); LD(CmdBeginQuery); LD(CmdEndQuery);
    LD(CmdBeginQueryIndexedEXT); LD(CmdEndQueryIndexedEXT);
    LD(CmdCopyQueryPoolResults); LD(CmdWriteTimestamp); LD(CmdWriteTimestamp2); LD(CmdWriteTimestamp2KHR);

#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    LD(CreateAccelerationStructureKHR); LD(DestroyAccelerationStructureKHR);
    LD(GetAccelerationStructureDeviceAddressKHR);
    LD(CmdBuildAccelerationStructuresKHR); LD(CmdBuildAccelerationStructuresIndirectKHR);
    LD(CmdCopyAccelerationStructureKHR); LD(CmdWriteAccelerationStructuresPropertiesKHR);
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
    LD(CreateRayTracingPipelinesKHR); LD(GetRayTracingShaderGroupHandlesKHR);
    LD(CmdTraceRaysKHR); LD(CmdTraceRaysIndirectKHR);
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
    LD(CmdTraceRaysIndirect2KHR);
#endif
    LD(CmdSetRayTracingPipelineStackSizeKHR);
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
    LD(CreateMicromapEXT); LD(DestroyMicromapEXT); LD(CmdBuildMicromapsEXT);
#endif
    #undef LD

    {
        std::unique_lock<std::shared_mutex> lk(g_tbl_mtx);
        void* dk = dkey(*dev);
        g_dev_map[dk] = dd;
        if (g_dev_map.size() == 1u) {
            g_fast_dev_ptr.store(dd, std::memory_order_release);
            g_fast_dev_key.store(dk, std::memory_order_release);
        } else {
            g_fast_dev_key.store(nullptr, std::memory_order_release);
            g_fast_dev_ptr.store(nullptr, std::memory_order_release);
        }
    }
    return r;
}

static VKAPI_ATTR void VKAPI_CALL hk_DestroyDevice(VkDevice d, const VkAllocationCallbacks* a) {
    DevData* dd = nullptr;
    {
        std::unique_lock<std::shared_mutex> lk(g_tbl_mtx);
        g_fast_dev_key.store(nullptr, std::memory_order_seq_cst);
        g_fast_dev_ptr.store(nullptr, std::memory_order_seq_cst);
        auto it = g_dev_map.find(dkey(d));
        if (it != g_dev_map.end()) { dd = it->second; g_dev_map.erase(it); }
        if (g_dev_map.size() == 1u) {
            auto only = g_dev_map.begin();
            g_fast_dev_ptr.store(only->second, std::memory_order_release);
            g_fast_dev_key.store(only->first, std::memory_order_release);
        }
    }
    if (dd) {
        dd->cb_epoch.fetch_add(1u, std::memory_order_seq_cst);
        // Do NOT call sm_calllog_shutdown() here: DX12/vkd3d-proton creates & destroys temporary probe VkDevices
        // before creating the real game VkDevice! CallLogState::~CallLogState() flushes cleanly at process exit.
        stop_and_destroy_live_dumps(dd, d);
        for (auto& kv : dd->swapchains) {
            if (kv.second.is_virtual) destroy_virtual_swapchain_resources(dd, d, kv.first, kv.second);
        }
        dd->swapchains.clear();
        for (auto& kv : dd->cb_map) delete kv.second;
        dd->cb_map.clear();
        dd->DestroyDevice(d, a);
        delete dd;
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_EnumerateDeviceExtensionProperties(
    VkPhysicalDevice pd, const char* pLayerName, uint32_t* pPropertyCount, VkExtensionProperties* pProperties) {
    InstData* id = get_inst(pd);
    if (!id || !id->EnumerateDeviceExtensionProperties) return VK_ERROR_INITIALIZATION_FAILED;
    if (pLayerName != nullptr || !g_sm_calllog_enabled) {
        return id->EnumerateDeviceExtensionProperties(pd, pLayerName, pPropertyCount, pProperties);
    }
    uint32_t raw_cnt = 0;
    VkResult r = id->EnumerateDeviceExtensionProperties(pd, nullptr, &raw_cnt, nullptr);
    if (r != VK_SUCCESS) return r;
    std::vector<VkExtensionProperties> raw(raw_cnt);
    if (raw_cnt > 0) {
        r = id->EnumerateDeviceExtensionProperties(pd, nullptr, &raw_cnt, raw.data());
        if (r != VK_SUCCESS && r != VK_INCOMPLETE) return r;
        raw.resize(raw_cnt);
    }
    std::vector<VkExtensionProperties> filtered;
    filtered.reserve(raw.size());
    for (const auto& ep : raw) {
        if (!is_opaque_nonportable_ext(ep.extensionName)) filtered.push_back(ep);
    }
    if (!pProperties) {
        *pPropertyCount = (uint32_t)filtered.size();
        return VK_SUCCESS;
    }
    uint32_t to_copy = std::min<uint32_t>(*pPropertyCount, (uint32_t)filtered.size());
    if (to_copy > 0) std::memcpy(pProperties, filtered.data(), to_copy * sizeof(VkExtensionProperties));
    *pPropertyCount = to_copy;
    return (to_copy < filtered.size()) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateInstance(
    const VkInstanceCreateInfo* ci, const VkAllocationCallbacks* a, VkInstance* inst) {
    // Signal downstream libvulkan_smrast.so NOT to double-record!
    setenv("SMRAST_CALLLOG_LAYER_ACTIVE", "1", 1);
    sm_calllog_set_standalone_layer(true);
    sm_calllog_init_env();

    auto* ch = (VkLayerInstanceCreateInfo*)ci->pNext;
    while (ch && !(ch->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && ch->function == VK_LAYER_LINK_INFO))
        ch = (VkLayerInstanceCreateInfo*)ch->pNext;
    if (!ch) return VK_ERROR_INITIALIZATION_FAILED;
    auto gipa = ch->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    ch->u.pLayerInfo = ch->u.pLayerInfo->pNext;
    VkResult r = ((PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance"))(ci, a, inst);
    if (r != VK_SUCCESS) return r;

    auto* id = new InstData();
    id->inst = *inst;
    id->gipa = gipa;
    id->DestroyInstance = (PFN_vkDestroyInstance)gipa(*inst, "vkDestroyInstance");
    id->GetPhysicalDeviceMemoryProperties = (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(*inst, "vkGetPhysicalDeviceMemoryProperties");
    id->GetPhysicalDeviceFeatures2 = (PFN_vkGetPhysicalDeviceFeatures2)gipa(*inst, "vkGetPhysicalDeviceFeatures2");
    id->GetPhysicalDeviceFeatures2KHR = (PFN_vkGetPhysicalDeviceFeatures2KHR)gipa(*inst, "vkGetPhysicalDeviceFeatures2KHR");
    id->GetPhysicalDeviceProperties = (PFN_vkGetPhysicalDeviceProperties)gipa(*inst, "vkGetPhysicalDeviceProperties");
    id->GetPhysicalDeviceQueueFamilyProperties = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)gipa(*inst, "vkGetPhysicalDeviceQueueFamilyProperties");
    id->GetPhysicalDeviceQueueFamilyProperties2 = (PFN_vkGetPhysicalDeviceQueueFamilyProperties2)gipa(*inst, "vkGetPhysicalDeviceQueueFamilyProperties2");
    id->GetPhysicalDeviceQueueFamilyProperties2KHR = (PFN_vkGetPhysicalDeviceQueueFamilyProperties2KHR)gipa(*inst, "vkGetPhysicalDeviceQueueFamilyProperties2KHR");
    id->EnumerateDeviceExtensionProperties = (PFN_vkEnumerateDeviceExtensionProperties)gipa(*inst, "vkEnumerateDeviceExtensionProperties");
    id->GetPhysicalDeviceSurfaceSupportKHR = (PFN_vkGetPhysicalDeviceSurfaceSupportKHR)gipa(*inst, "vkGetPhysicalDeviceSurfaceSupportKHR");
    id->GetPhysicalDeviceSurfaceCapabilitiesKHR = (PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR)gipa(*inst, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    id->GetPhysicalDeviceSurfaceCapabilities2KHR = (PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR)gipa(*inst, "vkGetPhysicalDeviceSurfaceCapabilities2KHR");
    id->GetPhysicalDeviceSurfaceFormatsKHR = (PFN_vkGetPhysicalDeviceSurfaceFormatsKHR)gipa(*inst, "vkGetPhysicalDeviceSurfaceFormatsKHR");
    id->GetPhysicalDeviceSurfaceFormats2KHR = (PFN_vkGetPhysicalDeviceSurfaceFormats2KHR)gipa(*inst, "vkGetPhysicalDeviceSurfaceFormats2KHR");
    id->GetPhysicalDeviceSurfacePresentModesKHR = (PFN_vkGetPhysicalDeviceSurfacePresentModesKHR)gipa(*inst, "vkGetPhysicalDeviceSurfacePresentModesKHR");
    if (const char* hwsi = getenv("SMRAST_CALLLOG_HEADLESS_WSI"); hwsi && atoi(hwsi) != 0) id->headless_wsi = true;
    if (ci && ci->pApplicationInfo) {
        id->has_app_info = true;
        if (ci->pApplicationInfo->pApplicationName) id->app_name = ci->pApplicationInfo->pApplicationName;
        id->app_ver = ci->pApplicationInfo->applicationVersion;
        if (ci->pApplicationInfo->pEngineName) id->engine_name = ci->pApplicationInfo->pEngineName;
        id->engine_ver = ci->pApplicationInfo->engineVersion;
        id->api_ver = ci->pApplicationInfo->apiVersion;
    }
    {
        std::unique_lock<std::shared_mutex> lk(g_tbl_mtx);
        g_inst_map[dkey(*inst)] = id;
    }
    return r;
}

static VKAPI_ATTR void VKAPI_CALL hk_DestroyInstance(VkInstance inst, const VkAllocationCallbacks* a) {
    InstData* id = nullptr;
    {
        std::unique_lock<std::shared_mutex> lk(g_tbl_mtx);
        auto it = g_inst_map.find(dkey(inst));
        if (it != g_inst_map.end()) { id = it->second; g_inst_map.erase(it); }
    }
    if (id) {
        if (id->DestroyInstance) id->DestroyInstance(inst, a);
        delete id;
    }
}

static bool want_single_queue() {
    const char* sq = getenv("SMRAST_CALLLOG_SINGLE_QUEUE");
    return (sq && atoi(sq) != 0);
}
static bool want_headless_wsi_inst(InstData* id) {
    if (id && id->headless_wsi) return true;
    const char* hwsi = getenv("SMRAST_CALLLOG_HEADLESS_WSI");
    return (hwsi && atoi(hwsi) != 0);
}
static void fill_virtual_surface_caps(VkSurfaceCapabilitiesKHR* c) {
    memset(c, 0, sizeof(*c));
    c->minImageCount = 2u;
    c->maxImageCount = 8u;
    c->currentExtent = {0xFFFFFFFFu, 0xFFFFFFFFu};
    c->minImageExtent = {1u, 1u};
    c->maxImageExtent = {16384u, 16384u};
    c->maxImageArrayLayers = 1u;
    c->supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    c->currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    c->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    c->supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                             VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_GetPhysicalDeviceSurfaceSupportKHR(
    VkPhysicalDevice pd, uint32_t qfi, VkSurfaceKHR surf, VkBool32* pSupported) {
    InstData* id = get_inst(pd);
    VkResult r = (id && id->GetPhysicalDeviceSurfaceSupportKHR)
        ? id->GetPhysicalDeviceSurfaceSupportKHR(pd, qfi, surf, pSupported) : VK_SUCCESS;
    if (want_headless_wsi_inst(id)) {
        if (pSupported) *pSupported = VK_TRUE;
        return VK_SUCCESS;
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_GetPhysicalDeviceSurfaceCapabilitiesKHR(
    VkPhysicalDevice pd, VkSurfaceKHR surf, VkSurfaceCapabilitiesKHR* pCaps) {
    InstData* id = get_inst(pd);
    VkResult r = (id && id->GetPhysicalDeviceSurfaceCapabilitiesKHR)
        ? id->GetPhysicalDeviceSurfaceCapabilitiesKHR(pd, surf, pCaps) : VK_ERROR_SURFACE_LOST_KHR;
    if (want_headless_wsi_inst(id) && pCaps && (r != VK_SUCCESS || pCaps->maxImageCount == 0u)) {
        fill_virtual_surface_caps(pCaps);
        return VK_SUCCESS;
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_GetPhysicalDeviceSurfaceCapabilities2KHR(
    VkPhysicalDevice pd, const VkPhysicalDeviceSurfaceInfo2KHR* pInfo, VkSurfaceCapabilities2KHR* pCaps) {
    InstData* id = get_inst(pd);
    VkResult r = (id && id->GetPhysicalDeviceSurfaceCapabilities2KHR)
        ? id->GetPhysicalDeviceSurfaceCapabilities2KHR(pd, pInfo, pCaps) : VK_ERROR_SURFACE_LOST_KHR;
    if (want_headless_wsi_inst(id) && pCaps && (r != VK_SUCCESS || pCaps->surfaceCapabilities.maxImageCount == 0u)) {
        fill_virtual_surface_caps(&pCaps->surfaceCapabilities);
        return VK_SUCCESS;
    }
    return r;
}
static const VkSurfaceFormatKHR kVirtualSurfFmts[] = {
    {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
    {VK_FORMAT_B8G8R8A8_SRGB,  VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
    {VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
    {VK_FORMAT_R8G8B8A8_SRGB,  VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
    {VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
    {VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
};
static VKAPI_ATTR VkResult VKAPI_CALL hk_GetPhysicalDeviceSurfaceFormatsKHR(
    VkPhysicalDevice pd, VkSurfaceKHR surf, uint32_t* pCnt, VkSurfaceFormatKHR* pFmts) {
    InstData* id = get_inst(pd);
    uint32_t in_cnt = pCnt ? *pCnt : 0u;
    VkResult r = (id && id->GetPhysicalDeviceSurfaceFormatsKHR)
        ? id->GetPhysicalDeviceSurfaceFormatsKHR(pd, surf, pCnt, pFmts) : VK_ERROR_SURFACE_LOST_KHR;
    if (want_headless_wsi_inst(id) && pCnt && (r != VK_SUCCESS || *pCnt == 0u)) {
        constexpr uint32_t kN = (uint32_t)(sizeof(kVirtualSurfFmts) / sizeof(kVirtualSurfFmts[0]));
        if (!pFmts) { *pCnt = kN; return VK_SUCCESS; }
        uint32_t n = std::min(in_cnt, kN);
        for (uint32_t i = 0; i < n; ++i) pFmts[i] = kVirtualSurfFmts[i];
        *pCnt = n;
        return (n < kN) ? VK_INCOMPLETE : VK_SUCCESS;
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_GetPhysicalDeviceSurfaceFormats2KHR(
    VkPhysicalDevice pd, const VkPhysicalDeviceSurfaceInfo2KHR* pInfo, uint32_t* pCnt, VkSurfaceFormat2KHR* pFmts) {
    InstData* id = get_inst(pd);
    uint32_t in_cnt = pCnt ? *pCnt : 0u;
    VkResult r = (id && id->GetPhysicalDeviceSurfaceFormats2KHR)
        ? id->GetPhysicalDeviceSurfaceFormats2KHR(pd, pInfo, pCnt, pFmts) : VK_ERROR_SURFACE_LOST_KHR;
    if (want_headless_wsi_inst(id) && pCnt && (r != VK_SUCCESS || *pCnt == 0u)) {
        constexpr uint32_t kN = (uint32_t)(sizeof(kVirtualSurfFmts) / sizeof(kVirtualSurfFmts[0]));
        if (!pFmts) { *pCnt = kN; return VK_SUCCESS; }
        uint32_t n = std::min(in_cnt, kN);
        for (uint32_t i = 0; i < n; ++i) {
            pFmts[i].sType = VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR;
            pFmts[i].surfaceFormat = kVirtualSurfFmts[i];
        }
        *pCnt = n;
        return (n < kN) ? VK_INCOMPLETE : VK_SUCCESS;
    }
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_GetPhysicalDeviceSurfacePresentModesKHR(
    VkPhysicalDevice pd, VkSurfaceKHR surf, uint32_t* pCnt, VkPresentModeKHR* pModes) {
    InstData* id = get_inst(pd);
    uint32_t in_cnt = pCnt ? *pCnt : 0u;
    VkResult r = (id && id->GetPhysicalDeviceSurfacePresentModesKHR)
        ? id->GetPhysicalDeviceSurfacePresentModesKHR(pd, surf, pCnt, pModes) : VK_ERROR_SURFACE_LOST_KHR;
    if (want_headless_wsi_inst(id) && pCnt && (r != VK_SUCCESS || *pCnt == 0u)) {
        static const VkPresentModeKHR kModes[] = {
            VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_FIFO_KHR
        };
        constexpr uint32_t kN = 3u;
        if (!pModes) { *pCnt = kN; return VK_SUCCESS; }
        uint32_t n = std::min(in_cnt, kN);
        for (uint32_t i = 0; i < n; ++i) pModes[i] = kModes[i];
        *pCnt = n;
        return (n < kN) ? VK_INCOMPLETE : VK_SUCCESS;
    }
    return r;
}
static VKAPI_ATTR VkBool32 VKAPI_CALL hk_GetPhysicalDevicePresentationSupportTrue(
    VkPhysicalDevice, uint32_t, void*, uint32_t) {
    return VK_TRUE;
}
static VKAPI_ATTR void VKAPI_CALL hk_GetPhysicalDeviceQueueFamilyProperties(
    VkPhysicalDevice pd, uint32_t* pCnt, VkQueueFamilyProperties* pProps) {
    InstData* id = get_inst(pd);
    if (!id || !id->GetPhysicalDeviceQueueFamilyProperties) return;
    if (!want_single_queue()) { id->GetPhysicalDeviceQueueFamilyProperties(pd, pCnt, pProps); return; }
    uint32_t real_cnt = 0;
    id->GetPhysicalDeviceQueueFamilyProperties(pd, &real_cnt, nullptr);
    if (!pProps) { if (pCnt) *pCnt = real_cnt ? 1u : 0u; return; }
    if (!pCnt || *pCnt == 0 || real_cnt == 0) { if (pCnt) *pCnt = 0; return; }
    std::vector<VkQueueFamilyProperties> all(real_cnt);
    id->GetPhysicalDeviceQueueFamilyProperties(pd, &real_cnt, all.data());
    pProps[0] = all[0];
    pProps[0].queueCount = 1u;
    *pCnt = 1u;
}
static void do_GetPDQFP2(PFN_vkGetPhysicalDeviceQueueFamilyProperties2 fn,
                         VkPhysicalDevice pd, uint32_t* pCnt, VkQueueFamilyProperties2* pProps) {
    if (!fn) return;
    if (!want_single_queue()) { fn(pd, pCnt, pProps); return; }
    uint32_t real_cnt = 0;
    fn(pd, &real_cnt, nullptr);
    if (!pProps) { if (pCnt) *pCnt = real_cnt ? 1u : 0u; return; }
    if (!pCnt || *pCnt == 0 || real_cnt == 0) { if (pCnt) *pCnt = 0; return; }
    uint32_t one = 1u;
    fn(pd, &one, pProps);
    pProps[0].queueFamilyProperties.queueCount = 1u;
    *pCnt = 1u;
}
static VKAPI_ATTR void VKAPI_CALL hk_GetPhysicalDeviceQueueFamilyProperties2(
    VkPhysicalDevice pd, uint32_t* pCnt, VkQueueFamilyProperties2* pProps) {
    InstData* id = get_inst(pd);
    do_GetPDQFP2(id ? id->GetPhysicalDeviceQueueFamilyProperties2 : nullptr, pd, pCnt, pProps);
}
static VKAPI_ATTR void VKAPI_CALL hk_GetPhysicalDeviceQueueFamilyProperties2KHR(
    VkPhysicalDevice pd, uint32_t* pCnt, VkQueueFamilyProperties2* pProps) {
    InstData* id = get_inst(pd);
    do_GetPDQFP2(id ? id->GetPhysicalDeviceQueueFamilyProperties2KHR : nullptr, pd, pCnt, pProps);
}

} // namespace

// =============================================================================
// Vulkan Explicit Layer Exported Entry Points
// =============================================================================
extern "C" {

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL smcl_GetDeviceProcAddr(VkDevice d, const char* n) {
    if (!n) return nullptr;
    if (!strcmp(n, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)smcl_GetDeviceProcAddr;
    DevData* dd = d ? get_dev(d) : nullptr;
    if (!dd) return nullptr;

    // Spec-compliant: ONLY return hook if the underlying device/ICD actually exposes the command!
    #define HK(fn) if (!strcmp(n, "vk" #fn)) return dd->fn ? (PFN_vkVoidFunction)hk_##fn : nullptr
    HK(DestroyDevice); HK(GetDeviceQueue); HK(GetDeviceQueue2);
    HK(AllocateMemory); HK(FreeMemory); HK(MapMemory); HK(UnmapMemory);
#ifdef VK_KHR_MAP_MEMORY_2_EXTENSION_NAME
    HK(MapMemory2KHR); HK(UnmapMemory2KHR);
#endif
    HK(CreateBuffer); HK(DestroyBuffer);
    HK(BindBufferMemory); HK(BindBufferMemory2); HK(BindBufferMemory2KHR);
    HK(GetBufferDeviceAddress); HK(GetBufferDeviceAddressKHR); HK(GetBufferDeviceAddressEXT);
    HK(QueueBindSparse);
    HK(CreateImage); HK(DestroyImage); HK(BindImageMemory); HK(BindImageMemory2); HK(BindImageMemory2KHR);
    HK(CreateImageView); HK(DestroyImageView); HK(CreateBufferView); HK(DestroyBufferView);
    HK(CreateSampler); HK(DestroySampler); HK(CreateShaderModule); HK(DestroyShaderModule);
    HK(CreateDescriptorSetLayout); HK(DestroyDescriptorSetLayout);
    HK(CreatePipelineLayout); HK(DestroyPipelineLayout);
    HK(CreateRenderPass); HK(CreateRenderPass2); HK(CreateRenderPass2KHR); HK(DestroyRenderPass);
    HK(CreateFramebuffer); HK(DestroyFramebuffer);
    HK(CreateGraphicsPipelines); HK(CreateComputePipelines); HK(DestroyPipeline);
    HK(AllocateDescriptorSets); HK(UpdateDescriptorSets);
    HK(CreateDescriptorUpdateTemplate); HK(CreateDescriptorUpdateTemplateKHR);
    HK(DestroyDescriptorUpdateTemplate); HK(DestroyDescriptorUpdateTemplateKHR);
    HK(UpdateDescriptorSetWithTemplate); HK(UpdateDescriptorSetWithTemplateKHR);
    HK(CreateQueryPool); HK(DestroyQueryPool); HK(ResetQueryPool); HK(ResetQueryPoolEXT);
    HK(CreateSwapchainKHR); HK(DestroySwapchainKHR); HK(GetSwapchainImagesKHR);
    HK(AcquireNextImageKHR); HK(AcquireNextImage2KHR); HK(QueuePresentKHR);
#ifdef VK_KHR_present_wait
    HK(WaitForPresentKHR);
#endif
#ifdef VK_EXT_swapchain_maintenance1
    HK(ReleaseSwapchainImagesEXT);
#endif
#ifdef VK_KHR_shared_presentable_image
    HK(GetSwapchainStatusKHR);
#endif
#ifdef VK_NV_low_latency2
    HK(SetLatencySleepModeNV); HK(LatencySleepNV); HK(SetLatencyMarkerNV); HK(GetLatencyTimingsNV);
#endif
#ifdef VK_EXT_hdr_metadata
    HK(SetHdrMetadataEXT);
#endif
#ifdef VK_GOOGLE_display_timing
    HK(GetRefreshCycleDurationGOOGLE); HK(GetPastPresentationTimingGOOGLE);
#endif
#ifdef VK_EXT_debug_utils
    HK(SetDebugUtilsObjectNameEXT); HK(SetDebugUtilsObjectTagEXT);
#endif
    HK(DestroyCommandPool); HK(ResetCommandPool);
    HK(AllocateCommandBuffers); HK(FreeCommandBuffers); HK(ResetCommandBuffer);
    HK(BeginCommandBuffer); HK(EndCommandBuffer);
    HK(QueueSubmit); HK(QueueSubmit2); HK(QueueSubmit2KHR);
    HK(QueueWaitIdle); HK(DeviceWaitIdle); HK(WaitForFences);
    HK(SignalSemaphore); HK(SignalSemaphoreKHR); HK(WaitSemaphores); HK(WaitSemaphoresKHR); HK(CreateSemaphore); HK(DestroySemaphore);

    HK(CmdBindPipeline); HK(CmdBindDescriptorSets); HK(CmdPushConstants);
#ifdef VK_KHR_MAINTENANCE_6_EXTENSION_NAME
    HK(CmdBindDescriptorSets2KHR); HK(CmdPushConstants2KHR);
    HK(CmdPushDescriptorSet2KHR); HK(CmdPushDescriptorSetWithTemplate2KHR);
#endif
    HK(CmdSetViewport); HK(CmdSetViewportWithCount); HK(CmdSetViewportWithCountEXT);
    HK(CmdSetScissor); HK(CmdSetScissorWithCount); HK(CmdSetScissorWithCountEXT);
    HK(CmdSetCullMode); HK(CmdSetCullModeEXT); HK(CmdSetFrontFace); HK(CmdSetFrontFaceEXT);
    HK(CmdSetPrimitiveTopology); HK(CmdSetPrimitiveTopologyEXT);
    HK(CmdSetDepthTestEnable); HK(CmdSetDepthTestEnableEXT);
    HK(CmdSetDepthWriteEnable); HK(CmdSetDepthWriteEnableEXT);
    HK(CmdSetDepthCompareOp); HK(CmdSetDepthCompareOpEXT);
    HK(CmdSetDepthBoundsTestEnable); HK(CmdSetDepthBoundsTestEnableEXT); HK(CmdSetDepthBounds);
    HK(CmdSetStencilTestEnable); HK(CmdSetStencilTestEnableEXT);
    HK(CmdSetStencilOp); HK(CmdSetStencilOpEXT);
    HK(CmdSetStencilReference); HK(CmdSetStencilCompareMask); HK(CmdSetStencilWriteMask);
    HK(CmdSetDepthBiasEnable); HK(CmdSetDepthBiasEnableEXT); HK(CmdSetDepthBias); HK(CmdSetDepthBias2EXT);
    HK(CmdSetRasterizerDiscardEnable); HK(CmdSetRasterizerDiscardEnableEXT);
    HK(CmdSetPrimitiveRestartEnable); HK(CmdSetPrimitiveRestartEnableEXT);
    HK(CmdSetLineWidth); HK(CmdSetLineStippleEXT); HK(CmdSetBlendConstants);
    HK(CmdSetColorWriteEnableEXT); HK(CmdSetDiscardRectangleEXT); HK(CmdSetDiscardRectangleEnableEXT); HK(CmdSetDiscardRectangleModeEXT);
    HK(CmdSetVertexInputEXT); HK(CmdSetSampleLocationsEXT); HK(CmdSetSampleLocationsEnableEXT);
    HK(CmdSetPatchControlPointsEXT);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
    HK(CmdSetRasterizationSamplesEXT);
#endif
    HK(CmdSetFragmentShadingRateKHR);
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
    HK(CmdSetRenderingAttachmentLocationsKHR); HK(CmdSetRenderingInputAttachmentIndicesKHR);
#endif
    HK(CmdBindVertexBuffers); HK(CmdBindVertexBuffers2); HK(CmdBindVertexBuffers2EXT);
    HK(CmdBindIndexBuffer);
#ifdef VK_KHR_MAINTENANCE_5_EXTENSION_NAME
    HK(CmdBindIndexBuffer2KHR);
#endif
    HK(CmdDraw); HK(CmdDrawIndexed); HK(CmdDrawIndirect); HK(CmdDrawIndexedIndirect);
    HK(CmdDrawIndirectCount); HK(CmdDrawIndirectCountKHR);
    HK(CmdDrawIndexedIndirectCount); HK(CmdDrawIndexedIndirectCountKHR);
    HK(CmdDrawMeshTasksEXT); HK(CmdDrawMeshTasksIndirectEXT); HK(CmdDrawMeshTasksIndirectCountEXT);
    HK(CmdBeginConditionalRenderingEXT); HK(CmdEndConditionalRenderingEXT);
    HK(CmdDispatch); HK(CmdDispatchIndirect);
    HK(CmdBeginRenderPass); HK(CmdBeginRenderPass2); HK(CmdBeginRenderPass2KHR);
    HK(CmdEndRenderPass); HK(CmdEndRenderPass2); HK(CmdEndRenderPass2KHR);
    HK(CmdBeginRendering); HK(CmdBeginRenderingKHR); HK(CmdEndRendering); HK(CmdEndRenderingKHR);
    HK(CmdCopyBuffer); HK(CmdCopyBuffer2); HK(CmdCopyBuffer2KHR);
    HK(CmdCopyBufferToImage); HK(CmdCopyBufferToImage2); HK(CmdCopyBufferToImage2KHR);
    HK(CmdCopyImageToBuffer); HK(CmdCopyImageToBuffer2); HK(CmdCopyImageToBuffer2KHR);
    HK(CmdFillBuffer); HK(CmdUpdateBuffer);
    HK(CmdClearAttachments); HK(CmdClearColorImage); HK(CmdClearDepthStencilImage);
    HK(CmdBlitImage); HK(CmdBlitImage2); HK(CmdBlitImage2KHR);
    HK(CmdCopyImage); HK(CmdCopyImage2); HK(CmdCopyImage2KHR);
    HK(CmdResolveImage); HK(CmdResolveImage2); HK(CmdResolveImage2KHR);
    HK(CmdPipelineBarrier); HK(CmdPipelineBarrier2); HK(CmdPipelineBarrier2KHR);
    HK(CmdWaitEvents); HK(CmdWaitEvents2); HK(CmdWaitEvents2KHR);
    HK(CmdPushDescriptorSetKHR); HK(CmdPushDescriptorSetWithTemplateKHR); HK(CmdExecuteCommands);

    HK(CmdResetQueryPool); HK(CmdBeginQuery); HK(CmdEndQuery);
    HK(CmdBeginQueryIndexedEXT); HK(CmdEndQueryIndexedEXT);
    HK(CmdCopyQueryPoolResults); HK(CmdWriteTimestamp); HK(CmdWriteTimestamp2); HK(CmdWriteTimestamp2KHR);

#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    HK(CreateAccelerationStructureKHR); HK(DestroyAccelerationStructureKHR);
    HK(GetAccelerationStructureDeviceAddressKHR);
    HK(CmdBuildAccelerationStructuresKHR); HK(CmdBuildAccelerationStructuresIndirectKHR);
    HK(CmdCopyAccelerationStructureKHR); HK(CmdWriteAccelerationStructuresPropertiesKHR);
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
    HK(CreateRayTracingPipelinesKHR); HK(GetRayTracingShaderGroupHandlesKHR);
    HK(CmdTraceRaysKHR); HK(CmdTraceRaysIndirectKHR);
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
    HK(CmdTraceRaysIndirect2KHR);
#endif
    HK(CmdSetRayTracingPipelineStackSizeKHR);
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
    HK(CreateMicromapEXT); HK(DestroyMicromapEXT); HK(CmdBuildMicromapsEXT);
#endif
    #undef HK

    return dd->gdpa ? dd->gdpa(d, n) : nullptr;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL smcl_GetInstanceProcAddr(VkInstance i, const char* n) {
    if (!n) return nullptr;
    if (!strcmp(n, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)smcl_GetInstanceProcAddr;
    if (!strcmp(n, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)smcl_GetDeviceProcAddr;
    if (!strcmp(n, "vkCreateInstance")) return (PFN_vkVoidFunction)hk_CreateInstance;
    if (!strcmp(n, "vkDestroyInstance")) return (PFN_vkVoidFunction)hk_DestroyInstance;
    if (!strcmp(n, "vkCreateDevice")) return (PFN_vkVoidFunction)hk_CreateDevice;
    if (!strcmp(n, "vkEnumerateDeviceExtensionProperties")) return (PFN_vkVoidFunction)hk_EnumerateDeviceExtensionProperties;
    if (!strcmp(n, "vkGetPhysicalDeviceQueueFamilyProperties")) return (PFN_vkVoidFunction)hk_GetPhysicalDeviceQueueFamilyProperties;
    if (!strcmp(n, "vkGetPhysicalDeviceQueueFamilyProperties2")) return (PFN_vkVoidFunction)hk_GetPhysicalDeviceQueueFamilyProperties2;
    if (!strcmp(n, "vkGetPhysicalDeviceQueueFamilyProperties2KHR")) return (PFN_vkVoidFunction)hk_GetPhysicalDeviceQueueFamilyProperties2KHR;
    if (!strcmp(n, "vkGetPhysicalDeviceSurfaceSupportKHR")) return (PFN_vkVoidFunction)hk_GetPhysicalDeviceSurfaceSupportKHR;
    if (!strcmp(n, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR")) return (PFN_vkVoidFunction)hk_GetPhysicalDeviceSurfaceCapabilitiesKHR;
    if (!strcmp(n, "vkGetPhysicalDeviceSurfaceCapabilities2KHR")) return (PFN_vkVoidFunction)hk_GetPhysicalDeviceSurfaceCapabilities2KHR;
    if (!strcmp(n, "vkGetPhysicalDeviceSurfaceFormatsKHR")) return (PFN_vkVoidFunction)hk_GetPhysicalDeviceSurfaceFormatsKHR;
    if (!strcmp(n, "vkGetPhysicalDeviceSurfaceFormats2KHR")) return (PFN_vkVoidFunction)hk_GetPhysicalDeviceSurfaceFormats2KHR;
    if (!strcmp(n, "vkGetPhysicalDeviceSurfacePresentModesKHR")) return (PFN_vkVoidFunction)hk_GetPhysicalDeviceSurfacePresentModesKHR;
    if (want_headless_wsi_inst(nullptr)) {
        if (!strcmp(n, "vkGetPhysicalDeviceXlibPresentationSupportKHR") ||
            !strcmp(n, "vkGetPhysicalDeviceXcbPresentationSupportKHR"))
            return (PFN_vkVoidFunction)hk_GetPhysicalDevicePresentationSupportTrue;
    }
    if (!i) return nullptr;
    InstData* id = get_inst(i);
    return (id && id->gipa) ? id->gipa(i, n) : nullptr;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance i, const char* n) {
    return smcl_GetInstanceProcAddr(i, n);
}
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice d, const char* n) {
    return smcl_GetDeviceProcAddr(d, n);
}

VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* pVer) {
    if (!pVer || pVer->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) return VK_ERROR_INITIALIZATION_FAILED;
    if (pVer->loaderLayerInterfaceVersion >= 2) {
        pVer->loaderLayerInterfaceVersion = 2;
        pVer->pfnGetInstanceProcAddr = smcl_GetInstanceProcAddr;
        pVer->pfnGetDeviceProcAddr = smcl_GetDeviceProcAddr;
        pVer->pfnGetPhysicalDeviceProcAddr = nullptr;
    }
    return VK_SUCCESS;
}

} // extern "C"
