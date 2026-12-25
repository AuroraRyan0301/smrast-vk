#pragma once
// Vulkan ICD Loader, Physical Device Negotiation, Feature Probing & Dispatch Table (P1-01).
// Extracted from tools/smrast_replay.cpp so VkReplayEngine inherits clean device/dispatch plumbing.

#include <cstdint>
#include <string>
#include <vulkan/vulkan.h>
#include "smrast_caps.h"
#include "smrast/common/host_quota.h"

namespace smrast::replay {

struct VkDeviceCtx {
    void* lib = nullptr;
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    uint32_t num_hw_queues = 1;
    VkQueue q_slots[4]{};
    VkQueue q_readback = VK_NULL_HANDLE;
    bool has_dedicated_rb_queue = false;
    uint32_t qf_idx = 0;
    std::string gpu_name;
    std::string device_uuid_hex;
    uint8_t driver_uuid[VK_UUID_SIZE]{};
    bool has_driver_uuid = false;
    uint32_t vendor_id = 0u;
    uint32_t device_id = 0u;
    uint32_t driver_version = 0u;
    uint32_t api_version = 0u;
    std::string driver_version_str;
    SmDeviceCapabilities caps{};
    smrast::common::HostQuota host_quota{};
    SmReplayResourcePlan resource_plan{};
    uint32_t requested_workers = 0u;
    uint64_t requested_mem_budget_mb = 0ull;
    bool has_memory_budget = false;
    bool prefer_host_cached_rb = true;
    bool is_vkd3d_trace = false;
    float timestamp_period_ns = 0.0f;
    uint32_t timestamp_valid_bits = 0u;
    uint64_t baseline_vram_usage_bytes = 0ull;
    uint64_t peak_vram_used_bytes = 0ull;
    uint64_t peak_vram_delta_bytes = 0ull;
    std::string active_icd_path;
    std::string active_device_name;
    std::string active_trace_dir;

    // Auto-negotiated device capability flags
    bool has_bda = false;
    uint64_t max_ssbo_range = 128ull << 20;
    uint32_t max_comp_wg_x = 65535u;
    bool has_bda_cr = false;
    bool has_sync2 = false;
    bool has_sample_rate_shading = false;
    bool has_uab = false;
    bool has_null_desc = false;
    bool has_mutable_ds = false;
    bool has_maint5 = false;
    bool has_cond_rend = false;
    bool has_cons_rast = false;
    bool has_dbias_ctrl = false;
    bool has_fsr = false;
    bool has_mesh = false;
    bool want_desc_buf = false;
    bool has_descriptor_buffer = false;
#ifdef VK_EXT_descriptor_buffer
    VkPhysicalDeviceDescriptorBufferPropertiesEXT db_props{};
#endif
    bool has_cwe = false;
    bool has_drect = false;
    bool has_vtx_in = false;
    bool has_sample_locs = false;
    bool has_eds3_samples = false;
    bool has_dyn_rend_lr = false;
    bool has_custom_border = false;
    bool has_min_lod = false;
    bool has_sliced_3d = false;
    bool has_vdiv = false;
    bool has_dclip = false;
    bool has_dcc = false;
    bool has_pvert = false;
    bool has_line_rast = false;
    bool has_host_qreset = false;
    bool has_as = false;
    bool has_as_cr = false;
    bool has_rt_pipe = false;
    bool has_ray_query = false;
    bool has_rt_maint1 = false;
    bool has_rt_trace_ind2 = false;
    bool has_omm = false;

    // Vulkan function pointer dispatch table
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkGetDeviceProcAddr gdpa = nullptr;
#define SM_DECL_VK(n) PFN_vk##n n = nullptr
    SM_DECL_VK(CreateInstance); SM_DECL_VK(DestroyInstance); SM_DECL_VK(EnumeratePhysicalDevices);
    SM_DECL_VK(EnumerateInstanceExtensionProperties);
    SM_DECL_VK(GetPhysicalDeviceProperties); SM_DECL_VK(GetPhysicalDeviceProperties2);
    SM_DECL_VK(GetPhysicalDeviceMemoryProperties); SM_DECL_VK(GetPhysicalDeviceMemoryProperties2); SM_DECL_VK(GetPhysicalDeviceQueueFamilyProperties);
    SM_DECL_VK(GetPhysicalDeviceFeatures); SM_DECL_VK(GetPhysicalDeviceFeatures2);
    SM_DECL_VK(EnumerateDeviceExtensionProperties); SM_DECL_VK(CreateDevice); SM_DECL_VK(DestroyDevice);
    SM_DECL_VK(GetDeviceQueue); SM_DECL_VK(QueueSubmit); SM_DECL_VK(QueueSubmit2); SM_DECL_VK(QueueBindSparse); SM_DECL_VK(QueueWaitIdle); SM_DECL_VK(DeviceWaitIdle);
    SM_DECL_VK(CreateFence); SM_DECL_VK(DestroyFence); SM_DECL_VK(WaitForFences); SM_DECL_VK(ResetFences); SM_DECL_VK(GetFenceStatus);
    SM_DECL_VK(CreateSemaphore); SM_DECL_VK(DestroySemaphore); SM_DECL_VK(SignalSemaphore); SM_DECL_VK(WaitSemaphores); SM_DECL_VK(GetSemaphoreCounterValue);
    SM_DECL_VK(CreateCommandPool); SM_DECL_VK(DestroyCommandPool); SM_DECL_VK(ResetCommandPool); SM_DECL_VK(AllocateCommandBuffers);
    SM_DECL_VK(ResetCommandBuffer); SM_DECL_VK(BeginCommandBuffer); SM_DECL_VK(EndCommandBuffer);
    SM_DECL_VK(AllocateMemory); SM_DECL_VK(FreeMemory); SM_DECL_VK(MapMemory); SM_DECL_VK(UnmapMemory);
    SM_DECL_VK(FlushMappedMemoryRanges); SM_DECL_VK(InvalidateMappedMemoryRanges);
    SM_DECL_VK(CreateBuffer); SM_DECL_VK(DestroyBuffer); SM_DECL_VK(BindBufferMemory); SM_DECL_VK(GetBufferMemoryRequirements);
    SM_DECL_VK(GetBufferDeviceAddress);
    SM_DECL_VK(CreateImage); SM_DECL_VK(DestroyImage); SM_DECL_VK(BindImageMemory); SM_DECL_VK(GetImageMemoryRequirements);
    SM_DECL_VK(CreateImageView); SM_DECL_VK(DestroyImageView);
    SM_DECL_VK(CreateBufferView); SM_DECL_VK(DestroyBufferView);
    SM_DECL_VK(CreateSampler); SM_DECL_VK(DestroySampler);
    SM_DECL_VK(CreateShaderModule); SM_DECL_VK(DestroyShaderModule);
    SM_DECL_VK(CreateDescriptorSetLayout); SM_DECL_VK(DestroyDescriptorSetLayout);
    SM_DECL_VK(CreatePipelineLayout); SM_DECL_VK(DestroyPipelineLayout);
    SM_DECL_VK(CreateRenderPass); SM_DECL_VK(DestroyRenderPass);
    SM_DECL_VK(CreateFramebuffer); SM_DECL_VK(DestroyFramebuffer);
    SM_DECL_VK(CreateGraphicsPipelines); SM_DECL_VK(CreateComputePipelines); SM_DECL_VK(DestroyPipeline);
    SM_DECL_VK(CreatePipelineCache); SM_DECL_VK(DestroyPipelineCache); SM_DECL_VK(GetPipelineCacheData); SM_DECL_VK(MergePipelineCaches);
    SM_DECL_VK(CreateDescriptorPool); SM_DECL_VK(DestroyDescriptorPool); SM_DECL_VK(AllocateDescriptorSets); SM_DECL_VK(UpdateDescriptorSets);
    SM_DECL_VK(CmdBindPipeline); SM_DECL_VK(CmdBindDescriptorSets); SM_DECL_VK(CmdPushConstants);
    SM_DECL_VK(CmdPushDescriptorSetKHR); SM_DECL_VK(CmdBindVertexBuffers2);
    SM_DECL_VK(CmdSetViewport); SM_DECL_VK(CmdSetScissor); SM_DECL_VK(CmdSetLineWidth);
    SM_DECL_VK(CmdSetViewportWithCount); SM_DECL_VK(CmdSetScissorWithCount);
    SM_DECL_VK(CmdSetLineStippleEXT);
    SM_DECL_VK(CmdSetDepthBias); SM_DECL_VK(CmdSetDepthBias2EXT); SM_DECL_VK(CmdSetBlendConstants); SM_DECL_VK(CmdSetDepthBounds);
    SM_DECL_VK(CmdSetStencilCompareMask); SM_DECL_VK(CmdSetStencilWriteMask); SM_DECL_VK(CmdSetStencilReference);
    SM_DECL_VK(CmdBindVertexBuffers); SM_DECL_VK(CmdBindIndexBuffer);
    SM_DECL_VK(CmdDraw); SM_DECL_VK(CmdDrawIndexed); SM_DECL_VK(CmdDrawIndirect); SM_DECL_VK(CmdDrawIndexedIndirect);
    SM_DECL_VK(CmdDrawIndirectCount); SM_DECL_VK(CmdDrawIndexedIndirectCount);
    SM_DECL_VK(CmdDrawMeshTasksEXT); SM_DECL_VK(CmdDrawMeshTasksIndirectEXT); SM_DECL_VK(CmdDrawMeshTasksIndirectCountEXT);
#ifdef VK_EXT_descriptor_buffer
    SM_DECL_VK(GetDescriptorSetLayoutSizeEXT); SM_DECL_VK(GetDescriptorSetLayoutBindingOffsetEXT);
    SM_DECL_VK(GetDescriptorEXT); SM_DECL_VK(CmdBindDescriptorBuffersEXT);
    SM_DECL_VK(CmdSetDescriptorBufferOffsetsEXT); SM_DECL_VK(CmdBindDescriptorBufferEmbeddedSamplersEXT);
#endif
    SM_DECL_VK(CmdBeginConditionalRenderingEXT); SM_DECL_VK(CmdEndConditionalRenderingEXT);
    SM_DECL_VK(CmdDispatch); SM_DECL_VK(CmdDispatchIndirect);
    SM_DECL_VK(CmdBeginRenderPass); SM_DECL_VK(CmdEndRenderPass); SM_DECL_VK(CmdNextSubpass);
    SM_DECL_VK(CmdBeginRendering); SM_DECL_VK(CmdEndRendering);
    SM_DECL_VK(CmdPipelineBarrier); SM_DECL_VK(CmdPipelineBarrier2);
    SM_DECL_VK(CmdCopyBuffer); SM_DECL_VK(CmdCopyBufferToImage);
    SM_DECL_VK(CmdCopyImage); SM_DECL_VK(CmdResolveImage);
    SM_DECL_VK(CmdCopyImageToBuffer); SM_DECL_VK(CmdFillBuffer); SM_DECL_VK(CmdUpdateBuffer);
    SM_DECL_VK(CmdClearAttachments); SM_DECL_VK(CmdClearColorImage); SM_DECL_VK(CmdClearDepthStencilImage);
    SM_DECL_VK(CmdBlitImage);
    SM_DECL_VK(CmdSetCullMode); SM_DECL_VK(CmdSetFrontFace); SM_DECL_VK(CmdSetPrimitiveTopology);
    SM_DECL_VK(CmdSetDepthTestEnable); SM_DECL_VK(CmdSetDepthWriteEnable); SM_DECL_VK(CmdSetDepthCompareOp);
    SM_DECL_VK(CmdSetDepthBoundsTestEnable); SM_DECL_VK(CmdSetStencilTestEnable); SM_DECL_VK(CmdSetStencilOp);
    SM_DECL_VK(CmdSetDepthBiasEnable); SM_DECL_VK(CmdSetRasterizerDiscardEnable); SM_DECL_VK(CmdSetPrimitiveRestartEnable);
    SM_DECL_VK(CmdSetFragmentShadingRateKHR);
    SM_DECL_VK(CmdSetColorWriteEnableEXT);
    SM_DECL_VK(CmdSetDiscardRectangleEXT); SM_DECL_VK(CmdSetDiscardRectangleEnableEXT); SM_DECL_VK(CmdSetDiscardRectangleModeEXT);
    SM_DECL_VK(CmdSetVertexInputEXT);
    SM_DECL_VK(CmdSetSampleLocationsEXT); SM_DECL_VK(CmdSetSampleLocationsEnableEXT);
    SM_DECL_VK(CmdSetPatchControlPointsEXT);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
    SM_DECL_VK(CmdSetRasterizationSamplesEXT);
#endif
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
    SM_DECL_VK(CmdSetRenderingAttachmentLocationsKHR);
    SM_DECL_VK(CmdSetRenderingInputAttachmentIndicesKHR);
#endif
    SM_DECL_VK(CreateQueryPool); SM_DECL_VK(DestroyQueryPool); SM_DECL_VK(ResetQueryPool); SM_DECL_VK(GetQueryPoolResults);
    SM_DECL_VK(CmdResetQueryPool); SM_DECL_VK(CmdBeginQuery); SM_DECL_VK(CmdEndQuery);
    SM_DECL_VK(CmdBeginQueryIndexedEXT); SM_DECL_VK(CmdEndQueryIndexedEXT);
    SM_DECL_VK(CmdCopyQueryPoolResults); SM_DECL_VK(CmdWriteTimestamp); SM_DECL_VK(CmdWriteTimestamp2);
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    SM_DECL_VK(CreateAccelerationStructureKHR); SM_DECL_VK(DestroyAccelerationStructureKHR);
    SM_DECL_VK(GetAccelerationStructureDeviceAddressKHR); SM_DECL_VK(GetAccelerationStructureBuildSizesKHR);
    SM_DECL_VK(CmdBuildAccelerationStructuresKHR); SM_DECL_VK(CmdBuildAccelerationStructuresIndirectKHR);
    SM_DECL_VK(CmdCopyAccelerationStructureKHR); SM_DECL_VK(CmdWriteAccelerationStructuresPropertiesKHR);
    SM_DECL_VK(CmdCopyAccelerationStructureToMemoryKHR); SM_DECL_VK(CmdCopyMemoryToAccelerationStructureKHR);
    SM_DECL_VK(GetDeviceAccelerationStructureCompatibilityKHR);
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
    SM_DECL_VK(CreateRayTracingPipelinesKHR); SM_DECL_VK(GetRayTracingShaderGroupHandlesKHR);
    SM_DECL_VK(CmdTraceRaysKHR); SM_DECL_VK(CmdTraceRaysIndirectKHR);
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
    SM_DECL_VK(CmdTraceRaysIndirect2KHR);
#endif
    SM_DECL_VK(CmdSetRayTracingPipelineStackSizeKHR);
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
    SM_DECL_VK(CreateMicromapEXT); SM_DECL_VK(DestroyMicromapEXT); SM_DECL_VK(CmdBuildMicromapsEXT);
#endif
#ifdef VK_EXT_DEBUG_UTILS_EXTENSION_NAME
    SM_DECL_VK(CmdBeginDebugUtilsLabelEXT); SM_DECL_VK(CmdEndDebugUtilsLabelEXT);
#endif
#undef SM_DECL_VK

    inline void debug_label_begin(VkCommandBuffer cb, const char* label, float r = 0.2f, float g = 0.7f, float b = 1.0f) const {
#ifdef VK_EXT_DEBUG_UTILS_EXTENSION_NAME
        if (CmdBeginDebugUtilsLabelEXT && cb && label) {
            VkDebugUtilsLabelEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT, nullptr, label, {r, g, b, 1.0f}};
            CmdBeginDebugUtilsLabelEXT(cb, &info);
        }
#else
        (void)cb; (void)label; (void)r; (void)g; (void)b;
#endif
    }
    inline void debug_label_end(VkCommandBuffer cb) const {
#ifdef VK_EXT_DEBUG_UTILS_EXTENSION_NAME
        if (CmdEndDebugUtilsLabelEXT && cb) CmdEndDebugUtilsLabelEXT(cb);
#else
        (void)cb;
#endif
    }

    uint32_t find_mem_type(uint32_t bits, VkMemoryPropertyFlags req) const;
    uint32_t find_mem_type_readback(uint32_t bits) const;
    void refresh_memory_budget();
    bool init_device(const std::string& icd_path, uint32_t gpu_index = 0, const std::string& calllog_dir = "");
};

} // namespace smrast::replay
