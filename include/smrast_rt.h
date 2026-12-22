#pragma once
#include <vulkan/vulkan.h>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <mutex>
#include "smrast/icd/ring_allocator.h"

struct SmDevice;
struct SmCommandBuffer;
struct SmBuffer;
struct SmPipelineLayout;

// Compact 64-byte Acceleration Structure header (resides at offset 0 of AS buffer)
struct SmAsHeader {
    uint32_t magic;            // 0x534D5254 ('SMRT')
    uint32_t as_type;          // 0 = BLAS, 1 = TLAS
    uint32_t leaf_count;
    uint32_t node_count;
    uint32_t nodes_offset;
    uint32_t leaves_offset;
    uint32_t root_node_idx;
    uint32_t build_flags;
    uint32_t scene_min_u[3];
    uint32_t active_leaf_count;
    uint32_t scene_max_u[3];
    uint32_t pad0;
};
static_assert(sizeof(SmAsHeader) == 64, "SmAsHeader must be 64 bytes");
static_assert(offsetof(SmAsHeader, nodes_offset)      == 16, "SmAsHeader::nodes_offset offset");
static_assert(offsetof(SmAsHeader, leaves_offset)     == 20, "SmAsHeader::leaves_offset offset");
static_assert(offsetof(SmAsHeader, root_node_idx)     == 24, "SmAsHeader::root_node_idx offset");
static_assert(offsetof(SmAsHeader, scene_min_u)       == 32, "SmAsHeader::scene_min_u offset");
static_assert(offsetof(SmAsHeader, active_leaf_count) == 44, "SmAsHeader::active_leaf_count offset");
static_assert(offsetof(SmAsHeader, scene_max_u)       == 48, "SmAsHeader::scene_max_u offset");

// Compact 64-byte Opacity Micromap header (resides at offset 0 of Micromap buffer)
struct SmOmmHeader {
    uint32_t magic;            // 0x534D4F4D ('SMOM')
    uint32_t mm_type;          // 0 = OPACITY_MICROMAP
    uint32_t total_tris;
    uint32_t total_data_bytes;
    uint64_t tris_offset;
    uint64_t data_offset;
    uint64_t total_size;
    uint32_t pad[6];
};
static_assert(sizeof(SmOmmHeader) == 64, "SmOmmHeader must be 64 bytes");
static_assert(offsetof(SmOmmHeader, tris_offset) == 16, "SmOmmHeader::tris_offset offset");
static_assert(offsetof(SmOmmHeader, data_offset) == 24, "SmOmmHeader::data_offset offset");
static_assert(offsetof(SmOmmHeader, total_size)  == 32, "SmOmmHeader::total_size offset");

// GPU-resident TraceRays / TraceRaysIndirect / TraceRaysIndirect2 dispatch parameters (256B UBO-aligned)
struct alignas(256) SmRtDispatchParams {
    uint64_t rgen_addr;  uint64_t rgen_size;  uint64_t rgen_stride;
    uint64_t miss_addr;  uint64_t miss_size;  uint64_t miss_stride;
    uint64_t hit_addr;   uint64_t hit_size;   uint64_t hit_stride;
    uint64_t call_addr;  uint64_t call_size;  uint64_t call_stride;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t pad0;
};
static_assert(sizeof(SmRtDispatchParams) == 256, "SmRtDispatchParams must be 256B");
static_assert(offsetof(SmRtDispatchParams, miss_addr) == 24,  "SmRtDispatchParams::miss_addr offset");
static_assert(offsetof(SmRtDispatchParams, hit_addr)  == 48,  "SmRtDispatchParams::hit_addr offset");
static_assert(offsetof(SmRtDispatchParams, call_addr) == 72,  "SmRtDispatchParams::call_addr offset");
static_assert(offsetof(SmRtDispatchParams, width)     == 96,  "SmRtDispatchParams::width offset");
static_assert(offsetof(SmRtDispatchParams, depth)     == 104, "SmRtDispatchParams::depth offset");

struct SmAccelerationStructure {
    SmBuffer* buf = nullptr;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    VkDeviceAddress bda = 0;
    VkAccelerationStructureTypeKHR type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    uint32_t handle_slot = 0xFFFFFFFFu; // 16-byte slot in SmRtEngine::as_handle_slab
    uint32_t last_leaf_count = 0u;      // updated on build for TLAS bottom-level pointer count query
    // Cross-ICD overflow backing when target SMRast-RT BVH exceeds recorded HW AS buffer size
    VkBuffer overflow_buf = VK_NULL_HANDLE;
    VkDeviceMemory overflow_mem = VK_NULL_HANDLE;
    VkDeviceSize overflow_cap = 0;
    VkDeviceAddress overflow_bda = 0;
};

struct SmMicromap {
    SmBuffer* buf = nullptr;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    VkDeviceAddress bda = 0;
    VkMicromapTypeEXT type = VK_MICROMAP_TYPE_OPACITY_MICROMAP_EXT;
    uint32_t total_tris = 0u;
    uint32_t total_data_bytes = 0u;
    VkDeviceSize built_size = 0;
};

struct SmDeferredOperation {
    VkResult status = VK_SUCCESS;
};

struct SmRtEngine {
    bool initialized = false;
    bool ready = false;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline leaf_pipe = VK_NULL_HANDLE;
    VkPipeline morton_pipe = VK_NULL_HANDLE;
    VkPipeline sort_pipe = VK_NULL_HANDLE;
    VkPipeline lbvh_pipe = VK_NULL_HANDLE;
    VkPipeline omm_pipe = VK_NULL_HANDLE;
    VkPipeline ind_pipe = VK_NULL_HANDLE;
    // Shared host-visible slab storing { uint64_t as_bda; uint64_t pad; } for AS descriptor shadowing
    static constexpr uint32_t MAX_AS_HANDLES = 32768u;
    VkBuffer as_handle_slab = VK_NULL_HANDLE;
    VkDeviceMemory as_handle_mem = VK_NULL_HANDLE;
    uint64_t* as_handle_ptr = nullptr;
    uint32_t as_handle_next = 1u; // slot 0 = null AS (bda = 0)
    std::vector<uint32_t> as_handle_free;
    // RT pipeline dispatch ring (params + indirect dispatch commands)
    static constexpr uint32_t MAX_RT_DISPATCH_SLOTS = 2048u;
    VkDescriptorSetLayout rt_params_dsl = VK_NULL_HANDLE;
    VkDescriptorPool rt_params_pool = VK_NULL_HANDLE;
    VkDescriptorSet rt_params_ds = VK_NULL_HANDLE;
    VkBuffer rt_params_buf = VK_NULL_HANDLE;
    VkDeviceMemory rt_params_mem = VK_NULL_HANDLE;
    uint8_t* rt_params_ptr = nullptr;
    uint64_t rt_params_bda = 0;
    VkBuffer rt_ind_disp_buf = VK_NULL_HANDLE;
    VkDeviceMemory rt_ind_disp_mem = VK_NULL_HANDLE;
    uint64_t rt_ind_disp_bda = 0;
    smrast::icd::MonotonicRing rt_dispatch_ring;
    // Retired AS overflow allocations freed cleanly at device destroy (never freed while GPU in-flight)
    std::vector<std::pair<VkBuffer, VkDeviceMemory>> retired_overflow_bufs;
    std::mutex rt_mtx;
};

// Lifecycle
bool sm_rt_enabled();
void sm_rt_init_slab(SmDevice* dev);
bool sm_rt_ensure_pipelines(SmDevice* dev);
void sm_rt_destroy(SmDevice* dev);
VkDescriptorBufferInfo sm_rt_get_as_desc_buf(SmDevice* dev, VkAccelerationStructureKHR as_h);

// SPIR-V RayQuery / PosFetch / SER lowering (for both Compute & Graphics shaders)
bool sm_spirv_uses_ray_query(const uint32_t* words, size_t word_count);
bool sm_lower_ray_query_spirv(std::vector<uint32_t>& spv, uint32_t spv_stage_hint = 0u);

// Vulkan KHR RT entrypoints
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateDeferredOperationKHR(VkDevice d, const VkAllocationCallbacks*, VkDeferredOperationKHR* out);
VKAPI_ATTR void     VKAPI_CALL sm_DestroyDeferredOperationKHR(VkDevice d, VkDeferredOperationKHR op, const VkAllocationCallbacks*);
VKAPI_ATTR uint32_t VKAPI_CALL sm_GetDeferredOperationMaxConcurrencyKHR(VkDevice d, VkDeferredOperationKHR op);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetDeferredOperationResultKHR(VkDevice d, VkDeferredOperationKHR op);
VKAPI_ATTR VkResult VKAPI_CALL sm_DeferredOperationJoinKHR(VkDevice d, VkDeferredOperationKHR op);

VKAPI_ATTR void     VKAPI_CALL sm_GetAccelerationStructureBuildSizesKHR(
    VkDevice d, VkAccelerationStructureBuildTypeKHR buildType,
    const VkAccelerationStructureBuildGeometryInfoKHR* pBuildInfo,
    const uint32_t* pMaxPrimitiveCounts,
    VkAccelerationStructureBuildSizesInfoKHR* pSizeInfo);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateAccelerationStructureKHR(
    VkDevice d, const VkAccelerationStructureCreateInfoKHR* pCreateInfo,
    const VkAllocationCallbacks*, VkAccelerationStructureKHR* pAccelerationStructure);
VKAPI_ATTR void     VKAPI_CALL sm_DestroyAccelerationStructureKHR(
    VkDevice d, VkAccelerationStructureKHR as, const VkAllocationCallbacks*);
VKAPI_ATTR VkDeviceAddress VKAPI_CALL sm_GetAccelerationStructureDeviceAddressKHR(
    VkDevice d, const VkAccelerationStructureDeviceAddressInfoKHR* pInfo);
VKAPI_ATTR void     VKAPI_CALL sm_CmdBuildAccelerationStructuresKHR(
    VkCommandBuffer cb, uint32_t infoCount,
    const VkAccelerationStructureBuildGeometryInfoKHR* pInfos,
    const VkAccelerationStructureBuildRangeInfoKHR* const* ppBuildRangeInfos);
VKAPI_ATTR void     VKAPI_CALL sm_CmdBuildAccelerationStructuresIndirectKHR(
    VkCommandBuffer cb, uint32_t infoCount,
    const VkAccelerationStructureBuildGeometryInfoKHR* pInfos,
    const VkDeviceAddress* pIndirectDeviceAddresses,
    const uint32_t* pIndirectStrides,
    const uint32_t* const* ppMaxPrimitiveCounts);
VKAPI_ATTR void     VKAPI_CALL sm_CmdCopyAccelerationStructureKHR(
    VkCommandBuffer cb, const VkCopyAccelerationStructureInfoKHR* pInfo);
VKAPI_ATTR void     VKAPI_CALL sm_CmdWriteAccelerationStructuresPropertiesKHR(
    VkCommandBuffer cb, uint32_t accelerationStructureCount,
    const VkAccelerationStructureKHR* pAccelerationStructures,
    VkQueryType queryType, VkQueryPool queryPool, uint32_t firstQuery);
VKAPI_ATTR void     VKAPI_CALL sm_GetDeviceAccelerationStructureCompatibilityKHR(
    VkDevice d, const VkAccelerationStructureVersionInfoKHR* pVersionInfo,
    VkAccelerationStructureCompatibilityKHR* pCompatibility);

// VK_KHR_ray_tracing_pipeline + VK_KHR_ray_tracing_maintenance1 entrypoints
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateRayTracingPipelinesKHR(
    VkDevice d, VkDeferredOperationKHR deferredOp, VkPipelineCache cache,
    uint32_t createInfoCount, const VkRayTracingPipelineCreateInfoKHR* pCreateInfos,
    const VkAllocationCallbacks*, VkPipeline* pPipelines);
VKAPI_ATTR VkResult VKAPI_CALL sm_GetRayTracingShaderGroupHandlesKHR(
    VkDevice d, VkPipeline pipeline, uint32_t firstGroup, uint32_t groupCount,
    size_t dataSize, void* pData);
VKAPI_ATTR VkDeviceSize VKAPI_CALL sm_GetRayTracingShaderGroupStackSizeKHR(
    VkDevice d, VkPipeline pipeline, uint32_t group, VkShaderGroupShaderKHR groupShader);
VKAPI_ATTR void     VKAPI_CALL sm_CmdSetRayTracingPipelineStackSizeKHR(
    VkCommandBuffer cb, uint32_t pipelineStackSize);
VKAPI_ATTR void     VKAPI_CALL sm_CmdTraceRaysKHR(
    VkCommandBuffer cb,
    const VkStridedDeviceAddressRegionKHR* pRaygenShaderBindingTable,
    const VkStridedDeviceAddressRegionKHR* pMissShaderBindingTable,
    const VkStridedDeviceAddressRegionKHR* pHitShaderBindingTable,
    const VkStridedDeviceAddressRegionKHR* pCallableShaderBindingTable,
    uint32_t width, uint32_t height, uint32_t depth);
VKAPI_ATTR void     VKAPI_CALL sm_CmdTraceRaysIndirectKHR(
    VkCommandBuffer cb,
    const VkStridedDeviceAddressRegionKHR* pRaygenShaderBindingTable,
    const VkStridedDeviceAddressRegionKHR* pMissShaderBindingTable,
    const VkStridedDeviceAddressRegionKHR* pHitShaderBindingTable,
    const VkStridedDeviceAddressRegionKHR* pCallableShaderBindingTable,
    VkDeviceAddress indirectDeviceAddress);
VKAPI_ATTR void     VKAPI_CALL sm_CmdTraceRaysIndirect2KHR(
    VkCommandBuffer cb, VkDeviceAddress indirectDeviceAddress);

// VK_EXT_opacity_micromap entrypoints
VKAPI_ATTR void     VKAPI_CALL sm_GetMicromapBuildSizesEXT(
    VkDevice d, VkAccelerationStructureBuildTypeKHR buildType,
    const VkMicromapBuildInfoEXT* pBuildInfo, VkMicromapBuildSizesInfoEXT* pSizeInfo);
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateMicromapEXT(
    VkDevice d, const VkMicromapCreateInfoEXT* pCreateInfo,
    const VkAllocationCallbacks*, VkMicromapEXT* pMicromap);
VKAPI_ATTR void     VKAPI_CALL sm_DestroyMicromapEXT(
    VkDevice d, VkMicromapEXT micromap, const VkAllocationCallbacks*);
VKAPI_ATTR void     VKAPI_CALL sm_CmdBuildMicromapsEXT(
    VkCommandBuffer cb, uint32_t infoCount, const VkMicromapBuildInfoEXT* pInfos);
VKAPI_ATTR VkResult VKAPI_CALL sm_BuildMicromapsEXT(
    VkDevice d, VkDeferredOperationKHR deferredOp, uint32_t infoCount, const VkMicromapBuildInfoEXT* pInfos);
VKAPI_ATTR void     VKAPI_CALL sm_CmdCopyMicromapEXT(
    VkCommandBuffer cb, const VkCopyMicromapInfoEXT* pInfo);
VKAPI_ATTR VkResult VKAPI_CALL sm_CopyMicromapEXT(
    VkDevice d, VkDeferredOperationKHR deferredOp, const VkCopyMicromapInfoEXT* pInfo);
VKAPI_ATTR void     VKAPI_CALL sm_CmdCopyMicromapToMemoryEXT(
    VkCommandBuffer cb, const VkCopyMicromapToMemoryInfoEXT* pInfo);
VKAPI_ATTR VkResult VKAPI_CALL sm_CopyMicromapToMemoryEXT(
    VkDevice d, VkDeferredOperationKHR deferredOp, const VkCopyMicromapToMemoryInfoEXT* pInfo);
VKAPI_ATTR void     VKAPI_CALL sm_CmdCopyMemoryToMicromapEXT(
    VkCommandBuffer cb, const VkCopyMemoryToMicromapInfoEXT* pInfo);
VKAPI_ATTR VkResult VKAPI_CALL sm_CopyMemoryToMicromapEXT(
    VkDevice d, VkDeferredOperationKHR deferredOp, const VkCopyMemoryToMicromapInfoEXT* pInfo);
VKAPI_ATTR void     VKAPI_CALL sm_CmdWriteMicromapsPropertiesEXT(
    VkCommandBuffer cb, uint32_t micromapCount, const VkMicromapEXT* pMicromaps,
    VkQueryType queryType, VkQueryPool queryPool, uint32_t firstQuery);
VKAPI_ATTR VkResult VKAPI_CALL sm_WriteMicromapsPropertiesEXT(
    VkDevice d, uint32_t micromapCount, const VkMicromapEXT* pMicromaps,
    VkQueryType queryType, size_t dataSize, void* pData, size_t stride);
VKAPI_ATTR void     VKAPI_CALL sm_GetDeviceMicromapCompatibilityEXT(
    VkDevice d, const VkMicromapVersionInfoEXT* pVersionInfo,
    VkAccelerationStructureCompatibilityKHR* pCompatibility);
