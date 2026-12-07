#pragma once
#include <vulkan/vulkan.h>
#include <cstdint>
#include <vector>
#include <mutex>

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

struct SmAccelerationStructure {
    SmBuffer* buf = nullptr;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    VkDeviceAddress bda = 0;
    VkAccelerationStructureTypeKHR type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    uint32_t handle_slot = 0xFFFFFFFFu; // 16-byte slot in SmRtEngine::as_handle_slab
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
    // Shared host-visible slab storing { uint64_t as_bda; uint64_t pad; } for AS descriptor shadowing
    static constexpr uint32_t MAX_AS_HANDLES = 32768u;
    VkBuffer as_handle_slab = VK_NULL_HANDLE;
    VkDeviceMemory as_handle_mem = VK_NULL_HANDLE;
    uint64_t* as_handle_ptr = nullptr;
    uint32_t as_handle_next = 1u; // slot 0 = null AS (bda = 0)
    std::vector<uint32_t> as_handle_free;
    std::mutex rt_mtx;
};

// Lifecycle
bool sm_rt_enabled();
void sm_rt_init_slab(SmDevice* dev);
bool sm_rt_ensure_pipelines(SmDevice* dev);
void sm_rt_destroy(SmDevice* dev);
VkDescriptorBufferInfo sm_rt_get_as_desc_buf(SmDevice* dev, VkAccelerationStructureKHR as_h);

// SPIR-V RayQuery lowering (for both Compute & Graphics shaders)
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

// VK_KHR_ray_tracing_pipeline entrypoints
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
