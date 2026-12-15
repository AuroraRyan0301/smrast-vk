#pragma once
// smrast_internal.h — SmRast-VK v0.3: Vulkan 1.3 Graphics-on-Compute Wrapper ICD for H20 / H100 / MI300X
// Runs 100% on backend VK_QUEUE_COMPUTE_BIT (zero hardware rasterizer, ROP, or RT Core touched!)
// Features: CUDARaster 16x16 binning + CuRast 64-bit atomic VisBuf + cuRE/RetroWarp shared-mem fine rasterizer,
//           MRT (up to 4 Color Attachments + HDR RGBA16F/R11G11B10F/R32F/RGBA32F), GPU-Driven DrawIndirect,
//           Sutherland-Hodgman Near-Plane Clipper, In-Process libshaderc Lowering, Zero-Copy MIT-SHM WSI!

#define VK_USE_PLATFORM_XCB_KHR
#define VK_USE_PLATFORM_XLIB_KHR
#include <vulkan/vulkan.h>
#include <vulkan/vk_icd.h>
#include <xcb/shm.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "smrast_flags.h"
#include "smrast_config.h"
#include "smrast_batch_plan.h"
#include "smrast_caps.h"
#include "smrast_dispatch.h"
#include "smrast_spirv_ir.h"
#include "smrast_hopper_ptx.h"
#include "smrast_rt.h"

#ifndef ICD_LOADER_MAGIC
#define ICD_LOADER_MAGIC 0x01CDC0DE
#endif

#ifndef VK_KHR_dynamic_rendering_local_read
#define VK_KHR_dynamic_rendering_local_read 1
#define VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME "VK_KHR_dynamic_rendering_local_read"
#define VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR ((VkImageLayout)1000232000)
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR ((VkStructureType)1000232000)
#define VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR ((VkStructureType)1000232001)
#define VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO_KHR ((VkStructureType)1000232002)
typedef struct VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR {
    VkStructureType sType;
    void*           pNext;
    VkBool32        dynamicRenderingLocalRead;
} VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR;
typedef struct VkRenderingAttachmentLocationInfoKHR {
    VkStructureType sType;
    const void*     pNext;
    uint32_t        colorAttachmentCount;
    const uint32_t* pColorAttachmentLocations;
} VkRenderingAttachmentLocationInfoKHR;
typedef struct VkRenderingInputAttachmentIndexInfoKHR {
    VkStructureType sType;
    const void*     pNext;
    uint32_t        colorAttachmentCount;
    const uint32_t* pColorAttachmentInputIndices;
    const uint32_t* pDepthInputAttachmentIndex;
    const uint32_t* pStencilInputAttachmentIndex;
} VkRenderingInputAttachmentIndexInfoKHR;
#endif

// Compat definitions for VK_EXT_ray_tracing_invocation_reorder (added after Vulkan 1.3.275)
#ifndef VK_EXT_ray_tracing_invocation_reorder
#define VK_EXT_ray_tracing_invocation_reorder 1
#define VK_EXT_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME "VK_EXT_ray_tracing_invocation_reorder"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_EXT   ((VkStructureType)1000581000)
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_PROPERTIES_EXT ((VkStructureType)1000581001)
typedef VkRayTracingInvocationReorderModeNV VkRayTracingInvocationReorderModeEXT;
#define VK_RAY_TRACING_INVOCATION_REORDER_MODE_NONE_EXT    VK_RAY_TRACING_INVOCATION_REORDER_MODE_NONE_NV
#define VK_RAY_TRACING_INVOCATION_REORDER_MODE_REORDER_EXT VK_RAY_TRACING_INVOCATION_REORDER_MODE_REORDER_NV
typedef struct VkPhysicalDeviceRayTracingInvocationReorderFeaturesEXT {
    VkStructureType sType;
    void*           pNext;
    VkBool32        rayTracingInvocationReorder;
} VkPhysicalDeviceRayTracingInvocationReorderFeaturesEXT;
typedef struct VkPhysicalDeviceRayTracingInvocationReorderPropertiesEXT {
    VkStructureType                      sType;
    void*                                pNext;
    VkRayTracingInvocationReorderModeEXT rayTracingInvocationReorderReorderingHint;
    uint32_t                             maxShaderBindingTableRecordIndex;
} VkPhysicalDeviceRayTracingInvocationReorderPropertiesEXT;
#endif

// Compat definitions for Wave A4 Vulkan 1.4 / KHR compute/SPIR-V extensions (added after Vulkan 1.3.275)
#ifndef VK_KHR_compute_shader_derivatives
#define VK_KHR_compute_shader_derivatives 1
#define VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME "VK_KHR_compute_shader_derivatives"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR   ((VkStructureType)1000201000)
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_PROPERTIES_KHR ((VkStructureType)1000511000)
typedef VkPhysicalDeviceComputeShaderDerivativesFeaturesNV VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR;
typedef struct VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR {
    VkStructureType sType;
    void*           pNext;
    VkBool32        meshAndTaskShaderDerivatives;
} VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR;
#endif

#ifndef VK_KHR_shader_quad_control
#define VK_KHR_shader_quad_control 1
#define VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME "VK_KHR_shader_quad_control"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR ((VkStructureType)1000235000)
typedef struct VkPhysicalDeviceShaderQuadControlFeaturesKHR {
    VkStructureType sType;
    void*           pNext;
    VkBool32        shaderQuadControl;
} VkPhysicalDeviceShaderQuadControlFeaturesKHR;
#endif

#ifndef VK_KHR_shader_maximal_reconvergence
#define VK_KHR_shader_maximal_reconvergence 1
#define VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME "VK_KHR_shader_maximal_reconvergence"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR ((VkStructureType)1000434000)
typedef struct VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR {
    VkStructureType sType;
    void*           pNext;
    VkBool32        shaderMaximalReconvergence;
} VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR;
#endif

#ifndef VK_KHR_shader_float_controls2
#define VK_KHR_shader_float_controls2 1
#define VK_KHR_SHADER_FLOAT_CONTROLS_2_EXTENSION_NAME "VK_KHR_shader_float_controls2"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR ((VkStructureType)1000528000)
typedef struct VkPhysicalDeviceShaderFloatControls2FeaturesKHR {
    VkStructureType sType;
    void*           pNext;
    VkBool32        shaderFloatControls2;
} VkPhysicalDeviceShaderFloatControls2FeaturesKHR;
#endif

#ifndef VK_KHR_shader_subgroup_rotate
#define VK_KHR_shader_subgroup_rotate 1
#define VK_KHR_SHADER_SUBGROUP_ROTATE_EXTENSION_NAME "VK_KHR_shader_subgroup_rotate"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR ((VkStructureType)1000416000)
#define VK_SUBGROUP_FEATURE_ROTATE_BIT_KHR           ((VkSubgroupFeatureFlagBits)0x00000200)
#define VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT_KHR ((VkSubgroupFeatureFlagBits)0x00000400)
typedef struct VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR {
    VkStructureType sType;
    void*           pNext;
    VkBool32        shaderSubgroupRotate;
    VkBool32        shaderSubgroupRotateClustered;
} VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR;
#endif

#ifndef VK_KHR_shader_expect_assume
#define VK_KHR_shader_expect_assume 1
#define VK_KHR_SHADER_EXPECT_ASSUME_EXTENSION_NAME "VK_KHR_shader_expect_assume"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR ((VkStructureType)1000544000)
typedef struct VkPhysicalDeviceShaderExpectAssumeFeaturesKHR {
    VkStructureType sType;
    void*           pNext;
    VkBool32        shaderExpectAssume;
} VkPhysicalDeviceShaderExpectAssumeFeaturesKHR;
#endif

static constexpr uint32_t SM_MAX_MRT            = 8;
static constexpr uint32_t SM_MAX_VARYINGS       = 15;
static constexpr uint32_t SM_VERT_STRIDE_VEC4   = 1 + SM_MAX_VARYINGS; // 16 vec4 = 256 bytes
static constexpr uint32_t SM_MAX_DRAW_VERTS     = 6 * 1024 * 1024;     // 6.29M regular verts/draw (>2M tris!)
static constexpr uint32_t SM_MAX_VERTS_PER_DRAW = 7 * 1024 * 1024;     // +1M near-clipped verts
static constexpr uint32_t SM_MAX_DRAW_TRIS      = 2100000;             // 2.1M regular tris/draw
static constexpr uint32_t SM_MAX_TRIS_PER_DRAW  = 2500000;             // +400K near-clipped tris
static constexpr uint32_t SM_MAX_TRIS_PER_TILE  = 2048;                // 2048 macro tris/tile
static constexpr uint32_t SM_MAX_VTX_BINDINGS   = 8;

// Render-Target Format Encoding shared between Host & Compute Shaders:
// 0=RGBA8_UNORM, 1=BGRA8_UNORM, 2=RGBA8_SRGB, 3=BGRA8_SRGB,
// 4=RGBA16_SFLOAT (8B), 5=B10G11R11_UFLOAT (4B), 6=R32_SFLOAT (4B),
// 7=RG16_SFLOAT (4B), 8=RGBA32_SFLOAT (16B), 9=A2B10G10R10_UNORM (4B),
// 10=RG32_SFLOAT (8B), 11=R32_UINT/SINT (4B), 12=RGBA8_SNORM (4B),
// 13=RG16_UNORM (4B), 14=RG16_SNORM (4B), 15=RGBA16_UNORM (8B), 16=RGBA16_SNORM (8B),
// 17=R8_UNORM/UINT/SINT (1B), 18=RG8_UNORM (2B), 19=R16_SFLOAT (2B), 20=R16_UNORM/UINT/SINT (2B),
// 21=R8_SNORM (1B), 22=RG8_SNORM (2B), 23=R16_SNORM (2B), 24=RG8_UINT/SINT (2B),
// 25=RGBA8_UINT/SINT (4B), 26=RG16_UINT/SINT (4B), 27=RGBA16_UINT/SINT (8B),
// 28=RG32_UINT/SINT (8B), 29=RGBA32_UINT/SINT (16B), 30=A2B10G10R10_UINT (4B),
// 31=R5G6B5_UNORM (2B), 32=R4G4B4A4/B4G4R4A4_UNORM (2B)
static constexpr VkFormat SM_VK_FORMAT_A8_UNORM = (VkFormat)1000470001;

static inline uint32_t sm_format_code(VkFormat f) {
    switch (f) {
        case VK_FORMAT_B8G8R8A8_UNORM:          return 1u;
        case VK_FORMAT_R8G8B8A8_SRGB:           return 2u;
        case VK_FORMAT_B8G8R8A8_SRGB:           return 3u;
        case VK_FORMAT_R16G16B16A16_SFLOAT:     return 4u;
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return 5u;
        case VK_FORMAT_R32_SFLOAT:              return 6u;
        case VK_FORMAT_R16G16_SFLOAT:           return 7u;
        case VK_FORMAT_R32G32B32A32_SFLOAT:     return 8u;
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:return 9u;
        case VK_FORMAT_R32G32_SFLOAT:           return 10u;
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32_SINT:                return 11u;
        case VK_FORMAT_R8G8B8A8_SNORM:          return 12u;
        case VK_FORMAT_R16G16_UNORM:            return 13u;
        case VK_FORMAT_R16G16_SNORM:            return 14u;
        case VK_FORMAT_R16G16B16A16_UNORM:      return 15u;
        case VK_FORMAT_R16G16B16A16_SNORM:      return 16u;
        case VK_FORMAT_R8_UNORM:
        case SM_VK_FORMAT_A8_UNORM:
        case VK_FORMAT_R8_SRGB:
        case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8_SINT:                 return 17u;
        case VK_FORMAT_R8_SNORM:                return 21u;
        case VK_FORMAT_R8G8_UNORM:              return 18u;
        case VK_FORMAT_R8G8_SNORM:              return 22u;
        case VK_FORMAT_R16_SFLOAT:              return 19u;
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16_SINT:                return 20u;
        case VK_FORMAT_R16_SNORM:               return 23u;
        case VK_FORMAT_R8G8_UINT:
        case VK_FORMAT_R8G8_SINT:               return 24u;
        case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_R8G8B8A8_SINT:           return 25u;
        case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16_SINT:             return 26u;
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16G16B16A16_SINT:       return 27u;
        case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32_SINT:             return 28u;
        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_R32G32B32A32_SINT:       return 29u;
        case VK_FORMAT_A2B10G10R10_UINT_PACK32: return 30u;
        case VK_FORMAT_R5G6B5_UNORM_PACK16:     return 31u;
        case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
        case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
        case VK_FORMAT_A4R4G4B4_UNORM_PACK16:
        case VK_FORMAT_A4B4G4R4_UNORM_PACK16:   return 32u;
        default:                                return 0u;
    }
}
static inline bool sm_format_is_supported_color_rt(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SRGB:  case VK_FORMAT_B8G8R8A8_SRGB:
        case VK_FORMAT_R8G8B8A8_SNORM: case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT: case VK_FORMAT_R8_SRGB:
        case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16_SNORM: case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT: case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R16G16_SNORM: case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R16G16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_SNORM: case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT: case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT: case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32: case VK_FORMAT_A2B10G10R10_UNORM_PACK32: case VK_FORMAT_A2B10G10R10_UINT_PACK32:
        case VK_FORMAT_R5G6B5_UNORM_PACK16: case VK_FORMAT_R4G4B4A4_UNORM_PACK16: case VK_FORMAT_B4G4R4A4_UNORM_PACK16:
        case VK_FORMAT_A4R4G4B4_UNORM_PACK16: case VK_FORMAT_A4B4G4R4_UNORM_PACK16:
            return true;
        default: return false;
    }
}
static inline bool sm_format_is_integer(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT:
        case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT:
        case VK_FORMAT_A2B10G10R10_UINT_PACK32:
            return true;
        default: return false;
    }
}
static inline uint32_t sm_format_bpp_code(VkFormat f) {
    uint32_t c = sm_format_code(f);
    if (c == 4u || c == 10u || c == 15u || c == 16u || c == 27u || c == 28u) return 1u; // 8 bytes/px (2 u32)
    if (c == 8u || c == 29u)                                                 return 2u; // 16 bytes/px (4 u32)
    if (c == 17u || c == 21u)                                                return 3u; // 1 byte/px
    if (c == 18u || c == 19u || c == 20u || c == 22u || c == 23u || c == 24u || c == 31u || c == 32u) return 4u; // 2 bytes/px
    return 0u;                                                                          // 4 bytes/px (1 u32)
}
static inline uint32_t sm_format_bpp(VkFormat f) {
    uint32_t bc = sm_format_bpp_code(f);
    if (bc == 1u) return 8u;
    if (bc == 2u) return 16u;
    if (bc == 3u) return 1u;
    if (bc == 4u) return 2u;
    return 4u;
}
static inline uint32_t sm_format_exact_bpp(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8_UNORM: case SM_VK_FORMAT_A8_UNORM: case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT: case VK_FORMAT_R8_SRGB:
            return 1u;
        case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16_SNORM: case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT: case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R5G6B5_UNORM_PACK16: case VK_FORMAT_A1R5G5B5_UNORM_PACK16: case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
        case VK_FORMAT_B4G4R4A4_UNORM_PACK16: case VK_FORMAT_A4R4G4B4_UNORM_PACK16: case VK_FORMAT_A4B4G4R4_UNORM_PACK16: case VK_FORMAT_D16_UNORM:
            return 2u;
        case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_SNORM: case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32_SFLOAT:
            return 8u;
        case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT: case VK_FORMAT_R32G32B32A32_SFLOAT:
            return 16u;
        default:
            return 4u;
    }
}

struct SmInstance;
struct SmPhysicalDevice;
struct SmDevice;
struct SmQueue;
struct SmCommandBuffer;

struct BackendInstFns {
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkCreateInstance CreateInstance = nullptr;
    PFN_vkDestroyInstance DestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices = nullptr;
    PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2 = nullptr;
    PFN_vkGetPhysicalDeviceFeatures GetPhysicalDeviceFeatures = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 GetPhysicalDeviceFeatures2 = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties2 GetPhysicalDeviceQueueFamilyProperties2 = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties2 GetPhysicalDeviceMemoryProperties2 = nullptr;
    PFN_vkGetPhysicalDeviceFormatProperties GetPhysicalDeviceFormatProperties = nullptr;
    PFN_vkGetPhysicalDeviceFormatProperties2 GetPhysicalDeviceFormatProperties2 = nullptr;
    PFN_vkGetPhysicalDeviceImageFormatProperties GetPhysicalDeviceImageFormatProperties = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties = nullptr;
    PFN_vkCreateDevice CreateDevice = nullptr;
    PFN_vkGetDeviceProcAddr GetDeviceProcAddr = nullptr;
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR GetPhysicalDeviceCooperativeMatrixPropertiesKHR = nullptr;
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesNV  GetPhysicalDeviceCooperativeMatrixPropertiesNV  = nullptr;
};

struct BackendDevFns {
    PFN_vkDestroyDevice DestroyDevice = nullptr;
    PFN_vkGetDeviceQueue GetDeviceQueue = nullptr;
    PFN_vkDeviceWaitIdle DeviceWaitIdle = nullptr;
    PFN_vkQueueSubmit QueueSubmit = nullptr;
    PFN_vkQueueSubmit2 QueueSubmit2 = nullptr;
    PFN_vkQueueBindSparse QueueBindSparse = nullptr;
    PFN_vkQueueWaitIdle QueueWaitIdle = nullptr;

    PFN_vkAllocateMemory AllocateMemory = nullptr;
    PFN_vkFreeMemory FreeMemory = nullptr;
    PFN_vkMapMemory MapMemory = nullptr;
    PFN_vkUnmapMemory UnmapMemory = nullptr;
    PFN_vkFlushMappedMemoryRanges FlushMappedMemoryRanges = nullptr;
    PFN_vkInvalidateMappedMemoryRanges InvalidateMappedMemoryRanges = nullptr;

    PFN_vkCreateBuffer CreateBuffer = nullptr;
    PFN_vkDestroyBuffer DestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements = nullptr;
    PFN_vkBindBufferMemory BindBufferMemory = nullptr;

    PFN_vkCreateImage CreateImage = nullptr;
    PFN_vkDestroyImage DestroyImage = nullptr;
    PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements = nullptr;
    PFN_vkBindImageMemory BindImageMemory = nullptr;
    PFN_vkGetImageSubresourceLayout GetImageSubresourceLayout = nullptr;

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
    PFN_vkCreateComputePipelines CreateComputePipelines = nullptr;
    PFN_vkDestroyPipeline DestroyPipeline = nullptr;
    PFN_vkCreatePipelineCache CreatePipelineCache = nullptr;
    PFN_vkDestroyPipelineCache DestroyPipelineCache = nullptr;
    PFN_vkGetPipelineCacheData GetPipelineCacheData = nullptr;

    PFN_vkCreateDescriptorPool CreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool DestroyDescriptorPool = nullptr;
    PFN_vkResetDescriptorPool ResetDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets AllocateDescriptorSets = nullptr;
    PFN_vkFreeDescriptorSets FreeDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets UpdateDescriptorSets = nullptr;

    PFN_vkCreateCommandPool CreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool DestroyCommandPool = nullptr;
    PFN_vkResetCommandPool ResetCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers = nullptr;
    PFN_vkFreeCommandBuffers FreeCommandBuffers = nullptr;
    PFN_vkBeginCommandBuffer BeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer EndCommandBuffer = nullptr;
    PFN_vkResetCommandBuffer ResetCommandBuffer = nullptr;

    PFN_vkCreateFence CreateFence = nullptr;
    PFN_vkDestroyFence DestroyFence = nullptr;
    PFN_vkResetFences ResetFences = nullptr;
    PFN_vkGetFenceStatus GetFenceStatus = nullptr;
    PFN_vkWaitForFences WaitForFences = nullptr;
    PFN_vkCreateSemaphore CreateSemaphore = nullptr;
    PFN_vkDestroySemaphore DestroySemaphore = nullptr;
    PFN_vkGetSemaphoreCounterValue GetSemaphoreCounterValue = nullptr;
    PFN_vkWaitSemaphores WaitSemaphores = nullptr;
    PFN_vkSignalSemaphore SignalSemaphore = nullptr;
    PFN_vkCreateEvent CreateEvent = nullptr;
    PFN_vkDestroyEvent DestroyEvent = nullptr;
    PFN_vkGetEventStatus GetEventStatus = nullptr;
    PFN_vkSetEvent SetEvent = nullptr;
    PFN_vkResetEvent ResetEvent = nullptr;
    PFN_vkCreateQueryPool CreateQueryPool = nullptr;
    PFN_vkCreateBufferView CreateBufferView = nullptr;
    PFN_vkDestroyBufferView DestroyBufferView = nullptr;

    PFN_vkCmdBindPipeline CmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets CmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants CmdPushConstants = nullptr;
    PFN_vkCmdPushDescriptorSetKHR CmdPushDescriptorSetKHR = nullptr;
    PFN_vkCmdDispatch CmdDispatch = nullptr;
    PFN_vkCmdDispatchIndirect CmdDispatchIndirect = nullptr;
    PFN_vkCmdCopyBuffer CmdCopyBuffer = nullptr;
    PFN_vkCmdCopyImage CmdCopyImage = nullptr;
    PFN_vkCmdCopyBufferToImage CmdCopyBufferToImage = nullptr;
    PFN_vkCmdCopyImageToBuffer CmdCopyImageToBuffer = nullptr;
    PFN_vkCmdFillBuffer CmdFillBuffer = nullptr;
    PFN_vkCmdUpdateBuffer CmdUpdateBuffer = nullptr;
    PFN_vkCmdClearColorImage CmdClearColorImage = nullptr;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier = nullptr;
    PFN_vkCmdWriteTimestamp CmdWriteTimestamp = nullptr;
    PFN_vkCmdWriteTimestamp2 CmdWriteTimestamp2 = nullptr;
    PFN_vkGetBufferDeviceAddress GetBufferDeviceAddress = nullptr;
    PFN_vkGetBufferOpaqueCaptureAddress GetBufferOpaqueCaptureAddress = nullptr;
    PFN_vkGetDeviceMemoryOpaqueCaptureAddress GetDeviceMemoryOpaqueCaptureAddress = nullptr;
    PFN_vkCreateCuModuleNVX CreateCuModuleNVX = nullptr;
    PFN_vkDestroyCuModuleNVX DestroyCuModuleNVX = nullptr;
    PFN_vkCreateCuFunctionNVX CreateCuFunctionNVX = nullptr;
    PFN_vkDestroyCuFunctionNVX DestroyCuFunctionNVX = nullptr;
    PFN_vkCmdCuLaunchKernelNVX CmdCuLaunchKernelNVX = nullptr;
    PFN_vkGetMemoryFdKHR GetMemoryFdKHR = nullptr;
    PFN_vkGetSemaphoreFdKHR GetSemaphoreFdKHR = nullptr;
#ifdef VK_EXT_device_fault
    PFN_vkGetDeviceFaultInfoEXT GetDeviceFaultInfoEXT = nullptr;
#endif
#ifdef VK_NV_device_diagnostic_checkpoints
    PFN_vkCmdSetCheckpointNV CmdSetCheckpointNV = nullptr;
    PFN_vkGetQueueCheckpointDataNV GetQueueCheckpointDataNV = nullptr;
#endif
};

struct SmInstance {
    VK_LOADER_DATA loader_data;
    void* backend_dl = nullptr;
    BackendInstFns fn;
    VkInstance real_inst = VK_NULL_HANDLE;
    std::vector<SmPhysicalDevice*> phys_devs;
};

struct SmPhysicalDevice {
    VK_LOADER_DATA loader_data;
    SmInstance* inst = nullptr;
    VkPhysicalDevice real_pd = VK_NULL_HANDLE;
    uint32_t backend_compute_qf = 2;
    uint32_t backend_compute_qcount = 1;
    bool backend_has_sparse = false;
    SmDeviceCapabilities caps{};
    SmBackendProfile profile{};
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem_props{};
};

struct SmShaderModule {
    VkShaderModule real_mod = VK_NULL_HANDLE;
    std::vector<uint32_t> spirv;
    uint8_t bda_write_mode = 0; // 0=no BDA write, 1=push-constant-only BDA write, 2=general BDA write
    bool writes_storage_img = true; // Opt 26.2: static SPIR-V OpImageWrite / OpImageTexelPointer analysis
};

struct SmDescriptorUpdateTemplate {
    VkPipelineBindPoint bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;
    std::vector<VkDescriptorUpdateTemplateEntry> entries;
};

struct SmBuffer {
    VkBuffer real_buf = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkBufferUsageFlags usage = 0;
    uint64_t bda_addr = 0;
    VkBufferUsageFlags app_usage = 0;
    uint64_t res_id = 0;
    VkDeviceMemory bound_mem = VK_NULL_HANDLE;
    VkDeviceSize bound_off = 0;
    std::vector<VkBufferView> live_bviews; // protected by dev->mtx; O(1) cleanup on DestroyBuffer
    std::atomic<uint32_t> idx_cache_gen{0};
    std::atomic<bool> idx_cache_eligible{false};
    std::atomic<bool> app_bda_queried{false};
    // Wave 3B-4 / 3H-1: 64-chunk range-based invalidation + immutable GPU snapshot ring for indirect draws
    uint32_t idx_chunk_shift = 12u;
    std::atomic<uint64_t> idx_chunk_disabled_mask{0ULL};
    std::atomic<uint32_t> idx_chunk_gen[64] = {};
    std::atomic<uint32_t> idx_snap_slot{0};
    std::atomic_flag idx_snap_lock = ATOMIC_FLAG_INIT;
};

struct SmImage {
    VkImage real_img = VK_NULL_HANDLE;
    VkImageType image_type = VK_IMAGE_TYPE_2D;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent3D extent{1, 1, 1};
    uint32_t mip_levels = 1;
    uint32_t array_layers = 1;
    VkImageUsageFlags usage = 0;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    uint32_t msaa_scale = 1; // 2 for 2x/4x MSAA spatially packed as (2W x 2H)
    bool is_swapchain = false;
    bool is_depth = false;
    bool has_stencil = false;
    bool orig_pref_ded = false;
    bool orig_req_ded = false;
    VkMemoryRequirements orig_mr{};
    bool a8_emulated = false;
    bool attach_dirty = false;
    int32_t attach_mip = -1;
    int32_t attach_layer = -1;
    bool stencil_dirty = false;
    int32_t stencil_mip = -1;
    int32_t stencil_layer = -1;
    // v1.3 Zero-copy dedicated linear-aliased color G-Buffer & transient residency tracking
    bool linear_aliased = false;
    bool stencil_linear_aliased = false;
    bool stencil_layout_inited = false;
    bool direct_storage_ok = false;
    bool compute_sync_ok = false;
    bool is_aliased = false;
    bool has_mem_alias_overlap = false; // true ONLY when another live image overlaps [bound_off, bound_off+bound_size) on bound_mem
    VkDeviceMemory bound_mem = VK_NULL_HANDLE;
    VkDeviceSize bound_off = 0;
    VkDeviceSize bound_size = 0;
    bool ever_bound_in_ds = false;
    bool real_layout_inited = false;
    bool real_img_dirty_external = true;
    uint32_t row_stride_px = 0;
    VkDeviceSize row_pitch_bytes = 0;
    std::unordered_map<uint64_t, VkImageView> direct_img_views; // key=(fmt<<32)|(mip<<16)|layer -> cached 2D storage view
    VkBuffer attach_buf = VK_NULL_HANDLE;
    VkDeviceMemory attach_mem = VK_NULL_HANDLE;
    uint64_t attach_bda = 0;
    uint64_t attach_cu_ptr = 0;
    void*    attach_cu_ext = nullptr;
    VkBuffer hiz_buf = VK_NULL_HANDLE;
    VkDeviceMemory hiz_mem = VK_NULL_HANDLE;
    uint64_t hiz_bda = 0;
    uint64_t hiz_cu_ptr = 0;
    void*    hiz_cu_ext = nullptr;
    bool hiz_valid = false;
    bool hiz_has_occluders = false;
    uint32_t hiz_tx = 0, hiz_ty = 0;
    VkBuffer stencil_buf = VK_NULL_HANDLE;
    VkDeviceMemory stencil_mem = VK_NULL_HANDLE;
    uint64_t stencil_bda = 0;
    VkImage real_stencil_img = VK_NULL_HANDLE;
    VkDeviceMemory real_stencil_mem = VK_NULL_HANDLE;
    VkDeviceMemory real_img_mem = VK_NULL_HANDLE; // owned memory for swapchain/linear-aliased real_img
    uint64_t alias_priv_tracked_sz = 0; // non-zero when accounted in dev->alias_priv_bytes
    VkBuffer host_buf = VK_NULL_HANDLE;
    VkDeviceMemory host_mem = VK_NULL_HANDLE;
    void* host_ptr = nullptr;
    std::unordered_set<void*> ref_ds_metas; // reverse index of SmDevice::SmDsMeta* referencing this image (guarded by dev->mtx)
};

struct SmImageView {
    VkImageView real_view = VK_NULL_HANDLE;
    SmImage* image = nullptr;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t base_mip = 0;
    uint32_t level_count = 1;
    uint32_t base_layer = 0;
    uint32_t layer_count = 1;
    bool is_stencil_view = false;
    uint32_t slice_offset = 0;
    uint32_t slice_count = 1;
    VkComponentMapping components{};
    VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
    uint64_t res_id = 0;
    // v2.0 Step 4.2: Lock-free bindless 2D SAMPLED_IMAGE slot cache (eliminates per-descriptor dev->mtx locks in UpdateDescriptorSets!)
    std::atomic<uint32_t> bl_img_slot{0};
    std::atomic<uint32_t> bl_img_lay{0xFFFFFFFFu};
    std::atomic<uint32_t> bl_tex_slot{0};
    std::atomic<uint32_t> bl_tex_lay{0xFFFFFFFFu};
    std::atomic<uint64_t> bl_tex_samp{0};
    std::atomic<uint32_t> bl_tex_sgen{0};
};

struct SmSubpassDesc {
    int color_attach_idxs[SM_MAX_MRT] = {-1,-1,-1,-1,-1,-1,-1,-1};
    int resolve_attach_idxs[SM_MAX_MRT] = {-1,-1,-1,-1,-1,-1,-1,-1};
    uint32_t color_attach_count = 0;
    int depth_attach_idx = -1;
    std::vector<int> input_attach_idxs;
    uint32_t view_mask = 0;
    int vrs_attach_idx = -1;
    uint32_t vrs_texel_w = 16u;
    uint32_t vrs_texel_h = 16u;
};

struct SmRenderPass {
    std::vector<VkAttachmentDescription> attachments;
    std::vector<SmSubpassDesc> subpasses;
    int color_attach_idxs[SM_MAX_MRT] = {-1,-1,-1,-1,-1,-1,-1,-1};
    uint32_t color_attach_count = 0;
    int depth_attach_idx = -1;
};

struct SmFramebuffer {
    SmRenderPass* rp = nullptr;
    std::vector<SmImageView*> attachments;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t layers = 1;
};

struct SmDynUboDesc {
    uint32_t set = 0;
    uint32_t binding = 0;
    uint32_t dyn_slot = 0;
};

// v1.3 Cross-Material Bindless Resource Slot (promoted from per-material DescriptorSets / PushDescriptors!)
static constexpr uint32_t SM_BINDLESS_MAX_TEX    = 65536;
static constexpr uint32_t SM_BINDLESS_MAX_IMG    = 65536;
static constexpr uint32_t SM_BINDLESS_MAX_SAMP   = 4096;
static constexpr uint32_t SM_BINDLESS_MAX_IMG3D    = 2048;
static constexpr uint32_t SM_BINDLESS_MAX_CUBE     = 2048;
static constexpr uint32_t SM_BINDLESS_MAX_CUBEARR  = 1024;
static constexpr uint32_t SM_BINDLESS_MAX_UIMG3D   = 1024;
static constexpr uint32_t SM_BINDLESS_MAX_UIMG2D   = 2048;
static constexpr uint32_t SM_BINDLESS_MAX_IMG2DARR = 2048;
static constexpr uint32_t SM_BINDLESS_MAX_TBUF   = 131072; // dynamically clamped to device maxPerStageDescriptorUpdateAfterBindSampledImages!
static constexpr uint32_t SM_BINDLESS_MAX_RES    = 16;   // up to 16 texture/sampler slots per FS
static constexpr uint32_t SM_BINDLESS_MAX_UBOS   = 8;    // up to 8 BDA UBO pointers per FS (fits exact 128B!)
static constexpr uint32_t SM_MEGA_MAX_DRAWS      = 2048; // 12-bit draw_id (0..4095)
static constexpr uint32_t SM_PERSISTENT_WGS      = 156;  // 78 H20 SMs x 2 resident 256-thread WGs/SM (preemption-friendly!)

// Fixed word indices in ind_disp_buf (256 KB = 65536 uint32 words)
static constexpr uint32_t SM_DC_OVF_FS_HDR_BASE  = 4184u; // 4 surviving-hit FS headers (ovf round 1..4): 4184, 4188, 4192, 4196
static constexpr uint32_t SM_DC_PEEL_HDR_BASE    = 4200u; // 5 peel headers (iter 1..5): 4200, 4204, 4208, 4212, 4216
static constexpr uint32_t SM_DC_WS_BASE          = 4224u; // 32-word block zeroed per batch
static constexpr uint32_t SM_DC_WS_FINE_0        = 4224u;
static constexpr uint32_t SM_DC_WS_FS_0          = 4225u;
static constexpr uint32_t SM_DC_WS_HIZ           = 4226u;
static constexpr uint32_t SM_DC_WS_MEGA_BIN      = 4227u;
static constexpr uint32_t SM_DC_WS_MEGA_VS       = 4228u;
static constexpr uint32_t SM_DC_MEGA_TOTAL_TRIS  = 4229u;
static constexpr uint32_t SM_DC_MEGA_TOTAL_VERTS = 4230u;
static constexpr uint32_t SM_DC_WS_PEEL_CLEAN    = 4231u;
static constexpr uint32_t SM_DC_WS_PEEL_FINE     = 4232u; // +0..5
static constexpr uint32_t SM_DC_WS_PEEL_FS       = 4238u; // +0..5
static constexpr uint32_t SM_DC_MEGA_BIN_IND     = 4244u; // 4 words (capped persistent Mega-Bin indirect!)
static constexpr uint32_t SM_DC_MEGA_VS_IND      = 4248u; // 4 words (capped persistent Mega-VS indirect!)
static constexpr uint32_t SM_DC_PERS_TILE_IND    = 4252u; // 4 words (min(active_tiles, 156) capped persistent tile indirect!)
static constexpr uint32_t SM_DC_WS_MEGA_VS_BASE  = 4256u; // up to 512 independent VS run cursors (4256..4767)
static constexpr uint32_t SM_DC_WS_MEGA_VS_MAX   = 512u;
// v1.5 GPU-Driven Indexed VS Vertex Reuse scratch & indirect words (4800..4831)
static constexpr uint32_t SM_DC_IDX_MIN          = 4800u; // init 0xFFFFFFFFu once; self-reset by last WG
static constexpr uint32_t SM_DC_IDX_MAX          = 4801u; // init 0; self-reset by last WG
static constexpr uint32_t SM_DC_IDX_DONE         = 4802u; // init 0; self-reset by last WG
static constexpr uint32_t SM_DC_IDX_ACTIVE       = 4803u; // 1 = single-draw indexed VS reuse active
static constexpr uint32_t SM_DC_IDX_VS_IND       = 4804u; // 4 words (4804..4807): single-draw indirect VS dispatch
static constexpr uint32_t SM_DC_IDX_LO           = 4808u; // single-draw min_idx
static constexpr uint32_t SM_DC_IDX_SPAN         = 4809u; // single-draw span (= new verts_per_instance)
static constexpr uint32_t SM_DC_IDX_FIRST        = 4810u; // single-draw first_index
static constexpr uint32_t SM_DC_IDX_TYPE         = 4811u; // single-draw [0..1]=idx_type, [8]=prim_restart
static constexpr uint32_t SM_DC_IDX_BDA_LO       = 4812u; // single-draw base index buffer BDA lo
static constexpr uint32_t SM_DC_IDX_BDA_HI       = 4813u; // single-draw base index buffer BDA hi
static constexpr uint32_t SM_DC_MEGA_IDX_BDA_LO  = 4814u; // fixed BDA lo of R.mega_idx_buf (init once)
static constexpr uint32_t SM_DC_MEGA_IDX_BDA_HI  = 4815u; // fixed BDA hi of R.mega_idx_buf (init once)
static constexpr uint32_t SM_DC_IDX_MEGA_DONE    = 4816u; // init 0; self-reset by Mode 1 last WG
static constexpr uint32_t SM_DC_IDX_BYTE_OFF     = 4817u; // single-draw idx_buf_offset
static constexpr uint32_t SM_DC_OVF_FS_HDR_EXT   = 4832u; // 4 extra surviving-hit FS headers (ovf round 5..8): 4832, 4836, 4840, 4844
static constexpr uint32_t SM_DC_PEEL_HDR_EXT     = 4848u; // 4 extra peel headers (ovf round 5..8): 4848, 4852, 4856, 4860
static constexpr uint32_t SM_DC_M4_YSLICE_DONE   = 4864u; // 32 atomic self-clearing tile completion counters for Mode 4 Y-slice depth-only draws (4864..4895)
static constexpr uint32_t SM_DC_MDI_SCAN         = 4896u; // 8 CTAs x 4 words (4896..4927) generation-tagged decoupled lookback for multi-CTA smrast_mdi_compact.comp
// v1.5 / v2.0 Per-Layer Nanite Multi-FS indirect dispatch headers (128 materials!)
//   Layer 0: 5120..5631 (128 * 4 words), d2m: 5632..6143 (512 words = 2048 draws * 1B),
//   Layers 1..5: 6144..8703 (5 * 512 words) — well inside 65536-word ind_disp_buf.
static constexpr uint32_t SM_NANITE_MAX_MATS     = 128u;
static constexpr uint32_t SM_DC_NANITE_LAY_BASE  = 6144u;
static constexpr uint32_t SM_DC_NANITE_LAY_STRIDE = 512u;
static constexpr uint32_t SM_DC_NANITE_OVF_BASE  = 8704u; // up to 8 ovf rounds x 6 layers x 128 mats x 4 words = 24576 words (8704..33279)
static constexpr uint32_t SM_DC_NANITE_OVF_RSTRIDE = 3072u; // 6 * 512 words per overflow round
static constexpr uint32_t SM_DC_LAYER_MAP_BASE     = 40960u; // 16384 words (40960..57343): per-prim gl_Layer for 1-pass layered stack
static constexpr uint32_t SM_DC_LAYER_MAP_CAP      = 16384u;

enum SmBindlessResKind : uint8_t {
    SM_BL_COMBINED_2D = 1,
    SM_BL_IMG_2D      = 2,
    SM_BL_SAMPLER     = 3,
    SM_BL_UBO_BDA     = 4,
    SM_BL_TBUF_F      = 5,
    SM_BL_TBUF_U      = 6,
    SM_BL_TBUF_I      = 7,
    SM_BL_IMG_3D      = 8,
    SM_BL_IMG_CUBE    = 9,
    SM_BL_IMG_CUBEARR = 10,
    SM_BL_UIMG_3D     = 11,
    SM_BL_UIMG_2D     = 12,
    SM_BL_IMG_2DARR   = 13,
    SM_BL_SSBO_BDA    = 14,
};

struct SmBindlessSlot {
    SmBindlessResKind kind = SM_BL_COMBINED_2D;
    uint32_t set = 0;
    uint32_t binding = 0;
    uint32_t dyn_slot = 0xFFFFFFFFu; // if UNIFORM_BUFFER_DYNAMIC
    uint32_t slot_idx = 0;           // index into res_idx[0..15] or ubo_bda[0..7]
    uint32_t min_bytes = 0;          // 0 = bounds-checked vec4 array; >0 = fixed struct byte size
};

struct alignas(64) SmBindlessMatEntry {
    uint32_t res_idx[16];     // words 0..15: bindless tex2d/img2d/sampler indices
    uint32_t ubo_lo[8];       // words 16..23: FS BDA low 32 bits for up to 8 UBOs
    uint32_t ubo_hi[8];       // words 24..31: FS BDA high 32 bits for up to 8 UBOs
    uint32_t ubo_cnt[8];      // words 32..39: FS valid 16B (vec4) element count for robustBufferAccess2 BDA!
    uint32_t vs_ubo_lo[8];    // words 40..47: VS BDA low 32 bits for up to 8 UBOs (v1.9)
    uint32_t vs_ubo_hi[8];    // words 48..55: VS BDA high 32 bits for up to 8 UBOs (v1.9)
    uint32_t vs_ubo_cnt[8];   // words 56..63: VS valid 16B (vec4) element count for robustBufferAccess2 BDA!
};
static_assert(sizeof(SmBindlessMatEntry) == 256, "SmBindlessMatEntry must be 256B");
static_assert(alignof(SmBindlessMatEntry) == 64, "SmBindlessMatEntry must be 64B aligned");
static_assert(offsetof(SmBindlessMatEntry, res_idx)    == 0,   "res_idx offset");
static_assert(offsetof(SmBindlessMatEntry, ubo_lo)     == 64,  "ubo_lo offset");
static_assert(offsetof(SmBindlessMatEntry, ubo_hi)     == 96,  "ubo_hi offset");
static_assert(offsetof(SmBindlessMatEntry, ubo_cnt)    == 128, "ubo_cnt offset");
static_assert(offsetof(SmBindlessMatEntry, vs_ubo_lo)  == 160, "vs_ubo_lo offset");
static_assert(offsetof(SmBindlessMatEntry, vs_ubo_hi)  == 192, "vs_ubo_hi offset");
static_assert(offsetof(SmBindlessMatEntry, vs_ubo_cnt) == 224, "vs_ubo_cnt offset");

struct alignas(128) SmMegaDrawMeta {
    uint32_t ind_w_off;       // word 0
    uint32_t count_w_off;     // word 1
    uint32_t draw_idx;        // word 2
    uint32_t vs_ubo_slot;     // word 3
    uint32_t indexed;         // word 4
    uint32_t topo_code;       // word 5
    uint32_t bin_rflags;      // word 6
    uint32_t bin_rflags2;     // word 7
    float    vp_x, vp_y, vp_w, vp_h;        // words 8..11
    float    vp_min_d, vp_max_d;            // words 12..13
    int32_t  sc_x0, sc_y0, sc_x1, sc_y1;    // words 14..17
    float    dbias_const, dbias_slope, dbias_clamp, min_db, max_db; // words 18..22
    uint32_t total_verts;     // word 23
    uint32_t total_tris;      // word 24
    uint32_t tris_per_inst;   // word 25
    uint32_t verts_per_inst;  // word 26
    uint32_t clip_vert_base;  // word 27
    uint32_t tri_setup_base;  // word 28
    uint32_t tri_prefix_end;  // word 29 (exclusive end for O(log K) binary search!)
    uint32_t vert_prefix_end; // word 30 (exclusive end for O(log K) binary search!)
    uint32_t mat_meta_slot;   // word 31 (global slot into batch_push/dyn_off/bindless_mat)
};
static_assert(sizeof(SmMegaDrawMeta) == 128, "SmMegaDrawMeta must be 128B");
static_assert(alignof(SmMegaDrawMeta) == 128, "SmMegaDrawMeta must be 128B aligned");
static_assert(offsetof(SmMegaDrawMeta, ind_w_off)       == 0,   "ind_w_off offset");
static_assert(offsetof(SmMegaDrawMeta, bin_rflags)      == 24,  "bin_rflags offset");
static_assert(offsetof(SmMegaDrawMeta, bin_rflags2)     == 28,  "bin_rflags2 offset");
static_assert(offsetof(SmMegaDrawMeta, vp_x)            == 32,  "vp_x offset");
static_assert(offsetof(SmMegaDrawMeta, sc_x0)           == 56,  "sc_x0 offset");
static_assert(offsetof(SmMegaDrawMeta, total_verts)     == 92,  "total_verts offset");
static_assert(offsetof(SmMegaDrawMeta, total_tris)      == 96,  "total_tris offset");
static_assert(offsetof(SmMegaDrawMeta, clip_vert_base)  == 108, "clip_vert_base offset");
static_assert(offsetof(SmMegaDrawMeta, tri_setup_base)  == 112, "tri_setup_base offset");
static_assert(offsetof(SmMegaDrawMeta, tri_prefix_end)  == 116, "tri_prefix_end offset");
static_assert(offsetof(SmMegaDrawMeta, vert_prefix_end) == 120, "vert_prefix_end offset");
static_assert(offsetof(SmMegaDrawMeta, mat_meta_slot)   == 124, "mat_meta_slot offset");

struct alignas(32) SmMegaIdxMeta {
    uint32_t idx_bda_lo;   // word 0: 4B-aligned index buffer base BDA low 32
    uint32_t idx_bda_hi;   // word 1: 4B-aligned index buffer base BDA high 32
    uint32_t idx_byte_off; // word 2: vkCmdBindIndexBuffer byte offset
    uint32_t first_index;  // word 3: element offset (copied from vs_ubo[4] by idx_scan for indirect!)
    uint32_t flags;        // word 4: [0..1]=idx_type(1=u16,2=u32,3=u8), [2]=prim_restart, [3]=eligible, [4]=reuse_active
    uint32_t min_idx;      // word 5: written by smrast_idx_scan
    uint32_t span;         // word 6: written by smrast_idx_scan (max_idx - min_idx + 1)
    uint32_t max_elem;     // word 7: valid index element count from idx_byte_off (bounds guard)
};
static_assert(sizeof(SmMegaIdxMeta) == 32, "SmMegaIdxMeta must be 32B");
static_assert(alignof(SmMegaIdxMeta) == 32, "SmMegaIdxMeta must be 32B aligned");
static_assert(offsetof(SmMegaIdxMeta, idx_bda_lo)   == 0,  "idx_bda_lo offset");
static_assert(offsetof(SmMegaIdxMeta, idx_byte_off) == 8,  "idx_byte_off offset");
static_assert(offsetof(SmMegaIdxMeta, first_index)  == 12, "first_index offset");
static_assert(offsetof(SmMegaIdxMeta, flags)        == 16, "flags offset");
static_assert(offsetof(SmMegaIdxMeta, min_idx)      == 20, "min_idx offset");
static_assert(offsetof(SmMegaIdxMeta, span)         == 24, "span offset");
static_assert(offsetof(SmMegaIdxMeta, max_elem)     == 28, "max_elem offset");

struct SmDsResourceRec {
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
    VkImageView real_view = VK_NULL_HANDLE;
    VkSampler   real_samp = VK_NULL_HANDLE;
    VkImageLayout layout  = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkBuffer    real_buf  = VK_NULL_HANDLE;
    uint64_t    bda_addr  = 0;
    VkDeviceSize base_off = 0;
    VkDeviceSize range    = VK_WHOLE_SIZE;
    VkDeviceSize buf_size = 0;
    uint32_t    bl_tex_idx  = 0;
    uint32_t    bl_img_idx  = 0;
    uint32_t    bl_img3d_idx = 0;
    uint32_t    bl_cube_idx = 0;
    uint32_t    bl_cubearr_idx = 0;
    uint32_t    bl_uimg3d_idx = 0;
    uint32_t    bl_uimg2d_idx = 0;
    uint32_t    bl_img2darr_idx = 0;
    uint32_t    bl_samp_idx = 0;
    VkBufferView real_bview = VK_NULL_HANDLE;
    uint32_t    bl_tbuf_idx = 0;
    uint8_t     bl_tbuf_kind = 0; // 0=float/norm, 1=uint, 2=sint
    uint64_t    res_id = 0;       // v2.0: monotonic resource generation ID for O(1) destroy validation
};

struct SmFsCompileHints {
    int      rt_fmt[SM_MAX_MRT]     = {-1,-1,-1,-1,-1,-1,-1,-1};
    bool     blend_en[SM_MAX_MRT]   = {true,true,true,true,true,true,true,true};
    uint32_t write_mask[SM_MAX_MRT] = {0xFu,0xFu,0xFu,0xFu,0xFu,0xFu,0xFu,0xFu};
    int8_t   src_blend[SM_MAX_MRT]  = {-1,-1,-1,-1,-1,-1,-1,-1};
    int8_t   dst_blend[SM_MAX_MRT]  = {-1,-1,-1,-1,-1,-1,-1,-1};
    int8_t   blend_op[SM_MAX_MRT]   = {-1,-1,-1,-1,-1,-1,-1,-1};
    int8_t   src_alpha[SM_MAX_MRT]  = {-1,-1,-1,-1,-1,-1,-1,-1};
    int8_t   dst_alpha[SM_MAX_MRT]  = {-1,-1,-1,-1,-1,-1,-1,-1};
    int8_t   alpha_op[SM_MAX_MRT]   = {-1,-1,-1,-1,-1,-1,-1,-1};
    bool     stencil_en             = false;
    bool     logic_op_en            = false;
    uint32_t logic_op               = 3u; // VK_LOGIC_OP_COPY
    bool     line_stipple           = false;
    bool     line_smooth            = false;
    bool     depth_test_en          = true;
    bool     depth_write_en         = true;
    bool     depth_bounds_en        = true;
    bool     enable_tbuf            = false;
    bool     enable_fused_blend     = false;
    uint32_t subgroup_size          = 32u;
    bool     enable_direct_storage  = false;
    bool     alpha_to_one           = false;
    bool     has_discard_rects      = false;
    bool     enable_pstats_bda      = false;
    bool     has_adv_blend          = false;
    bool     has_wave_a2_m4         = false;
    bool     has_vrs                = false;
};

struct SmSpecCopy {
    bool valid = false;
    std::vector<VkSpecializationMapEntry> entries;
    std::vector<uint8_t> data;
    VkSpecializationInfo vk_info{};
    void assign(const VkSpecializationInfo* s) {
        if (!s || (s->mapEntryCount == 0 && s->dataSize == 0)) { valid = false; return; }
        valid = true;
        if (s->mapEntryCount > 0 && s->pMapEntries)
            entries.assign(s->pMapEntries, s->pMapEntries + s->mapEntryCount);
        if (s->dataSize > 0 && s->pData) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(s->pData);
            data.assign(p, p + s->dataSize);
        }
    }
    const VkSpecializationInfo* ptr() {
        if (!valid) return nullptr;
        vk_info.mapEntryCount = (uint32_t)entries.size();
        vk_info.pMapEntries   = entries.empty() ? nullptr : entries.data();
        vk_info.dataSize      = data.size();
        vk_info.pData         = data.empty() ? nullptr : data.data();
        return &vk_info;
    }
};

struct SmPendingGfxCompile {
    std::vector<uint32_t> vs_spv, tcs_spv, tes_spv, gs_spv, task_spv, mesh_spv, fs_spv;
    SmSpecCopy vs_spec, tcs_spec, tes_spec, gs_spec, task_spec, mesh_spec, fs_spec;
    SmFsCompileHints fs_hints;
    bool has_dyn_stencil = false;
    std::vector<SmDynUboDesc> pipe_dyn_ubos;
};

struct SmDynBindSlot {
    uint32_t binding = 0;
    uint32_t dslot   = 0;
    uint32_t count   = 0;
};

struct SmImmutSampSlot { uint32_t binding; VkSampler samp; };
struct SmPipelineLayout {
    std::atomic<uint32_t> ref_cnt{1};
    VkPipelineLayout real_layout = VK_NULL_HANDLE;
    std::vector<VkDescriptorSetLayout> app_dsls;
    std::vector<uint32_t> app_dsl_dyn_counts;
    std::vector<std::vector<SmDynBindSlot>> app_dsl_dyn_slots;
    std::vector<std::vector<SmDynUboDesc>> app_dsl_dyn_ubos;
    std::vector<std::vector<SmImmutSampSlot>> app_dsl_immut_samps;
    std::vector<VkPushConstantRange> push_ranges;
    VkPipelineLayout sm_vs_layout = VK_NULL_HANDLE;
    VkPipelineLayout sm_gs_layout = VK_NULL_HANDLE;
    VkPipelineLayout sm_fs_layout = VK_NULL_HANDLE;
    uint32_t sm_set_index = 0;
};

struct SmVertexInputState {
    std::vector<VkVertexInputBindingDescription> bindings;
    std::vector<VkVertexInputAttributeDescription> attrs;
    uint32_t divisors[SM_MAX_VTX_BINDINGS] = {1, 1, 1, 1, 1, 1, 1, 1};
};

// SmXfbAttr is defined in smrast_spirv_ir.h
struct alignas(256) SmXfbDrawMeta {
    uint32_t vert_count;
    uint32_t vert_stride_v4;
    uint32_t attr_cnt;
    uint32_t verts_per_prim;
    uint32_t dst_byte_offs[4];
    uint32_t dst_max_bytes[4];
    uint32_t strides[4];
    uint32_t meta_idx;
    uint32_t query_idx;
    uint32_t pad0, pad1;
    uint32_t attrs[32][4];
};
static_assert(sizeof(SmXfbDrawMeta) == 768, "SmXfbDrawMeta must be 768B (256B aligned)");
static_assert(offsetof(SmXfbDrawMeta, dst_byte_offs) == 16, "SmXfbDrawMeta::dst_byte_offs offset");
static_assert(offsetof(SmXfbDrawMeta, strides)       == 48, "SmXfbDrawMeta::strides offset");
static_assert(offsetof(SmXfbDrawMeta, meta_idx)      == 64, "SmXfbDrawMeta::meta_idx offset");
static_assert(offsetof(SmXfbDrawMeta, attrs)         == 80, "SmXfbDrawMeta::attrs offset");

struct SmPipeline {
    bool is_compute = false;
    bool is_rt_pipe = false;
    uint32_t rt_group_count = 0;
    VkPipelineLayout rt_comp_layout = VK_NULL_HANDLE;
    uint32_t rt_set_index = 0;
    uint32_t seq_id = 0;
    uint64_t vs_spv_hash = 0;
    uint64_t fs_spv_hash = 0;
    VkPipeline real_compute_pipe = VK_NULL_HANDLE;

    SmPipelineLayout* layout = nullptr;
    VkPipelineLayout vs_canon_layout = VK_NULL_HANDLE; // v1.6 canonical VS layout (unused FS sets -> empty_dsl)
    VkPipeline vs_comp_pipe = VK_NULL_HANDLE;
    bool vs_pipe_cached = false;                       // owned by SmDevice::vs_pipe_cache if true
    SmSpecCopy vs_spec_copy;
    VkPipeline tcs_comp_pipe = VK_NULL_HANDLE;
    VkPipeline tes_comp_pipe = VK_NULL_HANDLE;
    VkPipeline gs_comp_pipe = VK_NULL_HANDLE;
    VkPipeline task_comp_pipe = VK_NULL_HANDLE;
    VkPipeline mesh_comp_pipe = VK_NULL_HANDLE;
    VkPipelineLayout fs_canon_layout = VK_NULL_HANDLE; // v2.0 canonical FS layout (unused/bindless app sets -> empty_dsl)
    VkPipeline fs_comp_pipe = VK_NULL_HANDLE;      // SM_FS_MODE = 0 (Non-persistent Tile/VisBuf FS)
    bool fs_pipe_cached = false;                   // owned by SmDevice::fs_pipe_cache if true
    VkPipeline fs_pers_pipe = VK_NULL_HANDLE;      // SM_FS_MODE = 1 (Lazy Persistent Work-Stealing FS)
    VkPipeline fs_quad_pipe = VK_NULL_HANDLE;      // SM_FS_MODE = 2 (Lazy Dedicated Fused-Quad FS)
    VkShaderModule fs_m4_mod = VK_NULL_HANDLE;       // Wave 3E-2: Retained dedicated Mode-4 module for zero-relower SpecConst variants
    VkPipeline fs_m4_vars[64] = {}; // [bit0=stest, bit1=dwrite, bit2=dtest, bits4:3=msaa(0=none,1=4x,2=2x,3=dyn), bit5=pstats]
    VkShaderModule fs_m4_nobind_mod = VK_NULL_HANDLE; // Lazy direct-descriptor Mode-4 fallback when force_nobind is active
    VkPipeline fs_m4_nobind_vars[64] = {};
    VkPipeline fs_mode5_atest_pipe = VK_NULL_HANDLE; // SM_FS_MODE = 5 (Lazy Tile-SRAM Commutative Inline Alpha-Test for Shadows & G-Buffer)
    VkPipeline fs_nobind_pipe = VK_NULL_HANDLE;      // Fail-closed lazy direct-descriptor FS fallback (when bindless heap full / view-type mismatch)
    VkPipeline vs_nobind_pipe = VK_NULL_HANDLE;      // Fail-closed lazy direct-descriptor VS fallback
    bool       nobind_fallback_tried = false;
    std::vector<SmDynUboDesc> pipe_dyn_ubos_copy;    // retained for lazy direct-descriptor fallback when bindless_ok
    VkPipeline vsfs_quad_pipe = VK_NULL_HANDLE;    // v1.8 Lazy 1-Dispatch Fused VS+FS Quad Pipeline ((VkPipeline)1 = unfusible)
    uint8_t    vsfs_vb_count = 0;                  // 0..2 distinct vertex bindings used by vsfs_quad_pipe
    uint8_t    vsfs_vb_binds[2] = {0, 0};          // Vulkan VB binding indices (0..7)
    uint32_t   vsfs_vb_min_elem_bytes[2] = {0, 0}; // exact per-slot byte extent for OOB-safe BDA fetch
    uint32_t   vsfs_stride_vec4 = 2;               // compile-time SMEM vertex stride
    std::vector<uint32_t> vs_orig_spv;             // retained only until lazy vsfs_quad_pipe build/reject, then freed
    std::vector<uint32_t> fs_orig_spv;
    SmFsCompileHints fs_hints_copy;
    VkShaderModule fs_comp_mod = VK_NULL_HANDLE;   // Retained for zero-recompile SpecConst specialization
    SmSpecCopy fs_spec_copy;
    bool fs_uses_flat_or_primid = false;
    bool fs_fused_blend_ok = false;
    bool fs_fused_depth_ok = false;
    bool fs_mode5_atest_ok = false;
    SmVertexInputState vtx_input;
    uint32_t vtx_binding_strides[SM_MAX_VTX_BINDINGS] = {16,16,16,16,16,16,16,16};
    uint32_t vtx_inst_rate_mask = 0;
    uint32_t used_vb_mask = 0;

    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPolygonMode polygon_mode = VK_POLYGON_MODE_FILL;
    bool prim_restart = false;
    bool last_provoking_vertex = false;
    bool vs_writes_point_size = false;
    bool vs_writes_clip_dist = false;
    bool vs_writes_cull_dist = false;
    uint32_t vs_clip_count = 0;
    uint32_t vs_cull_count = 0;
    uint32_t vs_stage_clip_count = 0;
    uint32_t tcs_clip_count = 0;
    bool tes_writes_clip_dist = false;
    uint32_t tes_clip_count = 0;
    bool has_tess = false;
    bool has_tcs = false;
    uint32_t patch_control_points = 3;
    uint32_t tcs_out_cp = 3;
    uint32_t tcs_vert_stride_vec4 = 2;
    uint32_t tcs_patch_stride_vec4 = 4;
    uint32_t tes_domain = 0;      // 0=triangles, 1=quads, 2=isolines
    uint32_t tes_spacing = 0;     // 0=equal, 1=frac_even, 2=frac_odd
    uint32_t tes_ccw = 1;
    uint32_t tes_point_mode = 0;
    uint32_t tes_out_topo = 0;    // 0=TRI_LIST, 3=LINE_LIST, 5=POINT_LIST
    uint32_t tes_out_stride_vec4 = 2;
    bool has_gs = false;
    bool gs_writes_prim_id = false;
    bool gs_writes_layer = false;
    bool gs_passthrough_layer = false;
    uint8_t gs_layer_in_loc = 0u;
    uint8_t gs_layer_in_comp = 0u;
    uint32_t gs_in_verts = 3;       // 1=points, 2=lines, 3=tris, 4=lines_adj, 6=tris_adj
    uint32_t gs_out_topo = 0;       // 0=TRI_LIST, 3=LINE_LIST, 5=POINT_LIST
    uint32_t gs_invocations = 1;
    uint32_t gs_max_verts = 3;
    bool has_mesh = false;
    bool has_task = false;
    bool mesh_writes_prim_id = false;
    bool mesh_writes_layer = false;
    bool mesh_writes_vrs = false;
    uint32_t mesh_out_topo = 0;     // 0=TRI_LIST, 3=LINE_LIST, 5=POINT_LIST
    uint32_t mesh_max_verts = 3;
    uint32_t mesh_max_prims = 1;
    uint32_t task_local_size[3] = {1, 1, 1};
    uint32_t mesh_local_size[3] = {1, 1, 1};
    uint32_t vs_out_stride_vec4 = SM_VERT_STRIDE_VEC4;
    uint32_t vert_stride_vec4 = SM_VERT_STRIDE_VEC4; // stride consumed by Bin & FS (GS out if has_gs, else VS out)
    bool has_xfb = false;
    uint32_t xfb_strides[4] = {0, 0, 0, 0};
    std::vector<SmXfbAttr> xfb_attrs;
    bool fs_uses_push_constants = true;
    bool fs_batched_push_ok = false;
    bool fs_batched_dyn_ubo_ok = false;
    uint32_t fs_dyn_ubo_set = 0;
    uint32_t fs_dyn_ubo_binding = 0;
    uint32_t fs_dyn_ubo_slot = 0;
    bool fs_bindless_ok = false;
    uint32_t fs_used_set_mask = 0xFFFFFFFFu;
    uint32_t fs_bindless_set_mask = 0u;
    std::vector<uint64_t> fs_used_bindings; // sorted ((set << 32) | binding) actually declared by FS SPIR-V
    bool fs_has_used_bindings = false;
    std::vector<SmBindlessSlot> fs_bindless_slots;
    bool vs_uses_push_constants = true;
    bool vs_batched_push_ok = false;
    bool vs_batched_dyn_ubo_ok = false;
    uint32_t vs_dyn_ubo_set = 0;
    uint32_t vs_dyn_ubo_binding = 0;
    uint32_t vs_dyn_ubo_slot = 0;
    uint32_t vs_used_set_mask = 0xFFFFFFFFu;
    bool vs_bindless_ok = false;
    bool vs_uses_bindless_heap = false;
    bool vs_reads_img = false;
    bool vs_has_side_effects = false;
    uint32_t vs_bindless_set_mask = 0u;      // bitmask of sets referenced by vs_bindless_slots (for MRU cache)
    uint32_t all_bindless_set_mask = 0u;     // precomputed union of fs/vs bindless slot sets (eliminates per-draw loop)
    std::vector<SmBindlessSlot> vs_bindless_slots;
    bool fs_has_discard = false;
    bool sample_shading = false; // VK sampleShadingEnable or SPIR-V SampleRateShading/Sample decoration
    bool fs_writes_depth = false;
    bool fs_has_discard_or_depth = false;
    SmShaderSemantics fs_sem{};
    bool is_null_fs_stencil = false;
    float line_width = 1.0f;
    VkLineRasterizationModeEXT line_rast_mode = VK_LINE_RASTERIZATION_MODE_DEFAULT_EXT;
    bool line_stipple_enable = false;
    uint32_t line_stipple_factor = 1u;
    uint16_t line_stipple_pattern = 0xFFFFu;
    VkCullModeFlags cull_mode = VK_CULL_MODE_NONE;
    VkFrontFace front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    bool depth_clamp = false;
    bool depth_clip  = true;
    bool rasterizer_discard = false;
    bool depth_bias_enable = false;
    float depth_bias_const = 0.0f;
    float depth_bias_clamp = 0.0f;
    float depth_bias_slope = 0.0f;
    bool depth_test = false;
    bool depth_write = false;
    VkCompareOp depth_op = VK_COMPARE_OP_LESS;
    bool depth_bounds_test = false;
    float min_depth_bounds = 0.0f;
    float max_depth_bounds = 1.0f;
    bool stencil_test = false;
    VkStencilOpState stencil_front{};
    VkStencilOpState stencil_back{};
    bool logic_op_enable = false;
    VkLogicOp logic_op = VK_LOGIC_OP_COPY;

    // Per-MRT blending & write-mask state (up to 8 independent RTs!)
    bool blend_enable[SM_MAX_MRT] = {false,false,false,false,false,false,false,false};
    VkBlendFactor src_color_blend[SM_MAX_MRT] = {
        VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_SRC_ALPHA,
        VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_SRC_ALPHA};
    VkBlendFactor dst_color_blend[SM_MAX_MRT] = {
        VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA};
    VkBlendOp color_blend_op[SM_MAX_MRT] = {
        VK_BLEND_OP_ADD, VK_BLEND_OP_ADD, VK_BLEND_OP_ADD, VK_BLEND_OP_ADD,
        VK_BLEND_OP_ADD, VK_BLEND_OP_ADD, VK_BLEND_OP_ADD, VK_BLEND_OP_ADD};
    VkBlendFactor src_alpha_blend[SM_MAX_MRT] = {
        VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE,
        VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE};
    VkBlendFactor dst_alpha_blend[SM_MAX_MRT] = {
        VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ZERO,
        VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ZERO};
    VkBlendOp alpha_blend_op[SM_MAX_MRT] = {
        VK_BLEND_OP_ADD, VK_BLEND_OP_ADD, VK_BLEND_OP_ADD, VK_BLEND_OP_ADD,
        VK_BLEND_OP_ADD, VK_BLEND_OP_ADD, VK_BLEND_OP_ADD, VK_BLEND_OP_ADD};
    uint32_t color_write_mask[SM_MAX_MRT] = {0xFu,0xFu,0xFu,0xFu,0xFu,0xFu,0xFu,0xFu};
    float blend_constants[4] = {0.f, 0.f, 0.f, 0.f};
    bool has_static_vp = false;
    VkViewport static_vp{};
    bool has_static_scissor = false;
    VkRect2D static_scissor{};
    uint32_t dyn_state_mask = 0; // bitmask of VkDynamicState entries declared by this pipeline
    uint32_t dyn_state_mask2 = 0; // extended dynamic states: b0=CWE, b1=DRECT, b2=DRECT_EN, b3=DRECT_MODE, b4=VTX_IN, b5=SAMPLE_LOCS, b6=VRS

    // Wave A1: Compute workgroup size + Core/EXT Raster & Dynamic Vertex Input state
    uint32_t comp_local_size[3] = {1u, 1u, 1u};
    VkSampleCountFlagBits rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
    bool alpha_to_one = false;
    VkDepthBiasRepresentationEXT depth_bias_repr = VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT;
    bool depth_bias_exact = false;
    bool color_write_enable[SM_MAX_MRT] = {true,true,true,true,true,true,true,true};
    bool discard_rect_enable = false;
    VkDiscardRectangleModeEXT discard_rect_mode = VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT;
    uint32_t discard_rect_count = 0;
    VkRect2D discard_rects[8] = {};
    bool has_dyn_vtx_input = false;
    std::vector<uint32_t> vs_dyn_orig_spv;
    struct SmDynVsEntry {
        VkPipeline pipe = VK_NULL_HANDLE;
        uint32_t used_vb_mask = 0;
        uint32_t inst_mask = 0;
        uint32_t strides[SM_MAX_VTX_BINDINGS] = {16,16,16,16,16,16,16,16};
    };
    std::unordered_map<uint64_t, SmDynVsEntry> dyn_vs_cache;

    // Wave A2: Conservative Raster, Sample Locations, VRS, Advanced Blend, Dynamic Rendering Local Read
    uint32_t cons_rast_mode = 0u; // 0=DISABLED, 1=OVERESTIMATE, 2=UNDERESTIMATE
    float    cons_over_extra = 0.0f;
    bool     sample_locs_en = false;
    VkSampleCountFlagBits sample_locs_per_px = VK_SAMPLE_COUNT_1_BIT;
    float    sample_locs[4][2] = {{0.5f,0.5f},{0.5f,0.5f},{0.5f,0.5f},{0.5f,0.5f}};
    bool     has_vrs_state = false;
    uint32_t vrs_w = 1u, vrs_h = 1u;
    VkFragmentShadingRateCombinerOpKHR vrs_comb[2] = {
        VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR};
    bool     vs_writes_prim_vrs = false;
    bool     has_adv_blend = false;
    bool     adv_src_premul = true;
    bool     adv_dst_premul = true;
    VkBlendOverlapEXT adv_overlap = VK_BLEND_OVERLAP_UNCORRELATED_EXT;
    bool     has_rend_att_locs = false;
    uint32_t rend_att_locs[SM_MAX_MRT] = {0,1,2,3,4,5,6,7};
    bool     has_rend_in_att_idxs = false;
    uint32_t rend_in_att_idxs[SM_MAX_MRT] = {0,1,2,3,4,5,6,7};

    // v1.2/v2.0 Thread-safe lazy & async background graphics pipeline compilation
    std::atomic<uint32_t> ref_cnt{1};
    std::atomic<bool> destroyed{false};
    std::atomic<uint8_t> async_enq_mask{0};
    std::atomic<bool> gfx_compiled{true};
    uint8_t bda_write_mode = 0; // 0=no BDA write, 1=push-constant-only BDA write, 2=general BDA write
    bool writes_storage_img = true; // Opt 26.2: static SPIR-V OpImageWrite / OpImageTexelPointer analysis
    std::mutex compile_mtx;
    std::unique_ptr<SmPendingGfxCompile> pending;
};

struct SmSurface {
    bool is_xcb = false;
    xcb_connection_t* xcb_conn = nullptr;
    xcb_window_t xcb_win = 0;
    Display* xlib_dpy = nullptr;
    Window xlib_win = 0;
};

struct SmSwapchain {
    SmDevice* dev = nullptr;
    SmSurface* surface = nullptr;
    VkFormat format = VK_FORMAT_B8G8R8A8_UNORM;
    VkExtent2D extent{800, 600};
    std::vector<SmImage*> images;
    uint32_t next_image = 0;
    VkCommandPool present_pools[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkCommandBuffer present_cmds[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkFence present_fences[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    SmImage* pending_present_img[2] = {nullptr, nullptr};
    uint32_t present_ring_idx = 0;
    uint64_t present_frames = 0;
    // Zero-Copy Double-Buffered MIT-SHM XCB & Xlib presentation state (ping-pong hides Xvfb blit behind GPU!)
    bool shm_checked = false;
    bool use_shm = false;
    int shm_ids[2] = {-1, -1};
    xcb_shm_seg_t shm_segs[2] = {0, 0};
    uint8_t* shm_ptrs[2] = {nullptr, nullptr};
    size_t shm_bytes = 0;
    uint32_t shm_idx = 0;
    bool shm_in_flight = false;
    xcb_gcontext_t xcb_gc = 0;
    void* xlib_gc = nullptr;
    void* xlib_shm_imgs[2] = {nullptr, nullptr};
    void* xlib_shminfos[2] = {nullptr, nullptr};
    // Wave 2B-3F: Async WSI X11/XCB swizzle + MIT-SHM presenter thread (hides 1.8ms XShmPutImage off critical path!)
    std::thread             wsi_thread;
    std::mutex              wsi_mtx;
    std::condition_variable wsi_cv;
    bool                    wsi_thread_started = false;
    bool                    wsi_async_failed = false;
    bool                    wsi_stop = false;
    bool                    wsi_has_job = false;
    SmImage*                wsi_job_img = nullptr;
    SmImage*                wsi_busy_img = nullptr;
    uint32_t                wsi_job_w = 0;
    uint32_t                wsi_job_h = 0;
    bool                    wsi_job_swap = false;
};

struct alignas(256) SmVsParamsUBO {
    uint32_t vertex_count;
    uint32_t first_vertex;
    uint32_t instance_idx;
    uint32_t indexed;            // 0=non-indexed, 1=uint16, 2=uint32
    uint32_t first_index;
    int32_t  vertex_offset;
    uint32_t vert_stride_vec4;
    uint32_t idx_buf_offset;
    uint32_t vtx_offsets[4];     // VB 0..3
    uint32_t vtx_strides[4];     // VB 0..3
    uint32_t verts_per_instance; // word 16 (patched by smrast_indirect_prep.comp!)
    uint32_t vtx_inst_rate_mask; // bits 0..7 = instanced VB 0..7
    uint32_t prim_restart_en;    // 1 = emit restart sentinel (0x7FC0DEADu) for 0xFF/0xFFFF/0xFFFFFFFF
    uint32_t clip_vert_base;     // v0.7: base vertex slot in ClipVertBuf for Multi-Draw Uber-Batching!
    uint32_t vtx_offsets_hi[4];  // VB 4..7
    uint32_t vtx_strides_hi[4];  // VB 4..7
    uint32_t view_index;         // gl_ViewIndex (VK_KHR_multiview)
    uint32_t draw_id;            // gl_DrawID
    uint32_t vs_pad[2];
    uint32_t vs_dyn_ubo_off;     // word 32: per-draw dynamic UBO byte offset for Persistent Mega-VS!
    uint32_t vs_pad2[31];        // pad explicitly to 256 bytes (64 uints = SmVsParamsData stride in GLSL!)
};
static_assert(sizeof(SmVsParamsUBO) == 256, "SmVsParamsUBO must be 256B");
static_assert(offsetof(SmVsParamsUBO, indexed)            == 12,  "SmVsParamsUBO::indexed offset");
static_assert(offsetof(SmVsParamsUBO, first_index)        == 16,  "SmVsParamsUBO::first_index offset");
static_assert(offsetof(SmVsParamsUBO, vtx_offsets)        == 32,  "SmVsParamsUBO::vtx_offsets offset");
static_assert(offsetof(SmVsParamsUBO, vtx_strides)        == 48,  "SmVsParamsUBO::vtx_strides offset");
static_assert(offsetof(SmVsParamsUBO, verts_per_instance) == 64,  "SmVsParamsUBO::verts_per_instance offset");
static_assert(offsetof(SmVsParamsUBO, clip_vert_base)     == 76,  "SmVsParamsUBO::clip_vert_base offset");
static_assert(offsetof(SmVsParamsUBO, vtx_offsets_hi)     == 80,  "SmVsParamsUBO::vtx_offsets_hi offset");
static_assert(offsetof(SmVsParamsUBO, view_index)         == 112, "SmVsParamsUBO::view_index offset");
static_assert(offsetof(SmVsParamsUBO, draw_id)            == 116, "SmVsParamsUBO::draw_id offset");
static_assert(offsetof(SmVsParamsUBO, vs_dyn_ubo_off)     == 128, "SmVsParamsUBO::vs_dyn_ubo_off offset");

struct alignas(256) SmGsParamsUBO {
    uint32_t prim_count;         // 0xFFFFFFFFu = read from tile_counts[meta_idx + 2]
    uint32_t prims_per_inst;
    uint32_t verts_per_inst;
    uint32_t topo_code;          // 0=TRI_LIST, 1=TRI_STRIP, 2=TRI_FAN, 3=LINE_LIST, 4=LINE_STRIP, 5=POINT_LIST, 6=LINE_LIST_ADJ, 7=LINE_STRIP_ADJ, 8=TRI_LIST_ADJ, 9=TRI_STRIP_ADJ
    uint32_t vs_stride_vec4;
    uint32_t gs_stride_vec4;
    uint32_t max_out_prims;
    uint32_t invocations;
    uint32_t meta_idx;
    uint32_t clip_vert_base;
    uint32_t last_pv;            // 1 = VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT
    uint32_t flags;              // bit0 = prim_restart_en; Mesh: bit0=has_task, bit1=pstats_en, bit2=pgen_en, bit3=mesh_pgen_en
    // Wave A3 Task/Mesh BDA extensions (fits well inside alignas(256)!)
    uint32_t task_pay_bda_lo;
    uint32_t task_pay_bda_hi;
    uint32_t pstats_bda_lo;
    uint32_t pstats_bda_hi;
    uint32_t pgen_bda_lo;
    uint32_t pgen_bda_hi;
    uint32_t mesh_pgen_bda_lo;
    uint32_t mesh_pgen_bda_hi;
    uint32_t draw_id;
    uint32_t view_index;
    uint32_t max_tasks;
    uint32_t pad_mesh;
};
static_assert(sizeof(SmGsParamsUBO) == 256, "SmGsParamsUBO must be 256B");
static_assert(offsetof(SmGsParamsUBO, topo_code)       == 12, "SmGsParamsUBO::topo_code offset");
static_assert(offsetof(SmGsParamsUBO, meta_idx)        == 32, "SmGsParamsUBO::meta_idx offset");
static_assert(offsetof(SmGsParamsUBO, clip_vert_base)  == 36, "SmGsParamsUBO::clip_vert_base offset");
static_assert(offsetof(SmGsParamsUBO, flags)           == 44, "SmGsParamsUBO::flags offset");
static_assert(offsetof(SmGsParamsUBO, task_pay_bda_lo) == 48, "SmGsParamsUBO::task_pay_bda_lo offset");
static_assert(offsetof(SmGsParamsUBO, draw_id)         == 80, "SmGsParamsUBO::draw_id offset");

struct alignas(256) SmTessParamsUBO {
    uint32_t num_patches;        // number of input patches (total_verts / in_cp)
    uint32_t in_cp;              // input patch control points (1..32)
    uint32_t out_cp;             // TCS output control points (1..32; equals in_cp when no TCS)
    uint32_t vs_stride_vec4;     // VS output stride in clip_vert_buf
    uint32_t tcs_vert_stride_vec4;
    uint32_t tcs_patch_stride_vec4;
    uint32_t tes_out_stride_vec4;
    uint32_t max_out_prims;
    uint32_t clip_vert_base;
    uint32_t domain;             // 0=triangles, 1=quads, 2=isolines
    uint32_t spacing;            // 0=equal, 1=frac_even, 2=frac_odd
    uint32_t flags;              // bit0=ccw, bit1=point_mode, bit2=has_tcs
    uint32_t view_index;
    uint32_t max_patch_slots;    // max patches that fit in tess_patch_buf
    uint32_t pad0, pad1;
};
static_assert(sizeof(SmTessParamsUBO) == 256, "SmTessParamsUBO must be 256B");
static_assert(offsetof(SmTessParamsUBO, clip_vert_base)  == 32, "SmTessParamsUBO::clip_vert_base offset");
static_assert(offsetof(SmTessParamsUBO, domain)          == 36, "SmTessParamsUBO::domain offset");
static_assert(offsetof(SmTessParamsUBO, flags)           == 44, "SmTessParamsUBO::flags offset");
static_assert(offsetof(SmTessParamsUBO, max_patch_slots) == 52, "SmTessParamsUBO::max_patch_slots offset");

struct alignas(256) SmFsParamsUBO {
    uint32_t width;
    uint32_t height;
    uint32_t vert_stride_vec4;
    uint32_t depth_write;
    uint32_t rt_active_mask;     // bits 0..7 = RT0..7 attached
    uint32_t stencil_enable;     // bit0=stencil_test, bit1=has_stencil_buf
    uint32_t stencil_front_cfg;  // [0..2]=cmpOp, [3..5]=failOp, [6..8]=passOp, [9..11]=depthFailOp, [16..23]=cmpMask, [24..31]=writeMask
    uint32_t stencil_back_cfg;   // same layout for back faces
    uint32_t stencil_refs;       // [0..7]=frontRef, [8..15]=backRef
    uint32_t tiles_x;            // screen tile columns for Active-Tile Indirect Dispatch!
    uint32_t direct_2d;          // 1 = coherent 2D grid (gl_WorkGroupID.xy), 0 = active_tiles[gl_WorkGroupID.x], 2=fused_quad, 3=fused_quad_inline
    uint32_t batch_push_base;    // v0.8: base slot in batch_push_buf & batch_dyn_off_buf (+ sm_draw_id)
    float    blend_const[4];     // vec4 blend_const
    uint32_t rt_fmt[8];          // uvec4 rt_fmt[2]
    uint32_t rt_blend_en[8];     // uvec4 rt_blend_en[2]
    uint32_t rt_src_blend[8];    // uvec4 rt_src_blend[2]
    uint32_t rt_dst_blend[8];    // uvec4 rt_dst_blend[2]
    uint32_t rt_blend_op[8];     // uvec4 rt_blend_op[2]
    uint32_t rt_src_alpha[8];    // uvec4 rt_src_alpha[2]
    uint32_t rt_dst_alpha[8];    // uvec4 rt_dst_alpha[2]
    uint32_t rt_alpha_op[8];     // uvec4 rt_alpha_op[2]
    uint32_t rt_write_mask[8];   // uvec4 rt_write_mask[2]
    uint32_t rt_stride_px[8];    // uvec4 rt_stride[2] (v0.8: rowPitch/bpp for zero-copy linear-aliased RTs!)
    // v0.9 Zero-Bin Inline-Setup Fused Quad FS params
    float    quad_vp[4];         // vp.x, vp.y, vp.width, vp.height
    int32_t  quad_sc[4];         // sc_x0, sc_y0, sc_x1, sc_y1
    float    quad_z[2];          // vp.minDepth, vp.maxDepth
    uint32_t quad_meta;          // bits 0..3=total_tris, 4..6=topo, 8=cull_back, 9=cull_front, 10=front_cw, 11=no_depth_clip, 12=last_pv
    uint32_t peel_in_base;       // v1.2: active_tiles[] slice offset to read tile_id from (0, num_tiles, or 2*num_tiles)
    // v1.2: GPU Depth-Peeling + LogicOp + Late-Z + DepthBounds + OcclusionQuery + Multiview (480B <= 512B!)
    uint32_t peel_out_base;      // active_tiles[] slice offset for discarded tiles (0 = no peel output)
    uint32_t peel_out_hdr;       // word offset in disp_cmds[] for atomicAdd (4112 or 4116, 0 = disabled)
    uint32_t extra_cfg;          // bit0=logic_op_en, bits1..4=logic_op(0..15), bit5=late_z_dtest, bits6..8=depth_op, bit9=depth_bounds_en, bit10=occ_query_en
    uint32_t occ_query_idx;      // occlusion query slot index
    float    depth_bounds[2];    // minDepthBounds, maxDepthBounds
    uint32_t view_index;         // gl_ViewIndex
    uint32_t ws_cursor_idx;      // v1.3: word offset in disp_cmds[] for persistent work-stealing cursor (0 = legacy 1-WG/tile)
    uint32_t mat_filter_id;      // v2.0: bit31=enable Nanite Multi-FS filter, bits 0..6=material ID (0..127)
    uint32_t line_stipple_cfg;   // [0..15]=pattern, [16..24]=factor(1..256), bit25=stipple_en, bit26=smooth_line_en
    // v1.8 1-Dispatch Fused VS+FS Quad vertex-fetch params (bytes 472..511)
    uint32_t qv_vb0_lo;
    uint32_t qv_vb0_hi;
    uint32_t qv_vb1_lo;
    uint32_t qv_vb1_hi;
    uint32_t qv_vb0_stride;
    uint32_t qv_vb1_stride;
    uint32_t qv_vcount;          // [0..7]=total_verts(1..6), [8..9]=inst_rate_mask_2b, [16..17]=vb0_sub, [18..19]=vb1_sub
    uint32_t qv_fvert;           // first_vertex
    uint32_t qv_finst;           // first_instance
    uint32_t qv_draw_id;         // gl_DrawID
    // Bucket A Extension Block (bytes 512..767 = 256B, 16-byte std430 aligned)
    uint32_t extra_cfg2;         // b0=front_cw, b1=alpha_to_one, b2=drect_en, b3=drect_excl, b4..7=drect_cnt, b8=pstats_fs_en, b9=interlock, b10=post_dep_cov, b11=sample_locs, b12..13=cons_mode, b14=vrs_en, b15=bary_ur, b16=m4_direct_tiles
    uint32_t pstats_query_slot;  // uint64 slot index into pstats BDA buffer (query_idx*16 + 7)
    uint32_t pstats_bda_lo;
    uint32_t pstats_bda_hi;
    int32_t  discard_rects[8][4]; // ivec4[8]: {x0, y0, x1, y1} (bytes 528..655)
    float    sample_locs[4][2];   // vec2[4]: custom sample offsets in [0,1] (bytes 656..687)
    float    cons_over_extra;     // conservative rasterization overestimation extra size (bytes 688..691)
    uint32_t vrs_comb_ops;        // shading rate combiner ops (bytes 692..695)
    uint32_t vrs_img_bda_lo;      // shading rate attachment BDA lo (bytes 696..699)
    uint32_t vrs_img_bda_hi;      // shading rate attachment BDA hi (bytes 700..703)
    uint32_t vrs_texel_w;         // bytes 704..707
    uint32_t vrs_texel_h;         // bytes 708..711
    uint32_t vrs_stride;          // bytes 712..715
    uint32_t adv_blend_cfg;       // bytes 716..719
    uint32_t dyn_rt_loc_map[8];   // uvec4[2]: dynamic rendering local read color location map (bytes 720..751)
    uint32_t fs_ext_pad[4];       // pad to exact 768B (bytes 752..767)
};
static_assert(sizeof(SmFsParamsUBO) == 768, "SmFsParamsUBO must be 768B");
static_assert(offsetof(SmFsParamsUBO, rt_active_mask) == 16,  "SmFsParamsUBO::rt_active_mask offset");
static_assert(offsetof(SmFsParamsUBO, blend_const)    == 48,  "SmFsParamsUBO::blend_const offset");
static_assert(offsetof(SmFsParamsUBO, rt_fmt)         == 64,  "SmFsParamsUBO::rt_fmt offset");
static_assert(offsetof(SmFsParamsUBO, rt_stride_px)   == 352, "SmFsParamsUBO::rt_stride_px offset");
static_assert(offsetof(SmFsParamsUBO, quad_vp)        == 384, "SmFsParamsUBO::quad_vp offset");
static_assert(offsetof(SmFsParamsUBO, quad_meta)      == 424, "SmFsParamsUBO::quad_meta offset");
static_assert(offsetof(SmFsParamsUBO, extra_cfg)      == 440, "SmFsParamsUBO::extra_cfg offset");
static_assert(offsetof(SmFsParamsUBO, ws_cursor_idx)  == 460, "SmFsParamsUBO::ws_cursor_idx offset");
static_assert(offsetof(SmFsParamsUBO, mat_filter_id)  == 464, "SmFsParamsUBO::mat_filter_id offset");
static_assert(offsetof(SmFsParamsUBO, qv_vb0_lo)      == 472, "SmFsParamsUBO::qv_vb0_lo offset");
static_assert(offsetof(SmFsParamsUBO, extra_cfg2)     == 512, "SmFsParamsUBO::extra_cfg2 offset");
static_assert(offsetof(SmFsParamsUBO, discard_rects)  == 528, "SmFsParamsUBO::discard_rects offset");
static_assert(offsetof(SmFsParamsUBO, sample_locs)    == 656, "SmFsParamsUBO::sample_locs offset");
static_assert(offsetof(SmFsParamsUBO, vrs_img_bda_lo) == 696, "SmFsParamsUBO::vrs_img_bda_lo offset");
static_assert(offsetof(SmFsParamsUBO, dyn_rt_loc_map) == 720, "SmFsParamsUBO::dyn_rt_loc_map offset");

struct alignas(256) SmClearUBO {
    uint32_t width;
    uint32_t height;
    uint32_t clear_mask;         // bits 0..7=RT0..7, bit8=depth, bit9=vis, bit10=stencil
    float    clear_depth;
    uint32_t clear_stencil;
    uint32_t tiles_x;
    uint32_t tiles_y;
    uint32_t hiz_en;
    uint32_t rt_bpp_code[8];     // uvec4[2]: 0=4B, 1=8B, 2=16B, 3=1B, 4=2B
    uint32_t rt_clear[8][4];     // uvec4[8]
    uint32_t rt_stride_px[8];    // uvec4[2] (v0.8: rowPitch/bpp for zero-copy linear-aliased RTs!)
    uint32_t clear_rect[4];      // v1.2: x0, y0, x1, y1 (if x1 > x0, partial-rect vkCmdClearAttachments!)
};
static_assert(sizeof(SmClearUBO) == 256, "SmClearUBO must be 256B");
static_assert(offsetof(SmClearUBO, clear_mask)   == 8,   "SmClearUBO::clear_mask offset");
static_assert(offsetof(SmClearUBO, rt_bpp_code)  == 32,  "SmClearUBO::rt_bpp_code offset");
static_assert(offsetof(SmClearUBO, rt_clear)     == 64,  "SmClearUBO::rt_clear offset");
static_assert(offsetof(SmClearUBO, rt_stride_px) == 192, "SmClearUBO::rt_stride_px offset");
static_assert(offsetof(SmClearUBO, clear_rect)   == 224, "SmClearUBO::clear_rect offset");

static constexpr uint32_t SM_MAX_RASTER_SLOTS = 28u;

struct SmRasterSlot {
    VkBuffer clip_vert_buf = VK_NULL_HANDLE;   VkDeviceMemory clip_vert_mem = VK_NULL_HANDLE;   uint64_t clip_vert_bda = 0;
    VkBuffer tri_setup_buf = VK_NULL_HANDLE;   VkDeviceMemory tri_setup_mem = VK_NULL_HANDLE;   uint64_t tri_setup_bda = 0;
    uint64_t tri_setup_cu_ptr = 0; void* tri_setup_cu_ext = nullptr; VkDeviceSize tri_setup_mem_sz = 0;
    uint32_t cap_verts = 0;
    uint32_t cap_tris  = 0;

    VkBuffer tile_count_buf = VK_NULL_HANDLE;  VkDeviceMemory tile_count_mem = VK_NULL_HANDLE;  uint64_t tile_count_bda = 0;
    VkBuffer tile_bins_buf = VK_NULL_HANDLE;   VkDeviceMemory tile_bins_mem = VK_NULL_HANDLE;   uint64_t tile_bins_bda = 0;
    VkBuffer active_tiles_buf = VK_NULL_HANDLE; VkDeviceMemory active_tiles_mem = VK_NULL_HANDLE; uint64_t active_tiles_bda = 0;
    VkBuffer vis_buf = VK_NULL_HANDLE;         VkDeviceMemory vis_mem = VK_NULL_HANDLE;         uint64_t vis_bda = 0;
    uint64_t vis_cu_ptr = 0; void* vis_cu_ext = nullptr; VkDeviceSize vis_mem_sz = 0;
    uint64_t vis_cap_px = 0;
    VkBuffer ind_disp_buf = VK_NULL_HANDLE;    VkDeviceMemory ind_disp_mem = VK_NULL_HANDLE;    uint64_t ind_disp_bda = 0;
    uint64_t sync_bda = 0; // = ind_disp_bda + 64512ULL * 4ULL (per-slot isolated GPU sync area!)

    VkDescriptorSet direct_reset_ds = VK_NULL_HANDLE;
    VkDescriptorSet idx_scan_ds = VK_NULL_HANDLE;
    bool idx_scan_inited = false;
    bool vis_inited = false;

    uint32_t cur_w = 0, cur_h = 0;
    uint32_t tiles_x = 0, tiles_y = 0;
    uint32_t cap_active_tiles = 0;
    uint64_t cap_tile_bins = 0;
};

static inline uint32_t sm_slot_max_tris_per_tile(const SmRasterSlot& S, uint32_t tx, uint32_t ty) {
    uint64_t nt = (uint64_t)tx * (uint64_t)ty;
    if (nt == 0ULL || S.cap_tile_bins == 0ULL) return SM_MAX_TRIS_PER_TILE;
    uint64_t per_t = S.cap_tile_bins / nt;
    if (per_t < 1ULL) return 1u;
    if (per_t > 16384ULL) per_t = 16384ULL;
    return (uint32_t)per_t;
}

struct SmRasterEngine {
    VkDescriptorSetLayout clear_dsl = VK_NULL_HANDLE;
    VkPipelineLayout clear_pl = VK_NULL_HANDLE;
    VkPipeline clear_pipe = VK_NULL_HANDLE;

    VkDescriptorSetLayout bin_dsl = VK_NULL_HANDLE;
    VkPipelineLayout bin_pl = VK_NULL_HANDLE;
    VkPipeline bin_pipe = VK_NULL_HANDLE;
    VkPipeline bin_bda_pipe = VK_NULL_HANDLE;
    VkPipeline prim_bin_pipe = VK_NULL_HANDLE;

    VkDescriptorSetLayout idx_scan_dsl = VK_NULL_HANDLE;
    VkPipelineLayout idx_scan_pl = VK_NULL_HANDLE;
    VkPipeline idx_scan_pipe = VK_NULL_HANDLE;

    VkDescriptorSetLayout fine_dsl = VK_NULL_HANDLE;
    VkPipelineLayout fine_pl = VK_NULL_HANDLE;
    VkPipeline fine_pipe = VK_NULL_HANDLE;
    VkPipeline occ_fine_pipe = VK_NULL_HANDLE;

    VkDescriptorSetLayout ind_prep_dsl = VK_NULL_HANDLE;
    VkPipelineLayout ind_prep_pl = VK_NULL_HANDLE;
    VkPipeline ind_prep_pipe = VK_NULL_HANDLE;
    VkPipelineLayout mdi_compact_pl = VK_NULL_HANDLE;
    VkPipeline mdi_compact_pipe = VK_NULL_HANDLE;

    VkDescriptorSetLayout depth_only_dsl = VK_NULL_HANDLE;
    VkPipelineLayout depth_only_pl = VK_NULL_HANDLE;
    VkPipeline depth_only_pipe = VK_NULL_HANDLE;

    VkDescriptorSetLayout blit_dsl = VK_NULL_HANDLE;
    VkPipelineLayout blit_pl = VK_NULL_HANDLE;
    VkPipeline blit_pipe = VK_NULL_HANDLE;

    VkDescriptorSetLayout img_sync_dsl = VK_NULL_HANDLE;
    VkPipelineLayout img_sync_pl = VK_NULL_HANDLE;
    VkPipeline img_sync_2d_pipe = VK_NULL_HANDLE;
    VkPipeline img_sync_3d_pipe = VK_NULL_HANDLE;

    VkDescriptorSetLayout hiz_update_dsl = VK_NULL_HANDLE;
    VkPipelineLayout hiz_update_pl = VK_NULL_HANDLE;
    VkPipeline hiz_update_pipe = VK_NULL_HANDLE;

    VkDescriptorSetLayout xfb_dsl = VK_NULL_HANDLE;
    VkPipelineLayout xfb_pl = VK_NULL_HANDLE;
    VkPipeline xfb_pipe = VK_NULL_HANDLE;

    VkPipelineLayout null_fs_occ_pl = VK_NULL_HANDLE;
    VkPipeline null_fs_occ_pipe = VK_NULL_HANDLE;

    VkPipelineLayout qadd_pl = VK_NULL_HANDLE;
    VkPipeline qadd_pipe = VK_NULL_HANDLE;
    VkPipelineLayout mesh_prep_pl = VK_NULL_HANDLE;
    VkPipeline mesh_prep_pipe = VK_NULL_HANDLE;

    VkDescriptorSetLayout vs_int_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout gs_int_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout fs_int_dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayout bindless_dsl = VK_NULL_HANDLE;
    VkDescriptorPool      bindless_pool = VK_NULL_HANDLE;
    VkDescriptorSet       bindless_ds = VK_NULL_HANDLE;
    bool                  has_bindless = false;
    bool                  has_bindless_tbuf = false;
    uint32_t              bl_max_tbuf = SM_BINDLESS_MAX_TBUF;
    VkImage               dummy_tex_img = VK_NULL_HANDLE;
    VkDeviceMemory        dummy_tex_mem = VK_NULL_HANDLE;
    VkImageView           dummy_tex_view = VK_NULL_HANDLE;
    VkImage               dummy_storage_img = VK_NULL_HANDLE;
    VkDeviceMemory        dummy_storage_mem = VK_NULL_HANDLE;
    VkImageView           dummy_storage_view = VK_NULL_HANDLE;
    VkImage               dummy_img3d = VK_NULL_HANDLE;
    VkDeviceMemory        dummy_img3d_mem = VK_NULL_HANDLE;
    VkImageView           dummy_img3d_view = VK_NULL_HANDLE;
    VkImage               dummy_cube = VK_NULL_HANDLE;
    VkDeviceMemory        dummy_cube_mem = VK_NULL_HANDLE;
    VkImageView           dummy_cube_view = VK_NULL_HANDLE;
    VkImageView           dummy_cubearr_view = VK_NULL_HANDLE;
    VkImageView           dummy_img2darr_view = VK_NULL_HANDLE;
    VkImage               dummy_uimg2d = VK_NULL_HANDLE;
    VkDeviceMemory        dummy_uimg2d_mem = VK_NULL_HANDLE;
    VkImageView           dummy_uimg2d_view = VK_NULL_HANDLE;
    VkImage               dummy_uimg3d = VK_NULL_HANDLE;
    VkDeviceMemory        dummy_uimg3d_mem = VK_NULL_HANDLE;
    VkImageView           dummy_uimg3d_view = VK_NULL_HANDLE;
    VkSampler             dummy_sampler = VK_NULL_HANDLE;
    VkBufferView          dummy_tbuf[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    uint64_t              dummy_buf_bda = 0;
    VkBuffer              bindless_mat_buf = VK_NULL_HANDLE;
    uint64_t              bindless_mat_bda = 0;
    VkDeviceMemory        bindless_mat_mem = VK_NULL_HANDLE;
    SmBindlessMatEntry*   bindless_mat_ptr = nullptr;
    VkBuffer              mega_meta_buf = VK_NULL_HANDLE;
    VkDeviceMemory        mega_meta_mem = VK_NULL_HANDLE;
    SmMegaDrawMeta*       mega_meta_ptr = nullptr;
    uint64_t              mega_meta_bda = 0;
    VkBuffer              mega_idx_buf = VK_NULL_HANDLE;
    VkDeviceMemory        mega_idx_mem = VK_NULL_HANDLE;
    SmMegaIdxMeta*        mega_idx_ptr = nullptr;
    uint64_t              mega_idx_bda = 0;
    VkBuffer              mega_ind_bda_buf = VK_NULL_HANDLE;
    VkDeviceMemory        mega_ind_bda_mem = VK_NULL_HANDLE;
    uint64_t*             mega_ind_bda_ptr = nullptr; // 2x u64/draw: {ind_buf_bda, cnt_buf_bda}
    uint64_t              mega_ind_bda_bda = 0;
    std::atomic<uint32_t> mega_meta_cursor{0};
    std::atomic<uint32_t> mdi_gen_cursor{1};
    std::unordered_map<uint64_t, uint32_t> bl_tex_map;  // hash(view, samp, lay) -> slot 1..SM_BINDLESS_MAX_TEX-1
    std::unordered_map<VkImageView, std::vector<uint64_t>> bl_tex_view_keys;
    std::unordered_map<VkSampler, std::vector<uint64_t>>   bl_tex_samp_keys;
    std::unordered_map<uint64_t, uint32_t> bl_img_map;  // hash(view, lay) -> slot 1..SM_BINDLESS_MAX_IMG-1
    std::unordered_map<VkImageView, std::vector<uint64_t>> bl_img_view_keys;
    std::unordered_map<uint64_t, uint32_t> bl_img3d_map; // hash(view, lay) -> slot 1..SM_BINDLESS_MAX_IMG3D-1
    std::unordered_map<VkImageView, std::vector<uint64_t>> bl_img3d_view_keys;
    std::unordered_map<uint64_t, uint32_t> bl_cube_map;  // hash(view, lay) -> slot 1..SM_BINDLESS_MAX_CUBE-1
    std::unordered_map<VkImageView, std::vector<uint64_t>> bl_cube_view_keys;
    std::unordered_map<uint64_t, uint32_t> bl_cubearr_map; // hash(view, lay) -> slot 1..SM_BINDLESS_MAX_CUBEARR-1
    std::unordered_map<VkImageView, std::vector<uint64_t>> bl_cubearr_view_keys;
    std::unordered_map<uint64_t, uint32_t> bl_uimg3d_map;
    std::unordered_map<VkImageView, std::vector<uint64_t>> bl_uimg3d_view_keys;
    std::unordered_map<uint64_t, uint32_t> bl_uimg2d_map;
    std::unordered_map<VkImageView, std::vector<uint64_t>> bl_uimg2d_view_keys;
    std::unordered_map<uint64_t, uint32_t> bl_img2darr_map;
    std::unordered_map<VkImageView, std::vector<uint64_t>> bl_img2darr_view_keys;
    std::unordered_map<VkSampler, uint32_t>   bl_samp_map;
    std::unordered_map<VkBufferView, uint32_t> bl_tbuf_map[3]; // [0=float,1=uint,2=sint] -> slot 1..SM_BINDLESS_MAX_TBUF-1
    uint32_t bl_tex_next = 1, bl_img_next = 1, bl_img3d_next = 1, bl_cube_next = 1, bl_cubearr_next = 1, bl_samp_next = 1;
    uint32_t bl_uimg3d_next = 1, bl_uimg2d_next = 1, bl_img2darr_next = 1;
    uint32_t bl_tbuf_next[3] = {1, 1, 1};
    // FIFO quarantine freelists for destroyed bindless slots (prevents permanent heap exhaustion on transient views!)
    std::deque<uint32_t> bl_tex_free, bl_img_free, bl_img3d_free, bl_cube_free, bl_cubearr_free, bl_samp_free;
    std::deque<uint32_t> bl_uimg3d_free, bl_uimg2d_free, bl_img2darr_free;
    std::deque<uint32_t> bl_tbuf_free[3];

    // v2.0 Indirect-First Self-Contained Multi-Slot Scratch Ring (enables cross-cascade / cross-pass concurrency!)
    SmRasterSlot slots[SM_MAX_RASTER_SLOTS];
    uint32_t num_slots = 1u;
    std::atomic<uint32_t> slot_cursor{0};
    inline SmRasterSlot& slot(uint32_t idx) { return slots[(idx < num_slots) ? idx : 0u]; }
    inline const SmRasterSlot& slot(uint32_t idx) const { return slots[(idx < num_slots) ? idx : 0u]; }

    VkBuffer gs_vert_buf = VK_NULL_HANDLE;     VkDeviceMemory gs_vert_mem = VK_NULL_HANDLE;     uint64_t gs_vert_bda = 0;
    VkBuffer tess_patch_buf = VK_NULL_HANDLE;  VkDeviceMemory tess_patch_mem = VK_NULL_HANDLE;
    VkBuffer mesh_task_buf = VK_NULL_HANDLE;   VkDeviceMemory mesh_task_mem = VK_NULL_HANDLE;   uint64_t mesh_task_bda = 0;
    uint32_t cap_gs_verts = 0;
    uint32_t cap_tess_patch_vec4 = 0;
    uint32_t cap_mesh_tasks = 0;

    VkBuffer idx_cache_buf = VK_NULL_HANDLE;   VkDeviceMemory idx_cache_mem = VK_NULL_HANDLE;   uint64_t idx_cache_bda = 0;
    static constexpr uint32_t IDX_SNAP_SLOTS = 16384u; // 16384 * 64 * 4B = 4 MB immutable per-buffer chunk-gen snapshots
    VkBuffer idx_snap_buf = VK_NULL_HANDLE;    VkDeviceMemory idx_snap_mem = VK_NULL_HANDLE;    uint32_t* idx_snap_ptr = nullptr; uint64_t idx_snap_bda = 0;
    std::atomic<uint32_t> idx_snap_cursor{1};
    static constexpr uint32_t MAX_COPY_DESCS = 262144u; // 262144 * 24B = 6 MB ring of VkBufferCopy descriptors for batched BDA copy
    VkBuffer copy_desc_buf = VK_NULL_HANDLE;   VkDeviceMemory copy_desc_mem = VK_NULL_HANDLE;   VkBufferCopy* copy_desc_ptr = nullptr; uint64_t copy_desc_bda = 0;
    std::atomic<uint32_t> copy_desc_cursor{0};
    VkBuffer dummy_buf = VK_NULL_HANDLE;       VkDeviceMemory dummy_mem = VK_NULL_HANDLE;
    VkBuffer cubemap_face_buf[6] = {};         VkDeviceMemory cubemap_face_mem[6] = {};         uint64_t cubemap_face_bda[6] = {};
    VkBuffer layered_stack_buf[SM_MAX_MRT] = {}; VkDeviceMemory layered_stack_mem[SM_MAX_MRT] = {};
    uint64_t layered_stack_bda[SM_MAX_MRT] = {}; VkDeviceSize layered_stack_cap[SM_MAX_MRT] = {};

    static constexpr uint32_t MAX_DRAWS_IN_FLIGHT = 262144;
    static constexpr uint32_t MAX_DS_RING         = 32768;
    static constexpr uint32_t MAX_IND_SLOTS       = 32768;
    static constexpr uint32_t MAX_AUX_SLOTS       = 8192;
    VkBuffer vs_ubo_buf = VK_NULL_HANDLE;      VkDeviceMemory vs_ubo_mem = VK_NULL_HANDLE; void* vs_ubo_ptr = nullptr; uint64_t vs_ubo_bda = 0;
    VkBuffer gs_ubo_buf = VK_NULL_HANDLE;      VkDeviceMemory gs_ubo_mem = VK_NULL_HANDLE; void* gs_ubo_ptr = nullptr;
    VkBuffer tess_ubo_buf = VK_NULL_HANDLE;    VkDeviceMemory tess_ubo_mem = VK_NULL_HANDLE; void* tess_ubo_ptr = nullptr;
    VkBuffer fs_ubo_buf = VK_NULL_HANDLE;      VkDeviceMemory fs_ubo_mem = VK_NULL_HANDLE; void* fs_ubo_ptr = nullptr;
    VkBuffer clr_ubo_buf = VK_NULL_HANDLE;     VkDeviceMemory clr_ubo_mem = VK_NULL_HANDLE; void* clr_ubo_ptr = nullptr;
    VkBuffer batch_push_buf = VK_NULL_HANDLE;  VkDeviceMemory batch_push_mem = VK_NULL_HANDLE; void* batch_push_ptr = nullptr; uint64_t batch_push_bda = 0;
    VkBuffer batch_dyn_off_buf = VK_NULL_HANDLE; VkDeviceMemory batch_dyn_off_mem = VK_NULL_HANDLE; uint32_t* batch_dyn_off_ptr = nullptr; uint64_t batch_dyn_off_bda = 0;
    VkBuffer xfb_state_buf = VK_NULL_HANDLE;   VkDeviceMemory xfb_state_mem = VK_NULL_HANDLE;
    VkBuffer xfb_meta_buf = VK_NULL_HANDLE;    VkDeviceMemory xfb_meta_mem = VK_NULL_HANDLE; void* xfb_meta_ptr = nullptr;
    std::atomic<uint32_t> batch_meta_cursor{0};
    std::atomic<uint32_t> xfb_meta_cursor{0};

    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> clear_ds;
    std::vector<VkDescriptorSet> bin_ds;
    std::vector<VkDescriptorSet> fine_ds;
    std::vector<VkDescriptorSet> ind_prep_ds;
    std::vector<VkDescriptorSet> depth_only_ds;
    std::vector<VkDescriptorSet> blit_ds;
    std::vector<VkDescriptorSet> img_sync_ds;
    std::vector<VkDescriptorSet> hiz_update_ds;
    std::vector<VkDescriptorSet> xfb_ds;
    std::vector<VkDescriptorSet> vs_int_ds;
    std::vector<VkDescriptorSet> gs_int_ds;
    std::vector<VkDescriptorSet> fs_int_ds;
    std::atomic<uint32_t> draw_cursor{0};
    uint32_t ind_cursor = 0;
    uint32_t clear_cursor = 0;
    uint32_t blit_cursor = 0;
    uint32_t img_sync_cursor = 0;
    uint32_t xfb_ds_cursor = 0;
    uint32_t vs_ds_cursor = 0, gs_ds_cursor = 0, fs_ds_cursor = 0, bin_ds_cursor = 0, fine_ds_cursor = 0, dep_ds_cursor = 0, hiz_ds_cursor = 0;
    std::atomic<uint64_t> ds_cache_gen{1};
    std::shared_mutex ds_pool_mtx;
    std::unordered_map<uint64_t, VkDescriptorSet> vs_ds_cache;
    std::unordered_map<uint64_t, VkDescriptorSet> gs_ds_cache;
    std::unordered_map<uint64_t, VkDescriptorSet> fs_ds_cache;
    std::unordered_map<uint64_t, VkDescriptorSet> bin_ds_cache;
    std::unordered_map<uint64_t, VkDescriptorSet> fine_ds_cache;
    std::unordered_map<uint64_t, VkDescriptorSet> dep_ds_cache;
    std::unordered_map<uint64_t, VkDescriptorSet> hiz_ds_cache;
    std::unordered_map<uint64_t, VkDescriptorSet> ind_prep_ds_cache;
    std::unordered_map<uint64_t, VkDescriptorSet> img_sync_ds_cache;

    VkBuffer blit_scratch_buf = VK_NULL_HANDLE;
    VkDeviceMemory blit_scratch_mem = VK_NULL_HANDLE;
    VkDeviceSize blit_scratch_sz = 0;

    std::vector<std::pair<VkBuffer, VkDeviceMemory>> retired_bufs;
};

struct SmQueue {
    VK_LOADER_DATA loader_data;
    SmDevice* dev = nullptr;
    VkQueue real_q = VK_NULL_HANDLE;
    uint32_t q_idx = 0;
    std::mutex mtx;
};

struct SmQueryPool {
    VkQueryPool real_qp = VK_NULL_HANDLE;
    VkQueryType orig_type = VK_QUERY_TYPE_TIMESTAMP;
    uint32_t query_count = 0;
    VkQueryPipelineStatisticFlags pstats_flags = 0;
    // v1.2 Real GPU Occlusion / XFB / PipelineStatistics / PrimitivesGenerated counter buffer (host-visible + coherent + BDA)
    VkBuffer occ_buf = VK_NULL_HANDLE;
    VkDeviceMemory occ_mem = VK_NULL_HANDLE;
    uint32_t* occ_ptr = nullptr;
    uint64_t occ_bda = 0;
    uint32_t query_stride_u32 = 1u;
};

struct SmDsBufBinding {
    VkBuffer real_buf = VK_NULL_HANDLE;
    VkDeviceSize base_offset = 0;
    uint64_t res_id = 0;
};

struct SmVsLayoutKey {
    uint32_t sm_set_index = 0;
    uint32_t push_off = 0;
    uint32_t push_size = 0;
    bool uses_bindless_heap = false;
    std::vector<uint64_t> dsl_ids; // 0 for sets unused by VS (-> empty_dsl), else monotonic dsl_id
    bool operator==(const SmVsLayoutKey& o) const {
        return sm_set_index == o.sm_set_index && push_off == o.push_off &&
               push_size == o.push_size && uses_bindless_heap == o.uses_bindless_heap && dsl_ids == o.dsl_ids;
    }
};
struct SmVsLayoutKeyHash {
    size_t operator()(const SmVsLayoutKey& k) const {
        uint64_t h = 0xcbf29ce484222325ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 0x100000001b3ULL; };
        mix(k.sm_set_index); mix(k.push_off); mix(k.push_size); mix(k.uses_bindless_heap ? 1ULL : 0ULL);
        for (uint64_t d : k.dsl_ids) mix(d);
        return (size_t)h;
    }
};
struct SmVsPipeKey {
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::vector<uint32_t> spv;
    std::vector<uint8_t>  spec_blob;
    bool operator==(const SmVsPipeKey& o) const {
        return layout == o.layout && spv == o.spv && spec_blob == o.spec_blob;
    }
};
struct SmVsPipeKeyHash {
    size_t operator()(const SmVsPipeKey& k) const {
        uint64_t h = 0xcbf29ce484222325ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 0x100000001b3ULL; };
        mix((uint64_t)(uintptr_t)k.layout);
        mix((uint64_t)k.spv.size());
        for (uint32_t w : k.spv) mix(w);
        mix((uint64_t)k.spec_blob.size());
        for (uint8_t b : k.spec_blob) mix(b);
        return (size_t)h;
    }
};

struct SmDevice {
    VK_LOADER_DATA loader_data;
    SmPhysicalDevice* pd = nullptr;
    BackendDevFns fn;
    BackendDevFns raw_fn;
    VkDevice real_dev = VK_NULL_HANDLE;
    std::atomic<bool> device_lost{false};
    SmQueue* main_queue = nullptr;
    std::vector<SmQueue*> queues;
    std::vector<SmQueue*> qf_queues[3];
    // v1.9 Multi-Queue Async Compute DAG (dedicated internal H20 qf[2] queues + per-lane Timeline Semaphores)
    VkSemaphore dag_lane_sem[8] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
                                   VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    std::atomic<uint64_t> dag_lane_seq[8];
    std::vector<SmQueue*> dag_async_queues;
    std::mutex dag_submit_mtx;
    SmRasterEngine rast;
    VkDescriptorSetLayout empty_dsl = VK_NULL_HANDLE; // v1.6 zero-binding placeholder for FS-only sets in canonical VS layouts
    uint64_t dsl_id_seq = 1;
    std::unordered_map<VkDescriptorSetLayout, uint64_t> dsl_id_map;
    std::unordered_map<SmVsLayoutKey, VkPipelineLayout, SmVsLayoutKeyHash> vs_layout_cache;
    std::unordered_map<SmVsPipeKey, VkPipeline, SmVsPipeKeyHash> vs_pipe_cache;
    uint32_t vs_pipe_cache_hits = 0;
    struct SmFsCachedPipe {
        std::mutex compile_mtx;
        VkShaderModule mod = VK_NULL_HANDLE;
        VkShaderModule m4_mod = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipe[6] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
        VkPipeline m4_vars[64] = {};
    };
    std::unordered_map<SmVsLayoutKey, VkPipelineLayout, SmVsLayoutKeyHash> fs_layout_cache;
    std::unordered_map<SmVsPipeKey, SmFsCachedPipe*, SmVsPipeKeyHash> fs_pipe_cache;
    std::unordered_map<VkPipeline, SmFsCachedPipe*> fs_cached_by_pipe;
    uint32_t fs_pipe_cache_hits = 0;
    SmHopperBackend hopper;
    SmRtEngine rt;
    std::unordered_map<VkDescriptorSetLayout, uint32_t> dsl_dyn_counts;
    std::unordered_map<VkDescriptorSetLayout, std::vector<SmDynUboDesc>> dsl_dyn_ubos;
    std::unordered_map<VkDescriptorSetLayout, std::vector<SmDynBindSlot>> dsl_dyn_slots;
    std::unordered_map<VkDescriptorSetLayout, std::vector<SmImmutSampSlot>> dsl_immut_samps;
    std::unordered_map<VkDescriptorSetLayout, std::vector<uint32_t>> ubo_arr_dsl_bindings;
    std::unordered_set<VkDescriptorSetLayout> bindless_heap_dsls;
    std::unordered_map<VkDescriptorSet, std::vector<uint32_t>> ubo_arr_set_bindings;
    std::unordered_map<VkDescriptorPool, std::vector<VkDescriptorSet>> pool_ubo_arr_sets;
    std::atomic<bool> has_ubo_arr_sets{false};
    std::atomic<uint32_t> samp_destroy_gen{1};
    std::atomic<uint64_t> next_res_id{1};
    std::unordered_map<VkDescriptorPool, std::unordered_set<VkDescriptorSet>> pool_alloc_sets;
    std::unordered_map<VkBuffer, uint64_t>     live_buf_id;
    std::unordered_map<VkImageView, uint64_t>  live_iview_id;
    std::unordered_map<VkSampler, uint64_t>    live_samp_id;
    struct SmBufViewMeta {
        SmBuffer*    buf = nullptr;
        VkDeviceSize off = 0;
        VkDeviceSize end = UINT64_MAX;
        uint64_t     res_id = 0;
        uint32_t     bl_slot[3] = {0, 0, 0}; // per-kind bindless slot (0=float, 1=uint, 2=sint)
        uint8_t      kind = 0; // native VkFormat kind: 0=float/norm, 1=uint, 2=sint
    };
    std::unordered_map<VkBufferView, SmBufViewMeta> buf_view_meta;
    std::atomic<uint64_t> ds_dyn_ubo_gen{1};                          // v2.0: invalidates per-CB lock-free dyn UBO MRU
    std::atomic<uint64_t> ds_res_gen{1};                              // v1.3f: invalidates fast_ind & legacy checks
    std::atomic<uint64_t> ds_destroy_gen{1};                          // Opt 25.2: bumped ONLY on resource destruction (lock-free per-DS mat_cache!)
    struct SmDsBufRange {
        VkBuffer     buf = VK_NULL_HANDLE;
        VkDeviceSize off = 0;
        VkDeviceSize end = UINT64_MAX;
        uint32_t     binding = 0;
        uint8_t      writable = 0;
        uint8_t      is_dyn = 0;
        uint8_t      is_ubo = 0;
        uint8_t      is_array = 0;
    };
    struct SmDsResEntry { uint32_t binding; SmDsResourceRec rec; };
    struct SmDsDynEntry { uint32_t binding; SmDsBufBinding  rec; };
    // v2.0 Step 4.3B: Consolidated per-DS metadata with recycled free-list (1 hash lookup per vkUpdateDescriptorSets, 0 malloc/free!)
    struct SmDsMeta {
        std::vector<SmDsResEntry> res;
        std::vector<SmDsDynEntry> dyn;
        std::vector<SmImage*>     imgs;
        std::vector<SmDsBufRange> bufs;
        uint64_t res_bmask = 0ULL;
        uint64_t buf_bmask = 0ULL;
        bool has_storage_img = false;
        bool imgs_overflow = false;
        bool bufs_overflow = false;
        bool mat_cached = false;
        bool dyn_cached = false;
        uint8_t fast_flags = 0u; // bit0=imgs_ovf, bit1=bufs_ovf, bit2=has_stor_img, bit5=has_any_img, bit6=has_any_buf
        std::atomic<uint64_t> res_gen{1ULL}; // Opt 25.2: per-DS lock-free mat_cache invalidation generation
        void clear() { res.clear(); dyn.clear(); imgs.clear(); bufs.clear(); res_bmask = 0ULL; buf_bmask = 0ULL; has_storage_img = false; imgs_overflow = false; bufs_overflow = false; mat_cached = false; dyn_cached = false; fast_flags = 0u; res_gen.fetch_add(1ULL, std::memory_order_release); }
    };
    // DX12 Opt Pack v7.1: Lock-free O(1) open-addressed seqlock cache for hot bindless/heap VkDescriptorSets
    // (eliminates global dev->mtx contention across 16k+ vkd3d-proton vkUpdateDescriptorSets / vkCopyDescriptorSets / frame!)
    static constexpr uint32_t DS_FAST_CAP = 512u; // power of 2
    struct SmDsFastEntry {
        std::atomic<uint64_t> ds{0ULL};
        std::atomic<uint64_t> promo_bmask{0ULL};
        std::atomic<uint32_t> flags{0u}; // bit0=imgs_ovf, bit1=bufs_ovf, bit2=has_stor_img, bit3=has_promo_ubo, bit4=promo_bmask_hi, bit5=has_any_img, bit6=has_any_buf
        std::atomic<uint32_t> pad{0u};
    };
    std::atomic<uint64_t> ds_fast_seq{0ULL}; // even=stable, odd=writer under dev->mtx
    std::atomic<uint32_t> ds_fast_cnt{0u};
    std::atomic<bool>     ds_fast_ubo_exact{true};
    std::atomic<bool>     ds_fast_meta_exact{true}; // true iff EVERY live DS with (has_any_img|has_any_buf|has_stor_img) is in ds_fast[]
    SmDsFastEntry         ds_fast[DS_FAST_CAP];
    struct SmSampBlCache { VkSampler samp = VK_NULL_HANDLE; uint32_t slot = 0; uint64_t res_id = 0; };
    SmSampBlCache samp_bl_cache[64];
    struct SmTbufBlCache { VkBufferView bv = VK_NULL_HANDLE; uint32_t slot = 0; uint8_t kind = 0; uint64_t res_id = 0; };
    SmTbufBlCache tbuf_bl_cache[64];
    struct SmDsMetaCache { VkDescriptorSet ds = VK_NULL_HANDLE; SmDsMeta* meta = nullptr; };
    SmDsMetaCache ds_meta_cache[64];
    std::unordered_map<VkDescriptorSet, SmDsMeta*> ds_meta_map;
    std::vector<SmDsMeta*> ds_meta_free;
    std::unordered_map<uint32_t, VkFormatFeatureFlags> linear_fmt_feats;
    std::unordered_map<uint32_t, VkFormatFeatureFlags> optimal_fmt_feats;
    std::unordered_map<VkDeviceMemory, VkMemoryPropertyFlags> mem_props_map;
    std::unordered_map<VkDeviceMemory, std::pair<void*, VkDeviceSize>> mem_mapped_map;
    struct SmMemRange { VkDeviceMemory mem; VkDeviceSize start, end; };
    std::vector<SmBuffer*> idx_cache_bufs;
    std::vector<SmMemRange> bda_queried_ranges; // protected by dev->mtx; exact memory-alias tracking for BDA hazard
    std::atomic<bool> idx_cache_any_bda_queried{false};
    std::atomic<bool> any_ds_imgs_overflow{false};
    std::atomic<bool> any_ds_bufs_overflow{false};
    std::atomic<bool> any_app_cs_uses_bda{false};
    std::atomic<uint32_t> idx_cache_epoch{1};
    std::atomic<uint32_t> bda_write_epoch{1};
    std::vector<SmImage*> storage_images;
    std::vector<SmImage*> aliased_images; // protected by dev->mtx; exact memory-range overlap tracking for DX12 Placed Resources
    bool has_bda = false;
    bool has_bda_cr = false;
    bool has_device_fault = false;
    bool has_nv_checkpoints = false;
    struct SmFaultBdaRec { uint64_t addr = 0; uint64_t size = 0; uint32_t seq = 0; char tag[48] = {0}; };
    std::mutex fault_bda_mtx;
    std::unordered_map<uint64_t, SmFaultBdaRec> fault_bda_live;
    std::vector<SmFaultBdaRec> fault_bda_freed;
    uint32_t fault_bda_seq = 0;
    std::atomic<uint32_t> device_fault_dump_cnt{0};
    bool has_tbuf_bindless = false;
    bool has_dyn_rend_local_read = false;
    uint32_t max_uab_sampled_images = 1048576u;
    bool has_storage_write_no_fmt = false;
    bool has_storage_read_no_fmt = false;
    bool linear_storage_image_coherent = false;
    std::atomic<int32_t> recording_cbs{0};
    std::atomic<int32_t> recording_gfx_cbs{0};
    std::atomic<uint64_t> alias_priv_bytes{0}; // total live private linear-alias VRAM bytes for ALIAS_BIT Placed RTs
    uint32_t compiled_gfx_pipes = 0;
    uint32_t failed_gfx_pipes = 0;
    VkPipelineCache internal_pipe_cache = VK_NULL_HANDLE;
    std::atomic<uint32_t> pcache_dirty_cnt{0};
    std::atomic<uint32_t> pcache_saved_cnt{0};
    std::atomic<uint64_t> pcache_last_save_ns{0};
    size_t pcache_last_saved_sz = 0;
    std::mutex pcache_save_mtx;
    struct SmAsyncCompileJob {
        SmPipeline* sp = nullptr;
        uint8_t kind = 0; // 0=base+pers+m4, 1/2/4=fs_mode, 6=vsfs_quad, 7=mode5
    };
    std::mutex async_mtx;
    std::condition_variable async_cv;
    std::deque<SmAsyncCompileJob> async_q;
    std::vector<std::thread> async_workers;
    bool async_stop = false;
    uint32_t a4_lower_mask = 0u;
    std::mutex mtx;
    std::recursive_mutex res_mtx;
};

struct SmPushDescSet {
    bool active = false;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::vector<VkWriteDescriptorSet> writes;
    std::vector<std::vector<VkDescriptorBufferInfo>> bufs;
    std::vector<std::vector<VkDescriptorImageInfo>>  imgs;
    std::vector<std::vector<SmImage*>>               sm_imgs;
    std::vector<std::vector<VkBufferView>>           bvs;
    std::vector<SmDsResourceRec>                     recs;
};

struct SmBatchedDraw {
    bool is_indirect = false;
    VkDescriptorSet ind_prep_ds = VK_NULL_HANDLE;
    uint64_t ind_buf_bda = 0;
    uint64_t cnt_buf_bda = 0;
    uint32_t ind_w_off = 0;
    uint32_t count_w_off = 0xFFFFFFFFu;
    uint32_t draw_idx = 0;
    uint32_t indexed = 0;
    uint32_t topo_code = 0;
    uint32_t vs_slot = 0;
    uint32_t total_verts = 0;
    uint32_t total_tris = 0;
    uint32_t tris_per_inst = 0;
    uint32_t verts_per_inst = 0;
    uint32_t clip_vert_base = 0;
    uint32_t tri_setup_base = 0;
    uint32_t bin_rflags = 0;
    uint32_t bin_rflags2 = 0;
    uint32_t clip_cull_slot = 0;
    float min_db = 0.0f, max_db = 1.0f;
    VkPipeline vs_pipe = VK_NULL_HANDLE;
    VkPipelineLayout vs_layout = VK_NULL_HANDLE;
    uint64_t vs_run_key = 0;
    uint32_t sm_set_index = 0;
    VkDescriptorSet vs_ds = VK_NULL_HANDLE;
    VkDescriptorSet app_sets[8];
    uint32_t app_set_mask = 0;
    static constexpr uint32_t MAX_DYN = 8u;
    uint32_t app_dyn_cnt[8];
    uint32_t app_dyn_off[8][MAX_DYN];
    uint32_t push_pool_off = 0;
    uint32_t push_size = 0;
    uint32_t fs_dyn_ubo_byte_off = 0;
    uint32_t vs_dyn_ubo_byte_off = 0;
    int32_t  mat_pool_idx = -1;
    bool has_mat_entry = false;
    const SmPipeline* vs_owner_pipe = nullptr;
    const SmPipelineLayout* vs_pl = nullptr;
    uint32_t tap_global_draw_id = 0xFFFFFFFFu;
    VkViewport vp{};
    int32_t sc_x0 = 0, sc_y0 = 0, sc_x1 = 0, sc_y1 = 0;
    float dbias_const = 0.f, dbias_slope = 0.f, dbias_clamp = 0.f, line_width = 1.f;
    uint64_t idx_bda = 0;
    uint32_t idx_byte_off = 0;
    uint32_t idx_first = 0;
    uint32_t idx_max_elem = 0;
    uint32_t idx_cache_gen = 0;
    uint32_t idx_bda_epoch = 0;
    uint8_t  idx_type_code = 0; // 0=none, 1=u16, 2=u32, 3=u8
    bool     idx_prim_restart = false;
    uint32_t occ_query_idx = 0; // Opt 15.2: per-draw occlusion query index for Multi-Query OccBatch
};

struct SmDrawBatch {
    bool active = false;
    bool is_indirect = false;
    bool is_occ_direct = false;
    SmQueryPool* occ_qp = nullptr;
    bool is_mdi_gpu_compact = false;
    bool mdi_indexed = false;
    uint64_t mdi_ind_bda = 0;
    uint64_t mdi_cnt_bda = 0;
    uint32_t mdi_draw_count = 0;
    uint32_t mdi_base_draw_id = 0;
    uint32_t mdi_stride_words = 0;
    uint32_t mdi_vslot_base = 0;
    bool fs_has_discard = false;
    bool is_blend_peel = false;
    bool eff_dtest = false;
    bool eff_stest = false;
    bool has_col_rt = false;
    uint32_t fs_extra_cfg = 0;
    SmFsParamsUBO fs_ubo_cpu{};
    SmPipeline* fs_owner_pipe = nullptr;
    uint32_t W = 0, H = 0, tx = 0, ty = 0;
    uint32_t slot_id = 0;
    uint32_t vert_stride_vec4 = SM_VERT_STRIDE_VEC4;
    uint32_t fs_slot = 0;
    uint32_t fs_peel_slots[6] = {0, 0, 0, 0, 0, 0};
    uint32_t fine_rflags = 0;
    uint32_t fine_rflags2 = 0;
    uint32_t stn_front_cfg = 0;
    uint32_t stn_back_cfg = 0;
    uint32_t stn_refs = 0;
    uint32_t stn_flags = 0;
    float min_db = 0.0f, max_db = 1.0f;
    uint32_t extra_v_base = 0, extra_t_base = 0;
    bool eff_dwrite = false;
    bool can_use_hiz = false;
    SmImage* dep_img = nullptr;
    SmImage* col_imgs[SM_MAX_MRT] = {nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr};
    VkDescriptorSet bin_ds = VK_NULL_HANDLE;
    VkDescriptorSet fine_ds = VK_NULL_HANDLE;
    VkDescriptorSet fs_ds = VK_NULL_HANDLE;
    VkDescriptorSet dep_ds = VK_NULL_HANDLE;
    VkDescriptorSet hiz_ds = VK_NULL_HANDLE;
    // Captured FS app bindings (constant across all draws in a color batch)
    VkDescriptorSet fs_app_sets[8] = {VK_NULL_HANDLE};
    uint32_t fs_app_set_mask = 0;
    uint32_t fs_app_dyn_cnt[8] = {0};
    uint32_t fs_app_dyn_off[8][SmBatchedDraw::MAX_DYN] = {{0}};
    uint8_t fs_push_data[256] = {0};
    uint32_t fs_push_size = 0;
    uint64_t fs_state_hash = 0;
    uint32_t accum_verts = 0;
    uint32_t accum_tris = 0;
    std::vector<SmBatchedDraw> draws;
};

#include "smrast_seccmd.h"

struct SmClusterSegment {
    VkCommandBuffer pre_cb = VK_NULL_HANDLE;
    uint64_t cu_tris_ptr = 0;
    uint64_t cu_vis_ptr = 0;
    uint64_t cu_depth_ptr = 0;
    uint64_t cu_hiz_ptr = 0;
    uint32_t total_tris = 0;
    uint32_t W = 0, H = 0, tx = 0, ty = 0;
    uint32_t fine_flags = 0, fine_flags2 = 0;
    float min_db = 0.0f, max_db = 1.0f;
};

struct SmDagSeg {
    VkCommandBuffer cb = VK_NULL_HANDLE;
    uint32_t lane = 0; // 0 = caller queue, 1..N = dev->dag_async_queues[lane-1]
    uint32_t pred_cnt = 0;
    uint32_t preds[8] = {0};
};

struct SmWaveMatRec {
    SmPipeline*     fs_owner_pipe = nullptr;
    VkDescriptorSet fs_ds = VK_NULL_HANDLE;
    uint32_t        fs_app_set_mask = 0u;
    VkDescriptorSet fs_app_sets[8] = {};
    uint32_t        fs_app_dyn_cnt[8] = {};
    uint32_t        fs_app_dyn_off[8][SmBatchedDraw::MAX_DYN] = {};
    uint32_t        fs_push_size = 0u;
    uint8_t         fs_push_data[128] = {};
    uint32_t        lay_slots[6] = {};
};

struct SmWaveRtJob {
    bool            is_nanite = false;
    bool            is_indirect = false;
    bool            is_discard = false;
    bool            is_blend_peel = false;
    bool            use_mega_idx_reuse = false;
    bool            can_fuse_dep = false;
    bool            do_hiz = false;
    bool            eff_dwrite = false;
    bool            can_use_hiz = false;
    bool            has_fs = false;
    bool            fs_reads_any_buf = false;
    bool            dpx_bin_ok = false;
    bool            uber_ok = false;
    bool            m5_split_tiles = false;
    bool            mode5_atest = false;
    bool            mode5_vis = false;
    bool            mode4_single = false;
    uint32_t        m4_var_mask = 0u;
    uint32_t        slot_id = 0u;
    uint32_t        meta_base = 0u;
    uint32_t        K = 0u;
    uint32_t        M = 0u;
    uint32_t        total_tris = 0u;
    uint32_t        vert_stride_vec4 = 0u;
    uint32_t        W = 0u, H = 0u, tx = 0u, ty = 0u, cap_tiles = 0u;
    uint32_t        extra_v_base = 0u, extra_t_base = 0u;
    uint32_t        b_fl = 0u, b_fl2 = 0u;
    uint32_t        fine_rflags = 0u, fine_rflags2 = 0u, fuse_bits = 0u;
    uint32_t        fine_pm = 0u, kDP = 1u, num_lay_passes = 1u;
    float           min_db = 0.0f, max_db = 1.0f;
    VkViewport      vp0{};
    int32_t         sc_x0 = 0, sc_y0 = 0, sc_x1 = 0, sc_y1 = 0;
    float           dbias_const = 0.0f, dbias_slope = 0.0f, dbias_clamp = 0.0f, line_width = 1.0f;
    float           d0_min_db = 0.0f, d0_max_db = 1.0f;
    VkDescriptorSet bin_ds = VK_NULL_HANDLE;
    VkDescriptorSet fine_ds = VK_NULL_HANDLE;
    VkDescriptorSet dep_ds = VK_NULL_HANDLE;
    VkDescriptorSet hiz_ds = VK_NULL_HANDLE;
    SmImage*        dep_img = nullptr;
    SmImage*        col_imgs[SM_MAX_MRT] = {};
    int16_t         tx0 = 0, ty0 = 0, tx1 = 0, ty1 = 0;
    std::vector<SmWaveMatRec> mats;
    struct SmWaveBufRange { VkBuffer buf; VkDeviceSize off; VkDeviceSize end; bool is_texel_slab = false; };
    std::vector<SmWaveBufRange> fs_read_bufs;
    bool            war_xfer_synced = false; // true iff an explicit FRAGMENT_SHADER->TRANSFER execution barrier occurred since queued
};

struct SmCommandBuffer {
    VK_LOADER_DATA loader_data;
    SmDevice* dev = nullptr;
    VkCommandBuffer real_cb = VK_NULL_HANDLE;
    VkCommandPool owner_real_pool = VK_NULL_HANDLE;
    std::vector<SmClusterSegment> cluster_segs;
    std::vector<SmDagSeg> dag_segs;
    uint32_t dag_cur_pred_cnt = 0;
    uint32_t dag_cur_preds[8] = {0};
    // v2.0/v5 Pillar A: Cross-RP Batch Coalescing (linear_aliased & OPTIMAL RPs across catch-all/UAV barriers)
    bool     rp_buckets_deferred = false;
    bool     deferred_rp_has_opt_sync = false;
    bool     deferred_rp_dep_sync = false;
    bool     deferred_rp_dep_wrote = false;
    uint32_t deferred_rp_w = 0u, deferred_rp_h = 0u;
    SmImage* deferred_rp_dep = nullptr;
    uint32_t deferred_rp_dep_mip = 0u, deferred_rp_dep_lay = 0u;
    uint32_t deferred_rp_col_cnt = 0u;
    SmImage* deferred_rp_cols[SM_MAX_MRT] = {};
    uint32_t deferred_rp_col_mips[SM_MAX_MRT] = {};
    uint32_t deferred_rp_col_lays[SM_MAX_MRT] = {};
    bool     deferred_rp_col_sync[SM_MAX_MRT] = {};
    bool     deferred_rp_col_wrote[SM_MAX_MRT] = {};
    // v2.0 Pillar B: Single-Queue Barrierless Hopper CWD Multi-Slot Wave Engine
    std::vector<SmWaveRtJob> wave_rt_jobs;
    std::vector<SmWaveRtJob::SmWaveBufRange> wave_ring_writes; // disjoint 64KB-aligned ring-slab copies since last flush
    uint32_t wave_busy_slot_mask = 0u;
    uint32_t wave_next_slot = 1u;
    uint32_t wave_rp_slot_op = 0u;
    uint32_t wave_rp_slot_op2 = 0u;
    uint32_t wave_rp_slot_disc = 0u;
    uint32_t wave_rp_mdi_slot_mask = 0u;
    bool     force_new_mdi_bucket = false;
    uint32_t wave_rp_op_dep_draws = 0u;
    uint32_t wave_rp_op_col_mats = 0u;
    uint32_t wave_rp_disc_draws = 0u;
    uint32_t wave_rp_disc_mats = 0u;
    uint32_t split_base_inst_delta = 0u; // Non-zero during instance-split draws so gl_BaseInstance stays at original firstInstance!
    bool     wave_gfx_sets_clean = false;
    bool     wave_in_flush = false;
    std::vector<VkCommandBuffer> extra_real_cbs;
    bool is_secondary = false;
    bool is_recording = false;
    bool one_time_submit = false;
    bool has_gfx_rp = false;
    // v1.6/v26/v28 Provably-sound consumer-scoped barrier coalescer state (eliminates redundant inter-pass/EndRP/linear-alias/xfer barriers)
    bool cb_comp_for_comp = true;
    bool cb_comp_for_xfer = true;
    bool cb_comp_for_ind  = true;             // Opt 26.1: exact compute -> DRAW_INDIRECT dirty bit
    bool cb_xfer_for_comp = true;             // Opt 28.1: exact TRANSFER -> COMPUTE dirty bit
    bool cb_xfer_for_xfer = true;             // Opt 28.1: exact TRANSFER -> TRANSFER dirty bit
    bool cb_xfer_for_ind  = true;             // Opt 28.1: exact TRANSFER -> DRAW_INDIRECT dirty bit
    bool cb_comp_emulated_xfer = false;       // Opt 29.1: true iff a Compute BDA copy emulated a TRANSFER write since last sync
    bool cb_bda_cpy_need_bar = true;          // Opt 30.1: true iff a deferred COMPUTE->TRANSFER barrier is pending before next CopyBufBDA
    VkPipelineStageFlags cb_deferred_bar_dst = 0u; // Opt 26.1: deferred TRANSFER | DRAW_INDIRECT dst stages from ALL_COMMANDS barriers
    // Wave 3H-6: Per-buffer transfer-write tracking (prevents unrelated 16B CopyBuf from forcing DrawQuad/Clear barriers!)
    bool     cb_xfer_dirty      = true;
    VkBuffer cb_xfer_wr_bufs[8] = {};
    uint32_t cb_xfer_wr_buf_cnt = 0u;
    bool     cb_xfer_img_dirty  = true;
    bool     cb_xfer_buf_overflow = true;
    // Wave 3B-2 / 3D-3: Render-Graph per-image + SSBO compute hazard tracker (elides disjoint DrawQuad / Clear / AppCS / Barrier!)
    struct SmCompImgSub { SmImage* img; uint16_t mip; uint16_t lay; }; // 0xFFFF = wildcard
    SmCompImgSub cb_comp_wr_imgs[32] = {};
    uint32_t     cb_comp_wr_cnt = 0;
    SmImage*     cb_comp_rd_imgs[64] = {};
    uint32_t     cb_comp_rd_cnt = 0;
    bool         cb_comp_img_unknown = true;
    bool         cb_comp_ssbo_dirty = true;
    bool ran_bindless_comp = false;
    uint32_t cur_rast_slot = 0;
    std::vector<SmSecCmd> sec_cmds;

    bool in_render_pass = false;
    bool in_dyn_rendering = false;
    SmRenderPass* cur_rp = nullptr;
    SmFramebuffer* cur_fb = nullptr;
    VkRect2D cur_rp_area{};
    uint32_t tap_rp_idx = 0;
    uint32_t tap_cur_draw_id = 0xFFFFFFFFu;
    bool tap_in_gbuf_rp = false;
    bool calllog_mirror = false;
    uint32_t cur_subpass = 0;
    uint32_t cur_view_mask = 0;
    uint32_t cur_view_index = 0;
    uint32_t cur_layer_count = 1;
    uint32_t cur_target_layer = 0;
    bool     layer_filter_active = false;
    bool     did_layered_sync = false;
    uint32_t layered_clear_mask = 0;
    bool     deferred_clear_col0 = false;
    SmImage* deferred_clear_img0 = nullptr;
    uint32_t deferred_clear_w = 0;
    uint32_t deferred_clear_h = 0;
    uint32_t deferred_clear_words0[4] = {};
    uint32_t layered_clear_words[SM_MAX_MRT][4] = {{0}};
    float    layered_clear_depth = 1.0f;
    uint32_t layered_clear_stencil = 0;
    uint64_t layered_touched_mask = 0ULL;
    bool     layered_stack_active = false;
    bool     layered_stack_in_draw = false;
    uint32_t layered_stack_w = 0;
    uint32_t layered_stack_h = 0;
    uint32_t layered_stack_lc = 0;
    uint32_t layered_stack_nc = 0;
    SmImage* layered_stack_imgs[SM_MAX_MRT] = {};
    uint32_t layered_stack_mips[SM_MAX_MRT] = {};
    uint32_t layered_stack_lbases[SM_MAX_MRT] = {};
    VkBuffer layered_stack_orig_buf[SM_MAX_MRT] = {};
    uint64_t layered_stack_orig_bda[SM_MAX_MRT] = {};
    VkAttachmentLoadOp layered_col_load_op[SM_MAX_MRT] = {};
    VkAttachmentLoadOp layered_dep_load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    VkAttachmentLoadOp layered_stn_load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    SmImage* dyn_col_imgs[SM_MAX_MRT] = {nullptr};
    SmImageView* dyn_col_views[SM_MAX_MRT] = {nullptr};
    SmImage* dyn_res_imgs[SM_MAX_MRT] = {nullptr};
    bool dyn_col_store[SM_MAX_MRT] = {true,true,true,true,true,true,true,true};
    VkImageLayout dyn_col_layout[SM_MAX_MRT] = {};
    uint32_t dyn_col_mip[SM_MAX_MRT] = {};
    uint32_t dyn_col_lay[SM_MAX_MRT] = {};
    bool deferred_i2a_col[SM_MAX_MRT] = {};
    bool col_attach_authoritative[SM_MAX_MRT] = {};
    bool pass_wrote_direct_img[SM_MAX_MRT] = {};
    bool dyn_dep_store = true;
    bool dyn_stn_store = true;
    bool dyn_suspending = false;
    bool pass_wrote_col[SM_MAX_MRT] = {false,false,false,false,false,false,false,false};
    bool pass_wrote_dep = false;
    bool pass_wrote_stn = false;
    uint32_t dyn_col_count = 0;
    SmImage* dyn_dep_img = nullptr;
    SmImageView* dyn_dep_view = nullptr;
    uint32_t dyn_w = 0, dyn_h = 0;
    SmPipeline* cur_gfx_pipe = nullptr;
    SmPipeline* cur_comp_pipe = nullptr;
    SmPipeline* cur_rt_pipe = nullptr;
    SmPipeline* last_draw_pipe = nullptr;
    uint64_t last_draw_state_hash = 0;

    VkViewport cur_vp{0, 0, 1920, 1080, 0.0f, 1.0f};
    VkRect2D cur_scissor{{0, 0}, {1920, 1080}};
    VkViewport cur_vps[16] = {};
    VkRect2D cur_scissors[16] = {};
    uint32_t cur_vp_count = 1;
    uint32_t cur_sc_count = 1;
    bool has_vp = false;
    bool has_scissor = false;

    bool has_dyn_cull = false;        VkCullModeFlags dyn_cull = VK_CULL_MODE_NONE;
    bool has_dyn_front_face = false;  VkFrontFace dyn_front_face = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    bool has_dyn_topo = false;        VkPrimitiveTopology dyn_topo = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    bool has_dyn_depth_test = false;  bool dyn_depth_test = false;
    bool has_dyn_depth_write = false; bool dyn_depth_write = false;
    bool has_dyn_depth_op = false;    VkCompareOp dyn_depth_op = VK_COMPARE_OP_LESS;
    bool has_dyn_depth_bounds_en = false; bool dyn_depth_bounds_en = false;
    bool has_dyn_depth_bounds = false;    float dyn_min_depth_bounds = 0.0f, dyn_max_depth_bounds = 1.0f;
    bool has_dyn_depth_bias = false;  float dyn_depth_bias_const = 0.f, dyn_depth_bias_clamp = 0.f, dyn_depth_bias_slope = 0.f;
    bool has_dyn_depth_bias_repr = false; VkDepthBiasRepresentationEXT dyn_depth_bias_repr = VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT; bool dyn_depth_bias_exact = false;
    bool has_dyn_depth_bias_en = false; bool dyn_depth_bias_en = false;
    bool has_dyn_cwe = false; uint32_t dyn_cwe_cnt = 0; bool dyn_cwe[SM_MAX_MRT] = {true,true,true,true,true,true,true,true};
    bool has_dyn_drect = false; uint32_t dyn_drect_mask = 0; VkRect2D dyn_drects[8] = {};
    bool has_dyn_drect_en = false; bool dyn_drect_en = false;
    bool has_dyn_drect_mode = false; VkDiscardRectangleModeEXT dyn_drect_mode = VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT;
    bool has_dyn_vtx_input = false; SmVertexInputState dyn_vtx_input; uint64_t dyn_vtx_input_hash = 0;
    uint32_t dyn_vtx_input_strides[SM_MAX_VTX_BINDINGS] = {16,16,16,16,16,16,16,16};
    uint32_t dyn_vtx_input_inst_mask = 0; uint32_t dyn_vtx_input_vb_mask = 0;
    bool has_dyn_rast_discard = false;  bool dyn_rast_discard = false;
    bool has_dyn_prim_restart = false;  bool dyn_prim_restart = false;
    bool has_dyn_line_width = false;    float dyn_line_width = 1.0f;
    bool has_dyn_line_stipple = false;  uint32_t dyn_line_stipple_factor = 1u; uint16_t dyn_line_stipple_pattern = 0xFFFFu;
    bool has_dyn_blend_const = false; float dyn_blend_const[4] = {0.f, 0.f, 0.f, 0.f};

    // Wave A2 Dynamic State: Sample Locations, Fragment Shading Rate, Dynamic Rendering Local Read
    bool has_dyn_sample_locs = false; uint32_t dyn_sample_locs_cnt = 1u; float dyn_sample_locs[4][2] = {};
    bool has_dyn_sample_locs_en = false; bool dyn_sample_locs_en = false;
    bool has_dyn_vrs = false; uint32_t dyn_vrs_w = 1u, dyn_vrs_h = 1u;
    VkFragmentShadingRateCombinerOpKHR dyn_vrs_comb[2] = {
        VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR, VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR};
    SmImage* dyn_vrs_img = nullptr; SmImageView* dyn_vrs_view = nullptr;
    uint32_t dyn_vrs_texel_w = 16u, dyn_vrs_texel_h = 16u;
    bool has_dyn_att_locs = false; uint32_t dyn_att_locs[SM_MAX_MRT] = {0,1,2,3,4,5,6,7};
    bool has_dyn_in_att_idxs = false; uint32_t dyn_in_att_idxs[SM_MAX_MRT] = {0,1,2,3,4,5,6,7};

    bool has_dyn_stencil_test = false;       bool dyn_stencil_test = false;
    bool has_dyn_stencil_op[2] = {false, false};
    VkStencilOp dyn_stencil_fail[2] = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP};
    VkStencilOp dyn_stencil_pass[2] = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP};
    VkStencilOp dyn_stencil_dfail[2] = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP};
    VkCompareOp dyn_stencil_cmp[2] = {VK_COMPARE_OP_ALWAYS, VK_COMPARE_OP_ALWAYS};
    bool has_dyn_stencil_ref[2] = {false, false};  uint32_t dyn_stencil_ref[2] = {0, 0};
    bool has_dyn_stencil_cmask[2] = {false, false}; uint32_t dyn_stencil_cmask[2] = {0xFF, 0xFF};
    bool has_dyn_stencil_wmask[2] = {false, false}; uint32_t dyn_stencil_wmask[2] = {0xFF, 0xFF};

    // v1.2/Wave A1 Active Occlusion, PipelineStatistics, PrimitivesGenerated, XFB & Conditional Rendering state
    SmQueryPool* active_occ_qp = nullptr;
    uint32_t active_occ_idx = 0;
    SmQueryPool* active_xfb_qp = nullptr;
    uint32_t active_xfb_idx = 0;
    SmQueryPool* active_pstats_qp = nullptr;
    uint32_t active_pstats_idx = 0;
    SmQueryPool* active_pgen_qp = nullptr;
    uint32_t active_pgen_idx = 0;
    uint32_t active_pgen_stream = 0;
    SmQueryPool* active_mesh_pgen_qp = nullptr;
    uint32_t active_mesh_pgen_idx = 0;
    bool cond_render_active = false;
    SmBuffer* cond_render_buf = nullptr;
    VkDeviceSize cond_render_off = 0;
    bool cond_render_inverted = false;
    bool xfb_active = false;
    SmBuffer* xfb_bufs[4] = {nullptr, nullptr, nullptr, nullptr};
    VkDeviceSize xfb_offs[4] = {0, 0, 0, 0};
    VkDeviceSize xfb_sizes[4] = {0, 0, 0, 0};

    // v1.2/v2.0/v10 Lock-free per-CB 64-entry Direct-Mapped Descriptor Set Caches (eliminates per-draw dev->mtx contention!)
    uint64_t mru_gen = 0;
    uint64_t mru_key[8][64] = {{0}}; // 0=vs, 1=gs, 2=fs, 3=bin, 4=fine, 5=dep, 6=hiz, 7=ind
    VkDescriptorSet mru_ds[8][64] = {{VK_NULL_HANDLE}};
    uint64_t vs_ds_mru_key[128] = {0};
    VkDescriptorSet vs_ds_mru_val[128] = {VK_NULL_HANDLE};
    uint64_t ind_ds_mru_key[64] = {0};
    VkDescriptorSet ind_ds_mru_val[64] = {VK_NULL_HANDLE};
    // v2.0 Step 4.2: 1-entry zero-hash VS & IndPrep DS fast caches
    VkDescriptorSet last_vs_ds = VK_NULL_HANDLE;
    uint32_t last_vs_rslot = 0xFFFFFFFFu;
    uint32_t last_vs_vb_mask = 0u;
    VkBuffer last_vs_clip_buf = VK_NULL_HANDLE;
    VkBuffer last_vs_tri_buf = VK_NULL_HANDLE;
    VkBuffer last_vs_idx_buf = VK_NULL_HANDLE;
    VkBuffer last_vs_dyn_buf = VK_NULL_HANDLE;
    VkBuffer last_vs_vbs[SM_MAX_VTX_BINDINGS] = {VK_NULL_HANDLE};
    VkDescriptorSet last_ind_ds = VK_NULL_HANDLE;
    uint32_t last_ind_rslot = 0xFFFFFFFFu;
    VkBuffer last_ind_tc_buf = VK_NULL_HANDLE;
    VkBuffer last_ind_buf = VK_NULL_HANDLE;
    VkBuffer last_ind_cnt_buf = VK_NULL_HANDLE;
    VkBuffer last_ind_cond_buf = VK_NULL_HANDLE;
    // v2.0 Step 4.3: 64-slot CB-local draw_cursor slab (64x fewer global atomic cacheline bounces!)
    uint32_t draw_cursor_cur = 0u;
    uint32_t draw_cursor_end = 0u;

    // v2.0 Lock-free per-CB 64-entry Dynamic-Offset-Aware Bindless Material Cache
    // Keyed by (pipe, set_mask, sets[0..3]) ignoring gfx_dyn_offs so per-draw dynamic UBO offset
    // changes hit 99%+ in L1 with ZERO dev->mtx locks and ZERO ds_res_bindings hash probes!
    struct SmMatCacheDynSlot {
        uint64_t bda_addr;
        uint64_t base_off;
        uint64_t buf_size;
        uint64_t range;
        uint32_t min_bytes;
        uint8_t  set;
        uint8_t  dyn_slot;
        uint8_t  slot_idx;
        uint8_t  is_vs;
    };
    struct SmMatCacheEntry {
        uint64_t destroy_gen = 0;
        const SmPipeline* pipe = nullptr;
        uint32_t set_mask = 0;
        uint32_t push_mask = 0;
        VkDescriptorSet sets[8] = {};
        SmDevice::SmDsMeta* set_metas[8] = {};
        uint64_t set_gens[8] = {};
        uint32_t push_gens[8] = {};
        bool ok = false;
        bool has_vs_bl = false;
        uint8_t dyn_count = 0;
        SmMatCacheDynSlot dyn[16];
        SmBindlessMatEntry base_entry{};
    };
    static constexpr uint32_t MAT_CACHE_SIZE = 512u; // Opt 25.2/26.3: 512-entry lock-free 8-set+push-desc material cache
    uint64_t mat_mru_gen = 0;
    std::unique_ptr<SmMatCacheEntry[]> mat_cache;

    // v2.0 Strike 5.9: Hot Indirect Draw Fast-Path Cache (eliminates 500ns/draw overhead on consecutive indirect draws!)
    struct SmFastIndCache {
        bool valid = false;
        bool vtx_off_dirty = false;
        bool idx_off_dirty = false;
        bool indexed = false;
        bool inc_dep = false;
        bool is_no_fs_pipe = false;
        const SmPipeline* pipe = nullptr;
        SmBuffer* ind_buf = nullptr;
        SmBuffer* cnt_buf = nullptr;
        uint32_t bk_idx = 0;
        uint32_t max_k = 0;
        uint32_t idx_esz = 4;
        uint64_t ds_gen = 0;
        uint64_t res_gen = 0;
        uint64_t dyn_gen = 0;
        SmVsParamsUBO vs_tmp{};
        SmBatchedDraw bd_tmpl{};
    };
    SmFastIndCache fast_ind;

    // Per-CB non-atomic profiling accumulators (flushed once in sm_EndCommandBuffer -> eliminates ~85K atomics/frame!)
    uint32_t prof_draws_total = 0;
    uint32_t prof_draws_small = 0;
    uint32_t prof_draws_ind = 0;
    uint32_t prof_draws_dep = 0;
    uint32_t prof_draws_batch = 0;
    uint32_t prof_disp_opt = 0;

    // v2.0 Lock-free per-CB 2-entry Dynamic UBO MRU Cache (0=FS, 1=VS)
    uint64_t dyn_ubo_mru_gen = 0;
    uint64_t dyn_ubo_mru_key[2] = {0, 0};
    VkBuffer dyn_ubo_mru_buf[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceSize dyn_ubo_mru_off[2] = {0, 0};

    static constexpr uint32_t MAX_DYN_OFFS_PER_SET = 32;
    VkDescriptorSet gfx_sets[16] = {VK_NULL_HANDLE};
    uint32_t gfx_set_mask = 0;
    uint32_t gfx_dyn_counts[16] = {0};
    uint32_t gfx_dyn_offs[16][MAX_DYN_OFFS_PER_SET] = {{0}};
    SmPushDescSet gfx_push_descs[16];
    uint32_t gfx_push_gen[16] = {}; // Opt 26.3: bumped on vkCmdPushDescriptorSetKHR(GRAPHICS) for lock-free mat_cache!
    uint8_t push_data[256] = {0};
    uint32_t push_size = 0;

    // App Compute state mirror (restored before vkCmdDispatch if internal rasterizer passes clobbered COMPUTE bind point!)
    VkDescriptorSet comp_sets[16] = {VK_NULL_HANDLE};
    uint32_t comp_set_mask = 0;
    uint32_t comp_dyn_counts[16] = {0};
    uint32_t comp_dyn_offs[16][MAX_DYN_OFFS_PER_SET] = {{0}};
    SmPushDescSet comp_push_descs[16];
    uint8_t comp_push_data[256] = {0};
    uint32_t comp_push_size = 0;
    bool comp_state_dirty = false;

    // Wave A3 App Ray Tracing state mirror (used by sm_CmdTraceRays*KHR)
    VkDescriptorSet rt_sets[16] = {VK_NULL_HANDLE};
    uint32_t rt_set_mask = 0;
    uint32_t rt_dyn_counts[16] = {0};
    uint32_t rt_dyn_offs[16][MAX_DYN_OFFS_PER_SET] = {{0}};
    uint8_t rt_push_data[256] = {0};
    uint32_t rt_push_size = 0;

    SmBuffer* vtx_bufs[SM_MAX_VTX_BINDINGS] = {nullptr};
    VkDeviceSize vtx_offsets[SM_MAX_VTX_BINDINGS] = {0};
    uint32_t dyn_vtx_strides[SM_MAX_VTX_BINDINGS] = {0};
    bool has_dyn_vtx_stride[SM_MAX_VTX_BINDINGS] = {false};
    SmBuffer* idx_buf = nullptr;
    VkDeviceSize idx_offset = 0;
    VkIndexType idx_type = VK_INDEX_TYPE_UINT32;

    // v0.7 Multi-Draw Uber-Batcher & Per-CB Lazy Sync queue (thread-safe across parallel DX12 CB recording!)
    struct SmPendingSync {
        SmImage* img = nullptr;
        uint32_t mip = 0;
        uint32_t layer = 0;
        VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        bool color = false;
        bool stencil = false;
    };
    SmDrawBatch batch;
    SmDrawBatch occ_batch; // Opt 15.2: Multi-Query Direct Occlusion-Count Batcher (peel_mode==7)
    // v1.4 Render-Pass Multi-Bucket Opaque-First / Discard-Second Reordering Pool (eliminates K=1 fragmentation!)
    std::vector<SmDrawBatch> rp_buckets;
    std::vector<SmDrawBatch> rp_bucket_pool; // v2.0 Step 4.2: preserve draws capacity across flushes (0 mmap/munmap page faults!)
    uint64_t rp_bucket_hash[256] = {0};
    uint32_t rp_bucket_slot[256] = {0};
    uint32_t rp_last_bk = 0u;
    uint64_t rp_pool_key = 0;
    bool     rp_pool_reorderable = false;
    uint32_t rp_pool_draws = 0;
    // v1.4d Strict-Order Multi-FS BlendPeel Pool (coalesces heterogeneous blended decals/UI in exact API draw order!)
    std::vector<SmDrawBatch> blend_mats;
    std::vector<SmDrawBatch> blend_mat_pool;
    std::vector<std::pair<uint16_t, uint16_t>> blend_order;
    uint64_t blend_pool_key = 0;
    uint32_t blend_accum_verts = 0;
    uint32_t blend_accum_tris = 0;
    bool     blend_any_ind = false;

    // v2.0 Strike 5.8: Out-of-line per-CB batch pools (shrinks SmBatchedDraw ~1,152B -> ~576B, 0 touch on depth-only draws!)
    std::vector<SmBindlessMatEntry> batch_mat_pool;
    std::vector<uint8_t>            batch_push_pool;
    // v1.9/v2.0 Multi-FS Coalesced Deferred Lighting Pool (up to 8 commutative-additive FS groups in 1 Fine pass!)
    static constexpr uint32_t SM_LIGHT_MAX_MATS = 8u;
    struct SmLightPair {
        SmBatchedDraw mark;
        SmBatchedDraw shade;
        uint8_t mat_id = 0;
    };
    struct SmLightFsMat {
        const SmPipeline* fs_owner_pipe = nullptr;
        VkPipeline fs_pipe = VK_NULL_HANDLE;
        VkPipelineLayout fs_layout = VK_NULL_HANDLE;
        VkDescriptorSet fs_ds = VK_NULL_HANDLE;
        uint32_t fs_sm_set_index = 0;
        uint32_t fs_app_set_mask = 0;
        VkDescriptorSet fs_app_sets[8] = {VK_NULL_HANDLE,VK_NULL_HANDLE,VK_NULL_HANDLE,VK_NULL_HANDLE,VK_NULL_HANDLE,VK_NULL_HANDLE,VK_NULL_HANDLE,VK_NULL_HANDLE};
        uint32_t fs_app_dyn_cnt[8] = {0};
        uint32_t fs_app_dyn_off[8][SmBatchedDraw::MAX_DYN] = {{0}};
        uint32_t fs_push_size = 0;
        uint8_t  fs_push_data[256] = {0};
        uint32_t fs_slot = 0;
        float    shade_blend_const[4] = {0.f, 0.f, 0.f, 0.f};
        SmFsParamsUBO fs_ubo_cpu{};
    };
    struct SmLightBatch {
        bool active = false;
        bool has_pending_mark = false;
        SmBatchedDraw pending_mark{};
        uint32_t W = 0, H = 0, tx = 0, ty = 0;
        uint32_t slot_id = 0;
        uint32_t extra_v_base = 0, extra_t_base = 0;
        SmImage* col_imgs[SM_MAX_MRT] = {nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr};
        SmImage* dep_img = nullptr;
        uint32_t col_count = 0;
        uint32_t mark_dop = 0;
        bool     mark_dtest = false;
        bool     mark_comm_mode = false;
        uint32_t mark_stn_front_cfg = 0;
        uint32_t mark_stn_back_cfg = 0;
        uint32_t mark_stn_refs = 0;
        uint32_t mark_vert_stride = 2;
        uint32_t shade_dop = 0;
        bool     shade_dtest = false;
        uint64_t shade_dtest_mask = 0ULL;
        uint32_t shade_stn_front_cfg = 0;
        uint32_t shade_stn_back_cfg = 0;
        uint32_t shade_stn_refs = 0;
        uint32_t shade_vert_stride = 2;
        std::vector<SmLightFsMat> fs_mats;
        std::vector<SmLightPair> pairs;
        uint32_t accum_verts = 0;
        uint32_t accum_tris = 0;
        uint32_t accum_hits = 0;
    };
    SmLightBatch light_batch;
    std::vector<SmPendingSync> pending_syncs;
};

uint32_t sm_find_mem_type(SmPhysicalDevice* pd, uint32_t bits, VkMemoryPropertyFlags req);
uint32_t sm_find_mem_type_prefer(SmPhysicalDevice* pd, uint32_t bits, VkMemoryPropertyFlags prefer, VkMemoryPropertyFlags req);
bool sm_ensure_image_attach_buf(SmDevice* dev, SmImage* img);
VkBuffer sm_ensure_blit_scratch(SmDevice* dev, VkDeviceSize min_sz);
bool sm_ensure_image_stencil_buf(SmDevice* dev, SmImage* img);
bool sm_ensure_geom_capacity(SmDevice* dev, uint32_t need_verts, uint32_t need_tris, uint32_t slot_idx = 0u);
bool sm_ensure_gs_capacity(SmDevice* dev, uint32_t need_verts);
bool sm_init_raster_engine(SmDevice* dev);
void sm_destroy_raster_engine(SmDevice* dev);
bool sm_ensure_vis_size(SmDevice* dev, uint32_t w, uint32_t h, uint32_t slot_idx = 0u);

struct SmVsLowerMeta {
    bool writes_point_size = false;
    bool writes_prim_vrs = false;
    bool writes_clip_dist = false;
    bool writes_cull_dist = false;
    bool writes_prim_id = false;
    bool writes_layer = false;
    uint32_t clip_count = 0;
    uint32_t cull_count = 0;
    uint32_t stride_vec4 = 2;
    bool uses_push_constants = true;
    bool batched_push_ok = false;
    bool batched_dyn_ubo_ok = false;
    uint32_t dyn_ubo_set = 0;
    uint32_t dyn_ubo_binding = 0;
    uint32_t dyn_ubo_slot = 0;
    uint32_t used_set_mask = 0xFFFFFFFFu;
    bool vs_bindless_ok = false;
    bool vs_uses_bindless_heap = false;
    bool vs_reads_img = false;
    bool vs_has_side_effects = false;
    uint32_t vs_bindless_set_mask = 0u;
    std::vector<SmBindlessSlot> vs_bindless_slots;
};

bool sm_lower_vertex_spirv(const std::vector<uint32_t>& in_spv,
                           const SmVertexInputState& vtx_in,
                           const VkSpecializationInfo* spec,
                           uint32_t sm_set_idx,
                           std::vector<uint32_t>& out_comp_spv,
                           std::string& err,
                           SmVsLowerMeta* out_meta = nullptr,
                           const std::vector<SmDynUboDesc>* dyn_ubos = nullptr,
                           bool enable_vs_bda = false,
                           bool enable_vs_tbuf = false);

struct SmGsLowerMeta {
    uint32_t in_verts = 3;      // 1, 2, 3, 4, 6
    uint32_t out_topo = 0;      // 0=TRI_LIST, 3=LINE_LIST, 5=POINT_LIST
    uint32_t invocations = 1;
    uint32_t max_verts = 3;
    uint32_t out_stride_vec4 = 2;
    bool writes_point_size = false;
    bool writes_clip_dist = false;
    bool writes_cull_dist = false;
    bool writes_prim_id = false;
    bool writes_layer = false;
    bool passthrough_layer = false;
    uint8_t layer_in_loc = 0u;
    uint8_t layer_in_comp = 0u;
    uint32_t clip_count = 0;
    uint32_t cull_count = 0;
};

bool sm_lower_geometry_spirv(const std::vector<uint32_t>& in_spv,
                             const VkSpecializationInfo* spec,
                             uint32_t sm_set_idx,
                             std::vector<uint32_t>& out_comp_spv,
                             std::string& err,
                             SmGsLowerMeta* out_meta = nullptr);

struct SmTaskLowerMeta {
    uint32_t local_x = 1, local_y = 1, local_z = 1;
    bool has_task_payload = false;
};
struct SmMeshLowerMeta {
    uint32_t local_x = 1, local_y = 1, local_z = 1;
    uint32_t max_verts = 3;
    uint32_t max_prims = 1;
    uint32_t out_topo = 0;      // 0=TRI_LIST, 3=LINE_LIST, 5=POINT_LIST
    uint32_t out_stride_vec4 = 2;
    bool has_task_payload = false;
    bool writes_point_size = false;
    bool writes_clip_dist = false;
    bool writes_cull_dist = false;
    bool writes_prim_id = false;
    bool writes_layer = false;
    bool writes_vrs = false;
    uint32_t clip_count = 0;
    uint32_t cull_count = 0;
};
bool sm_lower_task_spirv(const std::vector<uint32_t>& in_spv,
                         const VkSpecializationInfo* spec,
                         uint32_t sm_set_idx,
                         std::vector<uint32_t>& out_comp_spv,
                         std::string& err,
                         SmTaskLowerMeta* out_meta = nullptr);
bool sm_lower_mesh_spirv(const std::vector<uint32_t>& in_spv,
                         const VkSpecializationInfo* spec,
                         uint32_t sm_set_idx,
                         bool has_task_shader,
                         std::vector<uint32_t>& out_comp_spv,
                         std::string& err,
                         SmMeshLowerMeta* out_meta = nullptr);

struct SmTessCtrlLowerMeta {
    uint32_t out_cp = 3;
    uint32_t out_stride_vec4 = 2;
    uint32_t patch_stride_vec4 = 4;
    bool writes_point_size = false;
    bool writes_clip_dist = false;
    bool writes_cull_dist = false;
    uint32_t clip_count = 0;
    uint32_t cull_count = 0;
};

struct SmTessEvalLowerMeta {
    uint32_t domain = 0;      // 0=triangles, 1=quads, 2=isolines
    uint32_t spacing = 0;     // 0=equal, 1=frac_even, 2=frac_odd
    uint32_t ccw = 1;
    uint32_t point_mode = 0;
    uint32_t out_topo = 0;    // 0=TRI_LIST, 3=LINE_LIST, 5=POINT_LIST
    uint32_t out_stride_vec4 = 2;
    bool writes_point_size = false;
    bool writes_clip_dist = false;
    bool writes_cull_dist = false;
    bool writes_prim_id = false;
    bool writes_layer = false;
    uint32_t clip_count = 0;
    uint32_t cull_count = 0;
};

bool sm_lower_tess_ctrl_spirv(const std::vector<uint32_t>& in_spv,
                              const VkSpecializationInfo* spec,
                              uint32_t sm_set_idx,
                              std::vector<uint32_t>& out_comp_spv,
                              std::string& err,
                              SmTessCtrlLowerMeta* out_meta = nullptr);

bool sm_lower_tess_eval_spirv(const std::vector<uint32_t>& in_spv,
                              const VkSpecializationInfo* spec,
                              uint32_t sm_set_idx,
                              std::vector<uint32_t>& out_comp_spv,
                              std::string& err,
                              SmTessEvalLowerMeta* out_meta = nullptr);

struct SmFsBindlessMeta {
    bool     bindless_ok = false;
    uint32_t used_set_mask = 0xFFFFFFFFu;
    uint32_t bindless_set_mask = 0u;
    std::vector<uint64_t> used_bindings; // sorted ((set << 32) | binding)
    bool     has_used_bindings = false;
    bool     fused_blend_ok = false;
    bool     fused_depth_ok = false;
    bool     mode5_atest_ok = false;
    std::vector<SmBindlessSlot> slots;
};

static constexpr uint32_t SM_FS_MODE_SPEC_ID = 1023u;
static constexpr uint32_t SM_M4_STENCIL_SPEC_ID = 1025u;
static constexpr uint32_t SM_M4_DWRITE_SPEC_ID  = 1026u;
static constexpr uint32_t SM_M4_DTEST_SPEC_ID   = 1027u;
static constexpr uint32_t SM_M4_MSAA_SPEC_ID    = 1028u;
static constexpr uint32_t SM_M4_WG_SIZE_SPEC_ID = 1029u;
static constexpr uint32_t SM_M4_PSTATS_SPEC_ID  = 1030u;

bool sm_lower_fragment_spirv(const std::vector<uint32_t>& in_spv,
                             const VkSpecializationInfo* spec,
                             uint32_t sm_set_idx,
                             const SmFsCompileHints& hints,
                             std::vector<uint32_t>& out_comp_spv,
                             std::string& err,
                             bool* out_fs_uses_push = nullptr,
                             bool* out_fs_has_discard = nullptr,
                             bool* out_fs_writes_depth = nullptr,
                             const std::vector<SmDynUboDesc>* dyn_ubos = nullptr,
                             bool* out_fs_batched_push_ok = nullptr,
                             SmDynUboDesc* out_batched_dyn_ubo = nullptr,
                             uint32_t* out_stride_vec4 = nullptr,
                             bool enable_bindless = false,
                             SmFsBindlessMeta* out_bindless = nullptr,
                             bool* out_uses_flat_or_primid = nullptr);

bool sm_lower_fragment_spirv_mode4(const std::vector<uint32_t>& in_spv,
                                   const VkSpecializationInfo* spec,
                                   uint32_t sm_set_idx,
                                   const SmFsCompileHints& hints,
                                   std::vector<uint32_t>& out_comp_spv,
                                   std::string& err,
                                   const std::vector<SmDynUboDesc>* dyn_ubos,
                                   bool enable_bindless,
                                   const std::vector<SmBindlessSlot>* pinned_bl_slots,
                                   bool pinned_batched_push,
                                   const SmDynUboDesc* pinned_dyn_ubo);

bool sm_lower_fragment_spirv_mode5(const std::vector<uint32_t>& in_spv,
                                   const VkSpecializationInfo* spec,
                                   uint32_t sm_set_idx,
                                   const SmFsCompileHints& hints,
                                   std::vector<uint32_t>& out_comp_spv,
                                   std::string& err,
                                   const std::vector<SmDynUboDesc>* dyn_ubos,
                                   bool enable_bindless,
                                   const std::vector<SmBindlessSlot>* pinned_bl_slots,
                                   bool pinned_batched_push,
                                   const SmDynUboDesc* pinned_dyn_ubo);

struct SmFusedVsQuadMeta {
    uint8_t  vb_count = 0;
    uint8_t  vb_binds[2] = {0, 0};
    uint32_t vb_min_elem_bytes[2] = {0, 0};
    uint32_t stride_vec4 = 2;
};

bool sm_lower_fused_vsfs_quad_spirv(const std::vector<uint32_t>& vs_spv,
                                    const std::vector<uint32_t>& fs_spv,
                                    const SmVertexInputState& vtx_in,
                                    uint32_t sm_set_idx,
                                    const SmFsCompileHints& hints,
                                    std::vector<uint32_t>& out_comp_spv,
                                    std::string& err,
                                    SmFusedVsQuadMeta* out_meta,
                                    bool enable_direct_storage = false);

bool sm_build_null_fs_stencil_spv(uint32_t sm_set_idx,
                                  std::vector<uint32_t>& out_comp_spv,
                                  std::string& err);

bool sm_sanitize_divergent_workgroup_barrier(std::vector<uint32_t>& spv);
bool sm_compile_glsl_stage_to_spv(const std::string& glsl, uint32_t stage_hint, const char* tag,
                                  std::vector<uint32_t>& out_spv, std::string& err);

void sm_wsi_blit_to_surface(SmSwapchain* sc, SmImage* img, SmQueue* present_q,
                            uint32_t wait_sem_cnt = 0, const VkSemaphore* wait_sems = nullptr);
void sm_wsi_cleanup_swapchain(SmSwapchain* sc);

struct SmProfCounters {
    std::atomic<uint64_t> rp_begins{0}, rp_clears{0}, rp_skip_clears{0};
    std::atomic<uint64_t> sync_i2a{0}, sync_a2i{0}, sync_a2i_skip{0};
    std::atomic<uint64_t> draws_total{0}, draws_small_tri{0}, draws_indirect{0}, draws_depth_only{0}, draws_batchable{0};
    std::atomic<uint64_t> mega_batches{0}, mega_draws_merged{0}, bindless_draws{0};
    std::atomic<uint64_t> app_dispatches{0}, blits{0}, copies{0}, submits{0};
    std::atomic<uint64_t> wait_fences_us{0}, wait_sems_us{0}, wsi_gpu_us{0}, wsi_x11_us{0};
    // SMRAST_DIAG=1 granular batch-break & non-batchable diagnostics
    std::atomic<uint64_t> brk_ind{0}, brk_fspipe{0}, brk_rtds{0}, brk_nonbl_set{0}, brk_push{0}, brk_state{0}, brk_cap{0}, brk_ext{0};
    std::atomic<uint64_t> nb_blend{0}, nb_dtest{0}, nb_pushdesc{0}, nb_other{0};
    std::atomic<uint64_t> vs_runs_total{0}, bl_full_set_draws{0};
    // Dual-Pipeline Correctness-First Dispatch Counters
    std::atomic<uint64_t> dispatch_optimized{0}, dispatch_reference{0};
    std::atomic<uint64_t> fb_forced_ref{0}, fb_side_effects{0}, fb_interlock{0};
    std::atomic<uint64_t> fb_blend{0}, fb_stencil{0}, fb_frag_depth{0}, fb_other{0};
    // v2.0 Cross-RP + Single-Queue Hopper CWD Wave Engine Telemetry
    std::atomic<uint64_t> wave_cross_rp_defer{0}, wave_cross_rp_merged{0}, wave_stage1_paired{0};
    std::atomic<uint64_t> wave_xrp_bar{0}, wave_xrp_cpy{0}, wave_xrp_disp{0}, wave_xrp_nomatch{0}, wave_xrp_other{0};
    std::atomic<uint64_t> wave_rt_deferred{0}, wave_flushes{0}, wave_waves_n1{0}, wave_waves_n2p{0}, wave_jobs_in_n2p{0};
    std::atomic<uint64_t> wave_flush_img{0}, wave_flush_buf{0}, wave_flush_slot{0}, wave_flush_end{0};
};
extern bool g_sm_prof_en;
extern bool g_sm_diag_en;
extern std::atomic<int> g_sm_xray_frames;
extern SmProfCounters g_sm_prof;
