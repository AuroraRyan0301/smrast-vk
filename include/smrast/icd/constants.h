// constants.h — SmRast ICD constants, macros, and format helpers
#pragma once

#include "smrast_flags.h"
#include "smrast_config.h"
#ifndef VK_USE_PLATFORM_XCB_KHR
#define VK_USE_PLATFORM_XCB_KHR
#endif
#ifndef VK_USE_PLATFORM_XLIB_KHR
#define VK_USE_PLATFORM_XLIB_KHR
#endif
#include <vulkan/vulkan.h>
#include <vulkan/vk_icd.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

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
static constexpr uint32_t SM_MAX_VARYINGS          = 31; // locations 0..30 -> slots 1..31
static constexpr uint32_t SM_VERT_STRIDE_VEC4      = 16; // base buffer unit (256 B) & builtin slot ceiling (slots 13..15)
static constexpr uint32_t SM_MAX_VERT_STRIDE_VEC4  = 1 + SM_MAX_VARYINGS; // 32 vec4 = 512 bytes
static constexpr uint32_t SM_MAX_DRAW_VERTS     = 6 * 1024 * 1024;     // 6.29M regular verts/draw (>2M tris!)
static constexpr uint32_t SM_MAX_VERTS_PER_DRAW = 7 * 1024 * 1024;     // +1M near-clipped verts
static constexpr uint32_t SM_MAX_DRAW_TRIS      = 2100000;             // 2.1M regular tris/draw
static constexpr uint32_t SM_MAX_TRIS_PER_DRAW  = 2500000;             // +400K near-clipped tris
static constexpr uint32_t SM_MAX_TRIS_PER_TILE  = 2048;                // 2048 macro tris/tile
static constexpr uint32_t SM_MAX_VTX_BINDINGS   = 16;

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

