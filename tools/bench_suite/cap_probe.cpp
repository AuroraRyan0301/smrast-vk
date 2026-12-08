#include <vulkan/vulkan.h>
#include "vk_compat_defs.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <string>
#include <algorithm>

static void print_u32_arr(const char* name, const uint32_t* a, size_t n) {
    printf("  \"%s\": [", name);
    for (size_t i = 0; i < n; ++i) printf("%s%u", i ? "," : "", a[i]);
    printf("]");
}

int main() {
    VkApplicationInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    ai.pApplicationName = "smrast_cap_probe";
    ai.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &ai;

    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) {
        fprintf(stderr, "vkCreateInstance failed\n");
        return 1;
    }

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    if (n == 0) { fprintf(stderr, "No physical devices\n"); return 2; }
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(inst, &n, pds.data());
    VkPhysicalDevice pd = pds[0];

    // 1. Extensions
    uint32_t en = 0;
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &en, nullptr);
    std::vector<VkExtensionProperties> exts(en);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &en, exts.data());
    std::sort(exts.begin(), exts.end(), [](const auto& a, const auto& b) {
        return strcmp(a.extensionName, b.extensionName) < 0;
    });

    // 2. Properties2 + key pNext structs
    VkPhysicalDeviceVulkan11Properties p11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
    VkPhysicalDeviceVulkan12Properties p12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
    VkPhysicalDeviceSubgroupProperties psg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceRobustness2PropertiesEXT pr2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_EXT};
    VkPhysicalDeviceCustomBorderColorPropertiesEXT pcbc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_PROPERTIES_EXT};
    VkPhysicalDeviceVertexAttributeDivisorPropertiesEXT pvad{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT};
    VkPhysicalDevicePushDescriptorPropertiesKHR ppd{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR};
    VkPhysicalDeviceTransformFeedbackPropertiesEXT ptf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT};
    VkPhysicalDeviceMaintenance5PropertiesKHR pm5{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR};
    VkPhysicalDeviceMaintenance6PropertiesKHR pm6{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES_KHR};
    VkPhysicalDeviceAccelerationStructurePropertiesKHR pas{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR prt{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
    VkPhysicalDeviceMeshShaderPropertiesEXT pms{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT};
    VkPhysicalDeviceFragmentShadingRatePropertiesKHR pfsr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_PROPERTIES_KHR};
    VkPhysicalDeviceConservativeRasterizationPropertiesEXT pcr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONSERVATIVE_RASTERIZATION_PROPERTIES_EXT};
    VkPhysicalDeviceSampleLocationsPropertiesEXT psl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLE_LOCATIONS_PROPERTIES_EXT};
    VkPhysicalDeviceBlendOperationAdvancedPropertiesEXT pba{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_PROPERTIES_EXT};
    VkPhysicalDeviceLineRasterizationPropertiesEXT plr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES_EXT};
    VkPhysicalDeviceOpacityMicromapPropertiesEXT pomm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_PROPERTIES_EXT};

    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    p2.pNext = &p11; p11.pNext = &p12; p12.pNext = &p13; p13.pNext = &psg;
    psg.pNext = &pr2; pr2.pNext = &pcbc; pcbc.pNext = &pvad; pvad.pNext = &ppd;
    ppd.pNext = &ptf; ptf.pNext = &pm5; pm5.pNext = &pm6; pm6.pNext = &pas;
    pas.pNext = &prt; prt.pNext = &pms; pms.pNext = &pfsr; pfsr.pNext = &pcr;
    pcr.pNext = &psl; psl.pNext = &pba; pba.pNext = &plr; plr.pNext = &pomm;
    vkGetPhysicalDeviceProperties2(pd, &p2);

    // 3. Features2: Query aggregate 1.1/1.2/1.3 separately from standalone promoted structs (Vulkan VUID forbids chaining both!)
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceRobustness2FeaturesEXT fr2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT};
    VkPhysicalDeviceExtendedDynamicStateFeaturesEXT feds{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT};
    VkPhysicalDeviceExtendedDynamicState2FeaturesEXT feds2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT};
    VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT fvid{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT};
    VkPhysicalDeviceCustomBorderColorFeaturesEXT fcbc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    VkPhysicalDeviceBorderColorSwizzleFeaturesEXT fbcs{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT};
    VkPhysicalDeviceDepthClipEnableFeaturesEXT fdce{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT};
    VkPhysicalDeviceDepthClipControlFeaturesEXT fdcc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT};
    VkPhysicalDeviceProvokingVertexFeaturesEXT fpv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT};
    VkPhysicalDeviceTransformFeedbackFeaturesEXT ftf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT};
    VkPhysicalDeviceConditionalRenderingFeaturesEXT fcr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT};
    VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT fmdt{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT};
    VkPhysicalDeviceIndexTypeUint8FeaturesEXT fi8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT};
    VkPhysicalDevice4444FormatsFeaturesEXT f4444{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT};
    VkPhysicalDeviceImage2DViewOf3DFeaturesEXT fi2d3d{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT};
    VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT fisv3d{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT};
    VkPhysicalDeviceImageViewMinLodFeaturesEXT fminlod{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT};
    VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT fnscm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT};
    VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT fafl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT};
    VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT fdrua{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT};
    VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR fdrlr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR};
    VkPhysicalDeviceMaintenance5FeaturesKHR fm5{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR};
    VkPhysicalDeviceMaintenance6FeaturesKHR fm6{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR};
    VkPhysicalDeviceLineRasterizationFeaturesEXT flr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_EXT};
    VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR fbary{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR};
    VkPhysicalDeviceDepthBiasControlFeaturesEXT fdbc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT};
    VkPhysicalDeviceColorWriteEnableFeaturesEXT fcwe{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT};
    VkPhysicalDeviceMultiDrawFeaturesEXT fmd{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT};
    VkPhysicalDevicePrimitivesGeneratedQueryFeaturesEXT fpgq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVES_GENERATED_QUERY_FEATURES_EXT};
    VkPhysicalDeviceNestedCommandBufferFeaturesEXT fncb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NESTED_COMMAND_BUFFER_FEATURES_EXT};
    VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT ffsi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT};
    VkPhysicalDeviceFragmentShadingRateFeaturesKHR ffsr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR};
    VkPhysicalDeviceBlendOperationAdvancedFeaturesEXT fba{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_FEATURES_EXT};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR fas{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayQueryFeaturesKHR frq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR frtp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
    VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR frtm1{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR};
    VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR frtpf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR};
    VkPhysicalDeviceOpacityMicromapFeaturesEXT fomm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT};
    VkPhysicalDeviceMeshShaderFeaturesEXT fms{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT fsaf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT fsia64{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT};
    VkPhysicalDeviceShaderClockFeaturesKHR fclk{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR fwmel{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR};
    VkPhysicalDeviceShaderQuadControlFeaturesKHR fsqc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR};
    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR fsmr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR};
    VkPhysicalDeviceShaderFloatControls2FeaturesKHR fsfc2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR};
    VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR fssr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR};
    VkPhysicalDeviceShaderExpectAssumeFeaturesKHR fsea{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR};
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR fcsd{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR};
    VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT fvad{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT};
    VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT fptlr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT};

    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    void** tail = &f2.pNext;
    auto chain = [&](auto& s) { *tail = &s; tail = &s.pNext; };
    chain(f11); chain(f12); chain(f13);
    chain(fr2); chain(feds); chain(feds2); chain(fvid); chain(fcbc); chain(fbcs);
    chain(fdce); chain(fdcc); chain(fpv); chain(ftf); chain(fcr); chain(fmdt);
    chain(fi8); chain(f4444); chain(fi2d3d); chain(fisv3d); chain(fminlod);
    chain(fnscm); chain(fafl); chain(fdrua); chain(fdrlr); chain(fm5); chain(fm6);
    chain(flr); chain(fbary); chain(fdbc); chain(fcwe); chain(fmd); chain(fpgq);
    chain(fncb); chain(ffsi); chain(ffsr); chain(fba); chain(fas); chain(frq);
    chain(frtp); chain(frtm1); chain(frtpf); chain(fomm); chain(fms); chain(fsaf);
    chain(fsia64); chain(fclk); chain(fwmel); chain(fsqc); chain(fsmr); chain(fsfc2);
    chain(fssr); chain(fsea); chain(fcm); chain(fcsd); chain(fvad); chain(fptlr);
    vkGetPhysicalDeviceFeatures2(pd, &f2);

    // Separate query for standalone promoted Vulkan 1.1/1.2/1.3 structs (used by DXVK/vkd3d-proton!)
    VkPhysicalDevice16BitStorageFeatures s_16bit{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    VkPhysicalDevice8BitStorageFeatures s_8bit{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES};
    VkPhysicalDeviceMultiviewFeatures s_mv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES};
    VkPhysicalDeviceVariablePointersFeatures s_vp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES};
    VkPhysicalDeviceShaderDrawParametersFeatures s_sdp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES};
    VkPhysicalDeviceSamplerYcbcrConversionFeatures s_ycbcr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES};
    VkPhysicalDeviceShaderFloat16Int8Features s_f16i8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    VkPhysicalDeviceDescriptorIndexingFeatures s_di{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES};
    VkPhysicalDeviceScalarBlockLayoutFeatures s_sbl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES};
    VkPhysicalDeviceUniformBufferStandardLayoutFeatures s_ubsl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES};
    VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures s_sset{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES};
    VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures s_sdsl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES};
    VkPhysicalDeviceHostQueryResetFeatures s_hqr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES};
    VkPhysicalDeviceTimelineSemaphoreFeatures s_ts{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
    VkPhysicalDeviceBufferDeviceAddressFeatures s_bda{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
    VkPhysicalDeviceVulkanMemoryModelFeatures s_vmm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES};
    VkPhysicalDeviceImagelessFramebufferFeatures s_ifb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES};
    VkPhysicalDeviceShaderAtomicInt64Features s_ai64{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES};
    VkPhysicalDeviceDynamicRenderingFeatures s_dr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES};
    VkPhysicalDeviceSynchronization2Features s_sync2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES};
    VkPhysicalDeviceMaintenance4Features s_m4{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES};
    VkPhysicalDeviceSubgroupSizeControlFeatures s_ssc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
    VkPhysicalDeviceInlineUniformBlockFeatures s_iub{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES};
    VkPhysicalDevicePipelineCreationCacheControlFeatures s_pccc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES};
    VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures s_sdthi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES};
    VkPhysicalDeviceShaderTerminateInvocationFeatures s_sti{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES};
    VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures s_ziwm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES};
    VkPhysicalDeviceShaderIntegerDotProductFeatures s_sidp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES};
    VkPhysicalDevicePrivateDataFeatures s_pd{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES};
    VkPhysicalDeviceImageRobustnessFeatures s_ir{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES};
    VkPhysicalDeviceDepthClampZeroOneFeaturesEXT s_dczo{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT};

    VkPhysicalDeviceFeatures2 f2b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    tail = &f2b.pNext;
    auto chainb = [&](auto& s) { *tail = &s; tail = &s.pNext; };
    chainb(s_16bit); chainb(s_8bit); chainb(s_mv); chainb(s_vp); chainb(s_sdp); chainb(s_ycbcr);
    chainb(s_f16i8); chainb(s_di); chainb(s_sbl); chainb(s_ubsl); chainb(s_sset); chainb(s_sdsl);
    chainb(s_hqr); chainb(s_ts); chainb(s_bda); chainb(s_vmm); chainb(s_ifb); chainb(s_ai64);
    chainb(s_dr); chainb(s_sync2); chainb(s_m4); chainb(s_ssc); chainb(s_iub); chainb(s_pccc);
    chainb(s_sdthi); chainb(s_sti); chainb(s_ziwm); chainb(s_sidp); chainb(s_pd); chainb(s_ir);
    chainb(s_dczo);
    vkGetPhysicalDeviceFeatures2(pd, &f2b);

    // 4. Queue families
    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qps(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qps.data());

    printf("{\n");
    printf("  \"deviceName\": \"%s\",\n", p2.properties.deviceName);
    printf("  \"apiVersion\": %u,\n", p2.properties.apiVersion);
    printf("  \"driverVersion\": %u,\n", p2.properties.driverVersion);
    printf("  \"vendorID\": %u,\n", p2.properties.vendorID);
    printf("  \"deviceID\": %u,\n", p2.properties.deviceID);
    printf("  \"queueFamilies\": [\n");
    for (uint32_t i = 0; i < qn; ++i) {
        printf("    {\"flags\": %u, \"count\": %u}%s\n", qps[i].queueFlags, qps[i].queueCount, (i + 1 < qn) ? "," : "");
    }
    printf("  ],\n");

    printf("  \"extensions\": {\n");
    for (size_t i = 0; i < exts.size(); ++i) {
        printf("    \"%s\": %u%s\n", exts[i].extensionName, exts[i].specVersion, (i + 1 < exts.size()) ? "," : "");
    }
    printf("  },\n");

    print_u32_arr("coreFeatures", reinterpret_cast<const uint32_t*>(&f2.features), sizeof(VkPhysicalDeviceFeatures)/4);
    printf(",\n");

    const auto& L = p2.properties.limits;
    printf("  \"limits\": {\n");
    printf("    \"maxImageDimension1D\": %u,\n", L.maxImageDimension1D);
    printf("    \"maxImageDimension2D\": %u,\n", L.maxImageDimension2D);
    printf("    \"maxImageDimension3D\": %u,\n", L.maxImageDimension3D);
    printf("    \"maxImageDimensionCube\": %u,\n", L.maxImageDimensionCube);
    printf("    \"maxImageArrayLayers\": %u,\n", L.maxImageArrayLayers);
    printf("    \"maxTexelBufferElements\": %u,\n", L.maxTexelBufferElements);
    printf("    \"maxUniformBufferRange\": %u,\n", L.maxUniformBufferRange);
    printf("    \"maxStorageBufferRange\": %u,\n", L.maxStorageBufferRange);
    printf("    \"maxPushConstantsSize\": %u,\n", L.maxPushConstantsSize);
    printf("    \"maxMemoryAllocationCount\": %u,\n", L.maxMemoryAllocationCount);
    printf("    \"maxSamplerAllocationCount\": %u,\n", L.maxSamplerAllocationCount);
    printf("    \"maxBoundDescriptorSets\": %u,\n", L.maxBoundDescriptorSets);
    printf("    \"maxPerStageDescriptorSamplers\": %u,\n", L.maxPerStageDescriptorSamplers);
    printf("    \"maxPerStageDescriptorUniformBuffers\": %u,\n", L.maxPerStageDescriptorUniformBuffers);
    printf("    \"maxPerStageDescriptorStorageBuffers\": %u,\n", L.maxPerStageDescriptorStorageBuffers);
    printf("    \"maxPerStageDescriptorSampledImages\": %u,\n", L.maxPerStageDescriptorSampledImages);
    printf("    \"maxPerStageDescriptorStorageImages\": %u,\n", L.maxPerStageDescriptorStorageImages);
    printf("    \"maxPerStageDescriptorInputAttachments\": %u,\n", L.maxPerStageDescriptorInputAttachments);
    printf("    \"maxPerStageResources\": %u,\n", L.maxPerStageResources);
    printf("    \"maxDescriptorSetSamplers\": %u,\n", L.maxDescriptorSetSamplers);
    printf("    \"maxDescriptorSetUniformBuffers\": %u,\n", L.maxDescriptorSetUniformBuffers);
    printf("    \"maxDescriptorSetUniformBuffersDynamic\": %u,\n", L.maxDescriptorSetUniformBuffersDynamic);
    printf("    \"maxDescriptorSetStorageBuffers\": %u,\n", L.maxDescriptorSetStorageBuffers);
    printf("    \"maxDescriptorSetStorageBuffersDynamic\": %u,\n", L.maxDescriptorSetStorageBuffersDynamic);
    printf("    \"maxDescriptorSetSampledImages\": %u,\n", L.maxDescriptorSetSampledImages);
    printf("    \"maxDescriptorSetStorageImages\": %u,\n", L.maxDescriptorSetStorageImages);
    printf("    \"maxDescriptorSetInputAttachments\": %u,\n", L.maxDescriptorSetInputAttachments);
    printf("    \"maxVertexInputAttributes\": %u,\n", L.maxVertexInputAttributes);
    printf("    \"maxVertexInputBindings\": %u,\n", L.maxVertexInputBindings);
    printf("    \"maxVertexInputAttributeOffset\": %u,\n", L.maxVertexInputAttributeOffset);
    printf("    \"maxVertexInputBindingStride\": %u,\n", L.maxVertexInputBindingStride);
    printf("    \"maxVertexOutputComponents\": %u,\n", L.maxVertexOutputComponents);
    printf("    \"maxComputeSharedMemorySize\": %u,\n", L.maxComputeSharedMemorySize);
    printf("    \"maxComputeWorkGroupCount\": [%u,%u,%u],\n", L.maxComputeWorkGroupCount[0], L.maxComputeWorkGroupCount[1], L.maxComputeWorkGroupCount[2]);
    printf("    \"maxComputeWorkGroupInvocations\": %u,\n", L.maxComputeWorkGroupInvocations);
    printf("    \"maxComputeWorkGroupSize\": [%u,%u,%u],\n", L.maxComputeWorkGroupSize[0], L.maxComputeWorkGroupSize[1], L.maxComputeWorkGroupSize[2]);
    printf("    \"maxFramebufferWidth\": %u,\n", L.maxFramebufferWidth);
    printf("    \"maxFramebufferHeight\": %u,\n", L.maxFramebufferHeight);
    printf("    \"maxFramebufferLayers\": %u,\n", L.maxFramebufferLayers);
    printf("    \"framebufferColorSampleCounts\": %u,\n", L.framebufferColorSampleCounts);
    printf("    \"framebufferDepthSampleCounts\": %u,\n", L.framebufferDepthSampleCounts);
    printf("    \"framebufferStencilSampleCounts\": %u,\n", L.framebufferStencilSampleCounts);
    printf("    \"framebufferNoAttachmentsSampleCounts\": %u,\n", L.framebufferNoAttachmentsSampleCounts);
    printf("    \"maxColorAttachments\": %u,\n", L.maxColorAttachments);
    printf("    \"sampledImageColorSampleCounts\": %u,\n", L.sampledImageColorSampleCounts);
    printf("    \"sampledImageIntegerSampleCounts\": %u,\n", L.sampledImageIntegerSampleCounts);
    printf("    \"sampledImageDepthSampleCounts\": %u,\n", L.sampledImageDepthSampleCounts);
    printf("    \"sampledImageStencilSampleCounts\": %u,\n", L.sampledImageStencilSampleCounts);
    printf("    \"storageImageSampleCounts\": %u,\n", L.storageImageSampleCounts);
    printf("    \"minTexelBufferOffsetAlignment\": %llu,\n", (unsigned long long)L.minTexelBufferOffsetAlignment);
    printf("    \"minUniformBufferOffsetAlignment\": %llu,\n", (unsigned long long)L.minUniformBufferOffsetAlignment);
    printf("    \"minStorageBufferOffsetAlignment\": %llu,\n", (unsigned long long)L.minStorageBufferOffsetAlignment);
    printf("    \"minMemoryMapAlignment\": %llu,\n", (unsigned long long)L.minMemoryMapAlignment);
    printf("    \"optimalBufferCopyOffsetAlignment\": %llu,\n", (unsigned long long)L.optimalBufferCopyOffsetAlignment);
    printf("    \"optimalBufferCopyRowPitchAlignment\": %llu,\n", (unsigned long long)L.optimalBufferCopyRowPitchAlignment);
    printf("    \"nonCoherentAtomSize\": %llu\n", (unsigned long long)L.nonCoherentAtomSize);
    printf("  },\n");

    printf("  \"featureStructs\": {\n");
    struct FEntry { const char* name; uint32_t sType; const void* ptr; size_t sz; };
    FEntry fentries[] = {
        #define FE(s) {#s, (uint32_t)(s).sType, &(s), sizeof(s)}
        FE(f11), FE(f12), FE(f13),
        FE(fr2), FE(feds), FE(feds2), FE(fvid), FE(fcbc), FE(fbcs),
        FE(fdce), FE(fdcc), FE(fpv), FE(ftf), FE(fcr), FE(fmdt),
        FE(fi8), FE(f4444), FE(fi2d3d), FE(fisv3d), FE(fminlod),
        FE(fnscm), FE(fafl), FE(fdrua), FE(fdrlr), FE(fm5), FE(fm6),
        FE(flr), FE(fbary), FE(fdbc), FE(fcwe), FE(fmd), FE(fpgq),
        FE(fncb), FE(ffsi), FE(ffsr), FE(fba), FE(fas), FE(frq),
        FE(frtp), FE(frtm1), FE(frtpf), FE(fomm), FE(fms), FE(fsaf),
        FE(fsia64), FE(fclk), FE(fwmel), FE(fsqc), FE(fsmr), FE(fsfc2),
        FE(fssr), FE(fsea), FE(fcm), FE(fcsd), FE(fvad), FE(fptlr),
        FE(s_16bit), FE(s_8bit), FE(s_mv), FE(s_vp), FE(s_sdp), FE(s_ycbcr),
        FE(s_f16i8), FE(s_di), FE(s_sbl), FE(s_ubsl), FE(s_sset), FE(s_sdsl),
        FE(s_hqr), FE(s_ts), FE(s_bda), FE(s_vmm), FE(s_ifb), FE(s_ai64),
        FE(s_dr), FE(s_sync2), FE(s_m4), FE(s_ssc), FE(s_iub), FE(s_pccc),
        FE(s_sdthi), FE(s_sti), FE(s_ziwm), FE(s_sidp), FE(s_pd), FE(s_ir),
        FE(s_dczo)
        #undef FE
    };
    size_t nf = sizeof(fentries) / sizeof(fentries[0]);
    for (size_t i = 0; i < nf; ++i) {
        const uint32_t* words = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(fentries[i].ptr) + 16);
        size_t nw = (fentries[i].sz - 16) / 4;
        printf("    \"%u\": {\"name\": \"%s\", \"words\": [", fentries[i].sType, fentries[i].name);
        for (size_t j = 0; j < nw; ++j) printf("%s%u", j ? "," : "", words[j]);
        printf("]}%s\n", (i + 1 < nf) ? "," : "");
    }
    printf("  },\n");

    printf("  \"subgroup\": {\"size\": %u, \"stages\": %u, \"ops\": %u, \"quadAll\": %u},\n",
           psg.subgroupSize, psg.supportedStages, psg.supportedOperations, psg.quadOperationsInAllStages);
    printf("  \"v12Props\": {\"maxUpdateAfterBindDescriptorsInAllPools\": %u, \"maxPerStageDescriptorUpdateAfterBindSamplers\": %u, \"maxPerStageDescriptorUpdateAfterBindUniformBuffers\": %u, \"maxPerStageDescriptorUpdateAfterBindStorageBuffers\": %u, \"maxPerStageDescriptorUpdateAfterBindSampledImages\": %u, \"maxPerStageDescriptorUpdateAfterBindStorageImages\": %u, \"maxPerStageUpdateAfterBindResources\": %u, \"maxDescriptorSetUpdateAfterBindSamplers\": %u, \"maxDescriptorSetUpdateAfterBindUniformBuffers\": %u, \"maxDescriptorSetUpdateAfterBindStorageBuffers\": %u, \"maxDescriptorSetUpdateAfterBindSampledImages\": %u, \"maxDescriptorSetUpdateAfterBindStorageImages\": %u},\n",
           p12.maxUpdateAfterBindDescriptorsInAllPools,
           p12.maxPerStageDescriptorUpdateAfterBindSamplers,
           p12.maxPerStageDescriptorUpdateAfterBindUniformBuffers,
           p12.maxPerStageDescriptorUpdateAfterBindStorageBuffers,
           p12.maxPerStageDescriptorUpdateAfterBindSampledImages,
           p12.maxPerStageDescriptorUpdateAfterBindStorageImages,
           p12.maxPerStageUpdateAfterBindResources,
           p12.maxDescriptorSetUpdateAfterBindSamplers,
           p12.maxDescriptorSetUpdateAfterBindUniformBuffers,
           p12.maxDescriptorSetUpdateAfterBindStorageBuffers,
           p12.maxDescriptorSetUpdateAfterBindSampledImages,
           p12.maxDescriptorSetUpdateAfterBindStorageImages);
    printf("  \"robust2Props\": {\"storageBufAlign\": %llu, \"uniformBufAlign\": %llu},\n",
           (unsigned long long)pr2.robustStorageBufferAccessSizeAlignment,
           (unsigned long long)pr2.robustUniformBufferAccessSizeAlignment);
    printf("  \"rtProps\": {\"handleSize\": %u, \"maxRecursion\": %u, \"baseAlign\": %u, \"handleAlign\": %u, \"minScratchAlign\": %u}\n",
           prt.shaderGroupHandleSize, prt.maxRayRecursionDepth, prt.shaderGroupBaseAlignment,
           prt.shaderGroupHandleAlignment, pas.minAccelerationStructureScratchOffsetAlignment);
    printf("}\n");

    vkDestroyInstance(inst, nullptr);
    return 0;
}
