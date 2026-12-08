#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>
#include "vk_compat_defs.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct CapProfile {
    bool loaded = false;
    uint32_t api_version = VK_API_VERSION_1_3;
    uint32_t q0_flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT;
    uint32_t q0_count = 4;
    uint32_t sg_size = 32, sg_stages = 0xFFFFFFFFu, sg_ops = 0xFFFFFFFFu, sg_quad = 1;
    uint64_t r2_sb_align = 1, r2_ub_align = 1;
    uint32_t rt_max_rec = 4, rt_min_scratch = 256;
    std::unordered_map<std::string, uint32_t> exts;
    std::unordered_map<std::string, uint64_t> limits;
    std::unordered_map<std::string, std::vector<uint32_t>> limits3;
    std::unordered_map<std::string, uint32_t> v12p;
    std::vector<uint32_t> core_features;
    std::unordered_map<uint32_t, std::vector<uint32_t>> fstructs;
};

static CapProfile g_prof;
static bool g_single_qf = true;
static bool g_quiet = false;

static void load_profile_once() {
    static std::once_flag once;
    std::call_once(once, []() {
        if (const char* s = getenv("SMRAST_CAP_SINGLE_QF")) g_single_qf = (atoi(s) != 0);
        if (const char* s = getenv("SMRAST_CAP_QUIET")) g_quiet = (atoi(s) != 0);
        const char* path = getenv("SMRAST_CAP_PROFILE");
        if (!path || !path[0]) path = "/workspace/smrast_bench/layers/smrast_cap_profile.txt";
        std::ifstream f(path);
        if (!f.is_open()) {
            fprintf(stderr, "[CapIntersect] ERROR: cannot open profile %s!\n", path);
            return;
        }
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            std::string tag;
            ss >> tag;
            if (tag == "API_VERSION") { ss >> g_prof.api_version; }
            else if (tag == "Q0_FLAGS") { ss >> g_prof.q0_flags; }
            else if (tag == "Q0_COUNT") { ss >> g_prof.q0_count; }
            else if (tag == "SUBGROUP") { ss >> g_prof.sg_size >> g_prof.sg_stages >> g_prof.sg_ops >> g_prof.sg_quad; }
            else if (tag == "ROBUST2") { ss >> g_prof.r2_sb_align >> g_prof.r2_ub_align; }
            else if (tag == "RT_PROPS") { ss >> g_prof.rt_max_rec >> g_prof.rt_min_scratch; }
            else if (tag == "V12P") { std::string k; uint32_t v; ss >> k >> v; g_prof.v12p[k] = v; }
            else if (tag == "LIMIT") { std::string k; uint64_t v; ss >> k >> v; g_prof.limits[k] = v; }
            else if (tag == "LIMIT3") { std::string k; uint32_t a,b,c; ss >> k >> a >> b >> c; g_prof.limits3[k] = {a,b,c}; }
            else if (tag == "CORE_FEATURES") { uint32_t v; while (ss >> v) g_prof.core_features.push_back(v); }
            else if (tag == "FSTRUCT") {
                uint32_t st; std::string nm; ss >> st >> nm;
                std::vector<uint32_t> w; uint32_t v;
                while (ss >> v) w.push_back(v);
                g_prof.fstructs[st] = std::move(w);
            }
            else if (tag == "EXT") { std::string name; uint32_t ver; ss >> name >> ver; g_prof.exts[name] = ver; }
        }
        g_prof.loaded = true;
        if (!g_quiet) {
            fprintf(stderr, "[CapIntersect] Loaded %s: API=%u.%u.%u exts=%zu fstructs=%zu single_qf=%d q0_cnt=%u\n",
                    path,
                    VK_API_VERSION_MAJOR(g_prof.api_version),
                    VK_API_VERSION_MINOR(g_prof.api_version),
                    VK_API_VERSION_PATCH(g_prof.api_version),
                    g_prof.exts.size(), g_prof.fstructs.size(), (int)g_single_qf, g_prof.q0_count);
        }
    });
}

struct InstData {
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkDestroyInstance DestroyInstance = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties EnumDevExts = nullptr;
    PFN_vkGetPhysicalDeviceProperties GetProps = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 GetProps2 = nullptr;
    PFN_vkGetPhysicalDeviceProperties2KHR GetProps2KHR = nullptr;
    PFN_vkGetPhysicalDeviceFeatures GetFeats = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 GetFeats2 = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2KHR GetFeats2KHR = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetQFP = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties2 GetQFP2 = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties2KHR GetQFP2KHR = nullptr;
    PFN_vkEnumeratePhysicalDevices EnumPDs = nullptr;
};

static std::mutex g_mtx;
static std::unordered_map<void*, InstData*> g_inst;
static std::unordered_map<void*, PFN_vkGetDeviceProcAddr> g_dev_gdpa;
static std::unordered_map<void*, PFN_vkDestroyDevice> g_dev_destroy;
static std::unordered_set<uint32_t> g_warned_stypes;
static inline void* dkey(void* h) { return *(void**)h; }

static InstData* get_inst(void* h) {
    std::lock_guard<std::mutex> lk(g_mtx);
    auto it = g_inst.find(dkey(h));
    return it == g_inst.end() ? nullptr : it->second;
}

static void clamp_limits(VkPhysicalDeviceLimits& L) {
    if (!g_prof.loaded) return;
    auto cmin32 = [&](const char* k, uint32_t& dst) {
        auto it = g_prof.limits.find(k);
        if (it != g_prof.limits.end() && dst > (uint32_t)it->second) dst = (uint32_t)it->second;
    };
    auto cmask32 = [&](const char* k, VkSampleCountFlags& dst) {
        auto it = g_prof.limits.find(k);
        if (it != g_prof.limits.end()) dst &= (VkSampleCountFlags)it->second;
    };
    auto cmax64 = [&](const char* k, VkDeviceSize& dst) {
        auto it = g_prof.limits.find(k);
        if (it != g_prof.limits.end() && dst < it->second) dst = it->second;
    };
    cmin32("maxImageDimension1D", L.maxImageDimension1D);
    cmin32("maxImageDimension2D", L.maxImageDimension2D);
    cmin32("maxImageDimension3D", L.maxImageDimension3D);
    cmin32("maxImageDimensionCube", L.maxImageDimensionCube);
    cmin32("maxImageArrayLayers", L.maxImageArrayLayers);
    cmin32("maxTexelBufferElements", L.maxTexelBufferElements);
    cmin32("maxUniformBufferRange", L.maxUniformBufferRange);
    cmin32("maxStorageBufferRange", L.maxStorageBufferRange);
    cmin32("maxPushConstantsSize", L.maxPushConstantsSize);
    cmin32("maxMemoryAllocationCount", L.maxMemoryAllocationCount);
    cmin32("maxSamplerAllocationCount", L.maxSamplerAllocationCount);
    cmin32("maxBoundDescriptorSets", L.maxBoundDescriptorSets);
    cmin32("maxPerStageDescriptorSamplers", L.maxPerStageDescriptorSamplers);
    cmin32("maxPerStageDescriptorUniformBuffers", L.maxPerStageDescriptorUniformBuffers);
    cmin32("maxPerStageDescriptorStorageBuffers", L.maxPerStageDescriptorStorageBuffers);
    cmin32("maxPerStageDescriptorSampledImages", L.maxPerStageDescriptorSampledImages);
    cmin32("maxPerStageDescriptorStorageImages", L.maxPerStageDescriptorStorageImages);
    cmin32("maxPerStageDescriptorInputAttachments", L.maxPerStageDescriptorInputAttachments);
    cmin32("maxPerStageResources", L.maxPerStageResources);
    cmin32("maxDescriptorSetSamplers", L.maxDescriptorSetSamplers);
    cmin32("maxDescriptorSetUniformBuffers", L.maxDescriptorSetUniformBuffers);
    cmin32("maxDescriptorSetUniformBuffersDynamic", L.maxDescriptorSetUniformBuffersDynamic);
    cmin32("maxDescriptorSetStorageBuffers", L.maxDescriptorSetStorageBuffers);
    cmin32("maxDescriptorSetStorageBuffersDynamic", L.maxDescriptorSetStorageBuffersDynamic);
    cmin32("maxDescriptorSetSampledImages", L.maxDescriptorSetSampledImages);
    cmin32("maxDescriptorSetStorageImages", L.maxDescriptorSetStorageImages);
    cmin32("maxDescriptorSetInputAttachments", L.maxDescriptorSetInputAttachments);
    cmin32("maxVertexInputAttributes", L.maxVertexInputAttributes);
    cmin32("maxVertexInputBindings", L.maxVertexInputBindings);
    cmin32("maxVertexInputAttributeOffset", L.maxVertexInputAttributeOffset);
    cmin32("maxVertexInputBindingStride", L.maxVertexInputBindingStride);
    cmin32("maxVertexOutputComponents", L.maxVertexOutputComponents);
    cmin32("maxComputeSharedMemorySize", L.maxComputeSharedMemorySize);
    cmin32("maxComputeWorkGroupInvocations", L.maxComputeWorkGroupInvocations);
    cmin32("maxFramebufferWidth", L.maxFramebufferWidth);
    cmin32("maxFramebufferHeight", L.maxFramebufferHeight);
    cmin32("maxFramebufferLayers", L.maxFramebufferLayers);
    cmin32("maxColorAttachments", L.maxColorAttachments);
    cmask32("framebufferColorSampleCounts", L.framebufferColorSampleCounts);
    cmask32("framebufferDepthSampleCounts", L.framebufferDepthSampleCounts);
    cmask32("framebufferStencilSampleCounts", L.framebufferStencilSampleCounts);
    cmask32("framebufferNoAttachmentsSampleCounts", L.framebufferNoAttachmentsSampleCounts);
    cmask32("sampledImageColorSampleCounts", L.sampledImageColorSampleCounts);
    cmask32("sampledImageIntegerSampleCounts", L.sampledImageIntegerSampleCounts);
    cmask32("sampledImageDepthSampleCounts", L.sampledImageDepthSampleCounts);
    cmask32("sampledImageStencilSampleCounts", L.sampledImageStencilSampleCounts);
    cmask32("storageImageSampleCounts", L.storageImageSampleCounts);
    cmax64("minTexelBufferOffsetAlignment", L.minTexelBufferOffsetAlignment);
    cmax64("minUniformBufferOffsetAlignment", L.minUniformBufferOffsetAlignment);
    cmax64("minStorageBufferOffsetAlignment", L.minStorageBufferOffsetAlignment);
    cmax64("optimalBufferCopyOffsetAlignment", L.optimalBufferCopyOffsetAlignment);
    cmax64("optimalBufferCopyRowPitchAlignment", L.optimalBufferCopyRowPitchAlignment);
    cmax64("nonCoherentAtomSize", L.nonCoherentAtomSize);
    if (auto it = g_prof.limits.find("minMemoryMapAlignment"); it != g_prof.limits.end() && L.minMemoryMapAlignment < it->second)
        L.minMemoryMapAlignment = (size_t)it->second;
    if (auto it = g_prof.limits3.find("maxComputeWorkGroupCount"); it != g_prof.limits3.end())
        for (int i = 0; i < 3; ++i) L.maxComputeWorkGroupCount[i] = std::min(L.maxComputeWorkGroupCount[i], it->second[i]);
    if (auto it = g_prof.limits3.find("maxComputeWorkGroupSize"); it != g_prof.limits3.end())
        for (int i = 0; i < 3; ++i) L.maxComputeWorkGroupSize[i] = std::min(L.maxComputeWorkGroupSize[i], it->second[i]);
}

static void clamp_props(VkPhysicalDeviceProperties& p) {
    if (!g_prof.loaded) return;
    if (p.apiVersion > g_prof.api_version) p.apiVersion = g_prof.api_version;
    clamp_limits(p.limits);
}

static void clamp_props2_pnext(void* pNext) {
    if (!g_prof.loaded) return;
    for (auto* n = reinterpret_cast<VkBaseOutStructure*>(pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES) {
            auto* s = reinterpret_cast<VkPhysicalDeviceSubgroupProperties*>(n);
            s->subgroupSize = std::min(s->subgroupSize, g_prof.sg_size);
            s->supportedStages &= g_prof.sg_stages;
            s->supportedOperations &= g_prof.sg_ops;
            s->quadOperationsInAllStages = (s->quadOperationsInAllStages && g_prof.sg_quad) ? VK_TRUE : VK_FALSE;
        } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES) {
            auto* p12 = reinterpret_cast<VkPhysicalDeviceVulkan12Properties*>(n);
            auto cm = [&](const char* k, uint32_t& dst) {
                auto it = g_prof.v12p.find(k);
                if (it != g_prof.v12p.end() && dst > it->second) dst = it->second;
            };
            cm("maxUpdateAfterBindDescriptorsInAllPools", p12->maxUpdateAfterBindDescriptorsInAllPools);
            cm("maxPerStageDescriptorUpdateAfterBindSamplers", p12->maxPerStageDescriptorUpdateAfterBindSamplers);
            cm("maxPerStageDescriptorUpdateAfterBindUniformBuffers", p12->maxPerStageDescriptorUpdateAfterBindUniformBuffers);
            cm("maxPerStageDescriptorUpdateAfterBindStorageBuffers", p12->maxPerStageDescriptorUpdateAfterBindStorageBuffers);
            cm("maxPerStageDescriptorUpdateAfterBindSampledImages", p12->maxPerStageDescriptorUpdateAfterBindSampledImages);
            cm("maxPerStageDescriptorUpdateAfterBindStorageImages", p12->maxPerStageDescriptorUpdateAfterBindStorageImages);
            cm("maxPerStageUpdateAfterBindResources", p12->maxPerStageUpdateAfterBindResources);
            cm("maxDescriptorSetUpdateAfterBindSamplers", p12->maxDescriptorSetUpdateAfterBindSamplers);
            cm("maxDescriptorSetUpdateAfterBindUniformBuffers", p12->maxDescriptorSetUpdateAfterBindUniformBuffers);
            cm("maxDescriptorSetUpdateAfterBindStorageBuffers", p12->maxDescriptorSetUpdateAfterBindStorageBuffers);
            cm("maxDescriptorSetUpdateAfterBindSampledImages", p12->maxDescriptorSetUpdateAfterBindSampledImages);
            cm("maxDescriptorSetUpdateAfterBindStorageImages", p12->maxDescriptorSetUpdateAfterBindStorageImages);
        } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_EXT) {
            auto* r2 = reinterpret_cast<VkPhysicalDeviceRobustness2PropertiesEXT*>(n);
            if (r2->robustStorageBufferAccessSizeAlignment < g_prof.r2_sb_align)
                r2->robustStorageBufferAccessSizeAlignment = g_prof.r2_sb_align;
            if (r2->robustUniformBufferAccessSizeAlignment < g_prof.r2_ub_align)
                r2->robustUniformBufferAccessSizeAlignment = g_prof.r2_ub_align;
        } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR) {
            auto* rt = reinterpret_cast<VkPhysicalDeviceRayTracingPipelinePropertiesKHR*>(n);
            if (rt->maxRayRecursionDepth > g_prof.rt_max_rec) rt->maxRayRecursionDepth = g_prof.rt_max_rec;
        } else if (n->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR) {
            auto* as = reinterpret_cast<VkPhysicalDeviceAccelerationStructurePropertiesKHR*>(n);
            if (as->minAccelerationStructureScratchOffsetAlignment < g_prof.rt_min_scratch)
                as->minAccelerationStructureScratchOffsetAlignment = g_prof.rt_min_scratch;
        }
    }
}

static void zero_feature_struct_body(void* ptr, size_t total_sz) {
    if (total_sz > 16) memset(reinterpret_cast<uint8_t*>(ptr) + 16, 0, total_sz - 16);
}

static void clamp_core_features(VkPhysicalDeviceFeatures& f) {
    if (!g_prof.loaded || g_prof.core_features.empty()) return;
    uint32_t* w = reinterpret_cast<uint32_t*>(&f);
    size_t n = std::min(sizeof(VkPhysicalDeviceFeatures) / 4, g_prof.core_features.size());
    for (size_t i = 0; i < n; ++i) w[i] = (w[i] && g_prof.core_features[i]) ? VK_TRUE : VK_FALSE;
}

static void clamp_features2_pnext(void* pNext) {
    if (!g_prof.loaded) return;
    for (auto* n = reinterpret_cast<VkBaseOutStructure*>(pNext); n; n = n->pNext) {
        uint32_t st = (uint32_t)n->sType;
        auto it = g_prof.fstructs.find(st);
        if (it != g_prof.fstructs.end()) {
            uint32_t* w = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(n) + 16);
            const auto& mask = it->second;
            for (size_t i = 0; i < mask.size(); ++i) w[i] = (w[i] && mask[i]) ? VK_TRUE : VK_FALSE;
            continue;
        }
        // Explicitly zero known unsupported Bucket B/C & RTX-only feature structs so apps never assume them true!
        switch (n->sType) {
            #define ZERO_CASE(ST, T) case ST: zero_feature_struct_body(n, sizeof(T)); break
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT, VkPhysicalDeviceDescriptorBufferFeaturesEXT);
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT, VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT);
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT, VkPhysicalDeviceShaderObjectFeaturesEXT);
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT, VkPhysicalDeviceExtendedDynamicState3FeaturesEXT);
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT, VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT);
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR, VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR);
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT, VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT);
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR, VkPhysicalDevicePresentIdFeaturesKHR);
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR, VkPhysicalDevicePresentWaitFeaturesKHR);
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_EXT, VkPhysicalDeviceSwapchainMaintenance1FeaturesEXT);
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_FEATURES_EXT, VkPhysicalDeviceFragmentDensityMapFeaturesEXT);
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT, VkPhysicalDevicePipelineRobustnessFeaturesEXT);
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_KHR, VkPhysicalDeviceGlobalPriorityQueryFeaturesKHR);
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES_EXT, VkPhysicalDeviceHostImageCopyFeaturesEXT);
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_NV, VkPhysicalDeviceDeviceGeneratedCommandsFeaturesNV);
            #ifdef VK_NV_raw_access_chains
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAW_ACCESS_CHAINS_FEATURES_NV, VkPhysicalDeviceRawAccessChainsFeaturesNV);
            #endif
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_NV, VkPhysicalDeviceMeshShaderFeaturesNV);
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MOTION_BLUR_FEATURES_NV, VkPhysicalDeviceRayTracingMotionBlurFeaturesNV);
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DIAGNOSTICS_CONFIG_FEATURES_NV, VkPhysicalDeviceDiagnosticsConfigFeaturesNV);
            #ifdef VK_VERSION_1_4
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES, VkPhysicalDeviceVulkan14Features);
            #endif
            #ifdef VK_EXT_legacy_vertex_attributes
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LEGACY_VERTEX_ATTRIBUTES_FEATURES_EXT, VkPhysicalDeviceLegacyVertexAttributesFeaturesEXT);
            #endif
            #ifdef VK_EXT_pipeline_library_group_handles
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_LIBRARY_GROUP_HANDLES_FEATURES_EXT, VkPhysicalDevicePipelineLibraryGroupHandlesFeaturesEXT);
            #endif
            #ifdef VK_EXT_device_generated_commands
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_EXT, VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT);
            #endif
            #ifdef VK_KHR_maintenance7
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR, VkPhysicalDeviceMaintenance7FeaturesKHR);
            #endif
            #ifdef VK_EXT_shader_replicated_composites
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT, VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT);
            #endif
            #ifdef VK_KHR_shader_bfloat16
            ZERO_CASE(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR, VkPhysicalDeviceShaderBfloat16FeaturesKHR);
            #endif
            #undef ZERO_CASE
            default: {
                std::lock_guard<std::mutex> lk(g_mtx);
                if (!g_quiet && g_warned_stypes.insert(st).second) {
                    fprintf(stderr, "[CapIntersect] NOTE: unprobed Features2 pNext sType=%u (pass-through; extension hidden if not in allowlist)\n", st);
                }
                break;
            }
        }
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_EnumInstExts(
    const char* pLayerName, uint32_t* pCount, VkExtensionProperties* pProps) {
    if (pLayerName) return VK_ERROR_LAYER_NOT_PRESENT;
    // Exact instance extensions advertised by SmRast-VK (src/smrast_icd.cpp:606-618)
    static const VkExtensionProperties kAllowedInst[] = {
        { VK_KHR_SURFACE_EXTENSION_NAME, 25 },
        { "VK_KHR_xcb_surface", 6 },
        { "VK_KHR_xlib_surface", 6 },
        { VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME, 2 },
        { VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME, 1 },
        { VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME, 1 },
        { VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_NAME, 1 },
        { VK_KHR_EXTERNAL_FENCE_CAPABILITIES_EXTENSION_NAME, 1 },
        { VK_KHR_DEVICE_GROUP_CREATION_EXTENSION_NAME, 1 },
        { VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME, 4 },
        { VK_EXT_DEBUG_UTILS_EXTENSION_NAME, 2 },
    };
    const uint32_t n = sizeof(kAllowedInst) / sizeof(kAllowedInst[0]);
    if (!pProps) { *pCount = n; return VK_SUCCESS; }
    uint32_t copy = std::min(*pCount, n);
    memcpy(pProps, kAllowedInst, copy * sizeof(VkExtensionProperties));
    *pCount = copy;
    return (copy < n) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_EnumDevExts(
    VkPhysicalDevice pd, const char* pLayerName, uint32_t* pCount, VkExtensionProperties* pProps) {
    InstData* id = get_inst(pd);
    if (pLayerName) return id->EnumDevExts(pd, pLayerName, pCount, pProps);
    load_profile_once();
    uint32_t raw_n = 0;
    VkResult r = id->EnumDevExts(pd, nullptr, &raw_n, nullptr);
    if (r != VK_SUCCESS) return r;
    std::vector<VkExtensionProperties> raw(raw_n);
    r = id->EnumDevExts(pd, nullptr, &raw_n, raw.data());
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) return r;

    std::vector<VkExtensionProperties> out;
    out.reserve(g_prof.exts.size());
    for (auto& e : raw) {
        auto it = g_prof.exts.find(e.extensionName);
        if (it != g_prof.exts.end()) {
            e.specVersion = std::min(e.specVersion, it->second);
            out.push_back(e);
        }
    }
    if (!pProps) {
        *pCount = (uint32_t)out.size();
        return VK_SUCCESS;
    }
    uint32_t copy = std::min(*pCount, (uint32_t)out.size());
    if (copy) memcpy(pProps, out.data(), copy * sizeof(VkExtensionProperties));
    *pCount = copy;
    return (copy < out.size()) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL hk_GetProps(VkPhysicalDevice pd, VkPhysicalDeviceProperties* p) {
    InstData* id = get_inst(pd);
    load_profile_once();
    id->GetProps(pd, p);
    if (p) clamp_props(*p);
}

static VKAPI_ATTR void VKAPI_CALL hk_GetProps2(VkPhysicalDevice pd, VkPhysicalDeviceProperties2* p) {
    InstData* id = get_inst(pd);
    load_profile_once();
    (id->GetProps2 ? id->GetProps2 : id->GetProps2KHR)(pd, p);
    if (p) { clamp_props(p->properties); clamp_props2_pnext(p->pNext); }
}

static VKAPI_ATTR void VKAPI_CALL hk_GetFeats(VkPhysicalDevice pd, VkPhysicalDeviceFeatures* f) {
    InstData* id = get_inst(pd);
    load_profile_once();
    id->GetFeats(pd, f);
    if (f) clamp_core_features(*f);
}

static VKAPI_ATTR void VKAPI_CALL hk_GetFeats2(VkPhysicalDevice pd, VkPhysicalDeviceFeatures2* f) {
    InstData* id = get_inst(pd);
    load_profile_once();
    (id->GetFeats2 ? id->GetFeats2 : id->GetFeats2KHR)(pd, f);
    if (f) { clamp_core_features(f->features); clamp_features2_pnext(f->pNext); }
}

static VKAPI_ATTR void VKAPI_CALL hk_GetQFP(VkPhysicalDevice pd, uint32_t* pCount, VkQueueFamilyProperties* pProps) {
    InstData* id = get_inst(pd);
    load_profile_once();
    if (!g_single_qf) { id->GetQFP(pd, pCount, pProps); return; }
    uint32_t rn = 0;
    id->GetQFP(pd, &rn, nullptr);
    if (rn == 0) { *pCount = 0; return; }
    if (!pProps) { *pCount = 1; return; }
    std::vector<VkQueueFamilyProperties> tmp(rn);
    id->GetQFP(pd, &rn, tmp.data());
    if (*pCount >= 1) {
        pProps[0] = tmp[0];
        pProps[0].queueFlags &= g_prof.q0_flags;
        pProps[0].queueCount = std::min(pProps[0].queueCount, g_prof.q0_count);
        *pCount = 1;
    } else {
        *pCount = 0;
    }
}

static VKAPI_ATTR void VKAPI_CALL hk_GetQFP2(VkPhysicalDevice pd, uint32_t* pCount, VkQueueFamilyProperties2* pProps) {
    InstData* id = get_inst(pd);
    load_profile_once();
    auto fn = id->GetQFP2 ? id->GetQFP2 : id->GetQFP2KHR;
    if (!g_single_qf) { fn(pd, pCount, pProps); return; }
    uint32_t rn = 0;
    fn(pd, &rn, nullptr);
    if (rn == 0) { *pCount = 0; return; }
    if (!pProps) { *pCount = 1; return; }
    std::vector<VkQueueFamilyProperties2> tmp(rn);
    for (auto& t : tmp) t.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2;
    fn(pd, &rn, tmp.data());
    if (*pCount >= 1) {
        pProps[0].queueFamilyProperties = tmp[0].queueFamilyProperties;
        pProps[0].queueFamilyProperties.queueFlags &= g_prof.q0_flags;
        pProps[0].queueFamilyProperties.queueCount = std::min(pProps[0].queueFamilyProperties.queueCount, g_prof.q0_count);
        *pCount = 1;
    } else {
        *pCount = 0;
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateDevice(
    VkPhysicalDevice pd, const VkDeviceCreateInfo* ci, const VkAllocationCallbacks* a, VkDevice* dev) {
    load_profile_once();
    auto* ch = (VkLayerDeviceCreateInfo*)ci->pNext;
    while (ch && !(ch->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && ch->function == VK_LAYER_LINK_INFO))
        ch = (VkLayerDeviceCreateInfo*)ch->pNext;
    if (!ch) return VK_ERROR_INITIALIZATION_FAILED;
    auto gipa = ch->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    auto gdpa = ch->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    ch->u.pLayerInfo = ch->u.pLayerInfo->pNext;

    if (g_prof.loaded && ci && !g_quiet) {
        uint32_t non_inter = 0;
        for (uint32_t i = 0; i < ci->enabledExtensionCount; ++i) {
            const char* en = ci->ppEnabledExtensionNames[i];
            if (!g_prof.exts.count(en)) {
                fprintf(stderr, "[CapIntersect] WARN: vkCreateDevice requested non-profile ext: %s\n", en);
                non_inter++;
            }
        }
        fprintf(stderr, "[CapIntersect] vkCreateDevice: %u exts (%u non-profile), %u queueCreateInfos\n",
                ci->enabledExtensionCount, non_inter, ci->queueCreateInfoCount);
    }

    auto fn = (PFN_vkCreateDevice)gipa(VK_NULL_HANDLE, "vkCreateDevice");
    VkResult r = fn(pd, ci, a, dev);
    if (r == VK_SUCCESS && dev && *dev) {
        std::lock_guard<std::mutex> lk(g_mtx);
        g_dev_gdpa[dkey(*dev)] = gdpa;
        g_dev_destroy[dkey(*dev)] = (PFN_vkDestroyDevice)gdpa(*dev, "vkDestroyDevice");
    }
    return r;
}

static VKAPI_ATTR void VKAPI_CALL hk_DestroyDevice(VkDevice d, const VkAllocationCallbacks* a) {
    PFN_vkDestroyDevice fn = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        auto it = g_dev_destroy.find(dkey(d));
        if (it != g_dev_destroy.end()) { fn = it->second; g_dev_destroy.erase(it); }
        g_dev_gdpa.erase(dkey(d));
    }
    if (fn) fn(d, a);
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateInstance(
    const VkInstanceCreateInfo* ci, const VkAllocationCallbacks* a, VkInstance* inst) {
    load_profile_once();
    auto* ch = (VkLayerInstanceCreateInfo*)ci->pNext;
    while (ch && !(ch->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && ch->function == VK_LAYER_LINK_INFO))
        ch = (VkLayerInstanceCreateInfo*)ch->pNext;
    if (!ch) return VK_ERROR_INITIALIZATION_FAILED;
    auto gipa = ch->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    ch->u.pLayerInfo = ch->u.pLayerInfo->pNext;

    auto fn = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
    VkResult r = fn(ci, a, inst);
    if (r != VK_SUCCESS) return r;

    auto* id = new InstData();
    id->gipa = gipa;
    id->DestroyInstance = (PFN_vkDestroyInstance)gipa(*inst, "vkDestroyInstance");
    id->EnumDevExts = (PFN_vkEnumerateDeviceExtensionProperties)gipa(*inst, "vkEnumerateDeviceExtensionProperties");
    id->GetProps = (PFN_vkGetPhysicalDeviceProperties)gipa(*inst, "vkGetPhysicalDeviceProperties");
    id->GetProps2 = (PFN_vkGetPhysicalDeviceProperties2)gipa(*inst, "vkGetPhysicalDeviceProperties2");
    id->GetProps2KHR = (PFN_vkGetPhysicalDeviceProperties2KHR)gipa(*inst, "vkGetPhysicalDeviceProperties2KHR");
    id->GetFeats = (PFN_vkGetPhysicalDeviceFeatures)gipa(*inst, "vkGetPhysicalDeviceFeatures");
    id->GetFeats2 = (PFN_vkGetPhysicalDeviceFeatures2)gipa(*inst, "vkGetPhysicalDeviceFeatures2");
    id->GetFeats2KHR = (PFN_vkGetPhysicalDeviceFeatures2KHR)gipa(*inst, "vkGetPhysicalDeviceFeatures2KHR");
    id->GetQFP = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)gipa(*inst, "vkGetPhysicalDeviceQueueFamilyProperties");
    id->GetQFP2 = (PFN_vkGetPhysicalDeviceQueueFamilyProperties2)gipa(*inst, "vkGetPhysicalDeviceQueueFamilyProperties2");
    id->GetQFP2KHR = (PFN_vkGetPhysicalDeviceQueueFamilyProperties2KHR)gipa(*inst, "vkGetPhysicalDeviceQueueFamilyProperties2KHR");
    id->EnumPDs = (PFN_vkEnumeratePhysicalDevices)gipa(*inst, "vkEnumeratePhysicalDevices");

    std::lock_guard<std::mutex> lk(g_mtx);
    g_inst[dkey(*inst)] = id;
    return r;
}

static VKAPI_ATTR void VKAPI_CALL hk_DestroyInstance(VkInstance inst, const VkAllocationCallbacks* a) {
    InstData* id = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        auto it = g_inst.find(dkey(inst));
        if (it != g_inst.end()) { id = it->second; g_inst.erase(it); }
    }
    if (id) { if (id->DestroyInstance) id->DestroyInstance(inst, a); delete id; }
}

extern "C" {

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL smrastCap_GetDeviceProcAddr(VkDevice d, const char* n) {
    if (!strcmp(n, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)smrastCap_GetDeviceProcAddr;
    if (!strcmp(n, "vkDestroyDevice")) return (PFN_vkVoidFunction)hk_DestroyDevice;
    std::lock_guard<std::mutex> lk(g_mtx);
    auto it = g_dev_gdpa.find(dkey(d));
    return (it != g_dev_gdpa.end() && it->second) ? it->second(d, n) : nullptr;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL smrastCap_GetInstanceProcAddr(VkInstance i, const char* n) {
    if (!strcmp(n, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)smrastCap_GetInstanceProcAddr;
    if (!strcmp(n, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)smrastCap_GetDeviceProcAddr;
    if (!strcmp(n, "vkCreateInstance")) return (PFN_vkVoidFunction)hk_CreateInstance;
    if (!strcmp(n, "vkDestroyInstance")) return (PFN_vkVoidFunction)hk_DestroyInstance;
    if (!strcmp(n, "vkCreateDevice")) return (PFN_vkVoidFunction)hk_CreateDevice;
    if (!strcmp(n, "vkEnumerateInstanceExtensionProperties")) return (PFN_vkVoidFunction)hk_EnumInstExts;
    if (!strcmp(n, "vkEnumerateDeviceExtensionProperties")) return (PFN_vkVoidFunction)hk_EnumDevExts;
    if (!strcmp(n, "vkGetPhysicalDeviceProperties")) return (PFN_vkVoidFunction)hk_GetProps;
    if (!strcmp(n, "vkGetPhysicalDeviceProperties2")) return (PFN_vkVoidFunction)hk_GetProps2;
    if (!strcmp(n, "vkGetPhysicalDeviceProperties2KHR")) return (PFN_vkVoidFunction)hk_GetProps2;
    if (!strcmp(n, "vkGetPhysicalDeviceFeatures")) return (PFN_vkVoidFunction)hk_GetFeats;
    if (!strcmp(n, "vkGetPhysicalDeviceFeatures2")) return (PFN_vkVoidFunction)hk_GetFeats2;
    if (!strcmp(n, "vkGetPhysicalDeviceFeatures2KHR")) return (PFN_vkVoidFunction)hk_GetFeats2;
    if (!strcmp(n, "vkGetPhysicalDeviceQueueFamilyProperties")) return (PFN_vkVoidFunction)hk_GetQFP;
    if (!strcmp(n, "vkGetPhysicalDeviceQueueFamilyProperties2")) return (PFN_vkVoidFunction)hk_GetQFP2;
    if (!strcmp(n, "vkGetPhysicalDeviceQueueFamilyProperties2KHR")) return (PFN_vkVoidFunction)hk_GetQFP2;
    if (!i) return nullptr;
    InstData* id = get_inst(i);
    return (id && id->gipa) ? id->gipa(i, n) : nullptr;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance i, const char* n) {
    return smrastCap_GetInstanceProcAddr(i, n);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice d, const char* n) {
    return smrastCap_GetDeviceProcAddr(d, n);
}

VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* pVer) {
    if (!pVer || pVer->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) return VK_ERROR_INITIALIZATION_FAILED;
    if (pVer->loaderLayerInterfaceVersion >= 2) {
        pVer->loaderLayerInterfaceVersion = 2;
        pVer->pfnGetInstanceProcAddr = smrastCap_GetInstanceProcAddr;
        pVer->pfnGetDeviceProcAddr = smrastCap_GetDeviceProcAddr;
        pVer->pfnGetPhysicalDeviceProcAddr = nullptr;
    }
    return VK_SUCCESS;
}

}
