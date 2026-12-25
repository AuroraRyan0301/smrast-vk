#include "smrast/replay/vk_device_ctx.h"
#include "smrast/common/vk_caps_probe.h"
#include "smrast/common/vk_micro_probe.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <unordered_set>
#include <vector>

namespace smrast::replay {

uint32_t VkDeviceCtx::find_mem_type(uint32_t bits, VkMemoryPropertyFlags req) const {
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & req) == req)) return i;
    }
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if (bits & (1u << i)) return i;
    }
    return 0u;
}

uint32_t VkDeviceCtx::find_mem_type_readback(uint32_t bits) const {
    const VkMemoryPropertyFlags hv_coh = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (prefer_host_cached_rb) {
        const VkMemoryPropertyFlags cached = hv_coh | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & cached) == cached)) return i;
        }
    } else {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            const VkMemoryPropertyFlags pf = mem_props.memoryTypes[i].propertyFlags;
            if ((bits & (1u << i)) && ((pf & hv_coh) == hv_coh) && ((pf & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) == 0u) &&
                ((pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0u)) return i;
        }
    }
    return find_mem_type(bits, hv_coh);
}

bool VkDeviceCtx::init_device(const std::string& icd_path, uint32_t gpu_index, const std::string& calllog_dir) {
    lib = dlopen(icd_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        std::fprintf(stderr, "[replay] dlopen(%s) failed: %s\n", icd_path.c_str(), dlerror());
        return false;
    }
    gipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vk_icdGetInstanceProcAddr");
    if (!gipa) gipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
    if (!gipa) return false;
    CreateInstance = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
    if (!CreateInstance) return false;

    std::string app_name = "smrast_replay", eng_name = "smrast";
    uint32_t app_ver = 1u, eng_ver = 1u, api_ver = VK_API_VERSION_1_3;
    if (!calllog_dir.empty()) {
        FILE* af = std::fopen((calllog_dir + "/app_info.json").c_str(), "rb");
        if (af) {
            char buf[2048]{};
            size_t n = std::fread(buf, 1, sizeof(buf) - 1, af);
            std::fclose(af);
            std::string s(buf, n);
            auto read_jstr = [&](const char* key, std::string& out) {
                std::string k = std::string("\"") + key + "\":\"";
                size_t p = s.find(k);
                if (p == std::string::npos) return;
                p += k.size();
                std::string v;
                while (p < s.size() && s[p] != '"') {
                    if (s[p] == '\\' && p + 1 < s.size()) ++p;
                    v.push_back(s[p++]);
                }
                if (!v.empty()) out = v;
            };
            auto read_ju32 = [&](const char* key, uint32_t& out) {
                std::string k = std::string("\"") + key + "\":";
                size_t p = s.find(k);
                if (p == std::string::npos) return;
                p += k.size();
                out = (uint32_t)std::strtoul(s.c_str() + p, nullptr, 10);
            };
            read_jstr("app_name", app_name);
            read_ju32("app_version", app_ver);
            read_jstr("engine_name", eng_name);
            read_ju32("engine_version", eng_ver);
            uint32_t rec_api = 0u;
            read_ju32("api_version", rec_api);
            if (rec_api > api_ver) api_ver = rec_api;
            if (std::strstr(eng_name.c_str(), "vkd3d") != nullptr) is_vkd3d_trace = true;
            std::printf("[smrast_replay] AppInfo: app='%s' (v%u) engine='%s' (v%u) api=0x%x\n",
                        app_name.c_str(), app_ver, eng_name.c_str(), eng_ver, api_ver);
        }
    }
    EnumerateInstanceExtensionProperties = (PFN_vkEnumerateInstanceExtensionProperties)gipa(VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties");
    std::vector<const char*> inst_exts;
    bool has_khr_surface = false;
    if (EnumerateInstanceExtensionProperties) {
        uint32_t iec = 0u;
        if (EnumerateInstanceExtensionProperties(nullptr, &iec, nullptr) == VK_SUCCESS && iec > 0u) {
            std::vector<VkExtensionProperties> ieps(iec);
            if (EnumerateInstanceExtensionProperties(nullptr, &iec, ieps.data()) == VK_SUCCESS) {
                bool has_dbg = false;
                for (const auto& ep : ieps) {
#ifdef VK_EXT_DEBUG_UTILS_EXTENSION_NAME
                    if (!has_dbg && std::strcmp(ep.extensionName, VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == 0) {
                        inst_exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
                        has_dbg = true;
                    }
#endif
                    if (!has_khr_surface && std::strcmp(ep.extensionName, VK_KHR_SURFACE_EXTENSION_NAME) == 0) {
                        inst_exts.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
                        has_khr_surface = true;
                    }
                }
            }
        }
    }
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, app_name.c_str(), app_ver, eng_name.c_str(), eng_ver, api_ver};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr,
                             (uint32_t)inst_exts.size(), inst_exts.empty() ? nullptr : inst_exts.data()};
    if (CreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) {
        if (!inst_exts.empty()) {
            ici.enabledExtensionCount = 0u;
            ici.ppEnabledExtensionNames = nullptr;
            has_khr_surface = false;
            if (CreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return false;
        } else {
            return false;
        }
    }

#define LOAD_I(n) n = (PFN_vk##n)gipa(inst, "vk" #n)
    LOAD_I(DestroyInstance); LOAD_I(EnumeratePhysicalDevices);
    LOAD_I(GetPhysicalDeviceProperties); LOAD_I(GetPhysicalDeviceProperties2);
    LOAD_I(GetPhysicalDeviceMemoryProperties); LOAD_I(GetPhysicalDeviceMemoryProperties2);
    if (!GetPhysicalDeviceMemoryProperties2) GetPhysicalDeviceMemoryProperties2 = (PFN_vkGetPhysicalDeviceMemoryProperties2)gipa(inst, "vkGetPhysicalDeviceMemoryProperties2KHR");
    LOAD_I(GetPhysicalDeviceQueueFamilyProperties);
    LOAD_I(GetPhysicalDeviceFeatures); LOAD_I(GetPhysicalDeviceFeatures2);
    LOAD_I(EnumerateDeviceExtensionProperties); LOAD_I(CreateDevice);
    gdpa = (PFN_vkGetDeviceProcAddr)gipa(inst, "vkGetDeviceProcAddr");
#undef LOAD_I

    uint32_t pdc = 0;
    if (EnumeratePhysicalDevices(inst, &pdc, nullptr) != VK_SUCCESS || pdc == 0) return false;
    std::vector<VkPhysicalDevice> pds(pdc);
    if (EnumeratePhysicalDevices(inst, &pdc, pds.data()) != VK_SUCCESS || pdc == 0) return false;
    // Fail-closed GPU selection (Section 5.4): NEVER silently fall back to GPU 0 on out-of-range --gpu!
    if (gpu_index >= pdc) {
        std::fprintf(stderr, "[replay] ERROR: requested --gpu %u out of range (available physical devices: %u)\n",
                     gpu_index, pdc);
        return false;
    }
    const uint32_t sel_pd = gpu_index;
    pd = pds[sel_pd];
    if (GetPhysicalDeviceProperties) {
        VkPhysicalDeviceProperties props{};
        GetPhysicalDeviceProperties(pd, &props);
        gpu_name = props.deviceName;
        vendor_id = props.vendorID;
        device_id = props.deviceID;
        driver_version = props.driverVersion;
        api_version = props.apiVersion;
        timestamp_period_ns = props.limits.timestampPeriod;
        uint8_t uuid_bytes[VK_UUID_SIZE]{};
        bool got_dev_uuid = false;
        if (GetPhysicalDeviceProperties2) {
            VkPhysicalDeviceIDProperties id_props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
            VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id_props};
            GetPhysicalDeviceProperties2(pd, &props2);
            for (size_t ui = 0; ui < VK_UUID_SIZE; ++ui) {
                if (id_props.deviceUUID[ui] != 0u) { got_dev_uuid = true; break; }
            }
            if (got_dev_uuid) std::memcpy(uuid_bytes, id_props.deviceUUID, VK_UUID_SIZE);
            bool got_drv_uuid = false;
            for (size_t ui = 0; ui < VK_UUID_SIZE; ++ui) {
                if (id_props.driverUUID[ui] != 0u) { got_drv_uuid = true; break; }
            }
            if (got_drv_uuid) {
                std::memcpy(driver_uuid, id_props.driverUUID, VK_UUID_SIZE);
                has_driver_uuid = true;
            }
        }
        if (!got_dev_uuid) std::memcpy(uuid_bytes, props.pipelineCacheUUID, VK_UUID_SIZE);
        char ubuf[40]{};
        for (size_t ui = 0; ui < VK_UUID_SIZE; ++ui) {
            std::snprintf(ubuf + ui * 2u, 3u, "%02x", static_cast<unsigned>(uuid_bytes[ui]));
        }
        device_uuid_hex = ubuf;
    }
    GetPhysicalDeviceMemoryProperties(pd, &mem_props);
    host_quota = smrast::common::probe_host_quota(/*probe_uffd=*/false);
    {
        VkPhysicalDeviceProperties base_props{};
        GetPhysicalDeviceProperties(pd, &base_props);
        if (base_props.limits.maxStorageBufferRange > 0u) max_ssbo_range = base_props.limits.maxStorageBufferRange;
        if (base_props.limits.maxComputeWorkGroupCount[0] > 0u) max_comp_wg_x = base_props.limits.maxComputeWorkGroupCount[0];
        smrast::common::VkCapsProbeFns pfn{};
        pfn.EnumerateDeviceExtensionProperties = EnumerateDeviceExtensionProperties;
        pfn.GetPhysicalDeviceQueueFamilyProperties = GetPhysicalDeviceQueueFamilyProperties;
        pfn.GetPhysicalDeviceProperties2 = GetPhysicalDeviceProperties2;
        pfn.GetPhysicalDeviceFeatures = GetPhysicalDeviceFeatures;
        pfn.GetPhysicalDeviceFeatures2 = GetPhysicalDeviceFeatures2;
        pfn.GetPhysicalDeviceMemoryProperties = GetPhysicalDeviceMemoryProperties;
        pfn.GetPhysicalDeviceMemoryProperties2 = GetPhysicalDeviceMemoryProperties2;
        caps = smrast::common::probe_vk_physical_device(pfn, pd, base_props, -1, icd_path);
        driver_version_str = sm_format_driver_version(caps.driver_ver, caps.driver_version);
        has_memory_budget = caps.has_memory_budget;
    }

    qf_idx = 0;
    if (GetPhysicalDeviceQueueFamilyProperties) {
        uint32_t qfc = 0;
        GetPhysicalDeviceQueueFamilyProperties(pd, &qfc, nullptr);
        std::vector<VkQueueFamilyProperties> qfps(qfc);
        if (qfc) {
            GetPhysicalDeviceQueueFamilyProperties(pd, &qfc, qfps.data());
            bool found_sparse = false;
            for (uint32_t i = 0; i < qfc; ++i) {
                VkQueueFlags want = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_SPARSE_BINDING_BIT;
                if ((qfps[i].queueFlags & want) == want) {
                    qf_idx = i; found_sparse = true; break;
                }
            }
            if (!found_sparse) {
                for (uint32_t i = 0; i < qfc; ++i) {
                    if ((qfps[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
                        (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
                        qf_idx = i; break;
                    }
                }
            }
            if (qf_idx < qfc && qfps[qf_idx].queueCount > 0) {
                num_hw_queues = std::min<uint32_t>(qfps[qf_idx].queueCount, caps.is_sw_icd ? 4u : 5u);
                timestamp_valid_bits = qfps[qf_idx].timestampValidBits;
            }
        }
    }

    std::unordered_set<std::string> avail_exts;
    if (EnumerateDeviceExtensionProperties) {
        uint32_t ec = 0;
        if (EnumerateDeviceExtensionProperties(pd, nullptr, &ec, nullptr) == VK_SUCCESS && ec > 0) {
            std::vector<VkExtensionProperties> eps(ec);
            if (EnumerateDeviceExtensionProperties(pd, nullptr, &ec, eps.data()) == VK_SUCCESS) {
                for (const auto& e : eps) avail_exts.insert(e.extensionName);
            }
        }
    }
    const char* want_exts[] = {
#ifdef VK_EXT_MEMORY_BUDGET_EXTENSION_NAME
        VK_EXT_MEMORY_BUDGET_EXTENSION_NAME,
#endif
#ifdef VK_EXT_PCI_BUS_INFO_EXTENSION_NAME
        VK_EXT_PCI_BUS_INFO_EXTENSION_NAME,
#endif
        VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME,
        VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME,
        VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME,
        VK_EXT_IMAGE_SLICED_VIEW_OF_3D_EXTENSION_NAME,
        VK_EXT_ROBUSTNESS_2_EXTENSION_NAME,
        VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME,
        VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME,
        VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME,
        VK_EXT_PROVOKING_VERTEX_EXTENSION_NAME,
        VK_EXT_LINE_RASTERIZATION_EXTENSION_NAME,
        VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME,
        VK_EXT_EXTENDED_DYNAMIC_STATE_2_EXTENSION_NAME,
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
        VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME,
#endif
        VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME,
        VK_EXT_SHADER_STENCIL_EXPORT_EXTENSION_NAME,
#ifdef VK_EXT_SHADER_VIEWPORT_INDEX_LAYER_EXTENSION_NAME
        VK_EXT_SHADER_VIEWPORT_INDEX_LAYER_EXTENSION_NAME,
#endif
        VK_EXT_NON_SEAMLESS_CUBE_MAP_EXTENSION_NAME,
        VK_EXT_BORDER_COLOR_SWIZZLE_EXTENSION_NAME,
        VK_KHR_MAINTENANCE_5_EXTENSION_NAME,
        VK_EXT_MUTABLE_DESCRIPTOR_TYPE_EXTENSION_NAME,
        VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME,
        VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME,
        VK_EXT_DEPTH_BIAS_CONTROL_EXTENSION_NAME,
        VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME,
        VK_EXT_MESH_SHADER_EXTENSION_NAME,
        VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME,
        VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME,
        VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME,
        VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME,
        VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME,
        VK_NV_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME,
        VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME,
        VK_NV_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME,
        VK_EXT_COLOR_WRITE_ENABLE_EXTENSION_NAME,
        VK_EXT_DISCARD_RECTANGLES_EXTENSION_NAME,
        VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME,
        VK_EXT_SAMPLE_LOCATIONS_EXTENSION_NAME,
#ifdef VK_EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_EXTENSION_NAME
        VK_EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_EXTENSION_NAME,
#endif
#ifdef VK_KHR_MAINTENANCE_6_EXTENSION_NAME
        VK_KHR_MAINTENANCE_6_EXTENSION_NAME,
#endif
#ifndef VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME
        "VK_KHR_compute_shader_derivatives",
#else
        VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME,
#endif
#ifdef VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME
        VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME,
#endif
#ifdef VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME
        VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME,
#endif
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
        VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME,
#endif
#ifdef VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
#endif
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
        VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
#endif
#ifdef VK_EXT_PIPELINE_LIBRARY_GROUP_HANDLES_EXTENSION_NAME
        VK_EXT_PIPELINE_LIBRARY_GROUP_HANDLES_EXTENSION_NAME,
#endif
#ifdef VK_KHR_RAY_QUERY_EXTENSION_NAME
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
#endif
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
        VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME,
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
        VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME,
#endif
    };
    std::vector<const char*> en_exts;
    for (const char* e : want_exts) {
        if (avail_exts.count(e)) en_exts.push_back(e);
    }
#ifdef VK_EXT_descriptor_buffer
    if (want_desc_buf && avail_exts.count(VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME)) {
        en_exts.push_back(VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME);
        has_descriptor_buffer = true;
    }
#endif
    if (has_khr_surface && avail_exts.count(VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
        en_exts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    }
    has_custom_border = avail_exts.count(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME) != 0;
    has_min_lod       = avail_exts.count(VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME) != 0;
    has_sliced_3d     = avail_exts.count(VK_EXT_IMAGE_SLICED_VIEW_OF_3D_EXTENSION_NAME) != 0;
    has_vdiv          = avail_exts.count(VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME) != 0;
    has_dclip         = avail_exts.count(VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME) != 0;
    has_dcc           = avail_exts.count(VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME) != 0;
    has_pvert         = avail_exts.count(VK_EXT_PROVOKING_VERTEX_EXTENSION_NAME) != 0;
    has_line_rast     = avail_exts.count(VK_EXT_LINE_RASTERIZATION_EXTENSION_NAME) != 0;
    has_mutable_ds    = avail_exts.count(VK_EXT_MUTABLE_DESCRIPTOR_TYPE_EXTENSION_NAME) != 0;
    has_maint5        = avail_exts.count(VK_KHR_MAINTENANCE_5_EXTENSION_NAME) != 0;
    has_cond_rend     = avail_exts.count(VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME) != 0;
    has_cons_rast     = avail_exts.count(VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME) != 0;
    has_dbias_ctrl    = avail_exts.count(VK_EXT_DEPTH_BIAS_CONTROL_EXTENSION_NAME) != 0;
    has_fsr           = avail_exts.count(VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME) != 0;
    has_mesh          = avail_exts.count(VK_EXT_MESH_SHADER_EXTENSION_NAME) != 0;
    has_cwe           = avail_exts.count(VK_EXT_COLOR_WRITE_ENABLE_EXTENSION_NAME) != 0;
    has_drect         = avail_exts.count(VK_EXT_DISCARD_RECTANGLES_EXTENSION_NAME) != 0;
    has_vtx_in        = avail_exts.count(VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME) != 0;
    has_sample_locs   = avail_exts.count(VK_EXT_SAMPLE_LOCATIONS_EXTENSION_NAME) != 0;
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
    has_dyn_rend_lr   = avail_exts.count(VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME) != 0;
#endif
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    has_as            = avail_exts.count(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) != 0;
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
    has_rt_pipe       = avail_exts.count(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME) != 0;
#endif
#ifdef VK_KHR_RAY_QUERY_EXTENSION_NAME
    has_ray_query     = avail_exts.count(VK_KHR_RAY_QUERY_EXTENSION_NAME) != 0;
#endif
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
    has_rt_maint1     = avail_exts.count(VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME) != 0;
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
    has_omm           = avail_exts.count(VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME) != 0;
#endif

    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT f_nscm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT};
    VkPhysicalDeviceBorderColorSwizzleFeaturesEXT f_bcs{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT};
    VkPhysicalDeviceCustomBorderColorFeaturesEXT f_cbc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    VkPhysicalDeviceImageViewMinLodFeaturesEXT f_ml{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT};
    VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT f_sl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT};
    VkPhysicalDeviceRobustness2FeaturesEXT f_rob2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT};
    VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT f_vd{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT};
    VkPhysicalDeviceDepthClipEnableFeaturesEXT f_dc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT};
    VkPhysicalDeviceDepthClipControlFeaturesEXT f_dcc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT};
    VkPhysicalDeviceProvokingVertexFeaturesEXT f_pv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT};
    VkPhysicalDeviceLineRasterizationFeaturesEXT f_lr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_EXT};
    VkPhysicalDeviceTransformFeedbackFeaturesEXT f_tf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT};
    VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT f_mut{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT};
    VkPhysicalDeviceConditionalRenderingFeaturesEXT f_cond{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT};
    VkPhysicalDeviceDepthBiasControlFeaturesEXT f_dbc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT};
    VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT f_fsi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT};
    VkPhysicalDeviceMeshShaderFeaturesEXT f_mesh{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT f_af{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
    VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT f_ai64{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT};
    VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR f_bary{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR};
    VkPhysicalDeviceFragmentShadingRateFeaturesKHR f_fsr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR};
    VkPhysicalDeviceMaintenance5FeaturesKHR f_m5{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR};
    VkPhysicalDeviceColorWriteEnableFeaturesEXT f_cwe{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT};
    VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT f_vi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT};
    VkPhysicalDeviceComputeShaderDerivativesFeaturesNV f_nvcsd{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_NV};
    VkPhysicalDeviceShaderSMBuiltinsFeaturesNV f_smbi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_FEATURES_NV};
    VkPhysicalDeviceExtendedDynamicState2FeaturesEXT f_eds2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT};
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT f_eds3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT};
#endif
#ifdef VK_EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_EXTENSION_NAME
    VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT f_drua{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT};
#endif
#ifdef VK_KHR_MAINTENANCE_6_EXTENSION_NAME
    VkPhysicalDeviceMaintenance6FeaturesKHR f_m6{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR};
#endif
    // VK_KHR_compute_shader_derivatives aliases VkPhysicalDeviceComputeShaderDerivativesFeaturesNV
    // (same sType = 1000201000 and identical binary layout); chain f_nvcsd at most once.
#ifdef VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME
    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR f_smr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR};
#endif
#ifdef VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME
    VkPhysicalDeviceShaderQuadControlFeaturesKHR f_sqc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR};
#endif
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
    VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR f_drlr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR};
#endif
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    VkPhysicalDeviceAccelerationStructureFeaturesKHR f_as{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR f_rtp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
#endif
#ifdef VK_EXT_PIPELINE_LIBRARY_GROUP_HANDLES_EXTENSION_NAME
    VkPhysicalDevicePipelineLibraryGroupHandlesFeaturesEXT f_plgh{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_LIBRARY_GROUP_HANDLES_FEATURES_EXT};
#endif
#ifdef VK_KHR_RAY_QUERY_EXTENSION_NAME
    VkPhysicalDeviceRayQueryFeaturesKHR f_rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
#endif
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
    VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR f_rtm1{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR};
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
    VkPhysicalDeviceOpacityMicromapFeaturesEXT f_omm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT};
#endif
#ifdef VK_EXT_descriptor_buffer
    VkPhysicalDeviceDescriptorBufferFeaturesEXT f_db{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT};
#endif

    void* f2_tail = nullptr;
    auto chain_f = [&](void* s) {
        reinterpret_cast<VkBaseOutStructure*>(s)->pNext = reinterpret_cast<VkBaseOutStructure*>(f2_tail);
        f2_tail = s;
    };
    if (GetPhysicalDeviceFeatures2) {
        chain_f(&f11); chain_f(&f12); chain_f(&f13);
        if (has_custom_border) chain_f(&f_cbc);
        if (avail_exts.count(VK_EXT_NON_SEAMLESS_CUBE_MAP_EXTENSION_NAME)) chain_f(&f_nscm);
        if (avail_exts.count(VK_EXT_BORDER_COLOR_SWIZZLE_EXTENSION_NAME)) chain_f(&f_bcs);
        if (has_min_lod) chain_f(&f_ml);
        if (has_sliced_3d) chain_f(&f_sl);
        if (avail_exts.count(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME)) chain_f(&f_rob2);
        if (has_vdiv) chain_f(&f_vd);
        if (has_dclip) chain_f(&f_dc);
        if (has_dcc) chain_f(&f_dcc);
        if (has_pvert) chain_f(&f_pv);
        if (has_line_rast) chain_f(&f_lr);
        if (avail_exts.count(VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME)) chain_f(&f_tf);
        if (has_mutable_ds) chain_f(&f_mut);
        if (has_cond_rend) chain_f(&f_cond);
        if (has_dbias_ctrl) chain_f(&f_dbc);
        if (avail_exts.count(VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME)) chain_f(&f_fsi);
        if (has_mesh) chain_f(&f_mesh);
        if (avail_exts.count(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME)) chain_f(&f_af);
        if (avail_exts.count(VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME)) chain_f(&f_ai64);
        if (avail_exts.count(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME)) chain_f(&f_bary);
        if (has_fsr) chain_f(&f_fsr);
        if (has_maint5) chain_f(&f_m5);
        if (has_cwe) chain_f(&f_cwe);
        if (has_vtx_in) chain_f(&f_vi);
        if (avail_exts.count(VK_NV_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME) ||
            avail_exts.count("VK_KHR_compute_shader_derivatives")) chain_f(&f_nvcsd);
        if (avail_exts.count(VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME)) chain_f(&f_smbi);
        if (avail_exts.count(VK_EXT_EXTENDED_DYNAMIC_STATE_2_EXTENSION_NAME)) chain_f(&f_eds2);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
        if (avail_exts.count(VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME)) chain_f(&f_eds3);
#endif
#ifdef VK_EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_EXTENSION_NAME
        if (avail_exts.count(VK_EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_EXTENSION_NAME)) chain_f(&f_drua);
#endif
#ifdef VK_KHR_MAINTENANCE_6_EXTENSION_NAME
        if (avail_exts.count(VK_KHR_MAINTENANCE_6_EXTENSION_NAME)) chain_f(&f_m6);
#endif
#ifdef VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME
        if (avail_exts.count(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME)) chain_f(&f_smr);
#endif
#ifdef VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME
        if (avail_exts.count(VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME)) chain_f(&f_sqc);
#endif
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
        if (has_dyn_rend_lr) chain_f(&f_drlr);
#endif
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        if (has_as) chain_f(&f_as);
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
        if (has_rt_pipe) chain_f(&f_rtp);
#endif
#ifdef VK_EXT_PIPELINE_LIBRARY_GROUP_HANDLES_EXTENSION_NAME
        if (avail_exts.count(VK_EXT_PIPELINE_LIBRARY_GROUP_HANDLES_EXTENSION_NAME)) chain_f(&f_plgh);
#endif
#ifdef VK_KHR_RAY_QUERY_EXTENSION_NAME
        if (has_ray_query) chain_f(&f_rq);
#endif
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
        if (has_rt_maint1) chain_f(&f_rtm1);
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
        if (has_omm) chain_f(&f_omm);
#endif
#ifdef VK_EXT_descriptor_buffer
        if (has_descriptor_buffer) chain_f(&f_db);
#endif
        f2.pNext = f2_tail;
        GetPhysicalDeviceFeatures2(pd, &f2);
        f11.protectedMemory = VK_FALSE;
        f12.bufferDeviceAddressMultiDevice = VK_FALSE;
        f13.privateData = VK_FALSE;
        has_bda           = (f12.bufferDeviceAddress == VK_TRUE);
        has_bda_cr        = (f12.bufferDeviceAddressCaptureReplay == VK_TRUE);
        has_host_qreset   = (f12.hostQueryReset == VK_TRUE);
        has_sync2         = (f13.synchronization2 == VK_TRUE);
        has_sample_rate_shading = (f2.features.sampleRateShading == VK_TRUE);
        has_uab           = (f12.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE ||
                             f12.descriptorBindingStorageBufferUpdateAfterBind == VK_TRUE ||
                             f12.descriptorBindingStorageImageUpdateAfterBind == VK_TRUE);
        has_null_desc     = avail_exts.count(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME) && (f_rob2.nullDescriptor == VK_TRUE);
        has_mutable_ds    = has_mutable_ds && (f_mut.mutableDescriptorType == VK_TRUE);
        has_maint5        = has_maint5 && (f_m5.maintenance5 == VK_TRUE);
        has_cond_rend     = has_cond_rend && (f_cond.conditionalRendering == VK_TRUE);
        has_dbias_ctrl    = has_dbias_ctrl && (f_dbc.depthBiasControl == VK_TRUE);
        has_fsr           = has_fsr && (f_fsr.pipelineFragmentShadingRate == VK_TRUE);
        has_mesh          = has_mesh && (f_mesh.meshShader == VK_TRUE);
        has_cwe           = has_cwe && (f_cwe.colorWriteEnable == VK_TRUE);
        has_vtx_in        = has_vtx_in && (f_vi.vertexInputDynamicState == VK_TRUE);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
        has_eds3_samples  = avail_exts.count(VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME) && (f_eds3.extendedDynamicState3RasterizationSamples == VK_TRUE);
#endif
        has_custom_border = has_custom_border && (f_cbc.customBorderColors == VK_TRUE);
        has_min_lod       = has_min_lod && (f_ml.minLod == VK_TRUE);
        has_sliced_3d     = has_sliced_3d && (f_sl.imageSlicedViewOf3D == VK_TRUE);
        has_vdiv          = has_vdiv && (f_vd.vertexAttributeInstanceRateDivisor == VK_TRUE);
        has_dclip         = has_dclip && (f_dc.depthClipEnable == VK_TRUE);
        has_dcc           = has_dcc && (f_dcc.depthClipControl == VK_TRUE);
        has_pvert         = has_pvert && (f_pv.provokingVertexLast == VK_TRUE);
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
        has_dyn_rend_lr   = has_dyn_rend_lr && (f_drlr.dynamicRenderingLocalRead == VK_TRUE);
#endif
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        has_as            = has_as && (f_as.accelerationStructure == VK_TRUE);
        has_as_cr         = has_as && (f_as.accelerationStructureCaptureReplay == VK_TRUE);
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
        has_rt_pipe       = has_rt_pipe && (f_rtp.rayTracingPipeline == VK_TRUE);
#endif
#ifdef VK_KHR_RAY_QUERY_EXTENSION_NAME
        has_ray_query     = has_ray_query && (f_rq.rayQuery == VK_TRUE);
#endif
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
        has_rt_maint1     = has_rt_maint1 && (f_rtm1.rayTracingMaintenance1 == VK_TRUE);
        has_rt_trace_ind2 = has_rt_maint1 && (f_rtm1.rayTracingPipelineTraceRaysIndirect2 == VK_TRUE);
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
        has_omm           = has_omm && (f_omm.micromap == VK_TRUE);
#endif
#ifdef VK_EXT_descriptor_buffer
        has_descriptor_buffer = has_descriptor_buffer && (f_db.descriptorBuffer == VK_TRUE);
        if (has_descriptor_buffer && GetPhysicalDeviceProperties2) {
            db_props = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT};
            VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &db_props};
            GetPhysicalDeviceProperties2(pd, &p2);
        }
#endif
    }

    float prios[5] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qf_idx, num_hw_queues, prios};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, GetPhysicalDeviceFeatures2 ? (void*)&f2 : nullptr, 0,
        1, &qci, 0, nullptr, (uint32_t)en_exts.size(), en_exts.empty() ? nullptr : en_exts.data(), nullptr};
    VkResult dr = CreateDevice(pd, &dci, nullptr, &dev);
    if (dr != VK_SUCCESS) {
        std::fprintf(stderr, "[replay] CreateDevice failed (r=%d, exts=%zu), retrying core+DX12 subset...\n", (int)dr, en_exts.size());
        std::vector<const char*> core_exts;
        const char* req_exts[] = {
            VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME, VK_EXT_ROBUSTNESS_2_EXTENSION_NAME,
            VK_EXT_MUTABLE_DESCRIPTOR_TYPE_EXTENSION_NAME, VK_KHR_MAINTENANCE_5_EXTENSION_NAME,
            VK_EXT_MESH_SHADER_EXTENSION_NAME, VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME,
            VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME, VK_EXT_DEPTH_BIAS_CONTROL_EXTENSION_NAME,
            VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME, VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME,
            VK_EXT_NON_SEAMLESS_CUBE_MAP_EXTENSION_NAME, VK_EXT_BORDER_COLOR_SWIZZLE_EXTENSION_NAME,
            VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME,
            VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME, VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME,
        };
        for (const char* e : req_exts) if (avail_exts.count(e)) core_exts.push_back(e);
        f2_tail = nullptr;
        chain_f(&f11); chain_f(&f12); chain_f(&f13);
        if (avail_exts.count(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME)) chain_f(&f_rob2);
        if (has_mutable_ds) chain_f(&f_mut);
        if (has_maint5) chain_f(&f_m5);
        if (has_mesh) chain_f(&f_mesh);
        if (has_fsr) chain_f(&f_fsr);
        if (has_cond_rend) chain_f(&f_cond);
        if (has_dbias_ctrl) chain_f(&f_dbc);
        if (has_custom_border) chain_f(&f_cbc);
        if (avail_exts.count(VK_EXT_NON_SEAMLESS_CUBE_MAP_EXTENSION_NAME)) chain_f(&f_nscm);
        if (avail_exts.count(VK_EXT_BORDER_COLOR_SWIZZLE_EXTENSION_NAME)) chain_f(&f_bcs);
        if (avail_exts.count(VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME)) chain_f(&f_fsi);
        if (avail_exts.count(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME)) chain_f(&f_af);
        if (avail_exts.count(VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME)) chain_f(&f_ai64);
        if (avail_exts.count(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME)) chain_f(&f_bary);
        f2.pNext = f2_tail;
        VkDeviceCreateInfo dci2{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0,
            1, &qci, 0, nullptr, (uint32_t)core_exts.size(), core_exts.empty() ? nullptr : core_exts.data(), nullptr};
        dr = CreateDevice(pd, &dci2, nullptr, &dev);
        if (dr != VK_SUCCESS) {
            std::fprintf(stderr, "[replay] CreateDevice core+DX12 failed (r=%d), retrying minimal device...\n", (int)dr);
            VkDeviceCreateInfo dci_min{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci, 0, nullptr, 0, nullptr, nullptr};
            if (CreateDevice(pd, &dci_min, nullptr, &dev) != VK_SUCCESS) return false;
            has_bda = false; has_bda_cr = false; has_sync2 = false; has_mutable_ds = false; has_null_desc = false;
        }
    }
    active_icd_path = icd_path;
    active_trace_dir = calllog_dir;
    active_device_name = gpu_name;
    std::printf("[smrast_replay] Device ready: gpu[%u]='%s' qf=%u exts=%zu bda=%d bda_cr=%d mut_ds=%d null_desc=%d mesh=%d fsr=%d m5=%d rt(as=%d cr=%d rq=%d rtp=%d omm=%d)\n",
                sel_pd, gpu_name.c_str(), qf_idx, en_exts.size(),
                (int)has_bda, (int)has_bda_cr, (int)has_mutable_ds, (int)has_null_desc, (int)has_mesh, (int)has_fsr, (int)has_maint5,
                (int)has_as, (int)has_as_cr, (int)has_ray_query, (int)has_rt_pipe, (int)has_omm);
    std::fflush(stdout);

#define LOAD_D(n) n = (PFN_vk##n)gdpa(dev, "vk" #n)
    LOAD_D(DestroyDevice); LOAD_D(GetDeviceQueue); LOAD_D(QueueSubmit); LOAD_D(QueueSubmit2); LOAD_D(QueueBindSparse); LOAD_D(QueueWaitIdle); LOAD_D(DeviceWaitIdle);
    if (!QueueSubmit2) QueueSubmit2 = (PFN_vkQueueSubmit2)gdpa(dev, "vkQueueSubmit2KHR");
    LOAD_D(CreateFence); LOAD_D(DestroyFence); LOAD_D(WaitForFences); LOAD_D(ResetFences); LOAD_D(GetFenceStatus);
    LOAD_D(CreateSemaphore); LOAD_D(DestroySemaphore); LOAD_D(SignalSemaphore); LOAD_D(WaitSemaphores); LOAD_D(GetSemaphoreCounterValue);
    if (!SignalSemaphore) SignalSemaphore = (PFN_vkSignalSemaphore)gdpa(dev, "vkSignalSemaphoreKHR");
    if (!WaitSemaphores) WaitSemaphores = (PFN_vkWaitSemaphores)gdpa(dev, "vkWaitSemaphoresKHR");
    if (!GetSemaphoreCounterValue) GetSemaphoreCounterValue = (PFN_vkGetSemaphoreCounterValue)gdpa(dev, "vkGetSemaphoreCounterValueKHR");
    LOAD_D(CreateCommandPool); LOAD_D(DestroyCommandPool); LOAD_D(ResetCommandPool); LOAD_D(AllocateCommandBuffers);
    LOAD_D(ResetCommandBuffer); LOAD_D(BeginCommandBuffer); LOAD_D(EndCommandBuffer);
    LOAD_D(AllocateMemory); LOAD_D(FreeMemory); LOAD_D(MapMemory); LOAD_D(UnmapMemory);
    LOAD_D(FlushMappedMemoryRanges); LOAD_D(InvalidateMappedMemoryRanges);
    LOAD_D(CreateBuffer); LOAD_D(DestroyBuffer);
    LOAD_D(BindBufferMemory); LOAD_D(GetBufferMemoryRequirements); LOAD_D(GetBufferDeviceAddress);
    if (!GetBufferDeviceAddress) GetBufferDeviceAddress = (PFN_vkGetBufferDeviceAddress)gdpa(dev, "vkGetBufferDeviceAddressKHR");
    LOAD_D(CreateImage); LOAD_D(DestroyImage); LOAD_D(BindImageMemory); LOAD_D(GetImageMemoryRequirements);
    LOAD_D(CreateImageView); LOAD_D(DestroyImageView);
    LOAD_D(CreateBufferView); LOAD_D(DestroyBufferView);
    LOAD_D(CreateSampler); LOAD_D(DestroySampler);
    LOAD_D(CreateShaderModule); LOAD_D(DestroyShaderModule);
    LOAD_D(CreateDescriptorSetLayout); LOAD_D(DestroyDescriptorSetLayout);
    LOAD_D(CreatePipelineLayout); LOAD_D(DestroyPipelineLayout);
    LOAD_D(CreateRenderPass); LOAD_D(DestroyRenderPass);
    LOAD_D(CreateFramebuffer); LOAD_D(DestroyFramebuffer);
    LOAD_D(CreateGraphicsPipelines); LOAD_D(CreateComputePipelines); LOAD_D(DestroyPipeline);
    LOAD_D(CreatePipelineCache); LOAD_D(DestroyPipelineCache); LOAD_D(GetPipelineCacheData); LOAD_D(MergePipelineCaches);
    LOAD_D(CreateDescriptorPool); LOAD_D(DestroyDescriptorPool); LOAD_D(AllocateDescriptorSets); LOAD_D(UpdateDescriptorSets);
    LOAD_D(CmdBindPipeline); LOAD_D(CmdBindDescriptorSets); LOAD_D(CmdPushConstants);
    LOAD_D(CmdPushDescriptorSetKHR); LOAD_D(CmdBindVertexBuffers2);
    LOAD_D(CmdSetViewport); LOAD_D(CmdSetScissor); LOAD_D(CmdSetLineWidth);
    LOAD_D(CmdSetViewportWithCount);
    if (!CmdSetViewportWithCount) CmdSetViewportWithCount = (PFN_vkCmdSetViewportWithCount)gdpa(dev, "vkCmdSetViewportWithCountEXT");
    LOAD_D(CmdSetScissorWithCount);
    if (!CmdSetScissorWithCount) CmdSetScissorWithCount = (PFN_vkCmdSetScissorWithCount)gdpa(dev, "vkCmdSetScissorWithCountEXT");
    LOAD_D(CmdSetLineStippleEXT);
    if (!CmdSetLineStippleEXT) CmdSetLineStippleEXT = (PFN_vkCmdSetLineStippleEXT)gdpa(dev, "vkCmdSetLineStippleKHR");
    LOAD_D(CmdSetDepthBias); LOAD_D(CmdSetDepthBias2EXT); LOAD_D(CmdSetBlendConstants); LOAD_D(CmdSetDepthBounds);
    LOAD_D(CmdSetStencilCompareMask); LOAD_D(CmdSetStencilWriteMask); LOAD_D(CmdSetStencilReference);
    LOAD_D(CmdBindVertexBuffers); LOAD_D(CmdBindIndexBuffer);
    LOAD_D(CmdDraw); LOAD_D(CmdDrawIndexed); LOAD_D(CmdDrawIndirect); LOAD_D(CmdDrawIndexedIndirect);
    LOAD_D(CmdDrawIndirectCount);
    if (!CmdDrawIndirectCount) CmdDrawIndirectCount = (PFN_vkCmdDrawIndirectCount)gdpa(dev, "vkCmdDrawIndirectCountKHR");
    LOAD_D(CmdDrawIndexedIndirectCount);
    if (!CmdDrawIndexedIndirectCount) CmdDrawIndexedIndirectCount = (PFN_vkCmdDrawIndexedIndirectCount)gdpa(dev, "vkCmdDrawIndexedIndirectCountKHR");
    LOAD_D(CmdDrawMeshTasksEXT); LOAD_D(CmdDrawMeshTasksIndirectEXT); LOAD_D(CmdDrawMeshTasksIndirectCountEXT);
#ifdef VK_EXT_descriptor_buffer
    LOAD_D(GetDescriptorSetLayoutSizeEXT); LOAD_D(GetDescriptorSetLayoutBindingOffsetEXT);
    LOAD_D(GetDescriptorEXT); LOAD_D(CmdBindDescriptorBuffersEXT);
    LOAD_D(CmdSetDescriptorBufferOffsetsEXT); LOAD_D(CmdBindDescriptorBufferEmbeddedSamplersEXT);
#endif
    LOAD_D(CmdBeginConditionalRenderingEXT); LOAD_D(CmdEndConditionalRenderingEXT);
    LOAD_D(CmdDispatch); LOAD_D(CmdDispatchIndirect);
    LOAD_D(CmdBeginRenderPass); LOAD_D(CmdEndRenderPass); LOAD_D(CmdNextSubpass);
    LOAD_D(CmdBeginRendering); LOAD_D(CmdEndRendering);
    if (!CmdBeginRendering) CmdBeginRendering = (PFN_vkCmdBeginRendering)gdpa(dev, "vkCmdBeginRenderingKHR");
    if (!CmdEndRendering) CmdEndRendering = (PFN_vkCmdEndRendering)gdpa(dev, "vkCmdEndRenderingKHR");
    LOAD_D(CmdPipelineBarrier); LOAD_D(CmdPipelineBarrier2);
    if (!CmdPipelineBarrier2) CmdPipelineBarrier2 = (PFN_vkCmdPipelineBarrier2)gdpa(dev, "vkCmdPipelineBarrier2KHR");
    LOAD_D(CmdCopyBuffer); LOAD_D(CmdCopyBufferToImage);
    LOAD_D(CmdCopyImage); LOAD_D(CmdResolveImage);
    LOAD_D(CmdCopyImageToBuffer); LOAD_D(CmdFillBuffer); LOAD_D(CmdUpdateBuffer);
    LOAD_D(CmdClearAttachments); LOAD_D(CmdClearColorImage); LOAD_D(CmdClearDepthStencilImage);
    LOAD_D(CmdBlitImage);
    LOAD_D(CmdSetCullMode); LOAD_D(CmdSetFrontFace); LOAD_D(CmdSetPrimitiveTopology);
    LOAD_D(CmdSetDepthTestEnable); LOAD_D(CmdSetDepthWriteEnable); LOAD_D(CmdSetDepthCompareOp);
    LOAD_D(CmdSetDepthBoundsTestEnable); LOAD_D(CmdSetStencilTestEnable); LOAD_D(CmdSetStencilOp);
    LOAD_D(CmdSetDepthBiasEnable); LOAD_D(CmdSetRasterizerDiscardEnable); LOAD_D(CmdSetPrimitiveRestartEnable);
    LOAD_D(CmdSetFragmentShadingRateKHR);
    LOAD_D(CmdSetColorWriteEnableEXT);
    LOAD_D(CmdSetDiscardRectangleEXT); LOAD_D(CmdSetDiscardRectangleEnableEXT); LOAD_D(CmdSetDiscardRectangleModeEXT);
    LOAD_D(CmdSetVertexInputEXT);
    LOAD_D(CmdSetSampleLocationsEXT); LOAD_D(CmdSetSampleLocationsEnableEXT);
    LOAD_D(CmdSetPatchControlPointsEXT);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
    LOAD_D(CmdSetRasterizationSamplesEXT);
#endif
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
    LOAD_D(CmdSetRenderingAttachmentLocationsKHR);
    if (!CmdSetRenderingAttachmentLocationsKHR)
        CmdSetRenderingAttachmentLocationsKHR = (PFN_vkCmdSetRenderingAttachmentLocationsKHR)gdpa(dev, "vkCmdSetRenderingAttachmentLocations");
    LOAD_D(CmdSetRenderingInputAttachmentIndicesKHR);
    if (!CmdSetRenderingInputAttachmentIndicesKHR)
        CmdSetRenderingInputAttachmentIndicesKHR = (PFN_vkCmdSetRenderingInputAttachmentIndicesKHR)gdpa(dev, "vkCmdSetRenderingInputAttachmentIndices");
#endif
    LOAD_D(CreateQueryPool); LOAD_D(DestroyQueryPool); LOAD_D(ResetQueryPool); LOAD_D(GetQueryPoolResults);
    if (!ResetQueryPool) ResetQueryPool = (PFN_vkResetQueryPool)gdpa(dev, "vkResetQueryPoolEXT");
    LOAD_D(CmdResetQueryPool); LOAD_D(CmdBeginQuery); LOAD_D(CmdEndQuery);
    LOAD_D(CmdBeginQueryIndexedEXT); LOAD_D(CmdEndQueryIndexedEXT);
    LOAD_D(CmdCopyQueryPoolResults); LOAD_D(CmdWriteTimestamp); LOAD_D(CmdWriteTimestamp2);
    if (!CmdWriteTimestamp2) CmdWriteTimestamp2 = (PFN_vkCmdWriteTimestamp2)gdpa(dev, "vkCmdWriteTimestamp2KHR");
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    LOAD_D(CreateAccelerationStructureKHR); LOAD_D(DestroyAccelerationStructureKHR);
    LOAD_D(GetAccelerationStructureDeviceAddressKHR); LOAD_D(GetAccelerationStructureBuildSizesKHR);
    LOAD_D(CmdBuildAccelerationStructuresKHR); LOAD_D(CmdBuildAccelerationStructuresIndirectKHR);
    LOAD_D(CmdCopyAccelerationStructureKHR); LOAD_D(CmdWriteAccelerationStructuresPropertiesKHR);
    LOAD_D(CmdCopyAccelerationStructureToMemoryKHR); LOAD_D(CmdCopyMemoryToAccelerationStructureKHR);
    LOAD_D(GetDeviceAccelerationStructureCompatibilityKHR);
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
    LOAD_D(CreateRayTracingPipelinesKHR); LOAD_D(GetRayTracingShaderGroupHandlesKHR);
    LOAD_D(CmdTraceRaysKHR); LOAD_D(CmdTraceRaysIndirectKHR);
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
    LOAD_D(CmdTraceRaysIndirect2KHR);
#endif
    LOAD_D(CmdSetRayTracingPipelineStackSizeKHR);
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
    LOAD_D(CreateMicromapEXT); LOAD_D(DestroyMicromapEXT); LOAD_D(CmdBuildMicromapsEXT);
#endif
#ifdef VK_EXT_DEBUG_UTILS_EXTENSION_NAME
    LOAD_D(CmdBeginDebugUtilsLabelEXT); LOAD_D(CmdEndDebugUtilsLabelEXT);
    if (!CmdBeginDebugUtilsLabelEXT && gipa && inst) {
        CmdBeginDebugUtilsLabelEXT = (PFN_vkCmdBeginDebugUtilsLabelEXT)gipa(inst, "vkCmdBeginDebugUtilsLabelEXT");
    }
    if (!CmdEndDebugUtilsLabelEXT && gipa && inst) {
        CmdEndDebugUtilsLabelEXT = (PFN_vkCmdEndDebugUtilsLabelEXT)gipa(inst, "vkCmdEndDebugUtilsLabelEXT");
    }
#endif
#undef LOAD_D

    // P0-06 / VUID-03866: Never invoke Synchronization2 functions unless the device feature was enabled!
    if (!has_sync2) {
        QueueSubmit2 = nullptr;
        CmdPipelineBarrier2 = nullptr;
        CmdWriteTimestamp2 = nullptr;
    }
    for (uint32_t qi = 0; qi < 4u; ++qi) {
        GetDeviceQueue(dev, qf_idx, qi % num_hw_queues, &q_slots[qi]);
    }
    if (num_hw_queues >= 5u && !caps.is_sw_icd) {
        GetDeviceQueue(dev, qf_idx, 4u, &q_readback);
        has_dedicated_rb_queue = (q_readback != VK_NULL_HANDLE && q_readback != q_slots[3]);
    } else {
        q_readback = q_slots[3];
        has_dedicated_rb_queue = false;
    }
    q = q_slots[0];
    {
        smrast::common::VkMicroProbeFns mpfn{};
        mpfn.CreateCommandPool = CreateCommandPool; mpfn.DestroyCommandPool = DestroyCommandPool;
        mpfn.AllocateCommandBuffers = AllocateCommandBuffers; mpfn.BeginCommandBuffer = BeginCommandBuffer;
        mpfn.EndCommandBuffer = EndCommandBuffer; mpfn.ResetCommandBuffer = ResetCommandBuffer;
        mpfn.CreateFence = CreateFence; mpfn.DestroyFence = DestroyFence;
        mpfn.WaitForFences = WaitForFences; mpfn.ResetFences = ResetFences;
        mpfn.CreateBuffer = CreateBuffer; mpfn.DestroyBuffer = DestroyBuffer;
        mpfn.GetBufferMemoryRequirements = GetBufferMemoryRequirements;
        mpfn.AllocateMemory = AllocateMemory; mpfn.FreeMemory = FreeMemory;
        mpfn.BindBufferMemory = BindBufferMemory; mpfn.MapMemory = MapMemory; mpfn.UnmapMemory = UnmapMemory;
        mpfn.CmdCopyBuffer = CmdCopyBuffer; mpfn.CmdPipelineBarrier = CmdPipelineBarrier; mpfn.QueueSubmit = QueueSubmit; mpfn.QueueSubmit2 = QueueSubmit2;
        mpfn.CreateQueryPool = CreateQueryPool; mpfn.DestroyQueryPool = DestroyQueryPool;
        mpfn.CmdResetQueryPool = CmdResetQueryPool; mpfn.CmdWriteTimestamp = CmdWriteTimestamp;
        mpfn.GetQueryPoolResults = GetQueryPoolResults;
        mpfn.CreateShaderModule = CreateShaderModule; mpfn.DestroyShaderModule = DestroyShaderModule;
        mpfn.CreatePipelineLayout = CreatePipelineLayout; mpfn.DestroyPipelineLayout = DestroyPipelineLayout;
        mpfn.CreateComputePipelines = CreateComputePipelines; mpfn.DestroyPipeline = DestroyPipeline;
        mpfn.CreateDescriptorSetLayout = CreateDescriptorSetLayout; mpfn.DestroyDescriptorSetLayout = DestroyDescriptorSetLayout;
        mpfn.CreateDescriptorPool = CreateDescriptorPool; mpfn.DestroyDescriptorPool = DestroyDescriptorPool;
        mpfn.AllocateDescriptorSets = AllocateDescriptorSets; mpfn.UpdateDescriptorSets = UpdateDescriptorSets;
        mpfn.CmdBindPipeline = CmdBindPipeline; mpfn.CmdBindDescriptorSets = CmdBindDescriptorSets;
        mpfn.CmdPushConstants = CmdPushConstants; mpfn.CmdDispatch = CmdDispatch;
        caps.micro_probe = smrast::common::run_or_load_vk_micro_probe(
            mpfn, dev, q, qf_idx, mem_props, caps, device_uuid_hex, driver_version_str,
            timestamp_period_ns, timestamp_valid_bits);
    }
    refresh_memory_budget();
    baseline_vram_usage_bytes = caps.vram_usage_bytes;
    peak_vram_used_bytes = caps.vram_usage_bytes;
    peak_vram_delta_bytes = 0ull;
    std::printf("[smrast_replay] Caps: icd=%s drv=%s cc=%u.%u sm=%u vram=%lluMiB budget=%d(%llu/%lluMiB) bar1=%lluMiB uma=%d pcie=g%ux%u host_cpu=%u/%u(cg_v%u) host_ram=%llu/%lluMiB\n",
                caps.is_sw_icd ? "sw" : "hw",
                driver_version_str.c_str(),
                caps.cc_major,
                caps.cc_minor,
                caps.sm_count,
                static_cast<unsigned long long>(caps.vram_total_bytes >> 20),
                caps.has_memory_budget ? 1 : 0,
                static_cast<unsigned long long>(caps.vram_usage_bytes >> 20),
                static_cast<unsigned long long>(caps.vram_budget_bytes >> 20),
                static_cast<unsigned long long>(caps.bar1_bytes >> 20),
                caps.is_uma ? 1 : 0,
                caps.pcie_gen,
                caps.pcie_width,
                host_quota.effective_cpus,
                host_quota.hw_cpus,
                static_cast<unsigned>(host_quota.cgroup_version),
                static_cast<unsigned long long>(host_quota.effective_ram_bytes >> 20),
                static_cast<unsigned long long>(host_quota.host_ram_bytes >> 20));
    if (caps.micro_probe.valid) {
        std::printf("[smrast_replay] MicroProbe (%s, %.2fms): vram=%.1fGB/s(ce=%.1f,cs=%.1f) pcie_d2h=%.1fGB/s ratio=%.1fx cached_rd=%.2fGB/s wc_rd=%.3fGB/s empty_sub=%.1fus jit=%.2fms\n",
                    caps.micro_probe.from_cache ? "cached" : "live",
                    caps.micro_probe.probe_wall_ms,
                    caps.micro_probe.vram_bw_gbps,
                    caps.micro_probe.vram_ce_bw_gbps,
                    caps.micro_probe.vram_cs_bw_gbps,
                    caps.micro_probe.pcie_d2h_bw_gbps,
                    caps.micro_probe.vram_to_pcie_ratio,
                    caps.micro_probe.host_cached_read_gbps,
                    caps.micro_probe.host_wc_read_gbps,
                    caps.micro_probe.empty_submit_us,
                    caps.micro_probe.spirv_jit_ms);
        if (caps.micro_probe.spirv_jit_ms > 50.0) {
            std::fprintf(stderr, "[smrast_replay] Warning: slow SPIR-V JIT detected (%.1f ms > 50 ms; recommend --pcache)\n",
                         caps.micro_probe.spirv_jit_ms);
        }
    }
    std::fflush(stdout);
    return true;
}

void VkDeviceCtx::refresh_memory_budget() {
    if (!pd) return;
    smrast::common::VkCapsProbeFns pfn{};
    pfn.GetPhysicalDeviceMemoryProperties = GetPhysicalDeviceMemoryProperties;
    pfn.GetPhysicalDeviceMemoryProperties2 = GetPhysicalDeviceMemoryProperties2;
    smrast::common::refresh_vk_memory_budget(pfn, pd, caps);
    has_memory_budget = caps.has_memory_budget;
    if (caps.has_memory_budget) {
        if (caps.vram_usage_bytes > peak_vram_used_bytes) peak_vram_used_bytes = caps.vram_usage_bytes;
        const uint64_t delta = (caps.vram_usage_bytes > baseline_vram_usage_bytes)
            ? (caps.vram_usage_bytes - baseline_vram_usage_bytes) : 0ull;
        if (delta > peak_vram_delta_bytes) peak_vram_delta_bytes = delta;
    }
}

} // namespace smrast::replay
