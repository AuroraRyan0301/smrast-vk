#pragma once
// vk_caps_probe.h — Shared Vulkan physical-device capability probe used by both ICD and Replay.
// Header-only to avoid circular dependencies between libsmrast_replay and ICD internals.

#include "smrast_caps.h"
#include "smrast/common/host_quota.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>
#ifdef __linux__
#include <dlfcn.h>
#endif

namespace smrast::common {

struct VkCapsProbeFns {
    PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2 = nullptr;
    PFN_vkGetPhysicalDeviceFeatures GetPhysicalDeviceFeatures = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 GetPhysicalDeviceFeatures2 = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties2 GetPhysicalDeviceMemoryProperties2 = nullptr;
};

// Lightweight UUID/PCI-matched CUDA compute-capability query (NO cuCtxCreate, NO VRAM alloc).
// Keeps src/smrast_hopper_*.cpp untouched while populating cc_major/cc_minor (and sm_count fallback).
inline void probe_cuda_compute_capability(SmDeviceCapabilities& caps) {
#ifdef __linux__
    if (caps.vendor_id != 0x10DEu || caps.cc_major > 0u) return;
    if (const char* e = std::getenv("SMRAST_NO_CUDA_PROBE"); e && *e && std::atoi(e) != 0) return;
    static void* s_cuda = nullptr;
    static std::once_flag s_once;
    std::call_once(s_once, []() {
        s_cuda = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
        if (!s_cuda) s_cuda = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
    });
    if (!s_cuda) return;
    using PfnCuInit = int (*)(unsigned int);
    using PfnCuDeviceGetCount = int (*)(int*);
    using PfnCuDeviceGet = int (*)(int*, int);
    using PfnCuDeviceGetAttr = int (*)(int*, int, int);
    using PfnCuDeviceGetUuid = int (*)(unsigned char[16], int);
    auto pInit = reinterpret_cast<PfnCuInit>(dlsym(s_cuda, "cuInit"));
    auto pCnt = reinterpret_cast<PfnCuDeviceGetCount>(dlsym(s_cuda, "cuDeviceGetCount"));
    auto pGet = reinterpret_cast<PfnCuDeviceGet>(dlsym(s_cuda, "cuDeviceGet"));
    auto pAttr = reinterpret_cast<PfnCuDeviceGetAttr>(dlsym(s_cuda, "cuDeviceGetAttribute"));
    auto pUuid = reinterpret_cast<PfnCuDeviceGetUuid>(dlsym(s_cuda, "cuDeviceGetUuid_v2"));
    if (!pUuid) pUuid = reinterpret_cast<PfnCuDeviceGetUuid>(dlsym(s_cuda, "cuDeviceGetUuid"));
    if (!pInit || !pCnt || !pGet || !pAttr) return;
    if (pInit(0u) != 0) return;
    int cnt = 0;
    if (pCnt(&cnt) != 0 || cnt <= 0) return;
    int matched = -1;
    for (int i = 0; i < cnt; ++i) {
        int dev = 0;
        if (pGet(&dev, i) != 0) continue;
        if (caps.has_device_uuid && pUuid) {
            unsigned char u[16]{};
            if (pUuid(u, dev) == 0 && std::memcmp(u, caps.device_uuid, 16u) == 0) {
                matched = dev;
                break;
            }
        } else if (caps.has_pci_bus_info) {
            int dom = -1, bus = -1, dnum = -1;
            if (pAttr(&bus, 33 /* PCI_BUS_ID */, dev) == 0 &&
                pAttr(&dnum, 34 /* PCI_DEVICE_ID */, dev) == 0) {
                (void)pAttr(&dom, 50 /* PCI_DOMAIN_ID */, dev);
                if ((dom < 0 || static_cast<uint32_t>(dom) == caps.pci_domain) &&
                    static_cast<uint32_t>(bus) == caps.pci_bus &&
                    static_cast<uint32_t>(dnum) == caps.pci_device) {
                    matched = dev;
                    break;
                }
            }
        }
    }
    if (matched < 0 && cnt == 1 && !caps.has_device_uuid && !caps.has_pci_bus_info) {
        int dev = 0;
        if (pGet(&dev, 0) == 0) matched = dev;
    }
    if (matched < 0) return;
    int maj = 0, minr = 0, sms = 0;
    if (pAttr(&maj, 75 /* COMPUTE_CAPABILITY_MAJOR */, matched) == 0 && maj > 0) {
        caps.cc_major = static_cast<uint32_t>(maj);
        if (pAttr(&minr, 76 /* COMPUTE_CAPABILITY_MINOR */, matched) == 0 && minr >= 0) {
            caps.cc_minor = static_cast<uint32_t>(minr);
        }
    }
    if (caps.sm_count == 0u && pAttr(&sms, 16 /* MULTIPROCESSOR_COUNT */, matched) == 0 && sms > 0) {
        caps.sm_count = static_cast<uint32_t>(sms);
    }
    int smem_optin = 0, l2_bytes = 0;
    if (pAttr(&smem_optin, 97 /* MAX_SHARED_MEMORY_PER_BLOCK_OPTIN */, matched) == 0 && smem_optin > 0) {
        caps.max_smem_optin = static_cast<uint32_t>(smem_optin);
    }
    if (pAttr(&l2_bytes, 38 /* L2_CACHE_SIZE */, matched) == 0 && l2_bytes > 0) {
        caps.l2_cache_bytes = static_cast<uint32_t>(l2_bytes);
    }
#else
    (void)caps;
#endif
}

inline void probe_pcie_link_sysfs(SmDeviceCapabilities& caps) {
#ifdef __linux__
    if (!caps.has_pci_bus_info) return;
    char base[128];
    std::snprintf(base, sizeof(base), "/sys/bus/pci/devices/%04x:%02x:%02x.%u",
                  caps.pci_domain, caps.pci_bus, caps.pci_device, caps.pci_function);
    std::string speed_s;
    if (hq_read_file(std::string(base) + "/current_link_speed", speed_s)) {
        caps.pcie_link_mtps = parse_pcie_link_speed_mtps(speed_s, &caps.pcie_gen);
    }
    std::string width_s;
    if (hq_read_file(std::string(base) + "/current_link_width", width_s)) {
        const std::string wt = hq_trim(width_s);
        char* endp = nullptr;
        const unsigned long w = std::strtoul(wt.c_str(), &endp, 10);
        if (endp && *endp == '\0' && w > 0ul && w <= 64ul) {
            caps.pcie_width = static_cast<uint32_t>(w);
        }
    }
#else
    (void)caps;
#endif
}

inline void populate_vk_memory_caps(SmDeviceCapabilities& caps,
                                    const VkPhysicalDeviceMemoryProperties& mp,
                                    const uint64_t* heap_budget,
                                    const uint64_t* heap_usage,
                                    bool has_budget) {
    bool seen_dl = false;
    bool all_dl_hv = true;
    uint32_t bar1_heap_mask = 0u;
    for (uint32_t i = 0u; i < mp.memoryTypeCount && i < VK_MAX_MEMORY_TYPES; ++i) {
        const VkMemoryPropertyFlags pf = mp.memoryTypes[i].propertyFlags;
        if ((pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u) {
            seen_dl = true;
            if ((pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u) {
                const uint32_t hi = mp.memoryTypes[i].heapIndex;
                if (hi < VK_MAX_MEMORY_HEAPS) bar1_heap_mask |= (1u << hi);
            } else {
                all_dl_hv = false;
            }
        }
    }
    caps.is_uma = seen_dl && all_dl_hv;
    caps.has_memory_budget = has_budget;
    caps.vram_total_bytes = 0ull;
    caps.vram_budget_bytes = 0ull;
    caps.vram_usage_bytes = 0ull;
    caps.bar1_bytes = 0ull;
    for (uint32_t h = 0u; h < mp.memoryHeapCount && h < VK_MAX_MEMORY_HEAPS; ++h) {
        if ((mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0u) {
            caps.vram_total_bytes += mp.memoryHeaps[h].size;
            if (has_budget && heap_budget && heap_usage) {
                caps.vram_budget_bytes += heap_budget[h];
                caps.vram_usage_bytes += heap_usage[h];
            }
        }
        if ((bar1_heap_mask & (1u << h)) != 0u) {
            caps.bar1_bytes += mp.memoryHeaps[h].size;
        }
    }
}

inline void refresh_vk_memory_budget(const VkCapsProbeFns& fn,
                                     VkPhysicalDevice pd,
                                     SmDeviceCapabilities& caps) {
#ifdef VK_EXT_MEMORY_BUDGET_EXTENSION_NAME
    if (fn.GetPhysicalDeviceMemoryProperties2 &&
        caps.supports_extension(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT mb{};
        mb.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
        VkPhysicalDeviceMemoryProperties2 mp2{};
        mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        mp2.pNext = &mb;
        fn.GetPhysicalDeviceMemoryProperties2(pd, &mp2);
        populate_vk_memory_caps(caps, mp2.memoryProperties, mb.heapBudget, mb.heapUsage, true);
        return;
    }
#endif
    if (fn.GetPhysicalDeviceMemoryProperties) {
        VkPhysicalDeviceMemoryProperties mp{};
        fn.GetPhysicalDeviceMemoryProperties(pd, &mp);
        populate_vk_memory_caps(caps, mp, nullptr, nullptr, false);
    }
}

inline SmDeviceCapabilities probe_vk_physical_device(
    const VkCapsProbeFns& fn,
    VkPhysicalDevice pd,
    const VkPhysicalDeviceProperties& base_props,
    int32_t forced_compute_qf = -1,
    const std::string& icd_hint = "") {
    SmDeviceCapabilities caps{};
    caps.vendor_id = base_props.vendorID;
    caps.device_id = base_props.deviceID;
    caps.api_version = base_props.apiVersion;
    caps.driver_version = base_props.driverVersion;
    caps.raw_device_name = base_props.deviceName;
    caps.max_compute_shared_mem = base_props.limits.maxComputeSharedMemorySize;
    caps.vendor_class = sm_classify_vendor(caps.vendor_id, caps.raw_device_name);
    caps.is_sw_icd = sm_detect_sw_icd(
        caps.raw_device_name, icd_hint, base_props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);

    // 1. Enumerate device extensions
    if (fn.EnumerateDeviceExtensionProperties) {
        uint32_t ext_cnt = 0u;
        if (fn.EnumerateDeviceExtensionProperties(pd, nullptr, &ext_cnt, nullptr) == VK_SUCCESS && ext_cnt > 0u) {
            std::vector<VkExtensionProperties> exts(ext_cnt);
            if (fn.EnumerateDeviceExtensionProperties(pd, nullptr, &ext_cnt, exts.data()) == VK_SUCCESS) {
                caps.supported_extensions.reserve(ext_cnt);
                for (const auto& e : exts) caps.supported_extensions.emplace_back(e.extensionName);
            }
        }
    }
    caps.has_push_descriptor = caps.supports_extension(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    caps.has_robustness2 = caps.supports_extension(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME);

    // 2. Dynamic queue-family selection
    if (fn.GetPhysicalDeviceQueueFamilyProperties) {
        uint32_t nqf = 0u;
        fn.GetPhysicalDeviceQueueFamilyProperties(pd, &nqf, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(nqf);
        if (nqf > 0u) fn.GetPhysicalDeviceQueueFamilyProperties(pd, &nqf, qfs.data());
        std::vector<SmQueueFamilyDesc> qdescs(nqf);
        for (uint32_t i = 0u; i < nqf; ++i) {
            qdescs[i].queue_flags = static_cast<uint32_t>(qfs[i].queueFlags);
            qdescs[i].queue_count = qfs[i].queueCount;
        }
        const SmQueueFamilySelection qsel = sm_select_compute_queue_family(
            qdescs.empty() ? nullptr : qdescs.data(), nqf, forced_compute_qf);
        caps.compute_qf = qsel.compute_qf;
        caps.compute_qcount = qsel.compute_qcount;
        caps.compute_qf_is_dedicated = qsel.compute_qf_is_dedicated;
        caps.has_sparse_binding = qsel.has_sparse_binding;
    }

    // 3. Properties2: subgroup, driver properties, SM/CU count, PCI bus info
    if (fn.GetPhysicalDeviceProperties2) {
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        void** tail = &p2.pNext;
        auto chain = [&](auto& st) {
            st.pNext = nullptr;
            *tail = &st;
            tail = &st.pNext;
        };

        VkPhysicalDeviceSubgroupProperties sg_props{};
        sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        chain(sg_props);

        bool q_id = false;
#ifdef VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES
        VkPhysicalDeviceIDProperties id_props{};
        if (caps.api_version >= VK_API_VERSION_1_1) {
            id_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
            chain(id_props);
            q_id = true;
        }
#endif

        bool q_drv = false;
#ifdef VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES
        VkPhysicalDeviceDriverProperties drv_props{};
        if (caps.api_version >= VK_API_VERSION_1_2 ||
            caps.supports_extension(VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME)) {
            drv_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
            chain(drv_props);
            q_drv = true;
        }
#endif

        bool q_nv_sm = false;
#ifdef VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME
        VkPhysicalDeviceShaderSMBuiltinsPropertiesNV nv_sm{};
        if (caps.supports_extension(VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME)) {
            nv_sm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV;
            chain(nv_sm);
            q_nv_sm = true;
        }
#endif

        bool q_amd_sc = false;
#ifdef VK_AMD_SHADER_CORE_PROPERTIES_2_EXTENSION_NAME
        VkPhysicalDeviceShaderCoreProperties2AMD amd_sc{};
        if (caps.supports_extension(VK_AMD_SHADER_CORE_PROPERTIES_2_EXTENSION_NAME)) {
            amd_sc.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_2_AMD;
            chain(amd_sc);
            q_amd_sc = true;
        }
#endif

        bool q_arm_sc = false;
#ifdef VK_ARM_SHADER_CORE_BUILTINS_EXTENSION_NAME
        VkPhysicalDeviceShaderCoreBuiltinsPropertiesARM arm_sc{};
        if (caps.supports_extension(VK_ARM_SHADER_CORE_BUILTINS_EXTENSION_NAME)) {
            arm_sc.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_BUILTINS_PROPERTIES_ARM;
            chain(arm_sc);
            q_arm_sc = true;
        }
#endif

        bool q_pci = false;
#ifdef VK_EXT_PCI_BUS_INFO_EXTENSION_NAME
        VkPhysicalDevicePCIBusInfoPropertiesEXT pci_info{};
        if (caps.supports_extension(VK_EXT_PCI_BUS_INFO_EXTENSION_NAME)) {
            pci_info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;
            chain(pci_info);
            q_pci = true;
        }
#endif

        fn.GetPhysicalDeviceProperties2(pd, &p2);
        if (sg_props.subgroupSize > 0u) caps.subgroup_size = sg_props.subgroupSize;
        caps.subgroup_stages = static_cast<uint32_t>(sg_props.supportedStages);
        caps.subgroup_ops = static_cast<uint32_t>(sg_props.supportedOperations);
        caps.quad_ops_in_all_stages = (sg_props.quadOperationsInAllStages == VK_TRUE);
#ifdef VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES
        if (q_id) {
            bool nz = false;
            for (size_t ui = 0u; ui < 16u; ++ui) {
                if (id_props.deviceUUID[ui] != 0u) { nz = true; break; }
            }
            if (nz) {
                std::memcpy(caps.device_uuid, id_props.deviceUUID, 16u);
                caps.has_device_uuid = true;
            }
        }
#else
        (void)q_id;
#endif

#ifdef VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES
        if (q_drv) {
            caps.driver_id = static_cast<uint32_t>(drv_props.driverID);
            caps.driver_name = drv_props.driverName;
            caps.driver_info = drv_props.driverInfo;
        }
#else
        (void)q_drv;
#endif

#ifdef VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME
        if (q_nv_sm && nv_sm.shaderSMCount > 0u) {
            caps.sm_count = nv_sm.shaderSMCount;
            caps.max_warps_per_sm = nv_sm.shaderWarpsPerSM;
        }
#else
        (void)q_nv_sm;
#endif
#ifdef VK_AMD_SHADER_CORE_PROPERTIES_2_EXTENSION_NAME
        if (q_amd_sc && caps.sm_count == 0u && amd_sc.activeComputeUnitCount > 0u) {
            caps.sm_count = amd_sc.activeComputeUnitCount;
        }
#else
        (void)q_amd_sc;
#endif
#ifdef VK_ARM_SHADER_CORE_BUILTINS_EXTENSION_NAME
        if (q_arm_sc && caps.sm_count == 0u && arm_sc.shaderCoreCount > 0u) {
            caps.sm_count = arm_sc.shaderCoreCount;
        }
#else
        (void)q_arm_sc;
#endif
#ifdef VK_EXT_PCI_BUS_INFO_EXTENSION_NAME
        if (q_pci) {
            caps.has_pci_bus_info = true;
            caps.pci_domain = pci_info.pciDomain;
            caps.pci_bus = pci_info.pciBus;
            caps.pci_device = pci_info.pciDevice;
            caps.pci_function = pci_info.pciFunction;
            probe_pcie_link_sysfs(caps);
        }
#else
        (void)q_pci;
#endif
    }

    caps.driver_ver = sm_decode_driver_version(caps.vendor_id, caps.driver_version, caps.driver_id);
    if (base_props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) {
        probe_cuda_compute_capability(caps);
        if (caps.cc_major > 0u) {
            caps.vendor_class = sm_classify_vendor(caps.vendor_id, caps.raw_device_name, caps.cc_major);
        }
    }

    // 4. Core & Vulkan 1.2 compute features
    if (fn.GetPhysicalDeviceFeatures2) {
        VkPhysicalDeviceShaderAtomicInt64Features a64{};
        a64.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES;

        VkPhysicalDeviceVulkan12Features v12{};
        v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        // Avoid chaining both Vulkan12Features and ShaderAtomicInt64Features on VK 1.2+
        // (VUID-VkPhysicalDeviceFeatures2-pNext-pNext); Vulkan12Features carries the same bits.
        v12.pNext = nullptr;

        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = (caps.api_version >= VK_API_VERSION_1_2) ? static_cast<void*>(&v12) : static_cast<void*>(&a64);

        fn.GetPhysicalDeviceFeatures2(pd, &f2);
        caps.has_shader_int64 = (f2.features.shaderInt64 == VK_TRUE);
        caps.has_buffer_int64_atomics = (a64.shaderBufferInt64Atomics == VK_TRUE) ||
                                        (v12.shaderBufferInt64Atomics == VK_TRUE);
        caps.has_shared_int64_atomics = (a64.shaderSharedInt64Atomics == VK_TRUE) ||
                                        (v12.shaderSharedInt64Atomics == VK_TRUE);
        caps.has_buffer_device_address = (v12.bufferDeviceAddress == VK_TRUE);
        caps.has_descriptor_indexing = (v12.descriptorIndexing == VK_TRUE);
        caps.has_runtime_descriptor_array = (v12.runtimeDescriptorArray == VK_TRUE);
        caps.has_nonuniform_indexing = (v12.shaderSampledImageArrayNonUniformIndexing == VK_TRUE);
        caps.has_timeline_semaphore = (v12.timelineSemaphore == VK_TRUE);
    } else if (fn.GetPhysicalDeviceFeatures) {
        VkPhysicalDeviceFeatures f{};
        fn.GetPhysicalDeviceFeatures(pd, &f);
        caps.has_shader_int64 = (f.shaderInt64 == VK_TRUE);
    }

    // 5. Memory hierarchy & live VK_EXT_memory_budget
    refresh_vk_memory_budget(fn, pd, caps);
    return caps;
}

} // namespace smrast::common
