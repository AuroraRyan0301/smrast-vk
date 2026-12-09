// smrast_caps.cpp — Vulkan Physical Device Capability Probing & Logging
// Pure vendor classification, queue-family selection, and backend profile matrix
// live in src/smrast_caps_profile.cpp (GPU-free, unit-tested under ASan/UBSan).
#include "smrast_internal.h"
#include "smrast_caps.h"

#include <algorithm>
#include <cstdio>
#include <vector>

SmDeviceCapabilities sm_probe_device_capabilities(
    const SmInstance* inst,
    VkPhysicalDevice real_pd,
    const VkPhysicalDeviceProperties& base_props)
{
    SmDeviceCapabilities caps{};
    caps.vendor_id = base_props.vendorID;
    caps.device_id = base_props.deviceID;
    caps.api_version = base_props.apiVersion;
    caps.driver_version = base_props.driverVersion;
    caps.raw_device_name = base_props.deviceName;
    caps.vendor_class = sm_classify_vendor(caps.vendor_id, caps.raw_device_name);

    // 1. Enumerate device extensions
    if (inst->fn.EnumerateDeviceExtensionProperties) {
        uint32_t ext_cnt = 0u;
        if (inst->fn.EnumerateDeviceExtensionProperties(real_pd, nullptr, &ext_cnt, nullptr) == VK_SUCCESS && ext_cnt > 0u) {
            std::vector<VkExtensionProperties> exts(ext_cnt);
            if (inst->fn.EnumerateDeviceExtensionProperties(real_pd, nullptr, &ext_cnt, exts.data()) == VK_SUCCESS) {
                caps.supported_extensions.reserve(ext_cnt);
                for (const auto& e : exts) {
                    caps.supported_extensions.emplace_back(e.extensionName);
                }
            }
        }
    }
    caps.has_push_descriptor = caps.supports_extension(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    caps.has_robustness2     = caps.supports_extension(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME);

    // 2. Dynamic Queue Family selection (prefer dedicated COMPUTE, fallback to any COMPUTE)
    uint32_t nqf = 0u;
    inst->fn.GetPhysicalDeviceQueueFamilyProperties(real_pd, &nqf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(nqf);
    if (nqf > 0u) inst->fn.GetPhysicalDeviceQueueFamilyProperties(real_pd, &nqf, qfs.data());

    std::vector<SmQueueFamilyDesc> qdescs(nqf);
    for (uint32_t i = 0u; i < nqf; ++i) {
        qdescs[i].queue_flags = (uint32_t)qfs[i].queueFlags;
        qdescs[i].queue_count = qfs[i].queueCount;
    }
    const SmQueueFamilySelection qsel = sm_select_compute_queue_family(
        qdescs.empty() ? nullptr : qdescs.data(), nqf, sm_config().force_compute_qf);
    caps.compute_qf              = qsel.compute_qf;
    caps.compute_qcount          = qsel.compute_qcount;
    caps.compute_qf_is_dedicated = qsel.compute_qf_is_dedicated;
    caps.has_sparse_binding      = qsel.has_sparse_binding;

    // 3. Probe Subgroup properties via GetPhysicalDeviceProperties2
    if (inst->fn.GetPhysicalDeviceProperties2) {
        VkPhysicalDeviceSubgroupProperties sg_props{};
        sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &sg_props;
        inst->fn.GetPhysicalDeviceProperties2(real_pd, &p2);
        if (sg_props.subgroupSize > 0u) caps.subgroup_size = sg_props.subgroupSize;
        caps.subgroup_stages = (uint32_t)sg_props.supportedStages;
        caps.subgroup_ops    = (uint32_t)sg_props.supportedOperations;
        caps.quad_ops_in_all_stages = (sg_props.quadOperationsInAllStages == VK_TRUE);
    }

    // 4. Probe Core & Vulkan 1.2 Compute Features (64-bit atomics, BDA, descriptor indexing)
    if (inst->fn.GetPhysicalDeviceFeatures2) {
        VkPhysicalDeviceShaderAtomicInt64Features a64{};
        a64.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES;

        VkPhysicalDeviceVulkan12Features v12{};
        v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        v12.pNext = &a64;

        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = (caps.api_version >= VK_API_VERSION_1_2) ? (void*)&v12 : (void*)&a64;

        inst->fn.GetPhysicalDeviceFeatures2(real_pd, &f2);
        caps.has_shader_int64 = (f2.features.shaderInt64 == VK_TRUE);
        caps.has_buffer_int64_atomics = (a64.shaderBufferInt64Atomics == VK_TRUE) ||
                                        (v12.shaderBufferInt64Atomics == VK_TRUE);
        caps.has_shared_int64_atomics = (a64.shaderSharedInt64Atomics == VK_TRUE) ||
                                        (v12.shaderSharedInt64Atomics == VK_TRUE);
        caps.has_buffer_device_address    = (v12.bufferDeviceAddress == VK_TRUE);
        caps.has_descriptor_indexing      = (v12.descriptorIndexing == VK_TRUE);
        caps.has_runtime_descriptor_array = (v12.runtimeDescriptorArray == VK_TRUE);
        caps.has_nonuniform_indexing      = (v12.shaderSampledImageArrayNonUniformIndexing == VK_TRUE);
        caps.has_timeline_semaphore       = (v12.timelineSemaphore == VK_TRUE);
    } else if (inst->fn.GetPhysicalDeviceFeatures) {
        VkPhysicalDeviceFeatures f{};
        inst->fn.GetPhysicalDeviceFeatures(real_pd, &f);
        caps.has_shader_int64 = (f.shaderInt64 == VK_TRUE);
    }

    return caps;
}

void sm_log_device_capabilities(const SmDeviceCapabilities& caps,
                                const SmBackendProfile& profile,
                                bool verbose) {
    fprintf(stderr,
            "[SmRast] Profile=%s vendor=%s wave=%u qf=%u(%s,q=%u) sparse=%d int64Atom=%d bda=%d bindless=%d persWGs=%u\n",
            profile.profile_name.c_str(),
            sm_vendor_class_name(caps.vendor_class),
            caps.subgroup_size,
            caps.compute_qf,
            caps.compute_qf_is_dedicated ? "dedicated" : "shared",
            std::min(caps.compute_qcount, 8u),
            caps.has_sparse_binding ? 1 : 0,
            caps.has_buffer_int64_atomics ? 1 : 0,
            profile.enable_bda ? 1 : 0,
            profile.enable_bindless ? 1 : 0,
            profile.persistent_wgs);
    if (verbose) {
        fprintf(stderr,
                "[SmRast][Caps] raw=\"%s\" api=%u.%u.%u quadAllStages=%d descIdx=%d runtimeArr=%d nonUniform=%d pushDesc=%d rob2=%d bar1Disable=%d hopperGCC=%d wave64San=%d\n",
                caps.raw_device_name.c_str(),
                VK_API_VERSION_MAJOR(caps.api_version),
                VK_API_VERSION_MINOR(caps.api_version),
                VK_API_VERSION_PATCH(caps.api_version),
                caps.quad_ops_in_all_stages ? 1 : 0,
                caps.has_descriptor_indexing ? 1 : 0,
                caps.has_runtime_descriptor_array ? 1 : 0,
                caps.has_nonuniform_indexing ? 1 : 0,
                caps.has_push_descriptor ? 1 : 0,
                caps.has_robustness2 ? 1 : 0,
                profile.disable_bar1_hvv ? 1 : 0,
                profile.enable_hopper_gcc_wa ? 1 : 0,
                profile.enable_wave64_elect_sanitizer ? 1 : 0);
    }
}
