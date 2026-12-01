// smrast_caps.cpp — Dynamic GPU Capability Detection & Cross-Vendor Backend Profiles
#include "smrast_internal.h"
#include "smrast_caps.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = (char)std::tolower((unsigned char)c);
    return out;
}

bool SmDeviceCapabilities::supports_extension(const char* ext_name) const {
    if (!ext_name) return false;
    for (const auto& e : supported_extensions) {
        if (e == ext_name) return true;
    }
    return false;
}

const char* sm_vendor_class_name(SmVendorClass vc) {
    switch (vc) {
        case SmVendorClass::NVIDIA_HOPPER:  return "nvidia-hopper";
        case SmVendorClass::NVIDIA_GENERIC: return "nvidia-generic";
        case SmVendorClass::AMD_CDNA:       return "amd-cdna";
        case SmVendorClass::AMD_RDNA:       return "amd-rdna";
        case SmVendorClass::INTEL_ARC:      return "intel-arc";
        default:                            return "generic";
    }
}

static SmVendorClass classify_vendor(uint32_t vendor_id, const std::string& dev_name) {
    std::string low = to_lower_copy(dev_name);
    if (vendor_id == 0x10DEu) { // NVIDIA
        if (low.find("h20") != std::string::npos ||
            low.find("h100") != std::string::npos ||
            low.find("h200") != std::string::npos ||
            low.find("gh100") != std::string::npos ||
            low.find("gh200") != std::string::npos) {
            return SmVendorClass::NVIDIA_HOPPER;
        }
        return SmVendorClass::NVIDIA_GENERIC;
    }
    if (vendor_id == 0x1002u) { // AMD
        if (low.find("mi300") != std::string::npos ||
            low.find("mi325") != std::string::npos ||
            low.find("mi250") != std::string::npos ||
            low.find("mi210") != std::string::npos ||
            low.find("instinct") != std::string::npos ||
            low.find("cdna") != std::string::npos) {
            return SmVendorClass::AMD_CDNA;
        }
        return SmVendorClass::AMD_RDNA;
    }
    if (vendor_id == 0x8086u) { // Intel
        return SmVendorClass::INTEL_ARC;
    }
    return SmVendorClass::GENERIC;
}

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
    caps.vendor_class = classify_vendor(caps.vendor_id, caps.raw_device_name);

    // 1. Enumerate device extensions
    if (inst->fn.EnumerateDeviceExtensionProperties) {
        uint32_t ext_cnt = 0;
        if (inst->fn.EnumerateDeviceExtensionProperties(real_pd, nullptr, &ext_cnt, nullptr) == VK_SUCCESS && ext_cnt > 0) {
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
    uint32_t nqf = 0;
    inst->fn.GetPhysicalDeviceQueueFamilyProperties(real_pd, &nqf, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(nqf);
    if (nqf > 0) inst->fn.GetPhysicalDeviceQueueFamilyProperties(real_pd, &nqf, qfs.data());

    int forced_qf = -1;
    if (const char* env_qf = getenv("SMRAST_FORCE_COMPUTE_QF")) {
        if (env_qf[0]) forced_qf = atoi(env_qf);
    }

    if (forced_qf >= 0 && (uint32_t)forced_qf < nqf &&
        (qfs[(uint32_t)forced_qf].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
        caps.compute_qf = (uint32_t)forced_qf;
        caps.compute_qf_is_dedicated = !(qfs[caps.compute_qf].queueFlags & VK_QUEUE_GRAPHICS_BIT);
    } else {
        bool found_ded = false;
        uint32_t first_compute = 0;
        bool found_any = false;
        for (uint32_t i = 0; i < nqf; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                if (!found_any) { first_compute = i; found_any = true; }
                if (!(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
                    caps.compute_qf = i;
                    caps.compute_qf_is_dedicated = true;
                    found_ded = true;
                    break;
                }
            }
        }
        if (!found_ded && found_any) {
            caps.compute_qf = first_compute;
            caps.compute_qf_is_dedicated = false;
        }
    }
    if (caps.compute_qf < nqf) {
        caps.compute_qcount     = std::max(1u, qfs[caps.compute_qf].queueCount);
        caps.has_sparse_binding = ((qfs[caps.compute_qf].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT) != 0);
    }

    // 3. Probe Subgroup properties via GetPhysicalDeviceProperties2
    if (inst->fn.GetPhysicalDeviceProperties2) {
        VkPhysicalDeviceSubgroupProperties sg_props{};
        sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &sg_props;
        inst->fn.GetPhysicalDeviceProperties2(real_pd, &p2);
        if (sg_props.subgroupSize > 0) caps.subgroup_size = sg_props.subgroupSize;
        caps.subgroup_stages = sg_props.supportedStages;
        caps.subgroup_ops    = sg_props.supportedOperations;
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

SmBackendProfile sm_build_backend_profile(const SmDeviceCapabilities& caps) {
    SmBackendProfile prof{};
    std::string low_name = to_lower_copy(caps.raw_device_name);

    // Optional explicit profile override for cross-GPU development & testing
    std::string forced = "auto";
    if (const char* env_p = getenv("SMRAST_PROFILE")) {
        if (env_p[0]) forced = to_lower_copy(env_p);
    }

    auto apply_h20 = [&]() {
        prof.profile_name = "nvidia-h20";
        prof.persistent_wgs = 312; // 78 SMs x 4 resident 256-thread WGs/SM (50% occupancy)
        prof.disable_bar1_hvv = true;
        prof.enable_hopper_gcc_wa = true;
        prof.enable_wave64_elect_sanitizer = (caps.subgroup_size == 32);
    };
    auto apply_h100 = [&]() {
        prof.profile_name = "nvidia-h100";
        prof.persistent_wgs = 528; // 132 SMs x 4 resident 256-thread WGs/SM (50% occupancy)
        prof.disable_bar1_hvv = true;
        prof.enable_hopper_gcc_wa = true;
        prof.enable_wave64_elect_sanitizer = (caps.subgroup_size == 32);
    };
    auto apply_rtx = [&]() {
        prof.profile_name = "nvidia-rtx";
        prof.persistent_wgs = 128;
        prof.disable_bar1_hvv = false;
        prof.enable_hopper_gcc_wa = false;
        prof.enable_wave64_elect_sanitizer = (caps.subgroup_size == 32);
    };
    auto apply_mi300x = [&]() {
        prof.profile_name = "amd-mi300x";
        prof.persistent_wgs = 304; // 304 CUs
        prof.disable_bar1_hvv = false;
        prof.enable_hopper_gcc_wa = false;
        prof.enable_wave64_elect_sanitizer = false; // Native Wave64
    };
    auto apply_rdna = [&]() {
        prof.profile_name = "amd-rdna";
        prof.persistent_wgs = 128;
        prof.disable_bar1_hvv = false;
        prof.enable_hopper_gcc_wa = false;
        prof.enable_wave64_elect_sanitizer = (caps.subgroup_size == 32);
    };
    auto apply_generic = [&]() {
        prof.profile_name = "generic";
        prof.persistent_wgs = 64;
        prof.disable_bar1_hvv = false;
        prof.enable_hopper_gcc_wa = false;
        prof.enable_wave64_elect_sanitizer = (caps.subgroup_size == 32);
    };

    if (forced == "h20") {
        apply_h20();
    } else if (forced == "h100" || forced == "h200") {
        apply_h100();
    } else if (forced == "rtx" || forced == "nvidia") {
        apply_rtx();
    } else if (forced == "mi300x" || forced == "cdna") {
        apply_mi300x();
    } else if (forced == "rdna" || forced == "amd") {
        apply_rdna();
    } else if (forced == "generic") {
        apply_generic();
    } else {
        // Auto-select from probed capabilities
        switch (caps.vendor_class) {
            case SmVendorClass::NVIDIA_HOPPER:
                if (low_name.find("h20") != std::string::npos && low_name.find("h200") == std::string::npos) {
                    apply_h20();
                } else {
                    apply_h100();
                }
                break;
            case SmVendorClass::NVIDIA_GENERIC:
                apply_rtx();
                break;
            case SmVendorClass::AMD_CDNA:
                apply_mi300x();
                break;
            case SmVendorClass::AMD_RDNA:
                apply_rdna();
                break;
            default:
                apply_generic();
                break;
        }
    }

    // Capability-gated features (never blindly assume H20 support)
    prof.enable_bda = caps.has_buffer_device_address && (getenv("SMRAST_DISABLE_BDA") == nullptr);
    prof.enable_bindless = prof.enable_bda &&
                           caps.has_descriptor_indexing &&
                           caps.has_runtime_descriptor_array &&
                           caps.has_nonuniform_indexing &&
                           (getenv("SMRAST_NO_BINDLESS") == nullptr) &&
                           (getenv("SMRAST_DISABLE_BINDLESS") == nullptr);
    prof.enable_linear_aliasing = (getenv("SMRAST_DISABLE_LINEAR_ALIAS") == nullptr);
    prof.enable_persistent_ws = (getenv("SMRAST_NO_PERSISTENT") == nullptr);

    if (const char* wgs_env = getenv("SMRAST_PERSISTENT_WGS")) {
        if (wgs_env[0]) {
            int v = atoi(wgs_env);
            if (v >= 16 && v <= 2048) prof.persistent_wgs = (uint32_t)v;
        }
    }
    if (const char* pm_env = getenv("SMRAST_PERS_MASK")) {
        if (pm_env[0]) prof.default_pers_mask = (uint32_t)strtoul(pm_env, nullptr, 0);
    }
    if (!prof.enable_persistent_ws) prof.default_pers_mask = 0u;

    return prof;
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
