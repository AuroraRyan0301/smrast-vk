// smrast_caps.cpp — Vulkan Physical Device Capability Probing & Logging (ICD entrypoint)
// Shared Vulkan probe lives in include/smrast/common/vk_caps_probe.h; pure GPU-free
// classification, profile matrix, and resource planner live in src/smrast_caps_profile.cpp.
#include "smrast_internal.h"
#include "smrast_caps.h"
#include "smrast/common/vk_caps_probe.h"

#include <algorithm>
#include <cstdio>

SmDeviceCapabilities sm_probe_device_capabilities(
    const SmInstance* inst,
    VkPhysicalDevice real_pd,
    const VkPhysicalDeviceProperties& base_props) {
    smrast::common::VkCapsProbeFns fn{};
    fn.EnumerateDeviceExtensionProperties = inst->fn.EnumerateDeviceExtensionProperties;
    fn.GetPhysicalDeviceQueueFamilyProperties = inst->fn.GetPhysicalDeviceQueueFamilyProperties;
    fn.GetPhysicalDeviceProperties2 = inst->fn.GetPhysicalDeviceProperties2;
    fn.GetPhysicalDeviceFeatures = inst->fn.GetPhysicalDeviceFeatures;
    fn.GetPhysicalDeviceFeatures2 = inst->fn.GetPhysicalDeviceFeatures2;
    fn.GetPhysicalDeviceMemoryProperties = inst->fn.GetPhysicalDeviceMemoryProperties;
    fn.GetPhysicalDeviceMemoryProperties2 = inst->fn.GetPhysicalDeviceMemoryProperties2;
    return smrast::common::probe_vk_physical_device(fn, real_pd, base_props, sm_config().force_compute_qf);
}

void sm_log_device_capabilities(const SmDeviceCapabilities& caps,
                                const SmBackendProfile& profile,
                                bool verbose) {
    const std::string drv_str = sm_format_driver_version(caps.driver_ver, caps.driver_version);
    const unsigned long long vram_mib = static_cast<unsigned long long>(caps.vram_total_bytes >> 20);
    const unsigned long long bar1_mib = static_cast<unsigned long long>(caps.bar1_bytes >> 20);
    fprintf(stderr,
            "[SmRast] Profile=%s vendor=%s drv=%s cc=%u.%u sm=%u wave=%u vram=%lluMiB bar1=%lluMiB uma=%d pcie=g%ux%u qf=%u(%s,q=%u) sparse=%d int64Atom=%d bda=%d bindless=%d persWGs=%u rebar=%d ptx=%d smem=%uKB\n",
            profile.profile_name.c_str(),
            sm_vendor_class_name(caps.vendor_class),
            drv_str.c_str(),
            caps.cc_major,
            caps.cc_minor,
            caps.sm_count,
            caps.subgroup_size,
            vram_mib,
            bar1_mib,
            caps.is_uma ? 1 : 0,
            caps.pcie_gen,
            caps.pcie_width,
            caps.compute_qf,
            caps.compute_qf_is_dedicated ? "dedicated" : "shared",
            std::min(caps.compute_qcount, 8u),
            caps.has_sparse_binding ? 1 : 0,
            caps.has_buffer_int64_atomics ? 1 : 0,
            profile.enable_bda ? 1 : 0,
            profile.enable_bindless ? 1 : 0,
            profile.persistent_wgs,
            profile.has_rebar ? 1 : 0,
            profile.enable_hopper_ptx ? 1 : 0,
            profile.effective_smem_bytes / 1024u);
    if (profile.disable_bar1_hvv) {
        fprintf(stderr, "[SmRast] Fallback: BAR1/HVV disabled (%s%s)\n",
                profile.bar1_reason.empty() ? "profile" : profile.bar1_reason.c_str(),
                sm_config().allow_bar1_hvv ? "; overridden by SMRAST_ALLOW_BAR1_HVV=1" : "");
    }
    if (verbose) {
        fprintf(stderr,
                "[SmRast][Caps] raw=\"%s\" api=%u.%u.%u drvId=%u budget=%d(%llu/%lluMiB) quadAllStages=%d descIdx=%d runtimeArr=%d nonUniform=%d pushDesc=%d rob2=%d bar1Disable=%d hopperGCC=%d wave64San=%d\n",
                caps.raw_device_name.c_str(),
                VK_API_VERSION_MAJOR(caps.api_version),
                VK_API_VERSION_MINOR(caps.api_version),
                VK_API_VERSION_PATCH(caps.api_version),
                caps.driver_id,
                caps.has_memory_budget ? 1 : 0,
                static_cast<unsigned long long>(caps.vram_usage_bytes >> 20),
                static_cast<unsigned long long>(caps.vram_budget_bytes >> 20),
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
