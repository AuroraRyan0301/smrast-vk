// smrast_caps.h — Dynamic GPU Capability Detection & Cross-Vendor Backend Profiles
// Decouples runtime behavior from Hopper/H20-specific hardcoded assumptions.
#pragma once

#include <vulkan/vulkan.h>
#include <cstdint>
#include <string>
#include <vector>

enum class SmVendorClass : uint8_t {
    GENERIC = 0,
    NVIDIA_HOPPER,   // H20, H100, H200, GH200
    NVIDIA_GENERIC,  // RTX 30/40/50, A100, L40S, etc.
    AMD_CDNA,        // MI200 / MI300X / MI325X
    AMD_RDNA,        // RX 6000 / 7000 / 8000
    INTEL_ARC,       // Arc Alchemist / Battlemage
};

struct SmDeviceCapabilities {
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    uint32_t api_version = VK_API_VERSION_1_0;
    uint32_t driver_version = 0;
    std::string raw_device_name;
    SmVendorClass vendor_class = SmVendorClass::GENERIC;

    // Queue family selection
    uint32_t compute_qf = 0;
    uint32_t compute_qcount = 1;
    bool compute_qf_is_dedicated = false;
    bool has_sparse_binding = false;

    // Subgroup / Wave properties
    uint32_t subgroup_size = 32;
    VkShaderStageFlags subgroup_stages = 0;
    VkSubgroupFeatureFlags subgroup_ops = 0;
    bool quad_ops_in_all_stages = false;

    // Core Vulkan 1.2 / 1.3 compute capabilities
    bool has_shader_int64 = false;
    bool has_buffer_int64_atomics = false;
    bool has_shared_int64_atomics = false;
    bool has_buffer_device_address = false;
    bool has_descriptor_indexing = false;
    bool has_runtime_descriptor_array = false;
    bool has_nonuniform_indexing = false;
    bool has_push_descriptor = false;
    bool has_robustness2 = false;
    bool has_timeline_semaphore = false;

    // Device extension availability set (for safe vkCreateDevice filtering)
    std::vector<std::string> supported_extensions;
    bool supports_extension(const char* ext_name) const;
};

struct SmBackendProfile {
    std::string profile_name = "generic";
    uint32_t persistent_wgs = 64;             // Capped persistent workgroup count
    uint32_t default_pers_mask = 0x0Bu;       // Bitmask of persistent stages
    bool disable_bar1_hvv = false;            // Hopper BAR1/HVV CPU page-fault workaround
    bool enable_hopper_gcc_wa = false;        // Hopper GPCCLIENT_GCC Xid 31 workaround
    bool enable_wave64_elect_sanitizer = false; // Warp32 ITS sanitizer for Wave64 shaders
    bool enable_bindless = false;             // Cross-material bindless + BDA mega-batching
    bool enable_bda = false;                  // Buffer device address for UBO pointers
    bool enable_linear_aliasing = true;       // Zero-copy dedicated linear-aliased color RT
    bool enable_persistent_ws = true;         // Persistent work-stealing dispatch
};

struct SmInstance;

// Probes the underlying physical device dynamically without hardcoding H20 assumptions.
SmDeviceCapabilities sm_probe_device_capabilities(
    const SmInstance* inst,
    VkPhysicalDevice real_pd,
    const VkPhysicalDeviceProperties& base_props);

// Builds an optimal, safe BackendProfile from probed capabilities + env overrides:
//   SMRAST_PROFILE=auto|h20|h100|rtx|mi300x|rdna|intel|generic
//   SMRAST_PERSISTENT_WGS=<16..1024>
//   SMRAST_DISABLE_BINDLESS=1 / SMRAST_NO_BINDLESS=1
//   SMRAST_DISABLE_BDA=1
//   SMRAST_NO_PERSISTENT=1
//   SMRAST_FORCE_COMPUTE_QF=<index>
SmBackendProfile sm_build_backend_profile(const SmDeviceCapabilities& caps);

const char* sm_vendor_class_name(SmVendorClass vc);

void sm_log_device_capabilities(const SmDeviceCapabilities& caps,
                                const SmBackendProfile& profile,
                                bool verbose);
