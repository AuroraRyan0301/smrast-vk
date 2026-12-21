// smrast_caps.h — Dynamic GPU Capability Detection & Cross-Vendor Backend Profiles
// Decouples runtime behavior from Hopper/H20-specific hardcoded assumptions.
//
// Define SMRAST_CAPS_NO_VULKAN before including to use the pure GPU-free
// capability classification, queue-family selection, driver version decoding,
// backend profile matrix, and replay resource planner without Vulkan headers.
#pragma once

#ifndef SMRAST_CAPS_NO_VULKAN
#include <vulkan/vulkan.h>
#endif

#include "smrast_config.h"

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

// Decoded Vulkan driver version (handles NVIDIA 10|8|8|6 vs Khronos 10|10|12).
struct SmDriverVersion {
    uint32_t major = 0u;
    uint32_t minor = 0u;
    uint32_t patch = 0u;
    uint32_t tweak = 0u;
    bool valid = false;
};

// Pure queue-family descriptor (flag bits match VkQueueFlagBits: GRAPHICS=1, COMPUTE=2, SPARSE=8)
struct SmQueueFamilyDesc {
    uint32_t queue_flags = 0u;
    uint32_t queue_count = 0u;
};

struct SmQueueFamilySelection {
    uint32_t compute_qf              = 0u;
    uint32_t compute_qcount          = 1u;
    bool     compute_qf_is_dedicated = false;
    bool     has_sparse_binding      = false;
};

// Cached Category-2 startup micro-probe results (0 = unavailable/skipped).
struct SmMicroProbeResults {
    bool valid = false;
    bool from_cache = false;
    double vram_bw_gbps = 0.0;          // L2-busting DEVICE_LOCAL -> DEVICE_LOCAL max(CE, CS) unidirectional copy
    double vram_ce_bw_gbps = 0.0;       // Copy Engine (vkCmdCopyBuffer) unidirectional bandwidth
    double vram_cs_bw_gbps = 0.0;       // Compute shader (uvec4 grid-stride) unidirectional bandwidth
    double pcie_d2h_bw_gbps = 0.0;      // 16 MiB DEVICE_LOCAL -> HOST_VISIBLE copy
    double vram_to_pcie_ratio = 0.0;    // vram_bw / pcie_d2h_bw
    double host_cached_read_gbps = 0.0; // 4 MiB HOST_CACHED sequential CPU read
    double host_wc_read_gbps = 0.0;     // 512 KiB HOST_COHERENT non-cached/WC CPU read
    double empty_submit_us = 0.0;       // Median empty QueueSubmit(2) round-trip (us)
    double spirv_jit_ms = 0.0;          // Minimal SPIR-V compute pipeline compile (ms)
    double probe_wall_ms = 0.0;         // Elapsed probe time (0 when loaded from cache)
};

struct SmDeviceCapabilities {
    uint32_t vendor_id = 0u;
    uint32_t device_id = 0u;
    uint32_t api_version = (1u << 22); // VK_API_VERSION_1_0
    uint32_t driver_version = 0u;
    uint32_t driver_id = 0u;           // Matches VkDriverId (0 = unknown, 4 = NVIDIA proprietary)
    SmDriverVersion driver_ver{};
    std::string raw_device_name;
    std::string driver_name;
    std::string driver_info;
    SmVendorClass vendor_class = SmVendorClass::GENERIC;
    bool is_sw_icd = false;

    // Hardware topology & memory hierarchy (0 = unknown)
    uint32_t sm_count = 0u;            // NVIDIA SM / AMD active CU / ARM shader core count
    uint32_t max_warps_per_sm = 0u;
    uint32_t cc_major = 0u;            // Compute capability major (0 = unknown)
    uint32_t cc_minor = 0u;            // Compute capability minor (0 = unknown)
    uint32_t max_compute_shared_mem = 0u; // VkPhysicalDeviceLimits::maxComputeSharedMemorySize
    uint32_t max_smem_optin = 0u;      // CUDA CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN (0 = unknown)
    uint32_t l2_cache_bytes = 0u;      // CUDA CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE (0 = unknown)
    uint8_t device_uuid[16]{};         // VkPhysicalDeviceIDProperties::deviceUUID
    bool has_device_uuid = false;
    uint64_t vram_total_bytes = 0ull;  // Sum of DEVICE_LOCAL heaps
    uint64_t vram_budget_bytes = 0ull; // VK_EXT_memory_budget heapBudget sum (0 if unavailable)
    uint64_t vram_usage_bytes = 0ull;  // VK_EXT_memory_budget heapUsage sum
    uint64_t bar1_bytes = 0ull;        // Distinct DEVICE_LOCAL|HOST_VISIBLE heap bytes
    bool is_uma = false;               // All DEVICE_LOCAL memory types are also HOST_VISIBLE
    bool has_memory_budget = false;
    bool has_pci_bus_info = false;
    uint32_t pci_domain = 0u;
    uint32_t pci_bus = 0u;
    uint32_t pci_device = 0u;
    uint32_t pci_function = 0u;
    uint32_t pcie_gen = 0u;            // 1..6 (0 = unknown)
    uint32_t pcie_width = 0u;          // e.g. 8, 16 (0 = unknown)
    uint64_t pcie_link_mtps = 0ull;    // Per-lane link rate in MT/s (0 = unknown)

    // Queue family selection
    uint32_t compute_qf = 0u;
    uint32_t compute_qcount = 1u;
    bool compute_qf_is_dedicated = false;
    bool has_sparse_binding = false;

    // Subgroup / Wave properties
    uint32_t subgroup_size = 32u;
    uint32_t subgroup_stages = 0u; // VkShaderStageFlags
    uint32_t subgroup_ops = 0u;    // VkSubgroupFeatureFlags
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

    // Cached Category-2 startup micro-probe telemetry (populated on device creation when enabled)
    SmMicroProbeResults micro_probe{};

    // Device extension availability set (for safe vkCreateDevice filtering)
    std::vector<std::string> supported_extensions;
    bool supports_extension(const char* ext_name) const;
};

struct SmBackendProfile {
    std::string profile_name = "generic";
    uint32_t persistent_wgs = 64u;              // Capped persistent workgroup count
    uint32_t default_pers_mask = 0x0Bu;         // Bitmask of persistent stages
    bool disable_bar1_hvv = false;              // Hopper <550 BAR1/HVV CPU page-fault workaround
    bool enable_hopper_gcc_wa = false;          // Hopper GPCCLIENT_GCC Xid 31 workaround
    bool enable_wave64_elect_sanitizer = false; // Warp32 ITS sanitizer for Wave64 shaders
    bool enable_bindless = false;               // Cross-material bindless + BDA mega-batching
    bool enable_bda = false;                    // Buffer device address for UBO pointers
    bool enable_linear_aliasing = true;         // Zero-copy dedicated linear-aliased color RT
    bool enable_persistent_ws = true;           // Persistent work-stealing dispatch
    bool has_rebar = false;                     // >= 1 GiB BAR1 (non-UMA, not blocked by disable_bar1_hvv / no_rebar)
    uint32_t effective_smem_bytes = 0u;         // max_smem_optin if probed, else max_compute_shared_mem
    bool enable_hopper_ptx = false;             // Hopper PTX backend gate (default off; opt-in via SMRAST_HOPPER_PTX=1)
    bool hopper_use_uber_kernel = false;        // Single-launch Bin+Fine+HiZ uber-kernel (cc 9.x default when PTX enabled)
    bool hopper_use_fine_v17 = false;           // Persistent fine_v17 kernel (cc 9.x only; N16 hang on cc >= 10)
    uint32_t hopper_fine_mult = 0u;             // Default persistent fine CTA/SM multiplier (4 on cc 9.x, 0 otherwise)
    uint32_t hopper_fip_1cta_max_k = 0u;        // 1-CTA fused indirect-prep threshold (64 on cc >= 10, 0 otherwise)
    bool hopper_fip_allow_multi = false;        // Multi-CTA fused indirect-prep (disabled on cc >= 10 unless overridden)
    bool hopper_portable_sm90 = false;          // Rewrite .target sm_90a -> .target sm_90 on cc >= 10
    std::string bar1_reason;                    // Diagnostic explanation when disable_bar1_hvv is true
};

// RAM + VRAM + CPU dual-constrained resource plan shared by replay engine and CLI telemetry.
struct SmReplayResourcePlan {
    uint32_t workers = 2u;
    uint32_t prefetch_workers = 2u;
    uint32_t gop_prefetch_workers = 1u;
    uint32_t arena_max = 4u;
    uint64_t mem_budget_bytes = 0ull;
    uint64_t effective_vram_bytes = 0ull;
    uint64_t writer_budget_bytes = 0ull;
    uint32_t rb_slots = 4u;
    uint32_t staging_slots = 4u;
    uint32_t taint_budget_mb = 24u;
    bool allow_dev_scratch = false;
    uint32_t dev_scratch_slots = 0u;
    uint64_t dev_scratch_cap_bytes = 0ull;
    bool allow_double_asset_rt = false;
    bool use_dedicated_rb_queue = false;
    bool low_ram = false;
    bool low_vram = false;
    bool tight_budget = false;
    bool sw_icd_mode = false;
    bool slow_jit_driver = false;
    bool narrow_pcie = false;
    bool high_vram_pcie_ratio = false;
    bool prefer_host_cached_rb = true;
    uint32_t max_coalesce_cbs = 64u;
    uint32_t max_coalesce_subs = 16u;
    double est_pcie_gbps = 0.0;
    std::string dev_scratch_reason;
    std::string policy_notes;
};

// Pure GPU-free micro-probe cache persistence (keyed by uuid|driver_version_str|icd_kind, zero regex).
std::string sm_micro_probe_default_cache_path();
std::string sm_micro_probe_make_key(const std::string& uuid_hex, const std::string& driver_ver_str, const std::string& icd_kind);
bool sm_micro_probe_cache_load(const std::string& path, const std::string& key, SmMicroProbeResults& out);
bool sm_micro_probe_cache_save(const std::string& path, const std::string& key, const SmMicroProbeResults& res);

// Pure GPU-free classification, decoding, selection, and resource-planning functions.
SmVendorClass sm_classify_vendor(uint32_t vendor_id, const std::string& dev_name, uint32_t cc_major = 0u);
const char* sm_vendor_class_name(SmVendorClass vc);

SmDriverVersion sm_decode_driver_version(uint32_t vendor_id, uint32_t raw_version, uint32_t driver_id = 0u);
std::string sm_format_driver_version(const SmDriverVersion& dv, uint32_t raw_version = 0u);

bool sm_detect_sw_icd(const std::string& dev_name, const std::string& icd_hint = "", bool is_cpu_device = false);

SmQueueFamilySelection sm_select_compute_queue_family(
    const SmQueueFamilyDesc* qfs,
    uint32_t nqf,
    int32_t forced_qf = -1);

// Builds an optimal, safe BackendProfile from probed capabilities + explicit SmConfig.
SmBackendProfile sm_build_backend_profile(const SmDeviceCapabilities& caps, const SmConfig& cfg);

// Convenience overload reading process-wide sm_config().
SmBackendProfile sm_build_backend_profile(const SmDeviceCapabilities& caps);

// Effective SM/CU count derived from probed caps with conservative profile fallback (never hardcoded 78).
uint32_t sm_effective_sm_count(const SmDeviceCapabilities& caps, const SmBackendProfile& profile);

// Deterministic frame-content hysteresis for double-buffered DEVICE_LOCAL tap scratch.
// Enables immediately when a frame overwrites a GBuffer/PreUI slot in-place; disables after 3 clean frames.
inline void sm_update_dev_scratch_hysteresis(bool allowed,
                                             uint64_t overwrite_count,
                                             bool& active,
                                             uint32_t& idle_streak) noexcept {
    if (!allowed) {
        active = false;
        idle_streak = 0u;
        return;
    }
    if (overwrite_count > 0ull) {
        active = true;
        idle_streak = 0u;
    } else if (active) {
        if (++idle_streak >= 3u) {
            active = false;
            idle_streak = 0u;
        }
    }
}

// Computes RAM + VRAM + CPU dual-constrained replay ring sizes, worker counts, and scratch budgets.
SmReplayResourcePlan sm_compute_replay_resource_plan(
    const SmDeviceCapabilities& caps,
    uint32_t effective_cpus,
    uint64_t effective_ram_bytes,
    uint32_t cli_workers = 0u,
    uint64_t cli_mem_budget_mb = 0ull,
    uint32_t num_hw_queues = 1u);

#ifndef SMRAST_CAPS_NO_VULKAN
struct SmInstance;

// Probes the underlying physical device dynamically without hardcoding H20 assumptions.
SmDeviceCapabilities sm_probe_device_capabilities(
    const SmInstance* inst,
    VkPhysicalDevice real_pd,
    const VkPhysicalDeviceProperties& base_props);

void sm_log_device_capabilities(const SmDeviceCapabilities& caps,
                                const SmBackendProfile& profile,
                                bool verbose);
#endif

// SmRast-VK implements Vulkan 1.3 (matching sm_EnumerateInstanceVersion and smrast_icd.json).
// Clamp backend drivers advertising Vulkan 1.4+ (e.g. NVIDIA R595 1.4.329) to 1.3.275 so
// Vulkan 1.3 apps and VK-GL-CTS 1.3.x do not treat SmRast as a Vulkan 1.4 ICD.
static constexpr uint32_t kSmRastMaxIcdApiVersion = ((0u << 29) | (1u << 22) | (3u << 12) | 275u); // VK_MAKE_API_VERSION(0, 1, 3, 275)
inline constexpr uint32_t sm_clamp_icd_api_version(uint32_t backend_api_version) {
    return (backend_api_version > kSmRastMaxIcdApiVersion)
        ? kSmRastMaxIcdApiVersion
        : backend_api_version;
}

// Reserve 1 descriptor buffer binding slot for SmRast's internal lowered-graphics resource buffer.
inline constexpr uint32_t sm_clamp_desc_buf_max_bindings(uint32_t hw_max_bindings) {
    return (hw_max_bindings > 1u) ? (hw_max_bindings - 1u) : hw_max_bindings;
}

// Byte alignment helper for descriptor buffer ring slots.
inline constexpr uint64_t sm_align_up_u64(uint64_t v, uint64_t align) {
    return (align <= 1ull) ? v
         : (((align & (align - 1ull)) == 0ull)
            ? ((v + align - 1ull) & ~(align - 1ull))
            : (((v + align - 1ull) / align) * align));
}
