// smrast_caps_profile.cpp — Pure GPU-Free Capability Classification & Profile Matrix
// Zero Vulkan header dependency; unit-tested directly under ASan/UBSan.
#define SMRAST_CAPS_NO_VULKAN
#include "smrast_caps.h"

#include <algorithm>
#include <cctype>
#include <cstring>

namespace {

constexpr uint32_t kQueueGraphicsBit      = 0x00000001u; // VK_QUEUE_GRAPHICS_BIT
constexpr uint32_t kQueueComputeBit       = 0x00000002u; // VK_QUEUE_COMPUTE_BIT
constexpr uint32_t kQueueSparseBindingBit = 0x00000008u; // VK_QUEUE_SPARSE_BINDING_BIT

std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = (char)std::tolower((unsigned char)c);
    return out;
}

} // namespace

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

SmVendorClass sm_classify_vendor(uint32_t vendor_id, const std::string& dev_name) {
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

SmQueueFamilySelection sm_select_compute_queue_family(
    const SmQueueFamilyDesc* qfs,
    uint32_t nqf,
    int32_t forced_qf)
{
    SmQueueFamilySelection sel{};
    if (!qfs || nqf == 0u) return sel;

    if (forced_qf >= 0 && (uint32_t)forced_qf < nqf &&
        (qfs[(uint32_t)forced_qf].queue_flags & kQueueComputeBit)) {
        sel.compute_qf = (uint32_t)forced_qf;
        sel.compute_qf_is_dedicated = !(qfs[sel.compute_qf].queue_flags & kQueueGraphicsBit);
    } else {
        bool found_ded = false;
        uint32_t first_compute = 0u;
        bool found_any = false;
        for (uint32_t i = 0u; i < nqf; ++i) {
            if (qfs[i].queue_flags & kQueueComputeBit) {
                if (!found_any) { first_compute = i; found_any = true; }
                if (!(qfs[i].queue_flags & kQueueGraphicsBit)) {
                    sel.compute_qf = i;
                    sel.compute_qf_is_dedicated = true;
                    found_ded = true;
                    break;
                }
            }
        }
        if (!found_ded && found_any) {
            sel.compute_qf = first_compute;
            sel.compute_qf_is_dedicated = false;
        }
    }

    if (sel.compute_qf < nqf) {
        sel.compute_qcount     = std::max(1u, qfs[sel.compute_qf].queue_count);
        sel.has_sparse_binding = ((qfs[sel.compute_qf].queue_flags & kQueueSparseBindingBit) != 0u);
    }
    return sel;
}

SmBackendProfile sm_build_backend_profile(const SmDeviceCapabilities& caps, const SmConfig& cfg) {
    SmBackendProfile prof{};
    std::string low_name = to_lower_copy(caps.raw_device_name);
    std::string forced = cfg.profile.empty() ? std::string("auto") : to_lower_copy(cfg.profile);

    auto apply_h20 = [&]() {
        prof.profile_name = "nvidia-h20";
        prof.persistent_wgs = 312u; // 78 SMs x 4 resident 256-thread WGs/SM (50% occupancy)
        prof.disable_bar1_hvv = true;
        prof.enable_hopper_gcc_wa = true;
        prof.enable_wave64_elect_sanitizer = (caps.subgroup_size == 32u);
    };
    auto apply_h100 = [&]() {
        prof.profile_name = "nvidia-h100";
        prof.persistent_wgs = 528u; // 132 SMs x 4 resident 256-thread WGs/SM (50% occupancy)
        prof.disable_bar1_hvv = true;
        prof.enable_hopper_gcc_wa = true;
        prof.enable_wave64_elect_sanitizer = (caps.subgroup_size == 32u);
    };
    auto apply_rtx = [&]() {
        prof.profile_name = "nvidia-rtx";
        prof.persistent_wgs = 128u;
        prof.disable_bar1_hvv = false;
        prof.enable_hopper_gcc_wa = false;
        prof.enable_wave64_elect_sanitizer = (caps.subgroup_size == 32u);
    };
    auto apply_mi300x = [&]() {
        prof.profile_name = "amd-mi300x";
        prof.persistent_wgs = 304u; // 304 CUs
        prof.disable_bar1_hvv = false;
        prof.enable_hopper_gcc_wa = false;
        prof.enable_wave64_elect_sanitizer = false; // Native Wave64
    };
    auto apply_rdna = [&]() {
        prof.profile_name = "amd-rdna";
        prof.persistent_wgs = 128u;
        prof.disable_bar1_hvv = false;
        prof.enable_hopper_gcc_wa = false;
        prof.enable_wave64_elect_sanitizer = (caps.subgroup_size == 32u);
    };
    auto apply_generic = [&]() {
        prof.profile_name = "generic";
        prof.persistent_wgs = 64u;
        prof.disable_bar1_hvv = false;
        prof.enable_hopper_gcc_wa = false;
        prof.enable_wave64_elect_sanitizer = (caps.subgroup_size == 32u);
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
    prof.enable_bda = caps.has_buffer_device_address && !cfg.disable_bda;
    prof.enable_bindless = prof.enable_bda &&
                           caps.has_descriptor_indexing &&
                           caps.has_runtime_descriptor_array &&
                           caps.has_nonuniform_indexing &&
                           !cfg.disable_bindless;
    prof.enable_linear_aliasing = !cfg.disable_linear_alias;
    prof.enable_persistent_ws = !cfg.no_persistent;

    if (cfg.persistent_wgs >= 16u && cfg.persistent_wgs <= 2048u) {
        prof.persistent_wgs = cfg.persistent_wgs;
    }
    if (cfg.pers_mask_explicit) {
        prof.default_pers_mask = cfg.pers_mask;
    }
    if (!prof.enable_persistent_ws) prof.default_pers_mask = 0u;

    return prof;
}

SmBackendProfile sm_build_backend_profile(const SmDeviceCapabilities& caps) {
    return sm_build_backend_profile(caps, sm_config());
}
