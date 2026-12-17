#include "smrast/common/cache_key.h"
// smrast_caps_profile.cpp — Pure GPU-Free Capability Classification, Profile Matrix & Resource Planner
// Zero Vulkan header dependency; unit-tested directly under ASan/UBSan.
#define SMRAST_CAPS_NO_VULKAN
#include "smrast_caps.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

constexpr uint32_t kQueueGraphicsBit      = 0x00000001u; // VK_QUEUE_GRAPHICS_BIT
constexpr uint32_t kQueueComputeBit       = 0x00000002u; // VK_QUEUE_COMPUTE_BIT
constexpr uint32_t kQueueSparseBindingBit = 0x00000008u; // VK_QUEUE_SPARSE_BINDING_BIT

constexpr uint32_t kDriverIdNvidiaProprietary       = 4u; // VK_DRIVER_ID_NVIDIA_PROPRIETARY
constexpr uint32_t kDriverIdIntelProprietaryWindows = 5u; // VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS

std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

} // namespace

namespace {

void mkdir_parents_posix(const std::string& file_path) {
    const size_t slash = file_path.find_last_of('/');
    if (slash == std::string::npos || slash == 0u) return;
    const std::string dir = file_path.substr(0u, slash);
    std::string cur;
    for (size_t i = 0u; i < dir.size(); ++i) {
        cur.push_back(dir[i]);
        if (dir[i] == '/' || i + 1u == dir.size()) {
            if (!cur.empty() && cur != "/") (void)mkdir(cur.c_str(), 0755);
        }
    }
}

std::string sanitize_cache_token(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '|' || c == '\t' || c == '\n' || c == '\r' || c == ' ') out.push_back('_');
        else out.push_back(c);
    }
    return out;
}

bool parse_micro_probe_line(const std::string& line, std::string& out_key, SmMicroProbeResults& out) {
    if (line.empty() || line[0] == '#') return false;
    const size_t tab = line.find('\t');
    if (tab == std::string::npos || tab == 0u) return false;
    out_key = line.substr(0u, tab);
    std::string rest = line.substr(tab + 1u);
    SmMicroProbeResults r{};
    std::istringstream iss(rest);
    std::string tok;
    bool any = false;
    while (iss >> tok) {
        const size_t eq = tok.find('=');
        if (eq == std::string::npos || eq == 0u) continue;
        const std::string k = tok.substr(0u, eq);
        const std::string v = tok.substr(eq + 1u);
        char* endp = nullptr;
        const double dv = std::strtod(v.c_str(), &endp);
        if (!endp || *endp != '\0') continue;
        if (k == "vram") { r.vram_bw_gbps = dv; any = true; }
        else if (k == "vram_ce") { r.vram_ce_bw_gbps = dv; any = true; }
        else if (k == "vram_cs") { r.vram_cs_bw_gbps = dv; any = true; }
        else if (k == "pcie") { r.pcie_d2h_bw_gbps = dv; any = true; }
        else if (k == "ratio") { r.vram_to_pcie_ratio = dv; any = true; }
        else if (k == "cached") { r.host_cached_read_gbps = dv; any = true; }
        else if (k == "wc") { r.host_wc_read_gbps = dv; any = true; }
        else if (k == "sub_us") { r.empty_submit_us = dv; any = true; }
        else if (k == "jit_ms") { r.spirv_jit_ms = dv; any = true; }
    }
    if (!any) return false;
    if (r.vram_to_pcie_ratio <= 0.0 && r.vram_bw_gbps > 0.0 && r.pcie_d2h_bw_gbps > 0.01) {
        r.vram_to_pcie_ratio = r.vram_bw_gbps / r.pcie_d2h_bw_gbps;
    }
    r.valid = true;
    r.from_cache = true;
    out = r;
    return true;
}

std::string format_micro_probe_line(const std::string& key, const SmMicroProbeResults& r) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "%s\tvram=%.4f vram_ce=%.4f vram_cs=%.4f pcie=%.4f ratio=%.4f cached=%.4f wc=%.4f sub_us=%.4f jit_ms=%.4f",
                  key.c_str(), r.vram_bw_gbps, r.vram_ce_bw_gbps, r.vram_cs_bw_gbps,
                  r.pcie_d2h_bw_gbps, r.vram_to_pcie_ratio,
                  r.host_cached_read_gbps, r.host_wc_read_gbps, r.empty_submit_us, r.spirv_jit_ms);
    return std::string(buf);
}

double pcie_theoretical_gbps(uint32_t gen, uint32_t width) {
    if (gen == 0u || width == 0u) return 0.0;
    double per_lane = 0.0;
    switch (gen) {
        case 1u: per_lane = 0.250; break;
        case 2u: per_lane = 0.500; break;
        case 3u: per_lane = 0.985; break;
        case 4u: per_lane = 1.969; break;
        case 5u: per_lane = 3.938; break;
        case 6u: per_lane = 7.877; break;
        default: per_lane = 0.0; break;
    }
    return per_lane * static_cast<double>(width);
}

} // namespace

std::string sm_micro_probe_default_cache_path() {
    if (const char* e = std::getenv("SMRAST_MICROPROBE_CACHE"); e && *e) return std::string(e);
    const char* sdir = std::getenv("SMRAST_SHADER_CACHE_DIR");
    const auto root = smrast::common::resolve_cache_root(sdir ? std::string(sdir) : std::string());
    return root.dir + "/microprobe_v3.cache";
}

std::string sm_micro_probe_make_key(const std::string& uuid_hex, const std::string& driver_ver_str, const std::string& icd_kind) {
    if (uuid_hex.empty()) return "";
    return sanitize_cache_token(uuid_hex) + "|" + sanitize_cache_token(driver_ver_str.empty() ? "0" : driver_ver_str) +
           "|" + sanitize_cache_token(icd_kind.empty() ? "hw" : icd_kind);
}

bool sm_micro_probe_cache_load(const std::string& path, const std::string& key, SmMicroProbeResults& out) {
    if (path.empty() || key.empty()) return false;
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    std::string line;
    bool found = false;
    while (std::getline(ifs, line)) {
        std::string lk;
        SmMicroProbeResults r{};
        if (parse_micro_probe_line(line, lk, r) && lk == key) {
            out = r;
            found = true;
        }
    }
    return found;
}

bool sm_micro_probe_cache_save(const std::string& path, const std::string& key, const SmMicroProbeResults& res) {
    if (path.empty() || key.empty() || !res.valid) return false;
    mkdir_parents_posix(path);
    static std::mutex s_cache_mtx;
    std::lock_guard<std::mutex> mtx_guard(s_cache_mtx);
    const std::string lock_path = path + ".lock";
    int lock_fd = open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
    if (lock_fd < 0) return false;
    struct FlockGuard {
        int fd;
        ~FlockGuard() {
            if (fd >= 0) {
                while (flock(fd, LOCK_UN) != 0 && errno == EINTR) {}
                close(fd);
            }
        }
    } flock_guard{lock_fd};
    while (flock(lock_fd, LOCK_EX) != 0) {
        if (errno != EINTR) return false;
    }
    std::unordered_map<std::string, std::string> entries;
    std::vector<std::string> order;
    {
        std::ifstream ifs(path);
        std::string line;
        while (std::getline(ifs, line)) {
            std::string lk;
            SmMicroProbeResults r{};
            if (parse_micro_probe_line(line, lk, r)) {
                if (entries.find(lk) == entries.end()) order.push_back(lk);
                entries[lk] = format_micro_probe_line(lk, r);
            }
        }
    }
    if (entries.find(key) == entries.end()) order.push_back(key);
    entries[key] = format_micro_probe_line(key, res);
    static std::atomic<uint64_t> s_tmp_seq{0ull};
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<unsigned long>(getpid())) +
                            "." + std::to_string(s_tmp_seq.fetch_add(1ull, std::memory_order_relaxed) + 1ull);
    {
        std::ofstream ofs(tmp, std::ios::trunc);
        if (!ofs.is_open()) return false;
        ofs << "# smrast_microprobe_v3\n";
        for (const auto& k : order) ofs << entries[k] << "\n";
        ofs.flush();
        if (!ofs.good()) { (void)std::remove(tmp.c_str()); return false; }
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        (void)std::remove(tmp.c_str());
        return false;
    }
    return true;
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

SmVendorClass sm_classify_vendor(uint32_t vendor_id, const std::string& dev_name, uint32_t cc_major) {
    std::string low = to_lower_copy(dev_name);
    if (vendor_id == 0x10DEu) { // NVIDIA
        // Prefer numeric compute capability when known; use device name strictly as cc_major==0 fallback.
        if (cc_major > 0u) {
            return (cc_major == 9u) ? SmVendorClass::NVIDIA_HOPPER : SmVendorClass::NVIDIA_GENERIC;
        }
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

SmDriverVersion sm_decode_driver_version(uint32_t vendor_id, uint32_t raw_version, uint32_t driver_id) {
    SmDriverVersion dv{};
    if (raw_version == 0u) return dv;
    dv.valid = true;
    // NVIDIA proprietary packs 10|8|8|6 (major|minor|secondary|tertiary), not Khronos 10|10|12.
    if (vendor_id == 0x10DEu && (driver_id == 0u || driver_id == kDriverIdNvidiaProprietary)) {
        dv.major = (raw_version >> 22u) & 0x3FFu;
        dv.minor = (raw_version >> 14u) & 0xFFu;
        dv.patch = (raw_version >> 6u) & 0xFFu;
        dv.tweak = raw_version & 0x3Fu;
        return dv;
    }
    if (vendor_id == 0x8086u && driver_id == kDriverIdIntelProprietaryWindows) {
        dv.major = (raw_version >> 14u);
        dv.minor = raw_version & 0x3FFFu;
        return dv;
    }
    dv.major = (raw_version >> 22u) & 0x3FFu;
    dv.minor = (raw_version >> 12u) & 0x3FFu;
    dv.patch = raw_version & 0xFFFu;
    return dv;
}

std::string sm_format_driver_version(const SmDriverVersion& dv, uint32_t raw_version) {
    if (!dv.valid) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "0x%x", raw_version);
        return buf;
    }
    char buf[48];
    if (dv.tweak != 0u) {
        std::snprintf(buf, sizeof(buf), "%u.%u.%u.%u", dv.major, dv.minor, dv.patch, dv.tweak);
    } else {
        std::snprintf(buf, sizeof(buf), "%u.%02u.%02u", dv.major, dv.minor, dv.patch);
    }
    return buf;
}

bool sm_detect_sw_icd(const std::string& dev_name, const std::string& icd_hint, bool is_cpu_device) {
    if (is_cpu_device) return true;
    const std::string ln = to_lower_copy(dev_name);
    if (ln.find("smrast") != std::string::npos ||
        ln.find("llvmpipe") != std::string::npos ||
        ln.find("swiftshader") != std::string::npos) {
        return true;
    }
    const std::string lh = to_lower_copy(icd_hint);
    return lh.find("libvulkan_smrast") != std::string::npos ||
           lh.find("lvp_icd") != std::string::npos;
}

SmQueueFamilySelection sm_select_compute_queue_family(
    const SmQueueFamilyDesc* qfs,
    uint32_t nqf,
    int32_t forced_qf) {
    SmQueueFamilySelection sel{};
    if (!qfs || nqf == 0u) return sel;

    if (forced_qf >= 0 && static_cast<uint32_t>(forced_qf) < nqf &&
        (qfs[static_cast<uint32_t>(forced_qf)].queue_flags & kQueueComputeBit)) {
        sel.compute_qf = static_cast<uint32_t>(forced_qf);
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
        sel.compute_qcount = std::max(1u, qfs[sel.compute_qf].queue_count);
        sel.has_sparse_binding = ((qfs[sel.compute_qf].queue_flags & kQueueSparseBindingBit) != 0u);
    }
    return sel;
}

SmBackendProfile sm_build_backend_profile(const SmDeviceCapabilities& caps, const SmConfig& cfg) {
    SmBackendProfile prof{};
    std::string low_name = to_lower_copy(caps.raw_device_name);
    std::string forced = cfg.profile.empty() ? std::string("auto") : to_lower_copy(cfg.profile);
    const SmDriverVersion dv = caps.driver_ver.valid
        ? caps.driver_ver
        : sm_decode_driver_version(caps.vendor_id, caps.driver_version, caps.driver_id);
    // Hopper R535 drivers page-fault on CPU BAR1/HVV mappings; gate strictly on driver < 550 (fail-safe when unknown).
    const bool hopper_bar1_bug = (!dv.valid || dv.major < 550u);

    auto apply_hopper_bar1 = [&]() {
        prof.disable_bar1_hvv = hopper_bar1_bug;
        if (hopper_bar1_bug) {
            prof.bar1_reason = dv.valid
                ? ("hopper-driver-" + sm_format_driver_version(dv, caps.driver_version) + "<550")
                : "hopper-driver-unknown";
        }
    };
    auto apply_h20 = [&]() {
        prof.profile_name = "nvidia-h20";
        prof.persistent_wgs = 312u; // Fallback when sm_count==0: 78 SMs x 4 WGs/SM
        apply_hopper_bar1();
        prof.enable_hopper_gcc_wa = true;
        prof.enable_wave64_elect_sanitizer = (caps.subgroup_size == 32u);
    };
    auto apply_h100 = [&]() {
        prof.profile_name = "nvidia-h100";
        prof.persistent_wgs = 528u; // Fallback when sm_count==0: 132 SMs x 4 WGs/SM
        apply_hopper_bar1();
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
        prof.persistent_wgs = 304u; // Fallback when sm_count==0: 304 CUs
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

    const SmVendorClass eff_vc = (caps.vendor_id == 0x10DEu && caps.cc_major > 0u)
        ? ((caps.cc_major == 9u) ? SmVendorClass::NVIDIA_HOPPER : SmVendorClass::NVIDIA_GENERIC)
        : caps.vendor_class;
    const bool is_auto = (forced == "auto");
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
        switch (eff_vc) {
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

    // Dynamic SM/CU-based persistent WG scaling when hardware SM count is probed (auto mode).
    if (is_auto && caps.sm_count > 0u) {
        switch (eff_vc) {
            case SmVendorClass::NVIDIA_HOPPER:
            case SmVendorClass::NVIDIA_GENERIC:
                prof.persistent_wgs = std::clamp(caps.sm_count * 4u, 64u, 1024u);
                break;
            case SmVendorClass::AMD_CDNA:
                prof.persistent_wgs = std::clamp(caps.sm_count, 64u, 1024u);
                break;
            case SmVendorClass::AMD_RDNA:
            case SmVendorClass::INTEL_ARC:
            case SmVendorClass::GENERIC:
            default:
                prof.persistent_wgs = std::clamp(caps.sm_count * 2u, 64u, 512u);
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

    // Unified BAR1/ReBAR, shared-memory, and Hopper PTX policy gates.
    const bool bar1_hvv_blocked = prof.disable_bar1_hvv && !cfg.allow_bar1_hvv;
    prof.has_rebar = (!caps.is_uma && !bar1_hvv_blocked && !cfg.no_rebar &&
                      caps.bar1_bytes >= (1ull << 30));
    prof.effective_smem_bytes = (caps.max_smem_optin > 0u) ? caps.max_smem_optin : caps.max_compute_shared_mem;

    const uint32_t eff_cc = (caps.vendor_id == 0x10DEu && caps.cc_major > 0u)
        ? caps.cc_major
        : ((eff_vc == SmVendorClass::NVIDIA_HOPPER) ? 9u : 0u);
    prof.enable_hopper_ptx = (cfg.hopper_ptx == "1");
    prof.hopper_use_uber_kernel = !cfg.hopper_no_uber &&
                                  (eff_cc == 9u || (cfg.hopper_uber_present && cfg.hopper_uber && eff_cc >= 9u));
    prof.hopper_use_fine_v17 = (eff_cc == 9u);
    prof.hopper_fine_mult = (eff_cc == 9u) ? 4u : 0u;
    prof.hopper_fip_1cta_max_k = (eff_cc >= 10u) ? 64u : 0u;
    prof.hopper_fip_allow_multi = (eff_cc < 10u) || cfg.hopper_fip_multi;
    prof.hopper_portable_sm90 = (eff_cc >= 10u);

    return prof;
}

SmBackendProfile sm_build_backend_profile(const SmDeviceCapabilities& caps) {
    return sm_build_backend_profile(caps, sm_config());
}

uint32_t sm_effective_sm_count(const SmDeviceCapabilities& caps, const SmBackendProfile& profile) {
    if (caps.sm_count > 0u) return caps.sm_count;
    const uint32_t wgs = std::max(16u, profile.persistent_wgs);
    if (caps.vendor_class == SmVendorClass::AMD_CDNA) return wgs;
    if (caps.vendor_class == SmVendorClass::AMD_RDNA || caps.vendor_class == SmVendorClass::INTEL_ARC) {
        return std::max(1u, wgs / 2u);
    }
    return std::max(1u, wgs / 4u);
}

SmReplayResourcePlan sm_compute_replay_resource_plan(
    const SmDeviceCapabilities& caps,
    uint32_t effective_cpus,
    uint64_t effective_ram_bytes,
    uint32_t cli_workers,
    uint64_t cli_mem_budget_mb,
    uint32_t num_hw_queues) {
    constexpr uint64_t kMiB = 1ull << 20;
    constexpr uint64_t kGiB = 1ull << 30;

    SmReplayResourcePlan p{};
    const uint32_t cpus = std::max(1u, effective_cpus);
    if (cli_workers > 0u) {
        p.workers = std::clamp(cli_workers, 1u, 64u);
    } else {
        p.workers = std::clamp(cpus > 1u ? (cpus / 2u) : 1u, 1u, 16u);
    }
    const uint32_t prefetch_cap = std::min(4u, cpus);
    p.prefetch_workers = std::clamp(p.workers, 1u, prefetch_cap);
    p.gop_prefetch_workers = std::clamp((p.workers + 1u) / 2u, 1u, std::min(2u, cpus));
    p.arena_max = std::clamp(std::min(cpus, p.workers + p.prefetch_workers), 2u, 8u);

    if (cli_mem_budget_mb > 0ull) {
        p.mem_budget_bytes = cli_mem_budget_mb * kMiB;
        if (effective_ram_bytes > 0ull && p.mem_budget_bytes > effective_ram_bytes) {
            p.mem_budget_bytes = effective_ram_bytes;
        }
    } else if (effective_ram_bytes > 0ull) {
        p.mem_budget_bytes = effective_ram_bytes;
    } else {
        p.mem_budget_bytes = 16ull * kGiB;
    }

    if (caps.has_memory_budget && caps.vram_budget_bytes > 0ull) {
        const uint64_t free_vram = (caps.vram_budget_bytes > caps.vram_usage_bytes)
            ? (caps.vram_budget_bytes - caps.vram_usage_bytes)
            : 0ull;
        p.effective_vram_bytes = (caps.vram_total_bytes > 0ull)
            ? std::min(caps.vram_total_bytes, free_vram)
            : free_vram;
    } else {
        p.effective_vram_bytes = caps.vram_total_bytes;
    }

    p.low_ram = (p.mem_budget_bytes < 32ull * kGiB);
    p.tight_budget = (p.mem_budget_bytes < 8ull * kGiB);
    p.low_vram = (p.effective_vram_bytes > 0ull && p.effective_vram_bytes < 12ull * kGiB);

    if (cli_mem_budget_mb > 0ull) {
        p.writer_budget_bytes = std::clamp(p.mem_budget_bytes / 4ull, 64ull * kMiB, 4096ull * kMiB);
    } else if (p.mem_budget_bytes >= 64ull * kGiB) {
        p.writer_budget_bytes = 4096ull * kMiB;
    } else if (p.mem_budget_bytes >= 32ull * kGiB) {
        p.writer_budget_bytes = 2048ull * kMiB;
    } else if (p.mem_budget_bytes >= 16ull * kGiB) {
        p.writer_budget_bytes = 512ull * kMiB;
    } else {
        p.writer_budget_bytes = std::clamp(p.mem_budget_bytes / 4ull, 64ull * kMiB, 512ull * kMiB);
    }

    uint32_t ram_rb = 16u, ram_stg = 12u;
    if (p.mem_budget_bytes < 4ull * kGiB) {
        ram_rb = 2u; ram_stg = 2u;
    } else if (p.mem_budget_bytes < 8ull * kGiB) {
        ram_rb = 4u; ram_stg = 3u;
    } else if (p.mem_budget_bytes < 32ull * kGiB) {
        ram_rb = 6u; ram_stg = 4u;
    } else if (p.mem_budget_bytes < 64ull * kGiB) {
        ram_rb = 12u; ram_stg = 8u;
    }

    uint32_t vram_rb = 16u, vram_stg = 12u;
    if (p.effective_vram_bytes > 0ull) {
        if (p.effective_vram_bytes < 2ull * kGiB) {
            vram_rb = 2u; vram_stg = 2u;
        } else if (p.effective_vram_bytes < 6ull * kGiB) {
            vram_rb = 4u; vram_stg = 3u;
        } else if (p.effective_vram_bytes < 12ull * kGiB) {
            vram_rb = 6u; vram_stg = 4u;
        } else if (p.effective_vram_bytes < 24ull * kGiB) {
            vram_rb = 12u; vram_stg = 8u;
        }
    }
    p.rb_slots = std::min(ram_rb, vram_rb);
    p.staging_slots = std::min(ram_stg, vram_stg);

    auto add_note = [&](const char* n) {
        if (!p.policy_notes.empty()) p.policy_notes.push_back(';');
        p.policy_notes += n;
    };

    p.sw_icd_mode = caps.is_sw_icd;
    if (p.sw_icd_mode) add_note("sw-icd");

    const SmDriverVersion dv = caps.driver_ver.valid
        ? caps.driver_ver
        : sm_decode_driver_version(caps.vendor_id, caps.driver_version, caps.driver_id);
    const bool nv_r535 = (caps.vendor_id == 0x10DEu && dv.valid && dv.major < 550u);
    const bool probe_slow_jit = (caps.micro_probe.valid && caps.micro_probe.spirv_jit_ms > 50.0);
    p.slow_jit_driver = nv_r535 || probe_slow_jit;
    if (nv_r535) add_note("nv-drv<550");
    else if (probe_slow_jit) add_note("probe-slow-jit");

    const double link_gbps = pcie_theoretical_gbps(caps.pcie_gen, caps.pcie_width);
    if (caps.micro_probe.valid && caps.micro_probe.pcie_d2h_bw_gbps > 0.0) {
        p.est_pcie_gbps = caps.micro_probe.pcie_d2h_bw_gbps;
    } else {
        p.est_pcie_gbps = link_gbps;
    }
    p.narrow_pcie = (!caps.is_uma) && (p.est_pcie_gbps > 0.0 && p.est_pcie_gbps < 20.0);
    p.high_vram_pcie_ratio = (!caps.is_uma) && caps.micro_probe.valid && (caps.micro_probe.vram_to_pcie_ratio >= 16.0);
    if (p.narrow_pcie) add_note("narrow-pcie");
    if (p.high_vram_pcie_ratio) add_note("high-vram-pcie-ratio");

    // Coalesce/chunk submission cap: tighter on older NV R535 drivers unless empty submit overhead is very high.
    p.max_coalesce_cbs = 64u;
    p.max_coalesce_subs = 16u;
    if (nv_r535 && !(caps.micro_probe.valid && caps.micro_probe.empty_submit_us > 100.0)) {
        p.max_coalesce_cbs = 32u;
        p.max_coalesce_subs = 8u;
        add_note("r535-chunk32");
    }

    // Readback memory caching preference: prefer HOST_CACHED unless WC readback is measurably >15% faster.
    p.prefer_host_cached_rb = true;
    if (caps.micro_probe.valid && caps.micro_probe.host_cached_read_gbps > 0.0 &&
        caps.micro_probe.host_wc_read_gbps > caps.micro_probe.host_cached_read_gbps * 1.15) {
        p.prefer_host_cached_rb = false;
        add_note("prefer-wc-rb");
    }

    p.taint_budget_mb = (p.tight_budget || (p.effective_vram_bytes > 0ull && p.effective_vram_bytes < 6ull * kGiB)) ? 16u : 24u;

    // Narrow PCIe (e.g. Gen4 x8) or very high VRAM/PCIe ratio benefits strongly from avoiding repeated D2H copies;
    // allow a compact 64 MiB dev_scratch down to 3 GiB free VRAM on narrow PCIe while keeping 8 GiB floor elsewhere.
    const uint64_t ds_vram_floor = (p.narrow_pcie || p.high_vram_pcie_ratio) ? (3ull * kGiB) : (8ull * kGiB);
    if (caps.is_uma) {
        p.allow_dev_scratch = false;
        p.dev_scratch_reason = "uma";
    } else if (p.tight_budget) {
        p.allow_dev_scratch = false;
        p.dev_scratch_reason = "tight-mem-budget";
    } else if (p.effective_vram_bytes > 0ull && p.effective_vram_bytes < ds_vram_floor) {
        p.allow_dev_scratch = false;
        p.dev_scratch_reason = "low-vram";
    } else {
        p.allow_dev_scratch = true;
        p.dev_scratch_slots = 2u;
        if (p.effective_vram_bytes == 0ull || p.effective_vram_bytes >= 32ull * kGiB) {
            p.dev_scratch_cap_bytes = 512ull * kMiB;
        } else if (p.effective_vram_bytes >= 8ull * kGiB) {
            p.dev_scratch_cap_bytes = 128ull * kMiB;
        } else {
            p.dev_scratch_cap_bytes = 64ull * kMiB;
        }
        p.dev_scratch_reason = p.narrow_pcie ? "narrow-pcie-vram-ok" : (p.high_vram_pcie_ratio ? "high-ratio-vram-ok" : "vram-ok");
    }

    p.allow_double_asset_rt = p.allow_dev_scratch &&
                              (p.effective_vram_bytes == 0ull || p.effective_vram_bytes >= 12ull * kGiB);
    p.use_dedicated_rb_queue = (!p.sw_icd_mode) && (num_hw_queues >= 5u);
    if (p.policy_notes.empty()) p.policy_notes = "default";
    return p;
}
