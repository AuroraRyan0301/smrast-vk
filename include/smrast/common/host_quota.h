#pragma once
// host_quota.h — Header-only, zero-Vulkan-dependency host CPU/RAM/cgroup/PCIe/UFFD quota probe.
// Respects Linux sched_getaffinity and cgroup v2 (ancestor-chain minimum) / v1 quotas instead of
// raw std::thread::hardware_concurrency() or _SC_PHYS_PAGES alone.

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <linux/userfaultfd.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace smrast::common {

struct HostQuota {
    uint32_t hw_cpus = 1u;
    uint32_t affinity_cpus = 1u;
    uint32_t cgroup_cpus = 0u; // 0 = unlimited / unknown
    uint32_t effective_cpus = 1u;
    uint64_t host_ram_bytes = 0ull;
    uint64_t cgroup_ram_bytes = 0ull; // 0 = unlimited / unknown
    uint64_t effective_ram_bytes = 0ull;
    uint8_t cgroup_version = 0u; // 0 = none/unknown, 1 = v1, 2 = v2
    bool cgroup_cpu_limited = false;
    bool cgroup_ram_limited = false;
    bool uffd_wp_probed = false;
    bool uffd_wp_available = false;
    int uffd_errno = 0;
};

inline std::string hq_trim(const std::string& s) {
    size_t b = 0u;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1u]))) --e;
    return s.substr(b, e - b);
}

inline bool hq_read_file(const std::string& path, std::string& out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

// Parse cgroup v2 `cpu.max` ("<quota> <period>", e.g. "400000 100000" or "max 100000").
// Returns 0 for unlimited/invalid, otherwise ceil(quota / period) >= 1.
inline uint32_t parse_cgroup_v2_cpu_max(const std::string& content) {
    std::istringstream iss(content);
    std::string quota_tok;
    uint64_t period = 0ull;
    if (!(iss >> quota_tok >> period) || period == 0ull) return 0u;
    if (quota_tok == "max") return 0u;
    char* endp = nullptr;
    errno = 0;
    const unsigned long long quota = std::strtoull(quota_tok.c_str(), &endp, 10);
    if (errno != 0 || !endp || *endp != '\0' || quota == 0ull) return 0u;
    const uint64_t cpus = (static_cast<uint64_t>(quota) + period - 1ull) / period;
    return static_cast<uint32_t>(std::clamp<uint64_t>(cpus, 1ull, 65536ull));
}

// Parse cgroup v1 `cpu.cfs_quota_us` and `cpu.cfs_period_us`.
inline uint32_t parse_cgroup_v1_cpu_quota(const std::string& quota_str, const std::string& period_str) {
    const std::string qt = hq_trim(quota_str);
    const std::string pt = hq_trim(period_str);
    if (qt.empty() || pt.empty()) return 0u;
    char* eq = nullptr;
    char* ep = nullptr;
    errno = 0;
    const long long quota = std::strtoll(qt.c_str(), &eq, 10);
    if (errno != 0 || !eq || *eq != '\0' || quota <= 0ll) return 0u;
    errno = 0;
    const long long period = std::strtoll(pt.c_str(), &ep, 10);
    if (errno != 0 || !ep || *ep != '\0' || period <= 0ll) return 0u;
    const uint64_t cpus = (static_cast<uint64_t>(quota) + static_cast<uint64_t>(period) - 1ull) /
                          static_cast<uint64_t>(period);
    return static_cast<uint32_t>(std::clamp<uint64_t>(cpus, 1ull, 65536ull));
}

// Parse cgroup v2 `memory.max` or v1 `memory.limit_in_bytes`.
// Returns 0 for unlimited/sentinel/invalid.
inline uint64_t parse_cgroup_memory_max(const std::string& content) {
    const std::string t = hq_trim(content);
    if (t.empty() || t == "max") return 0ull;
    char* endp = nullptr;
    errno = 0;
    const unsigned long long val = std::strtoull(t.c_str(), &endp, 10);
    if (errno != 0 || !endp || *endp != '\0' || val == 0ull) return 0ull;
    // cgroup v1 uses PAGE_COUNTER_MAX (~2^63 - page_size) to denote unlimited.
    if (static_cast<uint64_t>(val) >= (1ull << 60)) return 0ull;
    return static_cast<uint64_t>(val);
}

// Extract unified cgroup v2 relative path from `/proc/self/cgroup` ("0::<rel>").
inline bool parse_proc_cgroup_v2_relpath(const std::string& proc_cgroup, std::string& out_rel) {
    std::istringstream iss(proc_cgroup);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.size() >= 3u && line[0] == '0' && line[1] == ':' && line[2] == ':') {
            out_rel = line.substr(3u);
            if (out_rel.empty() || out_rel[0] != '/') out_rel = "/" + out_rel;
            return true;
        }
    }
    return false;
}

// Extract cgroup2 mount point and mount root from `/proc/self/mountinfo`.
inline bool parse_mountinfo_cgroup2_root(const std::string& mountinfo,
                                         std::string& out_mount,
                                         std::string& out_root) {
    std::istringstream iss(mountinfo);
    std::string line;
    while (std::getline(iss, line)) {
        std::istringstream lss(line);
        std::string f_id, f_parent, f_majmin, f_root, f_mount, f_opts;
        if (!(lss >> f_id >> f_parent >> f_majmin >> f_root >> f_mount >> f_opts)) continue;
        std::string tok;
        bool saw_sep = false;
        while (lss >> tok) {
            if (tok == "-") { saw_sep = true; break; }
        }
        if (!saw_sep) continue;
        std::string fstype;
        if (!(lss >> fstype)) continue;
        if (fstype == "cgroup2") {
            out_root = f_root.empty() ? "/" : f_root;
            out_mount = f_mount;
            return !out_mount.empty();
        }
    }
    return false;
}

// Build ordered list of cgroup v2 directories from leaf (`mount_point + rel_path`) up to `mount_point`.
// Respects `mount_root` when running inside a cgroup namespace.
inline std::vector<std::string> build_cgroup_ancestor_dirs(const std::string& mount_point,
                                                           const std::string& rel_path,
                                                           const std::string& mount_root = "/") {
    std::vector<std::string> dirs;
    if (mount_point.empty()) return dirs;
    std::string base = mount_point;
    while (base.size() > 1u && base.back() == '/') base.pop_back();

    std::string rel = rel_path.empty() ? "/" : rel_path;
    if (mount_root != "/" && !mount_root.empty() && rel.rfind(mount_root, 0u) == 0u) {
        rel = rel.substr(mount_root.size());
        if (rel.empty() || rel[0] != '/') rel = "/" + rel;
    }

    std::vector<std::string> segs;
    std::istringstream iss(rel);
    std::string seg;
    while (std::getline(iss, seg, '/')) {
        if (seg.empty() || seg == "." || seg == "..") continue;
        segs.push_back(seg);
    }

    for (size_t n = segs.size() + 1u; n > 0u; --n) {
        std::string p = base;
        for (size_t i = 0u; i + 1u < n; ++i) {
            if (p.back() != '/') p.push_back('/');
            p += segs[i];
        }
        dirs.push_back(std::move(p));
    }
    return dirs;
}

// Extract cgroup v1 controller relative path (e.g. "cpu" or "memory") from `/proc/self/cgroup`.
inline bool parse_proc_cgroup_v1_relpath(const std::string& proc_cgroup,
                                         const std::string& controller,
                                         std::string& out_rel) {
    std::istringstream iss(proc_cgroup);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t c1 = line.find(':');
        if (c1 == std::string::npos) continue;
        const size_t c2 = line.find(':', c1 + 1u);
        if (c2 == std::string::npos) continue;
        const std::string ctrls = line.substr(c1 + 1u, c2 - c1 - 1u);
        if (ctrls.empty()) continue;
        std::istringstream css(ctrls);
        std::string item;
        while (std::getline(css, item, ',')) {
            if (item == controller) {
                out_rel = line.substr(c2 + 1u);
                if (out_rel.empty() || out_rel[0] != '/') out_rel = "/" + out_rel;
                return true;
            }
        }
    }
    return false;
}

// Parse Linux sysfs PCIe `current_link_speed` (e.g. "32.0 GT/s PCIe") into MT/s and generation.
inline uint64_t parse_pcie_link_speed_mtps(const std::string& speed_str, uint32_t* out_gen = nullptr) {
    if (out_gen) *out_gen = 0u;
    const std::string t = hq_trim(speed_str);
    if (t.empty()) return 0ull;
    char* endp = nullptr;
    errno = 0;
    const double gtps = std::strtod(t.c_str(), &endp);
    if (errno != 0 || !endp || endp == t.c_str() || !(gtps > 0.0)) return 0ull;
    const uint64_t mtps = static_cast<uint64_t>(std::llround(gtps * 1000.0));
    if (out_gen) {
        if (mtps >= 60000ull) *out_gen = 6u;
        else if (mtps >= 30000ull) *out_gen = 5u;
        else if (mtps >= 15000ull) *out_gen = 4u;
        else if (mtps >= 7500ull) *out_gen = 3u;
        else if (mtps >= 4500ull) *out_gen = 2u;
        else if (mtps >= 2000ull) *out_gen = 1u;
    }
    return mtps;
}

inline uint32_t probe_affinity_cpus(uint32_t fallback_cpus) {
#ifdef __linux__
    for (int ncpus = 1024; ncpus <= 16384; ncpus *= 2) {
        cpu_set_t* set = CPU_ALLOC(static_cast<size_t>(ncpus));
        if (!set) break;
        const size_t sz = CPU_ALLOC_SIZE(static_cast<size_t>(ncpus));
        CPU_ZERO_S(sz, set);
        const int rc = sched_getaffinity(0, sz, set);
        if (rc == 0) {
            const int cnt = CPU_COUNT_S(sz, set);
            CPU_FREE(set);
            if (cnt > 0) return static_cast<uint32_t>(cnt);
            break;
        }
        const int err = errno;
        CPU_FREE(set);
        if (err != EINVAL) break;
    }
#endif
    return std::max(1u, fallback_cpus);
}

inline HostQuota probe_host_quota(bool probe_uffd = false) {
    HostQuota q{};
    uint32_t hw = std::thread::hardware_concurrency();
#ifdef __linux__
    const long onln = sysconf(_SC_NPROCESSORS_ONLN);
    if (onln > 0 && hw == 0u) hw = static_cast<uint32_t>(onln);
    const long phys_pages = sysconf(_SC_PHYS_PAGES);
    const long page_sz = sysconf(_SC_PAGE_SIZE);
    if (phys_pages > 0 && page_sz > 0) {
        q.host_ram_bytes = static_cast<uint64_t>(phys_pages) * static_cast<uint64_t>(page_sz);
    }
#endif
    q.hw_cpus = std::max(1u, hw);
    q.affinity_cpus = probe_affinity_cpus(q.hw_cpus);
    q.effective_cpus = q.affinity_cpus;
    q.effective_ram_bytes = q.host_ram_bytes;

#ifdef __linux__
    std::string proc_cg;
    if (hq_read_file("/proc/self/cgroup", proc_cg)) {
        std::string v2_rel;
        std::string mountinfo, cg2_mount, cg2_root;
        if (parse_proc_cgroup_v2_relpath(proc_cg, v2_rel) &&
            hq_read_file("/proc/self/mountinfo", mountinfo) &&
            parse_mountinfo_cgroup2_root(mountinfo, cg2_mount, cg2_root)) {
            q.cgroup_version = 2u;
            // Walk entire ancestor chain; cgroup v2 enforces the strictest ancestor limit.
            const auto dirs = build_cgroup_ancestor_dirs(cg2_mount, v2_rel, cg2_root);
            for (const auto& d : dirs) {
                std::string cmax;
                if (hq_read_file(d + "/cpu.max", cmax)) {
                    const uint32_t c = parse_cgroup_v2_cpu_max(cmax);
                    if (c > 0u && (q.cgroup_cpus == 0u || c < q.cgroup_cpus)) q.cgroup_cpus = c;
                }
                std::string mmax;
                if (hq_read_file(d + "/memory.max", mmax)) {
                    const uint64_t m = parse_cgroup_memory_max(mmax);
                    if (m > 0ull && (q.cgroup_ram_bytes == 0ull || m < q.cgroup_ram_bytes)) q.cgroup_ram_bytes = m;
                }
            }
        } else {
            // cgroup v1 fallback
            std::string cpu_rel, mem_rel;
            bool any_v1 = false;
            if (parse_proc_cgroup_v1_relpath(proc_cg, "cpu", cpu_rel)) {
                any_v1 = true;
                for (const auto& d : build_cgroup_ancestor_dirs("/sys/fs/cgroup/cpu", cpu_rel)) {
                    std::string qs, ps;
                    if (hq_read_file(d + "/cpu.cfs_quota_us", qs) && hq_read_file(d + "/cpu.cfs_period_us", ps)) {
                        const uint32_t c = parse_cgroup_v1_cpu_quota(qs, ps);
                        if (c > 0u && (q.cgroup_cpus == 0u || c < q.cgroup_cpus)) q.cgroup_cpus = c;
                    }
                }
            }
            if (parse_proc_cgroup_v1_relpath(proc_cg, "memory", mem_rel)) {
                any_v1 = true;
                for (const auto& d : build_cgroup_ancestor_dirs("/sys/fs/cgroup/memory", mem_rel)) {
                    std::string ms;
                    if (hq_read_file(d + "/memory.limit_in_bytes", ms)) {
                        const uint64_t m = parse_cgroup_memory_max(ms);
                        if (m > 0ull && (q.cgroup_ram_bytes == 0ull || m < q.cgroup_ram_bytes)) q.cgroup_ram_bytes = m;
                    }
                }
            }
            if (any_v1) q.cgroup_version = 1u;
        }
    }

    if (q.cgroup_cpus > 0u && q.cgroup_cpus < q.effective_cpus) {
        q.effective_cpus = q.cgroup_cpus;
        q.cgroup_cpu_limited = true;
    }
    if (q.cgroup_ram_bytes > 0ull && (q.effective_ram_bytes == 0ull || q.cgroup_ram_bytes < q.effective_ram_bytes)) {
        q.effective_ram_bytes = q.cgroup_ram_bytes;
        q.cgroup_ram_limited = true;
    }

    if (probe_uffd) {
        q.uffd_wp_probed = true;
#if defined(SYS_userfaultfd) && defined(UFFD_USER_MODE_ONLY) && defined(UFFD_FEATURE_WP_ASYNC)
        const int fd = static_cast<int>(syscall(SYS_userfaultfd, O_CLOEXEC | O_NONBLOCK | UFFD_USER_MODE_ONLY));
        if (fd < 0) {
            q.uffd_errno = errno;
        } else {
            struct uffdio_api api{};
            api.api = UFFD_API;
            api.features = UFFD_FEATURE_WP_ASYNC;
            if (ioctl(fd, UFFDIO_API, &api) == 0 && (api.features & UFFD_FEATURE_WP_ASYNC) != 0u) {
                q.uffd_wp_available = true;
            } else {
                q.uffd_errno = (errno != 0) ? errno : ENOTSUP;
            }
            close(fd);
        }
#else
        q.uffd_errno = ENOTSUP;
#endif
    }
#else
    (void)probe_uffd;
#endif
    q.effective_cpus = std::max(1u, q.effective_cpus);
    return q;
}

inline const HostQuota& cached_host_quota() {
    static const HostQuota kQuota = probe_host_quota(false);
    return kQuota;
}

} // namespace smrast::common
