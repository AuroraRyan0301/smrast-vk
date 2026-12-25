#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <ctime>
#include <string>
#include <vector>
#include <deque>
#include <unordered_map>
#include <mutex>
#include <atomic>
#include <algorithm>
#include <dirent.h>
#include <dlfcn.h>
#include <link.h>
#include <signal.h>
#include <ucontext.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <cerrno>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include "smrast/capture/vclock_core.h"

// =============================================================================
// libsmrast_vclock.so — Deterministic 120fps Virtual QPC Clock + Frame-Locked Audio
//
// 1. Virtual QPC Clock (SMRAST_VIRTUAL_FPS=120 + WINE_DISABLE_QPC_TSC=1):
//    - Intercepts clock_gettime(CLOCK_MONOTONIC[_RAW]) ONLY when the immediate
//      caller (__builtin_return_address(0)) resides inside Wine/Proton's ntdll.so.
//    - Vulkan drivers, vkWaitForFences, pthread, and SmCallLog always see real
//      CLOCK_MONOTONIC (zero deadlock risk!).
//    - Two-state FREE / LOCKED clock with automatic stall-safety unlock (>3s).
//
// 2. Frame-Locked Audio Capture (SMRAST_CALLLOG_AUDIO=1):
//    - Intercepts winepulse.so's libpulse.so.0 playback stream functions while
//      forwarding pa_mainloop/pa_context to real PipeWire/PulseAudio.
//    - Keeps the real PulseAudio stream corked and paces WASAPI/Wwise strictly
//      to virtual time via pa_stream_writable_size / pa_stream_get_time /
//      pa_stream_get_timing_info.
//    - On every vkQueuePresentKHR (smrast_vclock_on_present), drains exact
//      48000 / vfps (= 400 @ 120fps) stereo float32 samples into <dir>/audio.pcm!
// =============================================================================

namespace {

using PfnClockGettime = int(*)(clockid_t, struct timespec*);
using PfnGettimeofday = int(*)(struct timeval*, void*);
using PfnSigaction = int(*)(int, const struct sigaction*, struct sigaction*);
static PfnClockGettime g_real_clock_gettime = nullptr;
static PfnGettimeofday g_real_gettimeofday = nullptr;
static PfnSigaction g_real_sigaction = nullptr;

// --- Transparent 384-Core Wine Affinity Interposer (SMRAST_CPU_REMAP_RANGE) ---
// Wine/Proton requires WINE_CPU_TOPOLOGY=<N>:0..N-1 (<64 logical cores) on 384-core hosts,
// otherwise Win32 games crash (>64 logical CPUs) or wineserver resets threads to 0..63.
// When SMRAST_CPU_REMAP_RANGE (e.g. "240-263" or "48-71,240-263") is set, this interposer:
//   - Translates sched_setaffinity / pthread_setaffinity_np masks onto physical phys_cpus[k % N]
//   - Translates sched_getaffinity / pthread_getaffinity_np masks back to logical 0..N-1
//   - Pins the process onto phys_cpus once in the library constructor (runs for wineserver too!).
using PfnSchedSetAffinity = int(*)(pid_t, size_t, const cpu_set_t*);
using PfnSchedGetAffinity = int(*)(pid_t, size_t, cpu_set_t*);
using PfnPthreadSetAffinity = int(*)(pthread_t, size_t, const cpu_set_t*);
using PfnPthreadGetAffinity = int(*)(pthread_t, size_t, cpu_set_t*);
using PfnPthreadAttrSetAffinity = int(*)(pthread_attr_t*, size_t, const cpu_set_t*);
using PfnPthreadAttrGetAffinity = int(*)(const pthread_attr_t*, size_t, cpu_set_t*);

static PfnSchedSetAffinity g_real_sched_setaffinity = nullptr;
static PfnSchedGetAffinity g_real_sched_getaffinity = nullptr;
static PfnPthreadSetAffinity g_real_pthread_setaffinity_np = nullptr;
static PfnPthreadGetAffinity g_real_pthread_getaffinity_np = nullptr;
static PfnPthreadAttrSetAffinity g_real_pthread_attr_setaffinity_np = nullptr;
static PfnPthreadAttrGetAffinity g_real_pthread_attr_getaffinity_np = nullptr;

static constexpr size_t kMaxRemapCpus = 4096u;
// Pure trivial zero-initialized BSS state: immune to C++ static initialization order
// relative to __attribute__((constructor)) and safe during early LD_PRELOAD & process exit!
struct CpuRemapState {
    bool active;
    bool translate_get; // True ONLY in wineserver (64-bit affinity_t); false in game/native procs so libnvidia-glcore sees real physical CPUs!
    size_t n_phys;
    uint32_t max_phys;
    size_t phys_set_cpus;
    size_t phys_set_bytes;
    uint32_t phys_cpus[kMaxRemapCpus];
    int32_t phys_to_log[kMaxRemapCpus];
};

static CpuRemapState g_cpu_remap;
static pthread_once_t g_cpu_remap_once = PTHREAD_ONCE_INIT;

static inline int call_real_sched_setaffinity(pid_t pid, size_t cpusetsize, const cpu_set_t* mask) noexcept {
    if (g_real_sched_setaffinity) {
        return g_real_sched_setaffinity(pid, cpusetsize, mask);
    }
    return (int)syscall(SYS_sched_setaffinity, pid, cpusetsize, mask);
}

static inline int call_real_sched_getaffinity(pid_t pid, size_t cpusetsize, cpu_set_t* mask) noexcept {
    if (g_real_sched_getaffinity) {
        return g_real_sched_getaffinity(pid, cpusetsize, mask);
    }
    long r = syscall(SYS_sched_getaffinity, pid, cpusetsize, mask);
    if (r < 0) return -1;
    if ((size_t)r < cpusetsize && mask) {
        memset((uint8_t*)mask + (size_t)r, 0, cpusetsize - (size_t)r);
    }
    return 0;
}

static size_t parse_cpu_remap_range_str(const char* s, uint32_t* out, size_t cap) noexcept {
    if (!s || !*s || !out || cap == 0u) return 0u;
    bool seen[kMaxRemapCpus]{};
    const char* p = s;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',') ++p;
        if (!*p) break;
        char* end1 = nullptr;
        unsigned long a = strtoul(p, &end1, 10);
        if (end1 == p) {
            while (*p && *p != ',') ++p;
            continue;
        }
        p = end1;
        while (*p == ' ' || *p == '\t') ++p;
        unsigned long b = a;
        if (*p == '-') {
            ++p;
            while (*p == ' ' || *p == '\t') ++p;
            char* end2 = nullptr;
            unsigned long v = strtoul(p, &end2, 10);
            if (end2 != p) {
                b = v;
                p = end2;
            }
        }
        if (a <= b && a < kMaxRemapCpus) {
            unsigned long hi = std::min<unsigned long>(b, kMaxRemapCpus - 1u);
            for (unsigned long c = a; c <= hi; ++c) {
                seen[c] = true;
            }
        }
        while (*p && *p != ',') ++p;
    }
    size_t cnt = 0u;
    for (size_t c = 0u; c < kMaxRemapCpus && cnt < cap; ++c) {
        if (seen[c]) out[cnt++] = (uint32_t)c;
    }
    return cnt;
}

static void resolve_real_affinity_fns() noexcept {
    if (!g_real_sched_setaffinity) {
        void* p = dlvsym(RTLD_NEXT, "sched_setaffinity", "GLIBC_2.3.4");
        g_real_sched_setaffinity = (PfnSchedSetAffinity)(p ? p : dlsym(RTLD_NEXT, "sched_setaffinity"));
    }
    if (!g_real_sched_getaffinity) {
        void* p = dlvsym(RTLD_NEXT, "sched_getaffinity", "GLIBC_2.3.4");
        g_real_sched_getaffinity = (PfnSchedGetAffinity)(p ? p : dlsym(RTLD_NEXT, "sched_getaffinity"));
    }
    if (!g_real_pthread_setaffinity_np) {
        void* p = dlvsym(RTLD_NEXT, "pthread_setaffinity_np", "GLIBC_2.34");
        if (!p) p = dlvsym(RTLD_NEXT, "pthread_setaffinity_np", "GLIBC_2.3.4");
        g_real_pthread_setaffinity_np = (PfnPthreadSetAffinity)(p ? p : dlsym(RTLD_NEXT, "pthread_setaffinity_np"));
    }
    if (!g_real_pthread_getaffinity_np) {
        void* p = dlvsym(RTLD_NEXT, "pthread_getaffinity_np", "GLIBC_2.32");
        if (!p) p = dlvsym(RTLD_NEXT, "pthread_getaffinity_np", "GLIBC_2.3.4");
        g_real_pthread_getaffinity_np = (PfnPthreadGetAffinity)(p ? p : dlsym(RTLD_NEXT, "pthread_getaffinity_np"));
    }
    if (!g_real_pthread_attr_setaffinity_np) {
        void* p = dlvsym(RTLD_NEXT, "pthread_attr_setaffinity_np", "GLIBC_2.32");
        if (!p) p = dlvsym(RTLD_NEXT, "pthread_attr_setaffinity_np", "GLIBC_2.3.4");
        g_real_pthread_attr_setaffinity_np = (PfnPthreadAttrSetAffinity)(p ? p : dlsym(RTLD_NEXT, "pthread_attr_setaffinity_np"));
    }
    if (!g_real_pthread_attr_getaffinity_np) {
        void* p = dlvsym(RTLD_NEXT, "pthread_attr_getaffinity_np", "GLIBC_2.34");
        if (!p) p = dlvsym(RTLD_NEXT, "pthread_attr_getaffinity_np", "GLIBC_2.3.4");
        g_real_pthread_attr_getaffinity_np = (PfnPthreadAttrGetAffinity)(p ? p : dlsym(RTLD_NEXT, "pthread_attr_getaffinity_np"));
    }
}

struct ScopedCpuSet {
    cpu_set_t stack_buf{};
    cpu_set_t* ptr = nullptr;
    size_t bytes = 0u;
    bool heap = false;

    explicit ScopedCpuSet(size_t ncpus) noexcept {
        if (ncpus <= CPU_SETSIZE) {
            ptr = &stack_buf;
            bytes = sizeof(stack_buf);
            CPU_ZERO_S(bytes, ptr);
        } else {
            ptr = CPU_ALLOC(ncpus);
            bytes = CPU_ALLOC_SIZE(ncpus);
            heap = true;
            if (ptr) CPU_ZERO_S(bytes, ptr);
        }
    }
    ~ScopedCpuSet() {
        if (heap && ptr) CPU_FREE(ptr);
    }
    ScopedCpuSet(const ScopedCpuSet&) = delete;
    ScopedCpuSet& operator=(const ScopedCpuSet&) = delete;
};

static void cpu_remap_do_init() noexcept {
    resolve_real_affinity_fns();
    g_cpu_remap.active = false;
    g_cpu_remap.translate_get = false;
    g_cpu_remap.n_phys = 0u;
    g_cpu_remap.max_phys = 0u;
    g_cpu_remap.phys_set_cpus = CPU_SETSIZE;
    g_cpu_remap.phys_set_bytes = sizeof(cpu_set_t);
    for (size_t i = 0u; i < kMaxRemapCpus; ++i) g_cpu_remap.phys_to_log[i] = -1;

    const char* env = getenv("SMRAST_CPU_REMAP_RANGE");
    if (!env || !*env) return;
    size_t cnt = parse_cpu_remap_range_str(env, g_cpu_remap.phys_cpus, kMaxRemapCpus);
    if (cnt == 0u) return;

    g_cpu_remap.n_phys = cnt;
    g_cpu_remap.max_phys = g_cpu_remap.phys_cpus[cnt - 1u];
    for (size_t i = 0u; i < cnt; ++i) {
        g_cpu_remap.phys_to_log[g_cpu_remap.phys_cpus[i]] = (int32_t)i;
    }
    size_t need_cpus = ((size_t)g_cpu_remap.max_phys + 64u) & ~size_t(63u);
    g_cpu_remap.phys_set_cpus = std::max<size_t>(1024u, need_cpus);
    g_cpu_remap.phys_set_bytes = CPU_ALLOC_SIZE(g_cpu_remap.phys_set_cpus);
    {
        char exe_buf[512]{};
        ssize_t nexe = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1u);
        if (nexe > 0) {
            exe_buf[nexe] = '\0';
            const char* slash = strrchr(exe_buf, '/');
            const char* base = slash ? (slash + 1) : exe_buf;
            // ONLY wineserver packs sched_getaffinity into a 64-bit Win32 affinity_t (bits 0..63).
            // Native Linux drivers inside the game process (especially libnvidia-glcore.so) read
            // sched_getaffinity() and pass the result directly into dlvsym(libpthread, "pthread_setaffinity_np")
            // bypassing LD_PRELOAD; returning logical 0..N-1 to libnvidia-glcore pins GameThread/workers
            // onto physical CPUs 0..N-1 instead of phys_cpus! Returning real phys_cpus keeps them 100% isolated.
            g_cpu_remap.translate_get = (strcmp(base, "wineserver") == 0);
        }
    }
    g_cpu_remap.active = true;

    // Pin process/thread onto phys_cpus immediately so even threads spawned before
    // Wine invokes sched_setaffinity stay strictly on the assigned physical slice.
    ScopedCpuSet init_mask(g_cpu_remap.phys_set_cpus);
    if (init_mask.ptr) {
        for (size_t i = 0u; i < cnt; ++i) {
            CPU_SET_S((size_t)g_cpu_remap.phys_cpus[i], init_mask.bytes, init_mask.ptr);
        }
        (void)call_real_sched_setaffinity(0, init_mask.bytes, init_mask.ptr);
    }
}

static void cpu_remap_init_once() noexcept {
    pthread_once(&g_cpu_remap_once, cpu_remap_do_init);
}

static bool cpu_remap_translate_set_mask(
    size_t in_bytes, const cpu_set_t* in_mask, size_t out_bytes, cpu_set_t* out_mask) noexcept {
    if (!in_mask || in_bytes == 0u || !out_mask || g_cpu_remap.n_phys == 0u) return false;
    const size_t n = g_cpu_remap.n_phys;
    const size_t in_bits = in_bytes * 8u;
    bool has_any = false;
    bool all_logical = true;
    bool all_in_phys = true;
    for (size_t k = 0; k < in_bits; ++k) {
        if (!CPU_ISSET_S(k, in_bytes, in_mask)) continue;
        has_any = true;
        if (k >= n) all_logical = false;
        if (k >= kMaxRemapCpus || g_cpu_remap.phys_to_log[k] < 0) {
            all_in_phys = false;
        }
    }
    if (!has_any) return false;
    CPU_ZERO_S(out_bytes, out_mask);
    if (!all_logical && all_in_phys) {
        // Caller already supplied a physical mask strictly within phys_cpus (e.g. 240-263).
        for (size_t k = 0; k < in_bits; ++k) {
            if (CPU_ISSET_S(k, in_bytes, in_mask) && k < out_bytes * 8u) {
                CPU_SET_S(k, out_bytes, out_mask);
            }
        }
        return true;
    }
    // Logical mask (0..N-1) or wide mask (0..63): map each bit k -> phys_cpus[k % N].
    for (size_t k = 0; k < in_bits; ++k) {
        if (CPU_ISSET_S(k, in_bytes, in_mask)) {
            uint32_t pc = g_cpu_remap.phys_cpus[k % n];
            if ((size_t)pc < out_bytes * 8u) {
                CPU_SET_S((size_t)pc, out_bytes, out_mask);
            }
        }
    }
    return true;
}

static void cpu_remap_translate_get_mask(
    size_t phys_bytes, const cpu_set_t* phys_mask, size_t out_bytes, cpu_set_t* out_mask) noexcept {
    memset(out_mask, 0, out_bytes);
    const size_t n = g_cpu_remap.n_phys;
    const size_t out_bits = out_bytes * 8u;
    bool any_mapped = false;
    for (size_t i = 0; i < n; ++i) {
        uint32_t pc = g_cpu_remap.phys_cpus[i];
        if ((size_t)pc < phys_bytes * 8u && CPU_ISSET_S((size_t)pc, phys_bytes, phys_mask)) {
            if (i < out_bits) CPU_SET_S(i, out_bytes, out_mask);
            any_mapped = true;
        }
    }
    if (!any_mapped) {
        size_t copy_bytes = std::min(phys_bytes, out_bytes);
        memcpy(out_mask, phys_mask, copy_bytes);
    }
}

static int cpu_remap_pthread_setaffinity_impl(
    pthread_t thread, size_t cpusetsize, const cpu_set_t* cpuset) noexcept {
    cpu_remap_init_once();
    if (!g_real_pthread_setaffinity_np) return ENOSYS;
    if (g_cpu_remap.active && cpuset && cpusetsize > 0u) {
        ScopedCpuSet mapped(g_cpu_remap.phys_set_cpus);
        if (mapped.ptr && cpu_remap_translate_set_mask(cpusetsize, cpuset, mapped.bytes, mapped.ptr)) {
            return g_real_pthread_setaffinity_np(thread, mapped.bytes, mapped.ptr);
        }
    }
    return g_real_pthread_setaffinity_np(thread, cpusetsize, cpuset);
}

static int cpu_remap_pthread_getaffinity_impl(
    pthread_t thread, size_t cpusetsize, cpu_set_t* cpuset) noexcept {
    cpu_remap_init_once();
    if (!g_real_pthread_getaffinity_np) return ENOSYS;
    if (g_cpu_remap.active && g_cpu_remap.translate_get && cpuset && cpusetsize > 0u) {
        ScopedCpuSet phys(g_cpu_remap.phys_set_cpus);
        if (phys.ptr) {
            int r = g_real_pthread_getaffinity_np(thread, phys.bytes, phys.ptr);
            if (r != 0) return r;
            cpu_remap_translate_get_mask(phys.bytes, phys.ptr, cpusetsize, cpuset);
            return 0;
        }
    }
    return g_real_pthread_getaffinity_np(thread, cpusetsize, cpuset);
}

static int cpu_remap_pthread_attr_setaffinity_impl(
    pthread_attr_t* attr, size_t cpusetsize, const cpu_set_t* cpuset) noexcept {
    cpu_remap_init_once();
    if (!g_real_pthread_attr_setaffinity_np) return ENOSYS;
    if (g_cpu_remap.active && cpuset && cpusetsize > 0u) {
        ScopedCpuSet mapped(g_cpu_remap.phys_set_cpus);
        if (mapped.ptr && cpu_remap_translate_set_mask(cpusetsize, cpuset, mapped.bytes, mapped.ptr)) {
            return g_real_pthread_attr_setaffinity_np(attr, mapped.bytes, mapped.ptr);
        }
    }
    return g_real_pthread_attr_setaffinity_np(attr, cpusetsize, cpuset);
}

static int cpu_remap_pthread_attr_getaffinity_impl(
    const pthread_attr_t* attr, size_t cpusetsize, cpu_set_t* cpuset) noexcept {
    cpu_remap_init_once();
    if (!g_real_pthread_attr_getaffinity_np) return ENOSYS;
    if (g_cpu_remap.active && g_cpu_remap.translate_get && cpuset && cpusetsize > 0u) {
        ScopedCpuSet phys(g_cpu_remap.phys_set_cpus);
        if (phys.ptr) {
            int r = g_real_pthread_attr_getaffinity_np(attr, phys.bytes, phys.ptr);
            if (r != 0) return r;
            cpu_remap_translate_get_mask(phys.bytes, phys.ptr, cpusetsize, cpuset);
            return 0;
        }
    }
    return g_real_pthread_attr_getaffinity_np(attr, cpusetsize, cpuset);
}

static inline uint64_t real_mono_ns() {
    struct timespec ts{};
    syscall(SYS_clock_gettime, CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t real_rt_ns() {
    struct timespec ts{};
    syscall(SYS_clock_gettime, CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t real_mono_ns_vdso() {
    struct timespec ts{};
    if (__builtin_expect(g_real_clock_gettime != nullptr, 1)) {
        g_real_clock_gettime(CLOCK_MONOTONIC, &ts);
    } else {
        syscall(SYS_clock_gettime, CLOCK_MONOTONIC, &ts);
    }
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

// --- Lock-free RDTSC/RDTSCP virtualization state (PR_SET_TSC = PR_TSC_SIGSEGV, armed on Present via tgkill) ---
static std::atomic<bool> g_tsc_want{false};
static std::atomic<bool> g_tsc_trap_active{false};
static std::atomic<bool> g_atomic_locked{false};
static uint64_t g_stall_unlock_ns = 3000ULL * 1000000ULL; // 3 seconds default (override via SMRAST_VCLOCK_STALL_MS)
static std::atomic<uint64_t> g_atomic_last_present_real{0};
static std::atomic<uint64_t> g_atomic_tsc{0};
static std::atomic<uint32_t> g_tsc_intra{0};
static std::atomic<uint64_t> g_tsc_win_traps{0};
static std::atomic<uint64_t> g_tsc_lin_traps{0};
static uint64_t g_tsc_hz = 3000000000ULL;
static uint64_t g_tsc_base_tsc = 0;
static uint64_t g_tsc_base_vns = 0;
static struct sigaction g_chained_segv_sa{};
static std::mutex g_sig_mtx;

static void tsc_arm_thread_handler(int) {
    prctl(PR_SET_TSC, PR_TSC_SIGSEGV, 0, 0, 0);
}

static void tsc_enable_all_threads_once() {
    if (!g_tsc_want.load(std::memory_order_acquire)) return;
    bool expected = false;
    if (!g_tsc_trap_active.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) return;
    int arm_sig = SIGRTMAX - 2;
    struct sigaction asa{};
    asa.sa_handler = tsc_arm_thread_handler;
    asa.sa_flags = SA_RESTART;
    sigemptyset(&asa.sa_mask);
    if (g_real_sigaction) g_real_sigaction(arm_sig, &asa, nullptr);
    pid_t pid = getpid();
    pid_t self_tid = (pid_t)syscall(SYS_gettid);
    int n_armed = 1;
    prctl(PR_SET_TSC, PR_TSC_SIGSEGV, 0, 0, 0);
    if (DIR* d = opendir("/proc/self/task")) {
        while (struct dirent* e = readdir(d)) {
            if (e->d_name[0] < '0' || e->d_name[0] > '9') continue;
            pid_t tid = (pid_t)atoi(e->d_name);
            if (tid > 0 && tid != self_tid) {
                if (syscall(SYS_tgkill, pid, tid, arm_sig) == 0) n_armed++;
            }
        }
        closedir(d);
    }
    fprintf(stderr, "[SmVClock] Armed PR_SET_TSC (PR_TSC_SIGSEGV) across %d threads (%.3f GHz)\n",
            n_armed, (double)g_tsc_hz / 1e9);
}

static inline uint64_t raw_rdtsc_now(uint32_t* out_aux = nullptr) {
    uint32_t lo = 0, hi = 0, aux = 0;
    if (out_aux) {
        __asm__ volatile("rdtscp" : "=a"(lo), "=d"(hi), "=c"(aux));
        *out_aux = aux;
    } else {
        __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi));
    }
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static inline uint64_t read_real_tsc_safe(uint32_t* out_aux = nullptr) {
    if (g_tsc_trap_active.load(std::memory_order_acquire)) {
        prctl(PR_SET_TSC, PR_TSC_ENABLE, 0, 0, 0);
        uint64_t t = raw_rdtsc_now(out_aux);
        prctl(PR_SET_TSC, PR_TSC_SIGSEGV, 0, 0, 0);
        return t;
    }
    return raw_rdtsc_now(out_aux);
}

static void vclock_sigsegv_handler(int sig, siginfo_t* si, void* uctx) {
    if (g_tsc_trap_active.load(std::memory_order_acquire) &&
        si && (si->si_code == SI_KERNEL || si->si_addr == nullptr) && uctx) {
        auto* uc = reinterpret_cast<ucontext_t*>(uctx);
        const uint8_t* rip = reinterpret_cast<const uint8_t*>(uc->uc_mcontext.gregs[REG_RIP]);
        int insn_len = 0;
        bool is_rdtscp = false;
        if (rip[0] == 0x0f && rip[1] == 0x31) {
            insn_len = 2;
        } else if (rip[0] == 0x0f && rip[1] == 0x01 && rip[2] == 0xf9) {
            insn_len = 3;
            is_rdtscp = true;
        }
        if (insn_len > 0) {
            bool is_win_pe = ((uintptr_t)rip < 0x700000000000ULL);
            uint64_t val = 0;
            uint32_t aux = 0;
            static thread_local uint32_t tl_lin_consec = 0u;
            if (is_win_pe && g_atomic_locked.load(std::memory_order_acquire)) {
                tl_lin_consec = 0u;
                g_tsc_win_traps.fetch_add(1, std::memory_order_relaxed);
                uint32_t bump = g_tsc_intra.fetch_add(1, std::memory_order_relaxed);
                if ((bump & 4095u) == 0u) {
                    uint64_t rnow = real_mono_ns();
                    uint64_t lp = g_atomic_last_present_real.load(std::memory_order_acquire);
                    if (lp > 0 && rnow > lp && (rnow - lp) > g_stall_unlock_ns) {
                        g_atomic_locked.store(false, std::memory_order_release);
                    }
                }
                if (bump > 100000u) bump = 100000u;
                val = g_atomic_tsc.load(std::memory_order_acquire) + (uint64_t)bump;
            } else {
                g_tsc_lin_traps.fetch_add(1, std::memory_order_relaxed);
                prctl(PR_SET_TSC, PR_TSC_ENABLE, 0, 0, 0);
                val = raw_rdtsc_now(is_rdtscp ? &aux : nullptr);
                // Pure native Linux/driver/VKD3D threads (never executing Win32 PE code)
                // auto-disarm PR_TSC_SIGSEGV after 8 consecutive traps to prevent
                // 185-254 thread SIGSEGV+prctl livelock.
                if (!is_win_pe && ++tl_lin_consec >= 8u) {
                    // Leave PR_TSC_ENABLE active permanently on this native Linux thread
                } else {
                    prctl(PR_SET_TSC, PR_TSC_SIGSEGV, 0, 0, 0);
                }
            }
            uc->uc_mcontext.gregs[REG_RAX] = (greg_t)(val & 0xFFFFFFFFULL);
            uc->uc_mcontext.gregs[REG_RDX] = (greg_t)(val >> 32);
            if (is_rdtscp) uc->uc_mcontext.gregs[REG_RCX] = (greg_t)aux;
            uc->uc_mcontext.gregs[REG_RIP] += insn_len;
            return;
        }
    }
    if ((g_chained_segv_sa.sa_flags & SA_SIGINFO) && g_chained_segv_sa.sa_sigaction) {
        g_chained_segv_sa.sa_sigaction(sig, si, uctx);
        return;
    }
    if (g_chained_segv_sa.sa_handler != SIG_DFL && g_chained_segv_sa.sa_handler != SIG_IGN && g_chained_segv_sa.sa_handler) {
        g_chained_segv_sa.sa_handler(sig);
        return;
    }
    struct sigaction dfl{};
    dfl.sa_handler = SIG_DFL;
    if (g_real_sigaction) g_real_sigaction(SIGSEGV, &dfl, nullptr);
    raise(SIGSEGV);
}

static void tsc_sync_locked(uint64_t vns, bool entering_lock) {
    if (!g_tsc_want.load(std::memory_order_acquire)) return;
    if (entering_lock || g_tsc_base_tsc == 0) {
        g_tsc_base_tsc = read_real_tsc_safe(nullptr);
        g_tsc_base_vns = vns;
        g_atomic_tsc.store(g_tsc_base_tsc, std::memory_order_release);
        g_tsc_intra.store(0, std::memory_order_relaxed);
        g_atomic_locked.store(true, std::memory_order_release);
        tsc_enable_all_threads_once();
        return;
    }
    uint64_t elapsed_ns = (vns > g_tsc_base_vns) ? (vns - g_tsc_base_vns) : 0ULL;
    uint64_t vtsc = g_tsc_base_tsc + (uint64_t)(((__uint128_t)elapsed_ns * g_tsc_hz) / 1000000000ULL);
    g_atomic_tsc.store(vtsc, std::memory_order_release);
    g_tsc_intra.store(0, std::memory_order_relaxed);
    g_atomic_locked.store(true, std::memory_order_release);
}

// --- Process filter (matches SMRAST_CALLLOG_PROC so wineserver/helpers stay untouched!) ---
static bool g_proc_enabled = false;
static uint32_t g_vfps = 0;
static uint64_t g_lock_start_frame = 1;
static uint64_t g_spin_unblock_ns = 2ULL * 1000000ULL;
static uint32_t g_spin_qpc_thresh = 8192u;
static uint64_t g_spin_step_ns = 100000ULL;
static bool g_audio_enabled = false;
static char g_out_dir[512]{};
static char g_arm_file[512]{};
static bool g_armed = true;
static smrast::capture::VClockCore g_vcore;

// --- ntdll.so executable code segment cache (lock-free read on clock_gettime hot path) ---
struct AddrRange { uintptr_t lo, hi; };
static constexpr int kMaxNtdllRanges = 8;
static AddrRange g_ntdll_ranges[kMaxNtdllRanges]{};
static std::atomic<int> g_ntdll_count{0};
static std::atomic<uint32_t> g_ntdll_probe_ctr{0};
static std::mutex g_ntdll_mtx;

static int phdr_cb(struct dl_phdr_info* info, size_t, void* data) {
    if (!info->dlpi_name || !strstr(info->dlpi_name, "ntdll.so")) return 0;
    auto* out = reinterpret_cast<std::vector<AddrRange>*>(data);
    for (int i = 0; i < info->dlpi_phnum; ++i) {
        if (info->dlpi_phdr[i].p_type == PT_LOAD && (info->dlpi_phdr[i].p_flags & PF_X)) {
            uintptr_t lo = (uintptr_t)info->dlpi_addr + (uintptr_t)info->dlpi_phdr[i].p_vaddr;
            uintptr_t hi = lo + (uintptr_t)info->dlpi_phdr[i].p_memsz;
            out->push_back({lo, hi});
        }
    }
    return 0;
}

static void refresh_ntdll_ranges() {
    std::lock_guard<std::mutex> lk(g_ntdll_mtx);
    if (g_ntdll_count.load(std::memory_order_acquire) > 0) return;
    std::vector<AddrRange> found;
    dl_iterate_phdr(phdr_cb, &found);
    if (!found.empty()) {
        int n = std::min((int)found.size(), kMaxNtdllRanges);
        for (int i = 0; i < n; ++i) g_ntdll_ranges[i] = found[i];
        g_ntdll_count.store(n, std::memory_order_release);
        fprintf(stderr, "[SmVClock] Locked onto ntdll.so (%d exec segs, base=0x%llx..0x%llx) target_fps=%u audio=%d\n",
                n, (unsigned long long)found[0].lo, (unsigned long long)found[0].hi, g_vfps, (int)g_audio_enabled);
    }
}

static inline bool is_ntdll_caller(void* ret_addr) {
    int n = g_ntdll_count.load(std::memory_order_acquire);
    if (__builtin_expect(n == 0, 0)) {
        uint32_t c = g_ntdll_probe_ctr.fetch_add(1u, std::memory_order_relaxed);
        if ((c & 255u) == 0u) refresh_ntdll_ranges();
        n = g_ntdll_count.load(std::memory_order_acquire);
        if (n == 0) return false;
    }
    uintptr_t a = (uintptr_t)ret_addr;
    for (int i = 0; i < n; ++i) {
        if (a >= g_ntdll_ranges[i].lo && a < g_ntdll_ranges[i].hi) return true;
    }
    return false;
}

// --- Private memfd-backed KUSER_SHARED_DATA @ 0x7ffe0000 ---
struct KusdState {
    std::mutex mtx;
    int kusd_fd = -1;
    uint8_t* kusd_rw = nullptr;
    bool kusd_tried = false;
    uint64_t kusd_base_vns = 0;
    uint64_t kusd_base_sys100 = 0;
    uint64_t kusd_base_int100 = 0;
    uint64_t kusd_base_tick_ms = 0;
    uint64_t kusd_last_written_vns = 0;
};
static KusdState g_kusd;

static inline uint64_t read_ksystem_time(const uint8_t* base, size_t off) {
    uint32_t hi1, lo, hi2;
    do {
        hi1 = *reinterpret_cast<const volatile uint32_t*>(base + off + 4);
        std::atomic_thread_fence(std::memory_order_acquire);
        lo  = *reinterpret_cast<const volatile uint32_t*>(base + off + 0);
        std::atomic_thread_fence(std::memory_order_acquire);
        hi2 = *reinterpret_cast<const volatile uint32_t*>(base + off + 8);
    } while (hi1 != hi2);
    return ((uint64_t)hi1 << 32) | (uint64_t)lo;
}

static inline void write_ksystem_time(uint8_t* base, size_t off, uint64_t val) {
    uint32_t lo = (uint32_t)(val & 0xFFFFFFFFULL);
    uint32_t hi = (uint32_t)(val >> 32);
    *reinterpret_cast<volatile uint32_t*>(base + off + 8) = hi; // High2Time
    std::atomic_thread_fence(std::memory_order_release);
    *reinterpret_cast<volatile uint32_t*>(base + off + 0) = lo; // LowPart
    std::atomic_thread_fence(std::memory_order_release);
    *reinterpret_cast<volatile uint32_t*>(base + off + 4) = hi; // High1Time
}

static void kusd_update_locked(uint64_t vns) {
    if (!g_kusd.kusd_rw) return;
    if (vns <= g_kusd.kusd_last_written_vns) return;
    g_kusd.kusd_last_written_vns = vns;
    uint64_t elapsed_ns = (vns > g_kusd.kusd_base_vns) ? (vns - g_kusd.kusd_base_vns) : 0ULL;
    uint64_t sys100  = g_kusd.kusd_base_sys100 + (elapsed_ns / 100ULL);
    uint64_t int100  = g_kusd.kusd_base_int100 + (elapsed_ns / 100ULL);
    uint64_t tick_ms = g_kusd.kusd_base_tick_ms + (elapsed_ns / 1000000ULL);
    // Exact Wine wineserver::set_current_time offsets:
    //   +0x014 SystemTime, +0x008 InterruptTime, +0x320 TickCount, +0x000 TickCountLowDeprecated
    write_ksystem_time(g_kusd.kusd_rw, 0x014, sys100);
    write_ksystem_time(g_kusd.kusd_rw, 0x008, int100);
    write_ksystem_time(g_kusd.kusd_rw, 0x320, tick_ms);
    *reinterpret_cast<volatile uint32_t*>(g_kusd.kusd_rw + 0x000) = (uint32_t)(tick_ms & 0xFFFFFFFFULL);
}

static void kusd_try_update(uint64_t vns) {
    std::unique_lock<std::mutex> lk(g_kusd.mtx, std::try_to_lock);
    if (lk.owns_lock()) kusd_update_locked(vns);
    if (g_tsc_want.load(std::memory_order_acquire) && g_tsc_base_tsc != 0 && vns > g_tsc_base_vns) {
        uint64_t elapsed_ns = vns - g_tsc_base_vns;
        uint64_t vtsc = g_tsc_base_tsc + (uint64_t)(((__uint128_t)elapsed_ns * g_tsc_hz) / 1000000000ULL);
        g_atomic_tsc.store(vtsc, std::memory_order_release);
    }
}

static void kusd_attach_and_update(uint64_t vns) {
    std::lock_guard<std::mutex> lk(g_kusd.mtx);
    if (!g_kusd.kusd_tried) {
        g_kusd.kusd_tried = true;
        const uintptr_t kKusdAddr = 0x7ffe0000ULL;
        unsigned char vec = 0;
        if (mincore(reinterpret_cast<void*>(kKusdAddr), 4096, &vec) == 0) {
            int fd = memfd_create("smrast_kusd", MFD_CLOEXEC);
            if (fd >= 0) {
                if (ftruncate(fd, 4096) == 0) {
                    void* rw = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                    if (rw != MAP_FAILED) {
                        const uint8_t* src = reinterpret_cast<const uint8_t*>(kKusdAddr);
                        std::memcpy(rw, src, 4096);
                        uint64_t sys100  = read_ksystem_time(src, 0x014);
                        uint64_t int100  = read_ksystem_time(src, 0x008);
                        uint64_t tick_ms = read_ksystem_time(src, 0x320);
                        void* ro = mmap(reinterpret_cast<void*>(kKusdAddr), 4096, PROT_READ, MAP_SHARED | MAP_FIXED, fd, 0);
                        if (ro != MAP_FAILED) {
                            g_kusd.kusd_fd = fd;
                            g_kusd.kusd_rw = reinterpret_cast<uint8_t*>(rw);
                            g_kusd.kusd_base_vns = vns;
                            g_kusd.kusd_base_sys100 = sys100;
                            g_kusd.kusd_base_int100 = int100;
                            g_kusd.kusd_base_tick_ms = tick_ms;
                            g_kusd.kusd_last_written_vns = 0;
                            fprintf(stderr, "[SmVClock] Virtualized KUSER_SHARED_DATA @ 0x7ffe0000 (tick_ms=%llu int100=%llu)\n",
                                    (unsigned long long)tick_ms, (unsigned long long)int100);
                        } else {
                            munmap(rw, 4096);
                            close(fd);
                        }
                    } else {
                        close(fd);
                    }
                } else {
                    close(fd);
                }
            }
        }
    }
    kusd_update_locked(vns);
}

static uint64_t vclock_query_ns_fast(bool is_rt) {
    return g_vcore.query_ns(
        is_rt,
        []() { return real_mono_ns_vdso(); },
        []() { return real_rt_ns(); },
        [](uint64_t sc, uint64_t elapsed_ns, uint64_t lf) {
            g_atomic_locked.store(false, std::memory_order_release);
            fprintf(stderr, "[SmVClock] STALL_UNLOCK #%llu after %.2fs without Present (total_locked_f=%llu spin_unblocks=%llu)\n",
                    (unsigned long long)sc,
                    (double)elapsed_ns / 1e9,
                    (unsigned long long)lf,
                    (unsigned long long)g_vcore.spin_unblock_count());
        },
        [](uint64_t vns) { kusd_try_update(vns); });
}

static uint64_t vclock_query_ns() {
    return vclock_query_ns_fast(false);
}

static uint64_t vclock_query_rt_ns() {
    return vclock_query_ns_fast(true);
}

static void vclock_disarm_to_free() {
    g_vcore.disarm_to_free(
        []() { return real_mono_ns_vdso(); },
        []() { return real_rt_ns(); },
        [](uint64_t vns) {
            std::lock_guard<std::mutex> lk(g_kusd.mtx);
            kusd_update_locked(vns);
        });
    g_atomic_locked.store(false, std::memory_order_release);
}

static uint64_t vclock_step_present() {
    const uint64_t rnow = real_mono_ns_vdso();
    g_atomic_last_present_real.store(rnow, std::memory_order_release);
    return g_vcore.step_present(
        [rnow]() { return rnow; },
        []() { return real_rt_ns(); },
        [](uint64_t vns, bool just_locked, uint64_t lf) {
            g_atomic_locked.store(true, std::memory_order_release);
            kusd_attach_and_update(vns);
            tsc_sync_locked(vns, just_locked);
            if ((lf % 60ULL) == 0ULL) {
                fprintf(stderr, "[SmVClock] Stats locked_f=%llu qpc=%llu rt=%llu spin_unblocks=%llu tsc_win=%llu tsc_lin=%llu\n",
                        (unsigned long long)lf,
                        (unsigned long long)g_vcore.qpc_intercepts(),
                        (unsigned long long)g_vcore.rt_intercepts(),
                        (unsigned long long)g_vcore.spin_unblock_count(),
                        (unsigned long long)g_tsc_win_traps.load(),
                        (unsigned long long)g_tsc_lin_traps.load());
            }
        });
}

// =============================================================================
// PulseAudio ABI structs & Frame-Locked Virtual Audio Sink
// =============================================================================
struct PaSampleSpec {
    int format;       // 3 = S16LE, 5 = FLOAT32LE, 7 = S32LE
    uint32_t rate;
    uint8_t channels;
};

struct PaBufferAttr {
    uint32_t maxlength;
    uint32_t tlength;
    uint32_t prebuf;
    uint32_t minreq;
    uint32_t fragsize;
};

struct PaTimingInfo {
    struct timeval timestamp;
    int synchronized_clocks;
    uint64_t sink_usec;
    uint64_t source_usec;
    uint64_t transport_usec;
    int playing;
    int write_index_corrupt;
    int64_t write_index;
    int read_index_corrupt;
    int64_t read_index;
    uint64_t configured_sink_usec;
    uint64_t configured_source_usec;
    int64_t since_underrun;
};

static constexpr int kPaSampleU8        = 0;
static constexpr int kPaSampleS16LE     = 3;
static constexpr int kPaSampleFloat32LE = 5;
static constexpr int kPaSampleS32LE     = 7;
static constexpr int kPaStreamStartCorked = 0x0001;

using PfnPaStreamNew        = void*(*)(void*, const char*, const PaSampleSpec*, const void*);
using PfnPaStreamNewProp    = void*(*)(void*, const char*, const PaSampleSpec*, const void*, void*);
using PfnPaStreamConnPlay   = int(*)(void*, const char*, const PaBufferAttr*, int, const void*, void*);
using PfnPaStreamUnref      = void(*)(void*);
using PfnPaStreamWrite      = int(*)(void*, const void*, size_t, void(*)(void*), int64_t, int);
using PfnPaStreamWritable   = size_t(*)(const void*);
using PfnPaStreamCork       = void*(*)(void*, int, void(*)(void*, int, void*), void*);
using PfnPaStreamIsCorked   = int(*)(const void*);
using PfnPaStreamDisconnect = int(*)(void*);
using PfnPaStreamFlush      = void*(*)(void*, void(*)(void*, int, void*), void*);
using PfnPaStreamGetTime    = int(*)(const void*, uint64_t*);
using PfnPaStreamGetTiming  = const PaTimingInfo*(*)(void*);
using PfnPaStreamUpdTiming  = void*(*)(void*, void(*)(void*, int, void*), void*);
using PfnPaStreamUpdRate    = void*(*)(void*, uint32_t, void(*)(void*, int, void*), void*);
using PfnPaStreamSetWriteCb = void(*)(void*, void(*)(void*, size_t, void*), void*);
using PfnPaRtclockNow       = uint64_t(*)();
using PfnPaTimeEventCb      = void(*)(void*, void*, const struct timeval*, void*);
using PfnPaCtxRttimeNew     = void*(*)(void*, uint64_t, PfnPaTimeEventCb, void*);
using PfnPaCtxRttimeRestart = void(*)(void*, void*, uint64_t);

struct PulseRealApi {
    PfnPaStreamNew stream_new = nullptr;
    PfnPaStreamNewProp stream_new_prop = nullptr;
    PfnPaStreamConnPlay stream_conn_play = nullptr;
    PfnPaStreamUnref stream_unref = nullptr;
    PfnPaStreamWrite stream_write = nullptr;
    PfnPaStreamWritable stream_writable = nullptr;
    PfnPaStreamCork stream_cork = nullptr;
    PfnPaStreamIsCorked stream_is_corked = nullptr;
    PfnPaStreamDisconnect stream_disconnect = nullptr;
    PfnPaStreamFlush stream_flush = nullptr;
    PfnPaStreamGetTime stream_get_time = nullptr;
    PfnPaStreamGetTiming stream_get_timing = nullptr;
    PfnPaStreamUpdTiming stream_upd_timing = nullptr;
    PfnPaStreamUpdRate stream_upd_rate = nullptr;
    PfnPaStreamSetWriteCb stream_set_write_cb = nullptr;
    PfnPaRtclockNow rtclock_now = nullptr;
    PfnPaCtxRttimeNew ctx_rttime_new = nullptr;
    PfnPaCtxRttimeRestart ctx_rttime_restart = nullptr;
    void* pa_lib = nullptr;
    bool loaded = false;
    void load() {
        if (loaded) return;
        loaded = true;
        // winepulse.so is dlopen'd RTLD_LOCAL by Wine's ntdll, so libpulse.so.0 is NOT in RTLD_NEXT scope!
        // Grab the already-loaded libpulse.so.0 handle directly via RTLD_NOLOAD (fallback RTLD_LOCAL).
        pa_lib = dlopen("libpulse.so.0", RTLD_LAZY | RTLD_NOLOAD);
        if (!pa_lib) pa_lib = dlopen("libpulse.so.0", RTLD_LAZY | RTLD_LOCAL);
        auto load_pa = [&](const char* sym) -> void* {
            void* p = pa_lib ? dlvsym(pa_lib, sym, "PULSE_0") : nullptr;
            if (!p && pa_lib) p = dlsym(pa_lib, sym);
            if (!p) p = dlvsym(RTLD_NEXT, sym, "PULSE_0");
            return p ? p : dlsym(RTLD_NEXT, sym);
        };
        stream_new          = (PfnPaStreamNew)load_pa("pa_stream_new");
        stream_new_prop     = (PfnPaStreamNewProp)load_pa("pa_stream_new_with_proplist");
        stream_conn_play    = (PfnPaStreamConnPlay)load_pa("pa_stream_connect_playback");
        stream_unref        = (PfnPaStreamUnref)load_pa("pa_stream_unref");
        stream_write        = (PfnPaStreamWrite)load_pa("pa_stream_write");
        stream_writable     = (PfnPaStreamWritable)load_pa("pa_stream_writable_size");
        stream_cork         = (PfnPaStreamCork)load_pa("pa_stream_cork");
        stream_is_corked    = (PfnPaStreamIsCorked)load_pa("pa_stream_is_corked");
        stream_disconnect   = (PfnPaStreamDisconnect)load_pa("pa_stream_disconnect");
        stream_flush        = (PfnPaStreamFlush)load_pa("pa_stream_flush");
        stream_get_time     = (PfnPaStreamGetTime)load_pa("pa_stream_get_time");
        stream_get_timing   = (PfnPaStreamGetTiming)load_pa("pa_stream_get_timing_info");
        stream_upd_timing   = (PfnPaStreamUpdTiming)load_pa("pa_stream_update_timing_info");
        stream_upd_rate     = (PfnPaStreamUpdRate)load_pa("pa_stream_update_sample_rate");
        stream_set_write_cb = (PfnPaStreamSetWriteCb)load_pa("pa_stream_set_write_callback");
        rtclock_now         = (PfnPaRtclockNow)load_pa("pa_rtclock_now");
        ctx_rttime_new      = (PfnPaCtxRttimeNew)load_pa("pa_context_rttime_new");
        ctx_rttime_restart  = (PfnPaCtxRttimeRestart)load_pa("pa_context_rttime_restart");
    }
};
static PulseRealApi g_pa;

// Virtualized PulseAudio rttime timer slots (gates winepulse pa_streams_timer_cb to exact virtual time!)
struct PaTimerSlot {
    bool in_use = false;
    void* ctx = nullptr;
    void* ev = nullptr;
    PfnPaTimeEventCb cb = nullptr;
    void* ud = nullptr;
    uint64_t target_usec = UINT64_MAX;
};
static constexpr int kMaxPaTimers = 64;
static PaTimerSlot g_pa_timers[kMaxPaTimers]{};
static std::mutex g_pa_timer_mtx;
static std::atomic<uint64_t> g_pa_timer_fires{0};
static std::atomic<uint64_t> g_pa_timer_deferred{0};

static inline uint64_t real_pa_now_usec() {
    return g_pa.rtclock_now ? g_pa.rtclock_now() : (real_mono_ns() / 1000ULL);
}

static void vclock_pa_timer_cb(void* api, void* e, const struct timeval* tv, void* ud) {
    auto* slot = reinterpret_cast<PaTimerSlot*>(ud);
    if (!slot) return;
    PfnPaTimeEventCb real_cb = nullptr;
    void* real_ud = nullptr;
    void* ctx = nullptr;
    uint64_t target = UINT64_MAX;
    {
        std::lock_guard<std::mutex> lk(g_pa_timer_mtx);
        real_cb = slot->cb;
        real_ud = slot->ud;
        ctx = slot->ctx;
        target = slot->target_usec;
    }
    if (g_proc_enabled && g_vfps > 0 && g_audio_enabled && g_atomic_locked.load(std::memory_order_acquire) &&
        target != UINT64_MAX) {
        uint64_t vnow_us = vclock_query_ns() / 1000ULL;
        if (vnow_us < target) {
            g_pa_timer_deferred.fetch_add(1, std::memory_order_relaxed);
            if (g_pa.ctx_rttime_restart && ctx && e) {
                g_pa.ctx_rttime_restart(ctx, e, real_pa_now_usec() + 2000ULL);
            }
            return;
        }
    }
    g_pa_timer_fires.fetch_add(1, std::memory_order_relaxed);
    if (real_cb) real_cb(api, e, tv, real_ud);
}

static uint32_t pa_bps(int fmt) {
    switch (fmt) {
        case kPaSampleU8: return 1u;
        case kPaSampleS16LE: return 2u;
        case kPaSampleFloat32LE: case kPaSampleS32LE: return 4u;
        default: return 4u;
    }
}

struct VirtualStream {
    PaSampleSpec ss{kPaSampleFloat32LE, 48000u, 2u};
    bool is_playback = false;
    bool corked = true;
    uint32_t frame_bytes = 8u;
    uint32_t max_buf_frames = 1920u; // 40ms @ 48kHz virtual headroom
    std::deque<float> stereo_q;      // interleaved L, R @ 48kHz
    int64_t write_index = 0;
    int64_t read_index = 0;
    uint64_t consumed_frames = 0;
    PaTimingInfo timing{};
    void (*write_cb)(void*, size_t, void*) = nullptr;
    void* write_ud = nullptr;
};

struct AudioState {
    std::mutex mtx;
    std::unordered_map<const void*, VirtualStream> streams;
    FILE* pcm_f = nullptr;
    bool meta_written = false;
    uint64_t total_samples_written = 0;
    uint64_t sample_rem_num = 0; // exact rational accumulator for non-integer 48000/vfps
    uint64_t last_free_drain_ns = 0;
    static constexpr uint32_t kOutRate = 48000u;

    void ensure_file_locked() {
        if (pcm_f || g_out_dir[0] == '\0') return;
        mkdir(g_out_dir, 0755);
        std::string ppath = std::string(g_out_dir) + "/audio.pcm";
        pcm_f = fopen(ppath.c_str(), "wb");
        if (!meta_written) {
            meta_written = true;
            std::string mpath = std::string(g_out_dir) + "/audio.json";
            FILE* mf = fopen(mpath.c_str(), "w");
            if (mf) {
                uint32_t eff_fps = g_vfps ? g_vfps : 120u;
                fprintf(mf, "{\"sample_rate\":%u,\"channels\":2,\"format\":\"f32le\",\"vfps\":%u,\"samples_per_frame\":%.6f}\n",
                        kOutRate, eff_fps, (double)kOutRate / (double)eff_fps);
                fclose(mf);
            }
        }
    }

    ~AudioState() {
        if (pcm_f) { fflush(pcm_f); fclose(pcm_f); pcm_f = nullptr; }
    }
};
static AudioState g_aud;

static void decode_to_stereo_48k(const PaSampleSpec& ss, const void* data, size_t nbytes, std::deque<float>& out) {
    uint32_t ch = std::max<uint32_t>(1u, ss.channels);
    uint32_t bps = pa_bps(ss.format);
    uint32_t fb = ch * bps;
    if (fb == 0 || nbytes < fb) return;
    size_t nframes = nbytes / fb;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);

    auto read_s = [&](size_t f, uint32_t c) -> float {
        const uint8_t* q = p + f * fb + c * bps;
        switch (ss.format) {
            case kPaSampleFloat32LE: { float v; std::memcpy(&v, q, 4); return v; }
            case kPaSampleS16LE: { int16_t v; std::memcpy(&v, q, 2); return (float)v / 32768.0f; }
            case kPaSampleS32LE: { int32_t v; std::memcpy(&v, q, 4); return (float)((double)v / 2147483648.0); }
            case kPaSampleU8: return ((float)q[0] - 128.0f) / 128.0f;
            default: return 0.0f;
        }
    };

    auto frame_lr = [&](size_t f, float& L, float& R) {
        if (ch == 1u) {
            L = R = read_s(f, 0);
        } else if (ch == 2u) {
            L = read_s(f, 0); R = read_s(f, 1);
        } else if (ch >= 6u) {
            // Standard 5.1/7.1 downmix (FL, FR, FC, LFE, RL, RR [, SL, SR])
            float fl = read_s(f, 0), fr = read_s(f, 1), fc = read_s(f, 2);
            float rl = read_s(f, 4), rr = read_s(f, 5);
            L = fl + 0.7071f * fc + 0.7071f * rl;
            R = fr + 0.7071f * fc + 0.7071f * rr;
            if (ch >= 8u) { L += 0.7071f * read_s(f, 6); R += 0.7071f * read_s(f, 7); }
        } else {
            L = read_s(f, 0); R = read_s(f, 1);
        }
    };

    if (ss.rate == AudioState::kOutRate || ss.rate == 0u) {
        for (size_t f = 0; f < nframes; ++f) {
            float L, R; frame_lr(f, L, R);
            out.push_back(L); out.push_back(R);
        }
    } else {
        // Linear resample to 48kHz
        double ratio = (double)ss.rate / (double)AudioState::kOutRate;
        size_t out_n = (size_t)std::llround((double)nframes / ratio);
        for (size_t i = 0; i < out_n; ++i) {
            double src_f = (double)i * ratio;
            size_t f0 = std::min(nframes - 1, (size_t)src_f);
            size_t f1 = std::min(nframes - 1, f0 + 1);
            float t = (float)(src_f - (double)f0);
            float L0, R0, L1, R1;
            frame_lr(f0, L0, R0); frame_lr(f1, L1, R1);
            out.push_back(L0 + (L1 - L0) * t);
            out.push_back(R0 + (R1 - R0) * t);
        }
    }
}

static void audio_drain_frame(uint64_t& out_start, uint32_t& out_cnt, bool record_to_file) {
    out_start = 0; out_cnt = 0;
    if (!g_audio_enabled) return;
    std::lock_guard<std::mutex> lk(g_aud.mtx);
    uint32_t nsamples = 0;
    if (record_to_file) {
        g_aud.ensure_file_locked();
        uint32_t eff_fps = g_vfps ? g_vfps : 120u;
        uint64_t num = (uint64_t)AudioState::kOutRate + g_aud.sample_rem_num;
        nsamples = (uint32_t)(num / eff_fps);
        g_aud.sample_rem_num = num % eff_fps;
        g_aud.last_free_drain_ns = real_mono_ns();
        out_start = g_aud.total_samples_written;
        out_cnt = nsamples;
    } else {
        // FREE mode (menus/loading before arm): drain at real wall-clock rate so Wwise audio never stalls!
        uint64_t now = real_mono_ns();
        uint64_t dt_ns = (g_aud.last_free_drain_ns > 0 && now > g_aud.last_free_drain_ns)
            ? std::min<uint64_t>(now - g_aud.last_free_drain_ns, 200000000ULL) : 8333333ULL;
        g_aud.last_free_drain_ns = now;
        nsamples = (uint32_t)((dt_ns * AudioState::kOutRate) / 1000000000ULL);
        if (nsamples == 0) nsamples = 400u;
    }
    std::vector<float> mix((size_t)nsamples * 2u, 0.0f);

    for (auto& kv : g_aud.streams) {
        VirtualStream& vs = kv.second;
        if (!vs.is_playback || vs.corked) continue;
        size_t avail_frames = vs.stereo_q.size() / 2u;
        size_t take = std::min<size_t>(avail_frames, nsamples);
        for (size_t i = 0; i < take; ++i) {
            mix[i * 2 + 0] += vs.stereo_q.front(); vs.stereo_q.pop_front();
            mix[i * 2 + 1] += vs.stereo_q.front(); vs.stereo_q.pop_front();
        }
        vs.consumed_frames += nsamples;
        uint64_t rate_scaled = (vs.ss.rate == AudioState::kOutRate || vs.ss.rate == 0u)
            ? nsamples : ((uint64_t)nsamples * vs.ss.rate) / AudioState::kOutRate;
        vs.read_index += (int64_t)(rate_scaled * vs.frame_bytes);
        if (vs.read_index > vs.write_index) vs.read_index = vs.write_index;
    }

    if (record_to_file) {
        for (float& s : mix) {
            if (s > 1.0f) s = 1.0f;
            else if (s < -1.0f) s = -1.0f;
        }
        if (g_aud.pcm_f && !mix.empty()) {
            fwrite(mix.data(), sizeof(float), mix.size(), g_aud.pcm_f);
            if ((g_aud.total_samples_written % 48000u) < nsamples) fflush(g_aud.pcm_f);
        }
        g_aud.total_samples_written += nsamples;
    }
}

extern "C" void smrast_vclock_on_present(uint64_t fid, uint64_t* out_vclock_ns, uint64_t* out_aud_start, uint32_t* out_aud_cnt);

__attribute__((constructor))
static void smrast_vclock_ctor() {
    cpu_remap_init_once();
    void* p_cg = dlvsym(RTLD_NEXT, "clock_gettime", "GLIBC_2.17");
    g_real_clock_gettime = (PfnClockGettime)(p_cg ? p_cg : dlsym(RTLD_NEXT, "clock_gettime"));
    void* p_gt = dlvsym(RTLD_NEXT, "gettimeofday", "GLIBC_2.2.5");
    g_real_gettimeofday = (PfnGettimeofday)(p_gt ? p_gt : dlsym(RTLD_NEXT, "gettimeofday"));
    void* p_sa = dlvsym(RTLD_NEXT, "sigaction", "GLIBC_2.2.5");
    g_real_sigaction = (PfnSigaction)(p_sa ? p_sa : dlsym(RTLD_NEXT, "sigaction"));
    const char* vf = getenv("SMRAST_VIRTUAL_FPS");
    const char* au = getenv("SMRAST_CALLLOG_AUDIO");
    const char* dr = getenv("SMRAST_CALLLOG_DIR");
    if ((!vf || atoi(vf) <= 0) && (!au || atoi(au) == 0)) return;

    if (const char* pf = getenv("SMRAST_CALLLOG_PROC"); pf && *pf) {
        char cmdline[4096]{};
        FILE* cf = fopen("/proc/self/cmdline", "rb");
        size_t n = 0;
        if (cf) { n = fread(cmdline, 1, sizeof(cmdline) - 1, cf); fclose(cf); }
        cmdline[n] = '\0';
        // Skip python/proton/umu/wineserver launchers via argv[0], then match target anywhere in cmdline
        // (because constructor runs in wine64-preloader before Wine overwrites argv[0]!).
        if (strstr(cmdline, "python") || strstr(cmdline, "umu") || strstr(cmdline, "wineserver") ||
            strstr(cmdline, "services.exe") || strstr(cmdline, "explorer.exe") || strstr(cmdline, "wineboot")) return;
        for (size_t i = 0; i < n; ++i) if (cmdline[i] == '\0') cmdline[i] = ' ';
        if (!strstr(cmdline, pf)) return;
    }

    g_proc_enabled = true;
    if (vf && atoi(vf) > 0) g_vfps = (uint32_t)atoi(vf);
    if (const char* sm = getenv("SMRAST_VCLOCK_STALL_MS"); sm && atoi(sm) > 0)
        g_stall_unlock_ns = (uint64_t)atoi(sm) * 1000000ULL;
    if (const char* sf = getenv("SMRAST_VCLOCK_START_FRAME"); sf && atoi(sf) >= 1)
        g_lock_start_frame = (uint64_t)atoi(sf);
    if (const char* su = getenv("SMRAST_VCLOCK_SPIN_UNBLOCK_MS"); su && *su) {
        int v = atoi(su);
        g_spin_unblock_ns = (v > 0) ? ((uint64_t)v * 1000000ULL) : 0ULL;
    }
    if (const char* sq = getenv("SMRAST_VCLOCK_SPIN_QPC_THRESH"); sq && *sq) {
        int v = atoi(sq);
        g_spin_qpc_thresh = (v > 0) ? (uint32_t)v : 0u;
    }
    if (const char* ss = getenv("SMRAST_VCLOCK_SPIN_STEP_US"); ss && *ss) {
        int v = atoi(ss);
        if (v > 0) g_spin_step_ns = (uint64_t)v * 1000ULL;
    }
    {
        smrast::capture::VClockConfig vcfg{};
        vcfg.vfps = g_vfps;
        vcfg.lock_start_frame = g_lock_start_frame;
        vcfg.stall_unlock_ns = g_stall_unlock_ns;
        vcfg.spin_unblock_ns = g_spin_unblock_ns;
        vcfg.spin_qpc_thresh = g_spin_qpc_thresh;
        vcfg.spin_step_ns = g_spin_step_ns;
        g_vcore.configure(vcfg);
    }
    if (au && atoi(au) != 0) g_audio_enabled = true;
    if (dr && *dr) { strncpy(g_out_dir, dr, sizeof(g_out_dir) - 1); g_out_dir[sizeof(g_out_dir) - 1] = '\0'; }
    if (const char* af = getenv("SMRAST_VCLOCK_ARM_FILE"); af && *af) {
        strncpy(g_arm_file, af, sizeof(g_arm_file) - 1); g_arm_file[sizeof(g_arm_file) - 1] = '\0';
        g_armed = (access(g_arm_file, F_OK) == 0);
    }

    // Default TSC trapping OFF: WINE_DISABLE_QPC_TSC=1 + ntdll.so + KUSER_SHARED_DATA lock 100% of standard
    // DX11/DX12/Vulkan titles at 1.000x without risking 185-254 thread SIGSEGV+prctl livelock.
    // Set SMRAST_VCLOCK_TSC=1 to opt in for inline-RDTSC engines (e.g. Anvil/Denuvo); native Linux threads
    // automatically disarm PR_TSC_SIGSEGV after 8 non-Win32 traps.
    bool want_tsc = false;
    if (const char* tv = getenv("SMRAST_VCLOCK_TSC"); tv && *tv) want_tsc = (atoi(tv) != 0);
    if (want_tsc && g_real_sigaction) {
        uint64_t t0_ns = real_mono_ns();
        uint64_t t0_tsc = raw_rdtsc_now(nullptr);
        usleep(5000);
        uint64_t t1_ns = real_mono_ns();
        uint64_t t1_tsc = raw_rdtsc_now(nullptr);
        if (t1_ns > t0_ns && t1_tsc > t0_tsc) {
            g_tsc_hz = (uint64_t)(((__uint128_t)(t1_tsc - t0_tsc) * 1000000000ULL) / (t1_ns - t0_ns));
        }
        struct sigaction sa{};
        sa.sa_sigaction = vclock_sigsegv_handler;
        sa.sa_flags = SA_SIGINFO | SA_RESTART | SA_ONSTACK;
        sigemptyset(&sa.sa_mask);
        if (g_real_sigaction(SIGSEGV, &sa, &g_chained_segv_sa) == 0) {
            g_tsc_want.store(true, std::memory_order_release);
        }
    }

    refresh_ntdll_ranges();
    char cb_buf[64];
    snprintf(cb_buf, sizeof(cb_buf), "%d:%llx", (int)getpid(), (unsigned long long)(uintptr_t)&smrast_vclock_on_present);
    setenv("SMRAST_VCLOCK_CB_PTR", cb_buf, 1);
    fprintf(stderr, "[SmVClock] Initialized pid=%d vfps=%u audio=%d armed=%d tsc=%d(%.3fGHz) dir=%s arm=%s\n",
            (int)getpid(), g_vfps, (int)g_audio_enabled, (int)g_armed,
            (int)g_tsc_want.load(), (double)g_tsc_hz / 1e9, g_out_dir, g_arm_file);
}

} // namespace

// =============================================================================
// Exported Hooks: clock_gettime + smrast_vclock_on_present + libpulse.so.0
// =============================================================================
extern "C" {

void smrast_vclock_on_present(uint64_t fid, uint64_t* out_vclock_ns, uint64_t* out_aud_start, uint32_t* out_aud_cnt) {
    uint64_t vns = 0, astart = 0;
    uint32_t acnt = 0;
    if (g_proc_enabled) {
        if (g_arm_file[0] != '\0') {
            const bool want_arm = (access(g_arm_file, F_OK) == 0);
            if (want_arm && !g_armed) {
                g_armed = true;
                fprintf(stderr, "[SmVClock] ARMED at frame %llu -> locking to %u fps + frame-locked audio!\n",
                        (unsigned long long)fid, g_vfps);
            } else if (!want_arm && g_armed) {
                g_armed = false;
                vclock_disarm_to_free();
                fprintf(stderr, "[SmVClock] DISARMED at frame %llu -> smooth return to FREE real-time clock\n",
                        (unsigned long long)fid);
            }
        }
        if (g_armed) {
            if (g_vfps > 0) vns = vclock_step_present();
            if (g_audio_enabled) audio_drain_frame(astart, acnt, true);
            const uint64_t lf_now = g_vcore.locked_frame();
            if ((lf_now % 60ULL) == 0ULL && lf_now > 0) {
                fprintf(stderr, "[SmVClock] AudioTimer locked_f=%llu pa_fires=%llu pa_def=%llu\n",
                        (unsigned long long)lf_now,
                        (unsigned long long)g_pa_timer_fires.load(),
                        (unsigned long long)g_pa_timer_deferred.load());
            }
        } else {
            if (g_audio_enabled) audio_drain_frame(astart, acnt, false);
        }
    }
    if (out_vclock_ns) *out_vclock_ns = vns;
    if (out_aud_start) *out_aud_start = astart;
    if (out_aud_cnt) *out_aud_cnt = acnt;
}

void smrast_vclock_set_armed(int armed) {
    if (!g_proc_enabled) return;
    bool want = (armed != 0);
    if (want && !g_armed) {
        g_armed = true;
        fprintf(stderr, "[SmVClock] ARMED via API -> locking to %u fps\n", g_vfps);
    } else if (!want) {
        if (g_arm_file[0] != '\0') {
            (void)unlink(g_arm_file);
        }
        if (g_armed) {
            g_armed = false;
            vclock_disarm_to_free();
            fprintf(stderr, "[SmVClock] DISARMED via API -> smooth return to FREE real-time clock\n");
        }
    }
}

int smrast_vclock_is_armed(void) {
    return (g_proc_enabled && g_armed) ? 1 : 0;
}

void smrast_vclock_set_snapshot_paused(int paused) {
    if (!g_proc_enabled) return;
    g_vcore.set_snapshot_paused(paused != 0, real_mono_ns);
}

int clock_gettime(clockid_t clk_id, struct timespec* tp) {
    if (!g_real_clock_gettime) {
        void* p_cg = dlvsym(RTLD_NEXT, "clock_gettime", "GLIBC_2.17");
        g_real_clock_gettime = (PfnClockGettime)(p_cg ? p_cg : dlsym(RTLD_NEXT, "clock_gettime"));
    }
    if (g_proc_enabled && g_vfps > 0 && is_ntdll_caller(__builtin_return_address(0))) {
        // NOTE: Do NOT intercept CLOCK_MONOTONIC (1)! In Wine ntdll.so, CLOCK_MONOTONIC is used exclusively
        // by fsync_wait_objects / linux_wait_objs / NtReadFile to build absolute Linux futex/poll timeouts;
        // returning virtual time behind real CLOCK_MONOTONIC causes every WaitForSingleObject/Sleep to
        // return ETIMEDOUT immediately in a 500k/s spinloop! NtQueryPerformanceCounter uses CLOCK_MONOTONIC_RAW (4)
        // (or CLOCK_MONOTONIC_COARSE (6)), and NtQuerySystemTime / RtlGetSystemTimePrecise use CLOCK_REALTIME (0).
        if (clk_id == CLOCK_MONOTONIC_RAW || clk_id == CLOCK_MONOTONIC_COARSE) {
            uint64_t vns = vclock_query_ns();
            tp->tv_sec = (time_t)(vns / 1000000000ULL);
            tp->tv_nsec = (long)(vns % 1000000000ULL);
            return 0;
        }
        if (clk_id == CLOCK_REALTIME || clk_id == CLOCK_REALTIME_COARSE) {
            uint64_t rns = vclock_query_rt_ns();
            tp->tv_sec = (time_t)(rns / 1000000000ULL);
            tp->tv_nsec = (long)(rns % 1000000000ULL);
            return 0;
        }
    }
    if (g_tsc_trap_active.load(std::memory_order_acquire)) {
        return (int)syscall(SYS_clock_gettime, clk_id, tp);
    }
    return g_real_clock_gettime(clk_id, tp);
}

int gettimeofday(struct timeval* tv, void* tz) {
    if (!g_real_gettimeofday) {
        void* p_gt = dlvsym(RTLD_NEXT, "gettimeofday", "GLIBC_2.2.5");
        g_real_gettimeofday = (PfnGettimeofday)(p_gt ? p_gt : dlsym(RTLD_NEXT, "gettimeofday"));
    }
    if (g_proc_enabled && g_vfps > 0 && is_ntdll_caller(__builtin_return_address(0))) {
        uint64_t rns = vclock_query_rt_ns();
        tv->tv_sec = (time_t)(rns / 1000000000ULL);
        tv->tv_usec = (suseconds_t)((rns % 1000000000ULL) / 1000ULL);
        return 0;
    }
    if (g_tsc_trap_active.load(std::memory_order_acquire)) {
        return (int)syscall(SYS_gettimeofday, tv, tz);
    }
    return g_real_gettimeofday(tv, tz);
}

int sigaction(int signum, const struct sigaction* act, struct sigaction* oldact) {
    if (!g_real_sigaction) {
        void* p_sa = dlvsym(RTLD_NEXT, "sigaction", "GLIBC_2.2.5");
        g_real_sigaction = (PfnSigaction)(p_sa ? p_sa : dlsym(RTLD_NEXT, "sigaction"));
    }
    if (signum == SIGSEGV && g_tsc_want.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(g_sig_mtx);
        if (oldact) *oldact = g_chained_segv_sa;
        if (act) {
            g_chained_segv_sa = *act;
            struct sigaction ours{};
            ours.sa_sigaction = vclock_sigsegv_handler;
            ours.sa_mask = act->sa_mask;
            ours.sa_flags = (act->sa_flags & (SA_ONSTACK | SA_RESTART | SA_NODEFER)) | SA_SIGINFO;
            g_real_sigaction(SIGSEGV, &ours, nullptr);
        }
        return 0;
    }
    return g_real_sigaction(signum, act, oldact);
}

// --- Transparent CPU Affinity Interceptors (active whenever SMRAST_CPU_REMAP_RANGE is set) ---
int sched_setaffinity(pid_t pid, size_t cpusetsize, const cpu_set_t* mask) noexcept {
    cpu_remap_init_once();
    if (g_cpu_remap.active && mask && cpusetsize > 0u) {
        ScopedCpuSet mapped(g_cpu_remap.phys_set_cpus);
        if (mapped.ptr && cpu_remap_translate_set_mask(cpusetsize, mask, mapped.bytes, mapped.ptr)) {
            return call_real_sched_setaffinity(pid, mapped.bytes, mapped.ptr);
        }
    }
    return call_real_sched_setaffinity(pid, cpusetsize, mask);
}

int sched_getaffinity(pid_t pid, size_t cpusetsize, cpu_set_t* mask) noexcept {
    cpu_remap_init_once();
    if (g_cpu_remap.active && g_cpu_remap.translate_get && mask && cpusetsize > 0u) {
        ScopedCpuSet phys(g_cpu_remap.phys_set_cpus);
        if (phys.ptr) {
            int r = call_real_sched_getaffinity(pid, phys.bytes, phys.ptr);
            if (r != 0) return r;
            cpu_remap_translate_get_mask(phys.bytes, phys.ptr, cpusetsize, mask);
            return 0;
        }
    }
    return call_real_sched_getaffinity(pid, cpusetsize, mask);
}

__attribute__((visibility("default")))
int smrast_pthread_setaffinity_np_234(pthread_t thread, size_t cpusetsize, const cpu_set_t* cpuset) noexcept {
    return cpu_remap_pthread_setaffinity_impl(thread, cpusetsize, cpuset);
}
__asm__(".symver smrast_pthread_setaffinity_np_234, pthread_setaffinity_np@GLIBC_2.3.4");

__attribute__((visibility("default")))
int smrast_pthread_setaffinity_np_2340(pthread_t thread, size_t cpusetsize, const cpu_set_t* cpuset) noexcept {
    return cpu_remap_pthread_setaffinity_impl(thread, cpusetsize, cpuset);
}
__asm__(".symver smrast_pthread_setaffinity_np_2340, pthread_setaffinity_np@@GLIBC_2.34");

__attribute__((visibility("default")))
int smrast_pthread_getaffinity_np_234(pthread_t thread, size_t cpusetsize, cpu_set_t* cpuset) noexcept {
    return cpu_remap_pthread_getaffinity_impl(thread, cpusetsize, cpuset);
}
__asm__(".symver smrast_pthread_getaffinity_np_234, pthread_getaffinity_np@GLIBC_2.3.4");

__attribute__((visibility("default")))
int smrast_pthread_getaffinity_np_232(pthread_t thread, size_t cpusetsize, cpu_set_t* cpuset) noexcept {
    return cpu_remap_pthread_getaffinity_impl(thread, cpusetsize, cpuset);
}
__asm__(".symver smrast_pthread_getaffinity_np_232, pthread_getaffinity_np@@GLIBC_2.32");

__attribute__((visibility("default")))
int smrast_pthread_attr_setaffinity_np_234(pthread_attr_t* attr, size_t cpusetsize, const cpu_set_t* cpuset) noexcept {
    return cpu_remap_pthread_attr_setaffinity_impl(attr, cpusetsize, cpuset);
}
__asm__(".symver smrast_pthread_attr_setaffinity_np_234, pthread_attr_setaffinity_np@GLIBC_2.3.4");

__attribute__((visibility("default")))
int smrast_pthread_attr_setaffinity_np_232(pthread_attr_t* attr, size_t cpusetsize, const cpu_set_t* cpuset) noexcept {
    return cpu_remap_pthread_attr_setaffinity_impl(attr, cpusetsize, cpuset);
}
__asm__(".symver smrast_pthread_attr_setaffinity_np_232, pthread_attr_setaffinity_np@@GLIBC_2.32");

__attribute__((visibility("default")))
int smrast_pthread_attr_getaffinity_np_234(const pthread_attr_t* attr, size_t cpusetsize, cpu_set_t* cpuset) noexcept {
    return cpu_remap_pthread_attr_getaffinity_impl(attr, cpusetsize, cpuset);
}
__asm__(".symver smrast_pthread_attr_getaffinity_np_234, pthread_attr_getaffinity_np@GLIBC_2.3.4");

__attribute__((visibility("default")))
int smrast_pthread_attr_getaffinity_np_2340(const pthread_attr_t* attr, size_t cpusetsize, cpu_set_t* cpuset) noexcept {
    return cpu_remap_pthread_attr_getaffinity_impl(attr, cpusetsize, cpuset);
}
__asm__(".symver smrast_pthread_attr_getaffinity_np_2340, pthread_attr_getaffinity_np@@GLIBC_2.34");

// --- PulseAudio Playback Stream Interceptors (active ONLY when g_proc_enabled && g_audio_enabled) ---
void* pa_stream_new(void* c, const char* name, const PaSampleSpec* ss, const void* map) {
    g_pa.load();
    void* s = g_pa.stream_new ? g_pa.stream_new(c, name, ss, map) : nullptr;
    if (s && g_proc_enabled && g_audio_enabled && ss) {
        std::lock_guard<std::mutex> lk(g_aud.mtx);
        VirtualStream& vs = g_aud.streams[s];
        vs.ss = *ss;
        vs.frame_bytes = std::max<uint32_t>(1u, ss->channels) * pa_bps(ss->format);
    }
    return s;
}

void* pa_stream_new_with_proplist(void* c, const char* name, const PaSampleSpec* ss, const void* map, void* p) {
    g_pa.load();
    void* s = g_pa.stream_new_prop ? g_pa.stream_new_prop(c, name, ss, map, p) : nullptr;
    if (s && g_proc_enabled && g_audio_enabled && ss) {
        std::lock_guard<std::mutex> lk(g_aud.mtx);
        VirtualStream& vs = g_aud.streams[s];
        vs.ss = *ss;
        vs.frame_bytes = std::max<uint32_t>(1u, ss->channels) * pa_bps(ss->format);
    }
    return s;
}

int pa_stream_connect_playback(void* s, const char* dev, const PaBufferAttr* attr, int flags, const void* vol, void* sync) {
    g_pa.load();
    if (!g_pa.stream_conn_play) return -1;
    if (g_proc_enabled && g_audio_enabled && s) {
        // Keep the real PulseAudio stream corked so real-time audio clock never drifts vs virtual 120fps clock!
        int r = g_pa.stream_conn_play(s, dev, attr, flags | kPaStreamStartCorked, vol, sync);
        if (r == 0) {
            std::lock_guard<std::mutex> lk(g_aud.mtx);
            auto& vs = g_aud.streams[s];
            vs.is_playback = true;
            vs.corked = (flags & kPaStreamStartCorked) != 0;
            if (attr && attr->tlength > 0 && attr->tlength != 0xFFFFFFFFu && vs.frame_bytes > 0) {
                uint32_t tf = attr->tlength / vs.frame_bytes;
                vs.max_buf_frames = std::max<uint32_t>(960u, std::min<uint32_t>(tf * 2u, 4800u));
            }
            fprintf(stderr, "[SmVClock-Audio] Attached virtual playback stream=%p rate=%u ch=%u fmt=%d max_buf=%u frames\n",
                    s, vs.ss.rate, (unsigned)vs.ss.channels, vs.ss.format, vs.max_buf_frames);
        }
        return r;
    }
    return g_pa.stream_conn_play(s, dev, attr, flags, vol, sync);
}

void pa_stream_unref(void* s) {
    g_pa.load();
    if (g_proc_enabled && g_audio_enabled && s) {
        // Note: stream refcount might still be > 1, so only erase on disconnect/final unref? Safe to keep small map or erase on disconnect.
    }
    if (g_pa.stream_unref) g_pa.stream_unref(s);
}

size_t pa_stream_writable_size(const void* s) {
    g_pa.load();
    if (g_proc_enabled && g_audio_enabled && s) {
        std::lock_guard<std::mutex> lk(g_aud.mtx);
        auto it = g_aud.streams.find(s);
        if (it != g_aud.streams.end() && it->second.is_playback) {
            size_t queued = it->second.stereo_q.size() / 2u;
            if (queued >= it->second.max_buf_frames) return 0u;
            size_t free_frames = it->second.max_buf_frames - queued;
            return free_frames * it->second.frame_bytes;
        }
    }
    return g_pa.stream_writable ? g_pa.stream_writable(s) : 0u;
}

int pa_stream_write(void* s, const void* data, size_t nbytes, void(*free_cb)(void*), int64_t offset, int seek) {
    g_pa.load();
    if (g_proc_enabled && g_audio_enabled && s) {
        bool intercepted = false;
        {
            std::lock_guard<std::mutex> lk(g_aud.mtx);
            auto it = g_aud.streams.find(s);
            if (it != g_aud.streams.end() && it->second.is_playback) {
                intercepted = true;
                if (data && nbytes > 0) {
                    decode_to_stereo_48k(it->second.ss, data, nbytes, it->second.stereo_q);
                    it->second.write_index += (int64_t)nbytes;
                }
            }
        }
        if (intercepted) {
            if (free_cb && data) free_cb(const_cast<void*>(data));
            return 0;
        }
    }
    return g_pa.stream_write ? g_pa.stream_write(s, data, nbytes, free_cb, offset, seek) : -1;
}

void* pa_stream_cork(void* s, int b, void(*cb)(void*, int, void*), void* ud) {
    g_pa.load();
    if (g_proc_enabled && g_audio_enabled && s) {
        bool is_pb = false;
        {
            std::lock_guard<std::mutex> lk(g_aud.mtx);
            auto it = g_aud.streams.find(s);
            if (it != g_aud.streams.end() && it->second.is_playback) {
                is_pb = true;
                it->second.corked = (b != 0);
            }
        }
        if (is_pb && g_pa.stream_cork) return g_pa.stream_cork(s, 1 /*keep real corked*/, cb, ud);
    }
    return g_pa.stream_cork ? g_pa.stream_cork(s, b, cb, ud) : nullptr;
}

int pa_stream_is_corked(const void* s) {
    g_pa.load();
    if (g_proc_enabled && g_audio_enabled && s) {
        std::lock_guard<std::mutex> lk(g_aud.mtx);
        auto it = g_aud.streams.find(s);
        if (it != g_aud.streams.end() && it->second.is_playback) return it->second.corked ? 1 : 0;
    }
    return g_pa.stream_is_corked ? g_pa.stream_is_corked(s) : 0;
}

int pa_stream_disconnect(void* s) {
    g_pa.load();
    if (g_proc_enabled && g_audio_enabled && s) {
        std::lock_guard<std::mutex> lk(g_aud.mtx);
        g_aud.streams.erase(s);
    }
    return g_pa.stream_disconnect ? g_pa.stream_disconnect(s) : 0;
}

void* pa_stream_flush(void* s, void(*cb)(void*, int, void*), void* ud) {
    g_pa.load();
    if (g_proc_enabled && g_audio_enabled && s) {
        std::lock_guard<std::mutex> lk(g_aud.mtx);
        auto it = g_aud.streams.find(s);
        if (it != g_aud.streams.end() && it->second.is_playback) {
            it->second.stereo_q.clear();
            it->second.read_index = it->second.write_index;
        }
    }
    return g_pa.stream_flush ? g_pa.stream_flush(s, cb, ud) : nullptr;
}

int pa_stream_get_time(const void* s, uint64_t* r_usec) {
    g_pa.load();
    if (g_proc_enabled && g_audio_enabled && s && r_usec) {
        std::lock_guard<std::mutex> lk(g_aud.mtx);
        auto it = g_aud.streams.find(s);
        if (it != g_aud.streams.end() && it->second.is_playback) {
            *r_usec = (it->second.consumed_frames * 1000000ULL) / AudioState::kOutRate;
            return 0;
        }
    }
    return g_pa.stream_get_time ? g_pa.stream_get_time(s, r_usec) : -1;
}

const PaTimingInfo* pa_stream_get_timing_info(void* s) {
    g_pa.load();
    if (g_proc_enabled && g_audio_enabled && s) {
        std::lock_guard<std::mutex> lk(g_aud.mtx);
        auto it = g_aud.streams.find(s);
        if (it != g_aud.streams.end() && it->second.is_playback) {
            auto& ti = it->second.timing;
            uint64_t now_us = (g_vfps > 0) ? (vclock_query_ns() / 1000ULL) : (real_mono_ns() / 1000ULL);
            ti.timestamp.tv_sec = (time_t)(now_us / 1000000ULL);
            ti.timestamp.tv_usec = (suseconds_t)(now_us % 1000000ULL);
            ti.synchronized_clocks = 1;
            ti.sink_usec = 0;
            ti.source_usec = 0;
            ti.transport_usec = 0;
            ti.playing = it->second.corked ? 0 : 1;
            ti.write_index_corrupt = 0;
            ti.write_index = it->second.write_index;
            ti.read_index_corrupt = 0;
            ti.read_index = it->second.read_index;
            ti.configured_sink_usec = 10000;
            ti.configured_source_usec = 0;
            ti.since_underrun = 1;
            return &ti;
        }
    }
    return g_pa.stream_get_timing ? g_pa.stream_get_timing(s) : nullptr;
}

void* pa_stream_update_timing_info(void* s, void(*cb)(void*, int, void*), void* ud) {
    g_pa.load();
    return g_pa.stream_upd_timing ? g_pa.stream_upd_timing(s, cb, ud) : nullptr;
}

void* pa_stream_update_sample_rate(void* s, uint32_t rate, void(*cb)(void*, int, void*), void* ud) {
    g_pa.load();
    if (g_proc_enabled && g_audio_enabled && s && rate > 0) {
        std::lock_guard<std::mutex> lk(g_aud.mtx);
        auto it = g_aud.streams.find(s);
        if (it != g_aud.streams.end() && it->second.is_playback) it->second.ss.rate = rate;
    }
    return g_pa.stream_upd_rate ? g_pa.stream_upd_rate(s, rate, cb, ud) : nullptr;
}

void pa_stream_set_write_callback(void* s, void(*cb)(void*, size_t, void*), void* ud) {
    g_pa.load();
    if (g_proc_enabled && g_audio_enabled && s) {
        std::lock_guard<std::mutex> lk(g_aud.mtx);
        auto it = g_aud.streams.find(s);
        if (it != g_aud.streams.end()) { it->second.write_cb = cb; it->second.write_ud = ud; }
    }
    if (g_pa.stream_set_write_cb) g_pa.stream_set_write_cb(s, cb, ud);
}

uint64_t pa_rtclock_now() {
    g_pa.load();
    if (g_proc_enabled && g_vfps > 0 && g_audio_enabled) {
        return vclock_query_ns() / 1000ULL;
    }
    return g_pa.rtclock_now ? g_pa.rtclock_now() : (real_mono_ns() / 1000ULL);
}

void* pa_context_rttime_new(void* c, uint64_t usec, PfnPaTimeEventCb cb, void* ud) {
    g_pa.load();
    if (!g_pa.ctx_rttime_new) return nullptr;
    if (g_proc_enabled && g_vfps > 0 && g_audio_enabled && cb) {
        PaTimerSlot* slot = nullptr;
        {
            std::lock_guard<std::mutex> lk(g_pa_timer_mtx);
            for (int i = 0; i < kMaxPaTimers; ++i) {
                if (!g_pa_timers[i].in_use) {
                    slot = &g_pa_timers[i];
                    slot->in_use = true;
                    slot->ctx = c;
                    slot->ev = nullptr;
                    slot->cb = cb;
                    slot->ud = ud;
                    slot->target_usec = usec;
                    break;
                }
            }
        }
        if (slot) {
            uint64_t real_target = usec;
            if (g_atomic_locked.load(std::memory_order_acquire) && usec != UINT64_MAX) {
                uint64_t vnow_us = vclock_query_ns() / 1000ULL;
                uint64_t rnow_us = real_pa_now_usec();
                real_target = (usec <= vnow_us) ? rnow_us : (rnow_us + 2000ULL);
            }
            void* e = g_pa.ctx_rttime_new(c, real_target, vclock_pa_timer_cb, slot);
            if (e) {
                std::lock_guard<std::mutex> lk(g_pa_timer_mtx);
                slot->ev = e;
            } else {
                std::lock_guard<std::mutex> lk(g_pa_timer_mtx);
                slot->in_use = false;
            }
            return e;
        }
    }
    return g_pa.ctx_rttime_new(c, usec, cb, ud);
}

void pa_context_rttime_restart(void* c, void* e, uint64_t usec) {
    g_pa.load();
    if (!g_pa.ctx_rttime_restart) return;
    if (g_proc_enabled && g_vfps > 0 && g_audio_enabled && e) {
        bool tracked = false;
        {
            std::lock_guard<std::mutex> lk(g_pa_timer_mtx);
            for (int i = 0; i < kMaxPaTimers; ++i) {
                if (g_pa_timers[i].in_use && g_pa_timers[i].ev == e) {
                    g_pa_timers[i].target_usec = usec;
                    tracked = true;
                    break;
                }
            }
        }
        if (tracked && g_atomic_locked.load(std::memory_order_acquire) && usec != UINT64_MAX) {
            uint64_t vnow_us = vclock_query_ns() / 1000ULL;
            uint64_t rnow_us = real_pa_now_usec();
            uint64_t real_target = (usec <= vnow_us) ? rnow_us : (rnow_us + 2000ULL);
            g_pa.ctx_rttime_restart(c, e, real_target);
            return;
        }
    }
    g_pa.ctx_rttime_restart(c, e, usec);
}

} // extern "C"
