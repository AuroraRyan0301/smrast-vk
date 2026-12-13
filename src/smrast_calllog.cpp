#include "smrast_calllog.h"
#include "smrast_seccmd.h"
#include "smrast_trace_compiler.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <deque>
#include <chrono>
#include <algorithm>
#include <atomic>
#include <dlfcn.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/uio.h>
#include <linux/fs.h>
#include <linux/userfaultfd.h>
#ifndef UFFD_USER_MODE_ONLY
#define UFFD_USER_MODE_ONLY 1
#endif
#ifndef UFFD_FEATURE_WP_ASYNC
#define UFFD_FEATURE_WP_ASYNC (1ULL << 15)
#endif
#ifndef UFFD_FEATURE_WP_UNPOPULATED
#define UFFD_FEATURE_WP_UNPOPULATED (1ULL << 13)
#endif
#ifndef PAGEMAP_SCAN
struct page_region {
    uint64_t start;
    uint64_t end;
    uint64_t categories;
};
struct pm_scan_arg {
    uint64_t size;
    uint64_t flags;
    uint64_t start;
    uint64_t end;
    uint64_t walk_end;
    uint64_t vec;
    uint64_t vec_len;
    uint64_t max_pages;
    uint64_t category_inverted;
    uint64_t category_mask;
    uint64_t category_anyof_mask;
    uint64_t return_mask;
};
#define PAGEMAP_SCAN _IOWR('f', 16, struct pm_scan_arg)
#define PM_SCAN_WP_MATCHING   (1ULL << 0)
#define PM_SCAN_CHECK_WPASYNC (1ULL << 1)
// Exact Linux UAPI include/uapi/linux/fs.h bit positions:
#define PAGE_IS_WPALLOWED     (1ULL << 0)
#define PAGE_IS_WRITTEN       (1ULL << 1)
#define PAGE_IS_FILE          (1ULL << 2)
#define PAGE_IS_PRESENT       (1ULL << 3)
#define PAGE_IS_SWAPPED       (1ULL << 4)
#define PAGE_IS_PFNZERO       (1ULL << 5)
#define PAGE_IS_HUGE          (1ULL << 6)
#define PAGE_IS_SOFT_DIRTY    (1ULL << 7)
#endif
static_assert(PAGE_IS_WRITTEN == (1ULL << 1), "Linux UAPI PAGE_IS_WRITTEN ABI mismatch");
static_assert(PAGE_IS_PFNZERO == (1ULL << 5), "Linux UAPI PAGE_IS_PFNZERO ABI mismatch");
#endif

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
static inline void cl_cpu_pause() { _mm_pause(); }
__attribute__((target("sse4.1")))
static void cl_copy_wc_streaming(uint8_t* dst, const uint8_t* src, size_t len) {
    size_t i = 0;
    // Align src to 16 bytes for MOVNTDQA (SSE4.1 non-temporal streaming load from WC/BAR1 PCIe memory)
    while (i < len && (((uintptr_t)(src + i)) & 15u) != 0u) {
        dst[i] = src[i];
        ++i;
    }
    _mm_mfence();
    for (; i + 64u <= len; i += 64u) {
        __m128i v0 = _mm_stream_load_si128(reinterpret_cast<__m128i*>(const_cast<uint8_t*>(src + i + 0)));
        __m128i v1 = _mm_stream_load_si128(reinterpret_cast<__m128i*>(const_cast<uint8_t*>(src + i + 16)));
        __m128i v2 = _mm_stream_load_si128(reinterpret_cast<__m128i*>(const_cast<uint8_t*>(src + i + 32)));
        __m128i v3 = _mm_stream_load_si128(reinterpret_cast<__m128i*>(const_cast<uint8_t*>(src + i + 48)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 0), v0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 16), v1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 32), v2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i + 48), v3);
    }
    for (; i + 16u <= len; i += 16u) {
        __m128i v0 = _mm_stream_load_si128(reinterpret_cast<__m128i*>(const_cast<uint8_t*>(src + i)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), v0);
    }
    for (; i < len; ++i) dst[i] = src[i];
}
#else
static inline void cl_cpu_pause() { __asm__ volatile("" ::: "memory"); }
static void cl_copy_wc_streaming(uint8_t* dst, const uint8_t* src, size_t len) { std::memcpy(dst, src, len); }
#endif

bool g_sm_calllog_enabled = false;

namespace {

static constexpr VkFormat kSmVkFormatA8Unorm = (VkFormat)1000470000;

enum class DirtyMode : uint8_t {
    AUTO = 0,
    WRITEWATCH = 1,
    SOFTDIRTY = 2,
    MEMCMP = 3,
    UFFD_WP = 4,
};

enum class SlabTrackMode : uint8_t {
    MEMCMP = 0,
    WRITEWATCH = 1,
    SOFTDIRTY = 2,
    UFFD_WP = 3,
};

// Optional runtime-loaded libzstd.so.1 (zero build-time header dependency)
using PfnZstdCompress     = size_t(*)(void*, size_t, const void*, size_t, int);
using PfnZstdBound        = size_t(*)(size_t);
using PfnZstdIsErr        = unsigned(*)(size_t);
using PfnZstdCreateCCtx   = void*(*)();
using PfnZstdFreeCCtx     = size_t(*)(void*);
using PfnZstdCompressCCtx = size_t(*)(void*, void*, size_t, const void*, size_t, int);

struct ZstdApi {
    void* lib = nullptr;
    PfnZstdCompress compress = nullptr;
    PfnZstdBound bound = nullptr;
    PfnZstdIsErr is_err = nullptr;
    PfnZstdCreateCCtx create_cctx = nullptr;
    PfnZstdFreeCCtx free_cctx = nullptr;
    PfnZstdCompressCCtx compress_cctx = nullptr;
    int level = 1;
    bool ready() const { return compress && bound && is_err; }
};

static inline uint64_t cl_now_us() {
    using namespace std::chrono;
    return (uint64_t)duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

// =============================================================================
// Runtime OS Page Geometry (P0-02 / Section 8.4: supports 4KB, 16KB, 64KB pages)
// =============================================================================
struct ClPageGeom {
    size_t size = 4096u;
    size_t mask = 4095u;
    uint32_t shift = 12u;
    ClPageGeom() {
        long ps = sysconf(_SC_PAGESIZE);
        if (ps >= 4096 && (ps & (ps - 1)) == 0) {
            size = static_cast<size_t>(ps);
            mask = size - 1u;
            uint32_t sh = 0u;
            size_t tmp = size;
            while (tmp > 1u) { tmp >>= 1u; ++sh; }
            shift = sh;
        }
    }
};

// Pre-initialized at load time BEFORE sigaction(SIGSEGV): 100% async-signal-safe read-only access (N06).
static const ClPageGeom g_cl_page_geom{};

static inline const ClPageGeom& cl_page_geom() noexcept {
    return g_cl_page_geom;
}

// Single-Copy Submit Cut helper (N06): copies mapped application memory ONCE into a frozen
// immutable snapshot buffer so writeback, diffing, XOR encoding, and shadow updates all observe
// the exact same byte version (never double-reading live host_ptr).
#if defined(__SANITIZE_THREAD__)
__attribute__((no_sanitize("thread")))
static inline void cl_snapshot_copy_fallback_unsan(uint8_t* dst, const uint8_t* src, size_t n) {
    volatile const uint8_t* vsrc = src;
    for (size_t i = 0u; i < n; ++i) dst[i] = vsrc[i];
}
#endif

static inline void cl_snapshot_copy(uint8_t* dst, const uint8_t* src, size_t n, bool is_device_local) {
    if (n == 0u) return;
    if (is_device_local) {
        cl_copy_wc_streaming(dst, src, n);
        return;
    }
#if defined(__SANITIZE_THREAD__)
#ifdef __linux__
    struct iovec loc{dst, n};
    struct iovec rem{const_cast<uint8_t*>(src), n};
    ssize_t got = process_vm_readv(getpid(), &loc, 1, &rem, 1, 0);
    if (got == static_cast<ssize_t>(n)) return;
#endif
    cl_snapshot_copy_fallback_unsan(dst, src, n);
#else
    std::memcpy(dst, src, n);
#endif
}

// =============================================================================
// Async-Signal-Safe Lock-Free Hardware Write-Watch (mprotect + chained SIGSEGV)
// =============================================================================
static constexpr uint32_t kMaxWwSlabs = 512u;

struct WwSlab {
    std::atomic<uint32_t> state{0u};          // 0 = free, 1 = active, 2 = retiring
    std::atomic<uint64_t> epoch{0u};          // monotonic ABA guard across slot reuse
    std::atomic<uint32_t> snap_lock{0u};      // 1 = submit snapshot in progress (writers spin -> 0 torn reads!)
    std::atomic<uintptr_t> snap_owner{0u};    // pthread_self() of snap_lock holder (async-signal-safe reentrancy guard)
    std::atomic<uint32_t> active_handlers{0u};// in-flight SIGSEGV handlers (quiesced before harvest/unregister)
    std::atomic<uintptr_t> lo{0};             // page-aligned start (atomic for race-free handler inspection)
    std::atomic<uintptr_t> hi{0};             // page-aligned end
    uint32_t num_pages = 0;
    uint8_t* dirty_bytes = nullptr;           // 1 byte per OS page (pre-allocated at vkMapMemory)
    uint32_t* dirty_list = nullptr;           // pre-allocated list of dirtied page indices
    std::atomic<uint32_t> dirty_cnt{0u};
    std::atomic<uint32_t> overflow{0u};
    std::atomic<uint64_t> fault_hits{0u};
    std::atomic<uint64_t> spin_fallbacks{0u}; // bounded-spin / reentrant fallbacks (0 deadlocks)
};

static WwSlab g_ww_slabs[kMaxWwSlabs];
static std::atomic<bool> g_ww_sig_installed{false};
static struct sigaction g_prev_sigsegv{};

static void ww_sigsegv_handler(int sig, siginfo_t* si, void* uctx) {
    if (si) {
        const uintptr_t addr = (uintptr_t)si->si_addr;
        const uintptr_t self_tid = (uintptr_t)pthread_self();
        const ClPageGeom& pg_geom = cl_page_geom();
        for (uint32_t i = 0; i < kMaxWwSlabs; ++i) {
            WwSlab& s = g_ww_slabs[i];
            if (s.state.load(std::memory_order_acquire) != 1u) continue;
            const uint64_t seen_epoch = s.epoch.load(std::memory_order_acquire);
            const uintptr_t quick_lo = s.lo.load(std::memory_order_acquire);
            const uintptr_t quick_hi = s.hi.load(std::memory_order_acquire);
            if (addr < quick_lo || addr >= quick_hi) continue;

            // Async-signal-safe reentrancy + bounded-spin guard (P0-02):
            // 1. If the snapshotting thread itself faults on its own slab, NEVER spin on snap_lock.
            // 2. Otherwise use a bounded Dekker handshake (~2M pauses); if preempted/starved, fall
            //    back cleanly to unprotect + sticky overflow so a SIGSEGV handler NEVER deadlocks.
            bool acquired = false;
            const bool self_reentrant = (s.snap_owner.load(std::memory_order_acquire) == self_tid && self_tid != 0u);
            if (!self_reentrant) {
                constexpr uint32_t kMaxSpinBudget = 2000000u;
                uint32_t budget = kMaxSpinBudget;
                while (budget > 0u) {
                    while (s.snap_lock.load(std::memory_order_acquire) != 0u && budget > 0u) {
                        cl_cpu_pause();
                        --budget;
                    }
                    if (budget == 0u) break;
                    s.active_handlers.fetch_add(1u, std::memory_order_seq_cst);
                    if (s.snap_lock.load(std::memory_order_seq_cst) == 0u) {
                        acquired = true;
                        break;
                    }
                    s.active_handlers.fetch_sub(1u, std::memory_order_seq_cst);
                    --budget;
                }
            }
            bool handled = false;
            const uintptr_t slo = s.lo.load(std::memory_order_acquire);
            const uintptr_t shi = s.hi.load(std::memory_order_acquire);
            if (s.state.load(std::memory_order_acquire) == 1u &&
                s.epoch.load(std::memory_order_acquire) == seen_epoch &&
                addr >= slo && addr < shi) {
                uintptr_t pg_addr = addr & ~static_cast<uintptr_t>(pg_geom.mask);
                uint32_t pg = (uint32_t)((pg_addr - slo) >> pg_geom.shift);
                if (pg < s.num_pages) {
                    // 256 KB VMA-safe unprotect granularity: prevents exhausting vm.max_map_count (65530)
                    // in containers / Wine (create_view ENOMEM) and reduces SIGSEGV traps while
                    // preserving 100% bit-exact 64B diffing across every touched page.
                    const uint32_t gran_pages = (pg_geom.size >= 262144u) ? 1u : static_cast<uint32_t>(262144u >> pg_geom.shift);
                    uint32_t pg0 = (pg / gran_pages) * gran_pages;
                    uint32_t pg1 = (pg0 + gran_pages < s.num_pages) ? (pg0 + gran_pages) : s.num_pages;
                    uintptr_t blk_addr = slo + ((uintptr_t)pg0 << pg_geom.shift);
                    size_t blk_len = (size_t)(pg1 - pg0) << pg_geom.shift;
                    if (mprotect((void*)blk_addr, blk_len, PROT_READ | PROT_WRITE) == 0) {
                        if (acquired) {
                            for (uint32_t p_i = pg0; p_i < pg1; ++p_i) {
                                if (__atomic_exchange_n(&s.dirty_bytes[p_i], 1u, __ATOMIC_ACQ_REL) == 0u) {
                                    uint32_t idx = s.dirty_cnt.fetch_add(1u, std::memory_order_acq_rel);
                                    if (idx < s.num_pages) s.dirty_list[idx] = p_i;
                                    else s.overflow.store(1u, std::memory_order_release);
                                }
                            }
                        } else {
                            // Bounded-spin or reentrant fallback: mark full slab overflow for next harvest
                            // without touching dirty_list concurrently with the snapshot thread.
                            s.overflow.store(1u, std::memory_order_release);
                            s.spin_fallbacks.fetch_add(1u, std::memory_order_relaxed);
                        }
                        s.fault_hits.fetch_add(1u, std::memory_order_relaxed);
                        handled = true;
                    }
                }
            }
            if (acquired) s.active_handlers.fetch_sub(1u, std::memory_order_seq_cst);
            if (handled) return;
            break;
        }
    }
    // Not one of our watched Vulkan mappings -> chain cleanly to previous handler (e.g., Wine SEH!)
    if ((g_prev_sigsegv.sa_flags & SA_SIGINFO) && g_prev_sigsegv.sa_sigaction) {
        g_prev_sigsegv.sa_sigaction(sig, si, uctx);
        return;
    }
    if (g_prev_sigsegv.sa_handler != SIG_DFL && g_prev_sigsegv.sa_handler != SIG_IGN && g_prev_sigsegv.sa_handler != nullptr) {
        g_prev_sigsegv.sa_handler(sig);
        return;
    }
    // Default crash behavior
    signal(SIGSEGV, SIG_DFL);
    raise(SIGSEGV);
}

static bool ww_ensure_sig_installed() {
    if (g_ww_sig_installed.load(std::memory_order_acquire)) return true;
    struct sigaction sa{};
    sa.sa_sigaction = ww_sigsegv_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
    if (sigaction(SIGSEGV, &sa, &g_prev_sigsegv) != 0) return false;
    g_ww_sig_installed.store(true, std::memory_order_release);
    return true;
}

static int ww_register_slab(uintptr_t page_lo, uintptr_t page_hi) {
    if (page_hi <= page_lo) return -1;
    if (!ww_ensure_sig_installed()) return -1;
    const ClPageGeom& pg_geom = cl_page_geom();
    size_t len = (size_t)(page_hi - page_lo);
    uint32_t npages = (uint32_t)(len >> pg_geom.shift);
    if (npages == 0) return -1;
    for (uint32_t i = 0; i < kMaxWwSlabs; ++i) {
        uint32_t exp = 0u;
        if (!g_ww_slabs[i].state.compare_exchange_strong(exp, 2u, std::memory_order_acq_rel)) continue;
        WwSlab& s = g_ww_slabs[i];
        s.epoch.fetch_add(1u, std::memory_order_acq_rel);
        s.lo.store(page_lo, std::memory_order_release);
        s.hi.store(page_hi, std::memory_order_release);
        s.num_pages = npages;
        s.dirty_bytes = (uint8_t*)calloc(npages, 1u);
        s.dirty_list = (uint32_t*)calloc(npages, sizeof(uint32_t));
        s.dirty_cnt.store(0u, std::memory_order_relaxed);
        // N04: Force initial full-slab baseline capture on first harvest so pre-existing
        // non-zero pages present before ww_register_slab() are never missed!
        s.overflow.store(1u, std::memory_order_release);
        s.snap_lock.store(0u, std::memory_order_relaxed);
        s.snap_owner.store(0u, std::memory_order_relaxed);
        s.spin_fallbacks.store(0u, std::memory_order_relaxed);
        if (!s.dirty_bytes || !s.dirty_list) {
            free(s.dirty_bytes); free(s.dirty_list);
            s.dirty_bytes = nullptr; s.dirty_list = nullptr;
            s.lo.store(0, std::memory_order_release);
            s.hi.store(0, std::memory_order_release);
            s.state.store(0u, std::memory_order_release);
            return -1;
        }
        // Publish slab BEFORE mprotect(PROT_READ) so any concurrent thread faulting sees it immediately!
        s.state.store(1u, std::memory_order_release);
        if (mprotect((void*)page_lo, len, PROT_READ) != 0) {
            s.state.store(2u, std::memory_order_release);
            while (s.active_handlers.load(std::memory_order_seq_cst) != 0u) cl_cpu_pause();
            free(s.dirty_bytes); free(s.dirty_list);
            s.dirty_bytes = nullptr; s.dirty_list = nullptr;
            s.lo.store(0, std::memory_order_release);
            s.hi.store(0, std::memory_order_release);
            s.num_pages = 0;
            s.state.store(0u, std::memory_order_release);
            return -1;
        }
        return (int)i;
    }
    return -1;
}

static void ww_unregister_slab(int slot) {
    if (slot < 0 || (uint32_t)slot >= kMaxWwSlabs) return;
    WwSlab& s = g_ww_slabs[slot];
    s.snap_owner.store((uintptr_t)pthread_self(), std::memory_order_release);
    s.snap_lock.exchange(1u, std::memory_order_seq_cst);
    while (s.active_handlers.load(std::memory_order_seq_cst) != 0u) cl_cpu_pause();
    const uintptr_t slo = s.lo.load(std::memory_order_acquire);
    const uintptr_t shi = s.hi.load(std::memory_order_acquire);
    if (shi > slo) {
        mprotect((void*)slo, (size_t)(shi - slo), PROT_READ | PROT_WRITE);
    }
    s.state.store(2u, std::memory_order_seq_cst);
    s.epoch.fetch_add(1u, std::memory_order_seq_cst);
    s.snap_lock.store(0u, std::memory_order_seq_cst);
    s.snap_owner.store(0u, std::memory_order_release);
    while (s.active_handlers.load(std::memory_order_seq_cst) != 0u) cl_cpu_pause();
    // Brief memory fence; caller holds g_cl.mtx and app is unmapping/freeing memory
    free(s.dirty_bytes);
    free(s.dirty_list);
    s.dirty_bytes = nullptr;
    s.dirty_list = nullptr;
    s.lo.store(0, std::memory_order_release);
    s.hi.store(0, std::memory_order_release);
    s.num_pages = 0;
    s.dirty_cnt.store(0u, std::memory_order_relaxed);
    s.overflow.store(0u, std::memory_order_relaxed);
    s.state.store(0u, std::memory_order_release);
}

// =============================================================================
// FastCDC Gear Rolling-Hash Content-Defined Chunking (16KB / 64KB / 256KB)
// =============================================================================
struct FastCdcGear {
    uint64_t tbl[256]{};
    FastCdcGear() {
        uint64_t x = 0x534D524153544344ULL;
        for (int i = 0; i < 256; ++i) {
            x += 0x9E3779B97F4A7C15ULL;
            uint64_t z = x;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            tbl[i] = z ^ (z >> 31);
        }
    }
    size_t next_cut(const uint8_t* data, size_t len) const {
        constexpr size_t kMin = 16384u;
        constexpr size_t kAvg = 65536u;
        constexpr size_t kMax = 262144u;
        constexpr uint64_t kMaskS = 0x0000D90303530000ULL; // 18 set bits (strict < avg)
        constexpr uint64_t kMaskL = 0x0000D90003530000ULL; // 14 set bits (relaxed >= avg)
        if (len <= kMin) return len;
        size_t n = std::min(len, kMax);
        size_t normal_end = std::min(n, kAvg);
        uint64_t fp = 0;
        size_t i = kMin;
        for (; i < normal_end; ++i) {
            fp = (fp << 1) + tbl[data[i]];
            if ((fp & kMaskS) == 0) return i;
        }
        for (; i < n; ++i) {
            fp = (fp << 1) + tbl[data[i]];
            if ((fp & kMaskL) == 0) return i;
        }
        return n;
    }
};
static const FastCdcGear g_gear;

struct DirtyArena {
    uint8_t* ptr = nullptr;
    size_t size = 0;
    size_t cap = 0;

    DirtyArena() = default;
    ~DirtyArena() { if (ptr) std::free(ptr); }
    DirtyArena(const DirtyArena&) = delete;
    DirtyArena& operator=(const DirtyArena&) = delete;
    DirtyArena(DirtyArena&& o) noexcept : ptr(o.ptr), size(o.size), cap(o.cap) {
        o.ptr = nullptr; o.size = 0; o.cap = 0;
    }
    DirtyArena& operator=(DirtyArena&& o) noexcept {
        if (this != &o) {
            if (ptr) std::free(ptr);
            ptr = o.ptr; size = o.size; cap = o.cap;
            o.ptr = nullptr; o.size = 0; o.cap = 0;
        }
        return *this;
    }
    void clear() { size = 0; }
    uint8_t* alloc_uninit(size_t n, size_t& out_off) {
        if (size + n > cap) {
            size_t ncap = std::max<size_t>(cap ? cap * 2u : (16ull * 1024ull * 1024ull), size + n);
            uint8_t* np = reinterpret_cast<uint8_t*>(std::realloc(ptr, ncap));
            if (!np) return nullptr;
            ptr = np;
            cap = ncap;
        }
        out_off = size;
        size += n;
        return ptr + out_off;
    }
};

struct RawDirtyEntry {
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkDeviceSize base_off = 0;   // r.offset + lo
    VkDeviceSize total_size = 0; // r.offset + r.size
    size_t arena_off = 0;
    size_t len = 0;
};

struct StreamCut {
    size_t stream_off = 0;
    VkDeviceMemory free_mem = VK_NULL_HANDLE;
    std::vector<RawDirtyEntry> dirty;
};

struct EncodeJob {
    bool is_init = false;
    uint64_t frame_id = 0;
    bool is_gop = false;
    std::string path;
    std::vector<uint8_t> raw_ops;
    std::vector<StreamCut> cuts;
    DirtyArena arena;
    uint32_t draws = 0;
    uint32_t dispatches = 0;
    size_t rp_cnt = 0;
    uint32_t rp_rep = 0;
    uint64_t scan_us = 0;
    uint64_t present_us = 0;
    uint64_t vclock_ns = 0;
    uint64_t aud_start = 0;
    uint32_t aud_cnt = 0;
};

struct WriteJob {
    bool is_init = false;
    bool is_pool = false;
    bool use_zstd = true;
    uint64_t frame_id = 0;
    bool is_gop = false;
    std::string path;
    std::vector<uint8_t> pkt;
    uint64_t delta_b = 0;
    uint32_t draws = 0;
    uint32_t dispatches = 0;
    size_t rp_cnt = 0;
    uint32_t rp_rep = 0;
    uint64_t scan_us = 0;
    uint64_t present_us = 0;
    uint64_t pool_hits = 0;
    uint64_t pool_misses = 0;
    uint64_t pool_disk_b = 0;
    uint64_t vclock_ns = 0;
    uint64_t aud_start = 0;
    uint32_t aud_cnt = 0;
};

struct Hash128 {
    uint64_t h0 = 0;
    uint64_t h1 = 0;
};

static Hash128 hash128(const void* data, size_t len) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    uint64_t a = 14695981039346656037ull;
    uint64_t b = 0x9E3779B97F4A7C15ull ^ (uint64_t)len;
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        a ^= v; a *= 1099511628211ull;
        b ^= (v + 0x517CC1B727220A95ull); b = (b << 27 | b >> 37) * 0xBF58476D1CE4E5B9ull;
    }
    for (; i < len; ++i) {
        a ^= p[i]; a *= 1099511628211ull;
        b ^= ((uint64_t)p[i] << ((i & 7) * 8)); b *= 0x94D049BB133111EBull;
    }
    a ^= a >> 33; a *= 0xff51afd7ed558ccdull; a ^= a >> 33;
    b ^= b >> 30; b *= 0xc4ceb9fe1a85ec53ull; b ^= b >> 31;
    return {a, b};
}

struct MappedRegion {
    uint8_t* host_ptr = nullptr; // pointer visible to app (shadow ANON_MMAP for UFFD_WP, else real_ptr)
    uint8_t* real_ptr = nullptr; // real driver mapping (for UFFD_WP flush to driver before QueueSubmit)
    size_t uffd_len = 0;         // page-aligned mmap length for UFFD_WP
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    bool is_device_local = false;
    SlabTrackMode track_mode = SlabTrackMode::MEMCMP;
    int ww_slot = -1;
    uintptr_t page_lo = 0;
    uintptr_t page_hi = 0;
    size_t head_unaligned = 0; // bytes before page_lo
    size_t tail_off = 0;       // offset from host_ptr to tail after page_hi
    size_t tail_unaligned = 0; // bytes after page_hi
    bool sd_dirty_ever = true; // initial scan flag for softdirty
};

struct ShadowMem {
    std::vector<uint8_t> data;
    bool initialized = false;
};

struct RpBlock {
    uint64_t hash = 0;
};

struct LiveDumpRule {
    bool enabled = false;
    bool all = false;
    uint64_t every = 0;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    void parse(const char* s) {
        if (!s || !*s) return;
        enabled = true;
        if (strcmp(s, "all") == 0) { all = true; return; }
        if (strncmp(s, "every:", 6) == 0) { every = (uint64_t)std::max(1, atoi(s + 6)); return; }
        const char* p = s;
        while (*p) {
            while (*p == ',' || *p == ' ') ++p;
            if (!*p) break;
            char* endp = nullptr;
            uint64_t a = strtoull(p, &endp, 10);
            uint64_t b = a;
            if (endp && *endp == '-') {
                b = strtoull(endp + 1, &endp, 10);
            }
            if (b < a) std::swap(a, b);
            ranges.push_back({a, b});
            if (!endp || endp == p) break;
            p = endp;
        }
    }
    bool match(uint64_t fid) const {
        if (!enabled) return false;
        if (all) return true;
        if (every > 0 && (fid % every) == 0) return true;
        for (const auto& rg : ranges) {
            if (fid >= rg.first && fid <= rg.second) return true;
        }
        return false;
    }
};

struct CallLogState {
    std::mutex mtx;
    std::atomic<uint8_t> session_state{static_cast<uint8_t>(SmCaptureSessionState::Uninitialized)};
    bool inited = false;
    bool recording = false; // armed via SMRAST_CALLLOG_AUTO=1 or <dir>/calllog.req ("start"/"stop")
    std::string dir;
    std::string pool_dir;
    std::string live_dir;
    LiveDumpRule live_dump;
    uint32_t gop_interval = 300;
    DirtyMode dirty_mode = DirtyMode::AUTO;
    bool fastcdc_enabled = true;
    bool async_diff = true; // Stage-1 async dirty-page diff/XOR/FastCDC worker (0ms diff on game thread!)
    bool dedup_ds = true;   // Stage-1 background CopyDS/UpdateDS deduplication (0ns overhead on game thread!)
    SmDescStateTracker ds_tracker; // Solely owned by Stage-1 encoder_loop() (no lock needed)
    int clear_refs_fd = -1;
    int pagemap_fd = -1;
    int uffd_fd = -1;
    bool uffd_wp_ready = false;
    uint64_t uffd_slabs_created = 0;
    uint64_t uffd_scans = 0;
    uint64_t uffd_dirty_pages = 0;
    std::vector<uint64_t> pagemap_scratch;
    std::vector<uint32_t> ww_pages_scratch;
    ZstdApi zstd;

    // Global object creation log (persisted to <dir>/init.smcl.zst)
    std::vector<uint8_t> init_stream;
    std::vector<StreamCut> init_cuts;
    DirtyArena init_arena;
    bool init_dirty = false;

    // Global deduplicated resource pool index (own mutex so async encoder never contends with game thread!)
    struct PoolBlobKey {
        uint64_t h0 = 0;
        uint64_t h1 = 0;
        uint64_t raw_len = 0;
        uint64_t ext_tag = 0;
        bool operator==(const PoolBlobKey& o) const {
            return h0 == o.h0 && h1 == o.h1 && raw_len == o.raw_len && ext_tag == o.ext_tag;
        }
    };
    struct PoolBlobKeyHash {
        size_t operator()(const PoolBlobKey& k) const noexcept {
            return static_cast<size_t>(k.h0 ^ (k.h1 * 0x9E3779B97F4A7C15ull) ^ (k.raw_len * 0xBF58476D1CE4E5B9ull) ^ k.ext_tag);
        }
    };
    enum class PoolEntryState : uint8_t { Writing = 1, Committed = 2, Failed = 3 };
    std::mutex pool_seen_mtx;
    std::unordered_map<PoolBlobKey, PoolEntryState, PoolBlobKeyHash> pool_seen;
    std::unordered_set<PoolBlobKey, PoolBlobKeyHash> pool_seen_once;
    std::atomic<uint64_t> pool_hits{0};
    std::atomic<uint64_t> pool_misses{0};
    std::atomic<uint64_t> pool_raw_bytes{0};
    std::atomic<uint64_t> pool_disk_bytes{0};
    std::atomic<uint64_t> capture_errors{0};
    std::unordered_set<uint64_t> bda_mods;
    std::unordered_set<VkPipeline> bda_pipes;

    // Mapped HOST_VISIBLE memory regions + persistent shadows across map/unmap
    struct BufBinding { VkDeviceMemory mem; VkDeviceSize off; VkDeviceSize size; VkBufferUsageFlags usage; };
    struct DsBufEntry { VkBuffer buf; VkDeviceSize off; VkDeviceSize range; bool is_dyn; };
    struct CbBufSlice { VkBuffer buf; VkDeviceSize off; VkDeviceSize size; bool bounded; };
    struct CbDrawIdxVb {
        VkBuffer vb; VkDeviceSize vb_off; VkDeviceSize vb_stride;
        VkBuffer ib; VkDeviceSize ib_off; uint32_t ib_type;
        uint32_t idx_cnt; uint32_t first_idx; int32_t vtx_off;
    };
    struct CbDsBind { std::vector<VkDescriptorSet> sets; std::vector<uint32_t> dyn_offs; };
    struct CbImgCopy { VkBuffer src; VkImage dst; VkBufferImageCopy reg; };
    struct ImgInfo { VkFormat fmt; uint32_t w, h, d, mips, layers; };
    struct ImgBinding { VkDeviceMemory mem; VkDeviceSize off; VkDeviceSize size; };
    struct CbScanMeta {
        bool has_gpu_work = false;
        bool uses_bda_pipe = false;
        bool has_pre_hash = false;
        Hash128 pre_hash{};
        uint32_t draw_cnt = 0;
        uint32_t dispatch_cnt = 0;
        std::vector<CbBufSlice> slices;
        std::vector<CbDrawIdxVb> draw_idx_vbs;
        std::vector<CbBufSlice> copy_buf_slices;
        std::vector<CbImgCopy> copy_img_slices;
        std::vector<VkBufferView> bv_binds;
        std::vector<VkImageView> iv_binds;
        std::vector<VkImage> img_binds;
        std::vector<CbDsBind> ds_binds;
    };
    struct BViewSlice { VkBuffer buf; VkDeviceSize off; VkDeviceSize range; };
    std::unordered_map<uint64_t, uint64_t> obj_gen;
    uint64_t next_obj_gen = 1u;
    std::unordered_map<VkDeviceMemory, VkDeviceSize> alloc_sizes;
    std::unordered_set<VkDeviceMemory> hv_mems;
    std::unordered_map<VkDeviceMemory, VkBufferUsageFlags> mem_usage;
    std::unordered_map<VkDeviceMemory, std::vector<std::pair<VkDeviceSize, VkDeviceSize>>> mem_active_ranges;
    std::unordered_map<VkDeviceMemory, std::vector<std::pair<VkDeviceSize, VkDeviceSize>>> mem_bda_ranges;
    std::unordered_map<VkDeviceMemory, bool> mem_has_any_bind;
    std::unordered_map<VkBuffer, VkBufferUsageFlags> buf_app_usage;
    std::unordered_map<VkBuffer, VkDeviceSize> buf_sizes;
    std::unordered_map<VkBuffer, BufBinding> buf_bindings;
    std::unordered_map<VkImage, VkFormat> img_formats;
    std::unordered_map<VkImage, ImgInfo> img_infos;
    std::unordered_map<VkImage, ImgBinding> img_bindings;
    std::unordered_map<VkImageView, VkImage> iview_imgs;
    struct PipeVtxInfo { uint32_t inst_mask = 0u; uint32_t strides[16]{}; };
    std::unordered_map<VkBufferView, BViewSlice> bview_slices;
    std::unordered_map<VkPipeline, PipeVtxInfo> pipe_vtx_info;
    std::unordered_map<uint64_t, uint64_t> as_sizes;
    std::unordered_map<VkDeviceMemory, MappedRegion> mapped;
    std::unordered_map<VkDeviceMemory, ShadowMem> shadows;

    // Recorded SmSecCmd serialized blobs per CB key (void* = VkCommandBuffer or SmCommandBuffer*)
    std::unordered_map<void*, std::vector<uint8_t>> cb_blobs;
    std::unordered_map<void*, CbScanMeta> cb_meta;

    // Active frame command stream
    std::vector<uint8_t> cur_stream;
    std::vector<StreamCut> cur_cuts;
    DirtyArena cur_arena;
    std::vector<RpBlock> cur_rp_blocks;
    std::vector<uint8_t> active_rp_buf;
    bool in_rp_block = false;
    void* rp_owner = nullptr;
    std::unordered_set<uint64_t> prev_frame_rp_hashes;

    // Per-frame telemetry
    uint64_t frame_buf_delta_bytes = 0;
    uint64_t frame_scan_us = 0;
    uint32_t frame_draws = 0;
    uint32_t frame_dispatches = 0;
    uint32_t frame_rp_repeats = 0;
    FILE* index_f = nullptr;

    // Persistent 4-worker parallel memcmp scanner (fallback for MEMCMP mode)
    static constexpr int kScanThreads = 4;
    struct ScanJob {
        const uint8_t* src = nullptr;
        const uint8_t* dst = nullptr;
        size_t lo[kScanThreads]{};
        size_t hi[kScanThreads]{};
        std::vector<std::pair<size_t, size_t>> out[kScanThreads];
        std::mutex mtx;
        std::condition_variable cv;
        std::condition_variable done_cv;
        uint64_t gen = 0;
        int remaining = 0;
        bool stop = false;
        bool started = false;
        std::thread workers[kScanThreads];

        void start() {
            if (started) return;
            started = true;
            stop = false;
            for (int t = 0; t < kScanThreads; ++t) {
                workers[t] = std::thread([this, t]() {
                    uint64_t my_gen = 0;
                    for (;;) {
                        {
                            std::unique_lock<std::mutex> lk(mtx);
                            cv.wait(lk, [&] { return stop || gen != my_gen; });
                            if (stop) break;
                            my_gen = gen;
                        }
                        out[t].clear();
                        size_t pos = lo[t], end = hi[t];
                        constexpr size_t kChunk = 64u, kPage = 4096u;
                        while (pos < end) {
                            size_t prem = std::min(kPage, end - pos);
                            if (prem >= kChunk && std::memcmp(src + pos, dst + pos, prem) == 0) { pos += prem; continue; }
                            size_t pend = pos + prem;
                            while (pos < pend) {
                                size_t step = std::min(kChunk, pend - pos);
                                if (std::memcmp(src + pos, dst + pos, step) == 0) { pos += step; continue; }
                                size_t s0 = pos;
                                pos += step;
                                while (pos < end) {
                                    size_t s2 = std::min(kChunk, end - pos);
                                    if (std::memcmp(src + pos, dst + pos, s2) == 0) break;
                                    pos += s2;
                                }
                                out[t].push_back({s0, pos});
                                if (pos > pend) pend = std::min(end, pos + kPage);
                            }
                        }
                        {
                            std::lock_guard<std::mutex> lk(mtx);
                            if (--remaining == 0) done_cv.notify_one();
                        }
                    }
                });
            }
        }
        void shutdown() {
            if (!started) return;
            {
                std::lock_guard<std::mutex> lk(mtx);
                stop = true;
            }
            cv.notify_all();
            for (int t = 0; t < kScanThreads; ++t) if (workers[t].joinable()) workers[t].join();
            started = false;
        }
    } scanner;

    // Async 2-stage background pipeline:
    //   Stage 1: 1 ordered Delta-Encoder thread (diff/XOR/FastCDC/pool dedup — sole owner of shadows!)
    //   Stage 2: 3 parallel frame zstd writers + 3 parallel pool zstd writers
    static constexpr int kFrameWriterThreads = 3;
    static constexpr int kPoolWriterThreads = 3;
    std::mutex e_mtx;
    std::condition_variable e_cv;
    std::condition_variable e_drain_cv;
    std::deque<EncodeJob> e_queue;
    std::vector<DirtyArena> free_arenas;
    bool e_stop = false;
    bool e_busy = false;
    std::thread e_thread;
    std::mutex index_mtx;
    std::mutex w_mtx;
    std::condition_variable w_cv;
    std::condition_variable w_drain_cv;
    std::deque<WriteJob> w_queue;
    bool w_stop = false;
    int w_busy_cnt = 0;
    bool w_started = false;
    std::thread w_threads[kFrameWriterThreads];
    std::mutex p_mtx;
    std::condition_variable p_cv;
    std::condition_variable p_drain_cv;
    std::deque<WriteJob> p_queue;
    size_t p_queue_bytes = 0;
    bool p_stop = false;
    int p_busy_cnt = 0;
    std::thread p_threads[kPoolWriterThreads];
    uint64_t present_frames = 0;

    ~CallLogState() {
        g_sm_calllog_enabled = false;
        for (auto& kv : mapped) {
            if (kv.second.ww_slot >= 0) {
                ww_unregister_slab(kv.second.ww_slot);
                kv.second.ww_slot = -1;
            }
#ifdef __linux__
            if (kv.second.track_mode == SlabTrackMode::UFFD_WP && uffd_fd >= 0 && kv.second.host_ptr && kv.second.uffd_len > 0) {
                struct uffdio_range rg{(uint64_t)(uintptr_t)kv.second.host_ptr, (uint64_t)kv.second.uffd_len};
                ioctl(uffd_fd, UFFDIO_UNREGISTER, &rg);
                kv.second.track_mode = SlabTrackMode::MEMCMP;
            }
#endif
        }
        if (uffd_fd >= 0) { close(uffd_fd); uffd_fd = -1; }
        if (clear_refs_fd >= 0) { close(clear_refs_fd); clear_refs_fd = -1; }
        if (pagemap_fd >= 0) { close(pagemap_fd); pagemap_fd = -1; }
        scanner.shutdown();
        if (w_started) {
            if (init_dirty && (!init_stream.empty() || !init_cuts.empty()) && !dir.empty()) {
                EncodeJob ij;
                ij.is_init = true;
                ij.path = dir + "/init.smcl" + (zstd.ready() ? ".zst" : "");
                ij.raw_ops = std::move(init_stream);
                ij.cuts = std::move(init_cuts);
                ij.arena = std::move(init_arena);
                init_dirty = false;
                {
                    std::lock_guard<std::mutex> lk(e_mtx);
                    e_queue.push_back(std::move(ij));
                }
                e_cv.notify_one();
            }
            if (recording && present_frames == 0 && (!cur_stream.empty() || !cur_cuts.empty()) && !dir.empty()) {
                EncodeJob fj;
                fj.frame_id = 1;
                fj.is_gop = true;
                fj.path = dir + "/f000001.smcl" + (zstd.ready() ? ".zst" : "");
                fj.raw_ops = std::move(cur_stream);
                fj.cuts = std::move(cur_cuts);
                fj.arena = std::move(cur_arena);
                fj.draws = frame_draws;
                fj.dispatches = frame_dispatches;
                fj.scan_us = frame_scan_us;
                {
                    std::lock_guard<std::mutex> lk(e_mtx);
                    e_queue.push_back(std::move(fj));
                }
                e_cv.notify_one();
            }
            // Stop Stage 1 (encoder) FIRST so it finishes pushing all WriteJobs/PoolJobs
            {
                std::lock_guard<std::mutex> lk(e_mtx);
                e_stop = true;
            }
            e_cv.notify_all();
            if (e_thread.joinable()) e_thread.join();
            // Stop Stage 2 (pool + frame zstd writers)
            {
                std::lock_guard<std::mutex> lk(p_mtx);
                p_stop = true;
            }
            p_cv.notify_all();
            for (int t = 0; t < kPoolWriterThreads; ++t) if (p_threads[t].joinable()) p_threads[t].join();
            {
                std::lock_guard<std::mutex> lk(w_mtx);
                w_stop = true;
            }
            w_cv.notify_all();
            for (int t = 0; t < kFrameWriterThreads; ++t) if (w_threads[t].joinable()) w_threads[t].join();
            w_started = false;
        }
        if (index_f) { fflush(index_f); fclose(index_f); index_f = nullptr; }
    }
};

CallLogState g_cl;

static void append_u8(std::vector<uint8_t>& v, uint8_t x) { v.push_back(x); }
static void append_u32(std::vector<uint8_t>& v, uint32_t x) {
    size_t n = v.size(); v.resize(n + 4); std::memcpy(v.data() + n, &x, 4);
}
static void append_i32(std::vector<uint8_t>& v, int32_t x) {
    size_t n = v.size(); v.resize(n + 4); std::memcpy(v.data() + n, &x, 4);
}
static void append_u64(std::vector<uint8_t>& v, uint64_t x) {
    size_t n = v.size(); v.resize(n + 8); std::memcpy(v.data() + n, &x, 8);
}
static void append_bytes(std::vector<uint8_t>& v, const void* p, size_t n) {
    if (!n) return;
    size_t old = v.size(); v.resize(old + n); std::memcpy(v.data() + old, p, n);
}
static void append_str(std::vector<uint8_t>& v, const char* s) {
    uint32_t len = s ? (uint32_t)strlen(s) : 0u;
    append_u32(v, len);
    if (len) append_bytes(v, s, len);
}

static std::vector<uint8_t>& active_sink_locked(void* cb_key = nullptr) {
    return (g_cl.in_rp_block && (!cb_key || g_cl.rp_owner == cb_key)) ? g_cl.active_rp_buf : g_cl.cur_stream;
}

static std::vector<uint8_t>& obj_sink_locked() {
    if (!g_cl.recording) g_cl.init_dirty = true;
    return g_cl.recording ? g_cl.cur_stream : g_cl.init_stream;
}

static bool spirv_uses_physical_storage_buffer(const void* code, size_t byte_len) {
    if (!code || byte_len < 20) return false;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(code);
    if (w[0] != 0x07230203u) return false;
    size_t n = byte_len / 4u;
    size_t i = 5u;
    while (i < n) {
        uint32_t wc = w[i] >> 16;
        uint32_t op = w[i] & 0xFFFFu;
        if (wc == 0 || i + wc > n) break;
        if (op == 17u && wc >= 2u) {
            if (w[i + 1] == 5347u) return true;
        } else if (op == 14u) {
            break;
        }
        i += wc;
    }
    return false;
}

static inline uint64_t pool_ext_tag(const char* ext) {
    uint64_t ek = 0x517CC1B727220A95ull;
    if (ext) {
        for (const char* p = ext; *p; ++p) ek = (ek * 1315423911ull) ^ static_cast<uint8_t>(*p);
    }
    return ek;
}

static inline CallLogState::PoolBlobKey pool_seen_key(const Hash128& h, size_t raw_len, const char* ext) {
    return CallLogState::PoolBlobKey{h.h0, h.h1, static_cast<uint64_t>(raw_len), pool_ext_tag(ext)};
}

static bool write_file_atomic_checked(const std::string& path, const void* data, size_t len) {
    std::string tmp = path + ".tmp";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) return false;
    bool ok = (len == 0) || (fwrite(data, 1, len, f) == len);
    if (fclose(f) != 0) ok = false;
    if (!ok) {
        unlink(tmp.c_str());
        return false;
    }
    if (rename(tmp.c_str(), path.c_str()) != 0) {
        unlink(tmp.c_str());
        return false;
    }
    return true;
}

static Hash128 store_pool_blob_prehashed(const void* data, size_t len, const char* ext, const Hash128& h) {
    const char* eff_ext = ext ? ext : "bin";
    const auto key = pool_seen_key(h, len, eff_ext);
    g_cl.pool_raw_bytes.fetch_add(len, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(g_cl.pool_seen_mtx);
        auto it = g_cl.pool_seen.find(key);
        if (it != g_cl.pool_seen.end() && it->second != CallLogState::PoolEntryState::Failed) {
            g_cl.pool_hits.fetch_add(1u, std::memory_order_relaxed);
            return h;
        }
        g_cl.pool_seen[key] = CallLogState::PoolEntryState::Writing;
    }
    g_cl.pool_misses.fetch_add(1u, std::memory_order_relaxed);

    bool do_zstd = (g_cl.zstd.ready() && len > 64);
    char path[512];
    snprintf(path, sizeof(path), "%s/%016llx%016llx.%s%s",
             g_cl.pool_dir.c_str(), (unsigned long long)h.h0, (unsigned long long)h.h1,
             eff_ext, do_zstd ? ".zst" : "");
    if (g_cl.w_started) {
        WriteJob pj;
        pj.is_pool = true;
        pj.use_zstd = do_zstd;
        pj.path = path;
        pj.pkt.resize(len);
        if (len) std::memcpy(pj.pkt.data(), data, len);
        {
            static constexpr size_t kMaxPoolQueueBytes = 256u * 1024u * 1024u;
            std::unique_lock<std::mutex> plk(g_cl.p_mtx);
            if (g_cl.p_queue.size() >= 8192u || g_cl.p_queue_bytes + len > kMaxPoolQueueBytes) {
                g_cl.p_drain_cv.wait(plk, [&] {
                    return (g_cl.p_queue.size() < 4096u && g_cl.p_queue_bytes < kMaxPoolQueueBytes / 2u) || g_cl.p_stop;
                });
            }
            g_cl.p_queue_bytes += pj.pkt.size();
            g_cl.p_queue.push_back(std::move(pj));
        }
        g_cl.p_cv.notify_one();
        return h;
    }
    if (access(path, F_OK) == 0) {
        std::lock_guard<std::mutex> lk(g_cl.pool_seen_mtx);
        g_cl.pool_seen[key] = CallLogState::PoolEntryState::Committed;
        g_cl.pool_hits.fetch_add(1u, std::memory_order_relaxed);
        return h;
    }
    bool wrote_ok = false;
    size_t disk_bytes = 0;
    if (do_zstd) {
        size_t bound = g_cl.zstd.bound(len);
        std::vector<uint8_t> comp(bound);
        size_t csz = g_cl.zstd.compress(comp.data(), bound, data, len, g_cl.zstd.level);
        if (!g_cl.zstd.is_err(csz)) {
            wrote_ok = write_file_atomic_checked(path, comp.data(), csz);
            disk_bytes = csz;
        }
    } else {
        wrote_ok = write_file_atomic_checked(path, data, len);
        disk_bytes = len;
    }
    {
        std::lock_guard<std::mutex> lk(g_cl.pool_seen_mtx);
        g_cl.pool_seen[key] = wrote_ok ? CallLogState::PoolEntryState::Committed : CallLogState::PoolEntryState::Failed;
    }
    if (wrote_ok) {
        g_cl.pool_disk_bytes.fetch_add(disk_bytes, std::memory_order_relaxed);
    } else {
        g_cl.capture_errors.fetch_add(1u, std::memory_order_relaxed);
        fprintf(stderr, "[SmCallLog] ERROR: failed to persist pool blob %s\n", path);
    }
    return h;
}

static Hash128 store_pool_blob_locked(const void* data, size_t len, const char* ext) {
    return store_pool_blob_prehashed(data, len, ext, hash128(data, len));
}

static bool pool_has_key(const CallLogState::PoolBlobKey& key) {
    std::lock_guard<std::mutex> lk(g_cl.pool_seen_mtx);
    auto it = g_cl.pool_seen.find(key);
    return it != g_cl.pool_seen.end() && it->second != CallLogState::PoolEntryState::Failed;
}

static void emit_dirty_span_impl(VkDeviceMemory mem, VkDeviceSize base_off,
                                 const uint8_t* sp, uint8_t* dp, size_t span_len,
                                 std::vector<uint8_t>& sink, uint64_t& delta_counter) {
    if (span_len == 0) return;
    bool pooled = false;
    // 1. FastCDC Content-Defined Chunking for large dirty spans (>= 128 KB)
    if (g_cl.fastcdc_enabled && span_len >= 128u * 1024u) {
        Hash128 whole_h = hash128(sp, span_len);
        auto whole_k = pool_seen_key(whole_h, span_len, "mem");
        if (pool_has_key(whole_k)) {
            // O(1) whole-blob hit
            g_cl.pool_hits.fetch_add(1u, std::memory_order_relaxed);
            g_cl.pool_raw_bytes.fetch_add(span_len, std::memory_order_relaxed);
            append_u8(sink, SMCL_OP_POOL_BLOB_REF);
            append_u64(sink, (uint64_t)(uintptr_t)mem);
            append_u64(sink, base_off);
            append_u64(sink, span_len);
            append_u64(sink, whole_h.h0);
            append_u64(sink, whole_h.h1);
            std::memcpy(dp, sp, span_len);
            delta_counter += span_len;
            return;
        }
        struct ChkRef { uint32_t len; Hash128 h; };
        std::vector<ChkRef> chunks;
        size_t cur = 0;
        while (cur < span_len) {
            size_t clen = g_gear.next_cut(sp + cur, span_len - cur);
            Hash128 ch = store_pool_blob_locked(sp + cur, clen, "chk");
            chunks.push_back({(uint32_t)clen, ch});
            cur += clen;
        }
        append_u8(sink, SMCL_OP_POOL_CHUNKS_REF);
        append_u64(sink, (uint64_t)(uintptr_t)mem);
        append_u64(sink, base_off);
        append_u32(sink, (uint32_t)chunks.size());
        for (const auto& cr : chunks) {
            append_u32(sink, cr.len);
            append_u64(sink, cr.h.h0);
            append_u64(sink, cr.h.h1);
        }
        std::memcpy(dp, sp, span_len);
        delta_counter += span_len;
        return;
    }

    // 2. Content-addressed 2-strike pool dedup for 4KB..128KB spans
    if (span_len >= 4096u) {
        Hash128 h = hash128(sp, span_len);
        auto key = pool_seen_key(h, span_len, "mem");
        if (pool_has_key(key) || span_len >= 65536u || g_cl.pool_seen_once.count(key)) {
            Hash128 stored = store_pool_blob_prehashed(sp, span_len, "mem", h);
            append_u8(sink, SMCL_OP_POOL_BLOB_REF);
            append_u64(sink, (uint64_t)(uintptr_t)mem);
            append_u64(sink, base_off);
            append_u64(sink, span_len);
            append_u64(sink, stored.h0);
            append_u64(sink, stored.h1);
            std::memcpy(dp, sp, span_len);
            pooled = true;
        } else {
            if (g_cl.pool_seen_once.size() > 65536u) g_cl.pool_seen_once.clear();
            g_cl.pool_seen_once.insert(key);
        }
    }
    if (!pooled) {
        // 3. Adaptive Raw vs XOR (64-bit word-wise fast path — ~6x faster than byte loop)
        size_t raw_z = 0, xor_z = 0;
        size_t k = 0;
        for (; k + 8 <= span_len; k += 8) {
            uint64_t sv, dv;
            std::memcpy(&sv, sp + k, 8);
            std::memcpy(&dv, dp + k, 8);
            if (sv == 0ull) raw_z += 8;
            if (sv == dv) xor_z += 8;
        }
        for (; k < span_len; ++k) {
            if (sp[k] == 0) raw_z++;
            if (sp[k] == dp[k]) xor_z++;
        }
        bool use_xor = (xor_z > raw_z);
        append_u8(sink, use_xor ? SMCL_OP_BUF_DELTA_XOR : SMCL_OP_BUF_DELTA);
        append_u64(sink, (uint64_t)(uintptr_t)mem);
        append_u64(sink, base_off);
        append_u32(sink, (uint32_t)span_len);
        size_t out_off = sink.size();
        sink.resize(out_off + span_len);
        uint8_t* xout = sink.data() + out_off;
        if (use_xor) {
            size_t j = 0;
            for (; j + 8 <= span_len; j += 8) {
                uint64_t sv, dv;
                std::memcpy(&sv, sp + j, 8);
                std::memcpy(&dv, dp + j, 8);
                uint64_t xv = sv ^ dv;
                std::memcpy(xout + j, &xv, 8);
                std::memcpy(dp + j, &sv, 8);
            }
            for (; j < span_len; ++j) {
                uint8_t nv = sp[j];
                xout[j] = nv ^ dp[j];
                dp[j] = nv;
            }
        } else {
            std::memcpy(xout, sp, span_len);
            std::memcpy(dp, sp, span_len);
        }
    }
    delta_counter += span_len;
}

static void emit_dirty_span_locked(VkDeviceMemory mem, VkDeviceSize base_off,
                                   const uint8_t* sp, uint8_t* dp, size_t span_len,
                                   std::vector<uint8_t>& sink) {
    emit_dirty_span_impl(mem, base_off, sp, dp, span_len, sink, g_cl.frame_buf_delta_bytes);
}

static void diff_raw_dirty_entry_async(const RawDirtyEntry& e, const DirtyArena& arena, std::vector<uint8_t>& sink, uint64_t& delta_counter) {
    if (e.len == 0 || !arena.ptr || e.arena_off + e.len > arena.size) return;
    constexpr size_t kChunk = 64u;
    constexpr size_t kPage = 4096u;
    auto& sh = g_cl.shadows[e.mem];
    const VkDeviceSize need_sz = std::max<VkDeviceSize>(e.total_size, e.base_off + e.len);
    if (!sh.initialized || sh.data.size() < need_sz) {
        sh.data.resize((size_t)need_sz, 0u);
        sh.initialized = true;
    }
    const uint8_t* src = arena.ptr + e.arena_off;
    uint8_t* dst = sh.data.data() + e.base_off;
    const size_t rlen = e.len;
    size_t pos = 0;
    while (pos < rlen) {
        size_t page_rem = std::min(kPage, rlen - pos);
        if (page_rem >= kChunk && std::memcmp(src + pos, dst + pos, page_rem) == 0) {
            pos += page_rem;
            continue;
        }
        size_t page_end = pos + page_rem;
        while (pos < page_end) {
            size_t step = std::min(kChunk, page_end - pos);
            if (std::memcmp(src + pos, dst + pos, step) == 0) {
                pos += step;
                continue;
            }
            size_t s0 = pos;
            pos += step;
            while (pos < rlen) {
                size_t s2 = std::min(kChunk, rlen - pos);
                if (std::memcmp(src + pos, dst + pos, s2) == 0) break;
                pos += s2;
            }
            emit_dirty_span_impl(e.mem, e.base_off + s0, src + s0, dst + s0, pos - s0, sink, delta_counter);
            if (pos > page_end) page_end = std::min(rlen, pos + kPage);
        }
    }
}

struct FrozenSnapRange {
    size_t lo = 0;
    size_t len = 0;
    size_t snap_off = 0;
};

static void scan_frozen_snapshot_locked(VkDeviceMemory mem, const MappedRegion& r,
                                        const uint8_t* snap_base,
                                        const std::vector<FrozenSnapRange>& snap_ranges,
                                        std::vector<uint8_t>& sink) {
    constexpr size_t kChunk = 64u;
    constexpr size_t kPage = 4096u;
    if (!snap_base || snap_ranges.empty()) return;

    // Stage-1 Async Diff Fast Path: copy from the SAME frozen snapshot into DirtyArena
    if (g_cl.async_diff && g_cl.w_started && (&sink == &g_cl.cur_stream || &sink == &g_cl.init_stream)) {
        const bool is_init_sink = (&sink == &g_cl.init_stream);
        DirtyArena& arena = is_init_sink ? g_cl.init_arena : g_cl.cur_arena;
        StreamCut cut;
        cut.stream_off = sink.size();
        cut.dirty.reserve(snap_ranges.size());
        const VkDeviceSize total_sz = r.offset + r.size;
        for (const auto& sr : snap_ranges) {
            if (sr.len == 0u) continue;
            size_t aoff = 0;
            uint8_t* dst_p = arena.alloc_uninit(sr.len, aoff);
            if (!dst_p) continue;
            std::memcpy(dst_p, snap_base + sr.snap_off, sr.len);
            cut.dirty.push_back({mem, r.offset + sr.lo, total_sz, aoff, sr.len});
        }
        if (!cut.dirty.empty()) {
            auto& cuts = is_init_sink ? g_cl.init_cuts : g_cl.cur_cuts;
            cuts.push_back(std::move(cut));
        }
        return;
    }

    auto& sh = g_cl.shadows[mem];
    VkDeviceSize need_sz = r.offset + r.size;
    if (!sh.initialized || sh.data.size() < need_sz) {
        sh.data.resize((size_t)need_sz, 0u);
        sh.initialized = true;
    }
    uint8_t* dst = sh.data.data() + r.offset;

    for (const auto& sr : snap_ranges) {
        if (sr.len == 0u) continue;
        const uint8_t* sptr = snap_base + sr.snap_off;
        uint8_t* dptr = dst + sr.lo;
        size_t pos = 0;
        const size_t rlen = sr.len;
        while (pos < rlen) {
            size_t page_rem = std::min(kPage, rlen - pos);
            if (page_rem >= kChunk && std::memcmp(sptr + pos, dptr + pos, page_rem) == 0) {
                pos += page_rem;
                continue;
            }
            size_t page_end = pos + page_rem;
            while (pos < page_end) {
                size_t step = std::min(kChunk, page_end - pos);
                if (std::memcmp(sptr + pos, dptr + pos, step) == 0) {
                    pos += step;
                    continue;
                }
                size_t s0 = pos;
                pos += step;
                while (pos < rlen) {
                    size_t s2 = std::min(kChunk, rlen - pos);
                    if (std::memcmp(sptr + pos, dptr + pos, s2) == 0) break;
                    pos += s2;
                }
                emit_dirty_span_locked(mem, r.offset + sr.lo + s0, sptr + s0, dptr + s0, pos - s0, sink);
                if (pos > page_end) page_end = std::min(rlen, pos + kPage);
            }
        }
    }
}

static void scan_mapped_ranges_locked(VkDeviceMemory mem, const MappedRegion& r,
                                      const std::vector<std::pair<size_t, size_t>>& scan_ranges,
                                      std::vector<uint8_t>& sink) {
    if (!r.host_ptr || r.size == 0 || scan_ranges.empty()) return;

    // Single-Copy Submit Cut (N06): snapshot every dirty range ONCE into a frozen scratch buffer,
    // then run diffing, XOR encoding, pool dedup, and shadow updates purely against the frozen bytes!
    size_t total_snap_bytes = 0u;
    for (const auto& rg : scan_ranges) {
        if (rg.second > rg.first) total_snap_bytes += (rg.second - rg.first);
    }
    if (total_snap_bytes == 0u) return;

    // Fast path for async_diff when directly copying into DirtyArena (already single-copy!)
    if (g_cl.async_diff && g_cl.w_started && (&sink == &g_cl.cur_stream || &sink == &g_cl.init_stream)) {
        const bool is_init_sink = (&sink == &g_cl.init_stream);
        DirtyArena& arena = is_init_sink ? g_cl.init_arena : g_cl.cur_arena;
        StreamCut cut;
        cut.stream_off = sink.size();
        cut.dirty.reserve(scan_ranges.size());
        const VkDeviceSize total_sz = r.offset + r.size;
        for (const auto& rg : scan_ranges) {
            if (rg.second <= rg.first) continue;
            const size_t rlen = rg.second - rg.first;
            size_t aoff = 0;
            uint8_t* dst_p = arena.alloc_uninit(rlen, aoff);
            if (!dst_p) continue;
            cl_snapshot_copy(dst_p, r.host_ptr + rg.first, rlen, r.is_device_local);
            cut.dirty.push_back({mem, r.offset + rg.first, total_sz, aoff, rlen});
        }
        if (!cut.dirty.empty()) {
            auto& cuts = is_init_sink ? g_cl.init_cuts : g_cl.cur_cuts;
            cuts.push_back(std::move(cut));
        }
        return;
    }

    static thread_local std::vector<uint8_t> cut_snap;
    if (cut_snap.size() < total_snap_bytes) cut_snap.resize(total_snap_bytes);
    std::vector<FrozenSnapRange> snap_ranges;
    snap_ranges.reserve(scan_ranges.size());
    size_t off = 0u;
    for (const auto& rg : scan_ranges) {
        if (rg.second <= rg.first) continue;
        const size_t rlen = rg.second - rg.first;
        cl_snapshot_copy(cut_snap.data() + off, r.host_ptr + rg.first, rlen, r.is_device_local);
        snap_ranges.push_back({rg.first, rlen, off});
        off += rlen;
    }
    scan_frozen_snapshot_locked(mem, r, cut_snap.data(), snap_ranges, sink);
}

static void harvest_ww_slab_locked(VkDeviceMemory mem, MappedRegion& r, std::vector<uint8_t>& sink, bool rearm) {
    if (r.ww_slot < 0) return;
    WwSlab& s = g_ww_slabs[r.ww_slot];
    bool has_edges = (r.head_unaligned > 0 || r.tail_unaligned > 0);
    uint32_t dcnt = s.dirty_cnt.load(std::memory_order_acquire);
    uint32_t ovf = s.overflow.load(std::memory_order_acquire);
    uint32_t ah = s.active_handlers.load(std::memory_order_acquire);
    if (dcnt == 0u && ovf == 0u && ah == 0u && !has_edges) return;

    // Acquire per-slab snapshot lock via seq_cst XCHG & quiesce in-flight SIGSEGV handlers ->
    // mathematically 0 x86-64 TSO store-buffer races and 0 torn reads!
    s.snap_owner.store((uintptr_t)pthread_self(), std::memory_order_release);
    s.snap_lock.exchange(1u, std::memory_order_seq_cst);
    while (s.active_handlers.load(std::memory_order_seq_cst) != 0u) cl_cpu_pause();
    dcnt = s.dirty_cnt.load(std::memory_order_acquire);
    ovf = s.overflow.load(std::memory_order_acquire);

    auto& pages = g_cl.ww_pages_scratch;
    pages.clear();
    if (ovf != 0u) {
        // Full-slab conservative harvest on overflow or bounded-spin fallback: guarantees 0 missed bytes.
        pages.reserve(s.num_pages);
        for (uint32_t pg = 0; pg < s.num_pages; ++pg) pages.push_back(pg);
    } else if (dcnt >= s.num_pages) {
        for (uint32_t pg = 0; pg < s.num_pages; ++pg) {
            if (s.dirty_bytes[pg]) pages.push_back(pg);
        }
    } else if (dcnt > 0u) {
        pages.reserve(dcnt);
        for (uint32_t i = 0; i < dcnt; ++i) pages.push_back(s.dirty_list[i]);
        std::sort(pages.begin(), pages.end());
        pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    }

    // Build coalesced dirty byte ranges & re-arm PROT_READ BEFORE reading (guarantees 0 torn reads!)
    std::vector<std::pair<size_t, size_t>> ranges;
    if (r.head_unaligned > 0) ranges.push_back({0u, r.head_unaligned});
    size_t i = 0;
    const uintptr_t slo = s.lo.load(std::memory_order_acquire);
    const size_t base_delta = (size_t)(slo - (uintptr_t)r.host_ptr);
    bool any_rearm_fail = false;
    std::vector<uint32_t> failed_pages;
    const ClPageGeom& pg_geom = cl_page_geom();
    while (i < pages.size()) {
        uint32_t p0 = pages[i];
        uint32_t p1 = p0 + 1u;
        while (i + 1 < pages.size() && pages[i + 1] == p1) { ++i; ++p1; }
        ++i;
        if (rearm) {
            if (mprotect((void*)(slo + ((uintptr_t)p0 << pg_geom.shift)), (size_t)(p1 - p0) << pg_geom.shift, PROT_READ) != 0) {
                any_rearm_fail = true;
                for (uint32_t pg = p0; pg < p1; ++pg) failed_pages.push_back(pg);
            }
        }
        size_t lo = base_delta + ((size_t)p0 << pg_geom.shift);
        size_t hi = std::min<size_t>((size_t)r.size, base_delta + ((size_t)p1 << pg_geom.shift));
        if (lo < hi) ranges.push_back({lo, hi});
    }
    if (r.tail_unaligned > 0) ranges.push_back({r.tail_off, r.tail_off + r.tail_unaligned});

    // Clear dirty flags BEFORE releasing snap_lock (keep failed-rearm pages sticky so they never die!)
    for (uint32_t pg : pages) s.dirty_bytes[pg] = 0u;
    s.dirty_cnt.store(0u, std::memory_order_release);
    if (any_rearm_fail) {
        for (uint32_t pg : failed_pages) s.dirty_bytes[pg] = 1u;
        s.overflow.store(1u, std::memory_order_release);
        static std::atomic<uint32_t> s_rearm_warn{0};
        if (s_rearm_warn.fetch_add(1u, std::memory_order_relaxed) < 8u) {
            fprintf(stderr, "[SmCallLog] WARN: mprotect(PROT_READ) failed on %zu pages — keeping sticky for rescan\n", failed_pages.size());
        }
    } else {
        s.overflow.store(0u, std::memory_order_release);
    }

    if (!ranges.empty()) {
        scan_mapped_ranges_locked(mem, r, ranges, sink);
    }
    s.snap_lock.store(0u, std::memory_order_seq_cst);
    s.snap_owner.store(0u, std::memory_order_release);
}


// Linux kernel PM_SOFT_DIRTY (pagemap bit 55) is NOT tracked on VM_PFNMAP / VM_IO mappings
// (such as NVIDIA proprietary vkMapMemory slabs). Fail closed by inspecting /proc/self/smaps
// VmFlags so SOFTDIRTY can never silently drop GPU buffer writes.
static bool vma_supports_softdirty(uintptr_t addr) {
#ifdef __linux__
    FILE* fp = fopen("/proc/self/smaps", "r");
    if (!fp) return false;
    char line[512];
    bool in_vma = false;
    bool ok = true;
    while (fgets(line, sizeof(line), fp)) {
        if (!in_vma) {
            unsigned long long lo = 0, hi = 0;
            if (sscanf(line, "%llx-%llx ", &lo, &hi) == 2) {
                if (addr >= (uintptr_t)lo && addr < (uintptr_t)hi) in_vma = true;
            }
        } else {
            if (strncmp(line, "VmFlags:", 8) == 0) {
                // Token-exact check for "pf" (VM_PFNMAP) or "io" (VM_IO)
                char* tok = line + 8;
                while (*tok) {
                    while (*tok == ' ' || *tok == '\t' || *tok == '\n' || *tok == '\r') ++tok;
                    if (!*tok) break;
                    char* end = tok;
                    while (*end && *end != ' ' && *end != '\t' && *end != '\n' && *end != '\r') ++end;
                    size_t len = (size_t)(end - tok);
                    if ((len == 2 && tok[0] == 'p' && tok[1] == 'f') ||
                        (len == 2 && tok[0] == 'i' && tok[1] == 'o')) {
                        ok = false;
                        break;
                    }
                    tok = end;
                }
                break;
            }
            // Next VMA header reached without VmFlags -> fail closed
            unsigned long long lo = 0, hi = 0;
            if (sscanf(line, "%llx-%llx ", &lo, &hi) == 2) { ok = false; break; }
        }
    }
    fclose(fp);
    return in_vma && ok;
#else
    (void)addr;
    return false;
#endif
}

static void harvest_softdirty_all_locked(std::vector<uint8_t>& sink) {
    if (g_cl.pagemap_fd < 0 || g_cl.clear_refs_fd < 0) return;
    // N05: Linux /proc/self/pagemap + /proc/self/clear_refs has an unavoidable non-atomic window
    // between pread(pagemap) and pwrite(clear_refs, "4"). Sparse pagemap exclusion is ONLY sound when
    // global writer quiescence is explicitly certified via SMRAST_SOFTDIRTY_QUIESCENT=1; otherwise
    // we MUST reconcile full slabs after clear_refs so writes landing inside the window are NEVER lost!
    const bool quiescent_proven = []() {
        const char* e = getenv("SMRAST_SOFTDIRTY_QUIESCENT");
        return e && atoi(e) != 0;
    }();
    struct PendingSd { VkDeviceMemory mem; MappedRegion* r; std::vector<std::pair<size_t, size_t>> ranges; };
    std::vector<PendingSd> pending;
    bool any_sd = false;
    bool any_io_err = false;
    const ClPageGeom& pg_geom = cl_page_geom();
    for (auto& kv : g_cl.mapped) {
        MappedRegion& r = kv.second;
        if (r.track_mode != SlabTrackMode::SOFTDIRTY || !r.host_ptr || r.size == 0) continue;
        any_sd = true;
        std::vector<std::pair<size_t, size_t>> ranges;
        if (!quiescent_proven || r.sd_dirty_ever) {
            ranges.push_back({0u, (size_t)r.size});
            r.sd_dirty_ever = false;
        } else {
            uintptr_t p_lo = ((uintptr_t)r.host_ptr) & ~static_cast<uintptr_t>(pg_geom.mask);
            uintptr_t p_hi = (((uintptr_t)r.host_ptr + (size_t)r.size) + pg_geom.mask) & ~static_cast<uintptr_t>(pg_geom.mask);
            size_t npages = (size_t)((p_hi - p_lo) >> pg_geom.shift);
            if (npages == 0) continue;
            if (g_cl.pagemap_scratch.size() < npages) g_cl.pagemap_scratch.resize(npages);
            off_t file_off = (off_t)((p_lo >> pg_geom.shift) * 8ULL);
            ssize_t got = pread(g_cl.pagemap_fd, g_cl.pagemap_scratch.data(), npages * 8u, file_off);
            if (got == (ssize_t)(npages * 8u)) {
                size_t p = 0;
                while (p < npages) {
                    if ((g_cl.pagemap_scratch[p] & (1ULL << 55)) == 0) { ++p; continue; }
                    size_t p0 = p;
                    while (p < npages && (g_cl.pagemap_scratch[p] & (1ULL << 55)) != 0) ++p;
                    uintptr_t b0 = p_lo + (p0 << pg_geom.shift);
                    uintptr_t b1 = p_lo + (p << pg_geom.shift);
                    uintptr_t r0 = std::max(b0, (uintptr_t)r.host_ptr);
                    uintptr_t r1 = std::min(b1, (uintptr_t)r.host_ptr + (size_t)r.size);
                    if (r0 < r1) ranges.push_back({(size_t)(r0 - (uintptr_t)r.host_ptr), (size_t)(r1 - (uintptr_t)r.host_ptr)});
                }
            } else {
                any_io_err = true;
                ranges.push_back({0u, (size_t)r.size});
            }
        }
        if (!ranges.empty()) pending.push_back({kv.first, &r, std::move(ranges)});
    }
    if (any_sd) {
        const char c = '4';
        if (pwrite(g_cl.clear_refs_fd, &c, 1, 0) != 1) {
            any_io_err = true;
            g_cl.capture_errors.fetch_add(1u, std::memory_order_release);
            // Fail closed: scan every softdirty slab in full on clear_refs short write / error
            pending.clear();
            for (auto& kv : g_cl.mapped) {
                MappedRegion& r = kv.second;
                if (r.track_mode != SlabTrackMode::SOFTDIRTY || !r.host_ptr || r.size == 0) continue;
                r.sd_dirty_ever = true;
                pending.push_back({kv.first, &r, {{0u, (size_t)r.size}}});
            }
        }
    }
    if (any_io_err && pending.empty()) {
        for (auto& kv : g_cl.mapped) {
            MappedRegion& r = kv.second;
            if (r.track_mode != SlabTrackMode::SOFTDIRTY || !r.host_ptr || r.size == 0) continue;
            pending.push_back({kv.first, &r, {{0u, (size_t)r.size}}});
        }
    }
    for (const auto& item : pending) {
        scan_mapped_ranges_locked(item.mem, *item.r, item.ranges, sink);
    }
}

static bool uffd_wp_probe_init() {
#ifdef __linux__
    if (g_cl.pagemap_fd < 0) return false;
    int uffd = (int)syscall(SYS_userfaultfd, O_CLOEXEC | O_NONBLOCK | UFFD_USER_MODE_ONLY);
    if (uffd < 0) return false;
    struct uffdio_api api{};
    api.api = UFFD_API;
    api.features = UFFD_FEATURE_WP_ASYNC | UFFD_FEATURE_WP_UNPOPULATED;
    if (ioctl(uffd, UFFDIO_API, &api) != 0 || !(api.features & UFFD_FEATURE_WP_ASYNC)) {
        close(uffd);
        return false;
    }
    // 2-page self-test (clean page + dirty page + re-arm check) to guarantee PAGEMAP_SCAN ABI
    // and UFFD_WP_ASYNC work end-to-end without false positives (e.g. PAGE_IS_WPALLOWED vs PAGE_IS_WRITTEN).
    const ClPageGeom& pg_geom = cl_page_geom();
    const size_t ps = pg_geom.size;
    const size_t two_ps = ps * 2u;
    void* pg = mmap(nullptr, two_ps, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (pg == MAP_FAILED) { close(uffd); return false; }
    volatile uint8_t* vp = reinterpret_cast<volatile uint8_t*>(pg);
    vp[0] = 1u;
    vp[ps] = 1u;
    struct uffdio_register reg{};
    reg.range.start = (uint64_t)(uintptr_t)pg;
    reg.range.len = two_ps;
    reg.mode = UFFDIO_REGISTER_MODE_WP;
    struct uffdio_writeprotect wp{};
    wp.range.start = (uint64_t)(uintptr_t)pg;
    wp.range.len = two_ps;
    wp.mode = UFFDIO_WRITEPROTECT_MODE_WP;
    bool ok = false;
    if (ioctl(uffd, UFFDIO_REGISTER, &reg) == 0 && ioctl(uffd, UFFDIO_WRITEPROTECT, &wp) == 0) {
        auto run_scan = [&](struct page_region* out_r, uint64_t cap) -> int {
            struct pm_scan_arg arg{};
            arg.size = sizeof(arg);
            arg.flags = PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC;
            arg.start = (uint64_t)(uintptr_t)pg;
            arg.end = arg.start + two_ps;
            arg.vec = (uint64_t)(uintptr_t)out_r;
            arg.vec_len = cap;
            arg.category_inverted = PAGE_IS_PFNZERO;
            arg.category_mask = PAGE_IS_WRITTEN;
            arg.return_mask = PAGE_IS_WRITTEN;
            return ioctl(g_cl.pagemap_fd, PAGEMAP_SCAN, &arg);
        };
        struct page_region out_reg[4]{};
        // 1. Clean scan must return 0 pages (proves PAGE_IS_WRITTEN != PAGE_IS_WPALLOWED)
        int n0 = run_scan(out_reg, 4);
        // 2. Write ONLY page 1; scan must return exactly page 1 with PAGE_IS_WRITTEN set
        vp[ps] = 2u;
        int n1 = run_scan(out_reg, 4);
        bool dirty_ok = (n1 == 1 &&
                         out_reg[0].start == (uint64_t)(uintptr_t)pg + ps &&
                         out_reg[0].end == (uint64_t)(uintptr_t)pg + two_ps &&
                         (out_reg[0].categories & PAGE_IS_WRITTEN) != 0ULL);
        // 3. Re-arm check: immediate rescan with no further writes must return 0 pages
        int n2 = run_scan(out_reg, 4);
        ok = (n0 == 0 && dirty_ok && n2 == 0);
        struct uffdio_range urg{(uint64_t)(uintptr_t)pg, two_ps};
        ioctl(uffd, UFFDIO_UNREGISTER, &urg);
    }
    munmap(pg, two_ps);
    if (!ok) { close(uffd); return false; }
    g_cl.uffd_fd = uffd;
    g_cl.uffd_wp_ready = true;
    return true;
#else
    return false;
#endif
}

static void uffd_wp_unregister_slab(MappedRegion& r, bool do_munmap) {
#ifdef __linux__
    if (r.track_mode != SlabTrackMode::UFFD_WP) return;
    if (g_cl.uffd_fd >= 0 && r.host_ptr && r.uffd_len > 0) {
        struct uffdio_range urg{(uint64_t)(uintptr_t)r.host_ptr, (uint64_t)r.uffd_len};
        ioctl(g_cl.uffd_fd, UFFDIO_UNREGISTER, &urg);
    }
    if (do_munmap && r.host_ptr && r.uffd_len > 0) {
        munmap(r.host_ptr, r.uffd_len);
    }
    r.host_ptr = r.real_ptr;
    r.uffd_len = 0;
    r.track_mode = SlabTrackMode::MEMCMP;
#else
    (void)r; (void)do_munmap;
#endif
}

static void harvest_uffd_wp_slab_locked(VkDeviceMemory mem, MappedRegion& r, std::vector<uint8_t>& sink, bool rearm) {
#ifdef __linux__
    if (r.track_mode != SlabTrackMode::UFFD_WP || g_cl.pagemap_fd < 0 || !r.host_ptr || !r.real_ptr || r.uffd_len == 0) return;
    const uintptr_t base = (uintptr_t)r.host_ptr;
    const uintptr_t end = base + r.uffd_len;
    uintptr_t cur = base;
    std::vector<std::pair<size_t, size_t>> ranges;
    struct page_region vec[256];
    g_cl.uffd_scans++;
    bool scan_failed = false;
    int last_errno = 0;
    auto& sh = g_cl.shadows[mem];
    while (cur < end) {
        struct pm_scan_arg arg{};
        arg.size = sizeof(arg);
        arg.flags = (rearm ? PM_SCAN_WP_MATCHING : 0ULL) | PM_SCAN_CHECK_WPASYNC;
        arg.start = (uint64_t)cur;
        arg.end = (uint64_t)end;
        arg.vec = (uint64_t)(uintptr_t)vec;
        arg.vec_len = 256u;
        arg.category_inverted = PAGE_IS_PFNZERO;
        arg.category_mask = PAGE_IS_WRITTEN;
        arg.return_mask = PAGE_IS_WRITTEN;
        int n = ioctl(g_cl.pagemap_fd, PAGEMAP_SCAN, &arg);
        if (n < 0) {
            scan_failed = true;
            last_errno = errno;
            break;
        }
        for (int i = 0; i < n; ++i) {
            size_t lo = (size_t)(vec[i].start - base);
            size_t hi = std::min<size_t>((size_t)r.size, (size_t)(vec[i].end - base));
            if (lo < hi) {
                ranges.push_back({lo, hi});
                g_cl.uffd_dirty_pages += ((vec[i].end - vec[i].start) >> cl_page_geom().shift);
            }
        }
        if (arg.walk_end <= cur) {
            scan_failed = true;
            last_errno = EIO;
            break;
        }
        cur = (uintptr_t)arg.walk_end;
    }
    if (scan_failed) {
        g_cl.capture_errors.fetch_add(1u, std::memory_order_relaxed);
        fprintf(stderr, "[SmCallLog] ERROR: PAGEMAP_SCAN failed (errno=%d) at offset 0x%zx/0x%zx; flushing remaining tail fail-closed\n",
                last_errno, (size_t)(cur - base), (size_t)r.size);
        size_t rem_lo = (size_t)(cur - base);
        size_t rem_hi = (size_t)r.size;
        if (rem_lo < rem_hi) {
            ranges.push_back({rem_lo, rem_hi});
        }
    }
    if (!sh.initialized && r.size > 0u) {
        // First harvest on a newly mapped UFFD_WP slab: capture full initial contents once.
        ranges.clear();
        ranges.push_back({0u, static_cast<size_t>(r.size)});
    }
    if (ranges.empty()) return;

    // Single-Copy Submit Cut (N06): copy dirty ranges ONCE from r.host_ptr into immutable uffd_snap,
    // then drive BOTH real_ptr writeback AND diff/XOR/shadow update from that exact same uffd_snap!
    size_t total_snap_bytes = 0u;
    for (const auto& rg : ranges) {
        if (rg.second > rg.first) total_snap_bytes += (rg.second - rg.first);
    }
    if (total_snap_bytes == 0u) return;

    static thread_local std::vector<uint8_t> uffd_snap;
    if (uffd_snap.size() < total_snap_bytes) uffd_snap.resize(total_snap_bytes);
    std::vector<FrozenSnapRange> snap_ranges;
    snap_ranges.reserve(ranges.size());
    size_t soff = 0u;
    for (const auto& rg : ranges) {
        if (rg.second <= rg.first) continue;
        const size_t rlen = rg.second - rg.first;
        cl_snapshot_copy(uffd_snap.data() + soff, r.host_ptr + rg.first, rlen, false);
        snap_ranges.push_back({rg.first, rlen, soff});
        // Write back ONLY modified runs from the frozen snapshot into r.real_ptr
        if (sh.initialized && sh.data.size() >= (size_t)r.offset + rg.second) {
            const uint8_t* prev = sh.data.data() + (size_t)r.offset + rg.first;
            const uint8_t* cur_s = uffd_snap.data() + soff;
            size_t p = 0u;
            while (p < rlen) {
                while (p < rlen && cur_s[p] == prev[p]) ++p;
                size_t s0 = p;
                while (p < rlen && cur_s[p] != prev[p]) ++p;
                if (p > s0) std::memcpy(r.real_ptr + rg.first + s0, cur_s + s0, p - s0);
            }
        } else {
            std::memcpy(r.real_ptr + rg.first, uffd_snap.data() + soff, rlen);
        }
        soff += rlen;
    }
    scan_frozen_snapshot_locked(mem, r, uffd_snap.data(), snap_ranges, sink);
#else
    (void)mem; (void)r; (void)sink; (void)rearm;
#endif
}

static void scan_single_mapped_locked(VkDeviceMemory mem, MappedRegion& r, std::vector<uint8_t>& sink, bool is_unmap = false) {
    if (!r.host_ptr || r.size == 0 || r.size > 2048ull * 1024ull * 1024ull) return;
    if (r.track_mode == SlabTrackMode::UFFD_WP) {
        harvest_uffd_wp_slab_locked(mem, r, sink, !is_unmap);
        return;
    }
    if (r.track_mode == SlabTrackMode::WRITEWATCH) {
        harvest_ww_slab_locked(mem, r, sink, !is_unmap);
        return;
    }
    if (r.track_mode == SlabTrackMode::SOFTDIRTY) {
        if (is_unmap) {
            std::vector<std::pair<size_t, size_t>> full{{0u, (size_t)r.size}};
            scan_mapped_ranges_locked(mem, r, full, sink);
        }
        return;
    }
    auto uit = g_cl.mem_usage.find(mem);
    if (uit != g_cl.mem_usage.end() && uit->second != 0 &&
        (uit->second & ~(VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) == 0) {
        return;
    }

    const size_t total = (size_t)r.size;
    std::vector<std::pair<size_t, size_t>> scan_ranges;
    auto hbit = g_cl.mem_has_any_bind.find(mem);
    if (hbit != g_cl.mem_has_any_bind.end() && hbit->second) {
        auto arit = g_cl.mem_active_ranges.find(mem);
        if (arit == g_cl.mem_active_ranges.end() || arit->second.empty()) return;
        for (const auto& rg : arit->second) {
            if (rg.second <= r.offset || rg.first >= r.offset + total) continue;
            size_t lo = (rg.first > r.offset) ? (size_t)(rg.first - r.offset) : 0u;
            size_t hi = (size_t)std::min<VkDeviceSize>(rg.second - r.offset, (VkDeviceSize)total);
            if (lo < hi) scan_ranges.push_back({lo, hi});
        }
        if (scan_ranges.empty()) return;
        std::sort(scan_ranges.begin(), scan_ranges.end());
        std::vector<std::pair<size_t, size_t>> merged;
        for (const auto& rg : scan_ranges) {
            if (merged.empty() || rg.first > merged.back().second) merged.push_back(rg);
            else if (rg.second > merged.back().second) merged.back().second = rg.second;
        }
        scan_ranges.swap(merged);
    } else {
        scan_ranges.push_back({0u, total});
    }
    scan_mapped_ranges_locked(mem, r, scan_ranges, sink);
}

static void harvest_all_hw_dirty_locked(std::vector<uint8_t>& sink) {
    bool any_sd = false;
    for (auto& kv : g_cl.mapped) {
        MappedRegion& r = kv.second;
        if (r.track_mode == SlabTrackMode::UFFD_WP) {
            harvest_uffd_wp_slab_locked(kv.first, r, sink, true);
        } else if (r.track_mode == SlabTrackMode::WRITEWATCH) {
            harvest_ww_slab_locked(kv.first, r, sink, true);
        } else if (r.track_mode == SlabTrackMode::SOFTDIRTY) {
            any_sd = true;
        }
    }
    if (any_sd) harvest_softdirty_all_locked(sink);
}

static void pool_writer_loop() {
    void* cctx = (g_cl.zstd.create_cctx) ? g_cl.zstd.create_cctx() : nullptr;
    std::vector<uint8_t> comp_buf;
    for (;;) {
        WriteJob job;
        {
            std::unique_lock<std::mutex> lk(g_cl.p_mtx);
            g_cl.p_cv.wait(lk, [] { return g_cl.p_stop || !g_cl.p_queue.empty(); });
            if (g_cl.p_queue.empty()) {
                if (g_cl.p_stop) break;
                continue;
            }
            job = std::move(g_cl.p_queue.front());
            g_cl.p_queue.pop_front();
            if (g_cl.p_queue_bytes >= job.pkt.size()) g_cl.p_queue_bytes -= job.pkt.size();
            else g_cl.p_queue_bytes = 0;
            g_cl.p_busy_cnt++;
        }
        size_t disk_bytes = job.pkt.size();
        bool skip_existing_pool = (access(job.path.c_str(), F_OK) == 0);
        if (!skip_existing_pool) {
            bool wrote_ok = false;
            if (job.use_zstd && g_cl.zstd.ready()) {
                size_t bound = g_cl.zstd.bound(job.pkt.size());
                if (comp_buf.size() < bound) comp_buf.resize(bound);
                size_t csz = (cctx && g_cl.zstd.compress_cctx)
                    ? g_cl.zstd.compress_cctx(cctx, comp_buf.data(), bound, job.pkt.data(), job.pkt.size(), g_cl.zstd.level)
                    : g_cl.zstd.compress(comp_buf.data(), bound, job.pkt.data(), job.pkt.size(), g_cl.zstd.level);
                if (!g_cl.zstd.is_err(csz)) {
                    wrote_ok = write_file_atomic_checked(job.path, comp_buf.data(), csz);
                    disk_bytes = csz;
                }
            } else {
                wrote_ok = write_file_atomic_checked(job.path, job.pkt.data(), job.pkt.size());
                disk_bytes = job.pkt.size();
            }
            if (wrote_ok) {
                g_cl.pool_disk_bytes.fetch_add(disk_bytes, std::memory_order_relaxed);
            } else {
                g_cl.capture_errors.fetch_add(1u, std::memory_order_relaxed);
                fprintf(stderr, "[SmCallLog] ERROR: async pool_writer failed for %s\n", job.path.c_str());
            }
        }
        {
            std::lock_guard<std::mutex> lk(g_cl.p_mtx);
            g_cl.p_busy_cnt--;
            if ((g_cl.p_queue.empty() && g_cl.p_busy_cnt == 0) || g_cl.p_queue.size() < 4096u) {
                g_cl.p_drain_cv.notify_all();
            }
        }
    }
    if (cctx && g_cl.zstd.free_cctx) g_cl.zstd.free_cctx(cctx);
}

// Lossless Stage-1 background descriptor-state deduplicator (runs off the game render thread in encoder_loop()).
// Eliminates redundant identical CopyDS/UpdateDS entries and coalesces adjacent CopyDS epochs into batched ops.
static void dedup_copy_ds_in_pkt(std::vector<uint8_t>& pkt, size_t body_off, SmDescStateTracker& tracker) {
    if (pkt.size() <= body_off) return;
    struct PktCur {
        const uint8_t* p = nullptr;
        size_t len = 0;
        size_t off = 0;
        bool ok = true;
        bool need(size_t n) { if (off + n > len) { ok = false; return false; } return true; }
        uint8_t u8()   { if (!need(1)) return 0; return p[off++]; }
        uint32_t u32() { if (!need(4)) return 0; uint32_t v; std::memcpy(&v, p + off, 4); off += 4; return v; }
        uint64_t u64() { if (!need(8)) return 0; uint64_t v; std::memcpy(&v, p + off, 8); off += 8; return v; }
        const uint8_t* bytes(size_t n) { if (!need(n)) return nullptr; const uint8_t* r = p + off; off += n; return r; }
        void skip_str() { uint32_t n = u32(); (void)bytes(n); }
        void skip_stage_extras() {
            uint8_t em = u8();
            if (em & 1u) (void)bytes(16);
            if (em & 2u) (void)u32();
            if (em & 4u) (void)u32();
            if (u8()) {
                uint32_t ec = u32();
                (void)bytes((size_t)ec * sizeof(VkSpecializationMapEntry));
                uint32_t dsz = u32();
                (void)bytes(dsz);
            }
        }
    };

    std::vector<uint8_t> out;
    out.reserve(pkt.size());
    out.insert(out.end(), pkt.begin(), pkt.begin() + (ptrdiff_t)body_off);

    auto emit_copy_batches = [&](const std::vector<std::vector<SmCopyDsEntry>>& batches) {
        for (const auto& b : batches) {
            if (b.empty()) continue;
            append_u8(out, SMCL_OP_COPY_DS);
            append_u32(out, (uint32_t)b.size());
            for (const auto& e : b) {
                append_u64(out, e.src_set);
                append_u32(out, e.src_binding);
                append_u32(out, e.src_elem);
                append_u64(out, e.dst_set);
                append_u32(out, e.dst_binding);
                append_u32(out, e.dst_elem);
                append_u32(out, e.count);
            }
        }
    };
    auto flush_copies = [&]() {
        std::vector<std::vector<SmCopyDsEntry>> batches;
        tracker.flush_copies(batches);
        emit_copy_batches(batches);
    };

    PktCur c{pkt.data(), pkt.size(), body_off, true};
    bool modified = false;
    std::vector<uint8_t> canon;
    std::vector<uint8_t> kept_writes;

    while (c.ok && c.off < c.len) {
        const size_t op_start = c.off;
        const uint8_t op = c.u8();
        switch (op) {
            case SMCL_OP_ALLOC_MEM: (void)c.bytes(24); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_ALLOC_MEM_V2: (void)c.bytes(52); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_FREE_MEM: (void)c.u64(); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_DESTROY_OBJ: {
                flush_copies();
                uint8_t kind = c.u8();
                uint64_t id = c.u64();
                tracker.on_handle_event(kind, id);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_BUFFER: {
                uint64_t id = c.u64(); (void)c.bytes(16);
                tracker.on_handle_event(SMCL_DESTROY_BUF, id);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_BUFFER_V2: {
                uint64_t id = c.u64(); (void)c.bytes(28);
                tracker.on_handle_event(SMCL_DESTROY_BUF, id);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_BIND_BUF_MEM: (void)c.bytes(24); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_GET_BDA: (void)c.bytes(24); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_CREATE_IMAGE: (void)c.bytes(52); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_CREATE_IMAGE_V2: {
                (void)c.bytes(52);
                uint32_t vfc = c.u32(); (void)c.bytes((size_t)vfc * sizeof(VkFormat));
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_BIND_IMG_MEM: (void)c.bytes(24); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_CREATE_SWAPCHAIN_IMG: (void)c.bytes(20); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_CREATE_IMG_VIEW: {
                uint64_t id = c.u64(); (void)c.bytes(40);
                tracker.on_handle_event(SMCL_DESTROY_IVIEW, id);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_IMG_VIEW_V2: {
                uint64_t id = c.u64(); (void)c.bytes(40);
                uint8_t em = c.u8();
                if (em & 1u) (void)c.u32();
                if (em & 2u) (void)c.bytes(4);
                if (em & 4u) (void)c.bytes(8);
                tracker.on_handle_event(SMCL_DESTROY_IVIEW, id);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_BUF_VIEW: {
                uint64_t id = c.u64(); (void)c.bytes(28);
                tracker.on_handle_event(SMCL_DESTROY_BVIEW, id);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_BUF_VIEW_V2: {
                uint64_t id = c.u64(); (void)c.bytes(36);
                tracker.on_handle_event(SMCL_DESTROY_BVIEW, id);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_SAMPLER: {
                uint64_t id = c.u64(); (void)c.bytes(sizeof(VkSamplerCreateInfo));
                tracker.on_handle_event(SMCL_DESTROY_SAMP, id);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_SAMPLER_V2: {
                uint64_t id = c.u64(); (void)c.bytes(sizeof(VkSamplerCreateInfo));
                uint8_t em = c.u8();
                if (em & 1u) (void)c.bytes(sizeof(VkClearColorValue) + 4);
                if (em & 2u) (void)c.u32();
                tracker.on_handle_event(SMCL_DESTROY_SAMP, id);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_SHADER_MODULE: (void)c.bytes(28); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_CREATE_DSL: {
                (void)c.bytes(12); uint32_t cnt = c.u32(); (void)c.bytes((size_t)cnt * 16u);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_DSL_V2: {
                (void)c.bytes(12); uint32_t cnt = c.u32();
                for (uint32_t i = 0; i < cnt && c.ok; ++i) {
                    (void)c.bytes(8); uint32_t dc = c.u32(); (void)c.u32();
                    if (c.u8()) (void)c.bytes((size_t)dc * 8u);
                }
                uint32_t bfc = c.u32(); (void)c.bytes((size_t)bfc * 4u);
                uint32_t mlc = c.u32();
                for (uint32_t i = 0; i < mlc && c.ok; ++i) { uint32_t tc = c.u32(); (void)c.bytes((size_t)tc * 4u); }
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_PIPE_LAYOUT: {
                (void)c.u64(); uint32_t sc = c.u32(); (void)c.bytes((size_t)sc * 8u);
                uint32_t pc = c.u32(); (void)c.bytes((size_t)pc * sizeof(VkPushConstantRange));
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_RENDER_PASS: {
                (void)c.u64(); uint32_t ac = c.u32(); (void)c.bytes((size_t)ac * sizeof(VkAttachmentDescription));
                uint32_t sc = c.u32();
                for (uint32_t s = 0; s < sc && c.ok; ++s) {
                    uint32_t cc = c.u32(); (void)c.bytes((size_t)cc * sizeof(VkAttachmentReference));
                    if (c.u32()) (void)c.bytes(sizeof(VkAttachmentReference));
                    uint32_t ic = c.u32(); (void)c.bytes((size_t)ic * sizeof(VkAttachmentReference));
                }
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_FRAMEBUFFER: {
                (void)c.bytes(28); uint32_t ac = c.u32(); (void)c.bytes((size_t)ac * 8u);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_GFX_PIPE:
            case SMCL_OP_CREATE_GFX_PIPE_V2: {
                (void)c.bytes(28);
                uint32_t stc = c.u32();
                for (uint32_t i = 0; i < stc && c.ok; ++i) { (void)c.bytes(12); c.skip_str(); c.skip_stage_extras(); }
                uint32_t vbc = c.u32(); (void)c.bytes((size_t)vbc * sizeof(VkVertexInputBindingDescription));
                uint32_t vac = c.u32(); (void)c.bytes((size_t)vac * sizeof(VkVertexInputAttributeDescription));
                (void)c.bytes(sizeof(VkPipelineInputAssemblyStateCreateInfo) + sizeof(VkPipelineRasterizationStateCreateInfo));
                if (c.u32()) (void)c.bytes(sizeof(VkPipelineDepthStencilStateCreateInfo));
                uint32_t cbc = c.u32(); (void)c.bytes((size_t)cbc * sizeof(VkPipelineColorBlendAttachmentState) + 24u);
                if (c.u32()) (void)c.bytes(sizeof(VkViewport));
                if (c.u32()) (void)c.bytes(sizeof(VkRect2D));
                uint32_t dsc = c.u32(); (void)c.bytes((size_t)dsc * sizeof(VkDynamicState));
                if (c.u32()) { uint32_t dc = c.u32(); (void)c.bytes((size_t)dc * sizeof(VkFormat) + 8u); }
                if (op == SMCL_OP_CREATE_GFX_PIPE_V2) {
                    uint32_t em = c.u32();
                    if (em & (1u << 0)) (void)c.bytes(sizeof(VkPipelineMultisampleStateCreateInfo) + 5);
                    if (em & (1u << 1)) (void)c.u32();
                    if (em & (1u << 2)) { uint32_t vc = c.u32(); (void)c.bytes((size_t)vc * sizeof(VkVertexInputBindingDivisorDescriptionEXT)); }
                    if (em & (1u << 3)) (void)c.u32();
                    if (em & (1u << 4)) (void)c.u32();
                    if (em & (1u << 5)) (void)c.u32();
                    if (em & (1u << 6)) (void)c.bytes(12);
                    if (em & (1u << 7)) (void)c.bytes(16);
                    if (em & (1u << 8)) (void)c.bytes(8);
                    if (em & (1u << 9)) (void)c.bytes(16);
                    if (em & (1u << 10)) (void)c.bytes(8);
                }
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_COMP_PIPE: {
                (void)c.bytes(24); c.skip_str(); c.skip_stage_extras();
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_ALLOC_DS: {
                flush_copies();
                uint64_t dsid = c.u64(); (void)c.u64();
                tracker.on_alloc_ds(dsid);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_ALLOC_DS_V2: {
                flush_copies();
                uint64_t dsid = c.u64(); (void)c.u64(); (void)c.u32();
                tracker.on_alloc_ds(dsid);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_UPDATE_DS: {
                flush_copies();
                uint32_t wc = c.u32();
                kept_writes.clear();
                uint32_t kept_wc = 0;
                for (uint32_t i = 0; i < wc && c.ok; ++i) {
                    const size_t w_start = c.off;
                    uint64_t dsid = c.u64();
                    uint32_t bind = c.u32(), elem = c.u32(), dc = c.u32(), dt = c.u32();
                    uint8_t kind = c.u8();
                    bool any_changed = false;
                    for (uint32_t k = 0; k < dc && c.ok; ++k) {
                        canon.clear();
                        append_u8(canon, kind);
                        append_u32(canon, dt);
                        if (kind == 1) {
                            uint64_t rb = c.u64(), bo = c.u64(), br = c.u64();
                            append_u64(canon, rb);
                            append_u64(canon, tracker.handle_gen(SMCL_DESTROY_BUF, rb));
                            append_u64(canon, bo);
                            append_u64(canon, br);
                        } else if (kind == 2) {
                            uint64_t rs = c.u64(), rv = c.u64();
                            uint32_t lay = c.u32();
                            append_u64(canon, rs);
                            append_u64(canon, tracker.handle_gen(SMCL_DESTROY_SAMP, rs));
                            append_u64(canon, rv);
                            append_u64(canon, tracker.handle_gen(SMCL_DESTROY_IVIEW, rv));
                            append_u32(canon, lay);
                        } else if (kind == 3) {
                            uint64_t rbv = c.u64();
                            append_u64(canon, rbv);
                            append_u64(canon, tracker.handle_gen(SMCL_DESTROY_BVIEW, rbv));
                        } else if (kind == 4) {
                            uint64_t ras = c.u64();
                            append_u64(canon, ras);
                            append_u64(canon, tracker.handle_gen(SMCL_DESTROY_AS, ras));
                        }
                        if (tracker.record_write_slot(dsid, bind, elem + k, canon.data(), canon.size())) {
                            any_changed = true;
                        }
                    }
                    if (any_changed) {
                        append_bytes(kept_writes, c.p + w_start, c.off - w_start);
                        kept_wc++;
                    } else {
                        modified = true;
                    }
                }
                if (kept_wc > 0) {
                    append_u8(out, SMCL_OP_UPDATE_DS);
                    append_u32(out, kept_wc);
                    append_bytes(out, kept_writes.data(), kept_writes.size());
                }
                break;
            }
            case SMCL_OP_COPY_DS: {
                modified = true;
                uint32_t cc = c.u32();
                tracker.stat_copy_ops_in++;
                std::vector<std::vector<SmCopyDsEntry>> flushed;
                for (uint32_t i = 0; i < cc && c.ok; ++i) {
                    SmCopyDsEntry e{};
                    e.src_set = c.u64(); e.src_binding = c.u32(); e.src_elem = c.u32();
                    e.dst_set = c.u64(); e.dst_binding = c.u32(); e.dst_elem = c.u32();
                    e.count = c.u32();
                    tracker.record_copy(e, flushed);
                }
                if (!flushed.empty()) emit_copy_batches(flushed);
                break;
            }
            case SMCL_OP_BUF_DELTA:
            case SMCL_OP_BUF_DELTA_XOR: {
                (void)c.bytes(16); uint32_t slen = c.u32(); (void)c.bytes(slen);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_POOL_BLOB_REF: (void)c.bytes(40); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_POOL_CHUNKS_REF: {
                (void)c.bytes(16); uint32_t ccnt = c.u32(); (void)c.bytes((size_t)ccnt * 20u);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_QUERY_POOL: (void)c.bytes(24); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_HOST_RESET_QPOOL: (void)c.bytes(16); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_CREATE_AS: {
                uint64_t id = c.u64(); (void)c.bytes(40);
                tracker.on_handle_event(SMCL_DESTROY_AS, id);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_GET_AS_BDA: (void)c.bytes(24); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_CREATE_RT_PIPE: {
                (void)c.bytes(24);
                uint32_t stc = c.u32();
                for (uint32_t i = 0; i < stc && c.ok; ++i) { (void)c.bytes(12); c.skip_str(); c.skip_stage_extras(); }
                uint32_t grc = c.u32(); (void)c.bytes((size_t)grc * 20u);
                uint32_t dsc = c.u32(); (void)c.bytes((size_t)dsc * sizeof(VkDynamicState));
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_RT_GROUP_HANDLES: {
                (void)c.bytes(12); uint32_t gc = c.u32(), hsz = c.u32();
                (void)c.bytes((size_t)gc * (size_t)hsz);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_CREATE_MICROMAP: (void)c.bytes(48); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_CREATE_SEMAPHORE: (void)c.bytes(17); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_HOST_SIGNAL_SEM: (void)c.bytes(16); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_SUBMIT_CB_INLINE: {
                flush_copies();
                uint32_t rlen = c.u32(); (void)c.bytes(rlen);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_SUBMIT_CB_POOL: {
                flush_copies();
                (void)c.bytes(20);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_SUBMIT_MQ: {
                flush_copies();
                (void)c.u8();
                uint32_t wc = c.u32(); (void)c.bytes((size_t)wc * 24u);
                uint32_t cc = c.u32(); (void)c.bytes((size_t)cc * 20u);
                uint32_t sc = c.u32(); (void)c.bytes((size_t)sc * 24u);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_REGISTER_QUEUE: {
                (void)c.bytes(25u);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_SUBMIT_MQ_V2: {
                flush_copies();
                (void)c.bytes(18u); // submit_id(8), queue_id(8), compat_slot(1), flags(1)
                uint32_t wc = c.u32(); (void)c.bytes((size_t)wc * 25u);
                uint32_t cc = c.u32(); (void)c.bytes((size_t)cc * 20u);
                uint32_t sc = c.u32(); (void)c.bytes((size_t)sc * 25u);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_SUBMIT_COMMIT: {
                (void)c.bytes(12u);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_HOST_WAIT_SYNC: {
                (void)c.bytes(21u);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_ACQUIRE_SYNC: {
                (void)c.bytes(32u);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_PRESENT_SYNC: {
                (void)c.bytes(24u);
                uint32_t wc = c.u32();
                (void)c.bytes(static_cast<size_t>(wc) * 8u);
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_QUEUE_BIND_SPARSE: {
                flush_copies();
                uint32_t ic = c.u32();
                for (uint32_t i = 0; i < ic && c.ok; ++i) {
                    uint32_t bbc = c.u32();
                    for (uint32_t j = 0; j < bbc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); (void)c.bytes((size_t)bc * 36u); }
                    uint32_t ioc = c.u32();
                    for (uint32_t j = 0; j < ioc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); (void)c.bytes((size_t)bc * 36u); }
                    uint32_t ibc = c.u32();
                    for (uint32_t j = 0; j < ibc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); (void)c.bytes((size_t)bc * (sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u)); }
                }
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_BIND_SPARSE_MQ: {
                flush_copies();
                (void)c.u8();
                uint32_t wc = c.u32(); (void)c.bytes((size_t)wc * 16u);
                uint32_t sc = c.u32(); (void)c.bytes((size_t)sc * 16u);
                uint32_t ic = c.u32();
                for (uint32_t i = 0; i < ic && c.ok; ++i) {
                    uint32_t bbc = c.u32();
                    for (uint32_t j = 0; j < bbc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); (void)c.bytes((size_t)bc * 36u); }
                    uint32_t ioc = c.u32();
                    for (uint32_t j = 0; j < ioc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); (void)c.bytes((size_t)bc * 36u); }
                    uint32_t ibc = c.u32();
                    for (uint32_t j = 0; j < ibc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); (void)c.bytes((size_t)bc * (sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u)); }
                }
                append_bytes(out, c.p + op_start, c.off - op_start);
                break;
            }
            case SMCL_OP_PRESENT: flush_copies(); (void)c.bytes(20); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_PRESENT_V2: flush_copies(); (void)c.bytes(40); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_COPY_BUF: { (void)c.bytes(16); uint32_t rc = c.u32(); (void)c.bytes((size_t)rc * 24u); append_bytes(out, c.p + op_start, c.off - op_start); break; }
            case SMCL_OP_COPY_BUF_TO_IMG: { (void)c.bytes(16); uint32_t rc = c.u32(); (void)c.bytes((size_t)rc * 20u); append_bytes(out, c.p + op_start, c.off - op_start); break; }
            case SMCL_OP_BEGIN_RENDERING: (void)c.bytes(12); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_END_RENDERING: append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_BIND_PIPE: (void)c.bytes(9); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_DRAW: case SMCL_OP_DRAW_IDX: (void)c.bytes(20); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_DRAW_IND: case SMCL_OP_DRAW_IDX_IND: (void)c.bytes(36); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_DISPATCH: (void)c.bytes(12); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_DISPATCH_IND: (void)c.bytes(16); append_bytes(out, c.p + op_start, c.off - op_start); break;
            case SMCL_OP_REPEAT_RP_BLOCK: (void)c.bytes(12); append_bytes(out, c.p + op_start, c.off - op_start); break;
            default:
                // Fail-safe: leave pkt unmodified if an unknown opcode ever appears
                c.ok = false;
                break;
        }
    }
    if (!c.ok) return;
    flush_copies();
    if (modified) {
        pkt.swap(out);
    }
}

static void encoder_loop() {
    for (;;) {
        EncodeJob ej;
        {
            std::unique_lock<std::mutex> lk(g_cl.e_mtx);
            g_cl.e_cv.wait(lk, [] { return g_cl.e_stop || !g_cl.e_queue.empty(); });
            if (g_cl.e_queue.empty()) {
                if (g_cl.e_stop) break;
                continue;
            }
            ej = std::move(g_cl.e_queue.front());
            g_cl.e_queue.pop_front();
            g_cl.e_busy = true;
            if (g_cl.e_queue.size() == 31u) g_cl.e_drain_cv.notify_all();
        }
        WriteJob job;
        job.is_init = ej.is_init;
        job.frame_id = ej.frame_id;
        job.is_gop = ej.is_gop;
        job.path = std::move(ej.path);
        job.draws = ej.draws;
        job.dispatches = ej.dispatches;
        job.rp_cnt = ej.rp_cnt;
        job.rp_rep = ej.rp_rep;
        job.scan_us = ej.scan_us;
        job.present_us = ej.present_us;
        job.vclock_ns = ej.vclock_ns;
        job.aud_start = ej.aud_start;
        job.aud_cnt = ej.aud_cnt;

        size_t est_dirty = ej.arena.size + ej.cuts.size() * 64u;
        job.pkt.reserve(ej.raw_ops.size() + est_dirty + 32u);
        if (ej.is_init) {
            append_u64(job.pkt, 0x003230494C434D53ull); // "SMCLI02\0"
            append_u32(job.pkt, 2u);
            append_u32(job.pkt, 0u);
        } else {
            append_u64(job.pkt, 0x0031304C434D53ull); // "SMCL01\0"
            append_u64(job.pkt, ej.frame_id);
            append_u32(job.pkt, ej.is_gop ? 1u : 0u);
            append_u32(job.pkt, ej.draws);
            append_u32(job.pkt, ej.dispatches);
        }

        uint64_t delta_b = 0;
        size_t prev_off = 0;
        for (const auto& cut : ej.cuts) {
            const size_t coff = std::min(cut.stream_off, ej.raw_ops.size());
            if (coff > prev_off) {
                append_bytes(job.pkt, ej.raw_ops.data() + prev_off, coff - prev_off);
                prev_off = coff;
            }
            if (cut.free_mem != VK_NULL_HANDLE) {
                g_cl.shadows.erase(cut.free_mem);
            }
            for (const auto& ent : cut.dirty) {
                diff_raw_dirty_entry_async(ent, ej.arena, job.pkt, delta_b);
            }
        }
        if (prev_off < ej.raw_ops.size()) {
            append_bytes(job.pkt, ej.raw_ops.data() + prev_off, ej.raw_ops.size() - prev_off);
        }
        if (g_cl.dedup_ds) {
            if (ej.is_init) g_cl.ds_tracker = SmDescStateTracker{};
            dedup_copy_ds_in_pkt(job.pkt, ej.is_init ? 16u : 28u, g_cl.ds_tracker);
        }
        job.delta_b = delta_b;
        job.pool_hits = g_cl.pool_hits.load(std::memory_order_relaxed);
        job.pool_misses = g_cl.pool_misses.load(std::memory_order_relaxed);
        job.pool_disk_b = g_cl.pool_disk_bytes.load(std::memory_order_relaxed);

        {
            std::unique_lock<std::mutex> wlk(g_cl.w_mtx);
            if (g_cl.w_queue.size() >= 256u) {
                g_cl.w_drain_cv.wait(wlk, [] { return g_cl.w_queue.size() < 128u || g_cl.w_stop; });
            }
            g_cl.w_queue.push_back(std::move(job));
        }
        g_cl.w_cv.notify_one();

        {
            std::lock_guard<std::mutex> lk(g_cl.e_mtx);
            if (ej.arena.ptr && ej.arena.cap <= 128ull * 1024ull * 1024ull && g_cl.free_arenas.size() < 8u) {
                ej.arena.clear();
                g_cl.free_arenas.push_back(std::move(ej.arena));
            }
            g_cl.e_busy = false;
            if (g_cl.e_queue.empty()) g_cl.e_drain_cv.notify_all();
        }
    }
}

static void writer_loop() {
    void* cctx = (g_cl.zstd.create_cctx) ? g_cl.zstd.create_cctx() : nullptr;
    std::vector<uint8_t> comp_buf;
    for (;;) {
        WriteJob job;
        {
            std::unique_lock<std::mutex> lk(g_cl.w_mtx);
            g_cl.w_cv.wait(lk, [] { return g_cl.w_stop || !g_cl.w_queue.empty(); });
            if (g_cl.w_queue.empty()) {
                if (g_cl.w_stop) break;
                continue;
            }
            job = std::move(g_cl.w_queue.front());
            g_cl.w_queue.pop_front();
            g_cl.w_busy_cnt++;
        }
        uint64_t wt0 = cl_now_us();
        size_t disk_bytes = job.pkt.size();
        static std::atomic<uint64_t> s_write_tmp_seq{0};
        bool skip_existing_pool = false;
        if (job.is_pool) {
            struct stat pst{};
            if (stat(job.path.c_str(), &pst) == 0 && S_ISREG(pst.st_mode) && pst.st_size > 0) {
                skip_existing_pool = true;
            }
        }
        bool write_ok = true;
        if (!skip_existing_pool) {
            const uint8_t* out_ptr = job.pkt.data();
            size_t out_len = job.pkt.size();
            if (job.use_zstd && g_cl.zstd.ready()) {
                size_t bound = g_cl.zstd.bound(job.pkt.size());
                if (comp_buf.size() < bound) comp_buf.resize(bound);
                size_t csz = (cctx && g_cl.zstd.compress_cctx)
                    ? g_cl.zstd.compress_cctx(cctx, comp_buf.data(), bound, job.pkt.data(), job.pkt.size(), g_cl.zstd.level)
                    : g_cl.zstd.compress(comp_buf.data(), bound, job.pkt.data(), job.pkt.size(), g_cl.zstd.level);
                if (!g_cl.zstd.is_err(csz)) {
                    out_ptr = comp_buf.data();
                    out_len = csz;
                }
            }
            disk_bytes = out_len;
            const uint64_t seq = s_write_tmp_seq.fetch_add(1u, std::memory_order_relaxed) + 1u;
            const std::string tmp_path = job.path + ".tmp." + std::to_string((int)getpid()) + "." + std::to_string(seq);
            FILE* f = fopen(tmp_path.c_str(), "wb");
            if (!f) {
                write_ok = false;
                fprintf(stderr, "[SmCallLog] ERROR: fopen(%s) failed: %s\n", tmp_path.c_str(), strerror(errno));
            } else {
                if (out_len > 0u && fwrite(out_ptr, 1, out_len, f) != out_len) {
                    write_ok = false;
                    fprintf(stderr, "[SmCallLog] ERROR: short fwrite(%s): %s\n", tmp_path.c_str(), strerror(errno));
                }
                if (write_ok && fflush(f) != 0) {
                    write_ok = false;
                    fprintf(stderr, "[SmCallLog] ERROR: fflush(%s) failed: %s\n", tmp_path.c_str(), strerror(errno));
                }
                if (fclose(f) != 0 && write_ok) {
                    write_ok = false;
                    fprintf(stderr, "[SmCallLog] ERROR: fclose(%s) failed: %s\n", tmp_path.c_str(), strerror(errno));
                }
                if (write_ok) {
                    if (rename(tmp_path.c_str(), job.path.c_str()) != 0) {
                        write_ok = false;
                        fprintf(stderr, "[SmCallLog] ERROR: rename(%s -> %s) failed: %s\n",
                                tmp_path.c_str(), job.path.c_str(), strerror(errno));
                        remove(tmp_path.c_str());
                    }
                } else {
                    remove(tmp_path.c_str());
                }
            }
        }
        if (!write_ok) {
            g_cl.capture_errors.fetch_add(1u, std::memory_order_release);
            g_cl.session_state.store(static_cast<uint8_t>(SmCaptureSessionState::Failed), std::memory_order_release);
        }
        uint64_t write_us = cl_now_us() - wt0;
        if (write_ok && job.is_pool) {
            g_cl.pool_disk_bytes.fetch_add(disk_bytes, std::memory_order_relaxed);
        } else if (write_ok && !job.is_init && g_cl.index_f &&
                   g_cl.capture_errors.load(std::memory_order_acquire) == 0u) {
            std::lock_guard<std::mutex> ilk(g_cl.index_mtx);
            if (g_cl.index_f && g_cl.capture_errors.load(std::memory_order_acquire) == 0u) {
                int fn = fprintf(g_cl.index_f,
                                 "{\"frame\":%llu,\"gop\":%d,\"raw_b\":%zu,\"disk_b\":%zu,\"delta_b\":%llu,\"draws\":%u,\"dispatches\":%u,\"rp_cnt\":%zu,\"rp_rep\":%u,\"scan_us\":%llu,\"present_us\":%llu,\"write_us\":%llu,\"pool_hits\":%llu,\"pool_misses\":%llu,\"pool_disk_b\":%llu,\"vclock_ns\":%llu,\"aud_start\":%llu,\"aud_cnt\":%u}\n",
                                 (unsigned long long)job.frame_id, (int)job.is_gop, job.pkt.size(), disk_bytes,
                                 (unsigned long long)job.delta_b, job.draws, job.dispatches,
                                 job.rp_cnt, job.rp_rep,
                                 (unsigned long long)job.scan_us, (unsigned long long)job.present_us, (unsigned long long)write_us,
                                 (unsigned long long)job.pool_hits, (unsigned long long)job.pool_misses,
                                 (unsigned long long)g_cl.pool_disk_bytes.load(std::memory_order_relaxed),
                                 (unsigned long long)job.vclock_ns, (unsigned long long)job.aud_start, job.aud_cnt);
                if (fn < 0 || ferror(g_cl.index_f)) {
                    g_cl.capture_errors.fetch_add(1u, std::memory_order_release);
                    g_cl.session_state.store(static_cast<uint8_t>(SmCaptureSessionState::Failed), std::memory_order_release);
                } else if ((job.frame_id % 15u) == 0u) {
                    if (fflush(g_cl.index_f) != 0) {
                        g_cl.capture_errors.fetch_add(1u, std::memory_order_release);
                        g_cl.session_state.store(static_cast<uint8_t>(SmCaptureSessionState::Failed), std::memory_order_release);
                    }
                }
            }
        }
        {
            std::lock_guard<std::mutex> lk(g_cl.w_mtx);
            g_cl.w_busy_cnt--;
            if ((g_cl.w_queue.empty() && g_cl.w_busy_cnt == 0) || g_cl.w_queue.size() == 127u) g_cl.w_drain_cv.notify_all();
        }
    }
    if (cctx && g_cl.zstd.free_cctx) g_cl.zstd.free_cctx(cctx);
}

static void enqueue_init_flush_locked() {
    if (!g_cl.init_dirty || (g_cl.init_stream.empty() && g_cl.init_cuts.empty())) return;
    if (g_cl.async_diff && g_cl.w_started) {
        EncodeJob ij;
        ij.is_init = true;
        ij.path = g_cl.dir + "/init.smcl" + (g_cl.zstd.ready() ? ".zst" : "");
        ij.raw_ops = g_cl.init_stream; // copy since init_stream is cumulative across flushes
        ij.cuts = std::move(g_cl.init_cuts);
        ij.arena = std::move(g_cl.init_arena);
        g_cl.init_dirty = false;
        {
            std::lock_guard<std::mutex> elk(g_cl.e_mtx);
            g_cl.e_queue.push_back(std::move(ij));
        }
        g_cl.e_cv.notify_one();
        return;
    }
    WriteJob ij;
    ij.is_init = true;
    ij.path = g_cl.dir + "/init.smcl" + (g_cl.zstd.ready() ? ".zst" : "");
    ij.pkt.reserve(g_cl.init_stream.size() + 16);
    append_u64(ij.pkt, 0x003230494C434D53ull); // "SMCLI02\0"
    append_u32(ij.pkt, 2u);
    append_u32(ij.pkt, 0u);
    append_bytes(ij.pkt, g_cl.init_stream.data(), g_cl.init_stream.size());
    g_cl.init_dirty = false;
    {
        std::lock_guard<std::mutex> wlk(g_cl.w_mtx);
        g_cl.w_queue.push_back(std::move(ij));
    }
    g_cl.w_cv.notify_one();
}

static void drain_writer() {
    {
        std::unique_lock<std::mutex> lk(g_cl.e_mtx);
        g_cl.e_drain_cv.wait(lk, [] { return g_cl.e_queue.empty() && !g_cl.e_busy; });
    }
    {
        std::unique_lock<std::mutex> lk(g_cl.p_mtx);
        g_cl.p_drain_cv.wait(lk, [] { return g_cl.p_queue.empty() && g_cl.p_busy_cnt == 0; });
    }
    std::unique_lock<std::mutex> lk(g_cl.w_mtx);
    g_cl.w_drain_cv.wait(lk, [] { return g_cl.w_queue.empty() && g_cl.w_busy_cnt == 0; });
}

} // namespace

void sm_calllog_init_env() {
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (g_cl.inited) return;
    g_cl.inited = true;
#ifndef SMRAST_CALLLOG_STANDALONE_LAYER
    // Avoid double-recording when VkLayer_SMRAST_calllog.so is active above libvulkan_smrast.so!
    if (const char* act = getenv("SMRAST_CALLLOG_LAYER_ACTIVE"); act && atoi(act) != 0) return;
    if (const char* layers = getenv("VK_INSTANCE_LAYERS"); layers && strstr(layers, "VK_LAYER_SMRAST_calllog")) return;
#endif
    const char* d = getenv("SMRAST_CALLLOG_DIR");
    if (!d || !*d) return;
    if (const char* pf = getenv("SMRAST_CALLLOG_PROC"); pf && *pf) {
        char cmdline[4096]{};
        FILE* cf = fopen("/proc/self/cmdline", "rb");
        size_t n = 0;
        if (cf) { n = fread(cmdline, 1, sizeof(cmdline) - 1, cf); fclose(cf); }
        cmdline[n] = '\0';
        // Match ONLY argv[0] (first NUL-terminated token) so wrapper launchers (proton/umu.exe) never match!
        if (!strstr(cmdline, pf)) return;
    }
    g_cl.dir = d;
    mkdir(g_cl.dir.c_str(), 0755);
    const char* p = getenv("SMRAST_CALLLOG_POOL");
    g_cl.pool_dir = (p && *p) ? std::string(p) : (g_cl.dir + "/pool");
    mkdir(g_cl.pool_dir.c_str(), 0755);

    if (const char* ld = getenv("SMRAST_CALLLOG_LIVE_DUMP"); ld && *ld) {
        g_cl.live_dump.parse(ld);
        if (g_cl.live_dump.enabled) {
            g_cl.live_dir = g_cl.dir + "/live_frames";
            mkdir(g_cl.live_dir.c_str(), 0755);
        }
    }
    if (const char* g = getenv("SMRAST_CALLLOG_GOP"); g && *g) {
        int gv = atoi(g);
        if (gv > 0) g_cl.gop_interval = (uint32_t)gv;
    }
    if (const char* lv = getenv("SMRAST_CALLLOG_ZSTD_LEVEL"); lv && *lv) {
        int v = atoi(lv);
        if (v >= 1 && v <= 19) g_cl.zstd.level = v;
    }
    if (const char* fc = getenv("SMRAST_CALLLOG_FASTCDC"); fc && *fc) {
        g_cl.fastcdc_enabled = (atoi(fc) != 0);
    }
    const char* dm = getenv("SMRAST_CALLLOG_DIRTY_MODE");
    if (dm && *dm) {
        if (strcmp(dm, "writewatch") == 0) g_cl.dirty_mode = DirtyMode::WRITEWATCH;
        else if (strcmp(dm, "uffd") == 0 || strcmp(dm, "pagemap_scan") == 0) g_cl.dirty_mode = DirtyMode::UFFD_WP;
        else if (strcmp(dm, "softdirty") == 0) g_cl.dirty_mode = DirtyMode::SOFTDIRTY;
        else if (strcmp(dm, "memcmp") == 0) g_cl.dirty_mode = DirtyMode::MEMCMP;
        else g_cl.dirty_mode = DirtyMode::AUTO;
    }
    g_cl.async_diff = (g_cl.dirty_mode != DirtyMode::MEMCMP);
    if (const char* ad = getenv("SMRAST_CALLLOG_ASYNC_DIFF"); ad && *ad) {
        g_cl.async_diff = (atoi(ad) != 0);
    }
    if (const char* dd = getenv("SMRAST_CALLLOG_DEDUP_DS"); dd && *dd) {
        g_cl.dedup_ds = (atoi(dd) != 0);
    }
    if (g_cl.dirty_mode == DirtyMode::SOFTDIRTY || g_cl.dirty_mode == DirtyMode::AUTO || g_cl.dirty_mode == DirtyMode::UFFD_WP) {
        g_cl.clear_refs_fd = open("/proc/self/clear_refs", O_WRONLY | O_CLOEXEC);
        g_cl.pagemap_fd = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
    }
    if (g_cl.dirty_mode == DirtyMode::AUTO || g_cl.dirty_mode == DirtyMode::UFFD_WP) {
        uffd_wp_probe_init();
    }

    g_cl.zstd.lib = dlopen("libzstd.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (g_cl.zstd.lib) {
        g_cl.zstd.compress      = (PfnZstdCompress)dlsym(g_cl.zstd.lib, "ZSTD_compress");
        g_cl.zstd.bound         = (PfnZstdBound)dlsym(g_cl.zstd.lib, "ZSTD_compressBound");
        g_cl.zstd.is_err        = (PfnZstdIsErr)dlsym(g_cl.zstd.lib, "ZSTD_isError");
        g_cl.zstd.create_cctx   = (PfnZstdCreateCCtx)dlsym(g_cl.zstd.lib, "ZSTD_createCCtx");
        g_cl.zstd.free_cctx     = (PfnZstdFreeCCtx)dlsym(g_cl.zstd.lib, "ZSTD_freeCCtx");
        g_cl.zstd.compress_cctx = (PfnZstdCompressCCtx)dlsym(g_cl.zstd.lib, "ZSTD_compressCCtx");
    }

    std::string idx_path = g_cl.dir + "/index.jsonl";
    g_cl.index_f = fopen(idx_path.c_str(), "a");
    if (const char* a = getenv("SMRAST_CALLLOG_AUTO"); a && atoi(a) != 0) g_cl.recording = true;
    g_cl.scanner.start();
    g_cl.e_stop = false;
    g_cl.w_stop = false;
    g_cl.p_stop = false;
    g_cl.w_started = true;
    g_cl.e_thread = std::thread(encoder_loop);
    for (int t = 0; t < CallLogState::kFrameWriterThreads; ++t) {
        g_cl.w_threads[t] = std::thread(writer_loop);
    }
    for (int t = 0; t < CallLogState::kPoolWriterThreads; ++t) {
        g_cl.p_threads[t] = std::thread(pool_writer_loop);
    }
    g_sm_calllog_enabled = true;
    const char* dm_str = (g_cl.dirty_mode == DirtyMode::WRITEWATCH) ? "writewatch" :
                         (g_cl.dirty_mode == DirtyMode::UFFD_WP) ? (g_cl.uffd_wp_ready ? "uffd_wp" : "uffd_wp->writewatch") :
                         (g_cl.dirty_mode == DirtyMode::SOFTDIRTY) ? "softdirty" :
                         (g_cl.dirty_mode == DirtyMode::MEMCMP) ? "memcmp" :
                         (g_cl.uffd_wp_ready ? "auto(uffd_wp+pagemap_scan)" : "auto(writewatch)");
    g_cl.session_state.store(static_cast<uint8_t>(SmCaptureSessionState::Recording), std::memory_order_release);
    fprintf(stderr, "[SmCallLog] Enabled v4.1 dir=%s pool=%s dirty=%s async_diff=%d dedup_ds=%d fastcdc=%d zstd=%d(L%d,w=%d+%d) gop=%u recording=%d live_dump=%d\n",
            g_cl.dir.c_str(), g_cl.pool_dir.c_str(), dm_str, (int)g_cl.async_diff, (int)g_cl.dedup_ds, (int)g_cl.fastcdc_enabled,
            (int)g_cl.zstd.ready(), g_cl.zstd.level, CallLogState::kFrameWriterThreads, CallLogState::kPoolWriterThreads, g_cl.gop_interval, (int)g_cl.recording, (int)g_cl.live_dump.enabled);
}

SmCaptureSessionState sm_calllog_session_state() {
    return static_cast<SmCaptureSessionState>(g_cl.session_state.load(std::memory_order_acquire));
}

uint64_t sm_calllog_capture_errors() {
    return g_cl.capture_errors.load(std::memory_order_acquire);
}

void sm_calllog_shutdown() {
    g_cl.session_state.store(static_cast<uint8_t>(SmCaptureSessionState::Sealing), std::memory_order_release);
    uint64_t total_ww_faults = 0;
    for (uint32_t i = 0; i < kMaxWwSlabs; ++i) total_ww_faults += g_ww_slabs[i].fault_hits.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        for (auto& kv : g_cl.mapped) {
            if (kv.second.ww_slot >= 0) {
                ww_unregister_slab(kv.second.ww_slot);
                kv.second.ww_slot = -1;
            }
            if (kv.second.track_mode == SlabTrackMode::UFFD_WP) {
                uffd_wp_unregister_slab(kv.second, false);
            }
        }
        fprintf(stderr, "[SmCallLog] DirtyStats: uffd_slabs=%llu uffd_scans=%llu uffd_dirty_pages=%llu ww_faults=%llu\n",
                (unsigned long long)g_cl.uffd_slabs_created, (unsigned long long)g_cl.uffd_scans,
                (unsigned long long)g_cl.uffd_dirty_pages, (unsigned long long)total_ww_faults);
        enqueue_init_flush_locked();
        if (g_cl.recording && g_cl.present_frames == 0 && (!g_cl.cur_stream.empty() || !g_cl.cur_cuts.empty()) && !g_cl.dir.empty()) {
            EncodeJob fj;
            fj.frame_id = 1;
            fj.is_gop = true;
            fj.path = g_cl.dir + "/f000001.smcl" + (g_cl.zstd.ready() ? ".zst" : "");
            fj.raw_ops = std::move(g_cl.cur_stream);
            fj.cuts = std::move(g_cl.cur_cuts);
            fj.arena = std::move(g_cl.cur_arena);
            fj.draws = g_cl.frame_draws;
            fj.dispatches = g_cl.frame_dispatches;
            fj.scan_us = g_cl.frame_scan_us;
            {
                std::lock_guard<std::mutex> elk(g_cl.e_mtx);
                g_cl.e_queue.push_back(std::move(fj));
            }
            g_cl.e_cv.notify_one();
            g_cl.cur_stream.clear();
            g_cl.cur_cuts.clear();
        }
        g_sm_calllog_enabled = false;
    }
    g_cl.session_state.store(static_cast<uint8_t>(SmCaptureSessionState::Flushing), std::memory_order_release);
    g_cl.scanner.shutdown();
    if (g_cl.w_started) {
        {
            std::lock_guard<std::mutex> lk(g_cl.e_mtx);
            g_cl.e_stop = true;
        }
        g_cl.e_cv.notify_all();
        if (g_cl.e_thread.joinable()) g_cl.e_thread.join();
        {
            std::lock_guard<std::mutex> lk(g_cl.p_mtx);
            g_cl.p_stop = true;
        }
        g_cl.p_cv.notify_all();
        for (int t = 0; t < CallLogState::kPoolWriterThreads; ++t) {
            if (g_cl.p_threads[t].joinable()) g_cl.p_threads[t].join();
        }
        {
            std::lock_guard<std::mutex> lk(g_cl.w_mtx);
            g_cl.w_stop = true;
        }
        g_cl.w_cv.notify_all();
        for (int t = 0; t < CallLogState::kFrameWriterThreads; ++t) {
            if (g_cl.w_threads[t].joinable()) g_cl.w_threads[t].join();
        }
        g_cl.w_started = false;
    }
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::lock_guard<std::mutex> ilk(g_cl.index_mtx);
    if (g_cl.index_f) { fflush(g_cl.index_f); fclose(g_cl.index_f); g_cl.index_f = nullptr; }
    const bool any_err = (g_cl.capture_errors.load(std::memory_order_acquire) > 0u);
    if (any_err && !g_cl.dir.empty()) {
        std::string idx_path = g_cl.dir + "/index.jsonl";
        remove(idx_path.c_str());
    }
    g_cl.session_state.store(static_cast<uint8_t>(any_err ? SmCaptureSessionState::Failed : SmCaptureSessionState::Closed),
                             std::memory_order_release);
}

void sm_calllog_on_app_info(const VkApplicationInfo* ai) {
    if (!g_sm_calllog_enabled || !ai) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (g_cl.dir.empty()) return;
    auto esc = [](const char* s) -> std::string {
        std::string r;
        if (!s) return r;
        for (; *s; ++s) {
            if (*s == '"' || *s == '\\') r.push_back('\\');
            if ((unsigned char)*s >= 0x20u) r.push_back(*s);
        }
        return r;
    };
    std::string path = g_cl.dir + "/app_info.json";
    FILE* f = fopen(path.c_str(), "w");
    if (f) {
        fprintf(f, "{\"app_name\":\"%s\",\"app_version\":%u,\"engine_name\":\"%s\",\"engine_version\":%u,\"api_version\":%u}\n",
                esc(ai->pApplicationName).c_str(), ai->applicationVersion,
                esc(ai->pEngineName).c_str(), ai->engineVersion, ai->apiVersion);
        fclose(f);
    }
}

bool sm_calllog_is_recording() {
    return g_sm_calllog_enabled && g_cl.recording;
}

uint64_t sm_calllog_next_frame_id() {
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    return g_cl.present_frames + 1ull;
}

bool sm_calllog_should_dump_live_frame(uint64_t mono_fid, std::string& out_path) {
    if (!g_sm_calllog_enabled) return false;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording || !g_cl.live_dump.match(mono_fid)) return false;
    char buf[512];
    snprintf(buf, sizeof(buf), "%s/live_f%06llu.ppm", g_cl.live_dir.c_str(), (unsigned long long)mono_fid);
    out_path = buf;
    return true;
}

std::string sm_calllog_get_dir() {
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    return g_cl.dir;
}

// =============================================================================
// Object Creation Hooks (persisted in <dir>/init.smcl.zst or active frame stream)
// =============================================================================
void sm_calllog_on_alloc_memory(VkDeviceMemory mem, VkDeviceSize size, uint32_t mem_type_idx, uint32_t host_visible,
                                uint32_t alloc_flags, uint64_t opaque_addr, VkImage ded_img, VkBuffer ded_buf) {
    if (!g_sm_calllog_enabled || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.alloc_sizes[mem] = size;
    if (host_visible) g_cl.hv_mems.insert(mem);
    else g_cl.hv_mems.erase(mem);
    auto& dst = obj_sink_locked();
    if (alloc_flags != 0u || opaque_addr != 0ULL || ded_img != VK_NULL_HANDLE || ded_buf != VK_NULL_HANDLE) {
        append_u8(dst, SMCL_OP_ALLOC_MEM_V2);
        append_u64(dst, (uint64_t)(uintptr_t)mem);
        append_u64(dst, size);
        append_u32(dst, mem_type_idx);
        append_u32(dst, host_visible);
        append_u32(dst, alloc_flags);
        append_u64(dst, opaque_addr);
        append_u64(dst, (uint64_t)(uintptr_t)ded_img);
        append_u64(dst, (uint64_t)(uintptr_t)ded_buf);
    } else {
        append_u8(dst, SMCL_OP_ALLOC_MEM);
        append_u64(dst, (uint64_t)(uintptr_t)mem);
        append_u64(dst, size);
        append_u32(dst, mem_type_idx);
        append_u32(dst, host_visible);
    }
}

void sm_calllog_on_free_memory(VkDeviceMemory mem) {
    if (!g_sm_calllog_enabled || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto mit = g_cl.mapped.find(mem);
    if (mit != g_cl.mapped.end()) {
        if (mit->second.ww_slot >= 0) {
            ww_unregister_slab(mit->second.ww_slot);
            mit->second.ww_slot = -1;
        }
        if (mit->second.track_mode == SlabTrackMode::UFFD_WP) {
            uffd_wp_unregister_slab(mit->second, true);
        }
        g_cl.mapped.erase(mit);
    }
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_FREE_MEM);
    append_u64(dst, (uint64_t)(uintptr_t)mem);
    g_cl.alloc_sizes.erase(mem);
    g_cl.hv_mems.erase(mem);
    g_cl.mem_usage.erase(mem);
    g_cl.mem_active_ranges.erase(mem);
    g_cl.mem_bda_ranges.erase(mem);
    g_cl.mem_has_any_bind.erase(mem);
    if (g_cl.async_diff && g_cl.w_started) {
        auto& cuts = g_cl.recording ? g_cl.cur_cuts : g_cl.init_cuts;
        StreamCut cut;
        cut.stream_off = dst.size();
        cut.free_mem = mem;
        cuts.push_back(std::move(cut));
    } else {
        g_cl.shadows.erase(mem);
    }
}

void sm_calllog_on_destroy_obj(SmClDestroyKind kind, uint64_t handle_id) {
    if (!g_sm_calllog_enabled || !handle_id) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_DESTROY_OBJ);
    append_u8(dst, (uint8_t)kind);
    append_u64(dst, handle_id);
    if (kind == SMCL_DESTROY_BUF) {
        VkBuffer b = (VkBuffer)(uintptr_t)handle_id;
        g_cl.buf_app_usage.erase(b);
        g_cl.buf_sizes.erase(b);
        g_cl.buf_bindings.erase(b);
    } else if (kind == SMCL_DESTROY_IMG) {
        VkImage im = (VkImage)(uintptr_t)handle_id;
        g_cl.img_formats.erase(im);
        g_cl.img_infos.erase(im);
        g_cl.img_bindings.erase(im);
    } else if (kind == SMCL_DESTROY_IVIEW) {
        g_cl.iview_imgs.erase((VkImageView)(uintptr_t)handle_id);
    } else if (kind == SMCL_DESTROY_BVIEW) {
        g_cl.bview_slices.erase((VkBufferView)(uintptr_t)handle_id);
    } else if (kind == SMCL_DESTROY_MOD) {
        g_cl.bda_mods.erase(handle_id);
    } else if (kind == SMCL_DESTROY_PIPE) {
        VkPipeline p = (VkPipeline)(uintptr_t)handle_id;
        g_cl.bda_pipes.erase(p);
        g_cl.pipe_vtx_info.erase(p);
    } else if (kind == SMCL_DESTROY_AS) {
        g_cl.as_sizes.erase(handle_id);
    }
}

static VkDeviceSize cl_vk_format_copy_bytes(VkFormat fmt, uint32_t rw, uint32_t rh, uint32_t depth, uint32_t layers) {
    uint64_t d = std::max(1u, depth), l = std::max(1u, layers);
    auto bc_sz = [&](uint64_t bpb) -> VkDeviceSize {
        uint64_t bx = (rw + 3u) / 4u, by = (rh + 3u) / 4u;
        return (VkDeviceSize)(bx * by * bpb * d * l);
    };
    switch (fmt) {
        case VK_FORMAT_BC1_RGB_UNORM_BLOCK: case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
        case VK_FORMAT_BC4_UNORM_BLOCK: case VK_FORMAT_BC4_SNORM_BLOCK:
            return bc_sz(8ull);
        case VK_FORMAT_BC2_UNORM_BLOCK: case VK_FORMAT_BC2_SRGB_BLOCK:
        case VK_FORMAT_BC3_UNORM_BLOCK: case VK_FORMAT_BC3_SRGB_BLOCK:
        case VK_FORMAT_BC5_UNORM_BLOCK: case VK_FORMAT_BC5_SNORM_BLOCK:
        case VK_FORMAT_BC6H_UFLOAT_BLOCK: case VK_FORMAT_BC6H_SFLOAT_BLOCK:
        case VK_FORMAT_BC7_UNORM_BLOCK: case VK_FORMAT_BC7_SRGB_BLOCK:
            return bc_sz(16ull);
        case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8_SRGB: case VK_FORMAT_S8_UINT: case kSmVkFormatA8Unorm:
            return (VkDeviceSize)rw * rh * d * l * 1ull;
        case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16_SNORM: case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_R5G6B5_UNORM_PACK16: case VK_FORMAT_B5G6R5_UNORM_PACK16:
        case VK_FORMAT_A1R5G5B5_UNORM_PACK16: case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
            return (VkDeviceSize)rw * rh * d * l * 2ull;
        case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_SNORM:
        case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return (VkDeviceSize)rw * rh * d * l * 8ull;
        case VK_FORMAT_R32G32B32_UINT: case VK_FORMAT_R32G32B32_SINT: case VK_FORMAT_R32G32B32_SFLOAT:
            return (VkDeviceSize)rw * rh * d * l * 12ull;
        case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT: case VK_FORMAT_R32G32B32A32_SFLOAT:
            return (VkDeviceSize)rw * rh * d * l * 16ull;
        default:
            return (VkDeviceSize)rw * rh * d * l * 4ull;
    }
}

void sm_calllog_on_create_buffer(VkBuffer buf, const VkBufferCreateInfo* ci, VkBufferUsageFlags merged_usage, uint64_t opaque_addr) {
    if (!g_sm_calllog_enabled || !buf || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    VkBufferUsageFlags u = merged_usage ? merged_usage : ci->usage;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR) {
            u |= (VkBufferUsageFlags)reinterpret_cast<const VkBufferUsageFlags2CreateInfoKHR*>(n)->usage;
        }
    }
    g_cl.obj_gen[(uint64_t)(uintptr_t)buf] = ++g_cl.next_obj_gen;
    g_cl.buf_app_usage[buf] = u;
    g_cl.buf_sizes[buf] = ci->size;
    auto& dst = obj_sink_locked();
    if (ci->flags != 0u || opaque_addr != 0ULL) {
        append_u8(dst, SMCL_OP_CREATE_BUFFER_V2);
        append_u64(dst, (uint64_t)(uintptr_t)buf);
        append_u64(dst, ci->size);
        append_u32(dst, (uint32_t)u);
        append_u32(dst, (uint32_t)ci->sharingMode);
        append_u32(dst, (uint32_t)ci->flags);
        append_u64(dst, opaque_addr);
    } else {
        append_u8(dst, SMCL_OP_CREATE_BUFFER);
        append_u64(dst, (uint64_t)(uintptr_t)buf);
        append_u64(dst, ci->size);
        append_u32(dst, (uint32_t)u);
        append_u32(dst, (uint32_t)ci->sharingMode);
    }
}

static void add_bda_range_locked(VkDeviceMemory mem, VkDeviceSize lo, VkDeviceSize hi) {
    if (!mem || hi <= lo) return;
    auto& v = g_cl.mem_bda_ranges[mem];
    for (auto& rg : v) {
        if (lo <= rg.second && hi >= rg.first) {
            if (lo < rg.first) rg.first = lo;
            if (hi > rg.second) rg.second = hi;
            return;
        }
    }
    v.push_back({lo, hi});
}

static bool serialize_bind_sparse_locked(std::vector<uint8_t>& dst, uint32_t bind_info_cnt, const VkBindSparseInfo* infos) {
    bool any_work = false;
    for (uint32_t i = 0; i < bind_info_cnt; ++i) {
        if (infos[i].bufferBindCount || infos[i].imageOpaqueBindCount || infos[i].imageBindCount) {
            any_work = true;
            break;
        }
    }
    if (!any_work) return false;
    append_u8(dst, SMCL_OP_QUEUE_BIND_SPARSE);
    append_u32(dst, bind_info_cnt);
    for (uint32_t i = 0; i < bind_info_cnt; ++i) {
        const auto& bi = infos[i];
        append_u32(dst, bi.bufferBindCount);
        for (uint32_t j = 0; j < bi.bufferBindCount; ++j) {
            const auto& bb = bi.pBufferBinds[j];
            append_u64(dst, (uint64_t)(uintptr_t)bb.buffer);
            append_u32(dst, bb.bindCount);
            for (uint32_t k = 0; k < bb.bindCount; ++k) {
                const auto& b = bb.pBinds[k];
                append_u64(dst, b.resourceOffset);
                append_u64(dst, b.size);
                append_u64(dst, (uint64_t)(uintptr_t)b.memory);
                append_u64(dst, b.memoryOffset);
                append_u32(dst, (uint32_t)b.flags);
                if (b.memory && g_cl.hv_mems.count(b.memory) && b.size > 0) {
                    add_bda_range_locked(b.memory, b.memoryOffset, b.memoryOffset + b.size);
                }
            }
        }
        append_u32(dst, bi.imageOpaqueBindCount);
        for (uint32_t j = 0; j < bi.imageOpaqueBindCount; ++j) {
            const auto& ob = bi.pImageOpaqueBinds[j];
            append_u64(dst, (uint64_t)(uintptr_t)ob.image);
            append_u32(dst, ob.bindCount);
            for (uint32_t k = 0; k < ob.bindCount; ++k) {
                const auto& b = ob.pBinds[k];
                append_u64(dst, b.resourceOffset);
                append_u64(dst, b.size);
                append_u64(dst, (uint64_t)(uintptr_t)b.memory);
                append_u64(dst, b.memoryOffset);
                append_u32(dst, (uint32_t)b.flags);
            }
        }
        append_u32(dst, bi.imageBindCount);
        for (uint32_t j = 0; j < bi.imageBindCount; ++j) {
            const auto& ib = bi.pImageBinds[j];
            append_u64(dst, (uint64_t)(uintptr_t)ib.image);
            append_u32(dst, ib.bindCount);
            for (uint32_t k = 0; k < ib.bindCount; ++k) {
                const auto& b = ib.pBinds[k];
                append_bytes(dst, &b.subresource, sizeof(VkImageSubresource));
                append_bytes(dst, &b.offset, sizeof(VkOffset3D));
                append_bytes(dst, &b.extent, sizeof(VkExtent3D));
                append_u64(dst, (uint64_t)(uintptr_t)b.memory);
                append_u64(dst, b.memoryOffset);
                append_u32(dst, (uint32_t)b.flags);
            }
        }
    }
    return true;
}

void sm_calllog_on_bind_sparse(uint32_t bind_info_cnt, const VkBindSparseInfo* infos) {
    if (!g_sm_calllog_enabled || !infos || bind_info_cnt == 0u) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    serialize_bind_sparse_locked(obj_sink_locked(), bind_info_cnt, infos);
}

bool sm_calllog_serialize_bind_sparse(uint32_t bind_info_cnt, const VkBindSparseInfo* infos, std::vector<uint8_t>& out_pkt) {
    if (!g_sm_calllog_enabled || !infos || bind_info_cnt == 0u) return false;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    out_pkt.clear();
    return serialize_bind_sparse_locked(out_pkt, bind_info_cnt, infos);
}

void sm_calllog_emit_raw_ops(const uint8_t* data, size_t len) {
    if (!g_sm_calllog_enabled || !data || len == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_bytes(dst, data, len);
}

void sm_calllog_on_bind_buffer_mem(VkBuffer buf, VkDeviceMemory mem, VkBufferUsageFlags usage, VkDeviceSize offset, VkDeviceSize size) {
    if (!g_sm_calllog_enabled || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    VkBufferUsageFlags app_u = usage;
    VkDeviceSize eff_sz = size;
    if (buf) {
        auto ait = g_cl.buf_app_usage.find(buf);
        if (ait != g_cl.buf_app_usage.end()) app_u = ait->second;
        if (eff_sz == 0) {
            auto sit = g_cl.buf_sizes.find(buf);
            if (sit != g_cl.buf_sizes.end()) eff_sz = sit->second;
        }
    }
    g_cl.mem_usage[mem] |= app_u;
    g_cl.mem_has_any_bind[mem] = true;
    bool pure_staging = (app_u != 0 && (app_u & ~(VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) == 0);
    if (!pure_staging && eff_sz > 0) {
        g_cl.mem_active_ranges[mem].push_back({offset, offset + eff_sz});
    }
    if (buf) {
        g_cl.buf_bindings[buf] = {mem, offset, eff_sz, app_u};
        auto& dst = obj_sink_locked();
        append_u8(dst, SMCL_OP_BIND_BUF_MEM);
        append_u64(dst, (uint64_t)(uintptr_t)buf);
        append_u64(dst, (uint64_t)(uintptr_t)mem);
        append_u64(dst, offset);
    }
}

void sm_calllog_on_get_bda(VkBuffer buf, VkDeviceAddress bda) {
    if (!g_sm_calllog_enabled || !buf) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    VkDeviceSize bsz = 0;
    auto bsit = g_cl.buf_sizes.find(buf);
    if (bsit != g_cl.buf_sizes.end()) bsz = bsit->second;
    auto bit = g_cl.buf_bindings.find(buf);
    if (bit != g_cl.buf_bindings.end() && bit->second.size > 0) {
        if (bit->second.size > bsz) bsz = bit->second.size;
        add_bda_range_locked(bit->second.mem, bit->second.off, bit->second.off + bit->second.size);
    }
    if (bda != 0ULL) {
        auto& dst = obj_sink_locked();
        append_u8(dst, SMCL_OP_GET_BDA);
        append_u64(dst, (uint64_t)(uintptr_t)buf);
        append_u64(dst, (uint64_t)bda);
        append_u64(dst, (uint64_t)bsz);
    }
}

void sm_calllog_on_create_image(VkImage img, const VkImageCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !img || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.img_formats[img] = ci->format;
    g_cl.img_infos[img] = {ci->format, ci->extent.width, ci->extent.height, ci->extent.depth, ci->mipLevels, ci->arrayLayers};
    const VkImageFormatListCreateInfo* fl = nullptr;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
            fl = reinterpret_cast<const VkImageFormatListCreateInfo*>(n);
            break;
        }
    }
    uint32_t vfc = (fl && fl->pViewFormats) ? fl->viewFormatCount : 0u;
    auto& dst = obj_sink_locked();
    append_u8(dst, vfc ? SMCL_OP_CREATE_IMAGE_V2 : SMCL_OP_CREATE_IMAGE);
    append_u64(dst, (uint64_t)(uintptr_t)img);
    append_u32(dst, (uint32_t)ci->imageType);
    append_u32(dst, (uint32_t)ci->format);
    append_u32(dst, ci->extent.width);
    append_u32(dst, ci->extent.height);
    append_u32(dst, ci->extent.depth);
    append_u32(dst, ci->mipLevels);
    append_u32(dst, ci->arrayLayers);
    append_u32(dst, (uint32_t)ci->samples);
    append_u32(dst, (uint32_t)ci->tiling);
    append_u32(dst, (uint32_t)ci->usage);
    append_u32(dst, (uint32_t)ci->flags);
    if (vfc) {
        append_u32(dst, vfc);
        append_bytes(dst, fl->pViewFormats, vfc * sizeof(VkFormat));
    }
}

void sm_calllog_on_bind_image_mem(VkImage img, VkDeviceMemory mem, VkDeviceSize offset) {
    if (!g_sm_calllog_enabled || !img || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    VkDeviceSize est = 4ull * 1024ull * 1024ull;
    auto iit = g_cl.img_infos.find(img);
    if (iit != g_cl.img_infos.end()) {
        const auto& ii = iit->second;
        uint32_t rw_pad = (ii.w + 255u) & ~255u;
        VkDeviceSize base = cl_vk_format_copy_bytes(ii.fmt, rw_pad, ii.h, ii.d, ii.layers);
        est = (ii.mips > 1) ? (base * 3ull / 2ull) : base;
        est = (est + 65535ull) & ~65535ull;
    }
    g_cl.img_bindings[img] = {mem, offset, est};
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_BIND_IMG_MEM);
    append_u64(dst, (uint64_t)(uintptr_t)img);
    append_u64(dst, (uint64_t)(uintptr_t)mem);
    append_u64(dst, offset);
}

void sm_calllog_on_swapchain_image(VkImage img, VkFormat fmt, uint32_t w, uint32_t h) {
    if (!g_sm_calllog_enabled || !img) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_SWAPCHAIN_IMG);
    append_u64(dst, (uint64_t)(uintptr_t)img);
    append_u32(dst, (uint32_t)fmt);
    append_u32(dst, w);
    append_u32(dst, h);
}

void sm_calllog_on_create_image_view(VkImageView view, const VkImageViewCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !view || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.obj_gen[(uint64_t)(uintptr_t)view] = ++g_cl.next_obj_gen;
    g_cl.iview_imgs[view] = ci->image;
    uint8_t ext_mask = 0u;
    VkImageUsageFlags ivu_usage = 0u;
    float min_lod = 0.0f;
    uint32_t slice_off = 0u, slice_cnt = 1u;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO) {
            ivu_usage = reinterpret_cast<const VkImageViewUsageCreateInfo*>(n)->usage;
            ext_mask |= 1u;
        } else if (n->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT) {
            min_lod = reinterpret_cast<const VkImageViewMinLodCreateInfoEXT*>(n)->minLod;
            ext_mask |= 2u;
        } else if (n->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT) {
            const auto* sl = reinterpret_cast<const VkImageViewSlicedCreateInfoEXT*>(n);
            slice_off = sl->sliceOffset;
            slice_cnt = sl->sliceCount;
            ext_mask |= 4u;
        }
    }
    auto& dst = obj_sink_locked();
    append_u8(dst, ext_mask ? SMCL_OP_CREATE_IMG_VIEW_V2 : SMCL_OP_CREATE_IMG_VIEW);
    append_u64(dst, (uint64_t)(uintptr_t)view);
    append_u64(dst, (uint64_t)(uintptr_t)ci->image);
    append_u32(dst, (uint32_t)ci->viewType);
    append_u32(dst, (uint32_t)ci->format);
    append_u32(dst, (uint32_t)ci->subresourceRange.aspectMask);
    append_u32(dst, ci->subresourceRange.baseMipLevel);
    append_u32(dst, ci->subresourceRange.levelCount);
    append_u32(dst, ci->subresourceRange.baseArrayLayer);
    append_u32(dst, ci->subresourceRange.layerCount);
    append_u8(dst, (uint8_t)ci->components.r);
    append_u8(dst, (uint8_t)ci->components.g);
    append_u8(dst, (uint8_t)ci->components.b);
    append_u8(dst, (uint8_t)ci->components.a);
    if (ext_mask) {
        append_u8(dst, ext_mask);
        if (ext_mask & 1u) append_u32(dst, (uint32_t)ivu_usage);
        if (ext_mask & 2u) append_bytes(dst, &min_lod, sizeof(min_lod));
        if (ext_mask & 4u) { append_u32(dst, slice_off); append_u32(dst, slice_cnt); }
    }
}

void sm_calllog_on_create_buffer_view(VkBufferView bv, const VkBufferViewCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !bv || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.obj_gen[(uint64_t)(uintptr_t)bv] = ++g_cl.next_obj_gen;
    g_cl.bview_slices[bv] = {ci->buffer, ci->offset, ci->range};
    uint64_t usage2 = 0ULL;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR) {
            usage2 = reinterpret_cast<const VkBufferUsageFlags2CreateInfoKHR*>(n)->usage;
            break;
        }
    }
    auto& dst = obj_sink_locked();
    if (usage2 != 0ULL) {
        append_u8(dst, SMCL_OP_CREATE_BUF_VIEW_V2);
        append_u64(dst, (uint64_t)(uintptr_t)bv);
        append_u64(dst, (uint64_t)(uintptr_t)ci->buffer);
        append_u32(dst, (uint32_t)ci->format);
        append_u64(dst, ci->offset);
        append_u64(dst, ci->range);
        append_u64(dst, usage2);
    } else {
        append_u8(dst, SMCL_OP_CREATE_BUF_VIEW);
        append_u64(dst, (uint64_t)(uintptr_t)bv);
        append_u64(dst, (uint64_t)(uintptr_t)ci->buffer);
        append_u32(dst, (uint32_t)ci->format);
        append_u64(dst, ci->offset);
        append_u64(dst, ci->range);
    }
}

void sm_calllog_on_create_sampler(VkSampler samp, const VkSamplerCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !samp || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.obj_gen[(uint64_t)(uintptr_t)samp] = ++g_cl.next_obj_gen;
    uint8_t ext_mask = 0u;
    VkClearColorValue cbc_val{};
    VkFormat cbc_fmt = VK_FORMAT_UNDEFINED;
    VkSamplerReductionMode red_mode = VK_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT) {
            const auto* cbc = reinterpret_cast<const VkSamplerCustomBorderColorCreateInfoEXT*>(n);
            cbc_val = cbc->customBorderColor;
            cbc_fmt = cbc->format;
            ext_mask |= 1u;
        } else if (n->sType == VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO) {
            red_mode = reinterpret_cast<const VkSamplerReductionModeCreateInfo*>(n)->reductionMode;
            ext_mask |= 2u;
        }
    }
    VkSamplerCreateInfo pod = *ci;
    pod.pNext = nullptr;
    auto& dst = obj_sink_locked();
    append_u8(dst, ext_mask ? SMCL_OP_CREATE_SAMPLER_V2 : SMCL_OP_CREATE_SAMPLER);
    append_u64(dst, (uint64_t)(uintptr_t)samp);
    append_bytes(dst, &pod, sizeof(pod));
    if (ext_mask) {
        append_u8(dst, ext_mask);
        if (ext_mask & 1u) { append_bytes(dst, &cbc_val, sizeof(cbc_val)); append_u32(dst, (uint32_t)cbc_fmt); }
        if (ext_mask & 2u) append_u32(dst, (uint32_t)red_mode);
    }
}

void sm_calllog_on_shader_module(uint64_t mod_handle, const uint32_t* code, size_t code_bytes) {
    if (!g_sm_calllog_enabled || !code || code_bytes == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (spirv_uses_physical_storage_buffer(code, code_bytes)) g_cl.bda_mods.insert(mod_handle);
    else g_cl.bda_mods.erase(mod_handle);
    Hash128 h = store_pool_blob_locked(code, code_bytes, "spv");
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_SHADER_MODULE);
    append_u64(dst, mod_handle);
    append_u32(dst, (uint32_t)code_bytes);
    append_u64(dst, h.h0);
    append_u64(dst, h.h1);
}

void sm_calllog_on_create_dsl(VkDescriptorSetLayout dsl, const VkDescriptorSetLayoutCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !dsl || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    const VkDescriptorSetLayoutBindingFlagsCreateInfo* bf = nullptr;
    const VkMutableDescriptorTypeCreateInfoEXT* mut = nullptr;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO)
            bf = reinterpret_cast<const VkDescriptorSetLayoutBindingFlagsCreateInfo*>(n);
        else if (n->sType == VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT)
            mut = reinterpret_cast<const VkMutableDescriptorTypeCreateInfoEXT*>(n);
    }
    bool any_immut = false;
    for (uint32_t i = 0; i < ci->bindingCount; ++i) {
        const auto& b = ci->pBindings[i];
        if (b.pImmutableSamplers && b.descriptorCount > 0 &&
            (b.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER || b.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) {
            any_immut = true;
            break;
        }
    }
    bool need_v2 = any_immut || (bf && bf->bindingCount > 0 && bf->pBindingFlags) ||
                   (mut && mut->mutableDescriptorTypeListCount > 0 && mut->pMutableDescriptorTypeLists);
    auto& dst = obj_sink_locked();
    if (need_v2) {
        append_u8(dst, SMCL_OP_CREATE_DSL_V2);
        append_u64(dst, (uint64_t)(uintptr_t)dsl);
        append_u32(dst, (uint32_t)ci->flags);
        append_u32(dst, ci->bindingCount);
        for (uint32_t i = 0; i < ci->bindingCount; ++i) {
            const auto& b = ci->pBindings[i];
            append_u32(dst, b.binding);
            append_u32(dst, (uint32_t)b.descriptorType);
            append_u32(dst, b.descriptorCount);
            append_u32(dst, (uint32_t)b.stageFlags);
            bool has_is = (b.pImmutableSamplers && b.descriptorCount > 0 &&
                (b.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER || b.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER));
            append_u8(dst, has_is ? 1u : 0u);
            if (has_is) {
                for (uint32_t k = 0; k < b.descriptorCount; ++k)
                    append_u64(dst, (uint64_t)(uintptr_t)b.pImmutableSamplers[k]);
            }
        }
        uint32_t bfc = (bf && bf->pBindingFlags) ? bf->bindingCount : 0u;
        append_u32(dst, bfc);
        for (uint32_t i = 0; i < bfc; ++i) append_u32(dst, (uint32_t)bf->pBindingFlags[i]);
        uint32_t mlc = (mut && mut->pMutableDescriptorTypeLists) ? mut->mutableDescriptorTypeListCount : 0u;
        append_u32(dst, mlc);
        for (uint32_t i = 0; i < mlc; ++i) {
            const auto& ml = mut->pMutableDescriptorTypeLists[i];
            uint32_t tc = ml.pDescriptorTypes ? ml.descriptorTypeCount : 0u;
            append_u32(dst, tc);
            for (uint32_t k = 0; k < tc; ++k) append_u32(dst, (uint32_t)ml.pDescriptorTypes[k]);
        }
    } else {
        append_u8(dst, SMCL_OP_CREATE_DSL);
        append_u64(dst, (uint64_t)(uintptr_t)dsl);
        append_u32(dst, (uint32_t)ci->flags);
        append_u32(dst, ci->bindingCount);
        for (uint32_t i = 0; i < ci->bindingCount; ++i) {
            const auto& b = ci->pBindings[i];
            append_u32(dst, b.binding);
            append_u32(dst, (uint32_t)b.descriptorType);
            append_u32(dst, b.descriptorCount);
            append_u32(dst, (uint32_t)b.stageFlags);
        }
    }
}

void sm_calllog_on_create_pipe_layout(VkPipelineLayout pl, const VkPipelineLayoutCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !pl || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_PIPE_LAYOUT);
    append_u64(dst, (uint64_t)(uintptr_t)pl);
    append_u32(dst, ci->setLayoutCount);
    for (uint32_t i = 0; i < ci->setLayoutCount; ++i)
        append_u64(dst, (uint64_t)(uintptr_t)ci->pSetLayouts[i]);
    append_u32(dst, ci->pushConstantRangeCount);
    for (uint32_t i = 0; i < ci->pushConstantRangeCount; ++i)
        append_bytes(dst, &ci->pPushConstantRanges[i], sizeof(VkPushConstantRange));
}

void sm_calllog_on_create_render_pass(VkRenderPass rp, const VkRenderPassCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !rp || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_RENDER_PASS);
    append_u64(dst, (uint64_t)(uintptr_t)rp);
    append_u32(dst, ci->attachmentCount);
    for (uint32_t i = 0; i < ci->attachmentCount; ++i)
        append_bytes(dst, &ci->pAttachments[i], sizeof(VkAttachmentDescription));
    append_u32(dst, ci->subpassCount);
    for (uint32_t s = 0; s < ci->subpassCount; ++s) {
        const auto& sp = ci->pSubpasses[s];
        append_u32(dst, sp.colorAttachmentCount);
        for (uint32_t c = 0; c < sp.colorAttachmentCount; ++c)
            append_bytes(dst, &sp.pColorAttachments[c], sizeof(VkAttachmentReference));
        uint32_t has_dep = sp.pDepthStencilAttachment ? 1u : 0u;
        append_u32(dst, has_dep);
        if (has_dep) append_bytes(dst, sp.pDepthStencilAttachment, sizeof(VkAttachmentReference));
        append_u32(dst, sp.inputAttachmentCount);
        for (uint32_t k = 0; k < sp.inputAttachmentCount; ++k)
            append_bytes(dst, &sp.pInputAttachments[k], sizeof(VkAttachmentReference));
    }
}

void sm_calllog_on_create_framebuffer(VkFramebuffer fb, const VkFramebufferCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !fb || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_FRAMEBUFFER);
    append_u64(dst, (uint64_t)(uintptr_t)fb);
    append_u64(dst, (uint64_t)(uintptr_t)ci->renderPass);
    append_u32(dst, ci->width);
    append_u32(dst, ci->height);
    append_u32(dst, ci->layers);
    append_u32(dst, ci->attachmentCount);
    for (uint32_t i = 0; i < ci->attachmentCount; ++i)
        append_u64(dst, (uint64_t)(uintptr_t)ci->pAttachments[i]);
}

static bool append_shader_stage_extras_locked(std::vector<uint8_t>& out, const VkPipelineShaderStageCreateInfo& st) {
    bool stage_uses_bda = (st.module != VK_NULL_HANDLE && g_cl.bda_mods.count((uint64_t)(uintptr_t)st.module) != 0);
    const VkShaderModuleCreateInfo* inline_sm = nullptr;
    uint32_t req_sg_size = 0u;
    if (st.pNext) {
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(st.pNext); n; n = n->pNext) {
            if (st.module == VK_NULL_HANDLE && n->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
                inline_sm = reinterpret_cast<const VkShaderModuleCreateInfo*>(n);
            } else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO) {
                req_sg_size = reinterpret_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo*>(n)->requiredSubgroupSize;
            }
        }
    }
    bool has_inline = (inline_sm && inline_sm->pCode && inline_sm->codeSize >= 4);
    uint8_t ext_mask = (has_inline ? 1u : 0u) | (st.flags ? 2u : 0u) | (req_sg_size ? 4u : 0u);
    append_u8(out, ext_mask);
    if (has_inline) {
        if (spirv_uses_physical_storage_buffer(inline_sm->pCode, inline_sm->codeSize)) stage_uses_bda = true;
        Hash128 h = store_pool_blob_locked(inline_sm->pCode, inline_sm->codeSize, "spv");
        append_u64(out, h.h0);
        append_u64(out, h.h1);
    }
    if (ext_mask & 2u) append_u32(out, (uint32_t)st.flags);
    if (ext_mask & 4u) append_u32(out, req_sg_size);
    const VkSpecializationInfo* spec = st.pSpecializationInfo;
    if (spec && spec->mapEntryCount > 0 && spec->pMapEntries && spec->dataSize > 0 && spec->pData) {
        append_u8(out, 1u);
        append_u32(out, spec->mapEntryCount);
        append_bytes(out, spec->pMapEntries, spec->mapEntryCount * sizeof(VkSpecializationMapEntry));
        append_u32(out, (uint32_t)spec->dataSize);
        append_bytes(out, spec->pData, spec->dataSize);
    } else {
        append_u8(out, 0u);
    }
    return stage_uses_bda;
}

void sm_calllog_on_create_gfx_pipe(VkPipeline pipe, const VkGraphicsPipelineCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !pipe || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_GFX_PIPE_V2);
    append_u64(dst, (uint64_t)(uintptr_t)pipe);
    append_u64(dst, (uint64_t)(uintptr_t)ci->layout);
    append_u64(dst, (uint64_t)(uintptr_t)ci->renderPass);
    append_u32(dst, ci->subpass);
    uint32_t stc = (ci->pStages) ? ci->stageCount : 0u;
    append_u32(dst, stc);
    bool pipe_bda = false;
    for (uint32_t i = 0; i < stc; ++i) {
        append_u32(dst, (uint32_t)ci->pStages[i].stage);
        append_u64(dst, (uint64_t)(uintptr_t)ci->pStages[i].module);
        append_str(dst, ci->pStages[i].pName);
        if (append_shader_stage_extras_locked(dst, ci->pStages[i])) pipe_bda = true;
    }
    if (pipe_bda) g_cl.bda_pipes.insert(pipe);
    else g_cl.bda_pipes.erase(pipe);
    uint32_t vbc = (ci->pVertexInputState && ci->pVertexInputState->pVertexBindingDescriptions) ? ci->pVertexInputState->vertexBindingDescriptionCount : 0u;
    uint32_t vac = (ci->pVertexInputState && ci->pVertexInputState->pVertexAttributeDescriptions) ? ci->pVertexInputState->vertexAttributeDescriptionCount : 0u;
    CallLogState::PipeVtxInfo pvi{};
    for (uint32_t i = 0; i < vbc; ++i) {
        const auto& bd = ci->pVertexInputState->pVertexBindingDescriptions[i];
        if (bd.binding < 16u) {
            pvi.strides[bd.binding] = bd.stride;
            if (bd.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE) pvi.inst_mask |= (1u << bd.binding);
        }
    }
    g_cl.pipe_vtx_info[pipe] = pvi;
    append_u32(dst, vbc);
    if (vbc) append_bytes(dst, ci->pVertexInputState->pVertexBindingDescriptions, vbc * sizeof(VkVertexInputBindingDescription));
    append_u32(dst, vac);
    if (vac) append_bytes(dst, ci->pVertexInputState->pVertexAttributeDescriptions, vac * sizeof(VkVertexInputAttributeDescription));
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    if (ci->pInputAssemblyState) { ia = *ci->pInputAssemblyState; ia.pNext = nullptr; }
    append_bytes(dst, &ia, sizeof(ia));
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    if (ci->pRasterizationState) { rs = *ci->pRasterizationState; rs.pNext = nullptr; }
    append_bytes(dst, &rs, sizeof(rs));
    uint32_t has_ds = ci->pDepthStencilState ? 1u : 0u;
    append_u32(dst, has_ds);
    if (has_ds) {
        VkPipelineDepthStencilStateCreateInfo ds = *ci->pDepthStencilState; ds.pNext = nullptr;
        append_bytes(dst, &ds, sizeof(ds));
    }
    uint32_t cbc = (ci->pColorBlendState && ci->pColorBlendState->pAttachments) ? ci->pColorBlendState->attachmentCount : 0u;
    append_u32(dst, cbc);
    if (cbc) append_bytes(dst, ci->pColorBlendState->pAttachments, cbc * sizeof(VkPipelineColorBlendAttachmentState));
    float bconst[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t lop_en = 0u, lop = (uint32_t)VK_LOGIC_OP_COPY;
    if (ci->pColorBlendState) {
        std::memcpy(bconst, ci->pColorBlendState->blendConstants, sizeof(bconst));
        lop_en = (uint32_t)ci->pColorBlendState->logicOpEnable;
        lop = (uint32_t)ci->pColorBlendState->logicOp;
    }
    append_bytes(dst, bconst, sizeof(bconst));
    append_u32(dst, lop_en);
    append_u32(dst, lop);
    uint32_t has_svp = (ci->pViewportState && ci->pViewportState->viewportCount > 0 && ci->pViewportState->pViewports) ? 1u : 0u;
    append_u32(dst, has_svp);
    if (has_svp) append_bytes(dst, &ci->pViewportState->pViewports[0], sizeof(VkViewport));
    uint32_t has_ssc = (ci->pViewportState && ci->pViewportState->scissorCount > 0 && ci->pViewportState->pScissors) ? 1u : 0u;
    append_u32(dst, has_ssc);
    if (has_ssc) append_bytes(dst, &ci->pViewportState->pScissors[0], sizeof(VkRect2D));
    uint32_t dsc = (ci->pDynamicState && ci->pDynamicState->pDynamicStates) ? ci->pDynamicState->dynamicStateCount : 0u;
    append_u32(dst, dsc);
    if (dsc) append_bytes(dst, ci->pDynamicState->pDynamicStates, dsc * sizeof(VkDynamicState));
    const VkPipelineRenderingCreateInfo* pri = nullptr;
    for (const auto* n = (const VkBaseInStructure*)ci->pNext; n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
            pri = reinterpret_cast<const VkPipelineRenderingCreateInfo*>(n);
            break;
        }
    }
    if (pri) {
        uint32_t dc = (pri->pColorAttachmentFormats) ? pri->colorAttachmentCount : 0u;
        append_u32(dst, 1u);
        append_u32(dst, dc);
        if (dc) append_bytes(dst, pri->pColorAttachmentFormats, dc * sizeof(VkFormat));
        append_u32(dst, (uint32_t)pri->depthAttachmentFormat);
        append_u32(dst, (uint32_t)pri->stencilAttachmentFormat);
    } else {
        append_u32(dst, 0u);
    }
    uint32_t ext_mask = 0u;
    const VkPipelineVertexInputDivisorStateCreateInfoEXT* vdiv = nullptr;
    if (ci->pVertexInputState) {
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pVertexInputState->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT) {
                vdiv = reinterpret_cast<const VkPipelineVertexInputDivisorStateCreateInfoEXT*>(n);
                break;
            }
        }
    }
    const VkPipelineRasterizationDepthClipStateCreateInfoEXT* dclip = nullptr;
    const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT* pvert = nullptr;
    const VkPipelineRasterizationLineStateCreateInfoEXT* lstate = nullptr;
    const VkPipelineRasterizationConservativeStateCreateInfoEXT* crast = nullptr;
    const VkDepthBiasRepresentationInfoEXT* dbrep = nullptr;
    if (ci->pRasterizationState) {
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pRasterizationState->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT)
                dclip = reinterpret_cast<const VkPipelineRasterizationDepthClipStateCreateInfoEXT*>(n);
            else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT)
                pvert = reinterpret_cast<const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT*>(n);
            else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT)
                lstate = reinterpret_cast<const VkPipelineRasterizationLineStateCreateInfoEXT*>(n);
            else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT)
                crast = reinterpret_cast<const VkPipelineRasterizationConservativeStateCreateInfoEXT*>(n);
            else if (n->sType == VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT)
                dbrep = reinterpret_cast<const VkDepthBiasRepresentationInfoEXT*>(n);
        }
    }
    const VkPipelineFragmentShadingRateStateCreateInfoKHR* fsr = nullptr;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR) {
            fsr = reinterpret_cast<const VkPipelineFragmentShadingRateStateCreateInfoKHR*>(n);
            break;
        }
    }
    const VkPipelineViewportDepthClipControlCreateInfoEXT* vp_dcc = nullptr;
    if (ci->pViewportState) {
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pViewportState->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT) {
                vp_dcc = reinterpret_cast<const VkPipelineViewportDepthClipControlCreateInfoEXT*>(n);
                break;
            }
        }
    }
    if (ci->pMultisampleState) ext_mask |= (1u << 0);
    if (ci->pTessellationState && ci->pTessellationState->patchControlPoints > 0) ext_mask |= (1u << 1);
    if (vdiv && vdiv->vertexBindingDivisorCount > 0 && vdiv->pVertexBindingDivisors) ext_mask |= (1u << 2);
    if (dclip) ext_mask |= (1u << 3);
    if (pvert) ext_mask |= (1u << 4);
    if (vp_dcc) ext_mask |= (1u << 5);
    ext_mask |= (1u << 6);
    if (lstate) ext_mask |= (1u << 7);
    if (crast) ext_mask |= (1u << 8);
    if (fsr) ext_mask |= (1u << 9);
    if (dbrep) ext_mask |= (1u << 10);
    append_u32(dst, ext_mask);
    if (ext_mask & (1u << 0)) {
        VkPipelineMultisampleStateCreateInfo ms = *ci->pMultisampleState;
        uint32_t smask = ms.pSampleMask ? ms.pSampleMask[0] : 0xFFFFFFFFu;
        uint8_t has_smask = ms.pSampleMask ? 1u : 0u;
        ms.pNext = nullptr; ms.pSampleMask = nullptr;
        append_bytes(dst, &ms, sizeof(ms));
        append_u8(dst, has_smask);
        append_u32(dst, smask);
    }
    if (ext_mask & (1u << 1)) {
        append_u32(dst, ci->pTessellationState->patchControlPoints);
    }
    if (ext_mask & (1u << 2)) {
        append_u32(dst, vdiv->vertexBindingDivisorCount);
        append_bytes(dst, vdiv->pVertexBindingDivisors, vdiv->vertexBindingDivisorCount * sizeof(VkVertexInputBindingDivisorDescriptionEXT));
    }
    if (ext_mask & (1u << 3)) append_u32(dst, (uint32_t)dclip->depthClipEnable);
    if (ext_mask & (1u << 4)) append_u32(dst, (uint32_t)pvert->provokingVertexMode);
    if (ext_mask & (1u << 5)) append_u32(dst, (uint32_t)vp_dcc->negativeOneToOne);
    if (ext_mask & (1u << 6)) {
        append_u32(dst, pri ? pri->viewMask : 0u);
        append_u32(dst, ci->pViewportState ? ci->pViewportState->viewportCount : 0u);
        append_u32(dst, ci->pViewportState ? ci->pViewportState->scissorCount : 0u);
    }
    if (ext_mask & (1u << 7)) {
        append_u32(dst, (uint32_t)lstate->lineRasterizationMode);
        append_u32(dst, (uint32_t)lstate->stippledLineEnable);
        append_u32(dst, lstate->lineStippleFactor);
        append_u32(dst, (uint32_t)lstate->lineStipplePattern);
    }
    if (ext_mask & (1u << 8)) {
        append_u32(dst, (uint32_t)crast->conservativeRasterizationMode);
        append_bytes(dst, &crast->extraPrimitiveOverestimationSize, sizeof(float));
    }
    if (ext_mask & (1u << 9)) {
        append_u32(dst, fsr->fragmentSize.width);
        append_u32(dst, fsr->fragmentSize.height);
        append_u32(dst, (uint32_t)fsr->combinerOps[0]);
        append_u32(dst, (uint32_t)fsr->combinerOps[1]);
    }
    if (ext_mask & (1u << 10)) {
        append_u32(dst, (uint32_t)dbrep->depthBiasRepresentation);
        append_u32(dst, (uint32_t)dbrep->depthBiasExact);
    }
}

void sm_calllog_on_create_comp_pipe(VkPipeline pipe, const VkComputePipelineCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !pipe || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_COMP_PIPE);
    append_u64(dst, (uint64_t)(uintptr_t)pipe);
    append_u64(dst, (uint64_t)(uintptr_t)ci->layout);
    append_u64(dst, (uint64_t)(uintptr_t)ci->stage.module);
    append_str(dst, ci->stage.pName);
    if (append_shader_stage_extras_locked(dst, ci->stage)) g_cl.bda_pipes.insert(pipe);
    else g_cl.bda_pipes.erase(pipe);
}

void sm_calllog_on_alloc_ds(VkDescriptorSet ds, VkDescriptorSetLayout dsl, uint32_t var_desc_cnt) {
    if (!g_sm_calllog_enabled || !ds || !dsl) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    if (var_desc_cnt > 0u) {
        append_u8(dst, SMCL_OP_ALLOC_DS_V2);
        append_u64(dst, (uint64_t)(uintptr_t)ds);
        append_u64(dst, (uint64_t)(uintptr_t)dsl);
        append_u32(dst, var_desc_cnt);
    } else {
        append_u8(dst, SMCL_OP_ALLOC_DS);
        append_u64(dst, (uint64_t)(uintptr_t)ds);
        append_u64(dst, (uint64_t)(uintptr_t)dsl);
    }
}

void sm_calllog_on_update_ds(uint32_t write_cnt, const VkWriteDescriptorSet* writes, uint32_t copy_cnt, const VkCopyDescriptorSet* copies) {
    if (!g_sm_calllog_enabled) return;
    if ((!writes || write_cnt == 0) && (!copies || copy_cnt == 0)) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (writes && write_cnt > 0) {
        auto find_as_write = [](const VkWriteDescriptorSet& w) -> const VkWriteDescriptorSetAccelerationStructureKHR* {
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(w.pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR)
                    return reinterpret_cast<const VkWriteDescriptorSetAccelerationStructureKHR*>(n);
            }
#endif
            return nullptr;
        };
        auto get_kind = [&](const VkWriteDescriptorSet& w) -> uint8_t {
            switch (w.descriptorType) {
                case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
                case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
                case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
                case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
                    return w.pBufferInfo ? 1u : 0u;
                case VK_DESCRIPTOR_TYPE_SAMPLER:
                case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
                case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
                case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
                case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
                    return w.pImageInfo ? 2u : 0u;
                case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
                case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
                    return w.pTexelBufferView ? 3u : 0u;
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
                    auto* asw = find_as_write(w);
                    return (asw && asw->pAccelerationStructures && asw->accelerationStructureCount > 0) ? 4u : 0u;
                }
#endif
                default: return 0u;
            }
        };
        uint32_t kept_cnt = 0;
        for (uint32_t i = 0; i < write_cnt; ++i) {
            if (get_kind(writes[i]) != 0u) kept_cnt++;
        }
        if (kept_cnt > 0) {
            auto& dst = obj_sink_locked();
            append_u8(dst, SMCL_OP_UPDATE_DS);
            append_u32(dst, kept_cnt);
            for (uint32_t i = 0; i < write_cnt; ++i) {
                const auto& w = writes[i];
                uint8_t kind = get_kind(w);
                if (kind == 0u) continue;
                append_u64(dst, (uint64_t)(uintptr_t)w.dstSet);
                append_u32(dst, w.dstBinding);
                append_u32(dst, w.dstArrayElement);
                append_u32(dst, w.descriptorCount);
                append_u32(dst, (uint32_t)w.descriptorType);
                append_u8(dst, kind);
                if (kind == 1u) {
                    for (uint32_t k = 0; k < w.descriptorCount; ++k) {
                        append_u64(dst, (uint64_t)(uintptr_t)w.pBufferInfo[k].buffer);
                        append_u64(dst, w.pBufferInfo[k].offset);
                        append_u64(dst, w.pBufferInfo[k].range);
                    }
                } else if (kind == 2u) {
                    for (uint32_t k = 0; k < w.descriptorCount; ++k) {
                        append_u64(dst, (uint64_t)(uintptr_t)w.pImageInfo[k].sampler);
                        append_u64(dst, (uint64_t)(uintptr_t)w.pImageInfo[k].imageView);
                        append_u32(dst, (uint32_t)w.pImageInfo[k].imageLayout);
                    }
                } else if (kind == 3u) {
                    for (uint32_t k = 0; k < w.descriptorCount; ++k) {
                        append_u64(dst, (uint64_t)(uintptr_t)w.pTexelBufferView[k]);
                    }
                } else if (kind == 4u) {
                    const auto* asw = find_as_write(w);
                    for (uint32_t k = 0; k < w.descriptorCount; ++k) {
                        uint64_t ash = (asw && k < asw->accelerationStructureCount) ? (uint64_t)(uintptr_t)asw->pAccelerationStructures[k] : 0ULL;
                        append_u64(dst, ash);
                    }
                }
            }
        }
    }
    if (copies && copy_cnt > 0) {
        auto& dst = obj_sink_locked();
        const size_t need = 5u + (size_t)copy_cnt * 36u;
        if (dst.capacity() < dst.size() + need) dst.reserve(std::max(dst.capacity() * 2u, dst.size() + need));
        append_u8(dst, SMCL_OP_COPY_DS);
        append_u32(dst, copy_cnt);
        for (uint32_t i = 0; i < copy_cnt; ++i) {
            const auto& cp = copies[i];
            append_u64(dst, (uint64_t)(uintptr_t)cp.srcSet);
            append_u32(dst, cp.srcBinding);
            append_u32(dst, cp.srcArrayElement);
            append_u64(dst, (uint64_t)(uintptr_t)cp.dstSet);
            append_u32(dst, cp.dstBinding);
            append_u32(dst, cp.dstArrayElement);
            append_u32(dst, cp.descriptorCount);
        }
    }
}

// =============================================================================
// v4.0 QueryPool, Acceleration Structure, RT Pipeline, SBT & Micromap Hooks
// =============================================================================
void sm_calllog_on_create_query_pool(VkQueryPool qp, const VkQueryPoolCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !qp || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_QUERY_POOL);
    append_u64(dst, (uint64_t)(uintptr_t)qp);
    append_u32(dst, (uint32_t)ci->flags);
    append_u32(dst, (uint32_t)ci->queryType);
    append_u32(dst, ci->queryCount);
    append_u32(dst, (uint32_t)ci->pipelineStatistics);
}

void sm_calllog_on_host_reset_query_pool(VkQueryPool qp, uint32_t first_query, uint32_t query_count) {
    if (!g_sm_calllog_enabled || !qp || query_count == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_HOST_RESET_QPOOL);
    append_u64(dst, (uint64_t)(uintptr_t)qp);
    append_u32(dst, first_query);
    append_u32(dst, query_count);
}

#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
void sm_calllog_on_create_as(VkAccelerationStructureKHR as, const VkAccelerationStructureCreateInfoKHR* ci, uint64_t as_bda) {
    if (!g_sm_calllog_enabled || !as || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.obj_gen[(uint64_t)(uintptr_t)as] = ++g_cl.next_obj_gen;
    g_cl.as_sizes[(uint64_t)(uintptr_t)as] = ci->size;
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_AS);
    append_u64(dst, (uint64_t)(uintptr_t)as);
    append_u32(dst, (uint32_t)ci->createFlags);
    append_u64(dst, (uint64_t)(uintptr_t)ci->buffer);
    append_u64(dst, ci->offset);
    append_u64(dst, ci->size);
    append_u32(dst, (uint32_t)ci->type);
    append_u64(dst, as_bda ? as_bda : ci->deviceAddress);
}

void sm_calllog_on_get_as_bda(VkAccelerationStructureKHR as, VkDeviceAddress bda) {
    if (!g_sm_calllog_enabled || !as || !bda) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    uint64_t as_id = (uint64_t)(uintptr_t)as;
    uint64_t sz = 0;
    auto sit = g_cl.as_sizes.find(as_id);
    if (sit != g_cl.as_sizes.end()) sz = sit->second;
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_GET_AS_BDA);
    append_u64(dst, as_id);
    append_u64(dst, (uint64_t)bda);
    append_u64(dst, sz);
}
#endif

#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
void sm_calllog_on_create_rt_pipe(VkPipeline pipe, const VkRayTracingPipelineCreateInfoKHR* ci) {
    if (!g_sm_calllog_enabled || !pipe || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_RT_PIPE);
    append_u64(dst, (uint64_t)(uintptr_t)pipe);
    append_u32(dst, (uint32_t)ci->flags);
    append_u64(dst, (uint64_t)(uintptr_t)ci->layout);
    append_u32(dst, ci->maxPipelineRayRecursionDepth);
    uint32_t stc = ci->pStages ? ci->stageCount : 0u;
    append_u32(dst, stc);
    bool pipe_bda = false;
    for (uint32_t i = 0; i < stc; ++i) {
        append_u32(dst, (uint32_t)ci->pStages[i].stage);
        append_u64(dst, (uint64_t)(uintptr_t)ci->pStages[i].module);
        append_str(dst, ci->pStages[i].pName);
        if (append_shader_stage_extras_locked(dst, ci->pStages[i])) pipe_bda = true;
    }
    if (pipe_bda) g_cl.bda_pipes.insert(pipe);
    uint32_t grc = ci->pGroups ? ci->groupCount : 0u;
    append_u32(dst, grc);
    for (uint32_t i = 0; i < grc; ++i) {
        const auto& g = ci->pGroups[i];
        append_u32(dst, (uint32_t)g.type);
        append_u32(dst, g.generalShader);
        append_u32(dst, g.closestHitShader);
        append_u32(dst, g.anyHitShader);
        append_u32(dst, g.intersectionShader);
    }
    uint32_t dsc = (ci->pDynamicState && ci->pDynamicState->pDynamicStates) ? ci->pDynamicState->dynamicStateCount : 0u;
    append_u32(dst, dsc);
    if (dsc) append_bytes(dst, ci->pDynamicState->pDynamicStates, dsc * sizeof(VkDynamicState));
}

void sm_calllog_on_rt_group_handles(VkPipeline pipe, uint32_t first_group, uint32_t group_count, uint32_t handle_size, const void* data) {
    if (!g_sm_calllog_enabled || !pipe || !data || group_count == 0 || handle_size == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_RT_GROUP_HANDLES);
    append_u64(dst, (uint64_t)(uintptr_t)pipe);
    append_u32(dst, first_group);
    append_u32(dst, group_count);
    append_u32(dst, handle_size);
    append_bytes(dst, data, (size_t)group_count * (size_t)handle_size);
}
#endif

#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
void sm_calllog_on_create_micromap(VkMicromapEXT mm, const VkMicromapCreateInfoEXT* ci, uint64_t mm_bda) {
    if (!g_sm_calllog_enabled || !mm || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_MICROMAP);
    append_u64(dst, (uint64_t)(uintptr_t)mm);
    append_u32(dst, (uint32_t)ci->createFlags);
    append_u64(dst, (uint64_t)(uintptr_t)ci->buffer);
    append_u64(dst, ci->offset);
    append_u64(dst, ci->size);
    append_u32(dst, (uint32_t)ci->type);
    append_u64(dst, mm_bda ? mm_bda : ci->deviceAddress);
}
#endif

// =============================================================================
// Memory Map / Unmap (with Hardware Dirty-Page Arming!) & Transfer Hooks
// =============================================================================
void sm_calllog_on_map_memory(VkDeviceMemory mem, void* host_ptr, VkDeviceSize offset, VkDeviceSize size,
                              bool is_device_local, uint32_t mem_prop_flags, void** out_app_ptr) {
    if (!g_sm_calllog_enabled || !mem || !host_ptr) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.hv_mems.insert(mem);
    if (size == VK_WHOLE_SIZE) {
        auto it = g_cl.alloc_sizes.find(mem);
        size = (it != g_cl.alloc_sizes.end() && it->second > offset) ? (it->second - offset) : 0;
    }
    if (size == 0) return;

    auto old_it = g_cl.mapped.find(mem);
    if (old_it != g_cl.mapped.end()) {
        if (old_it->second.ww_slot >= 0) {
            ww_unregister_slab(old_it->second.ww_slot);
            old_it->second.ww_slot = -1;
        }
        if (old_it->second.track_mode == SlabTrackMode::UFFD_WP) {
            uffd_wp_unregister_slab(old_it->second, true);
        }
    }

    MappedRegion r{};
    r.host_ptr = reinterpret_cast<uint8_t*>(host_ptr);
    r.real_ptr = reinterpret_cast<uint8_t*>(host_ptr);
    r.offset = offset;
    r.size = size;
    r.is_device_local = is_device_local;
    r.track_mode = SlabTrackMode::MEMCMP;
    r.ww_slot = -1;

    const ClPageGeom& pg_geom = cl_page_geom();
    uintptr_t raw_lo = (uintptr_t)host_ptr;
    uintptr_t raw_hi = raw_lo + (size_t)size;
    uintptr_t p_lo = (raw_lo + pg_geom.mask) & ~static_cast<uintptr_t>(pg_geom.mask);
    uintptr_t p_hi = raw_hi & ~static_cast<uintptr_t>(pg_geom.mask);

    bool is_cached = (mem_prop_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0u;
    auto uit_map = g_cl.mem_usage.find(mem);
    VkBufferUsageFlags bound_usage = (uit_map != g_cl.mem_usage.end()) ? uit_map->second : 0u;
    const bool may_gpu_write = (bound_usage & (VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) != 0u;
    // In AUTO mode, only use UFFD anonymous shadow mapping when the slab has no observed GPU-write usage
    // (or when explicitly forced via SMRAST_CALLLOG_DIRTY=uffd).
    bool want_uffd = ((g_cl.dirty_mode == DirtyMode::UFFD_WP) ||
                      (g_cl.dirty_mode == DirtyMode::AUTO && !may_gpu_write)) &&
                     g_cl.uffd_wp_ready && out_app_ptr != nullptr && !is_cached && size >= 65536u &&
                     size <= 1024ull * 1024ull * 1024ull;
    bool want_ww = (g_cl.dirty_mode == DirtyMode::AUTO || g_cl.dirty_mode == DirtyMode::WRITEWATCH || g_cl.dirty_mode == DirtyMode::UFFD_WP);
    bool want_sd = (g_cl.dirty_mode == DirtyMode::SOFTDIRTY);

#ifdef __linux__
    if (want_uffd) {
        size_t aligned_sz = ((size_t)size + pg_geom.mask) & ~pg_geom.mask;
        void* sh = mmap(nullptr, aligned_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (sh != MAP_FAILED) {
            // Preserve existing contents (if remapped) AND fault-in PTEs before arming WP
            if (is_device_local) cl_copy_wc_streaming(reinterpret_cast<uint8_t*>(sh), reinterpret_cast<const uint8_t*>(host_ptr), (size_t)size);
            else std::memcpy(sh, host_ptr, (size_t)size);
            struct uffdio_register reg{};
            reg.range.start = (uint64_t)(uintptr_t)sh;
            reg.range.len = (uint64_t)aligned_sz;
            reg.mode = UFFDIO_REGISTER_MODE_WP;
            struct uffdio_writeprotect wp{};
            wp.range.start = (uint64_t)(uintptr_t)sh;
            wp.range.len = (uint64_t)aligned_sz;
            wp.mode = UFFDIO_WRITEPROTECT_MODE_WP;
            if (ioctl(g_cl.uffd_fd, UFFDIO_REGISTER, &reg) == 0 &&
                ioctl(g_cl.uffd_fd, UFFDIO_WRITEPROTECT, &wp) == 0) {
                r.host_ptr = reinterpret_cast<uint8_t*>(sh);
                r.real_ptr = reinterpret_cast<uint8_t*>(host_ptr);
                r.uffd_len = aligned_sz;
                r.is_device_local = false; // shadow is fast cached RAM (no WC streaming load needed!)
                r.track_mode = SlabTrackMode::UFFD_WP;
                *out_app_ptr = sh;
                g_cl.uffd_slabs_created++;
            } else {
                struct uffdio_range urg{(uint64_t)(uintptr_t)sh, (uint64_t)aligned_sz};
                ioctl(g_cl.uffd_fd, UFFDIO_UNREGISTER, &urg);
                munmap(sh, aligned_sz);
            }
        }
    }
#endif

    const bool sd_vma_ok = (want_sd && !is_device_local && g_cl.clear_refs_fd >= 0 && g_cl.pagemap_fd >= 0 &&
                            vma_supports_softdirty((uintptr_t)host_ptr));
    if (want_sd && !is_device_local && !sd_vma_ok) {
        static std::atomic<bool> warned_pfn{false};
        if (!warned_pfn.exchange(true)) {
            fprintf(stderr, "[SmCallLog] WARN: softdirty unsupported on VM_PFNMAP/VM_IO VMA (e.g. NVIDIA vkMapMemory); failing closed to VMA-safe writewatch\n");
        }
    }
    if (r.track_mode == SlabTrackMode::MEMCMP && sd_vma_ok) {
        // Harvest existing soft-dirty pages BEFORE clearing clear_refs for the new mapping
        auto& sink = g_cl.recording ? g_cl.cur_stream : g_cl.init_stream;
        harvest_softdirty_all_locked(sink);
        if (!g_cl.recording) g_cl.init_dirty = true;
        r.track_mode = SlabTrackMode::SOFTDIRTY;
        r.sd_dirty_ever = true;
    } else if (r.track_mode == SlabTrackMode::MEMCMP && (want_ww || (want_sd && !sd_vma_ok))) {
        if (p_hi > p_lo) {
            int slot = ww_register_slab(p_lo, p_hi);
            if (slot >= 0) {
                r.track_mode = SlabTrackMode::WRITEWATCH;
                r.ww_slot = slot;
                r.page_lo = p_lo;
                r.page_hi = p_hi;
                r.head_unaligned = (size_t)(p_lo - raw_lo);
                r.tail_off = (size_t)(p_hi - raw_lo);
                r.tail_unaligned = (size_t)(raw_hi - p_hi);
            } else if (size >= 1024u * 1024u) {
                fprintf(stderr, "[SmCallLog] WARN: ww_register_slab failed for %.1f MB slab (dl=%d), fallback MEMCMP\n",
                        (double)size / (1024.0 * 1024.0), (int)is_device_local);
            }
        }
    }
    if (size >= 4u * 1024u * 1024u && getenv("SMRAST_CALLLOG_DEBUG")) {
        static int s_map_log = 0;
        if (s_map_log < 32) {
            s_map_log++;
            fprintf(stderr, "[SmCallLog] Map %.1f MB mem=%p dl=%d mode=%d ww_slot=%d\n",
                    (double)size / (1024.0 * 1024.0), (void*)mem, (int)is_device_local, (int)r.track_mode, r.ww_slot);
        }
    }

    g_cl.mapped[mem] = r;
}

void sm_calllog_on_unmap_memory(VkDeviceMemory mem) {
    if (!g_sm_calllog_enabled || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto it = g_cl.mapped.find(mem);
    if (it != g_cl.mapped.end()) {
        auto& sink = g_cl.recording ? g_cl.cur_stream : g_cl.init_stream;
        scan_single_mapped_locked(mem, it->second, sink, /*is_unmap=*/true);
        if (!g_cl.recording) g_cl.init_dirty = true;
        if (it->second.ww_slot >= 0) {
            ww_unregister_slab(it->second.ww_slot);
            it->second.ww_slot = -1;
        }
        if (it->second.track_mode == SlabTrackMode::UFFD_WP) {
            uffd_wp_unregister_slab(it->second, true);
        }
        g_cl.mapped.erase(it);
    }
}

void sm_calllog_on_copy_buf(void* cb_key, VkBuffer src, VkBuffer dst, uint32_t region_cnt, const VkBufferCopy* regions) {
    if (!g_sm_calllog_enabled || !src || !dst || !regions || region_cnt == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked(cb_key);
    append_u8(s, SMCL_OP_COPY_BUF);
    append_u64(s, (uint64_t)(uintptr_t)src);
    append_u64(s, (uint64_t)(uintptr_t)dst);
    append_u32(s, region_cnt);
    for (uint32_t i = 0; i < region_cnt; ++i) {
        append_u64(s, regions[i].srcOffset);
        append_u64(s, regions[i].dstOffset);
        append_u64(s, regions[i].size);
    }
}

void sm_calllog_on_copy_buf_to_img(void* cb_key, VkBuffer src, VkImage dst, uint32_t region_cnt, const VkBufferImageCopy* regions) {
    if (!g_sm_calllog_enabled || !src || !dst || !regions || region_cnt == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked(cb_key);
    append_u8(s, SMCL_OP_COPY_BUF_TO_IMG);
    append_u64(s, (uint64_t)(uintptr_t)src);
    append_u64(s, (uint64_t)(uintptr_t)dst);
    append_u32(s, region_cnt);
    for (uint32_t i = 0; i < region_cnt; ++i) {
        append_u64(s, regions[i].bufferOffset);
        append_u32(s, regions[i].imageExtent.width);
        append_u32(s, regions[i].imageExtent.height);
        append_u32(s, regions[i].imageSubresource.mipLevel);
    }
}

// =============================================================================
// Full SmSecCmd CB Serialization & Content-Addressed Pool Dedup
// =============================================================================
void sm_calllog_register_cb(void* cb_key, const std::vector<SmSecCmd>& cmds) {
    if (!g_sm_calllog_enabled || !cb_key) return;
    std::vector<uint8_t> bin;
    bin.reserve(cmds.size() * 64 + 16);
    CallLogState::CbScanMeta meta{};
    const bool need_legacy_meta = (g_cl.dirty_mode == DirtyMode::MEMCMP);

    VkBuffer cur_vb[16]{};
    VkDeviceSize cur_vb_off[16]{};
    VkDeviceSize cur_vb_stride[16]{};
    VkDeviceSize cur_vb_size[16]{};
    uint32_t cur_vb_mask = 0u;
    VkPipeline cur_pipe = VK_NULL_HANDLE;
    VkBuffer cur_ib = VK_NULL_HANDLE;
    VkDeviceSize cur_ib_off = 0;
    uint32_t cur_ib_type = 0;
    struct PendingDrawIdxVb {
        VkPipeline pipe; uint32_t binding;
        VkBuffer vb; VkDeviceSize vb_off; VkDeviceSize vb_stride;
        VkBuffer ib; VkDeviceSize ib_off; uint32_t ib_type;
        uint32_t idx_cnt; uint32_t inst_cnt; uint32_t first_idx; int32_t vtx_off; uint32_t first_inst;
    };
    std::vector<PendingDrawIdxVb> pending_didx;
    std::vector<VkPipeline> bound_pipes;

    append_u32(bin, (uint32_t)cmds.size());
    for (const auto& c : cmds) {
        append_u8(bin, (uint8_t)c.type);
        append_bytes(bin, c.u, sizeof(c.u));
        append_bytes(bin, c.i, sizeof(c.i));
        append_bytes(bin, c.f, sizeof(c.f));
        append_bytes(bin, c.h, sizeof(c.h));
        append_bytes(bin, c.off, sizeof(c.off));
        append_u32(bin, (uint32_t)c.blob.size());
        if (!c.blob.empty()) append_bytes(bin, c.blob.data(), c.blob.size());
        append_u32(bin, (uint32_t)c.dyn_offs.size());
        if (!c.dyn_offs.empty()) append_bytes(bin, c.dyn_offs.data(), c.dyn_offs.size() * sizeof(uint32_t));

        switch (c.type) {
            case SmSecCmd::DRAW:
            case SmSecCmd::DRAW_IDX:
            case SmSecCmd::DRAW_IND:
            case SmSecCmd::DRAW_IDX_IND:
            case SmSecCmd::DRAW_IND_CNT:
            case SmSecCmd::DRAW_IDX_IND_CNT:
            case SmSecCmd::DRAW_MESH_TASKS:
            case SmSecCmd::DRAW_MESH_TASKS_IND:
            case SmSecCmd::DRAW_MESH_TASKS_IND_CNT:
                meta.draw_cnt++;
                meta.has_gpu_work = true;
                break;
            case SmSecCmd::DISPATCH:
            case SmSecCmd::DISPATCH_IND:
            case SmSecCmd::TRACE_RAYS:
            case SmSecCmd::TRACE_RAYS_IND:
            case SmSecCmd::TRACE_RAYS_IND2:
            case SmSecCmd::BUILD_AS:
            case SmSecCmd::BUILD_AS_IND:
                meta.dispatch_cnt++;
                meta.has_gpu_work = true;
                break;
            default: break;
        }
        if (!need_legacy_meta) continue;

        switch (c.type) {
            case SmSecCmd::BIND_PIPE: {
                VkPipeline bp = (VkPipeline)(uintptr_t)c.h[0];
                if (bp) bound_pipes.push_back(bp);
                if (c.u[0] == (uint32_t)VK_PIPELINE_BIND_POINT_GRAPHICS) cur_pipe = bp;
                break;
            }
            case SmSecCmd::DRAW: {
                uint64_t max_el = (uint64_t)c.u[2] + (uint64_t)c.u[0] + (uint64_t)c.u[3] + (uint64_t)c.u[1];
                for (uint32_t b = 0; b < 16; ++b) {
                    if ((cur_vb_mask & (1u << b)) && cur_vb[b]) {
                        VkDeviceSize bsz = (cur_vb_size[b] > 0 && cur_vb_size[b] != VK_WHOLE_SIZE)
                            ? cur_vb_size[b]
                            : std::max<VkDeviceSize>(4096ull, max_el * std::max<VkDeviceSize>(cur_vb_stride[b], 256ull));
                        meta.slices.push_back({cur_vb[b], cur_vb_off[b], bsz, true});
                    }
                }
                break;
            }
            case SmSecCmd::DRAW_IDX: {
                if (cur_ib) {
                    VkDeviceSize ib_es = (cur_ib_type == VK_INDEX_TYPE_UINT16) ? 2ull : 4ull;
                    VkDeviceSize ib_sz = ((uint64_t)c.u[2] + (uint64_t)c.u[0]) * ib_es;
                    meta.slices.push_back({cur_ib, cur_ib_off, std::max<VkDeviceSize>(4096ull, ib_sz), true});
                }
                for (uint32_t b = 0; b < 16; ++b) {
                    if ((cur_vb_mask & (1u << b)) && cur_vb[b]) {
                        if (cur_vb_size[b] > 0 && cur_vb_size[b] != VK_WHOLE_SIZE) {
                            meta.slices.push_back({cur_vb[b], cur_vb_off[b], cur_vb_size[b], true});
                        } else {
                            pending_didx.push_back({cur_pipe, b, cur_vb[b], cur_vb_off[b], cur_vb_stride[b],
                                                    cur_ib, cur_ib_off, cur_ib_type,
                                                    c.u[0], c.u[1], c.u[2], c.i[0], c.u[3]});
                        }
                    }
                }
                break;
            }
            case SmSecCmd::DRAW_IND:
            case SmSecCmd::DRAW_IDX_IND:
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], (VkDeviceSize)std::max(1u, c.u[0]) * std::max(16u, c.u[1]), true});
                if (cur_ib) meta.slices.push_back({cur_ib, cur_ib_off, 0ull, false});
                for (uint32_t b = 0; b < 16; ++b) {
                    if ((cur_vb_mask & (1u << b)) && cur_vb[b]) {
                        bool has_sz = (cur_vb_size[b] > 0 && cur_vb_size[b] != VK_WHOLE_SIZE);
                        meta.slices.push_back({cur_vb[b], cur_vb_off[b], has_sz ? cur_vb_size[b] : 0ull, has_sz});
                    }
                }
                break;
            case SmSecCmd::DRAW_IND_CNT:
            case SmSecCmd::DRAW_IDX_IND_CNT:
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], (VkDeviceSize)std::max(1u, c.u[0]) * std::max(16u, c.u[1]), true});
                if (c.h[1]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[1], c.off[1], 4ull, true});
                if (cur_ib) meta.slices.push_back({cur_ib, cur_ib_off, 0ull, false});
                for (uint32_t b = 0; b < 16; ++b) {
                    if ((cur_vb_mask & (1u << b)) && cur_vb[b]) {
                        bool has_sz = (cur_vb_size[b] > 0 && cur_vb_size[b] != VK_WHOLE_SIZE);
                        meta.slices.push_back({cur_vb[b], cur_vb_off[b], has_sz ? cur_vb_size[b] : 0ull, has_sz});
                    }
                }
                break;
            case SmSecCmd::DRAW_MESH_TASKS_IND:
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], (VkDeviceSize)std::max(1u, c.u[0]) * std::max(12u, c.u[1]), true});
                break;
            case SmSecCmd::DRAW_MESH_TASKS_IND_CNT:
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], (VkDeviceSize)std::max(1u, c.u[0]) * std::max(12u, c.u[1]), true});
                if (c.h[1]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[1], c.off[1], 4ull, true});
                break;
            case SmSecCmd::BEGIN_COND_REND:
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], 4ull, true});
                break;
            case SmSecCmd::DISPATCH_IND:
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], 16ull, true});
                break;
            case SmSecCmd::BIND_VB: {
                uint32_t first = c.u[0], cnt = c.u[1];
                if (cnt && c.blob.size() >= cnt * 16u) {
                    const uint64_t* bs = reinterpret_cast<const uint64_t*>(c.blob.data());
                    const VkDeviceSize* os = reinterpret_cast<const VkDeviceSize*>(c.blob.data() + cnt * 8u);
                    for (uint32_t k = 0; k < cnt && (first + k) < 16u; ++k) {
                        cur_vb[first + k] = (VkBuffer)(uintptr_t)bs[k];
                        cur_vb_off[first + k] = os[k];
                        cur_vb_size[first + k] = 0ull;
                        if (bs[k]) cur_vb_mask |= (1u << (first + k));
                        else cur_vb_mask &= ~(1u << (first + k));
                    }
                }
                break;
            }
            case SmSecCmd::BIND_VB2_STRIDE: {
                uint32_t first = c.u[0], cnt = c.u[1];
                bool has_st = (c.u[2] != 0u || (c.u[2] == 0u && c.u[3] == 0u));
                bool has_sz = (c.u[3] != 0u);
                size_t off = 0u;
                if (has_st && cnt && c.blob.size() >= off + cnt * sizeof(VkDeviceSize)) {
                    const VkDeviceSize* st = reinterpret_cast<const VkDeviceSize*>(c.blob.data() + off);
                    for (uint32_t k = 0; k < cnt && (first + k) < 16u; ++k) cur_vb_stride[first + k] = st[k];
                    off += cnt * sizeof(VkDeviceSize);
                }
                if (has_sz && cnt && c.blob.size() >= off + cnt * sizeof(VkDeviceSize)) {
                    const VkDeviceSize* sz = reinterpret_cast<const VkDeviceSize*>(c.blob.data() + off);
                    for (uint32_t k = 0; k < cnt && (first + k) < 16u; ++k) cur_vb_size[first + k] = sz[k];
                }
                break;
            }
            case SmSecCmd::BIND_IB:
                cur_ib = (VkBuffer)(uintptr_t)c.h[0];
                cur_ib_off = c.off[0];
                cur_ib_type = c.u[0];
                break;
            case SmSecCmd::BIND_DS: {
                uint32_t cnt = c.u[2];
                if (cnt && c.blob.size() >= cnt * 8u) {
                    const uint64_t* sets = reinterpret_cast<const uint64_t*>(c.blob.data());
                    CallLogState::CbDsBind dsb;
                    dsb.sets.reserve(cnt);
                    for (uint32_t k = 0; k < cnt; ++k) dsb.sets.push_back((VkDescriptorSet)(uintptr_t)sets[k]);
                    dsb.dyn_offs = c.dyn_offs;
                    meta.ds_binds.push_back(std::move(dsb));
                }
                break;
            }
            case SmSecCmd::PUSH_DESC: {
                uint32_t wc = c.u[2];
                if (wc && c.blob.size() >= wc * sizeof(VkWriteDescriptorSet)) {
                    const auto* ws = reinterpret_cast<const VkWriteDescriptorSet*>(c.blob.data());
                    size_t off = wc * sizeof(VkWriteDescriptorSet);
                    for (uint32_t k = 0; k < wc; ++k) {
                        uint32_t dc = ws[k].descriptorCount;
                        if (ws[k].pImageInfo && off + dc * sizeof(VkDescriptorImageInfo) <= c.blob.size()) {
                            const auto* ii = reinterpret_cast<const VkDescriptorImageInfo*>(c.blob.data() + off);
                            for (uint32_t j = 0; j < dc; ++j) if (ii[j].imageView) meta.iv_binds.push_back(ii[j].imageView);
                            off += dc * sizeof(VkDescriptorImageInfo);
                        } else if (ws[k].pBufferInfo && off + dc * sizeof(VkDescriptorBufferInfo) <= c.blob.size()) {
                            const auto* bi = reinterpret_cast<const VkDescriptorBufferInfo*>(c.blob.data() + off);
                            for (uint32_t j = 0; j < dc; ++j) {
                                if (bi[j].buffer) meta.slices.push_back({bi[j].buffer, bi[j].offset, bi[j].range, bi[j].range != VK_WHOLE_SIZE});
                            }
                            off += dc * sizeof(VkDescriptorBufferInfo);
                        } else if (ws[k].pTexelBufferView && off + dc * sizeof(VkBufferView) <= c.blob.size()) {
                            const auto* bvs = reinterpret_cast<const VkBufferView*>(c.blob.data() + off);
                            for (uint32_t j = 0; j < dc; ++j) if (bvs[j]) meta.bv_binds.push_back(bvs[j]);
                            off += dc * sizeof(VkBufferView);
                        }
                    }
                }
                break;
            }
            case SmSecCmd::COPY_IMG:
            case SmSecCmd::BLIT_IMG:
            case SmSecCmd::RESOLVE_IMG:
                if (c.h[0]) meta.img_binds.push_back((VkImage)(uintptr_t)c.h[0]);
                break;
            case SmSecCmd::COPY_BUF: {
                uint32_t rc = c.u[0];
                if (c.h[0] && rc && c.blob.size() >= rc * sizeof(VkBufferCopy)) {
                    const auto* rgs = reinterpret_cast<const VkBufferCopy*>(c.blob.data());
                    for (uint32_t k = 0; k < rc; ++k) {
                        if (rgs[k].size > 0) meta.copy_buf_slices.push_back({(VkBuffer)(uintptr_t)c.h[0], rgs[k].srcOffset, rgs[k].size, true});
                    }
                }
                break;
            }
            case SmSecCmd::COPY_BUF_TO_IMG: {
                uint32_t rc = c.u[1];
                if (c.h[0] && c.h[1] && rc && c.blob.size() >= rc * sizeof(VkBufferImageCopy)) {
                    const auto* rgs = reinterpret_cast<const VkBufferImageCopy*>(c.blob.data());
                    for (uint32_t k = 0; k < rc; ++k) {
                        meta.copy_img_slices.push_back({(VkBuffer)(uintptr_t)c.h[0], (VkImage)(uintptr_t)c.h[1], rgs[k]});
                    }
                }
                break;
            }
            default: break;
        }
    }
    // Pre-hash CB blob OUTSIDE g_cl.mtx on the game's parallel command-recording worker threads!
    meta.pre_hash = hash128(bin.data(), bin.size());
    meta.has_pre_hash = true;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (need_legacy_meta) {
        for (VkPipeline p : bound_pipes) {
            if (g_cl.bda_pipes.count(p)) { meta.uses_bda_pipe = true; break; }
        }
        for (const auto& pd : pending_didx) {
            auto pit = g_cl.pipe_vtx_info.find(pd.pipe);
            VkDeviceSize stride = pd.vb_stride;
            bool is_inst = false;
            if (pit != g_cl.pipe_vtx_info.end() && pd.binding < 16u) {
                if (stride == 0 && pit->second.strides[pd.binding] > 0) stride = pit->second.strides[pd.binding];
                is_inst = (pit->second.inst_mask & (1u << pd.binding)) != 0u;
            }
            if (is_inst) {
                VkDeviceSize es = std::max<VkDeviceSize>(stride, 256ull);
                VkDeviceSize sz = std::max<VkDeviceSize>(4096ull, ((uint64_t)pd.first_inst + (uint64_t)pd.inst_cnt) * es);
                meta.slices.push_back({pd.vb, pd.vb_off, sz, true});
            } else {
                meta.draw_idx_vbs.push_back({pd.vb, pd.vb_off, stride, pd.ib, pd.ib_off, pd.ib_type,
                                             pd.idx_cnt, pd.first_idx, pd.vtx_off});
            }
        }
    }
    g_cl.cb_blobs[cb_key] = std::move(bin);
    g_cl.cb_meta[cb_key] = std::move(meta);
}

void sm_calllog_on_reset_cb(void* cb_key) {
    if (!g_sm_calllog_enabled || !cb_key) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.cb_blobs.erase(cb_key);
    g_cl.cb_meta.erase(cb_key);
}

void sm_calllog_on_begin_rendering(void* cb_key, const VkRenderingInfo* ri) {
    if (!g_sm_calllog_enabled || !ri) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    if (g_cl.in_rp_block && g_cl.rp_owner != cb_key) return;
    g_cl.in_rp_block = true;
    g_cl.rp_owner = cb_key;
    g_cl.active_rp_buf.clear();
    append_u8(g_cl.active_rp_buf, SMCL_OP_BEGIN_RENDERING);
    append_u32(g_cl.active_rp_buf, ri->renderArea.extent.width);
    append_u32(g_cl.active_rp_buf, ri->renderArea.extent.height);
    append_u32(g_cl.active_rp_buf, ri->colorAttachmentCount);
}

void sm_calllog_on_end_rendering(void* cb_key) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.in_rp_block || g_cl.rp_owner != cb_key) return;
    append_u8(g_cl.active_rp_buf, SMCL_OP_END_RENDERING);
    Hash128 h = hash128(g_cl.active_rp_buf.data(), g_cl.active_rp_buf.size());
    uint64_t bh = h.h0 ^ h.h1;
    if (g_cl.prev_frame_rp_hashes.count(bh)) {
        append_u8(g_cl.cur_stream, SMCL_OP_REPEAT_RP_BLOCK);
        append_u64(g_cl.cur_stream, bh);
        append_u32(g_cl.cur_stream, (uint32_t)g_cl.active_rp_buf.size());
        g_cl.frame_rp_repeats++;
    } else {
        append_bytes(g_cl.cur_stream, g_cl.active_rp_buf.data(), g_cl.active_rp_buf.size());
    }
    g_cl.cur_rp_blocks.push_back({bh});
    g_cl.active_rp_buf.clear();
    g_cl.in_rp_block = false;
    g_cl.rp_owner = nullptr;
}

void sm_calllog_on_bind_pipe(void* cb_key, VkPipelineBindPoint bp, VkPipeline pipe) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked(cb_key);
    append_u8(s, SMCL_OP_BIND_PIPE);
    append_u8(s, (uint8_t)bp);
    append_u64(s, (uint64_t)(uintptr_t)pipe);
}

void sm_calllog_on_draw(void* cb_key, uint8_t op, uint32_t a, uint32_t b, uint32_t c, int32_t d, uint32_t e, uint64_t ind_buf, uint64_t ind_off) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked(cb_key);
    append_u8(s, op);
    append_u32(s, a); append_u32(s, b); append_u32(s, c); append_i32(s, d); append_u32(s, e);
    if (op == SMCL_OP_DRAW_IND || op == SMCL_OP_DRAW_IDX_IND) {
        append_u64(s, ind_buf);
        append_u64(s, ind_off);
    }
    g_cl.frame_draws++;
}

void sm_calllog_on_dispatch(void* cb_key, uint32_t gx, uint32_t gy, uint32_t gz, uint64_t ind_buf, uint64_t ind_off) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked(cb_key);
    if (ind_buf) {
        append_u8(s, SMCL_OP_DISPATCH_IND);
        append_u64(s, ind_buf);
        append_u64(s, ind_off);
    } else {
        append_u8(s, SMCL_OP_DISPATCH);
        append_u32(s, gx); append_u32(s, gy); append_u32(s, gz);
    }
    g_cl.frame_dispatches++;
}

static void harvest_dirty_locked() {
    if (!g_cl.recording) {
        if (g_cl.dirty_mode != DirtyMode::MEMCMP) {
            harvest_all_hw_dirty_locked(g_cl.init_stream);
            g_cl.init_dirty = true;
        }
        return;
    }
    uint64_t st0 = cl_now_us();
    bool any_memcmp_slab = false;
    if (g_cl.dirty_mode != DirtyMode::MEMCMP) {
        harvest_all_hw_dirty_locked(g_cl.cur_stream);
        for (const auto& kv : g_cl.mapped) {
            if (kv.second.track_mode == SlabTrackMode::MEMCMP) { any_memcmp_slab = true; break; }
        }
    } else {
        any_memcmp_slab = true;
    }
    if (any_memcmp_slab) {
        for (auto& kv : g_cl.mapped) {
            if (kv.second.track_mode == SlabTrackMode::MEMCMP) {
                std::vector<std::pair<size_t, size_t>> full{{0u, (size_t)kv.second.size}};
                scan_mapped_ranges_locked(kv.first, kv.second, full, g_cl.cur_stream);
            }
        }
    }
    g_cl.frame_scan_us += (cl_now_us() - st0);
}

static void emit_cbs_locked(void* const* cb_keys, uint32_t count) {
    if (!cb_keys || count == 0) return;
    if (!g_cl.recording) {
        if (g_cl.dirty_mode != DirtyMode::MEMCMP) {
            g_cl.init_dirty = true;
            for (uint32_t i = 0; i < count; ++i) {
                auto it = g_cl.cb_blobs.find(cb_keys[i]);
                if (it == g_cl.cb_blobs.end() || it->second.empty()) continue;
                const auto& blob = it->second;
                Hash128 h = store_pool_blob_locked(blob.data(), blob.size(), "cb");
                append_u8(g_cl.init_stream, SMCL_OP_SUBMIT_CB_POOL);
                append_u64(g_cl.init_stream, h.h0);
                append_u64(g_cl.init_stream, h.h1);
                append_u32(g_cl.init_stream, (uint32_t)blob.size());
            }
        }
        return;
    }
    for (uint32_t i = 0; i < count; ++i) {
        auto mit = g_cl.cb_meta.find(cb_keys[i]);
        if (mit != g_cl.cb_meta.end()) {
            g_cl.frame_draws += mit->second.draw_cnt;
            g_cl.frame_dispatches += mit->second.dispatch_cnt;
        }
        auto it = g_cl.cb_blobs.find(cb_keys[i]);
        if (it == g_cl.cb_blobs.end() || it->second.empty()) continue;
        const auto& blob = it->second;
        Hash128 h = store_pool_blob_locked(blob.data(), blob.size(), "cb");
        append_u8(g_cl.cur_stream, SMCL_OP_SUBMIT_CB_POOL);
        append_u64(g_cl.cur_stream, h.h0);
        append_u64(g_cl.cur_stream, h.h1);
        append_u32(g_cl.cur_stream, (uint32_t)blob.size());
    }
}

bool sm_calllog_snapshot_cb_ref(void* cb_key, SmClCbRef& out_ref) {
    if (!g_sm_calllog_enabled || !cb_key) return false;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto it = g_cl.cb_blobs.find(cb_key);
    if (it == g_cl.cb_blobs.end() || it->second.empty()) return false;
    const auto& blob = it->second;
    auto mit = g_cl.cb_meta.find(cb_key);
    Hash128 h = (mit != g_cl.cb_meta.end() && mit->second.has_pre_hash)
        ? store_pool_blob_prehashed(blob.data(), blob.size(), "cb", mit->second.pre_hash)
        : store_pool_blob_locked(blob.data(), blob.size(), "cb");
    out_ref.h0 = h.h0;
    out_ref.h1 = h.h1;
    out_ref.raw_len = (uint32_t)blob.size();
    out_ref.draws = 0;
    out_ref.dispatches = 0;
    if (mit != g_cl.cb_meta.end()) {
        out_ref.draws = mit->second.draw_cnt;
        out_ref.dispatches = mit->second.dispatch_cnt;
    }
    return true;
}

void sm_calllog_emit_cb_refs(const SmClCbRef* refs, uint32_t count) {
    if (!g_sm_calllog_enabled || !refs || count == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) {
        if (g_cl.dirty_mode != DirtyMode::MEMCMP) {
            g_cl.init_dirty = true;
            for (uint32_t i = 0; i < count; ++i) {
                append_u8(g_cl.init_stream, SMCL_OP_SUBMIT_CB_POOL);
                append_u64(g_cl.init_stream, refs[i].h0);
                append_u64(g_cl.init_stream, refs[i].h1);
                append_u32(g_cl.init_stream, refs[i].raw_len);
            }
        }
        return;
    }
    for (uint32_t i = 0; i < count; ++i) {
        g_cl.frame_draws += refs[i].draws;
        g_cl.frame_dispatches += refs[i].dispatches;
        append_u8(g_cl.cur_stream, SMCL_OP_SUBMIT_CB_POOL);
        append_u64(g_cl.cur_stream, refs[i].h0);
        append_u64(g_cl.cur_stream, refs[i].h1);
        append_u32(g_cl.cur_stream, refs[i].raw_len);
    }
}

void sm_calllog_on_create_semaphore(VkSemaphore sem, uint8_t sem_type, uint64_t initial_val) {
    if (!g_sm_calllog_enabled || !sem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_CREATE_SEMAPHORE);
    append_u64(dst, (uint64_t)(uintptr_t)sem);
    append_u8(dst, sem_type);
    append_u64(dst, initial_val);
}

void sm_calllog_on_host_signal_sem(VkSemaphore sem, uint64_t value) {
    if (!g_sm_calllog_enabled || !sem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_HOST_SIGNAL_SEM);
    append_u64(dst, (uint64_t)(uintptr_t)sem);
    append_u64(dst, value);
}

static std::atomic<uint64_t> g_next_submit_id{1ull};

void sm_calllog_on_register_queue(uint64_t queue_id, uint32_t family, uint32_t index,
                                  uint32_t create_flags, uint32_t qfam_flags, uint8_t compat_slot) {
    if (!g_sm_calllog_enabled || queue_id == 0ull) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto& dst = g_cl.init_stream;
    g_cl.init_dirty = true;
    append_u8(dst, SMCL_OP_REGISTER_QUEUE);
    append_u64(dst, queue_id);
    append_u32(dst, family);
    append_u32(dst, index);
    append_u32(dst, create_flags);
    append_u32(dst, qfam_flags);
    append_u8(dst, compat_slot);
}

uint64_t sm_calllog_emit_submit_mq_v2(uint64_t queue_id, uint8_t compat_slot, uint8_t flags,
                                      const SmClSemOpV2* waits, uint32_t wait_cnt,
                                      const SmClCbRef* cbs, uint32_t cb_cnt,
                                      const SmClSemOpV2* sigs, uint32_t sig_cnt) {
    if (!g_sm_calllog_enabled) return 0ull;
    if (wait_cnt == 0 && cb_cnt == 0 && sig_cnt == 0) return 0ull;
    const uint64_t submit_id = g_next_submit_id.fetch_add(1ull, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::vector<uint8_t>* dst_p = nullptr;
    if (!g_cl.recording) {
        if (g_cl.dirty_mode == DirtyMode::MEMCMP) return 0ull;
        g_cl.init_dirty = true;
        dst_p = &g_cl.init_stream;
    } else {
        dst_p = &g_cl.cur_stream;
        for (uint32_t i = 0; i < cb_cnt; ++i) {
            g_cl.frame_draws += cbs[i].draws;
            g_cl.frame_dispatches += cbs[i].dispatches;
        }
    }
    auto& dst = *dst_p;
    append_u8(dst, SMCL_OP_SUBMIT_MQ_V2);
    append_u64(dst, submit_id);
    append_u64(dst, queue_id);
    append_u8(dst, compat_slot);
    append_u8(dst, flags);
    append_u32(dst, wait_cnt);
    for (uint32_t i = 0; i < wait_cnt; ++i) {
        append_u64(dst, waits[i].sem_id);
        append_u64(dst, waits[i].value);
        append_u64(dst, waits[i].stage_mask);
        append_u8(dst, waits[i].is_timeline);
    }
    append_u32(dst, cb_cnt);
    for (uint32_t i = 0; i < cb_cnt; ++i) {
        append_u64(dst, cbs[i].h0);
        append_u64(dst, cbs[i].h1);
        append_u32(dst, cbs[i].raw_len);
    }
    append_u32(dst, sig_cnt);
    for (uint32_t i = 0; i < sig_cnt; ++i) {
        append_u64(dst, sigs[i].sem_id);
        append_u64(dst, sigs[i].value);
        append_u64(dst, sigs[i].stage_mask);
        append_u8(dst, sigs[i].is_timeline);
    }
    return submit_id;
}

void sm_calllog_emit_submit_commit(uint64_t submit_id, int32_t vk_result) {
    if (!g_sm_calllog_enabled || submit_id == 0ull) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::vector<uint8_t>* dst_p = g_cl.recording ? &g_cl.cur_stream : &g_cl.init_stream;
    if (!g_cl.recording) {
        if (g_cl.dirty_mode == DirtyMode::MEMCMP) return;
        g_cl.init_dirty = true;
    }
    auto& dst = *dst_p;
    append_u8(dst, SMCL_OP_SUBMIT_COMMIT);
    append_u64(dst, submit_id);
    append_u32(dst, static_cast<uint32_t>(vk_result));
    if (vk_result != VK_SUCCESS) {
        g_cl.capture_errors.fetch_add(1u, std::memory_order_relaxed);
    }
}

void sm_calllog_on_host_wait_sync(uint8_t wait_kind, uint64_t obj_id, uint64_t value_or_count, int32_t vk_result) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::vector<uint8_t>* dst_p = g_cl.recording ? &g_cl.cur_stream : &g_cl.init_stream;
    if (!g_cl.recording) {
        if (g_cl.dirty_mode == DirtyMode::MEMCMP) return;
        g_cl.init_dirty = true;
    }
    auto& dst = *dst_p;
    append_u8(dst, SMCL_OP_HOST_WAIT_SYNC);
    append_u8(dst, wait_kind);
    append_u64(dst, obj_id);
    append_u64(dst, value_or_count);
    append_u32(dst, static_cast<uint32_t>(vk_result));
}

void sm_calllog_on_acquire_sync(uint64_t swapchain_id, uint32_t img_idx, uint64_t sem_id, uint64_t fence_id, int32_t vk_result) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::vector<uint8_t>* dst_p = g_cl.recording ? &g_cl.cur_stream : &g_cl.init_stream;
    if (!g_cl.recording) {
        if (g_cl.dirty_mode == DirtyMode::MEMCMP) return;
        g_cl.init_dirty = true;
    }
    auto& dst = *dst_p;
    append_u8(dst, SMCL_OP_ACQUIRE_SYNC);
    append_u64(dst, swapchain_id);
    append_u32(dst, img_idx);
    append_u64(dst, sem_id);
    append_u64(dst, fence_id);
    append_u32(dst, static_cast<uint32_t>(vk_result));
}

void sm_calllog_on_present_sync(uint64_t queue_id, uint64_t swapchain_id, uint32_t img_idx,
                                const uint64_t* wait_sems, uint32_t wait_cnt, int32_t vk_result) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::vector<uint8_t>* dst_p = g_cl.recording ? &g_cl.cur_stream : &g_cl.init_stream;
    if (!g_cl.recording) {
        if (g_cl.dirty_mode == DirtyMode::MEMCMP) return;
        g_cl.init_dirty = true;
    }
    auto& dst = *dst_p;
    append_u8(dst, SMCL_OP_PRESENT_SYNC);
    append_u64(dst, queue_id);
    append_u64(dst, swapchain_id);
    append_u32(dst, img_idx);
    append_u32(dst, static_cast<uint32_t>(vk_result));
    const uint32_t n = wait_sems ? wait_cnt : 0u;
    append_u32(dst, n);
    for (uint32_t i = 0; i < n; ++i) append_u64(dst, wait_sems[i]);
}

void sm_calllog_emit_submit_mq(uint8_t queue_slot,
                               const SmClSemOp* waits, uint32_t wait_cnt,
                               const SmClCbRef* cbs, uint32_t cb_cnt,
                               const SmClSemOp* sigs, uint32_t sig_cnt) {
    if (!g_sm_calllog_enabled) return;
    if (wait_cnt == 0 && cb_cnt == 0 && sig_cnt == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::vector<uint8_t>* dst_p = nullptr;
    if (!g_cl.recording) {
        if (g_cl.dirty_mode == DirtyMode::MEMCMP) return;
        g_cl.init_dirty = true;
        dst_p = &g_cl.init_stream;
    } else {
        dst_p = &g_cl.cur_stream;
        for (uint32_t i = 0; i < cb_cnt; ++i) {
            g_cl.frame_draws += cbs[i].draws;
            g_cl.frame_dispatches += cbs[i].dispatches;
        }
    }
    auto& dst = *dst_p;
    append_u8(dst, SMCL_OP_SUBMIT_MQ);
    append_u8(dst, queue_slot);
    append_u32(dst, wait_cnt);
    for (uint32_t i = 0; i < wait_cnt; ++i) {
        append_u64(dst, waits[i].sem_id);
        append_u64(dst, waits[i].value);
        append_u64(dst, waits[i].stage_mask);
    }
    append_u32(dst, cb_cnt);
    for (uint32_t i = 0; i < cb_cnt; ++i) {
        append_u64(dst, cbs[i].h0);
        append_u64(dst, cbs[i].h1);
        append_u32(dst, cbs[i].raw_len);
    }
    append_u32(dst, sig_cnt);
    for (uint32_t i = 0; i < sig_cnt; ++i) {
        append_u64(dst, sigs[i].sem_id);
        append_u64(dst, sigs[i].value);
        append_u64(dst, sigs[i].stage_mask);
    }
}

void sm_calllog_emit_bind_sparse_mq(uint8_t queue_slot,
                                    const SmClSemOp* waits, uint32_t wait_cnt,
                                    const SmClSemOp* sigs, uint32_t sig_cnt,
                                    uint32_t bind_info_cnt, const VkBindSparseInfo* infos) {
    if (!g_sm_calllog_enabled || !infos || bind_info_cnt == 0u) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::vector<uint8_t> sp_pkt;
    if (!serialize_bind_sparse_locked(sp_pkt, bind_info_cnt, infos) || sp_pkt.size() <= 1) return;
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_BIND_SPARSE_MQ);
    append_u8(dst, queue_slot);
    append_u32(dst, wait_cnt);
    for (uint32_t i = 0; i < wait_cnt; ++i) {
        append_u64(dst, waits[i].sem_id);
        append_u64(dst, waits[i].value);
    }
    append_u32(dst, sig_cnt);
    for (uint32_t i = 0; i < sig_cnt; ++i) {
        append_u64(dst, sigs[i].sem_id);
        append_u64(dst, sigs[i].value);
    }
    // Embed exact payload after the leading SMCL_OP_QUEUE_BIND_SPARSE opcode byte
    append_bytes(dst, sp_pkt.data() + 1, sp_pkt.size() - 1);
}

void sm_calllog_harvest_dirty() {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    harvest_dirty_locked();
}

void sm_calllog_on_submit(void* const* cb_keys, uint32_t count) {
    if (!g_sm_calllog_enabled || !cb_keys || count == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    harvest_dirty_locked();
    emit_cbs_locked(cb_keys, count);
}

void sm_calllog_on_present(uint64_t frame_id, VkImage present_img, uint32_t w, uint32_t h, VkFormat fmt,
                           uint64_t vclock_ns, uint64_t audio_sample_start, uint32_t audio_sample_count) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::string req = g_cl.dir + "/calllog.req";
    if (access(req.c_str(), F_OK) == 0) {
        FILE* rf = fopen(req.c_str(), "r");
        char buf[64]{};
        if (rf) { if (fgets(buf, sizeof(buf), rf)) {} fclose(rf); }
        unlink(req.c_str());
        if (strncmp(buf, "start", 5) == 0) {
            if (g_cl.dirty_mode != DirtyMode::MEMCMP) {
                harvest_all_hw_dirty_locked(g_cl.init_stream);
                g_cl.init_dirty = true;
            }
            g_cl.recording = true;
            g_cl.cur_stream.clear(); g_cl.cur_cuts.clear(); g_cl.cur_arena.clear(); g_cl.cur_rp_blocks.clear(); g_cl.prev_frame_rp_hashes.clear();
            fprintf(stderr, "[SmCallLog] Recording STARTED at frame %llu\n", (unsigned long long)frame_id);
        } else if (strncmp(buf, "stop", 4) == 0) {
            g_cl.recording = false;
            enqueue_init_flush_locked();
            drain_writer();
            if (g_cl.index_f) fflush(g_cl.index_f);
            fprintf(stderr, "[SmCallLog] Recording STOPPED at frame %llu (async queue drained)\n", (unsigned long long)frame_id);
        }
    }
    if (!g_cl.recording) return;
    uint64_t pt0 = cl_now_us();
    uint64_t scan_us = g_cl.frame_scan_us;

    if (present_img != VK_NULL_HANDLE) {
        if (vclock_ns != 0 || audio_sample_count != 0) {
            append_u8(g_cl.cur_stream, SMCL_OP_PRESENT_V2);
            append_u64(g_cl.cur_stream, (uint64_t)(uintptr_t)present_img);
            append_u32(g_cl.cur_stream, w);
            append_u32(g_cl.cur_stream, h);
            append_u32(g_cl.cur_stream, (uint32_t)fmt);
            append_u64(g_cl.cur_stream, vclock_ns);
            append_u64(g_cl.cur_stream, audio_sample_start);
            append_u32(g_cl.cur_stream, audio_sample_count);
        } else {
            append_u8(g_cl.cur_stream, SMCL_OP_PRESENT);
            append_u64(g_cl.cur_stream, (uint64_t)(uintptr_t)present_img);
            append_u32(g_cl.cur_stream, w);
            append_u32(g_cl.cur_stream, h);
            append_u32(g_cl.cur_stream, (uint32_t)fmt);
        }
    }
    if (g_cl.cur_stream.empty() && g_cl.cur_cuts.empty()) return;
    uint64_t mono_fid = ++g_cl.present_frames;

    enqueue_init_flush_locked();

    bool is_gop = (g_cl.gop_interval > 0 && (mono_fid % g_cl.gop_interval) == 0);
    char fpath[512];
    snprintf(fpath, sizeof(fpath), "%s/f%06llu.smcl%s",
             g_cl.dir.c_str(), (unsigned long long)mono_fid, g_cl.zstd.ready() ? ".zst" : "");

    if (g_cl.async_diff && g_cl.w_started) {
        // O(1) zero-copy move to Stage-1 ordered Delta-Encoder thread!
        EncodeJob ej;
        ej.is_init = false;
        ej.frame_id = mono_fid;
        ej.is_gop = is_gop;
        ej.path = fpath;
        ej.raw_ops = std::move(g_cl.cur_stream);
        ej.cuts = std::move(g_cl.cur_cuts);
        ej.arena = std::move(g_cl.cur_arena);
        ej.draws = g_cl.frame_draws;
        ej.dispatches = g_cl.frame_dispatches;
        ej.rp_cnt = g_cl.cur_rp_blocks.size();
        ej.rp_rep = g_cl.frame_rp_repeats;
        ej.scan_us = scan_us;
        ej.present_us = cl_now_us() - pt0;
        ej.vclock_ns = vclock_ns;
        ej.aud_start = audio_sample_start;
        ej.aud_cnt = audio_sample_count;
        g_cl.cur_stream.clear();
        g_cl.cur_cuts.clear();
        {
            std::unique_lock<std::mutex> elk(g_cl.e_mtx);
            if (g_cl.e_queue.size() >= 64u) {
                g_cl.e_drain_cv.wait(elk, [] { return g_cl.e_queue.size() < 32u || g_cl.e_stop; });
            }
            g_cl.e_queue.push_back(std::move(ej));
            if (!g_cl.free_arenas.empty()) {
                g_cl.cur_arena = std::move(g_cl.free_arenas.back());
                g_cl.free_arenas.pop_back();
            }
        }
        g_cl.e_cv.notify_one();
    } else {
        std::vector<uint8_t> pkt;
        pkt.reserve(g_cl.cur_stream.size() + 32);
        append_u64(pkt, 0x0031304C434D53ull); // "SMCL01\0"
        append_u64(pkt, mono_fid);
        append_u32(pkt, is_gop ? 1u : 0u);
        append_u32(pkt, g_cl.frame_draws);
        append_u32(pkt, g_cl.frame_dispatches);
        append_bytes(pkt, g_cl.cur_stream.data(), g_cl.cur_stream.size());

        WriteJob job;
        job.frame_id = mono_fid;
        job.is_gop = is_gop;
        job.path = fpath;
        job.pkt = std::move(pkt);
        job.delta_b = g_cl.frame_buf_delta_bytes;
        job.draws = g_cl.frame_draws;
        job.dispatches = g_cl.frame_dispatches;
        job.rp_cnt = g_cl.cur_rp_blocks.size();
        job.rp_rep = g_cl.frame_rp_repeats;
        job.scan_us = scan_us;
        job.present_us = cl_now_us() - pt0;
        job.pool_hits = g_cl.pool_hits.load(std::memory_order_relaxed);
        job.pool_misses = g_cl.pool_misses.load(std::memory_order_relaxed);
        job.pool_disk_b = g_cl.pool_disk_bytes.load(std::memory_order_relaxed);
        job.vclock_ns = vclock_ns;
        job.aud_start = audio_sample_start;
        job.aud_cnt = audio_sample_count;

        {
            std::unique_lock<std::mutex> wlk(g_cl.w_mtx);
            if (g_cl.w_queue.size() >= 256u) {
                g_cl.w_drain_cv.wait(wlk, [] { return g_cl.w_queue.size() < 128u || g_cl.w_stop; });
            }
            g_cl.w_queue.push_back(std::move(job));
        }
        g_cl.w_cv.notify_one();
        g_cl.cur_stream.clear();
        g_cl.cur_cuts.clear();
    }

    g_cl.prev_frame_rp_hashes.clear();
    if (!is_gop) {
        for (const auto& b : g_cl.cur_rp_blocks) g_cl.prev_frame_rp_hashes.insert(b.hash);
    }
    g_cl.cur_rp_blocks.clear();
    g_cl.frame_buf_delta_bytes = 0;
    g_cl.frame_scan_us = 0;
    g_cl.frame_draws = 0;
    g_cl.frame_dispatches = 0;
    g_cl.frame_rp_repeats = 0;
}
