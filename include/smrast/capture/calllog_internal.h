#pragma once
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
#include <memory>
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


namespace smrast::capture {


static constexpr VkFormat kSmVkFormatA8Unorm = (VkFormat)1000470000;

enum class DirtyMode : uint8_t {
    AUTO = 0,
    WRITEWATCH = 1,
    SOFTDIRTY = 2,
    MEMCMP = 3,
    UFFD_WP = 4,
    TOUCHED = 5,
};

enum class SlabTrackMode : uint8_t {
    MEMCMP = 0,
    WRITEWATCH = 1,
    SOFTDIRTY = 2,
    UFFD_WP = 3,
    TOUCHED_RANGE = 4,
    READBACK_SKIP = 5,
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
    uint32_t ww_gran_pages = 1u;
    uint32_t ww_gran_override_pages = 0u;
    uint64_t vm_max_map_count = 65530ull;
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
        if (FILE* f = std::fopen("/proc/sys/vm/max_map_count", "r")) {
            unsigned long long mmc = 0ull;
            if (std::fscanf(f, "%llu", &mmc) == 1 && mmc > 0ull) {
                vm_max_map_count = static_cast<uint64_t>(mmc);
            }
            std::fclose(f);
        }
        ww_gran_pages = 1u; // default 4 KB per slab; giant slabs auto-scale + ENOMEM auto-escalates up to 256 KB
        if (const char* env_kb = std::getenv("SMRAST_CALLLOG_WW_GRAN_KB"); env_kb && *env_kb) {
            long kb = std::atol(env_kb);
            if (kb > 0) {
                size_t req = static_cast<size_t>(kb) * 1024u;
                if (req < size) req = size;
                if (req > 1048576u) req = 1048576u;
                size_t p2 = size;
                while ((p2 << 1u) <= req) p2 <<= 1u;
                ww_gran_override_pages = (size >= p2) ? 1u : static_cast<uint32_t>(p2 >> shift);
                ww_gran_pages = ww_gran_override_pages;
            }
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
static constexpr uint32_t kMaxWwSlabs = 2048u;

struct WwSlab {
    std::atomic<uint32_t> state{0u};          // 0 = free, 1 = active, 2 = retiring
    std::atomic<uint64_t> epoch{0u};          // monotonic ABA guard across slot reuse
    std::atomic<uint32_t> snap_lock{0u};      // 1 = submit snapshot in progress (writers spin -> 0 torn reads!)
    std::atomic<uintptr_t> snap_owner{0u};    // pthread_self() of snap_lock holder (async-signal-safe reentrancy guard)
    std::atomic<uint32_t> active_handlers{0u};// in-flight SIGSEGV handlers (quiesced before harvest/unregister)
    std::atomic<uintptr_t> lo{0};             // page-aligned start (atomic for race-free handler inspection)
    std::atomic<uintptr_t> hi{0};             // page-aligned end
    uint32_t num_pages = 0;
    std::atomic<uint32_t> gran_pages{1u};     // per-slab unprotect granularity (4KB default, ENOMEM auto-escalates -> 256KB)
    uint8_t* dirty_bytes = nullptr;           // 1 byte per OS page (pre-allocated at vkMapMemory)
    uint8_t* overflow_bytes = nullptr;        // 1 byte per OS page written ONLY by contended fallback (atomic swap-clear on harvest)
    uint32_t* dirty_list = nullptr;           // pre-allocated list of dirtied page indices
    std::atomic<uint32_t> dirty_cnt{0u};
    std::atomic<uint32_t> overflow{0u};       // full-slab scan (initial N04 baseline or rearm failure ONLY)
    std::atomic<uint32_t> bitmap_scan_needed{0u}; // targeted scan of overflow_bytes[] (zero full-slab storms!)
    std::atomic<uint64_t> fault_gen{0u};      // R3-03: monotonic seq_cst same-thread reentrant fault generation
    std::atomic<uint64_t> xthread_fault_gen{0u}; // cross-thread bounded-spin fallback generation
    std::atomic<uint64_t> fault_hits{0u};
    std::atomic<uint64_t> spin_fallbacks{0u}; // bounded-spin / reentrant fallbacks (0 deadlocks)
    std::atomic<uint32_t> disarmed{0u};       // 1 when parked in post-stop idle (0 SIGSEGV faults)
};


extern WwSlab g_ww_slabs[kMaxWwSlabs];
extern std::atomic<bool> g_ww_sig_installed;
extern struct sigaction g_prev_sigsegv;

struct MappedRegion;
void ww_unregister_slab(int slot);
void ww_release_shadow(MappedRegion& r, bool do_munmap);
void uffd_wp_unregister_slab(MappedRegion& r, bool do_munmap);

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
    bool mirror_only = false;    // GPU buffer write mirror: update g_cl.shadows without emitting BUF_DELTA
};

struct StreamCut {
    size_t stream_off = 0;
    VkDeviceMemory free_mem = VK_NULL_HANDLE;
    std::vector<RawDirtyEntry> dirty;
};

struct EncodeJob {
    bool is_init = false;
    uint32_t init_chunk_idx = 0;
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

inline Hash128 hash128(const void* data, size_t len) {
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
    bool is_cached = false;
    SlabTrackMode track_mode = SlabTrackMode::MEMCMP;
    int ww_slot = -1;
    uintptr_t page_lo = 0;
    uintptr_t page_hi = 0;
    size_t head_unaligned = 0; // bytes before page_lo
    size_t tail_off = 0;       // offset from host_ptr to tail after page_hi
    size_t tail_unaligned = 0; // bytes after page_hi
    bool sd_dirty_ever = true; // initial scan flag for softdirty
    bool uffd_initial_done = false; // submit-thread owned initial baseline flag (never races async encoder shadows)
    bool uffd_may_gpu_write = false; // true if STORAGE_BUFFER bound to slab (enables byte-selective writeback)
    uint32_t uffd_cold_streak = 0u;  // consecutive zero-dirty UFFD harvests before parking to 5ns shadowed WW
    std::vector<uint8_t> uffd_submit_shadow; // submit-thread owned shadow for byte-selective writeback (UFFD_WP)
    std::vector<uint8_t> wb_initialized;     // per-page first-writeback tracker (0 = untouched/needs full-page wb when !may_gpu_write)
    // Adaptive Hot-Page WriteWatch state (owned exclusively under g_cl.mtx; never touched by SIGSEGV handler)
    uint8_t* ww_hot_shadow = nullptr;        // MAP_PRIVATE|MAP_ANONYMOUS demand-paged per-page snapshot shadow
    size_t ww_hot_shadow_len = 0;
    std::vector<uint8_t> ww_hot_ttl;         // per-page TTL in frames (0 = cold PROT_READ, 1..s_hot_frames = hot RW)
    std::vector<uint32_t> ww_hot_pages;      // compact active list of currently hot page indices
    uint64_t ww_last_decay_frame = ~0ull;    // g_cl.present_frames when SLRU TTL last decayed (1x/frame cooling)
    uint32_t ww_harvest_seq = 0u;            // fallback harvest tick when present_frames == 0 (unit tests)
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
        enabled = false; all = false; every = 0; ranges.clear();
        if (!s || !*s) return;
        if (strcmp(s, "0") == 0 || strcasecmp(s, "off") == 0 ||
            strcasecmp(s, "false") == 0 || strcasecmp(s, "none") == 0) {
            return;
        }
        if (strcasecmp(s, "all") == 0) { enabled = true; all = true; return; }
        if (strncmp(s, "every:", 6) == 0) { enabled = true; every = (uint64_t)std::max(1, atoi(s + 6)); return; }
        const char* p = s;
        while (*p) {
            while (*p == ',' || *p == ' ') ++p;
            if (!*p) break;
            char* endp = nullptr;
            uint64_t a = strtoull(p, &endp, 10);
            if (!endp || endp == p) break;
            uint64_t b = a;
            if (*endp == '-') {
                char* endp2 = nullptr;
                b = strtoull(endp + 1, &endp2, 10);
                if (endp2 && endp2 > endp + 1) endp = endp2;
            }
            if (b < a) std::swap(a, b);
            ranges.push_back({a, b});
            p = endp;
        }
        enabled = !ranges.empty();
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

struct MidSessionHook {
    void (*on_obj_create)(uint8_t snap_kind, uint64_t obj_id, uint8_t op,
                          const uint8_t* payload, size_t len,
                          const uint8_t* dep_kinds, const uint64_t* dep_ids, size_t dep_cnt) = nullptr;
    void (*on_obj_attach)(uint8_t snap_kind, uint64_t obj_id, uint8_t op,
                          const uint8_t* payload, size_t len,
                          const uint8_t* dep_kinds, const uint64_t* dep_ids, size_t dep_cnt) = nullptr;
    void (*on_obj_destroy)(uint8_t snap_kind, uint64_t obj_id, uint8_t destroy_op,
                           const uint8_t* destroy_payload, size_t destroy_len) = nullptr;
    void (*on_ds_clear)(uint64_t ds_id) = nullptr;
    void (*on_ds_write)(uint64_t ds_id, uint32_t binding, uint32_t elem,
                        uint8_t slot_kind, uint32_t desc_type,
                        uint64_t id0, uint64_t id1, uint64_t id2) = nullptr;
    void (*on_ds_copy)(uint64_t src_ds, uint32_t sb, uint32_t sae,
                       uint64_t dst_ds, uint32_t db, uint32_t dae, uint32_t count) = nullptr;
    void (*on_ds_update_batch)(uint32_t write_cnt, const VkWriteDescriptorSet* writes,
                               uint32_t copy_cnt, const VkCopyDescriptorSet* copies) = nullptr;
    void (*on_sparse_bind)(uint32_t bind_info_cnt, const VkBindSparseInfo* infos) = nullptr;
    void (*on_spv_cache)(uint64_t h0, uint64_t h1, const void* code, size_t code_bytes) = nullptr;
    bool (*on_take_snapshot)(const std::string& snap_path, std::string* err_out) = nullptr;
};

// Mirror of smrast::replay::SnapObjKind values (kept decoupled from replay headers for libsmrast_capture.a)
enum MidSnapObjKind : uint8_t {
    MID_SNAP_QUEUE          = 0,
    MID_SNAP_SEMAPHORE      = 1,
    MID_SNAP_BUFFER         = 2,
    MID_SNAP_IMAGE          = 3,
    MID_SNAP_MEMORY         = 4,
    MID_SNAP_SAMPLER        = 5,
    MID_SNAP_IMAGE_VIEW     = 6,
    MID_SNAP_BUFFER_VIEW    = 7,
    MID_SNAP_SHADER_MODULE  = 8,
    MID_SNAP_DSL            = 9,
    MID_SNAP_PIPE_LAYOUT    = 10,
    MID_SNAP_RENDER_PASS    = 11,
    MID_SNAP_FRAMEBUFFER    = 12,
    MID_SNAP_PIPELINE       = 13,
    MID_SNAP_QUERY_POOL     = 14,
    MID_SNAP_ACCEL_STRUCT   = 15,
    MID_SNAP_MICROMAP       = 16,
    MID_SNAP_DESCRIPTOR_SET = 17,
};

struct CallLogState {
    std::mutex mtx;
    std::atomic<uint8_t> session_state{static_cast<uint8_t>(SmCaptureSessionState::Uninitialized)};
    bool inited = false;
    bool recording = false; // armed via SMRAST_CALLLOG_AUTO=1 or <dir>/calllog.req ("start"/"stop")
    std::string base_dir; // immutable SMRAST_CALLLOG_DIR (always polled for calllog.req & calllog.snap)
    std::string dir;      // active clip output directory (rotates per start in snapshot mode)
    std::string pool_dir;
    std::string live_dir;
    LiveDumpRule live_dump;
    uint32_t gop_interval = 300;
    DirtyMode dirty_mode = DirtyMode::AUTO;
    bool fastcdc_enabled = true;
    bool async_diff = true; // Stage-1 async dirty-page diff/XOR/FastCDC worker (0ms diff on game thread!)
    bool dedup_ds = true;   // Stage-1 background CopyDS/UpdateDS deduplication (0ns overhead on game thread!)
    bool skip_readback_enabled = true; // Route A: skip WriteWatch/mprotect on pure HOST_CACHED READBACK slabs
    std::mutex ds_pending_mtx;
    std::vector<uint8_t> ds_pending_buf;
    SmDescStateTracker ds_tracker; // Solely owned by Stage-1 encoder_loop() (no lock needed)
    int clear_refs_fd = -1;
    int pagemap_fd = -1;
    int uffd_fd = -1;
    bool uffd_wp_ready = false;
    uint64_t uffd_slabs_created = 0;
    uint64_t uffd_scans = 0;
    uint64_t uffd_dirty_pages = 0;
    bool profile_dirty = false;
    uint64_t dp_frames = 0;
    uint64_t dp_uffd_scan_ns = 0, dp_uffd_copy_ns = 0, dp_uffd_wb_ns = 0, dp_uffd_pages = 0, dp_uffd_bytes = 0;
    uint64_t dp_ww_mprot_ns = 0, dp_ww_copy_ns = 0, dp_ww_wb_ns = 0, dp_ww_pages = 0, dp_ww_bytes = 0, dp_ww_mprot_calls = 0;
    uint64_t dp_touched_ns = 0, dp_touched_bytes = 0;
    uint64_t dp_memcmp_ns = 0, dp_memcmp_bytes = 0;
    uint64_t dp_prev_ww_faults = 0;
    bool touched_mode_enabled = false;
    bool has_real_bda_shader = false;
    uint64_t touched_slabs_active = 0;
    uint64_t touched_slabs_created = 0;
    uint64_t touched_slabs_upgraded = 0;
    uint64_t touched_submits = 0;
    uint64_t touched_scan_bytes = 0;
    uint32_t hv_img_count = 0;
    std::atomic<uint32_t> hv_img_count_atomic{0};
    std::atomic<uint32_t> shadowed_slab_count{0};
    std::atomic<bool> ds_tracked_any{false};
    std::atomic<uint32_t> e_inflight_enq{0};
    std::atomic<uint32_t> w_inflight_enq{0};
    std::vector<uint64_t> pagemap_scratch;
    std::vector<uint32_t> ww_pages_scratch;
    ZstdApi zstd;

    // Global object creation & pre-capture init log (streamed to <dir>/init.smcl.zst + init_pNNNN.smcl.zst)
    std::vector<uint8_t> init_stream;
    std::vector<StreamCut> init_cuts;
    DirtyArena init_arena;
    bool init_dirty = false;
    uint32_t init_chunk_seq = 0;
    size_t init_flush_bytes = 32ull * 1024ull * 1024ull; // SMRAST_CALLLOG_INIT_FLUSH_MB (default 32 MB)
    bool post_stop_idle = false;    // true after stop when present_frames > 0 (protects completed trace, 0 idle growth)
    bool ww_idle_disarmed = false;  // true while WRITEWATCH slabs are mprotect(RW) parked in post_stop_idle
    bool snapshot_mode = false;     // SMRAST_CALLLOG_SNAPSHOT_MODE=1: zero-idle-overhead SMSN01 mid-session snapshot + multi-clip
    bool snapshot_auto_pending = false; // SMRAST_CALLLOG_AUTO=1 + SNAPSHOT_MODE=1: auto-start clip_0001 on first Present
    uint32_t clip_seq = 0u;
    std::string app_info_json;
    std::vector<uint8_t> snap_scratch_stream;
    MidSessionHook mid_snap_hook{};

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
    struct DslDynBinding {
        uint32_t binding = 0u;
        uint32_t count = 0u;
        uint32_t dyn_base = 0u; // cumulative starting index in pDynamicOffsets
    };
    struct DslDynLayout {
        std::vector<DslDynBinding> bindings; // sorted ascending by binding
        uint32_t total_dyn = 0u;
    };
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
    struct CbBufWrite {
        uint8_t kind = 0u; // 0=COPY_BUF, 1=UPD_BUF, 2=FILL_BUF
        VkBuffer src = VK_NULL_HANDLE;
        VkBuffer dst = VK_NULL_HANDLE;
        VkDeviceSize src_off = 0;
        VkDeviceSize dst_off = 0;
        VkDeviceSize size = 0;
        uint32_t fill_val = 0;
        std::vector<uint8_t> data;
    };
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
        std::vector<CbBufWrite> dst_buf_writes;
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
    std::unordered_set<VkBuffer> hv_bufs;
    std::unordered_map<VkDeviceMemory, VkBufferUsageFlags> mem_usage;
    std::unordered_map<VkDeviceMemory, std::vector<std::pair<VkDeviceSize, VkDeviceSize>>> mem_active_ranges;
    std::unordered_map<VkDeviceMemory, std::vector<std::pair<VkDeviceSize, VkDeviceSize>>> mem_bda_ranges;
    std::unordered_map<VkDeviceMemory, bool> mem_has_any_bind;
    std::unordered_set<VkDeviceMemory> mem_has_image;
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
    std::unordered_map<VkDescriptorSet, std::unordered_map<uint64_t, DsBufEntry>> ds_bufs;
    std::unordered_map<VkDescriptorSet, std::unordered_map<uint64_t, VkImageView>> ds_imgs;
    std::unordered_map<VkDescriptorSetLayout, std::shared_ptr<const DslDynLayout>> dsl_dyn_layouts;
    std::unordered_map<VkDescriptorSet, std::shared_ptr<const DslDynLayout>> ds_dyn_layouts;
    std::unordered_map<VkDescriptorPool, std::unordered_set<VkDescriptorSet>> pool_ds_sets;
    std::unordered_map<VkDescriptorSet, VkDescriptorPool> ds_to_pool;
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
            if (!snapshot_mode && !post_stop_idle && init_dirty && (!init_stream.empty() || !init_cuts.empty()) && !dir.empty()) {
                EncodeJob ij;
                ij.is_init = true;
                ij.init_chunk_idx = init_chunk_seq++;
                if (ij.init_chunk_idx == 0u) {
                    ij.path = dir + "/init.smcl" + (zstd.ready() ? ".zst" : "");
                } else {
                    char ibuf[512];
                    snprintf(ibuf, sizeof(ibuf), "%s/init_p%04u.smcl%s",
                             dir.c_str(), ij.init_chunk_idx, zstd.ready() ? ".zst" : "");
                    ij.path = ibuf;
                }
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

extern CallLogState g_cl;
extern bool g_cl_standalone_layer;

inline void append_u8(std::vector<uint8_t>& v, uint8_t x) { v.push_back(x); }
inline void append_u32(std::vector<uint8_t>& v, uint32_t x) {
    size_t n = v.size(); v.resize(n + 4); std::memcpy(v.data() + n, &x, 4);
}
inline void append_i32(std::vector<uint8_t>& v, int32_t x) {
    size_t n = v.size(); v.resize(n + 4); std::memcpy(v.data() + n, &x, 4);
}
inline void append_u64(std::vector<uint8_t>& v, uint64_t x) {
    size_t n = v.size(); v.resize(n + 8); std::memcpy(v.data() + n, &x, 8);
}
inline void append_bytes(std::vector<uint8_t>& v, const void* p, size_t n) {
    if (!n) return;
    size_t old = v.size(); v.resize(old + n); std::memcpy(v.data() + old, p, n);
}
inline void append_str(std::vector<uint8_t>& v, const char* s) {
    uint32_t len = s ? (uint32_t)strlen(s) : 0u;
    append_u32(v, len);
    if (len) append_bytes(v, s, len);
}

inline std::vector<uint8_t>& active_sink_locked(void* cb_key = nullptr) {
    return (g_cl.in_rp_block && (!cb_key || g_cl.rp_owner == cb_key)) ? g_cl.active_rp_buf : g_cl.cur_stream;
}

inline void flush_ds_pending_locked() {
    std::lock_guard<std::mutex> dlk(g_cl.ds_pending_mtx);
    if (g_cl.ds_pending_buf.empty()) return;
    if (g_cl.snapshot_mode && !g_cl.recording) {
        g_cl.ds_pending_buf.clear();
        return;
    }
    if (!g_cl.recording) g_cl.init_dirty = true;
    auto& dst = g_cl.recording ? g_cl.cur_stream : g_cl.init_stream;
    const size_t old_sz = dst.size();
    const size_t add_sz = g_cl.ds_pending_buf.size();
    if (dst.capacity() < old_sz + add_sz) {
        dst.reserve(std::max(dst.capacity() * 2u, old_sz + add_sz));
    }
    dst.resize(old_sz + add_sz);
    std::memcpy(dst.data() + old_sz, g_cl.ds_pending_buf.data(), add_sz);
    g_cl.ds_pending_buf.clear();
}

inline std::vector<uint8_t>& obj_sink_locked() {
    if (g_cl.snapshot_mode && !g_cl.recording) {
        g_cl.snap_scratch_stream.clear();
        return g_cl.snap_scratch_stream;
    }
    flush_ds_pending_locked();
    if (!g_cl.recording) g_cl.init_dirty = true;
    return g_cl.recording ? g_cl.cur_stream : g_cl.init_stream;
}

inline void mid_snap_notify_create_locked(uint8_t kind, uint64_t obj_id,
                                          const std::vector<uint8_t>& dst, size_t op_off,
                                          const uint8_t* dep_kinds = nullptr,
                                          const uint64_t* dep_ids = nullptr,
                                          size_t dep_cnt = 0u) {
    if (g_cl.snapshot_mode && g_cl.mid_snap_hook.on_obj_create && dst.size() > op_off) {
        g_cl.mid_snap_hook.on_obj_create(kind, obj_id, dst[op_off],
                                         dst.data() + op_off + 1u, dst.size() - op_off - 1u,
                                         dep_kinds, dep_ids, dep_cnt);
    }
}

inline void mid_snap_notify_attach_locked(uint8_t kind, uint64_t obj_id,
                                          const std::vector<uint8_t>& dst, size_t op_off,
                                          const uint8_t* dep_kinds = nullptr,
                                          const uint64_t* dep_ids = nullptr,
                                          size_t dep_cnt = 0u) {
    if (g_cl.snapshot_mode && g_cl.mid_snap_hook.on_obj_attach && dst.size() > op_off) {
        g_cl.mid_snap_hook.on_obj_attach(kind, obj_id, dst[op_off],
                                         dst.data() + op_off + 1u, dst.size() - op_off - 1u,
                                         dep_kinds, dep_ids, dep_cnt);
    }
}

inline void mid_snap_notify_destroy_locked(uint8_t kind, uint64_t obj_id,
                                           const std::vector<uint8_t>& dst, size_t op_off) {
    if (g_cl.snapshot_mode && g_cl.mid_snap_hook.on_obj_destroy && dst.size() > op_off) {
        g_cl.mid_snap_hook.on_obj_destroy(kind, obj_id, dst[op_off],
                                          dst.data() + op_off + 1u, dst.size() - op_off - 1u);
    }
}

// Returns true ONLY if the SPIR-V module can actually dereference a 64-bit BDA address
// (OpTypePointer/OpTypeForwardPointer with StorageClass PhysicalStorageBuffer=5349,
// OpConvertUToPtr=120, or RayQueryKHR=4472/RayTracingKHR=4479).
// Note: DXVK 2.6+ emits boilerplate OpCapability PhysicalStorageBufferAddresses (5347) and
// OpMemoryModel PhysicalStorageBuffer64 on ~99.5% of DX11 shaders that bind all buffers via
// standard DescriptorSet Uniform/StorageBuffer with ZERO PhysicalStorageBuffer pointers.
inline bool spirv_uses_physical_storage_buffer(const void* code, size_t byte_len) {
    if (!code || byte_len < 20) return false;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(code);
    if (w[0] != 0x07230203u) return false;
    size_t n = byte_len / 4u;
    size_t i = 5u;
    while (i < n) {
        uint32_t wc = w[i] >> 16;
        uint32_t op = w[i] & 0xFFFFu;
        if (wc == 0 || i + wc > n) break;
        if (op == 32u /* OpTypePointer */ && wc >= 4u && w[i + 2] == 5349u) return true;
        if (op == 39u /* OpTypeForwardPointer */ && wc >= 3u && w[i + 2] == 5349u) return true;
        if (op == 120u /* OpConvertUToPtr */) return true;
        if (op == 17u /* OpCapability */ && wc >= 2u && (w[i + 1] == 4472u || w[i + 1] == 4479u)) return true;
        i += wc;
    }
    return false;
}

inline uint64_t pool_ext_tag(const char* ext) {
    uint64_t ek = 0x517CC1B727220A95ull;
    if (ext) {
        for (const char* p = ext; *p; ++p) ek = (ek * 1315423911ull) ^ static_cast<uint8_t>(*p);
    }
    return ek;
}

inline CallLogState::PoolBlobKey pool_seen_key(const Hash128& h, size_t raw_len, const char* ext) {
    return CallLogState::PoolBlobKey{h.h0, h.h1, static_cast<uint64_t>(raw_len), pool_ext_tag(ext)};
}

inline bool pool_has_key(const CallLogState::PoolBlobKey& key) {
    std::lock_guard<std::mutex> lk(g_cl.pool_seen_mtx);
    auto it = g_cl.pool_seen.find(key);
    return it != g_cl.pool_seen.end() && it->second != CallLogState::PoolEntryState::Failed;
}


// Cross-TU functions in dirty_backends.cpp
bool ww_ensure_sig_installed();
bool ww_hot_enabled_default();
bool ww_shadow_enabled_for_mode_locked();
int ww_register_slab(uintptr_t page_lo, uintptr_t page_hi, bool force_armed = false, bool init_overflow = true);
void ww_unregister_slab(int slot);
void ww_release_shadow(MappedRegion& r, bool do_munmap);
void flush_single_shadow_writeback_locked(MappedRegion& r, bool rearm);
void flush_shadow_writebacks_idle_locked();
void flush_shadow_writebacks_for_ranges_locked(uint32_t range_cnt, const VkMappedMemoryRange* ranges);
bool vma_supports_softdirty(uintptr_t addr);
bool uffd_wp_probe_init();
void uffd_wp_unregister_slab(MappedRegion& r, bool do_munmap);
void emit_dirty_span_locked(VkDeviceMemory mem, VkDeviceSize base_off,
                            const uint8_t* cur, uint8_t* prev, size_t len,
                            std::vector<uint8_t>& sink);
void diff_raw_dirty_entry_async(const RawDirtyEntry& e, const DirtyArena& arena,
                                std::vector<uint8_t>& sink, uint64_t& delta_counter);
void scan_single_mapped_locked(VkDeviceMemory mem, MappedRegion& r,
                               std::vector<uint8_t>& sink, bool is_unmap = false);
void scan_mapped_ranges_locked(VkDeviceMemory mem, const MappedRegion& r,
                               const std::vector<std::pair<VkDeviceSize, VkDeviceSize>>& ranges,
                               std::vector<uint8_t>& sink);
void harvest_softdirty_all_locked(std::vector<uint8_t>& sink);
void harvest_all_hw_dirty_locked(std::vector<uint8_t>& sink);
void mirror_gpu_buf_writes_locked(void* const* cb_keys, uint32_t cb_cnt, std::vector<uint8_t>& sink);

// Cross-TU functions in frame_encoder.cpp
bool write_file_atomic_checked(const std::string& path, const void* data, size_t len);
Hash128 store_pool_blob_prehashed(const void* data, size_t len, const char* ext, const Hash128& h);
Hash128 store_pool_blob_locked(const void* data, size_t len, const char* ext);
void pool_writer_loop();
void dedup_copy_ds_in_pkt(std::vector<uint8_t>& pkt, size_t body_off, SmDescStateTracker& tracker);
void encoder_loop();
void writer_loop();
void enqueue_init_flush_locked();
void maybe_auto_flush_init_locked(bool half_threshold = false);
void ww_set_idle_disarmed_locked(bool disarm, bool zero_overflow = false);
void drain_writer();

inline Hash128 store_spv_blob_locked(const void* code, size_t code_bytes) {
    if (g_cl.snapshot_mode && !g_cl.recording && g_cl.mid_snap_hook.on_spv_cache) {
        Hash128 h = hash128(code, code_bytes);
        if (!pool_has_key(pool_seen_key(h, code_bytes, "spv"))) {
            g_cl.mid_snap_hook.on_spv_cache(h.h0, h.h1, code, code_bytes);
        }
        return h;
    }
    return store_pool_blob_locked(code, code_bytes, "spv");
}

} // namespace smrast::capture

// Cross-TU internal helpers shared by src/capture/calllog_{state,resources,submit}.cpp
inline constexpr VkBufferUsageFlags kTouchedDenyUsage =
    0u
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
    | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
    | VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR
#endif
    ;
VkDeviceSize cl_vk_format_copy_bytes(VkFormat fmt, uint32_t rw, uint32_t rh, uint32_t depth, uint32_t layers);
bool upgrade_touched_slab_to_ww_locked(VkDeviceMemory mem);
void activate_real_bda_locked();
bool serialize_bind_sparse_locked(std::vector<uint8_t>& dst, uint32_t bind_info_cnt, const VkBindSparseInfo* infos);
bool is_pure_readback_usage(VkBufferUsageFlags u);
bool buf_is_hv_locked(VkBuffer buf);
bool iview_is_hv_locked(VkImageView iv);
