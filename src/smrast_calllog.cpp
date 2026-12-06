#include "smrast_internal.h"
#include "smrast_calllog.h"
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
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>

bool g_sm_calllog_enabled = false;

namespace {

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

struct WriteJob {
    bool is_init = false;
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
    uint8_t* host_ptr = nullptr;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
};

struct ShadowMem {
    std::vector<uint8_t> data;
    bool initialized = false;
};

struct RpBlock {
    uint64_t hash = 0;
};

struct CallLogState {
    std::mutex mtx;
    bool inited = false;
    bool recording = false; // armed via SMRAST_CALLLOG_AUTO=1 or <dir>/calllog.req ("start"/"stop")
    std::string dir;
    std::string pool_dir;
    uint32_t gop_interval = 300;
    ZstdApi zstd;

    // Global object creation log (persisted to <dir>/init.smcl.zst)
    std::vector<uint8_t> init_stream;
    bool init_dirty = false;

    // Global deduplicated resource pool index
    std::unordered_set<uint64_t> pool_seen;
    uint64_t pool_hits = 0;
    uint64_t pool_misses = 0;
    uint64_t pool_raw_bytes = 0;
    uint64_t pool_disk_bytes = 0;

    // Mapped HOST_VISIBLE memory regions + persistent shadows across map/unmap
    struct BufBinding { VkDeviceMemory mem; VkDeviceSize off; VkDeviceSize size; VkBufferUsageFlags usage; };
    struct DsBufEntry { VkBuffer buf; VkDeviceSize off; VkDeviceSize range; bool is_dyn; };
    struct CbBufSlice { VkBuffer buf; VkDeviceSize off; VkDeviceSize size; bool bounded; };
    struct CbImgCopy { VkBuffer src; VkImage dst; VkBufferImageCopy reg; };
    struct ImgInfo { VkFormat fmt; uint32_t w, h, d, mips, layers; };
    struct ImgBinding { VkDeviceMemory mem; VkDeviceSize off; VkDeviceSize size; };
    struct CbScanMeta {
        bool has_gpu_work = false;
        std::vector<CbBufSlice> slices;
        std::vector<CbBufSlice> copy_buf_slices;
        std::vector<CbImgCopy> copy_img_slices;
        std::vector<VkBufferView> bv_binds;
        std::vector<VkImageView> iv_binds;
        std::vector<VkImage> img_binds;
        std::vector<std::pair<VkDescriptorSet, std::vector<uint32_t>>> ds_binds;
    };
    struct BViewSlice { VkBuffer buf; VkDeviceSize off; VkDeviceSize range; };
    std::unordered_map<VkDeviceMemory, VkDeviceSize> alloc_sizes;
    std::unordered_map<VkDeviceMemory, VkBufferUsageFlags> mem_usage;
    std::unordered_map<VkDeviceMemory, std::vector<std::pair<VkDeviceSize, VkDeviceSize>>> mem_active_ranges;
    std::unordered_map<VkDeviceMemory, std::vector<std::pair<VkDeviceSize, VkDeviceSize>>> mem_bda_ranges;
    std::unordered_map<VkDeviceMemory, bool> mem_has_any_bind;
    std::unordered_map<VkBuffer, VkBufferUsageFlags> buf_app_usage;
    std::unordered_map<VkBuffer, BufBinding> buf_bindings;
    std::unordered_map<VkImage, VkFormat> img_formats;
    std::unordered_map<VkImage, ImgInfo> img_infos;
    std::unordered_map<VkImage, ImgBinding> img_bindings;
    std::unordered_map<VkImageView, VkImage> iview_imgs;
    std::unordered_map<VkBufferView, BViewSlice> bview_slices;
    std::unordered_map<VkDescriptorSet, std::unordered_map<uint64_t, DsBufEntry>> ds_bufs;
    std::unordered_map<VkDescriptorSet, std::unordered_map<uint64_t, VkImageView>> ds_imgs;
    std::unordered_map<VkDeviceMemory, MappedRegion> mapped;
    std::unordered_map<VkDeviceMemory, ShadowMem> shadows;

    // Recorded SmSecCmd serialized blobs per SmCommandBuffer* (for 100% offline replay)
    std::unordered_map<SmCommandBuffer*, std::vector<uint8_t>> cb_blobs;
    std::unordered_map<SmCommandBuffer*, CbScanMeta> cb_meta;

    // Active frame command stream (split by RP blocks for inter-frame deduplication)
    std::vector<uint8_t> cur_stream;
    std::vector<RpBlock> cur_rp_blocks;
    std::vector<uint8_t> active_rp_buf;
    bool in_rp_block = false;
    std::unordered_set<uint64_t> prev_frame_rp_hashes;

    // Per-frame telemetry
    uint64_t frame_buf_delta_bytes = 0;
    uint64_t frame_scan_us = 0;
    uint32_t frame_draws = 0;
    uint32_t frame_dispatches = 0;
    uint32_t frame_rp_repeats = 0;
    FILE* index_f = nullptr;

    // Async background zstd compression + disk writer
    std::mutex w_mtx;
    std::condition_variable w_cv;
    std::condition_variable w_drain_cv;
    std::deque<WriteJob> w_queue;
    bool w_stop = false;
    bool w_busy = false;
    bool w_started = false;
    std::thread w_thread;

    ~CallLogState() {
        g_sm_calllog_enabled = false;
        if (w_started) {
            if (init_dirty && !init_stream.empty() && !dir.empty()) {
                WriteJob ij;
                ij.is_init = true;
                ij.path = dir + "/init.smcl" + (zstd.ready() ? ".zst" : "");
                ij.pkt.reserve(init_stream.size() + 16);
                uint64_t magic = 0x003230494C434D53ull; // "SMCLI02\0"
                uint32_t ver = 2u;
                uint32_t pad = 0u;
                size_t old = ij.pkt.size(); ij.pkt.resize(old + 16);
                std::memcpy(ij.pkt.data() + old, &magic, 8);
                std::memcpy(ij.pkt.data() + old + 8, &ver, 4);
                std::memcpy(ij.pkt.data() + old + 12, &pad, 4);
                old = ij.pkt.size(); ij.pkt.resize(old + init_stream.size());
                std::memcpy(ij.pkt.data() + old, init_stream.data(), init_stream.size());
                {
                    std::lock_guard<std::mutex> lk(w_mtx);
                    w_queue.push_back(std::move(ij));
                }
                init_dirty = false;
            }
            {
                std::lock_guard<std::mutex> lk(w_mtx);
                w_stop = true;
            }
            w_cv.notify_all();
            if (w_thread.joinable()) w_thread.join();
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

static std::vector<uint8_t>& active_sink_locked() {
    return g_cl.in_rp_block ? g_cl.active_rp_buf : g_cl.cur_stream;
}

static Hash128 store_pool_blob_locked(const void* data, size_t len, const char* ext) {
    Hash128 h = hash128(data, len);
    uint64_t key = h.h0 ^ (h.h1 * 0x9E3779B97F4A7C15ull);
    g_cl.pool_raw_bytes += len;
    if (g_cl.pool_seen.count(key)) {
        g_cl.pool_hits++;
        return h;
    }
    g_cl.pool_seen.insert(key);
    g_cl.pool_misses++;

    bool do_zstd = (g_cl.zstd.ready() && len > 64);
    char path[512];
    snprintf(path, sizeof(path), "%s/%016llx%016llx.%s%s",
             g_cl.pool_dir.c_str(), (unsigned long long)h.h0, (unsigned long long)h.h1,
             ext ? ext : "bin", do_zstd ? ".zst" : "");
    if (access(path, F_OK) == 0) {
        g_cl.pool_hits++;
        return h;
    }
    FILE* f = fopen(path, "wb");
    if (!f) return h;
    if (do_zstd) {
        size_t bound = g_cl.zstd.bound(len);
        std::vector<uint8_t> comp(bound);
        size_t csz = g_cl.zstd.compress(comp.data(), bound, data, len, g_cl.zstd.level);
        if (!g_cl.zstd.is_err(csz)) {
            fwrite(comp.data(), 1, csz, f);
            g_cl.pool_disk_bytes += csz;
            fclose(f);
            return h;
        }
    }
    fwrite(data, 1, len, f);
    g_cl.pool_disk_bytes += len;
    fclose(f);
    return h;
}

static void scan_mapped_ranges_locked(VkDeviceMemory mem, const MappedRegion& r,
                                      const std::vector<std::pair<size_t, size_t>>& scan_ranges,
                                      std::vector<uint8_t>& sink) {
    constexpr size_t kChunk = 64u;
    constexpr size_t kPage = 4096u;
    if (!r.host_ptr || r.size == 0 || scan_ranges.empty()) return;
    auto& sh = g_cl.shadows[mem];
    VkDeviceSize need_sz = r.offset + r.size;
    if (!sh.initialized || sh.data.size() < need_sz) {
        sh.data.resize((size_t)need_sz, 0u);
        sh.initialized = true;
    }
    const uint8_t* src = r.host_ptr;
    uint8_t* dst = sh.data.data() + r.offset;
    for (const auto& rg : scan_ranges) {
        size_t pos = rg.first;
        const size_t end = rg.second;
        while (pos < end) {
            size_t page_rem = std::min(kPage, end - pos);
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
                size_t span_start = pos;
                pos += step;
                while (pos < end) {
                    size_t s2 = std::min(kChunk, end - pos);
                    if (std::memcmp(src + pos, dst + pos, s2) == 0) break;
                    pos += s2;
                }
                size_t span_len = pos - span_start;
                append_u8(sink, SMCL_OP_BUF_DELTA_XOR);
                append_u64(sink, (uint64_t)(uintptr_t)mem);
                append_u64(sink, r.offset + span_start);
                append_u32(sink, (uint32_t)span_len);
                size_t out_off = sink.size();
                sink.resize(out_off + span_len);
                uint8_t* xout = sink.data() + out_off;
                const uint8_t* sp = src + span_start;
                uint8_t* dp = dst + span_start;
                for (size_t k = 0; k < span_len; ++k) {
                    uint8_t nv = sp[k];
                    xout[k] = nv ^ dp[k];
                    dp[k] = nv;
                }
                g_cl.frame_buf_delta_bytes += span_len;
                if (pos > page_end) page_end = std::min(end, pos + kPage);
            }
        }
    }
}

static void scan_single_mapped_locked(VkDeviceMemory mem, const MappedRegion& r, std::vector<uint8_t>& sink) {
    if (!r.host_ptr || r.size == 0 || r.size > 256ull * 1024ull * 1024ull) return;
    // Skip pure transfer/staging memory allocations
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

static void capture_mapped_deltas_locked(std::vector<uint8_t>& sink) {
    for (auto& kv : g_cl.mapped) {
        scan_single_mapped_locked(kv.first, kv.second, sink);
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
            g_cl.w_busy = true;
        }
        uint64_t wt0 = cl_now_us();
        size_t disk_bytes = job.pkt.size();
        FILE* f = fopen(job.path.c_str(), "wb");
        if (f) {
            if (g_cl.zstd.ready()) {
                size_t bound = g_cl.zstd.bound(job.pkt.size());
                if (comp_buf.size() < bound) comp_buf.resize(bound);
                size_t csz = (cctx && g_cl.zstd.compress_cctx)
                    ? g_cl.zstd.compress_cctx(cctx, comp_buf.data(), bound, job.pkt.data(), job.pkt.size(), g_cl.zstd.level)
                    : g_cl.zstd.compress(comp_buf.data(), bound, job.pkt.data(), job.pkt.size(), g_cl.zstd.level);
                if (!g_cl.zstd.is_err(csz)) {
                    fwrite(comp_buf.data(), 1, csz, f);
                    disk_bytes = csz;
                } else {
                    fwrite(job.pkt.data(), 1, job.pkt.size(), f);
                }
            } else {
                fwrite(job.pkt.data(), 1, job.pkt.size(), f);
            }
            fclose(f);
        }
        uint64_t write_us = cl_now_us() - wt0;
        if (!job.is_init && g_cl.index_f) {
            fprintf(g_cl.index_f,
                    "{\"frame\":%llu,\"gop\":%d,\"raw_b\":%zu,\"disk_b\":%zu,\"delta_b\":%llu,\"draws\":%u,\"dispatches\":%u,\"rp_cnt\":%zu,\"rp_rep\":%u,\"scan_us\":%llu,\"present_us\":%llu,\"write_us\":%llu,\"pool_hits\":%llu,\"pool_misses\":%llu,\"pool_disk_b\":%llu}\n",
                    (unsigned long long)job.frame_id, (int)job.is_gop, job.pkt.size(), disk_bytes,
                    (unsigned long long)job.delta_b, job.draws, job.dispatches,
                    job.rp_cnt, job.rp_rep,
                    (unsigned long long)job.scan_us, (unsigned long long)job.present_us, (unsigned long long)write_us,
                    (unsigned long long)job.pool_hits, (unsigned long long)job.pool_misses,
                    (unsigned long long)job.pool_disk_b);
            if ((job.frame_id % 15u) == 0u) fflush(g_cl.index_f);
        }
        {
            std::lock_guard<std::mutex> lk(g_cl.w_mtx);
            g_cl.w_busy = false;
            if (g_cl.w_queue.empty()) g_cl.w_drain_cv.notify_all();
        }
    }
    if (cctx && g_cl.zstd.free_cctx) g_cl.zstd.free_cctx(cctx);
}

static void enqueue_init_flush_locked() {
    if (!g_cl.init_dirty || g_cl.init_stream.empty()) return;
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
    std::unique_lock<std::mutex> lk(g_cl.w_mtx);
    g_cl.w_drain_cv.wait(lk, [] { return g_cl.w_queue.empty() && !g_cl.w_busy; });
}

} // namespace

void sm_calllog_init_env() {
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (g_cl.inited) return;
    g_cl.inited = true;
    const char* d = getenv("SMRAST_CALLLOG_DIR");
    if (!d || !*d) return;
    g_cl.dir = d;
    mkdir(g_cl.dir.c_str(), 0755);
    const char* p = getenv("SMRAST_CALLLOG_POOL");
    g_cl.pool_dir = (p && *p) ? std::string(p) : (g_cl.dir + "/pool");
    mkdir(g_cl.pool_dir.c_str(), 0755);
    if (const char* g = getenv("SMRAST_CALLLOG_GOP"); g && *g) {
        int gv = atoi(g);
        if (gv > 0) g_cl.gop_interval = (uint32_t)gv;
    }
    if (const char* lv = getenv("SMRAST_CALLLOG_ZSTD_LEVEL"); lv && *lv) {
        int v = atoi(lv);
        if (v >= 1 && v <= 19) g_cl.zstd.level = v;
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
    g_cl.w_stop = false;
    g_cl.w_started = true;
    g_cl.w_thread = std::thread(writer_loop);
    g_sm_calllog_enabled = true;
    fprintf(stderr, "[SmCallLog] Enabled v2 dir=%s pool=%s zstd=%d(L%d,async=1) gop=%u recording=%d\n",
            g_cl.dir.c_str(), g_cl.pool_dir.c_str(), (int)g_cl.zstd.ready(), g_cl.zstd.level, g_cl.gop_interval, (int)g_cl.recording);
}

void sm_calllog_shutdown() {
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        enqueue_init_flush_locked();
        g_sm_calllog_enabled = false;
    }
    if (g_cl.w_started) {
        {
            std::lock_guard<std::mutex> lk(g_cl.w_mtx);
            g_cl.w_stop = true;
        }
        g_cl.w_cv.notify_all();
        if (g_cl.w_thread.joinable()) g_cl.w_thread.join();
        g_cl.w_started = false;
    }
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (g_cl.index_f) { fflush(g_cl.index_f); fclose(g_cl.index_f); g_cl.index_f = nullptr; }
}

bool sm_calllog_is_recording() {
    return g_sm_calllog_enabled && g_cl.recording;
}

// =============================================================================
// .smcl v2 Object Creation Hooks (persisted in <dir>/init.smcl.zst + <pool>)
// =============================================================================
void sm_calllog_on_alloc_memory(VkDeviceMemory mem, VkDeviceSize size, uint32_t mem_type_idx, uint32_t host_visible) {
    if (!g_sm_calllog_enabled || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.alloc_sizes[mem] = size;
    append_u8(g_cl.init_stream, SMCL_OP_ALLOC_MEM);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)mem);
    append_u64(g_cl.init_stream, size);
    append_u32(g_cl.init_stream, mem_type_idx);
    append_u32(g_cl.init_stream, host_visible);
    g_cl.init_dirty = true;
}

void sm_calllog_on_free_memory(VkDeviceMemory mem) {
    if (!g_sm_calllog_enabled || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.alloc_sizes.erase(mem);
    g_cl.mem_usage.erase(mem);
    g_cl.mem_active_ranges.erase(mem);
    g_cl.mem_bda_ranges.erase(mem);
    g_cl.mem_has_any_bind.erase(mem);
    g_cl.mapped.erase(mem);
    g_cl.shadows.erase(mem);
}

static VkDeviceSize cl_vk_format_copy_bytes(VkFormat fmt, uint32_t rw, uint32_t rh, uint32_t depth, uint32_t layers) {
    uint64_t d = std::max(1u, depth), l = std::max(1u, layers);
    // Block-compressed 4x4 formats (BC1-BC7)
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
        case VK_FORMAT_R8_SRGB: case VK_FORMAT_S8_UINT:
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

void sm_calllog_on_create_buffer(VkBuffer buf, const VkBufferCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !buf || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.buf_app_usage[buf] = ci->usage;
    append_u8(g_cl.init_stream, SMCL_OP_CREATE_BUFFER);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)buf);
    append_u64(g_cl.init_stream, ci->size);
    append_u32(g_cl.init_stream, (uint32_t)ci->usage);
    append_u32(g_cl.init_stream, (uint32_t)ci->sharingMode);
    g_cl.init_dirty = true;
}

void sm_calllog_on_bind_buffer_mem(VkBuffer buf, VkDeviceMemory mem, VkBufferUsageFlags usage, VkDeviceSize offset, VkDeviceSize size) {
    if (!g_sm_calllog_enabled || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    // CRITICAL: use the APP's requested usage (before SmRast-VK adds internal STORAGE|BDA flags)!
    VkBufferUsageFlags app_u = usage;
    if (buf) {
        auto ait = g_cl.buf_app_usage.find(buf);
        if (ait != g_cl.buf_app_usage.end()) app_u = ait->second;
    }
    g_cl.mem_usage[mem] |= app_u;
    g_cl.mem_has_any_bind[mem] = true;
    bool pure_staging = (app_u != 0 && (app_u & ~(VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) == 0);
    if (!pure_staging && size > 0) {
        g_cl.mem_active_ranges[mem].push_back({offset, offset + size});
    }
    if (buf) {
        g_cl.buf_bindings[buf] = {mem, offset, size, app_u};
        append_u8(g_cl.init_stream, SMCL_OP_BIND_BUF_MEM);
        append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)buf);
        append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)mem);
        append_u64(g_cl.init_stream, offset);
        g_cl.init_dirty = true;
    }
}

void sm_calllog_on_get_bda(VkBuffer buf) {
    if (!g_sm_calllog_enabled || !buf) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto bit = g_cl.buf_bindings.find(buf);
    if (bit != g_cl.buf_bindings.end() && bit->second.size > 0) {
        g_cl.mem_bda_ranges[bit->second.mem].push_back({bit->second.off, bit->second.off + bit->second.size});
    }
}

void sm_calllog_on_create_image(VkImage img, const VkImageCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !img || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.img_formats[img] = ci->format;
    g_cl.img_infos[img] = {ci->format, ci->extent.width, ci->extent.height, ci->extent.depth, ci->mipLevels, ci->arrayLayers};
    append_u8(g_cl.init_stream, SMCL_OP_CREATE_IMAGE);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)img);
    append_u32(g_cl.init_stream, (uint32_t)ci->imageType);
    append_u32(g_cl.init_stream, (uint32_t)ci->format);
    append_u32(g_cl.init_stream, ci->extent.width);
    append_u32(g_cl.init_stream, ci->extent.height);
    append_u32(g_cl.init_stream, ci->extent.depth);
    append_u32(g_cl.init_stream, ci->mipLevels);
    append_u32(g_cl.init_stream, ci->arrayLayers);
    append_u32(g_cl.init_stream, (uint32_t)ci->samples);
    append_u32(g_cl.init_stream, (uint32_t)ci->tiling);
    append_u32(g_cl.init_stream, (uint32_t)ci->usage);
    append_u32(g_cl.init_stream, (uint32_t)ci->flags);
    g_cl.init_dirty = true;
}

void sm_calllog_on_bind_image_mem(VkImage img, VkDeviceMemory mem, VkDeviceSize offset) {
    if (!g_sm_calllog_enabled || !img || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    VkDeviceSize est = 4ull * 1024ull * 1024ull;
    auto iit = g_cl.img_infos.find(img);
    if (iit != g_cl.img_infos.end()) {
        const auto& ii = iit->second;
        // Account for linear row pitch alignment (up to 256B rows) & mip chain
        uint32_t rw_pad = (ii.w + 255u) & ~255u;
        VkDeviceSize base = cl_vk_format_copy_bytes(ii.fmt, rw_pad, ii.h, ii.d, ii.layers);
        est = (ii.mips > 1) ? (base * 3ull / 2ull) : base;
        est = (est + 65535ull) & ~65535ull;
    }
    g_cl.img_bindings[img] = {mem, offset, est};
    append_u8(g_cl.init_stream, SMCL_OP_BIND_IMG_MEM);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)img);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)mem);
    append_u64(g_cl.init_stream, offset);
    g_cl.init_dirty = true;
}

void sm_calllog_on_swapchain_image(VkImage img, VkFormat fmt, uint32_t w, uint32_t h) {
    if (!g_sm_calllog_enabled || !img) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    append_u8(g_cl.init_stream, SMCL_OP_CREATE_SWAPCHAIN_IMG);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)img);
    append_u32(g_cl.init_stream, (uint32_t)fmt);
    append_u32(g_cl.init_stream, w);
    append_u32(g_cl.init_stream, h);
    g_cl.init_dirty = true;
}

void sm_calllog_on_create_image_view(VkImageView view, const VkImageViewCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !view || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.iview_imgs[view] = ci->image;
    append_u8(g_cl.init_stream, SMCL_OP_CREATE_IMG_VIEW);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)view);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)ci->image);
    append_u32(g_cl.init_stream, (uint32_t)ci->viewType);
    append_u32(g_cl.init_stream, (uint32_t)ci->format);
    append_u32(g_cl.init_stream, (uint32_t)ci->subresourceRange.aspectMask);
    append_u32(g_cl.init_stream, ci->subresourceRange.baseMipLevel);
    append_u32(g_cl.init_stream, ci->subresourceRange.levelCount);
    append_u32(g_cl.init_stream, ci->subresourceRange.baseArrayLayer);
    append_u32(g_cl.init_stream, ci->subresourceRange.layerCount);
    g_cl.init_dirty = true;
}

void sm_calllog_on_create_buffer_view(VkBufferView bv, const VkBufferViewCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !bv || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.bview_slices[bv] = {ci->buffer, ci->offset, ci->range};
    append_u8(g_cl.init_stream, SMCL_OP_CREATE_BUF_VIEW);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)bv);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)ci->buffer);
    append_u32(g_cl.init_stream, (uint32_t)ci->format);
    append_u64(g_cl.init_stream, ci->offset);
    append_u64(g_cl.init_stream, ci->range);
    g_cl.init_dirty = true;
}

void sm_calllog_on_create_sampler(VkSampler samp, const VkSamplerCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !samp || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    VkSamplerCreateInfo pod = *ci;
    pod.pNext = nullptr;
    append_u8(g_cl.init_stream, SMCL_OP_CREATE_SAMPLER);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)samp);
    append_bytes(g_cl.init_stream, &pod, sizeof(pod));
    g_cl.init_dirty = true;
}

void sm_calllog_on_shader_module(uint64_t mod_handle, const uint32_t* code, size_t code_bytes) {
    if (!g_sm_calllog_enabled || !code || code_bytes == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    Hash128 h = store_pool_blob_locked(code, code_bytes, "spv");
    append_u8(g_cl.init_stream, SMCL_OP_SHADER_MODULE);
    append_u64(g_cl.init_stream, mod_handle);
    append_u32(g_cl.init_stream, (uint32_t)code_bytes);
    append_u64(g_cl.init_stream, h.h0);
    append_u64(g_cl.init_stream, h.h1);
    g_cl.init_dirty = true;
}

void sm_calllog_on_create_dsl(VkDescriptorSetLayout dsl, const VkDescriptorSetLayoutCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !dsl || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    append_u8(g_cl.init_stream, SMCL_OP_CREATE_DSL);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)dsl);
    append_u32(g_cl.init_stream, (uint32_t)ci->flags);
    append_u32(g_cl.init_stream, ci->bindingCount);
    for (uint32_t i = 0; i < ci->bindingCount; ++i) {
        const auto& b = ci->pBindings[i];
        append_u32(g_cl.init_stream, b.binding);
        append_u32(g_cl.init_stream, (uint32_t)b.descriptorType);
        append_u32(g_cl.init_stream, b.descriptorCount);
        append_u32(g_cl.init_stream, (uint32_t)b.stageFlags);
    }
    g_cl.init_dirty = true;
}

void sm_calllog_on_create_pipe_layout(VkPipelineLayout pl, const VkPipelineLayoutCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !pl || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    append_u8(g_cl.init_stream, SMCL_OP_CREATE_PIPE_LAYOUT);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)pl);
    append_u32(g_cl.init_stream, ci->setLayoutCount);
    for (uint32_t i = 0; i < ci->setLayoutCount; ++i)
        append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)ci->pSetLayouts[i]);
    append_u32(g_cl.init_stream, ci->pushConstantRangeCount);
    for (uint32_t i = 0; i < ci->pushConstantRangeCount; ++i)
        append_bytes(g_cl.init_stream, &ci->pPushConstantRanges[i], sizeof(VkPushConstantRange));
    g_cl.init_dirty = true;
}

void sm_calllog_on_create_render_pass(VkRenderPass rp, const VkRenderPassCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !rp || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    append_u8(g_cl.init_stream, SMCL_OP_CREATE_RENDER_PASS);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)rp);
    append_u32(g_cl.init_stream, ci->attachmentCount);
    for (uint32_t i = 0; i < ci->attachmentCount; ++i)
        append_bytes(g_cl.init_stream, &ci->pAttachments[i], sizeof(VkAttachmentDescription));
    append_u32(g_cl.init_stream, ci->subpassCount);
    for (uint32_t s = 0; s < ci->subpassCount; ++s) {
        const auto& sp = ci->pSubpasses[s];
        append_u32(g_cl.init_stream, sp.colorAttachmentCount);
        for (uint32_t c = 0; c < sp.colorAttachmentCount; ++c)
            append_bytes(g_cl.init_stream, &sp.pColorAttachments[c], sizeof(VkAttachmentReference));
        uint32_t has_dep = sp.pDepthStencilAttachment ? 1u : 0u;
        append_u32(g_cl.init_stream, has_dep);
        if (has_dep) append_bytes(g_cl.init_stream, sp.pDepthStencilAttachment, sizeof(VkAttachmentReference));
        append_u32(g_cl.init_stream, sp.inputAttachmentCount);
        for (uint32_t k = 0; k < sp.inputAttachmentCount; ++k)
            append_bytes(g_cl.init_stream, &sp.pInputAttachments[k], sizeof(VkAttachmentReference));
    }
    g_cl.init_dirty = true;
}

void sm_calllog_on_create_framebuffer(VkFramebuffer fb, const VkFramebufferCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !fb || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    append_u8(g_cl.init_stream, SMCL_OP_CREATE_FRAMEBUFFER);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)fb);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)ci->renderPass);
    append_u32(g_cl.init_stream, ci->width);
    append_u32(g_cl.init_stream, ci->height);
    append_u32(g_cl.init_stream, ci->layers);
    append_u32(g_cl.init_stream, ci->attachmentCount);
    for (uint32_t i = 0; i < ci->attachmentCount; ++i)
        append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)ci->pAttachments[i]);
    g_cl.init_dirty = true;
}

static void append_shader_stage_extras_locked(std::vector<uint8_t>& out, const VkPipelineShaderStageCreateInfo& st) {
    // 1. VK_KHR_maintenance5 inline VkShaderModuleCreateInfo in pNext (used by DXVK 2.x!)
    const VkShaderModuleCreateInfo* inline_sm = nullptr;
    if (st.module == VK_NULL_HANDLE && st.pNext) {
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(st.pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
                inline_sm = reinterpret_cast<const VkShaderModuleCreateInfo*>(n);
                break;
            }
        }
    }
    if (inline_sm && inline_sm->pCode && inline_sm->codeSize >= 4) {
        Hash128 h = store_pool_blob_locked(inline_sm->pCode, inline_sm->codeSize, "spv");
        append_u8(out, 1u);
        append_u64(out, h.h0);
        append_u64(out, h.h1);
    } else {
        append_u8(out, 0u);
    }
    // 2. Specialization constants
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
}

void sm_calllog_on_create_gfx_pipe(VkPipeline pipe, const VkGraphicsPipelineCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !pipe || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    append_u8(g_cl.init_stream, SMCL_OP_CREATE_GFX_PIPE);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)pipe);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)ci->layout);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)ci->renderPass);
    append_u32(g_cl.init_stream, ci->subpass);
    // Shader stages (including maintenance5 inline SPIR-V & specialization constants!)
    uint32_t stc = (ci->pStages) ? ci->stageCount : 0u;
    append_u32(g_cl.init_stream, stc);
    for (uint32_t i = 0; i < stc; ++i) {
        append_u32(g_cl.init_stream, (uint32_t)ci->pStages[i].stage);
        append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)ci->pStages[i].module);
        append_str(g_cl.init_stream, ci->pStages[i].pName);
        append_shader_stage_extras_locked(g_cl.init_stream, ci->pStages[i]);
    }
    // Vertex input
    uint32_t vbc = (ci->pVertexInputState && ci->pVertexInputState->pVertexBindingDescriptions) ? ci->pVertexInputState->vertexBindingDescriptionCount : 0u;
    uint32_t vac = (ci->pVertexInputState && ci->pVertexInputState->pVertexAttributeDescriptions) ? ci->pVertexInputState->vertexAttributeDescriptionCount : 0u;
    append_u32(g_cl.init_stream, vbc);
    if (vbc) append_bytes(g_cl.init_stream, ci->pVertexInputState->pVertexBindingDescriptions, vbc * sizeof(VkVertexInputBindingDescription));
    append_u32(g_cl.init_stream, vac);
    if (vac) append_bytes(g_cl.init_stream, ci->pVertexInputState->pVertexAttributeDescriptions, vac * sizeof(VkVertexInputAttributeDescription));
    // Input assembly
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    if (ci->pInputAssemblyState) { ia = *ci->pInputAssemblyState; ia.pNext = nullptr; }
    append_bytes(g_cl.init_stream, &ia, sizeof(ia));
    // Rasterization
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    if (ci->pRasterizationState) { rs = *ci->pRasterizationState; rs.pNext = nullptr; }
    append_bytes(g_cl.init_stream, &rs, sizeof(rs));
    // Depth-stencil
    uint32_t has_ds = ci->pDepthStencilState ? 1u : 0u;
    append_u32(g_cl.init_stream, has_ds);
    if (has_ds) {
        VkPipelineDepthStencilStateCreateInfo ds = *ci->pDepthStencilState; ds.pNext = nullptr;
        append_bytes(g_cl.init_stream, &ds, sizeof(ds));
    }
    // Color blend attachments + blend constants + logic op
    uint32_t cbc = (ci->pColorBlendState && ci->pColorBlendState->pAttachments) ? ci->pColorBlendState->attachmentCount : 0u;
    append_u32(g_cl.init_stream, cbc);
    if (cbc) append_bytes(g_cl.init_stream, ci->pColorBlendState->pAttachments, cbc * sizeof(VkPipelineColorBlendAttachmentState));
    float bconst[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t lop_en = 0u, lop = (uint32_t)VK_LOGIC_OP_COPY;
    if (ci->pColorBlendState) {
        std::memcpy(bconst, ci->pColorBlendState->blendConstants, sizeof(bconst));
        lop_en = (uint32_t)ci->pColorBlendState->logicOpEnable;
        lop = (uint32_t)ci->pColorBlendState->logicOp;
    }
    append_bytes(g_cl.init_stream, bconst, sizeof(bconst));
    append_u32(g_cl.init_stream, lop_en);
    append_u32(g_cl.init_stream, lop);
    // Static viewport / scissor if provided
    uint32_t has_svp = (ci->pViewportState && ci->pViewportState->viewportCount > 0 && ci->pViewportState->pViewports) ? 1u : 0u;
    append_u32(g_cl.init_stream, has_svp);
    if (has_svp) append_bytes(g_cl.init_stream, &ci->pViewportState->pViewports[0], sizeof(VkViewport));
    uint32_t has_ssc = (ci->pViewportState && ci->pViewportState->scissorCount > 0 && ci->pViewportState->pScissors) ? 1u : 0u;
    append_u32(g_cl.init_stream, has_ssc);
    if (has_ssc) append_bytes(g_cl.init_stream, &ci->pViewportState->pScissors[0], sizeof(VkRect2D));
    // Dynamic states
    uint32_t dsc = (ci->pDynamicState && ci->pDynamicState->pDynamicStates) ? ci->pDynamicState->dynamicStateCount : 0u;
    append_u32(g_cl.init_stream, dsc);
    if (dsc) append_bytes(g_cl.init_stream, ci->pDynamicState->pDynamicStates, dsc * sizeof(VkDynamicState));
    // Dynamic rendering formats (pNext chain)
    const VkPipelineRenderingCreateInfo* pri = nullptr;
    for (const auto* n = (const VkBaseInStructure*)ci->pNext; n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
            pri = reinterpret_cast<const VkPipelineRenderingCreateInfo*>(n);
            break;
        }
    }
    if (pri) {
        uint32_t dc = (pri->pColorAttachmentFormats) ? pri->colorAttachmentCount : 0u;
        append_u32(g_cl.init_stream, 1u);
        append_u32(g_cl.init_stream, dc);
        if (dc) append_bytes(g_cl.init_stream, pri->pColorAttachmentFormats, dc * sizeof(VkFormat));
        append_u32(g_cl.init_stream, (uint32_t)pri->depthAttachmentFormat);
        append_u32(g_cl.init_stream, (uint32_t)pri->stencilAttachmentFormat);
    } else {
        append_u32(g_cl.init_stream, 0u);
    }
    g_cl.init_dirty = true;
}

void sm_calllog_on_create_comp_pipe(VkPipeline pipe, const VkComputePipelineCreateInfo* ci) {
    if (!g_sm_calllog_enabled || !pipe || !ci) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    append_u8(g_cl.init_stream, SMCL_OP_CREATE_COMP_PIPE);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)pipe);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)ci->layout);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)ci->stage.module);
    append_str(g_cl.init_stream, ci->stage.pName);
    append_shader_stage_extras_locked(g_cl.init_stream, ci->stage);
    g_cl.init_dirty = true;
}

void sm_calllog_on_alloc_ds(VkDescriptorSet ds, VkDescriptorSetLayout dsl) {
    if (!g_sm_calllog_enabled || !ds || !dsl) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    append_u8(g_cl.init_stream, SMCL_OP_ALLOC_DS);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)ds);
    append_u64(g_cl.init_stream, (uint64_t)(uintptr_t)dsl);
    g_cl.init_dirty = true;
}

void sm_calllog_on_update_ds(uint32_t write_cnt, const VkWriteDescriptorSet* writes) {
    if (!g_sm_calllog_enabled || !writes || write_cnt == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    // Pre-recording DS updates go into init_stream; in-recording updates go into cur_stream in exact order!
    auto& dst = g_cl.recording ? g_cl.cur_stream : g_cl.init_stream;
    append_u8(dst, SMCL_OP_UPDATE_DS);
    append_u32(dst, write_cnt);
    for (uint32_t i = 0; i < write_cnt; ++i) {
        const auto& w = writes[i];
        append_u64(dst, (uint64_t)(uintptr_t)w.dstSet);
        append_u32(dst, w.dstBinding);
        append_u32(dst, w.dstArrayElement);
        append_u32(dst, w.descriptorCount);
        append_u32(dst, (uint32_t)w.descriptorType);
        uint8_t kind = 0;
        switch (w.descriptorType) {
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
                if (w.pBufferInfo) kind = 1;
                break;
            case VK_DESCRIPTOR_TYPE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
                if (w.pImageInfo) kind = 2;
                break;
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
                if (w.pTexelBufferView) kind = 3;
                break;
            default: break;
        }
        append_u8(dst, kind);
        if (kind == 1) {
            bool is_dyn = (w.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                           w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
            auto& dmap = g_cl.ds_bufs[w.dstSet];
            for (uint32_t k = 0; k < w.descriptorCount; ++k) {
                append_u64(dst, (uint64_t)(uintptr_t)w.pBufferInfo[k].buffer);
                append_u64(dst, w.pBufferInfo[k].offset);
                append_u64(dst, w.pBufferInfo[k].range);
                uint64_t dk = ((uint64_t)w.dstBinding << 32) | (uint64_t)(w.dstArrayElement + k);
                if (w.pBufferInfo[k].buffer) {
                    dmap[dk] = {w.pBufferInfo[k].buffer, w.pBufferInfo[k].offset, w.pBufferInfo[k].range, is_dyn};
                } else {
                    dmap.erase(dk);
                }
            }
        } else if (kind == 2) {
            auto& imap = g_cl.ds_imgs[w.dstSet];
            for (uint32_t k = 0; k < w.descriptorCount; ++k) {
                append_u64(dst, (uint64_t)(uintptr_t)w.pImageInfo[k].sampler);
                append_u64(dst, (uint64_t)(uintptr_t)w.pImageInfo[k].imageView);
                append_u32(dst, (uint32_t)w.pImageInfo[k].imageLayout);
                uint64_t dk = ((uint64_t)w.dstBinding << 32) | (uint64_t)(w.dstArrayElement + k);
                if (w.pImageInfo[k].imageView) imap[dk] = w.pImageInfo[k].imageView;
                else imap.erase(dk);
            }
        } else if (kind == 3) {
            auto& dmap = g_cl.ds_bufs[w.dstSet];
            for (uint32_t k = 0; k < w.descriptorCount; ++k) {
                append_u64(dst, (uint64_t)(uintptr_t)w.pTexelBufferView[k]);
                uint64_t dk = ((uint64_t)w.dstBinding << 32) | (uint64_t)(w.dstArrayElement + k);
                auto bvit = g_cl.bview_slices.find(w.pTexelBufferView[k]);
                if (bvit != g_cl.bview_slices.end() && bvit->second.buf) {
                    dmap[dk] = {bvit->second.buf, bvit->second.off, bvit->second.range, false};
                } else {
                    dmap.erase(dk);
                }
            }
        }
    }
    if (!g_cl.recording) g_cl.init_dirty = true;
}

// =============================================================================
// Memory Map / Unmap (with pre-unmap XOR-delta capture!) & Transfer Hooks
// =============================================================================
void sm_calllog_on_map_memory(VkDeviceMemory mem, void* host_ptr, VkDeviceSize offset, VkDeviceSize size) {
    if (!g_sm_calllog_enabled || !mem || !host_ptr) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (size == VK_WHOLE_SIZE) {
        auto it = g_cl.alloc_sizes.find(mem);
        size = (it != g_cl.alloc_sizes.end() && it->second > offset) ? (it->second - offset) : 0;
    }
    if (size == 0) return;
    auto& r = g_cl.mapped[mem];
    r.host_ptr = reinterpret_cast<uint8_t*>(host_ptr);
    r.offset = offset;
    r.size = size;
}

void sm_calllog_on_unmap_memory(VkDeviceMemory mem) {
    if (!g_sm_calllog_enabled || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    auto it = g_cl.mapped.find(mem);
    if (it != g_cl.mapped.end()) {
        // Capture dirty XOR-delta right BEFORE unmapping (critical for transient map/unmap apps like vkcube!)
        auto& sink = g_cl.recording ? g_cl.cur_stream : g_cl.init_stream;
        scan_single_mapped_locked(mem, it->second, sink);
        if (!g_cl.recording) g_cl.init_dirty = true;
        g_cl.mapped.erase(it);
    }
}

void sm_calllog_on_copy_buf(SmCommandBuffer* /*scb*/, SmBuffer* src, SmBuffer* dst, uint32_t region_cnt, const VkBufferCopy* regions) {
    if (!g_sm_calllog_enabled || !src || !dst || !regions || region_cnt == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked();
    append_u8(s, SMCL_OP_COPY_BUF);
    append_u64(s, (uint64_t)(uintptr_t)src->real_buf);
    append_u64(s, (uint64_t)(uintptr_t)dst->real_buf);
    append_u32(s, region_cnt);
    for (uint32_t i = 0; i < region_cnt; ++i) {
        append_u64(s, regions[i].srcOffset);
        append_u64(s, regions[i].dstOffset);
        append_u64(s, regions[i].size);
    }
}

void sm_calllog_on_copy_buf_to_img(SmCommandBuffer* /*scb*/, SmBuffer* src, SmImage* dst, uint32_t region_cnt, const VkBufferImageCopy* regions) {
    if (!g_sm_calllog_enabled || !src || !dst || !regions || region_cnt == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked();
    append_u8(s, SMCL_OP_COPY_BUF_TO_IMG);
    append_u64(s, (uint64_t)(uintptr_t)src->real_buf);
    append_u64(s, (uint64_t)(uintptr_t)dst->real_img);
    append_u32(s, region_cnt);
    for (uint32_t i = 0; i < region_cnt; ++i) {
        append_u64(s, regions[i].bufferOffset);
        append_u32(s, regions[i].imageExtent.width);
        append_u32(s, regions[i].imageExtent.height);
        append_u32(s, regions[i].imageSubresource.mipLevel);
    }
}

// =============================================================================
// Full SmSecCmd CB Serialization & Content-Addressed Pool Dedup (.smcl v2)
// =============================================================================
void sm_calllog_register_cb(SmCommandBuffer* scb, const std::vector<SmSecCmd>& cmds) {
    if (!g_sm_calllog_enabled || !scb) return;
    std::vector<uint8_t> bin;
    bin.reserve(cmds.size() * 64 + 16);
    CallLogState::CbScanMeta meta{};
    VkBuffer cur_vb[16]{};
    VkDeviceSize cur_vb_off[16]{};
    VkDeviceSize cur_vb_stride[16]{};
    uint32_t cur_vb_mask = 0u;
    VkBuffer cur_ib = VK_NULL_HANDLE;
    VkDeviceSize cur_ib_off = 0;
    uint32_t cur_ib_type = 0;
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
            case SmSecCmd::DRAW: {
                meta.has_gpu_work = true;
                uint64_t max_el = (uint64_t)c.u[2] + (uint64_t)c.u[0] + (uint64_t)c.u[3] + (uint64_t)c.u[1];
                for (uint32_t b = 0; b < 16; ++b) {
                    if ((cur_vb_mask & (1u << b)) && cur_vb[b]) {
                        VkDeviceSize stride = std::max<VkDeviceSize>(cur_vb_stride[b], 256ull);
                        VkDeviceSize bsz = std::max<VkDeviceSize>(4096ull, max_el * stride);
                        meta.slices.push_back({cur_vb[b], cur_vb_off[b], bsz, true});
                    }
                }
                break;
            }
            case SmSecCmd::DRAW_IDX: {
                meta.has_gpu_work = true;
                if (cur_ib) {
                    VkDeviceSize ib_es = (cur_ib_type == VK_INDEX_TYPE_UINT16) ? 2ull : 4ull;
                    VkDeviceSize ib_sz = ((uint64_t)c.u[2] + (uint64_t)c.u[0]) * ib_es;
                    meta.slices.push_back({cur_ib, cur_ib_off, std::max<VkDeviceSize>(4096ull, ib_sz), true});
                }
                for (uint32_t b = 0; b < 16; ++b) {
                    if ((cur_vb_mask & (1u << b)) && cur_vb[b])
                        meta.slices.push_back({cur_vb[b], cur_vb_off[b], 0ull, false});
                }
                break;
            }
            case SmSecCmd::DISPATCH:
                meta.has_gpu_work = true;
                break;
            case SmSecCmd::DRAW_IND:
            case SmSecCmd::DRAW_IDX_IND:
                meta.has_gpu_work = true;
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], (VkDeviceSize)std::max(1u, c.u[0]) * std::max(16u, c.u[1]), true});
                if (cur_ib) meta.slices.push_back({cur_ib, cur_ib_off, 0ull, false});
                for (uint32_t b = 0; b < 16; ++b) {
                    if ((cur_vb_mask & (1u << b)) && cur_vb[b])
                        meta.slices.push_back({cur_vb[b], cur_vb_off[b], 0ull, false});
                }
                break;
            case SmSecCmd::DISPATCH_IND:
                meta.has_gpu_work = true;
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
                        if (bs[k]) cur_vb_mask |= (1u << (first + k));
                        else cur_vb_mask &= ~(1u << (first + k));
                    }
                }
                break;
            }
            case SmSecCmd::BIND_VB2_STRIDE: {
                uint32_t first = c.u[0], cnt = c.u[1];
                if (cnt && c.blob.size() >= cnt * sizeof(VkDeviceSize)) {
                    const VkDeviceSize* st = reinterpret_cast<const VkDeviceSize*>(c.blob.data());
                    for (uint32_t k = 0; k < cnt && (first + k) < 16u; ++k) cur_vb_stride[first + k] = st[k];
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
                    for (uint32_t k = 0; k < cnt; ++k) {
                        if (sets[k]) meta.ds_binds.push_back({(VkDescriptorSet)(uintptr_t)sets[k], c.dyn_offs});
                    }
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
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.cb_blobs[scb] = std::move(bin);
    g_cl.cb_meta[scb] = std::move(meta);
}

void sm_calllog_on_begin_rendering(SmCommandBuffer* /*scb*/, const VkRenderingInfo* ri) {
    if (!g_sm_calllog_enabled || !ri) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    g_cl.in_rp_block = true;
    g_cl.active_rp_buf.clear();
    append_u8(g_cl.active_rp_buf, SMCL_OP_BEGIN_RENDERING);
    append_u32(g_cl.active_rp_buf, ri->renderArea.extent.width);
    append_u32(g_cl.active_rp_buf, ri->renderArea.extent.height);
    append_u32(g_cl.active_rp_buf, ri->colorAttachmentCount);
}

void sm_calllog_on_end_rendering(SmCommandBuffer* /*scb*/) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.in_rp_block) return;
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
}

void sm_calllog_on_bind_pipe(SmCommandBuffer* /*scb*/, VkPipelineBindPoint bp, VkPipeline pipe) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked();
    append_u8(s, SMCL_OP_BIND_PIPE);
    append_u8(s, (uint8_t)bp);
    append_u64(s, (uint64_t)(uintptr_t)pipe);
}

void sm_calllog_on_draw(SmCommandBuffer* /*scb*/, uint8_t op, uint32_t a, uint32_t b, uint32_t c, int32_t d, uint32_t e, uint64_t ind_buf, uint64_t ind_off) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked();
    append_u8(s, op);
    append_u32(s, a); append_u32(s, b); append_u32(s, c); append_i32(s, d); append_u32(s, e);
    if (op == SMCL_OP_DRAW_IND || op == SMCL_OP_DRAW_IDX_IND) {
        append_u64(s, ind_buf);
        append_u64(s, ind_off);
    }
    g_cl.frame_draws++;
}

void sm_calllog_on_dispatch(SmCommandBuffer* /*scb*/, uint32_t gx, uint32_t gy, uint32_t gz, uint64_t ind_buf, uint64_t ind_off) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked();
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

void sm_calllog_on_submit(SmDevice* /*dev*/, SmCommandBuffer* const* cbs, uint32_t count) {
    if (!g_sm_calllog_enabled || !cbs || count == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;

    uint64_t st0 = cl_now_us();
    auto emit_exact_copy_slice = [&](VkBuffer buf, VkDeviceSize boff, VkDeviceSize bsz,
                                     std::unordered_map<VkDeviceMemory, std::vector<std::pair<size_t, size_t>>>& per_mem) {
        if (bsz == 0 || bsz > 64ull * 1024ull * 1024ull) return;
        auto bit = g_cl.buf_bindings.find(buf);
        if (bit == g_cl.buf_bindings.end()) return;
        const auto& bb = bit->second;
        auto mit = g_cl.mapped.find(bb.mem);
        if (mit == g_cl.mapped.end() || !mit->second.host_ptr) return;
        const auto& r = mit->second;
        VkDeviceSize abs_lo = bb.off + boff;
        if (abs_lo < r.offset || abs_lo >= r.offset + r.size) return;
        VkDeviceSize avail = (r.offset + r.size) - abs_lo;
        VkDeviceSize sz = std::min<VkDeviceSize>(bsz, avail);
        if (sz == 0) return;
        if (sz <= 4096ull) {
            size_t lo = (size_t)(abs_lo - r.offset);
            per_mem[bb.mem].push_back({lo, lo + (size_t)sz});
            return;
        }
        // Large copy (>4KB): deduplicate into content-addressed pool and sync shadow!
        const uint8_t* ptr = r.host_ptr + (abs_lo - r.offset);
        auto& sh = g_cl.shadows[bb.mem];
        if (!sh.initialized || sh.data.size() < r.offset + r.size) {
            sh.data.resize((size_t)(r.offset + r.size), 0u);
            sh.initialized = true;
        }
        if (std::memcmp(sh.data.data() + abs_lo, ptr, (size_t)sz) == 0) return;
        Hash128 h = store_pool_blob_locked(ptr, (size_t)sz, "mem");
        append_u8(g_cl.cur_stream, SMCL_OP_POOL_BLOB_REF);
        append_u64(g_cl.cur_stream, (uint64_t)(uintptr_t)bb.mem);
        append_u64(g_cl.cur_stream, abs_lo);
        append_u64(g_cl.cur_stream, sz);
        append_u64(g_cl.cur_stream, h.h0);
        append_u64(g_cl.cur_stream, h.h1);
        std::memcpy(sh.data.data() + abs_lo, ptr, (size_t)sz);
        g_cl.frame_buf_delta_bytes += sz;
    };

    for (uint32_t i = 0; i < count; ++i) {
        auto mit = g_cl.cb_meta.find(cbs[i]);
        if (mit != g_cl.cb_meta.end()) {
            const auto& m = mit->second;
            std::unordered_map<VkDeviceMemory, std::vector<std::pair<size_t, size_t>>> per_mem;
            auto add_buf_range = [&](VkBuffer buf, VkDeviceSize boff, VkDeviceSize bsz, bool bounded) {
                auto bit = g_cl.buf_bindings.find(buf);
                if (bit == g_cl.buf_bindings.end()) return;
                const auto& bb = bit->second;
                auto mpit = g_cl.mapped.find(bb.mem);
                if (mpit == g_cl.mapped.end() || !mpit->second.host_ptr) return;
                const auto& r = mpit->second;
                VkDeviceSize abs_lo = bb.off + boff;
                VkDeviceSize abs_hi = (bounded && bsz != VK_WHOLE_SIZE)
                    ? std::min<VkDeviceSize>(bb.off + bb.size, abs_lo + bsz)
                    : (bb.off + bb.size);
                if (abs_hi <= r.offset || abs_lo >= r.offset + r.size) return;
                size_t lo = (abs_lo > r.offset) ? (size_t)(abs_lo - r.offset) : 0u;
                size_t hi = (size_t)std::min<VkDeviceSize>(abs_hi - r.offset, r.size);
                if (lo < hi) per_mem[bb.mem].push_back({lo, hi});
            };
            auto add_img_range = [&](VkImage img) {
                auto iit = g_cl.img_bindings.find(img);
                if (iit == g_cl.img_bindings.end()) return;
                const auto& ib = iit->second;
                auto mpit = g_cl.mapped.find(ib.mem);
                if (mpit == g_cl.mapped.end() || !mpit->second.host_ptr) return;
                const auto& r = mpit->second;
                VkDeviceSize abs_lo = ib.off, abs_hi = ib.off + ib.size;
                if (abs_hi <= r.offset || abs_lo >= r.offset + r.size) return;
                size_t lo = (abs_lo > r.offset) ? (size_t)(abs_lo - r.offset) : 0u;
                size_t hi = (size_t)std::min<VkDeviceSize>(abs_hi - r.offset, r.size);
                if (lo < hi) per_mem[ib.mem].push_back({lo, hi});
            };
            auto add_iv_range = [&](VkImageView iv) {
                auto vit = g_cl.iview_imgs.find(iv);
                if (vit != g_cl.iview_imgs.end() && vit->second) add_img_range(vit->second);
            };
            // 1. Exact submit-time staging copy slices (exact VkFormat byte size!)
            for (const auto& cs : m.copy_buf_slices) emit_exact_copy_slice(cs.buf, cs.off, cs.size, per_mem);
            for (const auto& ci : m.copy_img_slices) {
                auto fit = g_cl.img_formats.find(ci.dst);
                VkFormat fmt = (fit != g_cl.img_formats.end()) ? fit->second : VK_FORMAT_R8G8B8A8_UNORM;
                uint32_t rw = ci.reg.bufferRowLength ? ci.reg.bufferRowLength : ci.reg.imageExtent.width;
                uint32_t rh = ci.reg.bufferImageHeight ? ci.reg.bufferImageHeight : ci.reg.imageExtent.height;
                VkDeviceSize exact_sz = cl_vk_format_copy_bytes(fmt, rw, rh, ci.reg.imageExtent.depth, ci.reg.imageSubresource.layerCount);
                emit_exact_copy_slice(ci.src, ci.reg.bufferOffset, exact_sz, per_mem);
            }
            for (VkImage im : m.img_binds) add_img_range(im);
            // 2. Exact GPU-work bound buffer / descriptor / HOST_VISIBLE image / texel-buffer / app-BDA slices
            if (m.has_gpu_work) {
                for (const auto& sl : m.slices) add_buf_range(sl.buf, sl.off, sl.size, sl.bounded);
                for (VkImageView iv : m.iv_binds) add_iv_range(iv);
                for (VkBufferView bv : m.bv_binds) {
                    auto bvit = g_cl.bview_slices.find(bv);
                    if (bvit != g_cl.bview_slices.end() && bvit->second.buf)
                        add_buf_range(bvit->second.buf, bvit->second.off, bvit->second.range, bvit->second.range != VK_WHOLE_SIZE);
                }
                for (const auto& db : m.ds_binds) {
                    auto dit = g_cl.ds_bufs.find(db.first);
                    if (dit != g_cl.ds_bufs.end()) {
                        std::vector<std::pair<uint64_t, CallLogState::DsBufEntry>> sorted_ds(dit->second.begin(), dit->second.end());
                        std::sort(sorted_ds.begin(), sorted_ds.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
                        size_t dyn_i = 0;
                        for (const auto& kv : sorted_ds) {
                            const auto& e = kv.second;
                            VkDeviceSize off = e.off;
                            if (e.is_dyn && dyn_i < db.second.size()) off += db.second[dyn_i++];
                            add_buf_range(e.buf, off, e.range, e.range != VK_WHOLE_SIZE);
                        }
                    }
                    auto iit = g_cl.ds_imgs.find(db.first);
                    if (iit != g_cl.ds_imgs.end()) {
                        for (const auto& kv : iit->second) add_iv_range(kv.second);
                    }
                }
                for (const auto& kv : g_cl.mem_bda_ranges) {
                    auto mpit = g_cl.mapped.find(kv.first);
                    if (mpit == g_cl.mapped.end() || !mpit->second.host_ptr) continue;
                    const auto& r = mpit->second;
                    for (const auto& rg : kv.second) {
                        if (rg.second <= r.offset || rg.first >= r.offset + r.size) continue;
                        size_t lo = (rg.first > r.offset) ? (size_t)(rg.first - r.offset) : 0u;
                        size_t hi = (size_t)std::min<VkDeviceSize>(rg.second - r.offset, r.size);
                        if (lo < hi) per_mem[kv.first].push_back({lo, hi});
                    }
                }
            }
            for (auto& kv : per_mem) {
                auto mpit = g_cl.mapped.find(kv.first);
                if (mpit == g_cl.mapped.end()) continue;
                auto& rgs = kv.second;
                std::sort(rgs.begin(), rgs.end());
                std::vector<std::pair<size_t, size_t>> merged;
                for (const auto& rg : rgs) {
                    if (merged.empty() || rg.first > merged.back().second) merged.push_back(rg);
                    else if (rg.second > merged.back().second) merged.back().second = rg.second;
                }
                scan_mapped_ranges_locked(kv.first, mpit->second, merged, g_cl.cur_stream);
            }
        }
        auto it = g_cl.cb_blobs.find(cbs[i]);
        if (it == g_cl.cb_blobs.end() || it->second.empty()) continue;
        const auto& blob = it->second;
        Hash128 h = store_pool_blob_locked(blob.data(), blob.size(), "cb");
        append_u8(g_cl.cur_stream, SMCL_OP_SUBMIT_CB_POOL);
        append_u64(g_cl.cur_stream, h.h0);
        append_u64(g_cl.cur_stream, h.h1);
        append_u32(g_cl.cur_stream, (uint32_t)blob.size());
    }
    g_cl.frame_scan_us += (cl_now_us() - st0);
}

void sm_calllog_on_present(SmDevice* /*dev*/, uint64_t frame_id, SmImage* present_img) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    std::string req = g_cl.dir + "/calllog.req";
    if (access(req.c_str(), F_OK) == 0) {
        FILE* rf = fopen(req.c_str(), "r");
        char buf[64]{};
        if (rf) { if (fgets(buf, sizeof(buf), rf)) {} fclose(rf); }
        unlink(req.c_str());
        if (strncmp(buf, "start", 5) == 0) {
            g_cl.recording = true;
            g_cl.cur_stream.clear(); g_cl.cur_rp_blocks.clear(); g_cl.prev_frame_rp_hashes.clear();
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
    // All submit-time UBO/VB/staging deltas are already embedded in exact order inside cur_stream!
    uint64_t scan_us = g_cl.frame_scan_us;

    if (present_img) {
        append_u8(g_cl.cur_stream, SMCL_OP_PRESENT);
        append_u64(g_cl.cur_stream, (uint64_t)(uintptr_t)present_img);
        append_u32(g_cl.cur_stream, present_img->extent.width);
        append_u32(g_cl.cur_stream, present_img->extent.height);
        append_u32(g_cl.cur_stream, (uint32_t)present_img->format);
    }
    if (g_cl.cur_stream.empty()) return;

    enqueue_init_flush_locked();

    bool is_gop = (g_cl.gop_interval > 0 && (frame_id % g_cl.gop_interval) == 0);
    std::vector<uint8_t> pkt;
    pkt.reserve(g_cl.cur_stream.size() + 32);
    append_u64(pkt, 0x0031304C434D53ull); // "SMCL01\0"
    append_u64(pkt, frame_id);
    append_u32(pkt, is_gop ? 1u : 0u);
    append_u32(pkt, g_cl.frame_draws);
    append_u32(pkt, g_cl.frame_dispatches);
    append_bytes(pkt, g_cl.cur_stream.data(), g_cl.cur_stream.size());

    char fpath[512];
    snprintf(fpath, sizeof(fpath), "%s/f%06llu.smcl%s",
             g_cl.dir.c_str(), (unsigned long long)frame_id, g_cl.zstd.ready() ? ".zst" : "");

    WriteJob job;
    job.frame_id = frame_id;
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
    job.pool_hits = g_cl.pool_hits;
    job.pool_misses = g_cl.pool_misses;
    job.pool_disk_b = g_cl.pool_disk_bytes;

    {
        std::unique_lock<std::mutex> wlk(g_cl.w_mtx);
        if (g_cl.w_queue.size() >= 64u) {
            g_cl.w_drain_cv.wait(wlk, [] { return g_cl.w_queue.size() < 32u || g_cl.w_stop; });
        }
        g_cl.w_queue.push_back(std::move(job));
    }
    g_cl.w_cv.notify_one();

    g_cl.prev_frame_rp_hashes.clear();
    if (!is_gop) {
        for (const auto& b : g_cl.cur_rp_blocks) g_cl.prev_frame_rp_hashes.insert(b.hash);
    }
    g_cl.cur_rp_blocks.clear();
    g_cl.cur_stream.clear();
    g_cl.frame_buf_delta_bytes = 0;
    g_cl.frame_scan_us = 0;
    g_cl.frame_draws = 0;
    g_cl.frame_dispatches = 0;
    g_cl.frame_rp_repeats = 0;
}
