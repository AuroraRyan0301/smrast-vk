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
    std::vector<uint8_t> shadow;
    bool shadow_valid = false;
};

struct RpBlock {
    uint64_t hash = 0;
    std::vector<uint8_t> bytes;
};

struct CallLogState {
    std::mutex mtx;
    bool inited = false;
    bool recording = false; // armed via SMRAST_CALLLOG_AUTO=1 or <dir>/calllog.req ("start"/"stop")
    std::string dir;
    std::string pool_dir;
    uint32_t gop_interval = 300;
    ZstdApi zstd;

    // Global deduplicated resource pool index
    std::unordered_set<uint64_t> pool_seen;
    uint64_t pool_hits = 0;
    uint64_t pool_misses = 0;
    uint64_t pool_raw_bytes = 0;
    uint64_t pool_disk_bytes = 0;

    // Mapped HOST_VISIBLE memory regions for exact byte-span delta tracking
    std::unordered_map<VkDeviceMemory, VkDeviceSize> alloc_sizes;
    std::unordered_map<VkDeviceMemory, VkBufferUsageFlags> mem_usage;
    std::unordered_map<VkDeviceMemory, std::vector<std::pair<VkDeviceSize, VkDeviceSize>>> mem_active_ranges;
    std::unordered_map<VkDeviceMemory, bool> mem_has_any_bind;
    std::unordered_map<VkDeviceMemory, MappedRegion> mapped;

    // Active frame command stream (split by RP blocks for inter-frame deduplication)
    std::vector<uint8_t> cur_stream;
    std::vector<RpBlock> cur_rp_blocks;
    std::vector<uint8_t> active_rp_buf;
    bool in_rp_block = false;
    std::unordered_set<uint64_t> prev_frame_rp_hashes;

    // Per-frame telemetry
    uint64_t frame_buf_delta_bytes = 0;
    uint32_t frame_draws = 0;
    uint32_t frame_dispatches = 0;
    uint32_t frame_rp_repeats = 0;
    FILE* index_f = nullptr;

    // Async background zstd compression + disk writer (keeps Present thread < 2ms/frame!)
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

    char path[512];
    snprintf(path, sizeof(path), "%s/%016llx%016llx.%s%s",
             g_cl.pool_dir.c_str(), (unsigned long long)h.h0, (unsigned long long)h.h1,
             ext ? ext : "bin", g_cl.zstd.ready() ? ".zst" : "");
    if (access(path, F_OK) == 0) {
        g_cl.pool_hits++;
        return h;
    }
    FILE* f = fopen(path, "wb");
    if (!f) return h;
    if (g_cl.zstd.ready() && len > 64) {
        size_t bound = g_cl.zstd.bound(len);
        std::vector<uint8_t> comp(bound);
        size_t csz = g_cl.zstd.compress(comp.data(), bound, data, len, 3);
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

static void capture_mapped_deltas_locked() {
    constexpr size_t kChunk = 64u;
    for (auto& kv : g_cl.mapped) {
        VkDeviceMemory mem = kv.first;
        auto& r = kv.second;
        if (!r.host_ptr || r.size == 0 || r.size > 256ull * 1024ull * 1024ull) continue;
        // Skip pure transfer/staging ring buffers (already captured via COPY_BUF / COPY_BUF_TO_IMG!)
        auto uit = g_cl.mem_usage.find(mem);
        if (uit != g_cl.mem_usage.end() && uit->second != 0 &&
            (uit->second & ~(VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) == 0) {
            continue;
        }
        if (!r.shadow_valid || r.shadow.size() != r.size) {
            r.shadow.resize((size_t)r.size);
            std::memcpy(r.shadow.data(), r.host_ptr, (size_t)r.size);
            r.shadow_valid = true;
            // Store initial snapshot in pool if non-zero
            bool any_nz = false;
            for (size_t i = 0; i < r.shadow.size(); i += 64) {
                if (r.shadow[i] != 0) { any_nz = true; break; }
            }
            if (any_nz) {
                Hash128 h = store_pool_blob_locked(r.shadow.data(), r.shadow.size(), "mem");
                append_u8(g_cl.cur_stream, SMCL_OP_POOL_BLOB_REF);
                append_u64(g_cl.cur_stream, (uint64_t)(uintptr_t)mem);
                append_u64(g_cl.cur_stream, r.offset);
                append_u64(g_cl.cur_stream, r.size);
                append_u64(g_cl.cur_stream, h.h0);
                append_u64(g_cl.cur_stream, h.h1);
            }
            continue;
        }
        // Scan ONLY non-staging bound buffer sub-ranges within DXVK HOST_VISIBLE slabs (falls back to full range if no binds recorded)
        const uint8_t* src = r.host_ptr;
        uint8_t* dst = r.shadow.data();
        const size_t total = r.shadow.size();
        std::vector<std::pair<size_t, size_t>> scan_ranges;
        auto hbit = g_cl.mem_has_any_bind.find(mem);
        if (hbit != g_cl.mem_has_any_bind.end() && hbit->second) {
            auto arit = g_cl.mem_active_ranges.find(mem);
            if (arit == g_cl.mem_active_ranges.end() || arit->second.empty()) continue;
            for (const auto& rg : arit->second) {
                if (rg.second <= r.offset || rg.first >= r.offset + total) continue;
                size_t lo = (rg.first > r.offset) ? (size_t)(rg.first - r.offset) : 0u;
                size_t hi = (size_t)std::min<VkDeviceSize>(rg.second - r.offset, (VkDeviceSize)total);
                if (lo < hi) scan_ranges.push_back({lo, hi});
            }
            if (scan_ranges.empty()) continue;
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
        for (const auto& rg : scan_ranges) {
            size_t pos = rg.first;
            const size_t end = rg.second;
            while (pos < end) {
                size_t step = std::min(kChunk, end - pos);
                if (std::memcmp(src + pos, dst + pos, step) == 0) {
                    pos += step;
                    continue;
                }
                // Coalesce contiguous dirty chunks into a single span
                size_t span_start = pos;
                pos += step;
                while (pos < end) {
                    size_t s2 = std::min(kChunk, end - pos);
                    if (std::memcmp(src + pos, dst + pos, s2) == 0) break;
                    pos += s2;
                }
                size_t span_len = pos - span_start;
                append_u8(g_cl.cur_stream, SMCL_OP_BUF_DELTA_XOR);
                append_u64(g_cl.cur_stream, (uint64_t)(uintptr_t)mem);
                append_u64(g_cl.cur_stream, r.offset + span_start);
                append_u32(g_cl.cur_stream, (uint32_t)span_len);
                size_t out_off = g_cl.cur_stream.size();
                g_cl.cur_stream.resize(out_off + span_len);
                uint8_t* xout = g_cl.cur_stream.data() + out_off;
                const uint8_t* sp = src + span_start;
                uint8_t* dp = dst + span_start;
                for (size_t k = 0; k < span_len; ++k) {
                    uint8_t nv = sp[k];
                    xout[k] = nv ^ dp[k];
                    dp[k] = nv;
                }
                g_cl.frame_buf_delta_bytes += span_len;
            }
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
        if (g_cl.index_f) {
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
    fprintf(stderr, "[SmCallLog] Enabled dir=%s pool=%s zstd=%d(L%d,async=1) gop=%u recording=%d\n",
            g_cl.dir.c_str(), g_cl.pool_dir.c_str(), (int)g_cl.zstd.ready(), g_cl.zstd.level, g_cl.gop_interval, (int)g_cl.recording);
}

void sm_calllog_shutdown() {
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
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

void sm_calllog_on_shader_module(uint64_t mod_handle, const uint32_t* code, size_t code_bytes) {
    if (!g_sm_calllog_enabled || !code || code_bytes == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    Hash128 h = store_pool_blob_locked(code, code_bytes, "spv");
    append_u8(g_cl.cur_stream, SMCL_OP_SHADER_MODULE);
    append_u64(g_cl.cur_stream, mod_handle);
    append_u32(g_cl.cur_stream, (uint32_t)code_bytes);
    append_u64(g_cl.cur_stream, h.h0);
    append_u64(g_cl.cur_stream, h.h1);
}

void sm_calllog_on_alloc_memory(VkDeviceMemory mem, VkDeviceSize size) {
    if (!g_sm_calllog_enabled || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.alloc_sizes[mem] = size;
}

void sm_calllog_on_free_memory(VkDeviceMemory mem) {
    if (!g_sm_calllog_enabled || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.alloc_sizes.erase(mem);
    g_cl.mem_usage.erase(mem);
    g_cl.mem_active_ranges.erase(mem);
    g_cl.mem_has_any_bind.erase(mem);
    g_cl.mapped.erase(mem);
}

void sm_calllog_on_bind_buffer_mem(VkDeviceMemory mem, VkBufferUsageFlags usage, VkDeviceSize offset, VkDeviceSize size) {
    if (!g_sm_calllog_enabled || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.mem_usage[mem] |= usage;
    g_cl.mem_has_any_bind[mem] = true;
    bool pure_staging = (usage != 0 && (usage & ~(VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) == 0);
    if (!pure_staging && size > 0) {
        g_cl.mem_active_ranges[mem].push_back({offset, offset + size});
    }
}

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
    r.shadow_valid = false;
}

void sm_calllog_on_unmap_memory(VkDeviceMemory mem) {
    if (!g_sm_calllog_enabled || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.mapped.erase(mem);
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
        // Inter-frame delta: emit 12-byte repeat reference instead of full RP draw stream!
        append_u8(g_cl.cur_stream, SMCL_OP_REPEAT_RP_BLOCK);
        append_u64(g_cl.cur_stream, bh);
        append_u32(g_cl.cur_stream, (uint32_t)g_cl.active_rp_buf.size());
        g_cl.frame_rp_repeats++;
    } else {
        append_bytes(g_cl.cur_stream, g_cl.active_rp_buf.data(), g_cl.active_rp_buf.size());
    }
    g_cl.cur_rp_blocks.push_back({bh, {}});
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

void sm_calllog_on_submit(SmDevice* /*dev*/, SmCommandBuffer* const* /*cbs*/, uint32_t /*count*/) {
    // Delta capture runs once per Present (not 10x per frame on every QueueSubmit2!) for ~10x speedup.
}

void sm_calllog_on_present(SmDevice* /*dev*/, uint64_t frame_id) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    // Poll <dir>/calllog.req for "start" / "stop"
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
            drain_writer();
            if (g_cl.index_f) fflush(g_cl.index_f);
            fprintf(stderr, "[SmCallLog] Recording STOPPED at frame %llu (async queue drained)\n", (unsigned long long)frame_id);
        }
    }
    if (!g_cl.recording) return;
    uint64_t pt0 = cl_now_us();
    capture_mapped_deltas_locked();
    uint64_t scan_us = cl_now_us() - pt0;
    if (g_cl.cur_stream.empty()) return;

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
        // Backpressure only if disk falls >64 frames behind
        if (g_cl.w_queue.size() >= 64u) {
            g_cl.w_drain_cv.wait(wlk, [] { return g_cl.w_queue.size() < 32u || g_cl.w_stop; });
        }
        g_cl.w_queue.push_back(std::move(job));
    }
    g_cl.w_cv.notify_one();

    // Rotate RP block hashes for next frame's inter-frame delta (reset on GOP!)
    g_cl.prev_frame_rp_hashes.clear();
    if (!is_gop) {
        for (const auto& b : g_cl.cur_rp_blocks) g_cl.prev_frame_rp_hashes.insert(b.hash);
    }
    g_cl.cur_rp_blocks.clear();
    g_cl.cur_stream.clear();
    g_cl.frame_buf_delta_bytes = 0;
    g_cl.frame_draws = 0;
    g_cl.frame_dispatches = 0;
    g_cl.frame_rp_repeats = 0;
}
