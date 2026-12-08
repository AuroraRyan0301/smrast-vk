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
#include <atomic>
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
    int level = 3;
    bool ready() const { return compress && bound && is_err; }
};

static inline uint64_t cl_now_us() {
    using namespace std::chrono;
    return (uint64_t)duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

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
    std::unordered_set<uint64_t> pool_seen_once;
    uint64_t pool_hits = 0;
    uint64_t pool_misses = 0;
    uint64_t pool_raw_bytes = 0;
    std::atomic<uint64_t> pool_disk_bytes{0};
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
    // O(1) bindless-safe tracking: only HOST_VISIBLE buffer/image descriptors are stored here!
    std::unordered_map<VkDescriptorSet, std::unordered_map<uint64_t, DsBufEntry>> ds_bufs;
    std::unordered_map<VkDescriptorSet, std::unordered_map<uint64_t, VkImageView>> ds_imgs;
    std::unordered_map<VkDescriptorSet, std::unordered_map<uint64_t, uint64_t>> ds_write_hashes;
    std::unordered_map<VkPipeline, PipeVtxInfo> pipe_vtx_info;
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
    SmCommandBuffer* rp_owner = nullptr;
    std::unordered_set<uint64_t> prev_frame_rp_hashes;

    // Per-frame telemetry
    uint64_t frame_buf_delta_bytes = 0;
    uint64_t frame_scan_us = 0;
    uint32_t frame_draws = 0;
    uint32_t frame_dispatches = 0;
    uint32_t frame_rp_repeats = 0;
    FILE* index_f = nullptr;

    // Persistent 4-worker parallel memcmp scanner for large (>=2MB) HOST_VISIBLE slabs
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

    // Async background zstd compression + disk writer
    std::mutex w_mtx;
    std::condition_variable w_cv;
    std::condition_variable w_drain_cv;
    std::deque<WriteJob> w_queue;
    bool w_stop = false;
    bool w_busy = false;
    bool w_started = false;
    std::thread w_thread;
    uint64_t present_frames = 0;

    ~CallLogState() {
        g_sm_calllog_enabled = false;
        scanner.shutdown();
        if (w_started) {
            if (recording && present_frames == 0 && !cur_stream.empty() && !dir.empty()) {
                WriteJob fj;
                fj.frame_id = 1;
                fj.is_gop = true;
                fj.path = dir + "/f000001.smcl" + (zstd.ready() ? ".zst" : "");
                fj.pkt.reserve(cur_stream.size() + 32);
                uint64_t magic = 0x0031304C434D53ull, fid = 1;
                uint32_t gop = 1, dr = frame_draws, dp = frame_dispatches;
                size_t o = 0; fj.pkt.resize(28 + cur_stream.size());
                std::memcpy(fj.pkt.data() + o, &magic, 8); o += 8;
                std::memcpy(fj.pkt.data() + o, &fid, 8);   o += 8;
                std::memcpy(fj.pkt.data() + o, &gop, 4);   o += 4;
                std::memcpy(fj.pkt.data() + o, &dr, 4);    o += 4;
                std::memcpy(fj.pkt.data() + o, &dp, 4);    o += 4;
                std::memcpy(fj.pkt.data() + o, cur_stream.data(), cur_stream.size());
                fj.delta_b = frame_buf_delta_bytes; fj.draws = frame_draws; fj.dispatches = frame_dispatches;
                fj.scan_us = frame_scan_us; fj.pool_hits = pool_hits; fj.pool_misses = pool_misses;
                fj.pool_disk_b = pool_disk_bytes.load(std::memory_order_relaxed);
                {
                    std::lock_guard<std::mutex> lk(w_mtx);
                    w_queue.push_back(std::move(fj));
                }
                cur_stream.clear();
            }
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

static std::vector<uint8_t>& active_sink_locked(SmCommandBuffer* scb = nullptr) {
    return (g_cl.in_rp_block && (!scb || g_cl.rp_owner == scb)) ? g_cl.active_rp_buf : g_cl.cur_stream;
}

// Chronological object lifecycle sink: pre-recording objects -> init.smcl;
// in-recording objects -> cur_stream in exact frame order (prevents pointer-reuse aliasing & Xid hangs!).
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
        if (op == 17u && wc >= 2u) { // OpCapability
            if (w[i + 1] == 5347u) return true; // PhysicalStorageBufferAddresses
        } else if (op == 14u) { // OpMemoryModel (all OpCapability precede this per SPIR-V §2.4)
            break;
        }
        i += wc;
    }
    return false;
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
    if (g_cl.w_started) {
        WriteJob pj;
        pj.is_pool = true;
        pj.use_zstd = do_zstd;
        pj.path = path;
        pj.pkt.resize(len);
        if (len) std::memcpy(pj.pkt.data(), data, len);
        {
            std::lock_guard<std::mutex> wlk(g_cl.w_mtx);
            g_cl.w_queue.push_back(std::move(pj));
        }
        g_cl.w_cv.notify_one();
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
            g_cl.pool_disk_bytes.fetch_add(csz, std::memory_order_relaxed);
            fclose(f);
            return h;
        }
    }
    fwrite(data, 1, len, f);
    g_cl.pool_disk_bytes.fetch_add(len, std::memory_order_relaxed);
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
    auto emit_dirty_span = [&](size_t span_start, size_t span_end) {
        size_t span_len = span_end - span_start;
        if (span_len == 0) return;
        const uint8_t* sp = src + span_start;
        uint8_t* dp = dst + span_start;
        // 1. Content-addressed 2-strike ring-buffer pool dedup
        bool pooled = false;
        if (span_len >= 4096u) {
            Hash128 h = hash128(sp, span_len);
            uint64_t key = h.h0 ^ (h.h1 * 0x9E3779B97F4A7C15ull);
            if (g_cl.pool_seen.count(key) || span_len >= 65536u || g_cl.pool_seen_once.count(key)) {
                Hash128 stored = store_pool_blob_locked(sp, span_len, "mem");
                append_u8(sink, SMCL_OP_POOL_BLOB_REF);
                append_u64(sink, (uint64_t)(uintptr_t)mem);
                append_u64(sink, r.offset + span_start);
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
            // 2. Adaptive Raw vs XOR
            size_t raw_z = 0, xor_z = 0;
            for (size_t k = 0; k < span_len; ++k) {
                if (sp[k] == 0) raw_z++;
                if (sp[k] == dp[k]) xor_z++;
            }
            bool use_xor = (xor_z > raw_z);
            append_u8(sink, use_xor ? SMCL_OP_BUF_DELTA_XOR : SMCL_OP_BUF_DELTA);
            append_u64(sink, (uint64_t)(uintptr_t)mem);
            append_u64(sink, r.offset + span_start);
            append_u32(sink, (uint32_t)span_len);
            size_t out_off = sink.size();
            sink.resize(out_off + span_len);
            uint8_t* xout = sink.data() + out_off;
            if (use_xor) {
                for (size_t k = 0; k < span_len; ++k) {
                    uint8_t nv = sp[k];
                    xout[k] = nv ^ dp[k];
                    dp[k] = nv;
                }
            } else {
                std::memcpy(xout, sp, span_len);
                std::memcpy(dp, sp, span_len);
            }
        }
        g_cl.frame_buf_delta_bytes += span_len;
    };

    for (const auto& rg : scan_ranges) {
        size_t pos = rg.first;
        const size_t end = rg.second;
        // 4-thread parallel memcmp scan for large (>=2MB) slabs -> ~3.5-4x lower scan_us, 100% bit-exact!
        if (g_cl.scanner.started && end > pos && (end - pos) >= 2u * 1024u * 1024u) {
            size_t total = end - pos;
            size_t slice = ((total / CallLogState::kScanThreads) + (kPage - 1u)) & ~(kPage - 1u);
            {
                std::lock_guard<std::mutex> slk(g_cl.scanner.mtx);
                g_cl.scanner.src = src;
                g_cl.scanner.dst = dst;
                for (int t = 0; t < CallLogState::kScanThreads; ++t) {
                    size_t l = std::min(end, pos + (size_t)t * slice);
                    size_t h = (t == CallLogState::kScanThreads - 1) ? end : std::min(end, l + slice);
                    g_cl.scanner.lo[t] = l;
                    g_cl.scanner.hi[t] = h;
                }
                g_cl.scanner.remaining = CallLogState::kScanThreads;
                g_cl.scanner.gen++;
            }
            g_cl.scanner.cv.notify_all();
            {
                std::unique_lock<std::mutex> slk(g_cl.scanner.mtx);
                g_cl.scanner.done_cv.wait(slk, [] { return g_cl.scanner.remaining == 0; });
            }
            // Merge adjacent spans across worker boundaries in strict ascending order
            size_t cur_s = 0, cur_e = 0;
            for (int t = 0; t < CallLogState::kScanThreads; ++t) {
                for (const auto& sp : g_cl.scanner.out[t]) {
                    if (cur_e == 0) { cur_s = sp.first; cur_e = sp.second; }
                    else if (sp.first == cur_e) { cur_e = sp.second; }
                    else { emit_dirty_span(cur_s, cur_e); cur_s = sp.first; cur_e = sp.second; }
                }
            }
            if (cur_e > cur_s) emit_dirty_span(cur_s, cur_e);
            continue;
        }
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
                emit_dirty_span(span_start, pos);
                if (pos > page_end) page_end = std::min(end, pos + kPage);
            }
        }
    }
}

static void scan_single_mapped_locked(VkDeviceMemory mem, const MappedRegion& r, std::vector<uint8_t>& sink) {
    if (!r.host_ptr || r.size == 0 || r.size > 2048ull * 1024ull * 1024ull) return;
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
            if (job.use_zstd && g_cl.zstd.ready()) {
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
        if (job.is_pool) {
            g_cl.pool_disk_bytes.fetch_add(disk_bytes, std::memory_order_relaxed);
        } else if (!job.is_init && g_cl.index_f) {
            fprintf(g_cl.index_f,
                    "{\"frame\":%llu,\"gop\":%d,\"raw_b\":%zu,\"disk_b\":%zu,\"delta_b\":%llu,\"draws\":%u,\"dispatches\":%u,\"rp_cnt\":%zu,\"rp_rep\":%u,\"scan_us\":%llu,\"present_us\":%llu,\"write_us\":%llu,\"pool_hits\":%llu,\"pool_misses\":%llu,\"pool_disk_b\":%llu}\n",
                    (unsigned long long)job.frame_id, (int)job.is_gop, job.pkt.size(), disk_bytes,
                    (unsigned long long)job.delta_b, job.draws, job.dispatches,
                    job.rp_cnt, job.rp_rep,
                    (unsigned long long)job.scan_us, (unsigned long long)job.present_us, (unsigned long long)write_us,
                    (unsigned long long)job.pool_hits, (unsigned long long)job.pool_misses,
                    (unsigned long long)g_cl.pool_disk_bytes.load(std::memory_order_relaxed));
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
    if (const char* pf = getenv("SMRAST_CALLLOG_PROC"); pf && *pf) {
        char cmdline[4096]{};
        FILE* cf = fopen("/proc/self/cmdline", "rb");
        size_t n = 0;
        if (cf) { n = fread(cmdline, 1, sizeof(cmdline) - 1, cf); fclose(cf); }
        for (size_t i = 0; i < n; ++i) if (cmdline[i] == '\0') cmdline[i] = ' ';
        cmdline[n] = '\0';
        if (!strstr(cmdline, pf)) return;
    }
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
    g_cl.scanner.start();
    g_cl.w_stop = false;
    g_cl.w_started = true;
    g_cl.w_thread = std::thread(writer_loop);
    g_sm_calllog_enabled = true;
    fprintf(stderr, "[SmCallLog] Enabled v3.0 dir=%s pool=%s zstd=%d(L%d,async=1,scan_threads=%d) gop=%u recording=%d\n",
            g_cl.dir.c_str(), g_cl.pool_dir.c_str(), (int)g_cl.zstd.ready(), g_cl.zstd.level, CallLogState::kScanThreads, g_cl.gop_interval, (int)g_cl.recording);
}

void sm_calllog_shutdown() {
    {
        std::lock_guard<std::mutex> lk(g_cl.mtx);
        if (g_cl.recording && g_cl.present_frames == 0 && !g_cl.cur_stream.empty() && !g_cl.dir.empty()) {
            WriteJob fj;
            fj.frame_id = 1;
            fj.is_gop = true;
            fj.path = g_cl.dir + "/f000001.smcl" + (g_cl.zstd.ready() ? ".zst" : "");
            fj.pkt.reserve(g_cl.cur_stream.size() + 32);
            append_u64(fj.pkt, 0x0031304C434D53ull);
            append_u64(fj.pkt, 1ull);
            append_u32(fj.pkt, 1u);
            append_u32(fj.pkt, g_cl.frame_draws);
            append_u32(fj.pkt, g_cl.frame_dispatches);
            append_bytes(fj.pkt, g_cl.cur_stream.data(), g_cl.cur_stream.size());
            fj.delta_b = g_cl.frame_buf_delta_bytes;
            fj.draws = g_cl.frame_draws;
            fj.dispatches = g_cl.frame_dispatches;
            fj.scan_us = g_cl.frame_scan_us;
            fj.pool_hits = g_cl.pool_hits;
            fj.pool_misses = g_cl.pool_misses;
            fj.pool_disk_b = g_cl.pool_disk_bytes.load(std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> wlk(g_cl.w_mtx);
                g_cl.w_queue.push_back(std::move(fj));
            }
            g_cl.w_cv.notify_one();
            g_cl.cur_stream.clear();
        }
        enqueue_init_flush_locked();
        g_sm_calllog_enabled = false;
    }
    g_cl.scanner.shutdown();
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
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_FREE_MEM);
    append_u64(dst, (uint64_t)(uintptr_t)mem);
    g_cl.alloc_sizes.erase(mem);
    g_cl.hv_mems.erase(mem);
    g_cl.mem_usage.erase(mem);
    g_cl.mem_active_ranges.erase(mem);
    g_cl.mem_bda_ranges.erase(mem);
    g_cl.mem_has_any_bind.erase(mem);
    g_cl.mapped.erase(mem);
    g_cl.shadows.erase(mem);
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
    }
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
        case VK_FORMAT_R8_SRGB: case VK_FORMAT_S8_UINT: case SM_VK_FORMAT_A8_UNORM:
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

void sm_calllog_on_bind_sparse(uint32_t bind_info_cnt, const VkBindSparseInfo* infos) {
    if (!g_sm_calllog_enabled || !infos || bind_info_cnt == 0u) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    bool any_work = false;
    for (uint32_t i = 0; i < bind_info_cnt; ++i) {
        if (infos[i].bufferBindCount || infos[i].imageOpaqueBindCount || infos[i].imageBindCount) {
            any_work = true;
            break;
        }
    }
    if (!any_work) return;
    auto& dst = obj_sink_locked();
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
}

void sm_calllog_on_bind_buffer_mem(VkBuffer buf, VkDeviceMemory mem, VkBufferUsageFlags usage, VkDeviceSize offset, VkDeviceSize size) {
    if (!g_sm_calllog_enabled || !mem) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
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
    // 1. VK_KHR_maintenance5 inline VkShaderModuleCreateInfo in pNext (used by DXVK 2.x!)
    bool stage_uses_bda = (st.module != VK_NULL_HANDLE && g_cl.bda_mods.count((uint64_t)(uintptr_t)st.module) != 0);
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
        if (spirv_uses_physical_storage_buffer(inline_sm->pCode, inline_sm->codeSize)) stage_uses_bda = true;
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
    // SMCL_OP_CREATE_GFX_PIPE_V2 lossless extension payload (MSAA, Tess, VertexDivisor, Rast/VP pNext, viewMask)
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
    ext_mask |= (1u << 6); // always include viewMask + vpCount + scCount
    if (lstate) ext_mask |= (1u << 7);
    if (crast) ext_mask |= (1u << 8);
    if (fsr) ext_mask |= (1u << 9);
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
    g_cl.ds_write_hashes.erase(ds);
    g_cl.ds_bufs.erase(ds);
    g_cl.ds_imgs.erase(ds);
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

static bool buf_is_hv_locked(VkBuffer b) {
    if (!b) return false;
    auto it = g_cl.buf_bindings.find(b);
    return it != g_cl.buf_bindings.end() && g_cl.hv_mems.count(it->second.mem) != 0;
}

static bool iview_is_hv_locked(VkImageView iv) {
    if (!iv) return false;
    auto vit = g_cl.iview_imgs.find(iv);
    if (vit == g_cl.iview_imgs.end() || !vit->second) return false;
    auto iit = g_cl.img_bindings.find(vit->second);
    return iit != g_cl.img_bindings.end() && g_cl.hv_mems.count(iit->second.mem) != 0;
}

void sm_calllog_on_update_ds(uint32_t write_cnt, const VkWriteDescriptorSet* writes, uint32_t copy_cnt, const VkCopyDescriptorSet* copies) {
    if (!g_sm_calllog_enabled) return;
    if ((!writes || write_cnt == 0) && (!copies || copy_cnt == 0)) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (writes && write_cnt > 0) {
    std::vector<uint32_t> keep;
    keep.reserve(write_cnt);
    auto get_kind = [](const VkWriteDescriptorSet& w) -> uint8_t {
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
            default: return 0u;
        }
    };
    auto get_gen = [](uint64_t h) -> uint64_t {
        if (!h) return 0ull;
        auto it = g_cl.obj_gen.find(h);
        return (it != g_cl.obj_gen.end()) ? it->second : 0ull;
    };
    for (uint32_t i = 0; i < write_cnt; ++i) {
        const auto& w = writes[i];
        uint8_t kind = get_kind(w);
        if (kind == 0) continue;
        // Generation-tagged per-element deduplication: 100% immune to handle reuse and overlapping array writes!
        auto& hmap = g_cl.ds_write_hashes[w.dstSet];
        bool all_same = (w.descriptorCount > 0);
        for (uint32_t k = 0; k < w.descriptorCount; ++k) {
            uint64_t dk = ((uint64_t)w.dstBinding << 32) | (uint64_t)(w.dstArrayElement + k);
            uint64_t eh = ((uint64_t)w.descriptorType * 0x9E3779B97F4A7C15ull) ^ kind;
            if (kind == 1) {
                uint64_t bh = (uint64_t)(uintptr_t)w.pBufferInfo[k].buffer;
                eh ^= bh * 0xBF58476D1CE4E5B9ull;
                eh ^= get_gen(bh) * 0x94D049BB133111EBull;
                eh ^= (w.pBufferInfo[k].offset * 0x517CC1B727220A95ull) ^ (w.pBufferInfo[k].range * 0xD6E8FEB86659FD93ull);
            } else if (kind == 2) {
                uint64_t sh = (uint64_t)(uintptr_t)w.pImageInfo[k].sampler;
                uint64_t vh = (uint64_t)(uintptr_t)w.pImageInfo[k].imageView;
                eh ^= (sh * 0xBF58476D1CE4E5B9ull) ^ (get_gen(sh) * 0x94D049BB133111EBull);
                eh ^= (vh * 0x517CC1B727220A95ull) ^ (get_gen(vh) * 0xD6E8FEB86659FD93ull);
                eh ^= ((uint64_t)w.pImageInfo[k].imageLayout * 0xC4CEB9FE1A85EC53ull);
            } else if (kind == 3) {
                uint64_t bvh = (uint64_t)(uintptr_t)w.pTexelBufferView[k];
                eh ^= (bvh * 0xBF58476D1CE4E5B9ull) ^ (get_gen(bvh) * 0x94D049BB133111EBull);
            }
            auto hit = hmap.find(dk);
            if (hit == hmap.end() || hit->second != eh) {
                all_same = false;
                hmap[dk] = eh;
            }
        }
        if (all_same) continue;
        keep.push_back(i);
    }
    if (!keep.empty()) {
    auto& dst = obj_sink_locked();
    append_u8(dst, SMCL_OP_UPDATE_DS);
    append_u32(dst, (uint32_t)keep.size());
    for (uint32_t i : keep) {
        const auto& w = writes[i];
        uint8_t kind = get_kind(w);
        append_u64(dst, (uint64_t)(uintptr_t)w.dstSet);
        append_u32(dst, w.dstBinding);
        append_u32(dst, w.dstArrayElement);
        append_u32(dst, w.descriptorCount);
        append_u32(dst, (uint32_t)w.descriptorType);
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
                if (w.pBufferInfo[k].buffer && (is_dyn || buf_is_hv_locked(w.pBufferInfo[k].buffer))) {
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
                if (w.pImageInfo[k].imageView && iview_is_hv_locked(w.pImageInfo[k].imageView)) imap[dk] = w.pImageInfo[k].imageView;
                else imap.erase(dk);
            }
        } else if (kind == 3) {
            auto& dmap = g_cl.ds_bufs[w.dstSet];
            for (uint32_t k = 0; k < w.descriptorCount; ++k) {
                append_u64(dst, (uint64_t)(uintptr_t)w.pTexelBufferView[k]);
                uint64_t dk = ((uint64_t)w.dstBinding << 32) | (uint64_t)(w.dstArrayElement + k);
                auto bvit = g_cl.bview_slices.find(w.pTexelBufferView[k]);
                if (bvit != g_cl.bview_slices.end() && bvit->second.buf && buf_is_hv_locked(bvit->second.buf)) {
                    dmap[dk] = {bvit->second.buf, bvit->second.off, bvit->second.range, false};
                } else {
                    dmap.erase(dk);
                }
            }
        }
    }
    } // !keep.empty()
    } // writes
    if (copies && copy_cnt > 0) {
        auto& dst = obj_sink_locked();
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
            // Snapshot src values before mutating dst maps (safe against unordered_map rehash and srcSet==dstSet!)
            for (uint32_t k = 0; k < cp.descriptorCount; ++k) {
                uint64_t sk = ((uint64_t)cp.srcBinding << 32) | (uint64_t)(cp.srcArrayElement + k);
                uint64_t dk = ((uint64_t)cp.dstBinding << 32) | (uint64_t)(cp.dstArrayElement + k);
                auto hit = g_cl.ds_write_hashes.find(cp.dstSet);
                if (hit != g_cl.ds_write_hashes.end()) {
                    auto shit = g_cl.ds_write_hashes.find(cp.srcSet);
                    if (shit != g_cl.ds_write_hashes.end()) {
                        auto se = shit->second.find(sk);
                        if (se != shit->second.end()) { uint64_t sv = se->second; hit->second[dk] = sv; }
                        else hit->second.erase(dk);
                    } else {
                        hit->second.erase(dk);
                    }
                }
                auto sbit = g_cl.ds_bufs.find(cp.srcSet);
                if (sbit != g_cl.ds_bufs.end()) {
                    auto se = sbit->second.find(sk);
                    if (se != sbit->second.end()) {
                        CallLogState::DsBufEntry sv = se->second;
                        g_cl.ds_bufs[cp.dstSet][dk] = sv;
                    } else {
                        auto db = g_cl.ds_bufs.find(cp.dstSet);
                        if (db != g_cl.ds_bufs.end()) db->second.erase(dk);
                    }
                }
                auto siit = g_cl.ds_imgs.find(cp.srcSet);
                if (siit != g_cl.ds_imgs.end()) {
                    auto se = siit->second.find(sk);
                    if (se != siit->second.end()) {
                        VkImageView sv = se->second;
                        g_cl.ds_imgs[cp.dstSet][dk] = sv;
                    } else {
                        auto di = g_cl.ds_imgs.find(cp.dstSet);
                        if (di != g_cl.ds_imgs.end()) di->second.erase(dk);
                    }
                }
            }
        }
    }
}

// =============================================================================
// Memory Map / Unmap (with pre-unmap XOR-delta capture!) & Transfer Hooks
// =============================================================================
void sm_calllog_on_map_memory(VkDeviceMemory mem, void* host_ptr, VkDeviceSize offset, VkDeviceSize size) {
    if (!g_sm_calllog_enabled || !mem || !host_ptr) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.hv_mems.insert(mem);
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

void sm_calllog_on_copy_buf(SmCommandBuffer* scb, SmBuffer* src, SmBuffer* dst, uint32_t region_cnt, const VkBufferCopy* regions) {
    if (!g_sm_calllog_enabled || !src || !dst || !regions || region_cnt == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked(scb);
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

void sm_calllog_on_copy_buf_to_img(SmCommandBuffer* scb, SmBuffer* src, SmImage* dst, uint32_t region_cnt, const VkBufferImageCopy* regions) {
    if (!g_sm_calllog_enabled || !src || !dst || !regions || region_cnt == 0) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked(scb);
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
            case SmSecCmd::BIND_PIPE: {
                VkPipeline bp = (VkPipeline)(uintptr_t)c.h[0];
                if (bp) bound_pipes.push_back(bp);
                if (c.u[0] == (uint32_t)VK_PIPELINE_BIND_POINT_GRAPHICS) cur_pipe = bp;
                break;
            }
            case SmSecCmd::DRAW: {
                meta.has_gpu_work = true;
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
                meta.has_gpu_work = true;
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
            case SmSecCmd::DISPATCH:
                meta.has_gpu_work = true;
                break;
            case SmSecCmd::DRAW_IND:
            case SmSecCmd::DRAW_IDX_IND:
                meta.has_gpu_work = true;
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
                meta.has_gpu_work = true;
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
            case SmSecCmd::DRAW_MESH_TASKS:
                meta.has_gpu_work = true;
                break;
            case SmSecCmd::DRAW_MESH_TASKS_IND:
                meta.has_gpu_work = true;
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], (VkDeviceSize)std::max(1u, c.u[0]) * std::max(12u, c.u[1]), true});
                break;
            case SmSecCmd::DRAW_MESH_TASKS_IND_CNT:
                meta.has_gpu_work = true;
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], (VkDeviceSize)std::max(1u, c.u[0]) * std::max(12u, c.u[1]), true});
                if (c.h[1]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[1], c.off[1], 4ull, true});
                break;
            case SmSecCmd::BEGIN_COND_REND:
                if (c.h[0]) meta.slices.push_back({(VkBuffer)(uintptr_t)c.h[0], c.off[0], 4ull, true});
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
    std::lock_guard<std::mutex> lk(g_cl.mtx);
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
    g_cl.cb_blobs[scb] = std::move(bin);
    g_cl.cb_meta[scb] = std::move(meta);
}

void sm_calllog_on_reset_cb(SmCommandBuffer* scb) {
    if (!g_sm_calllog_enabled || !scb) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    g_cl.cb_blobs.erase(scb);
    g_cl.cb_meta.erase(scb);
}

void sm_calllog_on_begin_rendering(SmCommandBuffer* scb, const VkRenderingInfo* ri) {
    if (!g_sm_calllog_enabled || !ri) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    if (g_cl.in_rp_block && g_cl.rp_owner != scb) return;
    g_cl.in_rp_block = true;
    g_cl.rp_owner = scb;
    g_cl.active_rp_buf.clear();
    append_u8(g_cl.active_rp_buf, SMCL_OP_BEGIN_RENDERING);
    append_u32(g_cl.active_rp_buf, ri->renderArea.extent.width);
    append_u32(g_cl.active_rp_buf, ri->renderArea.extent.height);
    append_u32(g_cl.active_rp_buf, ri->colorAttachmentCount);
}

void sm_calllog_on_end_rendering(SmCommandBuffer* scb) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.in_rp_block || g_cl.rp_owner != scb) return;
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

void sm_calllog_on_bind_pipe(SmCommandBuffer* scb, VkPipelineBindPoint bp, VkPipeline pipe) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked(scb);
    append_u8(s, SMCL_OP_BIND_PIPE);
    append_u8(s, (uint8_t)bp);
    append_u64(s, (uint64_t)(uintptr_t)pipe);
}

void sm_calllog_on_draw(SmCommandBuffer* scb, uint8_t op, uint32_t a, uint32_t b, uint32_t c, int32_t d, uint32_t e, uint64_t ind_buf, uint64_t ind_off) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked(scb);
    append_u8(s, op);
    append_u32(s, a); append_u32(s, b); append_u32(s, c); append_i32(s, d); append_u32(s, e);
    if (op == SMCL_OP_DRAW_IND || op == SMCL_OP_DRAW_IDX_IND) {
        append_u64(s, ind_buf);
        append_u64(s, ind_off);
    }
    g_cl.frame_draws++;
}

void sm_calllog_on_dispatch(SmCommandBuffer* scb, uint32_t gx, uint32_t gy, uint32_t gz, uint64_t ind_buf, uint64_t ind_off) {
    if (!g_sm_calllog_enabled) return;
    std::lock_guard<std::mutex> lk(g_cl.mtx);
    if (!g_cl.recording) return;
    auto& s = active_sink_locked(scb);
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
        if (bsz == 0 || bsz > 512ull * 1024ull * 1024ull) return;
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

    // Batch all HOST_VISIBLE memory range scans ONCE per vkQueueSubmit across all CBs in the batch!
    // Per Vulkan spec, CPU memory writes are only visible at vkQueueSubmit entry (never between CBs of one submit).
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

    bool any_bda_pipe = false;
    std::unordered_set<VkDescriptorSet> scanned_static_ds;
    for (uint32_t i = 0; i < count; ++i) {
        auto mit = g_cl.cb_meta.find(cbs[i]);
        if (mit == g_cl.cb_meta.end()) continue;
        const auto& m = mit->second;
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
            for (const auto& dv : m.draw_idx_vbs) {
                auto vbit = g_cl.buf_bindings.find(dv.vb);
                if (vbit == g_cl.buf_bindings.end() || !g_cl.mapped.count(vbit->second.mem)) continue;
                bool bounded_ok = false;
                if (dv.ib && dv.idx_cnt > 0 && dv.idx_cnt <= 262144u && dv.vb_stride > 0) {
                    auto ibit = g_cl.buf_bindings.find(dv.ib);
                    if (ibit != g_cl.buf_bindings.end()) {
                        auto imp = g_cl.mapped.find(ibit->second.mem);
                        if (imp != g_cl.mapped.end() && imp->second.host_ptr) {
                            VkDeviceSize es = (dv.ib_type == VK_INDEX_TYPE_UINT16) ? 2ull : 4ull;
                            VkDeviceSize ib_abs = ibit->second.off + dv.ib_off + (uint64_t)dv.first_idx * es;
                            VkDeviceSize ib_bytes = (uint64_t)dv.idx_cnt * es;
                            if (ib_abs >= imp->second.offset && ib_abs + ib_bytes <= imp->second.offset + imp->second.size) {
                                const uint8_t* ip = imp->second.host_ptr + (ib_abs - imp->second.offset);
                                uint32_t mn = 0xFFFFFFFFu, mx = 0u;
                                if (es == 2ull) {
                                    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ip);
                                    for (uint32_t k = 0; k < dv.idx_cnt; ++k) {
                                        uint32_t v = p16[k];
                                        if (v == 0xFFFFu) continue;
                                        if (v < mn) mn = v;
                                        if (v > mx) mx = v;
                                    }
                                } else {
                                    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(ip);
                                    for (uint32_t k = 0; k < dv.idx_cnt; ++k) {
                                        uint32_t v = p32[k];
                                        if (v == 0xFFFFFFFFu) continue;
                                        if (v < mn) mn = v;
                                        if (v > mx) mx = v;
                                    }
                                }
                                if (mn <= mx) {
                                    int64_t v0 = std::max<int64_t>(0, (int64_t)mn + (int64_t)dv.vtx_off);
                                    int64_t v1 = std::max<int64_t>(v0 + 1, (int64_t)mx + (int64_t)dv.vtx_off + 1);
                                    add_buf_range(dv.vb, dv.vb_off + (VkDeviceSize)v0 * dv.vb_stride,
                                                  (VkDeviceSize)(v1 - v0) * dv.vb_stride, true);
                                    bounded_ok = true;
                                }
                            }
                        }
                    }
                }
                if (!bounded_ok) add_buf_range(dv.vb, dv.vb_off, 0ull, false);
            }
            for (VkImageView iv : m.iv_binds) add_iv_range(iv);
            for (VkBufferView bv : m.bv_binds) {
                auto bvit = g_cl.bview_slices.find(bv);
                if (bvit != g_cl.bview_slices.end() && bvit->second.buf)
                    add_buf_range(bvit->second.buf, bvit->second.off, bvit->second.range, bvit->second.range != VK_WHOLE_SIZE);
            }
            for (const auto& db : m.ds_binds) {
                size_t dyn_i = 0;
                const bool has_dyn = !db.dyn_offs.empty();
                for (VkDescriptorSet ds : db.sets) {
                    if (!ds) continue;
                    if (!has_dyn && !scanned_static_ds.insert(ds).second) continue;
                    auto dit = g_cl.ds_bufs.find(ds);
                    if (dit != g_cl.ds_bufs.end()) {
                        if (has_dyn) {
                            std::vector<std::pair<uint64_t, CallLogState::DsBufEntry>> sorted_ds(dit->second.begin(), dit->second.end());
                            std::sort(sorted_ds.begin(), sorted_ds.end(), [](const auto& a, const auto& b){ return a.first < b.first; });
                            for (const auto& kv : sorted_ds) {
                                const auto& e = kv.second;
                                VkDeviceSize off = e.off;
                                if (e.is_dyn && dyn_i < db.dyn_offs.size()) off += db.dyn_offs[dyn_i++];
                                add_buf_range(e.buf, off, e.range, e.range != VK_WHOLE_SIZE);
                            }
                        } else {
                            for (const auto& kv : dit->second) {
                                const auto& e = kv.second;
                                add_buf_range(e.buf, e.off, e.range, e.range != VK_WHOLE_SIZE);
                            }
                        }
                    }
                    auto iit = g_cl.ds_imgs.find(ds);
                    if (iit != g_cl.ds_imgs.end()) {
                        for (const auto& kv : iit->second) add_iv_range(kv.second);
                    }
                }
            }
            if (m.uses_bda_pipe) any_bda_pipe = true;
        }
    }
    if (any_bda_pipe) {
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
    size_t total_scan_b = 0;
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
        for (const auto& rg : merged) total_scan_b += (rg.second - rg.first);
        scan_mapped_ranges_locked(kv.first, mpit->second, merged, g_cl.cur_stream);
    }
    static int s_slow_log = 0;
    uint64_t sub_us = cl_now_us() - st0;
    if (sub_us > 8000 && s_slow_log < 5) {
        s_slow_log++;
        fprintf(stderr, "[SmCallLog] Slow submit scan: %llu us, cbs=%u, mems=%zu, total_scan=%.2f MB (bda_mems=%zu)\n",
                (unsigned long long)sub_us, count, per_mem.size(), (double)total_scan_b / (1024.0 * 1024.0),
                g_cl.mem_bda_ranges.size());
    }
    for (uint32_t i = 0; i < count; ++i) {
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
    // Strictly monotonic global frame counter so DXGI swapchain resize/recreation NEVER overwrites f000001.smcl.zst!
    uint64_t mono_fid = ++g_cl.present_frames;

    enqueue_init_flush_locked();

    bool is_gop = (g_cl.gop_interval > 0 && (mono_fid % g_cl.gop_interval) == 0);
    std::vector<uint8_t> pkt;
    pkt.reserve(g_cl.cur_stream.size() + 32);
    append_u64(pkt, 0x0031304C434D53ull); // "SMCL01\0"
    append_u64(pkt, mono_fid);
    append_u32(pkt, is_gop ? 1u : 0u);
    append_u32(pkt, g_cl.frame_draws);
    append_u32(pkt, g_cl.frame_dispatches);
    append_bytes(pkt, g_cl.cur_stream.data(), g_cl.cur_stream.size());

    char fpath[512];
    snprintf(fpath, sizeof(fpath), "%s/f%06llu.smcl%s",
             g_cl.dir.c_str(), (unsigned long long)mono_fid, g_cl.zstd.ready() ? ".zst" : "");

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
    job.pool_hits = g_cl.pool_hits;
    job.pool_misses = g_cl.pool_misses;
    job.pool_disk_b = g_cl.pool_disk_bytes.load(std::memory_order_relaxed);

    {
        std::unique_lock<std::mutex> wlk(g_cl.w_mtx);
        if (g_cl.w_queue.size() >= 1024u) {
            g_cl.w_drain_cv.wait(wlk, [] { return g_cl.w_queue.size() < 512u || g_cl.w_stop; });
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
