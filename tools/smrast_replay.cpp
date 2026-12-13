// Standalone offline SmRast Call-Log v2 (.smcl / .smcl.zst) verifier & 100% Vulkan Replayer
// Usage:
//   smrast_replay <calllog_dir> [--verify] [--vk-check /path/to/libvulkan_smrast.so]
//                               [--render <out_png_dir> --icd /path/to/libvulkan_smrast.so [--max-frames N]]
//
// Reconstructs all Vulkan objects from <dir>/init.smcl.zst + <pool>, applies per-frame XOR-deltas
// directly into mapped HOST_VISIBLE memory, replays full SmSecCmd streams through libvulkan_smrast.so
// completely WITHOUT the game executable, and dumps rendered frames as lossless PNGs!

#include "smrast_calllog.h"
#include "smrast_seccmd.h"
#include "smrast_replay_tap.h"
#include "smrast_asset_index.h"
#include "smrast_trace_compiler.h"
#include "smrast_spirv_ir.h"
#include "smrast/sync/sync_graph.h"
#include "smrast/sync/runtime_scheduler.h"
#include "smrast/trace/trace_scanner.h"
#include "smrast/common/checked_math.h"
#include "smrast/tap/visibility_provider.h"
#include "smrast/asset/smas02_reader.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <chrono>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <map>
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <dirent.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <signal.h>
#include <unistd.h>
#include <sys/stat.h>

namespace {

using PfnZstdDecompress    = size_t(*)(void*, size_t, const void*, size_t);
using PfnZstdCreateDCtx    = void*(*)();
using PfnZstdFreeDCtx      = size_t(*)(void*);
using PfnZstdDCtxSetParam  = size_t(*)(void*, int, int);
using PfnZstdDecompressCtx = size_t(*)(void*, void*, size_t, const void*, size_t);
using PfnZstdContentSize   = unsigned long long(*)(const void*, size_t);
using PfnZstdIsErr         = unsigned(*)(size_t);

struct ZstdDec {
    static constexpr int kDWindowLogMax = 100; // ZSTD_d_windowLogMax
    void* lib = nullptr;
    PfnZstdDecompress decompress = nullptr;
    PfnZstdCreateDCtx create_dctx = nullptr;
    PfnZstdFreeDCtx free_dctx = nullptr;
    PfnZstdDCtxSetParam dctx_set_param = nullptr;
    PfnZstdDecompressCtx decompress_dctx = nullptr;
    PfnZstdContentSize content_size = nullptr;
    PfnZstdIsErr is_err = nullptr;
    bool init() {
        lib = dlopen("libzstd.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return false;
        decompress      = (PfnZstdDecompress)dlsym(lib, "ZSTD_decompress");
        create_dctx     = (PfnZstdCreateDCtx)dlsym(lib, "ZSTD_createDCtx");
        free_dctx       = (PfnZstdFreeDCtx)dlsym(lib, "ZSTD_freeDCtx");
        dctx_set_param  = (PfnZstdDCtxSetParam)dlsym(lib, "ZSTD_DCtx_setParameter");
        decompress_dctx = (PfnZstdDecompressCtx)dlsym(lib, "ZSTD_decompressDCtx");
        content_size    = (PfnZstdContentSize)dlsym(lib, "ZSTD_getFrameContentSize");
        is_err          = (PfnZstdIsErr)dlsym(lib, "ZSTD_isError");
        return decompress && content_size && is_err;
    }
    bool read_file(const std::string& path, std::vector<uint8_t>& out) const {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) return false;
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz <= 0) { fclose(f); return false; }
        thread_local std::vector<uint8_t> raw;
        raw.resize((size_t)sz);
        if (fread(raw.data(), 1, (size_t)sz, f) != (size_t)sz) { fclose(f); return false; }
        fclose(f);
        bool is_zst = (raw.size() >= 4 && raw[0] == 0x28 && raw[1] == 0xB5 && raw[2] == 0x2F && raw[3] == 0xFD);
        if (!is_zst) { out.assign(raw.begin(), raw.end()); return true; }
        if (!decompress) return false;
        unsigned long long dsz = content_size(raw.data(), raw.size());
        if (dsz == (unsigned long long)-1 || dsz == (unsigned long long)-2 || dsz > 4096ull * 1024ull * 1024ull) {
            return false;
        }
        out.resize((size_t)dsz);
        size_t res = 0;
        if (create_dctx && decompress_dctx) {
            struct TlsDCtx {
                void* ctx = nullptr;
                PfnZstdFreeDCtx fn = nullptr;
                ~TlsDCtx() { if (ctx && fn) fn(ctx); }
            };
            thread_local TlsDCtx tls;
            if (!tls.ctx) {
                tls.ctx = create_dctx();
                tls.fn = free_dctx;
                if (tls.ctx && dctx_set_param) (void)dctx_set_param(tls.ctx, kDWindowLogMax, 29);
            }
            res = tls.ctx ? decompress_dctx(tls.ctx, out.data(), out.size(), raw.data(), raw.size())
                          : decompress(out.data(), out.size(), raw.data(), raw.size());
        } else {
            res = decompress(out.data(), out.size(), raw.data(), raw.size());
        }
        if (is_err(res) || res != out.size()) return false;
        return true;
    }
};

struct Cursor {
    const uint8_t* p = nullptr;
    size_t len = 0;
    size_t off = 0;
    bool ok = true;
    bool need(size_t n) { if (off + n > len) { ok = false; return false; } return true; }
    uint8_t u8()   { if (!need(1)) return 0; return p[off++]; }
    uint32_t u32() { if (!need(4)) return 0; uint32_t v; std::memcpy(&v, p + off, 4); off += 4; return v; }
    int32_t i32()  { if (!need(4)) return 0; int32_t v;  std::memcpy(&v, p + off, 4); off += 4; return v; }
    uint64_t u64() { if (!need(8)) return 0; uint64_t v; std::memcpy(&v, p + off, 8); off += 8; return v; }
    const uint8_t* bytes(size_t n) { if (!need(n)) return nullptr; const uint8_t* r = p + off; off += n; return r; }
    std::string str() {
        uint32_t n = u32();
        const uint8_t* s = bytes(n);
        return (s && n) ? std::string(reinterpret_cast<const char*>(s), n) : std::string();
    }
    template<typename T> bool pod(T& dst) {
        const uint8_t* b = bytes(sizeof(T));
        if (!b) return false;
        std::memcpy(&dst, b, sizeof(T));
        return true;
    }
};

static std::string find_pool_file_exact(const std::string& pool_dir, uint64_t h0, uint64_t h1, const char* ext) {
    char p[512];
    snprintf(p, sizeof(p), "%s/%016llx%016llx.%s.zst", pool_dir.c_str(), (unsigned long long)h0, (unsigned long long)h1, ext);
    struct stat st{};
    if (stat(p, &st) == 0) return p;
    snprintf(p, sizeof(p), "%s/%016llx%016llx.%s", pool_dir.c_str(), (unsigned long long)h0, (unsigned long long)h1, ext);
    if (stat(p, &st) == 0) return p;
    return {};
}

static std::string find_pool_file(const std::string& pool_dir, uint64_t h0, uint64_t h1, const char* ext) {
    // Compiled traces store Bank-1 rewritten CB blobs in <dir>/pool_compiled/ alongside symlinked <dir>/pool/
    if (ext && strcmp(ext, "cb") == 0) {
        std::string cp = find_pool_file_exact(pool_dir + "_compiled", h0, h1, ext);
        if (!cp.empty()) return cp;
    }
    std::string p = find_pool_file_exact(pool_dir, h0, h1, ext);
    if (!p.empty()) return p;
    // Compatibility fallback for older traces where identical content hashes shared pool_seen across extensions
    if (ext && (strcmp(ext, "mem") == 0 || strcmp(ext, "chk") == 0)) {
        const char* alts[] = {"chk", "mem", "cb"};
        for (const char* a : alts) {
            if (strcmp(a, ext) == 0) continue;
            p = find_pool_file_exact(pool_dir, h0, h1, a);
            if (!p.empty()) return p;
        }
    }
    return {};
}

static inline uint64_t pool_cache_key(uint64_t h0, uint64_t h1) {
    return h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
}

struct SharedBlobCache {
    size_t max_bytes = 512ull * 1024ull * 1024ull;
    mutable std::mutex mtx;
    std::unordered_map<uint64_t, std::shared_ptr<const std::vector<uint8_t>>> map;
    std::deque<uint64_t> order;
    size_t cur_bytes = 0;

    std::shared_ptr<const std::vector<uint8_t>> get(uint64_t key) const {
        std::lock_guard<std::mutex> lk(mtx);
        auto it = map.find(key);
        return (it != map.end()) ? it->second : nullptr;
    }

    std::shared_ptr<const std::vector<uint8_t>> get_or_load(const std::string& pool_dir, const ZstdDec& zstd,
                                                            uint64_t h0, uint64_t h1, const char* ext) {
        uint64_t ck = pool_cache_key(h0, h1);
        if (auto p = get(ck)) return p;
        std::string pf = find_pool_file(pool_dir, h0, h1, ext);
        if (pf.empty()) return nullptr;
        auto vec = std::make_shared<std::vector<uint8_t>>();
        if (!zstd.read_file(pf, *vec)) return nullptr;
        size_t sz = vec->size();
        std::shared_ptr<const std::vector<uint8_t>> res = vec;
        if (sz <= max_bytes / 4) {
            std::lock_guard<std::mutex> lk(mtx);
            auto it = map.find(ck);
            if (it != map.end()) return it->second;
            map.emplace(ck, res);
            order.push_back(ck);
            cur_bytes += sz;
            while (cur_bytes > max_bytes && !order.empty()) {
                uint64_t old_k = order.front();
                order.pop_front();
                auto oit = map.find(old_k);
                if (oit != map.end()) {
                    cur_bytes -= oit->second->size();
                    map.erase(oit);
                }
            }
        }
        return res;
    }
};

struct PrefetchRef { uint64_t h0, h1; const char* ext; };

static void scan_frame_pool_refs(const uint8_t* data, size_t len, std::vector<PrefetchRef>& out) {
    if (len < 28) return;
    Cursor c{data, len, 28, true};
    auto skip_stage_extras = [&]() {
        uint8_t em = c.u8();
        if (em & 1u) { (void)c.u64(); (void)c.u64(); }
        if (em & 2u) (void)c.u32();
        if (em & 4u) (void)c.u32();
        if (c.u8()) {
            uint32_t ec = c.u32(); c.bytes(ec * sizeof(VkSpecializationMapEntry));
            uint32_t dsz = c.u32(); c.bytes(dsz);
        }
    };
    while (c.ok && c.off < c.len) {
        uint8_t op = c.u8();
        switch (op) {
            case SMCL_OP_ALLOC_MEM: c.bytes(24); break;
            case SMCL_OP_ALLOC_MEM_V2: c.bytes(52); break;
            case SMCL_OP_FREE_MEM: c.bytes(8); break;
            case SMCL_OP_DESTROY_OBJ: c.bytes(9); break;
            case SMCL_OP_CREATE_BUFFER: c.bytes(24); break;
            case SMCL_OP_CREATE_BUFFER_V2: c.bytes(36); break;
            case SMCL_OP_QUEUE_BIND_SPARSE: {
                uint32_t ic = c.u32();
                for (uint32_t i = 0; i < ic && c.ok; ++i) {
                    uint32_t bbc = c.u32();
                    for (uint32_t j = 0; j < bbc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes((size_t)bc * 36u); }
                    uint32_t ioc = c.u32();
                    for (uint32_t j = 0; j < ioc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes((size_t)bc * 36u); }
                    uint32_t ibc = c.u32();
                    for (uint32_t j = 0; j < ibc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes((size_t)bc * (sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u)); }
                }
                break;
            }
            case SMCL_OP_BIND_BUF_MEM:
            case SMCL_OP_GET_BDA:
            case SMCL_OP_BIND_IMG_MEM: c.bytes(24); break;
            case SMCL_OP_CREATE_IMAGE: c.bytes(8 + 44); break;
            case SMCL_OP_CREATE_IMAGE_V2: { c.bytes(8 + 44); uint32_t vfc = c.u32(); c.bytes(vfc * sizeof(VkFormat)); break; }
            case SMCL_OP_CREATE_SWAPCHAIN_IMG: c.bytes(20); break;
            case SMCL_OP_CREATE_IMG_VIEW: c.bytes(16 + 32); break;
            case SMCL_OP_CREATE_IMG_VIEW_V2: {
                c.bytes(16 + 32);
                uint8_t em = c.u8();
                if (em & 1u) c.bytes(4);
                if (em & 2u) c.bytes(4);
                if (em & 4u) c.bytes(8);
                break;
            }
            case SMCL_OP_CREATE_BUF_VIEW: c.bytes(36); break;
            case SMCL_OP_CREATE_BUF_VIEW_V2: c.bytes(44); break;
            case SMCL_OP_CREATE_SAMPLER: c.bytes(8 + sizeof(VkSamplerCreateInfo)); break;
            case SMCL_OP_CREATE_SAMPLER_V2: {
                c.bytes(8 + sizeof(VkSamplerCreateInfo));
                uint8_t em = c.u8();
                if (em & 1u) c.bytes(sizeof(VkClearColorValue) + 4);
                if (em & 2u) c.bytes(4);
                break;
            }
            case SMCL_OP_SHADER_MODULE: c.bytes(28); break;
            case SMCL_OP_CREATE_DSL: { c.bytes(12); uint32_t cnt = c.u32(); c.bytes((size_t)cnt * 16u); break; }
            case SMCL_OP_CREATE_DSL_V2: {
                c.bytes(12); uint32_t cnt = c.u32();
                for (uint32_t i = 0; i < cnt && c.ok; ++i) {
                    (void)c.u32(); (void)c.u32(); uint32_t dc = c.u32(); (void)c.u32();
                    if (c.u8()) c.bytes((size_t)dc * 8u);
                }
                uint32_t bfc = c.u32(); c.bytes((size_t)bfc * 4u);
                uint32_t mlc = c.u32();
                for (uint32_t i = 0; i < mlc && c.ok; ++i) { uint32_t tc = c.u32(); c.bytes((size_t)tc * 4u); }
                break;
            }
            case SMCL_OP_CREATE_PIPE_LAYOUT: {
                c.bytes(8); uint32_t sc = c.u32(); c.bytes((size_t)sc * 8u);
                uint32_t pc = c.u32(); c.bytes((size_t)pc * sizeof(VkPushConstantRange));
                break;
            }
            case SMCL_OP_CREATE_RENDER_PASS: {
                c.bytes(8); uint32_t ac = c.u32(); c.bytes((size_t)ac * sizeof(VkAttachmentDescription));
                uint32_t sc = c.u32();
                for (uint32_t s = 0; s < sc && c.ok; ++s) {
                    uint32_t cc = c.u32(); c.bytes((size_t)cc * sizeof(VkAttachmentReference));
                    if (c.u32()) c.bytes(sizeof(VkAttachmentReference));
                    uint32_t ic = c.u32(); c.bytes((size_t)ic * sizeof(VkAttachmentReference));
                }
                break;
            }
            case SMCL_OP_CREATE_FRAMEBUFFER: { c.bytes(28); uint32_t ac = c.u32(); c.bytes((size_t)ac * 8u); break; }
            case SMCL_OP_CREATE_GFX_PIPE:
            case SMCL_OP_CREATE_GFX_PIPE_V2: {
                c.bytes(28);
                uint32_t stc = c.u32();
                for (uint32_t i = 0; i < stc && c.ok; ++i) { c.bytes(12); (void)c.str(); skip_stage_extras(); }
                uint32_t vbc = c.u32(); c.bytes((size_t)vbc * sizeof(VkVertexInputBindingDescription));
                uint32_t vac = c.u32(); c.bytes((size_t)vac * sizeof(VkVertexInputAttributeDescription));
                c.bytes(sizeof(VkPipelineInputAssemblyStateCreateInfo) + sizeof(VkPipelineRasterizationStateCreateInfo));
                if (c.u32()) c.bytes(sizeof(VkPipelineDepthStencilStateCreateInfo));
                uint32_t cbc = c.u32(); c.bytes((size_t)cbc * sizeof(VkPipelineColorBlendAttachmentState) + 24u);
                if (c.u32()) c.bytes(sizeof(VkViewport));
                if (c.u32()) c.bytes(sizeof(VkRect2D));
                uint32_t dsc = c.u32(); c.bytes((size_t)dsc * sizeof(VkDynamicState));
                if (c.u32()) { uint32_t dc = c.u32(); c.bytes((size_t)dc * sizeof(VkFormat) + 8u); }
                if (op == SMCL_OP_CREATE_GFX_PIPE_V2) {
                    uint32_t em = c.u32();
                    if (em & (1u << 0)) c.bytes(sizeof(VkPipelineMultisampleStateCreateInfo) + 5);
                    if (em & (1u << 1)) c.bytes(4);
                    if (em & (1u << 2)) { uint32_t vc = c.u32(); c.bytes((size_t)vc * sizeof(VkVertexInputBindingDivisorDescriptionEXT)); }
                    if (em & (1u << 3)) c.bytes(4);
                    if (em & (1u << 4)) c.bytes(4);
                    if (em & (1u << 5)) c.bytes(4);
                    if (em & (1u << 6)) c.bytes(12);
                    if (em & (1u << 7)) c.bytes(16);
                    if (em & (1u << 8)) c.bytes(8);
                    if (em & (1u << 9)) c.bytes(16);
                    if (em & (1u << 10)) c.bytes(8);
                }
                break;
            }
            case SMCL_OP_CREATE_COMP_PIPE: { c.bytes(24); (void)c.str(); skip_stage_extras(); break; }
            case SMCL_OP_ALLOC_DS: c.bytes(16); break;
            case SMCL_OP_ALLOC_DS_V2: c.bytes(20); break;
            case SMCL_OP_COPY_DS: { uint32_t cc = c.u32(); c.bytes((size_t)cc * 36u); break; }
            case SMCL_OP_POOL_BLOB_REF: {
                c.bytes(24); uint64_t h0 = c.u64(), h1 = c.u64();
                if (c.ok) out.push_back({h0, h1, "mem"});
                break;
            }
            case SMCL_OP_POOL_CHUNKS_REF: {
                c.bytes(16); uint32_t ccnt = c.u32();
                for (uint32_t ci = 0; ci < ccnt && c.ok; ++ci) {
                    (void)c.u32(); uint64_t h0 = c.u64(), h1 = c.u64();
                    if (c.ok) out.push_back({h0, h1, "chk"});
                }
                break;
            }
            case SMCL_OP_BUF_DELTA:
            case SMCL_OP_BUF_DELTA_XOR: { c.bytes(16); uint32_t sl = c.u32(); c.bytes(sl); break; }
            case SMCL_OP_UPDATE_DS: {
                uint32_t wc = c.u32();
                for (uint32_t i = 0; i < wc && c.ok; ++i) {
                    c.bytes(16); uint32_t dc = c.u32(); c.bytes(4); uint8_t kind = c.u8();
                    if (kind == 1) c.bytes((size_t)dc * 24u);
                    else if (kind == 2) c.bytes((size_t)dc * 20u);
                    else if (kind == 3 || kind == 4) c.bytes((size_t)dc * 8u);
                }
                break;
            }
            case SMCL_OP_CREATE_QUERY_POOL: c.bytes(24); break;
            case SMCL_OP_HOST_RESET_QPOOL: c.bytes(16); break;
            case SMCL_OP_CREATE_AS: c.bytes(48); break;
            case SMCL_OP_GET_AS_BDA: c.bytes(24); break;
            case SMCL_OP_CREATE_RT_PIPE: {
                c.bytes(24); uint32_t stc = c.u32();
                for (uint32_t i = 0; i < stc && c.ok; ++i) { c.bytes(12); (void)c.str(); skip_stage_extras(); }
                uint32_t grc = c.u32(); c.bytes((size_t)grc * 20u);
                uint32_t dsc = c.u32(); c.bytes((size_t)dsc * sizeof(VkDynamicState));
                break;
            }
            case SMCL_OP_RT_GROUP_HANDLES: { c.bytes(12); uint32_t gc = c.u32(), hsz = c.u32(); c.bytes((size_t)gc * hsz); break; }
            case SMCL_OP_CREATE_MICROMAP: c.bytes(48); break;
            case SMCL_OP_SUBMIT_CB_POOL: {
                uint64_t h0 = c.u64(), h1 = c.u64(); (void)c.u32();
                if (c.ok) out.push_back({h0, h1, "cb"});
                break;
            }
            case SMCL_OP_CREATE_SEMAPHORE: c.bytes(17); break;
            case SMCL_OP_HOST_SIGNAL_SEM: c.bytes(16); break;
            case SMCL_OP_REGISTER_QUEUE: c.bytes(25); break;
            case SMCL_OP_SUBMIT_COMMIT: c.bytes(12); break;
            case SMCL_OP_HOST_WAIT_SYNC: c.bytes(21); break;
            case SMCL_OP_SUBMIT_MQ: {
                (void)c.u8();
                uint32_t wc = c.u32(); c.bytes((size_t)wc * 24u);
                uint32_t cc = c.u32();
                for (uint32_t i = 0; i < cc && c.ok; ++i) {
                    uint64_t h0 = c.u64(), h1 = c.u64(); (void)c.u32();
                    if (c.ok) out.push_back({h0, h1, "cb"});
                }
                uint32_t sc = c.u32(); c.bytes((size_t)sc * 24u);
                break;
            }
            case SMCL_OP_SUBMIT_MQ_V2: {
                c.bytes(18);
                uint32_t wc = c.u32(); c.bytes((size_t)wc * 25u);
                uint32_t cc = c.u32();
                for (uint32_t i = 0; i < cc && c.ok; ++i) {
                    uint64_t h0 = c.u64(), h1 = c.u64(); (void)c.u32();
                    if (c.ok) out.push_back({h0, h1, "cb"});
                }
                uint32_t sc = c.u32(); c.bytes((size_t)sc * 25u);
                break;
            }
            case SMCL_OP_BIND_SPARSE_MQ: {
                (void)c.u8();
                uint32_t wc = c.u32(); c.bytes((size_t)wc * 16u);
                uint32_t sc = c.u32(); c.bytes((size_t)sc * 16u);
                uint32_t ic = c.u32();
                for (uint32_t i = 0; i < ic && c.ok; ++i) {
                    uint32_t bbc = c.u32();
                    for (uint32_t j = 0; j < bbc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes((size_t)bc * 36u); }
                    uint32_t ioc = c.u32();
                    for (uint32_t j = 0; j < ioc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes((size_t)bc * 36u); }
                    uint32_t ibc = c.u32();
                    for (uint32_t j = 0; j < ibc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes((size_t)bc * (sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u)); }
                }
                break;
            }
            case SMCL_OP_PRESENT: c.bytes(20); break;
            case SMCL_OP_PRESENT_V2: c.bytes(40); break;
            case SMCL_OP_UPLOAD_BATCH: {
                c.bytes(3); // flags(u8), war_mask(u8), pad(u8)
                uint32_t mcnt = c.u32(); uint32_t tpay = c.u32();
                if (mcnt > (c.len - c.off) / 12u) { c.ok = false; return; }
                for (uint32_t m = 0; m < mcnt && c.ok; ++m) {
                    (void)c.u64(); uint32_t scnt = c.u32(); c.bytes((size_t)scnt * 12u);
                }
                c.bytes(tpay);
                break;
            }
            case SMCL_OP_FRAME_PIPELINE_HINT: c.bytes(8); break;
            case SMCL_OP_COPY_BUF: { c.bytes(16); uint32_t rc = c.u32(); c.bytes((size_t)rc * 24u); break; }
            case SMCL_OP_COPY_BUF_TO_IMG: { c.bytes(16); uint32_t rc = c.u32(); c.bytes((size_t)rc * 20u); break; }
            case SMCL_OP_BEGIN_RENDERING: c.bytes(12); break;
            case SMCL_OP_END_RENDERING: break;
            case SMCL_OP_BIND_PIPE: c.bytes(9); break;
            case SMCL_OP_DRAW: case SMCL_OP_DRAW_IDX: c.bytes(20); break;
            case SMCL_OP_DRAW_IND: case SMCL_OP_DRAW_IDX_IND: c.bytes(36); break;
            case SMCL_OP_DISPATCH: c.bytes(12); break;
            case SMCL_OP_DISPATCH_IND: c.bytes(16); break;
            case SMCL_OP_REPEAT_RP_BLOCK: c.bytes(12); break;
            default: return;
        }
    }
}

struct PrefetchedFrame {
    std::vector<uint8_t> pkt;
    std::shared_ptr<const std::vector<uint8_t>> shared_buf;
    size_t pkt_off = 0;
    size_t pkt_len = 0;
    std::unordered_map<uint64_t, std::shared_ptr<const std::vector<uint8_t>>> blobs;
    bool valid = false;
    const uint8_t* data() const { return shared_buf ? (shared_buf->data() + pkt_off) : pkt.data(); }
    size_t size() const { return shared_buf ? pkt_len : pkt.size(); }
};

struct FramePrefetcher {
    static constexpr size_t WINDOW = 6;
    const std::string& dir;
    const std::string& pool_dir;
    const ZstdDec& zstd;
    const std::vector<std::string>& files;
    SharedBlobCache& cb_cache;
    SharedBlobCache& chunk_cache;

    std::mutex mtx;
    std::condition_variable cv_work, cv_ready;
    std::unordered_map<size_t, std::shared_ptr<PrefetchedFrame>> ready;
    size_t next_assign = 0;
    size_t consumed = 0;
    bool stop = false;
    std::vector<std::thread> workers;

    FramePrefetcher(const std::string& d, const std::string& pd, const ZstdDec& z,
                    const std::vector<std::string>& f, SharedBlobCache& cbc, SharedBlobCache& chc, size_t n_threads = 4)
        : dir(d), pool_dir(pd), zstd(z), files(f), cb_cache(cbc), chunk_cache(chc) {
        for (size_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this]() { worker_loop(); });
        }
    }
    ~FramePrefetcher() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_work.notify_all();
        for (auto& t : workers) if (t.joinable()) t.join();
    }

    void worker_loop() {
        while (true) {
            size_t idx = 0;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_work.wait(lk, [&]() { return stop || (next_assign < files.size() && next_assign < consumed + WINDOW); });
                if (stop) return;
                idx = next_assign++;
            }
            auto pf = std::make_shared<PrefetchedFrame>();
            if (zstd.read_file(dir + "/" + files[idx], pf->pkt) && pf->pkt.size() >= 28) {
                pf->valid = true;
                std::vector<PrefetchRef> refs;
                scan_frame_pool_refs(pf->pkt.data(), pf->pkt.size(), refs);
                pf->blobs.reserve(refs.size());
                for (const auto& r : refs) {
                    uint64_t ck = pool_cache_key(r.h0, r.h1);
                    if (pf->blobs.count(ck)) continue;
                    auto& cache = (r.ext[0] == 'c' && r.ext[1] == 'b') ? cb_cache : chunk_cache;
                    auto b = cache.get_or_load(pool_dir, zstd, r.h0, r.h1, r.ext);
                    if (b) pf->blobs.emplace(ck, std::move(b));
                }
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                ready[idx] = std::move(pf);
            }
            cv_ready.notify_one();
        }
    }

    std::shared_ptr<PrefetchedFrame> take(size_t idx) {
        std::unique_lock<std::mutex> lk(mtx);
        cv_ready.wait(lk, [&]() { return ready.count(idx) != 0; });
        auto pf = std::move(ready[idx]);
        ready.erase(idx);
        consumed = idx + 1;
        lk.unlock();
        cv_work.notify_all();
        return pf;
    }
};

// Multi-frame GOP Pack prefetcher (gNNNNNN.smgp.zst):
// Decompresses up to WINDOW_GOPS packs ahead in background threads and slices zero-copy
// PrefetchedFrame handles sharing one gop_buf per GOP (freed as soon as the GOP finishes).
struct GopPrefetcher {
    static constexpr size_t WINDOW_GOPS = 2;
    const std::string& dir;
    const std::string& pool_dir;
    const ZstdDec& zstd;
    const std::vector<std::string>& gop_files;
    SharedBlobCache& cb_cache;
    SharedBlobCache& chunk_cache;

    std::mutex mtx;
    std::condition_variable cv_work, cv_ready;
    std::unordered_map<size_t, std::vector<std::shared_ptr<PrefetchedFrame>>> ready;
    size_t next_assign = 0;
    size_t consumed_gops = 0;
    bool stop = false;
    std::vector<std::thread> workers;

    // Consumer-thread state (no lock needed)
    std::vector<std::shared_ptr<PrefetchedFrame>> cur_gop;
    size_t cur_gop_pos = 0;

    GopPrefetcher(const std::string& d, const std::string& pd, const ZstdDec& z,
                  const std::vector<std::string>& gf, SharedBlobCache& cbc, SharedBlobCache& chc, size_t n_threads = 2)
        : dir(d), pool_dir(pd), zstd(z), gop_files(gf), cb_cache(cbc), chunk_cache(chc) {
        for (size_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this]() { worker_loop(); });
        }
    }
    ~GopPrefetcher() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_work.notify_all();
        for (auto& t : workers) if (t.joinable()) t.join();
    }

    void worker_loop() {
        while (true) {
            size_t gidx = 0;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_work.wait(lk, [&]() {
                    return stop || (next_assign < gop_files.size() && next_assign < consumed_gops + WINDOW_GOPS);
                });
                if (stop) return;
                gidx = next_assign++;
            }
            auto gop_buf = std::make_shared<std::vector<uint8_t>>();
            std::vector<std::shared_ptr<PrefetchedFrame>> frames;
            if (zstd.read_file(dir + "/" + gop_files[gidx], *gop_buf)) {
                std::vector<SmGopFrameEntry> entries;
                if (sm_decode_gop_pack_index(gop_buf->data(), gop_buf->size(), entries)) {
                    frames.reserve(entries.size());
                    std::vector<PrefetchRef> refs;
                    for (const auto& e : entries) {
                        auto pf = std::make_shared<PrefetchedFrame>();
                        if (e.raw_len >= 28u && static_cast<size_t>(e.raw_off) + e.raw_len <= gop_buf->size()) {
                            pf->shared_buf = gop_buf;
                            pf->pkt_off = e.raw_off;
                            pf->pkt_len = e.raw_len;
                            pf->valid = true;
                            refs.clear();
                            scan_frame_pool_refs(pf->data(), pf->size(), refs);
                            pf->blobs.reserve(refs.size());
                            for (const auto& r : refs) {
                                uint64_t ck = pool_cache_key(r.h0, r.h1);
                                if (pf->blobs.count(ck)) continue;
                                auto& cache = (r.ext[0] == 'c' && r.ext[1] == 'b') ? cb_cache : chunk_cache;
                                auto b = cache.get_or_load(pool_dir, zstd, r.h0, r.h1, r.ext);
                                if (b) pf->blobs.emplace(ck, std::move(b));
                            }
                        }
                        frames.push_back(std::move(pf));
                    }
                }
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                ready[gidx] = std::move(frames);
            }
            cv_ready.notify_one();
        }
    }

    std::shared_ptr<PrefetchedFrame> take_next() {
        while (true) {
            if (cur_gop_pos < cur_gop.size()) {
                return std::move(cur_gop[cur_gop_pos++]);
            }
            cur_gop.clear();
            cur_gop_pos = 0;
            size_t want_g = 0;
            {
                std::unique_lock<std::mutex> lk(mtx);
                if (consumed_gops >= gop_files.size()) return nullptr;
                want_g = consumed_gops;
                cv_ready.wait(lk, [&]() { return ready.count(want_g) != 0; });
                cur_gop = std::move(ready[want_g]);
                ready.erase(want_g);
                consumed_gops = want_g + 1;
            }
            cv_work.notify_all();
        }
    }
};

// Minimal uncompressed PPM writer (supports RGBA8, BGRA8, and A2B10G10R10!)
static bool write_ppm(const std::string& path, uint32_t w, uint32_t h, const uint8_t* rgba, VkFormat fmt) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    fprintf(f, "P6\n%u %u\n255\n", w, h);
    bool is_bgra = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB);
    bool is_10bit = (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
    bool is_10bit_bgr = (fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
    std::vector<uint8_t> row(w * 3);
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* s = rgba + (size_t)y * w * 4;
        for (uint32_t x = 0; x < w; ++x) {
            if (is_10bit) {
                uint32_t p = 0; std::memcpy(&p, s + x * 4, 4);
                uint8_t c0 = (uint8_t)(((p >> 0) & 1023u) * 255u / 1023u);
                uint8_t c1 = (uint8_t)(((p >> 10) & 1023u) * 255u / 1023u);
                uint8_t c2 = (uint8_t)(((p >> 20) & 1023u) * 255u / 1023u);
                row[x * 3 + 0] = is_10bit_bgr ? c2 : c0;
                row[x * 3 + 1] = c1;
                row[x * 3 + 2] = is_10bit_bgr ? c0 : c2;
            } else if (is_bgra) {
                row[x * 3 + 0] = s[x * 4 + 2];
                row[x * 3 + 1] = s[x * 4 + 1];
                row[x * 3 + 2] = s[x * 4 + 0];
            } else {
                row[x * 3 + 0] = s[x * 4 + 0];
                row[x * 3 + 1] = s[x * 4 + 1];
                row[x * 3 + 2] = s[x * 4 + 2];
            }
        }
        fwrite(row.data(), 1, row.size(), f);
    }
    fclose(f);
    return true;
}

// =============================================================================
// Full Standalone Vulkan Replay Engine (supports libvulkan_smrast.so & Native HW ICD)
// =============================================================================
struct VkReplayEngine {
    void* lib = nullptr;
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool cp = VK_NULL_HANDLE;
    VkCommandBuffer aux_cb = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> cb_pool;
    size_t cb_used = 0;
    bool in_suspended_rp = false;

    // Zero-stall 3-slot frame pipelining + GPU-pipelined staging ring
    bool sync_mode = false;
    bool is_vkd3d_trace = false;
    static constexpr size_t NUM_SLOTS = 3;
    struct DeferredDestroys {
        std::vector<VkBuffer> bufs;
        std::vector<VkImage> imgs;
        std::vector<VkImageView> iviews;
        std::vector<VkBufferView> bviews;
        std::vector<VkSampler> samps;
        std::vector<VkPipeline> pipes;
        std::vector<VkDescriptorSetLayout> dsls;
        std::vector<VkFramebuffer> fbs;
        std::vector<VkQueryPool> qpools;
        std::vector<VkSemaphore> sems;
        std::vector<std::pair<VkDeviceMemory, bool>> mems; // (mem, was_mapped)
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        std::vector<VkAccelerationStructureKHR> asses;
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
        std::vector<VkMicromapEXT> micromaps;
#endif
        bool empty() const {
            return bufs.empty() && imgs.empty() && iviews.empty() && bviews.empty() && samps.empty() &&
                   pipes.empty() && dsls.empty() && fbs.empty() && qpools.empty() && sems.empty() && mems.empty()
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                   && asses.empty()
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
                   && micromaps.empty()
#endif
                   ;
        }
    };
    struct FrameSlot {
        VkCommandPool cp = VK_NULL_HANDLE;
        std::vector<VkCommandBuffer> cbs;
        size_t cb_used = 0;
        size_t cb_submitted = 0;
        VkFence fence = VK_NULL_HANDLE;
        bool in_flight = false;
        uint64_t submit_seq = 0;
        uint64_t staging_start = 0;
        uint64_t staging_end = 0;
        bool has_staging = false;
        DeferredDestroys destroys;
    };
    FrameSlot slots[NUM_SLOTS];
    size_t cur_slot = 0;
    uint64_t global_submit_seq = 0;

    // Native Multi-Queue 1:1 Replay (.smcl v4.1): up to 4 hardware queues on qf_idx (0=Gfx, 1=Xfer, 2=Comp, 3=Upload)
    uint32_t num_hw_queues = 1;
    VkQueue q_slots[4]{};
    bool seen_mq = false;
    bool schedule_single_queue = false;
    VkSemaphore upload_sem = VK_NULL_HANDLE;
    uint64_t upload_sem_val = 0;
    uint64_t last_upload_waited[4]{};
    // Per-lane completion timeline semaphores + deadlock-free DAG reachability tracker
    // Guarantees q_slots[3] (upload) NEVER overwrites memory still being read by resolved submits on q_slots[0..2]!
    VkSemaphore lane_done_sem[3]{};
    uint64_t lane_done_val[3]{};
    uint64_t last_lane_waited_by_upload[3]{};
    // Incremental O(log N) DAG tracker + cross-frame dynamic wait-before-signal reorderer + interval WAR tracker
    smrast::sync::IncrementalDagTracker dag_tracker;
    smrast::sync::PendingMqReorderQueue mq_reorderer;
    smrast::sync::IntervalHazardTracker hazard_tracker;
    bool mq_dynamic_reorder = true;
    uint64_t lane_resolved_val(uint8_t l) const noexcept { return dag_tracker.lane_resolved(l); }
    VkFence mq_present_fences[NUM_SLOTS]{};
    bool mq_present_inflight[NUM_SLOTS]{};
    struct MqExecSlot {
        VkCommandPool cp = VK_NULL_HANDLE;
        std::vector<VkCommandBuffer> cbs;
        VkFence fence = VK_NULL_HANDLE;
    };
    std::vector<MqExecSlot> mq_free[4];
    std::deque<MqExecSlot> mq_inflight[4];
    std::unordered_map<uint64_t, VkSemaphore> sems;
    uint64_t stat_mq_submits = 0;

    // Inline zero-VA-shift GPU updates (vkCmdUpdateBuffer) for zero-stall HOST_VISIBLE updates
    struct PendingUpd {
        VkBuffer dst;
        size_t data_off;
        VkDeviceSize dst_off;
        VkDeviceSize size;
    };
    struct PendingQReset {
        VkQueryPool qp;
        uint32_t first;
        uint32_t count;
    };
    std::vector<PendingUpd> pending_upds;
    std::vector<uint8_t> pending_upd_bytes;
    std::vector<PendingQReset> pending_qresets;
    // Persistent 64 MB mapped HOST_VISIBLE staging ring + batched vkCmdCopyBuffer (v4.2 fast-path)
    struct PendingCopyGroup {
        VkBuffer dst = VK_NULL_HANDLE;
        std::vector<VkBufferCopy> regions;
        bool disjoint = false;
    };
    struct StagingRelease {
        VkSemaphore sem = VK_NULL_HANDLE;
        uint64_t sem_val = 0;
        uint64_t new_tail = 0;
    };
    VkBuffer staging_ring_buf = VK_NULL_HANDLE;
    VkDeviceMemory staging_ring_mem = VK_NULL_HANDLE;
    uint8_t* staging_ring_ptr = nullptr;
    uint64_t staging_ring_cap = 0;
    uint64_t staging_head = 0;
    uint64_t staging_tail = 0;
    bool staging_ring_failed = false;
    bool has_staging_in_batch = false;
    uint8_t pending_war_lane_mask = 0u;
    std::deque<StagingRelease> staging_inflight;
    std::vector<PendingCopyGroup> pending_copy_groups;
    std::vector<VkCopyDescriptorSet> scratch_cps;
    // Compiled trace pipeline-hint & lazy frame-fence retirement state
    bool seen_compiled_hint = false;
    uint16_t cur_frame_safe_depth = 1u;
    bool pending_lazy_retire = false;
    std::unordered_map<uint64_t, VkBuffer> mem_alias_bufs;
    std::unordered_map<uint64_t, VkDeviceSize> mem_alias_sizes;
    std::unordered_map<uint64_t, uint64_t> mem_ded_buf_id;
    std::unordered_map<uint64_t, uint64_t> mem_full_buf_id; // existing app buffer covering (mid, 0..mem_size) with TRANSFER_DST
    std::unordered_set<uint64_t> mem_alias_failed;
    std::unordered_map<uint64_t, bool> ds_is_uab;
    std::unordered_set<uint64_t> bound_non_uab_ds;

    // Reusable hot-path scratch buffers to eliminate per-command heap allocations
    SmSecCmd scratch_cmd;
    std::vector<VkDescriptorSet> scratch_ds;
    std::vector<VkBuffer> scratch_vb;
    std::vector<VkDeviceSize> scratch_vbo;
    std::vector<VkRenderingAttachmentInfo> scratch_cols;
    std::vector<VkWriteDescriptorSet> scratch_ws;
    std::vector<VkDescriptorBufferInfo> scratch_bis;
    std::vector<VkDescriptorImageInfo> scratch_iis;
    std::vector<VkBufferView> scratch_tvs;
    struct ScratchWsRef { uint8_t kind; size_t off; };
    std::vector<ScratchWsRef> scratch_wrefs;
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    std::vector<VkAccelerationStructureKHR> scratch_as;
    std::vector<VkWriteDescriptorSetAccelerationStructureKHR> scratch_as_w;
#endif

    // Shared blob caches + current prefetched frame (set by main loop)
    SharedBlobCache* shared_cb_cache = nullptr;
    SharedBlobCache* shared_chunk_cache = nullptr;
    const PrefetchedFrame* cur_prefetched = nullptr;

    // Per-stage timing accumulators (ms)
    double prof_mem_ms = 0.0;
    double prof_ds_ms = 0.0;
    double prof_cb_rec_ms = 0.0;
    double prof_submit_ms = 0.0;
    double prof_wait_ms = 0.0;
    uint64_t stat_drains = 0;
    uint64_t stat_drain_mem = 0, stat_drain_ds = 0, stat_drain_frame = 0, stat_drain_other = 0;
    uint64_t stat_staging_copies = 0;
    uint64_t stat_staging_bytes = 0;
    uint64_t stat_batches_submitted = 0;

    std::vector<VkDescriptorPool> dp_list;
    std::vector<VkDescriptorPool> dp_uab_list;
    struct DslMeta {
        bool is_uab = false;
        bool has_mutable = false;
        bool has_var_cnt = false;
        std::vector<std::vector<VkDescriptorType>> mut_lists;
        std::vector<std::pair<VkDescriptorType, uint32_t>> bindings;
        VkDescriptorPool cached_pool = VK_NULL_HANDLE;
    };
    std::unordered_map<uint64_t, DslMeta> dsl_metas;

    // Dummy fallback descriptors (only used if a non-zero handle is unexpectedly missing, or null sampler)
    VkBuffer dummy_buf = VK_NULL_HANDLE;
    VkDeviceMemory dummy_buf_mem = VK_NULL_HANDLE;
    VkBufferView dummy_bview = VK_NULL_HANDLE;
    VkImage dummy_img = VK_NULL_HANDLE;
    VkDeviceMemory dummy_img_mem = VK_NULL_HANDLE;
    VkImageView dummy_view = VK_NULL_HANDLE;
    VkSampler dummy_samp = VK_NULL_HANDLE;

    // Readback staging buffer
    VkBuffer rb_buf = VK_NULL_HANDLE;
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    uint8_t* rb_ptr = nullptr;
    VkDeviceSize rb_cap = 0;

    bool has_bda = false;
    bool has_bda_cr = false;
    bool has_sync2 = false;
    bool has_uab = false;
    bool has_null_desc = false;
    bool has_mutable_ds = false;
    bool has_maint5 = false;
    bool has_cond_rend = false;
    bool has_cons_rast = false;
    bool has_dbias_ctrl = false;
    bool has_fsr = false;
    bool has_mesh = false;
    bool has_cwe = false;
    bool has_drect = false;
    bool has_vtx_in = false;
    bool has_sample_locs = false;
    bool has_eds3_samples = false;
    bool has_dyn_rend_lr = false;
    bool has_custom_border = false;
    bool has_min_lod = false;
    bool has_sliced_3d = false;
    bool has_vdiv = false;
    bool has_dclip = false;
    bool has_dcc = false;
    bool has_pvert = false;
    bool has_line_rast = false;
    bool has_host_qreset = false;
    bool has_as = false;
    bool has_as_cr = false;
    bool has_rt_pipe = false;
    bool has_ray_query = false;
    bool has_rt_maint1 = false;
    bool has_omm = false;
    uint32_t qf_idx = 0;
    std::string gpu_name;

    // Fail-closed counters
    uint64_t stat_img_ovl_dedicated = 0;
    uint64_t stat_img_fit_size = 0;
    uint64_t stat_img_fit_align = 0;
    uint64_t stat_img_fit_mti = 0;
    uint64_t stat_img_bind_fail = 0;
    uint64_t stat_iview_fail = 0;
    uint64_t stat_bview_fail = 0;
    uint64_t stat_samp_fail = 0;
    uint64_t stat_mod_fail = 0;
    uint64_t stat_pl_fail = 0;
    uint64_t stat_bda_exact = 0;
    uint64_t stat_bda_reloc = 0;
    uint64_t stat_bda_cr_fallback = 0;
    uint64_t stat_sparse_binds = 0;
    uint64_t stat_sparse_fail = 0;
    uint64_t stat_mem_fail = 0;
    uint64_t stat_buf_fail = 0;
    uint64_t stat_buf_bind_fail = 0;
    uint64_t stat_img_fail = 0;
    uint64_t stat_pipe_fail = 0;
    uint64_t stat_ds_fail = 0;
    uint64_t stat_dsl_fail = 0;
    uint64_t stat_missing_handle = 0;
    uint64_t stat_destroys = 0;
    uint64_t stat_suspended_batches = 0;
    uint64_t stat_pipes_deferred = 0;
    uint64_t stat_pipes_compiled = 0;
    uint64_t stat_mem_write_miss = 0;
    uint64_t stat_xor_ops = 0;
    uint64_t stat_submit_fail = 0;
    uint64_t stat_chunks_replayed = 0;
    uint64_t stat_as_built = 0;
    uint64_t stat_trace_rays = 0;
    uint64_t stat_sbt_patched = 0;
    uint64_t stat_qpool_ops = 0;
    bool device_lost = false;
    VkPipelineCache pcache = VK_NULL_HANDLE;
    std::string pcache_path;
    struct LazyPipeRec {
        uint8_t op = 0;
        std::vector<uint8_t> payload;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VkRenderPass rp = VK_NULL_HANDLE;
        std::vector<VkShaderModule> stage_mods;
        std::vector<uint64_t> stage_spv_keys; // content-addressed SPIR-V key (immune to VkShaderModule handle reuse!)
    };
    std::unordered_map<uint64_t, uint64_t> mod_spv_key;
    std::unordered_map<uint64_t, LazyPipeRec> lazy_pipes;
    std::unordered_map<uint64_t, LazyPipeRec> tap_saved_gfx_pipes;
    std::unordered_map<uint64_t, LazyPipeRec> tap_saved_comp_pipes;
    std::vector<VkShaderModule> deferred_mods;
    std::vector<VkPipelineLayout> deferred_pls;
    std::vector<VkRenderPass> deferred_rps;
    std::string cur_pool_dir;
    const ZstdDec* cur_zstd = nullptr;

    // Unified Replay Data Export (GBuffer / Pre-UI / ID-Pass / Auto-ROI / Dual-Pass Hide)
    SmReplayTapConfig tap_cfg;
    // Track B: Universal O(1) Asset-Side Path & Semantic Index (SMAS01) + upload-time tagging caches
    SmAssetIndex asset_index;
    smrast::asset::Smas02MmapIndex smas02_index;
    uint64_t stat_asset_ambiguous = 0;
    bool asset_tag_active = false;
    struct BufMemBind { uint64_t mem_id = 0; uint64_t off = 0; };
    std::unordered_map<uint64_t, BufMemBind> buf_bind_mem;
    std::unordered_map<uint64_t, std::vector<uint8_t>> buf_cpu_shadows; // static IB/staging copies for O(1) IB slice hashing
    std::unordered_map<uint64_t, uint32_t> img_asset_id;               // img_id -> SMAS01 asset_id (strict O(1) at upload!)
    std::unordered_map<uint64_t, uint64_t> img_content_hash;           // img_id -> stable BCn/pixel mip content hash (Track B universal provenance)
    std::unordered_map<uint64_t, uint32_t> img_content_hash_dim;       // img_id -> min(w,h) of chosen stable mip (prefers lowest >= 64)
    std::unordered_map<uint64_t, uint8_t>  img_content_hash_degen;     // img_id -> 1 if stored mip is constant/zero placeholder
    std::unordered_map<uint64_t, uint64_t> view_to_img_id;             // view_id -> img_id (O(1) CPU mirror)
    SmDsImgViewMap ds_img_views;                                       // ds_id -> binding -> array_idx -> view_id (O(1) CPU mirror)
    struct SmDsBufBinding { uint64_t buf_id = 0; uint64_t off = 0; uint64_t rng = 0; };
    std::unordered_map<uint64_t, std::unordered_map<uint32_t, std::vector<SmDsBufBinding>>> ds_bufs;

    // Universal GPU Render-Graph Shadow Taint Propagation (Zero Heuristics, BDA)
    static constexpr uint32_t TAINT_DS_CAP          = 1048576u;  // 1M descriptor slots (4 MB HOST_VISIBLE)
    static constexpr uint32_t TAINT_PAGES_CAP       = 4194304u;  // 4M x 4KB pages = 16 GB GPU SSBO space (16 MB DEVICE_LOCAL)
    static constexpr uint32_t TAINT_IMG_LUT_CAP     = 1048576u;  // 1M image slots x 16B (16 MB HOST_VISIBLE)
    static constexpr uint32_t TAINT_IMG_PROV_WORDS  = 67108864u; // 64M u32 words (256 MB DEVICE_LOCAL, ~32 full-1080p RTs)
    struct TaintImgSlice { uint32_t base_word = 0u, w = 0u, h = 0u; };
    bool taint_ready = false;
    bool taint_failed = false;
    VkBuffer taint_ds_buf = VK_NULL_HANDLE;
    VkDeviceMemory taint_ds_mem = VK_NULL_HANDLE;
    uint32_t* taint_ds_ptr = nullptr;
    uint64_t taint_ds_bda = 0ull;
    VkBuffer taint_pages_buf = VK_NULL_HANDLE;
    VkDeviceMemory taint_pages_mem = VK_NULL_HANDLE;
    uint64_t taint_pages_bda = 0ull;
    VkBuffer taint_img_lut_buf = VK_NULL_HANDLE;
    VkDeviceMemory taint_img_lut_mem = VK_NULL_HANDLE;
    uint32_t* taint_img_lut_ptr = nullptr;
    uint64_t taint_img_lut_bda = 0ull;
    VkBuffer taint_img_prov_buf = VK_NULL_HANDLE;
    VkDeviceMemory taint_img_prov_mem = VK_NULL_HANDLE;
    uint64_t taint_img_prov_bda = 0ull;
    VkBuffer taint_cur_out_rt_buf = VK_NULL_HANDLE;
    VkDeviceMemory taint_cur_out_rt_mem = VK_NULL_HANDLE;
    uint64_t taint_cur_out_rt_bda = 0ull;
    uint32_t taint_next_page = 1u;
    uint32_t taint_next_img_word = 1u;
    uint32_t taint_prev_max_img_word = 0u;
    uint32_t taint_static_buf_hits = 0u;
    std::unordered_set<uint64_t> taint_bound_ds_ids;
    std::unordered_map<uint64_t, uint32_t> taint_buf_base_page;
    std::unordered_map<uint64_t, uint32_t> taint_raw_buf_cache;
    std::unordered_map<uint64_t, TaintImgSlice> taint_img_slices;
    std::unordered_map<uint32_t, uint32_t> taint_slice_ref_cnt;
    std::vector<uint32_t> taint_img_lut_dirty_slots;
    std::unordered_set<uint64_t> taint_dirty_gpu_bufs;
    std::unordered_set<uint64_t> taint_dirty_imgs;
    std::unordered_set<uint32_t> taint_static_slot_set;
    std::vector<uint32_t> taint_static_slots_sorted;
    bool taint_static_slots_dirty = false;
    struct TaintPipeReflect {
        bool ready = false;
        SmSpirvTaintReflect cs_ref;
        SmSpirvTaintReflect vs_ref;
        SmSpirvTaintReflect fs_ref;
    };
    std::unordered_map<uint64_t, TaintPipeReflect> taint_pipe_reflects;
    std::unordered_map<uint64_t, VkPipeline> taint_comp_pipes;
    std::unordered_map<uint64_t, VkPipeline> taint_gfx_pipes;
    std::vector<VkShaderModule> taint_patched_mods;
    struct IbSliceKey {
        uint64_t ib_id = 0ull;
        uint64_t byte_off = 0ull;
        uint32_t idx_cnt = 0u;
        uint32_t idx_type = 0u; // 0=UINT16, 1=UINT32
        uint64_t content_ver = 0ull;
        bool operator==(const IbSliceKey& o) const {
            return ib_id == o.ib_id && byte_off == o.byte_off && idx_cnt == o.idx_cnt &&
                   idx_type == o.idx_type && content_ver == o.content_ver;
        }
    };
    struct IbSliceKeyHash {
        size_t operator()(const IbSliceKey& k) const {
            uint64_t h = k.ib_id ^ (k.byte_off * 0x9E3779B97F4A7C15ull) ^
                         ((uint64_t)k.idx_cnt << 32u) ^ ((uint64_t)(k.idx_type & 1u) << 63u) ^
                         (k.content_ver * 0xBF58476D1CE4E5B9ull);
            h ^= h >> 33u; h *= 0xff51afd7ed558ccdull; h ^= h >> 33u;
            return static_cast<size_t>(h);
        }
    };
    std::unordered_map<uint64_t, uint64_t> mem_content_ver;
    std::unordered_map<uint64_t, uint64_t> buf_content_ver;
    uint64_t get_buf_content_ver(uint64_t bid) const {
        uint64_t bv = 0ull;
        auto bit = buf_content_ver.find(bid);
        if (bit != buf_content_ver.end()) bv = bit->second;
        auto bmit = buf_bind_mem.find(bid);
        if (bmit != buf_bind_mem.end()) {
            auto mit = mem_content_ver.find(bmit->second.mem_id);
            if (mit != mem_content_ver.end()) bv ^= mit->second * 0x9E3779B97F4A7C15ull;
        }
        return bv;
    }
    struct IbSliceTag { uint64_t hash = 0; uint32_t asset_id = 0; };
    std::unordered_map<IbSliceKey, IbSliceTag, IbSliceKeyHash> ib_slice_cache; // (ib_id, byte_off, cnt, type) -> cached O(1) tag
    std::unordered_set<uint64_t> ib_slice_cached_bufs;                         // buf_ids with active ib_slice_cache entries
    struct AssetUploadLogRec {
        uint64_t hash = 0;
        uint64_t obj_id = 0;
        uint32_t fmt = 0, w = 0, h = 0;
        uint32_t asset_id = 0;
        bool is_ib = false;
    };
    std::vector<AssetUploadLogRec> asset_upload_log;
    uint64_t stat_asset_tex_hashed = 0, stat_asset_tex_hits = 0;
    uint64_t stat_asset_ib_hashed = 0, stat_asset_ib_hits = 0;
    enum class TapPassMode : uint8_t { OFF = 0, NORMAL = 1, ID_PASS = 2, HIDE = 3 };
    VkBuffer tap_staging_buf = VK_NULL_HANDLE;
    VkDeviceMemory tap_staging_mem = VK_NULL_HANDLE;
    uint8_t* tap_staging_ptr = nullptr;
    VkDeviceSize tap_staging_cap = 0;

    VkShaderModule tap_id_fs_mod = VK_NULL_HANDLE;
    VkImage tap_id_img = VK_NULL_HANDLE;
    VkDeviceMemory tap_id_mem = VK_NULL_HANDLE;
    VkImageView tap_id_view = VK_NULL_HANDLE;
    VkImage tap_id_depth_img = VK_NULL_HANDLE;
    VkDeviceMemory tap_id_depth_mem = VK_NULL_HANDLE;
    VkImageView tap_id_depth_view = VK_NULL_HANDLE;
    VkRenderPass tap_id_rp = VK_NULL_HANDLE;
    VkFramebuffer tap_id_fb = VK_NULL_HANDLE;
    uint32_t tap_id_w = 0, tap_id_h = 0;
    VkFormat tap_id_depth_fmt = VK_FORMAT_UNDEFINED;
    std::unordered_map<uint64_t, VkPipeline> tap_id_pipes;

    // Track B: Single-Pass Inline Pixel-Level Asset Provenance + DrawID MRTs via SPIR-V IR (zero heuristics!)
    VkImage tap_asset_img = VK_NULL_HANDLE;
    VkDeviceMemory tap_asset_mem = VK_NULL_HANDLE;
    VkImageView tap_asset_view = VK_NULL_HANDLE;
    VkImage tap_asset_draw_img = VK_NULL_HANDLE;
    VkDeviceMemory tap_asset_draw_mem = VK_NULL_HANDLE;
    VkImageView tap_asset_draw_view = VK_NULL_HANDLE;
    uint32_t tap_asset_w = 0, tap_asset_h = 0;
    std::unordered_map<uint64_t, VkPipeline> tap_asset_pipes;
    struct PatchedFsEntry { VkShaderModule mod = VK_NULL_HANDLE; bool has_asset_tex = false; };
    struct TapAssetFsKey {
        uint64_t skey = 0;
        uint32_t nc = 0;
        bool has_draw_mrt = false;
        std::array<uint32_t, 8> col_fmts{};
        bool operator==(const TapAssetFsKey& o) const {
            return skey == o.skey && nc == o.nc && has_draw_mrt == o.has_draw_mrt && col_fmts == o.col_fmts;
        }
    };
    struct TapAssetFsKeyHash {
        size_t operator()(const TapAssetFsKey& k) const noexcept {
            uint64_t h = k.skey ^ (static_cast<uint64_t>(k.nc) << 32u) ^ (k.has_draw_mrt ? 0xA55E7001ull : 0xA55E7002ull);
            for (uint32_t i = 0; i < 8u; ++i) {
                h ^= static_cast<uint64_t>(k.col_fmts[i]) + 0x9E3779B97F4A7C15ull + (h << 6u) + (h >> 2u);
            }
            return static_cast<size_t>(h);
        }
    };
    std::unordered_map<TapAssetFsKey, PatchedFsEntry, TapAssetFsKeyHash> tap_asset_fs_cache;
    bool sync_faulted = false;
    bool strict_replay = false;
    uint64_t stat_decode_errors = 0;
    std::string active_icd_path;
    std::string active_device_name;
    std::string active_trace_dir;
    std::unordered_map<uint64_t, std::vector<uint32_t>> mod_spv_words;
    std::unordered_map<uint64_t, std::vector<uint32_t>> inline_mod_spv_words;
    std::unordered_map<uint64_t, SmSpirvFsNormalInfo> tap_fs_normal_info;
    std::vector<VkShaderModule> tap_asset_patched_mods;

    struct TapCopyRec {
        uint32_t rp_idx = 0;
        uint32_t att_idx = 0;
        std::string tag;
        uint32_t w = 0, h = 0;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        uint32_t bpp = 4;
        uint64_t staging_off = 0;
        uint64_t bytes = 0;
    };
    struct TapSubmitRec {
        std::vector<std::shared_ptr<const std::vector<uint8_t>>> cbs;
    };
    struct TapFrameState {
        bool active = false;
        TapPassMode pass_mode = TapPassMode::OFF;
        uint64_t fid = 0;
        uint32_t next_rp_idx = 0;
        uint32_t next_draw_id = 0;
        bool in_rp = false;
        bool cur_rp_is_dynamic = false;
        bool cur_rp_suspended = false;
        bool cur_rp_inline_id = false;
        bool inline_id_cleared = false;
        bool inline_asset_cleared = false;
        bool inline_draw_cleared = false;
        bool inline_7mrt_shadow_done = false;
        bool inline_has_7mrt = false;
        std::unordered_set<uint32_t> inline_7mrt_rps;
        uint64_t inline_primary_dep_img = 0;
        uint64_t inline_primary_gbuf_col0_img = 0;
        uint32_t cur_rp_orig_nc = 0;
        VkFormat cur_rp_orig_fmts[SM_REPLAY_TAP_MAX_MRT]{};
        VkFormat cur_rp_dep_fmt = VK_FORMAT_UNDEFINED;
        VkFormat cur_rp_stn_fmt = VK_FORMAT_UNDEFINED;
        uint32_t inline_id_rps = 0;
        uint64_t inline_id_draws = 0;
        uint32_t cur_rp_idx = 0;
        uint32_t cur_rp_w = 0, cur_rp_h = 0;
        uint32_t cur_col_cnt = 0;
        uint64_t cur_col_views[SM_REPLAY_TAP_MAX_MRT]{};
        VkImageLayout cur_col_layouts[SM_REPLAY_TAP_MAX_MRT]{};
        uint64_t cur_dep_view = 0;
        VkImageLayout cur_dep_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        bool preui_captured = false;
        uint32_t id_target_rp = UINT32_MAX;
        uint32_t id_target_draws = 0;
        uint32_t id_target_max_cc = 0;
        uint64_t id_target_dep_img_id = 0;
        bool id_target_is_dynamic = true;
        uint32_t id_target_w = 0, id_target_h = 0;
        VkFormat id_target_depth_fmt = VK_FORMAT_UNDEFINED;
        uint64_t id_depth_copy_idx = UINT64_MAX;
        bool id_color_cleared = false;
        uint32_t id_max_rp = 0;
        uint64_t id_draws_exec = 0;
        uint64_t id_pipes_ok = 0;
        uint64_t id_pipes_fail = 0;
        std::unordered_set<uint32_t> id_target_rps;
        std::unordered_map<uint32_t, size_t> gbuf_copy_slot; // att_idx -> copies[] index (overwrite in-place across multi-bucket GBuffer RPs)
        uint64_t cur_gfx_pipe_id = 0;
        uint64_t cur_comp_pipe_id = 0;
        uint64_t cur_vb0_id = 0;
        uint64_t cur_vb0_off = 0;
        uint64_t cur_ib_id = 0;
        uint64_t cur_ib_off = 0;
        uint32_t cur_ib_type = 0; // VK_INDEX_TYPE_UINT16=0, UINT32=1
        uint8_t cur_pc[256]{};
        uint32_t cur_pc_len = 0;
        uint64_t cur_bound_ds[4]{};
        uint64_t cur_comp_bound_ds[4]{};
        bool cur_comp_pipe_tainted = false;
        bool cur_gfx_pipe_tainted = false;
        bool cur_rp_tainted = false;
        bool cur_rp_any_sw = false;
        TaintImgSlice cur_rp_out_slice{};
        bool cur_rp_out_slice_fresh = false;
        uint32_t cur_rp_out_img_cnt = 0;
        uint64_t cur_rp_out_imgs[SM_REPLAY_TAP_MAX_MRT]{};
        struct TapIndRead {
            uint32_t draw_idx = 0;
            uint64_t buf_id = 0;
            VkDeviceSize off = 0;
            uint32_t stride = 20u;
            uint32_t cnt = 1u;
            uint8_t is_indexed = 1u;
        };
        std::vector<TapIndRead> ind_reads;
        struct ActiveIndCopy {
            uint32_t draw_idx = 0;
            uint32_t rp_idx = 0;
            VkBuffer buf = VK_NULL_HANDLE;
            VkDeviceSize src_off = 0;
            VkDeviceSize dst_off = 0;
            uint32_t copy_bytes = 0;
            uint32_t cmd_stride = 20u;
            uint32_t n_cmds = 1u;
            uint8_t is_indexed = 1u;
            bool copied = false;
        };
        std::vector<ActiveIndCopy> id_ind_copies;
        std::unordered_set<uint32_t> id_ind_copied_rps;
        // Track B: Amortized O(1) live indirect + DEVICE_LOCAL direct Mesh IB provenance capture
        struct TapIndIbDraw {
            uint32_t draw_vec_idx = 0u;
            uint64_t ib_buf_id = 0ull;
            uint64_t ib_off = 0ull;
            uint32_t ib_type = 0u;
            uint64_t ind_buf_id = 0ull;
            uint64_t ind_off = 0ull;
            VkDeviceSize staging_off = 0ull;
        };
        struct TapDirectIbDraw {
            uint32_t draw_vec_idx = 0u;
            uint64_t ib_buf_id = 0ull;
            uint64_t byte_off = 0ull;
            uint32_t idx_cnt = 0u;
            uint32_t ib_type = 0u;
        };
        std::vector<TapIndIbDraw> cur_rp_ind_ib_draws;
        std::vector<TapIndIbDraw> ind_ib_copies;
        std::vector<TapDirectIbDraw> direct_gpu_ib_draws;
        uint64_t staging_cursor = 0;
        std::vector<SmReplayTapRpLog> rps;
        std::vector<SmReplayTapDrawMeta> draws;
        // Per-frame Copy-on-Write DS image-view snapshots (exact for DX11/DXVK mid-frame DS reuse & PushDescriptorSet!)
        SmDsImgViewMap ds_snaps;
        std::unordered_map<uint64_t, std::vector<std::pair<uint32_t, uint8_t>>> ds_ref_draws;
        uint64_t ds_snap_seq = 0ull;
        std::vector<TapCopyRec> copies;
        std::vector<TapSubmitRec> frame_submits;
        std::unordered_set<uint32_t> auto_skip_draws;
        std::unordered_set<uint64_t> auto_skip_vb0;
        std::unordered_set<uint64_t> auto_skip_ib;
        std::unordered_set<uint64_t> auto_skip_ind;
        uint64_t hide_skipped_draws = 0;

        void reset_pass(TapPassMode m) {
            pass_mode = m;
            next_rp_idx = 0;
            next_draw_id = 0;
            in_rp = false;
            cur_rp_is_dynamic = false;
            cur_rp_suspended = false;
            cur_rp_inline_id = false;
            cur_rp_orig_nc = 0;
            cur_rp_dep_fmt = VK_FORMAT_UNDEFINED;
            cur_rp_stn_fmt = VK_FORMAT_UNDEFINED;
            cur_rp_idx = 0;
            cur_rp_w = 0; cur_rp_h = 0;
            cur_col_cnt = 0;
            std::memset(cur_col_views, 0, sizeof(cur_col_views));
            std::memset(cur_col_layouts, 0, sizeof(cur_col_layouts));
            cur_dep_view = 0;
            cur_dep_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            cur_gfx_pipe_id = 0;
            cur_comp_pipe_id = 0;
            cur_vb0_id = 0; cur_vb0_off = 0;
            cur_ib_id = 0; cur_ib_off = 0;
            cur_pc_len = 0;
            std::memset(cur_bound_ds, 0, sizeof(cur_bound_ds));
            std::memset(cur_comp_bound_ds, 0, sizeof(cur_comp_bound_ds));
            cur_comp_pipe_tainted = false;
            cur_gfx_pipe_tainted = false;
            cur_rp_tainted = false;
            cur_rp_any_sw = false;
            cur_rp_out_slice = {};
            cur_rp_out_slice_fresh = false;
            cur_rp_out_img_cnt = 0;
            std::memset(cur_rp_out_imgs, 0, sizeof(cur_rp_out_imgs));
            cur_rp_ind_ib_draws.clear();
            id_color_cleared = false;
        }
        void reset_frame(uint64_t frame_id) {
            active = true;
            fid = frame_id;
            preui_captured = false;
            inline_id_cleared = false;
            inline_asset_cleared = false;
            inline_draw_cleared = false;
            inline_7mrt_shadow_done = false;
            inline_has_7mrt = false;
            inline_7mrt_rps.clear();
            inline_primary_dep_img = 0;
            inline_primary_gbuf_col0_img = 0;
            inline_id_rps = 0;
            inline_id_draws = 0;
            id_target_rp = UINT32_MAX;
            id_target_draws = 0;
            id_target_max_cc = 0;
            id_target_dep_img_id = 0;
            id_target_is_dynamic = true;
            id_target_w = 0; id_target_h = 0;
            id_target_depth_fmt = VK_FORMAT_UNDEFINED;
            id_depth_copy_idx = UINT64_MAX;
            id_target_rps.clear();
            gbuf_copy_slot.clear();
            staging_cursor = 0;
            rps.clear();
            draws.clear();
            ds_snaps.clear();
            ds_ref_draws.clear();
            ds_snap_seq = 0ull;
            ind_reads.clear();
            id_ind_copies.clear();
            id_ind_copied_rps.clear();
            cur_rp_ind_ib_draws.clear();
            ind_ib_copies.clear();
            direct_gpu_ib_draws.clear();
            copies.clear();
            frame_submits.clear();
            auto_skip_draws.clear();
            auto_skip_vb0.clear();
            auto_skip_ib.clear();
            auto_skip_ind.clear();
            hide_skipped_draws = 0;
            reset_pass(TapPassMode::NORMAL);
        }
    } tap_frame;

    // Vulkan function pointers
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    PFN_vkGetDeviceProcAddr gdpa = nullptr;
#define DECL_VK(n) PFN_vk##n n = nullptr
    DECL_VK(CreateInstance); DECL_VK(DestroyInstance); DECL_VK(EnumeratePhysicalDevices);
    DECL_VK(GetPhysicalDeviceProperties);
    DECL_VK(GetPhysicalDeviceMemoryProperties); DECL_VK(GetPhysicalDeviceQueueFamilyProperties);
    DECL_VK(GetPhysicalDeviceFeatures); DECL_VK(GetPhysicalDeviceFeatures2);
    DECL_VK(EnumerateDeviceExtensionProperties); DECL_VK(CreateDevice); DECL_VK(DestroyDevice);
    DECL_VK(GetDeviceQueue); DECL_VK(QueueSubmit); DECL_VK(QueueSubmit2); DECL_VK(QueueBindSparse); DECL_VK(QueueWaitIdle); DECL_VK(DeviceWaitIdle);
    DECL_VK(CreateFence); DECL_VK(DestroyFence); DECL_VK(WaitForFences); DECL_VK(ResetFences); DECL_VK(GetFenceStatus);
    DECL_VK(CreateSemaphore); DECL_VK(DestroySemaphore); DECL_VK(SignalSemaphore); DECL_VK(WaitSemaphores); DECL_VK(GetSemaphoreCounterValue);
    DECL_VK(CreateCommandPool); DECL_VK(DestroyCommandPool); DECL_VK(ResetCommandPool); DECL_VK(AllocateCommandBuffers);
    DECL_VK(ResetCommandBuffer); DECL_VK(BeginCommandBuffer); DECL_VK(EndCommandBuffer);
    DECL_VK(AllocateMemory); DECL_VK(FreeMemory); DECL_VK(MapMemory); DECL_VK(UnmapMemory);
    DECL_VK(CreateBuffer); DECL_VK(DestroyBuffer); DECL_VK(BindBufferMemory); DECL_VK(GetBufferMemoryRequirements);
    DECL_VK(GetBufferDeviceAddress);
    DECL_VK(CreateImage); DECL_VK(DestroyImage); DECL_VK(BindImageMemory); DECL_VK(GetImageMemoryRequirements);
    DECL_VK(CreateImageView); DECL_VK(DestroyImageView);
    DECL_VK(CreateBufferView); DECL_VK(DestroyBufferView);
    DECL_VK(CreateSampler); DECL_VK(DestroySampler);
    DECL_VK(CreateShaderModule); DECL_VK(DestroyShaderModule);
    DECL_VK(CreateDescriptorSetLayout); DECL_VK(DestroyDescriptorSetLayout);
    DECL_VK(CreatePipelineLayout); DECL_VK(DestroyPipelineLayout);
    DECL_VK(CreateRenderPass); DECL_VK(DestroyRenderPass);
    DECL_VK(CreateFramebuffer); DECL_VK(DestroyFramebuffer);
    DECL_VK(CreateGraphicsPipelines); DECL_VK(CreateComputePipelines); DECL_VK(DestroyPipeline);
    DECL_VK(CreatePipelineCache); DECL_VK(DestroyPipelineCache); DECL_VK(GetPipelineCacheData);
    DECL_VK(CreateDescriptorPool); DECL_VK(DestroyDescriptorPool); DECL_VK(AllocateDescriptorSets); DECL_VK(UpdateDescriptorSets);
    DECL_VK(CmdBindPipeline); DECL_VK(CmdBindDescriptorSets); DECL_VK(CmdPushConstants);
    DECL_VK(CmdPushDescriptorSetKHR); DECL_VK(CmdBindVertexBuffers2);
    DECL_VK(CmdSetViewport); DECL_VK(CmdSetScissor); DECL_VK(CmdSetLineWidth);
    DECL_VK(CmdSetViewportWithCount); DECL_VK(CmdSetScissorWithCount);
    DECL_VK(CmdSetLineStippleEXT);
    DECL_VK(CmdSetDepthBias); DECL_VK(CmdSetDepthBias2EXT); DECL_VK(CmdSetBlendConstants); DECL_VK(CmdSetDepthBounds);
    DECL_VK(CmdSetStencilCompareMask); DECL_VK(CmdSetStencilWriteMask); DECL_VK(CmdSetStencilReference);
    DECL_VK(CmdBindVertexBuffers); DECL_VK(CmdBindIndexBuffer);
    DECL_VK(CmdDraw); DECL_VK(CmdDrawIndexed); DECL_VK(CmdDrawIndirect); DECL_VK(CmdDrawIndexedIndirect);
    DECL_VK(CmdDrawIndirectCount); DECL_VK(CmdDrawIndexedIndirectCount);
    DECL_VK(CmdDrawMeshTasksEXT); DECL_VK(CmdDrawMeshTasksIndirectEXT); DECL_VK(CmdDrawMeshTasksIndirectCountEXT);
    DECL_VK(CmdBeginConditionalRenderingEXT); DECL_VK(CmdEndConditionalRenderingEXT);
    DECL_VK(CmdDispatch); DECL_VK(CmdDispatchIndirect);
    DECL_VK(CmdBeginRenderPass); DECL_VK(CmdEndRenderPass);
    DECL_VK(CmdBeginRendering); DECL_VK(CmdEndRendering);
    DECL_VK(CmdPipelineBarrier); DECL_VK(CmdPipelineBarrier2);
    DECL_VK(CmdCopyBuffer); DECL_VK(CmdCopyBufferToImage);
    DECL_VK(CmdCopyImage); DECL_VK(CmdResolveImage);
    DECL_VK(CmdCopyImageToBuffer); DECL_VK(CmdFillBuffer); DECL_VK(CmdUpdateBuffer);
    DECL_VK(CmdClearAttachments); DECL_VK(CmdClearColorImage); DECL_VK(CmdClearDepthStencilImage);
    DECL_VK(CmdBlitImage);
    DECL_VK(CmdSetCullMode); DECL_VK(CmdSetFrontFace); DECL_VK(CmdSetPrimitiveTopology);
    DECL_VK(CmdSetDepthTestEnable); DECL_VK(CmdSetDepthWriteEnable); DECL_VK(CmdSetDepthCompareOp);
    DECL_VK(CmdSetDepthBoundsTestEnable); DECL_VK(CmdSetStencilTestEnable); DECL_VK(CmdSetStencilOp);
    DECL_VK(CmdSetDepthBiasEnable); DECL_VK(CmdSetRasterizerDiscardEnable); DECL_VK(CmdSetPrimitiveRestartEnable);
    DECL_VK(CmdSetFragmentShadingRateKHR);
    DECL_VK(CmdSetColorWriteEnableEXT);
    DECL_VK(CmdSetDiscardRectangleEXT); DECL_VK(CmdSetDiscardRectangleEnableEXT); DECL_VK(CmdSetDiscardRectangleModeEXT);
    DECL_VK(CmdSetVertexInputEXT);
    DECL_VK(CmdSetSampleLocationsEXT); DECL_VK(CmdSetSampleLocationsEnableEXT);
    DECL_VK(CmdSetPatchControlPointsEXT);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
    DECL_VK(CmdSetRasterizationSamplesEXT);
#endif
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
    DECL_VK(CmdSetRenderingAttachmentLocationsKHR);
    DECL_VK(CmdSetRenderingInputAttachmentIndicesKHR);
#endif
    DECL_VK(CreateQueryPool); DECL_VK(DestroyQueryPool); DECL_VK(ResetQueryPool);
    DECL_VK(CmdResetQueryPool); DECL_VK(CmdBeginQuery); DECL_VK(CmdEndQuery);
    DECL_VK(CmdBeginQueryIndexedEXT); DECL_VK(CmdEndQueryIndexedEXT);
    DECL_VK(CmdCopyQueryPoolResults); DECL_VK(CmdWriteTimestamp); DECL_VK(CmdWriteTimestamp2);
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    DECL_VK(CreateAccelerationStructureKHR); DECL_VK(DestroyAccelerationStructureKHR);
    DECL_VK(GetAccelerationStructureDeviceAddressKHR); DECL_VK(GetAccelerationStructureBuildSizesKHR);
    DECL_VK(CmdBuildAccelerationStructuresKHR); DECL_VK(CmdBuildAccelerationStructuresIndirectKHR);
    DECL_VK(CmdCopyAccelerationStructureKHR); DECL_VK(CmdWriteAccelerationStructuresPropertiesKHR);
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
    DECL_VK(CreateRayTracingPipelinesKHR); DECL_VK(GetRayTracingShaderGroupHandlesKHR);
    DECL_VK(CmdTraceRaysKHR); DECL_VK(CmdTraceRaysIndirectKHR);
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
    DECL_VK(CmdTraceRaysIndirect2KHR);
#endif
    DECL_VK(CmdSetRayTracingPipelineStackSizeKHR);
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
    DECL_VK(CreateMicromapEXT); DECL_VK(DestroyMicromapEXT); DECL_VK(CmdBuildMicromapsEXT);
#endif
#undef DECL_VK

    // Recorded handle -> Live handle maps
    std::unordered_map<uint64_t, VkDeviceMemory> mems;
    std::unordered_map<uint64_t, uint8_t*> mapped_ptrs;
    std::unordered_map<uint64_t, std::vector<uint8_t>> mem_shadows;
    std::unordered_map<uint64_t, VkDeviceSize> mem_sizes;
    std::unordered_map<uint64_t, uint32_t> mem_mtis;
    std::unordered_set<uint64_t> mem_is_ded_img;
    std::unordered_map<uint64_t, VkBuffer> bufs;
    std::unordered_map<uint64_t, VkDeviceSize> buf_sizes;
    std::unordered_map<uint64_t, VkImage> imgs;
    std::unordered_map<uint64_t, VkImageCreateFlags> img_flags;
    struct ImgMeta {
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        uint32_t mips = 1;
        uint32_t layers = 1;
        bool can_xfer_dst = false;
        uint32_t w = 0;
        uint32_t h = 0;
        uint32_t samples = 1;
        bool is_swapchain = false;
        bool can_xfer_src = false;
        uint32_t orig_usage = 0;
        uint32_t orig_flags = 0;
        uint32_t write_ops = 0; // bit0=CpyBufToImg, 1=CpyImg, 2=Blit, 3=Resolve, 4=RT, 5=StorageImg, 6=ClearCol, 7=Sparse, 8=HostMem
        uint32_t last_fail_reason = 0; // 1=fmt_unsupported, 2=no_cpu_buf, 3=oob, 4=hash0
    };
    std::unordered_map<uint64_t, ImgMeta> img_metas;
    struct ViewMeta {
        uint64_t img_id = 0;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        uint32_t base_mip = 0;
        uint32_t base_layer = 0;
    };
    std::unordered_map<uint64_t, ViewMeta> view_metas;
    struct RpMeta {
        std::vector<VkFormat> att_fmts;
        std::vector<VkImageLayout> att_final_layouts;
        std::vector<int32_t> col_idxs;
        int32_t dep_idx = -1;
    };
    std::unordered_map<uint64_t, RpMeta> rp_metas;
    struct FbMeta {
        uint32_t w = 0;
        uint32_t h = 0;
        std::vector<uint64_t> view_ids;
    };
    std::unordered_map<uint64_t, FbMeta> fb_metas;
    std::unordered_map<uint64_t, uint64_t> mod_spv_hash;
    std::unordered_map<uint64_t, uint64_t> inline_mod_spv_hash;
    struct PipeMeta {
        uint64_t vs_hash = 0;
        uint64_t fs_hash = 0;
        bool blend0 = false;
        bool depth_write = false;
        bool is_mesh = false;
    };
    std::unordered_map<uint64_t, PipeMeta> pipe_metas;
    struct ImgMemBind { uint64_t mid; VkDeviceSize lo; VkDeviceSize hi; VkDeviceMemory ded_mem; };
    std::unordered_map<uint64_t, ImgMemBind> img_bound_mem;
    std::unordered_map<uint64_t, std::vector<std::pair<VkDeviceSize, VkDeviceSize>>> mem_img_ranges;
    std::unordered_map<uint64_t, VkImageView> views;
    std::unordered_map<uint64_t, VkBufferView> bviews;
    std::unordered_map<uint64_t, VkSampler> samps;
    std::unordered_map<uint64_t, VkShaderModule> mods;
    std::unordered_map<uint64_t, VkShaderModule> inline_mods;
    std::unordered_map<uint64_t, VkDescriptorSetLayout> dsls;
    std::unordered_map<uint64_t, VkPipelineLayout> pls;
    std::unordered_map<uint64_t, VkRenderPass> rps;
    std::unordered_map<uint64_t, VkFramebuffer> fbs;
    std::unordered_map<uint64_t, VkPipeline> pipes;
    std::unordered_map<uint64_t, VkSampleCountFlagBits> pipe_dyn_samples;
    std::unordered_map<uint64_t, VkDescriptorSet> dss;
    std::unordered_map<uint64_t, VkQueryPool> qpools;
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    std::unordered_map<uint64_t, VkAccelerationStructureKHR> asses;
    std::unordered_map<uint64_t, uint64_t> as_sizes;
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
    std::unordered_map<uint64_t, VkMicromapEXT> micromaps;
#endif
    // Cross-ICD 32-byte SBT handle substitution map (captured handle -> live ICD handle)
    uint32_t sbt_handle_sz = 32u;
    std::unordered_map<std::string, std::vector<uint8_t>> sbt_remap;
    // Growable target-sized scratch buffer for cross-ICD AS builds (never overruns!)
    VkBuffer rt_scratch_buf = VK_NULL_HANDLE;
    VkDeviceMemory rt_scratch_mem = VK_NULL_HANDLE;
    VkDeviceSize rt_scratch_cap = 0;
    VkDeviceAddress rt_scratch_bda = 0;

    VkDeviceAddress ensure_rt_scratch(VkDeviceSize need) {
        if (need == 0) return 0;
        need = (need + 4095ull) & ~4095ull;
        if (rt_scratch_cap >= need && rt_scratch_bda) return rt_scratch_bda;
        flush_pending_cbs();
        if (rt_scratch_buf) { DestroyBuffer(dev, rt_scratch_buf, nullptr); rt_scratch_buf = VK_NULL_HANDLE; }
        if (rt_scratch_mem) { FreeMemory(dev, rt_scratch_mem, nullptr); rt_scratch_mem = VK_NULL_HANDLE; }
        rt_scratch_cap = 0; rt_scratch_bda = 0;
        VkDeviceSize alloc_sz = std::max<VkDeviceSize>(need, 16ull * 1024ull * 1024ull);
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, alloc_sz,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        if (CreateBuffer(dev, &bci, nullptr, &rt_scratch_buf) != VK_SUCCESS) return 0;
        VkMemoryRequirements mr{}; GetBufferMemoryRequirements(dev, rt_scratch_buf, &mr);
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, mr.size, find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
        if (AllocateMemory(dev, &mai, nullptr, &rt_scratch_mem) != VK_SUCCESS) return 0;
        if (BindBufferMemory(dev, rt_scratch_buf, rt_scratch_mem, 0) != VK_SUCCESS) return 0;
        if (GetBufferDeviceAddress) {
            VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, rt_scratch_buf};
            rt_scratch_bda = GetBufferDeviceAddress(dev, &ai);
        }
        rt_scratch_cap = alloc_sz;
        return rt_scratch_bda;
    }

    void patch_sbt_handles(uint8_t* data, size_t len) {
        if (sbt_remap.empty() || sbt_handle_sz == 0 || len < sbt_handle_sz) return;
        const size_t hsz = sbt_handle_sz;
        for (size_t off = 0; off + hsz <= len; off += 16u) {
            std::string key(reinterpret_cast<const char*>(data + off), hsz);
            auto it = sbt_remap.find(key);
            if (it != sbt_remap.end() && it->second.size() == hsz) {
                std::memcpy(data + off, it->second.data(), hsz);
                stat_sbt_patched++;
                if (hsz > 16u) off += (hsz - 16u);
            }
        }
    }

    std::unordered_map<uint64_t, std::vector<uint8_t>> cb_cache;
    std::unordered_map<VkImage, VkImageLayout> img_layouts;
    struct ImgSubresKey {
        VkImage img = VK_NULL_HANDLE;
        uint32_t mip = 0u;
        uint32_t layer = 0u;
        bool operator==(const ImgSubresKey& o) const noexcept {
            return img == o.img && mip == o.mip && layer == o.layer;
        }
    };
    struct ImgSubresKeyHash {
        size_t operator()(const ImgSubresKey& k) const noexcept {
            return static_cast<size_t>(reinterpret_cast<uintptr_t>(k.img) ^
                                       (static_cast<uint64_t>(k.mip) * 0x9E3779B97F4A7C15ull) ^
                                       (static_cast<uint64_t>(k.layer) * 0xBF58476D1CE4E5B9ull));
        }
    };
    std::unordered_map<ImgSubresKey, VkImageLayout, ImgSubresKeyHash> img_subres_layouts;
    void set_img_layout_range(VkImage im, const VkImageSubresourceRange& r, VkImageLayout nl) {
        if (!im) return;
        const uint32_t max_mips = (r.levelCount == VK_REMAINING_MIP_LEVELS) ? 16u : std::min<uint32_t>(r.levelCount, 16u);
        const uint32_t max_lays = (r.layerCount == VK_REMAINING_ARRAY_LAYERS) ? 8u : std::min<uint32_t>(r.layerCount, 8u);
        if (r.baseMipLevel == 0u && r.baseArrayLayer == 0u) img_layouts[im] = nl;
        for (uint32_t m = 0; m < max_mips; ++m) {
            for (uint32_t l = 0; l < max_lays; ++l) {
                img_subres_layouts[{im, r.baseMipLevel + m, r.baseArrayLayer + l}] = nl;
            }
        }
    }
    VkImageLayout get_img_layout_subres(VkImage im, uint32_t mip, uint32_t layer, VkImageLayout fallback) const {
        auto sit = img_subres_layouts.find({im, mip, layer});
        if (sit != img_subres_layouts.end() && sit->second != VK_IMAGE_LAYOUT_UNDEFINED) return sit->second;
        auto lit = img_layouts.find(im);
        if (lit != img_layouts.end() && lit->second != VK_IMAGE_LAYOUT_UNDEFINED) return lit->second;
        return fallback;
    }
    void erase_img_layouts(VkImage im) {
        img_layouts.erase(im);
        for (auto it = img_subres_layouts.begin(); it != img_subres_layouts.end(); ) {
            if (it->first.img == im) it = img_subres_layouts.erase(it);
            else ++it;
        }
    }

    // Cross-GPU BDA relocation table ([rec_start, rec_end) -> live_start)
    struct BdaRange { uint64_t rec_start, rec_end, live_start; };
    std::vector<BdaRange> bda_ranges;
    uint64_t bda_min_rec = UINT64_MAX, bda_max_rec = 0;

    void register_bda(uint64_t rec_bda, uint64_t sz, uint64_t live_bda) {
        if (rec_bda == 0 || live_bda == 0) return;
        uint64_t eff_sz = sz ? sz : 65536ull;
        uint64_t rec_end = rec_bda + eff_sz;
        for (auto& r : bda_ranges) {
            if (r.rec_start == rec_bda) {
                r.rec_end = std::max(r.rec_end, rec_end);
                r.live_start = live_bda;
                bda_max_rec = std::max(bda_max_rec, r.rec_end);
                return;
            }
        }
        bda_ranges.push_back({rec_bda, rec_end, live_bda});
        bda_min_rec = std::min(bda_min_rec, rec_bda);
        bda_max_rec = std::max(bda_max_rec, rec_end);
    }

    void relocate_bda_bytes(uint8_t* data, size_t len) const {
        if (bda_ranges.empty() || len < 8) return;
        for (size_t off = 0; off + 8 <= len; off += 4) {
            uint64_t v = 0;
            std::memcpy(&v, data + off, 8);
            if (v < bda_min_rec || v >= bda_max_rec) continue;
            for (const auto& r : bda_ranges) {
                if (v >= r.rec_start && v < r.rec_end) {
                    uint64_t nv = r.live_start + (v - r.rec_start);
                    std::memcpy(data + off, &nv, 8);
                    off += 4; // skip high half of relocated u64
                    break;
                }
            }
        }
    }

    uint32_t find_mem_type(uint32_t bits, VkMemoryPropertyFlags req) const {
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & req) == req)) return i;
        }
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if (bits & (1u << i)) return i;
        }
        return 0u;
    }

    // Prefer HOST_CACHED for GPU->CPU readback buffers (avoids 2000x slower uncached WC reads on NVIDIA!)
    uint32_t find_mem_type_readback(uint32_t bits) const {
        const VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                             VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((bits & (1u << i)) && ((mem_props.memoryTypes[i].propertyFlags & cached) == cached)) return i;
        }
        return find_mem_type(bits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }

    void init_asset_index() {
        asset_index.clear();
        smas02_index.close();
        stat_asset_ambiguous = 0;
        asset_tag_active = false;
        if (!tap_cfg.asset_index_path.empty()) {
            if (smrast::asset::Smas02MmapIndex::is_smas02_file(tap_cfg.asset_index_path)) {
                std::string err;
                if (smas02_index.open(tap_cfg.asset_index_path, true, &err)) {
                    asset_tag_active = true;
                    const auto& info = smas02_index.info();
                    for (uint32_t aid = 1u; aid <= info.asset_count; ++aid) {
                        smrast::asset::Smas02AssetView av{};
                        if (!smas02_index.get_asset(aid, av)) continue;
                        std::string gname;
                        if (av.group_id > 0u) {
                            smrast::asset::Smas02GroupView gv{};
                            if (smas02_index.get_group(av.group_id, gv)) gname = std::string(gv.name);
                        }
                        asset_index.add_asset(std::string(av.path), gname, av.asset_kind, av.flags);
                    }
                    for (const auto& sub : tap_cfg.hide_asset_substrs) {
                        auto matched = asset_index.match_substr(sub);
                        tap_cfg.skip_asset_ids.insert(matched.begin(), matched.end());
                    }
                    printf("[smrast_replay --asset-index] Mmap'd SMAS02 %s: game=%s build=%s rev=%llu assets=%u groups=%u buckets=%u max_probe=%u sha256=%s\n",
                           tap_cfg.asset_index_path.c_str(), info.game_id.c_str(), info.build_id.c_str(),
                           (unsigned long long)info.database_revision, info.asset_count, info.group_count,
                           info.bucket_count, info.max_probe, info.sha256_hex.c_str());
                    fflush(stdout);
                } else {
                    fprintf(stderr, "[smrast_replay --asset-index] ERROR: failed to open SMAS02 %s: %s\n",
                            tap_cfg.asset_index_path.c_str(), err.c_str());
                }
            } else if (asset_index.load(tap_cfg.asset_index_path)) {
                asset_tag_active = true;
                for (const auto& sub : tap_cfg.hide_asset_substrs) {
                    auto matched = asset_index.match_substr(sub);
                    tap_cfg.skip_asset_ids.insert(matched.begin(), matched.end());
                }
                printf("[smrast_replay --asset-index] Loaded SMAS01_LEGACY %s: assets=%zu tex_hashes=%zu ib_hashes=%zu hide_matched=%zu\n",
                       tap_cfg.asset_index_path.c_str(), asset_index.asset_count(),
                       asset_index.tex_hash_count(), asset_index.ib_hash_count(), tap_cfg.skip_asset_ids.size());
                fflush(stdout);
            } else {
                fprintf(stderr, "[smrast_replay --asset-index] WARN: failed to load %s\n", tap_cfg.asset_index_path.c_str());
            }
        }
        if (!tap_cfg.dump_asset_catalog_path.empty()) asset_tag_active = true;
        if (tap_cfg.asset_mrt_enabled) asset_tag_active = true;
    }

    uint32_t lookup_tex_asset_o1(uint64_t h) {
        if (smas02_index.is_open()) {
            auto r = smas02_index.lookup(h, SmAssetFingerprintKind::TexMipV2);
            if (!r.found) return 0u;
            if (r.evidence == smrast::common::EvidenceClass::Ambiguous) { stat_asset_ambiguous++; return 0u; }
            return r.first_asset_id;
        }
        return asset_index.lookup_tex(h);
    }

    uint32_t lookup_ib_asset_o1(uint64_t h) {
        if (smas02_index.is_open()) {
            auto r = smas02_index.lookup(h, SmAssetFingerprintKind::NativeGpuIb);
            if (!r.found) r = smas02_index.lookup(h, SmAssetFingerprintKind::CanonicalGlbIb);
            if (!r.found) r = smas02_index.lookup(h, SmAssetFingerprintKind::RawBufV1);
            if (!r.found) return 0u;
            if (r.evidence == smrast::common::EvidenceClass::Ambiguous) { stat_asset_ambiguous++; return 0u; }
            return r.first_asset_id;
        }
        return asset_index.lookup_ib(h);
    }

    const uint8_t* get_buf_cpu_bytes(uint64_t bid, size_t& out_avail) const {
        auto bit = buf_bind_mem.find(bid);
        if (bit != buf_bind_mem.end()) {
            auto sit = mem_shadows.find(bit->second.mem_id);
            if (sit != mem_shadows.end() && bit->second.off < sit->second.size()) {
                out_avail = sit->second.size() - (size_t)bit->second.off;
                return sit->second.data() + bit->second.off;
            }
        }
        auto csit = buf_cpu_shadows.find(bid);
        if (csit != buf_cpu_shadows.end() && !csit->second.empty()) {
            out_avail = csit->second.size();
            return csit->second.data();
        }
        out_avail = 0;
        return nullptr;
    }

    static bool is_degenerate_mip_bytes(const uint8_t* src, size_t src_bytes,
                                        uint32_t mw, uint32_t mh, uint32_t bw, uint32_t bh,
                                        uint32_t bbytes, uint32_t row_pitch_bytes) {
        if (!src || mw == 0u || mh == 0u || bw == 0u || bh == 0u || bbytes == 0u) return true;
        const uint32_t bx = (mw + bw - 1u) / bw;
        const uint32_t by = (mh + bh - 1u) / bh;
        const size_t tight_row = static_cast<size_t>(bx) * bbytes;
        const size_t pitch = (row_pitch_bytes >= tight_row) ? static_cast<size_t>(row_pitch_bytes) : tight_row;
        if (by == 0u || static_cast<size_t>(by - 1u) * pitch + tight_row > src_bytes) return true;
        // Exact constant-block check: early-exits on the very first differing block on any real texture (<5ns).
        // Prevents UE4/UE5 all-zero/solid-placeholder tail mips (e.g. 32x32) from overwriting real resident mips.
        const uint8_t* blk0 = src;
        for (uint32_t r = 0u; r < by; ++r) {
            const uint8_t* row = src + static_cast<size_t>(r) * pitch;
            for (uint32_t c = 0u; c < bx; ++c) {
                if (std::memcmp(row + static_cast<size_t>(c) * bbytes, blk0, bbytes) != 0) return false;
            }
        }
        return true;
    }

    static bool should_replace_content_hash(uint32_t old_dim, uint8_t old_degen,
                                            uint32_t new_dim, uint8_t new_degen) {
        if (old_dim == 0u) return true;
        if (old_degen && !new_degen) return true;
        if (!old_degen && new_degen) return false;
        // Streaming-invariant stable mip selection: prefer smallest non-degenerate resident mip >= 64x64
        // (avoids UE4/UE5 shared/placeholder 32x32 tail mips while staying invariant across high-mip streaming).
        if (old_dim < 64u) return new_dim >= old_dim;
        return (new_dim >= 64u && new_dim <= old_dim);
    }

    void tag_copy_buf_to_img_assets(uint64_t src_buf_id, uint64_t dst_img_id, uint32_t reg_cnt, const VkBufferImageCopy* regs) {
        if (!asset_tag_active || !regs || reg_cnt == 0u) return;
        auto imit = img_metas.find(dst_img_id);
        if (imit == img_metas.end()) return;
        imit->second.write_ops |= (1u << 0u);
        uint32_t bw = 0u, bh = 0u, bbytes = 0u;
        if (!sm_asset_vk_format_block_info((uint32_t)imit->second.fmt, bw, bh, bbytes)) {
            imit->second.last_fail_reason = 1u;
            return;
        }
        size_t avail = 0;
        const uint8_t* base = get_buf_cpu_bytes(src_buf_id, avail);
        if (!base || avail == 0) {
            imit->second.last_fail_reason = 2u;
            return;
        }
        for (uint32_t i = 0; i < reg_cnt; ++i) {
            const auto& r = regs[i];
            if (r.bufferOffset >= avail) { imit->second.last_fail_reason = 3u; continue; }
            const uint32_t mw = r.imageExtent.width ? r.imageExtent.width : std::max(1u, imit->second.w >> r.imageSubresource.mipLevel);
            const uint32_t mh = r.imageExtent.height ? r.imageExtent.height : std::max(1u, imit->second.h >> r.imageSubresource.mipLevel);
            const uint32_t row_pitch = r.bufferRowLength ? (((r.bufferRowLength + bw - 1u) / bw) * bbytes) : 0u;
            const uint64_t h = sm_asset_hash_tex_mip(base + r.bufferOffset, avail - (size_t)r.bufferOffset,
                                                     mw, mh, bw, bh, bbytes, row_pitch);
            if (h == 0ull) { imit->second.last_fail_reason = 4u; continue; }
            stat_asset_tex_hashed++;
            const uint8_t degen = is_degenerate_mip_bytes(base + r.bufferOffset, avail - (size_t)r.bufferOffset,
                                                          mw, mh, bw, bh, bbytes, row_pitch) ? 1u : 0u;
            const uint32_t dim = std::min(mw, mh);
            uint32_t& old_dim = img_content_hash_dim[dst_img_id];
            uint8_t& old_degen = img_content_hash_degen[dst_img_id];
            if (should_replace_content_hash(old_dim, old_degen, dim, degen)) {
                img_content_hash[dst_img_id] = h;
                old_dim = dim;
                old_degen = degen;
            }
            const uint32_t aid = lookup_tex_asset_o1(h);
            if (aid != 0u) {
                if (img_asset_id[dst_img_id] == 0u) img_asset_id[dst_img_id] = aid;
                stat_asset_tex_hits++;
            }
            if (!tap_cfg.dump_asset_catalog_path.empty() && asset_upload_log.size() < 200000u) {
                asset_upload_log.push_back({h, dst_img_id, (uint32_t)imit->second.fmt, mw, mh, aid, false});
            }
        }
    }

    IbSliceTag resolve_ib_slice_asset(uint64_t ib_id, uint64_t ib_off, uint32_t first_idx, uint32_t cnt, uint32_t idx_type) {
        if (!asset_tag_active || ib_id == 0ull || cnt < 3u) return {};
        const uint32_t tbit = (idx_type == 1u) ? 1u : 0u;
        const size_t elem_sz = tbit ? 4u : 2u;
        const uint64_t byte_off = ib_off + (uint64_t)first_idx * (uint64_t)elem_sz;
        const IbSliceKey k{ib_id, byte_off, cnt, tbit, get_buf_content_ver(ib_id)};
        auto it = ib_slice_cache.find(k);
        if (it != ib_slice_cache.end()) return it->second;
        IbSliceTag tag{};
        size_t avail = 0;
        const uint8_t* base = get_buf_cpu_bytes(ib_id, avail);
        const size_t need = (size_t)cnt * elem_sz;
        if (!base || byte_off >= avail || need > avail - (size_t)byte_off) {
            return tag; // DEVICE_LOCAL Mega-IB: resolved once via batched GPU head+tail readback in tap_finish_frame
        }
        tag.hash = tbit
            ? sm_asset_hash_ib_slice_u32(reinterpret_cast<const uint32_t*>(base + byte_off), cnt)
            : sm_asset_hash_ib_slice_u16(reinterpret_cast<const uint16_t*>(base + byte_off), cnt);
        if (tag.hash != 0ull) {
            stat_asset_ib_hashed++;
            // Skip trivial quad/box primitives (<16 triangles, e.g. 6-idx fullscreen/Nanite quads colliding with /Engine/BasicShapes/Plane)
            if (cnt >= 48u) {
                tag.asset_id = lookup_ib_asset_o1(tag.hash);
                if (tag.asset_id != 0u) stat_asset_ib_hits++;
            }
            if (!tap_cfg.dump_asset_catalog_path.empty() && asset_upload_log.size() < 200000u) {
                asset_upload_log.push_back({tag.hash, ib_id, tbit, cnt, first_idx, tag.asset_id, true});
            }
        }
        ib_slice_cache[k] = tag;
        ib_slice_cached_bufs.insert(ib_id);
        return tag;
    }

    void invalidate_ib_slice_cache_range(uint64_t dst_buf_id, uint64_t dst_off, uint64_t sz) {
        if (ib_slice_cached_bufs.count(dst_buf_id) == 0u || sz == 0ull) return;
        const uint64_t dst_end = dst_off + sz;
        bool any_left = false;
        for (auto it = ib_slice_cache.begin(); it != ib_slice_cache.end(); ) {
            if (it->first.ib_id == dst_buf_id) {
                const uint64_t s_beg = it->first.byte_off;
                const uint64_t s_end = s_beg + (uint64_t)it->first.idx_cnt * (it->first.idx_type ? 4ull : 2ull);
                if (s_beg < dst_end && dst_off < s_end) {
                    it = ib_slice_cache.erase(it);
                    continue;
                }
                any_left = true;
            }
            ++it;
        }
        if (!any_left) ib_slice_cached_bufs.erase(dst_buf_id);
    }

    void dump_asset_catalog_if_needed() const {
        if (!asset_tag_active) return;
        printf("[smrast_replay --asset-index] O(1) Tagging summary: tex_hashed=%llu (hits=%llu, tagged_imgs=%zu), ib_hashed=%llu (hits=%llu)\n",
               (unsigned long long)stat_asset_tex_hashed, (unsigned long long)stat_asset_tex_hits,
               img_asset_id.size(), (unsigned long long)stat_asset_ib_hashed, (unsigned long long)stat_asset_ib_hits);
        if (tap_cfg.dump_asset_catalog_path.empty()) return;
        FILE* f = fopen(tap_cfg.dump_asset_catalog_path.c_str(), "w");
        if (!f) return;
        fprintf(f, "{\"tex_hashed\":%llu,\"tex_hits\":%llu,\"ib_hashed\":%llu,\"ib_hits\":%llu,\"uploads\":[\n",
                (unsigned long long)stat_asset_tex_hashed, (unsigned long long)stat_asset_tex_hits,
                (unsigned long long)stat_asset_ib_hashed, (unsigned long long)stat_asset_ib_hits);
        for (size_t i = 0; i < asset_upload_log.size(); ++i) {
            const auto& r = asset_upload_log[i];
            const SmAssetEntry* ae = r.asset_id ? asset_index.get(r.asset_id) : nullptr;
            fprintf(f, "  {\"kind\":\"%s\",\"hash\":\"%016llx\",\"obj\":\"%016llx\",\"fmt\":%u,\"w\":%u,\"h\":%u,\"asset_id\":%u,\"path\":\"%s\",\"group\":\"%s\"}%s\n",
                    r.is_ib ? "ib" : "tex", (unsigned long long)r.hash, (unsigned long long)r.obj_id,
                    r.fmt, r.w, r.h, r.asset_id,
                    ae ? ae->path.c_str() : "", ae ? ae->group.c_str() : "",
                    (i + 1 < asset_upload_log.size()) ? "," : "");
        }
        fprintf(f, "]}\n");
        fclose(f);
    }

    bool init(const std::string& icd_path, uint32_t gpu_index = 0, const std::string& calllog_dir = "") {
        lib = dlopen(icd_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!lib) { fprintf(stderr, "[replay] dlopen(%s) failed: %s\n", icd_path.c_str(), dlerror()); return false; }
        gipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vk_icdGetInstanceProcAddr");
        if (!gipa) gipa = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
        if (!gipa) return false;
        CreateInstance = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
        if (!CreateInstance) return false;

        std::string app_name = "smrast_replay", eng_name = "smrast";
        uint32_t app_ver = 1u, eng_ver = 1u, api_ver = VK_API_VERSION_1_3;
        if (!calllog_dir.empty()) {
            FILE* af = fopen((calllog_dir + "/app_info.json").c_str(), "rb");
            if (af) {
                char buf[2048]{};
                size_t n = fread(buf, 1, sizeof(buf) - 1, af);
                fclose(af);
                std::string s(buf, n);
                auto read_jstr = [&](const char* key, std::string& out) {
                    std::string k = std::string("\"") + key + "\":\"";
                    size_t p = s.find(k);
                    if (p == std::string::npos) return;
                    p += k.size();
                    std::string v;
                    while (p < s.size() && s[p] != '"') {
                        if (s[p] == '\\' && p + 1 < s.size()) ++p;
                        v.push_back(s[p++]);
                    }
                    if (!v.empty()) out = v;
                };
                auto read_ju32 = [&](const char* key, uint32_t& out) {
                    std::string k = std::string("\"") + key + "\":";
                    size_t p = s.find(k);
                    if (p == std::string::npos) return;
                    p += k.size();
                    out = (uint32_t)strtoul(s.c_str() + p, nullptr, 10);
                };
                read_jstr("app_name", app_name);
                read_ju32("app_version", app_ver);
                read_jstr("engine_name", eng_name);
                read_ju32("engine_version", eng_ver);
                uint32_t rec_api = 0u;
                read_ju32("api_version", rec_api);
                if (rec_api > api_ver) api_ver = rec_api;
                if (strstr(eng_name.c_str(), "vkd3d") != nullptr) is_vkd3d_trace = true;
                printf("[smrast_replay] AppInfo: app='%s' (v%u) engine='%s' (v%u) api=0x%x\n",
                       app_name.c_str(), app_ver, eng_name.c_str(), eng_ver, api_ver);
            }
        }
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, app_name.c_str(), app_ver, eng_name.c_str(), eng_ver, api_ver};
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &ai, 0, nullptr, 0, nullptr};
        if (CreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return false;

#define LOAD_I(n) n = (PFN_vk##n)gipa(inst, "vk" #n)
        LOAD_I(DestroyInstance); LOAD_I(EnumeratePhysicalDevices);
        LOAD_I(GetPhysicalDeviceProperties);
        LOAD_I(GetPhysicalDeviceMemoryProperties); LOAD_I(GetPhysicalDeviceQueueFamilyProperties);
        LOAD_I(GetPhysicalDeviceFeatures); LOAD_I(GetPhysicalDeviceFeatures2);
        LOAD_I(EnumerateDeviceExtensionProperties); LOAD_I(CreateDevice);
        gdpa = (PFN_vkGetDeviceProcAddr)gipa(inst, "vkGetDeviceProcAddr");
#undef LOAD_I
        uint32_t pdc = 0;
        if (EnumeratePhysicalDevices(inst, &pdc, nullptr) != VK_SUCCESS || pdc == 0) return false;
        std::vector<VkPhysicalDevice> pds(pdc);
        if (EnumeratePhysicalDevices(inst, &pdc, pds.data()) != VK_SUCCESS || pdc == 0) return false;
        uint32_t sel_pd = (gpu_index < pdc) ? gpu_index : 0u;
        pd = pds[sel_pd];
        if (GetPhysicalDeviceProperties) {
            VkPhysicalDeviceProperties props{};
            GetPhysicalDeviceProperties(pd, &props);
            gpu_name = props.deviceName;
        }
        GetPhysicalDeviceMemoryProperties(pd, &mem_props);

        qf_idx = 0;
        if (GetPhysicalDeviceQueueFamilyProperties) {
            uint32_t qfc = 0;
            GetPhysicalDeviceQueueFamilyProperties(pd, &qfc, nullptr);
            std::vector<VkQueueFamilyProperties> qfps(qfc);
            if (qfc) {
                GetPhysicalDeviceQueueFamilyProperties(pd, &qfc, qfps.data());
                bool found_sparse = false;
                for (uint32_t i = 0; i < qfc; ++i) {
                    VkQueueFlags want = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_SPARSE_BINDING_BIT;
                    if ((qfps[i].queueFlags & want) == want) {
                        qf_idx = i; found_sparse = true; break;
                    }
                }
                if (!found_sparse) {
                    for (uint32_t i = 0; i < qfc; ++i) {
                        if ((qfps[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
                            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
                            qf_idx = i; break;
                        }
                    }
                }
                if (qf_idx < qfc && qfps[qf_idx].queueCount > 0) {
                    num_hw_queues = std::min<uint32_t>(qfps[qf_idx].queueCount, 4u);
                }
            }
        }

        // Auto-negotiate all supported DXVK 2.x + vkd3d-proton (DX12) device extensions & Vulkan 1.3 features
        // so replay works identically on BOTH libvulkan_smrast.so AND Native Hardware Vulkan ICDs!
        std::unordered_set<std::string> avail_exts;
        if (EnumerateDeviceExtensionProperties) {
            uint32_t ec = 0;
            if (EnumerateDeviceExtensionProperties(pd, nullptr, &ec, nullptr) == VK_SUCCESS && ec > 0) {
                std::vector<VkExtensionProperties> eps(ec);
                if (EnumerateDeviceExtensionProperties(pd, nullptr, &ec, eps.data()) == VK_SUCCESS) {
                    for (const auto& e : eps) avail_exts.insert(e.extensionName);
                }
            }
        }
        const char* want_exts[] = {
            VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME,
            VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME,
            VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME,
            VK_EXT_IMAGE_SLICED_VIEW_OF_3D_EXTENSION_NAME,
            VK_EXT_ROBUSTNESS_2_EXTENSION_NAME,
            VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME,
            VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME,
            VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME,
            VK_EXT_PROVOKING_VERTEX_EXTENSION_NAME,
            VK_EXT_LINE_RASTERIZATION_EXTENSION_NAME,
            VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME,
            VK_EXT_EXTENDED_DYNAMIC_STATE_2_EXTENSION_NAME,
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
            VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME,
#endif
            VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME,
            VK_EXT_SHADER_STENCIL_EXPORT_EXTENSION_NAME,
            VK_EXT_NON_SEAMLESS_CUBE_MAP_EXTENSION_NAME,
            VK_EXT_BORDER_COLOR_SWIZZLE_EXTENSION_NAME,
            VK_KHR_MAINTENANCE_5_EXTENSION_NAME,
            VK_EXT_MUTABLE_DESCRIPTOR_TYPE_EXTENSION_NAME,
            VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME,
            VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME,
            VK_EXT_DEPTH_BIAS_CONTROL_EXTENSION_NAME,
            VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME,
            VK_EXT_MESH_SHADER_EXTENSION_NAME,
            VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME,
            VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME,
            VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME,
            VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME,
            VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME,
            VK_NV_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME,
            VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME,
            VK_NV_SHADER_SUBGROUP_PARTITIONED_EXTENSION_NAME,
            VK_EXT_COLOR_WRITE_ENABLE_EXTENSION_NAME,
            VK_EXT_DISCARD_RECTANGLES_EXTENSION_NAME,
            VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME,
            VK_EXT_SAMPLE_LOCATIONS_EXTENSION_NAME,
#ifdef VK_EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_EXTENSION_NAME
            VK_EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_EXTENSION_NAME,
#endif
#ifdef VK_KHR_MAINTENANCE_6_EXTENSION_NAME
            VK_KHR_MAINTENANCE_6_EXTENSION_NAME,
#endif
#ifdef VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME
            VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME,
#endif
#ifdef VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME
            VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME,
#endif
#ifdef VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME
            VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME,
#endif
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
            VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME,
#endif
#ifdef VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME
            VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
#endif
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
            VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
            VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
#endif
#ifdef VK_KHR_RAY_QUERY_EXTENSION_NAME
            VK_KHR_RAY_QUERY_EXTENSION_NAME,
#endif
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
            VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME,
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
            VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME,
#endif
        };
        std::vector<const char*> en_exts;
        for (const char* e : want_exts) {
            if (avail_exts.count(e)) en_exts.push_back(e);
        }
        has_custom_border = avail_exts.count(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME) != 0;
        has_min_lod       = avail_exts.count(VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME) != 0;
        has_sliced_3d     = avail_exts.count(VK_EXT_IMAGE_SLICED_VIEW_OF_3D_EXTENSION_NAME) != 0;
        has_vdiv          = avail_exts.count(VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME) != 0;
        has_dclip         = avail_exts.count(VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME) != 0;
        has_dcc           = avail_exts.count(VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME) != 0;
        has_pvert         = avail_exts.count(VK_EXT_PROVOKING_VERTEX_EXTENSION_NAME) != 0;
        has_line_rast     = avail_exts.count(VK_EXT_LINE_RASTERIZATION_EXTENSION_NAME) != 0;
        has_mutable_ds    = avail_exts.count(VK_EXT_MUTABLE_DESCRIPTOR_TYPE_EXTENSION_NAME) != 0;
        has_maint5        = avail_exts.count(VK_KHR_MAINTENANCE_5_EXTENSION_NAME) != 0;
        has_cond_rend     = avail_exts.count(VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME) != 0;
        has_cons_rast     = avail_exts.count(VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME) != 0;
        has_dbias_ctrl    = avail_exts.count(VK_EXT_DEPTH_BIAS_CONTROL_EXTENSION_NAME) != 0;
        has_fsr           = avail_exts.count(VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME) != 0;
        has_mesh          = avail_exts.count(VK_EXT_MESH_SHADER_EXTENSION_NAME) != 0;
        has_cwe           = avail_exts.count(VK_EXT_COLOR_WRITE_ENABLE_EXTENSION_NAME) != 0;
        has_drect         = avail_exts.count(VK_EXT_DISCARD_RECTANGLES_EXTENSION_NAME) != 0;
        has_vtx_in        = avail_exts.count(VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME) != 0;
        has_sample_locs   = avail_exts.count(VK_EXT_SAMPLE_LOCATIONS_EXTENSION_NAME) != 0;
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
        has_dyn_rend_lr   = avail_exts.count(VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME) != 0;
#endif
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        has_as            = avail_exts.count(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) != 0;
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
        has_rt_pipe       = avail_exts.count(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME) != 0;
#endif
#ifdef VK_KHR_RAY_QUERY_EXTENSION_NAME
        has_ray_query     = avail_exts.count(VK_KHR_RAY_QUERY_EXTENSION_NAME) != 0;
#endif
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
        has_rt_maint1     = avail_exts.count(VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME) != 0;
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
        has_omm           = avail_exts.count(VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME) != 0;
#endif

        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT f_nscm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT};
        VkPhysicalDeviceBorderColorSwizzleFeaturesEXT f_bcs{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT};
        VkPhysicalDeviceCustomBorderColorFeaturesEXT f_cbc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
        VkPhysicalDeviceImageViewMinLodFeaturesEXT f_ml{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT};
        VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT f_sl{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT};
        VkPhysicalDeviceRobustness2FeaturesEXT f_rob2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT};
        VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT f_vd{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT};
        VkPhysicalDeviceDepthClipEnableFeaturesEXT f_dc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT};
        VkPhysicalDeviceDepthClipControlFeaturesEXT f_dcc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT};
        VkPhysicalDeviceProvokingVertexFeaturesEXT f_pv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT};
        VkPhysicalDeviceLineRasterizationFeaturesEXT f_lr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_EXT};
        VkPhysicalDeviceTransformFeedbackFeaturesEXT f_tf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT};
        VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT f_mut{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT};
        VkPhysicalDeviceConditionalRenderingFeaturesEXT f_cond{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT};
        VkPhysicalDeviceDepthBiasControlFeaturesEXT f_dbc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT};
        VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT f_fsi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT};
        VkPhysicalDeviceMeshShaderFeaturesEXT f_mesh{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
        VkPhysicalDeviceShaderAtomicFloatFeaturesEXT f_af{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
        VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT f_ai64{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT};
        VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR f_bary{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR};
        VkPhysicalDeviceFragmentShadingRateFeaturesKHR f_fsr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR};
        VkPhysicalDeviceMaintenance5FeaturesKHR f_m5{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR};
        VkPhysicalDeviceColorWriteEnableFeaturesEXT f_cwe{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT};
        VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT f_vi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT};
        VkPhysicalDeviceComputeShaderDerivativesFeaturesNV f_nvcsd{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_NV};
        VkPhysicalDeviceShaderSMBuiltinsFeaturesNV f_smbi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_FEATURES_NV};
        VkPhysicalDeviceExtendedDynamicState2FeaturesEXT f_eds2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT};
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
        VkPhysicalDeviceExtendedDynamicState3FeaturesEXT f_eds3{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT};
#endif
#ifdef VK_EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_EXTENSION_NAME
        VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT f_drua{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT};
#endif
#ifdef VK_KHR_MAINTENANCE_6_EXTENSION_NAME
        VkPhysicalDeviceMaintenance6FeaturesKHR f_m6{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR};
#endif
#ifdef VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME
        VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR f_kcsd{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR};
#endif
#ifdef VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME
        VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR f_smr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR};
#endif
#ifdef VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME
        VkPhysicalDeviceShaderQuadControlFeaturesKHR f_sqc{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR};
#endif
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
        VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR f_drlr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR};
#endif
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        VkPhysicalDeviceAccelerationStructureFeaturesKHR f_as{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
        VkPhysicalDeviceRayTracingPipelineFeaturesKHR f_rtp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
#endif
#ifdef VK_KHR_RAY_QUERY_EXTENSION_NAME
        VkPhysicalDeviceRayQueryFeaturesKHR f_rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
#endif
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
        VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR f_rtm1{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR};
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
        VkPhysicalDeviceOpacityMicromapFeaturesEXT f_omm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT};
#endif

        void* f2_tail = nullptr;
        auto chain_f = [&](void* s) {
            reinterpret_cast<VkBaseOutStructure*>(s)->pNext = reinterpret_cast<VkBaseOutStructure*>(f2_tail);
            f2_tail = s;
        };
        if (GetPhysicalDeviceFeatures2) {
            chain_f(&f11); chain_f(&f12); chain_f(&f13);
            if (has_custom_border) chain_f(&f_cbc);
            if (avail_exts.count(VK_EXT_NON_SEAMLESS_CUBE_MAP_EXTENSION_NAME)) chain_f(&f_nscm);
            if (avail_exts.count(VK_EXT_BORDER_COLOR_SWIZZLE_EXTENSION_NAME)) chain_f(&f_bcs);
            if (has_min_lod) chain_f(&f_ml);
            if (has_sliced_3d) chain_f(&f_sl);
            if (avail_exts.count(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME)) chain_f(&f_rob2);
            if (has_vdiv) chain_f(&f_vd);
            if (has_dclip) chain_f(&f_dc);
            if (has_dcc) chain_f(&f_dcc);
            if (has_pvert) chain_f(&f_pv);
            if (has_line_rast) chain_f(&f_lr);
            if (avail_exts.count(VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME)) chain_f(&f_tf);
            if (has_mutable_ds) chain_f(&f_mut);
            if (has_cond_rend) chain_f(&f_cond);
            if (has_dbias_ctrl) chain_f(&f_dbc);
            if (avail_exts.count(VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME)) chain_f(&f_fsi);
            if (has_mesh) chain_f(&f_mesh);
            if (avail_exts.count(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME)) chain_f(&f_af);
            if (avail_exts.count(VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME)) chain_f(&f_ai64);
            if (avail_exts.count(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME)) chain_f(&f_bary);
            if (has_fsr) chain_f(&f_fsr);
            if (has_maint5) chain_f(&f_m5);
            if (has_cwe) chain_f(&f_cwe);
            if (has_vtx_in) chain_f(&f_vi);
            if (avail_exts.count(VK_NV_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME)) chain_f(&f_nvcsd);
            if (avail_exts.count(VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME)) chain_f(&f_smbi);
            if (avail_exts.count(VK_EXT_EXTENDED_DYNAMIC_STATE_2_EXTENSION_NAME)) chain_f(&f_eds2);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
            if (avail_exts.count(VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME)) chain_f(&f_eds3);
#endif
#ifdef VK_EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_EXTENSION_NAME
            if (avail_exts.count(VK_EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_EXTENSION_NAME)) chain_f(&f_drua);
#endif
#ifdef VK_KHR_MAINTENANCE_6_EXTENSION_NAME
            if (avail_exts.count(VK_KHR_MAINTENANCE_6_EXTENSION_NAME)) chain_f(&f_m6);
#endif
#ifdef VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME
            if (avail_exts.count(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME)) chain_f(&f_kcsd);
#endif
#ifdef VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME
            if (avail_exts.count(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME)) chain_f(&f_smr);
#endif
#ifdef VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME
            if (avail_exts.count(VK_KHR_SHADER_QUAD_CONTROL_EXTENSION_NAME)) chain_f(&f_sqc);
#endif
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
            if (has_dyn_rend_lr) chain_f(&f_drlr);
#endif
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
            if (has_as) chain_f(&f_as);
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
            if (has_rt_pipe) chain_f(&f_rtp);
#endif
#ifdef VK_KHR_RAY_QUERY_EXTENSION_NAME
            if (has_ray_query) chain_f(&f_rq);
#endif
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
            if (has_rt_maint1) chain_f(&f_rtm1);
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
            if (has_omm) chain_f(&f_omm);
#endif
            f2.pNext = f2_tail;
            GetPhysicalDeviceFeatures2(pd, &f2);
            // Disable only unneeded overhead features, while KEEPING BDA capture-replay, sparse, robustness2, nullDescriptor & RT!
            f11.protectedMemory = VK_FALSE;
            f12.bufferDeviceAddressMultiDevice = VK_FALSE;
            f13.privateData = VK_FALSE;
            has_bda           = (f12.bufferDeviceAddress == VK_TRUE);
            has_bda_cr        = (f12.bufferDeviceAddressCaptureReplay == VK_TRUE);
            has_host_qreset   = (f12.hostQueryReset == VK_TRUE);
            has_sync2         = (f13.synchronization2 == VK_TRUE);
            has_uab           = (f12.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE ||
                                 f12.descriptorBindingStorageBufferUpdateAfterBind == VK_TRUE ||
                                 f12.descriptorBindingStorageImageUpdateAfterBind == VK_TRUE);
            has_null_desc     = avail_exts.count(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME) && (f_rob2.nullDescriptor == VK_TRUE);
            has_mutable_ds    = has_mutable_ds && (f_mut.mutableDescriptorType == VK_TRUE);
            has_maint5        = has_maint5 && (f_m5.maintenance5 == VK_TRUE);
            has_cond_rend     = has_cond_rend && (f_cond.conditionalRendering == VK_TRUE);
            has_dbias_ctrl    = has_dbias_ctrl && (f_dbc.depthBiasControl == VK_TRUE);
            has_fsr           = has_fsr && (f_fsr.pipelineFragmentShadingRate == VK_TRUE);
            has_mesh          = has_mesh && (f_mesh.meshShader == VK_TRUE);
            has_cwe           = has_cwe && (f_cwe.colorWriteEnable == VK_TRUE);
            has_vtx_in        = has_vtx_in && (f_vi.vertexInputDynamicState == VK_TRUE);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
            has_eds3_samples  = avail_exts.count(VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME) && (f_eds3.extendedDynamicState3RasterizationSamples == VK_TRUE);
#endif
            has_custom_border = has_custom_border && (f_cbc.customBorderColors == VK_TRUE);
            has_min_lod       = has_min_lod && (f_ml.minLod == VK_TRUE);
            has_sliced_3d     = has_sliced_3d && (f_sl.imageSlicedViewOf3D == VK_TRUE);
            has_vdiv          = has_vdiv && (f_vd.vertexAttributeInstanceRateDivisor == VK_TRUE);
            has_dclip         = has_dclip && (f_dc.depthClipEnable == VK_TRUE);
            has_dcc           = has_dcc && (f_dcc.depthClipControl == VK_TRUE);
            has_pvert         = has_pvert && (f_pv.provokingVertexLast == VK_TRUE);
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
            has_dyn_rend_lr   = has_dyn_rend_lr && (f_drlr.dynamicRenderingLocalRead == VK_TRUE);
#endif
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
            has_as            = has_as && (f_as.accelerationStructure == VK_TRUE);
            has_as_cr         = has_as && (f_as.accelerationStructureCaptureReplay == VK_TRUE);
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
            has_rt_pipe       = has_rt_pipe && (f_rtp.rayTracingPipeline == VK_TRUE);
#endif
#ifdef VK_KHR_RAY_QUERY_EXTENSION_NAME
            has_ray_query     = has_ray_query && (f_rq.rayQuery == VK_TRUE);
#endif
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
            has_rt_maint1     = has_rt_maint1 && (f_rtm1.rayTracingMaintenance1 == VK_TRUE);
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
            has_omm           = has_omm && (f_omm.micromap == VK_TRUE);
#endif
        }

        float prios[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, qf_idx, num_hw_queues, prios};
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, GetPhysicalDeviceFeatures2 ? (void*)&f2 : nullptr, 0,
            1, &qci, 0, nullptr, (uint32_t)en_exts.size(), en_exts.empty() ? nullptr : en_exts.data(), nullptr};
        VkResult dr = CreateDevice(pd, &dci, nullptr, &dev);
        if (dr != VK_SUCCESS) {
            fprintf(stderr, "[replay] CreateDevice failed (r=%d, exts=%zu), retrying core+DX12 subset...\n", (int)dr, en_exts.size());
            std::vector<const char*> core_exts;
            const char* req_exts[] = {
                VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME, VK_EXT_ROBUSTNESS_2_EXTENSION_NAME,
                VK_EXT_MUTABLE_DESCRIPTOR_TYPE_EXTENSION_NAME, VK_KHR_MAINTENANCE_5_EXTENSION_NAME,
                VK_EXT_MESH_SHADER_EXTENSION_NAME, VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME,
                VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME, VK_EXT_DEPTH_BIAS_CONTROL_EXTENSION_NAME,
                VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME, VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME,
                VK_EXT_NON_SEAMLESS_CUBE_MAP_EXTENSION_NAME, VK_EXT_BORDER_COLOR_SWIZZLE_EXTENSION_NAME,
                VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME,
                VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME, VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME,
            };
            for (const char* e : req_exts) if (avail_exts.count(e)) core_exts.push_back(e);
            f2_tail = nullptr;
            chain_f(&f11); chain_f(&f12); chain_f(&f13);
            if (avail_exts.count(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME)) chain_f(&f_rob2);
            if (has_mutable_ds) chain_f(&f_mut);
            if (has_maint5) chain_f(&f_m5);
            if (has_mesh) chain_f(&f_mesh);
            if (has_fsr) chain_f(&f_fsr);
            if (has_cond_rend) chain_f(&f_cond);
            if (has_dbias_ctrl) chain_f(&f_dbc);
            if (has_custom_border) chain_f(&f_cbc);
            if (avail_exts.count(VK_EXT_NON_SEAMLESS_CUBE_MAP_EXTENSION_NAME)) chain_f(&f_nscm);
            if (avail_exts.count(VK_EXT_BORDER_COLOR_SWIZZLE_EXTENSION_NAME)) chain_f(&f_bcs);
            if (avail_exts.count(VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME)) chain_f(&f_fsi);
            if (avail_exts.count(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME)) chain_f(&f_af);
            if (avail_exts.count(VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME)) chain_f(&f_ai64);
            if (avail_exts.count(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME)) chain_f(&f_bary);
            f2.pNext = f2_tail;
            VkDeviceCreateInfo dci2{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2, 0,
                1, &qci, 0, nullptr, (uint32_t)core_exts.size(), core_exts.empty() ? nullptr : core_exts.data(), nullptr};
            dr = CreateDevice(pd, &dci2, nullptr, &dev);
            if (dr != VK_SUCCESS) {
                fprintf(stderr, "[replay] CreateDevice core+DX12 failed (r=%d), retrying minimal device...\n", (int)dr);
                VkDeviceCreateInfo dci_min{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, nullptr, 0, 1, &qci, 0, nullptr, 0, nullptr, nullptr};
                if (CreateDevice(pd, &dci_min, nullptr, &dev) != VK_SUCCESS) return false;
                has_bda = false; has_bda_cr = false; has_sync2 = false; has_mutable_ds = false; has_null_desc = false;
            }
        }
        active_icd_path = icd_path;
        active_trace_dir = calllog_dir;
        active_device_name = gpu_name;
        printf("[smrast_replay] Device ready: gpu[%u]='%s' qf=%u exts=%zu bda=%d bda_cr=%d mut_ds=%d null_desc=%d mesh=%d fsr=%d m5=%d rt(as=%d cr=%d rq=%d rtp=%d omm=%d)\n",
               sel_pd, gpu_name.c_str(), qf_idx, en_exts.size(),
               (int)has_bda, (int)has_bda_cr, (int)has_mutable_ds, (int)has_null_desc, (int)has_mesh, (int)has_fsr, (int)has_maint5,
               (int)has_as, (int)has_as_cr, (int)has_ray_query, (int)has_rt_pipe, (int)has_omm);
        fflush(stdout);

#define LOAD_D(n) n = (PFN_vk##n)gdpa(dev, "vk" #n)
        LOAD_D(DestroyDevice); LOAD_D(GetDeviceQueue); LOAD_D(QueueSubmit); LOAD_D(QueueSubmit2); LOAD_D(QueueBindSparse); LOAD_D(QueueWaitIdle); LOAD_D(DeviceWaitIdle);
        if (!QueueSubmit2) QueueSubmit2 = (PFN_vkQueueSubmit2)gdpa(dev, "vkQueueSubmit2KHR");
        LOAD_D(CreateFence); LOAD_D(DestroyFence); LOAD_D(WaitForFences); LOAD_D(ResetFences); LOAD_D(GetFenceStatus);
        LOAD_D(CreateSemaphore); LOAD_D(DestroySemaphore); LOAD_D(SignalSemaphore); LOAD_D(WaitSemaphores); LOAD_D(GetSemaphoreCounterValue);
        if (!SignalSemaphore) SignalSemaphore = (PFN_vkSignalSemaphore)gdpa(dev, "vkSignalSemaphoreKHR");
        if (!WaitSemaphores) WaitSemaphores = (PFN_vkWaitSemaphores)gdpa(dev, "vkWaitSemaphoresKHR");
        if (!GetSemaphoreCounterValue) GetSemaphoreCounterValue = (PFN_vkGetSemaphoreCounterValue)gdpa(dev, "vkGetSemaphoreCounterValueKHR");
        LOAD_D(CreateCommandPool); LOAD_D(DestroyCommandPool); LOAD_D(ResetCommandPool); LOAD_D(AllocateCommandBuffers);
        LOAD_D(ResetCommandBuffer); LOAD_D(BeginCommandBuffer); LOAD_D(EndCommandBuffer);
        LOAD_D(AllocateMemory); LOAD_D(FreeMemory); LOAD_D(MapMemory); LOAD_D(UnmapMemory);
        LOAD_D(CreateBuffer); LOAD_D(DestroyBuffer);
        LOAD_D(BindBufferMemory); LOAD_D(GetBufferMemoryRequirements); LOAD_D(GetBufferDeviceAddress);
        if (!GetBufferDeviceAddress) GetBufferDeviceAddress = (PFN_vkGetBufferDeviceAddress)gdpa(dev, "vkGetBufferDeviceAddressKHR");
        LOAD_D(CreateImage); LOAD_D(DestroyImage); LOAD_D(BindImageMemory); LOAD_D(GetImageMemoryRequirements);
        LOAD_D(CreateImageView); LOAD_D(DestroyImageView);
        LOAD_D(CreateBufferView); LOAD_D(DestroyBufferView);
        LOAD_D(CreateSampler); LOAD_D(DestroySampler);
        LOAD_D(CreateShaderModule); LOAD_D(DestroyShaderModule);
        LOAD_D(CreateDescriptorSetLayout); LOAD_D(DestroyDescriptorSetLayout);
        LOAD_D(CreatePipelineLayout); LOAD_D(DestroyPipelineLayout);
        LOAD_D(CreateRenderPass); LOAD_D(DestroyRenderPass);
        LOAD_D(CreateFramebuffer); LOAD_D(DestroyFramebuffer);
        LOAD_D(CreateGraphicsPipelines); LOAD_D(CreateComputePipelines); LOAD_D(DestroyPipeline);
        LOAD_D(CreatePipelineCache); LOAD_D(DestroyPipelineCache); LOAD_D(GetPipelineCacheData);
        LOAD_D(CreateDescriptorPool); LOAD_D(DestroyDescriptorPool); LOAD_D(AllocateDescriptorSets); LOAD_D(UpdateDescriptorSets);
        LOAD_D(CmdBindPipeline); LOAD_D(CmdBindDescriptorSets); LOAD_D(CmdPushConstants);
        LOAD_D(CmdPushDescriptorSetKHR); LOAD_D(CmdBindVertexBuffers2);
        LOAD_D(CmdSetViewport); LOAD_D(CmdSetScissor); LOAD_D(CmdSetLineWidth);
        LOAD_D(CmdSetViewportWithCount);
        if (!CmdSetViewportWithCount) CmdSetViewportWithCount = (PFN_vkCmdSetViewportWithCount)gdpa(dev, "vkCmdSetViewportWithCountEXT");
        LOAD_D(CmdSetScissorWithCount);
        if (!CmdSetScissorWithCount) CmdSetScissorWithCount = (PFN_vkCmdSetScissorWithCount)gdpa(dev, "vkCmdSetScissorWithCountEXT");
        LOAD_D(CmdSetLineStippleEXT);
        if (!CmdSetLineStippleEXT) CmdSetLineStippleEXT = (PFN_vkCmdSetLineStippleEXT)gdpa(dev, "vkCmdSetLineStippleKHR");
        LOAD_D(CmdSetDepthBias); LOAD_D(CmdSetDepthBias2EXT); LOAD_D(CmdSetBlendConstants); LOAD_D(CmdSetDepthBounds);
        LOAD_D(CmdSetStencilCompareMask); LOAD_D(CmdSetStencilWriteMask); LOAD_D(CmdSetStencilReference);
        LOAD_D(CmdBindVertexBuffers); LOAD_D(CmdBindIndexBuffer);
        LOAD_D(CmdDraw); LOAD_D(CmdDrawIndexed); LOAD_D(CmdDrawIndirect); LOAD_D(CmdDrawIndexedIndirect);
        LOAD_D(CmdDrawIndirectCount);
        if (!CmdDrawIndirectCount) CmdDrawIndirectCount = (PFN_vkCmdDrawIndirectCount)gdpa(dev, "vkCmdDrawIndirectCountKHR");
        LOAD_D(CmdDrawIndexedIndirectCount);
        if (!CmdDrawIndexedIndirectCount) CmdDrawIndexedIndirectCount = (PFN_vkCmdDrawIndexedIndirectCount)gdpa(dev, "vkCmdDrawIndexedIndirectCountKHR");
        LOAD_D(CmdDrawMeshTasksEXT); LOAD_D(CmdDrawMeshTasksIndirectEXT); LOAD_D(CmdDrawMeshTasksIndirectCountEXT);
        LOAD_D(CmdBeginConditionalRenderingEXT); LOAD_D(CmdEndConditionalRenderingEXT);
        LOAD_D(CmdDispatch); LOAD_D(CmdDispatchIndirect);
        LOAD_D(CmdBeginRenderPass); LOAD_D(CmdEndRenderPass);
        LOAD_D(CmdBeginRendering); LOAD_D(CmdEndRendering);
        if (!CmdBeginRendering) CmdBeginRendering = (PFN_vkCmdBeginRendering)gdpa(dev, "vkCmdBeginRenderingKHR");
        if (!CmdEndRendering) CmdEndRendering = (PFN_vkCmdEndRendering)gdpa(dev, "vkCmdEndRenderingKHR");
        LOAD_D(CmdPipelineBarrier); LOAD_D(CmdPipelineBarrier2);
        if (!CmdPipelineBarrier2) CmdPipelineBarrier2 = (PFN_vkCmdPipelineBarrier2)gdpa(dev, "vkCmdPipelineBarrier2KHR");
        LOAD_D(CmdCopyBuffer); LOAD_D(CmdCopyBufferToImage);
        LOAD_D(CmdCopyImage); LOAD_D(CmdResolveImage);
        LOAD_D(CmdCopyImageToBuffer); LOAD_D(CmdFillBuffer); LOAD_D(CmdUpdateBuffer);
        LOAD_D(CmdClearAttachments); LOAD_D(CmdClearColorImage); LOAD_D(CmdClearDepthStencilImage);
        LOAD_D(CmdBlitImage);
        LOAD_D(CmdSetCullMode); LOAD_D(CmdSetFrontFace); LOAD_D(CmdSetPrimitiveTopology);
        LOAD_D(CmdSetDepthTestEnable); LOAD_D(CmdSetDepthWriteEnable); LOAD_D(CmdSetDepthCompareOp);
        LOAD_D(CmdSetDepthBoundsTestEnable); LOAD_D(CmdSetStencilTestEnable); LOAD_D(CmdSetStencilOp);
        LOAD_D(CmdSetDepthBiasEnable); LOAD_D(CmdSetRasterizerDiscardEnable); LOAD_D(CmdSetPrimitiveRestartEnable);
        LOAD_D(CmdSetFragmentShadingRateKHR);
        LOAD_D(CmdSetColorWriteEnableEXT);
        LOAD_D(CmdSetDiscardRectangleEXT); LOAD_D(CmdSetDiscardRectangleEnableEXT); LOAD_D(CmdSetDiscardRectangleModeEXT);
        LOAD_D(CmdSetVertexInputEXT);
        LOAD_D(CmdSetSampleLocationsEXT); LOAD_D(CmdSetSampleLocationsEnableEXT);
        LOAD_D(CmdSetPatchControlPointsEXT);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
        LOAD_D(CmdSetRasterizationSamplesEXT);
#endif
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
        LOAD_D(CmdSetRenderingAttachmentLocationsKHR);
        if (!CmdSetRenderingAttachmentLocationsKHR)
            CmdSetRenderingAttachmentLocationsKHR = (PFN_vkCmdSetRenderingAttachmentLocationsKHR)gdpa(dev, "vkCmdSetRenderingAttachmentLocations");
        LOAD_D(CmdSetRenderingInputAttachmentIndicesKHR);
        if (!CmdSetRenderingInputAttachmentIndicesKHR)
            CmdSetRenderingInputAttachmentIndicesKHR = (PFN_vkCmdSetRenderingInputAttachmentIndicesKHR)gdpa(dev, "vkCmdSetRenderingInputAttachmentIndices");
#endif
        LOAD_D(CreateQueryPool); LOAD_D(DestroyQueryPool); LOAD_D(ResetQueryPool);
        if (!ResetQueryPool) ResetQueryPool = (PFN_vkResetQueryPool)gdpa(dev, "vkResetQueryPoolEXT");
        LOAD_D(CmdResetQueryPool); LOAD_D(CmdBeginQuery); LOAD_D(CmdEndQuery);
        LOAD_D(CmdBeginQueryIndexedEXT); LOAD_D(CmdEndQueryIndexedEXT);
        LOAD_D(CmdCopyQueryPoolResults); LOAD_D(CmdWriteTimestamp); LOAD_D(CmdWriteTimestamp2);
        if (!CmdWriteTimestamp2) CmdWriteTimestamp2 = (PFN_vkCmdWriteTimestamp2)gdpa(dev, "vkCmdWriteTimestamp2KHR");
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        LOAD_D(CreateAccelerationStructureKHR); LOAD_D(DestroyAccelerationStructureKHR);
        LOAD_D(GetAccelerationStructureDeviceAddressKHR); LOAD_D(GetAccelerationStructureBuildSizesKHR);
        LOAD_D(CmdBuildAccelerationStructuresKHR); LOAD_D(CmdBuildAccelerationStructuresIndirectKHR);
        LOAD_D(CmdCopyAccelerationStructureKHR); LOAD_D(CmdWriteAccelerationStructuresPropertiesKHR);
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
        LOAD_D(CreateRayTracingPipelinesKHR); LOAD_D(GetRayTracingShaderGroupHandlesKHR);
        LOAD_D(CmdTraceRaysKHR); LOAD_D(CmdTraceRaysIndirectKHR);
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
        LOAD_D(CmdTraceRaysIndirect2KHR);
#endif
        LOAD_D(CmdSetRayTracingPipelineStackSizeKHR);
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
        LOAD_D(CreateMicromapEXT); LOAD_D(DestroyMicromapEXT); LOAD_D(CmdBuildMicromapsEXT);
#endif
#undef LOAD_D
        // P0-06 / VUID-03866: Never invoke Synchronization2 functions unless the device feature was actually enabled!
        if (!has_sync2) {
            QueueSubmit2 = nullptr;
            CmdPipelineBarrier2 = nullptr;
            CmdWriteTimestamp2 = nullptr;
        }
        for (uint32_t qi = 0; qi < 4u; ++qi) {
            GetDeviceQueue(dev, qf_idx, qi % num_hw_queues, &q_slots[qi]);
        }
        q = q_slots[0];
        if (CreateSemaphore) {
            VkSemaphoreTypeCreateInfo stci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr, VK_SEMAPHORE_TYPE_TIMELINE, 0};
            VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &stci, 0};
            if (CreateSemaphore(dev, &sci, nullptr, &upload_sem) != VK_SUCCESS) upload_sem = VK_NULL_HANDLE;
            for (int l = 0; l < 3; ++l) {
                if (CreateSemaphore(dev, &sci, nullptr, &lane_done_sem[l]) != VK_SUCCESS) lane_done_sem[l] = VK_NULL_HANDLE;
            }
        }
        if (CreateFence) {
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
            for (size_t s = 0; s < NUM_SLOTS; ++s) {
                CreateFence(dev, &fci, nullptr, &mq_present_fences[s]);
            }
        }
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf_idx};
        if (CreateCommandPool(dev, &cpci, nullptr, &cp) != VK_SUCCESS) return false;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        if (AllocateCommandBuffers(dev, &cbai, &aux_cb) != VK_SUCCESS) return false;

        // Initialize 3-slot pipelined command pools + fences (gracefully fall back to sync_mode if missing)
        if (!sync_mode && ResetCommandPool && CreateFence && WaitForFences && ResetFences) {
            bool slots_ok = true;
            for (size_t s = 0; s < NUM_SLOTS; ++s) {
                VkCommandPoolCreateInfo spci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, qf_idx};
                VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
                if (CreateCommandPool(dev, &spci, nullptr, &slots[s].cp) != VK_SUCCESS ||
                    CreateFence(dev, &fci, nullptr, &slots[s].fence) != VK_SUCCESS) {
                    slots_ok = false;
                    break;
                }
            }
            if (!slots_ok) sync_mode = true;
        } else {
            sync_mode = true;
        }
        printf("[smrast_replay] Execution mode: %s (slots=%zu, hw_queues=%u, inline-upd, sync2=%d)\n",
               sync_mode ? "SYNC (--sync)" : "PIPELINED (zero-stall)",
               sync_mode ? 0 : NUM_SLOTS, num_hw_queues, (int)(QueueSubmit2 != nullptr));
        fflush(stdout);

        if (!add_desc_pool(false)) return false;
        init_dummies();
        return true;
    }

    void destroy_aliases() {
        for (auto& kv : mem_alias_bufs) {
            if (kv.second && DestroyBuffer) DestroyBuffer(dev, kv.second, nullptr);
        }
        mem_alias_bufs.clear();
        mem_alias_sizes.clear();
        mem_alias_failed.clear();
    }

    void init_pcache(const std::string& path) {
        if (!CreatePipelineCache) return;
        pcache_path = path;
        std::vector<uint8_t> init_data;
        if (!path.empty()) {
            FILE* f = fopen(path.c_str(), "rb");
            if (f) {
                fseek(f, 0, SEEK_END);
                long sz = ftell(f);
                fseek(f, 0, SEEK_SET);
                if (sz > 0 && sz < 512l * 1024l * 1024l) {
                    init_data.resize((size_t)sz);
                    if (fread(init_data.data(), 1, (size_t)sz, f) != (size_t)sz) init_data.clear();
                }
                fclose(f);
            }
        }
        VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0,
            init_data.size(), init_data.empty() ? nullptr : init_data.data()};
        if (CreatePipelineCache(dev, &pcci, nullptr, &pcache) != VK_SUCCESS) pcache = VK_NULL_HANDLE;
    }

    void save_pcache() {
        if (!pcache || pcache_path.empty() || !GetPipelineCacheData) return;
        size_t sz = 0;
        if (GetPipelineCacheData(dev, pcache, &sz, nullptr) == VK_SUCCESS && sz > 0 && sz < 512u * 1024u * 1024u) {
            std::vector<uint8_t> data(sz);
            if (GetPipelineCacheData(dev, pcache, &sz, data.data()) == VK_SUCCESS && sz > 0) {
                FILE* f = fopen(pcache_path.c_str(), "wb");
                if (f) { fwrite(data.data(), 1, sz, f); fclose(f); }
            }
        }
    }

    bool has_gpu_work_inflight() const {
        if (sync_mode) return cb_used > 0;
        if (slots[cur_slot].cb_used > 0 || !pending_upds.empty() || !pending_copy_groups.empty() || !pending_qresets.empty()) return true;
        for (size_t s = 0; s < NUM_SLOTS; ++s) {
            if (slots[s].in_flight || mq_present_inflight[s]) return true;
        }
        if (seen_mq) {
            for (int l = 0; l < 4; ++l) if (!mq_inflight[l].empty()) return true;
        }
        return false;
    }

    bool ensure_staging_ring() {
        if (staging_ring_ptr) return true;
        if (staging_ring_failed || !CreateBuffer || !AllocateMemory || !BindBufferMemory || !MapMemory || !CmdCopyBuffer) {
            staging_ring_failed = true;
            return false;
        }
        constexpr uint64_t kCap = 64ull * 1024ull * 1024ull;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, kCap,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        if (CreateBuffer(dev, &bci, nullptr, &staging_ring_buf) != VK_SUCCESS || !staging_ring_buf) {
            staging_ring_failed = true;
            return false;
        }
        VkMemoryRequirements mr{};
        GetBufferMemoryRequirements(dev, staging_ring_buf, &mr);
        uint32_t mti = find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mti};
        if (AllocateMemory(dev, &mai, nullptr, &staging_ring_mem) != VK_SUCCESS || !staging_ring_mem ||
            BindBufferMemory(dev, staging_ring_buf, staging_ring_mem, 0) != VK_SUCCESS) {
            if (staging_ring_buf) { DestroyBuffer(dev, staging_ring_buf, nullptr); staging_ring_buf = VK_NULL_HANDLE; }
            if (staging_ring_mem) { FreeMemory(dev, staging_ring_mem, nullptr); staging_ring_mem = VK_NULL_HANDLE; }
            staging_ring_failed = true;
            return false;
        }
        void* ptr = nullptr;
        if (MapMemory(dev, staging_ring_mem, 0, kCap, 0, &ptr) != VK_SUCCESS || !ptr) {
            DestroyBuffer(dev, staging_ring_buf, nullptr); staging_ring_buf = VK_NULL_HANDLE;
            FreeMemory(dev, staging_ring_mem, nullptr); staging_ring_mem = VK_NULL_HANDLE;
            staging_ring_failed = true;
            return false;
        }
        staging_ring_ptr = reinterpret_cast<uint8_t*>(ptr);
        staging_ring_cap = kCap;
        staging_head = 0;
        staging_tail = 0;
        return true;
    }

    void reclaim_staging_ring() {
        if (staging_inflight.empty()) {
            if (!has_staging_in_batch) { staging_head = 0; staging_tail = 0; }
            return;
        }
        if (GetSemaphoreCounterValue) {
            while (!staging_inflight.empty()) {
                const auto& fr = staging_inflight.front();
                VkSemaphore s = fr.sem ? fr.sem : upload_sem;
                if (!s) break;
                uint64_t done_val = 0;
                if (GetSemaphoreCounterValue(dev, s, &done_val) != VK_SUCCESS) break;
                if (fr.sem_val > done_val) break;
                staging_tail = fr.new_tail;
                staging_inflight.pop_front();
            }
            if (staging_inflight.empty() && !has_staging_in_batch) {
                staging_head = 0;
                staging_tail = 0;
            }
        }
    }

    bool alloc_staging_slice(size_t bytes, uint64_t& out_off) {
        if (bytes == 0 || !seen_mq || !upload_sem || !ensure_staging_ring()) return false;
        const uint64_t need = (static_cast<uint64_t>(bytes) + 15ull) & ~15ull;
        if (need > staging_ring_cap / 2ull) return false;
        reclaim_staging_ring();
        for (int iter = 0; iter < 64 && !device_lost; ++iter) {
            if (staging_inflight.empty() && !has_staging_in_batch) {
                staging_head = 0;
                staging_tail = 0;
            }
            if (staging_head >= staging_tail) {
                if (staging_ring_cap - staging_head >= need && (staging_head + need < staging_ring_cap || staging_tail > 0)) {
                    out_off = staging_head;
                    staging_head += need;
                    return true;
                }
                if (staging_tail > need) {
                    out_off = 0;
                    staging_head = need;
                    return true;
                }
            } else {
                if (staging_tail - staging_head > need) {
                    out_off = staging_head;
                    staging_head += need;
                    return true;
                }
            }
            if (has_staging_in_batch) {
                flush_mq_uploads();
                reclaim_staging_ring();
                continue;
            }
            if (!staging_inflight.empty()) {
                VkSemaphore wsem = staging_inflight.front().sem ? staging_inflight.front().sem : upload_sem;
                uint64_t wv = staging_inflight.front().sem_val;
                auto wt0 = std::chrono::steady_clock::now();
                if (WaitSemaphores && wsem) {
                    VkSemaphoreWaitInfo swi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &wsem, &wv};
                    VkResult wr = WaitSemaphores(dev, &swi, 10000000000ull); // 10s safety timeout
                    if (wr != VK_SUCCESS) {
                        fprintf(stderr, "[replay] ERROR: alloc_staging_slice WaitSemaphores r=%d (wv=%llu)\n",
                                (int)wr, (unsigned long long)wv);
                        if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
                        return false;
                    }
                } else {
                    QueueWaitIdle(q_slots[3]);
                }
                prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
                staging_tail = staging_inflight.front().new_tail;
                staging_inflight.pop_front();
                reclaim_staging_ring();
                continue;
            }
            break;
        }
        return false;
    }

    void ensure_lazy_retire_for_hazard() {
        if (!pending_lazy_retire || sync_mode || !seen_mq) return;
        pending_lazy_retire = false;
        // Compiled traces with Pass 5 (2-Bank Ping-Pong DS Renaming) emit safe_depth=2 ONLY when
        // Frame F uses Bank B and Frame F-1 uses Bank (1-B) with zero lifecycle/non-pingpong DS hazards.
        // In that case we retire F-2 (freeing Bank B) while letting F-1 execute concurrently on Bank (1-B)!
        size_t dist = std::min<size_t>(std::max<uint16_t>(1u, cur_frame_safe_depth), NUM_SLOTS);
        size_t target_slot = (cur_slot + NUM_SLOTS - dist) % NUM_SLOTS;
        if (mq_present_inflight[target_slot]) {
            stat_drain_frame++;
            retire_slot(target_slot);
        }
    }

    void exec_destroys(DeferredDestroys& d) {
        if (DestroyBuffer) for (auto h : d.bufs) if (h) DestroyBuffer(dev, h, nullptr);
        if (DestroyImage) for (auto h : d.imgs) if (h) DestroyImage(dev, h, nullptr);
        if (DestroyImageView) for (auto h : d.iviews) if (h) DestroyImageView(dev, h, nullptr);
        if (DestroyBufferView) for (auto h : d.bviews) if (h) DestroyBufferView(dev, h, nullptr);
        if (DestroySampler) for (auto h : d.samps) if (h) DestroySampler(dev, h, nullptr);
        if (DestroyPipeline) for (auto h : d.pipes) if (h) DestroyPipeline(dev, h, nullptr);
        if (DestroyDescriptorSetLayout) for (auto h : d.dsls) if (h) DestroyDescriptorSetLayout(dev, h, nullptr);
        if (DestroyFramebuffer) for (auto h : d.fbs) if (h) DestroyFramebuffer(dev, h, nullptr);
        if (DestroyQueryPool) for (auto h : d.qpools) if (h) DestroyQueryPool(dev, h, nullptr);
        if (DestroySemaphore) for (auto h : d.sems) if (h) DestroySemaphore(dev, h, nullptr);
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        if (DestroyAccelerationStructureKHR) for (auto h : d.asses) if (h) DestroyAccelerationStructureKHR(dev, h, nullptr);
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
        if (DestroyMicromapEXT) for (auto h : d.micromaps) if (h) DestroyMicromapEXT(dev, h, nullptr);
#endif
        for (const auto& mp : d.mems) {
            if (mp.first) {
                if (mp.second && UnmapMemory) UnmapMemory(dev, mp.first);
                if (FreeMemory) FreeMemory(dev, mp.first, nullptr);
            }
        }
        d.bufs.clear(); d.imgs.clear(); d.iviews.clear(); d.bviews.clear();
        d.samps.clear(); d.pipes.clear(); d.dsls.clear(); d.fbs.clear();
        d.qpools.clear(); d.sems.clear(); d.mems.clear();
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        d.asses.clear();
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
        d.micromaps.clear();
#endif
    }

    void reap_mq_slot(uint8_t lane) {
        if (!GetFenceStatus || !ResetFences || !ResetCommandPool) return;
        while (!mq_inflight[lane].empty()) {
            auto& front = mq_inflight[lane].front();
            if (GetFenceStatus(dev, front.fence) != VK_SUCCESS) break;
            ResetFences(dev, 1, &front.fence);
            ResetCommandPool(dev, front.cp, 0);
            mq_free[lane].push_back(std::move(front));
            mq_inflight[lane].pop_front();
        }
    }

    MqExecSlot acquire_mq_slot(uint8_t lane, size_t need_cbs) {
        reap_mq_slot(lane);
        MqExecSlot ms{};
        if (!mq_free[lane].empty()) {
            ms = std::move(mq_free[lane].back());
            mq_free[lane].pop_back();
        } else {
            VkCommandPoolCreateInfo spci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, qf_idx};
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
            CreateCommandPool(dev, &spci, nullptr, &ms.cp);
            CreateFence(dev, &fci, nullptr, &ms.fence);
        }
        while (ms.cbs.size() < need_cbs) {
            VkCommandBuffer ncb = VK_NULL_HANDLE;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, ms.cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (AllocateCommandBuffers(dev, &cbai, &ncb) != VK_SUCCESS || !ncb) break;
            ms.cbs.push_back(ncb);
        }
        return ms;
    }

    VkResult wait_resolved_mq_lanes() {
        if (device_lost) return VK_ERROR_DEVICE_LOST;
        auto wt0 = std::chrono::steady_clock::now();
        VkResult wr = VK_SUCCESS;
        if (WaitSemaphores) {
            VkSemaphore wsems[4];
            uint64_t wvals[4];
            uint32_t wcnt = 0;
            if (upload_sem && upload_sem_val > 0) {
                wsems[wcnt] = upload_sem; wvals[wcnt] = upload_sem_val; wcnt++;
            }
            for (int l = 0; l < 3; ++l) {
                const uint64_t rv = lane_resolved_val(static_cast<uint8_t>(l));
                if (lane_done_sem[l] && rv > 0) {
                    wsems[wcnt] = lane_done_sem[l]; wvals[wcnt] = rv; wcnt++;
                }
            }
            if (wcnt > 0) {
                VkSemaphoreWaitInfo swi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, wcnt, wsems, wvals};
                wr = WaitSemaphores(dev, &swi, 30000000000ull);
                if (wr != VK_SUCCESS) {
                    stat_submit_fail++;
                    sync_faulted = true;
                    fprintf(stderr, "[replay] ERROR: wait_resolved_mq_lanes WaitSemaphores r=%d (unresolved_dag=%zu)\n",
                            (int)wr, dag_tracker.unresolved_count());
                    if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
                }
            }
        } else {
            wr = QueueWaitIdle(q_slots[3]);
            if (wr == VK_SUCCESS && q_slots[0] != q_slots[3]) wr = QueueWaitIdle(q_slots[0]);
            if (wr != VK_SUCCESS) {
                stat_submit_fail++;
                sync_faulted = true;
                if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
            }
        }
        prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
        for (uint8_t l = 0; l < 4u; ++l) reap_mq_slot(l);
        return wr;
    }

    void flush_mq_uploads() {
        if (pending_upds.empty() && pending_copy_groups.empty() && pending_qresets.empty()) return;
        if (device_lost) {
            pending_upds.clear(); pending_upd_bytes.clear();
            pending_copy_groups.clear(); pending_qresets.clear();
            has_staging_in_batch = false; pending_war_lane_mask = 0u;
            return;
        }
        static bool war_sync = (getenv("SMRAST_MQ_WAR_SYNC") == nullptr || atoi(getenv("SMRAST_MQ_WAR_SYNC")) != 0);
        const bool had_staging = has_staging_in_batch;
        const uint64_t batch_staging_end = staging_head;
        has_staging_in_batch = false;
        pending_war_lane_mask = 0u;

        MqExecSlot ms = acquire_mq_slot(3u, 1u);
        if (ms.cbs.empty()) return;
        VkCommandBuffer cb = ms.cbs[0];
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        BeginCommandBuffer(cb, &bi);
        emit_pending_preamble(cb);
        EndCommandBuffer(cb);
        const uint64_t cand_val = upload_sem_val + 1ull;
        uint64_t cand_waited[3] = {last_lane_waited_by_upload[0], last_lane_waited_by_upload[1], last_lane_waited_by_upload[2]};
        auto st0 = std::chrono::steady_clock::now();
        VkResult sr = VK_SUCCESS;
        if (QueueSubmit2 && upload_sem) {
            VkSemaphoreSubmitInfo w_infos[3];
            uint32_t wcnt = 0;
            if (war_sync) {
                uint64_t war_req[3] = {0, 0, 0};
                std::vector<smrast::sync::IntervalHazardTracker::MemSpan> spans;
                hazard_tracker.query_war(spans, war_req);
                for (int l = 0; l < 3; ++l) {
                    const uint64_t rv = std::min(lane_resolved_val(static_cast<uint8_t>(l)), war_req[l]);
                    if (lane_done_sem[l] && rv > cand_waited[l]) {
                        w_infos[wcnt++] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                            lane_done_sem[l], rv, VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0};
                        cand_waited[l] = rv;
                    }
                }
            }
            VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cb, 0};
            VkSemaphoreSubmitInfo sigi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, upload_sem, cand_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
            VkSubmitInfo2 si2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, wcnt, wcnt ? w_infos : nullptr, 1, &cbsi, 1, &sigi};
            sr = QueueSubmit2(q_slots[3], 1, &si2, ms.fence);
        } else {
            VkSemaphore w_sems[3]; uint64_t w_vals[3]; VkPipelineStageFlags w_stages[3];
            uint32_t wcnt = 0;
            if (war_sync) {
                uint64_t war_req[3] = {0, 0, 0};
                std::vector<smrast::sync::IntervalHazardTracker::MemSpan> spans;
                hazard_tracker.query_war(spans, war_req);
                for (int l = 0; l < 3; ++l) {
                    const uint64_t rv = std::min(lane_resolved_val(static_cast<uint8_t>(l)), war_req[l]);
                    if (lane_done_sem[l] && rv > cand_waited[l]) {
                        w_sems[wcnt] = lane_done_sem[l];
                        w_vals[wcnt] = rv;
                        w_stages[wcnt] = VK_PIPELINE_STAGE_TRANSFER_BIT;
                        wcnt++;
                        cand_waited[l] = rv;
                    }
                }
            }
            VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, nullptr,
                wcnt, wcnt ? w_vals : nullptr,
                upload_sem ? 1u : 0u, upload_sem ? &cand_val : nullptr};
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, (upload_sem || wcnt) ? (void*)&tsi : nullptr,
                wcnt, wcnt ? w_sems : nullptr, wcnt ? w_stages : nullptr,
                1, &cb, upload_sem ? 1u : 0u, upload_sem ? &upload_sem : nullptr};
            sr = QueueSubmit(q_slots[3], 1, &si, ms.fence);
        }
        prof_submit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st0).count();
        if (sr == VK_SUCCESS) {
            upload_sem_val = cand_val;
            for (int l = 0; l < 3; ++l) last_lane_waited_by_upload[l] = cand_waited[l];
            stat_batches_submitted++;
            if (had_staging) {
                staging_inflight.push_back({upload_sem, cand_val, batch_staging_end});
            }
            mq_inflight[3].push_back(std::move(ms));
        } else {
            stat_submit_fail++;
            sync_faulted = true;
            fprintf(stderr, "[replay] ERROR: flush_mq_uploads QueueSubmit failed r=%d\n", (int)sr);
            if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
            if (ms.cp && ResetCommandPool) ResetCommandPool(dev, ms.cp, 0);
            mq_free[3].push_back(std::move(ms));
        }
    }

    template<typename Fn>
    void submit_mq_upload_cmd(Fn&& fn) {
        if (device_lost) return;
        static bool war_sync = (getenv("SMRAST_MQ_WAR_SYNC") == nullptr || atoi(getenv("SMRAST_MQ_WAR_SYNC")) != 0);
        const bool had_staging = has_staging_in_batch;
        const uint64_t batch_staging_end = staging_head;
        has_staging_in_batch = false;
        pending_war_lane_mask = 0u;
        MqExecSlot ms = acquire_mq_slot(3u, 1u);
        if (ms.cbs.empty()) return;
        VkCommandBuffer cb = ms.cbs[0];
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        BeginCommandBuffer(cb, &bi);
        emit_pending_preamble(cb);
        fn(cb);
        EndCommandBuffer(cb);
        const uint64_t cand_val = upload_sem_val + 1ull;
        uint64_t cand_waited[3] = {last_lane_waited_by_upload[0], last_lane_waited_by_upload[1], last_lane_waited_by_upload[2]};
        VkResult sr = VK_SUCCESS;
        if (QueueSubmit2 && upload_sem) {
            VkSemaphoreSubmitInfo w_infos[3];
            uint32_t wcnt = 0;
            if (war_sync) {
                uint64_t war_req[3] = {0, 0, 0};
                std::vector<smrast::sync::IntervalHazardTracker::MemSpan> spans;
                hazard_tracker.query_war(spans, war_req);
                for (int l = 0; l < 3; ++l) {
                    const uint64_t rv = std::min(lane_resolved_val(static_cast<uint8_t>(l)), war_req[l]);
                    if (lane_done_sem[l] && rv > cand_waited[l]) {
                        w_infos[wcnt++] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                            lane_done_sem[l], rv, VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0};
                        cand_waited[l] = rv;
                    }
                }
            }
            VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cb, 0};
            VkSemaphoreSubmitInfo sigi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, upload_sem, cand_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
            VkSubmitInfo2 si2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, wcnt, wcnt ? w_infos : nullptr, 1, &cbsi, 1, &sigi};
            sr = QueueSubmit2(q_slots[3], 1, &si2, ms.fence);
        } else {
            VkSemaphore w_sems[3]; uint64_t w_vals[3]; VkPipelineStageFlags w_stages[3];
            uint32_t wcnt = 0;
            if (war_sync) {
                uint64_t war_req[3] = {0, 0, 0};
                std::vector<smrast::sync::IntervalHazardTracker::MemSpan> spans;
                hazard_tracker.query_war(spans, war_req);
                for (int l = 0; l < 3; ++l) {
                    const uint64_t rv = std::min(lane_resolved_val(static_cast<uint8_t>(l)), war_req[l]);
                    if (lane_done_sem[l] && rv > cand_waited[l]) {
                        w_sems[wcnt] = lane_done_sem[l];
                        w_vals[wcnt] = rv;
                        w_stages[wcnt] = VK_PIPELINE_STAGE_TRANSFER_BIT;
                        wcnt++;
                        cand_waited[l] = rv;
                    }
                }
            }
            VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, nullptr,
                wcnt, wcnt ? w_vals : nullptr,
                upload_sem ? 1u : 0u, upload_sem ? &cand_val : nullptr};
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, (upload_sem || wcnt) ? (void*)&tsi : nullptr,
                wcnt, wcnt ? w_sems : nullptr, wcnt ? w_stages : nullptr,
                1, &cb, upload_sem ? 1u : 0u, upload_sem ? &upload_sem : nullptr};
            sr = QueueSubmit(q_slots[3], 1, &si, ms.fence);
        }
        if (sr == VK_SUCCESS) {
            upload_sem_val = cand_val;
            for (int l = 0; l < 3; ++l) last_lane_waited_by_upload[l] = cand_waited[l];
            if (had_staging) {
                staging_inflight.push_back({upload_sem, cand_val, batch_staging_end});
            }
            mq_inflight[3].push_back(std::move(ms));
        } else {
            stat_submit_fail++;
            sync_faulted = true;
            fprintf(stderr, "[replay] ERROR: submit_mq_upload_cmd QueueSubmit failed r=%d\n", (int)sr);
            if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
            if (ms.cp && ResetCommandPool) ResetCommandPool(dev, ms.cp, 0);
            mq_free[3].push_back(std::move(ms));
        }
    }

    void retire_slot(size_t s) {
        FrameSlot& sl = slots[s];
        bool proven_complete = true;
        if (mq_present_inflight[s] && !device_lost && mq_present_fences[s]) {
            auto wt0 = std::chrono::steady_clock::now();
            VkResult wr = WaitForFences(dev, 1, &mq_present_fences[s], VK_TRUE, UINT64_MAX);
            prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
            if (wr != VK_SUCCESS) {
                stat_submit_fail++;
                sync_faulted = true;
                proven_complete = false;
                fprintf(stderr, "[replay] ERROR: retire_slot(%zu) mq_present WaitForFences r=%d\n", s, (int)wr);
                if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
            } else {
                ResetFences(dev, 1, &mq_present_fences[s]);
                mq_present_inflight[s] = false;
                if (!sl.destroys.empty()) {
                    if (wait_resolved_mq_lanes() != VK_SUCCESS || dag_tracker.unresolved_count() > 0u) proven_complete = false;
                } else {
                    for (uint8_t l = 0; l < 4u; ++l) reap_mq_slot(l);
                }
            }
        }
        if (sl.in_flight && !device_lost) {
            auto wt0 = std::chrono::steady_clock::now();
            VkResult wr = WaitForFences(dev, 1, &sl.fence, VK_TRUE, UINT64_MAX);
            prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
            if (wr != VK_SUCCESS) {
                stat_submit_fail++;
                sync_faulted = true;
                proven_complete = false;
                fprintf(stderr, "[replay] ERROR: retire_slot(%zu) WaitForFences r=%d (seq=%llu)\n",
                        s, (int)wr, (unsigned long long)sl.submit_seq);
                if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
            } else {
                ResetFences(dev, 1, &sl.fence);
                sl.in_flight = false;
            }
        }
        if (!proven_complete) return; // Fail-closed: NEVER reset pools or destroy objects without CompletionProof!
        if (sl.cb_used > 0 || sl.cb_submitted > 0) {
            if (!device_lost && sl.cp && ResetCommandPool) ResetCommandPool(dev, sl.cp, 0);
            sl.cb_used = 0;
            sl.cb_submitted = 0;
        }
        sl.has_staging = false;
        sl.staging_start = 0;
        sl.staging_end = 0;
        if (!sl.destroys.empty()) exec_destroys(sl.destroys);
    }

    void begin_frame() {
        if (sync_mode) return;
        cur_slot = (cur_slot + 1) % NUM_SLOTS;
        retire_slot(cur_slot);
    }

    VkCommandBuffer acquire_cb() {
        if (sync_mode) {
            if (cb_used >= cb_pool.size()) {
                VkCommandBuffer ncb = VK_NULL_HANDLE;
                VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
                if (AllocateCommandBuffers(dev, &cbai, &ncb) != VK_SUCCESS || !ncb) return aux_cb;
                cb_pool.push_back(ncb);
            }
            VkCommandBuffer out = cb_pool[cb_used++];
            ResetCommandBuffer(out, 0);
            return out;
        }
        FrameSlot& sl = slots[cur_slot];
        if (sl.cb_used >= sl.cbs.size()) {
            VkCommandBuffer ncb = VK_NULL_HANDLE;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, sl.cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (AllocateCommandBuffers(dev, &cbai, &ncb) != VK_SUCCESS || !ncb) return aux_cb;
            sl.cbs.push_back(ncb);
        }
        return sl.cbs[sl.cb_used++];
    }

    void emit_pending_preamble(VkCommandBuffer cb) {
        if (!pending_qresets.empty()) {
            for (const auto& qr : pending_qresets) {
                if (CmdResetQueryPool && qr.qp && qr.count > 0) {
                    CmdResetQueryPool(cb, qr.qp, qr.first, qr.count);
                }
            }
            pending_qresets.clear();
        }
        if (pending_upds.empty() && pending_copy_groups.empty()) return;
        // 1. Pre-update barrier: finish all prior reads/writes on destination buffers
        VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT};
        CmdPipelineBarrier(cb,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1, &pre_mb, 0, nullptr, 0, nullptr);

        // 2a. Fast batched vkCmdCopyBuffer from persistent 64 MB staging ring (v4.2 compiled & large uploads)
        if (!pending_copy_groups.empty() && staging_ring_buf && CmdCopyBuffer) {
            std::unordered_set<VkBuffer> written_dsts;
            written_dsts.reserve(pending_copy_groups.size());
            for (size_t gi = 0; gi < pending_copy_groups.size(); ++gi) {
                const auto& grp = pending_copy_groups[gi];
                if (!grp.dst || grp.regions.empty()) continue;
                if (gi > 0 && (!grp.disjoint || written_dsts.count(grp.dst) != 0)) {
                    VkMemoryBarrier waw{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
                    CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       0, 1, &waw, 0, nullptr, 0, nullptr);
                    written_dsts.clear();
                }
                CmdCopyBuffer(cb, staging_ring_buf, grp.dst, static_cast<uint32_t>(grp.regions.size()), grp.regions.data());
                written_dsts.insert(grp.dst);
            }
            if (!pending_upds.empty()) {
                VkMemoryBarrier waw{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
                CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, 1, &waw, 0, nullptr, 0, nullptr);
            }
            pending_copy_groups.clear();
        }

        // 2b. Legacy inline vkCmdUpdateBuffer path (raw uncompiled traces / fallback)
        // Track written ranges per buffer within this batch so overlapping writes get a WAW barrier.
        std::vector<std::pair<VkDeviceSize, VkDeviceSize>> cur_ranges;
        VkBuffer cur_dst = VK_NULL_HANDLE;
        for (const auto& pu : pending_upds) {
            if (pu.dst != cur_dst) {
                cur_dst = pu.dst;
                cur_ranges.clear();
            } else {
                bool overlap = false;
                for (const auto& rg : cur_ranges) {
                    if (pu.dst_off < rg.second && (pu.dst_off + pu.size) > rg.first) { overlap = true; break; }
                }
                if (overlap) {
                    VkMemoryBarrier waw{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
                    CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       0, 1, &waw, 0, nullptr, 0, nullptr);
                    cur_ranges.clear();
                }
            }
            cur_ranges.push_back({pu.dst_off, pu.dst_off + pu.size});
            const uint8_t* p = pending_upd_bytes.data() + pu.data_off;
            VkDeviceSize rem = pu.size;
            VkDeviceSize off = pu.dst_off;
            while (rem > 0) {
                VkDeviceSize chunk = std::min<VkDeviceSize>(rem, 65536ull);
                CmdUpdateBuffer(cb, pu.dst, off, chunk, p);
                p += chunk;
                off += chunk;
                rem -= chunk;
            }
        }
        pending_upds.clear();
        pending_upd_bytes.clear();

        // 3. Post-update barrier: make written bytes visible to ALL subsequent GPU commands
        VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
        CmdPipelineBarrier(cb,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            0, 1, &post_mb, 0, nullptr, 0, nullptr);
    }

    void submit_current_batch(bool with_fence) {
        if (sync_mode) {
            flush_pending_cbs();
            return;
        }
        FrameSlot& sl = slots[cur_slot];
        if (!in_suspended_rp && (!pending_upds.empty() || !pending_qresets.empty())) {
            VkCommandBuffer cb = acquire_cb();
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            BeginCommandBuffer(cb, &bi);
            emit_pending_preamble(cb);
            EndCommandBuffer(cb);
        }
        size_t cnt = sl.cb_used - sl.cb_submitted;
        if (cnt == 0 && !with_fence) return;
        if (!device_lost) {
            auto st0 = std::chrono::steady_clock::now();
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = (uint32_t)cnt;
            si.pCommandBuffers = cnt ? (sl.cbs.data() + sl.cb_submitted) : nullptr;
            VkFence f = with_fence ? sl.fence : VK_NULL_HANDLE;
            VkResult sr = QueueSubmit(q, 1, &si, f);
            prof_submit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st0).count();
            stat_batches_submitted++;
            if (sr != VK_SUCCESS) {
                stat_submit_fail++;
                if (stat_submit_fail <= 5) {
                    fprintf(stderr, "[replay] ERROR: submit_current_batch submit=%d (cnt=%zu, fence=%d)\n",
                            (int)sr, cnt, (int)with_fence);
                }
                if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
            }
        }
        sl.cb_submitted = sl.cb_used;
        in_suspended_rp = false;
        if (with_fence) {
            sl.in_flight = true;
            sl.submit_seq = ++global_submit_seq;
        }
    }

    bool drain_all_gpu() {
        stat_drains++;
        if (sync_mode) {
            flush_pending_cbs();
            bound_non_uab_ds.clear();
            return !device_lost && !sync_faulted;
        }
        if (seen_mq) {
            flush_mq_uploads();
            FrameSlot& cur = slots[cur_slot];
            if (cur.cb_used > cur.cb_submitted) submit_current_batch(false);
            bool all_queues_idle = false;
            if (!device_lost) {
                VkResult wr = wait_resolved_mq_lanes();
                if (wr == VK_SUCCESS && dag_tracker.unresolved_count() == 0u) {
                    auto wt0 = std::chrono::steady_clock::now();
                    VkResult qwr = QueueWaitIdle(q_slots[3]);
                    for (int l = 0; l < 3 && qwr == VK_SUCCESS; ++l) {
                        if (q_slots[l] != q_slots[3]) qwr = QueueWaitIdle(q_slots[l]);
                    }
                    prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
                    if (qwr == VK_SUCCESS) {
                        all_queues_idle = true;
                    } else {
                        stat_submit_fail++;
                        sync_faulted = true;
                        fprintf(stderr, "[replay] ERROR: drain_all_gpu(mq) QueueWaitIdle r=%d\n", (int)qwr);
                        if (qwr == VK_ERROR_DEVICE_LOST) device_lost = true;
                    }
                }
            }
            for (uint8_t l = 0; l < 4u; ++l) reap_mq_slot(l);
            // P0-01 FAIL-CLOSED LIFETIME INVARIANT:
            // NEVER reset in-flight staging, fences, command pools, or deferred destroys unless
            // GPU completion is strictly proven (`all_queues_idle == true`, VUID-01123).
            if (!all_queues_idle) {
                if (!device_lost) {
                    fprintf(stderr, "[replay] WARN: drain_all_gpu(mq) completion unproven (unresolved_dag=%zu); skipping unsafe resource retirement\n",
                            dag_tracker.unresolved_count());
                }
                return false;
            }
            staging_inflight.clear();
            hazard_tracker.retire_completed(lane_done_val);
            staging_head = 0;
            staging_tail = 0;
            has_staging_in_batch = false;
            pending_war_lane_mask = 0u;
            pending_lazy_retire = false;
            for (size_t s = 0; s < NUM_SLOTS; ++s) {
                if (mq_present_inflight[s] && !device_lost && mq_present_fences[s]) {
                    ResetFences(dev, 1, &mq_present_fences[s]);
                }
                mq_present_inflight[s] = false;
                FrameSlot& sl = slots[s];
                if (sl.in_flight && !device_lost && sl.fence) ResetFences(dev, 1, &sl.fence);
                sl.in_flight = false;
                if (sl.cb_used > 0 || sl.cb_submitted > 0) {
                    if (!device_lost && sl.cp && ResetCommandPool) ResetCommandPool(dev, sl.cp, 0);
                    sl.cb_used = 0; sl.cb_submitted = 0;
                }
                if (!sl.destroys.empty()) exec_destroys(sl.destroys);
            }
            in_suspended_rp = false;
            bound_non_uab_ds.clear();
            return true;
        }
        FrameSlot& cur = slots[cur_slot];
        if (cur.cb_used > cur.cb_submitted || !pending_upds.empty() || !pending_qresets.empty()) {
            submit_current_batch(false);
        }
        bool idle_ok = false;
        if (!device_lost) {
            auto wt0 = std::chrono::steady_clock::now();
            VkResult wr = QueueWaitIdle(q);
            prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
            if (wr == VK_SUCCESS) {
                idle_ok = true;
            } else {
                stat_submit_fail++;
                sync_faulted = true;
                fprintf(stderr, "[replay] ERROR: drain_all_gpu QueueWaitIdle r=%d\n", (int)wr);
                if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
            }
        }
        if (!idle_ok) return false;
        for (size_t s = 0; s < NUM_SLOTS; ++s) {
            FrameSlot& sl = slots[s];
            if (sl.in_flight && !device_lost && sl.fence) {
                ResetFences(dev, 1, &sl.fence);
            }
            sl.in_flight = false;
            if (sl.cb_used > 0 || sl.cb_submitted > 0) {
                if (!device_lost && sl.cp && ResetCommandPool) ResetCommandPool(dev, sl.cp, 0);
                sl.cb_used = 0;
                sl.cb_submitted = 0;
            }
            sl.has_staging = false;
            sl.staging_start = 0;
            sl.staging_end = 0;
            if (!sl.destroys.empty()) exec_destroys(sl.destroys);
        }
        in_suspended_rp = false;
        bound_non_uab_ds.clear();
        return true;
    }

    void flush_pending_cbs() {
        if (!sync_mode) {
            drain_all_gpu();
            return;
        }
        if (cb_used == 0) return;
        if (cb_used > 1) stat_suspended_batches++;
        if (!device_lost) {
            auto st0 = std::chrono::steady_clock::now();
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = (uint32_t)cb_used;
            si.pCommandBuffers = cb_pool.data();
            VkResult sr = QueueSubmit(q, 1, &si, VK_NULL_HANDLE);
            auto wt0 = std::chrono::steady_clock::now();
            prof_submit_ms += std::chrono::duration<double, std::milli>(wt0 - st0).count();
            VkResult wr = (sr == VK_SUCCESS) ? QueueWaitIdle(q) : sr;
            prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
            if (sr != VK_SUCCESS || wr != VK_SUCCESS) {
                stat_submit_fail++;
                if (stat_submit_fail <= 5) {
                    fprintf(stderr, "[replay] ERROR: flush_pending_cbs submit=%d wait=%d (cb_used=%zu)\n",
                            (int)sr, (int)wr, cb_used);
                }
                if (sr == VK_ERROR_DEVICE_LOST || wr == VK_ERROR_DEVICE_LOST) device_lost = true;
            }
        }
        cb_used = 0;
        in_suspended_rp = false;
    }

    VkBuffer ensure_mem_alias_buf(uint64_t mid) {
        // First prefer an existing full-heap app buffer (zero extra GPU VA allocation!)
        auto fbit = mem_full_buf_id.find(mid);
        if (fbit != mem_full_buf_id.end()) {
            VkBuffer fb = lookup(bufs, fbit->second);
            if (fb) {
                auto bsit = buf_sizes.find(fbit->second);
                mem_alias_sizes[mid] = (bsit != buf_sizes.end()) ? bsit->second : mem_sizes[mid];
                return fb;
            }
            mem_full_buf_id.erase(fbit);
        }
        auto it = mem_alias_bufs.find(mid);
        if (it != mem_alias_bufs.end()) return it->second;
        if (mem_alias_failed.count(mid) || mem_is_ded_img.count(mid)) return VK_NULL_HANDLE;
        auto dit = mem_ded_buf_id.find(mid);
        if (dit != mem_ded_buf_id.end()) {
            VkBuffer db = lookup(bufs, dit->second);
            if (db) {
                auto bsit = buf_sizes.find(dit->second);
                mem_alias_sizes[mid] = (bsit != buf_sizes.end()) ? bsit->second : mem_sizes[mid];
                return db; // owned by bufs[dit->second], not mem_alias_bufs
            }
            mem_alias_failed.insert(mid);
            return VK_NULL_HANDLE;
        }
        auto mit = mems.find(mid);
        auto sit = mem_sizes.find(mid);
        auto tit = mem_mtis.find(mid);
        if (mit == mems.end() || sit == mem_sizes.end() || tit == mem_mtis.end() || sit->second == 0) {
            mem_alias_failed.insert(mid);
            return VK_NULL_HANDLE;
        }
        VkDeviceSize msz = sit->second;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, msz,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        VkBuffer ab = VK_NULL_HANDLE;
        if (CreateBuffer(dev, &bci, nullptr, &ab) == VK_SUCCESS && ab) {
            VkMemoryRequirements mr{};
            GetBufferMemoryRequirements(dev, ab, &mr);
            if ((mr.memoryTypeBits & (1u << tit->second)) && mr.size <= msz &&
                BindBufferMemory(dev, ab, mit->second, 0) == VK_SUCCESS) {
                mem_alias_bufs[mid] = ab;
                mem_alias_sizes[mid] = msz;
                return ab;
            }
            DestroyBuffer(dev, ab, nullptr);
        }
        mem_alias_failed.insert(mid);
        return VK_NULL_HANDLE;
    }

    void apply_host_mem_write(uint64_t mid, uint64_t off, const uint8_t* src, size_t len) {
        if (len == 0) return;
        mem_content_ver[mid]++;
        auto pit = mapped_ptrs.find(mid);
        if (pit == mapped_ptrs.end()) return;
        // Fast direct write when GPU is completely idle or in --sync mode
        static bool no_staging = (getenv("SMRAST_PIPE_NO_STAGING") != nullptr && atoi(getenv("SMRAST_PIPE_NO_STAGING")) != 0);
        if (sync_mode || no_staging || !has_gpu_work_inflight()) {
            if (seen_mq && (sync_mode || no_staging)) {
                flush_mq_uploads();
                wait_resolved_mq_lanes();
            } else if (no_staging && !sync_mode && has_gpu_work_inflight()) {
                drain_all_gpu();
            }
            if (!bda_ranges.empty() || !sbt_remap.empty()) {
                std::vector<uint8_t> tmp(src, src + len);
                relocate_bda_bytes(tmp.data(), len);
                patch_sbt_handles(tmp.data(), len);
                std::memcpy(pit->second + off, tmp.data(), len);
            } else {
                std::memcpy(pit->second + off, src, len);
            }
            return;
        }
        // Fast-path: persistent 64 MB staging ring + batched vkCmdCopyBuffer (handles ANY size up to 32 MB with zero drain!)
        VkBuffer alias = ensure_mem_alias_buf(mid);
        auto asit = mem_alias_sizes.find(mid);
        if (seen_mq && alias && asit != mem_alias_sizes.end() && off + len <= asit->second && off + len <= mem_sizes[mid] && CmdCopyBuffer) {
            uint64_t ring_off = 0;
            if (alloc_staging_slice(len, ring_off)) {
                uint8_t* dst_p = staging_ring_ptr + ring_off;
                std::memcpy(dst_p, src, len);
                if (!bda_ranges.empty()) relocate_bda_bytes(dst_p, len);
                if (!sbt_remap.empty()) patch_sbt_handles(dst_p, len);
                if (!pending_copy_groups.empty() && pending_copy_groups.back().dst == alias &&
                    !pending_copy_groups.back().disjoint && pending_copy_groups.back().regions.size() < 256u) {
                    // Check overlap with last group's regions only if small; if overlapping, start a new group for WAW barrier
                    bool ovl = false;
                    for (const auto& r : pending_copy_groups.back().regions) {
                        if (off < r.dstOffset + r.size && (off + len) > r.dstOffset) { ovl = true; break; }
                    }
                    if (!ovl) {
                        pending_copy_groups.back().regions.push_back({ring_off, (VkDeviceSize)off, (VkDeviceSize)len});
                    } else {
                        pending_copy_groups.push_back({alias, {{ring_off, (VkDeviceSize)off, (VkDeviceSize)len}}, false});
                    }
                } else {
                    pending_copy_groups.push_back({alias, {{ring_off, (VkDeviceSize)off, (VkDeviceSize)len}}, false});
                }
                has_staging_in_batch = true;
                pending_war_lane_mask = 0x7u;
                stat_staging_copies++;
                stat_staging_bytes += len;
                return;
            }
        }
        // Fallback: Pipelined GPU inline vkCmdUpdateBuffer for <= 256 KB updates (zero extra VkDeviceMemory!)
        // If pending_upd_bytes nears 4 MB, flush an async transfer CB with ZERO CPU wait!
        if (len > 256ull * 1024ull) alias = VK_NULL_HANDLE;
        uint64_t a_off = off & ~3ull;
        uint64_t a_end = (off + len + 3ull) & ~3ull;
        auto& sh = mem_shadows[mid];
        if (alias && asit != mem_alias_sizes.end() && a_end <= asit->second && a_end <= mem_sizes[mid] && CmdUpdateBuffer) {
            if (!in_suspended_rp && !pending_upds.empty() && pending_upd_bytes.size() + (a_end - a_off) > 4ull * 1024ull * 1024ull) {
                if (seen_mq) flush_mq_uploads();
                else submit_current_batch(false);
            }
            if (sh.size() < a_end) sh.resize((size_t)a_end, 0u);
            size_t a_len = (size_t)(a_end - a_off);
            size_t vec_off = pending_upd_bytes.size();
            pending_upd_bytes.resize(vec_off + a_len);
            uint8_t* dst_p = pending_upd_bytes.data() + vec_off;
            std::memcpy(dst_p, sh.data() + a_off, a_len);
            if (!bda_ranges.empty()) relocate_bda_bytes(dst_p, a_len);
            if (!sbt_remap.empty()) patch_sbt_handles(dst_p, a_len);
            pending_upds.push_back({alias, vec_off, (VkDeviceSize)a_off, (VkDeviceSize)a_len});
            stat_staging_copies++;
            stat_staging_bytes += a_len;
            return;
        }
        stat_drain_mem++;
        if (stat_drain_mem <= 10) {
            fprintf(stderr, "[replay] NOTE: drain_mem #%llu mid=0x%llx off=%llu len=%zu alias=%p msz=%llu\n",
                    (unsigned long long)stat_drain_mem, (unsigned long long)mid, (unsigned long long)off, len,
                    (void*)alias, (unsigned long long)(mem_sizes.count(mid) ? mem_sizes[mid] : 0ull));
        }
        drain_all_gpu();
        if (!bda_ranges.empty() || !sbt_remap.empty()) {
            std::vector<uint8_t> tmp(src, src + len);
            relocate_bda_bytes(tmp.data(), len);
            patch_sbt_handles(tmp.data(), len);
            std::memcpy(pit->second + off, tmp.data(), len);
        } else {
            std::memcpy(pit->second + off, src, len);
        }
    }

    bool add_desc_pool(bool uab) {
        std::vector<VkDescriptorPoolSize> dps = {
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 32768},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 16384},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32768},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 8192},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 65536},
            {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 65536},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 16384},
            {VK_DESCRIPTOR_TYPE_SAMPLER, 16384},
            {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 16384},
            {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 16384},
            {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 4096},
        };
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        if (has_as) dps.push_back({VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 4096});
#endif
        VkDescriptorPoolCreateFlags fl = (uab && has_uab) ? (VkDescriptorPoolCreateFlags)VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT : 0u;
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, fl, 65536, (uint32_t)dps.size(), dps.data()};
        VkDescriptorPool p = VK_NULL_HANDLE;
        if (CreateDescriptorPool(dev, &dpci, nullptr, &p) != VK_SUCCESS || !p) return false;
        (uab ? dp_uab_list : dp_list).push_back(p);
        return true;
    }

    VkDescriptorPool create_custom_dsl_pool(const DslMeta& meta, uint32_t var_cnt, uint32_t max_sets) {
        std::unordered_map<uint32_t, uint32_t> counts;
        for (size_t i = 0; i < meta.bindings.size(); ++i) {
            uint32_t cnt = meta.bindings[i].second;
            if (meta.has_var_cnt && var_cnt > 0 && i + 1 == meta.bindings.size()) cnt = var_cnt;
            if (cnt == 0) cnt = 1;
            counts[(uint32_t)meta.bindings[i].first] += cnt;
        }
        std::vector<VkDescriptorPoolSize> dps;
        dps.reserve(counts.size());
        std::vector<VkDescriptorType> merged_mut_types;
        VkMutableDescriptorTypeListEXT pool_ml{};
        VkMutableDescriptorTypeCreateInfoEXT mci{VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT};
        // Put VK_DESCRIPTOR_TYPE_MUTABLE_EXT at index 0 so pMutableDescriptorTypeLists[0] matches it 1:1 per spec!
        auto mut_it = counts.find((uint32_t)VK_DESCRIPTOR_TYPE_MUTABLE_EXT);
        if (mut_it != counts.end()) {
            uint64_t total = (uint64_t)mut_it->second * (uint64_t)max_sets;
            if (total > 0x7FFFFFFFull) total = 0x7FFFFFFFull;
            dps.push_back({VK_DESCRIPTOR_TYPE_MUTABLE_EXT, (uint32_t)total});
            for (const auto& ml : meta.mut_lists) {
                for (VkDescriptorType t : ml) {
                    if (std::find(merged_mut_types.begin(), merged_mut_types.end(), t) == merged_mut_types.end())
                        merged_mut_types.push_back(t);
                }
            }
            if (!merged_mut_types.empty()) {
                pool_ml.descriptorTypeCount = (uint32_t)merged_mut_types.size();
                pool_ml.pDescriptorTypes = merged_mut_types.data();
                mci.mutableDescriptorTypeListCount = 1u;
                mci.pMutableDescriptorTypeLists = &pool_ml;
            }
        }
        for (const auto& kv : counts) {
            if (kv.first == (uint32_t)VK_DESCRIPTOR_TYPE_MUTABLE_EXT) continue;
            uint64_t total = (uint64_t)kv.second * (uint64_t)max_sets;
            if (total > 0x7FFFFFFFull) total = 0x7FFFFFFFull;
            dps.push_back({(VkDescriptorType)kv.first, (uint32_t)total});
        }
        if (dps.empty()) dps.push_back({VK_DESCRIPTOR_TYPE_SAMPLER, max_sets});
        VkDescriptorPoolCreateFlags fl = (meta.is_uab && has_uab) ? (VkDescriptorPoolCreateFlags)VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT : 0u;
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            (has_mutable_ds && mci.mutableDescriptorTypeListCount > 0) ? (void*)&mci : nullptr,
            fl, max_sets, (uint32_t)dps.size(), dps.data()};
        VkDescriptorPool p = VK_NULL_HANDLE;
        if (CreateDescriptorPool(dev, &dpci, nullptr, &p) == VK_SUCCESS && p) {
            dp_uab_list.push_back(p);
            return p;
        }
        return VK_NULL_HANDLE;
    }

    VkDescriptorSet alloc_ds(uint64_t dsl_id, uint32_t var_cnt = 0) {
        VkDescriptorSetLayout dsl = lookup(dsls, dsl_id);
        if (!dsl) { stat_ds_fail++; return VK_NULL_HANDLE; }
        auto mit = dsl_metas.find(dsl_id);
        const DslMeta* meta = (mit != dsl_metas.end()) ? &mit->second : nullptr;
        bool need_custom = (var_cnt > 1024u) || (meta && (meta->has_mutable || meta->has_var_cnt));
        VkDescriptorSetVariableDescriptorCountAllocateInfo vci{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO, nullptr, 1, &var_cnt};
        const void* pnext = (var_cnt > 0u) ? (const void*)&vci : nullptr;
        if (need_custom && meta) {
            if (var_cnt <= 1024u) {
                for (int attempt = 0; attempt < 2; ++attempt) {
                    if (!mit->second.cached_pool)
                        mit->second.cached_pool = create_custom_dsl_pool(mit->second, var_cnt, 1024u);
                    if (!mit->second.cached_pool) break;
                    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, pnext, mit->second.cached_pool, 1, &dsl};
                    VkDescriptorSet ds = VK_NULL_HANDLE;
                    if (AllocateDescriptorSets(dev, &dsai, &ds) == VK_SUCCESS && ds) return ds;
                    mit->second.cached_pool = VK_NULL_HANDLE;
                }
            }
            VkDescriptorPool dp = create_custom_dsl_pool(*meta, var_cnt, 1u);
            if (dp) {
                VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, pnext, dp, 1, &dsl};
                VkDescriptorSet ds = VK_NULL_HANDLE;
                if (AllocateDescriptorSets(dev, &dsai, &ds) == VK_SUCCESS && ds) return ds;
            }
            stat_ds_fail++;
            return VK_NULL_HANDLE;
        }
        bool use_uab = (meta && meta->is_uab && has_uab);
        auto& plist = use_uab ? dp_uab_list : dp_list;
        for (int attempt = 0; attempt < 2; ++attempt) {
            if (plist.empty() && !add_desc_pool(use_uab)) { stat_ds_fail++; return VK_NULL_HANDLE; }
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, pnext, plist.back(), 1, &dsl};
            VkDescriptorSet ds = VK_NULL_HANDLE;
            if (AllocateDescriptorSets(dev, &dsai, &ds) == VK_SUCCESS && ds) return ds;
            if (!add_desc_pool(use_uab)) { stat_ds_fail++; return VK_NULL_HANDLE; }
        }
        stat_ds_fail++;
        return VK_NULL_HANDLE;
    }

    void init_dummies() {
        // 4KB zero-filled dummy buffer + texel buffer view
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 4096,
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
        if (CreateBuffer(dev, &bci, nullptr, &dummy_buf) == VK_SUCCESS && dummy_buf) {
            VkMemoryRequirements mr{};
            GetBufferMemoryRequirements(dev, dummy_buf, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
            if (AllocateMemory(dev, &mai, nullptr, &dummy_buf_mem) == VK_SUCCESS && dummy_buf_mem) {
                BindBufferMemory(dev, dummy_buf, dummy_buf_mem, 0);
                void* p = nullptr;
                if (MapMemory(dev, dummy_buf_mem, 0, mr.size, 0, &p) == VK_SUCCESS && p) {
                    std::memset(p, 0, (size_t)mr.size);
                    UnmapMemory(dev, dummy_buf_mem);
                }
            }
            if (CreateBufferView) {
                VkBufferViewCreateInfo bvci{VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, nullptr, 0, dummy_buf, VK_FORMAT_R32G32B32A32_SFLOAT, 0, 4096};
                CreateBufferView(dev, &bvci, nullptr, &dummy_bview);
            }
        }
        // 1x1 RGBA8 dummy image + view + sampler
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
            {1, 1, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
        if (CreateImage(dev, &ici, nullptr, &dummy_img) == VK_SUCCESS && dummy_img) {
            VkMemoryRequirements mr{};
            GetImageMemoryRequirements(dev, dummy_img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (AllocateMemory(dev, &mai, nullptr, &dummy_img_mem) == VK_SUCCESS && dummy_img_mem)
                BindImageMemory(dev, dummy_img, dummy_img_mem, 0);
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, dummy_img,
                VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            CreateImageView(dev, &vci, nullptr, &dummy_view);
            // Transition dummy_img UNDEFINED -> GENERAL so Native HW Vulkan never sees UNDEFINED layout
            ResetCommandBuffer(aux_cb, 0);
            VkCommandBufferBeginInfo dbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            BeginCommandBuffer(aux_cb, &dbi);
            VkImageMemoryBarrier dimb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                dummy_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            CmdPipelineBarrier(aux_cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &dimb);
            EndCommandBuffer(aux_cb);
            VkSubmitInfo dsi{VK_STRUCTURE_TYPE_SUBMIT_INFO}; dsi.commandBufferCount = 1; dsi.pCommandBuffers = &aux_cb;
            QueueSubmit(q, 1, &dsi, VK_NULL_HANDLE);
            QueueWaitIdle(q);
        }
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_NEAREST; sci.minFilter = VK_FILTER_NEAREST;
        sci.maxLod = 1.0f;
        CreateSampler(dev, &sci, nullptr, &dummy_samp);
    }

    VkShaderModule get_or_create_inline_mod(uint64_t h0, uint64_t h1, const std::string& pool_dir, const ZstdDec& zstd) {
        uint64_t k = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
        auto it = inline_mods.find(k);
        if (it != inline_mods.end()) return it->second;
        std::string pf = find_pool_file(pool_dir, h0, h1, "spv");
        std::vector<uint8_t> spv;
        VkShaderModule sm = VK_NULL_HANDLE;
        if (!pf.empty() && zstd.read_file(pf, spv) && spv.size() >= 20) {
            uint64_t sh = 0ull;
            if (tap_cfg.enabled) {
                sh = sm_replay_tap_hash_spv(reinterpret_cast<const uint32_t*>(spv.data()), spv.size() / 4u);
                inline_mod_spv_hash[k] = sh;
            }
            if (tap_cfg.asset_mrt_enabled || (tap_cfg.gbuf_enabled && sh != 0ull && tap_fs_normal_info.find(sh) == tap_fs_normal_info.end())) {
                size_t nw = spv.size() / 4u;
                std::vector<uint32_t> words(nw);
                std::memcpy(words.data(), spv.data(), nw * 4u);
                if (tap_cfg.gbuf_enabled && sh != 0ull && tap_fs_normal_info.find(sh) == tap_fs_normal_info.end()) {
                    tap_fs_normal_info[sh] = sm_spirv_detect_fs_normal_mrt(words);
                }
                if (tap_cfg.asset_mrt_enabled) {
                    inline_mod_spv_words[k] = std::move(words);
                }
            }
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size(), (const uint32_t*)spv.data()};
            CreateShaderModule(dev, &smci, nullptr, &sm);
        }
        inline_mods[k] = sm;
        return sm;
    }

    bool ensure_readback(VkDeviceSize bytes) {
        if (rb_cap >= bytes && rb_ptr) return true;
        VkDeviceSize sz = std::max<VkDeviceSize>(bytes, 16ull * 1024ull * 1024ull);
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
        if (CreateBuffer(dev, &bci, nullptr, &rb_buf) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        GetBufferMemoryRequirements(dev, rb_buf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
            find_mem_type_readback(mr.memoryTypeBits)};
        if (AllocateMemory(dev, &mai, nullptr, &rb_mem) != VK_SUCCESS) return false;
        if (BindBufferMemory(dev, rb_buf, rb_mem, 0) != VK_SUCCESS) return false;
        void* p = nullptr;
        if (MapMemory(dev, rb_mem, 0, sz, 0, &p) != VK_SUCCESS || !p) return false;
        rb_ptr = reinterpret_cast<uint8_t*>(p);
        rb_cap = sz;
        return true;
    }

    template<typename M>
    static typename M::mapped_type lookup(const M& m, uint64_t k) {
        auto it = m.find(k);
        return (it != m.end()) ? it->second : VK_NULL_HANDLE;
    }

    VkPipeline resolve_pipe(uint64_t id) {
        auto pit = pipes.find(id);
        if (pit != pipes.end()) return pit->second;
        auto lit = lazy_pipes.find(id);
        if (lit == lazy_pipes.end()) return VK_NULL_HANDLE;
        LazyPipeRec rec = std::move(lit->second);
        lazy_pipes.erase(lit);
        Cursor c{rec.payload.data(), rec.payload.size(), 0, true};
        if (rec.op == SMCL_OP_CREATE_COMP_PIPE) {
            if (tap_cfg.asset_mrt_enabled) {
                tap_saved_comp_pipes[id] = rec;
            }
            (void)c.u64(); (void)c.u64(); (void)c.u64();
            std::string nm = c.str();
            VkShaderModule sm = rec.stage_mods.empty() ? VK_NULL_HANDLE : rec.stage_mods[0];
            uint8_t ext_mask = c.u8();
            if (ext_mask & 1u) {
                uint64_t h0 = c.u64(), h1 = c.u64();
                if (!sm && cur_zstd) sm = get_or_create_inline_mod(h0, h1, cur_pool_dir, *cur_zstd);
            }
            VkPipelineShaderStageCreateFlags st_flags = (ext_mask & 2u) ? (VkPipelineShaderStageCreateFlags)c.u32() : 0u;
            uint32_t req_sg = (ext_mask & 4u) ? c.u32() : 0u;
            uint8_t has_spec = c.u8();
            std::vector<VkSpecializationMapEntry> se;
            std::vector<uint8_t> sd;
            VkSpecializationInfo si{};
            if (has_spec) {
                uint32_t ec = c.u32(); se.resize(ec);
                for (uint32_t k = 0; k < ec; ++k) c.pod(se[k]);
                uint32_t dsz = c.u32();
                const uint8_t* dp_b = c.bytes(dsz);
                if (dp_b && dsz) sd.assign(dp_b, dp_b + dsz);
                si = {ec, ec ? se.data() : nullptr, sd.size(), sd.empty() ? nullptr : sd.data()};
            }
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rsg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, req_sg};
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, req_sg ? (const void*)&rsg : nullptr, st_flags, VK_SHADER_STAGE_COMPUTE_BIT, sm, nm.empty() ? "main" : nm.c_str(), has_spec ? &si : nullptr};
            cpci.layout = rec.pl;
            VkPipeline p = VK_NULL_HANDLE;
            VkResult pr = (cpci.layout && cpci.stage.module) ? CreateComputePipelines(dev, pcache, 1, &cpci, nullptr, &p) : VK_ERROR_UNKNOWN;
            if (pr == VK_SUCCESS && p) { pipes[id] = p; stat_pipes_compiled++; return p; }
            stat_pipe_fail++;
            if (stat_pipe_fail <= 10)
                fprintf(stderr, "[replay] WARN: CreateComputePipelines(lazy) failed r=%d id=0x%llx layout=%p mod=%p\n",
                        (int)pr, (unsigned long long)id, (void*)cpci.layout, (void*)cpci.stage.module);
            return VK_NULL_HANDLE;
        }
        // Graphics pipeline (V1 or V2)
        if (tap_cfg.id_pass_enabled || tap_cfg.auto_roi_enabled || tap_cfg.asset_mrt_enabled) {
            tap_saved_gfx_pipes[id] = rec;
        }
        PipeMeta pmeta{};
        (void)c.u64(); (void)c.u64(); (void)c.u64();
        uint32_t subp = c.u32(), stc = c.u32();
        std::vector<std::string> names(stc);
        std::vector<VkPipelineShaderStageCreateInfo> stages(stc);
        std::vector<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo> req_sgs(stc);
        std::vector<std::vector<VkSpecializationMapEntry>> spec_entries(stc);
        std::vector<std::vector<uint8_t>> spec_data(stc);
        std::vector<VkSpecializationInfo> spec_infos(stc);
        for (uint32_t i = 0; i < stc; ++i) {
            stages[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            stages[i].stage = (VkShaderStageFlagBits)c.u32();
            uint64_t rec_mid = c.u64();
            stages[i].module = (i < rec.stage_mods.size()) ? rec.stage_mods[i] : VK_NULL_HANDLE;
            names[i] = c.str();
            stages[i].pName = names[i].empty() ? "main" : names[i].c_str();
            uint8_t ext_mask = c.u8();
            uint64_t st_hash = 0;
            uint64_t skey = (i < rec.stage_spv_keys.size()) ? rec.stage_spv_keys[i] : 0ull;
            if (ext_mask & 1u) {
                uint64_t h0 = c.u64(), h1 = c.u64();
                if (!stages[i].module && cur_zstd) stages[i].module = get_or_create_inline_mod(h0, h1, cur_pool_dir, *cur_zstd);
                skey = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
            }
            if (tap_cfg.enabled) {
                if (skey != 0ull) {
                    auto hit = inline_mod_spv_hash.find(skey);
                    if (hit != inline_mod_spv_hash.end()) st_hash = hit->second;
                }
                if (st_hash == 0 && rec_mid) {
                    auto hmit = mod_spv_hash.find(rec_mid);
                    if (hmit != mod_spv_hash.end()) st_hash = hmit->second;
                }
            }
            if (tap_cfg.enabled) {
                if (stages[i].stage == VK_SHADER_STAGE_VERTEX_BIT || stages[i].stage == VK_SHADER_STAGE_MESH_BIT_EXT) pmeta.vs_hash = st_hash;
                if (stages[i].stage == VK_SHADER_STAGE_FRAGMENT_BIT) pmeta.fs_hash = st_hash;
            }
            if (ext_mask & 2u) stages[i].flags = (VkPipelineShaderStageCreateFlags)c.u32();
            if (ext_mask & 4u) {
                req_sgs[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, c.u32()};
                stages[i].pNext = &req_sgs[i];
            }
            uint8_t has_spec = c.u8();
            if (has_spec) {
                uint32_t ec = c.u32();
                spec_entries[i].resize(ec);
                for (uint32_t k = 0; k < ec; ++k) c.pod(spec_entries[i][k]);
                uint32_t dsz = c.u32();
                const uint8_t* dp_b = c.bytes(dsz);
                if (dp_b && dsz) spec_data[i].assign(dp_b, dp_b + dsz);
                spec_infos[i] = {ec, ec ? spec_entries[i].data() : nullptr, spec_data[i].size(), spec_data[i].empty() ? nullptr : spec_data[i].data()};
                stages[i].pSpecializationInfo = &spec_infos[i];
            }
        }
        uint32_t vbc = c.u32(); std::vector<VkVertexInputBindingDescription> vbs(vbc);
        for (uint32_t i = 0; i < vbc; ++i) c.pod(vbs[i]);
        uint32_t vac = c.u32(); std::vector<VkVertexInputAttributeDescription> vas(vac);
        for (uint32_t i = 0; i < vac; ++i) c.pod(vas[i]);
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, vbc, vbc ? vbs.data() : nullptr, vac, vac ? vas.data() : nullptr};
        VkPipelineInputAssemblyStateCreateInfo ia{}; c.pod(ia); ia.pNext = nullptr;
        VkPipelineRasterizationStateCreateInfo rs{}; c.pod(rs); rs.pNext = nullptr;
        uint32_t hds = c.u32(); VkPipelineDepthStencilStateCreateInfo ds{};
        if (hds) { c.pod(ds); ds.pNext = nullptr; }
        uint32_t cbc = c.u32(); std::vector<VkPipelineColorBlendAttachmentState> cbs(cbc);
        for (uint32_t i = 0; i < cbc; ++i) c.pod(cbs[i]);
        float bconst[4] = {0,0,0,0}; c.pod(bconst);
        uint32_t lop_en = c.u32(), lop = c.u32();
        VkPipelineColorBlendStateCreateInfo cb_st{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, (VkBool32)lop_en, (VkLogicOp)lop, cbc, cbc ? cbs.data() : nullptr, {bconst[0], bconst[1], bconst[2], bconst[3]}};
        uint32_t has_svp = c.u32(); VkViewport svp{}; if (has_svp) c.pod(svp);
        uint32_t has_ssc = c.u32(); VkRect2D ssc{}; if (has_ssc) c.pod(ssc);
        uint32_t dsc = c.u32(); std::vector<VkDynamicState> dyns; dyns.reserve(dsc);
        bool pipe_has_dyn_samples = false;
        for (uint32_t i = 0; i < dsc; ++i) {
            VkDynamicState ds_e{}; c.pod(ds_e);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
            if (ds_e == VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT) {
                if (has_eds3_samples) { pipe_has_dyn_samples = true; dyns.push_back(ds_e); }
                continue; // On ICDs without EDS3 (e.g. SmRast), bake static ms_st.rasterizationSamples!
            }
#endif
            dyns.push_back(ds_e);
        }
        VkPipelineDynamicStateCreateInfo dyn_st{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0,
            (uint32_t)dyns.size(), dyns.empty() ? nullptr : dyns.data()};
        VkPipelineViewportStateCreateInfo vp_st{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, has_svp ? &svp : nullptr, 1, has_ssc ? &ssc : nullptr};
        VkPipelineMultisampleStateCreateInfo ms_st{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
        VkSampleMask ms_mask = 0xFFFFFFFFu;
        VkPipelineTessellationStateCreateInfo tess_st{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
        bool has_tess = false;
        std::vector<VkVertexInputBindingDivisorDescriptionEXT> vdivs;
        VkPipelineVertexInputDivisorStateCreateInfoEXT vdiv_ci{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT};
        VkPipelineRasterizationDepthClipStateCreateInfoEXT dclip_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT};
        VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pvert_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT};
        VkPipelineViewportDepthClipControlCreateInfoEXT dcc_ci{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT};
        VkPipelineRasterizationLineStateCreateInfoEXT lstate_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT};
        VkPipelineRasterizationConservativeStateCreateInfoEXT crast_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT};
        VkDepthBiasRepresentationInfoEXT dbrep_ci{VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT};
        VkPipelineFragmentShadingRateStateCreateInfoKHR fsr_ci{VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR};
        bool has_fsr_ci = false;
        uint32_t has_dr = c.u32();
        VkPipelineRenderingCreateInfo dr{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        std::vector<VkFormat> dr_fmts;
        if (has_dr) {
            uint32_t dc = c.u32(); dr_fmts.resize(dc);
            for (uint32_t i = 0; i < dc; ++i) c.pod(dr_fmts[i]);
            dr.colorAttachmentCount = dc; dr.pColorAttachmentFormats = dc ? dr_fmts.data() : nullptr;
            dr.depthAttachmentFormat = (VkFormat)c.u32();
            dr.stencilAttachmentFormat = (VkFormat)c.u32();
        }
        if (rec.op == SMCL_OP_CREATE_GFX_PIPE_V2) {
            uint32_t em = c.u32();
            if (em & (1u << 0)) {
                c.pod(ms_st); ms_st.pNext = nullptr; ms_st.pSampleMask = nullptr;
                uint8_t hsm = c.u8(); ms_mask = c.u32();
                if (hsm) ms_st.pSampleMask = &ms_mask;
            }
            if (em & (1u << 1)) { tess_st.patchControlPoints = c.u32(); has_tess = (tess_st.patchControlPoints > 0); }
            if (em & (1u << 2)) {
                uint32_t vc = c.u32(); vdivs.resize(vc);
                for (uint32_t k = 0; k < vc; ++k) c.pod(vdivs[k]);
                if (vc && has_vdiv) {
                    vdiv_ci.vertexBindingDivisorCount = vc; vdiv_ci.pVertexBindingDivisors = vdivs.data();
                    vi.pNext = &vdiv_ci;
                }
            }
            auto link_rs = [&](void* s) {
                reinterpret_cast<VkBaseOutStructure*>(s)->pNext = const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(rs.pNext));
                rs.pNext = s;
            };
            if (em & (1u << 3)) { dclip_ci.depthClipEnable = (VkBool32)c.u32(); if (has_dclip) link_rs(&dclip_ci); }
            if (em & (1u << 4)) { pvert_ci.provokingVertexMode = (VkProvokingVertexModeEXT)c.u32(); if (has_pvert) link_rs(&pvert_ci); }
            if (em & (1u << 5)) { dcc_ci.negativeOneToOne = (VkBool32)c.u32(); if (has_dcc) vp_st.pNext = &dcc_ci; }
            if (em & (1u << 6)) {
                dr.viewMask = c.u32();
                uint32_t vpc = c.u32(), scc = c.u32();
                if (!has_svp) vp_st.viewportCount = vpc;
                if (!has_ssc) vp_st.scissorCount = scc;
            }
            if (em & (1u << 7)) {
                lstate_ci.lineRasterizationMode = (VkLineRasterizationModeEXT)c.u32();
                lstate_ci.stippledLineEnable = (VkBool32)c.u32();
                lstate_ci.lineStippleFactor = c.u32();
                lstate_ci.lineStipplePattern = (uint16_t)c.u32();
                if (has_line_rast) link_rs(&lstate_ci);
            }
            if (em & (1u << 8)) {
                crast_ci.conservativeRasterizationMode = (VkConservativeRasterizationModeEXT)c.u32();
                c.pod(crast_ci.extraPrimitiveOverestimationSize);
                if (has_cons_rast) link_rs(&crast_ci);
            }
            if (em & (1u << 9)) {
                fsr_ci.fragmentSize.width = c.u32();
                fsr_ci.fragmentSize.height = c.u32();
                fsr_ci.combinerOps[0] = (VkFragmentShadingRateCombinerOpKHR)c.u32();
                fsr_ci.combinerOps[1] = (VkFragmentShadingRateCombinerOpKHR)c.u32();
                if (has_fsr) has_fsr_ci = true;
            }
            if (em & (1u << 10)) {
                dbrep_ci.depthBiasRepresentation = (VkDepthBiasRepresentationEXT)c.u32();
                dbrep_ci.depthBiasExact = (VkBool32)c.u32();
                if (has_dbias_ctrl) link_rs(&dbrep_ci);
            }
        }
        bool is_mesh_pipe = false;
        for (uint32_t i = 0; i < stc; ++i) {
            if (stages[i].stage == VK_SHADER_STAGE_MESH_BIT_EXT) { is_mesh_pipe = true; break; }
        }
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        if (has_fsr && has_dr) gpci.flags |= VK_PIPELINE_CREATE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
        const void* gp_pnext = nullptr;
        auto link_gp = [&](void* s) {
            reinterpret_cast<VkBaseOutStructure*>(s)->pNext = reinterpret_cast<VkBaseOutStructure*>(const_cast<void*>(gp_pnext));
            gp_pnext = s;
        };
        if (has_dr) link_gp(&dr);
        if (has_fsr_ci) link_gp(&fsr_ci);
        gpci.pNext = gp_pnext;
        gpci.stageCount = stc; gpci.pStages = stc ? stages.data() : nullptr;
        gpci.pVertexInputState = is_mesh_pipe ? nullptr : &vi;
        gpci.pInputAssemblyState = is_mesh_pipe ? nullptr : &ia;
        gpci.pTessellationState = has_tess ? &tess_st : nullptr;
        gpci.pViewportState = &vp_st; gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms_st;
        gpci.pDepthStencilState = hds ? &ds : nullptr;
        gpci.pColorBlendState = &cb_st;
        gpci.pDynamicState = !dyns.empty() ? &dyn_st : nullptr;
        gpci.layout = rec.pl;
        gpci.renderPass = rec.rp;
        gpci.subpass = subp;
        VkPipeline p = VK_NULL_HANDLE;
        VkResult pr = (gpci.layout && stc > 0) ? CreateGraphicsPipelines(dev, pcache, 1, &gpci, nullptr, &p) : VK_ERROR_UNKNOWN;
        if (pr == VK_SUCCESS && p) {
            pipes[id] = p;
            if (tap_cfg.enabled) {
                pmeta.blend0 = (!cbs.empty() && cbs[0].blendEnable != VK_FALSE);
                pmeta.depth_write = (hds && ds.depthWriteEnable != VK_FALSE);
                pmeta.is_mesh = is_mesh_pipe;
                pipe_metas[id] = pmeta;
            }
            if (pipe_has_dyn_samples) pipe_dyn_samples[id] = ms_st.rasterizationSamples ? ms_st.rasterizationSamples : VK_SAMPLE_COUNT_1_BIT;
            stat_pipes_compiled++;
            return p;
        }
        stat_pipe_fail++;
        if (stat_pipe_fail <= 10)
            fprintf(stderr, "[replay] WARN: CreateGraphicsPipelines(lazy) failed r=%d id=0x%llx stc=%u mesh=%d layout=%p rp=%p\n",
                    (int)pr, (unsigned long long)id, stc, (int)is_mesh_pipe, (void*)gpci.layout, (void*)gpci.renderPass);
        return VK_NULL_HANDLE;
    }

    static VkImageAspectFlags tap_full_aspect(VkFormat fmt, bool is_depth) {
        if (!is_depth) return VK_IMAGE_ASPECT_COLOR_BIT;
        if (fmt == VK_FORMAT_D16_UNORM_S8_UINT || fmt == VK_FORMAT_D24_UNORM_S8_UINT || fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
            return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        }
        return VK_IMAGE_ASPECT_DEPTH_BIT;
    }

    bool ensure_tap_staging(VkDeviceSize need) {
        if (tap_staging_cap >= need && tap_staging_ptr) return true;
        if (tap_staging_buf) return false; // fixed upfront 512 MB cap to prevent mid-frame reallocation
        VkDeviceSize sz = std::max<VkDeviceSize>(need, 512ull * 1024ull * 1024ull);
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
        if (CreateBuffer(dev, &bci, nullptr, &tap_staging_buf) != VK_SUCCESS) {
            sz = std::max<VkDeviceSize>(need, 256ull * 1024ull * 1024ull);
            bci.size = sz;
            if (CreateBuffer(dev, &bci, nullptr, &tap_staging_buf) != VK_SUCCESS) return false;
        }
        VkMemoryRequirements mr{};
        GetBufferMemoryRequirements(dev, tap_staging_buf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
            find_mem_type_readback(mr.memoryTypeBits)};
        if (AllocateMemory(dev, &mai, nullptr, &tap_staging_mem) != VK_SUCCESS) return false;
        if (BindBufferMemory(dev, tap_staging_buf, tap_staging_mem, 0) != VK_SUCCESS) return false;
        void* p = nullptr;
        if (MapMemory(dev, tap_staging_mem, 0, sz, 0, &p) != VK_SUCCESS || !p) return false;
        tap_staging_ptr = reinterpret_cast<uint8_t*>(p);
        tap_staging_cap = sz;
        return true;
    }

    bool ensure_tap_id_fs() {
        if (tap_id_fs_mod) return true;
        size_t wc = 0;
        const uint32_t* words = sm_replay_tap_id_fs_spirv(wc);
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, wc * sizeof(uint32_t), words};
        return CreateShaderModule(dev, &smci, nullptr, &tap_id_fs_mod) == VK_SUCCESS && tap_id_fs_mod != VK_NULL_HANDLE;
    }

    bool ensure_tap_id_targets(uint32_t w, uint32_t h, VkFormat depth_fmt, bool need_legacy_rp) {
        if (w == 0 || h == 0 || depth_fmt == VK_FORMAT_UNDEFINED) return false;
        if (tap_id_img && tap_id_depth_img && tap_id_w == w && tap_id_h == h && tap_id_depth_fmt == depth_fmt &&
            (!need_legacy_rp || (tap_id_rp && tap_id_fb))) {
            return true;
        }
        if (tap_id_fb && DestroyFramebuffer) { DestroyFramebuffer(dev, tap_id_fb, nullptr); tap_id_fb = VK_NULL_HANDLE; }
        if (tap_id_rp && DestroyRenderPass) { DestroyRenderPass(dev, tap_id_rp, nullptr); tap_id_rp = VK_NULL_HANDLE; }
        if (tap_id_view && DestroyImageView) { DestroyImageView(dev, tap_id_view, nullptr); tap_id_view = VK_NULL_HANDLE; }
        if (tap_id_img && DestroyImage) { DestroyImage(dev, tap_id_img, nullptr); tap_id_img = VK_NULL_HANDLE; }
        if (tap_id_mem && FreeMemory) { FreeMemory(dev, tap_id_mem, nullptr); tap_id_mem = VK_NULL_HANDLE; }
        if (tap_id_depth_view && DestroyImageView) { DestroyImageView(dev, tap_id_depth_view, nullptr); tap_id_depth_view = VK_NULL_HANDLE; }
        if (tap_id_depth_img && DestroyImage) { DestroyImage(dev, tap_id_depth_img, nullptr); tap_id_depth_img = VK_NULL_HANDLE; }
        if (tap_id_depth_mem && FreeMemory) { FreeMemory(dev, tap_id_depth_mem, nullptr); tap_id_depth_mem = VK_NULL_HANDLE; }

        // Color ID target (R8G8B8A8_UNORM)
        VkImageCreateInfo cci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
            {w, h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
        if (CreateImage(dev, &cci, nullptr, &tap_id_img) != VK_SUCCESS) return false;
        VkMemoryRequirements cmr{}; GetImageMemoryRequirements(dev, tap_id_img, &cmr);
        VkMemoryAllocateInfo cmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, cmr.size,
            find_mem_type(cmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
        if (AllocateMemory(dev, &cmai, nullptr, &tap_id_mem) != VK_SUCCESS) return false;
        if (BindImageMemory(dev, tap_id_img, tap_id_mem, 0) != VK_SUCCESS) return false;
        VkImageViewCreateInfo cvci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, tap_id_img,
            VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        if (CreateImageView(dev, &cvci, nullptr, &tap_id_view) != VK_SUCCESS) return false;

        // Depth snapshot target (exact GBuffer depth format)
        VkImageCreateInfo dci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, depth_fmt,
            {w, h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
        if (CreateImage(dev, &dci, nullptr, &tap_id_depth_img) != VK_SUCCESS) return false;
        VkMemoryRequirements dmr{}; GetImageMemoryRequirements(dev, tap_id_depth_img, &dmr);
        VkMemoryAllocateInfo dmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, dmr.size,
            find_mem_type(dmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
        if (AllocateMemory(dev, &dmai, nullptr, &tap_id_depth_mem) != VK_SUCCESS) return false;
        if (BindImageMemory(dev, tap_id_depth_img, tap_id_depth_mem, 0) != VK_SUCCESS) return false;
        VkImageViewCreateInfo dvci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, tap_id_depth_img,
            VK_IMAGE_VIEW_TYPE_2D, depth_fmt, {}, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}};
        if (CreateImageView(dev, &dvci, nullptr, &tap_id_depth_view) != VK_SUCCESS) return false;

        if (need_legacy_rp) {
            VkAttachmentDescription atts[2]{};
            atts[0].format = VK_FORMAT_R8G8B8A8_UNORM;
            atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
            atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            atts[0].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            atts[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

            atts[1].format = depth_fmt;
            atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
            atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            atts[1].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

            VkAttachmentReference col_ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
            VkAttachmentReference dep_ref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
            VkSubpassDescription sub{};
            sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
            sub.colorAttachmentCount = 1;
            sub.pColorAttachments = &col_ref;
            sub.pDepthStencilAttachment = &dep_ref;
            VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, 2, atts, 1, &sub, 0, nullptr};
            if (CreateRenderPass(dev, &rpci, nullptr, &tap_id_rp) != VK_SUCCESS) return false;
            VkImageView fb_views[2] = {tap_id_view, tap_id_depth_view};
            VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, tap_id_rp, 2, fb_views, w, h, 1};
            if (CreateFramebuffer(dev, &fbci, nullptr, &tap_id_fb) != VK_SUCCESS) return false;
        }
        tap_id_w = w; tap_id_h = h; tap_id_depth_fmt = depth_fmt;
        return true;
    }

    VkPipeline get_or_create_id_pipe(uint64_t pipe_id, VkFormat depth_fmt, bool is_dynamic) {
        if (!ensure_tap_id_fs()) return VK_NULL_HANDLE;
        uint64_t key = pipe_id ^ ((uint64_t)depth_fmt * 0x9E3779B97F4A7C15ull) ^ (is_dynamic ? 1ull : 0x5555ull);
        auto it = tap_id_pipes.find(key);
        if (it != tap_id_pipes.end()) return it->second;
        auto sit = tap_saved_gfx_pipes.find(pipe_id);
        if (sit == tap_saved_gfx_pipes.end()) {
            (void)resolve_pipe(pipe_id);
            sit = tap_saved_gfx_pipes.find(pipe_id);
            if (sit == tap_saved_gfx_pipes.end()) { tap_id_pipes[key] = VK_NULL_HANDLE; return VK_NULL_HANDLE; }
        }
        const LazyPipeRec& rec = sit->second;
        Cursor c{rec.payload.data(), rec.payload.size(), 0, true};
        (void)c.u64(); (void)c.u64(); (void)c.u64();
        (void)c.u32(); // subpass
        uint32_t stc = c.u32();
        std::vector<std::string> names(stc + 1);
        std::vector<VkPipelineShaderStageCreateInfo> stages;
        stages.reserve(stc + 1);
        std::vector<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo> req_sgs(stc);
        std::vector<std::vector<VkSpecializationMapEntry>> spec_entries(stc);
        std::vector<std::vector<uint8_t>> spec_data(stc);
        std::vector<VkSpecializationInfo> spec_infos(stc);
        bool is_mesh_pipe = false;
        for (uint32_t i = 0; i < stc; ++i) {
            VkPipelineShaderStageCreateInfo st{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            st.stage = (VkShaderStageFlagBits)c.u32();
            (void)c.u64();
            st.module = (i < rec.stage_mods.size()) ? rec.stage_mods[i] : VK_NULL_HANDLE;
            names[i] = c.str();
            st.pName = names[i].empty() ? "main" : names[i].c_str();
            uint8_t ext_mask = c.u8();
            if (ext_mask & 1u) {
                uint64_t h0 = c.u64(), h1 = c.u64();
                if (!st.module && cur_zstd) st.module = get_or_create_inline_mod(h0, h1, cur_pool_dir, *cur_zstd);
            }
            if (ext_mask & 2u) st.flags = (VkPipelineShaderStageCreateFlags)c.u32();
            if (ext_mask & 4u) {
                req_sgs[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, c.u32()};
                st.pNext = &req_sgs[i];
            }
            uint8_t has_spec = c.u8();
            if (has_spec) {
                uint32_t ec = c.u32(); spec_entries[i].resize(ec);
                for (uint32_t k = 0; k < ec; ++k) c.pod(spec_entries[i][k]);
                uint32_t dsz = c.u32();
                const uint8_t* dp_b = c.bytes(dsz);
                if (dp_b && dsz) spec_data[i].assign(dp_b, dp_b + dsz);
                spec_infos[i] = {ec, ec ? spec_entries[i].data() : nullptr, spec_data[i].size(), spec_data[i].empty() ? nullptr : spec_data[i].data()};
                st.pSpecializationInfo = &spec_infos[i];
            }
            if (st.stage == VK_SHADER_STAGE_MESH_BIT_EXT) is_mesh_pipe = true;
            if (st.stage != VK_SHADER_STAGE_FRAGMENT_BIT) stages.push_back(st);
        }
        // Append our validated 83-word minimal ID-Pass FS (zero descriptors/push-constants/inputs)
        VkPipelineShaderStageCreateInfo id_fs{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        id_fs.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        id_fs.module = tap_id_fs_mod;
        id_fs.pName = "main";
        stages.push_back(id_fs);

        uint32_t vbc = c.u32(); std::vector<VkVertexInputBindingDescription> vbs(vbc);
        for (uint32_t i = 0; i < vbc; ++i) c.pod(vbs[i]);
        uint32_t vac = c.u32(); std::vector<VkVertexInputAttributeDescription> vas(vac);
        for (uint32_t i = 0; i < vac; ++i) c.pod(vas[i]);
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, vbc, vbc ? vbs.data() : nullptr, vac, vac ? vas.data() : nullptr};
        VkPipelineInputAssemblyStateCreateInfo ia{}; c.pod(ia); ia.pNext = nullptr;
        VkPipelineRasterizationStateCreateInfo rs{}; c.pod(rs); rs.pNext = nullptr;
        rs.rasterizerDiscardEnable = VK_FALSE;
        uint32_t hds = c.u32(); VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        if (hds) { c.pod(ds); ds.pNext = nullptr; }
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.pNext = nullptr;
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_EQUAL;
        ds.depthBoundsTestEnable = VK_FALSE;
        ds.stencilTestEnable = VK_FALSE;
        uint32_t cbc = c.u32(); c.bytes((size_t)cbc * sizeof(VkPipelineColorBlendAttachmentState));
        float bconst[4] = {0,0,0,0}; c.pod(bconst);
        (void)c.u32(); (void)c.u32();
        VkPipelineColorBlendAttachmentState cb_att{};
        cb_att.blendEnable = VK_TRUE;
        cb_att.srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR;
        cb_att.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
        cb_att.colorBlendOp = VK_BLEND_OP_ADD;
        cb_att.srcAlphaBlendFactor = VK_BLEND_FACTOR_CONSTANT_ALPHA;
        cb_att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        cb_att.alphaBlendOp = VK_BLEND_OP_ADD;
        cb_att.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo cb_st{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cb_att, {0,0,0,0}};

        uint32_t has_svp = c.u32(); VkViewport svp{}; if (has_svp) c.pod(svp);
        uint32_t has_ssc = c.u32(); VkRect2D ssc{}; if (has_ssc) c.pod(ssc);
        uint32_t dsc = c.u32(); std::vector<VkDynamicState> dyns; dyns.reserve(dsc + 1);
        bool has_bconst_dyn = false;
        for (uint32_t i = 0; i < dsc; ++i) {
            VkDynamicState ds_e{}; c.pod(ds_e);
            if (ds_e == VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE || ds_e == VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE ||
                ds_e == VK_DYNAMIC_STATE_DEPTH_COMPARE_OP || ds_e == VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE ||
                ds_e == VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE || ds_e == VK_DYNAMIC_STATE_STENCIL_OP ||
                ds_e == VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK || ds_e == VK_DYNAMIC_STATE_STENCIL_WRITE_MASK ||
                ds_e == VK_DYNAMIC_STATE_STENCIL_REFERENCE || ds_e == VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE ||
                ds_e == VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT || ds_e == VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_EXT ||
                ds_e == VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_ENABLE_EXT) {
                continue;
            }
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
            if (ds_e == VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT) continue;
#endif
            if (ds_e == VK_DYNAMIC_STATE_BLEND_CONSTANTS) has_bconst_dyn = true;
            dyns.push_back(ds_e);
        }
        if (!has_bconst_dyn) dyns.push_back(VK_DYNAMIC_STATE_BLEND_CONSTANTS);
        VkPipelineDynamicStateCreateInfo dyn_st{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0,
            (uint32_t)dyns.size(), dyns.data()};
        VkPipelineViewportStateCreateInfo vp_st{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, has_svp ? &svp : nullptr, 1, has_ssc ? &ssc : nullptr};
        VkPipelineMultisampleStateCreateInfo ms_st{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
        VkPipelineTessellationStateCreateInfo tess_st{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
        bool has_tess = false;
        std::vector<VkVertexInputBindingDivisorDescriptionEXT> vdivs;
        VkPipelineVertexInputDivisorStateCreateInfoEXT vdiv_ci{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT};
        VkPipelineRasterizationDepthClipStateCreateInfoEXT dclip_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT};
        VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pvert_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT};
        VkPipelineViewportDepthClipControlCreateInfoEXT dcc_ci{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT};
        VkPipelineRasterizationLineStateCreateInfoEXT lstate_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT};
        VkPipelineRasterizationConservativeStateCreateInfoEXT crast_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT};
        VkDepthBiasRepresentationInfoEXT dbrep_ci{VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT};

        uint32_t has_dr = c.u32();
        if (has_dr) { uint32_t dc = c.u32(); c.bytes((size_t)dc * sizeof(VkFormat) + 8u); }
        if (rec.op == SMCL_OP_CREATE_GFX_PIPE_V2) {
            uint32_t em = c.u32();
            if (em & (1u << 0)) c.bytes(sizeof(VkPipelineMultisampleStateCreateInfo) + 5u);
            if (em & (1u << 1)) { tess_st.patchControlPoints = c.u32(); has_tess = (tess_st.patchControlPoints > 0); }
            if (em & (1u << 2)) {
                uint32_t vc = c.u32(); vdivs.resize(vc);
                for (uint32_t k = 0; k < vc; ++k) c.pod(vdivs[k]);
                if (vc && has_vdiv) {
                    vdiv_ci.vertexBindingDivisorCount = vc; vdiv_ci.pVertexBindingDivisors = vdivs.data();
                    vi.pNext = &vdiv_ci;
                }
            }
            auto link_rs = [&](void* s) {
                reinterpret_cast<VkBaseOutStructure*>(s)->pNext = const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(rs.pNext));
                rs.pNext = s;
            };
            if (em & (1u << 3)) { dclip_ci.depthClipEnable = (VkBool32)c.u32(); if (has_dclip) link_rs(&dclip_ci); }
            if (em & (1u << 4)) { pvert_ci.provokingVertexMode = (VkProvokingVertexModeEXT)c.u32(); if (has_pvert) link_rs(&pvert_ci); }
            if (em & (1u << 5)) { dcc_ci.negativeOneToOne = (VkBool32)c.u32(); if (has_dcc) vp_st.pNext = &dcc_ci; }
            if (em & (1u << 6)) {
                (void)c.u32(); // viewMask
                uint32_t vpc = c.u32(), scc = c.u32();
                if (!has_svp) vp_st.viewportCount = vpc;
                if (!has_ssc) vp_st.scissorCount = scc;
            }
            if (em & (1u << 7)) {
                lstate_ci.lineRasterizationMode = (VkLineRasterizationModeEXT)c.u32();
                lstate_ci.stippledLineEnable = (VkBool32)c.u32();
                lstate_ci.lineStippleFactor = c.u32();
                lstate_ci.lineStipplePattern = (uint16_t)c.u32();
                if (has_line_rast) link_rs(&lstate_ci);
            }
            if (em & (1u << 8)) {
                crast_ci.conservativeRasterizationMode = (VkConservativeRasterizationModeEXT)c.u32();
                c.pod(crast_ci.extraPrimitiveOverestimationSize);
                if (has_cons_rast) link_rs(&crast_ci);
            }
            if (em & (1u << 9)) c.bytes(16); // skip FSR state for ID pass
            if (em & (1u << 10)) {
                dbrep_ci.depthBiasRepresentation = (VkDepthBiasRepresentationEXT)c.u32();
                dbrep_ci.depthBiasExact = (VkBool32)c.u32();
                if (has_dbias_ctrl) link_rs(&dbrep_ci);
            }
        }
        VkFormat id_col_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        bool has_stn = (depth_fmt == VK_FORMAT_D16_UNORM_S8_UINT || depth_fmt == VK_FORMAT_D24_UNORM_S8_UINT || depth_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT);
        VkPipelineRenderingCreateInfo id_dr{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, 0,
            1, &id_col_fmt, depth_fmt, has_stn ? depth_fmt : VK_FORMAT_UNDEFINED};
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.pNext = is_dynamic ? (const void*)&id_dr : nullptr;
        gpci.stageCount = (uint32_t)stages.size();
        gpci.pStages = stages.data();
        gpci.pVertexInputState = is_mesh_pipe ? nullptr : &vi;
        gpci.pInputAssemblyState = is_mesh_pipe ? nullptr : &ia;
        gpci.pTessellationState = has_tess ? &tess_st : nullptr;
        gpci.pViewportState = &vp_st;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms_st;
        gpci.pDepthStencilState = &ds;
        gpci.pColorBlendState = &cb_st;
        gpci.pDynamicState = &dyn_st;
        gpci.layout = rec.pl;
        gpci.renderPass = is_dynamic ? VK_NULL_HANDLE : tap_id_rp;
        gpci.subpass = 0;
        VkPipeline id_p = VK_NULL_HANDLE;
        VkResult id_r = gpci.layout ? CreateGraphicsPipelines(dev, pcache, 1, &gpci, nullptr, &id_p) : VK_ERROR_UNKNOWN;
        if (id_r == VK_SUCCESS && id_p) {
            tap_id_pipes[key] = id_p;
            tap_frame.id_pipes_ok++;
            return id_p;
        }
        tap_frame.id_pipes_fail++;
        if (tap_frame.id_pipes_fail <= 5) {
            fprintf(stderr, "[smrast_replay --tap] WARN: ID-Pass pipeline compile failed r=%d pipe=0x%llx stages=%zu mesh=%d dyn=%d\n",
                    (int)id_r, (unsigned long long)pipe_id, stages.size(), (int)is_mesh_pipe, (int)is_dynamic);
        }
        tap_id_pipes[key] = VK_NULL_HANDLE;
        return VK_NULL_HANDLE;
    }

    bool ensure_tap_inline_asset_targets(uint32_t w, uint32_t h) {
        if (w == 0 || h == 0) return false;
        if (tap_asset_img && tap_asset_draw_img && tap_asset_w == w && tap_asset_h == h) return true;
        auto destroy_pair = [&](VkImage& img, VkDeviceMemory& mem, VkImageView& view) {
            if (view && DestroyImageView) { DestroyImageView(dev, view, nullptr); view = VK_NULL_HANDLE; }
            if (img && DestroyImage) { DestroyImage(dev, img, nullptr); img = VK_NULL_HANDLE; }
            if (mem && FreeMemory) { FreeMemory(dev, mem, nullptr); mem = VK_NULL_HANDLE; }
        };
        destroy_pair(tap_asset_img, tap_asset_mem, tap_asset_view);
        destroy_pair(tap_asset_draw_img, tap_asset_draw_mem, tap_asset_draw_view);
        auto make_target = [&](VkFormat fmt, VkImage& img, VkDeviceMemory& mem, VkImageView& view) -> bool {
            VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            ici.imageType = VK_IMAGE_TYPE_2D;
            ici.format = fmt;
            ici.extent = {w, h, 1};
            ici.mipLevels = 1; ici.arrayLayers = 1;
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (CreateImage(dev, &ici, nullptr, &img) != VK_SUCCESS) return false;
            VkMemoryRequirements mr{}; GetImageMemoryRequirements(dev, img, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
            if (AllocateMemory(dev, &mai, nullptr, &mem) != VK_SUCCESS) return false;
            if (BindImageMemory(dev, img, mem, 0) != VK_SUCCESS) return false;
            VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, img,
                VK_IMAGE_VIEW_TYPE_2D, fmt, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            return CreateImageView(dev, &vci, nullptr, &view) == VK_SUCCESS;
        };
        if (!ensure_tap_id_fs()) return false;
        if (!make_target(VK_FORMAT_R32G32B32A32_UINT, tap_asset_img, tap_asset_mem, tap_asset_view)) return false;
        if (!make_target(VK_FORMAT_R8G8B8A8_UNORM, tap_asset_draw_img, tap_asset_draw_mem, tap_asset_draw_view)) return false;
        tap_asset_w = w; tap_asset_h = h;
        return true;
    }

    VkPipeline get_or_create_inline_asset_pipe(uint64_t pipe_id, const VkFormat* col_fmts, uint32_t nc,
                                               VkFormat depth_fmt, VkFormat stencil_fmt) {
        uint64_t key = pipe_id ^ ((uint64_t)nc * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)depth_fmt << 16u);
        for (uint32_t i = 0; i < nc; ++i) key ^= ((uint64_t)col_fmts[i] << ((i & 3u) * 12u)) * 0xBF58476D1CE4E5B9ull;
        auto it = tap_asset_pipes.find(key);
        if (it != tap_asset_pipes.end()) return it->second;
        auto sit = tap_saved_gfx_pipes.find(pipe_id);
        if (sit == tap_saved_gfx_pipes.end()) {
            (void)resolve_pipe(pipe_id);
            sit = tap_saved_gfx_pipes.find(pipe_id);
            if (sit == tap_saved_gfx_pipes.end()) { tap_asset_pipes[key] = VK_NULL_HANDLE; return VK_NULL_HANDLE; }
        }

        const LazyPipeRec& rec = sit->second;
        Cursor c{rec.payload.data(), rec.payload.size(), 0, true};
        (void)c.u64(); (void)c.u64(); (void)c.u64();
        (void)c.u32(); // subpass
        uint32_t stc = c.u32();
        std::vector<std::string> names(stc);
        std::vector<VkPipelineShaderStageCreateInfo> stages(stc);
        std::vector<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo> req_sgs(stc);
        std::vector<std::vector<VkSpecializationMapEntry>> spec_entries(stc);
        std::vector<std::vector<uint8_t>> spec_data(stc);
        std::vector<VkSpecializationInfo> spec_infos(stc);
        std::vector<const std::vector<uint32_t>*> stage_spvs(stc, nullptr);
        std::vector<uint64_t> stage_skeys(stc, 0ull);
        int fs_idx = -1;
        bool is_mesh_pipe = false;
        for (uint32_t i = 0; i < stc; ++i) {
            stages[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            stages[i].stage = (VkShaderStageFlagBits)c.u32();
            uint64_t rec_mid = c.u64();
            stages[i].module = (i < rec.stage_mods.size()) ? rec.stage_mods[i] : VK_NULL_HANDLE;
            names[i] = c.str();
            stages[i].pName = names[i].empty() ? "main" : names[i].c_str();
            uint64_t skey = (i < rec.stage_spv_keys.size()) ? rec.stage_spv_keys[i] : 0ull;
            uint8_t ext_mask = c.u8();
            if (ext_mask & 1u) {
                uint64_t h0 = c.u64(), h1 = c.u64();
                if (!stages[i].module && cur_zstd) stages[i].module = get_or_create_inline_mod(h0, h1, cur_pool_dir, *cur_zstd);
                skey = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
            }
            stage_skeys[i] = skey;
            if (skey != 0ull) {
                auto wit = inline_mod_spv_words.find(skey);
                if (wit != inline_mod_spv_words.end()) stage_spvs[i] = &wit->second;
            }
            if (!stage_spvs[i] && rec_mid) {
                auto wit = mod_spv_words.find(rec_mid);
                if (wit != mod_spv_words.end()) stage_spvs[i] = &wit->second;
            }
            if (ext_mask & 2u) stages[i].flags = (VkPipelineShaderStageCreateFlags)c.u32();
            if (ext_mask & 4u) {
                req_sgs[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, c.u32()};
                stages[i].pNext = &req_sgs[i];
            }
            uint8_t has_spec = c.u8();
            if (has_spec) {
                uint32_t ec = c.u32(); spec_entries[i].resize(ec);
                for (uint32_t k = 0; k < ec; ++k) c.pod(spec_entries[i][k]);
                uint32_t dsz = c.u32();
                const uint8_t* dp_b = c.bytes(dsz);
                if (dp_b && dsz) spec_data[i].assign(dp_b, dp_b + dsz);
                spec_infos[i] = {ec, ec ? spec_entries[i].data() : nullptr, spec_data[i].size(), spec_data[i].empty() ? nullptr : spec_data[i].data()};
                stages[i].pSpecializationInfo = &spec_infos[i];
            }
            if (stages[i].stage == VK_SHADER_STAGE_FRAGMENT_BIT) fs_idx = (int)i;
            if (stages[i].stage == VK_SHADER_STAGE_MESH_BIT_EXT) is_mesh_pipe = true;
        }

        uint32_t vbc = c.u32(); std::vector<VkVertexInputBindingDescription> vbs(vbc);
        for (uint32_t i = 0; i < vbc; ++i) c.pod(vbs[i]);
        uint32_t vac = c.u32(); std::vector<VkVertexInputAttributeDescription> vas(vac);
        for (uint32_t i = 0; i < vac; ++i) c.pod(vas[i]);
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, vbc, vbc ? vbs.data() : nullptr, vac, vac ? vas.data() : nullptr};
        VkPipelineInputAssemblyStateCreateInfo ia{}; c.pod(ia); ia.pNext = nullptr;
        VkPipelineRasterizationStateCreateInfo rs{}; c.pod(rs); rs.pNext = nullptr;
        uint32_t hds = c.u32(); VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        if (hds) { c.pod(ds); ds.pNext = nullptr; }

        uint32_t cbc = c.u32();
        std::vector<VkPipelineColorBlendAttachmentState> cbs(cbc);
        for (uint32_t i = 0; i < cbc; ++i) c.pod(cbs[i]);
        float bconst[4] = {0,0,0,0}; c.pod(bconst);
        uint32_t logic_en = c.u32(), logic_op = c.u32();

        // Track B: Pure FS SPIR-V IR pass appending [nc] Asset-Texture MRT (+ [nc+1] DrawID MRT when nc <= 6).
        // When nc == 7 (e.g. UE5 7-MRT BasePass), maxColorAttachments == 8 allows 1 extra slot [7] for Asset-MRT!
        const bool has_draw_mrt = (nc <= 6u);
        const uint32_t extra_mrts = has_draw_mrt ? 2u : 1u;
        bool fs_patched = false;
        bool fs_has_asset_tex = false;
        if (fs_idx >= 0 && stage_spvs[fs_idx]) {
            TapAssetFsKey fck{};
            fck.skey = stage_skeys[fs_idx];
            fck.nc = nc;
            fck.has_draw_mrt = has_draw_mrt;
            uint32_t col_fmts_u32[8]{};
            for (uint32_t fi = 0u; fi < nc && fi < 8u; ++fi) {
                col_fmts_u32[fi] = static_cast<uint32_t>(col_fmts[fi]);
                fck.col_fmts[fi] = col_fmts_u32[fi];
            }
            auto fcit = (stage_skeys[fs_idx] != 0ull) ? tap_asset_fs_cache.find(fck) : tap_asset_fs_cache.end();
            if (fcit != tap_asset_fs_cache.end()) {
                if (fcit->second.mod) {
                    stages[fs_idx].module = fcit->second.mod;
                    fs_has_asset_tex = fcit->second.has_asset_tex;
                    fs_patched = true;
                }
            } else {
                std::vector<uint32_t> pfs = *stage_spvs[fs_idx];
                VkShaderModule nm = VK_NULL_HANDLE;
                SmSpirvAssetTexPatchResult atr = sm_spirv_patch_fs_append_asset_mrt(
                    pfs, nc, has_draw_mrt ? (nc + 1u) : 0xFFFFFFFFu, col_fmts_u32, std::min(nc, 8u));
                if (atr.patched) {
                    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, pfs.size() * 4u, pfs.data()};
                    if (CreateShaderModule(dev, &smci, nullptr, &nm) == VK_SUCCESS && nm) {
                        stages[fs_idx].module = nm;
                        tap_asset_patched_mods.push_back(nm);
                        fs_has_asset_tex = atr.has_tex_sample;
                        fs_patched = true;
                    }
                }
                if (stage_skeys[fs_idx] != 0ull) tap_asset_fs_cache[fck] = {nm, atr.has_tex_sample};
            }
        }

        // Write to [nc] Asset-Texture MRT (+ [nc+1] DrawID MRT when nc <= 6) ONLY for opaque textured scene geometry
        uint32_t any_blend_mask = 0u;
        for (uint32_t i = 0; i < nc && i < cbs.size(); ++i) {
            if (cbs[i].blendEnable == VK_TRUE) any_blend_mask |= (1u << i);
        }
        uint32_t cwm0 = (!cbs.empty()) ? (uint32_t)cbs[0].colorWriteMask : 0xFu;
        const bool write_asset_mrts = fs_patched && fs_has_asset_tex && (any_blend_mask == 0u) && (cwm0 != 0u);
        std::vector<VkPipelineColorBlendAttachmentState> ext_cbs(nc + extra_mrts);
        for (uint32_t i = 0; i < nc; ++i) {
            if (i < cbs.size()) ext_cbs[i] = cbs[i];
            else { ext_cbs[i] = {}; ext_cbs[i].colorWriteMask = 0xFu; }
        }
        // [nc] = R32G32B32A32_UINT Track B pixel-level Asset-Texture descriptor capture
        ext_cbs[nc] = {};
        ext_cbs[nc].blendEnable = VK_FALSE;
        ext_cbs[nc].colorWriteMask = write_asset_mrts ? 0xFu : 0u;
        if (has_draw_mrt) {
            // [nc+1] = R8G8B8A8_UNORM hardware draw_id via BlendConstants
            ext_cbs[nc + 1u] = {};
            ext_cbs[nc + 1u].blendEnable = VK_TRUE;
            ext_cbs[nc + 1u].srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR;
            ext_cbs[nc + 1u].dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
            ext_cbs[nc + 1u].colorBlendOp = VK_BLEND_OP_ADD;
            ext_cbs[nc + 1u].srcAlphaBlendFactor = VK_BLEND_FACTOR_CONSTANT_ALPHA;
            ext_cbs[nc + 1u].dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
            ext_cbs[nc + 1u].alphaBlendOp = VK_BLEND_OP_ADD;
            ext_cbs[nc + 1u].colorWriteMask = write_asset_mrts ? 0xFu : 0u;
        }
        VkPipelineColorBlendStateCreateInfo cb_st{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0,
            (VkBool32)logic_en, (VkLogicOp)logic_op, nc + extra_mrts, ext_cbs.data(), {bconst[0], bconst[1], bconst[2], bconst[3]}};

        uint32_t has_svp = c.u32(); VkViewport svp{}; if (has_svp) c.pod(svp);
        uint32_t has_ssc = c.u32(); VkRect2D ssc{}; if (has_ssc) c.pod(ssc);
        uint32_t dsc = c.u32(); std::vector<VkDynamicState> dyns; dyns.reserve(dsc + 1);
        bool has_bconst_dyn = false;
        for (uint32_t i = 0; i < dsc; ++i) {
            VkDynamicState ds_e{}; c.pod(ds_e);
            if (ds_e == VK_DYNAMIC_STATE_BLEND_CONSTANTS) has_bconst_dyn = true;
            dyns.push_back(ds_e);
        }
        if (!has_bconst_dyn) dyns.push_back(VK_DYNAMIC_STATE_BLEND_CONSTANTS);
        VkPipelineDynamicStateCreateInfo dyn_st{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0,
            (uint32_t)dyns.size(), dyns.data()};
        VkPipelineViewportStateCreateInfo vp_st{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, has_svp ? &svp : nullptr, 1, has_ssc ? &ssc : nullptr};
        VkPipelineMultisampleStateCreateInfo ms_st{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
        VkPipelineTessellationStateCreateInfo tess_st{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
        bool has_tess = false;
        std::vector<VkVertexInputBindingDivisorDescriptionEXT> vdivs;
        VkPipelineVertexInputDivisorStateCreateInfoEXT vdiv_ci{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT};
        VkPipelineRasterizationDepthClipStateCreateInfoEXT dclip_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT};
        VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pvert_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT};
        VkPipelineViewportDepthClipControlCreateInfoEXT dcc_ci{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT};
        VkPipelineRasterizationLineStateCreateInfoEXT lstate_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT};
        VkPipelineRasterizationConservativeStateCreateInfoEXT crast_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT};
        VkDepthBiasRepresentationInfoEXT dbrep_ci{VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT};
        VkPipelineFragmentShadingRateStateCreateInfoKHR fsr_ci{VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR};
        VkSampleMask ms_smask = 0xFFFFFFFFu;
        uint32_t dr_view_mask = 0u;

        uint32_t has_dr = c.u32();
        if (has_dr) { uint32_t dc = c.u32(); c.bytes((size_t)dc * sizeof(VkFormat) + 8u); }
        if (rec.op == SMCL_OP_CREATE_GFX_PIPE_V2) {
            uint32_t em = c.u32();
            if (em & (1u << 0)) {
                c.pod(ms_st); ms_st.pNext = nullptr;
                uint8_t has_sm = c.u8();
                ms_smask = c.u32();
                ms_st.pSampleMask = has_sm ? &ms_smask : nullptr;
            }
            if (em & (1u << 1)) { tess_st.patchControlPoints = c.u32(); has_tess = (tess_st.patchControlPoints > 0); }
            if (em & (1u << 2)) {
                uint32_t vc = c.u32(); vdivs.resize(vc);
                for (uint32_t k = 0; k < vc; ++k) c.pod(vdivs[k]);
                if (vc && has_vdiv) {
                    vdiv_ci.vertexBindingDivisorCount = vc; vdiv_ci.pVertexBindingDivisors = vdivs.data();
                    vi.pNext = &vdiv_ci;
                }
            }
            auto link_rs = [&](void* s) {
                reinterpret_cast<VkBaseOutStructure*>(s)->pNext = const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(rs.pNext));
                rs.pNext = s;
            };
            if (em & (1u << 3)) { dclip_ci.depthClipEnable = (VkBool32)c.u32(); if (has_dclip) link_rs(&dclip_ci); }
            if (em & (1u << 4)) { pvert_ci.provokingVertexMode = (VkProvokingVertexModeEXT)c.u32(); if (has_pvert) link_rs(&pvert_ci); }
            if (em & (1u << 5)) { dcc_ci.negativeOneToOne = (VkBool32)c.u32(); if (has_dcc) vp_st.pNext = &dcc_ci; }
            if (em & (1u << 6)) {
                dr_view_mask = c.u32();
                uint32_t vpc = c.u32(), scc = c.u32();
                if (!has_svp) vp_st.viewportCount = vpc;
                if (!has_ssc) vp_st.scissorCount = scc;
            }
            if (em & (1u << 7)) {
                lstate_ci.lineRasterizationMode = (VkLineRasterizationModeEXT)c.u32();
                lstate_ci.stippledLineEnable = (VkBool32)c.u32();
                lstate_ci.lineStippleFactor = c.u32();
                lstate_ci.lineStipplePattern = (uint16_t)c.u32();
                if (has_line_rast) link_rs(&lstate_ci);
            }
            if (em & (1u << 8)) {
                crast_ci.conservativeRasterizationMode = (VkConservativeRasterizationModeEXT)c.u32();
                c.pod(crast_ci.extraPrimitiveOverestimationSize);
                if (has_cons_rast) link_rs(&crast_ci);
            }
            if (em & (1u << 9)) {
                fsr_ci.fragmentSize.width = c.u32(); fsr_ci.fragmentSize.height = c.u32();
                fsr_ci.combinerOps[0] = (VkFragmentShadingRateCombinerOpKHR)c.u32();
                fsr_ci.combinerOps[1] = (VkFragmentShadingRateCombinerOpKHR)c.u32();
            }
            if (em & (1u << 10)) {
                dbrep_ci.depthBiasRepresentation = (VkDepthBiasRepresentationEXT)c.u32();
                dbrep_ci.depthBiasExact = (VkBool32)c.u32();
                if (has_dbias_ctrl) link_rs(&dbrep_ci);
            }
        }
        std::vector<VkFormat> ext_fmts(nc + extra_mrts);
        for (uint32_t i = 0; i < nc; ++i) ext_fmts[i] = col_fmts[i];
        ext_fmts[nc] = VK_FORMAT_R32G32B32A32_UINT;
        if (has_draw_mrt) ext_fmts[nc + 1u] = VK_FORMAT_R8G8B8A8_UNORM;
        VkPipelineRenderingCreateInfo dr_ci{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, nullptr, dr_view_mask,
            nc + extra_mrts, ext_fmts.data(), depth_fmt, stencil_fmt};
        if (has_fsr && fsr_ci.fragmentSize.width > 0u) dr_ci.pNext = &fsr_ci;

        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.pNext = &dr_ci;
        gpci.stageCount = (uint32_t)stages.size();
        gpci.pStages = stages.data();
        gpci.pVertexInputState = is_mesh_pipe ? nullptr : &vi;
        gpci.pInputAssemblyState = is_mesh_pipe ? nullptr : &ia;
        gpci.pTessellationState = has_tess ? &tess_st : nullptr;
        gpci.pViewportState = &vp_st;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms_st;
        gpci.pDepthStencilState = hds ? &ds : nullptr;
        gpci.pColorBlendState = &cb_st;
        gpci.pDynamicState = &dyn_st;
        gpci.layout = rec.pl;
        gpci.renderPass = VK_NULL_HANDLE;
        gpci.subpass = 0;
        VkPipeline ip = VK_NULL_HANDLE;
        VkResult ir = gpci.layout ? CreateGraphicsPipelines(dev, pcache, 1, &gpci, nullptr, &ip) : VK_ERROR_UNKNOWN;
        if (ir == VK_SUCCESS && ip) {
            tap_asset_pipes[key] = ip;
            tap_frame.id_pipes_ok++;
            return ip;
        }
        tap_frame.id_pipes_fail++;
        if (tap_frame.id_pipes_fail <= 5) {
            fprintf(stderr, "[smrast_replay --tap] WARN: Inline Asset-MRT pipeline compile failed r=%d pipe=0x%llx nc=%u fs_patched=%d\n",
                    (int)ir, (unsigned long long)pipe_id, nc, (int)fs_patched);
        }
        tap_asset_pipes[key] = VK_NULL_HANDLE;
        return VK_NULL_HANDLE;
    }

    // =========================================================================
    // Universal GPU Render-Graph Shadow Taint Manager (Zero Heuristics, BDA)
    // =========================================================================
    bool taint_buf_is_device_local(uint64_t bid) const {
        auto bit = buf_bind_mem.find(bid);
        if (bit == buf_bind_mem.end()) return false;
        return mapped_ptrs.count(bit->second.mem_id) == 0u;
    }

    uint32_t taint_resolve_raw_buf_asset(uint64_t bid, uint64_t off, uint64_t rng) {
        if (!bid || asset_index.empty()) return 0u;
        const uint64_t ver = get_buf_content_ver(bid);
        const uint64_t ck = (bid * 0x9E3779B97F4A7C15ull) ^ (off * 0xBF58476D1CE4E5B9ull) ^
                            (rng * 0x94D049BB133111EBull) ^ (ver * 0x517CC1B727220A95ull);
        auto cit = taint_raw_buf_cache.find(ck);
        if (cit != taint_raw_buf_cache.end()) return cit->second;
        size_t avail = 0u;
        const uint8_t* sp = get_buf_cpu_bytes(bid, avail);
        if (!sp || off >= avail) return 0u; // Do not cache misses before COPY_BUF uploads data
        uint64_t eff_rng = (rng == VK_WHOLE_SIZE || rng == 0ull) ? (avail - off) : rng;
        if (eff_rng < 64ull || off + eff_rng > avail) return 0u;
        const uint64_t h = sm_asset_hash_raw_buf(sp + off, (size_t)eff_rng);
        const uint32_t aid = lookup_ib_asset_o1(h);
        taint_raw_buf_cache[ck] = aid;
        return aid;
    }

    uint32_t taint_alloc_buf_pages(uint64_t bid) {
        if (!bid) return 0u;
        auto it = taint_buf_base_page.find(bid);
        if (it != taint_buf_base_page.end()) return it->second;
        auto sit = buf_sizes.find(bid);
        if (sit == buf_sizes.end() || sit->second < 256ull) return 0u;
        const uint64_t np = (sit->second + 4095ull) >> 12u;
        if (np == 0ull || np >= (uint64_t)TAINT_PAGES_CAP || taint_next_page + np > (uint64_t)TAINT_PAGES_CAP) return 0u;
        const uint32_t base = taint_next_page;
        taint_next_page += (uint32_t)np;
        taint_buf_base_page[bid] = base;
        return base;
    }

    void taint_sync_buf_slot(uint32_t slot, const SmDsBufBinding& b) {
        if (!taint_ready || !taint_ds_ptr || slot >= TAINT_DS_CAP) return;
        const size_t widx = (size_t)slot * 2u;
        const uint32_t prev = taint_ds_ptr[widx];
        uint32_t val = 0u;
        uint32_t sub_off = 0u;
        if (b.buf_id) {
            const uint32_t aid = taint_resolve_raw_buf_asset(b.buf_id, b.off, b.rng);
            if (aid != 0u) {
                val = 0x80000000u | (aid & 0x7FFFFFFFu);
            } else if (taint_buf_is_device_local(b.buf_id)) {
                const uint32_t base = taint_alloc_buf_pages(b.buf_id);
                if (base != 0u) {
                    const uint64_t pg = (uint64_t)base + (b.off >> 12u);
                    if (pg > 0ull && pg < (uint64_t)TAINT_PAGES_CAP) {
                        val = (uint32_t)pg;
                        sub_off = (uint32_t)(b.off & 4095ull);
                    }
                }
            }
        }
        taint_ds_ptr[widx + 0u] = val;
        taint_ds_ptr[widx + 1u] = sub_off;
        const bool was_st = (prev & 0x80000000u) != 0u;
        const bool now_st = (val & 0x80000000u) != 0u;
        if (!was_st && now_st) {
            taint_static_buf_hits++;
            taint_static_slot_set.insert(slot);
            taint_static_slots_dirty = true;
        } else if (was_st && !now_st) {
            if (taint_static_buf_hits > 0u) taint_static_buf_hits--;
            taint_static_slot_set.erase(slot);
            taint_static_slots_dirty = true;
        }
    }

    void taint_sync_img_slot(uint32_t slot, uint64_t view_id) {
        if (!taint_ready || !taint_img_lut_ptr || slot >= TAINT_IMG_LUT_CAP) return;
        uint32_t* dst = taint_img_lut_ptr + (size_t)slot * 4u;
        if (view_id) {
            auto v2i = view_to_img_id.find(view_id);
            if (v2i != view_to_img_id.end()) {
                auto sit = taint_img_slices.find(v2i->second);
                if (sit != taint_img_slices.end() && sit->second.base_word != 0u) {
                    if (dst[0] == 0u) taint_img_lut_dirty_slots.push_back(slot);
                    dst[0] = sit->second.base_word;
                    dst[1] = sit->second.w;
                    dst[2] = sit->second.h;
                    dst[3] = 0u;
                    return;
                }
            }
        }
        if (dst[0] != 0u) { dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u; }
    }

    void taint_broadcast_img_slice(uint64_t img_id, const TaintImgSlice& sl) {
        if (!taint_ready || !taint_img_lut_ptr || !img_id) return;
        for (uint64_t dsid : taint_bound_ds_ids) {
            auto dit = ds_img_views.find(dsid);
            if (dit == ds_img_views.end()) continue;
            for (const auto& bkv : dit->second) {
                const auto& vec = bkv.second;
                const size_t n = std::min<size_t>(vec.size(), TAINT_IMG_LUT_CAP);
                for (size_t s = 0u; s < n; ++s) {
                    const uint64_t vid = vec[s];
                    if (!vid) continue;
                    auto v2i = view_to_img_id.find(vid);
                    if (v2i != view_to_img_id.end() && v2i->second == img_id) {
                        uint32_t* dst = taint_img_lut_ptr + s * 4u;
                        if (sl.base_word != 0u && dst[0] == 0u) taint_img_lut_dirty_slots.push_back((uint32_t)s);
                        dst[0] = sl.base_word;
                        dst[1] = sl.w;
                        dst[2] = sl.h;
                        dst[3] = 0u;
                    }
                }
            }
        }
    }

    void taint_assign_img_slice(uint64_t img_id, const TaintImgSlice& sl) {
        if (!img_id || sl.base_word == 0u) return;
        auto prev = taint_img_slices.find(img_id);
        if (prev != taint_img_slices.end()) {
            if (prev->second.base_word == sl.base_word && prev->second.w == sl.w && prev->second.h == sl.h) return;
            auto rit = taint_slice_ref_cnt.find(prev->second.base_word);
            if (rit != taint_slice_ref_cnt.end() && rit->second > 0u) rit->second--;
        }
        taint_img_slices[img_id] = sl;
        taint_slice_ref_cnt[sl.base_word]++;
        taint_broadcast_img_slice(img_id, sl);
    }

    TaintImgSlice taint_ensure_img_slice(uint64_t img_id) {
        if (!img_id || !taint_ready) return {};
        auto it = taint_img_slices.find(img_id);
        if (it != taint_img_slices.end()) return it->second;
        auto imit = img_metas.find(img_id);
        if (imit == img_metas.end()) return {};
        const uint32_t w = imit->second.w, h = imit->second.h;
        if (w == 0u || h == 0u || w > 8192u || h > 8192u) return {};
        const uint64_t n = (uint64_t)w * (uint64_t)h;
        if (taint_next_img_word + n > (uint64_t)TAINT_IMG_PROV_WORDS) return {};
        TaintImgSlice sl{taint_next_img_word, w, h};
        taint_next_img_word += (uint32_t)n;
        if (taint_next_img_word > taint_prev_max_img_word) taint_prev_max_img_word = taint_next_img_word;
        taint_assign_img_slice(img_id, sl);
        return sl;
    }

    void taint_on_img_clear(VkCommandBuffer cb, uint64_t img_id, bool active_cr,
                            const VkConditionalRenderingBeginInfoEXT* cur_cr) {
        if (!taint_ready || !img_id) return;
        auto it = taint_img_slices.find(img_id);
        if (it == taint_img_slices.end() || it->second.base_word == 0u) return;
        const TaintImgSlice sl = it->second;
        auto rit = taint_slice_ref_cnt.find(sl.base_word);
        const uint32_t rc = (rit != taint_slice_ref_cnt.end()) ? rit->second : 1u;
        if (rc <= 1u) {
            if (active_cr && CmdEndConditionalRenderingEXT) CmdEndConditionalRenderingEXT(cb);
            const VkDeviceSize off = (VkDeviceSize)sl.base_word * 4ull;
            const VkDeviceSize sz  = (VkDeviceSize)sl.w * (VkDeviceSize)sl.h * 4ull;
            CmdFillBuffer(cb, taint_img_prov_buf, off, sz, 0u);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               0, 1, &mb, 0, nullptr, 0, nullptr);
            if (active_cr && CmdBeginConditionalRenderingEXT) CmdBeginConditionalRenderingEXT(cb, cur_cr);
        } else {
            // Copy-on-write detach: sibling attachments keep their intact provenance slice!
            rit->second--;
            taint_img_slices.erase(it);
            taint_dirty_imgs.erase(img_id);
            taint_broadcast_img_slice(img_id, {0u, 0u, 0u});
        }
    }

    void taint_sync_bound_ds(uint64_t dsid) {
        if (!taint_ready || !dsid) return;
        auto bit = ds_bufs.find(dsid);
        if (bit != ds_bufs.end()) {
            for (const auto& bkv : bit->second) {
                const auto& vec = bkv.second;
                const size_t n = std::min<size_t>(vec.size(), TAINT_DS_CAP);
                for (size_t s = 0u; s < n; ++s) {
                    if (vec[s].buf_id) taint_sync_buf_slot((uint32_t)s, vec[s]);
                }
            }
        }
        auto iit = ds_img_views.find(dsid);
        if (iit != ds_img_views.end()) {
            for (const auto& bkv : iit->second) {
                const auto& vec = bkv.second;
                const size_t n = std::min<size_t>(vec.size(), TAINT_IMG_LUT_CAP);
                for (size_t s = 0u; s < n; ++s) {
                    if (vec[s]) taint_sync_img_slot((uint32_t)s, vec[s]);
                }
            }
        }
    }

    bool ensure_taint_buffers() {
        if (taint_ready) return true;
        if (taint_failed || !tap_cfg.asset_mrt_enabled || asset_index.empty() ||
            !has_bda || !GetBufferDeviceAddress || !CmdFillBuffer || !CmdUpdateBuffer) {
            return false;
        }
        auto make_bda_buf = [&](VkDeviceSize bytes, VkBufferUsageFlags usage, bool host_vis,
                                VkBuffer& out_b, VkDeviceMemory& out_m, uint32_t** out_ptr, uint64_t& out_bda) -> bool {
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes,
                usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
            if (CreateBuffer(dev, &bci, nullptr, &out_b) != VK_SUCCESS) return false;
            VkMemoryRequirements mr{};
            GetBufferMemoryRequirements(dev, out_b, &mr);
            VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
            VkMemoryPropertyFlags mpf = host_vis
                ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, mr.size, find_mem_type(mr.memoryTypeBits, mpf)};
            if (AllocateMemory(dev, &mai, nullptr, &out_m) != VK_SUCCESS) return false;
            if (BindBufferMemory(dev, out_b, out_m, 0) != VK_SUCCESS) return false;
            if (out_ptr) {
                void* p = nullptr;
                if (MapMemory(dev, out_m, 0, bytes, 0, &p) != VK_SUCCESS || !p) return false;
                std::memset(p, 0, (size_t)bytes);
                *out_ptr = reinterpret_cast<uint32_t*>(p);
            }
            VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, out_b};
            out_bda = GetBufferDeviceAddress(dev, &ai);
            return out_bda != 0ull;
        };
        if (!make_bda_buf((VkDeviceSize)TAINT_DS_CAP * 8ull,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true,
                          taint_ds_buf, taint_ds_mem, &taint_ds_ptr, taint_ds_bda) ||
            !make_bda_buf((VkDeviceSize)TAINT_PAGES_CAP * 4ull,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false,
                          taint_pages_buf, taint_pages_mem, nullptr, taint_pages_bda) ||
            !make_bda_buf((VkDeviceSize)TAINT_IMG_LUT_CAP * 16ull,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true,
                          taint_img_lut_buf, taint_img_lut_mem, &taint_img_lut_ptr, taint_img_lut_bda) ||
            !make_bda_buf((VkDeviceSize)TAINT_IMG_PROV_WORDS * 4ull,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false,
                          taint_img_prov_buf, taint_img_prov_mem, nullptr, taint_img_prov_bda) ||
            !make_bda_buf(16ull,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false,
                          taint_cur_out_rt_buf, taint_cur_out_rt_mem, nullptr, taint_cur_out_rt_bda)) {
            taint_failed = true;
            return false;
        }
        taint_ready = true;
        taint_prev_max_img_word = TAINT_IMG_PROV_WORDS;
        for (uint64_t dsid : taint_bound_ds_ids) taint_sync_bound_ds(dsid);
        printf("[smrast_replay --tap] BDA Render-Graph Taint ready: ds=0x%llx pages=0x%llx img_lut=0x%llx img_prov=0x%llx static_buf_hits=%u dyn_bufs=%zu\n",
               (unsigned long long)taint_ds_bda, (unsigned long long)taint_pages_bda,
               (unsigned long long)taint_img_lut_bda, (unsigned long long)taint_img_prov_bda,
               taint_static_buf_hits, taint_buf_base_page.size());
        return true;
    }

    void taint_begin_frame() {
        if (!ensure_taint_buffers()) return;
        for (uint32_t s : taint_img_lut_dirty_slots) {
            if (s < TAINT_IMG_LUT_CAP) {
                uint32_t* p = taint_img_lut_ptr + (size_t)s * 4u;
                p[0] = 0u; p[1] = 0u; p[2] = 0u; p[3] = 0u;
            }
        }
        taint_img_lut_dirty_slots.clear();
        taint_img_slices.clear();
        taint_slice_ref_cnt.clear();
        taint_dirty_gpu_bufs.clear();
        taint_dirty_imgs.clear();
        taint_next_img_word = 1u;

        // Non-draining async clear (P0-07): on MQ traces, submit taint table clears via upload queue
        // so all subsequent frame submits automatically order after `upload_sem` with ZERO QueueWaitIdle/drain!
        const VkDeviceSize clear_pg_bytes = std::min<VkDeviceSize>(
            (VkDeviceSize)TAINT_PAGES_CAP * 4ull,
            std::max<VkDeviceSize>(4096ull, ((VkDeviceSize)taint_next_page + 64ull) * 4ull));
        const VkDeviceSize clear_img_bytes = std::min<VkDeviceSize>(
            (VkDeviceSize)TAINT_IMG_PROV_WORDS * 4ull,
            std::max<VkDeviceSize>(4096ull, (VkDeviceSize)taint_prev_max_img_word * 4ull));
        taint_prev_max_img_word = 1u;
        auto emit_taint_clears = [&](VkCommandBuffer cbuf) {
            CmdFillBuffer(cbuf, taint_pages_buf, 0, clear_pg_bytes, 0u);
            CmdFillBuffer(cbuf, taint_img_prov_buf, 0, clear_img_bytes, 0u);
            CmdFillBuffer(cbuf, taint_cur_out_rt_buf, 0, 16ull, 0u);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
            CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        };
        if (seen_mq && !schedule_single_queue) {
            submit_mq_upload_cmd(emit_taint_clears);
        } else {
            ResetCommandBuffer(aux_cb, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            BeginCommandBuffer(aux_cb, &bi);
            emit_taint_clears(aux_cb);
            EndCommandBuffer(aux_cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1u;
            si.pCommandBuffers = &aux_cb;
            QueueSubmit(q_slots[0], 1, &si, VK_NULL_HANDLE);
            QueueWaitIdle(q_slots[0]);
        }
    }

    const TaintPipeReflect& taint_get_comp_reflect(uint64_t pipe_id) {
        auto& tr = taint_pipe_reflects[pipe_id];
        if (tr.ready) return tr;
        tr.ready = true;
        auto sit = tap_saved_comp_pipes.find(pipe_id);
        if (sit == tap_saved_comp_pipes.end()) {
            (void)resolve_pipe(pipe_id);
            sit = tap_saved_comp_pipes.find(pipe_id);
        }
        if (sit == tap_saved_comp_pipes.end()) return tr;
        const LazyPipeRec& rec = sit->second;
        Cursor c{rec.payload.data(), rec.payload.size(), 0, true};
        (void)c.u64(); (void)c.u64();
        uint64_t rec_mid = c.u64();
        (void)c.str();
        uint64_t skey = (!rec.stage_spv_keys.empty()) ? rec.stage_spv_keys[0] : 0ull;
        uint8_t ext_mask = c.u8();
        if (ext_mask & 1u) {
            uint64_t h0 = c.u64(), h1 = c.u64();
            if (cur_zstd) (void)get_or_create_inline_mod(h0, h1, cur_pool_dir, *cur_zstd);
            skey = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
        }
        const std::vector<uint32_t>* spv = nullptr;
        if (skey != 0ull) {
            auto wit = inline_mod_spv_words.find(skey);
            if (wit != inline_mod_spv_words.end()) spv = &wit->second;
        }
        if (!spv && rec_mid) {
            auto wit = mod_spv_words.find(rec_mid);
            if (wit != mod_spv_words.end()) spv = &wit->second;
        }
        if (spv) tr.cs_ref = sm_spirv_reflect_taint_refs(*spv);
        return tr;
    }

    const TaintPipeReflect& taint_get_gfx_reflect(uint64_t pipe_id) {
        auto& tr = taint_pipe_reflects[pipe_id];
        if (tr.ready) return tr;
        tr.ready = true;
        auto sit = tap_saved_gfx_pipes.find(pipe_id);
        if (sit == tap_saved_gfx_pipes.end()) {
            (void)resolve_pipe(pipe_id);
            sit = tap_saved_gfx_pipes.find(pipe_id);
        }
        if (sit == tap_saved_gfx_pipes.end()) return tr;
        const LazyPipeRec& rec = sit->second;
        Cursor c{rec.payload.data(), rec.payload.size(), 0, true};
        (void)c.u64(); (void)c.u64(); (void)c.u64();
        (void)c.u32();
        uint32_t stc = c.u32();
        for (uint32_t i = 0; i < stc; ++i) {
            VkShaderStageFlagBits stg = (VkShaderStageFlagBits)c.u32();
            uint64_t rec_mid = c.u64();
            (void)c.str();
            uint64_t skey = (i < rec.stage_spv_keys.size()) ? rec.stage_spv_keys[i] : 0ull;
            uint8_t ext_mask = c.u8();
            if (ext_mask & 1u) {
                uint64_t h0 = c.u64(), h1 = c.u64();
                if (cur_zstd) (void)get_or_create_inline_mod(h0, h1, cur_pool_dir, *cur_zstd);
                skey = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
            }
            if (ext_mask & 2u) (void)c.u32();
            if (ext_mask & 4u) (void)c.u32();
            if (c.u8()) {
                uint32_t ec = c.u32(); c.bytes(ec * sizeof(VkSpecializationMapEntry));
                uint32_t dsz = c.u32(); c.bytes(dsz);
            }
            if (stg != VK_SHADER_STAGE_VERTEX_BIT && stg != VK_SHADER_STAGE_FRAGMENT_BIT) continue;
            const std::vector<uint32_t>* spv = nullptr;
            if (skey != 0ull) {
                auto wit = inline_mod_spv_words.find(skey);
                if (wit != inline_mod_spv_words.end()) spv = &wit->second;
            }
            if (!spv && rec_mid) {
                auto wit = mod_spv_words.find(rec_mid);
                if (wit != mod_spv_words.end()) spv = &wit->second;
            }
            if (spv) {
                if (stg == VK_SHADER_STAGE_VERTEX_BIT) tr.vs_ref = sm_spirv_reflect_taint_refs(*spv);
                else if (stg == VK_SHADER_STAGE_FRAGMENT_BIT) tr.fs_ref = sm_spirv_reflect_taint_refs(*spv);
            }
        }
        return tr;
    }

    bool taint_eval_desc_slot(const SmSpirvDescRef& ref, uint32_t& out_slot) const {
        if (ref.pc_byte_off == 0xFFFFFFFFu) {
            out_slot = ref.delta;
            return true;
        }
        if (ref.pc_byte_off + 4u > tap_frame.cur_pc_len) return false;
        uint32_t base = 0u;
        std::memcpy(&base, tap_frame.cur_pc + ref.pc_byte_off, 4u);
        out_slot = base + ref.delta;
        return true;
    }

    bool taint_has_static_slot_in_range(uint32_t lo, uint32_t hi_excl) {
        if (taint_static_slot_set.empty()) return false;
        if (taint_static_slots_dirty) {
            taint_static_slots_sorted.assign(taint_static_slot_set.begin(), taint_static_slot_set.end());
            std::sort(taint_static_slots_sorted.begin(), taint_static_slots_sorted.end());
            taint_static_slots_dirty = false;
        }
        auto it = std::lower_bound(taint_static_slots_sorted.begin(), taint_static_slots_sorted.end(), lo);
        return (it != taint_static_slots_sorted.end() && *it < hi_excl);
    }

    bool taint_refs_touch_buf(const std::vector<SmSpirvDescRef>& refs, const uint64_t bound_ds[4],
                              bool check_static, bool check_dirty_dyn) {
        if (!taint_ready || !taint_ds_ptr || refs.empty()) return false;
        for (const auto& r : refs) {
            if (r.is_image || r.is_write) continue;
            uint32_t slot = 0u;
            if (!taint_eval_desc_slot(r, slot) || slot >= TAINT_DS_CAP) continue;
            if (!r.is_dynamic) {
                if (check_static && (taint_ds_ptr[(size_t)slot * 2u] & 0x80000000u) != 0u) return true;
                if (check_dirty_dyn && !taint_dirty_gpu_bufs.empty()) {
                    for (int s = 0; s < 4; ++s) {
                        const uint64_t dsid = bound_ds[s];
                        if (!dsid) continue;
                        auto dit = ds_bufs.find(dsid);
                        if (dit == ds_bufs.end()) continue;
                        for (const auto& bkv : dit->second) {
                            if (slot < bkv.second.size() && bkv.second[slot].buf_id &&
                                taint_dirty_gpu_bufs.count(bkv.second[slot].buf_id) != 0u) return true;
                        }
                    }
                }
            } else {
                const uint32_t hi = (uint32_t)std::min<uint64_t>((uint64_t)slot + 4096ull, (uint64_t)TAINT_DS_CAP);
                if (check_static && taint_has_static_slot_in_range(slot, hi)) return true;
                if (check_dirty_dyn && !taint_dirty_gpu_bufs.empty()) {
                    for (int s = 0; s < 4; ++s) {
                        const uint64_t dsid = bound_ds[s];
                        if (!dsid) continue;
                        auto dit = ds_bufs.find(dsid);
                        if (dit == ds_bufs.end()) continue;
                        for (const auto& bkv : dit->second) {
                            const auto& vec = bkv.second;
                            const size_t end = std::min<size_t>(vec.size(), hi);
                            for (size_t idx = slot; idx < end; ++idx) {
                                if (vec[idx].buf_id && taint_dirty_gpu_bufs.count(vec[idx].buf_id) != 0u) return true;
                            }
                        }
                    }
                }
            }
        }
        return false;
    }

    void taint_mark_ref_write_bufs_dirty(const std::vector<SmSpirvDescRef>& refs, const uint64_t bound_ds[4]) {
        if (!taint_ready || !taint_ds_ptr) return;
        for (const auto& r : refs) {
            if (r.is_image || !r.is_write) continue;
            uint32_t slot = 0u;
            if (!taint_eval_desc_slot(r, slot) || slot >= TAINT_DS_CAP) continue;
            const uint32_t span = r.is_dynamic ? 64u : 1u;
            const uint32_t hi = (uint32_t)std::min<uint64_t>((uint64_t)slot + span, (uint64_t)TAINT_DS_CAP);
            for (int s = 0; s < 4; ++s) {
                const uint64_t dsid = bound_ds[s];
                if (!dsid) continue;
                auto dit = ds_bufs.find(dsid);
                if (dit == ds_bufs.end()) continue;
                for (const auto& bkv : dit->second) {
                    const auto& vec = bkv.second;
                    const size_t end = std::min<size_t>(vec.size(), hi);
                    for (size_t idx = slot; idx < end; ++idx) {
                        const uint32_t ent = taint_ds_ptr[idx * 2u];
                        if (ent != 0u && (ent & 0x80000000u) == 0u && vec[idx].buf_id != 0ull) {
                            taint_dirty_gpu_bufs.insert(vec[idx].buf_id);
                        }
                    }
                }
            }
        }
    }

    bool taint_refs_touch_dirty_img(const std::vector<SmSpirvDescRef>& refs, const uint64_t bound_ds[4]) const {
        if (!taint_ready || taint_dirty_imgs.empty() || refs.empty()) return false;
        for (const auto& r : refs) {
            if (!r.is_image || r.is_write) continue;
            uint32_t slot = 0u;
            if (!taint_eval_desc_slot(r, slot) || slot >= TAINT_IMG_LUT_CAP) continue;
            const uint32_t span = r.is_dynamic ? 64u : 1u;
            const uint32_t hi = (uint32_t)std::min<uint64_t>((uint64_t)slot + span, (uint64_t)TAINT_IMG_LUT_CAP);
            for (int s = 0; s < 4; ++s) {
                const uint64_t dsid = bound_ds[s];
                if (!dsid) continue;
                auto dit = ds_img_views.find(dsid);
                if (dit == ds_img_views.end()) continue;
                for (const auto& bkv : dit->second) {
                    const auto& vec = bkv.second;
                    const size_t end = std::min<size_t>(vec.size(), hi);
                    for (size_t idx = slot; idx < end; ++idx) {
                        const uint64_t vid = vec[idx];
                        if (!vid) continue;
                        auto v2i = view_to_img_id.find(vid);
                        if (v2i != view_to_img_id.end() && taint_dirty_imgs.count(v2i->second) != 0u) return true;
                    }
                }
            }
        }
        return false;
    }

    void taint_ensure_ref_write_imgs_dirty(const std::vector<SmSpirvDescRef>& refs, const uint64_t bound_ds[4]) {
        if (!taint_ready) return;
        for (const auto& r : refs) {
            if (!r.is_image || !r.is_write) continue;
            uint32_t slot = 0u;
            if (!taint_eval_desc_slot(r, slot) || slot >= TAINT_IMG_LUT_CAP) continue;
            const uint32_t span = r.is_dynamic ? 64u : 1u;
            const uint32_t hi = (uint32_t)std::min<uint64_t>((uint64_t)slot + span, (uint64_t)TAINT_IMG_LUT_CAP);
            for (int s = 0; s < 4; ++s) {
                const uint64_t dsid = bound_ds[s];
                if (!dsid) continue;
                auto dit = ds_img_views.find(dsid);
                if (dit == ds_img_views.end()) continue;
                for (const auto& bkv : dit->second) {
                    const auto& vec = bkv.second;
                    const size_t end = std::min<size_t>(vec.size(), hi);
                    for (size_t idx = slot; idx < end; ++idx) {
                        const uint64_t vid = vec[idx];
                        if (!vid) continue;
                        auto v2i = view_to_img_id.find(vid);
                        if (v2i == view_to_img_id.end()) continue;
                        const uint64_t iid = v2i->second;
                        auto imit = img_metas.find(iid);
                        if (imit != img_metas.end() && !imit->second.is_swapchain) {
                            TaintImgSlice sl = taint_ensure_img_slice(iid);
                            if (sl.base_word != 0u) taint_dirty_imgs.insert(iid);
                        }
                    }
                }
            }
        }
    }

    static int32_t spv_max_io_location(const std::vector<uint32_t>& spv, uint32_t storage_class) {
        if (spv.size() < 5u) return -1;
        std::unordered_map<uint32_t, uint32_t> var_loc;
        std::unordered_set<uint32_t> sc_vars;
        for (size_t p = 5u; p < spv.size(); ) {
            const uint32_t wc = spv[p] >> 16u, op = spv[p] & 0xFFFFu;
            if (wc == 0u || p + wc > spv.size()) break;
            if (op == 71u /* OpDecorate */ && wc >= 4u && spv[p + 2u] == 30u /* Location */) {
                var_loc[spv[p + 1u]] = spv[p + 3u];
            } else if (op == 59u /* OpVariable */ && wc >= 4u && spv[p + 3u] == storage_class) {
                sc_vars.insert(spv[p + 2u]);
            }
            p += wc;
        }
        int32_t mx = -1;
        for (uint32_t v : sc_vars) {
            auto it = var_loc.find(v);
            if (it != var_loc.end() && (int32_t)it->second > mx) mx = (int32_t)it->second;
        }
        return mx;
    }

    VkPipeline get_or_create_taint_comp_pipe(uint64_t pipe_id) {
        if (!taint_ready) return VK_NULL_HANDLE;
        auto it = taint_comp_pipes.find(pipe_id);
        if (it != taint_comp_pipes.end()) return it->second;
        auto sit = tap_saved_comp_pipes.find(pipe_id);
        if (sit == tap_saved_comp_pipes.end()) {
            (void)resolve_pipe(pipe_id);
            sit = tap_saved_comp_pipes.find(pipe_id);
            if (sit == tap_saved_comp_pipes.end()) { taint_comp_pipes[pipe_id] = VK_NULL_HANDLE; return VK_NULL_HANDLE; }
        }
        const LazyPipeRec& rec = sit->second;
        Cursor c{rec.payload.data(), rec.payload.size(), 0, true};
        (void)c.u64(); (void)c.u64();
        uint64_t rec_mid = c.u64();
        std::string nm = c.str();
        uint64_t skey = (!rec.stage_spv_keys.empty()) ? rec.stage_spv_keys[0] : 0ull;
        uint8_t ext_mask = c.u8();
        if (ext_mask & 1u) {
            uint64_t h0 = c.u64(), h1 = c.u64();
            if (cur_zstd) (void)get_or_create_inline_mod(h0, h1, cur_pool_dir, *cur_zstd);
            skey = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
        }
        VkPipelineShaderStageCreateFlags st_flags = (ext_mask & 2u) ? (VkPipelineShaderStageCreateFlags)c.u32() : 0u;
        uint32_t req_sg = (ext_mask & 4u) ? c.u32() : 0u;
        uint8_t has_spec = c.u8();
        std::vector<VkSpecializationMapEntry> se;
        std::vector<uint8_t> sd;
        VkSpecializationInfo si{};
        if (has_spec) {
            uint32_t ec = c.u32(); se.resize(ec);
            for (uint32_t k = 0; k < ec; ++k) c.pod(se[k]);
            uint32_t dsz = c.u32();
            const uint8_t* dp_b = c.bytes(dsz);
            if (dp_b && dsz) sd.assign(dp_b, dp_b + dsz);
            si = {ec, ec ? se.data() : nullptr, sd.size(), sd.empty() ? nullptr : sd.data()};
        }
        const std::vector<uint32_t>* orig_spv = nullptr;
        if (skey != 0ull) {
            auto wit = inline_mod_spv_words.find(skey);
            if (wit != inline_mod_spv_words.end()) orig_spv = &wit->second;
        }
        if (!orig_spv && rec_mid) {
            auto wit = mod_spv_words.find(rec_mid);
            if (wit != mod_spv_words.end()) orig_spv = &wit->second;
        }
        if (!orig_spv || !rec.pl) { taint_comp_pipes[pipe_id] = VK_NULL_HANDLE; return VK_NULL_HANDLE; }
        std::vector<uint32_t> patched = *orig_spv;
        SmSpirvTaintPatchResult pr = sm_spirv_patch_cs_ssbo_taint(patched, taint_ds_bda, taint_pages_bda, TAINT_DS_CAP, TAINT_PAGES_CAP);
        if (!pr.patched) { taint_comp_pipes[pipe_id] = VK_NULL_HANDLE; return VK_NULL_HANDLE; }
        VkShaderModule nm_mod = VK_NULL_HANDLE;
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, patched.size() * 4u, patched.data()};
        if (CreateShaderModule(dev, &smci, nullptr, &nm_mod) != VK_SUCCESS || !nm_mod) {
            taint_comp_pipes[pipe_id] = VK_NULL_HANDLE; return VK_NULL_HANDLE;
        }
        taint_patched_mods.push_back(nm_mod);
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rsg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, req_sg};
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, req_sg ? (const void*)&rsg : nullptr,
            st_flags, VK_SHADER_STAGE_COMPUTE_BIT, nm_mod, nm.empty() ? "main" : nm.c_str(), has_spec ? &si : nullptr};
        cpci.layout = rec.pl;
        VkPipeline tp = VK_NULL_HANDLE;
        VkResult r = CreateComputePipelines(dev, pcache, 1, &cpci, nullptr, &tp);
        if (r == VK_SUCCESS && tp) {
            taint_comp_pipes[pipe_id] = tp;
            printf("[smrast_replay --tap] BDA Taint CS pipe=0x%llx compiled (loads=%u stores=%u)\n",
                   (unsigned long long)pipe_id, pr.loads_hooked, pr.stores_hooked);
            return tp;
        }
        fprintf(stderr, "[smrast_replay --tap] WARN: BDA Taint CS pipe=0x%llx compile failed r=%d\n",
                (unsigned long long)pipe_id, (int)r);
        taint_comp_pipes[pipe_id] = VK_NULL_HANDLE;
        return VK_NULL_HANDLE;
    }

    VkPipeline get_or_create_taint_gfx_pipe(uint64_t pipe_id, bool want_vs, bool want_out_rt) {
        if (!taint_ready) return VK_NULL_HANDLE;
        const uint64_t key = (pipe_id * 0x9E3779B97F4A7C15ull) ^ (want_vs ? 1ull : 0ull) ^ (want_out_rt ? 2ull : 0ull);
        auto it = taint_gfx_pipes.find(key);
        if (it != taint_gfx_pipes.end()) return it->second;
        auto sit = tap_saved_gfx_pipes.find(pipe_id);
        if (sit == tap_saved_gfx_pipes.end()) {
            (void)resolve_pipe(pipe_id);
            sit = tap_saved_gfx_pipes.find(pipe_id);
            if (sit == tap_saved_gfx_pipes.end()) { taint_gfx_pipes[key] = VK_NULL_HANDLE; return VK_NULL_HANDLE; }
        }
        const LazyPipeRec& rec = sit->second;
        Cursor c{rec.payload.data(), rec.payload.size(), 0, true};
        (void)c.u64(); (void)c.u64(); (void)c.u64();
        uint32_t subp = c.u32(), stc = c.u32();
        std::vector<std::string> names(stc);
        std::vector<VkPipelineShaderStageCreateInfo> stages(stc);
        std::vector<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo> req_sgs(stc);
        std::vector<std::vector<VkSpecializationMapEntry>> spec_entries(stc);
        std::vector<std::vector<uint8_t>> spec_data(stc);
        std::vector<VkSpecializationInfo> spec_infos(stc);
        std::vector<const std::vector<uint32_t>*> stage_spvs(stc, nullptr);
        int vs_idx = -1, fs_idx = -1;
        bool is_mesh_pipe = false;
        for (uint32_t i = 0; i < stc; ++i) {
            stages[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
            stages[i].stage = (VkShaderStageFlagBits)c.u32();
            uint64_t rec_mid = c.u64();
            stages[i].module = (i < rec.stage_mods.size()) ? rec.stage_mods[i] : VK_NULL_HANDLE;
            names[i] = c.str();
            stages[i].pName = names[i].empty() ? "main" : names[i].c_str();
            uint64_t skey = (i < rec.stage_spv_keys.size()) ? rec.stage_spv_keys[i] : 0ull;
            uint8_t ext_mask = c.u8();
            if (ext_mask & 1u) {
                uint64_t h0 = c.u64(), h1 = c.u64();
                if (!stages[i].module && cur_zstd) stages[i].module = get_or_create_inline_mod(h0, h1, cur_pool_dir, *cur_zstd);
                skey = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
            }
            if (skey != 0ull) {
                auto wit = inline_mod_spv_words.find(skey);
                if (wit != inline_mod_spv_words.end()) stage_spvs[i] = &wit->second;
            }
            if (!stage_spvs[i] && rec_mid) {
                auto wit = mod_spv_words.find(rec_mid);
                if (wit != mod_spv_words.end()) stage_spvs[i] = &wit->second;
            }
            if (ext_mask & 2u) stages[i].flags = (VkPipelineShaderStageCreateFlags)c.u32();
            if (ext_mask & 4u) {
                req_sgs[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, c.u32()};
                stages[i].pNext = &req_sgs[i];
            }
            uint8_t has_spec = c.u8();
            if (has_spec) {
                uint32_t ec = c.u32(); spec_entries[i].resize(ec);
                for (uint32_t k = 0; k < ec; ++k) c.pod(spec_entries[i][k]);
                uint32_t dsz = c.u32();
                const uint8_t* dp_b = c.bytes(dsz);
                if (dp_b && dsz) spec_data[i].assign(dp_b, dp_b + dsz);
                spec_infos[i] = {ec, ec ? spec_entries[i].data() : nullptr, spec_data[i].size(), spec_data[i].empty() ? nullptr : spec_data[i].data()};
                stages[i].pSpecializationInfo = &spec_infos[i];
            }
            if (stages[i].stage == VK_SHADER_STAGE_VERTEX_BIT) vs_idx = (int)i;
            if (stages[i].stage == VK_SHADER_STAGE_FRAGMENT_BIT) fs_idx = (int)i;
            if (stages[i].stage == VK_SHADER_STAGE_MESH_BIT_EXT) is_mesh_pipe = true;
        }
        if (fs_idx < 0 || !stage_spvs[fs_idx]) { taint_gfx_pipes[key] = VK_NULL_HANDLE; return VK_NULL_HANDLE; }

        uint32_t taint_loc = 0xFFFFFFFFu;
        SmSpirvTaintPatchResult vs_res{};
        if (want_vs && vs_idx >= 0 && stage_spvs[vs_idx]) {
            const int32_t max_vo = spv_max_io_location(*stage_spvs[vs_idx], 3u /* Output */);
            const int32_t max_fi = spv_max_io_location(*stage_spvs[fs_idx], 1u /* Input */);
            const uint32_t cand_loc = (uint32_t)(std::max(max_vo, max_fi) + 1);
            std::vector<uint32_t> pvs = *stage_spvs[vs_idx];
            vs_res = sm_spirv_patch_vs_ssbo_taint(pvs, taint_ds_bda, taint_pages_bda, TAINT_DS_CAP, TAINT_PAGES_CAP, cand_loc);
            if (vs_res.patched) {
                VkShaderModule nm = VK_NULL_HANDLE;
                VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, pvs.size() * 4u, pvs.data()};
                if (CreateShaderModule(dev, &smci, nullptr, &nm) == VK_SUCCESS && nm) {
                    stages[vs_idx].module = nm;
                    taint_patched_mods.push_back(nm);
                    taint_loc = cand_loc;
                }
            }
        }
        std::vector<uint32_t> pfs = *stage_spvs[fs_idx];
        SmSpirvTaintPatchResult fs_res = sm_spirv_patch_fs_rt_taint(
            pfs, taint_img_lut_bda, taint_img_prov_bda, TAINT_IMG_LUT_CAP, TAINT_IMG_PROV_WORDS,
            taint_loc, want_out_rt ? taint_cur_out_rt_bda : 0ull);
        if (!fs_res.patched) { taint_gfx_pipes[key] = VK_NULL_HANDLE; return VK_NULL_HANDLE; }
        VkShaderModule nm_fs = VK_NULL_HANDLE;
        VkShaderModuleCreateInfo fs_smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, pfs.size() * 4u, pfs.data()};
        if (CreateShaderModule(dev, &fs_smci, nullptr, &nm_fs) != VK_SUCCESS || !nm_fs) {
            taint_gfx_pipes[key] = VK_NULL_HANDLE; return VK_NULL_HANDLE;
        }
        stages[fs_idx].module = nm_fs;
        taint_patched_mods.push_back(nm_fs);

        // Reconstruct exact original fixed-function pipeline state (100% identical to resolve_pipe)
        uint32_t vbc = c.u32(); std::vector<VkVertexInputBindingDescription> vbs(vbc);
        for (uint32_t i = 0; i < vbc; ++i) c.pod(vbs[i]);
        uint32_t vac = c.u32(); std::vector<VkVertexInputAttributeDescription> vas(vac);
        for (uint32_t i = 0; i < vac; ++i) c.pod(vas[i]);
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, vbc, vbc ? vbs.data() : nullptr, vac, vac ? vas.data() : nullptr};
        VkPipelineInputAssemblyStateCreateInfo ia{}; c.pod(ia); ia.pNext = nullptr;
        VkPipelineRasterizationStateCreateInfo rs{}; c.pod(rs); rs.pNext = nullptr;
        uint32_t hds = c.u32(); VkPipelineDepthStencilStateCreateInfo ds{};
        if (hds) { c.pod(ds); ds.pNext = nullptr; }
        uint32_t cbc = c.u32(); std::vector<VkPipelineColorBlendAttachmentState> cbs(cbc);
        for (uint32_t i = 0; i < cbc; ++i) c.pod(cbs[i]);
        float bconst[4] = {0,0,0,0}; c.pod(bconst);
        uint32_t lop_en = c.u32(), lop = c.u32();
        VkPipelineColorBlendStateCreateInfo cb_st{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, (VkBool32)lop_en, (VkLogicOp)lop, cbc, cbc ? cbs.data() : nullptr, {bconst[0], bconst[1], bconst[2], bconst[3]}};
        uint32_t has_svp = c.u32(); VkViewport svp{}; if (has_svp) c.pod(svp);
        uint32_t has_ssc = c.u32(); VkRect2D ssc{}; if (has_ssc) c.pod(ssc);
        uint32_t dsc = c.u32(); std::vector<VkDynamicState> dyns; dyns.reserve(dsc);
        for (uint32_t i = 0; i < dsc; ++i) {
            VkDynamicState ds_e{}; c.pod(ds_e);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
            if (ds_e == VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT) {
                if (has_eds3_samples) dyns.push_back(ds_e);
                continue;
            }
#endif
            dyns.push_back(ds_e);
        }
        VkPipelineDynamicStateCreateInfo dyn_st{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0,
            (uint32_t)dyns.size(), dyns.empty() ? nullptr : dyns.data()};
        VkPipelineViewportStateCreateInfo vp_st{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, has_svp ? &svp : nullptr, 1, has_ssc ? &ssc : nullptr};
        VkPipelineMultisampleStateCreateInfo ms_st{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
        VkSampleMask ms_mask = 0xFFFFFFFFu;
        VkPipelineTessellationStateCreateInfo tess_st{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
        bool has_tess = false;
        std::vector<VkVertexInputBindingDivisorDescriptionEXT> vdivs;
        VkPipelineVertexInputDivisorStateCreateInfoEXT vdiv_ci{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT};
        VkPipelineRasterizationDepthClipStateCreateInfoEXT dclip_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT};
        VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pvert_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT};
        VkPipelineViewportDepthClipControlCreateInfoEXT dcc_ci{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT};
        VkPipelineRasterizationLineStateCreateInfoEXT lstate_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT};
        VkPipelineRasterizationConservativeStateCreateInfoEXT crast_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT};
        VkDepthBiasRepresentationInfoEXT dbrep_ci{VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT};
        VkPipelineFragmentShadingRateStateCreateInfoKHR fsr_ci{VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR};
        bool has_fsr_ci = false;
        uint32_t has_dr = c.u32();
        VkPipelineRenderingCreateInfo dr{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        std::vector<VkFormat> dr_fmts;
        if (has_dr) {
            uint32_t dc = c.u32(); dr_fmts.resize(dc);
            for (uint32_t i = 0; i < dc; ++i) c.pod(dr_fmts[i]);
            dr.colorAttachmentCount = dc; dr.pColorAttachmentFormats = dc ? dr_fmts.data() : nullptr;
            dr.depthAttachmentFormat = (VkFormat)c.u32();
            dr.stencilAttachmentFormat = (VkFormat)c.u32();
        }
        if (rec.op == SMCL_OP_CREATE_GFX_PIPE_V2) {
            uint32_t em = c.u32();
            if (em & (1u << 0)) {
                c.pod(ms_st); ms_st.pNext = nullptr; ms_st.pSampleMask = nullptr;
                uint8_t hsm = c.u8(); ms_mask = c.u32();
                if (hsm) ms_st.pSampleMask = &ms_mask;
            }
            if (em & (1u << 1)) { tess_st.patchControlPoints = c.u32(); has_tess = (tess_st.patchControlPoints > 0); }
            if (em & (1u << 2)) {
                uint32_t vc = c.u32(); vdivs.resize(vc);
                for (uint32_t k = 0; k < vc; ++k) c.pod(vdivs[k]);
                if (vc && has_vdiv) {
                    vdiv_ci.vertexBindingDivisorCount = vc; vdiv_ci.pVertexBindingDivisors = vdivs.data();
                    vi.pNext = &vdiv_ci;
                }
            }
            auto link_rs = [&](void* s) {
                reinterpret_cast<VkBaseOutStructure*>(s)->pNext = const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(rs.pNext));
                rs.pNext = s;
            };
            if (em & (1u << 3)) { dclip_ci.depthClipEnable = (VkBool32)c.u32(); if (has_dclip) link_rs(&dclip_ci); }
            if (em & (1u << 4)) { pvert_ci.provokingVertexMode = (VkProvokingVertexModeEXT)c.u32(); if (has_pvert) link_rs(&pvert_ci); }
            if (em & (1u << 5)) { dcc_ci.negativeOneToOne = (VkBool32)c.u32(); if (has_dcc) vp_st.pNext = &dcc_ci; }
            if (em & (1u << 6)) {
                dr.viewMask = c.u32();
                uint32_t vpc = c.u32(), scc = c.u32();
                if (!has_svp) vp_st.viewportCount = vpc;
                if (!has_ssc) vp_st.scissorCount = scc;
            }
            if (em & (1u << 7)) {
                lstate_ci.lineRasterizationMode = (VkLineRasterizationModeEXT)c.u32();
                lstate_ci.stippledLineEnable = (VkBool32)c.u32();
                lstate_ci.lineStippleFactor = c.u32();
                lstate_ci.lineStipplePattern = (uint16_t)c.u32();
                if (has_line_rast) link_rs(&lstate_ci);
            }
            if (em & (1u << 8)) {
                crast_ci.conservativeRasterizationMode = (VkConservativeRasterizationModeEXT)c.u32();
                c.pod(crast_ci.extraPrimitiveOverestimationSize);
                if (has_cons_rast) link_rs(&crast_ci);
            }
            if (em & (1u << 9)) {
                fsr_ci.fragmentSize.width = c.u32();
                fsr_ci.fragmentSize.height = c.u32();
                fsr_ci.combinerOps[0] = (VkFragmentShadingRateCombinerOpKHR)c.u32();
                fsr_ci.combinerOps[1] = (VkFragmentShadingRateCombinerOpKHR)c.u32();
                if (has_fsr) has_fsr_ci = true;
            }
            if (em & (1u << 10)) {
                dbrep_ci.depthBiasRepresentation = (VkDepthBiasRepresentationEXT)c.u32();
                dbrep_ci.depthBiasExact = (VkBool32)c.u32();
                if (has_dbias_ctrl) link_rs(&dbrep_ci);
            }
        }
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        if (has_fsr && has_dr) gpci.flags |= VK_PIPELINE_CREATE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
        const void* gp_pnext = nullptr;
        auto link_gp = [&](void* s) {
            reinterpret_cast<VkBaseOutStructure*>(s)->pNext = reinterpret_cast<VkBaseOutStructure*>(const_cast<void*>(gp_pnext));
            gp_pnext = s;
        };
        if (has_dr) link_gp(&dr);
        if (has_fsr_ci) link_gp(&fsr_ci);
        gpci.pNext = gp_pnext;
        gpci.stageCount = stc; gpci.pStages = stc ? stages.data() : nullptr;
        gpci.pVertexInputState = is_mesh_pipe ? nullptr : &vi;
        gpci.pInputAssemblyState = is_mesh_pipe ? nullptr : &ia;
        gpci.pTessellationState = has_tess ? &tess_st : nullptr;
        gpci.pViewportState = &vp_st; gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms_st;
        gpci.pDepthStencilState = hds ? &ds : nullptr;
        gpci.pColorBlendState = &cb_st;
        gpci.pDynamicState = &dyn_st;
        gpci.layout = rec.pl;
        gpci.renderPass = has_dr ? VK_NULL_HANDLE : rec.rp;
        gpci.subpass = subp;
        VkPipeline tp = VK_NULL_HANDLE;
        VkResult r = gpci.layout ? CreateGraphicsPipelines(dev, pcache, 1, &gpci, nullptr, &tp) : VK_ERROR_UNKNOWN;
        if (r == VK_SUCCESS && tp) {
            taint_gfx_pipes[key] = tp;
            printf("[smrast_replay --tap] BDA Taint GFX pipe=0x%llx compiled (vs=%d[loc=%d,loads=%u] fs[reads=%u,writes=%u,out_rt=%d])\n",
                   (unsigned long long)pipe_id, (int)vs_res.patched, (int)taint_loc, vs_res.loads_hooked,
                   fs_res.loads_hooked, fs_res.stores_hooked, (int)want_out_rt);
            return tp;
        }
        fprintf(stderr, "[smrast_replay --tap] WARN: BDA Taint GFX pipe=0x%llx compile failed r=%d\n",
                (unsigned long long)pipe_id, (int)r);
        taint_gfx_pipes[key] = VK_NULL_HANDLE;
        return VK_NULL_HANDLE;
    }

    void tap_record_img_copy(VkCommandBuffer cb, uint32_t rp_idx, uint32_t att_idx, const char* tag,
                             uint64_t view_id, VkImageLayout cur_lay, bool is_depth, bool overwrite_gbuf_slot = false) {
        if (!view_id) return;
        auto vit = view_metas.find(view_id);
        if (vit == view_metas.end()) return;
        const ViewMeta& vm = vit->second;
        VkImage im = lookup(imgs, vm.img_id);
        auto imit = img_metas.find(vm.img_id);
        if (!im || imit == img_metas.end() || !imit->second.can_xfer_src || imit->second.samples > 1u) return;
        uint32_t w = std::max(1u, imit->second.w >> vm.base_mip);
        uint32_t h = std::max(1u, imit->second.h >> vm.base_mip);
        VkFormat fmt = (vm.fmt != VK_FORMAT_UNDEFINED) ? vm.fmt : imit->second.fmt;
        uint32_t bpp = sm_replay_tap_format_bpp((uint32_t)fmt, is_depth);
        uint64_t bytes = (uint64_t)w * (uint64_t)h * (uint64_t)bpp;

        // When auto-exporting multi-bucket DX12 GBuffers, reuse the existing staging slot per att_idx
        // so the GPU overwrites in-place (constant ~45 MB footprint, always holds the final composite GBuffer).
        size_t reuse_idx = SIZE_MAX;
        uint64_t off = (tap_frame.staging_cursor + 255ull) & ~255ull;
        if (overwrite_gbuf_slot) {
            auto sit = tap_frame.gbuf_copy_slot.find(att_idx);
            if (sit != tap_frame.gbuf_copy_slot.end() && sit->second < tap_frame.copies.size()) {
                const auto& prev = tap_frame.copies[sit->second];
                if (prev.bytes >= bytes && prev.w == w && prev.h == h) {
                    reuse_idx = sit->second;
                    off = prev.staging_off;
                }
            }
        }
        if (reuse_idx == SIZE_MAX) {
            if (!ensure_tap_staging(off + bytes) || off + bytes > tap_staging_cap) return;
        }

        VkImageAspectFlags bar_asp = tap_full_aspect(fmt, is_depth);
        VkImageAspectFlags cpy_asp = is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        VkImageLayout eff_lay = (cur_lay != VK_IMAGE_LAYOUT_UNDEFINED) ? cur_lay
            : (is_depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        if (eff_lay != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                eff_lay, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im,
                {bar_asp, vm.base_mip, 1u, vm.base_layer, 1u}};
            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &b1);
        }
        VkBufferImageCopy reg{};
        reg.bufferOffset = off;
        reg.imageSubresource = {cpy_asp, vm.base_mip, vm.base_layer, 1u};
        reg.imageExtent = {w, h, 1u};
        CmdCopyImageToBuffer(cb, im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, tap_staging_buf, 1, &reg);
        if (eff_lay != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            VkImageMemoryBarrier b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, eff_lay,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im,
                {bar_asp, vm.base_mip, 1u, vm.base_layer, 1u}};
            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &b2);
        }
        TapCopyRec cr{};
        cr.rp_idx = rp_idx;
        cr.att_idx = att_idx;
        cr.tag = tag;
        cr.w = w; cr.h = h;
        cr.fmt = fmt; cr.bpp = bpp;
        cr.staging_off = off; cr.bytes = bytes;
        if (reuse_idx != SIZE_MAX) {
            tap_frame.copies[reuse_idx] = std::move(cr);
            if (is_depth) tap_frame.id_depth_copy_idx = reuse_idx;
        } else {
            size_t new_idx = tap_frame.copies.size();
            if (is_depth) tap_frame.id_depth_copy_idx = new_idx;
            if (overwrite_gbuf_slot) tap_frame.gbuf_copy_slot[att_idx] = new_idx;
            tap_frame.copies.push_back(std::move(cr));
            tap_frame.staging_cursor = off + bytes;
        }
    }

    void tap_snapshot_ds_before_mutate(uint64_t dsid) {
        if (!tap_cfg.asset_mrt_enabled || !tap_frame.active || dsid == 0ull) return;
        auto rit = tap_frame.ds_ref_draws.find(dsid);
        if (rit == tap_frame.ds_ref_draws.end() || rit->second.empty()) return;
        const uint64_t snap_id = 0x8000000000000000ull | (++tap_frame.ds_snap_seq);
        auto dit = ds_img_views.find(dsid);
        if (dit != ds_img_views.end()) tap_frame.ds_snaps[snap_id] = dit->second;
        for (const auto& pr : rit->second) {
            if (pr.first < tap_frame.draws.size() && pr.second < 4u) {
                tap_frame.draws[pr.first].bound_ds[pr.second] = snap_id;
            }
        }
        tap_frame.ds_ref_draws.erase(rit);
    }

    void tap_copy_depth_for_id(VkCommandBuffer cb, uint32_t rp_idx, uint32_t draw_count, uint32_t color_count,
                               bool is_dynamic, uint64_t dep_view_id, VkImageLayout dep_lay) {
        if (!dep_view_id || !CmdCopyImage) return;
        auto vit = view_metas.find(dep_view_id);
        if (vit == view_metas.end()) return;
        const ViewMeta& vm = vit->second;
        VkImage src_im = lookup(imgs, vm.img_id);
        auto imit = img_metas.find(vm.img_id);
        if (!src_im || imit == img_metas.end() || !imit->second.can_xfer_src || imit->second.samples > 1u) return;
        uint32_t w = std::max(1u, imit->second.w >> vm.base_mip);
        uint32_t h = std::max(1u, imit->second.h >> vm.base_mip);
        VkFormat fmt = imit->second.fmt;
        if (!ensure_tap_id_targets(w, h, fmt, !is_dynamic)) return;

        VkImageAspectFlags asp = tap_full_aspect(fmt, true);
        VkImageLayout eff_lay = (dep_lay != VK_IMAGE_LAYOUT_UNDEFINED) ? dep_lay : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        VkImageMemoryBarrier pre[2]{};
        uint32_t pre_cnt = 0;
        if (eff_lay != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            pre[pre_cnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                eff_lay, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, src_im,
                {asp, vm.base_mip, 1u, vm.base_layer, 1u}};
        }
        pre[pre_cnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            0, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, tap_id_depth_img,
            {asp, 0u, 1u, 0u, 1u}};
        CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           0, 0, nullptr, 0, nullptr, pre_cnt, pre);

        VkImageCopy ic{};
        ic.srcSubresource = {asp, vm.base_mip, vm.base_layer, 1u};
        ic.dstSubresource = {asp, 0u, 0u, 1u};
        ic.extent = {w, h, 1u};
        CmdCopyImage(cb, src_im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, tap_id_depth_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);

        VkImageMemoryBarrier post[2]{};
        uint32_t post_cnt = 0;
        if (eff_lay != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            post[post_cnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, eff_lay,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, src_im,
                {asp, vm.base_mip, 1u, vm.base_layer, 1u}};
        }
        post[post_cnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, tap_id_depth_img,
            {asp, 0u, 1u, 0u, 1u}};
        CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                           0, 0, nullptr, 0, nullptr, post_cnt, post);

        tap_frame.id_target_rp = rp_idx;
        if (draw_count > tap_frame.id_target_draws) tap_frame.id_target_draws = draw_count;
        if (color_count > tap_frame.id_target_max_cc) tap_frame.id_target_max_cc = color_count;
        tap_frame.id_target_dep_img_id = vm.img_id;
        tap_frame.id_target_is_dynamic = is_dynamic;
        tap_frame.id_target_w = w;
        tap_frame.id_target_h = h;
        tap_frame.id_target_depth_fmt = fmt;
    }

    void tap_on_rp_end(VkCommandBuffer cb) {
        if (!tap_frame.active || tap_frame.pass_mode != TapPassMode::NORMAL || !tap_frame.in_rp) return;
        if (tap_frame.cur_rp_idx >= tap_frame.rps.size()) return;
        const SmReplayTapRpLog& rp = tap_frame.rps[tap_frame.cur_rp_idx];
        const bool is_gbuf = sm_replay_tap_is_gbuf_candidate(rp, tap_cfg);
        const bool is_preui = (!tap_frame.preui_captured && sm_replay_tap_is_preui_candidate(rp, tap_cfg));

        // Track the primary GBuffer depth target (preferring higher resolution & MRT count) and update
        // tap_id_depth_img after EVERY opaque geometry bucket sharing that same depth image so ID-Pass
        // sees the complete final visible depth of all buckets (static world + characters + foliage + hair).
        const bool same_primary_depth = (tap_frame.id_target_dep_img_id != 0 &&
                                         rp.dep_img_id == tap_frame.id_target_dep_img_id &&
                                         rp.width == tap_frame.id_target_w && rp.height == tap_frame.id_target_h);
        const bool is_better_gbuf = (is_gbuf && (tap_frame.id_target_rp == UINT32_MAX ||
                                                 (tap_cfg.gbuf_rp < 0 &&
                                                  ((uint64_t)rp.width * rp.height > (uint64_t)tap_frame.id_target_w * tap_frame.id_target_h ||
                                                   ((uint64_t)rp.width * rp.height == (uint64_t)tap_frame.id_target_w * tap_frame.id_target_h &&
                                                    rp.color_count > tap_frame.id_target_max_cc)))));
        // In auto mode, only export the primary GBuffer MRT set (highest color_count on primary depth),
        // overwriting staging slots in-place across consecutive buckets so we dump the final complete GBuffer.
        const bool is_same_gbuf_bucket = (is_gbuf && same_primary_depth &&
                                          (rp.any_depth_write || rp.color_count >= tap_frame.id_target_max_cc));
        const bool need_7mrt_id_depth = (tap_cfg.asset_mrt_enabled && tap_frame.inline_7mrt_rps.count(rp.rp_idx) != 0);
        const bool need_id_pass_depth = ((!tap_cfg.asset_mrt_enabled && (tap_cfg.id_pass_enabled || tap_cfg.auto_roi_enabled)) || need_7mrt_id_depth);
        if (need_id_pass_depth && tap_frame.cur_dep_view != 0 &&
            (is_better_gbuf || is_same_gbuf_bucket || need_7mrt_id_depth)) {
            tap_copy_depth_for_id(cb, rp.rp_idx, rp.draw_count, rp.color_count, rp.is_dynamic,
                                  tap_frame.cur_dep_view, tap_frame.cur_dep_layout);
        } else if (is_better_gbuf && rp.dep_img_id != 0) {
            tap_frame.id_target_rp = rp.rp_idx;
            tap_frame.id_target_dep_img_id = rp.dep_img_id;
            tap_frame.id_target_w = rp.width;
            tap_frame.id_target_h = rp.height;
            if (rp.color_count > tap_frame.id_target_max_cc) tap_frame.id_target_max_cc = rp.color_count;
        }
        const bool primary_gbuf_mrt = (tap_cfg.gbuf_rp >= 0) ? is_gbuf
            : (is_gbuf && (tap_frame.id_target_dep_img_id == 0 ||
                           (rp.dep_img_id == tap_frame.id_target_dep_img_id &&
                            (rp.color_count >= tap_frame.id_target_max_cc || rp.color_count >= 4u))));
        const bool need_gbuf_copy = (tap_cfg.gbuf_enabled && primary_gbuf_mrt);
        const bool need_roi_depth_only = (!need_gbuf_copy && tap_cfg.auto_roi_enabled && (is_better_gbuf || is_same_gbuf_bucket));
        if (need_gbuf_copy) {
            if (tap_frame.id_target_dep_img_id == 0) {
                tap_frame.id_target_dep_img_id = rp.dep_img_id;
                tap_frame.id_target_w = rp.width;
                tap_frame.id_target_h = rp.height;
                tap_frame.id_target_max_cc = rp.color_count;
            } else if (rp.dep_img_id == tap_frame.id_target_dep_img_id && rp.color_count > tap_frame.id_target_max_cc) {
                tap_frame.id_target_max_cc = rp.color_count;
            }
            const bool reuse = (tap_cfg.gbuf_rp < 0);
            for (uint32_t i = 0; i < tap_frame.cur_col_cnt && i < SM_REPLAY_TAP_MAX_MRT; ++i) {
                char tag[32];
                snprintf(tag, sizeof(tag), "gbuf_col%u", i);
                tap_record_img_copy(cb, rp.rp_idx, i, tag, tap_frame.cur_col_views[i], tap_frame.cur_col_layouts[i], false, reuse);
            }
            if (tap_frame.cur_dep_view) {
                tap_record_img_copy(cb, rp.rp_idx, SM_REPLAY_TAP_ATT_DEPTH, "gbuf_depth", tap_frame.cur_dep_view, tap_frame.cur_dep_layout, true, reuse);
            }
        } else if (need_roi_depth_only && tap_frame.cur_dep_view) {
            tap_record_img_copy(cb, rp.rp_idx, SM_REPLAY_TAP_ATT_DEPTH, "gbuf_depth", tap_frame.cur_dep_view, tap_frame.cur_dep_layout, true, true);
        }
        // In auto Pre-UI mode, only capture full-res post-GBuffer 2D passes (overwrite in-place until first blended UI pass)
        if (is_preui && tap_frame.cur_col_cnt > 0 && tap_frame.cur_col_views[0]) {
            bool ok_preui = (tap_cfg.preui_rp >= 0) ||
                            (rp.width >= 1280u && rp.height >= 720u &&
                             (tap_frame.id_target_rp == UINT32_MAX || rp.rp_idx > tap_frame.id_target_rp));
            if (ok_preui) {
                tap_record_img_copy(cb, rp.rp_idx, SM_REPLAY_TAP_ATT_PREUI, "preui",
                                    tap_frame.cur_col_views[0], tap_frame.cur_col_layouts[0], false, (tap_cfg.preui_rp < 0));
                if (tap_cfg.preui_rp >= 0 || rp.any_blend) tap_frame.preui_captured = true;
            }
        }
    }

    bool record_cb_blob_into(VkCommandBuffer cb, const std::vector<uint8_t>& bin, bool do_preamble) {
        auto rt0 = std::chrono::steady_clock::now();
        Cursor c{bin.data(), bin.size(), 0, true};
        uint32_t n = c.u32();
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        BeginCommandBuffer(cb, &bi);
        if (do_preamble && !in_suspended_rp) emit_pending_preamble(cb);
        VkBuffer last_vb[16]{};
        VkDeviceSize last_vb_off[16]{};
        bool ended_suspended = false;
        bool active_cr = false;
        bool has_gfx_pipe = false, has_comp_pipe = false;
        VkConditionalRenderingBeginInfoEXT cur_cr{VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT};
        // Exact single-CB inline shadow-ID state for 7-MRT BasePasses (nc==7, maxColorAttachments==8):
        // Re-emits ONLY the just-ended 7-MRT RP into tap_asset_draw_view immediately after CmdEndRendering,
        // while 100% of dynamic ring/uniform/indirect/descriptor buffers are guaranteed live by Vulkan spec!
        SmSecCmd last_gfx_ds_cmds[4]{};
        bool     has_last_gfx_ds[4]{false, false, false, false};
        SmSecCmd last_ib_cmd{}; bool has_last_ib_cmd = false;
        SmSecCmd last_vp_cmd{}; bool has_last_vp_cmd = false;
        SmSecCmd last_sc_cmd{}; bool has_last_sc_cmd = false;
        float    last_bconst[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool     has_last_bconst = false;
        bool     rp7_rec = false;
        uint64_t rp7_init_pipe = 0ull;
        SmSecCmd rp7_init_ds[4]{}; bool rp7_init_has_ds[4]{false, false, false, false};
        VkBuffer rp7_init_vb[16]{}; VkDeviceSize rp7_init_vbo[16]{};
        SmSecCmd rp7_init_ib{}; bool rp7_init_has_ib = false;
        SmSecCmd rp7_init_vp{}; bool rp7_init_has_vp = false;
        SmSecCmd rp7_init_sc{}; bool rp7_init_has_sc = false;
        VkRenderingInfo           rp7_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        VkRenderingAttachmentInfo rp7_dep{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        VkRenderingAttachmentInfo rp7_stn{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        bool     rp7_has_dep = false, rp7_has_stn = false;
        VkFormat rp7_dep_fmt = VK_FORMAT_UNDEFINED;
        std::vector<SmSecCmd> rp7_cmds;
        std::vector<uint32_t> rp7_dids;

        const bool tap_on = tap_frame.active;
        const bool tap_norm = (tap_on && tap_frame.pass_mode == TapPassMode::NORMAL);
        const bool tap_id = (tap_on && tap_frame.pass_mode == TapPassMode::ID_PASS);
        const bool tap_hide = (tap_on && tap_frame.pass_mode == TapPassMode::HIDE);
        const bool tap_hide_cont = tap_cfg.hide_continuous && !tap_id;
        // Saved dynamic rendering info for mid-pass Pre-UI capture (--tap-preui fs:<HEX>)
        VkRenderingInfo saved_ri{};
        std::vector<VkRenderingAttachmentInfo> saved_cols;
        VkRenderingAttachmentInfo saved_dep{}, saved_stn{};
        bool saved_has_dep = false, saved_has_stn = false;
        auto tap_before_draw = [&](uint8_t idx_kind, uint32_t cnt, uint32_t inst,
                                   uint32_t first_elem, int32_t vtx_off,
                                   uint64_t ind_buf_id, uint64_t ind_off,
                                   uint32_t ind_stride = 20u, uint8_t ind_is_indexed = 1u) -> bool {
            if (__builtin_expect(!tap_on && !tap_hide_cont, 1)) return true;
            if (!tap_on && tap_hide_cont) {
                SmReplayTapDrawMeta dm{};
                dm.pipe_id = tap_frame.cur_gfx_pipe_id;
                if (!tap_cfg.skip_fs.empty() || !tap_cfg.skip_vs.empty()) {
                    auto pmit = pipe_metas.find(dm.pipe_id);
                    if (pmit != pipe_metas.end()) { dm.vs_hash = pmit->second.vs_hash; dm.fs_hash = pmit->second.fs_hash; }
                }
                dm.indexed = idx_kind;
                if (tap_frame.cur_vb0_id && !tap_cfg.skip_vb0.empty()) {
                    uint64_t vb_sig = tap_frame.cur_vb0_off;
                    if (idx_kind == 1u) vb_sig ^= ((uint64_t)(uint32_t)vtx_off << 20);
                    else if (idx_kind == 0u) vb_sig ^= ((uint64_t)first_elem << 20);
                    dm.vb0_key = sm_replay_tap_buf_key(tap_frame.cur_vb0_id, vb_sig);
                }
                if (tap_frame.cur_ib_id && idx_kind == 1u) {
                    if (!tap_cfg.skip_ib.empty()) {
                        dm.ib_key = sm_replay_tap_buf_key(tap_frame.cur_ib_id, tap_frame.cur_ib_off ^ ((uint64_t)first_elem << 16) ^ ((uint64_t)cnt << 40));
                    }
                    if (!tap_cfg.skip_asset_ids.empty()) {
                        IbSliceTag itag = resolve_ib_slice_asset(tap_frame.cur_ib_id, tap_frame.cur_ib_off, first_elem, cnt, tap_frame.cur_ib_type);
                        dm.ib_slice_hash = itag.hash;
                        dm.asset_id = itag.asset_id;
                    }
                }
                if (ind_buf_id) dm.ind_key = sm_replay_tap_buf_key(ind_buf_id, ind_off);
                if (sm_replay_tap_should_skip_draw(dm, tap_cfg, nullptr, nullptr, nullptr, nullptr)) {
                    tap_frame.hide_skipped_draws++;
                    return false;
                }
                return true;
            }
            const uint32_t did = tap_frame.next_draw_id++;
            if (tap_id) {
                if (!tap_frame.in_rp || tap_frame.id_target_rps.count(tap_frame.cur_rp_idx) == 0 || !has_gfx_pipe) return false;
                if (CmdSetBlendConstants) {
                    float bc[4];
                    sm_replay_tap_encode_draw_id_rgba(did, bc);
                    CmdSetBlendConstants(cb, bc);
                }
                tap_frame.id_draws_exec++;
                return true;
            }
            SmReplayTapDrawMeta dm{};
            dm.draw_id = did;
            dm.rp_idx = tap_frame.in_rp ? tap_frame.cur_rp_idx : UINT32_MAX;
            dm.pipe_id = tap_frame.cur_gfx_pipe_id;
            PipeMeta pm{};
            auto pmit = pipe_metas.find(dm.pipe_id);
            if (pmit != pipe_metas.end()) pm = pmit->second;
            dm.vs_hash = pm.vs_hash;
            dm.fs_hash = pm.fs_hash;
            dm.cnt = cnt;
            dm.inst = inst;
            dm.indexed = idx_kind;
            // Incorporate vertexOffset/firstVertex into vb0_key and firstIndex into ib_key so
            // shared DX12 mega-buffers never collide across unrelated meshes during shadow propagation!
            if (tap_frame.cur_vb0_id) {
                uint64_t vb_sig = tap_frame.cur_vb0_off;
                if (idx_kind == 1u) vb_sig ^= ((uint64_t)(uint32_t)vtx_off << 20);
                else if (idx_kind == 0u) vb_sig ^= ((uint64_t)first_elem << 20);
                dm.vb0_key = sm_replay_tap_buf_key(tap_frame.cur_vb0_id, vb_sig);
            }
            if (tap_frame.cur_ib_id && idx_kind == 1u) {
                dm.ib_key = sm_replay_tap_buf_key(tap_frame.cur_ib_id, tap_frame.cur_ib_off ^ ((uint64_t)first_elem << 16) ^ ((uint64_t)cnt << 40));
                if (asset_tag_active) {
                    IbSliceTag itag = resolve_ib_slice_asset(tap_frame.cur_ib_id, tap_frame.cur_ib_off, first_elem, cnt, tap_frame.cur_ib_type);
                    dm.ib_slice_hash = itag.hash;
                    dm.asset_id = itag.asset_id;
                    if (itag.asset_id != 0u) {
                        if (const SmAssetEntry* ae = asset_index.get(itag.asset_id)) dm.asset_group_hash = ae->group_hash;
                    }
                }
            }
            if (ind_buf_id) {
                dm.ind_key = sm_replay_tap_buf_key(ind_buf_id, ind_off);
            }
            if (tap_frame.cur_pc_len > 0u) {
                uint64_t pch = 14695981039346656037ull;
                for (uint32_t k = 0; k < tap_frame.cur_pc_len; ++k) {
                    pch ^= static_cast<uint64_t>(tap_frame.cur_pc[k]);
                    pch *= 1099511628211ull;
                }
                dm.pc_hash = pch;
            }
            for (int s = 0; s < 4; ++s) {
                dm.bound_ds[s] = tap_frame.cur_bound_ds[s];
                if (tap_cfg.asset_mrt_enabled && dm.bound_ds[s] != 0ull && (dm.bound_ds[s] & 0x8000000000000000ull) == 0ull) {
                    tap_frame.ds_ref_draws[dm.bound_ds[s]].push_back({static_cast<uint32_t>(tap_frame.draws.size()), static_cast<uint8_t>(s)});
                }
            }
            if (tap_hide || tap_hide_cont) {
                if (sm_replay_tap_should_skip_draw(dm, tap_cfg, &tap_frame.auto_skip_draws,
                                                   &tap_frame.auto_skip_vb0, &tap_frame.auto_skip_ib,
                                                   &tap_frame.auto_skip_ind)) {
                    tap_frame.hide_skipped_draws++;
                    return false;
                }
                if (tap_hide) return true;
            }
            // NORMAL pass: mid-pass Pre-UI hook (before first UI FS draw inside dynamic RP)
            if (tap_norm && tap_cfg.preui_enabled && tap_cfg.preui_first_fs != 0 &&
                !tap_frame.preui_captured && tap_frame.in_rp && tap_frame.cur_rp_is_dynamic &&
                !tap_frame.cur_rp_suspended && dm.fs_hash == tap_cfg.preui_first_fs &&
                tap_frame.cur_col_cnt > 0 && tap_frame.cur_col_views[0] && CmdEndRendering && CmdBeginRendering) {
                CmdEndRendering(cb);
                tap_record_img_copy(cb, tap_frame.cur_rp_idx, SM_REPLAY_TAP_ATT_PREUI, "preui",
                                    tap_frame.cur_col_views[0], tap_frame.cur_col_layouts[0], false);
                tap_frame.preui_captured = true;
                VkRenderingInfo r_res = saved_ri;
                r_res.flags &= ~(VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT);
                for (auto& ca : saved_cols) ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                r_res.pColorAttachments = saved_cols.empty() ? nullptr : saved_cols.data();
                if (saved_has_dep) { saved_dep.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD; r_res.pDepthAttachment = &saved_dep; }
                if (saved_has_stn) { saved_stn.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD; r_res.pStencilAttachment = &saved_stn; }
                CmdBeginRendering(cb, &r_res);
            }
            if (tap_norm) {
                if (tap_frame.cur_rp_inline_id) {
                    if (CmdSetBlendConstants) {
                        float bc[4];
                        sm_replay_tap_encode_draw_id_rgba(did, bc);
                        CmdSetBlendConstants(cb, bc);
                    }
                    tap_frame.inline_id_draws++;
                } else if (__builtin_expect(taint_ready && tap_frame.in_rp && !tap_frame.cur_rp_any_sw &&
                                            has_gfx_pipe && tap_frame.cur_gfx_pipe_id != 0ull &&
                                            (!taint_dirty_gpu_bufs.empty() || !taint_dirty_imgs.empty()), 0)) {
                    const TaintPipeReflect& gtr = taint_get_gfx_reflect(tap_frame.cur_gfx_pipe_id);
                    const bool rb = gtr.vs_ref.has_ssbo_loads &&
                                    taint_refs_touch_buf(gtr.vs_ref.refs, tap_frame.cur_bound_ds, false, true);
                    const bool rimg = gtr.fs_ref.has_img_reads &&
                                      taint_refs_touch_dirty_img(gtr.fs_ref.refs, tap_frame.cur_bound_ds);
                    if (rb || rimg) {
                        if (gtr.fs_ref.has_img_writes) {
                            taint_ensure_ref_write_imgs_dirty(gtr.fs_ref.refs, tap_frame.cur_bound_ds);
                        }
                        const bool want_out_rt = (tap_frame.cur_rp_out_slice.base_word != 0u);
                        VkPipeline tp = get_or_create_taint_gfx_pipe(tap_frame.cur_gfx_pipe_id, rb, want_out_rt);
                        if (tp) {
                            CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, tp);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
                            if (CmdSetRasterizationSamplesEXT && has_eds3_samples) {
                                auto sit = pipe_dyn_samples.find(tap_frame.cur_gfx_pipe_id);
                                if (sit != pipe_dyn_samples.end()) CmdSetRasterizationSamplesEXT(cb, sit->second);
                            }
#endif
                            tap_frame.cur_rp_tainted = true;
                            tap_frame.cur_gfx_pipe_tainted = true;
                            if (want_out_rt) {
                                const uint32_t end_w = tap_frame.cur_rp_out_slice.base_word +
                                                       tap_frame.cur_rp_out_slice.w * tap_frame.cur_rp_out_slice.h;
                                if (end_w > taint_prev_max_img_word) taint_prev_max_img_word = end_w;
                                for (uint32_t k = 0u; k < tap_frame.cur_rp_out_img_cnt; ++k) {
                                    const uint64_t ci = tap_frame.cur_rp_out_imgs[k];
                                    if (ci) {
                                        taint_assign_img_slice(ci, tap_frame.cur_rp_out_slice);
                                        taint_dirty_imgs.insert(ci);
                                    }
                                }
                            }
                        }
                    } else if (tap_frame.cur_gfx_pipe_tainted) {
                        VkPipeline orig_p = resolve_pipe(tap_frame.cur_gfx_pipe_id);
                        if (orig_p) CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, orig_p);
                        tap_frame.cur_gfx_pipe_tainted = false;
                    }
                }
                const uint32_t draw_vec_idx = static_cast<uint32_t>(tap_frame.draws.size());
                tap_frame.draws.push_back(dm);
                if (tap_frame.cur_rp_inline_id && tap_frame.cur_rp_orig_nc == 7u) tap_frame.draws[draw_vec_idx].is_7mrt = true;
                if (rp7_rec) rp7_dids.push_back(dm.draw_id);
                if (tap_frame.cur_rp_inline_id && asset_tag_active && tap_frame.cur_ib_id != 0ull) {
                    if (idx_kind == 2u && ind_is_indexed != 0u && ind_buf_id != 0ull && cnt == 1u) {
                        tap_frame.cur_rp_ind_ib_draws.push_back({
                            draw_vec_idx, tap_frame.cur_ib_id, tap_frame.cur_ib_off, tap_frame.cur_ib_type,
                            ind_buf_id, ind_off, 0ull
                        });
                    } else if (idx_kind == 1u && dm.ib_slice_hash == 0ull && cnt >= 3u) {
                        const uint32_t tbit = (tap_frame.cur_ib_type == 1u) ? 1u : 0u;
                        const uint64_t boff = tap_frame.cur_ib_off + (uint64_t)first_elem * (tbit ? 4ull : 2ull);
                        tap_frame.direct_gpu_ib_draws.push_back({draw_vec_idx, tap_frame.cur_ib_id, boff, cnt, tbit});
                    }
                }
                if (idx_kind == 2u && ind_buf_id != 0ull && tap_cfg.id_pass_enabled) {
                    tap_frame.ind_reads.push_back({draw_vec_idx, ind_buf_id, ind_off, ind_stride ? ind_stride : 20u, cnt, ind_is_indexed});
                }
                if (tap_frame.in_rp && tap_frame.cur_rp_idx < tap_frame.rps.size()) {
                    auto& rl = tap_frame.rps[tap_frame.cur_rp_idx];
                    rl.draw_count++;
                    if (idx_kind == 3u || pm.is_mesh) rl.mesh_draw_count++;
                    rl.vert_count += (uint64_t)cnt * (uint64_t)(inst ? inst : 1u);
                    if (pm.blend0) rl.any_blend = true;
                    if (pm.depth_write) rl.any_depth_write = true;
                    if (rl.first_vs == 0 && pm.vs_hash != 0) rl.first_vs = pm.vs_hash;
                    if (rl.first_fs == 0 && pm.fs_hash != 0) rl.first_fs = pm.fs_hash;
                    if (pm.vs_hash != 0) rl.last_vs = pm.vs_hash;
                    if (pm.fs_hash != 0) {
                        rl.last_fs = pm.fs_hash;
                        if (rl.uniq_fs.size() < 64u &&
                            std::find(rl.uniq_fs.begin(), rl.uniq_fs.end(), pm.fs_hash) == rl.uniq_fs.end()) {
                            rl.uniq_fs.push_back(pm.fs_hash);
                        }
                    }
                }
            }
            return true;
        };
        SmSecCmd& cmd = scratch_cmd;
        for (uint32_t idx = 0; idx < n && c.ok; ++idx) {
            cmd.type = (SmSecCmd::Type)c.u8();
            if (!c.pod(cmd.u) || !c.pod(cmd.i) || !c.pod(cmd.f) || !c.pod(cmd.h) || !c.pod(cmd.off)) break;
            uint32_t blen = c.u32();
            if (blen) {
                const uint8_t* bp = c.bytes(blen);
                if (!bp) break;
                cmd.blob.resize(blen);
                std::memcpy(cmd.blob.data(), bp, blen);
            } else {
                cmd.blob.clear();
            }
            uint32_t dcnt = c.u32();
            if (dcnt) {
                const uint8_t* dp_b = c.bytes(dcnt * 4);
                if (!dp_b) break;
                cmd.dyn_offs.resize(dcnt);
                std::memcpy(cmd.dyn_offs.data(), dp_b, dcnt * 4);
            } else {
                cmd.dyn_offs.clear();
            }
            if (__builtin_expect(tap_id, 0)) {
                // Early-out once all target GBuffer RPs have finished!
                if (!tap_frame.in_rp && tap_frame.next_rp_idx > tap_frame.id_max_rp) break;
                // Keep compute dispatches, buffer copies/fills/updates, and barriers so GPU-driven
                // indirect draw buffers, culling counts, and GPU skinning are 100% regenerated!
                // Skip image clears/copies/blits, ray-tracing, queries, and depth/blend state overrides.
                switch (cmd.type) {
                    case SmSecCmd::COPY_BUF_TO_IMG: case SmSecCmd::COPY_IMG_TO_BUF:
                    case SmSecCmd::CLEAR_ATT: case SmSecCmd::CLR_COL: case SmSecCmd::CLR_DEP:
                    case SmSecCmd::BLIT_IMG: case SmSecCmd::COPY_IMG: case SmSecCmd::RESOLVE_IMG:
                    case SmSecCmd::RESET_QPOOL: case SmSecCmd::BEGIN_Q: case SmSecCmd::END_Q:
                    case SmSecCmd::BEGIN_Q_IDX: case SmSecCmd::END_Q_IDX: case SmSecCmd::COPY_QPOOL_RES:
                    case SmSecCmd::WRITE_TS: case SmSecCmd::WRITE_TS2:
                    case SmSecCmd::BUILD_AS: case SmSecCmd::BUILD_AS_IND: case SmSecCmd::COPY_AS:
                    case SmSecCmd::WRITE_AS_PROPS: case SmSecCmd::TRACE_RAYS: case SmSecCmd::TRACE_RAYS_IND:
                    case SmSecCmd::TRACE_RAYS_IND2: case SmSecCmd::SET_RT_STACK_SIZE: case SmSecCmd::BUILD_MICROMAP:
                    case SmSecCmd::SET_DTEST: case SmSecCmd::SET_DWRITE: case SmSecCmd::SET_DOP:
                    case SmSecCmd::SET_DB_EN: case SmSecCmd::SET_STEST: case SmSecCmd::SET_SOP:
                    case SmSecCmd::SET_SREF: case SmSecCmd::SET_SCMASK: case SmSecCmd::SET_SWMASK:
                    case SmSecCmd::SET_RDISC: case SmSecCmd::SET_BCONST: case SmSecCmd::SET_CWE:
                    case SmSecCmd::SET_VRS: case SmSecCmd::SET_SAMPLE_LOCS:
                    case SmSecCmd::SET_RAST_SAMPLES: case SmSecCmd::SET_REND_ATT_LOCS: case SmSecCmd::SET_REND_IN_ATT_IDXS:
                        continue;
                    default: break;
                }
            }
            if (__builtin_expect(tap_norm && tap_cfg.asset_mrt_enabled, 0)) {
                if (cmd.type == SmSecCmd::BIND_DS && (VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_GRAPHICS) {
                    const uint32_t fs = cmd.u[1], cnt = cmd.u[2];
                    if (fs < 4u) {
                        last_gfx_ds_cmds[fs] = cmd;
                        has_last_gfx_ds[fs] = true;
                        for (uint32_t k = 1u; k < cnt && fs + k < 4u; ++k) has_last_gfx_ds[fs + k] = false;
                    }
                } else if (cmd.type == SmSecCmd::BIND_IB) {
                    last_ib_cmd = cmd; has_last_ib_cmd = true;
                } else if (cmd.type == SmSecCmd::SET_VP) {
                    last_vp_cmd = cmd; has_last_vp_cmd = true;
                } else if (cmd.type == SmSecCmd::SET_SC) {
                    last_sc_cmd = cmd; has_last_sc_cmd = true;
                } else if (cmd.type == SmSecCmd::SET_BCONST) {
                    std::memcpy(last_bconst, cmd.f, 16); has_last_bconst = true;
                }
                if (rp7_rec) {
                    switch (cmd.type) {
                        case SmSecCmd::BIND_PIPE:
                            if ((VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_GRAPHICS) rp7_cmds.push_back(cmd);
                            break;
                        case SmSecCmd::BIND_DS:
                            if ((VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_GRAPHICS) rp7_cmds.push_back(cmd);
                            break;
                        case SmSecCmd::PUSH_CONST:
                        case SmSecCmd::SET_VP: case SmSecCmd::SET_SC:
                        case SmSecCmd::SET_CULL: case SmSecCmd::SET_FF: case SmSecCmd::SET_TOPO:
                        case SmSecCmd::SET_DBIAS_EN: case SmSecCmd::SET_DBIAS: case SmSecCmd::SET_DBIAS2:
                        case SmSecCmd::SET_PREST: case SmSecCmd::SET_LW: case SmSecCmd::SET_LSTIP:
                        case SmSecCmd::BIND_VB: case SmSecCmd::BIND_VB2_STRIDE: case SmSecCmd::BIND_IB:
                        case SmSecCmd::BEGIN_COND_REND: case SmSecCmd::END_COND_REND:
                        case SmSecCmd::DRAW: case SmSecCmd::DRAW_IDX:
                        case SmSecCmd::DRAW_IND: case SmSecCmd::DRAW_IDX_IND:
                        case SmSecCmd::DRAW_IND_CNT: case SmSecCmd::DRAW_IDX_IND_CNT:
                        case SmSecCmd::DRAW_MESH_TASKS: case SmSecCmd::DRAW_MESH_TASKS_IND:
                        case SmSecCmd::DRAW_MESH_TASKS_IND_CNT:
                            rp7_cmds.push_back(cmd);
                            break;
                        default: break;
                    }
                }
            }
            switch (cmd.type) {
                case SmSecCmd::BIND_PIPE: {
                    if (__builtin_expect(tap_id, 0)) {
                        if ((VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_GRAPHICS) {
                            tap_frame.cur_gfx_pipe_id = cmd.h[0];
                            if (tap_frame.in_rp && tap_frame.id_target_rps.count(tap_frame.cur_rp_idx) != 0) {
                                VkPipeline idp = get_or_create_id_pipe(cmd.h[0], tap_frame.id_target_depth_fmt, tap_frame.id_target_is_dynamic);
                                has_gfx_pipe = (idp != VK_NULL_HANDLE);
                                if (idp) CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, idp);
                            } else {
                                has_gfx_pipe = false;
                            }
                            break;
                        }
                        // Compute pipelines run normally in ID_PASS (for GPU-driven culling/skinning)!
                    }
                    if (__builtin_expect(tap_on || tap_hide_cont, 0) && (VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_GRAPHICS) {
                        tap_frame.cur_gfx_pipe_id = cmd.h[0];
                        tap_frame.cur_gfx_pipe_tainted = false;
                        if (__builtin_expect(tap_norm && tap_frame.cur_rp_inline_id, 0)) {
                            VkPipeline ip = get_or_create_inline_asset_pipe(cmd.h[0], tap_frame.cur_rp_orig_fmts,
                                tap_frame.cur_rp_orig_nc, tap_frame.cur_rp_dep_fmt, tap_frame.cur_rp_stn_fmt);
                            has_gfx_pipe = (ip != VK_NULL_HANDLE);
                            if (ip) {
                                CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, ip);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
                                if (CmdSetRasterizationSamplesEXT && has_eds3_samples) {
                                    auto sit = pipe_dyn_samples.find(cmd.h[0]);
                                    if (sit != pipe_dyn_samples.end()) CmdSetRasterizationSamplesEXT(cb, sit->second);
                                }
#endif
                            }
                            break;
                        }
                    }
                    VkPipeline p = resolve_pipe(cmd.h[0]);
                    if ((VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_COMPUTE) {
                        has_comp_pipe = (p != VK_NULL_HANDLE);
                        if (__builtin_expect(tap_norm, 0)) {
                            tap_frame.cur_comp_pipe_id = cmd.h[0];
                            tap_frame.cur_comp_pipe_tainted = false;
                        }
                    } else if ((VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_GRAPHICS) {
                        has_gfx_pipe = (p != VK_NULL_HANDLE);
                    }
                    if (p) {
                        CmdBindPipeline(cb, (VkPipelineBindPoint)cmd.u[0], p);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
                        if ((VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_GRAPHICS && CmdSetRasterizationSamplesEXT && has_eds3_samples) {
                            auto sit = pipe_dyn_samples.find(cmd.h[0]);
                            if (sit != pipe_dyn_samples.end()) CmdSetRasterizationSamplesEXT(cb, sit->second);
                        }
#endif
                    }
                    break;
                }
                case SmSecCmd::BIND_DS: {
                    VkPipelineLayout pl = lookup(pls, cmd.h[0]);
                    uint32_t cnt = cmd.u[2];
                    scratch_ds.resize(cnt);
                    const uint64_t* raw_s = reinterpret_cast<const uint64_t*>(cmd.blob.data());
                    const uint32_t first_set = cmd.u[1];
                    for (uint32_t k = 0; k < cnt; ++k) {
                        uint64_t dsid = raw_s[k];
                        scratch_ds[k] = lookup(dss, dsid);
                        if (__builtin_expect(asset_tag_active, 0) && dsid) {
                            if (taint_bound_ds_ids.insert(dsid).second && taint_ready) {
                                taint_sync_bound_ds(dsid);
                            }
                        }
                        if (__builtin_expect(tap_norm, 0)) {
                            if ((VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_GRAPHICS) {
                                if (first_set + k < 4u) tap_frame.cur_bound_ds[first_set + k] = dsid;
                            } else if ((VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_COMPUTE) {
                                if (first_set + k < 4u) tap_frame.cur_comp_bound_ds[first_set + k] = dsid;
                            }
                        }
                        if (!sync_mode && dsid) {
                            auto uit = ds_is_uab.find(dsid);
                            if (uit == ds_is_uab.end() || !uit->second) bound_non_uab_ds.insert(dsid);
                        }
                    }
                    if (pl && cnt) CmdBindDescriptorSets(cb, (VkPipelineBindPoint)cmd.u[0], pl, cmd.u[1], cnt, scratch_ds.data(),
                                                         (uint32_t)cmd.dyn_offs.size(), cmd.dyn_offs.empty() ? nullptr : cmd.dyn_offs.data());
                    break;
                }
                case SmSecCmd::PUSH_CONST: {
                    if (__builtin_expect(tap_norm, 0) && !cmd.blob.empty()) {
                        uint32_t poff = cmd.u[1], psz = std::min<uint32_t>(cmd.u[2], (uint32_t)cmd.blob.size());
                        if (poff < sizeof(tap_frame.cur_pc)) {
                            uint32_t ncpy = std::min<uint32_t>(psz, (uint32_t)sizeof(tap_frame.cur_pc) - poff);
                            std::memcpy(tap_frame.cur_pc + poff, cmd.blob.data(), ncpy);
                            if (poff + ncpy > tap_frame.cur_pc_len) tap_frame.cur_pc_len = poff + ncpy;
                        }
                    }
                    VkPipelineLayout pl = lookup(pls, cmd.h[0]);
                    if (pl && !cmd.blob.empty()) {
                        if (!bda_ranges.empty()) {
                            std::vector<uint8_t> tmp = cmd.blob;
                            relocate_bda_bytes(tmp.data(), tmp.size());
                            CmdPushConstants(cb, pl, (VkShaderStageFlags)cmd.u[0], cmd.u[1], cmd.u[2], tmp.data());
                        } else {
                            CmdPushConstants(cb, pl, (VkShaderStageFlags)cmd.u[0], cmd.u[1], cmd.u[2], cmd.blob.data());
                        }
                    }
                    break;
                }
                case SmSecCmd::SET_VP:
                    if (!cmd.blob.empty()) {
                        if (cmd.u[2] == 1u && CmdSetViewportWithCount)
                            CmdSetViewportWithCount(cb, cmd.u[1], reinterpret_cast<const VkViewport*>(cmd.blob.data()));
                        else
                            CmdSetViewport(cb, cmd.u[0], cmd.u[1], reinterpret_cast<const VkViewport*>(cmd.blob.data()));
                    }
                    break;
                case SmSecCmd::SET_SC:
                    if (!cmd.blob.empty()) {
                        if (cmd.u[2] == 1u && CmdSetScissorWithCount)
                            CmdSetScissorWithCount(cb, cmd.u[1], reinterpret_cast<const VkRect2D*>(cmd.blob.data()));
                        else
                            CmdSetScissor(cb, cmd.u[0], cmd.u[1], reinterpret_cast<const VkRect2D*>(cmd.blob.data()));
                    }
                    break;
                case SmSecCmd::SET_CULL: if (CmdSetCullMode) CmdSetCullMode(cb, (VkCullModeFlags)cmd.u[0]); break;
                case SmSecCmd::SET_FF:   if (CmdSetFrontFace) CmdSetFrontFace(cb, (VkFrontFace)cmd.u[0]); break;
                case SmSecCmd::SET_TOPO: if (CmdSetPrimitiveTopology) CmdSetPrimitiveTopology(cb, (VkPrimitiveTopology)cmd.u[0]); break;
                case SmSecCmd::SET_DTEST:  if (CmdSetDepthTestEnable) CmdSetDepthTestEnable(cb, cmd.u[0]); break;
                case SmSecCmd::SET_DWRITE: if (CmdSetDepthWriteEnable) CmdSetDepthWriteEnable(cb, cmd.u[0]); break;
                case SmSecCmd::SET_DOP:    if (CmdSetDepthCompareOp) CmdSetDepthCompareOp(cb, (VkCompareOp)cmd.u[0]); break;
                case SmSecCmd::SET_DB_EN:  if (CmdSetDepthBoundsTestEnable) CmdSetDepthBoundsTestEnable(cb, cmd.u[0]); break;
                case SmSecCmd::SET_DB:     if (CmdSetDepthBounds) CmdSetDepthBounds(cb, cmd.f[0], cmd.f[1]); break;
                case SmSecCmd::SET_STEST:  if (CmdSetStencilTestEnable) CmdSetStencilTestEnable(cb, cmd.u[0]); break;
                case SmSecCmd::SET_SOP:    if (CmdSetStencilOp) CmdSetStencilOp(cb, (VkStencilFaceFlags)cmd.u[0], (VkStencilOp)cmd.u[1], (VkStencilOp)cmd.u[2], (VkStencilOp)cmd.u[3], (VkCompareOp)cmd.u[4]); break;
                case SmSecCmd::SET_SREF:   if (CmdSetStencilReference) CmdSetStencilReference(cb, (VkStencilFaceFlags)cmd.u[0], cmd.u[1]); break;
                case SmSecCmd::SET_SCMASK: if (CmdSetStencilCompareMask) CmdSetStencilCompareMask(cb, (VkStencilFaceFlags)cmd.u[0], cmd.u[1]); break;
                case SmSecCmd::SET_SWMASK: if (CmdSetStencilWriteMask) CmdSetStencilWriteMask(cb, (VkStencilFaceFlags)cmd.u[0], cmd.u[1]); break;
                case SmSecCmd::SET_DBIAS_EN: if (CmdSetDepthBiasEnable) CmdSetDepthBiasEnable(cb, cmd.u[0]); break;
                case SmSecCmd::SET_DBIAS:  if (CmdSetDepthBias) CmdSetDepthBias(cb, cmd.f[0], cmd.f[1], cmd.f[2]); break;
                case SmSecCmd::SET_RDISC:  if (CmdSetRasterizerDiscardEnable) CmdSetRasterizerDiscardEnable(cb, cmd.u[0]); break;
                case SmSecCmd::SET_PREST:  if (CmdSetPrimitiveRestartEnable) CmdSetPrimitiveRestartEnable(cb, cmd.u[0]); break;
                case SmSecCmd::SET_LW:     if (CmdSetLineWidth) CmdSetLineWidth(cb, cmd.f[0]); break;
                case SmSecCmd::SET_LSTIP:  if (CmdSetLineStippleEXT) CmdSetLineStippleEXT(cb, cmd.u[0], (uint16_t)cmd.u[1]); break;
                case SmSecCmd::SET_BCONST: if (CmdSetBlendConstants) CmdSetBlendConstants(cb, cmd.f); break;
                case SmSecCmd::BIND_VB: {
                    uint32_t first = cmd.u[0], cnt = cmd.u[1];
                    const uint64_t* bs = reinterpret_cast<const uint64_t*>(cmd.blob.data());
                    const VkDeviceSize* offs = reinterpret_cast<const VkDeviceSize*>(cmd.blob.data() + cnt * 8);
                    if (__builtin_expect(tap_on || tap_hide_cont, 0) && first == 0u && cnt >= 1u) {
                        tap_frame.cur_vb0_id = bs[0];
                        tap_frame.cur_vb0_off = offs[0];
                    }
                    scratch_vb.resize(cnt);
                    scratch_vbo.resize(cnt);
                    for (uint32_t k = 0; k < cnt; ++k) {
                        VkBuffer b = lookup(bufs, bs[k]);
                        scratch_vb[k] = b ? b : dummy_buf;
                        scratch_vbo[k] = b ? offs[k] : 0;
                        if (first + k < 16) { last_vb[first + k] = scratch_vb[k]; last_vb_off[first + k] = scratch_vbo[k]; }
                    }
                    CmdBindVertexBuffers(cb, first, cnt, scratch_vb.data(), scratch_vbo.data());
                    break;
                }
                case SmSecCmd::BIND_VB2_STRIDE: {
                    uint32_t first = cmd.u[0], cnt = cmd.u[1];
                    bool has_st = (cmd.u[2] != 0u || (cmd.u[2] == 0u && cmd.u[3] == 0u));
                    bool has_sz = (cmd.u[3] != 0u);
                    size_t off = 0u;
                    const VkDeviceSize* strides = nullptr;
                    const VkDeviceSize* sizes = nullptr;
                    if (has_st && cnt > 0 && cmd.blob.size() >= off + cnt * sizeof(VkDeviceSize)) {
                        strides = reinterpret_cast<const VkDeviceSize*>(cmd.blob.data() + off);
                        off += cnt * sizeof(VkDeviceSize);
                    }
                    if (has_sz && cnt > 0 && cmd.blob.size() >= off + cnt * sizeof(VkDeviceSize)) {
                        sizes = reinterpret_cast<const VkDeviceSize*>(cmd.blob.data() + off);
                    }
                    if (CmdBindVertexBuffers2 && cnt > 0 && (strides || sizes)) {
                        scratch_vb.resize(cnt);
                        scratch_vbo.resize(cnt);
                        for (uint32_t k = 0; k < cnt; ++k) {
                            scratch_vb[k] = (first + k < 16 && last_vb[first + k]) ? last_vb[first + k] : dummy_buf;
                            scratch_vbo[k] = (first + k < 16) ? last_vb_off[first + k] : 0;
                        }
                        CmdBindVertexBuffers2(cb, first, cnt, scratch_vb.data(), scratch_vbo.data(), sizes, strides);
                    }
                    break;
                }
                case SmSecCmd::BIND_IB: {
                    if (__builtin_expect(tap_on || tap_hide_cont, 0)) {
                        tap_frame.cur_ib_id = cmd.h[0];
                        tap_frame.cur_ib_off = cmd.off[0];
                        tap_frame.cur_ib_type = cmd.u[0];
                    }
                    VkBuffer b = lookup(bufs, cmd.h[0]);
                    if (b) CmdBindIndexBuffer(cb, b, cmd.off[0], (VkIndexType)cmd.u[0]);
                    break;
                }
                case SmSecCmd::DRAW:
                    if (tap_before_draw(0u, cmd.u[0], cmd.u[1], cmd.u[2], 0, 0, 0) && has_gfx_pipe)
                        CmdDraw(cb, cmd.u[0], cmd.u[1], cmd.u[2], cmd.u[3]);
                    break;
                case SmSecCmd::DRAW_IDX:
                    if (tap_before_draw(1u, cmd.u[0], cmd.u[1], cmd.u[2], cmd.i[0], 0, 0) && has_gfx_pipe)
                        CmdDrawIndexed(cb, cmd.u[0], cmd.u[1], cmd.u[2], cmd.i[0], cmd.u[3]);
                    break;
                case SmSecCmd::DRAW_IND: {
                    VkBuffer b = lookup(bufs, cmd.h[0]);
                    if (tap_before_draw(2u, cmd.u[0], 1u, 0, 0, cmd.h[0], cmd.off[0], cmd.u[1], 0u) && b && has_gfx_pipe)
                        CmdDrawIndirect(cb, b, cmd.off[0], cmd.u[0], cmd.u[1]);
                    break;
                }
                case SmSecCmd::DRAW_IDX_IND: {
                    VkBuffer b = lookup(bufs, cmd.h[0]);
                    if (tap_before_draw(2u, cmd.u[0], 1u, 0, 0, cmd.h[0], cmd.off[0], cmd.u[1], 1u) && b && has_gfx_pipe)
                        CmdDrawIndexedIndirect(cb, b, cmd.off[0], cmd.u[0], cmd.u[1]);
                    break;
                }
                case SmSecCmd::DRAW_IND_CNT: {
                    VkBuffer b = lookup(bufs, cmd.h[0]), cb_b = lookup(bufs, cmd.h[1]);
                    if (tap_before_draw(2u, cmd.u[0], 1u, 0, 0, cmd.h[0], cmd.off[0], cmd.u[1], 0u) && b && cb_b && CmdDrawIndirectCount && has_gfx_pipe)
                        CmdDrawIndirectCount(cb, b, cmd.off[0], cb_b, cmd.off[1], cmd.u[0], cmd.u[1]);
                    break;
                }
                case SmSecCmd::DRAW_IDX_IND_CNT: {
                    VkBuffer b = lookup(bufs, cmd.h[0]), cb_b = lookup(bufs, cmd.h[1]);
                    if (tap_before_draw(2u, cmd.u[0], 1u, 0, 0, cmd.h[0], cmd.off[0], cmd.u[1], 1u) && b && cb_b && CmdDrawIndexedIndirectCount && has_gfx_pipe)
                        CmdDrawIndexedIndirectCount(cb, b, cmd.off[0], cb_b, cmd.off[1], cmd.u[0], cmd.u[1]);
                    break;
                }
                case SmSecCmd::DRAW_MESH_TASKS:
                    if (tap_before_draw(3u, cmd.u[0] * cmd.u[1] * cmd.u[2], 1u, 0, 0, 0, 0) && CmdDrawMeshTasksEXT && has_mesh && has_gfx_pipe)
                        CmdDrawMeshTasksEXT(cb, cmd.u[0], cmd.u[1], cmd.u[2]);
                    break;
                case SmSecCmd::DRAW_MESH_TASKS_IND: {
                    VkBuffer b = lookup(bufs, cmd.h[0]);
                    if (tap_before_draw(3u, cmd.u[0], 1u, 0, 0, cmd.h[0], cmd.off[0]) && b && CmdDrawMeshTasksIndirectEXT && has_mesh && has_gfx_pipe)
                        CmdDrawMeshTasksIndirectEXT(cb, b, cmd.off[0], cmd.u[0], cmd.u[1]);
                    break;
                }
                case SmSecCmd::DRAW_MESH_TASKS_IND_CNT: {
                    VkBuffer b = lookup(bufs, cmd.h[0]), cb_b = lookup(bufs, cmd.h[1]);
                    if (tap_before_draw(3u, cmd.u[0], 1u, 0, 0, cmd.h[0], cmd.off[0]) && b && cb_b && CmdDrawMeshTasksIndirectCountEXT && has_mesh && has_gfx_pipe)
                        CmdDrawMeshTasksIndirectCountEXT(cb, b, cmd.off[0], cb_b, cmd.off[1], cmd.u[0], cmd.u[1]);
                    break;
                }
                case SmSecCmd::BEGIN_COND_REND: {
                    if (__builtin_expect(tap_id, 0) && (!tap_frame.in_rp || tap_frame.id_target_rps.count(tap_frame.cur_rp_idx) == 0)) break;
                    VkBuffer b = lookup(bufs, cmd.h[0]);
                    if (b && CmdBeginConditionalRenderingEXT && has_cond_rend) {
                        cur_cr = {VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT, nullptr,
                            b, cmd.off[0], (VkConditionalRenderingFlagsEXT)cmd.u[0]};
                        CmdBeginConditionalRenderingEXT(cb, &cur_cr);
                        active_cr = true;
                    }
                    break;
                }
                case SmSecCmd::END_COND_REND:
                    if (CmdEndConditionalRenderingEXT && has_cond_rend && active_cr) {
                        CmdEndConditionalRenderingEXT(cb);
                        active_cr = false;
                    }
                    break;
                case SmSecCmd::SET_DBIAS2: {
                    if (CmdSetDepthBias2EXT && has_dbias_ctrl) {
                        VkDepthBiasRepresentationInfoEXT ri{VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT, nullptr,
                            (VkDepthBiasRepresentationEXT)cmd.u[0], cmd.u[1] ? VK_TRUE : VK_FALSE};
                        VkDepthBiasInfoEXT dbi{VK_STRUCTURE_TYPE_DEPTH_BIAS_INFO_EXT, &ri, cmd.f[0], cmd.f[1], cmd.f[2]};
                        CmdSetDepthBias2EXT(cb, &dbi);
                    } else if (CmdSetDepthBias) {
                        CmdSetDepthBias(cb, cmd.f[0], cmd.f[1], cmd.f[2]);
                    }
                    break;
                }
                case SmSecCmd::SET_VRS: {
                    if (CmdSetFragmentShadingRateKHR && has_fsr) {
                        VkExtent2D fs{cmd.u[0], cmd.u[1]};
                        VkFragmentShadingRateCombinerOpKHR ops[2] = {
                            (VkFragmentShadingRateCombinerOpKHR)cmd.u[2],
                            (VkFragmentShadingRateCombinerOpKHR)cmd.u[3]
                        };
                        CmdSetFragmentShadingRateKHR(cb, &fs, ops);
                    }
                    break;
                }
                case SmSecCmd::SET_CWE: {
                    if (CmdSetColorWriteEnableEXT && has_cwe) {
                        VkBool32 en[16]{};
                        uint32_t cnt = std::min(cmd.u[0], 14u);
                        for (uint32_t k = 0; k < cnt; ++k) en[k] = ((cmd.u[1] & (1u << k)) != 0u) ? VK_TRUE : VK_FALSE;
                        if (__builtin_expect(tap_norm && tap_frame.cur_rp_inline_id, 0)) {
                            const uint32_t extra = (tap_frame.cur_rp_orig_nc <= 6u) ? 2u : 1u;
                            for (uint32_t ek = 0; ek < extra && cnt < 16u; ++ek) en[cnt++] = VK_TRUE;
                        }
                        CmdSetColorWriteEnableEXT(cb, cnt, en);
                    }
                    break;
                }
                case SmSecCmd::SET_DRECT:
                    if (CmdSetDiscardRectangleEXT && has_drect && cmd.blob.size() >= (size_t)cmd.u[1] * sizeof(VkRect2D))
                        CmdSetDiscardRectangleEXT(cb, cmd.u[0], cmd.u[1], reinterpret_cast<const VkRect2D*>(cmd.blob.data()));
                    break;
                case SmSecCmd::SET_DRECT_EN:
                    if (CmdSetDiscardRectangleEnableEXT && has_drect) CmdSetDiscardRectangleEnableEXT(cb, cmd.u[0] ? VK_TRUE : VK_FALSE);
                    break;
                case SmSecCmd::SET_DRECT_MODE:
                    if (CmdSetDiscardRectangleModeEXT && has_drect) CmdSetDiscardRectangleModeEXT(cb, (VkDiscardRectangleModeEXT)cmd.u[0]);
                    break;
                case SmSecCmd::SET_VTX_IN: {
                    size_t bsz = (size_t)cmd.u[0] * sizeof(VkVertexInputBindingDescription2EXT);
                    size_t asz = (size_t)cmd.u[1] * sizeof(VkVertexInputAttributeDescription2EXT);
                    if (CmdSetVertexInputEXT && has_vtx_in && cmd.blob.size() >= bsz + asz) {
                        const auto* bs = cmd.u[0] ? reinterpret_cast<const VkVertexInputBindingDescription2EXT*>(cmd.blob.data()) : nullptr;
                        const auto* as = cmd.u[1] ? reinterpret_cast<const VkVertexInputAttributeDescription2EXT*>(cmd.blob.data() + bsz) : nullptr;
                        CmdSetVertexInputEXT(cb, cmd.u[0], bs, cmd.u[1], as);
                    }
                    break;
                }
                case SmSecCmd::SET_SAMPLE_LOCS: {
                    if (cmd.u[0] == 0xFFFFFFFFu) {
                        if (CmdSetSampleLocationsEnableEXT && has_sample_locs)
                            CmdSetSampleLocationsEnableEXT(cb, cmd.u[1] ? VK_TRUE : VK_FALSE);
                    } else if (CmdSetSampleLocationsEXT && has_sample_locs) {
                        VkSampleLocationsInfoEXT sli{VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT, nullptr,
                            (VkSampleCountFlagBits)cmd.u[1], {1u, 1u}, cmd.u[0],
                            (cmd.u[0] > 0u && cmd.blob.size() >= cmd.u[0] * sizeof(VkSampleLocationEXT))
                                ? reinterpret_cast<const VkSampleLocationEXT*>(cmd.blob.data()) : nullptr};
                        CmdSetSampleLocationsEXT(cb, &sli);
                    }
                    break;
                }
                case SmSecCmd::SET_PATCH_CP: {
                    if (CmdSetPatchControlPointsEXT && cmd.u[0] > 0u)
                        CmdSetPatchControlPointsEXT(cb, cmd.u[0]);
                    break;
                }
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
                case SmSecCmd::SET_RAST_SAMPLES: {
                    if (CmdSetRasterizationSamplesEXT && has_eds3_samples && cmd.u[0] > 0u)
                        CmdSetRasterizationSamplesEXT(cb, (VkSampleCountFlagBits)cmd.u[0]);
                    break;
                }
#endif
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
                case SmSecCmd::SET_REND_ATT_LOCS: {
                    if (CmdSetRenderingAttachmentLocationsKHR && has_dyn_rend_lr) {
                        VkRenderingAttachmentLocationInfoKHR li{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR, nullptr,
                            cmd.u[0], (cmd.u[1] && cmd.blob.size() >= cmd.u[0] * sizeof(uint32_t))
                                        ? reinterpret_cast<const uint32_t*>(cmd.blob.data()) : nullptr};
                        CmdSetRenderingAttachmentLocationsKHR(cb, &li);
                    }
                    break;
                }
                case SmSecCmd::SET_REND_IN_ATT_IDXS: {
                    if (CmdSetRenderingInputAttachmentIndicesKHR && has_dyn_rend_lr) {
                        VkRenderingInputAttachmentIndexInfoKHR ii{VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO_KHR, nullptr,
                            cmd.u[0], (cmd.u[1] && cmd.blob.size() >= cmd.u[0] * sizeof(uint32_t))
                                        ? reinterpret_cast<const uint32_t*>(cmd.blob.data()) : nullptr, nullptr, nullptr};
                        CmdSetRenderingInputAttachmentIndicesKHR(cb, &ii);
                    }
                    break;
                }
#endif
                case SmSecCmd::DISPATCH:
                case SmSecCmd::DISPATCH_IND: {
                    VkBuffer ind_b = (cmd.type == SmSecCmd::DISPATCH_IND) ? lookup(bufs, cmd.h[0]) : VK_NULL_HANDLE;
                    if (!has_comp_pipe || (cmd.type == SmSecCmd::DISPATCH_IND && !ind_b)) break;
                    bool did_taint_cs = false;
                    const TaintPipeReflect* ctr_ptr = nullptr;
                    if (__builtin_expect(tap_norm && taint_ready && taint_static_buf_hits > 0u && tap_frame.cur_comp_pipe_id != 0ull, 0)) {
                        const TaintPipeReflect& ctr = taint_get_comp_reflect(tap_frame.cur_comp_pipe_id);
                        if (ctr.cs_ref.has_ssbo_loads && ctr.cs_ref.has_ssbo_stores &&
                            taint_refs_touch_buf(ctr.cs_ref.refs, tap_frame.cur_comp_bound_ds, true, true)) {
                            VkPipeline tp = get_or_create_taint_comp_pipe(tap_frame.cur_comp_pipe_id);
                            if (tp) {
                                CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, tp);
                                did_taint_cs = true;
                                ctr_ptr = &ctr;
                            }
                        }
                    }
                    if (cmd.type == SmSecCmd::DISPATCH) CmdDispatch(cb, cmd.u[0], cmd.u[1], cmd.u[2]);
                    else CmdDispatchIndirect(cb, ind_b, cmd.off[0]);
                    if (__builtin_expect(did_taint_cs, 0)) {
                        if (active_cr && CmdEndConditionalRenderingEXT) CmdEndConditionalRenderingEXT(cb);
                        VkMemoryBarrier tmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
                        CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                           0, 1, &tmb, 0, nullptr, 0, nullptr);
                        if (active_cr && CmdBeginConditionalRenderingEXT) CmdBeginConditionalRenderingEXT(cb, &cur_cr);
                        if (ctr_ptr) taint_mark_ref_write_bufs_dirty(ctr_ptr->cs_ref.refs, tap_frame.cur_comp_bound_ds);
                        VkPipeline orig_p = resolve_pipe(tap_frame.cur_comp_pipe_id);
                        if (orig_p) CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, orig_p);
                    }
                    break;
                }
                case SmSecCmd::BEGIN_RP: {
                    if (__builtin_expect(tap_on, 0)) {
                        uint32_t rp_idx = tap_frame.next_rp_idx++;
                        tap_frame.in_rp = true;
                        tap_frame.cur_rp_is_dynamic = false;
                        tap_frame.cur_rp_suspended = false;
                        tap_frame.cur_rp_idx = rp_idx;
                        if (tap_id) {
                            if (tap_frame.id_target_rps.count(rp_idx) != 0 && tap_id_rp && tap_id_fb) {
                                if (!tap_frame.id_color_cleared) {
                                    VkImageMemoryBarrier b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, tap_id_img,
                                        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                                    CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b0);
                                    VkClearColorValue zc{};
                                    VkImageSubresourceRange srr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                                    CmdClearColorImage(cb, tap_id_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zc, 1, &srr);
                                    VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, tap_id_img,
                                        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                                    CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);
                                    tap_frame.id_color_cleared = true;
                                }
                                VkRenderPassBeginInfo irbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
                                irbi.renderPass = tap_id_rp;
                                irbi.framebuffer = tap_id_fb;
                                irbi.renderArea = {{0, 0}, {tap_id_w, tap_id_h}};
                                CmdBeginRenderPass(cb, &irbi, VK_SUBPASS_CONTENTS_INLINE);
                                if (tap_frame.cur_gfx_pipe_id != 0) {
                                    VkPipeline idp = get_or_create_id_pipe(tap_frame.cur_gfx_pipe_id, tap_frame.id_target_depth_fmt, false);
                                    has_gfx_pipe = (idp != VK_NULL_HANDLE);
                                    if (idp) CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, idp);
                                }
                            }
                            break;
                        }
                        if (tap_norm) {
                            SmReplayTapRpLog rl{};
                            rl.rp_idx = rp_idx;
                            rl.width = cmd.u[0];
                            rl.height = cmd.u[1];
                            rl.is_dynamic = false;
                            tap_frame.cur_col_cnt = 0;
                            tap_frame.cur_dep_view = 0;
                            tap_frame.cur_dep_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                            auto rpm_it = rp_metas.find(cmd.h[0]);
                            auto fbm_it = fb_metas.find(cmd.h[1]);
                            if (fbm_it != fb_metas.end()) {
                                if (rl.width == 0) rl.width = fbm_it->second.w;
                                if (rl.height == 0) rl.height = fbm_it->second.h;
                            }
                            if (rpm_it != rp_metas.end() && fbm_it != fb_metas.end()) {
                                const auto& rpm = rpm_it->second;
                                const auto& fbm = fbm_it->second;
                                for (int32_t ci : rpm.col_idxs) {
                                    if (ci >= 0 && (size_t)ci < fbm.view_ids.size() && rl.color_count < SM_REPLAY_TAP_MAX_MRT) {
                                        uint64_t vid = fbm.view_ids[(size_t)ci];
                                        uint32_t k = rl.color_count++;
                                        tap_frame.cur_col_views[k] = vid;
                                        tap_frame.cur_col_layouts[k] = ((size_t)ci < rpm.att_final_layouts.size()) ? rpm.att_final_layouts[(size_t)ci] : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                                        rl.color_fmts[k] = ((size_t)ci < rpm.att_fmts.size()) ? (uint32_t)rpm.att_fmts[(size_t)ci] : 0u;
                                        auto vit = view_metas.find(vid);
                                        if (vit != view_metas.end()) {
                                            auto imit = img_metas.find(vit->second.img_id);
                                            if (imit != img_metas.end()) rl.color_swapchain[k] = imit->second.is_swapchain;
                                        }
                                    }
                                }
                                tap_frame.cur_col_cnt = rl.color_count;
                                if (rpm.dep_idx >= 0 && (size_t)rpm.dep_idx < fbm.view_ids.size()) {
                                    tap_frame.cur_dep_view = fbm.view_ids[(size_t)rpm.dep_idx];
                                    if ((size_t)rpm.dep_idx < rpm.att_final_layouts.size())
                                        tap_frame.cur_dep_layout = rpm.att_final_layouts[(size_t)rpm.dep_idx];
                                    if ((size_t)rpm.dep_idx < rpm.att_fmts.size())
                                        rl.depth_fmt = (uint32_t)rpm.att_fmts[(size_t)rpm.dep_idx];
                                    auto dvit = view_metas.find(tap_frame.cur_dep_view);
                                    if (dvit != view_metas.end()) rl.dep_img_id = dvit->second.img_id;
                                }
                            }
                            tap_frame.cur_rp_w = rl.width;
                            tap_frame.cur_rp_h = rl.height;
                            tap_frame.rps.push_back(std::move(rl));
                        }
                    }
                    if (__builtin_expect(asset_tag_active, 0)) {
                        auto fbm_it = fb_metas.find(cmd.h[1]);
                        if (fbm_it != fb_metas.end()) {
                            for (uint64_t vid : fbm_it->second.view_ids) {
                                if (!vid) continue;
                                auto v2i = view_to_img_id.find(vid);
                                if (v2i != view_to_img_id.end()) {
                                    auto imit = img_metas.find(v2i->second);
                                    if (imit != img_metas.end()) imit->second.write_ops |= (1u << 4u);
                                }
                            }
                        }
                    }
                    VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
                    rbi.renderPass = lookup(rps, cmd.h[0]);
                    rbi.framebuffer = lookup(fbs, cmd.h[1]);
                    rbi.renderArea = {{cmd.i[0], cmd.i[1]}, {cmd.u[0], cmd.u[1]}};
                    rbi.clearValueCount = cmd.u[2];
                    rbi.pClearValues = (cmd.u[2] && cmd.blob.size() >= cmd.u[2] * sizeof(VkClearValue))
                        ? reinterpret_cast<const VkClearValue*>(cmd.blob.data()) : nullptr;
                    if (rbi.renderPass && rbi.framebuffer) CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
                    break;
                }
                case SmSecCmd::END_RP: {
                    if (__builtin_expect(tap_id, 0)) {
                        if (tap_frame.in_rp && tap_frame.id_target_rps.count(tap_frame.cur_rp_idx) != 0) CmdEndRenderPass(cb);
                        tap_frame.in_rp = false;
                        break;
                    }
                    CmdEndRenderPass(cb);
                    if (__builtin_expect(tap_norm, 0)) {
                        tap_on_rp_end(cb);
                    }
                    if (__builtin_expect(tap_on, 0)) tap_frame.in_rp = false;
                    break;
                }
                case SmSecCmd::BEGIN_REND: {
                    if (CmdBeginRendering && cmd.blob.size() >= sizeof(VkRenderingInfo)) {
                        VkRenderingInfo ri{};
                        size_t off = 0;
                        std::memcpy(&ri, cmd.blob.data() + off, sizeof(VkRenderingInfo)); off += sizeof(VkRenderingInfo);
                        ri.pNext = nullptr;
                        uint32_t nc = cmd.u[0], has_dep = cmd.u[1], has_stn = cmd.u[2];
                        std::vector<VkRenderingAttachmentInfo> cols(nc);
                        std::vector<uint64_t> col_vids(nc, 0);
                        auto mark_att_write = [&](uint64_t raw_vid, uint32_t bit) {
                            if (!raw_vid) return;
                            auto v2i = view_to_img_id.find(raw_vid);
                            if (v2i != view_to_img_id.end()) {
                                auto imit = img_metas.find(v2i->second);
                                if (imit != img_metas.end()) imit->second.write_ops |= (1u << bit);
                            }
                        };
                        for (uint32_t k = 0; k < nc; ++k) {
                            std::memcpy(&cols[k], cmd.blob.data() + off, sizeof(VkRenderingAttachmentInfo));
                            off += sizeof(VkRenderingAttachmentInfo);
                            cols[k].pNext = nullptr;
                            col_vids[k] = (uint64_t)(uintptr_t)cols[k].imageView;
                            const uint64_t res_vid = (uint64_t)(uintptr_t)cols[k].resolveImageView;
                            if (__builtin_expect(asset_tag_active, 0)) {
                                if (col_vids[k]) mark_att_write(col_vids[k], 4u);
                                if (res_vid) mark_att_write(res_vid, 3u);
                            }
                            cols[k].imageView = lookup(views, col_vids[k]);
                            if (res_vid) cols[k].resolveImageView = lookup(views, res_vid);
                        }
                        ri.colorAttachmentCount = nc;
                        ri.pColorAttachments = nc ? cols.data() : nullptr;
                        VkRenderingAttachmentInfo dep{}, stn{};
                        uint64_t dep_vid = 0;
                        if (has_dep) {
                            std::memcpy(&dep, cmd.blob.data() + off, sizeof(VkRenderingAttachmentInfo)); off += sizeof(VkRenderingAttachmentInfo);
                            dep.pNext = nullptr;
                            dep_vid = (uint64_t)(uintptr_t)dep.imageView;
                            const uint64_t dres_vid = (uint64_t)(uintptr_t)dep.resolveImageView;
                            if (__builtin_expect(asset_tag_active, 0)) {
                                if (dep_vid && dep.storeOp == VK_ATTACHMENT_STORE_OP_STORE) mark_att_write(dep_vid, 4u);
                                if (dres_vid) mark_att_write(dres_vid, 3u);
                            }
                            dep.imageView = lookup(views, dep_vid);
                            if (dres_vid) dep.resolveImageView = lookup(views, dres_vid);
                            ri.pDepthAttachment = &dep;
                        } else ri.pDepthAttachment = nullptr;
                        if (has_stn) {
                            std::memcpy(&stn, cmd.blob.data() + off, sizeof(VkRenderingAttachmentInfo)); off += sizeof(VkRenderingAttachmentInfo);
                            stn.pNext = nullptr;
                            const uint64_t stn_vid = (uint64_t)(uintptr_t)stn.imageView;
                            const uint64_t sres_vid = (uint64_t)(uintptr_t)stn.resolveImageView;
                            if (__builtin_expect(asset_tag_active, 0)) {
                                if (stn_vid && stn.storeOp == VK_ATTACHMENT_STORE_OP_STORE) mark_att_write(stn_vid, 4u);
                                if (sres_vid) mark_att_write(sres_vid, 3u);
                            }
                            stn.imageView = lookup(views, stn_vid);
                            if (sres_vid) stn.resolveImageView = lookup(views, sres_vid);
                            ri.pStencilAttachment = &stn;
                        } else ri.pStencilAttachment = nullptr;
                        VkRenderingFragmentShadingRateAttachmentInfoKHR fsr_att{VK_STRUCTURE_TYPE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR};
                        if (cmd.u[3] != 0u && off + sizeof(VkRenderingFragmentShadingRateAttachmentInfoKHR) <= cmd.blob.size()) {
                            std::memcpy(&fsr_att, cmd.blob.data() + off, sizeof(fsr_att));
                            off += sizeof(fsr_att);
                            fsr_att.pNext = nullptr;
                            fsr_att.imageView = lookup(views, (uint64_t)(uintptr_t)fsr_att.imageView);
                            if (has_fsr && fsr_att.imageView != VK_NULL_HANDLE) {
                                ri.pNext = &fsr_att;
                            }
                        }
                        const bool is_res = ((ri.flags & VK_RENDERING_RESUMING_BIT) != 0);
                        const bool is_susp = ((ri.flags & VK_RENDERING_SUSPENDING_BIT) != 0);
                        ended_suspended = is_susp;
                        if (__builtin_expect(tap_on, 0)) {
                            if (!is_res || !tap_frame.in_rp) {
                                tap_frame.cur_rp_idx = tap_frame.next_rp_idx++;
                            }
                            tap_frame.in_rp = true;
                            tap_frame.cur_rp_is_dynamic = true;
                            tap_frame.cur_rp_suspended = is_susp;
                            if (tap_id) {
                                ended_suspended = false;
                                if (tap_frame.id_target_rps.count(tap_frame.cur_rp_idx) != 0 && tap_id_view && tap_id_depth_view) {
                                    // Snapshot live GPU indirect draw buffers right BEFORE this RP begins (after its culling compute pass, before any later pass overwrites it!)
                                    if (CmdCopyBuffer && rb_buf && !tap_frame.id_ind_copies.empty() && tap_frame.id_ind_copied_rps.insert(tap_frame.cur_rp_idx).second) {
                                        bool any_for_rp = false;
                                        for (const auto& ic : tap_frame.id_ind_copies) {
                                            if (ic.rp_idx == tap_frame.cur_rp_idx) { any_for_rp = true; break; }
                                        }
                                        if (any_for_rp) {
                                            VkMemoryBarrier imb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                                VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
                                            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                               0, 1, &imb, 0, nullptr, 0, nullptr);
                                            for (auto& ic : tap_frame.id_ind_copies) {
                                                if (ic.rp_idx == tap_frame.cur_rp_idx) {
                                                    VkBufferCopy bc{ic.src_off, ic.dst_off, ic.copy_bytes};
                                                    CmdCopyBuffer(cb, ic.buf, rb_buf, 1, &bc);
                                                    ic.copied = true;
                                                }
                                            }
                                            VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                                VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
                                            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                                                               0, 1, &post_mb, 0, nullptr, 0, nullptr);
                                        }
                                    }
                                    bool first_entry = !tap_frame.id_color_cleared;
                                    if (first_entry) {
                                        VkImageMemoryBarrier b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, tap_id_img,
                                            {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                                        CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                                           0, 0, nullptr, 0, nullptr, 1, &b0);
                                        tap_frame.id_color_cleared = true;
                                    }
                                    VkRenderingAttachmentInfo id_col{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                                    id_col.imageView = tap_id_view;
                                    id_col.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                                    id_col.loadOp = first_entry ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
                                    id_col.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                                    id_col.clearValue.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
                                    VkRenderingAttachmentInfo id_dep{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                                    id_dep.imageView = tap_id_depth_view;
                                    id_dep.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
                                    id_dep.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                                    id_dep.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                                    VkRenderingInfo id_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
                                    id_ri.flags = ri.flags & ~(VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT);
                                    id_ri.renderArea = {{0, 0}, {tap_id_w, tap_id_h}};
                                    id_ri.layerCount = 1u;
                                    id_ri.colorAttachmentCount = 1u;
                                    id_ri.pColorAttachments = &id_col;
                                    id_ri.pDepthAttachment = &id_dep;
                                    CmdBeginRendering(cb, &id_ri);
                                    if (tap_frame.cur_gfx_pipe_id != 0) {
                                        VkPipeline idp = get_or_create_id_pipe(tap_frame.cur_gfx_pipe_id, tap_frame.id_target_depth_fmt, true);
                                        has_gfx_pipe = (idp != VK_NULL_HANDLE);
                                        if (idp) CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, idp);
                                    }
                                }
                                break;
                            }
                            if (tap_norm) {
                                if (!is_res || tap_frame.cur_rp_idx >= tap_frame.rps.size()) {
                                    SmReplayTapRpLog rl{};
                                    rl.rp_idx = tap_frame.cur_rp_idx;
                                    rl.width = ri.renderArea.extent.width;
                                    rl.height = ri.renderArea.extent.height;
                                    rl.is_dynamic = true;
                                    tap_frame.cur_col_cnt = 0;
                                    for (uint32_t k = 0; k < nc && k < SM_REPLAY_TAP_MAX_MRT; ++k) {
                                        tap_frame.cur_col_views[k] = col_vids[k];
                                        tap_frame.cur_col_layouts[k] = cols[k].imageLayout;
                                        if (col_vids[k]) {
                                            auto vit = view_metas.find(col_vids[k]);
                                            if (vit != view_metas.end()) {
                                                rl.color_fmts[k] = (uint32_t)vit->second.fmt;
                                                auto imit = img_metas.find(vit->second.img_id);
                                                if (imit != img_metas.end()) {
                                                    rl.color_swapchain[k] = imit->second.is_swapchain;
                                                    if (rl.width == 0) rl.width = imit->second.w;
                                                    if (rl.height == 0) rl.height = imit->second.h;
                                                }
                                            }
                                        }
                                    }
                                    rl.color_count = std::min(nc, SM_REPLAY_TAP_MAX_MRT);
                                    tap_frame.cur_col_cnt = rl.color_count;
                                    tap_frame.cur_dep_view = dep_vid;
                                    tap_frame.cur_dep_layout = has_dep ? dep.imageLayout : VK_IMAGE_LAYOUT_UNDEFINED;
                                    if (dep_vid) {
                                        auto vit = view_metas.find(dep_vid);
                                        if (vit != view_metas.end()) {
                                            rl.dep_img_id = vit->second.img_id;
                                            rl.depth_fmt = (uint32_t)vit->second.fmt;
                                            if (rl.depth_fmt == 0) {
                                                auto imit = img_metas.find(vit->second.img_id);
                                                if (imit != img_metas.end()) rl.depth_fmt = (uint32_t)imit->second.fmt;
                                            }
                                        }
                                    }
                                    tap_frame.cur_rp_w = rl.width;
                                    tap_frame.cur_rp_h = rl.height;
                                    tap_frame.rps.push_back(std::move(rl));
                                }
                                if (tap_cfg.preui_enabled && tap_cfg.preui_first_fs != 0) {
                                    saved_ri = ri;
                                    saved_cols = cols;
                                    saved_has_dep = (has_dep != 0);
                                    saved_has_stn = (has_stn != 0);
                                    if (saved_has_dep) saved_dep = dep;
                                    if (saved_has_stn) saved_stn = stn;
                                }
                                // Track B: Single-Pass Inline Pixel-Level Asset Provenance (+ DrawID MRT when nc <= 6, zero heuristics!)
                                // Supports nc=1..7 (including UE5 7-MRT BasePass) AND dynamic/TSR internal render resolution!
                                tap_frame.cur_rp_inline_id = false;
                                if (tap_cfg.asset_mrt_enabled && has_dep && nc >= 1u && nc <= 7u && ri.layerCount <= 1u) {
                                    bool any_sw = false;
                                    const auto& cur_rl = tap_frame.rps.back();
                                    for (uint32_t k = 0; k < nc && k < SM_REPLAY_TAP_MAX_MRT; ++k) {
                                        if (cur_rl.color_swapchain[k]) { any_sw = true; break; }
                                    }
                                    const uint32_t f0 = cur_rl.color_fmts[0];
                                    const bool is_visbuf_rp = (nc <= 2u && f0 == (uint32_t)VK_FORMAT_R32_UINT);
                                    // Any >=4-MRT pass with depth is a Deferred GBuffer BasePass (covers both Anvil col0=RGBA8
                                    // and UE4/UE5 col0=SceneColor B10G11R11/RGBA16F + GBufferA..E!).
                                    const bool is_gbuf_rp = (nc >= 4u && cur_rl.dep_img_id != 0ull);
                                    const bool is_non_hdr_scene_rp = is_gbuf_rp ||
                                        (nc >= 1u && nc <= 6u &&
                                         f0 != (uint32_t)VK_FORMAT_R16G16B16A16_SFLOAT &&
                                         f0 != (uint32_t)VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
                                         f0 != (uint32_t)VK_FORMAT_R8_UNORM &&
                                         f0 != (uint32_t)VK_FORMAT_R16_SFLOAT &&
                                         f0 != (uint32_t)VK_FORMAT_R32_SFLOAT &&
                                         cur_rl.dep_img_id != 0ull);
                                    // Dynamically match internal 3D scene resolution (handles TSR/FSR/DLSS 60% scale as well as native 1080p!)
                                    if (!any_sw && !tap_frame.inline_asset_cleared && (is_visbuf_rp || is_gbuf_rp) &&
                                        cur_rl.width >= 320u && cur_rl.height >= 240u &&
                                        cur_rl.width == ri.renderArea.extent.width && cur_rl.height == ri.renderArea.extent.height) {
                                        if (tap_asset_w != cur_rl.width || tap_asset_h != cur_rl.height) {
                                            ensure_tap_inline_asset_targets(cur_rl.width, cur_rl.height);
                                        }
                                    } else if (tap_asset_w == 0u || tap_asset_h == 0u) {
                                        for (const auto& ikv : img_metas) {
                                            if (ikv.second.is_swapchain && ikv.second.w >= 320u && ikv.second.h >= 240u) {
                                                ensure_tap_inline_asset_targets(ikv.second.w, ikv.second.h);
                                                break;
                                            }
                                        }
                                    }
                                    if (!any_sw && tap_asset_view && tap_asset_draw_view &&
                                        cur_rl.width == tap_asset_w && cur_rl.height == tap_asset_h &&
                                        ri.renderArea.extent.width == tap_asset_w && ri.renderArea.extent.height == tap_asset_h) {
                                        uint64_t col0_img_id = 0ull;
                                        if (nc >= 1u && tap_frame.cur_col_views[0] != 0ull) {
                                            auto cvit = view_metas.find(tap_frame.cur_col_views[0]);
                                            if (cvit != view_metas.end()) col0_img_id = cvit->second.img_id;
                                        }
                                        if ((is_visbuf_rp || is_gbuf_rp || (nc >= 2u && is_non_hdr_scene_rp)) && cur_rl.dep_img_id != 0ull) {
                                            if (tap_frame.inline_primary_dep_img == 0ull) tap_frame.inline_primary_dep_img = cur_rl.dep_img_id;
                                        }
                                        const bool same_primary_dep = (tap_frame.inline_primary_dep_img == 0ull ||
                                                                       cur_rl.dep_img_id == tap_frame.inline_primary_dep_img);
                                        if (is_gbuf_rp && same_primary_dep && col0_img_id != 0ull && tap_frame.inline_primary_gbuf_col0_img == 0ull) {
                                            tap_frame.inline_primary_gbuf_col0_img = col0_img_id;
                                        }
                                        const bool writes_gbuf_col0 = (tap_frame.inline_primary_gbuf_col0_img == 0ull ||
                                                                       col0_img_id == tap_frame.inline_primary_gbuf_col0_img);
                                        const bool is_visbuf_resolve_rp = (is_gbuf_rp && !same_primary_dep &&
                                                                           tap_frame.inline_primary_gbuf_col0_img != 0ull &&
                                                                           col0_img_id == tap_frame.inline_primary_gbuf_col0_img);
                                        if ((is_non_hdr_scene_rp && same_primary_dep && writes_gbuf_col0) || is_visbuf_resolve_rp) {
                                        const bool has_draw_mrt = (nc <= 6u);
                                        if (!has_draw_mrt) {
                                            tap_frame.inline_has_7mrt = true;
                                            tap_frame.inline_7mrt_rps.insert(tap_frame.cur_rp_idx);
                                        }
                                        bool first_entry = !tap_frame.inline_asset_cleared;
                                        if (first_entry) {
                                            VkImageMemoryBarrier bs[2]{};
                                            VkImage ims[2] = {tap_asset_img, tap_asset_draw_img};
                                            for (uint32_t bi_i = 0; bi_i < 2u; ++bi_i) {
                                                bs[bi_i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, ims[bi_i],
                                                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                                            }
                                            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                                               0, 0, nullptr, 0, nullptr, 2, bs);
                                            tap_frame.inline_asset_cleared = true;
                                            tap_frame.inline_id_cleared = true;
                                        }
                                        VkRenderingAttachmentInfo asset_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                                        asset_att.imageView = tap_asset_view;
                                        asset_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                                        asset_att.loadOp = first_entry ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
                                        asset_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                                        asset_att.clearValue.color.uint32[0] = 0u; asset_att.clearValue.color.uint32[1] = 0u;
                                        asset_att.clearValue.color.uint32[2] = 0u; asset_att.clearValue.color.uint32[3] = 0u;

                                        cols.push_back(asset_att);
                                        if (has_draw_mrt) {
                                            VkRenderingAttachmentInfo draw_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                                            draw_att.imageView = tap_asset_draw_view;
                                            draw_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                                            draw_att.loadOp = tap_frame.inline_draw_cleared ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
                                            draw_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                                            draw_att.clearValue.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
                                            cols.push_back(draw_att);
                                            tap_frame.inline_draw_cleared = true;
                                        }
                                        ri.colorAttachmentCount = nc + (has_draw_mrt ? 2u : 1u);
                                        ri.pColorAttachments = cols.data();

                                        tap_frame.cur_rp_inline_id = true;
                                        tap_frame.cur_rp_orig_nc = nc;
                                        for (uint32_t k = 0; k < nc && k < SM_REPLAY_TAP_MAX_MRT; ++k) {
                                            tap_frame.cur_rp_orig_fmts[k] = (VkFormat)cur_rl.color_fmts[k];
                                        }
                                        tap_frame.cur_rp_dep_fmt = (VkFormat)cur_rl.depth_fmt;
                                        tap_frame.cur_rp_stn_fmt = has_stn ? (VkFormat)cur_rl.depth_fmt : VK_FORMAT_UNDEFINED;
                                        if (!is_res) tap_frame.inline_id_rps++;
                                        }
                                    }
                                }
                                // Universal Render-Graph BDA Taint: prepare intermediate RT output descriptor BEFORE CmdBeginRendering
                                tap_frame.cur_rp_tainted = false;
                                tap_frame.cur_gfx_pipe_tainted = false;
                                tap_frame.cur_rp_any_sw = false;
                                tap_frame.cur_rp_out_slice = {};
                                tap_frame.cur_rp_out_slice_fresh = false;
                                tap_frame.cur_rp_out_img_cnt = 0u;
                                if (__builtin_expect(taint_ready && !tap_frame.cur_rp_inline_id && !tap_frame.rps.empty(), 0)) {
                                    const auto& trl = tap_frame.rps.back();
                                    for (uint32_t k = 0; k < nc && k < SM_REPLAY_TAP_MAX_MRT; ++k) {
                                        if (trl.color_swapchain[k]) { tap_frame.cur_rp_any_sw = true; break; }
                                    }
                                    if (!tap_frame.cur_rp_any_sw && nc > 0u &&
                                        (!taint_dirty_gpu_bufs.empty() || !taint_dirty_imgs.empty())) {
                                        uint32_t out_cnt = 0u;
                                        for (uint32_t k = 0; k < nc && k < SM_REPLAY_TAP_MAX_MRT; ++k) {
                                            uint64_t ci = 0ull;
                                            if (col_vids[k]) {
                                                auto v2i = view_to_img_id.find(col_vids[k]);
                                                if (v2i != view_to_img_id.end()) ci = v2i->second;
                                            }
                                            if (ci) {
                                                if (cols[k].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
                                                    taint_on_img_clear(cb, ci, active_cr, &cur_cr);
                                                }
                                                tap_frame.cur_rp_out_imgs[out_cnt++] = ci;
                                            }
                                        }
                                        tap_frame.cur_rp_out_img_cnt = out_cnt;
                                        const uint32_t rw = trl.width, rh = trl.height;
                                        if (out_cnt > 0u && rw > 0u && rh > 0u && rw <= 8192u && rh <= 8192u) {
                                            // Reuse existing slice ONLY if all color attachments share the exact same slice & dimensions
                                            TaintImgSlice reuse_sl{};
                                            bool can_reuse = true;
                                            for (uint32_t k = 0; k < out_cnt; ++k) {
                                                auto sit = taint_img_slices.find(tap_frame.cur_rp_out_imgs[k]);
                                                if (sit == taint_img_slices.end() || sit->second.w != rw || sit->second.h != rh) {
                                                    can_reuse = false; break;
                                                }
                                                if (k == 0u) reuse_sl = sit->second;
                                                else if (sit->second.base_word != reuse_sl.base_word) { can_reuse = false; break; }
                                            }
                                            if (can_reuse && reuse_sl.base_word != 0u) {
                                                // Also verify no external image shares this slice unless all members are attached here
                                                auto rit = taint_slice_ref_cnt.find(reuse_sl.base_word);
                                                if (rit != taint_slice_ref_cnt.end() && rit->second > out_cnt) can_reuse = false;
                                            }
                                            if (can_reuse && reuse_sl.base_word != 0u) {
                                                tap_frame.cur_rp_out_slice = reuse_sl;
                                                tap_frame.cur_rp_out_slice_fresh = false;
                                            } else {
                                                const uint64_t n = (uint64_t)rw * (uint64_t)rh;
                                                if (taint_next_img_word + n <= (uint64_t)TAINT_IMG_PROV_WORDS) {
                                                    tap_frame.cur_rp_out_slice = {taint_next_img_word, rw, rh};
                                                    tap_frame.cur_rp_out_slice_fresh = true;
                                                    taint_next_img_word += (uint32_t)n;
                                                }
                                            }
                                            if (tap_frame.cur_rp_out_slice.base_word != 0u) {
                                                uint32_t desc[4] = {
                                                    tap_frame.cur_rp_out_slice.base_word,
                                                    tap_frame.cur_rp_out_slice.w,
                                                    tap_frame.cur_rp_out_slice.h,
                                                    0u
                                                };
                                                if (active_cr && CmdEndConditionalRenderingEXT) CmdEndConditionalRenderingEXT(cb);
                                                CmdUpdateBuffer(cb, taint_cur_out_rt_buf, 0, 16u, desc);
                                                VkMemoryBarrier umb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
                                                CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                                                   0, 1, &umb, 0, nullptr, 0, nullptr);
                                                if (active_cr && CmdBeginConditionalRenderingEXT) CmdBeginConditionalRenderingEXT(cb, &cur_cr);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        static const bool disable_rp7 = (getenv("SMRAST_NO_RP7") != nullptr && atoi(getenv("SMRAST_NO_RP7")) != 0);
                        if (__builtin_expect(!disable_rp7 && !is_vkd3d_trace && tap_norm && tap_frame.cur_rp_inline_id && tap_frame.cur_rp_orig_nc == 7u &&
                                             has_dep && !is_res && !is_susp, 0)) {
                            rp7_rec = true;
                            rp7_init_pipe = tap_frame.cur_gfx_pipe_id;
                            for (int si = 0; si < 4; ++si) { rp7_init_has_ds[si] = has_last_gfx_ds[si]; if (has_last_gfx_ds[si]) rp7_init_ds[si] = last_gfx_ds_cmds[si]; }
                            std::memcpy(rp7_init_vb, last_vb, sizeof(last_vb));
                            std::memcpy(rp7_init_vbo, last_vb_off, sizeof(last_vb_off));
                            rp7_init_has_ib = has_last_ib_cmd; if (has_last_ib_cmd) rp7_init_ib = last_ib_cmd;
                            rp7_init_has_vp = has_last_vp_cmd; if (has_last_vp_cmd) rp7_init_vp = last_vp_cmd;
                            rp7_init_has_sc = has_last_sc_cmd; if (has_last_sc_cmd) rp7_init_sc = last_sc_cmd;
                            rp7_ri = {VK_STRUCTURE_TYPE_RENDERING_INFO};
                            rp7_ri.renderArea = ri.renderArea;
                            rp7_ri.layerCount = ri.layerCount ? ri.layerCount : 1u;
                            rp7_ri.viewMask = ri.viewMask;
                            rp7_has_dep = true;
                            rp7_dep = dep;
                            rp7_dep.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                            rp7_dep.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
                            rp7_dep.resolveMode = VK_RESOLVE_MODE_NONE;
                            rp7_dep.resolveImageView = VK_NULL_HANDLE;
                            rp7_has_stn = (has_stn != 0);
                            if (rp7_has_stn) {
                                rp7_stn = stn;
                                rp7_stn.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                                rp7_stn.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
                                rp7_stn.resolveMode = VK_RESOLVE_MODE_NONE;
                                rp7_stn.resolveImageView = VK_NULL_HANDLE;
                            }
                            rp7_dep_fmt = tap_frame.cur_rp_dep_fmt;
                            rp7_cmds.clear();
                            rp7_dids.clear();
                        } else {
                            rp7_rec = false;
                        }
                        CmdBeginRendering(cb, &ri);
                        if (__builtin_expect(tap_norm && tap_frame.cur_rp_inline_id && tap_frame.cur_gfx_pipe_id != 0, 0)) {
                            VkPipeline ip = get_or_create_inline_asset_pipe(tap_frame.cur_gfx_pipe_id, tap_frame.cur_rp_orig_fmts,
                                tap_frame.cur_rp_orig_nc, tap_frame.cur_rp_dep_fmt, tap_frame.cur_rp_stn_fmt);
                            has_gfx_pipe = (ip != VK_NULL_HANDLE);
                            if (ip) CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, ip);
                        }
                    }
                    break;
                }
                case SmSecCmd::END_REND: {
                    if (__builtin_expect(tap_id, 0)) {
                        if (tap_frame.in_rp && tap_frame.id_target_rps.count(tap_frame.cur_rp_idx) != 0 && CmdEndRendering) {
                            CmdEndRendering(cb);
                        }
                        if (!tap_frame.cur_rp_suspended) tap_frame.in_rp = false;
                        break;
                    }
                    if (CmdEndRendering) CmdEndRendering(cb);
                    if (__builtin_expect(tap_norm && taint_ready && !tap_frame.cur_rp_suspended, 0)) {
                        if (tap_frame.cur_rp_tainted) {
                            if (active_cr && CmdEndConditionalRenderingEXT) CmdEndConditionalRenderingEXT(cb);
                            VkMemoryBarrier tmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
                            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                               0, 1, &tmb, 0, nullptr, 0, nullptr);
                            if (active_cr && CmdBeginConditionalRenderingEXT) CmdBeginConditionalRenderingEXT(cb, &cur_cr);
                        } else if (tap_frame.cur_rp_out_slice_fresh && tap_frame.cur_rp_out_slice.base_word != 0u) {
                            const uint32_t expected_end = tap_frame.cur_rp_out_slice.base_word +
                                                          tap_frame.cur_rp_out_slice.w * tap_frame.cur_rp_out_slice.h;
                            if (taint_next_img_word == expected_end) {
                                taint_next_img_word = tap_frame.cur_rp_out_slice.base_word;
                            }
                        }
                        tap_frame.cur_rp_tainted = false;
                        tap_frame.cur_gfx_pipe_tainted = false;
                        tap_frame.cur_rp_out_slice = {};
                        tap_frame.cur_rp_out_slice_fresh = false;
                        tap_frame.cur_rp_out_img_cnt = 0u;
                    }
                    if (__builtin_expect(tap_norm, 0) && !tap_frame.cur_rp_suspended) {
                        // Snapshot live VkDrawIndexedIndirectCommand structs before later passes reuse the indirect buffer
                        if (tap_frame.cur_rp_inline_id && !tap_frame.cur_rp_ind_ib_draws.empty() && CmdCopyBuffer) {
                            const VkDeviceSize align_off = (tap_frame.staging_cursor + 15ull) & ~15ull;
                            const VkDeviceSize need_bytes = (VkDeviceSize)tap_frame.cur_rp_ind_ib_draws.size() * 20ull;
                            if (ensure_tap_staging(align_off + need_bytes) && align_off + need_bytes <= tap_staging_cap) {
                                if (active_cr && CmdEndConditionalRenderingEXT) CmdEndConditionalRenderingEXT(cb);
                                VkMemoryBarrier imb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
                                CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                   0, 1, &imb, 0, nullptr, 0, nullptr);
                                VkDeviceSize cur_off = align_off;
                                for (auto& idr : tap_frame.cur_rp_ind_ib_draws) {
                                    VkBuffer ind_vk = lookup(bufs, idr.ind_buf_id);
                                    auto bsit = buf_sizes.find(idr.ind_buf_id);
                                    if (!ind_vk || bsit == buf_sizes.end() || idr.ind_off + 20ull > bsit->second) continue;
                                    idr.staging_off = cur_off;
                                    VkBufferCopy bc{idr.ind_off, cur_off, 20ull};
                                    CmdCopyBuffer(cb, ind_vk, tap_staging_buf, 1, &bc);
                                    tap_frame.ind_ib_copies.push_back(idr);
                                    cur_off += 20ull;
                                }
                                tap_frame.staging_cursor = (cur_off + 15ull) & ~15ull;
                                if (active_cr && CmdBeginConditionalRenderingEXT) CmdBeginConditionalRenderingEXT(cb, &cur_cr);
                            }
                            tap_frame.cur_rp_ind_ib_draws.clear();
                        }
                        if (rp7_rec) {
                            rp7_rec = false;
                            if (!rp7_dids.empty() && CmdBeginRendering && CmdEndRendering && tap_asset_draw_view && ensure_tap_id_fs()) {
                                if (active_cr && CmdEndConditionalRenderingEXT) CmdEndConditionalRenderingEXT(cb);
                                VkMemoryBarrier dmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT};
                                CmdPipelineBarrier(cb,
                                    VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                    VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                    0, 1, &dmb, 0, nullptr, 0, nullptr);
                                VkRenderingAttachmentInfo datt{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                                datt.imageView = tap_asset_draw_view;
                                datt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                                datt.loadOp = tap_frame.inline_draw_cleared ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
                                datt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                                datt.clearValue.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
                                tap_frame.inline_draw_cleared = true;
                                tap_frame.inline_7mrt_shadow_done = true;
                                rp7_ri.colorAttachmentCount = 1u;
                                rp7_ri.pColorAttachments = &datt;
                                rp7_ri.pDepthAttachment = rp7_has_dep ? &rp7_dep : nullptr;
                                rp7_ri.pStencilAttachment = rp7_has_stn ? &rp7_stn : nullptr;
                                CmdBeginRendering(cb, &rp7_ri);

                                bool sh_has_pipe = false;
                                if (rp7_init_pipe != 0ull) {
                                    VkPipeline idp = get_or_create_id_pipe(rp7_init_pipe, rp7_dep_fmt, true);
                                    sh_has_pipe = (idp != VK_NULL_HANDLE);
                                    if (idp) CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, idp);
                                }
                                auto emit_ds = [&](const SmSecCmd& c2) {
                                    VkPipelineLayout pl = lookup(pls, c2.h[0]);
                                    uint32_t cnt = c2.u[2];
                                    if (!pl || !cnt) return;
                                    scratch_ds.resize(cnt);
                                    const uint64_t* raw_s = reinterpret_cast<const uint64_t*>(c2.blob.data());
                                    for (uint32_t k = 0; k < cnt; ++k) scratch_ds[k] = lookup(dss, raw_s[k]);
                                    CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, c2.u[1], cnt, scratch_ds.data(),
                                                          (uint32_t)c2.dyn_offs.size(), c2.dyn_offs.empty() ? nullptr : c2.dyn_offs.data());
                                };
                                bool mod_ds[4]{false, false, false, false}, mod_vb = false, mod_ib = false, mod_vp = false, mod_sc = false, mod_vb2 = false;
                                for (const auto& sc : rp7_cmds) {
                                    if (sc.type == SmSecCmd::BIND_DS && sc.u[1] < 4u) {
                                        for (uint32_t k = 0; k < sc.u[2] && sc.u[1] + k < 4u; ++k) mod_ds[sc.u[1] + k] = true;
                                    } else if (sc.type == SmSecCmd::BIND_VB) mod_vb = true;
                                    else if (sc.type == SmSecCmd::BIND_VB2_STRIDE) mod_vb2 = true;
                                    else if (sc.type == SmSecCmd::BIND_IB) mod_ib = true;
                                    else if (sc.type == SmSecCmd::SET_VP) mod_vp = true;
                                    else if (sc.type == SmSecCmd::SET_SC) mod_sc = true;
                                }
                                for (int si = 0; si < 4; ++si) if (mod_ds[si] && rp7_init_has_ds[si]) emit_ds(rp7_init_ds[si]);
                                if (mod_vb && !mod_vb2) {
                                    for (uint32_t vi = 0; vi < 16u; ++vi) {
                                        if (rp7_init_vb[vi]) CmdBindVertexBuffers(cb, vi, 1, &rp7_init_vb[vi], &rp7_init_vbo[vi]);
                                    }
                                }
                                if (mod_ib && rp7_init_has_ib) {
                                    VkBuffer ib = lookup(bufs, rp7_init_ib.h[0]);
                                    if (ib) CmdBindIndexBuffer(cb, ib, rp7_init_ib.off[0], (VkIndexType)rp7_init_ib.u[0]);
                                }
                                if (mod_vp && rp7_init_has_vp && !rp7_init_vp.blob.empty()) {
                                    if (rp7_init_vp.u[2] == 1u && CmdSetViewportWithCount)
                                        CmdSetViewportWithCount(cb, rp7_init_vp.u[1], reinterpret_cast<const VkViewport*>(rp7_init_vp.blob.data()));
                                    else
                                        CmdSetViewport(cb, rp7_init_vp.u[0], rp7_init_vp.u[1], reinterpret_cast<const VkViewport*>(rp7_init_vp.blob.data()));
                                }
                                if (mod_sc && rp7_init_has_sc && !rp7_init_sc.blob.empty()) {
                                    if (rp7_init_sc.u[2] == 1u && CmdSetScissorWithCount)
                                        CmdSetScissorWithCount(cb, rp7_init_sc.u[1], reinterpret_cast<const VkRect2D*>(rp7_init_sc.blob.data()));
                                    else
                                        CmdSetScissor(cb, rp7_init_sc.u[0], rp7_init_sc.u[1], reinterpret_cast<const VkRect2D*>(rp7_init_sc.blob.data()));
                                }
                                VkBuffer sh_vb[16]{}; VkDeviceSize sh_vbo[16]{};
                                std::memcpy(sh_vb, rp7_init_vb, sizeof(sh_vb));
                                std::memcpy(sh_vbo, rp7_init_vbo, sizeof(sh_vbo));
                                size_t sh_di = 0u;
                                bool sh_cr = false;
                                auto set_sh_did = [&]() -> bool {
                                    if (sh_di >= rp7_dids.size()) return false;
                                    uint32_t did = rp7_dids[sh_di++];
                                    if (CmdSetBlendConstants) {
                                        float bc[4];
                                        sm_replay_tap_encode_draw_id_rgba(did, bc);
                                        CmdSetBlendConstants(cb, bc);
                                    }
                                    return sh_has_pipe;
                                };
                                for (const auto& sc : rp7_cmds) {
                                    switch (sc.type) {
                                        case SmSecCmd::BIND_PIPE: {
                                            VkPipeline idp = get_or_create_id_pipe(sc.h[0], rp7_dep_fmt, true);
                                            sh_has_pipe = (idp != VK_NULL_HANDLE);
                                            if (idp) CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, idp);
                                            break;
                                        }
                                        case SmSecCmd::BIND_DS: emit_ds(sc); break;
                                        case SmSecCmd::PUSH_CONST: {
                                            VkPipelineLayout pl = lookup(pls, sc.h[0]);
                                            if (pl && !sc.blob.empty()) {
                                                if (!bda_ranges.empty()) {
                                                    std::vector<uint8_t> tmp = sc.blob;
                                                    relocate_bda_bytes(tmp.data(), tmp.size());
                                                    CmdPushConstants(cb, pl, (VkShaderStageFlags)sc.u[0], sc.u[1], sc.u[2], tmp.data());
                                                } else {
                                                    CmdPushConstants(cb, pl, (VkShaderStageFlags)sc.u[0], sc.u[1], sc.u[2], sc.blob.data());
                                                }
                                            }
                                            break;
                                        }
                                        case SmSecCmd::SET_VP:
                                            if (!sc.blob.empty()) {
                                                if (sc.u[2] == 1u && CmdSetViewportWithCount)
                                                    CmdSetViewportWithCount(cb, sc.u[1], reinterpret_cast<const VkViewport*>(sc.blob.data()));
                                                else
                                                    CmdSetViewport(cb, sc.u[0], sc.u[1], reinterpret_cast<const VkViewport*>(sc.blob.data()));
                                            }
                                            break;
                                        case SmSecCmd::SET_SC:
                                            if (!sc.blob.empty()) {
                                                if (sc.u[2] == 1u && CmdSetScissorWithCount)
                                                    CmdSetScissorWithCount(cb, sc.u[1], reinterpret_cast<const VkRect2D*>(sc.blob.data()));
                                                else
                                                    CmdSetScissor(cb, sc.u[0], sc.u[1], reinterpret_cast<const VkRect2D*>(sc.blob.data()));
                                            }
                                            break;
                                        case SmSecCmd::SET_CULL: if (CmdSetCullMode) CmdSetCullMode(cb, (VkCullModeFlags)sc.u[0]); break;
                                        case SmSecCmd::SET_FF:   if (CmdSetFrontFace) CmdSetFrontFace(cb, (VkFrontFace)sc.u[0]); break;
                                        case SmSecCmd::SET_TOPO: if (CmdSetPrimitiveTopology) CmdSetPrimitiveTopology(cb, (VkPrimitiveTopology)sc.u[0]); break;
                                        case SmSecCmd::SET_DBIAS_EN: if (CmdSetDepthBiasEnable) CmdSetDepthBiasEnable(cb, sc.u[0]); break;
                                        case SmSecCmd::SET_DBIAS:  if (CmdSetDepthBias) CmdSetDepthBias(cb, sc.f[0], sc.f[1], sc.f[2]); break;
                                        case SmSecCmd::SET_DBIAS2:
                                            if (CmdSetDepthBias2EXT && has_dbias_ctrl) {
                                                VkDepthBiasRepresentationInfoEXT dri{VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT, nullptr,
                                                    (VkDepthBiasRepresentationEXT)sc.u[0], sc.u[1] ? VK_TRUE : VK_FALSE};
                                                VkDepthBiasInfoEXT dbi{VK_STRUCTURE_TYPE_DEPTH_BIAS_INFO_EXT, &dri, sc.f[0], sc.f[1], sc.f[2]};
                                                CmdSetDepthBias2EXT(cb, &dbi);
                                            } else if (CmdSetDepthBias) {
                                                CmdSetDepthBias(cb, sc.f[0], sc.f[1], sc.f[2]);
                                            }
                                            break;
                                        case SmSecCmd::SET_PREST: if (CmdSetPrimitiveRestartEnable) CmdSetPrimitiveRestartEnable(cb, sc.u[0]); break;
                                        case SmSecCmd::SET_LW:    if (CmdSetLineWidth) CmdSetLineWidth(cb, sc.f[0]); break;
                                        case SmSecCmd::SET_LSTIP: if (CmdSetLineStippleEXT) CmdSetLineStippleEXT(cb, sc.u[0], (uint16_t)sc.u[1]); break;
                                        case SmSecCmd::BIND_VB: {
                                            uint32_t first = sc.u[0], cnt = sc.u[1];
                                            const uint64_t* bs = reinterpret_cast<const uint64_t*>(sc.blob.data());
                                            const VkDeviceSize* offs = reinterpret_cast<const VkDeviceSize*>(sc.blob.data() + cnt * 8);
                                            scratch_vb.resize(cnt); scratch_vbo.resize(cnt);
                                            for (uint32_t k = 0; k < cnt; ++k) {
                                                VkBuffer b = lookup(bufs, bs[k]);
                                                scratch_vb[k] = b ? b : dummy_buf;
                                                scratch_vbo[k] = b ? offs[k] : 0;
                                                if (first + k < 16u) { sh_vb[first + k] = scratch_vb[k]; sh_vbo[first + k] = scratch_vbo[k]; }
                                            }
                                            CmdBindVertexBuffers(cb, first, cnt, scratch_vb.data(), scratch_vbo.data());
                                            break;
                                        }
                                        case SmSecCmd::BIND_VB2_STRIDE: {
                                            uint32_t first = sc.u[0], cnt = sc.u[1];
                                            bool has_st = (sc.u[2] != 0u || (sc.u[2] == 0u && sc.u[3] == 0u));
                                            bool has_sz = (sc.u[3] != 0u);
                                            size_t off = 0u;
                                            const VkDeviceSize* strides = nullptr;
                                            const VkDeviceSize* sizes = nullptr;
                                            if (has_st && cnt > 0 && sc.blob.size() >= off + cnt * sizeof(VkDeviceSize)) {
                                                strides = reinterpret_cast<const VkDeviceSize*>(sc.blob.data() + off); off += cnt * sizeof(VkDeviceSize);
                                            }
                                            if (has_sz && cnt > 0 && sc.blob.size() >= off + cnt * sizeof(VkDeviceSize)) {
                                                sizes = reinterpret_cast<const VkDeviceSize*>(sc.blob.data() + off);
                                            }
                                            if (CmdBindVertexBuffers2 && cnt > 0 && (strides || sizes)) {
                                                scratch_vb.resize(cnt); scratch_vbo.resize(cnt);
                                                for (uint32_t k = 0; k < cnt; ++k) {
                                                    scratch_vb[k] = (first + k < 16u && sh_vb[first + k]) ? sh_vb[first + k] : dummy_buf;
                                                    scratch_vbo[k] = (first + k < 16u) ? sh_vbo[first + k] : 0;
                                                }
                                                CmdBindVertexBuffers2(cb, first, cnt, scratch_vb.data(), scratch_vbo.data(), sizes, strides);
                                            }
                                            break;
                                        }
                                        case SmSecCmd::BIND_IB: {
                                            VkBuffer b = lookup(bufs, sc.h[0]);
                                            if (b) CmdBindIndexBuffer(cb, b, sc.off[0], (VkIndexType)sc.u[0]);
                                            break;
                                        }
                                        case SmSecCmd::BEGIN_COND_REND: {
                                            VkBuffer b = lookup(bufs, sc.h[0]);
                                            if (b && CmdBeginConditionalRenderingEXT && has_cond_rend) {
                                                VkConditionalRenderingBeginInfoEXT cr{VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT, nullptr,
                                                    b, sc.off[0], (VkConditionalRenderingFlagsEXT)sc.u[0]};
                                                CmdBeginConditionalRenderingEXT(cb, &cr);
                                                sh_cr = true;
                                            }
                                            break;
                                        }
                                        case SmSecCmd::END_COND_REND:
                                            if (CmdEndConditionalRenderingEXT && has_cond_rend && sh_cr) {
                                                CmdEndConditionalRenderingEXT(cb);
                                                sh_cr = false;
                                            }
                                            break;
                                        case SmSecCmd::DRAW:
                                            if (set_sh_did()) CmdDraw(cb, sc.u[0], sc.u[1], sc.u[2], sc.u[3]);
                                            break;
                                        case SmSecCmd::DRAW_IDX:
                                            if (set_sh_did()) CmdDrawIndexed(cb, sc.u[0], sc.u[1], sc.u[2], (int32_t)sc.u[3], sc.u[4]);
                                            break;
                                        case SmSecCmd::DRAW_IND: {
                                            VkBuffer b = lookup(bufs, sc.h[0]);
                                            if (set_sh_did() && b) CmdDrawIndirect(cb, b, sc.off[0], sc.u[0], sc.u[1]);
                                            break;
                                        }
                                        case SmSecCmd::DRAW_IDX_IND: {
                                            VkBuffer b = lookup(bufs, sc.h[0]);
                                            if (set_sh_did() && b) CmdDrawIndexedIndirect(cb, b, sc.off[0], sc.u[0], sc.u[1]);
                                            break;
                                        }
                                        case SmSecCmd::DRAW_IND_CNT: {
                                            VkBuffer b = lookup(bufs, sc.h[0]), cb_b = lookup(bufs, sc.h[1]);
                                            if (set_sh_did() && b && cb_b && CmdDrawIndirectCount)
                                                CmdDrawIndirectCount(cb, b, sc.off[0], cb_b, sc.off[1], sc.u[0], sc.u[1]);
                                            break;
                                        }
                                        case SmSecCmd::DRAW_IDX_IND_CNT: {
                                            VkBuffer b = lookup(bufs, sc.h[0]), cb_b = lookup(bufs, sc.h[1]);
                                            if (set_sh_did() && b && cb_b && CmdDrawIndexedIndirectCount)
                                                CmdDrawIndexedIndirectCount(cb, b, sc.off[0], cb_b, sc.off[1], sc.u[0], sc.u[1]);
                                            break;
                                        }
                                        case SmSecCmd::DRAW_MESH_TASKS:
                                            if (set_sh_did() && CmdDrawMeshTasksEXT && has_mesh) CmdDrawMeshTasksEXT(cb, sc.u[0], sc.u[1], sc.u[2]);
                                            break;
                                        case SmSecCmd::DRAW_MESH_TASKS_IND: {
                                            VkBuffer b = lookup(bufs, sc.h[0]);
                                            if (set_sh_did() && b && CmdDrawMeshTasksIndirectEXT && has_mesh)
                                                CmdDrawMeshTasksIndirectEXT(cb, b, sc.off[0], sc.u[0], sc.u[1]);
                                            break;
                                        }
                                        case SmSecCmd::DRAW_MESH_TASKS_IND_CNT: {
                                            VkBuffer b = lookup(bufs, sc.h[0]), cb_b = lookup(bufs, sc.h[1]);
                                            if (set_sh_did() && b && cb_b && CmdDrawMeshTasksIndirectCountEXT && has_mesh)
                                                CmdDrawMeshTasksIndirectCountEXT(cb, b, sc.off[0], cb_b, sc.off[1], sc.u[0], sc.u[1]);
                                            break;
                                        }
                                        default: break;
                                    }
                                }
                                if (sh_cr && CmdEndConditionalRenderingEXT) CmdEndConditionalRenderingEXT(cb);
                                CmdEndRendering(cb);
                                if (tap_frame.cur_gfx_pipe_id != 0ull) {
                                    VkPipeline orig_p = resolve_pipe(tap_frame.cur_gfx_pipe_id);
                                    if (orig_p) CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, orig_p);
                                }
                                if (has_last_bconst && CmdSetBlendConstants) CmdSetBlendConstants(cb, last_bconst);
                                if (active_cr && CmdBeginConditionalRenderingEXT) CmdBeginConditionalRenderingEXT(cb, &cur_cr);
                            }
                            rp7_cmds.clear();
                            rp7_dids.clear();
                        }
                        tap_on_rp_end(cb);
                    }
                    if (__builtin_expect(tap_on, 0) && !tap_frame.cur_rp_suspended) {
                        tap_frame.in_rp = false;
                        tap_frame.cur_rp_inline_id = false;
                    }
                    break;
                }
                case SmSecCmd::COPY_BUF: {
                    VkBuffer s = lookup(bufs, cmd.h[0]), d = lookup(bufs, cmd.h[1]);
                    if (s && d && cmd.u[0]) {
                        buf_content_ver[cmd.h[1]]++;
                        const auto* regs = reinterpret_cast<const VkBufferCopy*>(cmd.blob.data());
                        if (__builtin_expect(asset_tag_active, 0)) {
                            if (ib_slice_cached_bufs.count(cmd.h[1]) != 0u) {
                                for (uint32_t ri = 0; ri < cmd.u[0]; ++ri) {
                                    invalidate_ib_slice_cache_range(cmd.h[1], regs[ri].dstOffset, regs[ri].size);
                                }
                            }
                            size_t savail = 0;
                            const uint8_t* sp = get_buf_cpu_bytes(cmd.h[0], savail);
                            auto dsit = buf_sizes.find(cmd.h[1]);
                            if (sp && dsit != buf_sizes.end() && dsit->second <= 64ull * 1024ull * 1024ull) {
                                auto& dst_sh = buf_cpu_shadows[cmd.h[1]];
                                if (dst_sh.size() < (size_t)dsit->second) dst_sh.resize((size_t)dsit->second, 0u);
                                for (uint32_t ri = 0; ri < cmd.u[0]; ++ri) {
                                    if (regs[ri].srcOffset + regs[ri].size <= savail &&
                                        regs[ri].dstOffset + regs[ri].size <= dst_sh.size()) {
                                        std::memcpy(dst_sh.data() + regs[ri].dstOffset, sp + regs[ri].srcOffset, (size_t)regs[ri].size);
                                    }
                                }
                            }
                        }
                        CmdCopyBuffer(cb, s, d, cmd.u[0], regs);
                    }
                    break;
                }
                case SmSecCmd::COPY_BUF_TO_IMG: {
                    VkBuffer s = lookup(bufs, cmd.h[0]); VkImage d = lookup(imgs, cmd.h[1]);
                    if (s && d && cmd.u[1]) {
                        const auto* regs = reinterpret_cast<const VkBufferImageCopy*>(cmd.blob.data());
                        if (__builtin_expect(asset_tag_active, 0)) {
                            tag_copy_buf_to_img_assets(cmd.h[0], cmd.h[1], cmd.u[1], regs);
                        }
                        CmdCopyBufferToImage(cb, s, d, (VkImageLayout)cmd.u[0], cmd.u[1], regs);
                    }
                    break;
                }
                case SmSecCmd::COPY_IMG_TO_BUF: {
                    VkImage s = lookup(imgs, cmd.h[0]); VkBuffer d = lookup(bufs, cmd.h[1]);
                    if (s && d && cmd.u[1]) CmdCopyImageToBuffer(cb, s, (VkImageLayout)cmd.u[0], d, cmd.u[1], reinterpret_cast<const VkBufferImageCopy*>(cmd.blob.data()));
                    break;
                }
                case SmSecCmd::FILL_BUF: {
                    VkBuffer b = lookup(bufs, cmd.h[0]);
                    if (b) { buf_content_ver[cmd.h[0]]++; CmdFillBuffer(cb, b, cmd.off[0], cmd.off[1], cmd.u[0]); }
                    break;
                }
                case SmSecCmd::UPD_BUF: {
                    VkBuffer b = lookup(bufs, cmd.h[0]);
                    if (b && !cmd.blob.empty()) { buf_content_ver[cmd.h[0]]++; CmdUpdateBuffer(cb, b, cmd.off[0], cmd.off[1], cmd.blob.data()); }
                    break;
                }
                case SmSecCmd::CLEAR_ATT: {
                    uint32_t ac = cmd.u[0], rc = cmd.u[1];
                    if (ac && rc) {
                        const auto* atts = reinterpret_cast<const VkClearAttachment*>(cmd.blob.data());
                        const auto* rects = reinterpret_cast<const VkClearRect*>(cmd.blob.data() + ac * sizeof(VkClearAttachment));
                        CmdClearAttachments(cb, ac, atts, rc, rects);
                    }
                    break;
                }
                case SmSecCmd::CLR_COL: {
                    VkImage im = lookup(imgs, cmd.h[0]);
                    if (asset_tag_active) {
                        auto mit = img_metas.find(cmd.h[0]);
                        if (mit != img_metas.end()) mit->second.write_ops |= (1u << 6u);
                    }
                    if (__builtin_expect(tap_norm && taint_ready, 0)) {
                        taint_on_img_clear(cb, cmd.h[0], active_cr, &cur_cr);
                    }
                    if (im && cmd.u[1]) {
                        CmdClearColorImage(cb, im, (VkImageLayout)cmd.u[0],
                            reinterpret_cast<const VkClearColorValue*>(cmd.blob.data()), cmd.u[1],
                            reinterpret_cast<const VkImageSubresourceRange*>(cmd.blob.data() + sizeof(VkClearColorValue)));
                    }
                    break;
                }
                case SmSecCmd::CLR_DEP: {
                    VkImage im = lookup(imgs, cmd.h[0]);
                    if (im && cmd.u[1]) {
                        CmdClearDepthStencilImage(cb, im, (VkImageLayout)cmd.u[0],
                            reinterpret_cast<const VkClearDepthStencilValue*>(cmd.blob.data()), cmd.u[1],
                            reinterpret_cast<const VkImageSubresourceRange*>(cmd.blob.data() + sizeof(VkClearDepthStencilValue)));
                    }
                    break;
                }
                case SmSecCmd::BLIT_IMG: {
                    VkImage s = lookup(imgs, cmd.h[0]), d = lookup(imgs, cmd.h[1]);
                    if (asset_tag_active) {
                        auto mit = img_metas.find(cmd.h[1]);
                        if (mit != img_metas.end()) mit->second.write_ops |= (1u << 2u);
                    }
                    if (s && d && cmd.u[2]) {
                        CmdBlitImage(cb, s, (VkImageLayout)cmd.u[0], d, (VkImageLayout)cmd.u[1], cmd.u[2],
                            reinterpret_cast<const VkImageBlit*>(cmd.blob.data()), (VkFilter)cmd.u[3]);
                    }
                    break;
                }
                case SmSecCmd::COPY_IMG: {
                    VkImage s = lookup(imgs, cmd.h[0]), d = lookup(imgs, cmd.h[1]);
                    if (asset_tag_active) {
                        auto mit = img_metas.find(cmd.h[1]);
                        if (mit != img_metas.end()) mit->second.write_ops |= (1u << 1u);
                        auto sit = img_content_hash.find(cmd.h[0]);
                        if (sit != img_content_hash.end() && sit->second != 0ull) {
                            const uint32_t sdim = img_content_hash_dim[cmd.h[0]];
                            const uint8_t sdeg = img_content_hash_degen[cmd.h[0]];
                            uint32_t& ddim = img_content_hash_dim[cmd.h[1]];
                            uint8_t& ddeg = img_content_hash_degen[cmd.h[1]];
                            if (should_replace_content_hash(ddim, ddeg, sdim, sdeg)) {
                                img_content_hash[cmd.h[1]] = sit->second;
                                ddim = sdim;
                                ddeg = sdeg;
                            }
                            auto sait = img_asset_id.find(cmd.h[0]);
                            if (sait != img_asset_id.end() && sait->second != 0u && img_asset_id[cmd.h[1]] == 0u) {
                                img_asset_id[cmd.h[1]] = sait->second;
                            }
                        }
                    }
                    if (s && d && cmd.u[2] && CmdCopyImage) {
                        CmdCopyImage(cb, s, (VkImageLayout)cmd.u[0], d, (VkImageLayout)cmd.u[1], cmd.u[2],
                            reinterpret_cast<const VkImageCopy*>(cmd.blob.data()));
                    }
                    break;
                }
                case SmSecCmd::RESOLVE_IMG: {
                    VkImage s = lookup(imgs, cmd.h[0]), d = lookup(imgs, cmd.h[1]);
                    if (asset_tag_active) {
                        auto mit = img_metas.find(cmd.h[1]);
                        if (mit != img_metas.end()) mit->second.write_ops |= (1u << 3u);
                    }
                    if (s && d && cmd.u[2] && CmdResolveImage) {
                        CmdResolveImage(cb, s, (VkImageLayout)cmd.u[0], d, (VkImageLayout)cmd.u[1], cmd.u[2],
                            reinterpret_cast<const VkImageResolve*>(cmd.blob.data()));
                    }
                    break;
                }
                case SmSecCmd::BARRIER: {
                    // Per Vulkan spec (VK_EXT_conditional_rendering), pipeline barriers always execute
                    // unconditionally. Temporarily pausing/resuming conditional rendering around barriers
                    // is 100% spec-equivalent and avoids an NVIDIA Blackwell driver deadlock when a
                    // barrier immediately follows a conditional vkCmdDispatch.
                    struct CrBarrierGuard {
                        VkCommandBuffer cb; bool active;
                        PFN_vkCmdEndConditionalRenderingEXT pEnd;
                        PFN_vkCmdBeginConditionalRenderingEXT pBeg;
                        const VkConditionalRenderingBeginInfoEXT* cr;
                        CrBarrierGuard(VkCommandBuffer c, bool a, PFN_vkCmdEndConditionalRenderingEXT e,
                                       PFN_vkCmdBeginConditionalRenderingEXT b, const VkConditionalRenderingBeginInfoEXT* i)
                            : cb(c), active(a), pEnd(e), pBeg(b), cr(i) { if (active && pEnd) pEnd(cb); }
                        ~CrBarrierGuard() { if (active && pBeg) pBeg(cb, cr); }
                    } _crg(cb, active_cr, CmdEndConditionalRenderingEXT, CmdBeginConditionalRenderingEXT, &cur_cr);
                    if (cmd.u[6] == 1u) {
                        uint32_t mbc = cmd.u[3], bbc = cmd.u[4], ibc = cmd.u[5];
                        size_t need = mbc * sizeof(VkMemoryBarrier) + bbc * sizeof(VkBufferMemoryBarrier) + ibc * sizeof(VkImageMemoryBarrier);
                        if (cmd.blob.size() >= need) {
                            const uint8_t* p = cmd.blob.data();
                            std::vector<VkMemoryBarrier> mbs(mbc);
                            if (mbc) { std::memcpy(mbs.data(), p, mbc * sizeof(VkMemoryBarrier)); p += mbc * sizeof(VkMemoryBarrier); }
                            for (auto& m : mbs) m.pNext = nullptr;
                            std::vector<VkBufferMemoryBarrier> bbs; bbs.reserve(bbc);
                            for (uint32_t k = 0; k < bbc; ++k) {
                                VkBufferMemoryBarrier b{}; std::memcpy(&b, p, sizeof(b)); p += sizeof(b);
                                b.pNext = nullptr;
                                b.buffer = lookup(bufs, (uint64_t)(uintptr_t)b.buffer);
                                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                if (b.buffer) bbs.push_back(b);
                            }
                            std::vector<VkImageMemoryBarrier> ibs; ibs.reserve(ibc);
                            for (uint32_t k = 0; k < ibc; ++k) {
                                VkImageMemoryBarrier im{}; std::memcpy(&im, p, sizeof(im)); p += sizeof(im);
                                im.pNext = nullptr;
                                const uint64_t raw_iid = (uint64_t)(uintptr_t)im.image;
                                im.image = lookup(imgs, raw_iid);
                                im.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                im.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                if (im.image) {
                                    set_img_layout_range(im.image, im.subresourceRange, im.newLayout);
                                    if (__builtin_expect(asset_tag_active, 0) &&
                                        im.newLayout == VK_IMAGE_LAYOUT_GENERAL &&
                                        (im.dstAccessMask & VK_ACCESS_SHADER_WRITE_BIT) != 0u) {
                                        auto imit = img_metas.find(raw_iid);
                                        if (imit != img_metas.end() && (imit->second.orig_usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u)
                                            imit->second.write_ops |= (1u << 5u);
                                    }
                                    ibs.push_back(im);
                                }
                            }
                            CmdPipelineBarrier(cb, (VkPipelineStageFlags)cmd.u[0], (VkPipelineStageFlags)cmd.u[1],
                                               (VkDependencyFlags)cmd.u[2],
                                               (uint32_t)mbs.size(), mbs.empty() ? nullptr : mbs.data(),
                                               (uint32_t)bbs.size(), bbs.empty() ? nullptr : bbs.data(),
                                               (uint32_t)ibs.size(), ibs.empty() ? nullptr : ibs.data());
                            break;
                        }
                    } else if (cmd.u[6] == 2u) {
                        uint32_t mbc = cmd.u[3], bbc = cmd.u[4], ibc = cmd.u[5];
                        size_t need = mbc * sizeof(VkMemoryBarrier2) + bbc * sizeof(VkBufferMemoryBarrier2) + ibc * sizeof(VkImageMemoryBarrier2);
                        if (cmd.blob.size() >= need) {
                            const uint8_t* p = cmd.blob.data();
                            std::vector<VkMemoryBarrier2> mbs(mbc);
                            if (mbc) { std::memcpy(mbs.data(), p, mbc * sizeof(VkMemoryBarrier2)); p += mbc * sizeof(VkMemoryBarrier2); }
                            for (auto& m : mbs) m.pNext = nullptr;
                            std::vector<VkBufferMemoryBarrier2> bbs; bbs.reserve(bbc);
                            for (uint32_t k = 0; k < bbc; ++k) {
                                VkBufferMemoryBarrier2 b{}; std::memcpy(&b, p, sizeof(b)); p += sizeof(b);
                                b.pNext = nullptr;
                                b.buffer = lookup(bufs, (uint64_t)(uintptr_t)b.buffer);
                                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                if (b.buffer) bbs.push_back(b);
                            }
                            std::vector<VkImageMemoryBarrier2> ibs; ibs.reserve(ibc);
                            for (uint32_t k = 0; k < ibc; ++k) {
                                VkImageMemoryBarrier2 im{}; std::memcpy(&im, p, sizeof(im)); p += sizeof(im);
                                im.pNext = nullptr;
                                const uint64_t raw_iid = (uint64_t)(uintptr_t)im.image;
                                im.image = lookup(imgs, raw_iid);
                                im.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                im.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                if (im.image) {
                                    set_img_layout_range(im.image, im.subresourceRange, im.newLayout);
                                    if (__builtin_expect(asset_tag_active, 0) &&
                                        im.newLayout == VK_IMAGE_LAYOUT_GENERAL &&
                                        (im.dstAccessMask & (VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)) != 0ull) {
                                        auto imit = img_metas.find(raw_iid);
                                        if (imit != img_metas.end() && (imit->second.orig_usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u)
                                            imit->second.write_ops |= (1u << 5u);
                                    }
                                    ibs.push_back(im);
                                }
                            }
                            if (CmdPipelineBarrier2 && has_sync2) {
                                VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                                di.dependencyFlags = (VkDependencyFlags)cmd.u[2];
                                di.memoryBarrierCount = (uint32_t)mbs.size();
                                di.pMemoryBarriers = mbs.empty() ? nullptr : mbs.data();
                                di.bufferMemoryBarrierCount = (uint32_t)bbs.size();
                                di.pBufferMemoryBarriers = bbs.empty() ? nullptr : bbs.data();
                                di.imageMemoryBarrierCount = (uint32_t)ibs.size();
                                di.pImageMemoryBarriers = ibs.empty() ? nullptr : ibs.data();
                                CmdPipelineBarrier2(cb, &di);
                                break;
                            } else {
                                std::vector<VkImageMemoryBarrier> ib1; ib1.reserve(ibs.size());
                                for (const auto& im : ibs) {
                                    ib1.push_back({VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                        VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                        im.oldLayout, im.newLayout, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                        im.image, im.subresourceRange});
                                }
                                VkMemoryBarrier mb1{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                    VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                                CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                   (VkDependencyFlags)cmd.u[2], 1, &mb1, 0, nullptr,
                                                   (uint32_t)ib1.size(), ib1.empty() ? nullptr : ib1.data());
                                break;
                            }
                        }
                    }
                    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT};
                    CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                    break;
                }
                case SmSecCmd::PUSH_DESC: {
                    if (CmdPushDescriptorSetKHR && cmd.u[2] > 0 && cmd.blob.size() >= cmd.u[2] * sizeof(VkWriteDescriptorSet)) {
                        VkPipelineLayout pl = lookup(pls, cmd.h[0]);
                        uint32_t wc = cmd.u[2];
                        uint64_t push_snap_id = 0ull;
                        const bool track_push_img = (tap_cfg.asset_mrt_enabled && tap_frame.active &&
                            cmd.u[0] == (uint32_t)VK_PIPELINE_BIND_POINT_GRAPHICS && cmd.u[1] < 4u);
                        if (track_push_img) {
                            push_snap_id = 0x8000000000000000ull | (++tap_frame.ds_snap_seq);
                            uint64_t prev_id = tap_frame.cur_bound_ds[cmd.u[1]];
                            if (prev_id != 0ull) {
                                if ((prev_id & 0x8000000000000000ull) != 0ull) {
                                    auto pit = tap_frame.ds_snaps.find(prev_id);
                                    if (pit != tap_frame.ds_snaps.end()) tap_frame.ds_snaps[push_snap_id] = pit->second;
                                } else {
                                    auto pit = ds_img_views.find(prev_id);
                                    if (pit != ds_img_views.end()) tap_frame.ds_snaps[push_snap_id] = pit->second;
                                }
                            }
                            tap_frame.cur_bound_ds[cmd.u[1]] = push_snap_id;
                        }
                        std::vector<VkWriteDescriptorSet> ws(wc), out_ws;
                        std::memcpy(ws.data(), cmd.blob.data(), wc * sizeof(VkWriteDescriptorSet));
                        size_t off = wc * sizeof(VkWriteDescriptorSet);
                        std::vector<std::vector<VkDescriptorBufferInfo>> bis(wc);
                        std::vector<std::vector<VkDescriptorImageInfo>> iis(wc);
                        std::vector<std::vector<VkBufferView>> tvs(wc);
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                        std::vector<std::vector<VkAccelerationStructureKHR>> as_lists(wc);
                        std::vector<VkWriteDescriptorSetAccelerationStructureKHR> as_writes(wc);
#endif
                        for (uint32_t k = 0; k < wc; ++k) {
                            bool has_as_w = (ws[k].pNext == (const void*)(uintptr_t)1u);
                            ws[k].pNext = nullptr;
                            ws[k].dstSet = VK_NULL_HANDLE;
                            uint32_t dc = ws[k].descriptorCount;
                            bool has_i = (ws[k].pImageInfo != nullptr);
                            bool has_b = (ws[k].pBufferInfo != nullptr);
                            bool has_t = (ws[k].pTexelBufferView != nullptr);
                            ws[k].pImageInfo = nullptr; ws[k].pBufferInfo = nullptr; ws[k].pTexelBufferView = nullptr;
                            if (has_as_w && off + dc * sizeof(uint64_t) <= cmd.blob.size()) {
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                                as_lists[k].resize(dc);
                                for (uint32_t j = 0; j < dc; ++j) {
                                    uint64_t r_as = 0;
                                    std::memcpy(&r_as, cmd.blob.data() + off, 8); off += 8;
                                    as_lists[k][j] = r_as ? lookup(asses, r_as) : VK_NULL_HANDLE;
                                }
                                if (has_as && dc > 0) {
                                    as_writes[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR, nullptr, dc, as_lists[k].data()};
                                    ws[k].pNext = &as_writes[k];
                                    out_ws.push_back(ws[k]);
                                }
#else
                                off += dc * sizeof(uint64_t);
#endif
                            } else if (has_i && off + dc * sizeof(VkDescriptorImageInfo) <= cmd.blob.size()) {
                                iis[k].resize(dc);
                                std::memcpy(iis[k].data(), cmd.blob.data() + off, dc * sizeof(VkDescriptorImageInfo));
                                off += dc * sizeof(VkDescriptorImageInfo);
                                for (uint32_t j = 0; j < dc; ++j) {
                                    uint64_t r_smp = (uint64_t)(uintptr_t)iis[k][j].sampler;
                                    uint64_t r_iv  = (uint64_t)(uintptr_t)iis[k][j].imageView;
                                    if (track_push_img && push_snap_id && ws[k].descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER) {
                                        auto& pv = tap_frame.ds_snaps[push_snap_id][ws[k].dstBinding];
                                        const size_t idx_p = (size_t)ws[k].dstArrayElement + j;
                                        if (pv.size() <= idx_p) pv.resize(idx_p + 1u, 0ull);
                                        pv[idx_p] = r_iv;
                                    }
                                    VkSampler smp = r_smp ? lookup(samps, r_smp) : VK_NULL_HANDLE;
                                    VkImageView iv = r_iv ? lookup(views, r_iv) : VK_NULL_HANDLE;
                                    if (r_iv && !iv) stat_missing_handle++;
                                    if (ws[k].descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER) {
                                        iis[k][j].sampler = smp ? smp : dummy_samp;
                                        iis[k][j].imageView = VK_NULL_HANDLE;
                                    } else if (ws[k].descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
                                        iis[k][j].sampler = smp ? smp : dummy_samp;
                                        iis[k][j].imageView = iv ? iv : ((r_iv == 0 && has_null_desc) ? VK_NULL_HANDLE : dummy_view);
                                    } else {
                                        iis[k][j].sampler = VK_NULL_HANDLE;
                                        iis[k][j].imageView = iv ? iv : ((r_iv == 0 && has_null_desc) ? VK_NULL_HANDLE : dummy_view);
                                    }
                                    if (iis[k][j].imageLayout == VK_IMAGE_LAYOUT_UNDEFINED) iis[k][j].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                                }
                                ws[k].pImageInfo = iis[k].data();
                                if (dc > 0) out_ws.push_back(ws[k]);
                            } else if (has_b && off + dc * sizeof(VkDescriptorBufferInfo) <= cmd.blob.size()) {
                                bis[k].resize(dc);
                                std::memcpy(bis[k].data(), cmd.blob.data() + off, dc * sizeof(VkDescriptorBufferInfo));
                                off += dc * sizeof(VkDescriptorBufferInfo);
                                for (uint32_t j = 0; j < dc; ++j) {
                                    uint64_t r_b = (uint64_t)(uintptr_t)bis[k][j].buffer;
                                    VkBuffer b = r_b ? lookup(bufs, r_b) : VK_NULL_HANDLE;
                                    if (b) bis[k][j].buffer = b;
                                    else if (r_b == 0 && has_null_desc) { bis[k][j].buffer = VK_NULL_HANDLE; bis[k][j].offset = 0; bis[k][j].range = VK_WHOLE_SIZE; }
                                    else { if (r_b) stat_missing_handle++; bis[k][j].buffer = dummy_buf; bis[k][j].offset = 0; bis[k][j].range = 256; }
                                }
                                ws[k].pBufferInfo = bis[k].data();
                                if (dc > 0) out_ws.push_back(ws[k]);
                            } else if (has_t && off + dc * sizeof(VkBufferView) <= cmd.blob.size()) {
                                tvs[k].resize(dc);
                                std::memcpy(tvs[k].data(), cmd.blob.data() + off, dc * sizeof(VkBufferView));
                                off += dc * sizeof(VkBufferView);
                                for (uint32_t j = 0; j < dc; ++j) {
                                    uint64_t r_bv = (uint64_t)(uintptr_t)tvs[k][j];
                                    VkBufferView bv = r_bv ? lookup(bviews, r_bv) : VK_NULL_HANDLE;
                                    if (r_bv && !bv) stat_missing_handle++;
                                    tvs[k][j] = bv ? bv : ((r_bv == 0 && has_null_desc) ? VK_NULL_HANDLE : dummy_bview);
                                }
                                ws[k].pTexelBufferView = tvs[k].data();
                                if (dc > 0) out_ws.push_back(ws[k]);
                            }
                        }
                        if (pl && !out_ws.empty()) CmdPushDescriptorSetKHR(cb, (VkPipelineBindPoint)cmd.u[0], pl, cmd.u[1], (uint32_t)out_ws.size(), out_ws.data());
                    }
                    break;
                }
                // v4.0 QueryPool Commands
                case SmSecCmd::RESET_QPOOL: {
                    VkQueryPool qp = lookup(qpools, cmd.h[0]);
                    if (qp && CmdResetQueryPool) { CmdResetQueryPool(cb, qp, cmd.u[0], cmd.u[1]); stat_qpool_ops++; }
                    break;
                }
                case SmSecCmd::BEGIN_Q: {
                    VkQueryPool qp = lookup(qpools, cmd.h[0]);
                    if (qp && CmdBeginQuery) { CmdBeginQuery(cb, qp, cmd.u[0], (VkQueryControlFlags)cmd.u[1]); stat_qpool_ops++; }
                    break;
                }
                case SmSecCmd::END_Q: {
                    VkQueryPool qp = lookup(qpools, cmd.h[0]);
                    if (qp && CmdEndQuery) { CmdEndQuery(cb, qp, cmd.u[0]); stat_qpool_ops++; }
                    break;
                }
                case SmSecCmd::BEGIN_Q_IDX: {
                    VkQueryPool qp = lookup(qpools, cmd.h[0]);
                    if (qp && CmdBeginQueryIndexedEXT) { CmdBeginQueryIndexedEXT(cb, qp, cmd.u[0], (VkQueryControlFlags)cmd.u[1], cmd.u[2]); stat_qpool_ops++; }
                    break;
                }
                case SmSecCmd::END_Q_IDX: {
                    VkQueryPool qp = lookup(qpools, cmd.h[0]);
                    if (qp && CmdEndQueryIndexedEXT) { CmdEndQueryIndexedEXT(cb, qp, cmd.u[0], cmd.u[1]); stat_qpool_ops++; }
                    break;
                }
                case SmSecCmd::COPY_QPOOL_RES: {
                    VkQueryPool qp = lookup(qpools, cmd.h[0]);
                    VkBuffer dst = lookup(bufs, cmd.h[1]);
                    if (qp && dst && CmdCopyQueryPoolResults) {
                        CmdCopyQueryPoolResults(cb, qp, cmd.u[0], cmd.u[1], dst, cmd.off[0], cmd.off[1], (VkQueryResultFlags)cmd.u[2]);
                        stat_qpool_ops++;
                    }
                    break;
                }
                case SmSecCmd::WRITE_TS: {
                    VkQueryPool qp = lookup(qpools, cmd.h[0]);
                    if (qp && CmdWriteTimestamp) { CmdWriteTimestamp(cb, (VkPipelineStageFlagBits)cmd.u[0], qp, cmd.u[1]); stat_qpool_ops++; }
                    break;
                }
                case SmSecCmd::WRITE_TS2: {
                    VkQueryPool qp = lookup(qpools, cmd.h[0]);
                    if (qp) {
                        if (CmdWriteTimestamp2 && has_sync2) { CmdWriteTimestamp2(cb, (VkPipelineStageFlags2)cmd.off[0], qp, cmd.u[0]); stat_qpool_ops++; }
                        else if (CmdWriteTimestamp) { CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qp, cmd.u[0]); stat_qpool_ops++; }
                    }
                    break;
                }
                // v4.0 Ray Tracing (AS + TraceRays) & Micromap Commands
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                case SmSecCmd::BUILD_AS:
                case SmSecCmd::BUILD_AS_IND: {
                    if (has_as && CmdBuildAccelerationStructuresKHR && !cmd.blob.empty()) {
                        auto reloc_bda = [&](uint64_t a) -> uint64_t {
                            if (!a || bda_ranges.empty()) return a;
                            for (const auto& r : bda_ranges)
                                if (a >= r.rec_start && a < r.rec_end) return r.live_start + (a - r.rec_start);
                            return a;
                        };
                        Cursor bc{cmd.blob.data(), cmd.blob.size(), 0, true};
                        uint32_t icnt = cmd.u[0];
                        std::vector<VkAccelerationStructureBuildGeometryInfoKHR> b_infos;
                        std::vector<std::vector<VkAccelerationStructureGeometryKHR>> b_geoms(icnt);
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
                        std::vector<std::vector<VkAccelerationStructureTrianglesOpacityMicromapEXT>> b_omms(icnt);
#endif
                        std::vector<std::vector<VkAccelerationStructureBuildRangeInfoKHR>> b_ranges(icnt);
                        std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> p_ranges;
                        std::vector<VkDeviceAddress> ind_addrs;
                        std::vector<uint32_t> ind_strides;
                        std::vector<std::vector<uint32_t>> max_prims(icnt);
                        std::vector<const uint32_t*> p_max_prims;
                        b_infos.reserve(icnt);
                        VkDeviceSize max_scratch_need = 0;
                        for (uint32_t i = 0; i < icnt && bc.ok; ++i) {
                            VkAccelerationStructureBuildGeometryInfoKHR bi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
                            bi.type = (VkAccelerationStructureTypeKHR)bc.u32();
                            bi.flags = (VkBuildAccelerationStructureFlagsKHR)bc.u32();
                            bi.mode = (VkBuildAccelerationStructureModeKHR)bc.u32();
                            uint64_t r_src = bc.u64(), r_dst = bc.u64(), r_scr = bc.u64();
                            bi.srcAccelerationStructure = r_src ? lookup(asses, r_src) : VK_NULL_HANDLE;
                            bi.dstAccelerationStructure = r_dst ? lookup(asses, r_dst) : VK_NULL_HANDLE;
                            bi.scratchData.deviceAddress = reloc_bda(r_scr);
                            uint32_t gc = bc.u32();
                            b_geoms[i].resize(gc);
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
                            b_omms[i].resize(gc);
#endif
                            for (uint32_t g = 0; g < gc && bc.ok; ++g) {
                                auto& gm = b_geoms[i][g];
                                gm = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
                                gm.geometryType = (VkGeometryTypeKHR)bc.u32();
                                gm.flags = (VkGeometryFlagsKHR)bc.u32();
                                if (gm.geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
                                    auto& t = gm.geometry.triangles;
                                    t.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                                    t.vertexFormat = (VkFormat)bc.u32();
                                    t.vertexData.deviceAddress = reloc_bda(bc.u64());
                                    t.vertexStride = bc.u64();
                                    t.maxVertex = bc.u32();
                                    t.indexType = (VkIndexType)bc.u32();
                                    t.indexData.deviceAddress = reloc_bda(bc.u64());
                                    t.transformData.deviceAddress = reloc_bda(bc.u64());
                                    uint8_t has_omm_g = bc.u8();
                                    if (has_omm_g) {
                                        uint64_t mm_id = bc.u64();
                                        uint32_t it = bc.u32();
                                        uint64_t ib_a = reloc_bda(bc.u64());
                                        uint64_t ib_s = bc.u64();
                                        uint32_t bt = bc.u32();
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
                                        if (has_omm) {
                                            auto& o = b_omms[i][g];
                                            o = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT};
                                            o.micromap = mm_id ? lookup(micromaps, mm_id) : VK_NULL_HANDLE;
                                            o.indexType = (VkIndexType)it;
                                            o.indexBuffer.deviceAddress = ib_a;
                                            o.indexStride = ib_s;
                                            o.baseTriangle = bt;
                                            t.pNext = &o;
                                        }
#else
                                        (void)mm_id; (void)it; (void)ib_a; (void)ib_s; (void)bt;
#endif
                                    }
                                } else if (gm.geometryType == VK_GEOMETRY_TYPE_AABBS_KHR) {
                                    auto& a = gm.geometry.aabbs;
                                    a.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
                                    a.data.deviceAddress = reloc_bda(bc.u64());
                                    a.stride = bc.u64();
                                } else if (gm.geometryType == VK_GEOMETRY_TYPE_INSTANCES_KHR) {
                                    auto& in = gm.geometry.instances;
                                    in.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
                                    in.arrayOfPointers = bc.u32() ? VK_TRUE : VK_FALSE;
                                    in.data.deviceAddress = reloc_bda(bc.u64());
                                }
                            }
                            bi.geometryCount = gc;
                            bi.pGeometries = gc ? b_geoms[i].data() : nullptr;
                            if (cmd.type == SmSecCmd::BUILD_AS) {
                                b_ranges[i].resize(gc);
                                if (gc) {
                                    const uint8_t* rp = bc.bytes(gc * sizeof(VkAccelerationStructureBuildRangeInfoKHR));
                                    if (rp) std::memcpy(b_ranges[i].data(), rp, gc * sizeof(VkAccelerationStructureBuildRangeInfoKHR));
                                }
                                if (bi.dstAccelerationStructure) {
                                    if (GetAccelerationStructureBuildSizesKHR && gc > 0) {
                                        std::vector<uint32_t> pc(gc);
                                        for (uint32_t g = 0; g < gc; ++g) pc[g] = b_ranges[i][g].primitiveCount;
                                        VkAccelerationStructureBuildSizesInfoKHR si{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
                                        GetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bi, pc.data(), &si);
                                        VkDeviceSize need = (bi.mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR) ? si.updateScratchSize : si.buildScratchSize;
                                        if (need > max_scratch_need) max_scratch_need = need;
                                    }
                                    b_infos.push_back(bi);
                                    p_ranges.push_back(b_ranges[i].data());
                                }
                            } else {
                                uint64_t ia = reloc_bda(bc.u64());
                                uint32_t is = bc.u32();
                                max_prims[i].resize(gc);
                                if (gc) {
                                    const uint8_t* mp = bc.bytes(gc * sizeof(uint32_t));
                                    if (mp) std::memcpy(max_prims[i].data(), mp, gc * sizeof(uint32_t));
                                }
                                if (bi.dstAccelerationStructure) {
                                    if (GetAccelerationStructureBuildSizesKHR && gc > 0) {
                                        VkAccelerationStructureBuildSizesInfoKHR si{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
                                        GetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bi, max_prims[i].data(), &si);
                                        VkDeviceSize need = (bi.mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR) ? si.updateScratchSize : si.buildScratchSize;
                                        if (need > max_scratch_need) max_scratch_need = need;
                                    }
                                    b_infos.push_back(bi);
                                    ind_addrs.push_back(ia);
                                    ind_strides.push_back(is);
                                    p_max_prims.push_back(max_prims[i].data());
                                }
                            }
                        }
                        if (!b_infos.empty()) {
                            // On software RT (has_as_cr == false), substitute target-sized scratch buffer so cross-ICD builds never OOB!
                            if (!has_as_cr && max_scratch_need > 0 && rt_scratch_bda != 0 && max_scratch_need <= rt_scratch_cap) {
                                for (auto& bi : b_infos) bi.scratchData.deviceAddress = rt_scratch_bda;
                            }
                            if (cmd.type == SmSecCmd::BUILD_AS) {
                                CmdBuildAccelerationStructuresKHR(cb, (uint32_t)b_infos.size(), b_infos.data(), p_ranges.data());
                            } else if (CmdBuildAccelerationStructuresIndirectKHR) {
                                CmdBuildAccelerationStructuresIndirectKHR(cb, (uint32_t)b_infos.size(), b_infos.data(),
                                                                          ind_addrs.data(), ind_strides.data(), p_max_prims.data());
                            }
                            stat_as_built += b_infos.size();
                        }
                    }
                    break;
                }
                case SmSecCmd::COPY_AS: {
                    if (has_as && CmdCopyAccelerationStructureKHR) {
                        VkAccelerationStructureKHR s = lookup(asses, cmd.h[0]), d = lookup(asses, cmd.h[1]);
                        if (s && d) {
                            VkCopyAccelerationStructureInfoKHR ci{VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR, nullptr, s, d, (VkCopyAccelerationStructureModeKHR)cmd.u[0]};
                            CmdCopyAccelerationStructureKHR(cb, &ci);
                        }
                    }
                    break;
                }
                case SmSecCmd::WRITE_AS_PROPS: {
                    if (has_as && CmdWriteAccelerationStructuresPropertiesKHR && cmd.u[0] > 0 && cmd.blob.size() >= cmd.u[0] * 8u) {
                        VkQueryPool qp = lookup(qpools, cmd.h[0]);
                        const uint64_t* ids = reinterpret_cast<const uint64_t*>(cmd.blob.data());
                        std::vector<VkAccelerationStructureKHR> live_as;
                        for (uint32_t i = 0; i < cmd.u[0]; ++i) {
                            VkAccelerationStructureKHR a = lookup(asses, ids[i]);
                            if (a) live_as.push_back(a);
                        }
                        if (qp && !live_as.empty()) {
                            CmdWriteAccelerationStructuresPropertiesKHR(cb, (uint32_t)live_as.size(), live_as.data(),
                                                                        (VkQueryType)cmd.u[1], qp, cmd.u[2]);
                        }
                    }
                    break;
                }
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
                case SmSecCmd::TRACE_RAYS: {
                    if (has_rt_pipe && CmdTraceRaysKHR && cmd.blob.size() >= 4 * sizeof(VkStridedDeviceAddressRegionKHR)) {
                        VkStridedDeviceAddressRegionKHR regs[4];
                        std::memcpy(regs, cmd.blob.data(), sizeof(regs));
                        if (!bda_ranges.empty()) {
                            for (int r = 0; r < 4; ++r) {
                                if (!regs[r].deviceAddress) continue;
                                for (const auto& br : bda_ranges)
                                    if (regs[r].deviceAddress >= br.rec_start && regs[r].deviceAddress < br.rec_end) {
                                        regs[r].deviceAddress = br.live_start + (regs[r].deviceAddress - br.rec_start); break;
                                    }
                            }
                        }
                        CmdTraceRaysKHR(cb, &regs[0], &regs[1], &regs[2], &regs[3], cmd.u[0], cmd.u[1], cmd.u[2]);
                        stat_trace_rays++;
                    }
                    break;
                }
                case SmSecCmd::TRACE_RAYS_IND: {
                    if (has_rt_pipe && CmdTraceRaysIndirectKHR && cmd.blob.size() >= 4 * sizeof(VkStridedDeviceAddressRegionKHR)) {
                        VkStridedDeviceAddressRegionKHR regs[4];
                        std::memcpy(regs, cmd.blob.data(), sizeof(regs));
                        uint64_t ia = cmd.off[0];
                        if (!bda_ranges.empty()) {
                            for (int r = 0; r < 4; ++r) {
                                if (!regs[r].deviceAddress) continue;
                                for (const auto& br : bda_ranges)
                                    if (regs[r].deviceAddress >= br.rec_start && regs[r].deviceAddress < br.rec_end) {
                                        regs[r].deviceAddress = br.live_start + (regs[r].deviceAddress - br.rec_start); break;
                                    }
                            }
                            for (const auto& br : bda_ranges)
                                if (ia >= br.rec_start && ia < br.rec_end) { ia = br.live_start + (ia - br.rec_start); break; }
                        }
                        CmdTraceRaysIndirectKHR(cb, &regs[0], &regs[1], &regs[2], &regs[3], ia);
                        stat_trace_rays++;
                    }
                    break;
                }
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
                case SmSecCmd::TRACE_RAYS_IND2: {
                    if (has_rt_pipe && has_rt_maint1 && CmdTraceRaysIndirect2KHR) {
                        uint64_t ia = cmd.off[0];
                        if (!bda_ranges.empty()) {
                            for (const auto& br : bda_ranges)
                                if (ia >= br.rec_start && ia < br.rec_end) { ia = br.live_start + (ia - br.rec_start); break; }
                        }
                        CmdTraceRaysIndirect2KHR(cb, ia);
                        stat_trace_rays++;
                    }
                    break;
                }
#endif
                case SmSecCmd::SET_RT_STACK_SIZE:
                    if (has_rt_pipe && CmdSetRayTracingPipelineStackSizeKHR) CmdSetRayTracingPipelineStackSizeKHR(cb, cmd.u[0]);
                    break;
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
                case SmSecCmd::BUILD_MICROMAP: {
                    if (has_omm && CmdBuildMicromapsEXT && !cmd.blob.empty()) {
                        auto reloc_bda = [&](uint64_t a) -> uint64_t {
                            if (!a || bda_ranges.empty()) return a;
                            for (const auto& r : bda_ranges)
                                if (a >= r.rec_start && a < r.rec_end) return r.live_start + (a - r.rec_start);
                            return a;
                        };
                        Cursor mc{cmd.blob.data(), cmd.blob.size(), 0, true};
                        uint32_t icnt = cmd.u[0];
                        std::vector<VkMicromapBuildInfoEXT> infos;
                        std::vector<std::vector<VkMicromapUsageEXT>> usages(icnt);
                        for (uint32_t i = 0; i < icnt && mc.ok; ++i) {
                            VkMicromapBuildInfoEXT m{VK_STRUCTURE_TYPE_MICROMAP_BUILD_INFO_EXT};
                            m.type = (VkMicromapTypeEXT)mc.u32();
                            m.flags = (VkBuildMicromapFlagsEXT)mc.u32();
                            m.mode = (VkBuildMicromapModeEXT)mc.u32();
                            m.dstMicromap = lookup(micromaps, mc.u64());
                            uint32_t uc = mc.u32();
                            usages[i].resize(uc);
                            if (uc) {
                                const uint8_t* up = mc.bytes(uc * sizeof(VkMicromapUsageEXT));
                                if (up) std::memcpy(usages[i].data(), up, uc * sizeof(VkMicromapUsageEXT));
                            }
                            m.usageCountsCount = uc;
                            m.pUsageCounts = uc ? usages[i].data() : nullptr;
                            m.data.deviceAddress = reloc_bda(mc.u64());
                            m.scratchData.deviceAddress = reloc_bda(mc.u64());
                            m.triangleArray.deviceAddress = reloc_bda(mc.u64());
                            m.triangleArrayStride = mc.u64();
                            if (m.dstMicromap) infos.push_back(m);
                        }
                        if (!infos.empty()) CmdBuildMicromapsEXT(cb, (uint32_t)infos.size(), infos.data());
                    }
                    break;
                }
#endif
                default: break;
            }
        }
        EndCommandBuffer(cb);
        prof_cb_rec_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rt0).count();
        return ended_suspended;
    }

    void replay_cb_blob(const std::vector<uint8_t>& bin) {
        VkCommandBuffer cb = acquire_cb();
        bool ended_suspended = record_cb_blob_into(cb, bin, true);
        in_suspended_rp = ended_suspended;
        if (sync_mode) {
            if (!ended_suspended) flush_pending_cbs();
        } else if (!ended_suspended && (slots[cur_slot].cb_used - slots[cur_slot].cb_submitted) >= 12) {
            submit_current_batch(false);
        }
    }

    void submit_mq_batch(uint8_t qslot,
                         const std::vector<SmClSemOpV2>& waits,
                         const std::vector<const std::vector<uint8_t>*>& cb_blobs,
                         const std::vector<SmClSemOpV2>& sigs) {
        if (device_lost) return;
        const bool sq_override = schedule_single_queue;
        uint8_t lane = sq_override ? 0u : ((qslot < 3u) ? qslot : 0u);
        const bool sq_need_barrier = (sq_override && !waits.empty());
        // Pure single-queue DX11-style inline upload fast-path:
        // When only lane 0 has ever been used (e.g., --flatten-single-queue or --schedule=single-queue),
        // record pending staging copies directly into the leading CB on q_slots[0] — ZERO q_slots[3]
        // queue switch and ZERO multi-writer upload_sem mutation!
        const bool has_pending_pre = (!pending_upds.empty() || !pending_copy_groups.empty() || !pending_qresets.empty());
        const bool inline_pre_q0 = (lane == 0u && (has_pending_pre || sq_need_barrier) &&
                                    lane_done_val[1] == 0 && lane_done_val[2] == 0 &&
                                    mq_inflight[1].empty() && mq_inflight[2].empty() && mq_inflight[3].empty());
        bool inline_had_staging = false;
        uint64_t inline_staging_end = 0;
        if (!inline_pre_q0) {
            // Multi-queue path: flush pending uploads onto dedicated q_upload (q_slots[3])
            flush_mq_uploads();
        } else {
            inline_had_staging = has_staging_in_batch;
            inline_staging_end = staging_head;
            has_staging_in_batch = false;
            pending_war_lane_mask = 0u;
        }
        const size_t pre_cnt = (inline_pre_q0 || sq_need_barrier) ? 1u : 0u;
        MqExecSlot ms = acquire_mq_slot(lane, cb_blobs.size() + pre_cnt);
        std::vector<VkCommandBuffer> rec_cbs;
        rec_cbs.reserve(cb_blobs.size() + pre_cnt);
        if (pre_cnt > 0u && !ms.cbs.empty()) {
            VkCommandBuffer pcb = ms.cbs[0];
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            BeginCommandBuffer(pcb, &bi);
            if (inline_pre_q0) emit_pending_preamble(pcb);
            if (sq_need_barrier) {
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                CmdPipelineBarrier(pcb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   0, 1, &mb, 0, nullptr, 0, nullptr);
            }
            EndCommandBuffer(pcb);
            rec_cbs.push_back(pcb);
        }
        for (size_t i = 0; i < cb_blobs.size() && (i + pre_cnt) < ms.cbs.size(); ++i) {
            if (cb_blobs[i]) {
                record_cb_blob_into(ms.cbs[i + pre_cnt], *cb_blobs[i], false);
                rec_cbs.push_back(ms.cbs[i + pre_cnt]);
            }
        }
        auto st0 = std::chrono::steady_clock::now();
        VkResult sr = VK_SUCCESS;
        const uint64_t cand_lane_val = lane_done_sem[lane] ? (lane_done_val[lane] + 1ull) : 0ull;
        const uint64_t prev_upload_waited = last_upload_waited[lane];
        uint64_t new_upload_waited = prev_upload_waited;
        if (QueueSubmit2) {
            std::vector<VkSemaphoreSubmitInfo> w_infos;
            w_infos.reserve(waits.size() + 1);
            if (upload_sem && upload_sem_val > new_upload_waited) {
                w_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, upload_sem, upload_sem_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
                new_upload_waited = upload_sem_val;
            }
            if (!sq_override) {
                for (const auto& w : waits) {
                    VkSemaphore s = lookup(sems, w.sem_id);
                    if (s) w_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, s,
                                              w.is_timeline ? w.value : 0ull,
                                              w.stage_mask ? (VkPipelineStageFlags2)w.stage_mask : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
                }
            }
            std::vector<VkCommandBufferSubmitInfo> cb_infos(rec_cbs.size());
            for (size_t i = 0; i < rec_cbs.size(); ++i) {
                cb_infos[i] = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, rec_cbs[i], 0};
            }
            std::vector<VkSemaphoreSubmitInfo> s_infos;
            s_infos.reserve(sigs.size() + 1);
            if (lane_done_sem[lane] && cand_lane_val > 0) {
                s_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, lane_done_sem[lane], cand_lane_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
            }
            for (const auto& sg : sigs) {
                if (sq_override && !sg.is_timeline) continue;
                VkSemaphore s = lookup(sems, sg.sem_id);
                if (s) s_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, s,
                                          sg.is_timeline ? sg.value : 0ull,
                                          sg.stage_mask ? (VkPipelineStageFlags2)sg.stage_mask : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
            }
            VkSubmitInfo2 si2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0,
                (uint32_t)w_infos.size(), w_infos.empty() ? nullptr : w_infos.data(),
                (uint32_t)cb_infos.size(), cb_infos.empty() ? nullptr : cb_infos.data(),
                (uint32_t)s_infos.size(), s_infos.empty() ? nullptr : s_infos.data()};
            sr = QueueSubmit2(q_slots[lane], 1, &si2, ms.fence);
        } else {
            std::vector<VkSemaphore> w_sems, s_sems;
            std::vector<uint64_t> w_vals, s_vals;
            std::vector<VkPipelineStageFlags> w_stages;
            if (upload_sem && upload_sem_val > new_upload_waited) {
                w_sems.push_back(upload_sem); w_vals.push_back(upload_sem_val);
                w_stages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
                new_upload_waited = upload_sem_val;
            }
            if (!sq_override) {
                for (const auto& w : waits) {
                    VkSemaphore s = lookup(sems, w.sem_id);
                    if (s) {
                        w_sems.push_back(s); w_vals.push_back(w.is_timeline ? w.value : 0ull);
                        VkPipelineStageFlags st = (VkPipelineStageFlags)(w.stage_mask & 0xFFFFu);
                        w_stages.push_back(st ? st : (VkPipelineStageFlags)VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
                    }
                }
            }
            if (lane_done_sem[lane] && cand_lane_val > 0) {
                s_sems.push_back(lane_done_sem[lane]); s_vals.push_back(cand_lane_val);
            }
            for (const auto& sg : sigs) {
                if (sq_override && !sg.is_timeline) continue;
                VkSemaphore s = lookup(sems, sg.sem_id);
                if (s) { s_sems.push_back(s); s_vals.push_back(sg.is_timeline ? sg.value : 0ull); }
            }
            VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, nullptr,
                (uint32_t)w_vals.size(), w_vals.empty() ? nullptr : w_vals.data(),
                (uint32_t)s_vals.size(), s_vals.empty() ? nullptr : s_vals.data()};
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, &tsi,
                (uint32_t)w_sems.size(), w_sems.empty() ? nullptr : w_sems.data(), w_stages.empty() ? nullptr : w_stages.data(),
                (uint32_t)rec_cbs.size(), rec_cbs.empty() ? nullptr : rec_cbs.data(),
                (uint32_t)s_sems.size(), s_sems.empty() ? nullptr : s_sems.data()};
            sr = QueueSubmit(q_slots[lane], 1, &si, ms.fence);
        }
        prof_submit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st0).count();
        stat_mq_submits++;
        stat_batches_submitted++;
        if (sr == VK_SUCCESS) {
            last_upload_waited[lane] = new_upload_waited;
            if (cand_lane_val > 0) lane_done_val[lane] = cand_lane_val;
            // Single-writer staging retirement: inline uploads on lane 0 retire on lane_done_sem[0] (NEVER multi-writer upload_sem!)
            if (inline_had_staging && lane_done_sem[lane] && cand_lane_val > 0) {
                staging_inflight.push_back({lane_done_sem[lane], cand_lane_val, inline_staging_end});
            }
            if (cand_lane_val > 0) {
                std::vector<SmClSemOpV2> dag_w, dag_s;
                if (!sq_override) {
                    for (const auto& w : waits) if (lookup(sems, w.sem_id)) dag_w.push_back(w);
                }
                for (const auto& sg : sigs) if (lookup(sems, sg.sem_id)) dag_s.push_back(sg);
                dag_tracker.on_submit(lane, cand_lane_val, dag_w, dag_s);
                hazard_tracker.record_opaque_read(lane, cand_lane_val);
            }
            mq_inflight[lane].push_back(std::move(ms));
        } else {
            stat_submit_fail++;
            sync_faulted = true;
            if (stat_submit_fail <= 5) {
                fprintf(stderr, "[replay] ERROR: submit_mq_batch(lane=%u, cbs=%zu, w=%zu, s=%zu) r=%d\n",
                        (unsigned)lane, rec_cbs.size(), waits.size(), sigs.size(), (int)sr);
            }
            if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
            if (ms.cp && ResetCommandPool) ResetCommandPool(dev, ms.cp, 0);
            mq_free[lane].push_back(std::move(ms));
        }
        static bool wait_every_mq = (getenv("SMRAST_MQ_WAIT_EVERY_SUBMIT") != nullptr && atoi(getenv("SMRAST_MQ_WAIT_EVERY_SUBMIT")) != 0);
        if ((sync_mode || wait_every_mq) && !device_lost) {
            wait_resolved_mq_lanes();
        }
    }

    bool dump_present_ppm(uint64_t rec_img, uint32_t w, uint32_t h, VkFormat fmt, const std::string& out_path, double& out_mean) {
        flush_pending_cbs();
        VkImage im = lookup(imgs, rec_img);
        if (!im || w == 0 || h == 0) return false;
        VkDeviceSize bytes = (VkDeviceSize)w * h * 4ull;
        if (!ensure_readback(bytes)) return false;

        auto record_readback = [&](VkCommandBuffer cbuf) {
            VkImageLayout cur_lay = get_img_layout_subres(im, 0u, 0u, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
            if (cur_lay != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
                VkImageMemoryBarrier to_src{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    cur_lay, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im,
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, 0, nullptr, 0, nullptr, 1, &to_src);
            }
            VkBufferImageCopy reg{};
            reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            reg.imageExtent = {w, h, 1};
            CmdCopyImageToBuffer(cbuf, im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1, &reg);
            if (cur_lay != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
                VkImageMemoryBarrier restore{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cur_lay,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im,
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   0, 0, nullptr, 0, nullptr, 1, &restore);
            }
        };
        if (seen_mq && !schedule_single_queue && WaitSemaphores && upload_sem) {
            submit_mq_upload_cmd(record_readback);
            if (upload_sem_val > 0ull) {
                VkSemaphoreWaitInfo swi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &upload_sem, &upload_sem_val};
                VkResult wr = WaitSemaphores(dev, &swi, 10000000000ull);
                if (wr != VK_SUCCESS) {
                    fprintf(stderr, "[replay] ERROR: dump_present_ppm WaitSemaphores r=%d\n", (int)wr);
                    if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
                    return false;
                }
            }
        } else {
            ResetCommandBuffer(aux_cb, 0);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            BeginCommandBuffer(aux_cb, &bi);
            record_readback(aux_cb);
            EndCommandBuffer(aux_cb);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &aux_cb;
            QueueSubmit(q, 1, &si, VK_NULL_HANDLE);
            QueueWaitIdle(q);
        }

        double sum = 0.0;
        for (size_t i = 0; i < (size_t)w * h; ++i) sum += (rb_ptr[i*4] + rb_ptr[i*4+1] + rb_ptr[i*4+2]) / 3.0;
        out_mean = sum / (double)((size_t)w * h);
        return write_ppm(out_path, w, h, rb_ptr, fmt);
    }

    void tap_begin_frame(uint64_t fid, bool want_tap) {
        if (!want_tap || !tap_cfg.enabled) {
            tap_frame.active = false;
            tap_frame.pass_mode = TapPassMode::OFF;
            return;
        }
        // Non-draining TapEpoch boundary (P0-07):
        // On multi-queue traces, NEVER call drain_all_gpu() (which blocks on cross-frame async-compute queues);
        // flush pending uploads and wait ONLY on already-resolved lanes if a previous Tap frame touched staging.
        if (seen_mq && !schedule_single_queue) {
            flush_mq_uploads();
            if (tap_frame.active) (void)wait_resolved_mq_lanes();
        } else {
            drain_all_gpu();
        }
        tap_frame.reset_frame(fid);
        if (tap_cfg.asset_mrt_enabled) taint_begin_frame();
    }

    static bool tap_convert_depth_to_f32(const uint8_t* src, size_t bytes, VkFormat fmt, uint32_t w, uint32_t h,
                                         std::vector<float>& out_f32) {
        const size_t n = (size_t)w * (size_t)h;
        if (!src || n == 0) return false;
        out_f32.resize(n);
        if (fmt == VK_FORMAT_D32_SFLOAT || fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
            if (bytes < n * 4u) return false;
            std::memcpy(out_f32.data(), src, n * 4u);
            return true;
        }
        if (fmt == VK_FORMAT_D16_UNORM || fmt == VK_FORMAT_D16_UNORM_S8_UINT) {
            if (bytes < n * 2u) return false;
            const uint16_t* p16 = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < n; ++i) out_f32[i] = (float)p16[i] / 65535.0f;
            return true;
        }
        if (fmt == VK_FORMAT_X8_D24_UNORM_PACK32 || fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
            if (bytes < n * 4u) return false;
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(src);
            for (size_t i = 0; i < n; ++i) out_f32[i] = (float)(p32[i] & 0x00FFFFFFu) / 16777215.0f;
            return true;
        }
        return false;
    }

    bool tap_run_id_pass_and_roi(const std::string& tap_dir, std::vector<uint32_t>* opt_out_draw_ids = nullptr) {
        if (tap_frame.id_target_rp == UINT32_MAX || !tap_id_img || !tap_id_view || !tap_id_depth_view || tap_id_w == 0 || tap_id_h == 0) {
            fprintf(stderr, "[smrast_replay --tap] WARN: ID-Pass skipped (no matching GBuffer+Depth RP found on f%06llu)\n",
                    (unsigned long long)tap_frame.fid);
            return false;
        }
        tap_frame.id_target_rps.clear();
        tap_frame.id_max_rp = 0;
        tap_frame.id_draws_exec = 0;
        tap_frame.id_pipes_ok = 0;
        tap_frame.id_pipes_fail = 0;
        if (opt_out_draw_ids && !tap_frame.inline_7mrt_rps.empty()) {
            tap_frame.id_target_rps = tap_frame.inline_7mrt_rps;
            for (uint32_t rpi : tap_frame.id_target_rps) {
                if (rpi > tap_frame.id_max_rp) tap_frame.id_max_rp = rpi;
            }
        } else if (tap_cfg.gbuf_rp >= 0) {
            tap_frame.id_target_rps.insert((uint32_t)tap_cfg.gbuf_rp);
            tap_frame.id_max_rp = (uint32_t)tap_cfg.gbuf_rp;
        } else {
            // Multi-bucket DX12/Anvil/UE5 support: include EVERY opaque geometry RP that rendered
            // into the exact same primary depth buffer (skipping fullscreen quads, blended passes,
            // and post-GBuffer non-depth-writing lighting/skybox passes)!
            for (const auto& rl : tap_frame.rps) {
                if (rl.draw_count == 0u || rl.any_blend) continue;
                if (rl.draw_count <= 2u && rl.vert_count <= 8ull && rl.mesh_draw_count == 0u) continue;
                if (rl.width == tap_frame.id_target_w && rl.height == tap_frame.id_target_h &&
                    rl.dep_img_id == tap_frame.id_target_dep_img_id &&
                    rl.is_dynamic == tap_frame.id_target_is_dynamic &&
                    (rl.any_depth_write || rl.color_count >= tap_frame.id_target_max_cc)) {
                    tap_frame.id_target_rps.insert(rl.rp_idx);
                    if (rl.rp_idx > tap_frame.id_max_rp) tap_frame.id_max_rp = rl.rp_idx;
                }
            }
            if (tap_frame.id_target_rps.empty()) {
                tap_frame.id_target_rps.insert(tap_frame.id_target_rp);
                tap_frame.id_max_rp = tap_frame.id_target_rp;
            }
        }
        size_t total_cbs = 0;
        for (const auto& sr : tap_frame.frame_submits) total_cbs += sr.cbs.size();
        if (total_cbs == 0) return false;

        VkCommandPool id_pool = VK_NULL_HANDLE;
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, qf_idx};
        if (CreateCommandPool(dev, &pci, nullptr, &id_pool) != VK_SUCCESS || !id_pool) return false;
        std::vector<VkCommandBuffer> id_cbs(total_cbs, VK_NULL_HANDLE);
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, id_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, (uint32_t)total_cbs};
        if (AllocateCommandBuffers(dev, &cbai, id_cbs.data()) != VK_SUCCESS) {
            if (DestroyCommandPool) DestroyCommandPool(dev, id_pool, nullptr);
            return false;
        }

        // Plan live GPU indirect draw buffer snapshots (copied into rb_buf right before each RP executes!)
        const VkDeviceSize rgba_bytes = (VkDeviceSize)tap_id_w * (VkDeviceSize)tap_id_h * 4ull;
        tap_frame.id_ind_copies.clear();
        tap_frame.id_ind_copied_rps.clear();
        VkDeviceSize ind_cursor = (rgba_bytes + 63ull) & ~63ull;
        if (CmdCopyBuffer && !tap_frame.ind_reads.empty()) {
            tap_frame.id_ind_copies.reserve(tap_frame.ind_reads.size());
            for (const auto& ir : tap_frame.ind_reads) {
                if (ir.draw_idx >= tap_frame.draws.size()) continue;
                const auto& dm = tap_frame.draws[ir.draw_idx];
                if (tap_frame.id_target_rps.count(dm.rp_idx) == 0) continue;
                // Large GPU-culled multi-object static buckets (e.g. cnt=60..483 foliage/world) already have
                // 100% invariant ind_key; dynamic per-object indirect draws (cnt <= 24) suffer indirect-slot shifts!
                if (ir.cnt > 24u) continue;
                VkBuffer b = lookup(bufs, ir.buf_id);
                auto bsit = buf_sizes.find(ir.buf_id);
                if (!b || bsit == buf_sizes.end()) continue;
                const uint32_t stride = (ir.stride >= 16u && ir.stride <= 256u) ? ir.stride : 20u;
                const uint32_t n_cmds = std::max<uint32_t>(ir.cnt, 1u);
                const uint32_t need_bytes = (n_cmds - 1u) * stride + 20u;
                if (ir.off + need_bytes > bsit->second) continue;
                tap_frame.id_ind_copies.push_back({ir.draw_idx, dm.rp_idx, b, ir.off, ind_cursor, need_bytes, stride, n_cmds, ir.is_indexed, false});
                ind_cursor = (ind_cursor + need_bytes + 15ull) & ~15ull;
            }
        }
        if (!ensure_readback(ind_cursor)) return false;

        tap_frame.reset_pass(TapPassMode::ID_PASS);
        size_t ci = 0;
        for (const auto& sr : tap_frame.frame_submits) {
            if (!tap_frame.in_rp && tap_frame.next_rp_idx > tap_frame.id_max_rp) break;
            for (const auto& blob : sr.cbs) {
                if (!tap_frame.in_rp && tap_frame.next_rp_idx > tap_frame.id_max_rp) break;
                if (blob && ci < id_cbs.size()) {
                    record_cb_blob_into(id_cbs[ci++], *blob, false);
                }
            }
        }
        printf("[smrast_replay --tap] ID-Pass f%06llu: targeting %zu opaque RP(s) (max_rp=%u, cbs=%zu/%zu, draws=%llu, id_pipes=%llu ok/%llu fail) on %ux%u depth fmt=%d\n",
               (unsigned long long)tap_frame.fid, tap_frame.id_target_rps.size(), tap_frame.id_max_rp,
               ci, total_cbs, (unsigned long long)tap_frame.id_draws_exec,
               (unsigned long long)tap_frame.id_pipes_ok, (unsigned long long)tap_frame.id_pipes_fail,
               tap_id_w, tap_id_h, (int)tap_id_depth_fmt);
        fflush(stdout);
        if (ci > 0) {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = (uint32_t)ci;
            si.pCommandBuffers = id_cbs.data();
            QueueSubmit(q_slots[0], 1, &si, VK_NULL_HANDLE);
            QueueWaitIdle(q_slots[0]);
        }
        if (DestroyCommandPool) DestroyCommandPool(dev, id_pool, nullptr);

        // Read back tap_id_img (R8G8B8A8_UNORM) via rb_buf (live GPU indirect commands were already copied right before each RP!)
        ResetCommandBuffer(aux_cb, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        BeginCommandBuffer(aux_cb, &bi);
        VkImageMemoryBarrier to_src{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            tap_frame.id_color_cleared ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, tap_id_img,
            {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        CmdPipelineBarrier(aux_cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                           0, nullptr, 0, nullptr, 1, &to_src);
        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {tap_id_w, tap_id_h, 1};
        CmdCopyImageToBuffer(aux_cb, tap_id_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1, &reg);
        EndCommandBuffer(aux_cb);
        VkSubmitInfo rsi{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        rsi.commandBufferCount = 1;
        rsi.pCommandBuffers = &aux_cb;
        QueueSubmit(q_slots[0], 1, &rsi, VK_NULL_HANDLE);
        QueueWaitIdle(q_slots[0]);

        // Decode live GPU indirect draw commands into hardware-invariant geometry signature (ind_geo_key).
        // For multi-part character/prop draws (cnt = 2..12), pick the dominant active sub-mesh (argmax indexCount)
        // so culling a tiny accessory/strap never shifts the object's stable identity!
        for (const auto& ic : tap_frame.id_ind_copies) {
            if (!ic.copied) continue;
            const uint8_t* base = rb_ptr + ic.dst_off;
            uint32_t best_c0 = 0u, best_c2 = 0u, best_c3 = 0u;
            bool any_valid = false;
            for (uint32_t k = 0; k < ic.n_cmds; ++k) {
                const uint32_t* w = reinterpret_cast<const uint32_t*>(base + (size_t)k * ic.cmd_stride);
                // VkDrawIndexedIndirectCommand: {indexCount, instanceCount, firstIndex, vertexOffset, firstInstance}
                const uint32_t c0 = w[0], c1 = w[1], c2 = w[2], c3 = w[3];
                if (c0 == 0u || c1 == 0u) continue;
                if (!any_valid || c0 > best_c0 || (c0 == best_c0 && c2 < best_c2)) {
                    any_valid = true;
                    best_c0 = c0;
                    best_c2 = c2;
                    best_c3 = ic.is_indexed ? c3 : 0u;
                }
            }
            if (any_valid) {
                uint64_t gh = 14695981039346656037ull;
                uint64_t words[3] = { best_c0, best_c2, best_c3 };
                for (int wi = 0; wi < 3; ++wi) {
                    gh ^= words[wi];
                    gh *= 1099511628211ull;
                }
                tap_frame.draws[ic.draw_idx].ind_geo_key = gh;
            }
        }

        const size_t px_cnt = (size_t)tap_id_w * (size_t)tap_id_h;
        std::vector<uint32_t> draw_ids(px_cnt, SM_REPLAY_TAP_NO_DRAW);
        sm_replay_tap_unpack_id_rgba8(rb_ptr, px_cnt, draw_ids.data());
        if (opt_out_draw_ids) {
            *opt_out_draw_ids = std::move(draw_ids);
            return true;
        }

        // Write DrawID SMTAP01 .bin + optional preview .ppm (fmt=98 = R32_UINT)
        char bpath[512];
        snprintf(bpath, sizeof(bpath), "%s/f%06llu_rp%03u_gbuf_drawid_fmt98.bin",
                 tap_dir.c_str(), (unsigned long long)tap_frame.fid, tap_frame.id_target_rp);
        SmReplayTapFileHeader hdr{SM_REPLAY_TAP_MAGIC, tap_frame.fid, tap_frame.id_target_rp,
            SM_REPLAY_TAP_ATT_DRAWID, tap_id_w, tap_id_h, (uint32_t)VK_FORMAT_R32_UINT, 4u};
        sm_replay_tap_write_bin(bpath, hdr, draw_ids.data(), px_cnt * sizeof(uint32_t));
        if (tap_cfg.export_previews) {
            char ppath[512];
            snprintf(ppath, sizeof(ppath), "%s/f%06llu_rp%03u_gbuf_drawid.ppm",
                     tap_dir.c_str(), (unsigned long long)tap_frame.fid, tap_frame.id_target_rp);
            // Temporally stable instance coloring using per-draw persistent (ind_key / vb0+ib / vs+fs) keys
            sm_replay_tap_write_stable_id_ppm(ppath, tap_id_w, tap_id_h, draw_ids.data(), tap_frame.draws);
        }

        // Run Auto-ROI foreground selection OR Locked-Key exact player mask generation
        const bool has_locked_keys = !tap_cfg.skip_draws.empty() || !tap_cfg.skip_fs.empty() || !tap_cfg.skip_vs.empty() ||
                                     !tap_cfg.skip_vb0.empty() || !tap_cfg.skip_ib.empty() || !tap_cfg.skip_ind.empty();
        if (tap_cfg.auto_roi_enabled) {
            std::vector<float> depth_f32;
            const float* depth_ptr = nullptr;
            if (tap_frame.id_depth_copy_idx < tap_frame.copies.size() && tap_staging_ptr) {
                const auto& dc = tap_frame.copies[tap_frame.id_depth_copy_idx];
                if (dc.w == tap_id_w && dc.h == tap_id_h &&
                    tap_convert_depth_to_f32(tap_staging_ptr + dc.staging_off, dc.bytes, dc.fmt, dc.w, dc.h, depth_f32)) {
                    depth_ptr = depth_f32.data();
                }
            }
            std::vector<uint8_t> mask_u8;
            SmReplayTapAutoRoiResult rr = sm_replay_tap_auto_roi_select(
                draw_ids.data(), depth_ptr, tap_id_w, tap_id_h,
                tap_cfg.roi_x0, tap_cfg.roi_y0, tap_cfg.roi_x1, tap_cfg.roi_y1,
                tap_cfg.roi_min_z, tap_cfg.roi_min_px, tap_cfg.roi_min_pct,
                tap_frame.auto_skip_draws, &mask_u8);

            // Propagate selected mesh signatures to shadow/secondary passes if enabled.
            // Note: DX12 indirect draws share a single global mega-VB at offset 0, so for indirect/mesh
            // draws ONLY propagate exact (indirect_buf, offset) ind_key; for direct draws prefer ib_key!
            if (tap_cfg.hide_propagate_mesh && !tap_frame.auto_skip_draws.empty()) {
                for (const auto& dm : tap_frame.draws) {
                    if (tap_frame.auto_skip_draws.count(dm.draw_id)) {
                        if (dm.indexed >= 2u) {
                            if (dm.ind_key) tap_frame.auto_skip_ind.insert(dm.ind_key);
                        } else if (dm.ib_key) {
                            tap_frame.auto_skip_ib.insert(dm.ib_key);
                        } else if (dm.vb0_key) {
                            tap_frame.auto_skip_vb0.insert(dm.vb0_key);
                        }
                    }
                }
            }
            // Write binary Player Mask (.bin + .ppm)
            if (mask_u8.size() == px_cnt) {
                char mpath[512];
                snprintf(mpath, sizeof(mpath), "%s/f%06llu_player_mask.bin", tap_dir.c_str(), (unsigned long long)tap_frame.fid);
                SmReplayTapFileHeader mhdr{SM_REPLAY_TAP_MAGIC, tap_frame.fid, tap_frame.id_target_rp,
                    SM_REPLAY_TAP_ATT_MASK, tap_id_w, tap_id_h, (uint32_t)VK_FORMAT_R8_UNORM, 1u};
                sm_replay_tap_write_bin(mpath, mhdr, mask_u8.data(), mask_u8.size());
                if (tap_cfg.export_previews) {
                    snprintf(mpath, sizeof(mpath), "%s/f%06llu_player_mask.ppm", tap_dir.c_str(), (unsigned long long)tap_frame.fid);
                    sm_replay_tap_write_preview_ppm(mpath, tap_id_w, tap_id_h, (uint32_t)VK_FORMAT_R8_UNORM,
                                                    SM_REPLAY_TAP_ATT_MASK, mask_u8.data(), mask_u8.size());
                }
            }
            printf("[smrast_replay --tap] Auto-ROI f%06llu (rp=%u, roi=%u,%u-%u,%u min_z=%.4f): selected=%zu draws (%zu px, prop_vb=%zu prop_ib=%zu prop_ind=%zu)\n",
                   (unsigned long long)tap_frame.fid, tap_frame.id_target_rp,
                   tap_cfg.roi_x0, tap_cfg.roi_y0, tap_cfg.roi_x1, tap_cfg.roi_y1, tap_cfg.roi_min_z,
                   rr.selected_draws, rr.selected_pixels,
                   tap_frame.auto_skip_vb0.size(), tap_frame.auto_skip_ib.size(), tap_frame.auto_skip_ind.size());
            fflush(stdout);
        } else if (has_locked_keys) {
            std::vector<uint8_t> mask_u8;
            size_t sel_draws = 0u, sel_px = 0u;
            sm_replay_tap_build_locked_mask(draw_ids.data(), px_cnt, tap_frame.draws, tap_cfg,
                                            mask_u8, sel_draws, sel_px);
            if (mask_u8.size() == px_cnt) {
                char mpath[512];
                snprintf(mpath, sizeof(mpath), "%s/f%06llu_player_mask.bin", tap_dir.c_str(), (unsigned long long)tap_frame.fid);
                SmReplayTapFileHeader mhdr{SM_REPLAY_TAP_MAGIC, tap_frame.fid, tap_frame.id_target_rp,
                    SM_REPLAY_TAP_ATT_MASK, tap_id_w, tap_id_h, (uint32_t)VK_FORMAT_R8_UNORM, 1u};
                sm_replay_tap_write_bin(mpath, mhdr, mask_u8.data(), mask_u8.size());
                if (tap_cfg.export_previews) {
                    snprintf(mpath, sizeof(mpath), "%s/f%06llu_player_mask.ppm", tap_dir.c_str(), (unsigned long long)tap_frame.fid);
                    sm_replay_tap_write_preview_ppm(mpath, tap_id_w, tap_id_h, (uint32_t)VK_FORMAT_R8_UNORM,
                                                    SM_REPLAY_TAP_ATT_MASK, mask_u8.data(), mask_u8.size());
                }
            }
            printf("[smrast_replay --tap] Locked-Mask f%06llu (rp=%u): matched=%zu draws (%zu px)\n",
                   (unsigned long long)tap_frame.fid, tap_frame.id_target_rp, sel_draws, sel_px);
            fflush(stdout);
        }
        return true;
    }

    bool tap_run_hide_pass(uint64_t iid, uint32_t w, uint32_t h, VkFormat fmt, const std::string& tap_dir) {
        size_t total_cbs = 0;
        for (const auto& sr : tap_frame.frame_submits) total_cbs += sr.cbs.size();
        if (total_cbs == 0) return false;

        VkCommandPool h_pool = VK_NULL_HANDLE;
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, qf_idx};
        if (CreateCommandPool(dev, &pci, nullptr, &h_pool) != VK_SUCCESS || !h_pool) return false;
        std::vector<VkCommandBuffer> h_cbs(total_cbs, VK_NULL_HANDLE);
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, h_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, (uint32_t)total_cbs};
        if (AllocateCommandBuffers(dev, &cbai, h_cbs.data()) != VK_SUCCESS) {
            if (DestroyCommandPool) DestroyCommandPool(dev, h_pool, nullptr);
            return false;
        }

        tap_frame.reset_pass(TapPassMode::HIDE);
        tap_frame.hide_skipped_draws = 0;
        size_t ci = 0;
        std::vector<VkCommandBuffer> batch;
        batch.reserve(16);
        VkFence hfence = VK_NULL_HANDLE;
        if (CreateFence) {
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
            CreateFence(dev, &fci, nullptr, &hfence);
        }
        bool hide_submitted = false;
        for (const auto& sr : tap_frame.frame_submits) {
            bool batch_susp = false;
            for (const auto& blob : sr.cbs) {
                if (!blob || ci >= h_cbs.size()) continue;
                VkCommandBuffer cb = h_cbs[ci++];
                batch_susp = record_cb_blob_into(cb, *blob, false);
                batch.push_back(cb);
            }
            if (!batch.empty() && !batch_susp) {
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si.commandBufferCount = (uint32_t)batch.size();
                si.pCommandBuffers = batch.data();
                QueueSubmit(q_slots[0], 1, &si, VK_NULL_HANDLE);
                hide_submitted = true;
                batch.clear();
            }
        }
        if (!batch.empty()) {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = (uint32_t)batch.size();
            si.pCommandBuffers = batch.data();
            QueueSubmit(q_slots[0], 1, &si, hfence);
            hide_submitted = true;
            batch.clear();
        } else if (hide_submitted && hfence) {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            QueueSubmit(q_slots[0], 0, &si, hfence);
        }
        bool hide_done = true;
        if (hide_submitted && hfence && WaitForFences) {
            VkResult wr = WaitForFences(dev, 1, &hfence, VK_TRUE, 10000000000ull);
            if (wr != VK_SUCCESS) {
                hide_done = false;
                sync_faulted = true;
                fprintf(stderr, "[replay] ERROR: tap_run_hide_pass WaitForFences r=%d\n", (int)wr);
                if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
            }
        } else if (hide_submitted) {
            QueueWaitIdle(q_slots[0]);
        }
        if (hide_done) {
            if (hfence && DestroyFence) DestroyFence(dev, hfence, nullptr);
            if (DestroyCommandPool) DestroyCommandPool(dev, h_pool, nullptr);
        }

        char hpath[512];
        snprintf(hpath, sizeof(hpath), "%s/replay_f%06llu_hid.ppm", tap_dir.c_str(), (unsigned long long)tap_frame.fid);
        double hmean = 0.0;
        bool ok = dump_present_ppm(iid, w, h, fmt, hpath, hmean);
        if (ok) {
            printf("[smrast_replay --tap] Hide-Pass f%06llu -> %s (skipped=%llu draws, mean=%.2f)\n",
                   (unsigned long long)tap_frame.fid, hpath, (unsigned long long)tap_frame.hide_skipped_draws, hmean);
            fflush(stdout);
        }
        return ok;
    }

    void tap_finish_frame(uint64_t fid, uint64_t iid, uint32_t w, uint32_t h, VkFormat fmt, const std::string& render_out) {
        if (!tap_frame.active || tap_frame.fid != fid) return;
        const std::string tap_dir = tap_cfg.out_dir.empty() ? render_out : tap_cfg.out_dir;
        mkdir(tap_dir.c_str(), 0755);

        // 1. Write Pass-Map JSON
        if (tap_cfg.probe || tap_cfg.gbuf_enabled || tap_cfg.id_pass_enabled || tap_cfg.dual_hide_enabled || tap_cfg.preui_enabled) {
            char jpath[512];
            snprintf(jpath, sizeof(jpath), "%s/pass_map_f%06llu.json", tap_dir.c_str(), (unsigned long long)fid);
            sm_replay_tap_write_pass_map_json(jpath, fid, tap_frame.rps, tap_frame.copies.size(), (size_t)tap_frame.staging_cursor);
        }

        // 2. Write Pass-1 staged GBuffer & Pre-UI planes (.bin + optional .ppm preview)
        // Pre-decode matching RP depth buffer so sky pixels (depth == 0.0, LOAD_OP_DONT_CARE VRAM) are cleanly masked in GBuffer color previews
        // and reused by Step 3 (Entity-Tree Auto-ROI).
        std::unordered_map<uint32_t, std::vector<float>> rp_depths;
        std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> rp_depth_dims;
        if (tap_staging_ptr && !tap_frame.copies.empty()) {
            for (const auto& cr : tap_frame.copies) {
                if (cr.att_idx == SM_REPLAY_TAP_ATT_DEPTH) {
                    std::vector<float> df;
                    if (tap_convert_depth_to_f32(tap_staging_ptr + cr.staging_off, cr.bytes, cr.fmt, cr.w, cr.h, df)) {
                        rp_depths[cr.rp_idx] = std::move(df);
                        rp_depth_dims[cr.rp_idx] = {cr.w, cr.h};
                    }
                }
            }
            auto find_depth_mask = [&](uint32_t rp_idx, uint32_t cw, uint32_t ch) -> const float* {
                auto dit = rp_depths.find(rp_idx);
                auto dimit = rp_depth_dims.find(rp_idx);
                if (dit != rp_depths.end() && dimit != rp_depth_dims.end() &&
                    dimit->second.first == cw && dimit->second.second == ch) {
                    return dit->second.data();
                }
                for (const auto& kv : rp_depth_dims) {
                    if (kv.second.first == cw && kv.second.second == ch) {
                        return rp_depths[kv.first].data();
                    }
                }
                return nullptr;
            };
            std::unordered_set<uint32_t> gbuf_copy_rps;
            uint32_t gbuf_color_cnt = 0u;
            uint32_t gbuf_color_fmts[SM_REPLAY_TAP_MAX_MRT]{};
            for (const auto& cr : tap_frame.copies) {
                const uint8_t* ptr = tap_staging_ptr + cr.staging_off;
                char bpath[512];
                snprintf(bpath, sizeof(bpath), "%s/f%06llu_rp%03u_%s_fmt%u.bin",
                         tap_dir.c_str(), (unsigned long long)fid, cr.rp_idx, cr.tag.c_str(), (unsigned)cr.fmt);
                SmReplayTapFileHeader hdr{SM_REPLAY_TAP_MAGIC, fid, cr.rp_idx, cr.att_idx, cr.w, cr.h, (uint32_t)cr.fmt, cr.bpp};
                sm_replay_tap_write_bin(bpath, hdr, ptr, (size_t)cr.bytes);
                if (cr.att_idx < SM_REPLAY_TAP_MAX_MRT) {
                    gbuf_copy_rps.insert(cr.rp_idx);
                    if (cr.att_idx + 1u > gbuf_color_cnt) gbuf_color_cnt = cr.att_idx + 1u;
                    gbuf_color_fmts[cr.att_idx] = (uint32_t)cr.fmt;
                }
                if (tap_cfg.export_previews) {
                    char ppath[512];
                    snprintf(ppath, sizeof(ppath), "%s/f%06llu_rp%03u_%s.ppm",
                             tap_dir.c_str(), (unsigned long long)fid, cr.rp_idx, cr.tag.c_str());
                    const float* depth_mask = (cr.att_idx < SM_REPLAY_TAP_MAX_MRT) ? find_depth_mask(cr.rp_idx, cr.w, cr.h) : nullptr;
                    sm_replay_tap_write_preview_ppm(ppath, cr.w, cr.h, (uint32_t)cr.fmt, cr.att_idx, ptr, (size_t)cr.bytes, depth_mask);
                }
            }

            // Universal SPIR-V IR GBuffer Normal MRT Auto-Detection:
            // Vote across all GBuffer FS draws, rejecting packed nonlinear velocity attachments!
            if (tap_cfg.gbuf_enabled && gbuf_color_cnt > 0u && !tap_fs_normal_info.empty()) {
                uint32_t normal_votes[SM_REPLAY_TAP_MAX_MRT]{};
                uint32_t vel_votes[SM_REPLAY_TAP_MAX_MRT]{};
                std::unordered_set<uint32_t> primary_gbuf_rps = gbuf_copy_rps;
                for (const auto& rpl : tap_frame.rps) {
                    if (sm_replay_tap_is_gbuf_candidate(rpl, tap_cfg)) primary_gbuf_rps.insert(rpl.rp_idx);
                }
                for (const auto& d : tap_frame.draws) {
                    if (!primary_gbuf_rps.count(d.rp_idx) || d.fs_hash == 0ull) continue;
                    auto fit = tap_fs_normal_info.find(d.fs_hash);
                    if (fit == tap_fs_normal_info.end()) continue;
                    const auto& ni = fit->second;
                    if (ni.normal_loc >= 0 && ni.normal_loc < (int32_t)SM_REPLAY_TAP_MAX_MRT) {
                        normal_votes[ni.normal_loc]++;
                    }
                    for (uint32_t k = 0; k < SM_REPLAY_TAP_MAX_MRT; ++k) {
                        if (ni.is_packed_velocity[k]) vel_votes[k]++;
                    }
                }
                int32_t best_norm_att = -1;
                uint32_t best_norm_v = 0u;
                for (uint32_t k = 0; k < gbuf_color_cnt && k < SM_REPLAY_TAP_MAX_MRT; ++k) {
                    if (normal_votes[k] > best_norm_v && normal_votes[k] > vel_votes[k]) {
                        best_norm_v = normal_votes[k];
                        best_norm_att = (int32_t)k;
                    }
                }
                char mpath[512];
                snprintf(mpath, sizeof(mpath), "%s/f%06llu_gbuf_meta.json", tap_dir.c_str(), (unsigned long long)fid);
                sm_replay_tap_write_gbuf_meta_json(mpath, fid, best_norm_att, normal_votes, vel_votes, gbuf_color_cnt, gbuf_color_fmts);
                if (best_norm_att >= 0) {
                    for (const auto& cr : tap_frame.copies) {
                        if ((int32_t)cr.att_idx == best_norm_att) {
                            const uint8_t* ptr = tap_staging_ptr + cr.staging_off;
                            char npath[512];
                            snprintf(npath, sizeof(npath), "%s/f%06llu_gbuf_normal_fmt%u.bin",
                                     tap_dir.c_str(), (unsigned long long)fid, (unsigned)cr.fmt);
                            SmReplayTapFileHeader nhdr{SM_REPLAY_TAP_MAGIC, fid, cr.rp_idx, cr.att_idx, cr.w, cr.h, (uint32_t)cr.fmt, cr.bpp};
                            sm_replay_tap_write_bin(npath, nhdr, ptr, (size_t)cr.bytes);
                            if (tap_cfg.export_previews) {
                                snprintf(npath, sizeof(npath), "%s/f%06llu_gbuf_normal.ppm", tap_dir.c_str(), (unsigned long long)fid);
                                const float* dm = find_depth_mask(cr.rp_idx, cr.w, cr.h);
                                sm_replay_tap_write_preview_ppm(npath, cr.w, cr.h, (uint32_t)cr.fmt, cr.att_idx, ptr, (size_t)cr.bytes, dm);
                            }
                            break;
                        }
                    }
                }
            }
        }

        // 3. Track B Single-Pass Inline Pixel-Level Asset Provenance + DrawID MRT readback (zero heuristics!)
        if (tap_cfg.asset_mrt_enabled && tap_frame.inline_asset_cleared && tap_asset_img && tap_asset_draw_img && tap_asset_w > 0 && tap_asset_h > 0) {
            // For 7-MRT BasePasses (nc==7, e.g. UE4/UE5 on DX11/DX12), maxColorAttachments==8 allows only
            // the [7] Asset-MRT inline; recover exact per-pixel draw_ids via our 1-attachment depth-equal ID-Pass!
            std::vector<uint32_t> draw_ids_7mrt;
            if (tap_frame.inline_has_7mrt && !tap_frame.inline_7mrt_shadow_done) {
                tap_run_id_pass_and_roi(tap_dir, &draw_ids_7mrt);
            }
            const size_t px_cnt = (size_t)tap_asset_w * (size_t)tap_asset_h;
            const VkDeviceSize asset_bytes = (VkDeviceSize)px_cnt * 16ull;
            const VkDeviceSize draw_bytes = (VkDeviceSize)px_cnt * 4ull;
            const VkDeviceSize draw_off = (asset_bytes + 63ull) & ~63ull;
            // Collect unique full-res GPU RT provenance slices populated by BDA Render-Graph Taint
            struct RtCopyItem { uint32_t base_word = 0u; VkDeviceSize rb_off = 0ull; };
            std::vector<RtCopyItem> rt_copies;
            std::unordered_map<uint32_t, VkDeviceSize> slice_to_rb_off;
            VkDeviceSize total_rb_bytes = (draw_off + draw_bytes + 63ull) & ~63ull;
            if (taint_ready && taint_img_prov_buf && !taint_dirty_imgs.empty()) {
                for (uint64_t diid : taint_dirty_imgs) {
                    auto sit = taint_img_slices.find(diid);
                    if (sit == taint_img_slices.end()) continue;
                    const TaintImgSlice& sl = sit->second;
                    if (sl.base_word == 0u || sl.w != tap_asset_w || sl.h != tap_asset_h) continue;
                    if (slice_to_rb_off.find(sl.base_word) == slice_to_rb_off.end()) {
                        slice_to_rb_off[sl.base_word] = total_rb_bytes;
                        rt_copies.push_back({sl.base_word, total_rb_bytes});
                        total_rb_bytes += ((VkDeviceSize)px_cnt * 4ull + 63ull) & ~63ull;
                    }
                }
            }
            // Collect amortized O(1) unseen IB slices (head<=256 + tail<=64 indices, <=1280 B each) for this frame
            struct PendingDrawIb { uint32_t draw_vec_idx = 0u; IbSliceKey key{}; };
            struct IbMissCopy {
                IbSliceKey key{};
                VkBuffer vk_buf = VK_NULL_HANDLE;
                uint32_t head_n = 0u;
                uint32_t tail_start = 0u;
                uint32_t tail_n = 0u;
                VkDeviceSize rb_off = 0ull;
            };
            std::vector<PendingDrawIb> pending_ib_draws;
            std::vector<IbMissCopy> ib_miss_copies;
            std::unordered_set<IbSliceKey, IbSliceKeyHash> ib_miss_seen;
            if (asset_tag_active && (!tap_frame.ind_ib_copies.empty() || !tap_frame.direct_gpu_ib_draws.empty())) {
                pending_ib_draws.reserve(tap_frame.ind_ib_copies.size() + tap_frame.direct_gpu_ib_draws.size());
                for (const auto& dr : tap_frame.direct_gpu_ib_draws) {
                    if (dr.draw_vec_idx < tap_frame.draws.size() && dr.idx_cnt >= 3u) {
                        pending_ib_draws.push_back({dr.draw_vec_idx, {dr.ib_buf_id, dr.byte_off, dr.idx_cnt, dr.ib_type & 1u, get_buf_content_ver(dr.ib_buf_id)}});
                    }
                }
                if (tap_staging_ptr) {
                    for (const auto& ic : tap_frame.ind_ib_copies) {
                        if (ic.draw_vec_idx >= tap_frame.draws.size()) continue;
                        if (ic.staging_off + 20ull > tap_staging_cap) continue;
                        uint32_t w[5]{};
                        std::memcpy(w, tap_staging_ptr + ic.staging_off, 20u);
                        const uint32_t idx_cnt = w[0], inst_cnt = w[1], first_idx = w[2];
                        if (idx_cnt < 3u || inst_cnt == 0u) continue;
                        const uint32_t tbit = (ic.ib_type == 1u) ? 1u : 0u;
                        const uint64_t boff = ic.ib_off + (uint64_t)first_idx * (tbit ? 4ull : 2ull);
                        pending_ib_draws.push_back({ic.draw_vec_idx, {ic.ib_buf_id, boff, idx_cnt, tbit, get_buf_content_ver(ic.ib_buf_id)}});
                    }
                }
                for (const auto& pd : pending_ib_draws) {
                    auto cit = ib_slice_cache.find(pd.key);
                    if (cit != ib_slice_cache.end()) {
                        auto& dm = tap_frame.draws[pd.draw_vec_idx];
                        dm.ib_slice_hash = cit->second.hash;
                        dm.asset_id = cit->second.asset_id;
                        if (cit->second.asset_id != 0u) {
                            if (const SmAssetEntry* ae = asset_index.get(cit->second.asset_id)) {
                                dm.asset_group_hash = ae->group_hash;
                            }
                        }
                        continue;
                    }
                    if (!ib_miss_seen.insert(pd.key).second) continue;
                    VkBuffer vk_ib = lookup(bufs, pd.key.ib_id);
                    auto bsit = buf_sizes.find(pd.key.ib_id);
                    const uint64_t elem_sz = pd.key.idx_type ? 4ull : 2ull;
                    const uint64_t need_ib = (uint64_t)pd.key.idx_cnt * elem_sz;
                    if (!vk_ib || bsit == buf_sizes.end() || pd.key.byte_off > bsit->second || need_ib > bsit->second - pd.key.byte_off) {
                        continue;
                    }
                    const uint32_t head_n = std::min<uint32_t>(pd.key.idx_cnt, 256u);
                    const uint32_t tail_start = (pd.key.idx_cnt > 256u) ? std::max<uint32_t>(256u, pd.key.idx_cnt - 64u) : pd.key.idx_cnt;
                    const uint32_t tail_n = pd.key.idx_cnt - tail_start;
                    const VkDeviceSize copy_bytes = (VkDeviceSize)(head_n + tail_n) * elem_sz;
                    ib_miss_copies.push_back({pd.key, vk_ib, head_n, tail_start, tail_n, total_rb_bytes});
                    total_rb_bytes += (copy_bytes + 15ull) & ~15ull;
                }
            }
            if (ensure_readback(total_rb_bytes)) {
                auto record_asset_rb = [&](VkCommandBuffer cbuf) {
                    VkImageMemoryBarrier bs[2]{};
                    VkImage ims[2] = {tap_asset_img, tap_asset_draw_img};
                    for (uint32_t i = 0; i < 2u; ++i) {
                        bs[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, ims[i],
                            {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                    }
                    VkMemoryBarrier tmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
                    const bool need_buf_bar = (!rt_copies.empty() || !ib_miss_copies.empty());
                    CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       0, need_buf_bar ? 1u : 0u, need_buf_bar ? &tmb : nullptr, 0, nullptr, 2, bs);
                    VkBufferImageCopy r0{};
                    r0.bufferOffset = 0;
                    r0.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    r0.imageExtent = {tap_asset_w, tap_asset_h, 1};
                    CmdCopyImageToBuffer(cbuf, tap_asset_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1, &r0);
                    VkBufferImageCopy r1{};
                    r1.bufferOffset = draw_off;
                    r1.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    r1.imageExtent = {tap_asset_w, tap_asset_h, 1};
                    CmdCopyImageToBuffer(cbuf, tap_asset_draw_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1, &r1);
                    for (const auto& rc : rt_copies) {
                        VkBufferCopy bc{(VkDeviceSize)rc.base_word * 4ull, rc.rb_off, (VkDeviceSize)px_cnt * 4ull};
                        CmdCopyBuffer(cbuf, taint_img_prov_buf, rb_buf, 1, &bc);
                    }
                    if (CmdCopyBuffer) {
                        for (const auto& mc : ib_miss_copies) {
                            const VkDeviceSize esz = mc.key.idx_type ? 4ull : 2ull;
                            VkBufferCopy bcs[2]{};
                            uint32_t nbc = 1u;
                            bcs[0] = {mc.key.byte_off, mc.rb_off, (VkDeviceSize)mc.head_n * esz};
                            if (mc.tail_n > 0u) {
                                bcs[1] = {mc.key.byte_off + (VkDeviceSize)mc.tail_start * esz,
                                          mc.rb_off + (VkDeviceSize)mc.head_n * esz,
                                          (VkDeviceSize)mc.tail_n * esz};
                                nbc = 2u;
                            }
                            CmdCopyBuffer(cbuf, mc.vk_buf, rb_buf, nbc, bcs);
                        }
                    }
                };
                bool rb_ok = true;
                if (seen_mq && !schedule_single_queue && WaitSemaphores && upload_sem) {
                    submit_mq_upload_cmd(record_asset_rb);
                    if (upload_sem_val > 0ull) {
                        VkSemaphoreWaitInfo swi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &upload_sem, &upload_sem_val};
                        VkResult wr = WaitSemaphores(dev, &swi, 10000000000ull);
                        if (wr != VK_SUCCESS) {
                            rb_ok = false;
                            sync_faulted = true;
                            fprintf(stderr, "[replay] ERROR: tap_finish_frame readback WaitSemaphores r=%d\n", (int)wr);
                            if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
                        }
                    }
                } else {
                    ResetCommandBuffer(aux_cb, 0);
                    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                    BeginCommandBuffer(aux_cb, &bi);
                    record_asset_rb(aux_cb);
                    EndCommandBuffer(aux_cb);
                    VkSubmitInfo rsi{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                    rsi.commandBufferCount = 1;
                    rsi.pCommandBuffers = &aux_cb;
                    QueueSubmit(q_slots[0], 1, &rsi, VK_NULL_HANDLE);
                    QueueWaitIdle(q_slots[0]);
                }
                if (!rb_ok) return;

                // Hash newly readback IB slices once and permanently populate O(1) ib_slice_cache
                if (!ib_miss_copies.empty()) {
                    for (const auto& mc : ib_miss_copies) {
                        const uint8_t* ptr = rb_ptr + mc.rb_off;
                        IbSliceTag tag{};
                        if (mc.key.idx_type) {
                            const uint32_t* hd = reinterpret_cast<const uint32_t*>(ptr);
                            const uint32_t* tl = mc.tail_n ? (hd + mc.head_n) : nullptr;
                            tag.hash = sm_asset_hash_ib_head_tail_u32(hd, mc.head_n, tl, mc.tail_n, mc.key.idx_cnt);
                        } else {
                            const uint16_t* hd = reinterpret_cast<const uint16_t*>(ptr);
                            const uint16_t* tl = mc.tail_n ? (hd + mc.head_n) : nullptr;
                            tag.hash = sm_asset_hash_ib_head_tail_u16(hd, mc.head_n, tl, mc.tail_n, mc.key.idx_cnt);
                        }
                        if (tag.hash != 0ull) {
                            stat_asset_ib_hashed++;
                            if (mc.key.idx_cnt >= 48u) {
                                tag.asset_id = lookup_ib_asset_o1(tag.hash);
                                if (tag.asset_id != 0u) stat_asset_ib_hits++;
                            }
                        }
                        ib_slice_cache[mc.key] = tag;
                        ib_slice_cached_bufs.insert(mc.key.ib_id);
                    }
                    for (const auto& pd : pending_ib_draws) {
                        auto& dm = tap_frame.draws[pd.draw_vec_idx];
                        if (dm.ib_slice_hash != 0ull) continue;
                        auto cit = ib_slice_cache.find(pd.key);
                        if (cit != ib_slice_cache.end()) {
                            dm.ib_slice_hash = cit->second.hash;
                            dm.asset_id = cit->second.asset_id;
                            if (cit->second.asset_id != 0u) {
                                if (const SmAssetEntry* ae = asset_index.get(cit->second.asset_id)) {
                                    dm.asset_group_hash = ae->group_hash;
                                }
                            }
                        }
                    }
                }

                const uint32_t* asset_u32 = reinterpret_cast<const uint32_t*>(rb_ptr);
                std::vector<uint32_t> draw_ids(px_cnt, SM_REPLAY_TAP_NO_DRAW);
                sm_replay_tap_unpack_id_rgba8(rb_ptr + draw_off, px_cnt, draw_ids.data());
                if (draw_ids_7mrt.size() == px_cnt) {
                    for (size_t i = 0; i < px_cnt; ++i) {
                        if (draw_ids[i] == SM_REPLAY_TAP_NO_DRAW && draw_ids_7mrt[i] != SM_REPLAY_TAP_NO_DRAW) {
                            draw_ids[i] = draw_ids_7mrt[i];
                        }
                    }
                }

                std::unordered_map<uint64_t, const uint32_t*> rt_prov_pixels;
                if (!rt_copies.empty()) {
                    for (uint64_t diid : taint_dirty_imgs) {
                        auto sit = taint_img_slices.find(diid);
                        if (sit == taint_img_slices.end()) continue;
                        auto oit = slice_to_rb_off.find(sit->second.base_word);
                        if (oit != slice_to_rb_off.end()) {
                            rt_prov_pixels[diid] = reinterpret_cast<const uint32_t*>(rb_ptr + oit->second);
                        }
                    }
                }

                char bpath[512];
                snprintf(bpath, sizeof(bpath), "%s/f%06llu_gbuf_drawid_fmt98.bin", tap_dir.c_str(), (unsigned long long)fid);
                SmReplayTapFileHeader dhdr{SM_REPLAY_TAP_MAGIC, fid, 0u, SM_REPLAY_TAP_ATT_DRAWID,
                    tap_asset_w, tap_asset_h, (uint32_t)VK_FORMAT_R32_UINT, 4u};
                sm_replay_tap_write_bin(bpath, dhdr, draw_ids.data(), px_cnt * sizeof(uint32_t));

                // Build exact GPU-generated image set from observed Vulkan write_ops (Blit|Resolve|RenderTarget|StorageImage)
                std::unordered_set<uint64_t> img_is_gpu_gen;
                constexpr uint32_t kGpuGenMask = (1u << 2u) | (1u << 3u) | (1u << 4u) | (1u << 5u);
                for (const auto& ikv : img_metas) {
                    if ((ikv.second.write_ops & kGpuGenMask) != 0u) img_is_gpu_gen.insert(ikv.first);
                }

                std::vector<uint64_t> pixel_asset_hashes;
                std::vector<uint8_t> pixel_prov_u8;
                std::vector<uint32_t> pixel_asset_ids;
                std::vector<uint64_t> pixel_img_ids;
                SmReplayTapAssetResolveStats astats = sm_replay_tap_resolve_pixel_assets(
                    tap_asset_w, tap_asset_h, asset_u32, draw_ids.data(), tap_frame.draws,
                    ds_img_views, view_to_img_id, img_content_hash, img_asset_id, img_is_gpu_gen,
                    asset_index.asset_count() > 0u ? &asset_index : nullptr,
                    pixel_asset_hashes, &pixel_prov_u8, &pixel_asset_ids, &pixel_img_ids,
                    rt_prov_pixels.empty() ? nullptr : &rt_prov_pixels,
                    tap_frame.ds_snaps.empty() ? nullptr : &tap_frame.ds_snaps);

                snprintf(bpath, sizeof(bpath), "%s/f%06llu_asset_id_fmt110.bin", tap_dir.c_str(), (unsigned long long)fid);
                SmReplayTapFileHeader ahdr{SM_REPLAY_TAP_MAGIC, fid, 0u, SM_REPLAY_TAP_ATT_ASSETID,
                    tap_asset_w, tap_asset_h, (uint32_t)VK_FORMAT_R64_UINT, 8u};
                sm_replay_tap_write_bin(bpath, ahdr, pixel_asset_hashes.data(), px_cnt * sizeof(uint64_t));

                if (tap_cfg.export_previews) {
                    snprintf(bpath, sizeof(bpath), "%s/f%06llu_asset_id.ppm", tap_dir.c_str(), (unsigned long long)fid);
                    sm_replay_tap_write_entity_ppm(bpath, tap_asset_w, tap_asset_h, pixel_asset_hashes.data());
                    snprintf(bpath, sizeof(bpath), "%s/f%06llu_asset_prov.ppm", tap_dir.c_str(), (unsigned long long)fid);
                    sm_replay_tap_write_asset_prov_ppm(bpath, tap_asset_w, tap_asset_h, pixel_prov_u8.data());
                }

                // Export exact per-(image, asset_id) provenance legend (fXXXXXX_asset_legend.jsonl)
                using smrast::common::json_escape;
                struct LegendRec { uint32_t px = 0; uint32_t aid = 0; uint64_t hash = 0; uint8_t prov = 0; };
                std::map<std::pair<uint64_t, uint32_t>, LegendRec> legend;
                for (size_t i = 0; i < px_cnt; ++i) {
                    if (pixel_prov_u8[i] == SM_ASSET_PROV_NONE) continue;
                    auto& lr = legend[{pixel_img_ids[i], pixel_asset_ids[i]}];
                    lr.px++;
                    lr.aid = pixel_asset_ids[i];
                    lr.hash = pixel_asset_hashes[i];
                    lr.prov = pixel_prov_u8[i];
                }
                snprintf(bpath, sizeof(bpath), "%s/f%06llu_asset_legend.jsonl", tap_dir.c_str(), (unsigned long long)fid);
                if (FILE* lf = fopen(bpath, "w")) {
                    bool write_ok = true;
                    for (const auto& kv : legend) {
                        const uint64_t iid = kv.first.first;
                        const auto& lr = kv.second;
                        const SmAssetEntry* ae = (lr.aid && !asset_index.empty()) ? asset_index.get(lr.aid) : nullptr;
                        auto imit = img_metas.find(iid);
                        const uint32_t fmt = (imit != img_metas.end()) ? (uint32_t)imit->second.fmt : 0u;
                        const uint32_t iw  = (imit != img_metas.end()) ? imit->second.w : 0u;
                        const uint32_t ih  = (imit != img_metas.end()) ? imit->second.h : 0u;
                        const uint32_t wop = (imit != img_metas.end()) ? imit->second.write_ops : 0u;
                        const std::string ep = ae ? json_escape(ae->path) : std::string();
                        const std::string eg = ae ? json_escape(ae->group) : std::string();
                        if (fprintf(lf, "{\"img\":\"%016llx\",\"px\":%u,\"prov\":%u,\"asset_id\":%u,\"hash\":\"%016llx\",\"fmt\":%u,\"w\":%u,\"h\":%u,\"write_ops\":\"0x%x\",\"path\":\"%s\",\"group\":\"%s\"}\n",
                                (unsigned long long)iid, lr.px, (unsigned)lr.prov, lr.aid, (unsigned long long)lr.hash,
                                fmt, iw, ih, wop, ep.c_str(), eg.c_str()) < 0) {
                            write_ok = false;
                        }
                    }
                    if (fclose(lf) != 0) write_ok = false;
                    if (!write_ok) {
                        stat_decode_errors++;
                        fprintf(stderr, "[replay] ERROR: failed writing %s\n", bpath);
                    }
                } else {
                    stat_decode_errors++;
                    fprintf(stderr, "[replay] ERROR: failed opening %s for write\n", bpath);
                }

                const size_t total_static = astats.smas_hit_px + astats.static_hash_px;
                // Emit unified HW/SW VisibilityProvider manifest (P1-08)
                {
                    smrast::tap::TapFrameManifest man{};
                    man.backend = smrast::tap::detect_visibility_backend(active_icd_path, active_device_name);
                    man.icd_path = active_icd_path;
                    man.device_name = active_device_name;
                    man.trace_dir = active_trace_dir;
                    man.frame_id = fid;
                    man.width = tap_asset_w;
                    man.height = tap_asset_h;
                    if (smas02_index.is_open()) {
                        const auto& sinfo = smas02_index.info();
                        man.snapshot.snapshot_format = "SMAS02";
                        man.snapshot.snapshot_digest = sinfo.sha256_hex;
                        man.snapshot.game_id = sinfo.game_id;
                        man.snapshot.build_id = sinfo.build_id;
                        man.snapshot.database_revision = sinfo.database_revision;
                        man.snapshot.asset_count = sinfo.asset_count;
                        man.snapshot.group_count = sinfo.group_count;
                    } else {
                        man.snapshot.snapshot_format = asset_index.empty() ? "none" : "SMAS01_LEGACY";
                        man.snapshot.asset_count = asset_index.asset_count();
                    }
                    man.snapshot.snapshot_path = tap_cfg.asset_index_path;
                    man.metrics.total_pixels = px_cnt;
                    man.metrics.foreground_pixels = astats.covered_px;
                    man.metrics.background_or_sky_pixels = (px_cnt >= astats.covered_px) ? (px_cnt - astats.covered_px) : 0ull;
                    man.metrics.fingerprint_available_pixels = total_static;
                    man.metrics.candidate_hit_pixels = astats.smas_hit_px;
                    man.metrics.unique_candidate_pixels = astats.smas_hit_px;
                    man.metrics.verified_asset_pixels = astats.smas_hit_px;
                    man.metrics.dynamic_gpu_rt_pixels = astats.gpu_rt_px;
                    man.metrics.unaccounted_pixels = astats.unaccounted_px;
                    char fn_buf[128];
                    snprintf(fn_buf, sizeof(fn_buf), "f%06llu_asset_id_fmt110.bin", (unsigned long long)fid);
                    man.planes.push_back({"asset_id", fn_buf, "VK_FORMAT_R64_UINT", tap_asset_w, tap_asset_h,
                                          asset_index.empty() ? smrast::common::EvidenceClass::SampledFingerprint
                                                              : smrast::common::EvidenceClass::UniqueFingerprintInSnapshot});
                    snprintf(fn_buf, sizeof(fn_buf), "f%06llu_gbuf_drawid_fmt98.bin", (unsigned long long)fid);
                    man.planes.push_back({"draw_id", fn_buf, "VK_FORMAT_R32_UINT", tap_asset_w, tap_asset_h,
                                          smrast::common::EvidenceClass::VerifiedNativeReference});
                    snprintf(bpath, sizeof(bpath), "%s/f%06llu_manifest.json", tap_dir.c_str(), (unsigned long long)fid);
                    if (!smrast::tap::write_tap_frame_manifest_json(bpath, man)) {
                        stat_decode_errors++;
                        fprintf(stderr, "[replay] ERROR: failed writing %s\n", bpath);
                    }
                }
                printf("[smrast_replay --tap] Asset-MRT f%06llu: covered=%zu tex_res=%zu smas=%zu (geom=%zu rt_inh=%zu) static_hash=%zu gpu_rt=%zu unaccounted=%zu (static_tot=%zu, uniq_assets=%zu, uniq_imgs=%zu, ib_miss=%zu, rps=%u, draws=%llu, pipes=%llu/%llu)\n",
                       (unsigned long long)fid, astats.covered_px, astats.tex_resolved_px,
                       astats.smas_hit_px, astats.geom_hit_px, astats.rt_inherited_px, astats.static_hash_px, astats.gpu_rt_px, astats.unaccounted_px,
                       total_static, astats.unique_assets, astats.unique_imgs, ib_miss_copies.size(),
                       tap_frame.inline_id_rps, (unsigned long long)tap_frame.inline_id_draws,
                       (unsigned long long)tap_frame.id_pipes_ok, (unsigned long long)tap_frame.id_pipes_fail);
                if (astats.gpu_rt_px > 0u || astats.unaccounted_px > 0u) {
                    for (const auto& kv : legend) {
                        if (kv.second.prov == SM_ASSET_PROV_GPU_RT || kv.second.prov == SM_ASSET_PROV_UNACCOUNTED) {
                            const uint64_t liid = kv.first.first;
                            auto imit = img_metas.find(liid);
                            const char* tag = (kv.second.prov == SM_ASSET_PROV_GPU_RT) ? "GPU_RT" : "UNACCOUNTED";
                            if (imit != img_metas.end()) {
                                const auto& m = imit->second;
                                printf("  [%s] img=0x%llx px=%u fmt=%d %ux%u mips=%u layers=%u usage=0x%x flags=0x%x write_ops=0x%x fail=%u\n",
                                       tag, (unsigned long long)liid, kv.second.px, (int)m.fmt, m.w, m.h,
                                       m.mips, m.layers, m.orig_usage, m.orig_flags, m.write_ops, m.last_fail_reason);
                            } else {
                                printf("  [%s] img=0x%llx px=%u (no ImgMeta)\n", tag, (unsigned long long)liid, kv.second.px);
                            }
                        }
                    }
                }
                fflush(stdout);
            }
        } else if (tap_cfg.id_pass_enabled || tap_cfg.auto_roi_enabled) {
            tap_run_id_pass_and_roi(tap_dir);
        }

        // Write Draws JSONL after ID-Pass so GPU-readback ind_geo_key & stable_id match the exported ID map!
        if (tap_cfg.probe || tap_cfg.gbuf_enabled || tap_cfg.id_pass_enabled || tap_cfg.asset_mrt_enabled || tap_cfg.dual_hide_enabled || tap_cfg.preui_enabled) {
            char jpath[512];
            snprintf(jpath, sizeof(jpath), "%s/f%06llu_draws.jsonl", tap_dir.c_str(), (unsigned long long)fid);
            sm_replay_tap_write_draws_jsonl(jpath, tap_frame.draws, asset_index.empty() ? nullptr : &asset_index);
        }

        // 4. Execute Dual-Pass Hide Replay (skipped if hide_continuous already hid inline, or mask_only is set)
        bool has_any_hide = !tap_cfg.skip_draws.empty() || !tap_cfg.skip_fs.empty() || !tap_cfg.skip_vs.empty() ||
                            !tap_cfg.skip_vb0.empty() || !tap_cfg.skip_ib.empty() || !tap_cfg.skip_ind.empty() ||
                            !tap_cfg.skip_asset_ids.empty() || !tap_frame.auto_skip_draws.empty();
        if (tap_cfg.dual_hide_enabled && !tap_cfg.hide_continuous && !tap_cfg.mask_only && has_any_hide) {
            tap_run_hide_pass(iid, w, h, fmt, tap_dir);
        }

        printf("[smrast_replay --tap] Frame %llu summary: rps=%zu draws=%zu copies=%zu (%.1f MB) id_rp=%d -> %s\n",
               (unsigned long long)fid, tap_frame.rps.size(), tap_frame.draws.size(), tap_frame.copies.size(),
               (double)tap_frame.staging_cursor / (1024.0 * 1024.0),
               (tap_frame.id_target_rp == UINT32_MAX) ? -1 : (int)tap_frame.id_target_rp, tap_dir.c_str());
        fflush(stdout);
        tap_frame.active = false;
        tap_frame.pass_mode = TapPassMode::OFF;
    }

    bool exec_stream(Cursor& c, const std::string& pool_dir, const ZstdDec& zstd,
                     const std::string& render_out, uint64_t fid, size_t& rendered_cnt, uint64_t dump_from = 0,
                     const std::unordered_set<uint64_t>* dump_set = nullptr, double* out_dump_ms = nullptr) {
        cur_pool_dir = pool_dir;
        cur_zstd = &zstd;
        while (c.ok && c.off < c.len && !device_lost) {
            uint8_t op = c.u8();
            if (sync_mode && op != SMCL_OP_SUBMIT_CB_POOL && cb_used > 0) flush_pending_cbs();
            switch (op) {
                case SMCL_OP_ALLOC_MEM:
                case SMCL_OP_ALLOC_MEM_V2: {
                    ensure_lazy_retire_for_hazard();
                    uint64_t id = c.u64(), sz = c.u64();
                    uint32_t mti = c.u32(), hv = c.u32();
                    uint32_t alloc_flags = 0u;
                    uint64_t opaque_addr = 0ULL, ded_img_id = 0ULL, ded_buf_id = 0ULL;
                    if (op == SMCL_OP_ALLOC_MEM_V2) {
                        alloc_flags = c.u32();
                        opaque_addr = c.u64();
                        ded_img_id  = c.u64();
                        ded_buf_id  = c.u64();
                    }
                    auto old = mems.find(id);
                    if (old != mems.end()) {
                        bool was_mapped = (mapped_ptrs.count(id) != 0);
                        mapped_ptrs.erase(id);
                        auto ait = mem_alias_bufs.find(id);
                        if (!sync_mode && has_gpu_work_inflight()) {
                            if (ait != mem_alias_bufs.end()) { slots[cur_slot].destroys.bufs.push_back(ait->second); mem_alias_bufs.erase(ait); }
                            slots[cur_slot].destroys.mems.push_back({old->second, was_mapped});
                        } else {
                            if (ait != mem_alias_bufs.end()) { if (DestroyBuffer) DestroyBuffer(dev, ait->second, nullptr); mem_alias_bufs.erase(ait); }
                            if (was_mapped && UnmapMemory) UnmapMemory(dev, old->second);
                            if (FreeMemory) FreeMemory(dev, old->second, nullptr);
                        }
                        mems.erase(old);
                        mem_shadows.erase(id);
                        mem_sizes.erase(id);
                        mem_alias_sizes.erase(id);
                        mem_ded_buf_id.erase(id);
                        mem_alias_failed.erase(id);
                    }
                    bool mti_ok = (mti < mem_props.memoryTypeCount) &&
                        (hv ? ((mem_props.memoryTypes[mti].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0)
                            : ((mem_props.memoryTypes[mti].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0));
                    uint32_t use_mti = mti_ok ? mti :
                        find_mem_type(0xFFFFFFFFu, hv ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                    VkMemoryAllocateFlags af = (VkMemoryAllocateFlags)alloc_flags;
                    if (has_bda) af |= VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
                    if (has_bda_cr && opaque_addr != 0ULL) af |= VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
                    if (!has_bda_cr) af &= ~VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
                    VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, af, 0};
                    VkMemoryOpaqueCaptureAddressAllocateInfo oca{VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO, nullptr, opaque_addr};
                    VkImage live_ded_img = ded_img_id ? lookup(imgs, ded_img_id) : VK_NULL_HANDLE;
                    VkBuffer live_ded_buf = ded_buf_id ? lookup(bufs, ded_buf_id) : VK_NULL_HANDLE;
                    VkMemoryDedicatedAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, nullptr, live_ded_img, live_ded_buf};
                    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, sz, use_mti};
                    auto build_mai_pnext = [&](bool inc_afi, bool inc_oca, bool inc_dai) {
                        mai.pNext = nullptr;
                        auto lk = [&](void* s) {
                            reinterpret_cast<VkBaseOutStructure*>(s)->pNext = reinterpret_cast<VkBaseOutStructure*>(const_cast<void*>(mai.pNext));
                            mai.pNext = s;
                        };
                        if (inc_dai && (live_ded_img || live_ded_buf)) lk(&dai);
                        if (inc_oca && has_bda_cr && opaque_addr != 0ULL) lk(&oca);
                        if (inc_afi && afi.flags != 0u) lk(&afi);
                    };
                    bool want_oca = (has_bda_cr && opaque_addr != 0ULL);
                    bool want_dai = (live_ded_img != VK_NULL_HANDLE || live_ded_buf != VK_NULL_HANDLE);
                    build_mai_pnext(true, want_oca, want_dai);
                    VkDeviceMemory m = VK_NULL_HANDLE;
                    VkResult r = AllocateMemory(dev, &mai, nullptr, &m);
                    // If a deferred FreeMemory or our staging ring occupies the requested opaque VA, drain & yield staging!
                    if (r != VK_SUCCESS && !sync_mode) {
                        if (has_gpu_work_inflight()) {
                            drain_all_gpu();
                            r = AllocateMemory(dev, &mai, nullptr, &m);
                        }
                        if (r != VK_SUCCESS && !mem_alias_bufs.empty()) {
                            drain_all_gpu();
                            destroy_aliases();
                            r = AllocateMemory(dev, &mai, nullptr, &m);
                        }
                    }
                    if (r != VK_SUCCESS && want_dai) {
                        build_mai_pnext(true, want_oca, false);
                        r = AllocateMemory(dev, &mai, nullptr, &m);
                    }
                    if (r != VK_SUCCESS && (want_oca || (afi.flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT))) {
                        stat_bda_cr_fallback++;
                        fprintf(stderr, "[replay] WARN: ALLOC_MEM_V2 bda_cr_fb #%llu fid=%llu id=0x%llx sz=%llu mti=%u oca=0x%llx r=%d\n",
                                (unsigned long long)stat_bda_cr_fallback, (unsigned long long)fid, (unsigned long long)id,
                                (unsigned long long)sz, use_mti, (unsigned long long)opaque_addr, (int)r);
                        afi.flags &= ~VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
                        build_mai_pnext(true, false, want_dai);
                        r = AllocateMemory(dev, &mai, nullptr, &m);
                        if (r != VK_SUCCESS && want_dai) {
                            build_mai_pnext(true, false, false);
                            r = AllocateMemory(dev, &mai, nullptr, &m);
                        }
                    }
                    if (r != VK_SUCCESS) {
                        // Cross-ICD heap fallback (e.g., 256MB BAR1 DEVICE_LOCAL|HOST_VISIBLE mti=4 -> system HOST_VISIBLE|COHERENT mti=2)
                        uint32_t fb_mti = find_mem_type(0xFFFFFFFFu,
                            hv ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                               : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                        if (fb_mti != use_mti) {
                            mai.memoryTypeIndex = fb_mti;
                            if (want_oca) {
                                VkMemoryAllocateFlagsInfo afi_oca{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
                                    (VkMemoryAllocateFlags)(alloc_flags | (has_bda ? (uint32_t)VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0u) | (uint32_t)VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT), 0};
                                oca.pNext = &afi_oca;
                                mai.pNext = &oca;
                                r = AllocateMemory(dev, &mai, nullptr, &m);
                            }
                            if (r != VK_SUCCESS) {
                                build_mai_pnext(true, false, false);
                                r = AllocateMemory(dev, &mai, nullptr, &m);
                            }
                            if (r == VK_SUCCESS) use_mti = fb_mti;
                        }
                    }
                    if (r != VK_SUCCESS) {
                        VkMemoryAllocateInfo plain{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, sz, use_mti};
                        r = AllocateMemory(dev, &plain, nullptr, &m);
                    }
                    if (r == VK_SUCCESS && m) {
                        mems[id] = m;
                        mem_sizes[id] = sz;
                        mem_mtis[id] = use_mti;
                        mem_img_ranges.erase(id);
                        mem_alias_failed.erase(id);
                        if (live_ded_img) mem_is_ded_img.insert(id);
                        else mem_is_ded_img.erase(id);
                        if (live_ded_buf) mem_ded_buf_id[id] = ded_buf_id;
                        else mem_ded_buf_id.erase(id);
                        if (hv) {
                            void* ptr = nullptr;
                            if (MapMemory(dev, m, 0, sz, 0, &ptr) == VK_SUCCESS && ptr) {
                                std::memset(ptr, 0, (size_t)sz);
                                mapped_ptrs[id] = reinterpret_cast<uint8_t*>(ptr);
                            }
                        } else if (sz >= 4 && sz <= 1024ull * 1024ull * 1024ull && !live_ded_img) {
                            // Zero-initialize DEVICE_LOCAL heaps (matches DX12 WDDM zero-page guarantee for deterministic replay!)
                            VkBufferCreateInfo zbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz,
                                VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
                            VkBuffer zb = VK_NULL_HANDLE;
                            if (CreateBuffer(dev, &zbci, nullptr, &zb) == VK_SUCCESS && zb) {
                                VkMemoryRequirements zmr{};
                                GetBufferMemoryRequirements(dev, zb, &zmr);
                                if ((zmr.memoryTypeBits & (1u << use_mti)) && zmr.size <= sz &&
                                    BindBufferMemory(dev, zb, m, 0) == VK_SUCCESS) {
                                    // Zero-fill newly allocated DEVICE_LOCAL memory immediately on q_slots[3] (never blocks on
                                    // unresolved MQ submits, never lingers in slots[cur_slot].cbs across MQ mode switch, and
                                    // costs ~0.01 ms/frame amortized since Kyoto steady-state has <0.05 allocs/frame).
                                    VkQueue zq = q_slots[3] ? q_slots[3] : q;
                                    if (!sync_mode && seen_mq) {
                                        submit_mq_upload_cmd([&](VkCommandBuffer zcb) {
                                            CmdFillBuffer(zcb, zb, 0, sz & ~3ull, 0u);
                                            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                                            CmdPipelineBarrier(zcb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                               0, 1, &mb, 0, nullptr, 0, nullptr);
                                        });
                                        if (!device_lost && WaitSemaphores && upload_sem && upload_sem_val > 0) {
                                            VkSemaphoreWaitInfo swi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &upload_sem, &upload_sem_val};
                                            WaitSemaphores(dev, &swi, UINT64_MAX);
                                        } else if (!device_lost) {
                                            QueueWaitIdle(zq);
                                        }
                                    } else {
                                        ResetCommandBuffer(aux_cb, 0);
                                        VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                            VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                                        BeginCommandBuffer(aux_cb, &cbi);
                                        CmdFillBuffer(aux_cb, zb, 0, sz & ~3ull, 0u);
                                        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                                        CmdPipelineBarrier(aux_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                           0, 1, &mb, 0, nullptr, 0, nullptr);
                                        EndCommandBuffer(aux_cb);
                                        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                                        si.commandBufferCount = 1; si.pCommandBuffers = &aux_cb;
                                        QueueSubmit(zq, 1, &si, VK_NULL_HANDLE);
                                        QueueWaitIdle(zq);
                                    }
                                }
                                if (zb) DestroyBuffer(dev, zb, nullptr);
                            }
                        }
                    } else {
                        stat_mem_fail++;
                        if (stat_mem_fail <= 10)
                            fprintf(stderr, "[replay] WARN: AllocateMemory failed r=%d id=0x%llx sz=%llu mti=%u oca=0x%llx\n",
                                    (int)r, (unsigned long long)id, (unsigned long long)sz, use_mti, (unsigned long long)opaque_addr);
                    }
                    break;
                }
                case SMCL_OP_FREE_MEM: {
                    ensure_lazy_retire_for_hazard();
                    uint64_t id = c.u64();
                    auto old = mems.find(id);
                    if (old != mems.end()) {
                        // Drain before FreeMemory so freed GPU VA is immediately available for subsequent opaque_capture_address allocations!
                        if (!sync_mode && has_gpu_work_inflight()) drain_all_gpu();
                        bool was_mapped = (mapped_ptrs.count(id) != 0);
                        mapped_ptrs.erase(id);
                        auto ait = mem_alias_bufs.find(id);
                        if (ait != mem_alias_bufs.end()) { if (DestroyBuffer) DestroyBuffer(dev, ait->second, nullptr); mem_alias_bufs.erase(ait); }
                        if (was_mapped && UnmapMemory) UnmapMemory(dev, old->second);
                        if (FreeMemory) FreeMemory(dev, old->second, nullptr);
                        mems.erase(old);
                    }
                    mem_shadows.erase(id);
                    mem_sizes.erase(id);
                    mem_mtis.erase(id);
                    mem_img_ranges.erase(id);
                    mem_is_ded_img.erase(id);
                    mem_alias_sizes.erase(id);
                    mem_ded_buf_id.erase(id);
                    mem_full_buf_id.erase(id);
                    mem_alias_failed.erase(id);
                    break;
                }
                case SMCL_OP_DESTROY_OBJ: {
                    ensure_lazy_retire_for_hazard();
                    uint8_t kind = c.u8();
                    uint64_t oid = c.u64();
                    stat_destroys++;
                    bool defer = (!sync_mode && has_gpu_work_inflight());
                    auto& dd = slots[cur_slot].destroys;
                    switch (kind) {
                        case SMCL_DESTROY_BUF: {
                            auto it = bufs.find(oid);
                            if (it != bufs.end()) {
                                if (it->second && it->second != dummy_buf) {
                                    if (defer) dd.bufs.push_back(it->second);
                                    else if (DestroyBuffer) DestroyBuffer(dev, it->second, nullptr);
                                }
                                bufs.erase(it);
                            }
                            buf_sizes.erase(oid);
                            break;
                        }
                        case SMCL_DESTROY_IMG: {
                            auto it = imgs.find(oid);
                            if (it != imgs.end()) {
                                erase_img_layouts(it->second);
                                if (it->second && it->second != dummy_img) {
                                    if (defer) dd.imgs.push_back(it->second);
                                    else if (DestroyImage) DestroyImage(dev, it->second, nullptr);
                                }
                                imgs.erase(it);
                            }
                            img_flags.erase(oid);
                            img_metas.erase(oid);
                            auto bit = img_bound_mem.find(oid);
                            if (bit != img_bound_mem.end()) {
                                if (bit->second.ded_mem) {
                                    if (defer) dd.mems.push_back({bit->second.ded_mem, false});
                                    else if (FreeMemory) FreeMemory(dev, bit->second.ded_mem, nullptr);
                                }
                                auto rit = mem_img_ranges.find(bit->second.mid);
                                if (rit != mem_img_ranges.end()) {
                                    auto& v = rit->second;
                                    for (size_t k = 0; k < v.size(); ++k) {
                                        if (v[k].first == bit->second.lo && v[k].second == bit->second.hi) {
                                            v.erase(v.begin() + k);
                                            break;
                                        }
                                    }
                                }
                                img_bound_mem.erase(bit);
                            }
                            break;
                        }
                        case SMCL_DESTROY_IVIEW: {
                            auto it = views.find(oid);
                            if (it != views.end()) {
                                if (it->second && it->second != dummy_view) {
                                    if (defer) dd.iviews.push_back(it->second);
                                    else if (DestroyImageView) DestroyImageView(dev, it->second, nullptr);
                                }
                                views.erase(it);
                            }
                            view_metas.erase(oid);
                            break;
                        }
                        case SMCL_DESTROY_BVIEW: {
                            auto it = bviews.find(oid);
                            if (it != bviews.end()) {
                                if (it->second && it->second != dummy_bview) {
                                    if (defer) dd.bviews.push_back(it->second);
                                    else if (DestroyBufferView) DestroyBufferView(dev, it->second, nullptr);
                                }
                                bviews.erase(it);
                            }
                            break;
                        }
                        case SMCL_DESTROY_MOD: {
                            auto it = mods.find(oid);
                            if (it != mods.end()) {
                                if (it->second) deferred_mods.push_back(it->second);
                                mods.erase(it);
                            }
                            break;
                        }
                        case SMCL_DESTROY_PIPE: {
                            lazy_pipes.erase(oid);
                            tap_saved_gfx_pipes.erase(oid);
                            tap_saved_comp_pipes.erase(oid);
                            taint_pipe_reflects.erase(oid);
                            pipe_metas.erase(oid);
                            auto it = pipes.find(oid);
                            if (it != pipes.end()) {
                                if (it->second) {
                                    if (defer) dd.pipes.push_back(it->second);
                                    else if (DestroyPipeline) DestroyPipeline(dev, it->second, nullptr);
                                }
                                pipes.erase(it);
                            }
                            break;
                        }
                        case SMCL_DESTROY_SAMP: {
                            auto it = samps.find(oid);
                            if (it != samps.end()) {
                                if (it->second && it->second != dummy_samp) {
                                    if (defer) dd.samps.push_back(it->second);
                                    else if (DestroySampler) DestroySampler(dev, it->second, nullptr);
                                }
                                samps.erase(it);
                            }
                            break;
                        }
                        case SMCL_DESTROY_DSL: {
                            auto it = dsls.find(oid);
                            if (it != dsls.end()) {
                                if (it->second) {
                                    if (defer) dd.dsls.push_back(it->second);
                                    else if (DestroyDescriptorSetLayout) DestroyDescriptorSetLayout(dev, it->second, nullptr);
                                }
                                dsls.erase(it);
                            }
                            dsl_metas.erase(oid);
                            break;
                        }
                        case SMCL_DESTROY_PL: {
                            auto it = pls.find(oid);
                            if (it != pls.end()) {
                                if (it->second) deferred_pls.push_back(it->second);
                                pls.erase(it);
                            }
                            break;
                        }
                        case SMCL_DESTROY_FB: {
                            auto it = fbs.find(oid);
                            if (it != fbs.end()) {
                                if (it->second) {
                                    if (defer) dd.fbs.push_back(it->second);
                                    else if (DestroyFramebuffer) DestroyFramebuffer(dev, it->second, nullptr);
                                }
                                fbs.erase(it);
                            }
                            fb_metas.erase(oid);
                            break;
                        }
                        case SMCL_DESTROY_RP: {
                            auto it = rps.find(oid);
                            if (it != rps.end()) {
                                if (it->second) deferred_rps.push_back(it->second);
                                rps.erase(it);
                            }
                            rp_metas.erase(oid);
                            break;
                        }
                        case SMCL_DESTROY_QPOOL: {
                            auto it = qpools.find(oid);
                            if (it != qpools.end()) {
                                if (it->second) {
                                    if (defer) dd.qpools.push_back(it->second);
                                    else if (DestroyQueryPool) DestroyQueryPool(dev, it->second, nullptr);
                                }
                                qpools.erase(it);
                            }
                            break;
                        }
                        case SMCL_DESTROY_SEM: {
                            auto it = sems.find(oid);
                            if (it != sems.end()) {
                                if (it->second) {
                                    if (defer) dd.sems.push_back(it->second);
                                    else if (DestroySemaphore) DestroySemaphore(dev, it->second, nullptr);
                                }
                                sems.erase(it);
                            }
                            break;
                        }
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                        case SMCL_DESTROY_AS: {
                            auto it = asses.find(oid);
                            if (it != asses.end()) {
                                if (it->second) {
                                    if (defer) dd.asses.push_back(it->second);
                                    else if (DestroyAccelerationStructureKHR) DestroyAccelerationStructureKHR(dev, it->second, nullptr);
                                }
                                asses.erase(it);
                            }
                            as_sizes.erase(oid);
                            break;
                        }
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
                        case SMCL_DESTROY_MICROMAP: {
                            auto it = micromaps.find(oid);
                            if (it != micromaps.end()) {
                                if (it->second) {
                                    if (defer) dd.micromaps.push_back(it->second);
                                    else if (DestroyMicromapEXT) DestroyMicromapEXT(dev, it->second, nullptr);
                                }
                                micromaps.erase(it);
                            }
                            break;
                        }
#endif
                        default: break;
                    }
                    break;
                }
                case SMCL_OP_CREATE_BUFFER:
                case SMCL_OP_CREATE_BUFFER_V2: {
                    ensure_lazy_retire_for_hazard();
                    uint64_t id = c.u64(), sz = c.u64();
                    uint32_t usage = c.u32(), sharing = c.u32();
                    (void)sharing;
                    uint32_t flags = 0u;
                    uint64_t opaque_addr = 0ULL;
                    if (op == SMCL_OP_CREATE_BUFFER_V2) {
                        flags = c.u32();
                        opaque_addr = c.u64();
                    }
                    if (!has_bda_cr) { flags &= ~VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT; opaque_addr = 0ULL; }
                    else if (opaque_addr != 0ULL) flags |= VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
                    VkBufferOpaqueCaptureAddressCreateInfo boca{VK_STRUCTURE_TYPE_BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO, nullptr, opaque_addr};
                    VkBufferUsageFlags eff_usage = (VkBufferUsageFlags)usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                        (tap_cfg.id_pass_enabled ? (VkBufferUsageFlags)VK_BUFFER_USAGE_TRANSFER_SRC_BIT : (VkBufferUsageFlags)0u);
                    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                        (has_bda_cr && opaque_addr != 0ULL) ? (void*)&boca : nullptr,
                        (VkBufferCreateFlags)flags, sz, eff_usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
                    VkBuffer b = VK_NULL_HANDLE;
                    VkResult br = CreateBuffer(dev, &bci, nullptr, &b);
                    if (br != VK_SUCCESS && !sync_mode && opaque_addr != 0ULL) {
                        if (has_gpu_work_inflight()) {
                            drain_all_gpu();
                            br = CreateBuffer(dev, &bci, nullptr, &b);
                        }
                        if (br != VK_SUCCESS && !mem_alias_bufs.empty()) {
                            drain_all_gpu();
                            destroy_aliases();
                            br = CreateBuffer(dev, &bci, nullptr, &b);
                        }
                    }
                    if (br != VK_SUCCESS && eff_usage != (VkBufferUsageFlags)usage) {
                        bci.usage = (VkBufferUsageFlags)usage;
                        br = CreateBuffer(dev, &bci, nullptr, &b);
                    }
                    if (br != VK_SUCCESS && (opaque_addr != 0ULL || (flags & VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT))) {
                        stat_bda_cr_fallback++;
                        fprintf(stderr, "[replay] WARN: CREATE_BUF_V2 bda_cr_fb #%llu fid=%llu id=0x%llx sz=%llu u=0x%x oca=0x%llx r=%d\n",
                                (unsigned long long)stat_bda_cr_fallback, (unsigned long long)fid, (unsigned long long)id,
                                (unsigned long long)sz, usage, (unsigned long long)opaque_addr, (int)br);
                        bci.pNext = nullptr;
                        bci.flags &= ~VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
                        br = CreateBuffer(dev, &bci, nullptr, &b);
                    }
                    if (br == VK_SUCCESS && b) { bufs[id] = b; buf_sizes[id] = sz; }
                    else {
                        stat_buf_fail++;
                        if (stat_buf_fail <= 10)
                            fprintf(stderr, "[replay] WARN: CreateBuffer failed r=%d id=0x%llx sz=%llu u=0x%x fl=0x%x oca=0x%llx\n",
                                    (int)br, (unsigned long long)id, (unsigned long long)sz, usage, flags, (unsigned long long)opaque_addr);
                    }
                    break;
                }
                case SMCL_OP_QUEUE_BIND_SPARSE: {
                    if (!sync_mode && has_gpu_work_inflight()) drain_all_gpu();
                    uint32_t info_cnt = c.u32();
                    std::vector<VkBindSparseInfo> infos(info_cnt);
                    std::vector<std::vector<VkSparseBufferMemoryBindInfo>> sbb_vec(info_cnt);
                    std::vector<std::vector<std::vector<VkSparseMemoryBind>>> sbb_binds(info_cnt);
                    std::vector<std::vector<VkSparseImageOpaqueMemoryBindInfo>> sio_vec(info_cnt);
                    std::vector<std::vector<std::vector<VkSparseMemoryBind>>> sio_binds(info_cnt);
                    std::vector<std::vector<VkSparseImageMemoryBindInfo>> sib_vec(info_cnt);
                    std::vector<std::vector<std::vector<VkSparseImageMemoryBind>>> sib_binds(info_cnt);
                    for (uint32_t i = 0; i < info_cnt; ++i) {
                        infos[i] = {VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
                        uint32_t bbc = c.u32();
                        sbb_binds[i].resize(bbc);
                        for (uint32_t j = 0; j < bbc; ++j) {
                            uint64_t bid = c.u64();
                            uint32_t bc = c.u32();
                            VkBuffer lb = lookup(bufs, bid);
                            sbb_binds[i][j].resize(bc);
                            for (uint32_t k = 0; k < bc; ++k) {
                                auto& b = sbb_binds[i][j][k];
                                b.resourceOffset = c.u64();
                                b.size = c.u64();
                                uint64_t mid = c.u64();
                                b.memory = mid ? lookup(mems, mid) : VK_NULL_HANDLE;
                                b.memoryOffset = c.u64();
                                b.flags = (VkSparseMemoryBindFlags)c.u32();
                            }
                            if (lb && bc > 0) sbb_vec[i].push_back({lb, bc, sbb_binds[i][j].data()});
                        }
                        uint32_t ioc = c.u32();
                        sio_binds[i].resize(ioc);
                        for (uint32_t j = 0; j < ioc; ++j) {
                            uint64_t iid = c.u64();
                            uint32_t bc = c.u32();
                            VkImage li = lookup(imgs, iid);
                            sio_binds[i][j].resize(bc);
                            for (uint32_t k = 0; k < bc; ++k) {
                                auto& b = sio_binds[i][j][k];
                                b.resourceOffset = c.u64();
                                b.size = c.u64();
                                uint64_t mid = c.u64();
                                b.memory = mid ? lookup(mems, mid) : VK_NULL_HANDLE;
                                b.memoryOffset = c.u64();
                                b.flags = (VkSparseMemoryBindFlags)c.u32();
                            }
                            if (li && bc > 0) sio_vec[i].push_back({li, bc, sio_binds[i][j].data()});
                        }
                        uint32_t ibc = c.u32();
                        sib_binds[i].resize(ibc);
                        for (uint32_t j = 0; j < ibc; ++j) {
                            uint64_t iid = c.u64();
                            uint32_t bc = c.u32();
                            VkImage li = lookup(imgs, iid);
                            sib_binds[i][j].resize(bc);
                            for (uint32_t k = 0; k < bc; ++k) {
                                auto& b = sib_binds[i][j][k];
                                c.pod(b.subresource);
                                c.pod(b.offset);
                                c.pod(b.extent);
                                uint64_t mid = c.u64();
                                b.memory = mid ? lookup(mems, mid) : VK_NULL_HANDLE;
                                b.memoryOffset = c.u64();
                                b.flags = (VkSparseMemoryBindFlags)c.u32();
                            }
                            if (li && bc > 0) sib_vec[i].push_back({li, bc, sib_binds[i][j].data()});
                        }
                        infos[i].bufferBindCount = (uint32_t)sbb_vec[i].size();
                        infos[i].pBufferBinds = sbb_vec[i].empty() ? nullptr : sbb_vec[i].data();
                        infos[i].imageOpaqueBindCount = (uint32_t)sio_vec[i].size();
                        infos[i].pImageOpaqueBinds = sio_vec[i].empty() ? nullptr : sio_vec[i].data();
                        infos[i].imageBindCount = (uint32_t)sib_vec[i].size();
                        infos[i].pImageBinds = sib_vec[i].empty() ? nullptr : sib_vec[i].data();
                    }
                    if (QueueBindSparse && info_cnt > 0) {
                        VkResult sr = QueueBindSparse(q, info_cnt, infos.data(), VK_NULL_HANDLE);
                        if (sr == VK_SUCCESS) { QueueWaitIdle(q); stat_sparse_binds++; }
                        else {
                            stat_sparse_fail++;
                            if (stat_sparse_fail <= 10) fprintf(stderr, "[replay] WARN: QueueBindSparse failed r=%d\n", (int)sr);
                        }
                    }
                    break;
                }
                case SMCL_OP_BIND_BUF_MEM: {
                    uint64_t bid = c.u64(), mid = c.u64(), off = c.u64();
                    buf_bind_mem[bid] = {mid, off};
                    VkBuffer b = lookup(bufs, bid); VkDeviceMemory m = lookup(mems, mid);
                    if (b && m) {
                        VkResult bbr = BindBufferMemory(dev, b, m, off);
                        if (bbr != VK_SUCCESS) {
                            stat_buf_bind_fail++;
                            if (stat_buf_bind_fail <= 10)
                                fprintf(stderr, "[replay] WARN: BindBufferMemory failed r=%d bid=0x%llx mid=0x%llx off=%llu\n",
                                        (int)bbr, (unsigned long long)bid, (unsigned long long)mid, (unsigned long long)off);
                        } else if (off == 0) {
                            auto bsit = buf_sizes.find(bid);
                            auto msit = mem_sizes.find(mid);
                            if (bsit != buf_sizes.end() && msit != mem_sizes.end() && bsit->second >= msit->second) {
                                mem_full_buf_id[mid] = bid;
                            }
                        }
                    }
                    break;
                }
                case SMCL_OP_GET_BDA: {
                    uint64_t bid = c.u64(), rec_bda = c.u64(), bsz = c.u64();
                    VkBuffer b = lookup(bufs, bid);
                    if (b && rec_bda && GetBufferDeviceAddress) {
                        VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, b};
                        VkDeviceAddress live_bda = GetBufferDeviceAddress(dev, &ai);
                        auto sit = buf_sizes.find(bid);
                        if (sit != buf_sizes.end() && sit->second > bsz) bsz = sit->second;
                        if (live_bda == rec_bda) {
                            stat_bda_exact++;
                        } else {
                            stat_bda_reloc++;
                            if (stat_bda_reloc <= 5)
                                fprintf(stderr, "[replay] NOTE: BDA reloc #%llu buf=0x%llx rec=0x%llx live=0x%llx sz=%llu\n",
                                        (unsigned long long)stat_bda_reloc, (unsigned long long)bid,
                                        (unsigned long long)rec_bda, (unsigned long long)live_bda, (unsigned long long)bsz);
                            register_bda(rec_bda, bsz, live_bda);
                        }
                    }
                    break;
                }
                case SMCL_OP_CREATE_IMAGE:
                case SMCL_OP_CREATE_IMAGE_V2: {
                    uint64_t id = c.u64();
                    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
                    ici.imageType = (VkImageType)c.u32();
                    ici.format = (VkFormat)c.u32();
                    ici.extent.width = c.u32(); ici.extent.height = c.u32(); ici.extent.depth = c.u32();
                    ici.mipLevels = c.u32(); ici.arrayLayers = c.u32();
                    ici.samples = (VkSampleCountFlagBits)c.u32();
                    ici.tiling = (VkImageTiling)c.u32();
                    ici.usage = (VkImageUsageFlags)c.u32();
                    ici.flags = (VkImageCreateFlags)c.u32();
                    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    std::vector<VkFormat> vfmts;
                    VkImageFormatListCreateInfo flci{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
                    if (op == SMCL_OP_CREATE_IMAGE_V2) {
                        uint32_t vfc = c.u32();
                        vfmts.resize(vfc);
                        for (uint32_t k = 0; k < vfc; ++k) c.pod(vfmts[k]);
                        if (vfc) { flci.viewFormatCount = vfc; flci.pViewFormats = vfmts.data(); ici.pNext = &flci; }
                    }
                    VkImage im = VK_NULL_HANDLE;
                    bool want_clear_usage = ((ici.flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) == 0u);
                    bool want_tap_src = (tap_cfg.enabled && want_clear_usage &&
                        ((ici.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) != 0u));
                    VkImageUsageFlags orig_u = ici.usage;
                    if (want_clear_usage) ici.usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
                    if (want_tap_src) ici.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                    VkResult cr = CreateImage(dev, &ici, nullptr, &im);
                    if (cr != VK_SUCCESS && want_tap_src && (orig_u & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0u) {
                        ici.usage = orig_u | (want_clear_usage ? (VkImageUsageFlags)VK_IMAGE_USAGE_TRANSFER_DST_BIT : (VkImageUsageFlags)0u);
                        cr = CreateImage(dev, &ici, nullptr, &im);
                    }
                    if (cr != VK_SUCCESS && want_clear_usage && (orig_u & VK_IMAGE_USAGE_TRANSFER_DST_BIT) == 0u) {
                        ici.usage = orig_u;
                        cr = CreateImage(dev, &ici, nullptr, &im);
                    }
                    if (cr == VK_SUCCESS && im) {
                        imgs[id] = im;
                        img_flags[id] = ici.flags;
                        img_metas[id] = {ici.format, ici.mipLevels, ici.arrayLayers,
                            (ici.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0u,
                            ici.extent.width, ici.extent.height, (uint32_t)ici.samples, false,
                            (ici.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0u,
                            (uint32_t)orig_u, (uint32_t)ici.flags, 0u, 0u};
                        img_layouts[im] = VK_IMAGE_LAYOUT_UNDEFINED;
                    } else {
                        stat_img_fail++;
                        if (stat_img_fail <= 10)
                            fprintf(stderr, "[replay] WARN: CreateImage failed id=0x%llx fmt=%d %ux%ux%u u=0x%x fl=0x%x\n",
                                    (unsigned long long)id, (int)ici.format, ici.extent.width, ici.extent.height, ici.extent.depth,
                                    (unsigned)ici.usage, (unsigned)ici.flags);
                    }
                    break;
                }
                case SMCL_OP_BIND_IMG_MEM: {
                    uint64_t iid = c.u64(), mid = c.u64(), off = c.u64();
                    VkImage im = lookup(imgs, iid); VkDeviceMemory m = lookup(mems, mid);
                    if (im && m) {
                        VkMemoryRequirements imr{};
                        GetImageMemoryRequirements(dev, im, &imr);
                        bool is_hv = (mapped_ptrs.count(mid) != 0);
                        if (is_hv) {
                            auto imit = img_metas.find(iid);
                            if (imit != img_metas.end()) imit->second.write_ops |= (1u << 8u);
                        }
                        auto mit = mem_sizes.find(mid);
                        auto tit = mem_mtis.find(mid);
                        VkDeviceSize msz = (mit != mem_sizes.end()) ? mit->second : 0;
                        uint32_t mti = (tit != mem_mtis.end()) ? tit->second : 0u;
                        bool overlap = false;
                        if (!is_hv && imr.size > 0) {
                            auto rit = mem_img_ranges.find(mid);
                            if (rit != mem_img_ranges.end()) {
                                for (const auto& rg : rit->second) {
                                    if (off < rg.second && (off + imr.size) > rg.first) { overlap = true; break; }
                                }
                            }
                        }
                        bool ok_sz = (off + imr.size <= msz);
                        bool ok_al = (imr.alignment == 0 || (off % imr.alignment) == 0);
                        bool ok_mt = ((imr.memoryTypeBits & (1u << mti)) != 0u);
                        // Preserve 1:1 DX12 placed-resource memory aliasing whenever the target ICD satisfies
                        // size, alignment, and memoryTypeBits (same-ICD RTX HW or SmRast). Only fall back to
                        // isolated dedicated memory when cross-ICD tiling/alignment requirements differ.
                        bool force_ded = (getenv("SMRAST_REPLAY_DED_IMG") != nullptr && atoi(getenv("SMRAST_REPLAY_DED_IMG")) != 0);
                        bool fit = !force_ded && ok_sz && ok_al && ok_mt;
                        VkResult ir = fit ? BindImageMemory(dev, im, m, off) : VK_ERROR_UNKNOWN;
                        bool bound_ok = false;
                        bool used_dedicated = false;
                        if (ir == VK_SUCCESS) {
                            bound_ok = true;
                            if (!is_hv && imr.size > 0) {
                                mem_img_ranges[mid].push_back({off, off + imr.size});
                                img_bound_mem[iid] = {mid, off, off + imr.size, VK_NULL_HANDLE};
                            }
                        } else {
                            if (force_ded || overlap) stat_img_ovl_dedicated++;
                            else if (!ok_sz) stat_img_fit_size++;
                            else if (!ok_al) stat_img_fit_align++;
                            else if (!ok_mt) stat_img_fit_mti++;
                            else stat_img_bind_fail++;
                            VkMemoryDedicatedAllocateInfo idai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, nullptr, im, VK_NULL_HANDLE};
                            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &idai, imr.size,
                                find_mem_type(imr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                            VkDeviceMemory dm = VK_NULL_HANDLE;
                            VkResult ar = AllocateMemory(dev, &mai, nullptr, &dm);
                            if (ar != VK_SUCCESS) { mai.pNext = nullptr; ar = AllocateMemory(dev, &mai, nullptr, &dm); }
                            if (ar == VK_SUCCESS && dm) {
                                if (BindImageMemory(dev, im, dm, 0) == VK_SUCCESS) { bound_ok = true; used_dedicated = true; }
                                else stat_img_bind_fail++;
                                img_bound_mem[iid] = {0, 0, 0, dm};
                            } else {
                                stat_mem_fail++;
                            }
                        }
                        // Zero-clear newly created dedicated images (both fallback and app-dedicated DEVICE_LOCAL);
                        // NEVER wipe app placed-heap memory (those heaps are already zeroed once at ALLOC_MEM!).
                        bool is_app_ded_img = (mem_is_ded_img.count(mid) != 0);
                        if (bound_ok && (used_dedicated || is_app_ded_img) && !is_hv) {
                            auto im_it = img_metas.find(iid);
                            if (im_it != img_metas.end() && im_it->second.can_xfer_dst) {
                                VkFormat fmt = im_it->second.fmt;
                                bool is_ds = (fmt == VK_FORMAT_D16_UNORM || fmt == VK_FORMAT_X8_D24_UNORM_PACK32 ||
                                              fmt == VK_FORMAT_D32_SFLOAT || fmt == VK_FORMAT_S8_UINT ||
                                              fmt == VK_FORMAT_D16_UNORM_S8_UINT || fmt == VK_FORMAT_D24_UNORM_S8_UINT ||
                                              fmt == VK_FORMAT_D32_SFLOAT_S8_UINT);
                                bool is_bc = (fmt >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && fmt <= VK_FORMAT_BC7_SRGB_BLOCK);
                                if (!is_bc) {
                                    VkImageAspectFlags asp = is_ds ? ((fmt == VK_FORMAT_S8_UINT) ? VK_IMAGE_ASPECT_STENCIL_BIT
                                        : ((fmt == VK_FORMAT_D16_UNORM || fmt == VK_FORMAT_X8_D24_UNORM_PACK32 || fmt == VK_FORMAT_D32_SFLOAT)
                                           ? VK_IMAGE_ASPECT_DEPTH_BIT : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)))
                                        : VK_IMAGE_ASPECT_COLOR_BIT;
                                    VkImageSubresourceRange srr{asp, 0, im_it->second.mips, 0, im_it->second.layers};
                                    VkQueue cq = q_slots[3] ? q_slots[3] : q;
                                    if (!sync_mode && seen_mq) {
                                        submit_mq_upload_cmd([&](VkCommandBuffer ccb) {
                                            VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im, srr};
                                            CmdPipelineBarrier(ccb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);
                                            if (is_ds) {
                                                VkClearDepthStencilValue dsv{0.0f, 0u};
                                                CmdClearDepthStencilImage(ccb, im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &dsv, 1, &srr);
                                            } else {
                                                VkClearColorValue cv{};
                                                CmdClearColorImage(ccb, im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &srr);
                                            }
                                            VkImageMemoryBarrier b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im, srr};
                                            CmdPipelineBarrier(ccb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);
                                        });
                                        if (!device_lost && WaitSemaphores && upload_sem && upload_sem_val > 0) {
                                            VkSemaphoreWaitInfo swi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &upload_sem, &upload_sem_val};
                                            WaitSemaphores(dev, &swi, UINT64_MAX);
                                        } else if (!device_lost) {
                                            QueueWaitIdle(cq);
                                        }
                                    } else {
                                        ResetCommandBuffer(aux_cb, 0);
                                        VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                                        BeginCommandBuffer(aux_cb, &cbi);
                                        VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im, srr};
                                        CmdPipelineBarrier(aux_cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);
                                        if (is_ds) {
                                            VkClearDepthStencilValue dsv{0.0f, 0u};
                                            CmdClearDepthStencilImage(aux_cb, im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &dsv, 1, &srr);
                                        } else {
                                            VkClearColorValue cv{};
                                            CmdClearColorImage(aux_cb, im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &srr);
                                        }
                                        VkImageMemoryBarrier b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im, srr};
                                        CmdPipelineBarrier(aux_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);
                                        EndCommandBuffer(aux_cb);
                                        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &aux_cb;
                                        QueueSubmit(cq, 1, &si, VK_NULL_HANDLE); QueueWaitIdle(cq);
                                    }
                                    img_layouts[im] = VK_IMAGE_LAYOUT_GENERAL;
                                }
                            }
                        }
                    }
                    break;
                }
                case SMCL_OP_CREATE_SWAPCHAIN_IMG: {
                    uint64_t id = c.u64();
                    VkFormat fmt = (VkFormat)c.u32();
                    uint32_t w = c.u32(), h = c.u32();
                    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, fmt,
                        {w, h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                        VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
                    VkImage im = VK_NULL_HANDLE;
                    if (CreateImage(dev, &ici, nullptr, &im) == VK_SUCCESS && im) {
                        VkMemoryRequirements mr{};
                        GetImageMemoryRequirements(dev, im, &mr);
                        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                            find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                        VkDeviceMemory sm = VK_NULL_HANDLE;
                        if (AllocateMemory(dev, &mai, nullptr, &sm) == VK_SUCCESS && sm) BindImageMemory(dev, im, sm, 0);
                        imgs[id] = im;
                        img_metas[id] = {fmt, 1u, 1u, true, w, h, 1u, true, true};
                    }
                    break;
                }
                case SMCL_OP_CREATE_IMG_VIEW:
                case SMCL_OP_CREATE_IMG_VIEW_V2: {
                    uint64_t vid = c.u64(), iid = c.u64();
                    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                    vci.image = lookup(imgs, iid);
                    vci.viewType = (VkImageViewType)c.u32();
                    vci.format = (VkFormat)c.u32();
                    vci.subresourceRange.aspectMask = (VkImageAspectFlags)c.u32();
                    vci.subresourceRange.baseMipLevel = c.u32();
                    vci.subresourceRange.levelCount = c.u32();
                    vci.subresourceRange.baseArrayLayer = c.u32();
                    vci.subresourceRange.layerCount = c.u32();
                    vci.components.r = (VkComponentSwizzle)c.u8();
                    vci.components.g = (VkComponentSwizzle)c.u8();
                    vci.components.b = (VkComponentSwizzle)c.u8();
                    vci.components.a = (VkComponentSwizzle)c.u8();
                    VkImageViewUsageCreateInfo ivu{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
                    VkImageViewMinLodCreateInfoEXT ivml{VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT};
                    VkImageViewSlicedCreateInfoEXT ivsl{VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT};
                    if (op == SMCL_OP_CREATE_IMG_VIEW_V2) {
                        uint8_t em = c.u8();
                        auto link_v = [&](void* s) {
                            reinterpret_cast<VkBaseOutStructure*>(s)->pNext = const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(vci.pNext));
                            vci.pNext = s;
                        };
                        if (em & 1u) { ivu.usage = (VkImageUsageFlags)c.u32(); link_v(&ivu); }
                        if (em & 2u) { c.pod(ivml.minLod); if (has_min_lod) link_v(&ivml); }
                        if (em & 4u) { ivsl.sliceOffset = c.u32(); ivsl.sliceCount = c.u32(); if (has_sliced_3d) link_v(&ivsl); }
                    }
                    VkImageView v = VK_NULL_HANDLE;
                    VkResult vr = vci.image ? CreateImageView(dev, &vci, nullptr, &v) : VK_ERROR_UNKNOWN;
                    if (vr == VK_SUCCESS && v) {
                        views[vid] = v;
                        if (tap_cfg.enabled) {
                            view_metas[vid] = {iid, vci.format, vci.subresourceRange.aspectMask,
                                               vci.subresourceRange.baseMipLevel, vci.subresourceRange.baseArrayLayer};
                            view_to_img_id[vid] = iid;
                        }
                    } else {
                        stat_iview_fail++;
                        if (stat_iview_fail <= 10)
                            fprintf(stderr, "[replay] WARN: CreateImageView failed r=%d vid=0x%llx iid=0x%llx fmt=%d vt=%d\n",
                                    (int)vr, (unsigned long long)vid, (unsigned long long)iid, (int)vci.format, (int)vci.viewType);
                    }
                    break;
                }
                case SMCL_OP_CREATE_BUF_VIEW:
                case SMCL_OP_CREATE_BUF_VIEW_V2: {
                    uint64_t bvid = c.u64(), bid = c.u64();
                    VkBufferViewCreateInfo bvci{VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO};
                    bvci.buffer = lookup(bufs, bid);
                    bvci.format = (VkFormat)c.u32();
                    bvci.offset = c.u64();
                    bvci.range = c.u64();
                    uint64_t usage2 = (op == SMCL_OP_CREATE_BUF_VIEW_V2) ? c.u64() : 0ULL;
                    VkBufferUsageFlags2CreateInfoKHR bu2{VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR, nullptr, (VkBufferUsageFlags2KHR)usage2};
                    if (usage2 != 0ULL && has_maint5) bvci.pNext = &bu2;
                    VkBufferView bv = VK_NULL_HANDLE;
                    VkResult bvr = (bvci.buffer && CreateBufferView) ? CreateBufferView(dev, &bvci, nullptr, &bv) : VK_ERROR_UNKNOWN;
                    if (bvr == VK_SUCCESS && bv) bviews[bvid] = bv;
                    else {
                        stat_bview_fail++;
                        if (stat_bview_fail <= 10)
                            fprintf(stderr, "[replay] WARN: CreateBufferView failed r=%d bvid=0x%llx bid=0x%llx fmt=%d\n",
                                    (int)bvr, (unsigned long long)bvid, (unsigned long long)bid, (int)bvci.format);
                    }
                    break;
                }
                case SMCL_OP_CREATE_SAMPLER:
                case SMCL_OP_CREATE_SAMPLER_V2: {
                    uint64_t sid = c.u64();
                    VkSamplerCreateInfo sci{};
                    if (!c.pod(sci)) break;
                    sci.pNext = nullptr;
                    VkSamplerCustomBorderColorCreateInfoEXT cbc{VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
                    VkSamplerReductionModeCreateInfo rmc{VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO};
                    if (op == SMCL_OP_CREATE_SAMPLER_V2) {
                        uint8_t em = c.u8();
                        auto link_s = [&](void* s) {
                            reinterpret_cast<VkBaseOutStructure*>(s)->pNext = const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(sci.pNext));
                            sci.pNext = s;
                        };
                        if (em & 1u) { c.pod(cbc.customBorderColor); cbc.format = (VkFormat)c.u32(); if (has_custom_border) link_s(&cbc); }
                        if (em & 2u) { rmc.reductionMode = (VkSamplerReductionMode)c.u32(); link_s(&rmc); }
                    }
                    VkSampler s = VK_NULL_HANDLE;
                    if (CreateSampler(dev, &sci, nullptr, &s) == VK_SUCCESS && s) samps[sid] = s;
                    else stat_samp_fail++;
                    break;
                }
                case SMCL_OP_SHADER_MODULE: {
                    uint64_t mid = c.u64(); uint32_t cb_sz = c.u32(); uint64_t h0 = c.u64(), h1 = c.u64();
                    (void)cb_sz;
                    std::string pf = find_pool_file(pool_dir, h0, h1, "spv");
                    std::vector<uint8_t> spv;
                    if (!pf.empty() && zstd.read_file(pf, spv) && spv.size() >= 20) {
                        uint64_t skey = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
                        mod_spv_key[mid] = skey;
                        uint64_t sh = 0ull;
                        if (tap_cfg.enabled) {
                            sh = sm_replay_tap_hash_spv(reinterpret_cast<const uint32_t*>(spv.data()), spv.size() / 4u);
                            mod_spv_hash[mid] = sh;
                            inline_mod_spv_hash[skey] = sh;
                        }
                        if (tap_cfg.asset_mrt_enabled || (tap_cfg.gbuf_enabled && sh != 0ull && tap_fs_normal_info.find(sh) == tap_fs_normal_info.end())) {
                            size_t nw = spv.size() / 4u;
                            std::vector<uint32_t> words(nw);
                            std::memcpy(words.data(), spv.data(), nw * 4u);
                            if (tap_cfg.gbuf_enabled && sh != 0ull && tap_fs_normal_info.find(sh) == tap_fs_normal_info.end()) {
                                tap_fs_normal_info[sh] = sm_spirv_detect_fs_normal_mrt(words);
                            }
                            if (tap_cfg.asset_mrt_enabled && inline_mod_spv_words.find(skey) == inline_mod_spv_words.end()) {
                                inline_mod_spv_words[skey] = std::move(words);
                            }
                        }
                        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size(), (const uint32_t*)spv.data()};
                        VkShaderModule sm = VK_NULL_HANDLE;
                        if (CreateShaderModule(dev, &smci, nullptr, &sm) == VK_SUCCESS && sm) mods[mid] = sm;
                        else stat_mod_fail++;
                    }
                    break;
                }
                case SMCL_OP_CREATE_DSL:
                case SMCL_OP_CREATE_DSL_V2: {
                    uint64_t id = c.u64(); uint32_t flags = c.u32(), cnt = c.u32();
                    std::vector<VkDescriptorSetLayoutBinding> bs(cnt);
                    std::vector<std::vector<VkSampler>> immut_samps(cnt);
                    DslMeta meta{};
                    meta.is_uab = ((flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT) != 0u);
                    for (uint32_t i = 0; i < cnt; ++i) {
                        bs[i].binding = c.u32();
                        bs[i].descriptorType = (VkDescriptorType)c.u32();
                        bs[i].descriptorCount = c.u32();
                        bs[i].stageFlags = (VkShaderStageFlags)c.u32();
                        bs[i].pImmutableSamplers = nullptr;
                        if (bs[i].descriptorType == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) meta.has_mutable = true;
                        meta.bindings.push_back({bs[i].descriptorType, bs[i].descriptorCount});
                        if (op == SMCL_OP_CREATE_DSL_V2) {
                            uint8_t has_is = c.u8();
                            if (has_is) {
                                immut_samps[i].resize(bs[i].descriptorCount);
                                for (uint32_t k = 0; k < bs[i].descriptorCount; ++k) {
                                    VkSampler ls = lookup(samps, c.u64());
                                    immut_samps[i][k] = ls ? ls : dummy_samp;
                                }
                                bs[i].pImmutableSamplers = immut_samps[i].data();
                            }
                        }
                    }
                    std::vector<VkDescriptorBindingFlags> bflags;
                    VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
                    std::vector<VkMutableDescriptorTypeListEXT> mls;
                    VkMutableDescriptorTypeCreateInfoEXT mci{VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT};
                    const void* dsl_pnext = nullptr;
                    auto link_dsl = [&](void* s) {
                        reinterpret_cast<VkBaseOutStructure*>(s)->pNext = reinterpret_cast<VkBaseOutStructure*>(const_cast<void*>(dsl_pnext));
                        dsl_pnext = s;
                    };
                    if (op == SMCL_OP_CREATE_DSL_V2) {
                        uint32_t bfc = c.u32();
                        bflags.resize(bfc);
                        for (uint32_t i = 0; i < bfc; ++i) {
                            bflags[i] = (VkDescriptorBindingFlags)c.u32();
                            if (bflags[i] & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) meta.has_var_cnt = true;
                            if (bflags[i] & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT) meta.is_uab = true;
                        }
                        if (bfc > 0) {
                            bfci.bindingCount = bfc;
                            bfci.pBindingFlags = bflags.data();
                            link_dsl(&bfci);
                        }
                        uint32_t mlc = c.u32();
                        meta.mut_lists.resize(mlc);
                        mls.resize(mlc);
                        for (uint32_t i = 0; i < mlc; ++i) {
                            uint32_t tc = c.u32();
                            meta.mut_lists[i].resize(tc);
                            for (uint32_t k = 0; k < tc; ++k) meta.mut_lists[i][k] = (VkDescriptorType)c.u32();
                            mls[i].descriptorTypeCount = tc;
                            mls[i].pDescriptorTypes = tc ? meta.mut_lists[i].data() : nullptr;
                        }
                        if (mlc > 0 && has_mutable_ds) {
                            mci.mutableDescriptorTypeListCount = mlc;
                            mci.pMutableDescriptorTypeLists = mls.data();
                            link_dsl(&mci);
                        }
                    }
                    VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, dsl_pnext,
                        (VkDescriptorSetLayoutCreateFlags)flags, cnt, cnt ? bs.data() : nullptr};
                    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
                    VkResult dsr = CreateDescriptorSetLayout(dev, &dci, nullptr, &dsl);
                    if (dsr == VK_SUCCESS && dsl) {
                        dsls[id] = dsl;
                        dsl_metas[id] = std::move(meta);
                    } else {
                        stat_dsl_fail++;
                        if (stat_dsl_fail <= 10)
                            fprintf(stderr, "[replay] WARN: CreateDescriptorSetLayout failed r=%d id=0x%llx fl=0x%x cnt=%u mut=%d\n",
                                    (int)dsr, (unsigned long long)id, flags, cnt, (int)meta.has_mutable);
                    }
                    break;
                }
                case SMCL_OP_CREATE_PIPE_LAYOUT: {
                    uint64_t id = c.u64(); uint32_t sc = c.u32();
                    std::vector<VkDescriptorSetLayout> ss(sc);
                    for (uint32_t i = 0; i < sc; ++i) ss[i] = lookup(dsls, c.u64());
                    uint32_t pc = c.u32();
                    std::vector<VkPushConstantRange> pcs(pc);
                    for (uint32_t i = 0; i < pc; ++i) c.pod(pcs[i]);
                    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, sc, sc ? ss.data() : nullptr, pc, pc ? pcs.data() : nullptr};
                    VkPipelineLayout pl = VK_NULL_HANDLE;
                    if (CreatePipelineLayout(dev, &plci, nullptr, &pl) == VK_SUCCESS && pl) pls[id] = pl;
                    else stat_pl_fail++;
                    break;
                }
                case SMCL_OP_CREATE_RENDER_PASS: {
                    uint64_t id = c.u64(); uint32_t ac = c.u32();
                    std::vector<VkAttachmentDescription> atts(ac);
                    for (uint32_t i = 0; i < ac; ++i) c.pod(atts[i]);
                    uint32_t sc = c.u32();
                    std::vector<std::vector<VkAttachmentReference>> cols(sc), inps(sc);
                    std::vector<VkAttachmentReference> deps(sc);
                    std::vector<VkSubpassDescription> sps(sc);
                    for (uint32_t s = 0; s < sc; ++s) {
                        sps[s].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
                        uint32_t cc = c.u32(); cols[s].resize(cc);
                        for (uint32_t k = 0; k < cc; ++k) c.pod(cols[s][k]);
                        sps[s].colorAttachmentCount = cc; sps[s].pColorAttachments = cc ? cols[s].data() : nullptr;
                        uint32_t hd = c.u32();
                        if (hd) { c.pod(deps[s]); sps[s].pDepthStencilAttachment = &deps[s]; }
                        uint32_t ic = c.u32(); inps[s].resize(ic);
                        for (uint32_t k = 0; k < ic; ++k) c.pod(inps[s][k]);
                        sps[s].inputAttachmentCount = ic; sps[s].pInputAttachments = ic ? inps[s].data() : nullptr;
                    }
                    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, ac, ac ? atts.data() : nullptr, sc, sc ? sps.data() : nullptr, 0, nullptr};
                    VkRenderPass rp = VK_NULL_HANDLE;
                    if (CreateRenderPass(dev, &rpci, nullptr, &rp) == VK_SUCCESS && rp) {
                        rps[id] = rp;
                        if (tap_cfg.enabled) {
                            RpMeta rm{};
                            rm.att_fmts.resize(ac);
                            rm.att_final_layouts.resize(ac);
                            for (uint32_t i = 0; i < ac; ++i) {
                                rm.att_fmts[i] = atts[i].format;
                                rm.att_final_layouts[i] = atts[i].finalLayout;
                            }
                            if (sc > 0) {
                                for (const auto& cr : cols[0]) {
                                    if (cr.attachment != VK_ATTACHMENT_UNUSED) rm.col_idxs.push_back((int32_t)cr.attachment);
                                }
                                if (sps[0].pDepthStencilAttachment && sps[0].pDepthStencilAttachment->attachment != VK_ATTACHMENT_UNUSED) {
                                    rm.dep_idx = (int32_t)sps[0].pDepthStencilAttachment->attachment;
                                }
                            }
                            rp_metas[id] = std::move(rm);
                        }
                    }
                    break;
                }
                case SMCL_OP_CREATE_FRAMEBUFFER: {
                    uint64_t id = c.u64(), rpid = c.u64();
                    uint32_t w = c.u32(), h = c.u32(), lay = c.u32(), ac = c.u32();
                    std::vector<VkImageView> av(ac);
                    std::vector<uint64_t> av_ids(ac);
                    for (uint32_t i = 0; i < ac; ++i) { av_ids[i] = c.u64(); av[i] = lookup(views, av_ids[i]); }
                    VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, lookup(rps, rpid), ac, ac ? av.data() : nullptr, w, h, lay};
                    VkFramebuffer fb = VK_NULL_HANDLE;
                    if (fbci.renderPass && CreateFramebuffer(dev, &fbci, nullptr, &fb) == VK_SUCCESS && fb) {
                        fbs[id] = fb;
                        if (tap_cfg.enabled) fb_metas[id] = {w, h, std::move(av_ids)};
                    }
                    break;
                }
                case SMCL_OP_CREATE_GFX_PIPE:
                case SMCL_OP_CREATE_GFX_PIPE_V2: {
                    size_t start_off = c.off;
                    uint64_t id = c.u64(), plid = c.u64(), rpid = c.u64();
                    (void)c.u32(); // subpass
                    uint32_t stc = c.u32();
                    LazyPipeRec rec{};
                    rec.op = op;
                    rec.pl = lookup(pls, plid);
                    rec.rp = lookup(rps, rpid);
                    rec.stage_mods.resize(stc, VK_NULL_HANDLE);
                    rec.stage_spv_keys.resize(stc, 0ull);
                    for (uint32_t i = 0; i < stc; ++i) {
                        (void)c.u32();
                        uint64_t smid = c.u64();
                        rec.stage_mods[i] = lookup(mods, smid);
                        auto kit = mod_spv_key.find(smid);
                        if (kit != mod_spv_key.end()) rec.stage_spv_keys[i] = kit->second;
                        (void)c.str();
                        uint8_t em_s = c.u8();
                        if (em_s & 1u) {
                            uint64_t ih0 = c.u64(), ih1 = c.u64();
                            rec.stage_spv_keys[i] = ih0 ^ (ih1 * 0x9E3779B97F4A7C15ull);
                        } // inline spv hash (resolved on first bind)
                        if (em_s & 2u) (void)c.u32(); // stage flags
                        if (em_s & 4u) (void)c.u32(); // requiredSubgroupSize
                        if (c.u8()) {
                            uint32_t ec = c.u32(); c.bytes(ec * sizeof(VkSpecializationMapEntry));
                            uint32_t dsz = c.u32(); c.bytes(dsz);
                        }
                    }
                    uint32_t vbc = c.u32(); c.bytes(vbc * sizeof(VkVertexInputBindingDescription));
                    uint32_t vac = c.u32(); c.bytes(vac * sizeof(VkVertexInputAttributeDescription));
                    c.bytes(sizeof(VkPipelineInputAssemblyStateCreateInfo));
                    c.bytes(sizeof(VkPipelineRasterizationStateCreateInfo));
                    if (c.u32()) c.bytes(sizeof(VkPipelineDepthStencilStateCreateInfo));
                    uint32_t cbc = c.u32(); c.bytes(cbc * sizeof(VkPipelineColorBlendAttachmentState));
                    c.bytes(16 + 8);
                    if (c.u32()) c.bytes(sizeof(VkViewport));
                    if (c.u32()) c.bytes(sizeof(VkRect2D));
                    uint32_t dsc = c.u32(); c.bytes(dsc * sizeof(VkDynamicState));
                    if (c.u32()) { uint32_t dc = c.u32(); c.bytes(dc * sizeof(VkFormat) + 8); }
                    if (op == SMCL_OP_CREATE_GFX_PIPE_V2) {
                        uint32_t em = c.u32();
                        if (em & (1u << 0)) c.bytes(sizeof(VkPipelineMultisampleStateCreateInfo) + 5);
                        if (em & (1u << 1)) (void)c.u32();
                        if (em & (1u << 2)) { uint32_t vc = c.u32(); c.bytes(vc * sizeof(VkVertexInputBindingDivisorDescriptionEXT)); }
                        if (em & (1u << 3)) (void)c.u32();
                        if (em & (1u << 4)) (void)c.u32();
                        if (em & (1u << 5)) (void)c.u32();
                        if (em & (1u << 6)) c.bytes(12);
                        if (em & (1u << 7)) c.bytes(16);
                        if (em & (1u << 8)) c.bytes(8);
                        if (em & (1u << 9)) c.bytes(16);
                        if (em & (1u << 10)) c.bytes(8);
                    }
                    if (c.ok && c.off > start_off) {
                        rec.payload.assign(c.p + start_off, c.p + c.off);
                        auto pit = pipes.find(id);
                        if (pit != pipes.end()) {
                            if (DestroyPipeline && pit->second) DestroyPipeline(dev, pit->second, nullptr);
                            pipes.erase(pit);
                        }
                        lazy_pipes[id] = std::move(rec);
                        stat_pipes_deferred++;
                    }
                    break;
                }
                case SMCL_OP_CREATE_COMP_PIPE: {
                    size_t start_off = c.off;
                    uint64_t id = c.u64(), plid = c.u64(), mid = c.u64();
                    (void)c.str();
                    uint64_t comp_skey = 0ull;
                    auto kit = mod_spv_key.find(mid);
                    if (kit != mod_spv_key.end()) comp_skey = kit->second;
                    uint8_t em_c = c.u8();
                    if (em_c & 1u) {
                        uint64_t ih0 = c.u64(), ih1 = c.u64();
                        comp_skey = ih0 ^ (ih1 * 0x9E3779B97F4A7C15ull);
                    }
                    if (em_c & 2u) (void)c.u32();
                    if (em_c & 4u) (void)c.u32();
                    if (c.u8()) {
                        uint32_t ec = c.u32(); c.bytes(ec * sizeof(VkSpecializationMapEntry));
                        uint32_t dsz = c.u32(); c.bytes(dsz);
                    }
                    if (c.ok && c.off > start_off) {
                        LazyPipeRec rec{};
                        rec.op = op;
                        rec.pl = lookup(pls, plid);
                        rec.stage_mods.push_back(lookup(mods, mid));
                        rec.stage_spv_keys.push_back(comp_skey);
                        rec.payload.assign(c.p + start_off, c.p + c.off);
                        auto pit = pipes.find(id);
                        if (pit != pipes.end()) {
                            if (DestroyPipeline && pit->second) DestroyPipeline(dev, pit->second, nullptr);
                            pipes.erase(pit);
                        }
                        lazy_pipes[id] = std::move(rec);
                        stat_pipes_deferred++;
                    }
                    break;
                }
                case SMCL_OP_ALLOC_DS:
                case SMCL_OP_ALLOC_DS_V2: {
                    uint64_t dsid = c.u64(), dslid = c.u64();
                    uint32_t var_cnt = (op == SMCL_OP_ALLOC_DS_V2) ? c.u32() : 0u;
                    VkDescriptorSet ds = alloc_ds(dslid, var_cnt);
                    if (ds) {
                        dss[dsid] = ds;
                        auto mit = dsl_metas.find(dslid);
                        ds_is_uab[dsid] = (mit != dsl_metas.end() && mit->second.is_uab);
                    }
                    break;
                }
                case SMCL_OP_UPDATE_DS: {
                    ensure_lazy_retire_for_hazard();
                    auto dt0 = std::chrono::steady_clock::now();
                    uint32_t wc = c.u32();
                    scratch_ws.clear();
                    scratch_wrefs.clear();
                    scratch_bis.clear();
                    scratch_iis.clear();
                    scratch_tvs.clear();
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                    scratch_as.clear();
                    scratch_as_w.clear();
#endif
                    bool need_drain_ds = false;
                    for (uint32_t i = 0; i < wc; ++i) {
                        uint64_t dsid = c.u64();
                        if (!sync_mode && !need_drain_ds && bound_non_uab_ds.count(dsid)) need_drain_ds = true;
                        uint32_t b = c.u32(), ae = c.u32(), dc = c.u32(), dt = c.u32();
                        uint8_t kind = c.u8();
                        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                        w.dstSet = lookup(dss, dsid); w.dstBinding = b; w.dstArrayElement = ae;
                        w.descriptorCount = dc; w.descriptorType = (VkDescriptorType)dt;
                        size_t ref_off = 0;
                        bool has_payload = false;
                        if (kind == 1) {
                            ref_off = scratch_bis.size();
                            scratch_bis.resize(ref_off + dc);
                            std::vector<SmDsBufBinding>* db_vec = nullptr;
                            const bool sync_taint_b = (taint_ready && dsid && taint_bound_ds_ids.count(dsid) != 0u);
                            if (asset_tag_active && dsid && dc > 0u) {
                                db_vec = &ds_bufs[dsid][b];
                                if (db_vec->size() < (size_t)ae + dc) db_vec->resize((size_t)ae + dc);
                            }
                            for (uint32_t k = 0; k < dc; ++k) {
                                uint64_t r_b = c.u64();
                                VkBuffer lb = r_b ? lookup(bufs, r_b) : VK_NULL_HANDLE;
                                uint64_t bo = c.u64(), br = c.u64();
                                if (db_vec) {
                                    (*db_vec)[(size_t)ae + k] = {r_b, bo, br};
                                    if (sync_taint_b) taint_sync_buf_slot(ae + k, (*db_vec)[(size_t)ae + k]);
                                }
                                auto& bi = scratch_bis[ref_off + k];
                                if (lb) { bi.buffer = lb; bi.offset = bo; bi.range = br; }
                                else if (r_b == 0 && has_null_desc) { bi.buffer = VK_NULL_HANDLE; bi.offset = 0; bi.range = VK_WHOLE_SIZE; }
                                else { if (r_b) stat_missing_handle++; bi.buffer = dummy_buf; bi.offset = 0; bi.range = 256; }
                            }
                            has_payload = true;
                        } else if (kind == 2) {
                            ref_off = scratch_iis.size();
                            scratch_iis.resize(ref_off + dc);
                            std::vector<uint64_t>* ds_vec = nullptr;
                            const bool sync_taint_i = (taint_ready && dsid && w.descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER && taint_bound_ds_ids.count(dsid) != 0u);
                            if (asset_tag_active && dsid && w.descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER && dc > 0u) {
                                tap_snapshot_ds_before_mutate(dsid);
                                ds_vec = &ds_img_views[dsid][b];
                                if (ds_vec->size() < (size_t)ae + dc) ds_vec->resize((size_t)ae + dc, 0ull);
                            }
                            for (uint32_t k = 0; k < dc; ++k) {
                                uint64_t r_s = c.u64(), r_v = c.u64();
                                if (ds_vec) {
                                    (*ds_vec)[(size_t)ae + k] = r_v;
                                    if (sync_taint_i) taint_sync_img_slot(ae + k, r_v);
                                }
                                VkSampler ls = r_s ? lookup(samps, r_s) : VK_NULL_HANDLE;
                                VkImageView lv = r_v ? lookup(views, r_v) : VK_NULL_HANDLE;
                                VkImageLayout lay = (VkImageLayout)c.u32();
                                if (asset_tag_active && r_v &&
                                    (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                                     (lay == VK_IMAGE_LAYOUT_GENERAL && w.descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER))) {
                                    auto v2i = view_to_img_id.find(r_v);
                                    if (v2i != view_to_img_id.end()) {
                                        auto imit = img_metas.find(v2i->second);
                                        if (imit != img_metas.end() &&
                                            (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                                             ((imit->second.orig_usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u &&
                                              (imit->second.write_ops & 1u) == 0u))) {
                                            imit->second.write_ops |= (1u << 5u);
                                        }
                                    }
                                }
                                if (r_v && !lv) stat_missing_handle++;
                                auto& ii = scratch_iis[ref_off + k];
                                if (w.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER) {
                                    ii.sampler = ls ? ls : dummy_samp;
                                    ii.imageView = VK_NULL_HANDLE;
                                } else if (w.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
                                    ii.sampler = ls ? ls : dummy_samp;
                                    ii.imageView = lv ? lv : ((r_v == 0 && has_null_desc) ? VK_NULL_HANDLE : dummy_view);
                                } else {
                                    ii.sampler = VK_NULL_HANDLE;
                                    ii.imageView = lv ? lv : ((r_v == 0 && has_null_desc) ? VK_NULL_HANDLE : dummy_view);
                                }
                                ii.imageLayout = (lay == VK_IMAGE_LAYOUT_UNDEFINED) ? VK_IMAGE_LAYOUT_GENERAL : lay;
                            }
                            has_payload = true;
                        } else if (kind == 3) {
                            ref_off = scratch_tvs.size();
                            scratch_tvs.resize(ref_off + dc);
                            for (uint32_t k = 0; k < dc; ++k) {
                                uint64_t r_bv = c.u64();
                                VkBufferView lbv = r_bv ? lookup(bviews, r_bv) : VK_NULL_HANDLE;
                                if (r_bv && !lbv) stat_missing_handle++;
                                scratch_tvs[ref_off + k] = lbv ? lbv : ((r_bv == 0 && has_null_desc) ? VK_NULL_HANDLE : dummy_bview);
                            }
                            has_payload = true;
                        } else if (kind == 4) {
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                            size_t as_off = scratch_as.size();
                            scratch_as.resize(as_off + dc);
                            bool any_valid = false;
                            for (uint32_t k = 0; k < dc; ++k) {
                                uint64_t r_as = c.u64();
                                VkAccelerationStructureKHR las = r_as ? lookup(asses, r_as) : VK_NULL_HANDLE;
                                scratch_as[as_off + k] = las;
                                if (las) any_valid = true;
                            }
                            if (has_as && dc > 0 && (any_valid || has_null_desc)) {
                                ref_off = scratch_as_w.size();
                                scratch_as_w.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR, nullptr, dc, (const VkAccelerationStructureKHR*)(uintptr_t)as_off});
                                has_payload = true;
                            }
#else
                            c.bytes(dc * 8u);
#endif
                        }
                        if (w.dstSet && dc > 0 && has_payload) {
                            scratch_ws.push_back(w);
                            scratch_wrefs.push_back({kind, ref_off});
                        }
                    }
                    // Resolve flat pointers after all vector resizes are complete
                    for (size_t k = 0; k < scratch_ws.size(); ++k) {
                        auto& w = scratch_ws[k];
                        const auto& r = scratch_wrefs[k];
                        if (r.kind == 1) w.pBufferInfo = scratch_bis.data() + r.off;
                        else if (r.kind == 2) w.pImageInfo = scratch_iis.data() + r.off;
                        else if (r.kind == 3) w.pTexelBufferView = scratch_tvs.data() + r.off;
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                        else if (r.kind == 4) {
                            auto& aw = scratch_as_w[r.off];
                            aw.pAccelerationStructures = scratch_as.data() + (size_t)(uintptr_t)aw.pAccelerationStructures;
                            w.pNext = &aw;
                        }
#endif
                    }
                    static bool mq_sync_ds = (getenv("SMRAST_MQ_SYNC_DS") != nullptr && atoi(getenv("SMRAST_MQ_SYNC_DS")) != 0);
                    if (seen_mq && mq_sync_ds && !scratch_ws.empty()) {
                        flush_mq_uploads();
                        wait_resolved_mq_lanes();
                    } else if (need_drain_ds && has_gpu_work_inflight()) {
                        stat_drain_ds++; drain_all_gpu();
                    }
                    if (!scratch_ws.empty()) UpdateDescriptorSets(dev, (uint32_t)scratch_ws.size(), scratch_ws.data(), 0, nullptr);
                    prof_ds_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dt0).count();
                    break;
                }
                case SMCL_OP_COPY_DS: {
                    ensure_lazy_retire_for_hazard();
                    auto dt0 = std::chrono::steady_clock::now();
                    uint32_t cc = c.u32();
                    scratch_cps.clear();
                    scratch_cps.reserve(cc);
                    bool need_drain_ds = false;
                    for (uint32_t i = 0; i < cc; ++i) {
                        VkCopyDescriptorSet cp{VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET};
                        uint64_t src_id = c.u64();
                        cp.srcSet = lookup(dss, src_id);
                        cp.srcBinding = c.u32();
                        cp.srcArrayElement = c.u32();
                        uint64_t dst_id = c.u64();
                        if (!sync_mode && !need_drain_ds && bound_non_uab_ds.count(dst_id)) need_drain_ds = true;
                        cp.dstSet = lookup(dss, dst_id);
                        cp.dstBinding = c.u32();
                        cp.dstArrayElement = c.u32();
                        cp.descriptorCount = c.u32();
                        if (asset_tag_active && cp.descriptorCount > 0u) {
                            auto sit = ds_img_views.find(src_id);
                            if (sit != ds_img_views.end()) {
                                auto sbit = sit->second.find(cp.srcBinding);
                                if (sbit != sit->second.end()) {
                                    const auto& sv = sbit->second;
                                    // Copy source slice before mutating ds_img_views (avoids rehash/self-alias UB)
                                    uint64_t small_buf[16];
                                    std::vector<uint64_t> big_buf;
                                    uint64_t* tmp = small_buf;
                                    if (cp.descriptorCount > 16u) {
                                        big_buf.resize(cp.descriptorCount);
                                        tmp = big_buf.data();
                                    }
                                    for (uint32_t k = 0; k < cp.descriptorCount; ++k) {
                                        const size_t si = (size_t)cp.srcArrayElement + k;
                                        tmp[k] = (si < sv.size()) ? sv[si] : 0ull;
                                    }
                                    tap_snapshot_ds_before_mutate(dst_id);
                                    auto& dv = ds_img_views[dst_id][cp.dstBinding];
                                    const size_t need = (size_t)cp.dstArrayElement + cp.descriptorCount;
                                    if (dv.size() < need) dv.resize(need, 0ull);
                                    std::memcpy(dv.data() + cp.dstArrayElement, tmp, (size_t)cp.descriptorCount * sizeof(uint64_t));
                                    if (taint_ready && taint_bound_ds_ids.count(dst_id) != 0u) {
                                        for (uint32_t k = 0; k < cp.descriptorCount; ++k) {
                                            taint_sync_img_slot(cp.dstArrayElement + k, tmp[k]);
                                        }
                                    }
                                }
                            }
                            auto bsit = ds_bufs.find(src_id);
                            if (bsit != ds_bufs.end()) {
                                auto bsbit = bsit->second.find(cp.srcBinding);
                                if (bsbit != bsit->second.end()) {
                                    const auto& bsv = bsbit->second;
                                    SmDsBufBinding b_small[16];
                                    std::vector<SmDsBufBinding> b_big;
                                    SmDsBufBinding* btmp = b_small;
                                    if (cp.descriptorCount > 16u) {
                                        b_big.resize(cp.descriptorCount);
                                        btmp = b_big.data();
                                    }
                                    for (uint32_t k = 0; k < cp.descriptorCount; ++k) {
                                        const size_t si = (size_t)cp.srcArrayElement + k;
                                        btmp[k] = (si < bsv.size()) ? bsv[si] : SmDsBufBinding{};
                                    }
                                    auto& bdv = ds_bufs[dst_id][cp.dstBinding];
                                    const size_t bneed = (size_t)cp.dstArrayElement + cp.descriptorCount;
                                    if (bdv.size() < bneed) bdv.resize(bneed);
                                    for (uint32_t k = 0; k < cp.descriptorCount; ++k) {
                                        bdv[(size_t)cp.dstArrayElement + k] = btmp[k];
                                    }
                                    if (taint_ready && taint_bound_ds_ids.count(dst_id) != 0u) {
                                        for (uint32_t k = 0; k < cp.descriptorCount; ++k) {
                                            taint_sync_buf_slot(cp.dstArrayElement + k, btmp[k]);
                                        }
                                    }
                                }
                            }
                        }
                        if (cp.srcSet && cp.dstSet && cp.descriptorCount > 0) scratch_cps.push_back(cp);
                    }
                    static bool mq_sync_ds2 = (getenv("SMRAST_MQ_SYNC_DS") != nullptr && atoi(getenv("SMRAST_MQ_SYNC_DS")) != 0);
                    if (seen_mq && mq_sync_ds2 && !scratch_cps.empty()) {
                        flush_mq_uploads();
                        wait_resolved_mq_lanes();
                    } else if (need_drain_ds && has_gpu_work_inflight()) {
                        stat_drain_ds++; drain_all_gpu();
                    }
                    if (!scratch_cps.empty()) UpdateDescriptorSets(dev, 0, nullptr, (uint32_t)scratch_cps.size(), scratch_cps.data());
                    prof_ds_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dt0).count();
                    break;
                }
                case SMCL_OP_POOL_BLOB_REF: {
                    auto mt0 = std::chrono::steady_clock::now();
                    uint64_t mid = c.u64(), off = c.u64(), sz = c.u64(), h0 = c.u64(), h1 = c.u64();
                    auto pit = mapped_ptrs.find(mid);
                    std::shared_ptr<const std::vector<uint8_t>> blob_ptr;
                    uint64_t ck = pool_cache_key(h0, h1);
                    if (cur_prefetched) {
                        auto pfit = cur_prefetched->blobs.find(ck);
                        if (pfit != cur_prefetched->blobs.end()) blob_ptr = pfit->second;
                    }
                    if (!blob_ptr && shared_chunk_cache) {
                        blob_ptr = shared_chunk_cache->get_or_load(pool_dir, zstd, h0, h1, "mem");
                    }
                    std::vector<uint8_t> tmp_blob;
                    const std::vector<uint8_t>* bp = blob_ptr.get();
                    if (!bp) {
                        std::string pf = find_pool_file(pool_dir, h0, h1, "mem");
                        if (pf.empty()) pf = find_pool_file(pool_dir, h0, h1, "chk");
                        if (!pf.empty() && zstd.read_file(pf, tmp_blob)) bp = &tmp_blob;
                    }
                    if (bp && pit != mapped_ptrs.end()) {
                        size_t cp_sz = std::min<size_t>(bp->size(), (size_t)sz);
                        if (off + cp_sz <= mem_sizes[mid]) {
                            auto& sh = mem_shadows[mid];
                            if (sh.size() < off + cp_sz) sh.resize((size_t)(off + cp_sz), 0u);
                            std::memcpy(sh.data() + off, bp->data(), cp_sz);
                            apply_host_mem_write(mid, off, bp->data(), cp_sz);
                        } else {
                            stat_mem_write_miss++;
                            if (stat_mem_write_miss <= 20)
                                fprintf(stderr, "[replay] WARN: mem_wmiss(POOL_BLOB oob) fid=%llu mid=0x%llx off=%llu sz=%zu msz=%llu\n",
                                        (unsigned long long)fid, (unsigned long long)mid, (unsigned long long)off, cp_sz, (unsigned long long)mem_sizes[mid]);
                        }
                    } else {
                        stat_mem_write_miss++;
                        if (stat_mem_write_miss <= 20)
                            fprintf(stderr, "[replay] WARN: mem_wmiss(POOL_BLOB) fid=%llu mid=0x%llx off=%llu sz=%llu pf=%s mapped=%d\n",
                                    (unsigned long long)fid, (unsigned long long)mid, (unsigned long long)off, (unsigned long long)sz,
                                    bp ? "OK" : "NONE", (int)(pit != mapped_ptrs.end()));
                    }
                    prof_mem_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mt0).count();
                    break;
                }
                case SMCL_OP_POOL_CHUNKS_REF: {
                    auto mt0 = std::chrono::steady_clock::now();
                    uint64_t mid = c.u64(), base_off = c.u64();
                    uint32_t ccnt = c.u32();
                    auto pit = mapped_ptrs.find(mid);
                    uint64_t cur_off = base_off;
                    std::vector<uint8_t> tmp_blob;
                    for (uint32_t ci = 0; ci < ccnt; ++ci) {
                        uint32_t clen = c.u32();
                        uint64_t h0 = c.u64(), h1 = c.u64();
                        std::shared_ptr<const std::vector<uint8_t>> blob_ptr;
                        uint64_t ck = pool_cache_key(h0, h1);
                        if (cur_prefetched) {
                            auto pfit = cur_prefetched->blobs.find(ck);
                            if (pfit != cur_prefetched->blobs.end()) blob_ptr = pfit->second;
                        }
                        if (!blob_ptr && shared_chunk_cache) {
                            blob_ptr = shared_chunk_cache->get_or_load(pool_dir, zstd, h0, h1, "chk");
                        }
                        const std::vector<uint8_t>* bp = blob_ptr.get();
                        if (!bp) {
                            std::string pf = find_pool_file(pool_dir, h0, h1, "chk");
                            if (pf.empty()) pf = find_pool_file(pool_dir, h0, h1, "mem");
                            if (!pf.empty() && zstd.read_file(pf, tmp_blob)) bp = &tmp_blob;
                        }
                        if (bp && pit != mapped_ptrs.end()) {
                            size_t cp_sz = std::min<size_t>(bp->size(), (size_t)clen);
                            if (cur_off + cp_sz <= mem_sizes[mid]) {
                                auto& sh = mem_shadows[mid];
                                if (sh.size() < cur_off + cp_sz) sh.resize((size_t)(cur_off + cp_sz), 0u);
                                std::memcpy(sh.data() + cur_off, bp->data(), cp_sz);
                                apply_host_mem_write(mid, cur_off, bp->data(), cp_sz);
                                stat_chunks_replayed++;
                            } else {
                                stat_mem_write_miss++;
                                if (stat_mem_write_miss <= 20)
                                    fprintf(stderr, "[replay] WARN: mem_wmiss(CHUNKS oob) fid=%llu mid=0x%llx off=%llu sz=%zu msz=%llu\n",
                                            (unsigned long long)fid, (unsigned long long)mid, (unsigned long long)cur_off, cp_sz, (unsigned long long)mem_sizes[mid]);
                            }
                        } else {
                            stat_mem_write_miss++;
                            if (stat_mem_write_miss <= 20)
                                fprintf(stderr, "[replay] WARN: mem_wmiss(CHUNKS) fid=%llu mid=0x%llx off=%llu clen=%u pf=%s mapped=%d\n",
                                        (unsigned long long)fid, (unsigned long long)mid, (unsigned long long)cur_off, clen,
                                        bp ? "OK" : "NONE", (int)(pit != mapped_ptrs.end()));
                        }
                        cur_off += clen;
                    }
                    prof_mem_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mt0).count();
                    break;
                }
                case SMCL_OP_BUF_DELTA:
                case SMCL_OP_BUF_DELTA_XOR: {
                    auto mt0 = std::chrono::steady_clock::now();
                    uint64_t mid = c.u64(), off = c.u64();
                    uint32_t slen = c.u32();
                    const uint8_t* ptr = c.bytes(slen);
                    auto pit = mapped_ptrs.find(mid);
                    if (ptr && pit != mapped_ptrs.end() && off + slen <= mem_sizes[mid]) {
                        auto& sh = mem_shadows[mid];
                        if (sh.size() < off + slen) sh.resize((size_t)(off + slen), 0u);
                        uint8_t* sp = sh.data() + off;
                        if (op == SMCL_OP_BUF_DELTA_XOR) {
                            stat_xor_ops++;
                            uint32_t k = 0;
                            for (; k + 8 <= slen; k += 8) {
                                uint64_t a, b;
                                std::memcpy(&a, sp + k, 8);
                                std::memcpy(&b, ptr + k, 8);
                                a ^= b;
                                std::memcpy(sp + k, &a, 8);
                            }
                            for (; k < slen; ++k) sp[k] ^= ptr[k];
                        } else {
                            std::memcpy(sp, ptr, slen);
                        }
                        apply_host_mem_write(mid, off, sp, slen);
                    } else {
                        stat_mem_write_miss++;
                        if (stat_mem_write_miss <= 20)
                            fprintf(stderr, "[replay] WARN: mem_wmiss(DELTA) fid=%llu mid=0x%llx off=%llu slen=%u mapped=%d msz=%llu\n",
                                    (unsigned long long)fid, (unsigned long long)mid, (unsigned long long)off, slen,
                                    (int)(pit != mapped_ptrs.end()), (unsigned long long)(mem_sizes.count(mid) ? mem_sizes[mid] : 0ull));
                    }
                    prof_mem_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mt0).count();
                    break;
                }
                case SMCL_OP_CREATE_QUERY_POOL: {
                    uint64_t qid = c.u64();
                    VkQueryPoolCreateInfo ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
                    ci.flags = (VkQueryPoolCreateFlags)c.u32();
                    ci.queryType = (VkQueryType)c.u32();
                    ci.queryCount = c.u32();
                    ci.pipelineStatistics = (VkQueryPipelineStatisticFlags)c.u32();
                    if (CreateQueryPool) {
                        VkQueryPool qp = VK_NULL_HANDLE;
                        if (CreateQueryPool(dev, &ci, nullptr, &qp) == VK_SUCCESS && qp) qpools[qid] = qp;
                    }
                    break;
                }
                case SMCL_OP_HOST_RESET_QPOOL: {
                    uint64_t qid = c.u64(); uint32_t fq = c.u32(), qc = c.u32();
                    VkQueryPool qp = lookup(qpools, qid);
                    if (qp) {
                        if (!sync_mode && CmdResetQueryPool && has_gpu_work_inflight()) {
                            pending_qresets.push_back({qp, fq, qc});
                            stat_qpool_ops++;
                        } else if (ResetQueryPool && has_host_qreset) {
                            ResetQueryPool(dev, qp, fq, qc);
                            stat_qpool_ops++;
                        }
                    }
                    break;
                }
                case SMCL_OP_CREATE_AS: {
                    uint64_t as_id = c.u64();
                    uint32_t fl = c.u32();
                    uint64_t bid = c.u64(), off = c.u64(), sz = c.u64();
                    uint32_t ty = c.u32();
                    uint64_t da = c.u64();
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                    if (has_as && CreateAccelerationStructureKHR) {
                        if (!has_as_cr && rt_scratch_bda == 0) ensure_rt_scratch(64ull * 1024ull * 1024ull);
                        VkBuffer b = lookup(bufs, bid);
                        if (b) {
                            VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
                            ci.createFlags = (VkAccelerationStructureCreateFlagsKHR)fl;
                            if (!has_as_cr) { ci.createFlags &= ~VK_ACCELERATION_STRUCTURE_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT_KHR; da = 0; }
                            else if (da != 0ULL) ci.createFlags |= VK_ACCELERATION_STRUCTURE_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT_KHR;
                            ci.buffer = b; ci.offset = off; ci.size = sz;
                            ci.type = (VkAccelerationStructureTypeKHR)ty;
                            ci.deviceAddress = da;
                            VkAccelerationStructureKHR las = VK_NULL_HANDLE;
                            VkResult r = CreateAccelerationStructureKHR(dev, &ci, nullptr, &las);
                            if (r != VK_SUCCESS && (da != 0ULL || (ci.createFlags & VK_ACCELERATION_STRUCTURE_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT_KHR))) {
                                ci.createFlags &= ~VK_ACCELERATION_STRUCTURE_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT_KHR;
                                ci.deviceAddress = 0ULL;
                                r = CreateAccelerationStructureKHR(dev, &ci, nullptr, &las);
                            }
                            if (r == VK_SUCCESS && las) {
                                asses[as_id] = las;
                                as_sizes[as_id] = sz;
                                if (da != 0ULL && GetAccelerationStructureDeviceAddressKHR) {
                                    VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, nullptr, las};
                                    VkDeviceAddress live_da = GetAccelerationStructureDeviceAddressKHR(dev, &ai);
                                    if (live_da == da) stat_bda_exact++;
                                    else if (live_da) { stat_bda_reloc++; register_bda(da, sz, live_da); }
                                }
                            }
                        }
                    }
#else
                    (void)as_id; (void)fl; (void)bid; (void)off; (void)sz; (void)ty; (void)da;
#endif
                    break;
                }
                case SMCL_OP_GET_AS_BDA: {
                    uint64_t as_id = c.u64(), rec_bda = c.u64(), sz = c.u64();
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                    VkAccelerationStructureKHR las = lookup(asses, as_id);
                    if (las && rec_bda && GetAccelerationStructureDeviceAddressKHR) {
                        VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, nullptr, las};
                        VkDeviceAddress live_bda = GetAccelerationStructureDeviceAddressKHR(dev, &ai);
                        auto sit = as_sizes.find(as_id);
                        if (sit != as_sizes.end() && sit->second > sz) sz = sit->second;
                        if (live_bda == rec_bda) stat_bda_exact++;
                        else if (live_bda) { stat_bda_reloc++; register_bda(rec_bda, sz, live_bda); }
                    }
#else
                    (void)as_id; (void)rec_bda; (void)sz;
#endif
                    break;
                }
                case SMCL_OP_CREATE_RT_PIPE: {
                    uint64_t pid = c.u64();
                    uint32_t fl = c.u32();
                    uint64_t plid = c.u64();
                    uint32_t max_depth = c.u32();
                    uint32_t stc = c.u32();
                    std::vector<VkPipelineShaderStageCreateInfo> stages(stc);
                    std::vector<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo> req_sgs(stc);
                    std::vector<std::string> names(stc);
                    std::vector<VkSpecializationInfo> specs(stc);
                    std::vector<std::vector<VkSpecializationMapEntry>> smaps(stc);
                    std::vector<std::vector<uint8_t>> sdata(stc);
                    bool stages_ok = true;
                    for (uint32_t i = 0; i < stc; ++i) {
                        uint32_t st = c.u32();
                        uint64_t mid = c.u64();
                        names[i] = c.str();
                        uint8_t ext_mask = c.u8();
                        VkShaderModule sm = VK_NULL_HANDLE;
                        if (ext_mask & 1u) {
                            uint64_t h0 = c.u64(), h1 = c.u64();
                            sm = get_or_create_inline_mod(h0, h1, pool_dir, zstd);
                        } else {
                            sm = lookup(mods, mid);
                        }
                        VkPipelineShaderStageCreateFlags st_flags = (ext_mask & 2u) ? (VkPipelineShaderStageCreateFlags)c.u32() : 0u;
                        uint32_t req_sg = (ext_mask & 4u) ? c.u32() : 0u;
                        if (req_sg) req_sgs[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, req_sg};
                        uint8_t has_spec = c.u8();
                        if (has_spec) {
                            uint32_t ec = c.u32();
                            smaps[i].resize(ec);
                            const uint8_t* ep = c.bytes(ec * sizeof(VkSpecializationMapEntry));
                            if (ep && ec) std::memcpy(smaps[i].data(), ep, ec * sizeof(VkSpecializationMapEntry));
                            uint32_t dsz = c.u32();
                            sdata[i].resize(dsz);
                            const uint8_t* dp = c.bytes(dsz);
                            if (dp && dsz) std::memcpy(sdata[i].data(), dp, dsz);
                            specs[i] = {ec, smaps[i].data(), dsz, sdata[i].data()};
                        }
                        if (!sm) stages_ok = false;
                        stages[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, req_sg ? (const void*)&req_sgs[i] : nullptr, st_flags,
                                     (VkShaderStageFlagBits)st, sm, names[i].c_str(), has_spec ? &specs[i] : nullptr};
                    }
                    uint32_t grc = c.u32();
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
                    std::vector<VkRayTracingShaderGroupCreateInfoKHR> groups(grc);
                    for (uint32_t i = 0; i < grc; ++i) {
                        groups[i] = {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR};
                        groups[i].type = (VkRayTracingShaderGroupTypeKHR)c.u32();
                        groups[i].generalShader = c.u32();
                        groups[i].closestHitShader = c.u32();
                        groups[i].anyHitShader = c.u32();
                        groups[i].intersectionShader = c.u32();
                    }
#else
                    c.bytes(grc * 20u);
#endif
                    uint32_t dsc = c.u32();
                    std::vector<VkDynamicState> dss_v(dsc);
                    if (dsc) {
                        const uint8_t* dp = c.bytes(dsc * sizeof(VkDynamicState));
                        if (dp) std::memcpy(dss_v.data(), dp, dsc * sizeof(VkDynamicState));
                    }
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
                    if (has_rt_pipe && CreateRayTracingPipelinesKHR && stages_ok && stc > 0) {
                        VkPipelineLayout pl = lookup(pls, plid);
                        VkPipelineDynamicStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, dsc, dsc ? dss_v.data() : nullptr};
                        VkRayTracingPipelineCreateInfoKHR rci{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
                        rci.flags = (VkPipelineCreateFlags)fl;
                        rci.stageCount = stc; rci.pStages = stages.data();
                        rci.groupCount = grc; rci.pGroups = grc ? groups.data() : nullptr;
                        rci.maxPipelineRayRecursionDepth = max_depth;
                        rci.pDynamicState = dsc ? &dsi : nullptr;
                        rci.layout = pl;
                        VkPipeline lp = VK_NULL_HANDLE;
                        if (pl && CreateRayTracingPipelinesKHR(dev, VK_NULL_HANDLE, pcache, 1, &rci, nullptr, &lp) == VK_SUCCESS && lp) {
                            pipes[pid] = lp;
                            stat_pipes_compiled++;
                        } else {
                            stat_pipe_fail++;
                        }
                    }
#else
                    (void)pid; (void)fl; (void)plid; (void)max_depth; (void)stages_ok;
#endif
                    break;
                }
                case SMCL_OP_RT_GROUP_HANDLES: {
                    uint64_t pid = c.u64();
                    uint32_t fg = c.u32(), gc = c.u32(), hsz = c.u32();
                    const uint8_t* rec_bytes = c.bytes((size_t)gc * (size_t)hsz);
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
                    if (has_rt_pipe && GetRayTracingShaderGroupHandlesKHR && rec_bytes && gc > 0 && hsz > 0) {
                        VkPipeline lp = lookup(pipes, pid);
                        if (lp) {
                            std::vector<uint8_t> live_bytes((size_t)gc * (size_t)hsz, 0u);
                            if (GetRayTracingShaderGroupHandlesKHR(dev, lp, fg, gc, live_bytes.size(), live_bytes.data()) == VK_SUCCESS) {
                                sbt_handle_sz = hsz;
                                for (uint32_t g = 0; g < gc; ++g) {
                                    const uint8_t* rh = rec_bytes + (size_t)g * hsz;
                                    const uint8_t* lh = live_bytes.data() + (size_t)g * hsz;
                                    if (std::memcmp(rh, lh, hsz) != 0) {
                                        sbt_remap[std::string(reinterpret_cast<const char*>(rh), hsz)] = std::vector<uint8_t>(lh, lh + hsz);
                                    }
                                }
                            }
                        }
                    }
#else
                    (void)pid; (void)fg; (void)rec_bytes;
#endif
                    break;
                }
                case SMCL_OP_CREATE_MICROMAP: {
                    uint64_t mm_id = c.u64();
                    uint32_t fl = c.u32();
                    uint64_t bid = c.u64(), off = c.u64(), sz = c.u64();
                    uint32_t ty = c.u32();
                    uint64_t da = c.u64();
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
                    if (has_omm && CreateMicromapEXT) {
                        VkBuffer b = lookup(bufs, bid);
                        if (b) {
                            VkMicromapCreateInfoEXT ci{VK_STRUCTURE_TYPE_MICROMAP_CREATE_INFO_EXT};
                            ci.createFlags = (VkMicromapCreateFlagsEXT)fl;
                            ci.buffer = b; ci.offset = off; ci.size = sz;
                            ci.type = (VkMicromapTypeEXT)ty; ci.deviceAddress = da;
                            VkMicromapEXT lmm = VK_NULL_HANDLE;
                            if (CreateMicromapEXT(dev, &ci, nullptr, &lmm) == VK_SUCCESS && lmm) micromaps[mm_id] = lmm;
                        }
                    }
#else
                    (void)mm_id; (void)fl; (void)bid; (void)off; (void)sz; (void)ty; (void)da;
#endif
                    break;
                }
                case SMCL_OP_SUBMIT_CB_POOL: {
                    uint64_t h0 = c.u64(), h1 = c.u64(); uint32_t raw_len = c.u32();
                    (void)raw_len;
                    uint64_t ck = pool_cache_key(h0, h1);
                    std::shared_ptr<const std::vector<uint8_t>> blob_ptr;
                    if (cur_prefetched) {
                        auto pfit = cur_prefetched->blobs.find(ck);
                        if (pfit != cur_prefetched->blobs.end()) blob_ptr = pfit->second;
                    }
                    if (!blob_ptr && shared_cb_cache) {
                        blob_ptr = shared_cb_cache->get_or_load(pool_dir, zstd, h0, h1, "cb");
                    }
                    if (blob_ptr) {
                        if (__builtin_expect(tap_frame.active && tap_frame.pass_mode == TapPassMode::NORMAL &&
                                             (tap_cfg.id_pass_enabled || tap_cfg.dual_hide_enabled || tap_cfg.auto_roi_enabled || tap_cfg.asset_mrt_enabled), 0)) {
                            tap_frame.frame_submits.push_back({{blob_ptr}});
                        }
                        replay_cb_blob(*blob_ptr);
                    } else {
                        auto it = cb_cache.find(ck);
                        if (it == cb_cache.end()) {
                            std::string pf = find_pool_file(pool_dir, h0, h1, "cb");
                            std::vector<uint8_t> bin;
                            if (!pf.empty() && zstd.read_file(pf, bin)) it = cb_cache.emplace(ck, std::move(bin)).first;
                        }
                        if (it != cb_cache.end()) {
                            if (__builtin_expect(tap_frame.active && tap_frame.pass_mode == TapPassMode::NORMAL &&
                                                 (tap_cfg.id_pass_enabled || tap_cfg.dual_hide_enabled || tap_cfg.auto_roi_enabled || tap_cfg.asset_mrt_enabled), 0)) {
                                auto cp = std::make_shared<std::vector<uint8_t>>(it->second);
                                tap_frame.frame_submits.push_back({{cp}});
                            }
                            replay_cb_blob(it->second);
                        }
                    }
                    break;
                }
                case SMCL_OP_CREATE_SEMAPHORE: {
                    uint64_t sid = c.u64();
                    uint8_t stype = c.u8();
                    uint64_t init_val = c.u64();
                    if (CreateSemaphore) {
                        VkSemaphoreTypeCreateInfo stci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr,
                            stype ? VK_SEMAPHORE_TYPE_TIMELINE : VK_SEMAPHORE_TYPE_BINARY, init_val};
                        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, stype ? (void*)&stci : nullptr, 0};
                        VkSemaphore s = VK_NULL_HANDLE;
                        if (CreateSemaphore(dev, &sci, nullptr, &s) == VK_SUCCESS && s) {
                            auto old = sems.find(sid);
                            if (old != sems.end() && old->second) {
                                if (!sync_mode && has_gpu_work_inflight()) slots[cur_slot].destroys.sems.push_back(old->second);
                                else if (DestroySemaphore) DestroySemaphore(dev, old->second, nullptr);
                            }
                            sems[sid] = s;
                            dag_tracker.on_create_semaphore(sid, stype != 0u, init_val);
                            mq_reorderer.on_create_semaphore(sid, stype != 0u, init_val);
                        }
                    }
                    break;
                }
                case SMCL_OP_HOST_SIGNAL_SEM: {
                    uint64_t sid = c.u64(), val = c.u64();
                    VkSemaphore s = lookup(sems, sid);
                    if (s && SignalSemaphore) {
                        VkSemaphoreSignalInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, nullptr, s, val};
                        SignalSemaphore(dev, &ssi);
                    }
                    dag_tracker.on_host_signal(sid, val);
                    if (mq_dynamic_reorder && mq_reorderer.pending_count() > 0u) {
                        std::vector<smrast::sync::BufferedMqSubmit> ready_subs;
                        mq_reorderer.on_host_signal(sid, val, ready_subs);
                        for (auto& rs : ready_subs) {
                            std::vector<const std::vector<uint8_t>*> ptrs;
                            ptrs.reserve(rs.cb_blobs.size());
                            for (const auto& b : rs.cb_blobs) ptrs.push_back(b.get());
                            submit_mq_batch(rs.qslot, rs.waits, ptrs, rs.sigs);
                        }
                    }
                    if (sync_mode && seen_mq && !device_lost) wait_resolved_mq_lanes();
                    break;
                }
                case SMCL_OP_REGISTER_QUEUE: {
                    (void)c.bytes(25);
                    break;
                }
                case SMCL_OP_SUBMIT_COMMIT: {
                    uint64_t sid = c.u64();
                    int32_t vr = static_cast<int32_t>(c.u32());
                    if (vr != VK_SUCCESS) {
                        fprintf(stderr, "[replay] WARN: trace recorded failed SubmitCommit(id=%llu, r=%d)\n",
                                (unsigned long long)sid, (int)vr);
                    }
                    break;
                }
                case SMCL_OP_HOST_WAIT_SYNC: {
                    (void)c.bytes(21);
                    break;
                }
                case SMCL_OP_SUBMIT_MQ:
                case SMCL_OP_SUBMIT_MQ_V2: {
                    const bool is_v2 = (op == SMCL_OP_SUBMIT_MQ_V2);
                    if (!seen_mq && !sync_mode && slots[cur_slot].cb_used > slots[cur_slot].cb_submitted) {
                        drain_all_gpu();
                    }
                    seen_mq = true;
                    uint64_t rec_submit_id = 0ull, rec_queue_id = 0ull;
                    uint8_t qslot = 0u;
                    if (is_v2) {
                        rec_submit_id = c.u64();
                        rec_queue_id = c.u64();
                        qslot = c.u8();
                        (void)c.u8(); // flags
                        (void)rec_submit_id; (void)rec_queue_id;
                    } else {
                        qslot = c.u8();
                    }
                    uint32_t wc = c.u32();
                    std::vector<SmClSemOpV2> waits;
                    waits.reserve(wc);
                    for (uint32_t i = 0; i < wc; ++i) {
                        uint64_t sh = c.u64(), val = c.u64(), stg = c.u64();
                        uint8_t is_tl = is_v2 ? c.u8() : 1u;
                        if (sh && (!is_tl || val > 0)) waits.push_back({sh, val, stg ? stg : (uint64_t)VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, is_tl});
                    }
                    uint32_t cc = c.u32();
                    std::vector<std::shared_ptr<const std::vector<uint8_t>>> held_blobs;
                    std::vector<const std::vector<uint8_t>*> cb_ptrs;
                    held_blobs.reserve(cc);
                    cb_ptrs.reserve(cc);
                    for (uint32_t i = 0; i < cc; ++i) {
                        uint64_t h0 = c.u64(), h1 = c.u64(); (void)c.u32();
                        uint64_t ck = pool_cache_key(h0, h1);
                        std::shared_ptr<const std::vector<uint8_t>> blob_ptr;
                        if (cur_prefetched) {
                            auto pfit = cur_prefetched->blobs.find(ck);
                            if (pfit != cur_prefetched->blobs.end()) blob_ptr = pfit->second;
                        }
                        if (!blob_ptr && shared_cb_cache) {
                            blob_ptr = shared_cb_cache->get_or_load(pool_dir, zstd, h0, h1, "cb");
                        }
                        if (blob_ptr) {
                            cb_ptrs.push_back(blob_ptr.get());
                            held_blobs.push_back(std::move(blob_ptr));
                        } else {
                            auto it = cb_cache.find(ck);
                            if (it == cb_cache.end()) {
                                std::string pf = find_pool_file(pool_dir, h0, h1, "cb");
                                std::vector<uint8_t> bin;
                                if (!pf.empty() && zstd.read_file(pf, bin)) it = cb_cache.emplace(ck, std::move(bin)).first;
                            }
                            if (it != cb_cache.end()) cb_ptrs.push_back(&it->second);
                            else { stat_decode_errors++; fprintf(stderr, "[replay] ERROR: missing CB blob %016llx%016llx\n", (unsigned long long)h0, (unsigned long long)h1); }
                        }
                    }
                    uint32_t sc = c.u32();
                    std::vector<SmClSemOpV2> sigs;
                    sigs.reserve(sc);
                    for (uint32_t i = 0; i < sc; ++i) {
                        uint64_t sh = c.u64(), val = c.u64(), stg = c.u64();
                        uint8_t is_tl = is_v2 ? c.u8() : 1u;
                        if (sh && (!is_tl || val > 0)) sigs.push_back({sh, val, stg ? stg : (uint64_t)VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, is_tl});
                    }
                    if (__builtin_expect(tap_frame.active && tap_frame.pass_mode == TapPassMode::NORMAL &&
                                         (tap_cfg.id_pass_enabled || tap_cfg.dual_hide_enabled || tap_cfg.auto_roi_enabled || tap_cfg.asset_mrt_enabled), 0)) {
                        TapSubmitRec tsr;
                        if (held_blobs.size() == cb_ptrs.size()) {
                            tsr.cbs = held_blobs;
                        } else {
                            tsr.cbs.reserve(cb_ptrs.size());
                            for (const auto* ptr : cb_ptrs) {
                                if (ptr) tsr.cbs.push_back(std::make_shared<std::vector<uint8_t>>(*ptr));
                            }
                        }
                        tap_frame.frame_submits.push_back(std::move(tsr));
                    }
                    if (mq_dynamic_reorder && !schedule_single_queue) {
                        smrast::sync::BufferedMqSubmit bsub{};
                        bsub.frame_id = fid;
                        bsub.qslot = qslot;
                        bsub.waits = std::move(waits);
                        bsub.sigs = std::move(sigs);
                        if (held_blobs.size() == cb_ptrs.size()) {
                            bsub.cb_blobs = std::move(held_blobs);
                        } else {
                            bsub.cb_blobs.reserve(cb_ptrs.size());
                            for (const auto* ptr : cb_ptrs) {
                                if (ptr) bsub.cb_blobs.push_back(std::make_shared<std::vector<uint8_t>>(*ptr));
                            }
                        }
                        std::vector<smrast::sync::BufferedMqSubmit> ready_subs;
                        mq_reorderer.enqueue_or_dispatch(std::move(bsub), ready_subs);
                        for (auto& rs : ready_subs) {
                            std::vector<const std::vector<uint8_t>*> ptrs;
                            ptrs.reserve(rs.cb_blobs.size());
                            for (const auto& b : rs.cb_blobs) ptrs.push_back(b.get());
                            submit_mq_batch(rs.qslot, rs.waits, ptrs, rs.sigs);
                        }
                    } else {
                        submit_mq_batch(qslot, waits, cb_ptrs, sigs);
                    }
                    break;
                }
                case SMCL_OP_BIND_SPARSE_MQ: {
                    ensure_lazy_retire_for_hazard();
                    seen_mq = true;
                    uint8_t qslot = c.u8();
                    uint8_t lane = schedule_single_queue ? 0u : ((qslot < 3u) ? qslot : 0u);
                    uint32_t wc = c.u32();
                    std::vector<VkSemaphore> w_sems; std::vector<uint64_t> w_vals;
                    std::vector<SmClSemOpV2> dag_waits, dag_sigs;
                    for (uint32_t i = 0; i < wc; ++i) {
                        uint64_t sid = c.u64(), val = c.u64();
                        VkSemaphore s = lookup(sems, sid);
                        if (s && !schedule_single_queue) {
                            w_sems.push_back(s); w_vals.push_back(val);
                            dag_waits.push_back({sid, val, 0ull, 1u});
                        }
                    }
                    uint32_t sc = c.u32();
                    std::vector<VkSemaphore> s_sems; std::vector<uint64_t> s_vals;
                    for (uint32_t i = 0; i < sc; ++i) {
                        uint64_t sid = c.u64(), val = c.u64();
                        VkSemaphore s = lookup(sems, sid);
                        if (s) {
                            s_sems.push_back(s); s_vals.push_back(val);
                            dag_sigs.push_back({sid, val, 0ull, 1u});
                        }
                    }
                    uint32_t info_cnt = c.u32();
                    std::vector<VkBindSparseInfo> infos(info_cnt);
                    std::vector<std::vector<VkSparseBufferMemoryBindInfo>> sbb_vec(info_cnt);
                    std::vector<std::vector<std::vector<VkSparseMemoryBind>>> sbb_binds(info_cnt);
                    std::vector<std::vector<VkSparseImageOpaqueMemoryBindInfo>> sio_vec(info_cnt);
                    std::vector<std::vector<std::vector<VkSparseMemoryBind>>> sio_binds(info_cnt);
                    std::vector<std::vector<VkSparseImageMemoryBindInfo>> sib_vec(info_cnt);
                    std::vector<std::vector<std::vector<VkSparseImageMemoryBind>>> sib_binds(info_cnt);
                    for (uint32_t i = 0; i < info_cnt; ++i) {
                        infos[i] = {VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
                        uint32_t bbc = c.u32();
                        sbb_binds[i].resize(bbc);
                        for (uint32_t j = 0; j < bbc; ++j) {
                            uint64_t bid = c.u64(); uint32_t bc = c.u32();
                            VkBuffer lb = lookup(bufs, bid);
                            sbb_binds[i][j].resize(bc);
                            for (uint32_t k = 0; k < bc; ++k) {
                                auto& b = sbb_binds[i][j][k];
                                b.resourceOffset = c.u64(); b.size = c.u64();
                                uint64_t mid = c.u64(); b.memory = mid ? lookup(mems, mid) : VK_NULL_HANDLE;
                                b.memoryOffset = c.u64(); b.flags = (VkSparseMemoryBindFlags)c.u32();
                            }
                            if (lb && bc > 0) sbb_vec[i].push_back({lb, bc, sbb_binds[i][j].data()});
                        }
                        uint32_t ioc = c.u32();
                        sio_binds[i].resize(ioc);
                        for (uint32_t j = 0; j < ioc; ++j) {
                            uint64_t iid = c.u64(); uint32_t bc = c.u32();
                            VkImage li = lookup(imgs, iid);
                            sio_binds[i][j].resize(bc);
                            for (uint32_t k = 0; k < bc; ++k) {
                                auto& b = sio_binds[i][j][k];
                                b.resourceOffset = c.u64(); b.size = c.u64();
                                uint64_t mid = c.u64(); b.memory = mid ? lookup(mems, mid) : VK_NULL_HANDLE;
                                b.memoryOffset = c.u64(); b.flags = (VkSparseMemoryBindFlags)c.u32();
                            }
                            if (li && bc > 0) sio_vec[i].push_back({li, bc, sio_binds[i][j].data()});
                        }
                        uint32_t ibc = c.u32();
                        sib_binds[i].resize(ibc);
                        for (uint32_t j = 0; j < ibc; ++j) {
                            uint64_t iid = c.u64(); uint32_t bc = c.u32();
                            VkImage li = lookup(imgs, iid);
                            sib_binds[i][j].resize(bc);
                            for (uint32_t k = 0; k < bc; ++k) {
                                auto& b = sib_binds[i][j][k];
                                c.pod(b.subresource); c.pod(b.offset); c.pod(b.extent);
                                uint64_t mid = c.u64(); b.memory = mid ? lookup(mems, mid) : VK_NULL_HANDLE;
                                b.memoryOffset = c.u64(); b.flags = (VkSparseMemoryBindFlags)c.u32();
                            }
                            if (li && bc > 0) sib_vec[i].push_back({li, bc, sib_binds[i][j].data()});
                        }
                        infos[i].bufferBindCount = (uint32_t)sbb_vec[i].size();
                        infos[i].pBufferBinds = sbb_vec[i].empty() ? nullptr : sbb_vec[i].data();
                        infos[i].imageOpaqueBindCount = (uint32_t)sio_vec[i].size();
                        infos[i].pImageOpaqueBinds = sio_vec[i].empty() ? nullptr : sio_vec[i].data();
                        infos[i].imageBindCount = (uint32_t)sib_vec[i].size();
                        infos[i].pImageBinds = sib_vec[i].empty() ? nullptr : sib_vec[i].data();
                    }
                    if (QueueBindSparse && info_cnt > 0) {
                        flush_mq_uploads();
                        if (upload_sem && upload_sem_val > last_upload_waited[lane]) {
                            w_sems.push_back(upload_sem);
                            w_vals.push_back(upload_sem_val);
                            last_upload_waited[lane] = upload_sem_val;
                        }
                        uint64_t my_lane_val = lane_done_sem[lane] ? ++lane_done_val[lane] : 0ull;
                        if (lane_done_sem[lane] && my_lane_val > 0) {
                            s_sems.push_back(lane_done_sem[lane]);
                            s_vals.push_back(my_lane_val);
                        }
                        VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, nullptr,
                            (uint32_t)w_vals.size(), w_vals.empty() ? nullptr : w_vals.data(),
                            (uint32_t)s_vals.size(), s_vals.empty() ? nullptr : s_vals.data()};
                        if (!w_sems.empty() || !s_sems.empty()) {
                            infos[0].pNext = &tsi;
                            infos[0].waitSemaphoreCount = (uint32_t)w_sems.size();
                            infos[0].pWaitSemaphores = w_sems.empty() ? nullptr : w_sems.data();
                            infos[0].signalSemaphoreCount = (uint32_t)s_sems.size();
                            infos[0].pSignalSemaphores = s_sems.empty() ? nullptr : s_sems.data();
                        }
                        VkResult sr = QueueBindSparse(q_slots[lane], info_cnt, infos.data(), VK_NULL_HANDLE);
                        if (sr == VK_SUCCESS) {
                            stat_sparse_binds++;
                            if (my_lane_val > 0) {
                                dag_tracker.on_submit(lane, my_lane_val, dag_waits, dag_sigs);
                            }
                        } else {
                            stat_sparse_fail++;
                            if (stat_sparse_fail <= 10) fprintf(stderr, "[replay] WARN: QueueBindSparse(mq) failed r=%d\n", (int)sr);
                        }
                    }
                    break;
                }
                case SMCL_OP_PRESENT:
                case SMCL_OP_PRESENT_V2: {
                    uint64_t iid = c.u64(); uint32_t w = c.u32(), h = c.u32(), fmt = c.u32();
                    if (op == SMCL_OP_PRESENT_V2) { (void)c.u64(); (void)c.u64(); (void)c.u32(); }
                    bool want_dump = false;
                    if (!render_out.empty()) {
                        if (dump_set && !dump_set->empty()) want_dump = (dump_set->count(fid) != 0);
                        else if (dump_from != UINT64_MAX && fid >= dump_from) want_dump = true;
                    }
                    if (want_dump) {
                        auto dt0 = std::chrono::steady_clock::now();
                        drain_all_gpu();
                        char opath[512];
                        snprintf(opath, sizeof(opath), "%s/replay_f%06llu.ppm", render_out.c_str(), (unsigned long long)fid);
                        double mean = 0.0;
                        if (dump_present_ppm(iid, w, h, (VkFormat)fmt, opath, mean)) {
                            rendered_cnt++;
                            if (rendered_cnt <= 10 || (rendered_cnt % 15) == 0 || (dump_set && !dump_set->empty())) {
                                printf("[smrast_replay --render] Frame %llu -> %s (%ux%u, mean=%.2f)\n",
                                       (unsigned long long)fid, opath, w, h, mean);
                                fflush(stdout);
                            }
                        }
                        if (__builtin_expect(tap_frame.active && tap_frame.fid == fid, 0)) {
                            tap_finish_frame(fid, iid, w, h, (VkFormat)fmt, render_out);
                        }
                        if (out_dump_ms) {
                            *out_dump_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dt0).count();
                        }
                    } else if (sync_mode) {
                        flush_pending_cbs();
                    }
                    break;
                }
                case SMCL_OP_UPLOAD_BATCH: {
                    auto mt0 = std::chrono::steady_clock::now();
                    uint8_t flags = c.u8();
                    uint8_t war_mask = c.u8();
                    (void)c.u8(); // pad
                    uint32_t mcnt = c.u32();
                    uint32_t total_payload = c.u32();
                    if (!c.ok || mcnt > (c.len - c.off) / 12u) { c.ok = false; break; }
                    struct SpanRec { uint64_t off; uint32_t len; };
                    struct GrpRec { uint64_t mid; std::vector<SpanRec> spans; };
                    std::vector<GrpRec> grps(mcnt);
                    uint64_t total_spans = 0;
                    for (uint32_t m = 0; m < mcnt && c.ok; ++m) {
                        grps[m].mid = c.u64();
                        uint32_t scnt = c.u32();
                        grps[m].spans.resize(scnt);
                        total_spans += scnt;
                        for (uint32_t s = 0; s < scnt && c.ok; ++s) {
                            grps[m].spans[s].off = c.u64();
                            grps[m].spans[s].len = c.u32();
                        }
                    }
                    const uint8_t* payload = c.bytes(total_payload);
                    if (payload && total_payload > 0 && mcnt > 0) {
                        const bool is_xor = ((flags & SMCL_UPLOAD_FLAG_XOR) != 0u);
                        if (is_xor) stat_xor_ops += total_spans;
                        auto apply_span_to_shadow = [&](uint64_t mid, uint64_t off, const uint8_t* src, uint32_t len, uint8_t* opt_dst) -> const uint8_t* {
                            mem_content_ver[mid]++;
                            auto& sh = mem_shadows[mid];
                            const size_t need = (size_t)(off + len);
                            if (sh.size() < need) {
                                auto mit = mem_sizes.find(mid);
                                if (mit != mem_sizes.end() && mit->second >= need && sh.capacity() < (size_t)mit->second) {
                                    sh.reserve((size_t)mit->second);
                                }
                                sh.resize(need, 0u);
                            }
                            uint8_t* sp = sh.data() + off;
                            if (is_xor) {
                                uint32_t k = 0;
                                if (opt_dst) {
                                    for (; k + 8 <= len; k += 8) {
                                        uint64_t a, b;
                                        std::memcpy(&a, sp + k, 8);
                                        std::memcpy(&b, src + k, 8);
                                        a ^= b;
                                        std::memcpy(sp + k, &a, 8);
                                        std::memcpy(opt_dst + k, &a, 8);
                                    }
                                    for (; k < len; ++k) {
                                        uint8_t v = (uint8_t)(sp[k] ^ src[k]);
                                        sp[k] = v;
                                        opt_dst[k] = v;
                                    }
                                } else {
                                    for (; k + 8 <= len; k += 8) {
                                        uint64_t a, b;
                                        std::memcpy(&a, sp + k, 8);
                                        std::memcpy(&b, src + k, 8);
                                        a ^= b;
                                        std::memcpy(sp + k, &a, 8);
                                    }
                                    for (; k < len; ++k) sp[k] ^= src[k];
                                }
                            } else {
                                std::memcpy(sp, src, len);
                                if (opt_dst) std::memcpy(opt_dst, src, len);
                            }
                            return sp;
                        };
                        static bool no_staging_ub = (getenv("SMRAST_PIPE_NO_STAGING") != nullptr && atoi(getenv("SMRAST_PIPE_NO_STAGING")) != 0);
                        bool can_direct = (sync_mode || no_staging_ub || !has_gpu_work_inflight());
                        bool used_ring = false;
                        if (!can_direct && seen_mq && CmdCopyBuffer) {
                            // Verify every group has a valid alias buffer & bounds before allocating ring slice
                            bool all_alias_ok = true;
                            std::vector<VkBuffer> aliases(mcnt, VK_NULL_HANDLE);
                            for (uint32_t m = 0; m < mcnt; ++m) {
                                uint64_t mid = grps[m].mid;
                                VkBuffer ab = ensure_mem_alias_buf(mid);
                                auto asit = mem_alias_sizes.find(mid);
                                if (!ab || asit == mem_alias_sizes.end()) { all_alias_ok = false; break; }
                                VkDeviceSize msz = std::min(asit->second, mem_sizes[mid]);
                                for (const auto& sp : grps[m].spans) {
                                    if (sp.off + sp.len > msz) { all_alias_ok = false; break; }
                                }
                                if (!all_alias_ok) break;
                                aliases[m] = ab;
                            }
                            uint64_t ring_off = 0;
                            if (all_alias_ok && alloc_staging_slice(total_payload, ring_off)) {
                                uint8_t* dst_p = staging_ring_ptr + ring_off;
                                uint64_t p_off = 0;
                                bool disjoint_flag = ((flags & 1u) != 0u);
                                for (uint32_t m = 0; m < mcnt; ++m) {
                                    PendingCopyGroup pcg;
                                    pcg.dst = aliases[m];
                                    pcg.disjoint = disjoint_flag;
                                    pcg.regions.resize(grps[m].spans.size());
                                    for (size_t s = 0; s < grps[m].spans.size(); ++s) {
                                        const auto& sp = grps[m].spans[s];
                                        if (p_off + sp.len <= total_payload) {
                                            apply_span_to_shadow(grps[m].mid, sp.off, payload + p_off, sp.len, dst_p + p_off);
                                        }
                                        pcg.regions[s] = {ring_off + p_off, (VkDeviceSize)sp.off, (VkDeviceSize)sp.len};
                                        p_off += sp.len;
                                    }
                                    pending_copy_groups.push_back(std::move(pcg));
                                }
                                if (!bda_ranges.empty()) relocate_bda_bytes(dst_p, total_payload);
                                if (!sbt_remap.empty()) patch_sbt_handles(dst_p, total_payload);
                                has_staging_in_batch = true;
                                pending_war_lane_mask |= (war_mask ? war_mask : 0x7u);
                                stat_staging_copies += total_spans;
                                stat_staging_bytes += total_payload;
                                used_ring = true;
                            }
                        }
                        if (!used_ring) {
                            if (can_direct && seen_mq && (sync_mode || no_staging_ub)) {
                                flush_mq_uploads();
                                wait_resolved_mq_lanes();
                            }
                            uint64_t p_off = 0;
                            for (uint32_t m = 0; m < mcnt; ++m) {
                                uint64_t mid = grps[m].mid;
                                auto pit = mapped_ptrs.find(mid);
                                VkDeviceSize msz = mem_sizes.count(mid) ? mem_sizes[mid] : 0ull;
                                for (const auto& sp : grps[m].spans) {
                                    if (pit != mapped_ptrs.end() && sp.off + sp.len <= msz && p_off + sp.len <= total_payload) {
                                        const uint8_t* final_src = apply_span_to_shadow(mid, sp.off, payload + p_off, sp.len, nullptr);
                                        if (can_direct) {
                                            if (!bda_ranges.empty() || !sbt_remap.empty()) {
                                                std::vector<uint8_t> tmp(final_src, final_src + sp.len);
                                                relocate_bda_bytes(tmp.data(), sp.len);
                                                patch_sbt_handles(tmp.data(), sp.len);
                                                std::memcpy(pit->second + sp.off, tmp.data(), sp.len);
                                            } else {
                                                std::memcpy(pit->second + sp.off, final_src, sp.len);
                                            }
                                        } else {
                                            apply_host_mem_write(mid, sp.off, final_src, sp.len);
                                        }
                                    }
                                    p_off += sp.len;
                                }
                            }
                        }
                    }
                    prof_mem_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mt0).count();
                    break;
                }
                case SMCL_OP_FRAME_PIPELINE_HINT: {
                    (void)c.u8(); // flags
                    (void)c.u8(); // pad
                    uint16_t sdepth = 1u;
                    c.pod(sdepth);
                    (void)c.u32(); // reserved
                    if (fid == 0 && !sync_mode) {
                        // Prefix-trimmed init_p*.smcl.zst packs multiple frames per chunk:
                        // close previous sub-frame with its fence and rotate slot so Ping-Pong & deferred destroys work identically!
                        if (seen_mq) {
                            flush_mq_uploads();
                            if (!device_lost && mq_present_fences[cur_slot]) {
                                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                                VkResult sr = QueueSubmit(q_slots[0], 1, &si, mq_present_fences[cur_slot]);
                                if (sr == VK_SUCCESS) mq_present_inflight[cur_slot] = true;
                                else if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
                            }
                        }
                        begin_frame();
                    }
                    seen_compiled_hint = true;
                    cur_frame_safe_depth = std::max<uint16_t>(1u, sdepth);
                    pending_lazy_retire = true;
                    break;
                }
                // Skip legacy summary-only telemetry opcodes cleanly
                case SMCL_OP_COPY_BUF: { (void)c.u64(); (void)c.u64(); uint32_t rc = c.u32(); c.bytes(rc * 24); break; }
                case SMCL_OP_COPY_BUF_TO_IMG: { (void)c.u64(); (void)c.u64(); uint32_t rc = c.u32(); c.bytes(rc * 20); break; }
                case SMCL_OP_BEGIN_RENDERING: c.bytes(12); break;
                case SMCL_OP_END_RENDERING: break;
                case SMCL_OP_BIND_PIPE: c.bytes(9); break;
                case SMCL_OP_DRAW: case SMCL_OP_DRAW_IDX: c.bytes(20); break;
                case SMCL_OP_DRAW_IND: case SMCL_OP_DRAW_IDX_IND: c.bytes(36); break;
                case SMCL_OP_DISPATCH: c.bytes(12); break;
                case SMCL_OP_DISPATCH_IND: c.bytes(16); break;
                case SMCL_OP_REPEAT_RP_BLOCK: c.bytes(12); break;
                default:
                    fprintf(stderr, "[replay] ERROR: unknown op 0x%02x at off=%zu/%zu\n", op, c.off, c.len);
                    c.ok = false;
                    return false;
            }
        }
        if (sync_mode) {
            flush_pending_cbs();
        } else if (fid == 0) {
            // init.smcl: drain once so all init heaps/images/uploads are 100% ready before Frame 1
            drain_all_gpu();
        } else if (seen_mq) {
            // Multi-queue v4.1: signal a per-frame fence on q_slots[0] (Gfx/Present queue) — NEVER DeviceWaitIdle!
            flush_mq_uploads();
            if (!device_lost && mq_present_fences[cur_slot]) {
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                VkResult sr = QueueSubmit(q_slots[0], 1, &si, mq_present_fences[cur_slot]);
                if (sr == VK_SUCCESS) mq_present_inflight[cur_slot] = true;
                else if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
            }
            const char* env_sync_frame = getenv("SMRAST_MQ_SYNC_FRAME");
            bool mq_sync_frame = (env_sync_frame != nullptr) ? (atoi(env_sync_frame) != 0) : !seen_compiled_hint;
            if (mq_sync_frame) {
                stat_drain_frame++;
                retire_slot(cur_slot);
            }
        } else {
            // Normal legacy v4.0 single-queue frame: submit remaining CBs with this slot's fence;
            // default frame-end sync prevents v4.0 LOCKSTEP traces from clobbering UAB bindless descriptors of frame N-1.
            submit_current_batch(true);
            static bool sync_frame = (getenv("SMRAST_PIPE_SYNC_FRAME") == nullptr || atoi(getenv("SMRAST_PIPE_SYNC_FRAME")) != 0);
            if (sync_frame) { stat_drain_frame++; drain_all_gpu(); }
        }
        return c.ok;
    }
};

struct ReplayStats {
    uint64_t frames = 0, gops = 0, raw_bytes = 0, draws = 0, dispatches = 0;
    uint64_t rp_begins = 0, rp_repeats = 0, buf_deltas = 0, buf_delta_bytes = 0;
    uint64_t pool_refs = 0, pool_missing = 0, shaders = 0, copies = 0;
    uint64_t cb_submits = 0, presents = 0, init_ops = 0, decode_errors = 0;
    uint64_t sparse_binds = 0, copy_ds = 0, destroys = 0;
};

} // namespace

static void sm_replay_crash_handler(int sig) {
    void* bt[32];
    int n = backtrace(bt, 32);
    fprintf(stderr, "\n[smrast_replay] FATAL SIGNAL %d:\n", sig);
    backtrace_symbols_fd(bt, n, 2);
    _exit(128 + sig);
}

int main(int argc, char** argv) {
    signal(SIGSEGV, sm_replay_crash_handler);
    signal(SIGABRT, sm_replay_crash_handler);
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <calllog_dir> [--verify] [--render <out_dir> --icd <icd.so> [--gpu N] [--max-frames N] [--dump-from N] [--dump-frames A,B,C] [--bench-range A-B] [--mfr-json <path>]]\n"
                        "  Unified Data Export (--tap-* works identically on HW Vulkan and Software SmRast ICD):\n"
                        "    [--tap-dir <dir>] [--tap-probe] [--tap-gbuf auto|<rp>] [--tap-preui auto|<rp>|fs:<HEX>]\n"
                        "    [--tap-id-pass] [--tap-hide-auto x0,y0,x1,y1[,min_z]] [--tap-hide-draws <csv>]\n"
                        "    [--tap-hide-fs <hex_csv>] [--tap-hide-vs <hex_csv>] [--tap-hide-vb0 <hex_csv>]\n"
                        "    [--tap-hide-ib <hex_csv>] [--tap-hide-ind <hex_csv>] [--tap-no-propagate-mesh] [--tap-no-preview]\n",
                argv[0]);
        return 1;
    }
    std::string dir = argv[1];
    std::string pool_dir = dir + "/pool";
    std::string vk_icd, render_out, mfr_json, pcache_path;
    SmReplayTapConfig tap_cfg{};
    bool verify_mem = false;
    bool sync_mode = (getenv("SMRAST_REPLAY_SYNC") != nullptr && atoi(getenv("SMRAST_REPLAY_SYNC")) != 0);
    bool strict_replay_cli = false;
    bool validate_sync_graph_cli = false;
    std::string schedule_mode_cli = "native"; // native | single-queue | auto
    uint32_t gpu_index = 0;
    uint64_t max_frames = 0, dump_from = 0, bench_lo = 0, bench_hi = 0;
    std::unordered_set<uint64_t> dump_set;
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--verify") == 0) verify_mem = true;
        else if (strcmp(argv[i], "--sync") == 0) sync_mode = true;
        else if (strcmp(argv[i], "--strict-replay") == 0) strict_replay_cli = true;
        else if (strcmp(argv[i], "--validate-sync-graph") == 0) validate_sync_graph_cli = true;
        else if (strncmp(argv[i], "--schedule=", 11) == 0) schedule_mode_cli = argv[i] + 11;
        else if (strcmp(argv[i], "--schedule") == 0 && i + 1 < argc) schedule_mode_cli = argv[++i];
        else if ((strcmp(argv[i], "--vk-check") == 0 || strcmp(argv[i], "--icd") == 0) && i + 1 < argc) vk_icd = argv[++i];
        else if (strcmp(argv[i], "--render") == 0 && i + 1 < argc) render_out = argv[++i];
        else if (strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpu_index = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--pcache") == 0 && i + 1 < argc) pcache_path = argv[++i];
        else if (strcmp(argv[i], "--max-frames") == 0 && i + 1 < argc) max_frames = strtoull(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--dump-from") == 0 && i + 1 < argc) dump_from = strtoull(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--dump-frames") == 0 && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) dump_set.insert(strtoull(tok.c_str(), nullptr, 10));
            }
        }
        else if (strcmp(argv[i], "--bench-range") == 0 && i + 1 < argc) {
            const char* rstr = argv[++i];
            const char* dash = strchr(rstr, '-');
            if (dash) {
                bench_lo = strtoull(rstr, nullptr, 10);
                bench_hi = strtoull(dash + 1, nullptr, 10);
            }
        }
        else if (strcmp(argv[i], "--mfr-json") == 0 && i + 1 < argc) mfr_json = argv[++i];
        else if (strcmp(argv[i], "--tap-dir") == 0 && i + 1 < argc) { tap_cfg.out_dir = argv[++i]; tap_cfg.enabled = true; }
        else if (strcmp(argv[i], "--tap-probe") == 0) { tap_cfg.probe = true; tap_cfg.enabled = true; }
        else if (strcmp(argv[i], "--tap-gbuf") == 0 && i + 1 < argc) {
            const char* v = argv[++i];
            tap_cfg.gbuf_enabled = true; tap_cfg.enabled = true;
            tap_cfg.gbuf_rp = (strcmp(v, "auto") == 0) ? -1 : (int32_t)strtol(v, nullptr, 10);
        }
        else if (strcmp(argv[i], "--tap-preui") == 0 && i + 1 < argc) {
            const char* v = argv[++i];
            tap_cfg.preui_enabled = true; tap_cfg.enabled = true;
            if (strcmp(v, "auto") == 0) { tap_cfg.preui_rp = -1; }
            else if (strncmp(v, "fs:", 3) == 0) { tap_cfg.preui_first_fs = strtoull(v + 3, nullptr, 16); }
            else { tap_cfg.preui_rp = (int32_t)strtol(v, nullptr, 10); }
        }
        else if (strcmp(argv[i], "--tap-id-pass") == 0) { tap_cfg.id_pass_enabled = true; tap_cfg.enabled = true; }
        else if (strcmp(argv[i], "--tap-hide-auto") == 0 && i + 1 < argc) {
            if (sm_replay_tap_parse_roi(argv[++i], tap_cfg.roi_x0, tap_cfg.roi_y0, tap_cfg.roi_x1, tap_cfg.roi_y1, tap_cfg.roi_min_z)) {
                tap_cfg.auto_roi_enabled = true;
                tap_cfg.id_pass_enabled = true;
                tap_cfg.dual_hide_enabled = true;
                tap_cfg.enabled = true;
            }
        }
        else if (strcmp(argv[i], "--tap-hide-draws") == 0 && i + 1 < argc) {
            sm_replay_tap_parse_dec_csv(argv[++i], tap_cfg.skip_draws);
            tap_cfg.dual_hide_enabled = true; tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--tap-hide-fs") == 0 && i + 1 < argc) {
            sm_replay_tap_parse_hex_csv(argv[++i], tap_cfg.skip_fs);
            tap_cfg.dual_hide_enabled = true; tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--tap-hide-vs") == 0 && i + 1 < argc) {
            sm_replay_tap_parse_hex_csv(argv[++i], tap_cfg.skip_vs);
            tap_cfg.dual_hide_enabled = true; tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--tap-hide-vb0") == 0 && i + 1 < argc) {
            sm_replay_tap_parse_hex_csv(argv[++i], tap_cfg.skip_vb0);
            tap_cfg.dual_hide_enabled = true; tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--tap-hide-ib") == 0 && i + 1 < argc) {
            sm_replay_tap_parse_hex_csv(argv[++i], tap_cfg.skip_ib);
            tap_cfg.dual_hide_enabled = true; tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--tap-hide-ind") == 0 && i + 1 < argc) {
            sm_replay_tap_parse_hex_csv(argv[++i], tap_cfg.skip_ind);
            tap_cfg.dual_hide_enabled = true; tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--tap-hide-continuous") == 0) {
            tap_cfg.hide_continuous = true; tap_cfg.dual_hide_enabled = false; tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--tap-mask-only") == 0) {
            tap_cfg.mask_only = true; tap_cfg.dual_hide_enabled = false; tap_cfg.id_pass_enabled = true; tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--tap-asset-mrt") == 0) {
            tap_cfg.asset_mrt_enabled = true; tap_cfg.mask_only = true; tap_cfg.dual_hide_enabled = false; tap_cfg.id_pass_enabled = false; tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--asset-index") == 0 && i + 1 < argc) {
            tap_cfg.asset_index_path = argv[++i];
        }
        else if (strcmp(argv[i], "--tap-hide-asset") == 0 && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) tap_cfg.hide_asset_substrs.push_back(tok);
            }
            tap_cfg.dual_hide_enabled = true; tap_cfg.enabled = true;
        }
        else if (strcmp(argv[i], "--tap-dump-assets") == 0 && i + 1 < argc) {
            tap_cfg.dump_asset_catalog_path = argv[++i];
        }
        else if (strcmp(argv[i], "--tap-no-propagate-mesh") == 0) { tap_cfg.hide_propagate_mesh = false; }
        else if (strcmp(argv[i], "--tap-no-preview") == 0) { tap_cfg.export_previews = false; }
    }

    ZstdDec zstd;
    if (!zstd.init()) fprintf(stderr, "[smrast_replay] WARNING: libzstd.so.1 not available\n");

    std::vector<std::string> frame_files;
    std::vector<std::string> gop_files;
    std::vector<std::string> init_chunk_files;
    if (DIR* d = opendir(dir.c_str())) {
        while (auto* e = readdir(d)) {
            std::string name = e->d_name;
            if (name.size() > 6 && name[0] == 'f' && name.find(".smcl") != std::string::npos) frame_files.push_back(name);
            else if (name.size() > 6 && name[0] == 'g' && name.find(".smgp") != std::string::npos) gop_files.push_back(name);
            else if (name.size() > 10 && name.rfind("init_p", 0) == 0 && name.find(".smcl") != std::string::npos) init_chunk_files.push_back(name);
        }
        closedir(d);
    }
    std::sort(frame_files.begin(), frame_files.end());
    std::sort(gop_files.begin(), gop_files.end());
    std::sort(init_chunk_files.begin(), init_chunk_files.end());
    const bool use_gop_packs = !gop_files.empty();
    if (!use_gop_packs && max_frames > 0 && frame_files.size() > max_frames) frame_files.resize((size_t)max_frames);

    // Offline 100% Vulkan Render Mode (--render <out_dir> --icd <icd_or_loader.so>)
    if (!render_out.empty()) {
        if (vk_icd.empty()) { fprintf(stderr, "[smrast_replay] ERROR: --render requires --icd <libvulkan_smrast.so|libvulkan.so.1>\n"); return 1; }
        mkdir(render_out.c_str(), 0755);
        VkReplayEngine eng;
        eng.sync_mode = sync_mode;
        eng.strict_replay = strict_replay_cli;
        eng.tap_cfg = tap_cfg;
        eng.init_asset_index();
        if (tap_cfg.enabled) {
            printf("[smrast_replay --tap] Enabled: probe=%d gbuf=%d(rp=%d) preui=%d(rp=%d,fs=0x%llx) id_pass=%d hide=%d auto_roi=%d(%u,%u-%u,%u,z=%.3f) out=%s\n",
                   (int)tap_cfg.probe, (int)tap_cfg.gbuf_enabled, tap_cfg.gbuf_rp,
                   (int)tap_cfg.preui_enabled, tap_cfg.preui_rp, (unsigned long long)tap_cfg.preui_first_fs,
                   (int)tap_cfg.id_pass_enabled, (int)tap_cfg.dual_hide_enabled, (int)tap_cfg.auto_roi_enabled,
                   tap_cfg.roi_x0, tap_cfg.roi_y0, tap_cfg.roi_x1, tap_cfg.roi_y1, tap_cfg.roi_min_z,
                   tap_cfg.out_dir.empty() ? render_out.c_str() : tap_cfg.out_dir.c_str());
            fflush(stdout);
        }
        if (!eng.init(vk_icd, gpu_index, dir)) { fprintf(stderr, "[smrast_replay] ERROR: failed to initialize Vulkan ICD %s\n", vk_icd.c_str()); return 2; }
        if (schedule_mode_cli == "single-queue") {
            eng.schedule_single_queue = true;
        }
        if (validate_sync_graph_cli || schedule_mode_cli == "auto" || schedule_mode_cli == "single-queue") {
            smrast::sync::SyncGraph sg;
            smrast::trace::TraceScanSummary ssum{};
            if (!smrast::trace::scan_trace_dir_to_sync_graph(dir, sg, ssum)) {
                fprintf(stderr, "[smrast_replay] ERROR: sync-graph pre-scan failed: %s\n", ssum.error_detail.c_str());
                if (validate_sync_graph_cli || strict_replay_cli) return 3;
            } else {
                smrast::sync::PhysicalQueueTopology topo{};
                topo.num_hw_queues = eng.num_hw_queues;
                auto plan = sg.solve(topo);
                auto alias_dl = sg.check_capture_order_deadlocks(topo);
                printf("[smrast_replay --sync-graph] nodes=%zu ok=%d future_waits=%llu hw_queues=%u capture_alias_deadlocks=%zu\n",
                       sg.nodes().size(), (int)plan.ok, (unsigned long long)plan.cross_frame_future_waits,
                       eng.num_hw_queues, alias_dl.size());
                if (!plan.ok && (validate_sync_graph_cli || strict_replay_cli)) {
                    for (size_t di = 0; di < std::min<size_t>(plan.diagnostics.size(), 10u); ++di) {
                        fprintf(stderr, "[smrast_replay --sync-graph] DIAG: %s\n", plan.diagnostics[di].detail.c_str());
                    }
                    return 3;
                }
                if (schedule_mode_cli == "auto" && (!alias_dl.empty() || eng.num_hw_queues <= 1u)) {
                    auto sqp = sg.plan_single_queue();
                    if (sqp.ok) {
                        eng.schedule_single_queue = true;
                        printf("[smrast_replay --schedule=auto] Switched to deadlock-free single-queue schedule with barriers\n");
                    }
                }
                if (schedule_mode_cli == "single-queue") {
                    auto sqp = sg.plan_single_queue();
                    if (!sqp.ok) {
                        fprintf(stderr, "[smrast_replay --schedule=single-queue] ERROR: trace cannot be safely flattened to single queue!\n");
                        return 3;
                    }
                }
            }
        }
        eng.init_pcache(pcache_path);
        SharedBlobCache shared_cb_cache;
        SharedBlobCache shared_chunk_cache;
        eng.shared_cb_cache = &shared_cb_cache;
        eng.shared_chunk_cache = &shared_chunk_cache;

        std::string init_path = dir + "/init.smcl.zst";
        struct stat st{};
        if (stat(init_path.c_str(), &st) != 0) init_path = dir + "/init.smcl";
        size_t rendered = 0;
        if (stat(init_path.c_str(), &st) == 0) {
            std::vector<uint8_t> init_pkt;
            if (!zstd.read_file(init_path, init_pkt) || init_pkt.size() < 16) {
                fprintf(stderr, "[smrast_replay] ERROR: unreadable %s\n", init_path.c_str());
                return 2;
            }
            Cursor ic{init_pkt.data(), init_pkt.size(), 0, true};
            uint64_t im = ic.u64(); uint32_t iv = ic.u32(); (void)ic.u32();
            if (im != 0x003230494C434D53ull || iv != 2u) {
                fprintf(stderr, "[smrast_replay] ERROR: bad init.smcl header\n");
                return 2;
            }
            if (!eng.exec_stream(ic, pool_dir, zstd, "", 0, rendered)) {
                fprintf(stderr, "[smrast_replay] ERROR: failed replaying init.smcl\n");
                return 2;
            }
        }
        for (const auto& icfn : init_chunk_files) {
            std::vector<uint8_t> ipkt;
            std::string ipath = dir + "/" + icfn;
            if (!zstd.read_file(ipath, ipkt) || ipkt.size() < 16) {
                fprintf(stderr, "[smrast_replay] ERROR: unreadable %s\n", ipath.c_str());
                return 2;
            }
            Cursor ic{ipkt.data(), ipkt.size(), 0, true};
            uint64_t im = ic.u64(); uint32_t iv = ic.u32(); (void)ic.u32();
            if (im != 0x003230494C434D53ull || iv != 2u) {
                fprintf(stderr, "[smrast_replay] ERROR: bad header in %s\n", ipath.c_str());
                return 2;
            }
            if (!eng.exec_stream(ic, pool_dir, zstd, "", 0, rendered)) {
                fprintf(stderr, "[smrast_replay] ERROR: failed replaying %s\n", ipath.c_str());
                return 2;
            }
        }
        printf("[smrast_replay --render] Reconstructed init objects (init_chunks=%zu): mems=%zu bufs=%zu imgs=%zu views=%zu mods=%zu pipes=%zu dss=%zu\n",
               init_chunk_files.size(), eng.mems.size(), eng.bufs.size(), eng.imgs.size(), eng.views.size(), eng.mods.size(), eng.pipes.size(), eng.dss.size());
        fflush(stdout);

        std::unique_ptr<FramePrefetcher> prefetcher;
        std::unique_ptr<GopPrefetcher> gop_prefetcher;
        if (!sync_mode) {
            if (use_gop_packs) {
                gop_prefetcher = std::make_unique<GopPrefetcher>(dir, pool_dir, zstd, gop_files, shared_cb_cache, shared_chunk_cache, 2);
            } else if (frame_files.size() > 1) {
                prefetcher = std::make_unique<FramePrefetcher>(dir, pool_dir, zstd, frame_files, shared_cb_cache, shared_chunk_cache, 4);
            }
        }
        // Sync-mode GOP unpacking cursor
        size_t sync_gop_idx = 0;
        std::vector<uint8_t> sync_gop_buf;
        std::vector<SmGopFrameEntry> sync_gop_entries;
        size_t sync_gop_entry_pos = 0;

        size_t fi = 0;
        std::vector<std::pair<uint64_t, double>> bench_ms;
        bool bench_started = false;
        std::chrono::steady_clock::time_point bench_wall_t0;
        double bench_wall_ms = 0.0;
        double bench_dump_ms_total = 0.0;
        double prof_prefetch_wait_ms = 0.0;
        double b_mem0 = 0.0, b_ds0 = 0.0, b_cb0 = 0.0, b_sub0 = 0.0, b_wait0 = 0.0, b_io0 = 0.0;
        uint64_t b_drains0 = 0, b_batches0 = 0, b_scopies0 = 0, b_sbytes0 = 0;
        double b_mem1 = 0.0, b_ds1 = 0.0, b_cb1 = 0.0, b_sub1 = 0.0, b_wait1 = 0.0, b_io1 = 0.0;
        uint64_t b_drains1 = 0, b_batches1 = 0, b_scopies1 = 0, b_sbytes1 = 0;

        for (size_t idx = 0; ; ++idx) {
            if (max_frames > 0 && fi >= max_frames) break;
            if (!use_gop_packs && idx >= frame_files.size()) break;
            std::shared_ptr<PrefetchedFrame> pf;
            std::vector<uint8_t> sync_pkt;
            const uint8_t* pkt_ptr = nullptr;
            size_t pkt_len = 0;
            auto it0 = std::chrono::steady_clock::now();
            if (gop_prefetcher) {
                pf = gop_prefetcher->take_next();
                if (!pf) break;
                if (!pf->valid) continue;
                pkt_ptr = pf->data();
                pkt_len = pf->size();
            } else if (use_gop_packs) {
                while (sync_gop_entry_pos >= sync_gop_entries.size()) {
                    if (sync_gop_idx >= gop_files.size()) break;
                    sync_gop_buf.clear();
                    sync_gop_entries.clear();
                    sync_gop_entry_pos = 0;
                    if (zstd.read_file(dir + "/" + gop_files[sync_gop_idx++], sync_gop_buf)) {
                        sm_decode_gop_pack_index(sync_gop_buf.data(), sync_gop_buf.size(), sync_gop_entries);
                    }
                }
                if (sync_gop_entry_pos >= sync_gop_entries.size()) break;
                const auto& ge = sync_gop_entries[sync_gop_entry_pos++];
                if (ge.raw_len < 28u || static_cast<size_t>(ge.raw_off) + ge.raw_len > sync_gop_buf.size()) {
                    eng.stat_decode_errors++;
                    fprintf(stderr, "[smrast_replay] ERROR: corrupt GOP frame entry idx=%zu (off=%u len=%u)\n", idx, ge.raw_off, ge.raw_len);
                    if (eng.strict_replay) break;
                    continue;
                }
                pkt_ptr = sync_gop_buf.data() + ge.raw_off;
                pkt_len = ge.raw_len;
            } else if (prefetcher) {
                pf = prefetcher->take(idx);
                if (!pf || !pf->valid) {
                    eng.stat_decode_errors++;
                    fprintf(stderr, "[smrast_replay] ERROR: failed prefetching frame idx=%zu\n", idx);
                    if (eng.strict_replay) break;
                    continue;
                }
                pkt_ptr = pf->data();
                pkt_len = pf->size();
            } else {
                if (!zstd.read_file(dir + "/" + frame_files[idx], sync_pkt) || sync_pkt.size() < 28) {
                    eng.stat_decode_errors++;
                    fprintf(stderr, "[smrast_replay] ERROR: failed reading frame %s\n", frame_files[idx].c_str());
                    if (eng.strict_replay) break;
                    continue;
                }
                pkt_ptr = sync_pkt.data();
                pkt_len = sync_pkt.size();
            }
            prof_prefetch_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - it0).count();

            Cursor fc{pkt_ptr, pkt_len, 0, true};
            uint64_t magic = fc.u64(), fid = fc.u64(); (void)fc.u32(); (void)fc.u32(); (void)fc.u32();
            if (magic != 0x0031304C434D53ull) {
                eng.stat_decode_errors++;
                fprintf(stderr, "[smrast_replay] ERROR: bad frame magic 0x%llx at idx=%zu\n", (unsigned long long)magic, idx);
                if (eng.strict_replay) break;
                continue;
            }

            if (!bench_started && bench_hi >= bench_lo && bench_hi > 0 && fid >= bench_lo && fid <= bench_hi) {
                // Drain prior frames cleanly before starting bench wall clock so timing is 100% honest!
                eng.drain_all_gpu();
                bench_started = true;
                bench_wall_t0 = std::chrono::steady_clock::now();
                b_mem0 = eng.prof_mem_ms; b_ds0 = eng.prof_ds_ms; b_cb0 = eng.prof_cb_rec_ms;
                b_sub0 = eng.prof_submit_ms; b_wait0 = eng.prof_wait_ms; b_io0 = prof_prefetch_wait_ms;
                b_drains0 = eng.stat_drains; b_batches0 = eng.stat_batches_submitted;
                b_scopies0 = eng.stat_staging_copies; b_sbytes0 = eng.stat_staging_bytes;
            }

            double dump_ms = 0.0;
            auto ft0 = std::chrono::steady_clock::now();
            eng.cur_prefetched = pf.get();
            eng.begin_frame();
            bool want_tap_frame = false;
            if (eng.tap_cfg.enabled) {
                if (!dump_set.empty()) want_tap_frame = (dump_set.count(fid) != 0);
                else if (dump_from != UINT64_MAX && fid >= dump_from) want_tap_frame = true;
            }
            eng.tap_begin_frame(fid, want_tap_frame);
            if (!eng.exec_stream(fc, pool_dir, zstd, render_out, fid, rendered, dump_from,
                                 dump_set.empty() ? nullptr : &dump_set, &dump_ms)) {
                eng.stat_decode_errors++;
                fprintf(stderr, "[smrast_replay] ERROR: exec_stream failed at fid=%llu\n", (unsigned long long)fid);
                if (eng.strict_replay) { eng.cur_prefetched = nullptr; break; }
            }
            eng.cur_prefetched = nullptr;
            double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ft0).count();
            if (bench_hi >= bench_lo && bench_hi > 0 && fid >= bench_lo && fid <= bench_hi) {
                bench_ms.push_back({fid, std::max(0.001, total_ms - dump_ms)});
                bench_dump_ms_total += dump_ms;
                if (fid == bench_hi) {
                    // Drain all in-flight GPU work for bench_hi before stopping bench wall clock!
                    eng.drain_all_gpu();
                    bench_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - bench_wall_t0).count() - bench_dump_ms_total;
                    b_mem1 = eng.prof_mem_ms; b_ds1 = eng.prof_ds_ms; b_cb1 = eng.prof_cb_rec_ms;
                    b_sub1 = eng.prof_submit_ms; b_wait1 = eng.prof_wait_ms; b_io1 = prof_prefetch_wait_ms;
                    b_drains1 = eng.stat_drains; b_batches1 = eng.stat_batches_submitted;
                    b_scopies1 = eng.stat_staging_copies; b_sbytes1 = eng.stat_staging_bytes;
                }
            }
            fi++;
            if (eng.device_lost) {
                fprintf(stderr, "[smrast_replay] ABORTING: VK_ERROR_DEVICE_LOST at fid=%llu\n", (unsigned long long)fid);
                break;
            }
            if (fi == 1 || (fi % 50) == 0) {
                printf("[smrast_replay --render] Progress: %zu/%zu frames (fid=%llu, pipes=%llu/%llu, mems=%zu, bda_exact=%llu, bda_reloc=%llu, rendered=%zu)\n",
                       fi, use_gop_packs ? (gop_files.size() * 32u) : frame_files.size(), (unsigned long long)fid,
                       (unsigned long long)eng.stat_pipes_compiled, (unsigned long long)eng.stat_pipes_deferred,
                       eng.mems.size(), (unsigned long long)eng.stat_bda_exact, (unsigned long long)eng.stat_bda_reloc, rendered);
                fflush(stdout);
            }
            if (bench_hi > 0 && fid >= bench_hi && (dump_set.empty() || fid >= *std::max_element(dump_set.begin(), dump_set.end()))) {
                break;
            }
            if (bench_hi == 0 && eng.tap_cfg.enabled && !dump_set.empty() && fid >= *std::max_element(dump_set.begin(), dump_set.end())) {
                break;
            }
        }
        if (eng.mq_reorderer.pending_count() > 0u) {
            auto diags = eng.mq_reorderer.diagnose_stuck();
            eng.sync_faulted = true;
            fprintf(stderr, "[smrast_replay] ERROR: %zu buffered MQ submits remained unsatisfied at trace EOF:\n",
                    eng.mq_reorderer.pending_count());
            for (const auto& d : diags) fprintf(stderr, "  [mq-stuck] %s\n", d.c_str());
        }
        eng.drain_all_gpu();
        prefetcher.reset();
        gop_prefetcher.reset();
        double avg_ms = 0.0, fps = 0.0, med_ms = 0.0, p95_ms = 0.0, p99_ms = 0.0;
        if (!bench_ms.empty()) {
            std::vector<double> vals;
            vals.reserve(bench_ms.size());
            for (const auto& kv : bench_ms) { avg_ms += kv.second; vals.push_back(kv.second); }
            if (bench_wall_ms > 0.0) {
                avg_ms = bench_wall_ms / (double)vals.size();
            } else {
                avg_ms /= (double)vals.size();
            }
            fps = (avg_ms > 0.0) ? (1000.0 / avg_ms) : 0.0;
            std::sort(vals.begin(), vals.end());
            med_ms = vals[vals.size() / 2];
            p95_ms = vals[std::min(vals.size() - 1, (size_t)std::floor(0.95 * (double)(vals.size() - 1)))];
            p99_ms = vals[std::min(vals.size() - 1, (size_t)std::floor(0.99 * (double)(vals.size() - 1)))];
            printf("[smrast_replay --bench] Range %llu-%llu (%zu frames): avg=%.3f ms (%.2f FPS), median=%.3f ms, p95=%.3f ms, p99=%.3f ms\n",
                   (unsigned long long)bench_lo, (unsigned long long)bench_hi, vals.size(), avg_ms, fps, med_ms, p95_ms, p99_ms);
            if (b_mem1 > 0.0 || b_cb1 > 0.0 || b_wait1 > 0.0) {
                double nf = (double)vals.size();
                printf("[smrast_replay --prof] per-frame ms: io_wait=%.2f mem=%.2f ds=%.2f cb_rec=%.2f submit=%.2f gpu_wait=%.2f | drains=%llu (mem=%llu ds=%llu frame=%llu) batches=%.1f/f staging=%.2f MB/f (%llu copies)\n",
                       (b_io1 - b_io0) / nf, (b_mem1 - b_mem0) / nf, (b_ds1 - b_ds0) / nf,
                       (b_cb1 - b_cb0) / nf, (b_sub1 - b_sub0) / nf, (b_wait1 - b_wait0) / nf,
                       (unsigned long long)(b_drains1 - b_drains0),
                       (unsigned long long)eng.stat_drain_mem, (unsigned long long)eng.stat_drain_ds, (unsigned long long)eng.stat_drain_frame,
                       (double)(b_batches1 - b_batches0) / nf,
                       (double)(b_sbytes1 - b_sbytes0) / (nf * 1024.0 * 1024.0), (unsigned long long)(b_scopies1 - b_scopies0));
            }
        }
        if (!mfr_json.empty()) {
            FILE* jf = fopen(mfr_json.c_str(), "w");
            if (jf) {
                fprintf(jf, "{\n");
                fprintf(jf, "  \"gpu\": \"%s\",\n", eng.gpu_name.c_str());
                fprintf(jf, "  \"frames_executed\": %zu,\n", fi);
                fprintf(jf, "  \"frames_dumped\": %zu,\n", rendered);
                fprintf(jf, "  \"bench_range\": [%llu, %llu],\n", (unsigned long long)bench_lo, (unsigned long long)bench_hi);
                fprintf(jf, "  \"bench_count\": %zu,\n", bench_ms.size());
                fprintf(jf, "  \"avg_ms\": %.4f,\n", avg_ms);
                fprintf(jf, "  \"fps\": %.4f,\n", fps);
                fprintf(jf, "  \"median_ms\": %.4f,\n", med_ms);
                fprintf(jf, "  \"p95_ms\": %.4f,\n", p95_ms);
                fprintf(jf, "  \"p99_ms\": %.4f,\n", p99_ms);
                fprintf(jf, "  \"stats\": {\"bda_exact\": %llu, \"bda_reloc\": %llu, \"bda_cr_fallback\": %llu, \"sparse_binds\": %llu, \"sparse_fail\": %llu, \"mem_fail\": %llu, \"buf_fail\": %llu, \"buf_bind_fail\": %llu, \"img_fail\": %llu, \"pipe_fail\": %llu, \"ds_fail\": %llu, \"dsl_fail\": %llu, \"missing_handle\": %llu, \"img_ovl_dedicated\": %llu, \"destroys\": %llu, \"suspended_batches\": %llu},\n",
                        (unsigned long long)eng.stat_bda_exact, (unsigned long long)eng.stat_bda_reloc,
                        (unsigned long long)eng.stat_bda_cr_fallback, (unsigned long long)eng.stat_sparse_binds,
                        (unsigned long long)eng.stat_sparse_fail, (unsigned long long)eng.stat_mem_fail,
                        (unsigned long long)eng.stat_buf_fail, (unsigned long long)eng.stat_buf_bind_fail,
                        (unsigned long long)eng.stat_img_fail, (unsigned long long)eng.stat_pipe_fail,
                        (unsigned long long)eng.stat_ds_fail, (unsigned long long)eng.stat_dsl_fail,
                        (unsigned long long)eng.stat_missing_handle, (unsigned long long)eng.stat_img_ovl_dedicated,
                        (unsigned long long)eng.stat_destroys, (unsigned long long)eng.stat_suspended_batches);
                fprintf(jf, "  \"frame_times_ms\": [");
                for (size_t k = 0; k < bench_ms.size(); ++k) {
                    fprintf(jf, "%s%.4f", k ? ", " : "", bench_ms[k].second);
                }
                fprintf(jf, "]\n}\n");
                fclose(jf);
            }
        }
        eng.save_pcache();
        eng.dump_asset_catalog_if_needed();
        printf("[smrast_replay --render] DONE! Executed=%zu, Dumped=%zu -> %s (pipes_compiled=%llu/%llu)\n",
               fi, rendered, render_out.c_str(), (unsigned long long)eng.stat_pipes_compiled, (unsigned long long)eng.stat_pipes_deferred);
        printf("[smrast_replay --stats] bda_exact=%llu bda_reloc=%llu bda_cr_fb=%llu sparse_binds=%llu sparse_fail=%llu pipe_fail=%llu ds_fail=%llu dsl_fail=%llu mem_fail=%llu buf_fail=%llu buf_bfail=%llu img_fail=%llu iv_fail=%llu bv_fail=%llu samp_fail=%llu mod_fail=%llu pl_fail=%llu miss_h=%llu img_fb(ovl=%llu sz=%llu al=%llu mt=%llu err=%llu) destroys=%llu susp_batch=%llu mem_wmiss=%llu xor_ops=%llu sub_fail=%llu v4(chunks=%llu as=%llu rays=%llu sbt=%llu qops=%llu mq=%llu)\n",
               (unsigned long long)eng.stat_bda_exact, (unsigned long long)eng.stat_bda_reloc,
               (unsigned long long)eng.stat_bda_cr_fallback, (unsigned long long)eng.stat_sparse_binds,
               (unsigned long long)eng.stat_sparse_fail, (unsigned long long)eng.stat_pipe_fail,
               (unsigned long long)eng.stat_ds_fail, (unsigned long long)eng.stat_dsl_fail,
               (unsigned long long)eng.stat_mem_fail, (unsigned long long)eng.stat_buf_fail,
               (unsigned long long)eng.stat_buf_bind_fail, (unsigned long long)eng.stat_img_fail,
               (unsigned long long)eng.stat_iview_fail, (unsigned long long)eng.stat_bview_fail,
               (unsigned long long)eng.stat_samp_fail, (unsigned long long)eng.stat_mod_fail,
               (unsigned long long)eng.stat_pl_fail, (unsigned long long)eng.stat_missing_handle,
               (unsigned long long)eng.stat_img_ovl_dedicated, (unsigned long long)eng.stat_img_fit_size,
               (unsigned long long)eng.stat_img_fit_align, (unsigned long long)eng.stat_img_fit_mti,
               (unsigned long long)eng.stat_img_bind_fail, (unsigned long long)eng.stat_destroys,
               (unsigned long long)eng.stat_suspended_batches, (unsigned long long)eng.stat_mem_write_miss,
               (unsigned long long)eng.stat_xor_ops, (unsigned long long)eng.stat_submit_fail,
               (unsigned long long)eng.stat_chunks_replayed, (unsigned long long)eng.stat_as_built,
               (unsigned long long)eng.stat_trace_rays, (unsigned long long)eng.stat_sbt_patched,
               (unsigned long long)eng.stat_qpool_ops, (unsigned long long)eng.stat_mq_submits);
        fflush(stdout); fflush(stderr);
        bool ok_exit = (fi > 0) && (rendered > 0 || !bench_ms.empty()) && !eng.device_lost;
        if (eng.strict_replay && (eng.sync_faulted || eng.stat_decode_errors > 0 || eng.stat_submit_fail > 0)) {
            fprintf(stderr, "[smrast_replay] STRICT FAILURE: sync_faulted=%d decode_errors=%llu submit_fail=%llu\n",
                    (int)eng.sync_faulted, (unsigned long long)eng.stat_decode_errors, (unsigned long long)eng.stat_submit_fail);
            ok_exit = false;
        }
        _exit(ok_exit ? 0 : 2);
    }

    // Fast Decode & Verify Mode (--verify)
    ReplayStats st{};
    std::unordered_map<uint64_t, std::vector<uint8_t>> vmem;
    auto verify_stream = [&](Cursor& c, bool is_init) {
        auto skip_stage_extras = [&]() {
            uint8_t ext_mask = c.u8();
            if (ext_mask & 1u) {
                uint64_t h0 = c.u64(), h1 = c.u64();
                if (find_pool_file(pool_dir, h0, h1, "spv").empty()) st.pool_missing++;
            }
            if (ext_mask & 2u) (void)c.u32();
            if (ext_mask & 4u) (void)c.u32();
            uint8_t has_spec = c.u8();
            if (has_spec) {
                uint32_t ec = c.u32();
                c.bytes(ec * sizeof(VkSpecializationMapEntry));
                uint32_t dsz = c.u32();
                c.bytes(dsz);
            }
        };
        while (c.ok && c.off < c.len) {
            uint8_t op = c.u8();
            if (is_init) st.init_ops++;
            switch (op) {
                case SMCL_OP_ALLOC_MEM: (void)c.u64(); (void)c.u64(); (void)c.u32(); (void)c.u32(); break;
                case SMCL_OP_ALLOC_MEM_V2: (void)c.u64(); (void)c.u64(); (void)c.u32(); (void)c.u32(); (void)c.u32(); (void)c.u64(); (void)c.u64(); (void)c.u64(); break;
                case SMCL_OP_FREE_MEM: (void)c.u64(); break;
                case SMCL_OP_DESTROY_OBJ: (void)c.u8(); (void)c.u64(); st.destroys++; break;
                case SMCL_OP_CREATE_BUFFER: (void)c.u64(); (void)c.u64(); (void)c.u32(); (void)c.u32(); break;
                case SMCL_OP_CREATE_BUFFER_V2: (void)c.u64(); (void)c.u64(); (void)c.u32(); (void)c.u32(); (void)c.u32(); (void)c.u64(); break;
                case SMCL_OP_QUEUE_BIND_SPARSE: {
                    st.sparse_binds++;
                    uint32_t ic = c.u32();
                    for (uint32_t i = 0; i < ic; ++i) {
                        uint32_t bbc = c.u32();
                        for (uint32_t j = 0; j < bbc; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes((size_t)bc * 36u); }
                        uint32_t ioc = c.u32();
                        for (uint32_t j = 0; j < ioc; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes((size_t)bc * 36u); }
                        uint32_t ibc = c.u32();
                        for (uint32_t j = 0; j < ibc; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes((size_t)bc * (sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u)); }
                    }
                    break;
                }
                case SMCL_OP_BIND_BUF_MEM: (void)c.u64(); (void)c.u64(); (void)c.u64(); break;
                case SMCL_OP_GET_BDA: (void)c.u64(); (void)c.u64(); (void)c.u64(); break;
                case SMCL_OP_CREATE_IMAGE: (void)c.u64(); c.bytes(11 * 4); break;
                case SMCL_OP_CREATE_IMAGE_V2: { (void)c.u64(); c.bytes(11 * 4); uint32_t vfc = c.u32(); c.bytes(vfc * sizeof(VkFormat)); break; }
                case SMCL_OP_BIND_IMG_MEM: (void)c.u64(); (void)c.u64(); (void)c.u64(); break;
                case SMCL_OP_CREATE_SWAPCHAIN_IMG: (void)c.u64(); c.bytes(12); break;
                case SMCL_OP_CREATE_IMG_VIEW: (void)c.u64(); (void)c.u64(); c.bytes(7 * 4 + 4); break;
                case SMCL_OP_CREATE_IMG_VIEW_V2: {
                    (void)c.u64(); (void)c.u64(); c.bytes(7 * 4 + 4);
                    uint8_t em = c.u8();
                    if (em & 1u) (void)c.u32();
                    if (em & 2u) c.bytes(4);
                    if (em & 4u) c.bytes(8);
                    break;
                }
                case SMCL_OP_CREATE_BUF_VIEW: (void)c.u64(); (void)c.u64(); (void)c.u32(); (void)c.u64(); (void)c.u64(); break;
                case SMCL_OP_CREATE_BUF_VIEW_V2: (void)c.u64(); (void)c.u64(); (void)c.u32(); (void)c.u64(); (void)c.u64(); (void)c.u64(); break;
                case SMCL_OP_CREATE_SAMPLER: (void)c.u64(); c.bytes(sizeof(VkSamplerCreateInfo)); break;
                case SMCL_OP_CREATE_SAMPLER_V2: {
                    (void)c.u64(); c.bytes(sizeof(VkSamplerCreateInfo));
                    uint8_t em = c.u8();
                    if (em & 1u) c.bytes(sizeof(VkClearColorValue) + 4);
                    if (em & 2u) (void)c.u32();
                    break;
                }
                case SMCL_OP_SHADER_MODULE: {
                    (void)c.u64(); (void)c.u32(); uint64_t h0 = c.u64(), h1 = c.u64();
                    st.shaders++;
                    if (find_pool_file(pool_dir, h0, h1, "spv").empty()) st.pool_missing++;
                    break;
                }
                case SMCL_OP_CREATE_DSL: { (void)c.u64(); (void)c.u32(); uint32_t cnt = c.u32(); c.bytes(cnt * 16); break; }
                case SMCL_OP_CREATE_DSL_V2: {
                    (void)c.u64(); (void)c.u32(); uint32_t cnt = c.u32();
                    for (uint32_t i = 0; i < cnt; ++i) {
                        (void)c.u32(); (void)c.u32(); uint32_t dc = c.u32(); (void)c.u32();
                        if (c.u8()) c.bytes((size_t)dc * 8u);
                    }
                    uint32_t bfc = c.u32(); c.bytes((size_t)bfc * 4u);
                    uint32_t mlc = c.u32();
                    for (uint32_t i = 0; i < mlc; ++i) { uint32_t tc = c.u32(); c.bytes((size_t)tc * 4u); }
                    break;
                }
                case SMCL_OP_CREATE_PIPE_LAYOUT: {
                    (void)c.u64(); uint32_t sc = c.u32(); c.bytes(sc * 8);
                    uint32_t pc = c.u32(); c.bytes(pc * sizeof(VkPushConstantRange));
                    break;
                }
                case SMCL_OP_CREATE_RENDER_PASS: {
                    (void)c.u64(); uint32_t ac = c.u32(); c.bytes(ac * sizeof(VkAttachmentDescription));
                    uint32_t sc = c.u32();
                    for (uint32_t s = 0; s < sc; ++s) {
                        uint32_t cc = c.u32(); c.bytes(cc * sizeof(VkAttachmentReference));
                        uint32_t hd = c.u32(); if (hd) c.bytes(sizeof(VkAttachmentReference));
                        uint32_t ic = c.u32(); c.bytes(ic * sizeof(VkAttachmentReference));
                    }
                    break;
                }
                case SMCL_OP_CREATE_FRAMEBUFFER: { (void)c.u64(); (void)c.u64(); c.bytes(12); uint32_t ac = c.u32(); c.bytes(ac * 8); break; }
                case SMCL_OP_CREATE_GFX_PIPE:
                case SMCL_OP_CREATE_GFX_PIPE_V2: {
                    (void)c.u64(); (void)c.u64(); (void)c.u64(); (void)c.u32();
                    uint32_t stc = c.u32();
                    for (uint32_t i = 0; i < stc; ++i) { (void)c.u32(); (void)c.u64(); (void)c.str(); skip_stage_extras(); }
                    uint32_t vbc = c.u32(); c.bytes(vbc * sizeof(VkVertexInputBindingDescription));
                    uint32_t vac = c.u32(); c.bytes(vac * sizeof(VkVertexInputAttributeDescription));
                    c.bytes(sizeof(VkPipelineInputAssemblyStateCreateInfo));
                    c.bytes(sizeof(VkPipelineRasterizationStateCreateInfo));
                    uint32_t hds = c.u32(); if (hds) c.bytes(sizeof(VkPipelineDepthStencilStateCreateInfo));
                    uint32_t cbc = c.u32(); c.bytes(cbc * sizeof(VkPipelineColorBlendAttachmentState));
                    c.bytes(16 + 8); // blendConstants + logicOpEnable + logicOp
                    uint32_t has_svp = c.u32(); if (has_svp) c.bytes(sizeof(VkViewport));
                    uint32_t has_ssc = c.u32(); if (has_ssc) c.bytes(sizeof(VkRect2D));
                    uint32_t dsc = c.u32(); c.bytes(dsc * sizeof(VkDynamicState));
                    uint32_t has_dr = c.u32();
                    if (has_dr) { uint32_t dc = c.u32(); c.bytes(dc * sizeof(VkFormat) + 8); }
                    if (op == SMCL_OP_CREATE_GFX_PIPE_V2) {
                        uint32_t em = c.u32();
                        if (em & (1u << 0)) c.bytes(sizeof(VkPipelineMultisampleStateCreateInfo) + 5);
                        if (em & (1u << 1)) (void)c.u32();
                        if (em & (1u << 2)) { uint32_t vc = c.u32(); c.bytes(vc * sizeof(VkVertexInputBindingDivisorDescriptionEXT)); }
                        if (em & (1u << 3)) (void)c.u32();
                        if (em & (1u << 4)) (void)c.u32();
                        if (em & (1u << 5)) (void)c.u32();
                        if (em & (1u << 6)) c.bytes(12);
                        if (em & (1u << 7)) c.bytes(16);
                        if (em & (1u << 8)) c.bytes(8);
                        if (em & (1u << 9)) c.bytes(16);
                        if (em & (1u << 10)) c.bytes(8);
                    }
                    break;
                }
                case SMCL_OP_CREATE_COMP_PIPE: {
                    (void)c.u64(); (void)c.u64(); (void)c.u64(); (void)c.str(); skip_stage_extras();
                    break;
                }
                case SMCL_OP_ALLOC_DS: (void)c.u64(); (void)c.u64(); break;
                case SMCL_OP_ALLOC_DS_V2: (void)c.u64(); (void)c.u64(); (void)c.u32(); break;
                case SMCL_OP_COPY_DS: { uint32_t cc = c.u32(); c.bytes((size_t)cc * 36u); st.copy_ds += cc; break; }
                case SMCL_OP_POOL_BLOB_REF: {
                    uint64_t mem = c.u64(), off = c.u64(); (void)c.u64(); uint64_t h0 = c.u64(), h1 = c.u64();
                    st.pool_refs++;
                    std::string pf = find_pool_file(pool_dir, h0, h1, "mem");
                    if (pf.empty()) st.pool_missing++;
                    else if (verify_mem) {
                        std::vector<uint8_t> blob;
                        if (zstd.read_file(pf, blob)) {
                            auto& dst = vmem[mem];
                            if (dst.size() < off + blob.size()) dst.resize((size_t)(off + blob.size()));
                            std::memcpy(dst.data() + off, blob.data(), blob.size());
                        } else st.pool_missing++;
                    }
                    break;
                }
                case SMCL_OP_BUF_DELTA:
                case SMCL_OP_BUF_DELTA_XOR: {
                    uint64_t mem = c.u64(), off = c.u64(); uint32_t slen = c.u32();
                    const uint8_t* ptr = c.bytes(slen);
                    st.buf_deltas++; st.buf_delta_bytes += slen;
                    if (verify_mem && ptr) {
                        auto& dst = vmem[mem];
                        if (dst.size() < off + slen) dst.resize((size_t)(off + slen));
                        if (op == SMCL_OP_BUF_DELTA_XOR) for (uint32_t k = 0; k < slen; ++k) dst[off + k] ^= ptr[k];
                        else std::memcpy(dst.data() + off, ptr, slen);
                    }
                    break;
                }
                case SMCL_OP_UPDATE_DS: {
                    uint32_t wc = c.u32();
                    for (uint32_t i = 0; i < wc; ++i) {
                        (void)c.u64(); (void)c.u32(); (void)c.u32(); uint32_t dc = c.u32(); (void)c.u32(); uint8_t kind = c.u8();
                        if (kind == 1) c.bytes(dc * 24);
                        else if (kind == 2) c.bytes(dc * 20);
                        else if (kind == 3 || kind == 4) c.bytes(dc * 8);
                    }
                    break;
                }
                case SMCL_OP_POOL_CHUNKS_REF: {
                    uint64_t mem = c.u64(), off = c.u64();
                    uint32_t ccnt = c.u32();
                    for (uint32_t ci = 0; ci < ccnt; ++ci) {
                        uint32_t clen = c.u32(); uint64_t h0 = c.u64(), h1 = c.u64();
                        st.pool_refs++;
                        std::string pf = find_pool_file(pool_dir, h0, h1, "chk");
                        if (pf.empty()) st.pool_missing++;
                        else if (verify_mem) {
                            std::vector<uint8_t> blob;
                            if (zstd.read_file(pf, blob)) {
                                auto& dst = vmem[mem];
                                if (dst.size() < off + blob.size()) dst.resize((size_t)(off + blob.size()));
                                std::memcpy(dst.data() + off, blob.data(), blob.size());
                            } else st.pool_missing++;
                        }
                        off += clen;
                    }
                    break;
                }
                case SMCL_OP_CREATE_QUERY_POOL: (void)c.u64(); c.bytes(16); break;
                case SMCL_OP_HOST_RESET_QPOOL: (void)c.u64(); c.bytes(8); break;
                case SMCL_OP_CREATE_AS: (void)c.u64(); c.bytes(4 + 24 + 4 + 8); break;
                case SMCL_OP_GET_AS_BDA: c.bytes(24); break;
                case SMCL_OP_CREATE_RT_PIPE: {
                    (void)c.u64(); (void)c.u32(); (void)c.u64(); (void)c.u32();
                    uint32_t stc = c.u32();
                    for (uint32_t i = 0; i < stc; ++i) { (void)c.u32(); (void)c.u64(); (void)c.str(); skip_stage_extras(); }
                    uint32_t grc = c.u32(); c.bytes((size_t)grc * 20u);
                    uint32_t dsc = c.u32(); c.bytes((size_t)dsc * sizeof(VkDynamicState));
                    break;
                }
                case SMCL_OP_RT_GROUP_HANDLES: {
                    (void)c.u64(); (void)c.u32(); uint32_t gc = c.u32(), hsz = c.u32();
                    c.bytes((size_t)gc * (size_t)hsz);
                    break;
                }
                case SMCL_OP_CREATE_MICROMAP: (void)c.u64(); c.bytes(4 + 24 + 4 + 8); break;
                case SMCL_OP_SUBMIT_CB_POOL: {
                    uint64_t h0 = c.u64(), h1 = c.u64(); (void)c.u32();
                    st.cb_submits++;
                    if (find_pool_file(pool_dir, h0, h1, "cb").empty()) st.pool_missing++;
                    break;
                }
                case SMCL_OP_CREATE_SEMAPHORE: c.bytes(17); break;
                case SMCL_OP_HOST_SIGNAL_SEM: c.bytes(16); break;
                case SMCL_OP_REGISTER_QUEUE: c.bytes(25); break;
                case SMCL_OP_SUBMIT_COMMIT: c.bytes(12); break;
            case SMCL_OP_HOST_WAIT_SYNC: c.bytes(21); break;
                case SMCL_OP_SUBMIT_MQ: {
                    (void)c.u8();
                    uint32_t wc = c.u32(); c.bytes((size_t)wc * 24u);
                    uint32_t cc = c.u32();
                    for (uint32_t i = 0; i < cc && c.ok; ++i) {
                        uint64_t h0 = c.u64(), h1 = c.u64(); (void)c.u32();
                        st.cb_submits++;
                        if (find_pool_file(pool_dir, h0, h1, "cb").empty()) st.pool_missing++;
                    }
                    uint32_t sc = c.u32(); c.bytes((size_t)sc * 24u);
                    break;
                }
                case SMCL_OP_SUBMIT_MQ_V2: {
                    c.bytes(18);
                    uint32_t wc = c.u32(); c.bytes((size_t)wc * 25u);
                    uint32_t cc = c.u32();
                    for (uint32_t i = 0; i < cc && c.ok; ++i) {
                        uint64_t h0 = c.u64(), h1 = c.u64(); (void)c.u32();
                        st.cb_submits++;
                        if (find_pool_file(pool_dir, h0, h1, "cb").empty()) st.pool_missing++;
                    }
                    uint32_t sc = c.u32(); c.bytes((size_t)sc * 25u);
                    break;
                }
                case SMCL_OP_BIND_SPARSE_MQ: {
                    st.sparse_binds++;
                    (void)c.u8();
                    uint32_t wc = c.u32(); c.bytes((size_t)wc * 16u);
                    uint32_t sc = c.u32(); c.bytes((size_t)sc * 16u);
                    uint32_t ic = c.u32();
                    for (uint32_t i = 0; i < ic && c.ok; ++i) {
                        uint32_t bbc = c.u32();
                        for (uint32_t j = 0; j < bbc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes((size_t)bc * 36u); }
                        uint32_t ioc = c.u32();
                        for (uint32_t j = 0; j < ioc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes((size_t)bc * 36u); }
                        uint32_t ibc = c.u32();
                        for (uint32_t j = 0; j < ibc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes((size_t)bc * (sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u)); }
                    }
                    break;
                }
                case SMCL_OP_PRESENT: c.bytes(20); st.presents++; break;
                case SMCL_OP_PRESENT_V2: c.bytes(40); st.presents++; break;
                case SMCL_OP_UPLOAD_BATCH: {
                    uint8_t flags = c.u8(); (void)c.u8(); (void)c.u8(); // flags, war_mask, pad
                    const bool is_xor = ((flags & SMCL_UPLOAD_FLAG_XOR) != 0u);
                    uint32_t mcnt = c.u32(); uint32_t tpay = c.u32();
                    if (!c.ok || mcnt > (c.len - c.off) / 12u) { c.ok = false; break; }
                    struct VSpan { uint64_t off; uint32_t len; };
                    struct VGrp { uint64_t mid; std::vector<VSpan> spans; };
                    std::vector<VGrp> grps(mcnt);
                    for (uint32_t m = 0; m < mcnt && c.ok; ++m) {
                        grps[m].mid = c.u64();
                        uint32_t scnt = c.u32();
                        grps[m].spans.resize(scnt);
                        st.buf_deltas += scnt;
                        for (uint32_t s = 0; s < scnt && c.ok; ++s) {
                            grps[m].spans[s].off = c.u64();
                            grps[m].spans[s].len = c.u32();
                        }
                    }
                    const uint8_t* ptr = c.bytes(tpay);
                    st.buf_delta_bytes += tpay;
                    if (verify_mem && ptr) {
                        uint64_t poff = 0;
                        for (const auto& g : grps) {
                            auto& dst = vmem[g.mid];
                            for (const auto& sp : g.spans) {
                                if (dst.size() < sp.off + sp.len) dst.resize((size_t)(sp.off + sp.len));
                                if (poff + sp.len <= tpay) {
                                    if (is_xor) {
                                        for (uint32_t k = 0; k < sp.len; ++k) dst[sp.off + k] ^= ptr[poff + k];
                                    } else {
                                        std::memcpy(dst.data() + sp.off, ptr + poff, sp.len);
                                    }
                                }
                                poff += sp.len;
                            }
                        }
                    }
                    break;
                }
                case SMCL_OP_FRAME_PIPELINE_HINT: c.bytes(8); break;
                case SMCL_OP_COPY_BUF: { (void)c.u64(); (void)c.u64(); uint32_t rc = c.u32(); c.bytes(rc * 24); st.copies++; break; }
                case SMCL_OP_COPY_BUF_TO_IMG: { (void)c.u64(); (void)c.u64(); uint32_t rc = c.u32(); c.bytes(rc * 20); st.copies++; break; }
                case SMCL_OP_BEGIN_RENDERING: c.bytes(12); st.rp_begins++; break;
                case SMCL_OP_END_RENDERING: break;
                case SMCL_OP_BIND_PIPE: c.bytes(9); break;
                case SMCL_OP_DRAW: case SMCL_OP_DRAW_IDX: c.bytes(20); st.draws++; break;
                case SMCL_OP_DRAW_IND: case SMCL_OP_DRAW_IDX_IND: c.bytes(36); st.draws++; break;
                case SMCL_OP_DISPATCH: c.bytes(12); st.dispatches++; break;
                case SMCL_OP_DISPATCH_IND: c.bytes(16); st.dispatches++; break;
                case SMCL_OP_REPEAT_RP_BLOCK: c.bytes(12); st.rp_repeats++; break;
                default: st.decode_errors++; c.ok = false; break;
            }
        }
        if (!c.ok) st.decode_errors++;
    };
    {
        std::string init_path = dir + "/init.smcl.zst";
        struct stat ist{};
        if (stat(init_path.c_str(), &ist) != 0) init_path = dir + "/init.smcl";
        std::vector<uint8_t> ipkt;
        if (stat(init_path.c_str(), &ist) == 0 && zstd.read_file(init_path, ipkt) && ipkt.size() >= 16) {
            Cursor ic{ipkt.data(), ipkt.size(), 0, true};
            uint64_t im = ic.u64(); uint32_t iv = ic.u32(); (void)ic.u32();
            if (im == 0x003230494C434D53ull && iv == 2u) verify_stream(ic, true);
            else st.decode_errors++;
        }
        for (const auto& icfn : init_chunk_files) {
            std::vector<uint8_t> cpkt;
            if (zstd.read_file(dir + "/" + icfn, cpkt) && cpkt.size() >= 16) {
                st.raw_bytes += cpkt.size();
                Cursor ic{cpkt.data(), cpkt.size(), 0, true};
                uint64_t im = ic.u64(); uint32_t iv = ic.u32(); (void)ic.u32();
                if (im == 0x003230494C434D53ull && iv == 2u) verify_stream(ic, true);
                else st.decode_errors++;
            } else {
                st.decode_errors++;
            }
        }
    }
    for (const auto& fn : frame_files) {
        std::vector<uint8_t> pkt;
        if (!zstd.read_file(dir + "/" + fn, pkt) || pkt.size() < 28) { st.decode_errors++; continue; }
        Cursor c{pkt.data(), pkt.size(), 0, true};
        uint64_t magic = c.u64(); (void)c.u64(); uint32_t is_gop = c.u32(); (void)c.u32(); (void)c.u32();
        if (magic != 0x0031304C434D53ull) { st.decode_errors++; continue; }
        st.frames++; if (is_gop) st.gops++; st.raw_bytes += pkt.size();
        verify_stream(c, false);
    }
    for (const auto& gfn : gop_files) {
        std::vector<uint8_t> gbuf;
        if (!zstd.read_file(dir + "/" + gfn, gbuf)) { st.decode_errors++; continue; }
        std::vector<SmGopFrameEntry> entries;
        if (!sm_decode_gop_pack_index(gbuf.data(), gbuf.size(), entries)) { st.decode_errors++; continue; }
        st.gops++;
        for (const auto& ge : entries) {
            if (max_frames > 0 && st.frames >= max_frames) break;
            if (ge.raw_len < 28u || static_cast<size_t>(ge.raw_off) + ge.raw_len > gbuf.size()) { st.decode_errors++; continue; }
            Cursor c{gbuf.data() + ge.raw_off, ge.raw_len, 0, true};
            uint64_t magic = c.u64(); (void)c.u64(); (void)c.u32(); (void)c.u32(); (void)c.u32();
            if (magic != 0x0031304C434D53ull) { st.decode_errors++; continue; }
            st.frames++; st.raw_bytes += ge.raw_len;
            verify_stream(c, false);
        }
    }
    printf("[smrast_replay] Dir: %s\n", dir.c_str());
    printf("  Frames: %llu (GOPs=%llu, Presents=%llu), Raw=%.2f MB, DecodeErrors=%llu\n",
           (unsigned long long)st.frames, (unsigned long long)st.gops, (unsigned long long)st.presents,
           (double)st.raw_bytes / (1024.0 * 1024.0), (unsigned long long)st.decode_errors);
    printf("  CB_Submits=%llu, Draws=%llu, Dispatches=%llu, RPs=%llu, RP_Repeats=%llu, BufDeltas=%llu (%.2f MB), Sparse=%llu, CopyDS=%llu, Destroys=%llu, PoolMissing=%llu\n",
           (unsigned long long)st.cb_submits, (unsigned long long)st.draws, (unsigned long long)st.dispatches,
           (unsigned long long)st.rp_begins, (unsigned long long)st.rp_repeats,
           (unsigned long long)st.buf_deltas, (double)st.buf_delta_bytes / (1024.0 * 1024.0),
           (unsigned long long)st.sparse_binds, (unsigned long long)st.copy_ds, (unsigned long long)st.destroys,
           (unsigned long long)st.pool_missing);
    return (st.decode_errors == 0 && st.pool_missing == 0) ? 0 : 2;
}
