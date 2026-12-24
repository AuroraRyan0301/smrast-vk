#include <algorithm>
#include "smrast_seccmd.h"
#include "smrast/replay/zstd_pool.h"

#include "smrast/trace/trace_scanner.h"
#include "smrast_calllog.h"
#include "smrast_trace_compiler.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace smrast::replay {

bool ZstdDec::init() {
    lib = dlopen("libzstd.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return false;
    decompress      = (PfnZstdDecompress)dlsym(lib, "ZSTD_decompress");
    create_dctx     = (PfnZstdCreateDCtx)dlsym(lib, "ZSTD_createDCtx");
    free_dctx       = (PfnZstdFreeDCtx)dlsym(lib, "ZSTD_freeDCtx");
    dctx_set_param  = (PfnZstdDCtxSetParam)dlsym(lib, "ZSTD_DCtx_setParameter");
    decompress_dctx   = (PfnZstdDecompressCtx)dlsym(lib, "ZSTD_decompressDCtx");
    decompress_stream = (PfnZstdDecompressStr)dlsym(lib, "ZSTD_decompressStream");
    content_size    = (PfnZstdContentSize)dlsym(lib, "ZSTD_getFrameContentSize");
    is_err          = (PfnZstdIsErr)dlsym(lib, "ZSTD_isError");
    return decompress && content_size && is_err;
}

bool ZstdDec::read_file(const std::string& path, std::vector<uint8_t>& out) const {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); return false; }
    const size_t sz = static_cast<size_t>(st.st_size);
    thread_local std::vector<uint8_t> raw;
    raw.resize(sz);
    size_t got = 0;
    while (got < sz) {
        ssize_t n = ::read(fd, raw.data() + got, sz - got);
        if (n < 0) { if (errno == EINTR) continue; ::close(fd); return false; }
        if (n == 0) { ::close(fd); return false; }
        got += static_cast<size_t>(n);
    }
    ::close(fd);
    bool is_zst = (raw.size() >= 4 && raw[0] == 0x28 && raw[1] == 0xB5 && raw[2] == 0x2F && raw[3] == 0xFD);
    if (!is_zst) { out.assign(raw.begin(), raw.end()); return true; }
    if (!decompress) return false;
    constexpr size_t kMaxDecompBytes = 4096ull * 1024ull * 1024ull;
    unsigned long long dsz = content_size(raw.data(), raw.size());
    if (dsz == (unsigned long long)-2 || (dsz != (unsigned long long)-1 && dsz > kMaxDecompBytes)) {
        return false;
    }
    if (dsz == (unsigned long long)-1) {
        if (!create_dctx || !decompress_stream) return false;
        struct TlsStrDCtx {
            void* ctx = nullptr;
            PfnZstdFreeDCtx fn = nullptr;
            ~TlsStrDCtx() { if (ctx && fn) fn(ctx); }
        };
        thread_local TlsStrDCtx tls;
        if (!tls.ctx) {
            tls.ctx = create_dctx();
            tls.fn = free_dctx;
            if (tls.ctx && dctx_set_param) (void)dctx_set_param(tls.ctx, kDWindowLogMax, 29);
        }
        if (!tls.ctx) return false;
        out.clear();
        size_t cap = std::max<size_t>(raw.size() * 4u, 256u * 1024u);
        if (cap > kMaxDecompBytes) cap = kMaxDecompBytes;
        out.resize(cap);
        ZstdInBuf inb{raw.data(), raw.size(), 0u};
        ZstdOutBuf outb{out.data(), out.size(), 0u};
        size_t ret = 0u;
        while (inb.pos < inb.size) {
            if (outb.pos == outb.size) {
                if (out.size() >= kMaxDecompBytes) return false;
                const size_t next_sz = std::min<size_t>(out.size() * 2u, kMaxDecompBytes);
                out.resize(next_sz);
                outb.dst = out.data();
                outb.size = out.size();
            }
            ret = decompress_stream(tls.ctx, &outb, &inb);
            if (is_err(ret)) return false;
        }
        if (ret != 0u) return false;
        out.resize(outb.pos);
        return true;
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

bool ZstdDec::decompress_buffer(const uint8_t* src, size_t src_len, std::vector<uint8_t>& out,
                                size_t max_bytes) const {
    if (!src || src_len == 0u) { out.clear(); return true; }
    if (!decompress || !content_size || !is_err) return false;
    const unsigned long long dsz = content_size(src, src_len);
    if (dsz == (unsigned long long)-1 || dsz == (unsigned long long)-2 || dsz > max_bytes) return false;
    out.resize(static_cast<size_t>(dsz));
    if (dsz == 0ull) return true;
    size_t res = 0u;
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
        res = tls.ctx ? decompress_dctx(tls.ctx, out.data(), out.size(), src, src_len)
                      : decompress(out.data(), out.size(), src, src_len);
    } else {
        res = decompress(out.data(), out.size(), src, src_len);
    }
    return !is_err(res) && res == out.size();
}

ZstdEnc::~ZstdEnc() {
    if (cctx && free_cctx) free_cctx(cctx);
    cctx = nullptr;
}

bool ZstdEnc::init(int comp_level, int nb_workers) {
    level = comp_level;
    workers = nb_workers;
    lib = dlopen("libzstd.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return false;
    compress       = (PfnZstdCompress)dlsym(lib, "ZSTD_compress");
    compress_bound = (PfnZstdCompressBound)dlsym(lib, "ZSTD_compressBound");
    create_cctx    = (PfnZstdCreateCCtx)dlsym(lib, "ZSTD_createCCtx");
    free_cctx      = (PfnZstdFreeCCtx)dlsym(lib, "ZSTD_freeCCtx");
    cctx_set_param = (PfnZstdCCtxSetParam)dlsym(lib, "ZSTD_CCtx_setParameter");
    compress2      = (PfnZstdCompress2)dlsym(lib, "ZSTD_compress2");
    is_err         = (PfnZstdIsErr)dlsym(lib, "ZSTD_isError");
    if (!compress || !compress_bound || !is_err) return false;
    if (create_cctx && compress2) {
        cctx = create_cctx();
        if (cctx && cctx_set_param) {
            (void)cctx_set_param(cctx, kCCompressionLevel, level);
            if (workers > 1) (void)cctx_set_param(cctx, kCNbWorkers, workers);
        }
    }
    return true;
}

bool ZstdEnc::compress_buffer(const uint8_t* src, size_t src_len, std::vector<uint8_t>& out) const {
    if (!compress || !compress_bound || !is_err) return false;
    const size_t bound = compress_bound(src_len);
    out.resize(bound);
    size_t res = 0u;
    if (cctx && compress2) {
        res = compress2(cctx, out.data(), out.size(), src, src_len);
    } else {
        res = compress(out.data(), out.size(), src, src_len, level);
    }
    if (is_err(res)) return false;
    out.resize(res);
    return true;
}

namespace {

struct PoolKey128 {
    uint64_t h0 = 0;
    uint64_t h1 = 0;
    bool operator==(const PoolKey128& o) const noexcept { return h0 == o.h0 && h1 == o.h1; }
};
struct PoolKey128Hash {
    size_t operator()(const PoolKey128& k) const noexcept {
        return static_cast<size_t>(k.h0 ^ (k.h1 * 0x9E3779B97F4A7C15ull));
    }
};

// Bit flags per (h0, h1) inside a single directory:
// bit 0: .cb.zst, bit 1: .cb, bit 2: .chk.zst, bit 3: .chk, bit 4: .mem.zst, bit 5: .mem, bit 6: .spv.zst, bit 7: .spv
struct PoolDirIndexEntry {
    bool valid = false;
    std::unordered_map<PoolKey128, uint8_t, PoolKey128Hash> files;
};

static inline bool parse_hex16(const char* s, uint64_t& out) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 16; ++i) {
        char ch = s[i];
        uint64_t d = 0;
        if (ch >= '0' && ch <= '9') d = (uint64_t)(ch - '0');
        else if (ch >= 'a' && ch <= 'f') d = (uint64_t)(ch - 'a' + 10);
        else if (ch >= 'A' && ch <= 'F') d = (uint64_t)(ch - 'A' + 10);
        else return false;
        v = (v << 4) | d;
    }
    out = v;
    return true;
}

static inline uint8_t ext_to_mask(const char* ext, bool zst) noexcept {
    if (!ext) return 0u;
    if (strcmp(ext, "cb") == 0)  return zst ? (1u << 0) : (1u << 1);
    if (strcmp(ext, "chk") == 0) return zst ? (1u << 2) : (1u << 3);
    if (strcmp(ext, "mem") == 0) return zst ? (1u << 4) : (1u << 5);
    if (strcmp(ext, "spv") == 0) return zst ? (1u << 6) : (1u << 7);
    return 0u;
}

static std::mutex g_pool_idx_mtx;
static std::unordered_map<std::string, std::shared_ptr<PoolDirIndexEntry>> g_pool_idx_map;

static std::shared_ptr<PoolDirIndexEntry> get_or_build_pool_index(const std::string& dir) {
    {
        std::lock_guard<std::mutex> lk(g_pool_idx_mtx);
        auto it = g_pool_idx_map.find(dir);
        if (it != g_pool_idx_map.end()) return it->second;
    }
    auto entry = std::make_shared<PoolDirIndexEntry>();
    DIR* dp = ::opendir(dir.c_str());
    if (dp) {
        entry->valid = true;
        entry->files.reserve(4096u);
        while (struct dirent* de = ::readdir(dp)) {
            const char* n = de->d_name;
            size_t len = strlen(n);
            if (len < 35u || n[32] != '.') continue;
            uint64_t h0 = 0, h1 = 0;
            if (!parse_hex16(n, h0) || !parse_hex16(n + 16, h1)) continue;
            const char* rest = n + 33;
            uint8_t bit = 0u;
            if (strcmp(rest, "cb.zst") == 0)       bit = (1u << 0);
            else if (strcmp(rest, "cb") == 0)      bit = (1u << 1);
            else if (strcmp(rest, "chk.zst") == 0) bit = (1u << 2);
            else if (strcmp(rest, "chk") == 0)     bit = (1u << 3);
            else if (strcmp(rest, "mem.zst") == 0) bit = (1u << 4);
            else if (strcmp(rest, "mem") == 0)     bit = (1u << 5);
            else if (strcmp(rest, "spv.zst") == 0) bit = (1u << 6);
            else if (strcmp(rest, "spv") == 0)     bit = (1u << 7);
            if (bit) entry->files[{h0, h1}] |= bit;
        }
        ::closedir(dp);
    }
    std::lock_guard<std::mutex> lk(g_pool_idx_mtx);
    auto& slot = g_pool_idx_map[dir];
    if (!slot) slot = entry;
    return slot;
}

} // namespace

void invalidate_pool_dir_index(const std::string& pool_dir) {
    std::lock_guard<std::mutex> lk(g_pool_idx_mtx);
    if (pool_dir.empty()) {
        g_pool_idx_map.clear();
    } else {
        g_pool_idx_map.erase(pool_dir);
        g_pool_idx_map.erase(pool_dir + "_compiled");
    }
}

std::string find_pool_file_exact(const std::string& pool_dir, uint64_t h0, uint64_t h1, const char* ext) {
    const uint8_t zbit = ext_to_mask(ext, true);
    const uint8_t rbit = ext_to_mask(ext, false);
    if (zbit || rbit) {
        auto idx = get_or_build_pool_index(pool_dir);
        if (!idx->valid) return {};
        auto it = idx->files.find({h0, h1});
        if (it == idx->files.end()) return {};
        char p[512];
        if (it->second & zbit) {
            snprintf(p, sizeof(p), "%s/%016llx%016llx.%s.zst", pool_dir.c_str(), (unsigned long long)h0, (unsigned long long)h1, ext);
            return p;
        }
        if (it->second & rbit) {
            snprintf(p, sizeof(p), "%s/%016llx%016llx.%s", pool_dir.c_str(), (unsigned long long)h0, (unsigned long long)h1, ext);
            return p;
        }
        return {};
    }
    char p[512];
    snprintf(p, sizeof(p), "%s/%016llx%016llx.%s.zst", pool_dir.c_str(), (unsigned long long)h0, (unsigned long long)h1, ext);
    struct stat st{};
    if (stat(p, &st) == 0) return p;
    snprintf(p, sizeof(p), "%s/%016llx%016llx.%s", pool_dir.c_str(), (unsigned long long)h0, (unsigned long long)h1, ext);
    if (stat(p, &st) == 0) return p;
    return {};
}

std::string find_pool_file(const std::string& pool_dir, uint64_t h0, uint64_t h1, const char* ext) {
    if (ext && strcmp(ext, "cb") == 0) {
        std::string cp = find_pool_file_exact(pool_dir + "_compiled", h0, h1, ext);
        if (!cp.empty()) return cp;
    }
    std::string p = find_pool_file_exact(pool_dir, h0, h1, ext);
    if (!p.empty()) return p;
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

std::shared_ptr<const std::vector<uint8_t>> SharedBlobCache::get(uint64_t key) const {
    std::lock_guard<std::mutex> lk(mtx);
    auto it = map.find(key);
    return (it != map.end()) ? it->second : nullptr;
}

void SharedBlobCache::insert_prebuilt(uint64_t h0, uint64_t h1, std::shared_ptr<const std::vector<uint8_t>> blob) {
    if (!blob) return;
    const uint64_t ck = pool_cache_key(h0, h1);
    const size_t sz = blob->size();
    std::lock_guard<std::mutex> lk(mtx);
    if (map.find(ck) != map.end()) return;
    map.emplace(ck, std::move(blob));
    order.push_back(ck);
    cur_bytes += sz;
    while (cur_bytes > max_bytes && order.size() > 1u) {
        uint64_t old_k = order.front();
        order.pop_front();
        auto oit = map.find(old_k);
        if (oit != map.end()) {
            cur_bytes -= oit->second->size();
            map.erase(oit);
        }
    }
}

std::shared_ptr<const std::vector<uint8_t>> SharedBlobCache::get_or_load(const std::string& pool_dir, const ZstdDec& zstd,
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

static void scan_stream_pool_refs_impl(const uint8_t* data, size_t len, size_t start_off,
                                       std::vector<PrefetchRef>* out, size_t* out_last_submit_off) {
    if (out_last_submit_off) *out_last_submit_off = 0u;
    if (len <= start_off) return;
    smrast::trace::CheckedCursor c{data, len, start_off, true};
    auto skip_stage_extras = [&]() {
        uint8_t em = c.u8();
        if (em & 1u) { (void)c.u64(); (void)c.u64(); }
        if (em & 2u) (void)c.u32();
        if (em & 4u) (void)c.u32();
        if (c.u8()) {
            uint32_t ec = c.u32(); c.skip_array(ec, sizeof(VkSpecializationMapEntry));
            uint32_t dsz = c.u32(); c.skip(dsz);
        }
    };
    while (c.ok && c.off < c.len) {
        uint8_t op = c.u8();
        switch (op) {
            case SMCL_OP_ALLOC_MEM: c.skip(24); break;
            case SMCL_OP_ALLOC_MEM_V2: c.skip(52); break;
            case SMCL_OP_FREE_MEM: c.skip(8); break;
            case SMCL_OP_DESTROY_OBJ: c.skip(9); break;
            case SMCL_OP_CREATE_BUFFER: c.skip(24); break;
            case SMCL_OP_CREATE_BUFFER_V2: c.skip(36); break;
            case SMCL_OP_QUEUE_BIND_SPARSE: {
                uint32_t ic = c.u32();
                for (uint32_t i = 0; i < ic && c.ok; ++i) {
                    uint32_t bbc = c.u32();
                    for (uint32_t j = 0; j < bbc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, 36u); }
                    uint32_t ioc = c.u32();
                    for (uint32_t j = 0; j < ioc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, 36u); }
                    uint32_t ibc = c.u32();
                    for (uint32_t j = 0; j < ibc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u); }
                }
                break;
            }
            case SMCL_OP_BIND_BUF_MEM:
            case SMCL_OP_GET_BDA:
            case SMCL_OP_BIND_IMG_MEM: c.skip(24); break;
            case SMCL_OP_CREATE_IMAGE: c.skip(8 + 44); break;
            case SMCL_OP_CREATE_IMAGE_V2: { c.skip(8 + 44); uint32_t vfc = c.u32(); c.skip_array(vfc, sizeof(VkFormat)); break; }
            case SMCL_OP_CREATE_SWAPCHAIN_IMG: c.skip(20); break;
            case SMCL_OP_CREATE_IMG_VIEW: c.skip(16 + 32); break;
            case SMCL_OP_CREATE_IMG_VIEW_V2: {
                c.skip(16 + 32);
                uint8_t em = c.u8();
                if (em & 1u) c.skip(4);
                if (em & 2u) c.skip(4);
                if (em & 4u) c.skip(8);
                break;
            }
            case SMCL_OP_CREATE_BUF_VIEW: c.skip(36); break;
            case SMCL_OP_CREATE_BUF_VIEW_V2: c.skip(44); break;
            case SMCL_OP_CREATE_SAMPLER: c.skip(8 + sizeof(VkSamplerCreateInfo)); break;
            case SMCL_OP_CREATE_SAMPLER_V2: {
                c.skip(8 + sizeof(VkSamplerCreateInfo));
                uint8_t em = c.u8();
                if (em & 1u) c.skip(sizeof(VkClearColorValue) + 4);
                if (em & 2u) c.skip(4);
                break;
            }
            case SMCL_OP_SHADER_MODULE: c.skip(28); break;
            case SMCL_OP_CREATE_DSL: { c.skip(12); uint32_t cnt = c.u32(); c.skip_array(cnt, 16u); break; }
            case SMCL_OP_CREATE_DSL_V2: {
                c.skip(12); uint32_t cnt = c.u32();
                for (uint32_t i = 0; i < cnt && c.ok; ++i) {
                    (void)c.u32(); (void)c.u32(); uint32_t dc = c.u32(); (void)c.u32();
                    if (c.u8()) c.skip_array(dc, 8u);
                }
                uint32_t bfc = c.u32(); c.skip_array(bfc, 4u);
                uint32_t mlc = c.u32();
                for (uint32_t i = 0; i < mlc && c.ok; ++i) { uint32_t tc = c.u32(); c.skip_array(tc, 4u); }
                break;
            }
            case SMCL_OP_CREATE_PIPE_LAYOUT: {
                c.skip(8); uint32_t sc = c.u32(); c.skip_array(sc, 8u);
                uint32_t pc = c.u32(); c.skip_array(pc, sizeof(VkPushConstantRange));
                break;
            }
            case SMCL_OP_CREATE_RENDER_PASS:
            case SMCL_OP_CREATE_RENDER_PASS_V2: {
                const bool is_v2 = (op == SMCL_OP_CREATE_RENDER_PASS_V2);
                c.skip(8); uint32_t ac = c.u32(); c.skip_array(ac, sizeof(VkAttachmentDescription));
                uint32_t sc = c.u32();
                for (uint32_t s = 0; s < sc && c.ok; ++s) {
                    uint32_t cc = c.u32(); c.skip_array(cc, sizeof(VkAttachmentReference));
                    if (is_v2 && c.u32()) c.skip_array(cc, sizeof(VkAttachmentReference));
                    if (c.u32()) c.skip(sizeof(VkAttachmentReference));
                    uint32_t ic = c.u32(); c.skip_array(ic, sizeof(VkAttachmentReference));
                }
                if (is_v2) {
                    uint32_t dc = c.u32(); c.skip_array(dc, sizeof(VkSubpassDependency));
                }
                break;
            }
            case SMCL_OP_CREATE_FRAMEBUFFER: { c.skip(28); uint32_t ac = c.u32(); c.skip_array(ac, 8u); break; }
            case SMCL_OP_CREATE_GFX_PIPE:
            case SMCL_OP_CREATE_GFX_PIPE_V2: {
                c.skip(28);
                uint32_t stc = c.u32();
                for (uint32_t i = 0; i < stc && c.ok; ++i) { c.skip(12); (void)c.str(); skip_stage_extras(); }
                uint32_t vbc = c.u32(); c.skip_array(vbc, sizeof(VkVertexInputBindingDescription));
                uint32_t vac = c.u32(); c.skip_array(vac, sizeof(VkVertexInputAttributeDescription));
                c.skip(sizeof(VkPipelineInputAssemblyStateCreateInfo) + sizeof(VkPipelineRasterizationStateCreateInfo));
                if (c.u32()) c.skip(sizeof(VkPipelineDepthStencilStateCreateInfo));
                uint32_t cbc = c.u32(); c.skip_array(cbc, sizeof(VkPipelineColorBlendAttachmentState)); c.skip(24u);
                if (c.u32()) c.skip(sizeof(VkViewport));
                if (c.u32()) c.skip(sizeof(VkRect2D));
                uint32_t dsc = c.u32(); c.skip_array(dsc, sizeof(VkDynamicState));
                if (c.u32()) { uint32_t dc = c.u32(); c.skip_array(dc, sizeof(VkFormat)); c.skip(8u); }
                if (op == SMCL_OP_CREATE_GFX_PIPE_V2) {
                    uint32_t em = c.u32();
                    if (em & (1u << 0)) c.skip(sizeof(VkPipelineMultisampleStateCreateInfo) + 5);
                    if (em & (1u << 1)) c.skip(4);
                    if (em & (1u << 2)) { uint32_t vc = c.u32(); c.skip_array(vc, sizeof(VkVertexInputBindingDivisorDescriptionEXT)); }
                    if (em & (1u << 3)) c.skip(4);
                    if (em & (1u << 4)) c.skip(4);
                    if (em & (1u << 5)) c.skip(4);
                    if (em & (1u << 6)) c.skip(12);
                    if (em & (1u << 7)) c.skip(16);
                    if (em & (1u << 8)) c.skip(8);
                    if (em & (1u << 9)) c.skip(16);
                    if (em & (1u << 10)) c.skip(8);
                }
                break;
            }
            case SMCL_OP_CREATE_COMP_PIPE: { c.skip(24); (void)c.str(); skip_stage_extras(); break; }
            case SMCL_OP_ALLOC_DS: c.skip(16); break;
            case SMCL_OP_ALLOC_DS_V2: c.skip(20); break;
            case SMCL_OP_COPY_DS: { uint32_t cc = c.u32(); c.skip_array(cc, 36u); break; }
            case SMCL_OP_POOL_BLOB_REF: {
                c.skip(24); uint64_t h0 = c.u64(), h1 = c.u64();
                if (c.ok) if (out) out->push_back({h0, h1, "mem"});
                break;
            }
            case SMCL_OP_POOL_CHUNKS_REF: {
                c.skip(16); uint32_t ccnt = c.u32();
                for (uint32_t ci = 0; ci < ccnt && c.ok; ++ci) {
                    (void)c.u32(); uint64_t h0 = c.u64(), h1 = c.u64();
                    if (c.ok) if (out) out->push_back({h0, h1, "chk"});
                }
                break;
            }
            case SMCL_OP_BUF_DELTA:
            case SMCL_OP_BUF_DELTA_XOR: { c.skip(16); uint32_t sl = c.u32(); c.skip(sl); break; }
            case SMCL_OP_UPDATE_DS: {
                uint32_t wc = c.u32();
                for (uint32_t i = 0; i < wc && c.ok; ++i) {
                    c.skip(16); uint32_t dc = c.u32(); c.skip(4); uint8_t kind = c.u8();
                    if (kind == 1) c.skip_array(dc, 24u);
                    else if (kind == 2) c.skip_array(dc, 20u);
                    else if (kind == 3 || kind == 4) c.skip_array(dc, 8u);
                }
                break;
            }
            case SMCL_OP_CREATE_QUERY_POOL: c.skip(24); break;
            case SMCL_OP_HOST_RESET_QPOOL: c.skip(16); break;
            case SMCL_OP_CREATE_AS: c.skip(48); break;
            case SMCL_OP_GET_AS_BDA: c.skip(24); break;
            case SMCL_OP_CREATE_RT_PIPE:
            case SMCL_OP_CREATE_RT_PIPE_V2: {
                c.skip(24); uint32_t stc = c.u32();
                for (uint32_t i = 0; i < stc && c.ok; ++i) { c.skip(12); (void)c.str(); skip_stage_extras(); }
                uint32_t grc = c.u32(); c.skip_array(grc, 20u);
                uint32_t dsc = c.u32(); c.skip_array(dsc, sizeof(VkDynamicState));
                if (op == SMCL_OP_CREATE_RT_PIPE_V2) {
                    if (c.u8()) c.skip(8);
                    uint32_t lc = c.u32(); c.skip_array(lc, 8u);
                }
                break;
            }
            case SMCL_OP_RT_GROUP_HANDLES: { c.skip(12); uint32_t gc = c.u32(), hsz = c.u32(); c.skip_array(gc, hsz); break; }
            case SMCL_OP_CREATE_MICROMAP: c.skip(48); break;
            case SMCL_OP_SUBMIT_CB_INLINE: {
                uint32_t rlen = c.u32(); c.skip(rlen);
                if (c.ok && out_last_submit_off) *out_last_submit_off = c.off;
                break;
            }
            case SMCL_OP_SUBMIT_CB_POOL: {
                uint64_t h0 = c.u64(), h1 = c.u64(); (void)c.u32();
                if (c.ok) {
                    if (out) out->push_back({h0, h1, "cb"});
                    if (out_last_submit_off) *out_last_submit_off = c.off;
                }
                break;
            }
            case SMCL_OP_CREATE_SEMAPHORE: c.skip(17); break;
            case SMCL_OP_HOST_SIGNAL_SEM: c.skip(16); break;
            case SMCL_OP_REGISTER_QUEUE: c.skip(25); break;
            case SMCL_OP_SUBMIT_COMMIT: c.skip(12); if (c.ok && out_last_submit_off) *out_last_submit_off = c.off; break;
            case SMCL_OP_HOST_WAIT_SYNC: c.skip(21); break;
            case SMCL_OP_ACQUIRE_SYNC: c.skip(32); break;
            case SMCL_OP_PRESENT_SYNC: { c.skip(24); uint32_t wc = c.u32(); c.skip_array(wc, 8u); break; }
            case SMCL_OP_SUBMIT_MQ: {
                (void)c.u8();
                uint32_t wc = c.u32(); c.skip_array(wc, 24u);
                uint32_t cc = c.u32();
                for (uint32_t i = 0; i < cc && c.ok; ++i) {
                    uint64_t h0 = c.u64(), h1 = c.u64(); (void)c.u32();
                    if (c.ok) if (out) out->push_back({h0, h1, "cb"});
                }
                uint32_t sc = c.u32(); c.skip_array(sc, 24u);
                if (c.ok && out_last_submit_off) *out_last_submit_off = c.off;
                break;
            }
            case SMCL_OP_SUBMIT_MQ_V2: {
                c.skip(18);
                uint32_t wc = c.u32(); c.skip_array(wc, 25u);
                uint32_t cc = c.u32();
                for (uint32_t i = 0; i < cc && c.ok; ++i) {
                    uint64_t h0 = c.u64(), h1 = c.u64(); (void)c.u32();
                    if (c.ok) if (out) out->push_back({h0, h1, "cb"});
                }
                uint32_t sc = c.u32(); c.skip_array(sc, 25u);
                if (c.ok && out_last_submit_off) *out_last_submit_off = c.off;
                break;
            }
            case SMCL_OP_BIND_SPARSE_MQ: {
                (void)c.u8();
                uint32_t wc = c.u32(); c.skip_array(wc, 16u);
                uint32_t sc = c.u32(); c.skip_array(sc, 16u);
                uint32_t ic = c.u32();
                for (uint32_t i = 0; i < ic && c.ok; ++i) {
                    uint32_t bbc = c.u32();
                    for (uint32_t j = 0; j < bbc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, 36u); }
                    uint32_t ioc = c.u32();
                    for (uint32_t j = 0; j < ioc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, 36u); }
                    uint32_t ibc = c.u32();
                    for (uint32_t j = 0; j < ibc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u); }
                }
                break;
            }
            case SMCL_OP_PRESENT: c.skip(20); break;
            case SMCL_OP_PRESENT_V2: c.skip(40); break;
            case SMCL_OP_UPLOAD_BATCH: {
                c.skip(3);
                uint32_t mcnt = c.u32(); uint32_t tpay = c.u32();
                if (mcnt > c.remaining() / 12u) { c.ok = false; return; }
                for (uint32_t m = 0; m < mcnt && c.ok; ++m) {
                    (void)c.u64(); uint32_t scnt = c.u32(); c.skip_array(scnt, 12u);
                }
                c.skip(tpay);
                break;
            }
            case SMCL_OP_FRAME_PIPELINE_HINT: c.skip(8); break;
            case SMCL_OP_COPY_BUF: { c.skip(16); uint32_t rc = c.u32(); c.skip_array(rc, 24u); break; }
            case SMCL_OP_COPY_BUF_TO_IMG: { c.skip(16); uint32_t rc = c.u32(); c.skip_array(rc, 20u); break; }
            case SMCL_OP_BEGIN_RENDERING: c.skip(12); break;
            case SMCL_OP_END_RENDERING: break;
            case SMCL_OP_BIND_PIPE: c.skip(9); break;
            case SMCL_OP_DRAW: case SMCL_OP_DRAW_IDX: c.skip(20); break;
            case SMCL_OP_DRAW_IND: case SMCL_OP_DRAW_IDX_IND: c.skip(36); break;
            case SMCL_OP_DISPATCH: c.skip(12); break;
            case SMCL_OP_DISPATCH_IND: c.skip(16); break;
            case SMCL_OP_REPEAT_RP_BLOCK: c.skip(12); break;
            default: return;
        }
    }
}

bool skip_smcl_op_payload(uint8_t op, const uint8_t* data, size_t len, size_t& off) {
    smrast::trace::CheckedCursor c{data, len, off, true};
    auto skip_stage_extras = [&]() {
        uint8_t em = c.u8();
        if (em & 1u) { (void)c.u64(); (void)c.u64(); }
        if (em & 2u) (void)c.u32();
        if (em & 4u) (void)c.u32();
        if (c.u8()) {
            uint32_t ec = c.u32(); c.skip_array(ec, sizeof(VkSpecializationMapEntry));
            uint32_t dsz = c.u32(); c.skip(dsz);
        }
    };
    switch (op) {
        case SMCL_OP_ALLOC_MEM: c.skip(24); break;
        case SMCL_OP_ALLOC_MEM_V2: c.skip(52); break;
        case SMCL_OP_FREE_MEM: c.skip(8); break;
        case SMCL_OP_DESTROY_OBJ: c.skip(9); break;
        case SMCL_OP_CREATE_BUFFER: c.skip(24); break;
        case SMCL_OP_CREATE_BUFFER_V2: c.skip(36); break;
        case SMCL_OP_QUEUE_BIND_SPARSE: {
            uint32_t ic = c.u32();
            for (uint32_t i = 0; i < ic && c.ok; ++i) {
                uint32_t bbc = c.u32();
                for (uint32_t j = 0; j < bbc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, 36u); }
                uint32_t ioc = c.u32();
                for (uint32_t j = 0; j < ioc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, 36u); }
                uint32_t ibc = c.u32();
                for (uint32_t j = 0; j < ibc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u); }
            }
            break;
        }
        case SMCL_OP_BIND_BUF_MEM:
        case SMCL_OP_GET_BDA:
        case SMCL_OP_BIND_IMG_MEM: c.skip(24); break;
        case SMCL_OP_CREATE_IMAGE: c.skip(8 + 44); break;
        case SMCL_OP_CREATE_IMAGE_V2: { c.skip(8 + 44); uint32_t vfc = c.u32(); c.skip_array(vfc, sizeof(VkFormat)); break; }
        case SMCL_OP_CREATE_SWAPCHAIN_IMG: c.skip(20); break;
        case SMCL_OP_CREATE_IMG_VIEW: c.skip(16 + 32); break;
        case SMCL_OP_CREATE_IMG_VIEW_V2: {
            c.skip(16 + 32);
            uint8_t em = c.u8();
            if (em & 1u) c.skip(4);
            if (em & 2u) c.skip(4);
            if (em & 4u) c.skip(8);
            break;
        }
        case SMCL_OP_CREATE_BUF_VIEW: c.skip(36); break;
        case SMCL_OP_CREATE_BUF_VIEW_V2: c.skip(44); break;
        case SMCL_OP_CREATE_SAMPLER: c.skip(8 + sizeof(VkSamplerCreateInfo)); break;
        case SMCL_OP_CREATE_SAMPLER_V2: {
            c.skip(8 + sizeof(VkSamplerCreateInfo));
            uint8_t em = c.u8();
            if (em & 1u) c.skip(sizeof(VkClearColorValue) + 4);
            if (em & 2u) c.skip(4);
            break;
        }
        case SMCL_OP_SHADER_MODULE: c.skip(28); break;
        case SMCL_OP_CREATE_DSL: { c.skip(12); uint32_t cnt = c.u32(); c.skip_array(cnt, 16u); break; }
        case SMCL_OP_CREATE_DSL_V2: {
            c.skip(12); uint32_t cnt = c.u32();
            for (uint32_t i = 0; i < cnt && c.ok; ++i) {
                (void)c.u32(); (void)c.u32(); uint32_t dc = c.u32(); (void)c.u32();
                if (c.u8()) c.skip_array(dc, 8u);
            }
            uint32_t bfc = c.u32(); c.skip_array(bfc, 4u);
            uint32_t mlc = c.u32();
            for (uint32_t i = 0; i < mlc && c.ok; ++i) { uint32_t tc = c.u32(); c.skip_array(tc, 4u); }
            break;
        }
        case SMCL_OP_CREATE_PIPE_LAYOUT: {
            c.skip(8); uint32_t sc = c.u32(); c.skip_array(sc, 8u);
            uint32_t pc = c.u32(); c.skip_array(pc, sizeof(VkPushConstantRange));
            break;
        }
        case SMCL_OP_CREATE_RENDER_PASS:
        case SMCL_OP_CREATE_RENDER_PASS_V2: {
            const bool is_v2 = (op == SMCL_OP_CREATE_RENDER_PASS_V2);
            c.skip(8); uint32_t ac = c.u32(); c.skip_array(ac, sizeof(VkAttachmentDescription));
            uint32_t sc = c.u32();
            for (uint32_t s = 0; s < sc && c.ok; ++s) {
                uint32_t cc = c.u32(); c.skip_array(cc, sizeof(VkAttachmentReference));
                if (is_v2 && c.u32()) c.skip_array(cc, sizeof(VkAttachmentReference));
                if (c.u32()) c.skip(sizeof(VkAttachmentReference));
                uint32_t ic = c.u32(); c.skip_array(ic, sizeof(VkAttachmentReference));
            }
            if (is_v2) {
                uint32_t dc = c.u32(); c.skip_array(dc, sizeof(VkSubpassDependency));
            }
            break;
        }
        case SMCL_OP_CREATE_FRAMEBUFFER: { c.skip(28); uint32_t ac = c.u32(); c.skip_array(ac, 8u); break; }
        case SMCL_OP_CREATE_GFX_PIPE:
        case SMCL_OP_CREATE_GFX_PIPE_V2: {
            c.skip(28);
            uint32_t stc = c.u32();
            for (uint32_t i = 0; i < stc && c.ok; ++i) { c.skip(12); (void)c.str(); skip_stage_extras(); }
            uint32_t vbc = c.u32(); c.skip_array(vbc, sizeof(VkVertexInputBindingDescription));
            uint32_t vac = c.u32(); c.skip_array(vac, sizeof(VkVertexInputAttributeDescription));
            c.skip(sizeof(VkPipelineInputAssemblyStateCreateInfo) + sizeof(VkPipelineRasterizationStateCreateInfo));
            if (c.u32()) c.skip(sizeof(VkPipelineDepthStencilStateCreateInfo));
            uint32_t cbc = c.u32(); c.skip_array(cbc, sizeof(VkPipelineColorBlendAttachmentState)); c.skip(24u);
            if (c.u32()) c.skip(sizeof(VkViewport));
            if (c.u32()) c.skip(sizeof(VkRect2D));
            uint32_t dsc = c.u32(); c.skip_array(dsc, sizeof(VkDynamicState));
            if (c.u32()) { uint32_t dc = c.u32(); c.skip_array(dc, sizeof(VkFormat)); c.skip(8u); }
            if (op == SMCL_OP_CREATE_GFX_PIPE_V2) {
                uint32_t em = c.u32();
                if (em & (1u << 0)) c.skip(sizeof(VkPipelineMultisampleStateCreateInfo) + 5);
                if (em & (1u << 1)) c.skip(4);
                if (em & (1u << 2)) { uint32_t vc = c.u32(); c.skip_array(vc, sizeof(VkVertexInputBindingDivisorDescriptionEXT)); }
                if (em & (1u << 3)) c.skip(4);
                if (em & (1u << 4)) c.skip(4);
                if (em & (1u << 5)) c.skip(4);
                if (em & (1u << 6)) c.skip(12);
                if (em & (1u << 7)) c.skip(16);
                if (em & (1u << 8)) c.skip(8);
                if (em & (1u << 9)) c.skip(16);
                if (em & (1u << 10)) c.skip(8);
            }
            break;
        }
        case SMCL_OP_CREATE_COMP_PIPE: { c.skip(24); (void)c.str(); skip_stage_extras(); break; }
        case SMCL_OP_ALLOC_DS: c.skip(16); break;
        case SMCL_OP_ALLOC_DS_V2: c.skip(20); break;
        case SMCL_OP_UPDATE_DS: {
            uint32_t wc = c.u32();
            for (uint32_t i = 0; i < wc && c.ok; ++i) {
                c.skip(16); uint32_t dc = c.u32(); c.skip(4); uint8_t kind = c.u8();
                if (kind == 1) c.skip_array(dc, 24u);
                else if (kind == 2) c.skip_array(dc, 20u);
                else if (kind == 3 || kind == 4) c.skip_array(dc, 8u);
            }
            break;
        }
        case SMCL_OP_COPY_DS: { uint32_t cc = c.u32(); c.skip_array(cc, 36u); break; }
        case SMCL_OP_BUF_DELTA:
        case SMCL_OP_BUF_DELTA_XOR: { c.skip(16); uint32_t sl = c.u32(); c.skip(sl); break; }
        case SMCL_OP_POOL_BLOB_REF: c.skip(40); break;
        case SMCL_OP_POOL_CHUNKS_REF: { c.skip(16); uint32_t cc = c.u32(); c.skip_array(cc, 20u); break; }
        case SMCL_OP_CREATE_QUERY_POOL: c.skip(24); break;
        case SMCL_OP_HOST_RESET_QPOOL: c.skip(16); break;
        case SMCL_OP_CREATE_AS: c.skip(48); break;
        case SMCL_OP_GET_AS_BDA: c.skip(24); break;
        case SMCL_OP_CREATE_RT_PIPE:
        case SMCL_OP_CREATE_RT_PIPE_V2: {
            c.skip(24);
            uint32_t stc = c.u32();
            for (uint32_t i = 0; i < stc && c.ok; ++i) { c.skip(12); (void)c.str(); skip_stage_extras(); }
            uint32_t grc = c.u32(); c.skip_array(grc, 20u);
            uint32_t dsc = c.u32(); c.skip_array(dsc, sizeof(VkDynamicState));
            if (op == SMCL_OP_CREATE_RT_PIPE_V2) {
                if (c.u8()) c.skip(8);
                uint32_t lc = c.u32(); c.skip_array(lc, 8u);
            }
            break;
        }
        case SMCL_OP_RT_GROUP_HANDLES: { c.skip(12); uint32_t gc = c.u32(), hsz = c.u32(); c.skip_array(gc, hsz); break; }
        case SMCL_OP_CREATE_MICROMAP: c.skip(48); break;
        case SMCL_OP_CREATE_SEMAPHORE: c.skip(17); break;
        case SMCL_OP_HOST_SIGNAL_SEM: c.skip(16); break;
        case SMCL_OP_SUBMIT_CB_INLINE: { uint32_t rlen = c.u32(); c.skip(rlen); break; }
        case SMCL_OP_SUBMIT_CB_POOL: c.skip(20); break;
        case SMCL_OP_REGISTER_QUEUE: c.skip(25); break;
        case SMCL_OP_SUBMIT_COMMIT: c.skip(12); break;
        case SMCL_OP_HOST_WAIT_SYNC: c.skip(21); break;
        case SMCL_OP_ACQUIRE_SYNC: c.skip(32); break;
        case SMCL_OP_PRESENT_SYNC: { c.skip(24); uint32_t wc = c.u32(); c.skip_array(wc, 8u); break; }
        case SMCL_OP_SUBMIT_MQ: {
            (void)c.u8();
            uint32_t wc = c.u32(); c.skip_array(wc, 24u);
            uint32_t cc = c.u32(); c.skip_array(cc, 20u);
            uint32_t sc = c.u32(); c.skip_array(sc, 24u);
            break;
        }
        case SMCL_OP_SUBMIT_MQ_V2: {
            c.skip(18);
            uint32_t wc = c.u32(); c.skip_array(wc, 25u);
            uint32_t cc = c.u32(); c.skip_array(cc, 20u);
            uint32_t sc = c.u32(); c.skip_array(sc, 25u);
            break;
        }
        case SMCL_OP_BIND_SPARSE_MQ: {
            (void)c.u8();
            uint32_t wc = c.u32(); c.skip_array(wc, 16u);
            uint32_t sc = c.u32(); c.skip_array(sc, 16u);
            uint32_t ic = c.u32();
            for (uint32_t i = 0; i < ic && c.ok; ++i) {
                uint32_t bbc = c.u32();
                for (uint32_t j = 0; j < bbc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, 36u); }
                uint32_t ioc = c.u32();
                for (uint32_t j = 0; j < ioc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, 36u); }
                uint32_t ibc = c.u32();
                for (uint32_t j = 0; j < ibc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.skip_array(bc, sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u); }
            }
            break;
        }
        case SMCL_OP_PRESENT: c.skip(20); break;
        case SMCL_OP_PRESENT_V2: c.skip(40); break;
        case SMCL_OP_UPLOAD_BATCH: {
            c.skip(3); uint32_t mcnt = c.u32(); uint32_t tpay = c.u32();
            for (uint32_t m = 0; m < mcnt && c.ok; ++m) { c.skip(8); uint32_t scnt = c.u32(); c.skip_array(scnt, 12u); }
            c.skip(tpay);
            break;
        }
        case SMCL_OP_FRAME_PIPELINE_HINT: c.skip(8); break;
        case SMCL_OP_COPY_BUF: { c.skip(16); uint32_t rc = c.u32(); c.skip_array(rc, 24u); break; }
        case SMCL_OP_COPY_BUF_TO_IMG: { c.skip(16); uint32_t rc = c.u32(); c.skip_array(rc, 20u); break; }
        case SMCL_OP_BEGIN_RENDERING: c.skip(12); break;
        case SMCL_OP_END_RENDERING: break;
        case SMCL_OP_BIND_PIPE: c.skip(9); break;
        case SMCL_OP_DRAW: case SMCL_OP_DRAW_IDX: c.skip(20); break;
        case SMCL_OP_DRAW_IND: case SMCL_OP_DRAW_IDX_IND: c.skip(36); break;
        case SMCL_OP_DISPATCH: c.skip(12); break;
        case SMCL_OP_DISPATCH_IND: c.skip(16); break;
        case SMCL_OP_REPEAT_RP_BLOCK: c.skip(12); break;
        default: c.ok = false; return false;
    }
    if (c.ok) off = c.off;
    return c.ok;
}

void scan_stream_pool_refs(const uint8_t* data, size_t len, size_t start_off, std::vector<PrefetchRef>& out,
                           size_t* out_last_submit_off) {
    scan_stream_pool_refs_impl(data, len, start_off, &out, out_last_submit_off);
}

void scan_frame_pool_refs(const uint8_t* data, size_t len, std::vector<PrefetchRef>& out,
                          size_t* out_last_submit_off) {
    scan_stream_pool_refs_impl(data, len, 28u, &out, out_last_submit_off);
}

size_t scan_stream_last_submit_off(const uint8_t* data, size_t len, size_t start_off) {
    size_t last_off = 0u;
    scan_stream_pool_refs_impl(data, len, start_off, nullptr, &last_off);
    return last_off;
}

void scan_cb_blob_bind_pipes(const uint8_t* data, size_t len, std::vector<uint64_t>& out) {
    if (!data || len < 4u) return;
    smrast::trace::CheckedCursor c{data, len, 0, true};
    const uint32_t n = c.u32();
    // Fixed SmSecCmd header payload: u[8](32) + i[4](16) + f[4](16) + h[4](32) + off[2](16) = 112 bytes
    constexpr size_t kHeaderBytes = sizeof(uint32_t) * 8u + sizeof(int32_t) * 4u +
                                    sizeof(float) * 4u + sizeof(uint64_t) * 4u + sizeof(uint64_t) * 2u;
    constexpr size_t kH0Off = sizeof(uint32_t) * 8u + sizeof(int32_t) * 4u + sizeof(float) * 4u;
    for (uint32_t idx = 0u; idx < n && c.ok; ++idx) {
        const uint8_t ty = c.u8();
        const uint8_t* hdr = c.bytes(kHeaderBytes);
        if (!hdr) break;
        if (ty == static_cast<uint8_t>(SmSecCmd::BIND_PIPE)) {
            uint64_t pid = 0ull;
            std::memcpy(&pid, hdr + kH0Off, sizeof(uint64_t));
            if (pid != 0ull) out.push_back(pid);
        }
        const uint32_t blen = c.u32();
        if (blen) c.skip(blen);
        const uint32_t dcnt = c.u32();
        if (dcnt) c.skip_array(dcnt, 4u);
    }
}

FramePrefetcher::FramePrefetcher(const std::string& d, const std::string& pd, const ZstdDec& z,
                                 const std::vector<std::string>& f, SharedBlobCache& cbc, SharedBlobCache& chc, size_t n_threads)
    : dir(d), pool_dir(pd), zstd(z), files(f), cb_cache(cbc), chunk_cache(chc) {
    for (size_t i = 0; i < n_threads; ++i) {
        workers.emplace_back([this]() { worker_loop(); });
    }
}

FramePrefetcher::~FramePrefetcher() {
    {
        std::lock_guard<std::mutex> lk(mtx);
        stop = true;
    }
    cv_work.notify_all();
    for (auto& t : workers) if (t.joinable()) t.join();
}

void FramePrefetcher::worker_loop() {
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
            scan_frame_pool_refs(pf->pkt.data(), pf->pkt.size(), refs, &pf->last_submit_off);
            pf->blobs.reserve(refs.size());
            for (const auto& r : refs) {
                uint64_t ck = pool_cache_key(r.h0, r.h1);
                if (pf->blobs.count(ck)) continue;
                const bool is_cb = (r.ext[0] == 'c' && r.ext[1] == 'b');
                auto& cache = is_cb ? cb_cache : chunk_cache;
                auto b = cache.get_or_load(pool_dir, zstd, r.h0, r.h1, r.ext);
                if (b) {
                    if (is_cb) scan_cb_blob_bind_pipes(b->data(), b->size(), pf->bind_pipe_ids);
                    pf->blobs.emplace(ck, std::move(b));
                }
            }
            if (pf->bind_pipe_ids.size() > 1u) {
                std::sort(pf->bind_pipe_ids.begin(), pf->bind_pipe_ids.end());
                pf->bind_pipe_ids.erase(std::unique(pf->bind_pipe_ids.begin(), pf->bind_pipe_ids.end()), pf->bind_pipe_ids.end());
            }
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            ready[idx] = std::move(pf);
        }
        cv_ready.notify_one();
    }
}

std::shared_ptr<PrefetchedFrame> FramePrefetcher::take(size_t idx) {
    std::unique_lock<std::mutex> lk(mtx);
    cv_ready.wait(lk, [&]() { return ready.count(idx) != 0; });
    auto pf = std::move(ready[idx]);
    ready.erase(idx);
    consumed = idx + 1;
    lk.unlock();
    cv_work.notify_all();
    return pf;
}

GopPrefetcher::GopPrefetcher(const std::string& d, const std::string& pd, const ZstdDec& z,
                             const std::vector<std::string>& gf, SharedBlobCache& cbc, SharedBlobCache& chc, size_t n_threads)
    : dir(d), pool_dir(pd), zstd(z), gop_files(gf), cb_cache(cbc), chunk_cache(chc) {
    for (size_t i = 0; i < n_threads; ++i) {
        workers.emplace_back([this]() { worker_loop(); });
    }
}

GopPrefetcher::~GopPrefetcher() {
    {
        std::lock_guard<std::mutex> lk(mtx);
        stop = true;
    }
    cv_work.notify_all();
    for (auto& t : workers) if (t.joinable()) t.join();
}

void GopPrefetcher::worker_loop() {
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
            std::vector<SmGopBlobEntry> blob_entries;
            if (sm_decode_gop_pack_index(gop_buf->data(), gop_buf->size(), entries, &blob_entries)) {
                std::unordered_map<uint64_t, std::shared_ptr<const std::vector<uint8_t>>> gop_blobs;
                gop_blobs.reserve(blob_entries.size());
                for (const auto& be : blob_entries) {
                    const uint64_t ck = pool_cache_key(be.h0, be.h1);
                    auto bv = std::make_shared<std::vector<uint8_t>>(
                        gop_buf->data() + be.raw_off, gop_buf->data() + be.raw_off + be.raw_len);
                    gop_blobs.emplace(ck, std::move(bv));
                }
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
                        scan_frame_pool_refs(pf->data(), pf->size(), refs, &pf->last_submit_off);
                        pf->blobs.reserve(refs.size());
                        for (const auto& r : refs) {
                            uint64_t ck = pool_cache_key(r.h0, r.h1);
                            if (pf->blobs.count(ck)) continue;
                            const bool is_cb = (r.ext[0] == 'c' && r.ext[1] == 'b');
                            std::shared_ptr<const std::vector<uint8_t>> b;
                            if (is_cb) {
                                auto git = gop_blobs.find(ck);
                                if (git != gop_blobs.end()) b = git->second;
                            }
                            if (!b) {
                                auto& cache = is_cb ? cb_cache : chunk_cache;
                                b = cache.get_or_load(pool_dir, zstd, r.h0, r.h1, r.ext);
                            }
                            if (b) {
                                if (is_cb) scan_cb_blob_bind_pipes(b->data(), b->size(), pf->bind_pipe_ids);
                                pf->blobs.emplace(ck, std::move(b));
                            }
                        }
                        if (pf->bind_pipe_ids.size() > 1u) {
                            std::sort(pf->bind_pipe_ids.begin(), pf->bind_pipe_ids.end());
                            pf->bind_pipe_ids.erase(std::unique(pf->bind_pipe_ids.begin(), pf->bind_pipe_ids.end()), pf->bind_pipe_ids.end());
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

std::shared_ptr<PrefetchedFrame> GopPrefetcher::take_next() {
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

} // namespace smrast::replay
