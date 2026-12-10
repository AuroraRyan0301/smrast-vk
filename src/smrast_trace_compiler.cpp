#include "smrast_trace_compiler.h"
#include "smrast_calllog.h"

static_assert(SMCL_OP_UPLOAD_BATCH_CODE == SMCL_OP_UPLOAD_BATCH, "upload batch opcode mismatch");
static_assert(SMCL_OP_FRAME_PIPELINE_HINT_CODE == SMCL_OP_FRAME_PIPELINE_HINT, "pipeline hint opcode mismatch");

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

struct ZstdCodec {
    void* lib = nullptr;
    unsigned long long (*getFrameContentSize)(const void*, size_t) = nullptr;
    size_t (*decompress)(void*, size_t, const void*, size_t) = nullptr;
    size_t (*compress)(void*, size_t, const void*, size_t, int) = nullptr;
    size_t (*compressBound)(size_t) = nullptr;
    unsigned (*isError)(size_t) = nullptr;

    bool init() {
        const char* libs[] = {"libzstd.so.1", "libzstd.so", "/usr/lib/x86_64-linux-gnu/libzstd.so.1",
                              "/opt/homebrew/lib/libzstd.dylib", "/usr/local/lib/libzstd.dylib"};
        for (const char* p : libs) {
            lib = dlopen(p, RTLD_LAZY);
            if (lib) break;
        }
        if (!lib) return false;
        getFrameContentSize = reinterpret_cast<decltype(getFrameContentSize)>(dlsym(lib, "ZSTD_getFrameContentSize"));
        decompress = reinterpret_cast<decltype(decompress)>(dlsym(lib, "ZSTD_decompress"));
        compress = reinterpret_cast<decltype(compress)>(dlsym(lib, "ZSTD_compress"));
        compressBound = reinterpret_cast<decltype(compressBound)>(dlsym(lib, "ZSTD_compressBound"));
        isError = reinterpret_cast<decltype(isError)>(dlsym(lib, "ZSTD_isError"));
        return getFrameContentSize && decompress && compress && compressBound && isError;
    }

    bool read_file(const std::string& path, std::vector<uint8_t>& out, uint64_t* out_disk_bytes = nullptr) const {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) return false;
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz <= 0) { fclose(f); out.clear(); return sz == 0; }
        if (out_disk_bytes) *out_disk_bytes += static_cast<uint64_t>(sz);
        std::vector<uint8_t> raw(static_cast<size_t>(sz));
        if (fread(raw.data(), 1, raw.size(), f) != raw.size()) { fclose(f); return false; }
        fclose(f);
        if (raw.size() >= 4 && raw[0] == 0x28 && raw[1] == 0xB5 && raw[2] == 0x2F && raw[3] == 0xFD) {
            if (!decompress) return false;
            unsigned long long dsz = getFrameContentSize(raw.data(), raw.size());
            if (dsz == ~0ULL || dsz == (~0ULL - 1ULL)) return false;
            out.resize(static_cast<size_t>(dsz));
            size_t r = decompress(out.data(), out.size(), raw.data(), raw.size());
            if (isError(r)) return false;
            out.resize(r);
            return true;
        }
        out.swap(raw);
        return true;
    }

    bool write_zst_file(const std::string& path, const std::vector<uint8_t>& raw, int level,
                        uint64_t* out_disk_bytes = nullptr) const {
        if (!compress || !compressBound) return false;
        const size_t bound = compressBound(raw.size());
        std::vector<uint8_t> comp(bound);
        const size_t csz = compress(comp.data(), comp.size(), raw.data(), raw.size(), level);
        if (isError(csz)) return false;
        FILE* f = fopen(path.c_str(), "wb");
        if (!f) return false;
        bool ok = (fwrite(comp.data(), 1, csz, f) == csz);
        fclose(f);
        if (ok && out_disk_bytes) *out_disk_bytes += static_cast<uint64_t>(csz);
        return ok;
    }
};

struct Cursor {
    const uint8_t* p = nullptr;
    size_t len = 0;
    size_t off = 0;
    bool ok = true;
    bool need(size_t n) { if (off + n > len) { ok = false; return false; } return true; }
    uint8_t u8() { if (!need(1)) return 0; return p[off++]; }
    uint16_t u16() { if (!need(2)) return 0; uint16_t v; std::memcpy(&v, p + off, 2); off += 2; return v; }
    uint32_t u32() { if (!need(4)) return 0; uint32_t v; std::memcpy(&v, p + off, 4); off += 4; return v; }
    uint64_t u64() { if (!need(8)) return 0; uint64_t v; std::memcpy(&v, p + off, 8); off += 8; return v; }
    const uint8_t* bytes(size_t n) { if (!need(n)) return nullptr; const uint8_t* r = p + off; off += n; return r; }
    void skip_str() { uint32_t n = u32(); bytes(n); }
};

inline void append_raw(std::vector<uint8_t>& out, const uint8_t* ptr, size_t n) {
    if (!ptr || n == 0) return;
    const size_t off = out.size();
    out.resize(off + n);
    std::memcpy(out.data() + off, ptr, n);
}

inline void append_u8(std::vector<uint8_t>& out, uint8_t v) { out.push_back(v); }
inline void append_u32(std::vector<uint8_t>& out, uint32_t v) {
    const size_t off = out.size(); out.resize(off + 4); std::memcpy(out.data() + off, &v, 4);
}
inline void append_u64(std::vector<uint8_t>& out, uint64_t v) {
    const size_t off = out.size(); out.resize(off + 8); std::memcpy(out.data() + off, &v, 8);
}

std::string find_pool_file_exact(const std::string& pool_dir, uint64_t h0, uint64_t h1, const char* ext) {
    char p[512];
    snprintf(p, sizeof(p), "%s/%016llx%016llx.%s.zst", pool_dir.c_str(),
             static_cast<unsigned long long>(h0), static_cast<unsigned long long>(h1), ext);
    struct stat st{};
    if (stat(p, &st) == 0) return p;
    snprintf(p, sizeof(p), "%s/%016llx%016llx.%s", pool_dir.c_str(),
             static_cast<unsigned long long>(h0), static_cast<unsigned long long>(h1), ext);
    if (stat(p, &st) == 0) return p;
    return {};
}

std::string find_pool_file(const std::string& pool_dir, uint64_t h0, uint64_t h1, const char* ext) {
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

void emit_copy_ds_batches(const std::vector<std::vector<SmCopyDsEntry>>& batches, std::vector<uint8_t>& out) {
    for (const auto& batch : batches) {
        if (batch.empty()) continue;
        append_u8(out, SMCL_OP_COPY_DS);
        append_u32(out, static_cast<uint32_t>(batch.size()));
        for (const auto& e : batch) {
            append_u64(out, e.src_set);
            append_u32(out, e.src_binding);
            append_u32(out, e.src_elem);
            append_u64(out, e.dst_set);
            append_u32(out, e.dst_binding);
            append_u32(out, e.dst_elem);
            append_u32(out, e.count);
        }
    }
}

void skip_stage_extras(Cursor& c) {
    uint8_t ext_mask = c.u8();
    if (ext_mask & 1u) { (void)c.u64(); (void)c.u64(); }
    if (ext_mask & 2u) (void)c.u32();
    if (ext_mask & 4u) (void)c.u32();
    if (c.u8()) {
        uint32_t ec = c.u32();
        c.bytes(static_cast<size_t>(ec) * sizeof(VkSpecializationMapEntry));
        uint32_t dsz = c.u32();
        c.bytes(dsz);
    }
}

void copy_file_bytes(const std::string& src, const std::string& dst) {
    FILE* fi = fopen(src.c_str(), "rb");
    if (!fi) return;
    FILE* fo = fopen(dst.c_str(), "wb");
    if (!fo) { fclose(fi); return; }
    uint8_t buf[65536];
    size_t n = 0;
    while ((n = fread(buf, 1, sizeof(buf), fi)) > 0) fwrite(buf, 1, n, fo);
    fclose(fi);
    fclose(fo);
}

void make_symlink_if_exists(const std::string& src_abs, const std::string& dst_link) {
    struct stat st{};
    if (stat(src_abs.c_str(), &st) != 0) return;
    unlink(dst_link.c_str());
    if (symlink(src_abs.c_str(), dst_link.c_str()) != 0) {
        fprintf(stderr, "[smrast_trace_compile] WARN: symlink %s -> %s failed\n", dst_link.c_str(), src_abs.c_str());
    }
}

struct TraceCompileState {
    SmTraceCompileOptions opts;
    ZstdCodec zstd;
    std::string pool_dir;
    SmWriteCoalescer mem_opt;
    SmDescStateTracker ds_opt;
    SmCrossFrameHazardTracker hazard_opt;

    // Active GPU queue lanes (bits 0..2) since last uploaded memory batch
    uint8_t active_lanes_since_upload = 0x7u;
    // Track timeline semaphore resolved values for --flatten-single-queue
    std::unordered_map<uint64_t, uint64_t> sem_values;
    std::unordered_map<uint64_t, uint8_t> sem_types; // 0=binary, 1=timeline

    // Small bounded cache of decoded pool chunks/blobs during compilation
    struct PoolCache {
        std::unordered_map<uint64_t, std::vector<uint8_t>> map;
        size_t bytes = 0;
        static constexpr size_t MAX_BYTES = 256ull * 1024ull * 1024ull;

        const std::vector<uint8_t>* get(const std::string& pdir, const ZstdCodec& z,
                                        uint64_t h0, uint64_t h1, const char* ext) {
            uint64_t k = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
            auto it = map.find(k);
            if (it != map.end()) return &it->second;
            std::string pf = find_pool_file(pdir, h0, h1, ext);
            if (pf.empty()) return nullptr;
            std::vector<uint8_t> blob;
            if (!z.read_file(pf, blob)) return nullptr;
            if (bytes + blob.size() > MAX_BYTES) {
                map.clear();
                bytes = 0;
            }
            bytes += blob.size();
            auto ins = map.emplace(k, std::move(blob));
            return &ins.first->second;
        }
    } pool_cache;

    uint64_t submits_in = 0;
    uint64_t submits_flattened = 0;

    explicit TraceCompileState(const SmTraceCompileOptions& o)
        : opts(o), mem_opt(o.coalesce_gap), hazard_opt(2u) {}

    void flush_mem_epoch(std::vector<uint8_t>& out) {
        if (!opts.optimize_mem || !mem_opt.has_pending()) return;
        SmUploadBatch batch;
        const uint8_t war_mask = active_lanes_since_upload;
        if (mem_opt.flush_epoch(war_mask, batch)) {
            if (war_mask == 0u) batch.flags |= SMCL_UPLOAD_FLAG_WAR_FREE;
            sm_encode_upload_batch(batch, out);
            active_lanes_since_upload = 0u;
        }
    }

    void flush_copy_ds_epoch(std::vector<uint8_t>& out) {
        if (!opts.optimize_copy_ds || !ds_opt.has_pending_copies()) return;
        std::vector<std::vector<SmCopyDsEntry>> flushed;
        ds_opt.flush_copies(flushed);
        emit_copy_ds_batches(flushed, out);
    }

    void flush_all_pending(std::vector<uint8_t>& out) {
        flush_mem_epoch(out);
        flush_copy_ds_epoch(out);
    }

    bool compile_stream(Cursor& c, std::vector<uint8_t>& out, bool is_init, bool& out_has_lifecycle) {
        out_has_lifecycle = false;
        const uint64_t keep_pool_bytes = static_cast<uint64_t>(opts.keep_large_pool_kb) * 1024ull;

        while (c.ok && c.off < c.len) {
            const size_t op_start = c.off;
            const uint8_t op = c.u8();
            switch (op) {
                case SMCL_OP_ALLOC_MEM: {
                    flush_all_pending(out);
                    uint64_t mid = c.u64(); uint64_t sz = c.u64(); (void)c.u32(); uint32_t hv = c.u32();
                    if (hv) mem_opt.on_alloc_mem(mid, sz);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_ALLOC_MEM_V2: {
                    flush_all_pending(out);
                    uint64_t mid = c.u64(); uint64_t sz = c.u64(); (void)c.u32(); uint32_t hv = c.u32();
                    (void)c.u32(); (void)c.u64(); (void)c.u64(); (void)c.u64();
                    if (hv) mem_opt.on_alloc_mem(mid, sz);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_FREE_MEM: {
                    flush_all_pending(out);
                    uint64_t mid = c.u64();
                    mem_opt.on_free_mem(mid);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_DESTROY_OBJ: {
                    flush_copy_ds_epoch(out);
                    uint8_t kind = c.u8(); uint64_t oid = c.u64();
                    ds_opt.on_handle_event(kind, oid);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_BUFFER: {
                    uint64_t id = c.u64(); (void)c.u64(); (void)c.u32(); (void)c.u32();
                    ds_opt.on_handle_event(SMCL_DESTROY_BUF, id);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_BUFFER_V2: {
                    uint64_t id = c.u64(); (void)c.u64(); (void)c.u32(); (void)c.u32(); (void)c.u32(); (void)c.u64();
                    ds_opt.on_handle_event(SMCL_DESTROY_BUF, id);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_BIND_BUF_MEM:
                case SMCL_OP_GET_BDA:
                case SMCL_OP_BIND_IMG_MEM:
                case SMCL_OP_GET_AS_BDA: {
                    c.bytes(24);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_IMAGE: {
                    uint64_t id = c.u64(); c.bytes(11 * 4);
                    ds_opt.on_handle_event(SMCL_DESTROY_IMG, id);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_IMAGE_V2: {
                    uint64_t id = c.u64(); c.bytes(11 * 4);
                    uint32_t vfc = c.u32(); c.bytes(static_cast<size_t>(vfc) * sizeof(VkFormat));
                    ds_opt.on_handle_event(SMCL_DESTROY_IMG, id);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_SWAPCHAIN_IMG: {
                    uint64_t id = c.u64(); c.bytes(12);
                    ds_opt.on_handle_event(SMCL_DESTROY_IMG, id);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_IMG_VIEW: {
                    uint64_t id = c.u64(); (void)c.u64(); c.bytes(32);
                    ds_opt.on_handle_event(SMCL_DESTROY_IVIEW, id);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_IMG_VIEW_V2: {
                    uint64_t id = c.u64(); (void)c.u64(); c.bytes(32);
                    uint8_t em = c.u8();
                    if (em & 1u) (void)c.u32();
                    if (em & 2u) c.bytes(4);
                    if (em & 4u) c.bytes(8);
                    ds_opt.on_handle_event(SMCL_DESTROY_IVIEW, id);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_BUF_VIEW: {
                    uint64_t id = c.u64(); (void)c.u64(); (void)c.u32(); (void)c.u64(); (void)c.u64();
                    ds_opt.on_handle_event(SMCL_DESTROY_BVIEW, id);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_BUF_VIEW_V2: {
                    uint64_t id = c.u64(); (void)c.u64(); (void)c.u32(); (void)c.u64(); (void)c.u64(); (void)c.u64();
                    ds_opt.on_handle_event(SMCL_DESTROY_BVIEW, id);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_SAMPLER: {
                    uint64_t id = c.u64(); c.bytes(sizeof(VkSamplerCreateInfo));
                    ds_opt.on_handle_event(SMCL_DESTROY_SAMP, id);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_SAMPLER_V2: {
                    uint64_t id = c.u64(); c.bytes(sizeof(VkSamplerCreateInfo));
                    uint8_t em = c.u8();
                    if (em & 1u) c.bytes(sizeof(VkClearColorValue) + 4);
                    if (em & 2u) (void)c.u32();
                    ds_opt.on_handle_event(SMCL_DESTROY_SAMP, id);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_SHADER_MODULE: {
                    c.bytes(28);
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_DSL: {
                    c.bytes(12); uint32_t cnt = c.u32(); c.bytes(static_cast<size_t>(cnt) * 16u);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_DSL_V2: {
                    c.bytes(12); uint32_t cnt = c.u32();
                    for (uint32_t i = 0; i < cnt && c.ok; ++i) {
                        (void)c.u32(); (void)c.u32(); uint32_t dc = c.u32(); (void)c.u32();
                        if (c.u8()) c.bytes(static_cast<size_t>(dc) * 8u);
                    }
                    uint32_t bfc = c.u32(); c.bytes(static_cast<size_t>(bfc) * 4u);
                    uint32_t mlc = c.u32();
                    for (uint32_t i = 0; i < mlc && c.ok; ++i) {
                        uint32_t tc = c.u32(); c.bytes(static_cast<size_t>(tc) * 4u);
                    }
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_PIPE_LAYOUT: {
                    c.bytes(8); uint32_t sc = c.u32(); c.bytes(static_cast<size_t>(sc) * 8u);
                    uint32_t pc = c.u32(); c.bytes(static_cast<size_t>(pc) * sizeof(VkPushConstantRange));
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_RENDER_PASS: {
                    c.bytes(8); uint32_t ac = c.u32(); c.bytes(static_cast<size_t>(ac) * sizeof(VkAttachmentDescription));
                    uint32_t sc = c.u32();
                    for (uint32_t s = 0; s < sc && c.ok; ++s) {
                        uint32_t cc = c.u32(); c.bytes(static_cast<size_t>(cc) * sizeof(VkAttachmentReference));
                        if (c.u32()) c.bytes(sizeof(VkAttachmentReference));
                        uint32_t ic = c.u32(); c.bytes(static_cast<size_t>(ic) * sizeof(VkAttachmentReference));
                    }
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_FRAMEBUFFER: {
                    c.bytes(28); uint32_t ac = c.u32(); c.bytes(static_cast<size_t>(ac) * 8u);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_GFX_PIPE:
                case SMCL_OP_CREATE_GFX_PIPE_V2: {
                    c.bytes(28);
                    uint32_t stc = c.u32();
                    for (uint32_t i = 0; i < stc && c.ok; ++i) { c.bytes(12); c.skip_str(); skip_stage_extras(c); }
                    uint32_t vbc = c.u32(); c.bytes(static_cast<size_t>(vbc) * sizeof(VkVertexInputBindingDescription));
                    uint32_t vac = c.u32(); c.bytes(static_cast<size_t>(vac) * sizeof(VkVertexInputAttributeDescription));
                    c.bytes(sizeof(VkPipelineInputAssemblyStateCreateInfo) + sizeof(VkPipelineRasterizationStateCreateInfo));
                    if (c.u32()) c.bytes(sizeof(VkPipelineDepthStencilStateCreateInfo));
                    uint32_t cbc = c.u32(); c.bytes(static_cast<size_t>(cbc) * sizeof(VkPipelineColorBlendAttachmentState) + 24u);
                    if (c.u32()) c.bytes(sizeof(VkViewport));
                    if (c.u32()) c.bytes(sizeof(VkRect2D));
                    uint32_t dsc = c.u32(); c.bytes(static_cast<size_t>(dsc) * sizeof(VkDynamicState));
                    if (c.u32()) { uint32_t dc = c.u32(); c.bytes(static_cast<size_t>(dc) * sizeof(VkFormat) + 8u); }
                    if (op == SMCL_OP_CREATE_GFX_PIPE_V2) {
                        uint32_t em = c.u32();
                        if (em & (1u << 0)) c.bytes(sizeof(VkPipelineMultisampleStateCreateInfo) + 5);
                        if (em & (1u << 1)) (void)c.u32();
                        if (em & (1u << 2)) { uint32_t vc = c.u32(); c.bytes(static_cast<size_t>(vc) * sizeof(VkVertexInputBindingDivisorDescriptionEXT)); }
                        if (em & (1u << 3)) (void)c.u32();
                        if (em & (1u << 4)) (void)c.u32();
                        if (em & (1u << 5)) (void)c.u32();
                        if (em & (1u << 6)) c.bytes(12);
                        if (em & (1u << 7)) c.bytes(16);
                        if (em & (1u << 8)) c.bytes(8);
                        if (em & (1u << 9)) c.bytes(16);
                        if (em & (1u << 10)) c.bytes(8);
                    }
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_COMP_PIPE: {
                    c.bytes(24); c.skip_str(); skip_stage_extras(c);
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_ALLOC_DS: {
                    flush_copy_ds_epoch(out);
                    uint64_t dsid = c.u64(); (void)c.u64();
                    ds_opt.on_alloc_ds(dsid);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_ALLOC_DS_V2: {
                    flush_copy_ds_epoch(out);
                    uint64_t dsid = c.u64(); (void)c.u64(); (void)c.u32();
                    ds_opt.on_alloc_ds(dsid);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_UPDATE_DS: {
                    flush_copy_ds_epoch(out);
                    uint32_t wc = c.u32();
                    std::vector<uint8_t> kept_writes_buf;
                    uint32_t kept_wc = 0;
                    std::vector<uint8_t> canon;
                    for (uint32_t i = 0; i < wc && c.ok; ++i) {
                        const size_t w_start = c.off;
                        uint64_t dsid = c.u64();
                        uint32_t bind = c.u32(), elem = c.u32(), dc = c.u32(), dt = c.u32();
                        uint8_t kind = c.u8();
                        bool any_changed = !opts.optimize_copy_ds;
                        for (uint32_t k = 0; k < dc && c.ok; ++k) {
                            canon.clear();
                            append_u8(canon, kind);
                            append_u32(canon, dt);
                            if (kind == 1) {
                                uint64_t rb = c.u64(), bo = c.u64(), br = c.u64();
                                append_u64(canon, rb);
                                append_u64(canon, ds_opt.handle_gen(SMCL_DESTROY_BUF, rb));
                                append_u64(canon, bo);
                                append_u64(canon, br);
                            } else if (kind == 2) {
                                uint64_t rs = c.u64(), rv = c.u64();
                                uint32_t lay = c.u32();
                                append_u64(canon, rs);
                                append_u64(canon, ds_opt.handle_gen(SMCL_DESTROY_SAMP, rs));
                                append_u64(canon, rv);
                                append_u64(canon, ds_opt.handle_gen(SMCL_DESTROY_IVIEW, rv));
                                append_u32(canon, lay);
                            } else if (kind == 3) {
                                uint64_t rbv = c.u64();
                                append_u64(canon, rbv);
                                append_u64(canon, ds_opt.handle_gen(SMCL_DESTROY_BVIEW, rbv));
                            } else if (kind == 4) {
                                uint64_t ras = c.u64();
                                append_u64(canon, ras);
                                append_u64(canon, ds_opt.handle_gen(SMCL_DESTROY_AS, ras));
                            }
                            if (ds_opt.record_write_slot(dsid, bind, elem + k, canon.data(), canon.size())) {
                                any_changed = true;
                            }
                        }
                        if (any_changed) {
                            append_raw(kept_writes_buf, c.p + w_start, c.off - w_start);
                            kept_wc++;
                        }
                    }
                    if (!opts.optimize_copy_ds) {
                        append_raw(out, c.p + op_start, c.off - op_start);
                    } else if (kept_wc > 0) {
                        append_u8(out, SMCL_OP_UPDATE_DS);
                        append_u32(out, kept_wc);
                        append_raw(out, kept_writes_buf.data(), kept_writes_buf.size());
                    }
                    break;
                }
                case SMCL_OP_COPY_DS: {
                    uint32_t cc = c.u32();
                    if (!opts.optimize_copy_ds) {
                        c.bytes(static_cast<size_t>(cc) * 36u);
                        append_raw(out, c.p + op_start, c.off - op_start);
                        break;
                    }
                    ds_opt.stat_copy_ops_in++;
                    std::vector<std::vector<SmCopyDsEntry>> flushed;
                    for (uint32_t i = 0; i < cc && c.ok; ++i) {
                        SmCopyDsEntry e{};
                        e.src_set = c.u64(); e.src_binding = c.u32(); e.src_elem = c.u32();
                        e.dst_set = c.u64(); e.dst_binding = c.u32(); e.dst_elem = c.u32();
                        e.count = c.u32();
                        ds_opt.record_copy(e, flushed);
                    }
                    if (!flushed.empty()) emit_copy_ds_batches(flushed, out);
                    break;
                }
                case SMCL_OP_BUF_DELTA:
                case SMCL_OP_BUF_DELTA_XOR: {
                    uint64_t mid = c.u64(), off = c.u64();
                    uint32_t slen = c.u32();
                    const uint8_t* ptr = c.bytes(slen);
                    if (!opts.optimize_mem) {
                        append_raw(out, c.p + op_start, c.off - op_start);
                    } else if (ptr && slen > 0) {
                        mem_opt.record_write(mid, off, ptr, slen, op == SMCL_OP_BUF_DELTA_XOR);
                    }
                    break;
                }
                case SMCL_OP_POOL_BLOB_REF: {
                    uint64_t mid = c.u64(), off = c.u64(), sz = c.u64(), h0 = c.u64(), h1 = c.u64();
                    if (!opts.optimize_mem) {
                        append_raw(out, c.p + op_start, c.off - op_start);
                        break;
                    }
                    const auto* bp = pool_cache.get(pool_dir, zstd, h0, h1, "mem");
                    if (!bp) {
                        // Fail-closed: preserve verbatim if pool file unreadable
                        flush_mem_epoch(out);
                        append_raw(out, c.p + op_start, c.off - op_start);
                        break;
                    }
                    const size_t cp_sz = std::min<size_t>(bp->size(), static_cast<size_t>(sz));
                    if (keep_pool_bytes > 0 && cp_sz >= keep_pool_bytes) {
                        // Large static/pooled blob: flush pending deltas first, update exact shadow, keep pool ref!
                        flush_mem_epoch(out);
                        mem_opt.apply_external_committed_write(mid, off, bp->data(), cp_sz);
                        append_raw(out, c.p + op_start, c.off - op_start);
                    } else {
                        mem_opt.record_write(mid, off, bp->data(), cp_sz, false);
                    }
                    break;
                }
                case SMCL_OP_POOL_CHUNKS_REF: {
                    uint64_t mid = c.u64(), base_off = c.u64();
                    uint32_t ccnt = c.u32();
                    struct ChkRef { uint32_t len; uint64_t h0; uint64_t h1; };
                    std::vector<ChkRef> refs(ccnt);
                    uint64_t total_sz = 0;
                    for (uint32_t ci = 0; ci < ccnt && c.ok; ++ci) {
                        refs[ci].len = c.u32();
                        refs[ci].h0 = c.u64();
                        refs[ci].h1 = c.u64();
                        total_sz += refs[ci].len;
                    }
                    if (!opts.optimize_mem) {
                        append_raw(out, c.p + op_start, c.off - op_start);
                        break;
                    }
                    if (keep_pool_bytes > 0 && total_sz >= keep_pool_bytes) {
                        // Keep large FastCDC chunk streams referenced in pool/ (zero 4 GB duplication!)
                        flush_mem_epoch(out);
                        uint64_t cur_off = base_off;
                        for (const auto& cr : refs) {
                            const auto* bp = pool_cache.get(pool_dir, zstd, cr.h0, cr.h1, "chk");
                            if (bp) {
                                size_t cp_sz = std::min<size_t>(bp->size(), static_cast<size_t>(cr.len));
                                mem_opt.apply_external_committed_write(mid, cur_off, bp->data(), cp_sz);
                            }
                            cur_off += cr.len;
                        }
                        append_raw(out, c.p + op_start, c.off - op_start);
                    } else {
                        uint64_t cur_off = base_off;
                        for (const auto& cr : refs) {
                            const auto* bp = pool_cache.get(pool_dir, zstd, cr.h0, cr.h1, "chk");
                            if (bp) {
                                size_t cp_sz = std::min<size_t>(bp->size(), static_cast<size_t>(cr.len));
                                mem_opt.record_write(mid, cur_off, bp->data(), cp_sz, false);
                            }
                            cur_off += cr.len;
                        }
                    }
                    break;
                }
                case SMCL_OP_CREATE_QUERY_POOL: {
                    c.bytes(24);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_HOST_RESET_QPOOL: {
                    c.bytes(16);
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_AS: {
                    uint64_t id = c.u64(); c.bytes(40);
                    ds_opt.on_handle_event(SMCL_DESTROY_AS, id);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_RT_PIPE: {
                    c.bytes(20); uint32_t stc = c.u32();
                    for (uint32_t i = 0; i < stc && c.ok; ++i) { c.bytes(12); c.skip_str(); skip_stage_extras(c); }
                    uint32_t grc = c.u32(); c.bytes(static_cast<size_t>(grc) * 20u);
                    uint32_t dsc = c.u32(); c.bytes(static_cast<size_t>(dsc) * sizeof(VkDynamicState));
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_RT_GROUP_HANDLES: {
                    c.bytes(12); uint32_t gc = c.u32(), hsz = c.u32();
                    c.bytes(static_cast<size_t>(gc) * static_cast<size_t>(hsz));
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_MICROMAP: {
                    c.bytes(48);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_SEMAPHORE: {
                    uint64_t sid = c.u64(); uint8_t sty = c.u8(); uint64_t ival = c.u64();
                    sem_types[sid] = sty;
                    sem_values[sid] = ival;
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_HOST_SIGNAL_SEM: {
                    flush_all_pending(out);
                    uint64_t sid = c.u64(); uint64_t val = c.u64();
                    auto& cur_v = sem_values[sid];
                    if (val > cur_v) cur_v = val;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_SUBMIT_CB_POOL: {
                    flush_all_pending(out);
                    c.bytes(20);
                    active_lanes_since_upload |= 0x1u;
                    submits_in++;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_SUBMIT_MQ: {
                    flush_all_pending(out);
                    uint8_t qslot = c.u8();
                    uint32_t wc = c.u32();
                    std::vector<SmClSemOp> waits(wc);
                    for (uint32_t i = 0; i < wc && c.ok; ++i) {
                        waits[i].sem_id = c.u64(); waits[i].value = c.u64(); waits[i].stage_mask = c.u64();
                    }
                    uint32_t cc = c.u32();
                    struct CbRef { uint64_t h0, h1; uint32_t rlen; };
                    std::vector<CbRef> cbs(cc);
                    for (uint32_t i = 0; i < cc && c.ok; ++i) {
                        cbs[i].h0 = c.u64(); cbs[i].h1 = c.u64(); cbs[i].rlen = c.u32();
                    }
                    uint32_t sc = c.u32();
                    std::vector<SmClSemOp> sigs(sc);
                    for (uint32_t i = 0; i < sc && c.ok; ++i) {
                        sigs[i].sem_id = c.u64(); sigs[i].value = c.u64(); sigs[i].stage_mask = c.u64();
                    }
                    submits_in++;

                    // Check if all timeline waits are already resolved for safe single-queue flattening
                    bool all_waits_satisfied = true;
                    for (const auto& w : waits) {
                        auto tit = sem_types.find(w.sem_id);
                        if (tit != sem_types.end() && tit->second == 0u) { all_waits_satisfied = false; break; }
                        auto vit = sem_values.find(w.sem_id);
                        if (vit == sem_values.end() || vit->second < w.value) { all_waits_satisfied = false; break; }
                    }
                    if (all_waits_satisfied) {
                        for (const auto& sg : sigs) {
                            auto& cv = sem_values[sg.sem_id];
                            if (sg.value > cv) cv = sg.value;
                        }
                    }

                    if (opts.flatten_single_queue && all_waits_satisfied) {
                        // Safe deterministic DX11-style single-queue flattening: route to qslot=0 & strip satisfied waits
                        append_u8(out, SMCL_OP_SUBMIT_MQ);
                        append_u8(out, 0u);
                        append_u32(out, 0u); // 0 waits (FIFO order on qslot 0 guarantees causality)
                        append_u32(out, cc);
                        for (const auto& cb : cbs) {
                            append_u64(out, cb.h0); append_u64(out, cb.h1); append_u32(out, cb.rlen);
                        }
                        append_u32(out, sc);
                        for (const auto& sg : sigs) {
                            append_u64(out, sg.sem_id); append_u64(out, sg.value); append_u64(out, sg.stage_mask);
                        }
                        active_lanes_since_upload |= 0x1u;
                        submits_flattened++;
                    } else {
                        uint8_t lane = (qslot < 3u) ? qslot : 0u;
                        active_lanes_since_upload |= static_cast<uint8_t>(1u << lane);
                        append_raw(out, c.p + op_start, c.off - op_start);
                    }
                    break;
                }
                case SMCL_OP_QUEUE_BIND_SPARSE: {
                    flush_all_pending(out);
                    uint32_t ic = c.u32();
                    for (uint32_t i = 0; i < ic && c.ok; ++i) {
                        uint32_t bbc = c.u32();
                        for (uint32_t j = 0; j < bbc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes(static_cast<size_t>(bc) * 36u); }
                        uint32_t ioc = c.u32();
                        for (uint32_t j = 0; j < ioc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes(static_cast<size_t>(bc) * 36u); }
                        uint32_t ibc = c.u32();
                        for (uint32_t j = 0; j < ibc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes(static_cast<size_t>(bc) * (sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u)); }
                    }
                    active_lanes_since_upload |= 0x7u;
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_BIND_SPARSE_MQ: {
                    flush_all_pending(out);
                    uint8_t qslot = c.u8();
                    uint32_t wc = c.u32();
                    bool all_waits_satisfied = true;
                    for (uint32_t i = 0; i < wc && c.ok; ++i) {
                        uint64_t sid = c.u64(), val = c.u64();
                        auto tit = sem_types.find(sid);
                        if (tit != sem_types.end() && tit->second == 0u) all_waits_satisfied = false;
                        auto vit = sem_values.find(sid);
                        if (vit == sem_values.end() || vit->second < val) all_waits_satisfied = false;
                    }
                    uint32_t sc = c.u32();
                    std::vector<std::pair<uint64_t, uint64_t>> sigs(sc);
                    for (uint32_t i = 0; i < sc && c.ok; ++i) {
                        uint64_t sid = c.u64(), val = c.u64();
                        sigs[i] = {sid, val};
                        if (all_waits_satisfied) {
                            auto& cv = sem_values[sid];
                            if (val > cv) cv = val;
                        }
                    }
                    const size_t payload_start = c.off;
                    uint32_t ic = c.u32();
                    for (uint32_t i = 0; i < ic && c.ok; ++i) {
                        uint32_t bbc = c.u32();
                        for (uint32_t j = 0; j < bbc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes(static_cast<size_t>(bc) * 36u); }
                        uint32_t ioc = c.u32();
                        for (uint32_t j = 0; j < ioc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes(static_cast<size_t>(bc) * 36u); }
                        uint32_t ibc = c.u32();
                        for (uint32_t j = 0; j < ibc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes(static_cast<size_t>(bc) * (sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u)); }
                    }
                    out_has_lifecycle = true;
                    if (opts.flatten_single_queue && all_waits_satisfied) {
                        append_u8(out, SMCL_OP_BIND_SPARSE_MQ);
                        append_u8(out, 0u); // route to qslot 0
                        append_u32(out, 0u); // 0 waits (FIFO on qslot 0)
                        append_u32(out, sc);
                        for (const auto& sg : sigs) { append_u64(out, sg.first); append_u64(out, sg.second); }
                        append_raw(out, c.p + payload_start, c.off - payload_start);
                        active_lanes_since_upload |= 0x1u;
                    } else {
                        uint8_t lane = (qslot < 3u) ? qslot : 0u;
                        active_lanes_since_upload |= static_cast<uint8_t>(1u << lane);
                        append_raw(out, c.p + op_start, c.off - op_start);
                    }
                    break;
                }
                case SMCL_OP_PRESENT:
                case SMCL_OP_PRESENT_V2: {
                    flush_all_pending(out);
                    c.bytes(op == SMCL_OP_PRESENT_V2 ? 40u : 20u);
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_UPLOAD_BATCH: {
                    flush_all_pending(out);
                    (void)c.u8(); (void)c.u8(); (void)c.u8(); // flags, war_mask, pad
                    uint32_t mcnt = c.u32(); uint32_t tpay = c.u32();
                    for (uint32_t m = 0; m < mcnt && c.ok; ++m) {
                        (void)c.u64(); uint32_t scnt = c.u32(); c.bytes(static_cast<size_t>(scnt) * 12u);
                    }
                    c.bytes(tpay);
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_FRAME_PIPELINE_HINT: {
                    c.bytes(8);
                    break; // Regenerated cleanly per frame
                }
                // Legacy telemetry opcodes
                case SMCL_OP_COPY_BUF: { (void)c.u64(); (void)c.u64(); uint32_t rc = c.u32(); c.bytes(static_cast<size_t>(rc) * 24u); append_raw(out, c.p + op_start, c.off - op_start); break; }
                case SMCL_OP_COPY_BUF_TO_IMG: { (void)c.u64(); (void)c.u64(); uint32_t rc = c.u32(); c.bytes(static_cast<size_t>(rc) * 20u); append_raw(out, c.p + op_start, c.off - op_start); break; }
                case SMCL_OP_BEGIN_RENDERING: c.bytes(12); append_raw(out, c.p + op_start, c.off - op_start); break;
                case SMCL_OP_END_RENDERING: append_raw(out, c.p + op_start, c.off - op_start); break;
                case SMCL_OP_BIND_PIPE: c.bytes(9); append_raw(out, c.p + op_start, c.off - op_start); break;
                case SMCL_OP_DRAW: case SMCL_OP_DRAW_IDX: c.bytes(20); append_raw(out, c.p + op_start, c.off - op_start); break;
                case SMCL_OP_DRAW_IND: case SMCL_OP_DRAW_IDX_IND: c.bytes(36); append_raw(out, c.p + op_start, c.off - op_start); break;
                case SMCL_OP_DISPATCH: c.bytes(12); append_raw(out, c.p + op_start, c.off - op_start); break;
                case SMCL_OP_DISPATCH_IND: c.bytes(16); append_raw(out, c.p + op_start, c.off - op_start); break;
                case SMCL_OP_REPEAT_RP_BLOCK: c.bytes(12); append_raw(out, c.p + op_start, c.off - op_start); break;
                default:
                    fprintf(stderr, "[smrast_trace_compile] FATAL: unhandled SmClOp 0x%02x at off=%zu/%zu (is_init=%d)\n",
                            op, op_start, c.len, (int)is_init);
                    return false;
            }
        }
        if (!c.ok) return false;
        flush_all_pending(out);
        return true;
    }
};

} // namespace

bool sm_compile_trace_dir(const SmTraceCompileOptions& opts, SmTraceCompileStats& out_stats) {
    out_stats = {};
    auto t0 = std::chrono::steady_clock::now();

    TraceCompileState st(opts);
    if (!st.zstd.init()) {
        fprintf(stderr, "[smrast_trace_compile] ERROR: libzstd not available\n");
        return false;
    }

    char src_real[PATH_MAX]{};
    std::string src_abs = (realpath(opts.src_dir.c_str(), src_real) != nullptr) ? std::string(src_real) : opts.src_dir;
    st.pool_dir = src_abs + "/pool";

    mkdir(opts.dst_dir.c_str(), 0755);
    make_symlink_if_exists(src_abs + "/pool", opts.dst_dir + "/pool");
    make_symlink_if_exists(src_abs + "/live_frames", opts.dst_dir + "/live_frames");
    copy_file_bytes(src_abs + "/app_info.json", opts.dst_dir + "/app_info.json");
    copy_file_bytes(src_abs + "/appinfo.txt", opts.dst_dir + "/appinfo.txt");
    make_symlink_if_exists(src_abs + "/audio.wav", opts.dst_dir + "/audio.wav");
    make_symlink_if_exists(src_abs + "/audio.pcm", opts.dst_dir + "/audio.pcm");

    // 1. Compile init.smcl(.zst) if present
    {
        std::string init_path = src_abs + "/init.smcl.zst";
        struct stat ist{};
        if (stat(init_path.c_str(), &ist) != 0) init_path = src_abs + "/init.smcl";
        if (stat(init_path.c_str(), &ist) == 0) {
            std::vector<uint8_t> ipkt;
            if (!st.zstd.read_file(init_path, ipkt, &out_stats.src_disk_bytes) || ipkt.size() < 16) {
                fprintf(stderr, "[smrast_trace_compile] ERROR: unreadable %s\n", init_path.c_str());
                return false;
            }
            out_stats.src_raw_bytes += ipkt.size();
            Cursor ic{ipkt.data(), ipkt.size(), 0, true};
            uint64_t im = ic.u64(); uint32_t iv = ic.u32(); uint32_t ir = ic.u32();
            if (im != 0x003230494C434D53ull || iv != 2u) {
                fprintf(stderr, "[smrast_trace_compile] ERROR: bad init.smcl header\n");
                return false;
            }
            std::vector<uint8_t> out_init;
            out_init.reserve(ipkt.size());
            append_u64(out_init, im);
            append_u32(out_init, iv);
            append_u32(out_init, ir);
            bool dummy_lc = false;
            if (!st.compile_stream(ic, out_init, true, dummy_lc)) return false;
            out_stats.dst_raw_bytes += out_init.size();
            if (!st.zstd.write_zst_file(opts.dst_dir + "/init.smcl.zst", out_init, opts.zstd_level, &out_stats.dst_disk_bytes)) {
                fprintf(stderr, "[smrast_trace_compile] ERROR: failed writing init.smcl.zst\n");
                return false;
            }
        }
    }

    // 2. Discover & sort frame files
    std::vector<std::string> frame_files;
    if (DIR* d = opendir(src_abs.c_str())) {
        while (auto* e = readdir(d)) {
            std::string name = e->d_name;
            if (name.size() > 6 && name[0] == 'f' && name.find(".smcl") != std::string::npos) {
                frame_files.push_back(name);
            }
        }
        closedir(d);
    }
    std::sort(frame_files.begin(), frame_files.end());
    if (opts.max_frames > 0 && frame_files.size() > opts.max_frames) {
        frame_files.resize(static_cast<size_t>(opts.max_frames));
    }

    // 3. Compile each frame sequentially (preserving exact cross-frame shadow & descriptor state)
    std::vector<uint8_t> raw_pkt;
    std::vector<uint8_t> body_out;
    std::vector<uint8_t> full_out;
    for (size_t idx = 0; idx < frame_files.size(); ++idx) {
        const std::string& fn = frame_files[idx];
        raw_pkt.clear();
        if (!st.zstd.read_file(src_abs + "/" + fn, raw_pkt, &out_stats.src_disk_bytes) || raw_pkt.size() < 28) {
            fprintf(stderr, "[smrast_trace_compile] ERROR: unreadable frame %s\n", fn.c_str());
            return false;
        }
        out_stats.src_raw_bytes += raw_pkt.size();
        Cursor fc{raw_pkt.data(), raw_pkt.size(), 0, true};
        uint64_t magic = fc.u64(), fid = fc.u64();
        uint32_t is_gop = fc.u32(), r1 = fc.u32(), r2 = fc.u32();
        if (magic != 0x0031304C434D53ull) {
            fprintf(stderr, "[smrast_trace_compile] ERROR: bad frame magic in %s\n", fn.c_str());
            return false;
        }

        st.ds_opt.begin_frame();
        body_out.clear();
        body_out.reserve(raw_pkt.size() / 2 + 1024);
        bool has_lifecycle = false;
        if (!st.compile_stream(fc, body_out, false, has_lifecycle)) {
            fprintf(stderr, "[smrast_trace_compile] ERROR: failed compiling frame %s (fid=%llu)\n",
                    fn.c_str(), static_cast<unsigned long long>(fid));
            return false;
        }

        SmFramePipelineHint hint = st.hazard_opt.finish_frame(
            st.ds_opt.frame_mutated_slots(), st.ds_opt.frame_touched_slots(), has_lifecycle);
        if (hint.safe_depth <= 1u) out_stats.frames_depth1++;
        else out_stats.frames_depth2++;

        full_out.clear();
        full_out.reserve(28 + 9 + body_out.size());
        append_u64(full_out, magic);
        append_u64(full_out, fid);
        append_u32(full_out, is_gop);
        append_u32(full_out, r1);
        append_u32(full_out, r2);
        sm_encode_pipeline_hint(hint, full_out);
        append_raw(full_out, body_out.data(), body_out.size());

        out_stats.dst_raw_bytes += full_out.size();
        std::string out_fn = fn;
        if (out_fn.size() < 4 || out_fn.substr(out_fn.size() - 4) != ".zst") out_fn += ".zst";
        if (!st.zstd.write_zst_file(opts.dst_dir + "/" + out_fn, full_out, opts.zstd_level, &out_stats.dst_disk_bytes)) {
            fprintf(stderr, "[smrast_trace_compile] ERROR: failed writing %s\n", out_fn.c_str());
            return false;
        }

        out_stats.frames_compiled++;
        if (out_stats.frames_compiled == 1 || (out_stats.frames_compiled % 200) == 0 ||
            out_stats.frames_compiled == frame_files.size()) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("[smrast_trace_compile] %llu/%zu frames (%.1fs) | raw %.1f -> %.1f MB | spans %llu -> %llu | CopyDS %llu -> %llu\n",
                   static_cast<unsigned long long>(out_stats.frames_compiled), frame_files.size(), dt,
                   static_cast<double>(out_stats.src_raw_bytes) / (1024.0 * 1024.0),
                   static_cast<double>(out_stats.dst_raw_bytes) / (1024.0 * 1024.0),
                   static_cast<unsigned long long>(st.mem_opt.stat_input_writes),
                   static_cast<unsigned long long>(st.mem_opt.stat_output_spans),
                   static_cast<unsigned long long>(st.ds_opt.stat_copy_entries_in),
                   static_cast<unsigned long long>(st.ds_opt.stat_copy_entries_out));
            fflush(stdout);
        }
    }

    out_stats.mem_writes_in = st.mem_opt.stat_input_writes;
    out_stats.mem_xor_in = st.mem_opt.stat_input_xor_writes;
    out_stats.mem_bytes_in = st.mem_opt.stat_input_bytes;
    out_stats.upload_batches_out = st.mem_opt.stat_output_batches;
    out_stats.upload_spans_out = st.mem_opt.stat_output_spans;
    out_stats.upload_bytes_out = st.mem_opt.stat_output_bytes;
    out_stats.copy_ds_ops_in = st.ds_opt.stat_copy_ops_in;
    out_stats.copy_ds_entries_in = st.ds_opt.stat_copy_entries_in;
    out_stats.copy_ds_batches_out = st.ds_opt.stat_copy_batches_out;
    out_stats.copy_ds_entries_out = st.ds_opt.stat_copy_entries_out;
    out_stats.copy_ds_slots_noop = st.ds_opt.stat_copy_slots_noop;
    out_stats.submits_in = st.submits_in;
    out_stats.submits_flattened = st.submits_flattened;
    out_stats.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}
