#include "smrast_trace_compiler.h"
#include "smrast_calllog.h"
#include "smrast_seccmd.h"
#include "smrast/sync/sync_graph.h"
#include "smrast/trace/trace_scanner.h"
#include "smrast/trace/wire_decoder.h"
#include "smrast/common/checked_math.h"
#include <atomic>
#include <errno.h>
#include <set>
#include <sstream>

static_assert(SMCL_OP_UPLOAD_BATCH_CODE == SMCL_OP_UPLOAD_BATCH, "upload batch opcode mismatch");
static_assert(SMCL_OP_FRAME_PIPELINE_HINT_CODE == SMCL_OP_FRAME_PIPELINE_HINT, "pipeline hint opcode mismatch");

#include <algorithm>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

struct ZstdCodec {
    void* lib = nullptr;
    unsigned long long (*getFrameContentSize)(const void*, size_t) = nullptr;
    size_t (*decompress)(void*, size_t, const void*, size_t) = nullptr;
    void* (*createDCtx)() = nullptr;
    size_t (*freeDCtx)(void*) = nullptr;
    size_t (*dctxSetParam)(void*, int, int) = nullptr;
    size_t (*decompressDCtx)(void*, void*, size_t, const void*, size_t) = nullptr;
    size_t (*compress)(void*, size_t, const void*, size_t, int) = nullptr;
    void* (*createCCtx)() = nullptr;
    size_t (*freeCCtx)(void*) = nullptr;
    size_t (*cctxSetParam)(void*, int, int) = nullptr;
    size_t (*compress2)(void*, void*, size_t, const void*, size_t) = nullptr;
    size_t (*compressBound)(size_t) = nullptr;
    unsigned (*isError)(size_t) = nullptr;

    // Empirically verified libzstd >= 1.4 stable C ABI parameter IDs
    static constexpr int kCCompressionLevel = 100;
    static constexpr int kCWindowLog        = 101;
    static constexpr int kCEnableLdm        = 160;
    static constexpr int kCNbWorkers        = 400;
    static constexpr int kDWindowLogMax     = 100;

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
        createDCtx = reinterpret_cast<decltype(createDCtx)>(dlsym(lib, "ZSTD_createDCtx"));
        freeDCtx = reinterpret_cast<decltype(freeDCtx)>(dlsym(lib, "ZSTD_freeDCtx"));
        dctxSetParam = reinterpret_cast<decltype(dctxSetParam)>(dlsym(lib, "ZSTD_DCtx_setParameter"));
        decompressDCtx = reinterpret_cast<decltype(decompressDCtx)>(dlsym(lib, "ZSTD_decompressDCtx"));
        compress = reinterpret_cast<decltype(compress)>(dlsym(lib, "ZSTD_compress"));
        createCCtx = reinterpret_cast<decltype(createCCtx)>(dlsym(lib, "ZSTD_createCCtx"));
        freeCCtx = reinterpret_cast<decltype(freeCCtx)>(dlsym(lib, "ZSTD_freeCCtx"));
        cctxSetParam = reinterpret_cast<decltype(cctxSetParam)>(dlsym(lib, "ZSTD_CCtx_setParameter"));
        compress2 = reinterpret_cast<decltype(compress2)>(dlsym(lib, "ZSTD_compress2"));
        compressBound = reinterpret_cast<decltype(compressBound)>(dlsym(lib, "ZSTD_compressBound"));
        isError = reinterpret_cast<decltype(isError)>(dlsym(lib, "ZSTD_isError"));
        return getFrameContentSize && decompress && compress && compressBound && isError;
    }

    bool decompress_buf(const uint8_t* src, size_t src_len, std::vector<uint8_t>& out, size_t expected_raw) const {
        if (!src || src_len == 0u || !decompress) return false;
        out.resize(expected_raw);
        size_t r = 0u;
        if (createDCtx && freeDCtx && dctxSetParam && decompressDCtx) {
            void* dctx = createDCtx();
            if (dctx) {
                dctxSetParam(dctx, kDWindowLogMax, 29);
                r = decompressDCtx(dctx, out.data(), out.size(), src, src_len);
                freeDCtx(dctx);
            } else {
                r = decompress(out.data(), out.size(), src, src_len);
            }
        } else {
            r = decompress(out.data(), out.size(), src, src_len);
        }
        if (isError(r)) return false;
        out.resize(r);
        return true;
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
            size_t r = 0;
            if (createDCtx && freeDCtx && dctxSetParam && decompressDCtx) {
                void* dctx = createDCtx();
                if (dctx) {
                    dctxSetParam(dctx, kDWindowLogMax, 29);
                    r = decompressDCtx(dctx, out.data(), out.size(), raw.data(), raw.size());
                    freeDCtx(dctx);
                } else {
                    r = decompress(out.data(), out.size(), raw.data(), raw.size());
                }
            } else {
                r = decompress(out.data(), out.size(), raw.data(), raw.size());
            }
            if (isError(r)) return false;
            out.resize(r);
            return true;
        }
        out.swap(raw);
        return true;
    }

    bool write_zst_file(const std::string& path, const std::vector<uint8_t>& raw, int level,
                        uint64_t* out_disk_bytes = nullptr, int long_log = 0, int nb_workers = 0) const {
        if (!compress || !compressBound) return false;
        const size_t bound = compressBound(raw.size());
        std::vector<uint8_t> comp(bound);
        size_t csz = 0;
        if ((long_log > 0 || nb_workers > 1) && createCCtx && freeCCtx && cctxSetParam && compress2) {
            void* cctx = createCCtx();
            if (cctx) {
                cctxSetParam(cctx, kCCompressionLevel, level);
                if (long_log > 0) {
                    cctxSetParam(cctx, kCEnableLdm, 1);
                    cctxSetParam(cctx, kCWindowLog, long_log);
                }
                if (nb_workers > 1) cctxSetParam(cctx, kCNbWorkers, nb_workers);
                csz = compress2(cctx, comp.data(), comp.size(), raw.data(), raw.size());
                freeCCtx(cctx);
            } else {
                csz = compress(comp.data(), comp.size(), raw.data(), raw.size(), level);
            }
        } else {
            csz = compress(comp.data(), comp.size(), raw.data(), raw.size(), level);
        }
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

// Deterministic 128-bit content hash for rewritten compiled CB blobs (matches calllog hash style)
struct Hash128 { uint64_t h0, h1; };
inline Hash128 hash128_bytes(const uint8_t* data, size_t len) {
    uint64_t h0 = 0xCBF29CE484222325ull ^ (static_cast<uint64_t>(len) * 0x9E3779B97F4A7C15ull);
    uint64_t h1 = 0x84222325CBF29CE4ull ^ (static_cast<uint64_t>(len) * 0xBF58476D1CE4E5B9ull);
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t w = 0;
        std::memcpy(&w, data + i, 8);
        h0 ^= w; h0 *= 0x100000001B3ull; h0 ^= (h0 >> 31);
        h1 ^= (w ^ 0x94D049BB133111EBull); h1 *= 0x9E3779B185EBCA87ull; h1 ^= (h1 >> 29);
    }
    for (; i < len; ++i) {
        h0 ^= data[i]; h0 *= 0x100000001B3ull;
        h1 ^= static_cast<uint64_t>(data[i]) << 7; h1 *= 0x9E3779B185EBCA87ull;
    }
    h0 ^= h0 >> 33; h0 *= 0xFF51AFD7ED558CCDull; h0 ^= h0 >> 33;
    h1 ^= h1 >> 33; h1 *= 0xC4CEB9FE1A85EC53ull; h1 ^= h1 >> 33;
    // Tag high bit of h0 so compiled rewritten CB hashes never collide with raw capture hashes
    h0 |= 0x8000000000000000ull;
    return {h0, h1};
}

inline uint64_t cb_key(uint64_t h0, uint64_t h1) {
    return h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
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

std::string find_src_pool_file(const std::string& src_pool, const std::string& src_pool_compiled,
                               uint64_t h0, uint64_t h1, const char* ext) {
    std::string p = find_pool_file(src_pool, h0, h1, ext);
    if (!p.empty()) return p;
    if (!src_pool_compiled.empty()) {
        p = find_pool_file(src_pool_compiled, h0, h1, ext);
        if (!p.empty()) return p;
    }
    return {};
}

void emit_copy_ds_single_batch(const std::vector<SmCopyDsEntry>& batch, std::vector<uint8_t>& out) {
    if (batch.empty()) return;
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

bool mkdir_parents(const std::string& path) {
    if (path.empty()) return false;
    std::string cur;
    size_t i = 0;
    if (path[0] == '/') { cur = "/"; i = 1; }
    while (i < path.size()) {
        size_t slash = path.find('/', i);
        if (slash == std::string::npos) slash = path.size();
        std::string part = path.substr(i, slash - i);
        if (!part.empty()) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur += part;
            if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                return false;
            }
        }
        i = slash + 1;
    }
    return true;
}

void make_symlink_if_exists(const std::string& src_abs, const std::string& dst_link) {
    struct stat st{};
    if (stat(src_abs.c_str(), &st) != 0) return;
    unlink(dst_link.c_str());
    if (symlink(src_abs.c_str(), dst_link.c_str()) != 0) {
        fprintf(stderr, "[smrast_trace_compile] WARN: symlink %s -> %s failed\n", dst_link.c_str(), src_abs.c_str());
    }
}

// ============================================================================
// Pass 0: Global Pre-Scan Result (Reachability + Dynamic DS Classification)
// ============================================================================
struct GlobalPrescan {
    std::unordered_set<uint64_t> live_pipes;
    std::unordered_set<uint64_t> live_mods;
    std::unordered_set<uint64_t> bound_ds_ids;
    std::unordered_set<uint64_t> all_ds_ids;
    std::unordered_set<uint64_t> pingpong_ds_ids;
    std::unordered_map<uint64_t, uint64_t> pingpong_remap; // orig -> clone
    std::vector<bool> frame_can_pingpong; // true iff frame has 0 lifecycle ops & 0 non-pingpong bound DS writes
    std::vector<uint16_t> frame_safe_depth; // exact proven inter-frame DS hazard depth (1..3)

    bool run(const std::string& src_abs, const std::string& pool_dir, const std::string& src_pool_compiled,
             const ZstdCodec& zstd, const std::vector<std::string>& init_chunk_files,
             const std::vector<std::string>& frame_files, bool want_prune, bool want_rename) {
        frame_can_pingpong.assign(frame_files.size(), false);
        frame_safe_depth.assign(frame_files.size(), 1u);
        if (!want_prune && !want_rename) return true;

        std::unordered_map<uint64_t, std::vector<uint64_t>> pipe_to_mods;
        std::unordered_map<uint64_t, std::vector<uint64_t>> pipe_to_libs;
        std::unordered_map<uint64_t, uint32_t> ds_copy_dst_frames;
        std::unordered_map<uint64_t, uint32_t> ds_copy_src_frames;
        std::unordered_map<uint64_t, uint32_t> ds_upd_dst_frames;
        std::vector<std::pair<uint64_t, uint64_t>> unique_cbs;
        std::unordered_set<uint64_t> seen_cb_keys;
        std::vector<std::unordered_set<uint64_t>> frame_written_ds(frame_files.size());
        std::vector<std::vector<uint64_t>> frame_cb_keys(frame_files.size());
        std::vector<bool> frame_has_lc(frame_files.size(), false);
        std::vector<bool> frame_has_sparse(frame_files.size(), false);

        auto scan_stream = [&](Cursor& c, int frame_idx) -> bool {
            std::unordered_set<uint64_t> f_cdst, f_csrc, f_udst;
            while (c.ok && c.off < c.len) {
                uint8_t op = c.u8();
                switch (op) {
                    case SMCL_OP_ALLOC_MEM: c.bytes(24); if (frame_idx >= 0) frame_has_lc[frame_idx] = true; break;
                    case SMCL_OP_ALLOC_MEM_V2: c.bytes(52); if (frame_idx >= 0) frame_has_lc[frame_idx] = true; break;
                    case SMCL_OP_FREE_MEM: c.bytes(8); if (frame_idx >= 0) frame_has_lc[frame_idx] = true; break;
                    case SMCL_OP_DESTROY_OBJ: c.bytes(9); if (frame_idx >= 0) frame_has_lc[frame_idx] = true; break;
                    case SMCL_OP_CREATE_BUFFER: c.bytes(24); if (frame_idx >= 0) frame_has_lc[frame_idx] = true; break;
                    case SMCL_OP_CREATE_BUFFER_V2: c.bytes(36); if (frame_idx >= 0) frame_has_lc[frame_idx] = true; break;
                    case SMCL_OP_BIND_BUF_MEM:
                    case SMCL_OP_GET_BDA:
                    case SMCL_OP_BIND_IMG_MEM:
                    case SMCL_OP_GET_AS_BDA: c.bytes(24); if (frame_idx >= 0) frame_has_lc[frame_idx] = true; break;
                    case SMCL_OP_CREATE_IMAGE: c.bytes(52); if (frame_idx >= 0) frame_has_lc[frame_idx] = true; break;
                    case SMCL_OP_CREATE_IMAGE_V2: { c.bytes(52); uint32_t vfc = c.u32(); c.bytes(static_cast<size_t>(vfc) * sizeof(VkFormat)); if (frame_idx >= 0) frame_has_lc[frame_idx] = true; break; }
                    case SMCL_OP_CREATE_SWAPCHAIN_IMG: c.bytes(20); if (frame_idx >= 0) frame_has_lc[frame_idx] = true; break;
                    case SMCL_OP_CREATE_IMG_VIEW: c.bytes(48); if (frame_idx >= 0) frame_has_lc[frame_idx] = true; break;
                    case SMCL_OP_CREATE_IMG_VIEW_V2: {
                        c.bytes(48); uint8_t em = c.u8();
                        if (em & 1u) c.bytes(4);
                        if (em & 2u) c.bytes(4);
                        if (em & 4u) c.bytes(8);
                        if (frame_idx >= 0) frame_has_lc[frame_idx] = true;
                        break;
                    }
                    case SMCL_OP_CREATE_BUF_VIEW: c.bytes(36); if (frame_idx >= 0) frame_has_lc[frame_idx] = true; break;
                    case SMCL_OP_CREATE_BUF_VIEW_V2: c.bytes(44); if (frame_idx >= 0) frame_has_lc[frame_idx] = true; break;
                    case SMCL_OP_CREATE_SAMPLER: c.bytes(8 + sizeof(VkSamplerCreateInfo)); if (frame_idx >= 0) frame_has_lc[frame_idx] = true; break;
                    case SMCL_OP_CREATE_SAMPLER_V2: {
                        c.bytes(8 + sizeof(VkSamplerCreateInfo)); uint8_t em = c.u8();
                        if (em & 1u) c.bytes(sizeof(VkClearColorValue) + 4);
                        if (em & 2u) c.bytes(4);
                        if (frame_idx >= 0) frame_has_lc[frame_idx] = true;
                        break;
                    }
                    case SMCL_OP_SHADER_MODULE: c.bytes(28); break;
                    case SMCL_OP_CREATE_DSL: { c.bytes(12); uint32_t cnt = c.u32(); c.bytes(static_cast<size_t>(cnt) * 16u); if (frame_idx >= 0) frame_has_lc[frame_idx] = true; break; }
                    case SMCL_OP_CREATE_DSL_V2: {
                        c.bytes(12); uint32_t cnt = c.u32();
                        for (uint32_t i = 0; i < cnt && c.ok; ++i) { c.bytes(8); uint32_t dc = c.u32(); c.bytes(4); if (c.u8()) c.bytes(static_cast<size_t>(dc) * 8u); }
                        uint32_t bfc = c.u32(); c.bytes(static_cast<size_t>(bfc) * 4u);
                        uint32_t mlc = c.u32();
                        for (uint32_t i = 0; i < mlc && c.ok; ++i) { uint32_t tc = c.u32(); c.bytes(static_cast<size_t>(tc) * 4u); }
                        if (frame_idx >= 0) frame_has_lc[frame_idx] = true;
                        break;
                    }
                    case SMCL_OP_CREATE_PIPE_LAYOUT: {
                        c.bytes(8); uint32_t sc = c.u32(); c.bytes(static_cast<size_t>(sc) * 8u);
                        uint32_t pc = c.u32(); c.bytes(static_cast<size_t>(pc) * sizeof(VkPushConstantRange));
                        break;
                    }
                    case SMCL_OP_CREATE_RENDER_PASS:
                    case SMCL_OP_CREATE_RENDER_PASS_V2: {
                        const bool is_v2 = (op == SMCL_OP_CREATE_RENDER_PASS_V2);
                        c.bytes(8); uint32_t ac = c.u32(); c.bytes(static_cast<size_t>(ac) * sizeof(VkAttachmentDescription));
                        uint32_t sc = c.u32();
                        for (uint32_t s = 0; s < sc && c.ok; ++s) {
                            uint32_t cc = c.u32(); c.bytes(static_cast<size_t>(cc) * sizeof(VkAttachmentReference));
                            if (is_v2 && c.u32()) c.bytes(static_cast<size_t>(cc) * sizeof(VkAttachmentReference));
                            if (c.u32()) c.bytes(sizeof(VkAttachmentReference));
                            uint32_t ic = c.u32(); c.bytes(static_cast<size_t>(ic) * sizeof(VkAttachmentReference));
                        }
                        if (is_v2) {
                            uint32_t dc = c.u32(); c.bytes(static_cast<size_t>(dc) * sizeof(VkSubpassDependency));
                        }
                        break;
                    }
                    case SMCL_OP_CREATE_FRAMEBUFFER: { c.bytes(28); uint32_t ac = c.u32(); c.bytes(static_cast<size_t>(ac) * 8u); if (frame_idx >= 0) frame_has_lc[frame_idx] = true; break; }
                    case SMCL_OP_CREATE_GFX_PIPE:
                    case SMCL_OP_CREATE_GFX_PIPE_V2: {
                        uint64_t pid = c.u64(); c.bytes(20);
                        uint32_t stc = c.u32();
                        auto& mv = pipe_to_mods[pid];
                        for (uint32_t i = 0; i < stc && c.ok; ++i) {
                            (void)c.u32(); uint64_t mid = c.u64(); if (mid) mv.push_back(mid);
                            c.skip_str(); skip_stage_extras(c);
                        }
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
                            if (em & (1u << 1)) c.bytes(4);
                            if (em & (1u << 2)) { uint32_t vc = c.u32(); c.bytes(static_cast<size_t>(vc) * sizeof(VkVertexInputBindingDivisorDescriptionEXT)); }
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
                    case SMCL_OP_CREATE_COMP_PIPE: {
                        uint64_t pid = c.u64(); (void)c.u64(); uint64_t mid = c.u64();
                        auto& mv = pipe_to_mods[pid];
                        if (mid) mv.push_back(mid);
                        c.skip_str(); skip_stage_extras(c);
                        break;
                    }
                    case SMCL_OP_ALLOC_DS: {
                        uint64_t dsid = c.u64(); c.bytes(8);
                        all_ds_ids.insert(dsid);
                        if (frame_idx >= 0) frame_has_lc[frame_idx] = true;
                        break;
                    }
                    case SMCL_OP_ALLOC_DS_V2: {
                        uint64_t dsid = c.u64(); c.bytes(12);
                        all_ds_ids.insert(dsid);
                        if (frame_idx >= 0) frame_has_lc[frame_idx] = true;
                        break;
                    }
                    case SMCL_OP_UPDATE_DS: {
                        uint32_t wc = c.u32();
                        for (uint32_t i = 0; i < wc && c.ok; ++i) {
                            uint64_t dsid = c.u64(); c.bytes(8); uint32_t dc = c.u32(); c.bytes(4); uint8_t kind = c.u8();
                            f_udst.insert(dsid);
                            if (frame_idx >= 0) frame_written_ds[frame_idx].insert(dsid);
                            if (kind == 1) c.bytes(static_cast<size_t>(dc) * 24u);
                            else if (kind == 2) c.bytes(static_cast<size_t>(dc) * 20u);
                            else if (kind == 3 || kind == 4) c.bytes(static_cast<size_t>(dc) * 8u);
                        }
                        break;
                    }
                    case SMCL_OP_COPY_DS: {
                        uint32_t cc = c.u32();
                        for (uint32_t i = 0; i < cc && c.ok; ++i) {
                            uint64_t ss = c.u64(); c.bytes(8);
                            uint64_t ds = c.u64(); c.bytes(12);
                            f_csrc.insert(ss);
                            f_cdst.insert(ds);
                            if (frame_idx >= 0) frame_written_ds[frame_idx].insert(ds);
                        }
                        break;
                    }
                    case SMCL_OP_BUF_DELTA:
                    case SMCL_OP_BUF_DELTA_XOR: { c.bytes(16); uint32_t sl = c.u32(); c.bytes(sl); break; }
                    case SMCL_OP_POOL_BLOB_REF: c.bytes(40); break;
                    case SMCL_OP_POOL_CHUNKS_REF: { c.bytes(16); uint32_t cc = c.u32(); c.bytes(static_cast<size_t>(cc) * 20u); break; }
                    case SMCL_OP_CREATE_QUERY_POOL: c.bytes(24); if (frame_idx >= 0) frame_has_lc[frame_idx] = true; break;
                    case SMCL_OP_HOST_RESET_QPOOL: c.bytes(16); break;
                    case SMCL_OP_CREATE_AS: c.bytes(48); if (frame_idx >= 0) frame_has_lc[frame_idx] = true; break;
                    case SMCL_OP_CREATE_RT_PIPE:
                    case SMCL_OP_CREATE_RT_PIPE_V2: {
                        uint64_t pid = c.u64(); c.bytes(16);
                        uint32_t stc = c.u32();
                        auto& mv = pipe_to_mods[pid];
                        for (uint32_t i = 0; i < stc && c.ok; ++i) {
                            (void)c.u32(); uint64_t mid = c.u64(); if (mid) mv.push_back(mid);
                            c.skip_str(); skip_stage_extras(c);
                        }
                        uint32_t grc = c.u32(); c.bytes(static_cast<size_t>(grc) * 20u);
                        uint32_t dsc = c.u32(); c.bytes(static_cast<size_t>(dsc) * sizeof(VkDynamicState));
                        if (op == SMCL_OP_CREATE_RT_PIPE_V2) {
                            if (c.u8()) c.bytes(8);
                            uint32_t lc = c.u32();
                            auto& lv = pipe_to_libs[pid];
                            for (uint32_t li = 0; li < lc && c.ok; ++li) {
                                uint64_t lid = c.u64();
                                if (lid) lv.push_back(lid);
                            }
                        }
                        break;
                    }
                    case SMCL_OP_RT_GROUP_HANDLES: {
                        uint64_t pid = c.u64(); live_pipes.insert(pid);
                        c.bytes(4); uint32_t gc = c.u32(), hsz = c.u32(); c.bytes(static_cast<size_t>(gc) * hsz);
                        break;
                    }
                    case SMCL_OP_CREATE_MICROMAP: c.bytes(48); if (frame_idx >= 0) frame_has_lc[frame_idx] = true; break;
                    case SMCL_OP_CREATE_SEMAPHORE: c.bytes(17); if (frame_idx >= 0) frame_has_lc[frame_idx] = true; break;
                    case SMCL_OP_HOST_SIGNAL_SEM: c.bytes(16); break;
                    case SMCL_OP_SUBMIT_CB_POOL: {
                        uint64_t h0 = c.u64(), h1 = c.u64(); (void)c.u32();
                        const uint64_t ck = cb_key(h0, h1);
                        if (seen_cb_keys.insert(ck).second) unique_cbs.push_back({h0, h1});
                        if (frame_idx >= 0) frame_cb_keys[frame_idx].push_back(ck);
                        break;
                    }
                    case SMCL_OP_REGISTER_QUEUE: c.bytes(25); break;
                    case SMCL_OP_SUBMIT_COMMIT: c.bytes(12); break;
                    case SMCL_OP_HOST_WAIT_SYNC: c.bytes(21); break;
                    case SMCL_OP_ACQUIRE_SYNC: c.bytes(32); break;
                    case SMCL_OP_PRESENT_SYNC: { c.bytes(24); uint32_t wc = c.u32(); if (!c.ok || wc > (c.len - c.off) / 8u) { c.ok = false; break; } c.bytes(static_cast<size_t>(wc) * 8u); break; }
                    case SMCL_OP_SUBMIT_MQ: {
                        (void)c.u8();
                        uint32_t wc = c.u32(); c.bytes(static_cast<size_t>(wc) * 24u);
                        uint32_t cc = c.u32();
                        for (uint32_t i = 0; i < cc && c.ok; ++i) {
                            uint64_t h0 = c.u64(), h1 = c.u64(); (void)c.u32();
                            const uint64_t ck = cb_key(h0, h1);
                            if (seen_cb_keys.insert(ck).second) unique_cbs.push_back({h0, h1});
                            if (frame_idx >= 0) frame_cb_keys[frame_idx].push_back(ck);
                        }
                        uint32_t sc = c.u32(); c.bytes(static_cast<size_t>(sc) * 24u);
                        break;
                    }
                    case SMCL_OP_SUBMIT_MQ_V2: {
                        c.bytes(18);
                        uint32_t wc = c.u32(); c.bytes(static_cast<size_t>(wc) * 25u);
                        uint32_t cc = c.u32();
                        for (uint32_t i = 0; i < cc && c.ok; ++i) {
                            uint64_t h0 = c.u64(), h1 = c.u64(); (void)c.u32();
                            const uint64_t ck = cb_key(h0, h1);
                            if (seen_cb_keys.insert(ck).second) unique_cbs.push_back({h0, h1});
                            if (frame_idx >= 0) frame_cb_keys[frame_idx].push_back(ck);
                        }
                        uint32_t sc = c.u32(); c.bytes(static_cast<size_t>(sc) * 25u);
                        break;
                    }
                    case SMCL_OP_QUEUE_BIND_SPARSE: {
                        uint32_t ic = c.u32();
                        for (uint32_t i = 0; i < ic && c.ok; ++i) {
                            uint32_t bbc = c.u32(); for (uint32_t j = 0; j < bbc && c.ok; ++j) { c.bytes(8); uint32_t bc = c.u32(); c.bytes(static_cast<size_t>(bc) * 36u); }
                            uint32_t ioc = c.u32(); for (uint32_t j = 0; j < ioc && c.ok; ++j) { c.bytes(8); uint32_t bc = c.u32(); c.bytes(static_cast<size_t>(bc) * 36u); }
                            uint32_t ibc = c.u32(); for (uint32_t j = 0; j < ibc && c.ok; ++j) { c.bytes(8); uint32_t bc = c.u32(); c.bytes(static_cast<size_t>(bc) * (sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u)); }
                        }
                        if (frame_idx >= 0) { frame_has_lc[frame_idx] = true; frame_has_sparse[frame_idx] = true; }
                        break;
                    }
                    case SMCL_OP_BIND_SPARSE_MQ: {
                        (void)c.u8();
                        uint32_t wc = c.u32(); c.bytes(static_cast<size_t>(wc) * 16u);
                        uint32_t sc = c.u32(); c.bytes(static_cast<size_t>(sc) * 16u);
                        uint32_t ic = c.u32();
                        for (uint32_t i = 0; i < ic && c.ok; ++i) {
                            uint32_t bbc = c.u32(); for (uint32_t j = 0; j < bbc && c.ok; ++j) { c.bytes(8); uint32_t bc = c.u32(); c.bytes(static_cast<size_t>(bc) * 36u); }
                            uint32_t ioc = c.u32(); for (uint32_t j = 0; j < ioc && c.ok; ++j) { c.bytes(8); uint32_t bc = c.u32(); c.bytes(static_cast<size_t>(bc) * 36u); }
                            uint32_t ibc = c.u32(); for (uint32_t j = 0; j < ibc && c.ok; ++j) { c.bytes(8); uint32_t bc = c.u32(); c.bytes(static_cast<size_t>(bc) * (sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u)); }
                        }
                        if (frame_idx >= 0) { frame_has_lc[frame_idx] = true; frame_has_sparse[frame_idx] = true; }
                        break;
                    }
                    case SMCL_OP_PRESENT: c.bytes(20); break;
                    case SMCL_OP_PRESENT_V2: c.bytes(40); break;
                    case SMCL_OP_UPLOAD_BATCH: {
                        c.bytes(3); uint32_t mcnt = c.u32(); uint32_t tpay = c.u32();
                        for (uint32_t m = 0; m < mcnt && c.ok; ++m) { c.bytes(8); uint32_t scnt = c.u32(); c.bytes(static_cast<size_t>(scnt) * 12u); }
                        c.bytes(tpay);
                        break;
                    }
                    case SMCL_OP_FRAME_PIPELINE_HINT: c.bytes(8); break;
                    case SMCL_OP_COPY_BUF: { c.bytes(16); uint32_t rc = c.u32(); c.bytes(static_cast<size_t>(rc) * 24u); break; }
                    case SMCL_OP_COPY_BUF_TO_IMG: { c.bytes(16); uint32_t rc = c.u32(); c.bytes(static_cast<size_t>(rc) * 20u); break; }
                    case SMCL_OP_BEGIN_RENDERING: c.bytes(12); break;
                    case SMCL_OP_END_RENDERING: break;
                    case SMCL_OP_BIND_PIPE: c.bytes(9); break;
                    case SMCL_OP_DRAW: case SMCL_OP_DRAW_IDX: c.bytes(20); break;
                    case SMCL_OP_DRAW_IND: case SMCL_OP_DRAW_IDX_IND: c.bytes(36); break;
                    case SMCL_OP_DISPATCH: c.bytes(12); break;
                    case SMCL_OP_DISPATCH_IND: c.bytes(16); break;
                    case SMCL_OP_REPEAT_RP_BLOCK: c.bytes(12); break;
                    default: return false;
                }
            }
            for (uint64_t id : f_cdst) ds_copy_dst_frames[id]++;
            for (uint64_t id : f_csrc) ds_copy_src_frames[id]++;
            for (uint64_t id : f_udst) ds_upd_dst_frames[id]++;
            return c.ok;
        };

        auto t0 = std::chrono::steady_clock::now();
        // Scan init.smcl(.zst) and any prefix-trimmed init_p*.smcl(.zst) chunks
        {
            std::string ip = src_abs + "/init.smcl.zst";
            struct stat ist{};
            if (stat(ip.c_str(), &ist) != 0) ip = src_abs + "/init.smcl";
            std::vector<uint8_t> pkt;
            if (stat(ip.c_str(), &ist) == 0 && zstd.read_file(ip, pkt) && pkt.size() >= 16) {
                Cursor ic{pkt.data(), pkt.size(), 16, true};
                if (!scan_stream(ic, -1)) return false;
            }
            for (const auto& icf : init_chunk_files) {
                pkt.clear();
                if (!zstd.read_file(src_abs + "/" + icf, pkt) || pkt.size() < 16) return false;
                Cursor ic{pkt.data(), pkt.size(), 16, true};
                if (!scan_stream(ic, -1)) return false;
            }
        }
        // Scan all frame files
        std::vector<uint8_t> pkt;
        for (size_t idx = 0; idx < frame_files.size(); ++idx) {
            pkt.clear();
            if (!zstd.read_file(src_abs + "/" + frame_files[idx], pkt) || pkt.size() < 28) return false;
            Cursor fc{pkt.data(), pkt.size(), 28, true};
            if (!scan_stream(fc, static_cast<int>(idx))) return false;
        }
        // Scan every unique CB blob ONCE (parallelized across worker threads for large traces)
        std::unordered_map<uint64_t, std::vector<uint64_t>> cb_bound_ds;
        cb_bound_ds.reserve(unique_cbs.size());
        const size_t n_cbs = unique_cbs.size();
        const unsigned hw_t = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
        const unsigned n_thr = (n_cbs >= 256u) ? hw_t : 1u;
        if (n_thr <= 1u) {
            std::vector<uint8_t> cb_bin;
            std::unordered_set<uint64_t> tmp_cb_ds;
            for (const auto& h : unique_cbs) {
                std::string pf = find_src_pool_file(pool_dir, src_pool_compiled, h.first, h.second, "cb");
                if (pf.empty()) continue;
                cb_bin.clear();
                if (zstd.read_file(pf, cb_bin)) {
                    tmp_cb_ds.clear();
                    sm_scan_and_rewrite_cb_blob(cb_bin.data(), cb_bin.size(), &live_pipes, &tmp_cb_ds, nullptr, nullptr);
                    if (!tmp_cb_ds.empty()) {
                        auto& vec = cb_bound_ds[cb_key(h.first, h.second)];
                        vec.reserve(tmp_cb_ds.size());
                        for (uint64_t d : tmp_cb_ds) {
                            bound_ds_ids.insert(d);
                            vec.push_back(d);
                        }
                    }
                }
            }
        } else {
            struct CbWorkerOut {
                std::unordered_set<uint64_t> pipes;
                std::vector<std::pair<uint64_t, std::vector<uint64_t>>> ds_rows;
            };
            std::vector<CbWorkerOut> wouts(n_thr);
            std::vector<std::thread> threads;
            threads.reserve(n_thr);
            for (unsigned t = 0; t < n_thr; ++t) {
                threads.emplace_back([&, t]() {
                    const size_t lo = (n_cbs * t) / n_thr;
                    const size_t hi = (n_cbs * (t + 1u)) / n_thr;
                    auto& wo = wouts[t];
                    std::vector<uint8_t> cb_bin;
                    std::unordered_set<uint64_t> tmp_cb_ds;
                    for (size_t i = lo; i < hi; ++i) {
                        const auto& h = unique_cbs[i];
                        std::string pf = find_src_pool_file(pool_dir, src_pool_compiled, h.first, h.second, "cb");
                        if (pf.empty()) continue;
                        cb_bin.clear();
                        if (zstd.read_file(pf, cb_bin)) {
                            tmp_cb_ds.clear();
                            sm_scan_and_rewrite_cb_blob(cb_bin.data(), cb_bin.size(), &wo.pipes, &tmp_cb_ds, nullptr, nullptr);
                            if (!tmp_cb_ds.empty()) {
                                std::vector<uint64_t> vec(tmp_cb_ds.begin(), tmp_cb_ds.end());
                                wo.ds_rows.push_back({cb_key(h.first, h.second), std::move(vec)});
                            }
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
            for (auto& wo : wouts) {
                live_pipes.insert(wo.pipes.begin(), wo.pipes.end());
                for (auto& row : wo.ds_rows) {
                    for (uint64_t d : row.second) bound_ds_ids.insert(d);
                    cb_bound_ds[row.first] = std::move(row.second);
                }
            }
        }
        // Transitively retain RT library pipelines referenced by live linked RT pipelines
        if (!pipe_to_libs.empty()) {
            std::vector<uint64_t> q(live_pipes.begin(), live_pipes.end());
            for (size_t qi = 0; qi < q.size(); ++qi) {
                auto it = pipe_to_libs.find(q[qi]);
                if (it == pipe_to_libs.end()) continue;
                for (uint64_t lid : it->second) {
                    if (live_pipes.insert(lid).second) q.push_back(lid);
                }
            }
        }
        // Derive live_mods from live_pipes
        for (uint64_t pid : live_pipes) {
            auto it = pipe_to_mods.find(pid);
            if (it != pipe_to_mods.end()) {
                for (uint64_t mid : it->second) live_mods.insert(mid);
            }
        }
        // Identify dynamic bound descriptor sets eligible for 2-bank ping-pong renaming
        // (supports both COPY_DS and UPDATE_DS targets as long as the set is never a COPY_DS source)
        if (want_rename) {
            size_t pp_logged = 0, ex_logged = 0, ex_total = 0;
            for (uint64_t dsid : bound_ds_ids) {
                const uint32_t cd = ds_copy_dst_frames[dsid];
                const uint32_t cs = ds_copy_src_frames[dsid];
                const uint32_t ud = ds_upd_dst_frames[dsid];
                if ((cd >= 2u || ud >= 2u) && cs == 0u) {
                    uint64_t cid = dsid ^ 0x4000000000000000ull;
                    while (cid == 0 || all_ds_ids.count(cid) != 0 || pingpong_ds_ids.count(cid) != 0) {
                        cid ^= 0x1000000000000000ull;
                        cid += 0x100ull;
                    }
                    pingpong_ds_ids.insert(dsid);
                    pingpong_remap[dsid] = cid;
                    all_ds_ids.insert(cid);
                    if (pp_logged++ < 16u) {
                        printf("[smrast_trace_compile]   pingpong DS 0x%llx -> clone 0x%llx (copy_dst=%u, upd_dst=%u, copy_src=%u)\n",
                               static_cast<unsigned long long>(dsid), static_cast<unsigned long long>(cid), cd, ud, cs);
                    }
                } else if (cd > 0u || ud > 0u) {
                    ex_total++;
                    if (ex_logged++ < 16u) {
                        printf("[smrast_trace_compile]   static/excluded bound DS 0x%llx (copy_dst=%u, upd_dst=%u, copy_src=%u)\n",
                               static_cast<unsigned long long>(dsid), cd, ud, cs);
                    }
                }
            }
            if (pp_logged > 16u || ex_total > 16u) {
                printf("[smrast_trace_compile]   (pingpong DS total=%zu, excluded bound DS total=%zu)\n", pingpong_ds_ids.size(), ex_total);
            }
            size_t can_pp_cnt = 0;
            for (size_t idx = 0; idx < frame_files.size(); ++idx) {
                if (frame_has_lc[idx]) { frame_can_pingpong[idx] = false; continue; }
                bool ok = true;
                for (uint64_t wds : frame_written_ds[idx]) {
                    // Writing to an unbound CPU-only src_set is safe; writing to a bound non-pingpong DS forces depth=1
                    if (bound_ds_ids.count(wds) != 0 && pingpong_ds_ids.count(wds) == 0) {
                        ok = false; break;
                    }
                }
                frame_can_pingpong[idx] = ok && !pingpong_ds_ids.empty();
                if (frame_can_pingpong[idx]) can_pp_cnt++;
            }
            printf("[smrast_trace_compile]   eligible ping-pong frames: %zu/%zu\n", can_pp_cnt, frame_files.size());
            if (can_pp_cnt == 0u && !pingpong_remap.empty()) {
                printf("[smrast_trace_compile]   0 eligible ping-pong frames -> skipping %zu unused Bank-1 DS clones\n",
                       pingpong_remap.size());
                pingpong_ds_ids.clear();
                pingpong_remap.clear();
            }
        }
        // Exact inter-frame DS WAR hazard distance per frame (1..3):
        // Frame idx conflicts with in-flight frame (idx - d) iff idx mutates a non-pingpong DS bound in (idx - d)
        // or performs live sparse page-table updates. Deferred destroys & timeline-ordered uploads are ring-safe.
        {
            std::vector<std::unordered_set<uint64_t>> frame_bound_ds(frame_files.size());
            for (size_t idx = 0; idx < frame_files.size(); ++idx) {
                for (uint64_t ck : frame_cb_keys[idx]) {
                    auto it = cb_bound_ds.find(ck);
                    if (it != cb_bound_ds.end()) {
                        for (uint64_t d : it->second) frame_bound_ds[idx].insert(d);
                    }
                }
            }
            for (size_t idx = 0; idx < frame_files.size(); ++idx) {
                if (frame_has_sparse[idx]) {
                    frame_safe_depth[idx] = 1u;
                    continue;
                }
                auto conflicts_with = [&](size_t prev_idx) -> bool {
                    if (frame_has_sparse[prev_idx]) return true;
                    const auto& pbound = frame_bound_ds[prev_idx];
                    if (pbound.empty()) return false;
                    for (uint64_t wds : frame_written_ds[idx]) {
                        if (pingpong_ds_ids.count(wds) != 0) continue;
                        if (pbound.count(wds) != 0) return true;
                    }
                    return false;
                };
                uint16_t sd = 3u;
                if (idx >= 1u && conflicts_with(idx - 1u)) {
                    sd = 1u;
                } else if (idx >= 2u && conflicts_with(idx - 2u)) {
                    sd = 2u;
                }
                frame_safe_depth[idx] = sd;
            }
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[smrast_trace_compile] Prescan done in %.1fs: unique_cbs=%zu, live_pipes=%zu/%zu, live_mods=%zu, pingpong_ds=%zu\n",
               dt, unique_cbs.size(), live_pipes.size(), pipe_to_mods.size(), live_mods.size(), pingpong_ds_ids.size());
        fflush(stdout);
        return true;
    }
};

struct TraceCompileState {
    SmTraceCompileOptions opts;
    ZstdCodec zstd;
    std::string pool_dir;
    std::string src_pool_compiled_dir;
    std::string pool_compiled_dir;
    SmWriteCoalescer mem_opt;
    SmDescStateTracker ds_opt;
    SmCrossFrameHazardTracker hazard_opt;
    SmDescPingPongBank pingpong;
    GlobalPrescan prescan;

    uint8_t active_lanes_since_upload = 0x7u;
    std::unordered_map<uint64_t, uint64_t> sem_values;
    std::unordered_map<uint64_t, uint8_t> sem_types;
    std::unordered_map<uint64_t, uint32_t> bin_sem_tokens;
    std::unordered_set<uint64_t> gpu_writable_bufs;
    std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> buf_to_mem; // buf_id -> (mem_id, mem_off)
    uint64_t submits_unflattened = 0;

    // Cache of Bank-1 rewritten CB hashes: orig cb_key -> {new_h0, new_h1, raw_len}
    struct RewrittenCb { uint64_t h0; uint64_t h1; uint32_t raw_len; };
    std::unordered_map<uint64_t, RewrittenCb> rewritten_cb_cache;
    std::unordered_set<uint64_t> written_compiled_cbs;
    std::unordered_map<uint64_t, std::vector<uint8_t>> inmem_compiled_cbs;

    struct PoolCache {
        std::unordered_map<uint64_t, std::vector<uint8_t>> map;
        size_t bytes = 0;
        static constexpr size_t MAX_BYTES = 256ull * 1024ull * 1024ull;

        const std::vector<uint8_t>* get(const std::string& pdir, const std::string& pdir_comp, const ZstdCodec& z,
                                        uint64_t h0, uint64_t h1, const char* ext) {
            uint64_t k = cb_key(h0, h1);
            auto it = map.find(k);
            if (it != map.end()) return &it->second;
            std::string pf = find_src_pool_file(pdir, pdir_comp, h0, h1, ext);
            if (pf.empty()) return nullptr;
            std::vector<uint8_t> blob;
            if (!z.read_file(pf, blob)) return nullptr;
            if (bytes + blob.size() > MAX_BYTES) { map.clear(); bytes = 0; }
            bytes += blob.size();
            auto ins = map.emplace(k, std::move(blob));
            return &ins.first->second;
        }
    } pool_cache;

    uint64_t submits_in = 0;
    uint64_t submits_flattened = 0;
    uint64_t pipes_total = 0;
    uint64_t pipes_pruned = 0;
    uint64_t mods_total = 0;
    uint64_t mods_pruned = 0;
    uint64_t cbs_rewritten = 0;
    uint64_t compiled_cb_disk_bytes = 0;
    bool pingpong_active = false;
    uint8_t cur_bank = 0u;
    uint8_t prev_frame_bank = 0u;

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

    // Flush pending CopyDS (and emit Bank[1-cur_bank] -> Bank[cur_bank] catchup copies if pingpong active!)
    void flush_copy_ds_epoch(std::vector<uint8_t>& out, bool for_submit) {
        const bool has_pending = (opts.optimize_copy_ds && ds_opt.has_pending_copies());
        if (!has_pending && (!pingpong_active || !for_submit)) return;

        std::vector<std::vector<SmCopyDsEntry>> flushed;
        if (has_pending) ds_opt.flush_copies(flushed);

        if (!pingpong_active) {
            for (const auto& b : flushed) emit_copy_ds_single_batch(b, out);
            return;
        }

        // Build set of slots about to be overwritten in the first flushed batch so catchup skips them!
        std::unordered_map<uint64_t, std::unordered_set<uint64_t>> skip_slots;
        if (!flushed.empty()) {
            for (const auto& e : flushed[0]) {
                if (!pingpong.is_pingpong_set(e.dst_set)) continue;
                auto& sset = skip_slots[e.dst_set];
                for (uint32_t k = 0; k < e.count; ++k) {
                    sset.insert((static_cast<uint64_t>(e.dst_binding) << 32) | static_cast<uint64_t>(e.dst_elem + k));
                }
            }
        }

        std::vector<SmCopyDsEntry> catchup;
        pingpong.emit_catchup_copies(skip_slots, catchup);

        if (flushed.empty()) {
            if (!catchup.empty()) emit_copy_ds_single_batch(catchup, out);
            return;
        }

        for (size_t bi = 0; bi < flushed.size(); ++bi) {
            std::vector<SmCopyDsEntry> out_batch;
            if (bi == 0 && !catchup.empty()) {
                out_batch.reserve(catchup.size() + flushed[bi].size());
                out_batch.insert(out_batch.end(), catchup.begin(), catchup.end());
            } else {
                out_batch.reserve(flushed[bi].size());
            }
            for (auto e : flushed[bi]) {
                const uint64_t orig_dst = e.dst_set;
                if (pingpong.is_pingpong_set(orig_dst)) {
                    for (uint32_t k = 0; k < e.count; ++k) {
                        pingpong.mark_mutated(orig_dst, e.dst_binding, e.dst_elem + k);
                    }
                    e.dst_set = pingpong.bank_ds_id(orig_dst, cur_bank);
                }
                if (pingpong.is_pingpong_set(e.src_set)) {
                    e.src_set = pingpong.bank_ds_id(e.src_set, cur_bank);
                }
                out_batch.push_back(e);
            }
            emit_copy_ds_single_batch(out_batch, out);
        }
    }

    void flush_all_pending(std::vector<uint8_t>& out, bool for_submit = false) {
        flush_mem_epoch(out);
        flush_copy_ds_epoch(out, for_submit);
    }

    // Rewrite a CB hash reference for Bank 1 (returns original hash if unchanged or Bank 0)
    RewrittenCb maybe_rewrite_cb(uint64_t h0, uint64_t h1, uint32_t rlen) {
        if (!pingpong_active || cur_bank == 0u) return {h0, h1, rlen};
        const uint64_t ck = cb_key(h0, h1);
        auto it = rewritten_cb_cache.find(ck);
        if (it != rewritten_cb_cache.end()) return it->second;

        std::string pf = find_src_pool_file(pool_dir, src_pool_compiled_dir, h0, h1, "cb");
        if (pf.empty()) return {h0, h1, rlen};
        std::vector<uint8_t> raw_cb, new_cb;
        if (!zstd.read_file(pf, raw_cb)) return {h0, h1, rlen};
        if (!sm_scan_and_rewrite_cb_blob(raw_cb.data(), raw_cb.size(), nullptr, nullptr, &prescan.pingpong_remap, &new_cb)) {
            RewrittenCb same{h0, h1, rlen};
            rewritten_cb_cache.emplace(ck, same);
            return same;
        }
        Hash128 nh = hash128_bytes(new_cb.data(), new_cb.size());
        const uint64_t nck = cb_key(nh.h0, nh.h1);
        if (written_compiled_cbs.insert(nck).second) {
            if (opts.pack_gop_cbs && opts.gop_size > 0u) {
                inmem_compiled_cbs.emplace(nck, std::move(new_cb));
            } else {
                char opath[512];
                snprintf(opath, sizeof(opath), "%s/%016llx%016llx.cb.zst", pool_compiled_dir.c_str(),
                         static_cast<unsigned long long>(nh.h0), static_cast<unsigned long long>(nh.h1));
                zstd.write_zst_file(opath, new_cb, opts.zstd_level, &compiled_cb_disk_bytes);
            }
            cbs_rewritten++;
        }
        RewrittenCb res{nh.h0, nh.h1, static_cast<uint32_t>(new_cb.size())};
        rewritten_cb_cache.emplace(ck, res);
        return res;
    }

    bool compile_stream(Cursor& c, std::vector<uint8_t>& out, bool is_init, bool strip_present,
                        bool carry_post_submit_copyds, bool& out_has_lifecycle) {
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
                    uint8_t kind = c.u8(); uint64_t oid = c.u64();
                    if (opts.prune_dead_objects) {
                        if (kind == SMCL_DESTROY_PIPE && prescan.live_pipes.count(oid) == 0) break;
                        if (kind == SMCL_DESTROY_MOD && prescan.live_mods.count(oid) == 0) break;
                    }
                    if (kind == SMCL_DESTROY_SEM) {
                        sem_values.erase(oid);
                        sem_types.erase(oid);
                        bin_sem_tokens.erase(oid);
                    }
                    flush_copy_ds_epoch(out, false);
                    ds_opt.on_handle_event(kind, oid);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_BUFFER: {
                    uint64_t id = c.u64(); (void)c.u64(); uint32_t usage = c.u32(); (void)c.u32();
                    if ((usage & (VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)) != 0u) {
                        gpu_writable_bufs.insert(id);
                    } else {
                        gpu_writable_bufs.erase(id);
                    }
                    ds_opt.on_handle_event(SMCL_DESTROY_BUF, id);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_BUFFER_V2: {
                    uint64_t id = c.u64(); (void)c.u64(); uint32_t usage = c.u32(); (void)c.u32(); (void)c.u32(); (void)c.u64();
                    if ((usage & (VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)) != 0u) {
                        gpu_writable_bufs.insert(id);
                    } else {
                        gpu_writable_bufs.erase(id);
                    }
                    ds_opt.on_handle_event(SMCL_DESTROY_BUF, id);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_BIND_BUF_MEM: {
                    uint64_t bid = c.u64(), mid = c.u64(), moff = c.u64();
                    buf_to_mem[bid] = {mid, moff};
                    if (gpu_writable_bufs.count(bid) != 0u) mem_opt.mark_gpu_writable(mid);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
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
                    uint64_t mid = c.u64(); c.bytes(20);
                    mods_total++;
                    if (opts.prune_dead_objects && prescan.live_mods.count(mid) == 0) {
                        mods_pruned++;
                        break;
                    }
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
                case SMCL_OP_CREATE_RENDER_PASS:
                case SMCL_OP_CREATE_RENDER_PASS_V2: {
                    const bool is_v2 = (op == SMCL_OP_CREATE_RENDER_PASS_V2);
                    c.bytes(8); uint32_t ac = c.u32(); c.bytes(static_cast<size_t>(ac) * sizeof(VkAttachmentDescription));
                    uint32_t sc = c.u32();
                    for (uint32_t s = 0; s < sc && c.ok; ++s) {
                        uint32_t cc = c.u32(); c.bytes(static_cast<size_t>(cc) * sizeof(VkAttachmentReference));
                        if (is_v2 && c.u32()) c.bytes(static_cast<size_t>(cc) * sizeof(VkAttachmentReference));
                        if (c.u32()) c.bytes(sizeof(VkAttachmentReference));
                        uint32_t ic = c.u32(); c.bytes(static_cast<size_t>(ic) * sizeof(VkAttachmentReference));
                    }
                    if (is_v2) {
                        uint32_t dc = c.u32(); c.bytes(static_cast<size_t>(dc) * sizeof(VkSubpassDependency));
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
                    uint64_t pid = c.u64(); c.bytes(20);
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
                    pipes_total++;
                    if (opts.prune_dead_objects && prescan.live_pipes.count(pid) == 0) {
                        pipes_pruned++;
                        break;
                    }
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_COMP_PIPE: {
                    uint64_t pid = c.u64(); c.bytes(16); c.skip_str(); skip_stage_extras(c);
                    pipes_total++;
                    if (opts.prune_dead_objects && prescan.live_pipes.count(pid) == 0) {
                        pipes_pruned++;
                        break;
                    }
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_ALLOC_DS: {
                    flush_copy_ds_epoch(out, false);
                    uint64_t dsid = c.u64(); uint64_t dslid = c.u64();
                    ds_opt.on_alloc_ds(dsid);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    if (pingpong_active && pingpong.is_pingpong_set(dsid)) {
                        pingpong.on_alloc_ds(dsid);
                        append_u8(out, SMCL_OP_ALLOC_DS);
                        append_u64(out, pingpong.bank_ds_id(dsid, 1u));
                        append_u64(out, dslid);
                    }
                    break;
                }
                case SMCL_OP_ALLOC_DS_V2: {
                    flush_copy_ds_epoch(out, false);
                    uint64_t dsid = c.u64(); uint64_t dslid = c.u64(); uint32_t vcnt = c.u32();
                    ds_opt.on_alloc_ds(dsid);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    if (pingpong_active && pingpong.is_pingpong_set(dsid)) {
                        pingpong.on_alloc_ds(dsid);
                        append_u8(out, SMCL_OP_ALLOC_DS_V2);
                        append_u64(out, pingpong.bank_ds_id(dsid, 1u));
                        append_u64(out, dslid);
                        append_u32(out, vcnt);
                    }
                    break;
                }
                case SMCL_OP_UPDATE_DS: {
                    if (is_init || !opts.optimize_copy_ds) {
                        uint32_t wc = c.u32();
                        for (uint32_t i = 0; i < wc && c.ok; ++i) {
                            uint64_t dsid = c.u64();
                            uint32_t bind = c.u32(), elem = c.u32(), dc = c.u32(); (void)c.u32();
                            uint8_t kind = c.u8();
                            if (kind == 1) c.bytes(static_cast<size_t>(dc) * 24u);
                            else if (kind == 2) c.bytes(static_cast<size_t>(dc) * 20u);
                            else if (kind == 3 || kind == 4) c.bytes(static_cast<size_t>(dc) * 8u);
                            if (pingpong_active && pingpong.is_pingpong_set(dsid)) {
                                for (uint32_t k = 0; k < dc; ++k) pingpong.mark_mutated(dsid, bind, elem + k);
                            }
                        }
                        append_raw(out, c.p + op_start, c.off - op_start);
                        break;
                    }
                    flush_copy_ds_epoch(out, false);
                    uint32_t wc = c.u32();
                    std::vector<uint8_t> kept_writes_buf;
                    uint32_t kept_wc = 0;
                    std::vector<uint8_t> canon;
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
                            const size_t dst_start = kept_writes_buf.size();
                            append_raw(kept_writes_buf, c.p + w_start, c.off - w_start);
                            if (pingpong_active && pingpong.is_pingpong_set(dsid)) {
                                for (uint32_t k = 0; k < dc; ++k) {
                                    pingpong.mark_mutated(dsid, bind, elem + k);
                                }
                                uint64_t mapped_ds = pingpong.bank_ds_id(dsid, cur_bank);
                                std::memcpy(kept_writes_buf.data() + dst_start, &mapped_ds, 8);
                            }
                            kept_wc++;
                        }
                    }
                    if (kept_wc > 0) {
                        append_u8(out, SMCL_OP_UPDATE_DS);
                        append_u32(out, kept_wc);
                        append_raw(out, kept_writes_buf.data(), kept_writes_buf.size());
                    }
                    break;
                }
                case SMCL_OP_COPY_DS: {
                    uint32_t cc = c.u32();
                    if (is_init || !opts.optimize_copy_ds) {
                        if (!pingpong_active) {
                            c.bytes(static_cast<size_t>(cc) * 36u);
                        } else {
                            for (uint32_t i = 0; i < cc && c.ok; ++i) {
                                c.bytes(16);
                                uint64_t dst_set = c.u64();
                                uint32_t dst_bind = c.u32(), dst_elem = c.u32(), cnt = c.u32();
                                if (pingpong.is_pingpong_set(dst_set)) {
                                    for (uint32_t k = 0; k < cnt; ++k) pingpong.mark_mutated(dst_set, dst_bind, dst_elem + k);
                                }
                            }
                        }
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
                    if (!flushed.empty()) {
                        for (const auto& b : flushed) {
                            if (!pingpong_active) {
                                emit_copy_ds_single_batch(b, out);
                            } else {
                                std::vector<SmCopyDsEntry> remapped;
                                remapped.reserve(b.size());
                                for (auto e : b) {
                                    const uint64_t orig_dst = e.dst_set;
                                    if (pingpong.is_pingpong_set(orig_dst)) {
                                        for (uint32_t k = 0; k < e.count; ++k)
                                            pingpong.mark_mutated(orig_dst, e.dst_binding, e.dst_elem + k);
                                        e.dst_set = pingpong.bank_ds_id(orig_dst, cur_bank);
                                    }
                                    if (pingpong.is_pingpong_set(e.src_set)) {
                                        e.src_set = pingpong.bank_ds_id(e.src_set, cur_bank);
                                    }
                                    remapped.push_back(e);
                                }
                                emit_copy_ds_single_batch(remapped, out);
                            }
                        }
                    }
                    break;
                }
                case SMCL_OP_BUF_DELTA:
                case SMCL_OP_BUF_DELTA_XOR: {
                    uint64_t mid = c.u64(), off = c.u64();
                    uint32_t slen = c.u32();
                    const uint8_t* ptr = c.bytes(slen);
                    if (!opts.optimize_mem || is_init) {
                        if (is_init && opts.optimize_mem) mem_opt.mark_untracked_external(mid);
                        append_raw(out, c.p + op_start, c.off - op_start);
                    } else if (op == SMCL_OP_BUF_DELTA_XOR && mem_opt.is_untracked_external(mid)) {
                        // Init writes bypassed shadow, so keep steady-state XOR delta raw (bit-exact at replay).
                        flush_mem_epoch(out);
                        mem_opt.invalidate_gpu_write(mid, off, slen);
                        append_raw(out, c.p + op_start, c.off - op_start);
                    } else if (ptr && slen > 0) {
                        mem_opt.record_write(mid, off, ptr, slen, op == SMCL_OP_BUF_DELTA_XOR);
                    }
                    break;
                }
                case SMCL_OP_POOL_BLOB_REF: {
                    uint64_t mid = c.u64(), off = c.u64(), sz = c.u64(), h0 = c.u64(), h1 = c.u64();
                    if (!opts.optimize_mem || is_init) {
                        if (is_init && opts.optimize_mem) mem_opt.mark_untracked_external(mid);
                        append_raw(out, c.p + op_start, c.off - op_start);
                        break;
                    }
                    const auto* bp = pool_cache.get(pool_dir, src_pool_compiled_dir, zstd, h0, h1, "mem");
                    if (!bp) {
                        flush_mem_epoch(out);
                        append_raw(out, c.p + op_start, c.off - op_start);
                        break;
                    }
                    const size_t cp_sz = std::min<size_t>(bp->size(), static_cast<size_t>(sz));
                    if (keep_pool_bytes > 0 && cp_sz >= keep_pool_bytes) {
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
                        refs[ci].len = c.u32(); refs[ci].h0 = c.u64(); refs[ci].h1 = c.u64();
                        total_sz += refs[ci].len;
                    }
                    if (!opts.optimize_mem || is_init) {
                        if (is_init && opts.optimize_mem) mem_opt.mark_untracked_external(mid);
                        append_raw(out, c.p + op_start, c.off - op_start);
                        break;
                    }
                    if (keep_pool_bytes > 0 && total_sz >= keep_pool_bytes) {
                        flush_mem_epoch(out);
                        uint64_t cur_off = base_off;
                        for (const auto& cr : refs) {
                            const auto* bp = pool_cache.get(pool_dir, src_pool_compiled_dir, zstd, cr.h0, cr.h1, "chk");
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
                            const auto* bp = pool_cache.get(pool_dir, src_pool_compiled_dir, zstd, cr.h0, cr.h1, "chk");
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
                    c.bytes(24); out_has_lifecycle = true;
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
                case SMCL_OP_CREATE_RT_PIPE:
                case SMCL_OP_CREATE_RT_PIPE_V2: {
                    uint64_t pid = c.u64(); c.bytes(16); uint32_t stc = c.u32();
                    for (uint32_t i = 0; i < stc && c.ok; ++i) { c.bytes(12); c.skip_str(); skip_stage_extras(c); }
                    uint32_t grc = c.u32(); c.bytes(static_cast<size_t>(grc) * 20u);
                    uint32_t dsc = c.u32(); c.bytes(static_cast<size_t>(dsc) * sizeof(VkDynamicState));
                    if (op == SMCL_OP_CREATE_RT_PIPE_V2) {
                        if (c.u8()) c.bytes(8);
                        uint32_t lc = c.u32(); c.bytes(static_cast<size_t>(lc) * 8u);
                    }
                    pipes_total++;
                    if (opts.prune_dead_objects && prescan.live_pipes.count(pid) == 0) {
                        pipes_pruned++;
                        break;
                    }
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
                    c.bytes(48); out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_CREATE_SEMAPHORE: {
                    uint64_t sid = c.u64(); uint8_t sty = c.u8(); uint64_t ival = c.u64();
                    sem_types[sid] = sty; sem_values[sid] = ival; bin_sem_tokens[sid] = 0u;
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_HOST_SIGNAL_SEM: {
                    flush_all_pending(out, false);
                    uint64_t sid = c.u64(); uint64_t val = c.u64();
                    auto& cur_v = sem_values[sid];
                    if (val > cur_v) cur_v = val;
                    if (!opts.flatten_single_queue) {
                        append_raw(out, c.p + op_start, c.off - op_start);
                    }
                    break;
                }
                case SMCL_OP_SUBMIT_CB_POOL: {
                    flush_all_pending(out, true);
                    mem_opt.invalidate_all_gpu_writable();
                    uint64_t h0 = c.u64(), h1 = c.u64(); uint32_t rlen = c.u32();
                    RewrittenCb rcb = maybe_rewrite_cb(h0, h1, rlen);
                    active_lanes_since_upload |= 0x1u;
                    submits_in++;
                    append_u8(out, SMCL_OP_SUBMIT_CB_POOL);
                    append_u64(out, rcb.h0); append_u64(out, rcb.h1); append_u32(out, rcb.raw_len);
                    break;
                }
                case SMCL_OP_REGISTER_QUEUE: {
                    c.bytes(25);
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_SUBMIT_COMMIT: {
                    c.bytes(12);
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_HOST_WAIT_SYNC: {
                    c.bytes(21);
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_ACQUIRE_SYNC: {
                    // Wire layout: swapchain(8), img_idx(4), sem(8), fence(8), vk_result(4) = 32B
                    (void)c.u64(); (void)c.u32();
                    uint64_t acq_sem = c.u64();
                    (void)c.u64();
                    int32_t vr = static_cast<int32_t>(c.u32());
                    if (c.ok && acq_sem != 0ull && (vr == 0 || vr == 1000001003 /* VK_SUBOPTIMAL_KHR */)) {
                        bin_sem_tokens[acq_sem]++;
                    }
                    if (!opts.flatten_single_queue) {
                        append_raw(out, c.p + op_start, c.off - op_start);
                    }
                    break;
                }
                case SMCL_OP_PRESENT_SYNC: {
                    // Wire layout: queue_id(8), swapchain_id(8), img_idx(4), vk_result(4), wc(4), wait_sems[wc](8*wc)
                    c.bytes(24);
                    uint32_t wc = c.u32();
                    if (!c.ok || wc > (c.len - c.off) / 8u) { c.ok = false; break; }
                    for (uint32_t i = 0; i < wc && c.ok; ++i) {
                        uint64_t ws = c.u64();
                        if (ws != 0ull) {
                            auto bit = bin_sem_tokens.find(ws);
                            if (bit != bin_sem_tokens.end() && bit->second > 0u) bit->second--;
                        }
                    }
                    if (!opts.flatten_single_queue) {
                        append_raw(out, c.p + op_start, c.off - op_start);
                    }
                    break;
                }
                case SMCL_OP_SUBMIT_MQ_V2: {
                    flush_all_pending(out, true);
                    mem_opt.invalidate_all_gpu_writable();
                    uint64_t submit_id = c.u64(), queue_id = c.u64();
                    uint8_t qslot = c.u8(), flags = c.u8();
                    uint32_t wc = c.u32();
                    if (!c.ok || static_cast<size_t>(wc) > (c.len - c.off) / 25u) { c.ok = false; break; }
                    std::vector<SmClSemOpV2> waits(wc);
                    for (uint32_t i = 0; i < wc && c.ok; ++i) {
                        waits[i].sem_id = c.u64(); waits[i].value = c.u64(); waits[i].stage_mask = c.u64(); waits[i].is_timeline = c.u8();
                    }
                    uint32_t cc = c.u32();
                    if (!c.ok || static_cast<size_t>(cc) > (c.len - c.off) / 20u) { c.ok = false; break; }
                    std::vector<RewrittenCb> cbs(cc);
                    for (uint32_t i = 0; i < cc && c.ok; ++i) {
                        uint64_t h0 = c.u64(), h1 = c.u64(); uint32_t rlen = c.u32();
                        cbs[i] = maybe_rewrite_cb(h0, h1, rlen);
                    }
                    uint32_t sc = c.u32();
                    if (!c.ok || static_cast<size_t>(sc) > (c.len - c.off) / 25u) { c.ok = false; break; }
                    std::vector<SmClSemOpV2> sigs(sc);
                    for (uint32_t i = 0; i < sc && c.ok; ++i) {
                        sigs[i].sem_id = c.u64(); sigs[i].value = c.u64(); sigs[i].stage_mask = c.u64(); sigs[i].is_timeline = c.u8();
                    }
                    if (!c.ok) break;
                    submits_in++;
                    bool all_waits_satisfied = true;
                    std::unordered_map<uint64_t, uint32_t> bin_req;
                    for (const auto& w : waits) {
                        if (w.sem_id == 0ull) continue;
                        if (w.is_timeline) {
                            if (w.value == 0ull) continue;
                            auto vit = sem_values.find(w.sem_id);
                            if (vit == sem_values.end() || vit->second < w.value) { all_waits_satisfied = false; break; }
                        } else {
                            const uint32_t need = ++bin_req[w.sem_id];
                            auto bit = bin_sem_tokens.find(w.sem_id);
                            if (bit == bin_sem_tokens.end() || bit->second < need) { all_waits_satisfied = false; break; }
                        }
                    }
                    if (all_waits_satisfied) {
                        for (const auto& kv : bin_req) bin_sem_tokens[kv.first] -= kv.second;
                        for (const auto& sg : sigs) {
                            if (sg.sem_id == 0ull) continue;
                            if (sg.is_timeline) {
                                auto& cur_v = sem_values[sg.sem_id];
                                if (sg.value > cur_v) cur_v = sg.value;
                            } else {
                                bin_sem_tokens[sg.sem_id]++;
                            }
                        }
                    }
                    const bool do_flatten = (opts.flatten_single_queue && all_waits_satisfied);
                    if (opts.flatten_single_queue && !do_flatten) submits_unflattened++;
                    if (do_flatten && !waits.empty()) {
                        static std::vector<uint8_t> bar_cb_v2 = []() {
                            std::vector<uint8_t> b;
                            b.reserve(160u);
                            append_u32(b, 1u);
                            append_u8(b, static_cast<uint8_t>(SmSecCmd::BARRIER));
                            uint32_t u[8] = {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0u, 1u, 0u, 0u, 1u, 0u};
                            int32_t  i4[4] = {};
                            float    f4[4] = {};
                            uint64_t h4[4] = {};
                            uint64_t o2[2] = {};
                            append_raw(b, reinterpret_cast<const uint8_t*>(u), sizeof(u));
                            append_raw(b, reinterpret_cast<const uint8_t*>(i4), sizeof(i4));
                            append_raw(b, reinterpret_cast<const uint8_t*>(f4), sizeof(f4));
                            append_raw(b, reinterpret_cast<const uint8_t*>(h4), sizeof(h4));
                            append_raw(b, reinterpret_cast<const uint8_t*>(o2), sizeof(o2));
                            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                            append_u32(b, static_cast<uint32_t>(sizeof(mb)));
                            append_raw(b, reinterpret_cast<const uint8_t*>(&mb), sizeof(mb));
                            append_u32(b, 0u);
                            return b;
                        }();
                        const Hash128 bh = hash128_bytes(bar_cb_v2.data(), bar_cb_v2.size());
                        char bpath[512];
                        snprintf(bpath, sizeof(bpath), "%s/%016llx%016llx.cb.zst",
                                 pool_compiled_dir.c_str(), (unsigned long long)bh.h0, (unsigned long long)bh.h1);
                        struct stat bst{};
                        if (stat(bpath, &bst) != 0) {
                            mkdir(pool_compiled_dir.c_str(), 0755);
                            zstd.write_zst_file(bpath, bar_cb_v2, opts.zstd_level);
                        }
                        cbs.insert(cbs.begin(), {bh.h0, bh.h1, static_cast<uint32_t>(bar_cb_v2.size())});
                        cc = static_cast<uint32_t>(cbs.size());
                    }
                    append_u8(out, SMCL_OP_SUBMIT_MQ_V2);
                    append_u64(out, submit_id); append_u64(out, queue_id);
                    append_u8(out, do_flatten ? 0u : qslot); append_u8(out, flags);
                    if (do_flatten) {
                        append_u32(out, 0u);
                        active_lanes_since_upload |= 0x1u;
                        submits_flattened++;
                    } else {
                        append_u32(out, wc);
                        for (const auto& w : waits) {
                            append_u64(out, w.sem_id); append_u64(out, w.value); append_u64(out, w.stage_mask); append_u8(out, w.is_timeline);
                        }
                        active_lanes_since_upload |= static_cast<uint8_t>(1u << (qslot < 3u ? qslot : 0u));
                    }
                    append_u32(out, cc);
                    for (const auto& cb : cbs) {
                        append_u64(out, cb.h0); append_u64(out, cb.h1); append_u32(out, cb.raw_len);
                    }
                    if (do_flatten) {
                        append_u32(out, 0u);
                    } else {
                        append_u32(out, sc);
                        for (const auto& s : sigs) {
                            append_u64(out, s.sem_id); append_u64(out, s.value); append_u64(out, s.stage_mask); append_u8(out, s.is_timeline);
                        }
                    }
                    break;
                }
                case SMCL_OP_SUBMIT_MQ: {
                    flush_all_pending(out, true);
                    mem_opt.invalidate_all_gpu_writable();
                    uint8_t qslot = c.u8();
                    uint32_t wc = c.u32();
                    std::vector<SmClSemOp> waits(wc);
                    for (uint32_t i = 0; i < wc && c.ok; ++i) {
                        waits[i].sem_id = c.u64(); waits[i].value = c.u64(); waits[i].stage_mask = c.u64();
                    }
                    uint32_t cc = c.u32();
                    std::vector<RewrittenCb> cbs(cc);
                    for (uint32_t i = 0; i < cc && c.ok; ++i) {
                        uint64_t h0 = c.u64(), h1 = c.u64(); uint32_t rlen = c.u32();
                        cbs[i] = maybe_rewrite_cb(h0, h1, rlen);
                    }
                    uint32_t sc = c.u32();
                    std::vector<SmClSemOp> sigs(sc);
                    for (uint32_t i = 0; i < sc && c.ok; ++i) {
                        sigs[i].sem_id = c.u64(); sigs[i].value = c.u64(); sigs[i].stage_mask = c.u64();
                    }
                    submits_in++;

                    bool all_waits_satisfied = true;
                    std::unordered_map<uint64_t, uint32_t> bin_req;
                    for (const auto& w : waits) {
                        if (w.sem_id == 0ull) continue;
                        auto tit = sem_types.find(w.sem_id);
                        const bool is_tl = (tit == sem_types.end() || tit->second != 0u);
                        if (is_tl) {
                            if (w.value == 0ull) continue;
                            auto vit = sem_values.find(w.sem_id);
                            if (vit == sem_values.end() || vit->second < w.value) { all_waits_satisfied = false; break; }
                        } else {
                            const uint32_t need = ++bin_req[w.sem_id];
                            auto bit = bin_sem_tokens.find(w.sem_id);
                            if (bit == bin_sem_tokens.end() || bit->second < need) { all_waits_satisfied = false; break; }
                        }
                    }
                    if (all_waits_satisfied) {
                        for (const auto& kv : bin_req) bin_sem_tokens[kv.first] -= kv.second;
                        for (const auto& sg : sigs) {
                            if (sg.sem_id == 0ull) continue;
                            auto tit = sem_types.find(sg.sem_id);
                            const bool is_tl = (tit == sem_types.end() || tit->second != 0u);
                            if (is_tl) {
                                auto& cv = sem_values[sg.sem_id];
                                if (sg.value > cv) cv = sg.value;
                            } else {
                                bin_sem_tokens[sg.sem_id]++;
                            }
                        }
                    }

                    const bool do_flatten = (opts.flatten_single_queue && all_waits_satisfied);
                    if (opts.flatten_single_queue && !do_flatten) submits_unflattened++;
                    if (do_flatten && !waits.empty()) {
                        // Prepend an explicit full-memory barrier CB (stored once in pool_compiled) before collapsed cross-queue edge (P0-06)
                        static std::vector<uint8_t> bar_cb = []() {
                            std::vector<uint8_t> b;
                            b.reserve(160u);
                            append_u32(b, 1u);
                            append_u8(b, static_cast<uint8_t>(SmSecCmd::BARRIER));
                            uint32_t u[8] = {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0u, 1u, 0u, 0u, 1u, 0u};
                            int32_t  i4[4] = {};
                            float    f4[4] = {};
                            uint64_t h4[4] = {};
                            uint64_t o2[2] = {};
                            append_raw(b, reinterpret_cast<const uint8_t*>(u), sizeof(u));
                            append_raw(b, reinterpret_cast<const uint8_t*>(i4), sizeof(i4));
                            append_raw(b, reinterpret_cast<const uint8_t*>(f4), sizeof(f4));
                            append_raw(b, reinterpret_cast<const uint8_t*>(h4), sizeof(h4));
                            append_raw(b, reinterpret_cast<const uint8_t*>(o2), sizeof(o2));
                            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                            append_u32(b, static_cast<uint32_t>(sizeof(mb)));
                            append_raw(b, reinterpret_cast<const uint8_t*>(&mb), sizeof(mb));
                            append_u32(b, 0u);
                            return b;
                        }();
                        const Hash128 bh = hash128_bytes(bar_cb.data(), bar_cb.size());
                        char bpath[512];
                        snprintf(bpath, sizeof(bpath), "%s/%016llx%016llx.cb.zst",
                                 pool_compiled_dir.c_str(), (unsigned long long)bh.h0, (unsigned long long)bh.h1);
                        struct stat bst{};
                        if (stat(bpath, &bst) != 0) {
                            mkdir(pool_compiled_dir.c_str(), 0755);
                            zstd.write_zst_file(bpath, bar_cb, opts.zstd_level);
                        }
                        cbs.insert(cbs.begin(), {bh.h0, bh.h1, static_cast<uint32_t>(bar_cb.size())});
                        cc = static_cast<uint32_t>(cbs.size());
                    }
                    append_u8(out, SMCL_OP_SUBMIT_MQ);
                    append_u8(out, do_flatten ? 0u : qslot);
                    if (do_flatten) {
                        append_u32(out, 0u);
                        active_lanes_since_upload |= 0x1u;
                        submits_flattened++;
                    } else {
                        append_u32(out, wc);
                        for (const auto& w : waits) { append_u64(out, w.sem_id); append_u64(out, w.value); append_u64(out, w.stage_mask); }
                        uint8_t lane = (qslot < 3u) ? qslot : 0u;
                        active_lanes_since_upload |= static_cast<uint8_t>(1u << lane);
                    }
                    append_u32(out, cc);
                    for (const auto& cb : cbs) { append_u64(out, cb.h0); append_u64(out, cb.h1); append_u32(out, cb.raw_len); }
                    if (do_flatten) {
                        append_u32(out, 0u);
                    } else {
                        append_u32(out, sc);
                        for (const auto& sg : sigs) { append_u64(out, sg.sem_id); append_u64(out, sg.value); append_u64(out, sg.stage_mask); }
                    }
                    break;
                }
                case SMCL_OP_QUEUE_BIND_SPARSE: {
                    flush_all_pending(out, true);
                    mem_opt.invalidate_all_gpu_writable();
                    uint32_t ic = c.u32();
                    for (uint32_t i = 0; i < ic && c.ok; ++i) {
                        uint32_t bbc = c.u32(); for (uint32_t j = 0; j < bbc && c.ok; ++j) { uint64_t bid = c.u64(); auto bmit = buf_to_mem.find(bid); if (bmit != buf_to_mem.end()) mem_opt.invalidate_all_gpu_writes(bmit->second.first); uint32_t bc = c.u32(); c.bytes(static_cast<size_t>(bc) * 36u); }
                        uint32_t ioc = c.u32(); for (uint32_t j = 0; j < ioc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes(static_cast<size_t>(bc) * 36u); }
                        uint32_t ibc = c.u32(); for (uint32_t j = 0; j < ibc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes(static_cast<size_t>(bc) * (sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u)); }
                    }
                    active_lanes_since_upload |= 0x7u;
                    out_has_lifecycle = true;
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_BIND_SPARSE_MQ: {
                    flush_all_pending(out, true);
                    mem_opt.invalidate_all_gpu_writable();
                    uint8_t qslot = c.u8();
                    uint32_t wc = c.u32();
                    bool all_waits_satisfied = true;
                    std::unordered_map<uint64_t, uint32_t> bin_req;
                    for (uint32_t i = 0; i < wc && c.ok; ++i) {
                        uint64_t sid = c.u64(), val = c.u64();
                        if (sid == 0ull) continue;
                        auto tit = sem_types.find(sid);
                        const bool is_tl = (tit == sem_types.end() || tit->second != 0u);
                        if (is_tl) {
                            if (val == 0ull) continue;
                            auto vit = sem_values.find(sid);
                            if (vit == sem_values.end() || vit->second < val) all_waits_satisfied = false;
                        } else {
                            const uint32_t need = ++bin_req[sid];
                            auto bit = bin_sem_tokens.find(sid);
                            if (bit == bin_sem_tokens.end() || bit->second < need) all_waits_satisfied = false;
                        }
                    }
                    uint32_t sc = c.u32();
                    std::vector<std::pair<uint64_t, uint64_t>> sigs(sc);
                    if (all_waits_satisfied) {
                        for (const auto& kv : bin_req) bin_sem_tokens[kv.first] -= kv.second;
                    }
                    for (uint32_t i = 0; i < sc && c.ok; ++i) {
                        uint64_t sid = c.u64(), val = c.u64();
                        sigs[i] = {sid, val};
                        if (all_waits_satisfied && sid != 0ull) {
                            auto tit = sem_types.find(sid);
                            const bool is_tl = (tit == sem_types.end() || tit->second != 0u);
                            if (is_tl) {
                                auto& cv = sem_values[sid];
                                if (val > cv) cv = val;
                            } else {
                                bin_sem_tokens[sid]++;
                            }
                        }
                    }
                    const size_t payload_start = c.off;
                    uint32_t ic = c.u32();
                    for (uint32_t i = 0; i < ic && c.ok; ++i) {
                        uint32_t bbc = c.u32(); for (uint32_t j = 0; j < bbc && c.ok; ++j) { uint64_t bid = c.u64(); auto bmit = buf_to_mem.find(bid); if (bmit != buf_to_mem.end()) mem_opt.invalidate_all_gpu_writes(bmit->second.first); uint32_t bc = c.u32(); c.bytes(static_cast<size_t>(bc) * 36u); }
                        uint32_t ioc = c.u32(); for (uint32_t j = 0; j < ioc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes(static_cast<size_t>(bc) * 36u); }
                        uint32_t ibc = c.u32(); for (uint32_t j = 0; j < ibc && c.ok; ++j) { (void)c.u64(); uint32_t bc = c.u32(); c.bytes(static_cast<size_t>(bc) * (sizeof(VkImageSubresource) + sizeof(VkOffset3D) + sizeof(VkExtent3D) + 20u)); }
                    }
                    out_has_lifecycle = true;
                    if (opts.flatten_single_queue && all_waits_satisfied) {
                        append_u8(out, SMCL_OP_BIND_SPARSE_MQ);
                        append_u8(out, 0u);
                        append_u32(out, 0u);
                        append_u32(out, 0u);
                        append_raw(out, c.p + payload_start, c.off - payload_start);
                        active_lanes_since_upload |= 0x1u;
                    } else {
                        if (opts.flatten_single_queue) submits_unflattened++;
                        uint8_t lane = (qslot < 3u) ? qslot : 0u;
                        active_lanes_since_upload |= static_cast<uint8_t>(1u << lane);
                        append_raw(out, c.p + op_start, c.off - op_start);
                    }
                    break;
                }
                case SMCL_OP_PRESENT:
                case SMCL_OP_PRESENT_V2: {
                    flush_mem_epoch(out);
                    if (!carry_post_submit_copyds) flush_copy_ds_epoch(out, false);
                    c.bytes(op == SMCL_OP_PRESENT_V2 ? 40u : 20u);
                    if (!strip_present) append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
                case SMCL_OP_UPLOAD_BATCH: {
                    flush_all_pending(out, false);
                    (void)c.u8(); (void)c.u8(); (void)c.u8();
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
                    break;
                }
                case SMCL_OP_COPY_BUF: {
                    flush_all_pending(out, true);
                    (void)c.u64();
                    uint64_t dst_bid = c.u64();
                    uint32_t rc = c.u32();
                    auto bmit = buf_to_mem.find(dst_bid);
                    for (uint32_t ri = 0; ri < rc && c.ok; ++ri) {
                        (void)c.u64();
                        uint64_t dst_off = c.u64();
                        uint64_t sz = c.u64();
                        if (bmit != buf_to_mem.end()) {
                            mem_opt.invalidate_gpu_write(bmit->second.first, bmit->second.second + dst_off, sz);
                        }
                    }
                    append_raw(out, c.p + op_start, c.off - op_start);
                    break;
                }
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
        flush_mem_epoch(out);
        if (!carry_post_submit_copyds) flush_copy_ds_epoch(out, false);
        return true;
    }
};

static bool copy_file_exact(const std::string& src, const std::string& dst) {
    FILE* in = fopen(src.c_str(), "rb");
    if (!in) return false;
    std::string tmp = dst + ".tmp";
    FILE* out = fopen(tmp.c_str(), "wb");
    if (!out) { fclose(in); return false; }
    uint8_t buf[65536];
    bool ok = true;
    while (true) {
        size_t n = fread(buf, 1, sizeof(buf), in);
        if (n > 0 && fwrite(buf, 1, n, out) != n) { ok = false; break; }
        if (n < sizeof(buf)) { if (ferror(in)) ok = false; break; }
    }
    fclose(in);
    if (fclose(out) != 0) ok = false;
    if (!ok) { unlink(tmp.c_str()); return false; }
    if (rename(tmp.c_str(), dst.c_str()) != 0) { unlink(tmp.c_str()); return false; }
    return true;
}

static void remove_tree_recursive(const std::string& path) {
    struct stat st{};
    if (lstat(path.c_str(), &st) != 0) return;
    if (S_ISDIR(st.st_mode)) {
        if (DIR* d = opendir(path.c_str())) {
            while (auto* e = readdir(d)) {
                if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0) continue;
                remove_tree_recursive(path + "/" + e->d_name);
            }
            closedir(d);
        }
        rmdir(path.c_str());
    } else {
        unlink(path.c_str());
    }
}

struct PoolRefCollector final : smrast::trace::SmclWireCallbacks {
    struct Ref {
        uint64_t h0 = 0u, h1 = 0u;
        std::string ext;
        bool operator<(const Ref& o) const noexcept {
            if (h0 != o.h0) return h0 < o.h0;
            if (h1 != o.h1) return h1 < o.h1;
            return ext < o.ext;
        }
    };
    std::set<Ref> refs;
    void on_pool_ref(const char* ext, uint64_t h0, uint64_t h1) override {
        refs.insert({h0, h1, ext ? ext : "spv"});
    }
    void on_pool_mem_ref(uint64_t, uint64_t, uint64_t, uint64_t h0, uint64_t h1, const char* ext) override {
        refs.insert({h0, h1, ext ? ext : "mem"});
    }
    void on_cb_submit(uint64_t h0, uint64_t h1, uint32_t) override {
        refs.insert({h0, h1, "cb"});
    }
};

static void collect_packet_pool_refs(const uint8_t* data, size_t len, PoolRefCollector& col) {
    if (!data || len < 16u) return;
    smrast::trace::CheckedCursor c{data, len, 0u};
    const uint64_t magic = c.u64();
    if (magic == 0x003230494C434D53ull) {
        (void)c.u32(); (void)c.u32();
    } else if (magic == 0x0031304C434D53ull && len >= 28u) {
        (void)c.u64(); (void)c.u32(); (void)c.u32(); (void)c.u32();
    } else {
        return;
    }
    if (c.ok) (void)smrast::trace::decode_smcl_stream(c, col);
}

// Parse SMSN01 snapshot.smsn OBJS section so hermetic pool closure includes every *.spv.zst
// (and any other pool blob) referenced by pre-existing shader modules/objects in the snapshot!
static void collect_snapshot_objs_pool_refs(const std::string& snap_path, ZstdCodec& zstd, PoolRefCollector& col) {
    FILE* f = fopen(snap_path.c_str(), "rb");
    if (!f) return;
    uint8_t pre[16]{};
    if (fread(pre, 1, sizeof(pre), f) != sizeof(pre)) { fclose(f); return; }
    uint64_t magic = 0ull;
    uint32_t ver = 0u, hdr_len = 0u;
    std::memcpy(&magic, pre + 0, 8);
    std::memcpy(&ver, pre + 8, 4);
    std::memcpy(&hdr_len, pre + 12, 4);
    if (magic != 0x000031304E534D53ull || ver != 1u || hdr_len > (64u << 20)) { fclose(f); return; }
    if (fseeko(f, static_cast<off_t>(16u + hdr_len), SEEK_SET) != 0) { fclose(f); return; }
    constexpr uint32_t kTagOBJS = 0x4F424A53u;
    constexpr uint32_t kTagEND  = 0x454E4421u;
    while (true) {
        uint8_t sh[25]{};
        if (fread(sh, 1, sizeof(sh), f) != sizeof(sh)) break;
        uint32_t tag = 0u, plen = 0u;
        uint8_t codec = sh[4];
        uint64_t raw_len = 0ull, comp_len = 0ull;
        std::memcpy(&tag, sh + 0, 4);
        std::memcpy(&plen, sh + 5, 4);
        std::memcpy(&raw_len, sh + 9, 8);
        std::memcpy(&comp_len, sh + 17, 8);
        if (tag == kTagEND) break;
        if (tag == kTagOBJS) {
            if (plen > 0u && fseeko(f, static_cast<off_t>(plen), SEEK_CUR) != 0) break;
            if (comp_len > (512ull << 20) || raw_len > (512ull << 20)) break;
            std::vector<uint8_t> comp(static_cast<size_t>(comp_len));
            if (comp_len > 0u && fread(comp.data(), 1, comp.size(), f) != comp.size()) break;
            std::vector<uint8_t> raw;
            const uint8_t* ptr = nullptr;
            size_t len = 0u;
            if (codec == 0u) {
                ptr = comp.data();
                len = comp.size();
            } else if (codec == 1u && zstd.decompress_buf(comp.data(), comp.size(), raw, static_cast<size_t>(raw_len))) {
                ptr = raw.data();
                len = raw.size();
            }
            if (ptr && len > 0u) {
                smrast::trace::CheckedCursor oc{ptr, len, 0u};
                (void)smrast::trace::decode_smcl_stream(oc, col);
            }
            break;
        }
        const uint64_t skip = static_cast<uint64_t>(plen) + comp_len;
        if (skip > (1ull << 40) || fseeko(f, static_cast<off_t>(skip), SEEK_CUR) != 0) break;
    }
    fclose(f);
}

static bool materialize_referenced_pool_closure(const std::string& src_pool,
                                                const std::string& src_pool_compiled,
                                                const std::string& dst_pool,
                                                const std::string& compiled_pool_dir,
                                                SmPoolClosureMode mode,
                                                const PoolRefCollector& col,
                                                const std::unordered_set<uint64_t>& embedded_cb_keys,
                                                uint64_t& out_files) {
    out_files = 0u;
    struct stat st{};
    if (stat(src_pool.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return true;
    if (mode == SmPoolClosureMode::Symlink) {
        make_symlink_if_exists(src_pool, dst_pool);
        if (!src_pool_compiled.empty()) {
            struct stat scst{};
            if (stat(src_pool_compiled.c_str(), &scst) == 0 && S_ISDIR(scst.st_mode)) {
                struct stat dcst{};
                if (stat(compiled_pool_dir.c_str(), &dcst) != 0) {
                    make_symlink_if_exists(src_pool_compiled, compiled_pool_dir);
                } else {
                    for (const auto& r : col.refs) {
                        if (!find_pool_file_exact(compiled_pool_dir, r.h0, r.h1, r.ext.c_str()).empty()) continue;
                        if (!find_pool_file(src_pool, r.h0, r.h1, r.ext.c_str()).empty()) continue;
                        std::string sp = find_pool_file(src_pool_compiled, r.h0, r.h1, r.ext.c_str());
                        if (!sp.empty() && sp.rfind(src_pool_compiled + "/", 0) == 0) {
                            std::string dp = compiled_pool_dir + "/" + sp.substr(src_pool_compiled.size() + 1u);
                            make_symlink_if_exists(sp, dp);
                        }
                    }
                }
            }
        }
        return true;
    }
    if (mkdir(dst_pool.c_str(), 0755) != 0 && errno != EEXIST) return false;
    std::set<std::string> materialized_rel;
    for (const auto& r : col.refs) {
        if (r.ext == "cb" && embedded_cb_keys.count(cb_key(r.h0, r.h1))) continue;
        // If this CB was rewritten into pool_compiled, no need to copy raw CB from src_pool
        if (r.ext == "cb" && !find_pool_file_exact(compiled_pool_dir, r.h0, r.h1, "cb").empty()) continue;
        std::string sp = find_pool_file(src_pool, r.h0, r.h1, r.ext.c_str());
        std::string base_dir = src_pool;
        if (sp.empty() && !src_pool_compiled.empty()) {
            sp = find_pool_file(src_pool_compiled, r.h0, r.h1, r.ext.c_str());
            base_dir = src_pool_compiled;
        }
        if (sp.empty()) {
            fprintf(stderr, "[smrast_trace_compile] ERROR: missing referenced pool blob %016llx%016llx.%s\n",
                    (unsigned long long)r.h0, (unsigned long long)r.h1, r.ext.c_str());
            return false;
        }
        if (sp.rfind(base_dir + "/", 0) != 0) continue;
        std::string rel = sp.substr(base_dir.size() + 1u);
        if (!materialized_rel.insert(rel).second) continue;
        std::string dp = dst_pool + "/" + rel;
        size_t slash = dp.rfind('/');
        if (slash != std::string::npos) {
            std::string parent = dp.substr(0, slash);
            mkdir(parent.c_str(), 0755);
        }
        unlink(dp.c_str());
        if (mode == SmPoolClosureMode::Hardlink) {
            if (link(sp.c_str(), dp.c_str()) != 0) {
                if (!copy_file_exact(sp, dp)) return false;
            }
        } else {
            if (!copy_file_exact(sp, dp)) return false;
        }
        out_files++;
    }
    return true;
}

static bool sha256_file_hex(const std::string& path, uint64_t& out_bytes, std::string& out_hex) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    std::vector<uint8_t> buf;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return false; }
    fseek(f, 0, SEEK_SET);
    buf.resize(static_cast<size_t>(sz));
    if (sz > 0 && fread(buf.data(), 1, static_cast<size_t>(sz), f) != static_cast<size_t>(sz)) {
        fclose(f);
        return false;
    }
    fclose(f);
    out_bytes = static_cast<uint64_t>(sz);
    out_hex = smrast::common::sha256_hex(smrast::common::sha256_bytes(buf.data(), buf.size()));
    return true;
}

} // namespace

bool sm_compile_trace_dir(const SmTraceCompileOptions& opts, SmTraceCompileStats& out_stats) {
    out_stats = {};
    auto t0 = std::chrono::steady_clock::now();

    TraceCompileState st(opts);
    st.mem_opt.set_adaptive_xor(opts.adaptive_xor);
    st.mem_opt.set_byte_shuffle(opts.byte_shuffle);
    if (!st.zstd.init()) {
        fprintf(stderr, "[smrast_trace_compile] ERROR: libzstd not available\n");
        return false;
    }

    char src_real[PATH_MAX]{};
    std::string src_abs = (realpath(opts.src_dir.c_str(), src_real) != nullptr) ? std::string(src_real) : opts.src_dir;
    st.pool_dir = src_abs + "/pool";
    {
        struct stat pst{};
        if (stat(st.pool_dir.c_str(), &pst) != 0 || !S_ISDIR(pst.st_mode)) {
            const std::string parent_pool = src_abs + "/../pool";
            if (stat(parent_pool.c_str(), &pst) == 0 && S_ISDIR(pst.st_mode)) {
                char rpb[PATH_MAX]{};
                st.pool_dir = (realpath(parent_pool.c_str(), rpb) != nullptr) ? std::string(rpb) : parent_pool;
            }
        }
    }
    {
        struct stat snap_st{};
        if (stat((src_abs + "/snapshot.smsn").c_str(), &snap_st) == 0) {
            st.mem_opt.set_default_untracked_external(true);
        }
    }

    // R3-15: Compile into a fresh empty staging directory and atomically swap into opts.dst_dir on success.
    // On ANY failure, clean up staging so opts.dst_dir is NEVER contaminated with partial or stale GOPs!
    std::string dst_clean = opts.dst_dir;
    while (dst_clean.size() > 1u && dst_clean.back() == '/') dst_clean.pop_back();
    static std::atomic<uint64_t> s_stage_seq{0u};
    const uint64_t seq = s_stage_seq.fetch_add(1u, std::memory_order_relaxed);
    const std::string stage_dir = dst_clean + ".staging." +
                                  std::to_string(static_cast<unsigned long long>(getpid())) + "." +
                                  std::to_string(static_cast<unsigned long long>(seq));
    {
        const size_t slash = stage_dir.find_last_of('/');
        if (slash != std::string::npos && slash > 0u) {
            (void)mkdir_parents(stage_dir.substr(0u, slash));
        }
    }
    remove_tree_recursive(stage_dir);
    if (mkdir(stage_dir.c_str(), 0755) != 0) {
        fprintf(stderr, "[smrast_trace_compile] ERROR: failed creating staging dir %s: %s\n",
                stage_dir.c_str(), strerror(errno));
        return false;
    }
    struct StageCleanup {
        std::string dir;
        bool committed = false;
        ~StageCleanup() { if (!committed && !dir.empty()) remove_tree_recursive(dir); }
    } stage_guard{stage_dir, false};

    st.src_pool_compiled_dir = src_abs + "/pool_compiled";
    st.pool_compiled_dir = stage_dir + "/pool_compiled";
    make_symlink_if_exists(src_abs + "/live_frames", stage_dir + "/live_frames");
    copy_file_bytes(src_abs + "/app_info.json", stage_dir + "/app_info.json");
    copy_file_bytes(src_abs + "/appinfo.txt", stage_dir + "/appinfo.txt");
    make_symlink_if_exists(src_abs + "/audio.wav", stage_dir + "/audio.wav");
    make_symlink_if_exists(src_abs + "/audio.pcm", stage_dir + "/audio.pcm");

    PoolRefCollector pool_refs;
    std::vector<std::string> written_artifacts;

    // 1. Discover & sort init_p* chunks (already prefix-trimmed traces) and frame files
    std::vector<std::string> init_chunk_files;
    std::vector<std::string> frame_files;
    if (DIR* d = opendir(src_abs.c_str())) {
        while (auto* e = readdir(d)) {
            std::string name = e->d_name;
            if (name.size() > 10 && name.rfind("init_p", 0) == 0 && name.find(".smcl") != std::string::npos) {
                init_chunk_files.push_back(name);
            } else if (name.size() > 6 && name[0] == 'f' && name.find(".smcl") != std::string::npos) {
                frame_files.push_back(name);
            }
        }
        closedir(d);
    }
    std::sort(init_chunk_files.begin(), init_chunk_files.end());
    std::sort(frame_files.begin(), frame_files.end());
    if (opts.max_frames > 0 && frame_files.size() > opts.max_frames) {
        frame_files.resize(static_cast<size_t>(opts.max_frames));
    }

    // 1b. Canonical Sync IR proof before single-queue flattening (P0-06 fail-closed gate)
    if (opts.flatten_single_queue) {
        smrast::sync::SyncGraph sg;
        smrast::trace::TraceScanSummary ssum{};
        if (!smrast::trace::scan_trace_dir_to_sync_graph(src_abs, sg, ssum)) {
            fprintf(stderr, "[smrast_trace_compile] ERROR: sync-graph pre-scan failed before --flatten-single-queue: %s\n",
                    ssum.error_detail.c_str());
            return false;
        }
        auto sqp = sg.plan_single_queue();
        if (!sqp.ok) {
            fprintf(stderr, "[smrast_trace_compile] ERROR: --flatten-single-queue REJECTED (graph not provably flattenable; diags=%zu)\n",
                    sqp.diagnostics.size());
            for (size_t di = 0; di < std::min<size_t>(sqp.diagnostics.size(), 10u); ++di) {
                fprintf(stderr, "  [sync-diag %zu] %s\n", di, sqp.diagnostics[di].detail.c_str());
            }
            return false;
        }
    }

    // 2. Pass 0: Global Pre-Scan (reachability for dead pruning + dynamic DS discovery for ping-pong)
    if (!st.prescan.run(src_abs, st.pool_dir, st.src_pool_compiled_dir, st.zstd, init_chunk_files, frame_files,
                        opts.prune_dead_objects, opts.rename_ds_pingpong && opts.optimize_copy_ds)) {
        fprintf(stderr, "[smrast_trace_compile] ERROR: global prescan failed\n");
        return false;
    }
    if (opts.rename_ds_pingpong && opts.optimize_copy_ds && !st.prescan.pingpong_remap.empty()) {
        if (!(opts.pack_gop_cbs && opts.gop_size > 0u)) mkdir(st.pool_compiled_dir.c_str(), 0755);
        st.pingpong_active = true;
        for (const auto& kv : st.prescan.pingpong_remap) {
            st.pingpong.register_pingpong_set(kv.first, kv.second);
        }
        out_stats.pingpong_ds_cloned = st.prescan.pingpong_remap.size();
    }

    // 3. Compile init.smcl(.zst) if present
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
            append_u64(out_init, im); append_u32(out_init, iv); append_u32(out_init, ir);
            st.cur_bank = 0u;
            st.pingpong.begin_frame(0u);
            bool dummy_lc = false;
            if (!st.compile_stream(ic, out_init, true, false, false, dummy_lc)) return false;
            out_stats.dst_raw_bytes += out_init.size();
            const bool need_pool_refs_init = (opts.pool_closure != SmPoolClosureMode::Symlink) || !st.src_pool_compiled_dir.empty();
            if (need_pool_refs_init) collect_packet_pool_refs(out_init.data(), out_init.size(), pool_refs);
            const int init_zlvl = (opts.zstd_level > 3) ? opts.zstd_level : std::min(opts.zstd_level, 1);
            if (!st.zstd.write_zst_file(stage_dir + "/init.smcl.zst", out_init, init_zlvl, &out_stats.dst_disk_bytes, 0, 8)) {
                fprintf(stderr, "[smrast_trace_compile] ERROR: failed writing init.smcl.zst\n");
                return false;
            }
            written_artifacts.push_back("init.smcl.zst");
        }
    }

    // 4. Compile frames (with optional Pass 6 Prefix Trim + Multi-Frame GOP Pack with Zstd LDM --long)
    constexpr size_t kMaxInitChunkBytes = 128ull * 1024ull * 1024ull;
    std::vector<uint8_t> init_chunk_buf;
    uint32_t init_chunk_idx = 0;

    // 3b. Compile any existing prefix-trimmed init_p*.smcl(.zst) chunks in sorted order
    for (const auto& icf : init_chunk_files) {
        std::vector<uint8_t> ipkt;
        const std::string init_path = src_abs + "/" + icf;
        if (!st.zstd.read_file(init_path, ipkt, &out_stats.src_disk_bytes) || ipkt.size() < 16) {
            fprintf(stderr, "[smrast_trace_compile] ERROR: unreadable %s\n", init_path.c_str());
            return false;
        }
        out_stats.src_raw_bytes += ipkt.size();
        Cursor ic{ipkt.data(), ipkt.size(), 0, true};
        uint64_t im = ic.u64(); uint32_t iv = ic.u32(); uint32_t ir = ic.u32();
        if (im != 0x003230494C434D53ull || iv != 2u) {
            fprintf(stderr, "[smrast_trace_compile] ERROR: bad init chunk header in %s\n", init_path.c_str());
            return false;
        }
        std::vector<uint8_t> out_init;
        out_init.reserve(ipkt.size());
        append_u64(out_init, im); append_u32(out_init, iv); append_u32(out_init, ir);
        st.cur_bank = 0u;
        st.pingpong.begin_frame(0u);
        bool dummy_lc = false;
        if (!st.compile_stream(ic, out_init, true, true, false, dummy_lc)) {
            fprintf(stderr, "[smrast_trace_compile] ERROR: failed compiling init chunk %s\n", icf.c_str());
            return false;
        }
        char fn[64];
        snprintf(fn, sizeof(fn), "init_p%04u.smcl.zst", init_chunk_idx++);
        out_stats.dst_raw_bytes += out_init.size();
        if (opts.pool_closure != SmPoolClosureMode::Symlink || !st.src_pool_compiled_dir.empty()) {
            collect_packet_pool_refs(out_init.data(), out_init.size(), pool_refs);
        }
        if (!st.zstd.write_zst_file(stage_dir + "/" + fn, out_init, std::min(opts.zstd_level, 1),
                                    &out_stats.dst_disk_bytes, 0, 8)) {
            fprintf(stderr, "[smrast_trace_compile] ERROR: failed writing %s\n", fn);
            return false;
        }
        written_artifacts.push_back(fn);
        out_stats.init_chunks_written++;
    }
    auto flush_init_chunk = [&]() -> bool {
        if (init_chunk_buf.size() <= 16) { init_chunk_buf.clear(); return true; }
        char fn[64];
        snprintf(fn, sizeof(fn), "init_p%04u.smcl.zst", init_chunk_idx++);
        out_stats.dst_raw_bytes += init_chunk_buf.size();
        if (opts.pool_closure != SmPoolClosureMode::Symlink || !st.src_pool_compiled_dir.empty()) {
            collect_packet_pool_refs(init_chunk_buf.data(), init_chunk_buf.size(), pool_refs);
        }
        if (!st.zstd.write_zst_file(stage_dir + "/" + fn, init_chunk_buf, std::min(opts.zstd_level, 1),
                                    &out_stats.dst_disk_bytes, 0, 8)) {
            fprintf(stderr, "[smrast_trace_compile] ERROR: failed writing %s\n", fn);
            return false;
        }
        written_artifacts.push_back(fn);
        out_stats.init_chunks_written++;
        init_chunk_buf.clear();
        return true;
    };
    auto ensure_init_chunk_hdr = [&]() {
        if (init_chunk_buf.empty()) {
            init_chunk_buf.reserve(kMaxInitChunkBytes + 1024 * 1024);
            append_u64(init_chunk_buf, 0x003230494C434D53ull); // "SMCLI02\0"
            append_u32(init_chunk_buf, 2u);
            append_u32(init_chunk_buf, 0u);
        }
    };

    std::vector<std::pair<uint64_t, std::vector<uint8_t>>> gop_frames;
    std::vector<uint8_t> gop_pack_buf;
    uint32_t gop_idx = 0;
    std::unordered_set<uint64_t> embedded_cb_keys;
    std::vector<SmGopBlobInput> gop_blobs;
    std::unordered_set<uint64_t> gop_blob_seen;
    size_t gop_raw_accum = 0u;
    constexpr size_t kMaxGopRawBytes = 512ull * 1024ull * 1024ull;
    auto flush_gop_pack = [&]() -> bool {
        if (gop_frames.empty()) return true;
        if (opts.pack_gop_cbs && !gop_blobs.empty()) {
            sm_encode_gop_pack_v2(gop_frames, gop_blobs, gop_pack_buf);
            for (const auto& b : gop_blobs) {
                embedded_cb_keys.insert(cb_key(b.h0, b.h1));
                out_stats.gop_cbs_packed++;
                out_stats.gop_cb_raw_bytes += b.data.size();
            }
        } else {
            sm_encode_gop_pack(gop_frames, gop_pack_buf);
        }
        char fn[64];
        snprintf(fn, sizeof(fn), "g%06u.smgp.zst", gop_idx++);
        if (!st.zstd.write_zst_file(stage_dir + "/" + fn, gop_pack_buf, opts.zstd_level,
                                    &out_stats.dst_disk_bytes, opts.zstd_long_log, 8)) {
            fprintf(stderr, "[smrast_trace_compile] ERROR: failed writing %s\n", fn);
            return false;
        }
        written_artifacts.push_back(fn);
        out_stats.gop_packs_written++;
        gop_frames.clear();
        gop_blobs.clear();
        gop_blob_seen.clear();
        gop_raw_accum = 0u;
        return true;
    };

    std::vector<uint8_t> raw_pkt;
    std::vector<uint8_t> body_out;
    std::vector<uint8_t> full_out;
    bool prefix_flushed = (opts.trim_start_frame <= 1u);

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

        const bool in_prefix = (opts.trim_start_frame > 1u && fid < opts.trim_start_frame);
        if (!in_prefix && !prefix_flushed) {
            // Flush any pending CopyDS into final init chunk before entering real frames
            ensure_init_chunk_hdr();
            st.flush_all_pending(init_chunk_buf, false);
            if (!flush_init_chunk()) return false;
            prefix_flushed = true;
        }

        const bool is_last_frame = (idx + 1 == frame_files.size());
        const bool can_pp_this = (!in_prefix && st.pingpong_active && st.prescan.frame_can_pingpong[idx]);
        // Alternate Bank 0 <-> Bank 1 on steady-state ping-pong frames (including prefix init sub-frames!)
        const uint8_t next_bank = can_pp_this ? static_cast<uint8_t>(st.prev_frame_bank ^ 1u) : 0u;
        st.cur_bank = next_bank;
        st.pingpong.begin_frame(next_bank);
        st.ds_opt.begin_frame();

        body_out.clear();
        body_out.reserve(raw_pkt.size() / 2 + 1024);
        bool has_lc = false;
        const bool carry_ds = (st.pingpong_active && !is_last_frame);
        if (!st.compile_stream(fc, body_out, /*is_init=*/in_prefix, /*strip_present=*/in_prefix, carry_ds, has_lc)) {
            fprintf(stderr, "[smrast_trace_compile] ERROR: failed compiling frame %s (fid=%llu)\n",
                    fn.c_str(), static_cast<unsigned long long>(fid));
            return false;
        }

        SmFramePipelineHint hint{};
        const uint16_t exact_sd = (idx < st.prescan.frame_safe_depth.size()) ? st.prescan.frame_safe_depth[idx] : 1u;
        if (st.pingpong_active) {
            if (can_pp_this && !has_lc && next_bank != st.prev_frame_bank) {
                // Provably 2-deep concurrent: F uses Bank `next_bank`, F-1 uses Bank `prev_frame_bank` (disjoint!)
                hint.safe_depth = 2u;
                out_stats.frames_depth2++;
            } else {
                hint.safe_depth = 1u;
                if (has_lc) hint.flags |= SMCL_PIPE_HINT_LIFECYCLE_OP;
                else hint.flags |= SMCL_PIPE_HINT_DS_HAZARD_PREV1;
                out_stats.frames_depth1++;
            }
        } else if (exact_sd >= 2u) {
            hint.safe_depth = exact_sd;
            out_stats.frames_depth2++;
        } else {
            hint.safe_depth = 1u;
            if (has_lc) hint.flags |= SMCL_PIPE_HINT_LIFECYCLE_OP;
            else hint.flags |= SMCL_PIPE_HINT_DS_HAZARD_PREV1;
            out_stats.frames_depth1++;
        }
        st.prev_frame_bank = next_bank;

        if (in_prefix) {
            ensure_init_chunk_hdr();
            sm_encode_pipeline_hint(hint, init_chunk_buf);
            append_raw(init_chunk_buf, body_out.data(), body_out.size());
            out_stats.frames_folded_init++;
            if (init_chunk_buf.size() >= kMaxInitChunkBytes) {
                if (!flush_init_chunk()) return false;
            }
        } else {
            full_out.clear();
            full_out.reserve(28 + 9 + body_out.size());
            append_u64(full_out, magic); append_u64(full_out, fid);
            append_u32(full_out, is_gop); append_u32(full_out, r1); append_u32(full_out, r2);
            sm_encode_pipeline_hint(hint, full_out);
            append_raw(full_out, body_out.data(), body_out.size());

            out_stats.dst_raw_bytes += full_out.size();
            if (opts.pool_closure != SmPoolClosureMode::Symlink || !st.src_pool_compiled_dir.empty()) {
                collect_packet_pool_refs(full_out.data(), full_out.size(), pool_refs);
            }
            if (opts.gop_size > 0u) {
                gop_raw_accum += full_out.size();
                if (opts.pack_gop_cbs) {
                    PoolRefCollector frefs;
                    collect_packet_pool_refs(full_out.data(), full_out.size(), frefs);
                    for (const auto& r : frefs.refs) {
                        if (r.ext != "cb") continue;
                        const uint64_t ck = cb_key(r.h0, r.h1);
                        if (!gop_blob_seen.insert(ck).second) continue;
                        auto imit = st.inmem_compiled_cbs.find(ck);
                        if (imit != st.inmem_compiled_cbs.end()) {
                            SmGopBlobInput bi{r.h0, r.h1, imit->second};
                            gop_raw_accum += bi.data.size();
                            gop_blobs.push_back(std::move(bi));
                        } else {
                            std::string sp = find_pool_file_exact(st.pool_compiled_dir, r.h0, r.h1, "cb");
                            if (sp.empty()) sp = find_src_pool_file(st.pool_dir, st.src_pool_compiled_dir, r.h0, r.h1, "cb");
                            if (!sp.empty()) {
                                SmGopBlobInput bi{r.h0, r.h1, {}};
                                if (st.zstd.read_file(sp, bi.data)) {
                                    gop_raw_accum += bi.data.size();
                                    gop_blobs.push_back(std::move(bi));
                                }
                            }
                        }
                    }
                }
                gop_frames.push_back({fid, std::move(full_out)});
                full_out.clear();
                if (gop_frames.size() >= opts.gop_size || gop_raw_accum >= kMaxGopRawBytes) {
                    if (!flush_gop_pack()) return false;
                }
            } else {
                std::string out_fn = fn;
                if (out_fn.size() < 4 || out_fn.substr(out_fn.size() - 4) != ".zst") out_fn += ".zst";
                if (!st.zstd.write_zst_file(stage_dir + "/" + out_fn, full_out, opts.zstd_level, &out_stats.dst_disk_bytes)) {
                    fprintf(stderr, "[smrast_trace_compile] ERROR: failed writing %s\n", out_fn.c_str());
                    return false;
                }
                written_artifacts.push_back(out_fn);
            }
        }

        out_stats.frames_compiled++;
        if (out_stats.frames_compiled == 1 || (out_stats.frames_compiled % 200) == 0 ||
            out_stats.frames_compiled == frame_files.size()) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("[smrast_trace_compile] %llu/%zu frames (%.1fs) | raw %.1f -> %.1f MB | pipes pruned %llu/%llu | CopyDS %llu -> %llu | depth2=%llu\n",
                   static_cast<unsigned long long>(out_stats.frames_compiled), frame_files.size(), dt,
                   static_cast<double>(out_stats.src_raw_bytes) / (1024.0 * 1024.0),
                   static_cast<double>(out_stats.dst_raw_bytes) / (1024.0 * 1024.0),
                   static_cast<unsigned long long>(st.pipes_pruned),
                   static_cast<unsigned long long>(st.pipes_total),
                   static_cast<unsigned long long>(st.ds_opt.stat_copy_entries_in),
                   static_cast<unsigned long long>(st.ds_opt.stat_copy_entries_out),
                   static_cast<unsigned long long>(out_stats.frames_depth2));
            fflush(stdout);
        }
    }
    if (!prefix_flushed) {
        ensure_init_chunk_hdr();
        st.flush_all_pending(init_chunk_buf, false);
        if (!flush_init_chunk()) return false;
    }
    if (!flush_gop_pack()) return false;

    out_stats.dst_disk_bytes += st.compiled_cb_disk_bytes;
    out_stats.mem_writes_in = st.mem_opt.stat_input_writes;
    out_stats.mem_xor_in = st.mem_opt.stat_input_xor_writes;
    out_stats.mem_bytes_in = st.mem_opt.stat_input_bytes;
    out_stats.upload_batches_out = st.mem_opt.stat_output_batches;
    out_stats.upload_xor_batches_out = st.mem_opt.stat_output_xor_batches;
    out_stats.upload_shuffle_batches_out = st.mem_opt.stat_output_shuffle_batches;
    out_stats.upload_spans_out = st.mem_opt.stat_output_spans;
    out_stats.upload_bytes_out = st.mem_opt.stat_output_bytes;
    out_stats.copy_ds_ops_in = st.ds_opt.stat_copy_ops_in;
    out_stats.copy_ds_entries_in = st.ds_opt.stat_copy_entries_in;
    out_stats.copy_ds_batches_out = st.ds_opt.stat_copy_batches_out;
    out_stats.copy_ds_entries_out = st.ds_opt.stat_copy_entries_out;
    out_stats.copy_ds_slots_noop = st.ds_opt.stat_copy_slots_noop;
    out_stats.pipes_total = st.pipes_total;
    out_stats.pipes_pruned = st.pipes_pruned;
    out_stats.mods_total = st.mods_total;
    out_stats.mods_pruned = st.mods_pruned;
    out_stats.pingpong_catchup_slots = st.pingpong.stat_catchup_slots;
    out_stats.cbs_rewritten = st.cbs_rewritten;
    out_stats.submits_in = st.submits_in;
    out_stats.submits_flattened = st.submits_flattened;
    out_stats.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (opts.flatten_single_queue && st.submits_unflattened > 0u) {
        fprintf(stderr, "[smrast_trace_compile] ERROR: --flatten-single-queue fail-closed: %llu submits could not be flattened cleanly\n",
                (unsigned long long)st.submits_unflattened);
        return false;
    }

    // Include pool blobs (e.g. *.spv.zst) referenced inside mid-session snapshot.smsn OBJS section!
    if (opts.pool_closure != SmPoolClosureMode::Symlink || !st.src_pool_compiled_dir.empty()) {
        collect_snapshot_objs_pool_refs(src_abs + "/snapshot.smsn", st.zstd, pool_refs);
    }

    // R3-15: Materialize ONLY the minimal referenced pool closure (not all unreferenced files in src pool!)
    uint64_t pool_blobs_materialized = 0u;
    if (!materialize_referenced_pool_closure(st.pool_dir, st.src_pool_compiled_dir,
                                             stage_dir + "/pool",
                                             st.pool_compiled_dir, opts.pool_closure,
                                             pool_refs, embedded_cb_keys, pool_blobs_materialized)) {
        fprintf(stderr, "[smrast_trace_compile] ERROR: failed materializing referenced hermetic pool closure\n");
        return false;
    }

    // Section 5.3 / R3-15: Emit hermetic trace_manifest.json from ONLY written_artifacts in stage_dir
    {
        std::sort(written_artifacts.begin(), written_artifacts.end());
        written_artifacts.erase(std::unique(written_artifacts.begin(), written_artifacts.end()), written_artifacts.end());
        const char* mode_s = (opts.pool_closure == SmPoolClosureMode::Hardlink) ? "hardlink"
                           : (opts.pool_closure == SmPoolClosureMode::Copy)     ? "copy" : "symlink";
        std::ostringstream mj;
        mj << "{\n"
           << "  \"schema_version\": 2,\n"
           << "  \"pool_closure_mode\": \"" << mode_s << "\",\n"
           << "  \"pool_blobs_materialized\": " << pool_blobs_materialized << ",\n"
           << "  \"compiler_options\": {\n"
           << "    \"optimize_mem\": " << (opts.optimize_mem ? "true" : "false") << ",\n"
           << "    \"adaptive_xor\": " << (opts.adaptive_xor ? "true" : "false") << ",\n"
           << "    \"byte_shuffle\": " << (opts.byte_shuffle ? "true" : "false") << ",\n"
           << "    \"pack_gop_cbs\": " << (opts.pack_gop_cbs ? "true" : "false") << ",\n"
           << "    \"optimize_copy_ds\": " << (opts.optimize_copy_ds ? "true" : "false") << ",\n"
           << "    \"prune_dead_objects\": " << (opts.prune_dead_objects ? "true" : "false") << ",\n"
           << "    \"rename_ds_pingpong\": " << (opts.rename_ds_pingpong ? "true" : "false") << ",\n"
           << "    \"flatten_single_queue\": " << (opts.flatten_single_queue ? "true" : "false") << ",\n"
           << "    \"gop_size\": " << opts.gop_size << ",\n"
           << "    \"zstd_level\": " << opts.zstd_level << "\n"
           << "  },\n"
           << "  \"pass_witness\": {\n"
           << "    \"frames_compiled\": " << out_stats.frames_compiled << ",\n"
           << "    \"mem_writes_in\": " << out_stats.mem_writes_in << ",\n"
           << "    \"upload_batches_out\": " << out_stats.upload_batches_out << ",\n"
           << "    \"copy_ds_entries_in\": " << out_stats.copy_ds_entries_in << ",\n"
           << "    \"copy_ds_entries_out\": " << out_stats.copy_ds_entries_out << ",\n"
           << "    \"pipes_total\": " << out_stats.pipes_total << ",\n"
           << "    \"pipes_pruned\": " << out_stats.pipes_pruned << ",\n"
           << "    \"pingpong_ds_cloned\": " << out_stats.pingpong_ds_cloned << ",\n"
           << "    \"submits_in\": " << out_stats.submits_in << ",\n"
           << "    \"submits_flattened\": " << out_stats.submits_flattened << "\n"
           << "  },\n"
           << "  \"artifacts\": [\n";
        for (size_t i = 0; i < written_artifacts.size(); ++i) {
            uint64_t abytes = 0u;
            std::string asha;
            if (!sha256_file_hex(stage_dir + "/" + written_artifacts[i], abytes, asha)) {
                fprintf(stderr, "[smrast_trace_compile] ERROR: failed hashing artifact %s\n", written_artifacts[i].c_str());
                return false;
            }
            mj << "    {\"file\": \"" << smrast::common::json_escape(written_artifacts[i])
               << "\", \"bytes\": " << abytes << ", \"sha256\": \"" << asha << "\"}"
               << (i + 1 < written_artifacts.size() ? "," : "") << "\n";
        }
        mj << "  ]\n}\n";
        const std::string mpath = stage_dir + "/trace_manifest.json";
        const std::string mtmp = mpath + ".tmp";
        FILE* mf = fopen(mtmp.c_str(), "wb");
        if (!mf) return false;
        const std::string mstr = mj.str();
        bool mok = (fwrite(mstr.data(), 1, mstr.size(), mf) == mstr.size()) && (fclose(mf) == 0);
        if (!mok || rename(mtmp.c_str(), mpath.c_str()) != 0) {
            unlink(mtmp.c_str());
            return false;
        }
    }

    // Atomic directory swap: stage_dir -> dst_clean (zero stale GOPs left from prior compilations!)
    struct stat dst_st{};
    std::string old_backup;
    if (lstat(dst_clean.c_str(), &dst_st) == 0) {
        old_backup = dst_clean + ".old." +
                     std::to_string(static_cast<unsigned long long>(getpid())) + "." +
                     std::to_string(static_cast<unsigned long long>(seq));
        remove_tree_recursive(old_backup);
        if (rename(dst_clean.c_str(), old_backup.c_str()) != 0) {
            fprintf(stderr, "[smrast_trace_compile] ERROR: failed rotating existing output dir %s: %s\n",
                    dst_clean.c_str(), strerror(errno));
            return false;
        }
    }
    if (rename(stage_dir.c_str(), dst_clean.c_str()) != 0) {
        fprintf(stderr, "[smrast_trace_compile] ERROR: failed committing staging dir %s -> %s: %s\n",
                stage_dir.c_str(), dst_clean.c_str(), strerror(errno));
        if (!old_backup.empty()) (void)rename(old_backup.c_str(), dst_clean.c_str());
        return false;
    }
    stage_guard.committed = true;
    if (!old_backup.empty()) remove_tree_recursive(old_backup);
    return true;
}
