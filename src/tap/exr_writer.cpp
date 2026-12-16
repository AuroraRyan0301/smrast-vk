#include "smrast/tap/exr_writer.h"
#include "smrast/common/host_quota.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#if __has_include(<zlib.h>)
#include <zlib.h>
#define SMRAST_HAVE_ZLIB_HEADER 1
#else
#define SMRAST_HAVE_ZLIB_HEADER 0
#endif

namespace smrast::tap {

namespace {
thread_local ExrLeafBatchRunner g_tls_exr_runner = nullptr;
thread_local void* g_tls_exr_runner_ctx = nullptr;
std::atomic<bool> g_exr_fallback_pool_created{false};
} // namespace

ScopedExrLeafBatchRunner::ScopedExrLeafBatchRunner(ExrLeafBatchRunner runner, void* ctx) noexcept
    : prev_runner(g_tls_exr_runner), prev_ctx(g_tls_exr_runner_ctx) {
    g_tls_exr_runner = runner;
    g_tls_exr_runner_ctx = ctx;
}

ScopedExrLeafBatchRunner::~ScopedExrLeafBatchRunner() noexcept {
    g_tls_exr_runner = prev_runner;
    g_tls_exr_runner_ctx = prev_ctx;
}

bool exr_fallback_pool_created() noexcept {
    return g_exr_fallback_pool_created.load(std::memory_order_acquire);
}

namespace {

using CompressBoundFn = unsigned long (*)(unsigned long);
using Compress2Fn = int (*)(uint8_t*, unsigned long*, const uint8_t*, unsigned long, int);
using UncompressFn = int (*)(uint8_t*, unsigned long*, const uint8_t*, unsigned long);
#if SMRAST_HAVE_ZLIB_HEADER
using ZlibVersionFn = const char* (*)();
using DeflateInitFn = int (*)(z_streamp, int, const char*, int);
using DeflateFn = int (*)(z_streamp, int);
using DeflateResetFn = int (*)(z_streamp);
using DeflateEndFn = int (*)(z_streamp);
#endif

struct ZlibDyn {
    void* handle = nullptr;
    CompressBoundFn compressBound = nullptr;
    Compress2Fn compress2 = nullptr;
    UncompressFn uncompress = nullptr;
#if SMRAST_HAVE_ZLIB_HEADER
    ZlibVersionFn zlibVersion = nullptr;
    DeflateInitFn deflateInit_ = nullptr;
    DeflateFn deflate = nullptr;
    DeflateResetFn deflateReset = nullptr;
    DeflateEndFn deflateEnd = nullptr;
    bool stream_ready = false;
#endif
    bool loaded = false;

    ZlibDyn() {
        const char* libs[] = {"libz.so.1", "libz.so", "libz.1.dylib", "libz.dylib"};
        for (const char* name : libs) {
            handle = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
            if (handle) break;
        }
        if (handle) {
            compressBound = reinterpret_cast<CompressBoundFn>(dlsym(handle, "compressBound"));
            compress2 = reinterpret_cast<Compress2Fn>(dlsym(handle, "compress2"));
            uncompress = reinterpret_cast<UncompressFn>(dlsym(handle, "uncompress"));
            loaded = (compressBound && compress2 && uncompress);
#if SMRAST_HAVE_ZLIB_HEADER
            zlibVersion = reinterpret_cast<ZlibVersionFn>(dlsym(handle, "zlibVersion"));
            deflateInit_ = reinterpret_cast<DeflateInitFn>(dlsym(handle, "deflateInit_"));
            deflate = reinterpret_cast<DeflateFn>(dlsym(handle, "deflate"));
            deflateReset = reinterpret_cast<DeflateResetFn>(dlsym(handle, "deflateReset"));
            deflateEnd = reinterpret_cast<DeflateEndFn>(dlsym(handle, "deflateEnd"));
            stream_ready = (loaded && zlibVersion && deflateInit_ && deflate && deflateReset && deflateEnd);
#endif
        }
    }
};

const ZlibDyn& get_zlib() noexcept {
    static const ZlibDyn z;
    return z;
}

// Reusable per-worker zlib level-1 deflate stream (bit-exact with compress2(..., 1) while avoiding
// per-scanline deflateInit/deflateEnd allocations across thousands of ZIPS scanlines).
class ZlibDeflater {
public:
    ZlibDeflater() = default;
    ~ZlibDeflater() {
#if SMRAST_HAVE_ZLIB_HEADER
        if (inited_) {
            get_zlib().deflateEnd(&strm_);
            inited_ = false;
        }
#endif
    }
    ZlibDeflater(const ZlibDeflater&) = delete;
    ZlibDeflater& operator=(const ZlibDeflater&) = delete;

    bool compress_level1(const uint8_t* src, size_t n, std::vector<uint8_t>& out_chunk) {
        const auto& z = get_zlib();
        if (!z.loaded || n == 0u) return false;
        const unsigned long bound = z.compressBound(static_cast<unsigned long>(n));
        out_chunk.resize(static_cast<size_t>(bound));
#if SMRAST_HAVE_ZLIB_HEADER
        if (z.stream_ready && n <= static_cast<size_t>(UINT_MAX) && bound <= static_cast<unsigned long>(UINT_MAX)) {
            if (!inited_) {
                strm_.zalloc = Z_NULL;
                strm_.zfree = Z_NULL;
                strm_.opaque = Z_NULL;
                const char* ver = z.zlibVersion();
                if (ver && z.deflateInit_(&strm_, 1, ver, static_cast<int>(sizeof(z_stream))) == Z_OK) {
                    inited_ = true;
                }
            } else if (z.deflateReset(&strm_) != Z_OK) {
                z.deflateEnd(&strm_);
                inited_ = false;
                strm_.zalloc = Z_NULL;
                strm_.zfree = Z_NULL;
                strm_.opaque = Z_NULL;
                const char* ver = z.zlibVersion();
                if (ver && z.deflateInit_(&strm_, 1, ver, static_cast<int>(sizeof(z_stream))) == Z_OK) {
                    inited_ = true;
                }
            }
            if (inited_) {
                strm_.next_in = const_cast<Bytef*>(reinterpret_cast<const Bytef*>(src));
                strm_.avail_in = static_cast<uInt>(n);
                strm_.next_out = reinterpret_cast<Bytef*>(out_chunk.data());
                strm_.avail_out = static_cast<uInt>(bound);
                const int rc = z.deflate(&strm_, Z_FINISH);
                if (rc == Z_STREAM_END) {
                    const size_t produced = static_cast<size_t>(strm_.total_out);
                    if (produced >= n) return false;
                    out_chunk.resize(produced);
                    return true;
                }
                z.deflateEnd(&strm_);
                inited_ = false;
            }
        }
#endif
        unsigned long dst_len = bound;
        const int rc = z.compress2(out_chunk.data(), &dst_len, src, static_cast<unsigned long>(n), 1);
        if (rc != 0 || dst_len >= n) return false;
        out_chunk.resize(static_cast<size_t>(dst_len));
        return true;
    }

private:
#if SMRAST_HAVE_ZLIB_HEADER
    z_stream strm_{};
    bool inited_ = false;
#endif
};

// OpenEXR ImfZip exact forward transform: even/odd byte interleave + delta predictor.
void exr_zip_apply_predictor(const uint8_t* raw, size_t n, std::vector<uint8_t>& tmp) {
    tmp.resize(n);
    if (n == 0u) return;
    const size_t half = (n + 1u) / 2u;
    uint8_t* t1 = tmp.data();
    uint8_t* t2 = tmp.data() + half;
    size_t i = 0u;
    for (; i + 1u < n; i += 2u) {
        *t1++ = raw[i];
        *t2++ = raw[i + 1u];
    }
    if (i < n) *t1 = raw[i];
    uint8_t* d = tmp.data();
    for (size_t k = n - 1u; k >= 1u; --k) {
        d[k] = static_cast<uint8_t>((static_cast<int>(d[k]) - static_cast<int>(d[k - 1u]) + 128) & 0xFF);
    }
}

// OpenEXR ImfZip exact inverse transform: reconstruct predictor + de-interleave even/odd bytes.
void exr_zip_reconstruct(std::vector<uint8_t>& buf, std::vector<uint8_t>& out) {
    const size_t n = buf.size();
    out.resize(n);
    if (n == 0u) return;
    for (size_t i = 1u; i < n; ++i) {
        int d = static_cast<int>(buf[i - 1u]) + static_cast<int>(buf[i]) - 128;
        buf[i] = static_cast<uint8_t>(d & 0xFF);
    }
    const size_t half = (n + 1u) / 2u;
    size_t t1 = 0u;
    size_t t2 = half;
    for (size_t i = 0u; i < n; ++i) {
        if ((i & 1u) == 0u) out[i] = buf[t1++];
        else out[i] = buf[t2++];
    }
}

bool exr_zips_compress_scanline(const uint8_t* raw, size_t n,
                                ZlibDeflater& deflater,
                                std::vector<uint8_t>& scratch_pred,
                                std::vector<uint8_t>& out_chunk) {
    if (n == 0u) return false;
    exr_zip_apply_predictor(raw, n, scratch_pred);
    // OpenEXR specification: if compressed size >= raw size, store raw bytes directly!
    return deflater.compress_level1(scratch_pred.data(), n, out_chunk);
}

bool exr_zips_decompress_scanline(const uint8_t* chunk, size_t chunk_len,
                                  size_t expected_raw_len,
                                  std::vector<uint8_t>& out_raw) {
    if (chunk_len == expected_raw_len) {
        out_raw.assign(chunk, chunk + chunk_len);
        return true;
    }
    if (chunk_len > expected_raw_len) return false;
    const auto& z = get_zlib();
    if (!z.loaded) return false;
    std::vector<uint8_t> inflated(expected_raw_len);
    unsigned long dst_len = static_cast<unsigned long>(expected_raw_len);
    int rc = z.uncompress(inflated.data(), &dst_len, chunk, static_cast<unsigned long>(chunk_len));
    if (rc != 0 || dst_len != expected_raw_len) return false;
    exr_zip_reconstruct(inflated, out_raw);
    return true;
}

inline void push_u8(std::vector<uint8_t>& b, uint8_t v) { b.push_back(v); }
inline void push_i32(std::vector<uint8_t>& b, int32_t v) {
    uint8_t tmp[4]; std::memcpy(tmp, &v, 4); b.insert(b.end(), tmp, tmp + 4);
}
inline void push_u32(std::vector<uint8_t>& b, uint32_t v) {
    uint8_t tmp[4]; std::memcpy(tmp, &v, 4); b.insert(b.end(), tmp, tmp + 4);
}
inline void push_f32(std::vector<uint8_t>& b, float v) {
    uint8_t tmp[4]; std::memcpy(tmp, &v, 4); b.insert(b.end(), tmp, tmp + 4);
}
inline void push_cstr(std::vector<uint8_t>& b, const std::string& s) {
    b.insert(b.end(), s.begin(), s.end());
    b.push_back(0u);
}

inline size_t pixel_type_bytes(ExrPixelType t) {
    switch (t) {
        case ExrPixelType::UINT:  return 4u;
        case ExrPixelType::HALF:  return 2u;
        case ExrPixelType::FLOAT: return 4u;
    }
    return 4u;
}

void push_attr(std::vector<uint8_t>& out, const std::string& name, const std::string& type,
               const std::vector<uint8_t>& payload) {
    push_cstr(out, name);
    push_cstr(out, type);
    push_i32(out, static_cast<int32_t>(payload.size()));
    out.insert(out.end(), payload.begin(), payload.end());
}

void push_attr_str(std::vector<uint8_t>& out, const std::string& name, const std::string& val) {
    std::vector<uint8_t> p(val.begin(), val.end());
    push_attr(out, name, "string", p);
}

void push_attr_u8(std::vector<uint8_t>& out, const std::string& name, const std::string& type, uint8_t v) {
    push_attr(out, name, type, {v});
}

void push_attr_i32(std::vector<uint8_t>& out, const std::string& name, int32_t v) {
    std::vector<uint8_t> p; push_i32(p, v);
    push_attr(out, name, "int", p);
}

void push_attr_f32(std::vector<uint8_t>& out, const std::string& name, float v) {
    std::vector<uint8_t> p; push_f32(p, v);
    push_attr(out, name, "float", p);
}

void push_attr_v2f(std::vector<uint8_t>& out, const std::string& name, float x, float y) {
    std::vector<uint8_t> p; push_f32(p, x); push_f32(p, y);
    push_attr(out, name, "v2f", p);
}

void push_attr_box2i(std::vector<uint8_t>& out, const std::string& name, int32_t x0, int32_t y0, int32_t x1, int32_t y1) {
    std::vector<uint8_t> p; push_i32(p, x0); push_i32(p, y0); push_i32(p, x1); push_i32(p, y1);
    push_attr(out, name, "box2i", p);
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4u);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

} // namespace

bool exr_zips_available() noexcept {
    return get_zlib().loaded;
}

uint32_t cryptomatte_murmurhash3_32(const void* data, size_t len, uint32_t seed) noexcept {
    const uint8_t* bytes = static_cast<const uint8_t*>(data);
    const size_t nblocks = len / 4u;
    uint32_t h1 = seed;
    constexpr uint32_t c1 = 0xcc9e2d51u;
    constexpr uint32_t c2 = 0x1b873593u;
    auto rotl32 = [](uint32_t x, int r) -> uint32_t { return (x << r) | (x >> (32 - r)); };

    for (size_t i = 0; i < nblocks; ++i) {
        uint32_t k1 = 0u;
        std::memcpy(&k1, bytes + i * 4u, 4u);
        k1 *= c1;
        k1 = rotl32(k1, 15);
        k1 *= c2;
        h1 ^= k1;
        h1 = rotl32(h1, 13);
        h1 = h1 * 5u + 0xe6546b64u;
    }
    const uint8_t* tail = bytes + nblocks * 4u;
    uint32_t k1 = 0u;
    switch (len & 3u) {
        case 3u: k1 ^= static_cast<uint32_t>(tail[2]) << 16u; [[fallthrough]];
        case 2u: k1 ^= static_cast<uint32_t>(tail[1]) << 8u;  [[fallthrough]];
        case 1u: k1 ^= static_cast<uint32_t>(tail[0]);
                 k1 *= c1; k1 = rotl32(k1, 15); k1 *= c2; h1 ^= k1; break;
        default: break;
    }
    h1 ^= static_cast<uint32_t>(len);
    h1 ^= h1 >> 16u;
    h1 *= 0x85ebca6bu;
    h1 ^= h1 >> 13u;
    h1 *= 0xc2b2ae35u;
    h1 ^= h1 >> 16u;
    return h1;
}

float cryptomatte_hash_to_float(uint32_t hash) noexcept {
    // Official Cryptomatte uint32_to_float32:
    // keep mantissa bits [0..22], shift exponent away from 0 (subnormal) and 255 (Inf/NaN).
    uint32_t m = hash << 9u >> 9u;
    uint32_t e = (hash >> 23u) & 0xFFu;
    if (e == 0u) e = 1u;
    else if (e == 255u) e = 254u;
    uint32_t bits = (hash & 0x80000000u) | (e << 23u) | m;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4u);
    return f;
}

std::string cryptomatte_hash_hex7(const std::string& layer_name) {
    // Psyop Cryptomatte 1.2 specification: first 7 hex digits of 8-hex MurmurHash3_32.
    uint32_t h = cryptomatte_murmurhash3_32(layer_name.data(), layer_name.size(), 0u);
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%08x", h);
    return std::string(buf, 7u);
}

ExrPart build_cryptomatte_part(const std::string& layer_name,
                               uint32_t width,
                               uint32_t height,
                               const uint64_t* pixel_asset_id,
                               const std::map<uint64_t, std::string>& id_to_name) {
    ExrPart part{};
    part.name = layer_name;
    part.width = width;
    part.height = height;
    const size_t npix = static_cast<size_t>(width) * static_cast<size_t>(height);

    // Precompute MurmurHash3_32 float ID for every observed non-zero asset ID + build complete JSON manifest (R3-13)
    std::map<uint64_t, std::string> complete_names;
    std::unordered_set<uint64_t> seen_ids;
    seen_ids.reserve(id_to_name.size() * 2u + 64u);
    for (const auto& kv : id_to_name) {
        if (kv.first == 0u || kv.second.empty()) continue;
        complete_names[kv.first] = kv.second;
        seen_ids.insert(kv.first);
    }
    if (pixel_asset_id) {
        uint64_t last_seen = 0u;
        for (size_t i = 0; i < npix; ++i) {
            const uint64_t aid = pixel_asset_id[i];
            if (aid == 0u || aid == last_seen) continue;
            last_seen = aid;
            if (seen_ids.insert(aid).second) {
                char fb[32];
                std::snprintf(fb, sizeof(fb), "id_%016llx", static_cast<unsigned long long>(aid));
                complete_names[aid] = fb;
            }
        }
    }

    std::unordered_map<uint64_t, float> id_to_f32;
    id_to_f32.reserve(complete_names.size() * 2u + 16u);
    std::ostringstream manifest;
    manifest << "{";
    bool first = true;
    for (const auto& kv : complete_names) {
        const std::string& label = kv.second;
        uint32_t h = cryptomatte_murmurhash3_32(label.data(), label.size(), 0u);
        id_to_f32[kv.first] = cryptomatte_hash_to_float(h);
        if (!first) manifest << ",";
        first = false;
        char hex8[16];
        std::snprintf(hex8, sizeof(hex8), "%08x", h);
        manifest << "\"" << json_escape(label) << "\":\"" << hex8 << "\"";
    }
    manifest << "}";

    // Rank 00 channels: R = id0 (float32), G = cov0 (1.0f for covered else 0.0f), B = id1 (0.0f), A = cov1 (0.0f)
    const std::string pfx = layer_name + "00.";
    ExrChannel c_a{pfx + "A", ExrPixelType::FLOAT, std::vector<uint8_t>(npix * 4u, 0u)};
    ExrChannel c_b{pfx + "B", ExrPixelType::FLOAT, std::vector<uint8_t>(npix * 4u, 0u)};
    ExrChannel c_g{pfx + "G", ExrPixelType::FLOAT, std::vector<uint8_t>(npix * 4u, 0u)};
    ExrChannel c_r{pfx + "R", ExrPixelType::FLOAT, std::vector<uint8_t>(npix * 4u, 0u)};
    if (pixel_asset_id && !id_to_f32.empty()) {
        uint8_t* r_bytes = c_r.data.data();
        uint8_t* g_bytes = c_g.data.data();
        const float kOne = 1.0f;
        uint64_t last_aid = 0u;
        float last_f = 0.0f;
        bool last_hit = false;
        for (size_t i = 0; i < npix; ++i) {
            const uint64_t aid = pixel_asset_id[i];
            if (aid == 0u) continue;
            if (aid != last_aid) {
                last_aid = aid;
                auto it = id_to_f32.find(aid);
                last_hit = (it != id_to_f32.end());
                last_f = last_hit ? it->second : 0.0f;
            }
            if (last_hit) {
                std::memcpy(r_bytes + i * 4u, &last_f, 4u);
                std::memcpy(g_bytes + i * 4u, &kOne, 4u);
            }
        }
    }
    part.channels.push_back(std::move(c_a));
    part.channels.push_back(std::move(c_b));
    part.channels.push_back(std::move(c_g));
    part.channels.push_back(std::move(c_r));

    const std::string h7 = cryptomatte_hash_hex7(layer_name);
    part.string_attrs["cryptomatte/" + h7 + "/name"]       = layer_name;
    part.string_attrs["cryptomatte/" + h7 + "/hash"]       = "MurmurHash3_32";
    part.string_attrs["cryptomatte/" + h7 + "/conversion"] = "uint32_to_float32";
    part.string_attrs["cryptomatte/" + h7 + "/manifest"]   = manifest.str();
    return part;
}

bool encode_exr_multipart(const std::vector<ExrPart>& parts,
                          std::vector<uint8_t>& out_bytes,
                          std::string* err_out,
                          uint32_t max_threads) {
    out_bytes.clear();
    if (parts.empty()) {
        if (err_out) *err_out = "encode_exr_multipart: zero parts";
        return false;
    }

    // R3-13: Strict OpenEXR 2.0+ multi-part validation (unique names, <= 255B, no embedded NUL,
    // no reserved attr collisions, checked i32 bounds, and unified shared displayWindow across parts).
    auto valid_exr_name = [](const std::string& s) -> bool {
        if (s.empty() || s.size() > 255u) return false;
        return s.find('\0') == std::string::npos;
    };
    static const std::set<std::string> kReservedAttrs = {
        "channels", "chunkCount", "compression", "dataWindow", "displayWindow",
        "lineOrder", "name", "pixelAspectRatio", "screenWindowCenter", "screenWindowWidth", "type"
    };

    struct SortedPart {
        const ExrPart* src = nullptr;
        std::vector<const ExrChannel*> chans;
        size_t row_bytes = 0u;
    };
    std::vector<SortedPart> sparts;
    sparts.reserve(parts.size());
    std::set<std::string> seen_part_names;
    uint32_t shared_disp_w = 0u, shared_disp_h = 0u;
    for (size_t pi = 0; pi < parts.size(); ++pi) {
        const ExrPart& p = parts[pi];
        if (!valid_exr_name(p.name) || p.width == 0u || p.height == 0u ||
            p.width > 65536u || p.height > 65536u || p.channels.empty()) {
            if (err_out) *err_out = "encode_exr_multipart: invalid part name/dimensions at index " + std::to_string(pi);
            return false;
        }
        if (!seen_part_names.insert(p.name).second) {
            if (err_out) *err_out = "encode_exr_multipart: duplicate part name '" + p.name + "'";
            return false;
        }
        for (const auto& kv : p.string_attrs) {
            if (!valid_exr_name(kv.first) || kReservedAttrs.count(kv.first)) {
                if (err_out) *err_out = "encode_exr_multipart: invalid or reserved attribute name '" + kv.first + "'";
                return false;
            }
        }
        shared_disp_w = std::max(shared_disp_w, p.width);
        shared_disp_h = std::max(shared_disp_h, p.height);

        SortedPart sp{};
        sp.src = &p;
        std::set<std::string> seen_ch_names;
        for (const auto& c : p.channels) {
            if (!valid_exr_name(c.name)) {
                if (err_out) *err_out = "encode_exr_multipart: invalid channel name (empty, >255B, or embedded NUL)";
                return false;
            }
            if (!seen_ch_names.insert(c.name).second) {
                if (err_out) *err_out = "encode_exr_multipart: duplicate channel name '" + c.name + "' in part '" + p.name + "'";
                return false;
            }
            const size_t bps = pixel_type_bytes(c.type);
            const size_t expect = static_cast<size_t>(p.width) * static_cast<size_t>(p.height) * bps;
            if (c.data.size() != expect) {
                if (err_out) *err_out = "encode_exr_multipart: channel '" + c.name + "' size mismatch";
                return false;
            }
            sp.chans.push_back(&c);
            sp.row_bytes += static_cast<size_t>(p.width) * bps;
            if (sp.row_bytes > static_cast<size_t>(INT32_MAX)) {
                if (err_out) *err_out = "encode_exr_multipart: scanline row_bytes exceeds INT32_MAX";
                return false;
            }
        }
        std::sort(sp.chans.begin(), sp.chans.end(),
                  [](const ExrChannel* a, const ExrChannel* b) { return a->name < b->name; });
        sparts.push_back(std::move(sp));
    }

    // 1. Magic (4B) + Version/Flags (4B): version 2 | multi-part bit (0x1000) | long-names bit (0x400)
    push_u32(out_bytes, 20000630u); // 0x01312f76
    push_u32(out_bytes, 2u | 0x1000u | 0x400u);

    // 2. Per-part headers, each terminated by 0x00, followed by final empty header 0x00
    for (const auto& sp : sparts) {
        const ExrPart& p = *sp.src;
        // channels attribute (chlist)
        std::vector<uint8_t> chlist;
        for (const ExrChannel* c : sp.chans) {
            push_cstr(chlist, c->name);
            push_i32(chlist, static_cast<int32_t>(c->type));
            push_u8(chlist, 0u); // pLinear
            push_u8(chlist, 0u); push_u8(chlist, 0u); push_u8(chlist, 0u); // reserved
            push_i32(chlist, 1); // xSampling
            push_i32(chlist, 1); // ySampling
        }
        push_u8(chlist, 0u); // end of chlist
        push_attr(out_bytes, "channels", "chlist", chlist);
        push_attr_i32(out_bytes, "chunkCount", static_cast<int32_t>(p.height));
        if (p.compression == ExrCompression::ZIPS && !get_zlib().loaded) {
            if (err_out) *err_out = "encode_exr_multipart: ZIPS compression requested but libz is unavailable";
            out_bytes.clear();
            return false;
        }
        const uint8_t comp_code = (p.compression == ExrCompression::ZIPS) ? 2u : 0u;
        push_attr_u8(out_bytes, "compression", "compression", comp_code);
        push_attr_box2i(out_bytes, "dataWindow", 0, 0, static_cast<int32_t>(p.width) - 1, static_cast<int32_t>(p.height) - 1);
        // OpenEXR 2.0+ multi-part spec: displayWindow MUST be identical across all parts!
        push_attr_box2i(out_bytes, "displayWindow", 0, 0, static_cast<int32_t>(shared_disp_w) - 1, static_cast<int32_t>(shared_disp_h) - 1);
        push_attr_u8(out_bytes, "lineOrder", "lineOrder", 0u); // INCREASING_Y
        push_attr_str(out_bytes, "name", p.name);
        push_attr_f32(out_bytes, "pixelAspectRatio", 1.0f);
        push_attr_v2f(out_bytes, "screenWindowCenter", 0.0f, 0.0f);
        push_attr_f32(out_bytes, "screenWindowWidth", 1.0f);
        push_attr_str(out_bytes, "type", "scanlineimage");
        for (const auto& kv : p.string_attrs) {
            push_attr_str(out_bytes, kv.first, kv.second);
        }
        push_u8(out_bytes, 0u); // end of part header
    }
    push_u8(out_bytes, 0u); // end of all headers (multi-part terminator)

    // 3. Reserve chunk offset tables (one u64 per scanline per part)
    std::vector<size_t> offset_table_pos(sparts.size(), 0u);
    for (size_t pi = 0; pi < sparts.size(); ++pi) {
        offset_table_pos[pi] = out_bytes.size();
        out_bytes.resize(out_bytes.size() + static_cast<size_t>(sparts[pi].src->height) * 8u, 0u);
    }

    // 4. Write scanline chunks (multi-part chunk header: i32 part_number, i32 y, i32 pixel_data_size).
    // ZIPS scanlines are compressed independently using reusable per-worker zlib streams and
    // assembled strictly in (pi, y) order so output bytes are invariant to thread count.
    struct ZipsTask { uint32_t pi; uint32_t y; };
    std::vector<ZipsTask> zips_tasks;
    std::vector<size_t> part_zips_base(sparts.size(), 0u);
    size_t none_total_bytes = 0u;
    const bool zlib_ok = get_zlib().loaded;
    for (size_t pi = 0; pi < sparts.size(); ++pi) {
        const auto& sp = sparts[pi];
        const ExrPart& p = *sp.src;
        if (p.compression == ExrCompression::ZIPS && zlib_ok) {
            part_zips_base[pi] = zips_tasks.size();
            zips_tasks.reserve(zips_tasks.size() + static_cast<size_t>(p.height));
            for (uint32_t y = 0u; y < p.height; ++y) {
                zips_tasks.push_back({static_cast<uint32_t>(pi), y});
            }
        } else {
            none_total_bytes += static_cast<size_t>(p.height) * (12u + sp.row_bytes);
        }
    }

    if (!zips_tasks.empty()) {
        uint32_t nthreads = 1u;
        if (max_threads == 0u) {
            if (zips_tasks.size() >= 128u) {
                const uint32_t hw = smrast::common::cached_host_quota().effective_cpus;
                nthreads = std::clamp(hw > 1u ? (hw / 2u) : 1u, 1u, 8u);
            }
        } else if (max_threads > 1u && zips_tasks.size() >= 2u) {
            nthreads = max_threads;
        }
        nthreads = std::min<uint32_t>(nthreads, static_cast<uint32_t>(zips_tasks.size()));

        const bool use_pool = (max_threads != 1u && zips_tasks.size() >= 32u);
        (void)nthreads;
        constexpr size_t kChunkLines = 16u;
        const size_t num_chunks = use_pool ? ((zips_tasks.size() + kChunkLines - 1u) / kChunkLines) : 1u;
        std::vector<std::vector<uint8_t>> slabs(num_chunks);
        std::vector<uint32_t> task_chunk_len(zips_tasks.size(), 0u);
        std::vector<uint32_t> task_worker(zips_tasks.size(), 0u);
        std::vector<size_t> task_slab_off(zips_tasks.size(), 0u);

        auto run_chunk_fn = [&](size_t ci, ZlibDeflater& deflater,
                                std::vector<uint8_t>& raw_line,
                                std::vector<uint8_t>& scratch_pred,
                                std::vector<uint8_t>& comp_line) {
            const size_t lo = use_pool ? (ci * kChunkLines) : 0u;
            const size_t hi = use_pool ? std::min(lo + kChunkLines, zips_tasks.size()) : zips_tasks.size();
            auto& slab = slabs[ci];
            slab.reserve((hi - lo) * 256u);
            for (size_t ti = lo; ti < hi; ++ti) {
                const uint32_t pi = zips_tasks[ti].pi;
                const uint32_t y = zips_tasks[ti].y;
                const auto& sp = sparts[pi];
                const ExrPart& p = *sp.src;
                raw_line.resize(sp.row_bytes);
                size_t off = 0u;
                for (const ExrChannel* c : sp.chans) {
                    const size_t bps = pixel_type_bytes(c->type);
                    const size_t line_bytes = static_cast<size_t>(p.width) * bps;
                    const uint8_t* src = c->data.data() + static_cast<size_t>(y) * line_bytes;
                    std::memcpy(raw_line.data() + off, src, line_bytes);
                    off += line_bytes;
                }
                const bool compressed = exr_zips_compress_scanline(
                    raw_line.data(), sp.row_bytes, deflater, scratch_pred, comp_line);
                const uint8_t* payload = compressed ? comp_line.data() : raw_line.data();
                const size_t pay_len = compressed ? comp_line.size() : sp.row_bytes;
                task_worker[ti] = static_cast<uint32_t>(ci);
                task_slab_off[ti] = slab.size();
                task_chunk_len[ti] = static_cast<uint32_t>(12u + pay_len);
                push_i32(slab, static_cast<int32_t>(pi));
                push_i32(slab, static_cast<int32_t>(y));
                push_i32(slab, static_cast<int32_t>(pay_len));
                const size_t cur = slab.size();
                slab.resize(cur + pay_len);
                if (pay_len > 0u) std::memcpy(slab.data() + cur, payload, pay_len);
            }
        };

        if (!use_pool) {
            (void)get_zlib();
            thread_local ZlibDeflater deflater;
            thread_local std::vector<uint8_t> raw_line, scratch_pred, comp_line;
            run_chunk_fn(0u, deflater, raw_line, scratch_pred, comp_line);
        } else if (g_tls_exr_runner != nullptr) {
            auto leaf_thunk = [](void* ctx, size_t ci) {
                (void)get_zlib();
                thread_local ZlibDeflater tl_deflater;
                thread_local std::vector<uint8_t> tl_raw, tl_pred, tl_comp;
                auto* fn = static_cast<decltype(run_chunk_fn)*>(ctx);
                (*fn)(ci, tl_deflater, tl_raw, tl_pred, tl_comp);
                if (tl_raw.capacity() > (4ull << 20)) { tl_raw.clear(); tl_raw.shrink_to_fit(); }
                if (tl_pred.capacity() > (4ull << 20)) { tl_pred.clear(); tl_pred.shrink_to_fit(); }
                if (tl_comp.capacity() > (4ull << 20)) { tl_comp.clear(); tl_comp.shrink_to_fit(); }
            };
            g_tls_exr_runner(g_tls_exr_runner_ctx, num_chunks, max_threads, leaf_thunk, &run_chunk_fn);
        } else {
            struct ExrZipsBatch {
                size_t num_chunks = 0u;
                uint32_t max_workers = 0u;
                size_t next_chunk = 0u;
                uint32_t active_workers = 0u;
                std::atomic<size_t> done_chunks{0u};
                std::mutex done_mtx;
                std::condition_variable done_cv;
                bool finished = false;
                std::function<void(size_t, ZlibDeflater&, std::vector<uint8_t>&, std::vector<uint8_t>&, std::vector<uint8_t>&)> fn;
            };
            class ExrZipsPool {
            public:
                ExrZipsPool() {
                    // Ensure ZlibDyn outlives all persistent pool worker threads.
                    (void)get_zlib();
                    const uint32_t hw = smrast::common::cached_host_quota().effective_cpus;
                    g_exr_fallback_pool_created.store(true, std::memory_order_release);
                    const uint32_t n = std::clamp(hw > 1u ? (hw / 2u) : 1u, 1u, 16u);
                    workers_.reserve(n);
                    for (uint32_t i = 0u; i < n; ++i) {
                        workers_.emplace_back(&ExrZipsPool::worker_loop, this);
                    }
                }
                ~ExrZipsPool() {
                    {
                        std::lock_guard<std::mutex> lk(mtx_);
                        stop_ = true;
                    }
                    cv_.notify_all();
                    for (auto& th : workers_) {
                        if (th.joinable()) th.join();
                    }
                }
                void run_batch(const std::shared_ptr<ExrZipsBatch>& b) {
                    {
                        std::lock_guard<std::mutex> lk(mtx_);
                        queue_.push_back(b);
                    }
                    cv_.notify_all();
                    ZlibDeflater deflater;
                    std::vector<uint8_t> raw_line, scratch_pred, comp_line;
                    for (;;) {
                        size_t ci = b->num_chunks;
                        {
                            std::lock_guard<std::mutex> lk(mtx_);
                            if (b->next_chunk < b->num_chunks &&
                                (b->max_workers == 0u || b->active_workers < b->max_workers)) {
                                ci = b->next_chunk++;
                                b->active_workers++;
                            } else {
                                break;
                            }
                        }
                        b->fn(ci, deflater, raw_line, scratch_pred, comp_line);
                        finish_chunk(b);
                    }
                    std::unique_lock<std::mutex> dlk(b->done_mtx);
                    b->done_cv.wait(dlk, [&]() { return b->finished; });
                }
            private:
                void finish_chunk(const std::shared_ptr<ExrZipsBatch>& b) {
                    bool notify_pool = false;
                    {
                        std::lock_guard<std::mutex> lk(mtx_);
                        if (b->active_workers > 0u) --b->active_workers;
                        if (b->max_workers > 0u && b->next_chunk < b->num_chunks) notify_pool = true;
                    }
                    if (notify_pool) cv_.notify_one();
                    if (b->done_chunks.fetch_add(1u, std::memory_order_acq_rel) + 1u == b->num_chunks) {
                        {
                            std::lock_guard<std::mutex> dlk(b->done_mtx);
                            b->finished = true;
                        }
                        b->done_cv.notify_all();
                    }
                }
                bool claim_fifo_locked(std::shared_ptr<ExrZipsBatch>& out_b, size_t& out_ci) {
                    while (!queue_.empty() && queue_.front()->next_chunk >= queue_.front()->num_chunks) {
                        queue_.pop_front();
                    }
                    for (auto it = queue_.begin(); it != queue_.end();) {
                        auto& b = *it;
                        if (b->next_chunk >= b->num_chunks) {
                            it = queue_.erase(it);
                            continue;
                        }
                        if (b->max_workers == 0u || b->active_workers < b->max_workers) {
                            out_b = b;
                            out_ci = b->next_chunk++;
                            b->active_workers++;
                            if (b->next_chunk >= b->num_chunks) queue_.erase(it);
                            return true;
                        }
                        ++it;
                    }
                    return false;
                }
                void worker_loop() {
                    ZlibDeflater deflater;
                    std::vector<uint8_t> raw_line, scratch_pred, comp_line;
                    for (;;) {
                        std::shared_ptr<ExrZipsBatch> b;
                        size_t ci = 0u;
                        {
                            std::unique_lock<std::mutex> lk(mtx_);
                            cv_.wait(lk, [&]() { return stop_ || claim_fifo_locked(b, ci); });
                            if (!b && stop_) break;
                            if (!b) continue;
                        }
                        b->fn(ci, deflater, raw_line, scratch_pred, comp_line);
                        finish_chunk(b);
                    }
                }
                std::mutex mtx_;
                std::condition_variable cv_;
                std::deque<std::shared_ptr<ExrZipsBatch>> queue_;
                bool stop_ = false;
                std::vector<std::thread> workers_;
            };
            static ExrZipsPool pool;
            auto batch = std::make_shared<ExrZipsBatch>();
            batch->num_chunks = num_chunks;
            batch->max_workers = max_threads; // 0 = share all pool workers in FIFO frame order
            batch->fn = std::move(run_chunk_fn);
            pool.run_batch(batch);
        }

        size_t zips_total_bytes = 0u;
        for (const auto& sl : slabs) zips_total_bytes += sl.size();
        out_bytes.reserve(out_bytes.size() + zips_total_bytes + none_total_bytes);

        for (size_t pi = 0; pi < sparts.size(); ++pi) {
            const auto& sp = sparts[pi];
            const ExrPart& p = *sp.src;
            if (p.compression == ExrCompression::ZIPS && zlib_ok) {
                const size_t base = part_zips_base[pi];
                for (uint32_t y = 0u; y < p.height; ++y) {
                    const size_t ti = base + static_cast<size_t>(y);
                    const uint64_t chunk_off = static_cast<uint64_t>(out_bytes.size());
                    std::memcpy(out_bytes.data() + offset_table_pos[pi] + static_cast<size_t>(y) * 8u, &chunk_off, 8u);
                    const uint32_t clen = task_chunk_len[ti];
                    const uint8_t* csrc = slabs[task_worker[ti]].data() + task_slab_off[ti];
                    const size_t cur = out_bytes.size();
                    out_bytes.resize(cur + clen);
                    std::memcpy(out_bytes.data() + cur, csrc, clen);
                }
            } else {
                for (uint32_t y = 0u; y < p.height; ++y) {
                    const uint64_t chunk_off = static_cast<uint64_t>(out_bytes.size());
                    std::memcpy(out_bytes.data() + offset_table_pos[pi] + static_cast<size_t>(y) * 8u, &chunk_off, 8u);
                    push_i32(out_bytes, static_cast<int32_t>(pi));
                    push_i32(out_bytes, static_cast<int32_t>(y));
                    push_i32(out_bytes, static_cast<int32_t>(sp.row_bytes));
                    for (const ExrChannel* c : sp.chans) {
                        const size_t bps = pixel_type_bytes(c->type);
                        const size_t line_bytes = static_cast<size_t>(p.width) * bps;
                        const uint8_t* src = c->data.data() + static_cast<size_t>(y) * line_bytes;
                        const size_t cur = out_bytes.size();
                        out_bytes.resize(cur + line_bytes);
                        std::memcpy(out_bytes.data() + cur, src, line_bytes);
                    }
                }
            }
        }
    } else {
        out_bytes.reserve(out_bytes.size() + none_total_bytes);
        for (size_t pi = 0; pi < sparts.size(); ++pi) {
            const auto& sp = sparts[pi];
            const ExrPart& p = *sp.src;
            for (uint32_t y = 0u; y < p.height; ++y) {
                const uint64_t chunk_off = static_cast<uint64_t>(out_bytes.size());
                std::memcpy(out_bytes.data() + offset_table_pos[pi] + static_cast<size_t>(y) * 8u, &chunk_off, 8u);
                push_i32(out_bytes, static_cast<int32_t>(pi));
                push_i32(out_bytes, static_cast<int32_t>(y));
                push_i32(out_bytes, static_cast<int32_t>(sp.row_bytes));
                for (const ExrChannel* c : sp.chans) {
                    const size_t bps = pixel_type_bytes(c->type);
                    const size_t line_bytes = static_cast<size_t>(p.width) * bps;
                    const uint8_t* src = c->data.data() + static_cast<size_t>(y) * line_bytes;
                    const size_t cur = out_bytes.size();
                    out_bytes.resize(cur + line_bytes);
                    std::memcpy(out_bytes.data() + cur, src, line_bytes);
                }
            }
        }
    }
    return true;
}

bool verify_exr_multipart(const uint8_t* data, size_t len, ExrVerifyInfo& out) {
    out = ExrVerifyInfo{};
    if (!data || len < 16u) {
        out.error_message = "EXR buffer too small";
        return false;
    }
    size_t pos = 0u;
    auto rd_u32 = [&](uint32_t& v) -> bool {
        if (pos + 4u > len) return false;
        std::memcpy(&v, data + pos, 4u); pos += 4u; return true;
    };
    auto rd_i32 = [&](int32_t& v) -> bool {
        if (pos + 4u > len) return false;
        std::memcpy(&v, data + pos, 4u); pos += 4u; return true;
    };
    auto rd_u64 = [&](uint64_t& v) -> bool {
        if (pos + 8u > len) return false;
        std::memcpy(&v, data + pos, 8u); pos += 8u; return true;
    };
    auto rd_cstr = [&](std::string& s) -> bool {
        s.clear();
        while (pos < len) {
            uint8_t ch = data[pos++];
            if (ch == 0u) return true;
            s.push_back(static_cast<char>(ch));
        }
        return false;
    };

    uint32_t magic = 0u, ver_field = 0u;
    if (!rd_u32(magic) || !rd_u32(ver_field) || magic != 20000630u) {
        out.error_message = "bad OpenEXR magic";
        return false;
    }
    out.version = ver_field & 0xFFu;
    out.is_multipart = (ver_field & 0x1000u) != 0u;
    if (out.version != 2u || !out.is_multipart) {
        out.error_message = "expected OpenEXR v2 multi-part file";
        return false;
    }

    struct ParsedChannel {
        std::string name;
        ExrPixelType type = ExrPixelType::FLOAT;
    };
    struct ParsedPart {
        std::string name;
        uint32_t w = 0u, h = 0u, ccnt = 0u;
        uint8_t comp = 0u;
        bool has_dw = false;
        std::array<int32_t, 4> disp_win{0, 0, 0, 0};
        size_t row_bytes = 0u;
        std::vector<ParsedChannel> chans;
    };
    std::vector<ParsedPart> parsed_parts;
    std::set<std::string> seen_part_names;
    bool have_shared_dw = false;
    std::array<int32_t, 4> shared_dw{0, 0, 0, 0};
    while (pos < len) {
        if (data[pos] == 0u) { pos++; break; } // end of multi-part headers
        ParsedPart pp{};
        while (pos < len) {
            if (data[pos] == 0u) { pos++; break; }
            std::string aname, atype;
            int32_t asz = 0;
            if (!rd_cstr(aname) || !rd_cstr(atype) || !rd_i32(asz) || asz < 0 || pos + static_cast<size_t>(asz) > len) {
                out.error_message = "corrupt EXR attribute";
                return false;
            }
            if (aname.empty() || aname.size() > 255u) {
                out.error_message = "EXR attribute name empty or >255 bytes";
                return false;
            }
            const size_t astart = pos;
            if (aname == "name" && atype == "string") {
                pp.name.assign(reinterpret_cast<const char*>(data + astart), static_cast<size_t>(asz));
            } else if (atype == "string") {
                out.all_string_attrs[aname] = std::string(reinterpret_cast<const char*>(data + astart), static_cast<size_t>(asz));
            } else if (aname == "compression" && atype == "compression" && asz == 1) {
                pp.comp = data[astart];
            } else if (aname == "dataWindow" && atype == "box2i" && asz == 16) {
                int32_t b[4]; std::memcpy(b, data + astart, 16);
                if (b[2] >= b[0] && b[3] >= b[1]) {
                    pp.w = static_cast<uint32_t>(b[2] - b[0] + 1);
                    pp.h = static_cast<uint32_t>(b[3] - b[1] + 1);
                }
            } else if (aname == "displayWindow" && atype == "box2i" && asz == 16) {
                std::memcpy(pp.disp_win.data(), data + astart, 16);
                pp.has_dw = true;
            } else if (aname == "chunkCount" && atype == "int" && asz == 4) {
                int32_t c = 0; std::memcpy(&c, data + astart, 4);
                if (c > 0) pp.ccnt = static_cast<uint32_t>(c);
            } else if (aname == "channels" && atype == "chlist") {
                size_t cp = astart;
                const size_t cend = astart + static_cast<size_t>(asz);
                std::set<std::string> seen_ch;
                while (cp < cend && data[cp] != 0u) {
                    const size_t nstart = cp;
                    while (cp < cend && data[cp] != 0u) cp++;
                    if (cp >= cend) { out.error_message = "truncated chlist"; return false; }
                    std::string cname(reinterpret_cast<const char*>(data + nstart), cp - nstart);
                    if (cname.empty() || cname.size() > 255u) {
                        out.error_message = "EXR channel name empty or >255 bytes";
                        return false;
                    }
                    if (!seen_ch.insert(cname).second) {
                        out.error_message = "duplicate EXR channel name: " + cname;
                        return false;
                    }
                    cp++; // NUL
                    if (cp + 16u > cend) { out.error_message = "truncated chlist entry"; return false; }
                    int32_t ptype = 2;
                    std::memcpy(&ptype, data + cp, 4u);
                    cp += 16u;
                    ExrPixelType et = ExrPixelType::FLOAT;
                    if (ptype == 0) et = ExrPixelType::UINT;
                    else if (ptype == 1) et = ExrPixelType::HALF;
                    else if (ptype == 2) et = ExrPixelType::FLOAT;
                    else { out.error_message = "unsupported EXR pixel type"; return false; }
                    pp.chans.push_back({std::move(cname), et});
                }
            }
            pos = astart + static_cast<size_t>(asz);
        }
        if (pp.name.empty() || pp.name.size() > 255u || pp.name.find('\0') != std::string::npos ||
            pp.w == 0u || pp.h == 0u || pp.chans.empty() || !pp.has_dw) {
            out.error_message = "incomplete or invalid EXR part header";
            return false;
        }
        if (!seen_part_names.insert(pp.name).second) {
            out.error_message = "duplicate EXR part name: " + pp.name;
            return false;
        }
        if (!have_shared_dw) {
            shared_dw = pp.disp_win;
            have_shared_dw = true;
        } else if (pp.disp_win != shared_dw) {
            out.error_message = "mismatched displayWindow across multi-part EXR headers";
            return false;
        }
        if (pp.comp != 0u && pp.comp != 2u) {
            out.error_message = "unsupported EXR compression code: " + std::to_string(pp.comp);
            return false;
        }
        for (const auto& c : pp.chans) pp.row_bytes += static_cast<size_t>(pp.w) * pixel_type_bytes(c.type);
        if (pp.ccnt == 0u) pp.ccnt = pp.h;
        if (pp.ccnt != pp.h) {
            out.error_message = "EXR chunkCount mismatch with scanline height";
            return false;
        }
        out.part_names.push_back(pp.name);
        out.part_widths.push_back(pp.w);
        out.part_heights.push_back(pp.h);
        out.part_channel_counts.push_back(static_cast<uint32_t>(pp.chans.size()));
        out.part_compressions.push_back(pp.comp);
        parsed_parts.push_back(std::move(pp));
    }

    if (out.part_names.empty()) {
        out.error_message = "zero parts in EXR";
        return false;
    }

    // Verify every chunk offset table entry points to a valid non-overlapping in-bounds chunk with
    // exact 1:1 scanline y coverage in [0, h), matching part_number, and valid ZIPS/NONE payload.
    std::vector<uint8_t> tmp_line;
    std::vector<std::pair<uint64_t, uint64_t>> chunk_spans;
    for (size_t pi = 0; pi < parsed_parts.size(); ++pi) {
        const auto& pp = parsed_parts[pi];
        std::vector<uint8_t> seen_y(pp.h, 0u);
        for (uint32_t ci = 0; ci < pp.ccnt; ++ci) {
            uint64_t off = 0u;
            if (!rd_u64(off)) { out.error_message = "truncated EXR chunk offset table"; return false; }
            if (off + 12u > len) { out.error_message = "EXR chunk offset out of bounds"; return false; }
            int32_t pnum = -1, y = 0, dsz = -1;
            std::memcpy(&pnum, data + off + 0u, 4u);
            std::memcpy(&y,    data + off + 4u, 4u);
            std::memcpy(&dsz,  data + off + 8u, 4u);
            if (pnum != static_cast<int32_t>(pi) || y < 0 || static_cast<uint32_t>(y) >= pp.h ||
                dsz < 0 || off + 12u + static_cast<size_t>(dsz) > len) {
                out.error_message = "corrupt EXR chunk header or payload bounds";
                return false;
            }
            if (seen_y[static_cast<size_t>(y)]) {
                out.error_message = "duplicate EXR scanline y in part " + pp.name;
                return false;
            }
            seen_y[static_cast<size_t>(y)] = 1u;
            chunk_spans.emplace_back(off, off + 12u + static_cast<uint64_t>(dsz));
            if (pp.comp == 0u) {
                if (static_cast<size_t>(dsz) != pp.row_bytes) {
                    out.error_message = "uncompressed EXR scanline byte size mismatch";
                    return false;
                }
            } else if (pp.comp == 2u) {
                if (!exr_zips_decompress_scanline(data + off + 12u, static_cast<size_t>(dsz), pp.row_bytes, tmp_line)) {
                    out.error_message = "corrupt ZIPS scanline payload";
                    return false;
                }
            }
        }
    }
    std::sort(chunk_spans.begin(), chunk_spans.end());
    for (size_t i = 1u; i < chunk_spans.size(); ++i) {
        if (chunk_spans[i].first < chunk_spans[i - 1u].second) {
            out.error_message = "overlapping EXR chunk payload spans";
            return false;
        }
    }
    out.valid = true;
    return true;
}

bool decode_exr_part_channel(const uint8_t* data,
                             size_t len,
                             const std::string& part_name,
                             const std::string& channel_name,
                             std::vector<uint8_t>& out_channel_bytes,
                             std::string* err_out) {
    out_channel_bytes.clear();
    ExrVerifyInfo info{};
    if (!verify_exr_multipart(data, len, info)) {
        if (err_out) *err_out = info.error_message;
        return false;
    }
    size_t pos = 8u;
    auto rd_cstr = [&](std::string& s) -> bool {
        s.clear();
        while (pos < len) {
            uint8_t ch = data[pos++];
            if (ch == 0u) return true;
            s.push_back(static_cast<char>(ch));
        }
        return false;
    };
    auto rd_i32 = [&](int32_t& v) -> bool {
        if (pos + 4u > len) return false;
        std::memcpy(&v, data + pos, 4u); pos += 4u; return true;
    };
    auto rd_u64 = [&](uint64_t& v) -> bool {
        if (pos + 8u > len) return false;
        std::memcpy(&v, data + pos, 8u); pos += 8u; return true;
    };

    struct DecPart {
        std::string name;
        uint32_t w = 0u, h = 0u, ccnt = 0u;
        uint8_t comp = 0u;
        size_t row_bytes = 0u;
        std::vector<std::pair<std::string, ExrPixelType>> chans;
    };
    std::vector<DecPart> parts;
    while (pos < len) {
        if (data[pos] == 0u) { pos++; break; }
        DecPart dp{};
        while (pos < len) {
            if (data[pos] == 0u) { pos++; break; }
            std::string aname, atype;
            int32_t asz = 0;
            if (!rd_cstr(aname) || !rd_cstr(atype) || !rd_i32(asz)) return false;
            const size_t astart = pos;
            if (aname == "name" && atype == "string") {
                dp.name.assign(reinterpret_cast<const char*>(data + astart), static_cast<size_t>(asz));
            } else if (aname == "compression" && atype == "compression" && asz == 1) {
                dp.comp = data[astart];
            } else if (aname == "dataWindow" && atype == "box2i" && asz == 16) {
                int32_t b[4]; std::memcpy(b, data + astart, 16);
                dp.w = static_cast<uint32_t>(b[2] - b[0] + 1);
                dp.h = static_cast<uint32_t>(b[3] - b[1] + 1);
            } else if (aname == "chunkCount" && atype == "int" && asz == 4) {
                int32_t c = 0; std::memcpy(&c, data + astart, 4);
                dp.ccnt = static_cast<uint32_t>(c);
            } else if (aname == "channels" && atype == "chlist") {
                size_t cp = astart;
                const size_t cend = astart + static_cast<size_t>(asz);
                while (cp < cend && data[cp] != 0u) {
                    const size_t ns = cp;
                    while (cp < cend && data[cp] != 0u) cp++;
                    std::string cn(reinterpret_cast<const char*>(data + ns), cp - ns);
                    cp++;
                    int32_t pt = 2; std::memcpy(&pt, data + cp, 4u);
                    cp += 16u;
                    ExrPixelType et = (pt == 0) ? ExrPixelType::UINT : ((pt == 1) ? ExrPixelType::HALF : ExrPixelType::FLOAT);
                    dp.chans.push_back({std::move(cn), et});
                }
            }
            pos = astart + static_cast<size_t>(asz);
        }
        for (const auto& c : dp.chans) dp.row_bytes += static_cast<size_t>(dp.w) * pixel_type_bytes(c.second);
        if (dp.ccnt == 0u) dp.ccnt = dp.h;
        parts.push_back(std::move(dp));
    }

    size_t target_pi = parts.size();
    for (size_t pi = 0; pi < parts.size(); ++pi) {
        if (parts[pi].name == part_name) { target_pi = pi; break; }
    }
    if (target_pi >= parts.size()) {
        if (err_out) *err_out = "EXR part not found: " + part_name;
        return false;
    }
    const auto& tp = parts[target_pi];
    size_t ch_row_off = 0u, ch_row_len = 0u;
    bool found_ch = false;
    for (const auto& c : tp.chans) {
        const size_t lb = static_cast<size_t>(tp.w) * pixel_type_bytes(c.second);
        if (c.first == channel_name) {
            ch_row_len = lb;
            found_ch = true;
            break;
        }
        ch_row_off += lb;
    }
    if (!found_ch) {
        if (err_out) *err_out = "EXR channel not found: " + channel_name;
        return false;
    }

    for (size_t pi = 0; pi < target_pi; ++pi) pos += static_cast<size_t>(parts[pi].ccnt) * 8u;
    out_channel_bytes.resize(static_cast<size_t>(tp.h) * ch_row_len, 0u);
    std::vector<uint8_t> raw_line;
    for (uint32_t ci = 0; ci < tp.ccnt; ++ci) {
        uint64_t off = 0u;
        if (!rd_u64(off)) return false;
        int32_t y = 0, dsz = 0;
        std::memcpy(&y,   data + off + 4u, 4u);
        std::memcpy(&dsz, data + off + 8u, 4u);
        const uint8_t* line_ptr = nullptr;
        if (tp.comp == 0u) {
            line_ptr = data + off + 12u;
        } else {
            if (!exr_zips_decompress_scanline(data + off + 12u, static_cast<size_t>(dsz), tp.row_bytes, raw_line)) {
                if (err_out) *err_out = "ZIPS decode failed";
                return false;
            }
            line_ptr = raw_line.data();
        }
        std::memcpy(out_channel_bytes.data() + static_cast<size_t>(y) * ch_row_len, line_ptr + ch_row_off, ch_row_len);
    }
    return true;
}

} // namespace smrast::tap
