#pragma once

// ============================================================================
// cache_key.h — Content-Addressed Shader / Pipeline Cache Paths & Atomic Merge
//
// Pure header-only utility (no Vulkan headers, no std::regex, -Werror safe).
// Reuses smrast::common::sha256_bytes / sha256_hex from checked_math.h.
// ============================================================================

#include "smrast/common/checked_math.h"

#if defined(__has_include)
#  if __has_include("smrast_abi_sha.h")
#    include "smrast_abi_sha.h"
#  endif
#endif
#ifndef SMRAST_COMPILER_ABI_SRC_SHA
#define SMRAST_COMPILER_ABI_SRC_SHA "dev"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace smrast::common {

struct CacheRootInfo {
    std::string dir;
    bool is_ephemeral = false;
};

inline std::string strip_trailing_slashes(std::string s) {
    while (s.size() > 1u && s.back() == '/') s.pop_back();
    return s;
}

inline bool is_ephemeral_cache_path(const std::string& p) {
    return p == "/tmp" || p.rfind("/tmp/", 0) == 0 ||
           p == "/dev/shm" || p.rfind("/dev/shm/", 0) == 0;
}

inline std::string parent_dir_of(const std::string& path) {
    const size_t pos = path.find_last_of('/');
    if (pos == std::string::npos) return {};
    if (pos == 0u) return "/";
    return path.substr(0u, pos);
}

inline bool mkdir_p(const std::string& dir) {
    if (dir.empty()) return true;
    const std::string clean = strip_trailing_slashes(dir);
    struct stat st{};
    if (stat(clean.c_str(), &st) == 0) return S_ISDIR(st.st_mode);
    std::string cur;
    cur.reserve(clean.size());
    size_t i = 0u;
    if (clean[0] == '/') { cur.push_back('/'); i = 1u; }
    while (i <= clean.size()) {
        size_t slash = clean.find('/', i);
        if (slash == std::string::npos) slash = clean.size();
        if (slash > i) {
            if (cur.size() > 1u || (cur.size() == 1u && cur[0] != '/')) cur.push_back('/');
            cur.append(clean, i, slash - i);
            if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                if (stat(cur.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return false;
            }
        }
        i = slash + 1u;
    }
    return stat(clean.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

// Resolves cache root: explicit_dir -> XDG_CACHE_HOME/smrast -> HOME/.cache/smrast -> /tmp/smrast_cache.
// Optional xdg_env/home_env overrides (pass nullptr to read process env; pass "" to simulate unset).
inline CacheRootInfo resolve_cache_root(const std::string& explicit_dir = {},
                                        const char* xdg_env = nullptr,
                                        const char* home_env = nullptr) {
    if (!explicit_dir.empty()) {
        std::string d = strip_trailing_slashes(explicit_dir);
        return {d, is_ephemeral_cache_path(d)};
    }
    const char* xdg = xdg_env ? xdg_env : std::getenv("XDG_CACHE_HOME");
    if (xdg && xdg[0] != '\0') {
        std::string d = strip_trailing_slashes(xdg) + "/smrast";
        return {d, is_ephemeral_cache_path(d)};
    }
    const char* home = home_env ? home_env : std::getenv("HOME");
    if (home && home[0] != '\0') {
        std::string d = strip_trailing_slashes(home) + "/.cache/smrast";
        return {d, is_ephemeral_cache_path(d)};
    }
    return {"/tmp/smrast_cache", true};
}

inline std::string sanitize_cache_token(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '.' || c == '_' || c == '-') out.push_back(static_cast<char>(c));
        else out.push_back('_');
    }
    return out.empty() ? std::string("unknown") : out;
}

inline std::string uuid16_hex(const uint8_t uuid[16]) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(32u, '0');
    if (!uuid) return out;
    for (size_t i = 0u; i < 16u; ++i) {
        out[i * 2u]      = kHex[(uuid[i] >> 4u) & 0xFu];
        out[i * 2u + 1u] = kHex[uuid[i] & 0xFu];
    }
    return out;
}

inline std::string make_compiler_abi_tag(const char* src_sha,
                                         uint32_t shaderc_spv_ver,
                                         uint32_t shaderc_spv_rev,
                                         const std::string& codegen_flags) {
    std::string buf = "smrast-abi-v1|";
    buf += (src_sha && src_sha[0]) ? src_sha : "dev";
    buf += "|spv=";
    buf += std::to_string(shaderc_spv_ver);
    buf += ".";
    buf += std::to_string(shaderc_spv_rev);
    buf += "|";
    buf += codegen_flags;
    const auto d = sha256_bytes(reinterpret_cast<const uint8_t*>(buf.data()), buf.size());
    return sha256_hex(d).substr(0u, 16u);
}

inline std::string hash_spv_source_hex(const char* tag,
                                       const std::string& extra_key,
                                       const char* glsl_data,
                                       size_t glsl_len) {
    const std::string t = tag ? tag : "";
    std::string buf;
    buf.reserve(t.size() + extra_key.size() + glsl_len + 16u);
    buf += "spv-v1|";
    buf += t;
    buf.push_back('\0');
    buf += extra_key;
    buf.push_back('\0');
    if (glsl_data && glsl_len > 0u) buf.append(glsl_data, glsl_len);
    const auto d = sha256_bytes(reinterpret_cast<const uint8_t*>(buf.data()), buf.size());
    return sha256_hex(d);
}

// Explicit little-endian binary key builder (zero struct-padding indeterminism) for pre-SPIRV-Cross SPV caching.
class SmCacheKeyBuilder {
public:
    SmCacheKeyBuilder() { buf_.reserve(1024u); }
    void put_u8(uint8_t v) { buf_.push_back(v); }
    void put_bool(bool v)  { buf_.push_back(v ? 1u : 0u); }
    void put_u32(uint32_t v) {
        buf_.push_back(static_cast<uint8_t>(v & 0xFFu));
        buf_.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
        buf_.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
        buf_.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
    }
    void put_i32(int32_t v)  { put_u32(static_cast<uint32_t>(v)); }
    void put_u64(uint64_t v) {
        put_u32(static_cast<uint32_t>(v & 0xFFFFFFFFu));
        put_u32(static_cast<uint32_t>(v >> 32u));
    }
    void put_bytes(const void* data, size_t len) {
        put_u64(static_cast<uint64_t>(len));
        if (data && len > 0u) {
            const auto* p = reinterpret_cast<const uint8_t*>(data);
            buf_.insert(buf_.end(), p, p + len);
        }
    }
    void put_str(const std::string& s) { put_bytes(s.data(), s.size()); }
    void put_u32_vec(const std::vector<uint32_t>& v) {
        put_u64(static_cast<uint64_t>(v.size()));
        if (!v.empty()) {
            const auto* p = reinterpret_cast<const uint8_t*>(v.data());
            buf_.insert(buf_.end(), p, p + v.size() * sizeof(uint32_t));
        }
    }
    std::string finish_hex() const {
        return sha256_hex(sha256_bytes(buf_.data(), buf_.size()));
    }
private:
    std::vector<uint8_t> buf_;
};

inline bool write_file_atomic(const std::string& path, const void* data, size_t len) {
    if (path.empty() || (!data && len > 0u)) return false;
    const size_t slash = path.find_last_of('/');
    if (slash != std::string::npos && slash > 0u) {
        mkdir_p(path.substr(0u, slash));
    }
    static std::atomic<uint64_t> s_seq{0u};
    const uint64_t seq = s_seq.fetch_add(1u, std::memory_order_relaxed);
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<unsigned long>(::getpid())) + "." + std::to_string(seq);
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    bool ok = (len == 0u) || (std::fwrite(data, 1u, len, f) == len);
    if (std::fclose(f) != 0) ok = false;
    if (!ok) { std::remove(tmp.c_str()); return false; }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

inline std::string make_spv_cache_path(const std::string& root,
                                       const std::string& abi_tag,
                                       const char* tag,
                                       const std::string& hash_hex) {
    const std::string r = strip_trailing_slashes(root);
    const std::string bucket = (hash_hex.size() >= 2u) ? hash_hex.substr(0u, 2u) : "00";
    const std::string st = sanitize_cache_token(tag ? tag : "sh");
    return r + "/spv/" + sanitize_cache_token(abi_tag) + "/" + bucket + "/" + st + "_" + hash_hex + ".spv";
}

inline std::string make_pcache_bucket_dir(const std::string& root,
                                          const std::string& abi_tag,
                                          uint32_t vendor_id,
                                          uint32_t cc_major,
                                          uint32_t cc_minor,
                                          const std::string& driver_ver_str,
                                          const uint8_t pipeline_cache_uuid[16]) {
    char vbuf[64];
    std::snprintf(vbuf, sizeof(vbuf), "v%04x_cc%u_%u", vendor_id, cc_major, cc_minor);
    const std::string r = strip_trailing_slashes(root);
    return r + "/pcache/" + sanitize_cache_token(abi_tag) + "/" + vbuf +
           "_drv" + sanitize_cache_token(driver_ver_str) +
           "_pcu" + uuid16_hex(pipeline_cache_uuid);
}

inline std::string make_icd_pcache_path(const std::string& root,
                                        const std::string& abi_tag,
                                        uint32_t vendor_id,
                                        uint32_t cc_major,
                                        uint32_t cc_minor,
                                        const std::string& driver_ver_str,
                                        const uint8_t pipeline_cache_uuid[16]) {
    return make_pcache_bucket_dir(root, abi_tag, vendor_id, cc_major, cc_minor,
                                  driver_ver_str, pipeline_cache_uuid) + "/icd.pcache";
}

inline std::string make_ptx_cubin_path(const std::string& root,
                                       const char* name,
                                       const char* ptx_data,
                                       size_t ptx_len,
                                       uint32_t cc_major,
                                       uint32_t cc_minor,
                                       bool is_arch_a,
                                       const std::string& driver_ver_str,
                                       bool portable_sm90,
                                       bool l2_policy) {
    std::string buf;
    buf.reserve(ptx_len + 128u);
    buf += "cubin-v1|sm";
    buf += std::to_string(cc_major);
    buf += std::to_string(cc_minor);
    if (is_arch_a) buf.push_back('a');
    buf += "|drv=";
    buf += driver_ver_str;
    buf += "|p=";
    buf += portable_sm90 ? "1" : "0";
    buf += "|l2=";
    buf += l2_policy ? "1" : "0";
    buf.push_back('\0');
    if (ptx_data && ptx_len > 0u) buf.append(ptx_data, ptx_len);
    const std::string h = sha256_hex(sha256_bytes(reinterpret_cast<const uint8_t*>(buf.data()), buf.size())).substr(0u, 32u);
    char smbuf[32];
    std::snprintf(smbuf, sizeof(smbuf), "sm%u%u%s", cc_major, cc_minor, is_arch_a ? "a" : "");
    return strip_trailing_slashes(root) + "/ptx_cubin/" + sanitize_cache_token(name ? name : "mod") +
           "_" + h + "_" + smbuf + "_drv" + sanitize_cache_token(driver_ver_str) + ".cubin";
}

inline uint32_t select_async_compile_workers(uint32_t effective_cpus, uint32_t requested) {
    if (requested > 0u) return std::min(requested, 64u);
    const uint32_t half = effective_cpus / 2u;
    return std::max(4u, std::min(half, 16u));
}

// Fast content fingerprint: full FNV-1a for <= 1 MiB, or size + head/mid/tail 64 KiB for huge pcaches.
struct BlobFingerprint {
    size_t size = 0u;
    uint64_t h0 = 0u;
    uint64_t h1 = 0u;
    uint64_t h2 = 0u;
    bool valid = false;
    bool operator==(const BlobFingerprint& o) const {
        return valid && o.valid && size == o.size && h0 == o.h0 && h1 == o.h1 && h2 == o.h2;
    }
    bool operator!=(const BlobFingerprint& o) const { return !(*this == o); }
};

inline uint64_t fnv1a_64_bytes(const uint8_t* p, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0u; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline BlobFingerprint fingerprint_blob(const uint8_t* p, size_t n) {
    BlobFingerprint fp{};
    fp.size = n;
    fp.valid = true;
    if (!p || n == 0u) return fp;
    constexpr size_t kFullMax = 1024u * 1024u;
    constexpr size_t kWin = 64u * 1024u;
    if (n <= kFullMax) {
        fp.h0 = fnv1a_64_bytes(p, n);
        fp.h1 = n;
        fp.h2 = fp.h0 ^ 0x9E3779B97F4A7C15ULL;
    } else {
        fp.h0 = fnv1a_64_bytes(p, kWin);
        fp.h1 = fnv1a_64_bytes(p + (n / 2u) - (kWin / 2u), kWin);
        fp.h2 = fnv1a_64_bytes(p + (n - kWin), kWin);
    }
    return fp;
}

struct PcacheFileState {
    bool has_stat = false;
    dev_t st_dev = 0;
    ino_t st_ino = 0;
    off_t st_size = 0;
    time_t mtime_sec = 0;
    long mtime_nsec = 0;
    BlobFingerprint last_fp{};

    void record_stat(const struct stat& st) {
        has_stat = true;
        st_dev = st.st_dev;
        st_ino = st.st_ino;
        st_size = st.st_size;
        mtime_sec = st.st_mtim.tv_sec;
        mtime_nsec = st.st_mtim.tv_nsec;
    }
    bool matches_stat(const struct stat& st) const {
        return has_stat && st_dev == st.st_dev && st_ino == st.st_ino &&
               st_size == st.st_size && mtime_sec == st.st_mtim.tv_sec &&
               mtime_nsec == st.st_mtim.tv_nsec;
    }
};

struct PcacheSaveResult {
    bool saved = false;
    bool merged_from_disk = false;
    bool unchanged = false;
    bool oversized = false;
    size_t bytes_written = 0u;
};

inline bool read_file_bounded(const std::string& path, size_t max_bytes,
                              std::vector<uint8_t>& out, struct stat* out_st = nullptr,
                              bool* out_oversized = nullptr) {
    out.clear();
    if (out_oversized) *out_oversized = false;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    struct stat st{};
    if (fstat(fileno(f), &st) != 0 || !S_ISREG(st.st_mode)) {
        std::fclose(f);
        return false;
    }
    if (out_st) *out_st = st;
    if (st.st_size <= 0) {
        std::fclose(f);
        return false;
    }
    if (static_cast<size_t>(st.st_size) > max_bytes) {
        if (out_oversized) *out_oversized = true;
        std::fclose(f);
        return false;
    }
    const size_t sz = static_cast<size_t>(st.st_size);
    out.resize(sz);
    const size_t rd = std::fread(out.data(), 1u, sz, f);
    std::fclose(f);
    if (rd != sz) {
        out.clear();
        return false;
    }
    return true;
}

inline bool write_file_atomic(const std::string& path, const uint8_t* data, size_t len, bool do_fsync = true) {
    static std::atomic<uint64_t> g_seq{0u};
    const std::string dir = parent_dir_of(path);
    if (!dir.empty() && !mkdir_p(dir)) return false;
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<int>(getpid())) +
                            "." + std::to_string(static_cast<unsigned long long>(g_seq.fetch_add(1u)));
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    bool ok = (len == 0u) || (std::fwrite(data, 1u, len, f) == len);
    if (ok && std::fflush(f) != 0) ok = false;
    if (ok && do_fsync && fsync(fileno(f)) != 0) ok = false;
    if (std::fclose(f) != 0) ok = false;
    if (ok && std::rename(tmp.c_str(), path.c_str()) == 0) return true;
    std::remove(tmp.c_str());
    return false;
}

// Flocked, cross-process merge + atomic rename save for VkPipelineCache blobs.
// load_cur(out_blob) returns true if serialized successfully; sets out_oversized if > max_bytes.
// merge_disk(data, len) merges an updated on-disk cache blob into the in-memory cache before serializing.
template <typename LoadCurFn, typename MergeDiskFn>
inline PcacheSaveResult save_pcache_atomic_merged(const std::string& path,
                                                  size_t max_bytes,
                                                  PcacheFileState& state,
                                                  LoadCurFn&& load_cur,
                                                  MergeDiskFn&& merge_disk,
                                                  bool do_fsync = true) {
    PcacheSaveResult res{};
    if (path.empty()) return res;
    const std::string dir = parent_dir_of(path);
    if (!dir.empty() && !mkdir_p(dir)) return res;

    const std::string lock_path = path + ".lock";
    int lfd = open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
    if (lfd >= 0) {
        while (flock(lfd, LOCK_EX) != 0 && errno == EINTR) {}
    }
    auto unlock = [&]() {
        if (lfd >= 0) {
            flock(lfd, LOCK_UN);
            close(lfd);
            lfd = -1;
        }
    };

    struct stat disk_st{};
    const bool disk_exists = (stat(path.c_str(), &disk_st) == 0 && S_ISREG(disk_st.st_mode));
    std::vector<uint8_t> disk_blob;
    bool disk_loaded = false;
    if (disk_exists && !state.matches_stat(disk_st)) {
        if (read_file_bounded(path, max_bytes, disk_blob, &disk_st)) {
            disk_loaded = true;
            const BlobFingerprint dfp = fingerprint_blob(disk_blob.data(), disk_blob.size());
            if (dfp != state.last_fp) {
                if (merge_disk(disk_blob.data(), disk_blob.size())) {
                    res.merged_from_disk = true;
                }
            }
        }
    }

    std::vector<uint8_t> cur_blob;
    bool cur_oversized = false;
    if (!load_cur(cur_blob, cur_oversized) || cur_blob.empty()) {
        res.oversized = cur_oversized;
        unlock();
        return res;
    }
    if (cur_blob.size() > max_bytes) {
        res.oversized = true;
        unlock();
        return res;
    }

    if (disk_loaded && cur_blob.size() == disk_blob.size() &&
        std::memcmp(cur_blob.data(), disk_blob.data(), cur_blob.size()) == 0) {
        state.record_stat(disk_st);
        state.last_fp = fingerprint_blob(cur_blob.data(), cur_blob.size());
        res.unchanged = true;
        unlock();
        return res;
    }

    const BlobFingerprint cfp = fingerprint_blob(cur_blob.data(), cur_blob.size());
    if (disk_exists && !disk_loaded && cfp == state.last_fp) {
        state.record_stat(disk_st);
        res.unchanged = true;
        unlock();
        return res;
    }

    if (write_file_atomic(path, cur_blob.data(), cur_blob.size(), do_fsync)) {
        struct stat new_st{};
        if (stat(path.c_str(), &new_st) == 0) state.record_stat(new_st);
        state.last_fp = cfp;
        res.saved = true;
        res.bytes_written = cur_blob.size();
    }
    unlock();
    return res;
}


struct IcdTelemetry {
    double ptx_jit_ms = 0.0;
    uint32_t ptx_cubin_hits = 0u;
    uint32_t ptx_cubin_misses = 0u;
    uint64_t dropped_draws = 0ull;
    uint64_t tcs_fail_count = 0ull;
    std::string compiler_abi;
    std::string shader_cache_dir;
    bool shader_cache_ephemeral = false;
    bool present = false;
};

inline bool write_icd_telemetry_file(const std::string& path, const IcdTelemetry& t) {
    if (path.empty()) return false;
    char hdr[512];
    std::snprintf(hdr, sizeof(hdr),
                  "ptx_jit_ms=%.4f\nptx_cubin_hits=%u\nptx_cubin_misses=%u\n"
                  "dropped_draws=%llu\ntcs_fail_count=%llu\nshader_cache_ephemeral=%d\n",
                  t.ptx_jit_ms, t.ptx_cubin_hits, t.ptx_cubin_misses,
                  static_cast<unsigned long long>(t.dropped_draws),
                  static_cast<unsigned long long>(t.tcs_fail_count),
                  t.shader_cache_ephemeral ? 1 : 0);
    std::string body(hdr);
    body += "compiler_abi=" + t.compiler_abi + "\n";
    body += "shader_cache_dir=" + t.shader_cache_dir + "\n";
    return write_file_atomic(path, reinterpret_cast<const uint8_t*>(body.data()), body.size(), /*do_fsync=*/false);
}

inline IcdTelemetry read_icd_telemetry_file(const std::string& path) {
    IcdTelemetry t{};
    std::vector<uint8_t> raw;
    if (!read_file_bounded(path, 1024u * 1024u, raw)) return t;
    std::string body(reinterpret_cast<const char*>(raw.data()), raw.size());
    size_t pos = 0u;
    while (pos < body.size()) {
        size_t nl = body.find('\n', pos);
        if (nl == std::string::npos) nl = body.size();
        const std::string line = body.substr(pos, nl - pos);
        pos = nl + 1u;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string k = line.substr(0u, eq);
        const std::string v = line.substr(eq + 1u);
        if (k == "ptx_jit_ms") t.ptx_jit_ms = std::strtod(v.c_str(), nullptr);
        else if (k == "ptx_cubin_hits") t.ptx_cubin_hits = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        else if (k == "ptx_cubin_misses") t.ptx_cubin_misses = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        else if (k == "dropped_draws") t.dropped_draws = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "tcs_fail_count") t.tcs_fail_count = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "shader_cache_ephemeral") t.shader_cache_ephemeral = (std::atoi(v.c_str()) != 0);
        else if (k == "compiler_abi") t.compiler_abi = v;
        else if (k == "shader_cache_dir") t.shader_cache_dir = v;
    }
    t.present = true;
    return t;
}

inline std::string json_escape_basic(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4u);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

} // namespace smrast::common
