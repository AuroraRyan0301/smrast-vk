#include "smrast_replay_tap.h"
#include "smrast_asset_index.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace {

// Minimal subset of VkFormat integer values (matches Vulkan 1.3 spec verbatim)
enum : uint32_t {
    kFmtUndefined         = 0,
    kFmtR8Unorm           = 9,
    kFmtR8Uint            = 13,
    kFmtR8G8Unorm         = 16,
    kFmtR8G8B8A8Unorm     = 37,
    kFmtR8G8B8A8Snorm     = 38,
    kFmtR8G8B8A8Uint      = 41,
    kFmtR8G8B8A8Srgb      = 43,
    kFmtB8G8R8A8Unorm     = 44,
    kFmtB8G8R8A8Srgb      = 50,
    kFmtA2R10G10B10Unorm  = 58,
    kFmtA2B10G10R10Unorm  = 64,
    kFmtR16Unorm          = 70,
    kFmtR16Uint           = 74,
    kFmtR16Sfloat         = 76,
    kFmtR16G16Unorm       = 77,
    kFmtR16G16Snorm       = 78,
    kFmtR16G16Uint        = 81,
    kFmtR16G16Sfloat      = 83,
    kFmtR16G16B16A16Unorm = 91,
    kFmtR16G16B16A16Snorm = 92,
    kFmtR16G16B16A16Uint  = 95,
    kFmtR16G16B16A16Sfloat= 97,
    kFmtR32Uint           = 98,
    kFmtR32Sint           = 99,
    kFmtR32Sfloat         = 100,
    kFmtR32G32Uint        = 101,
    kFmtR32G32Sfloat      = 103,
    kFmtR32G32B32A32Uint  = 107,
    kFmtR32G32B32A32Sfloat= 109,
    kFmtB10G11R11Ufloat   = 122,
    kFmtD16Unorm          = 124,
    kFmtX8D24Unorm        = 125,
    kFmtD32Sfloat         = 126,
    kFmtD16UnormS8Uint    = 128,
    kFmtD24UnormS8Uint    = 129,
    kFmtD32SfloatS8Uint   = 130,
};

inline float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t fbits = 0;
    if (exp == 0) {
        if (mant == 0) fbits = sign;
        else {
            float v = std::ldexp((float)mant, -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        fbits = sign | 0x7F800000u | (mant << 13);
    } else {
        fbits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &fbits, 4);
    return out;
}

inline float decode_ufloat_n(uint32_t bits, uint32_t mant_bits) {
    uint32_t exp = bits >> mant_bits;
    uint32_t mant = bits & ((1u << mant_bits) - 1u);
    if (exp == 0) return std::ldexp((float)mant, -14 - (int)mant_bits);
    if (exp == 31) return 0.0f;
    return std::ldexp((float)((1u << mant_bits) | mant), (int)exp - 15 - (int)mant_bits);
}

inline uint8_t clamp_u8(float v) {
    if (!std::isfinite(v) || v <= 0.0f) return 0u;
    if (v >= 1.0f) return 255u;
    return static_cast<uint8_t>(v * 255.0f + 0.5f);
}

inline uint8_t tonemap_u8(float v) {
    if (!std::isfinite(v) || v <= 0.0f) return 0u;
    // Simple Reinhard + sRGB gamma for HDR GBuffer preview
    float m = v / (1.0f + v);
    return clamp_u8(std::pow(m, 1.0f / 2.2f));
}

// Validated 83-word Vulkan 1.0 SPIR-V Fragment Shader (glslangValidator + spirv-val clean):
//   #version 450
//   layout(location = 0) out vec4 out_col;
//   void main() { out_col = vec4(1.0, 1.0, 1.0, 1.0); }
static constexpr uint32_t kIdFsSpirv[83] = {
    0x07230203u, 0x00010000u, 0x0008000bu, 0x0000000cu, 0x00000000u, 0x00020011u,
    0x00000001u, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu,
    0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u, 0x0006000fu, 0x00000004u,
    0x00000004u, 0x6e69616du, 0x00000000u, 0x00000009u, 0x00030010u, 0x00000004u,
    0x00000007u, 0x00030003u, 0x00000002u, 0x000001c2u, 0x00040005u, 0x00000004u,
    0x6e69616du, 0x00000000u, 0x00040005u, 0x00000009u, 0x5f74756fu, 0x006c6f63u,
    0x00040047u, 0x00000009u, 0x0000001eu, 0x00000000u, 0x00020013u, 0x00000002u,
    0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u,
    0x00040017u, 0x00000007u, 0x00000006u, 0x00000004u, 0x00040020u, 0x00000008u,
    0x00000003u, 0x00000007u, 0x0004003bu, 0x00000008u, 0x00000009u, 0x00000003u,
    0x0004002bu, 0x00000006u, 0x0000000au, 0x3f800000u, 0x0007002cu, 0x00000007u,
    0x0000000bu, 0x0000000au, 0x0000000au, 0x0000000au, 0x0000000au, 0x00050036u,
    0x00000002u, 0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u,
    0x0003003eu, 0x00000009u, 0x0000000bu, 0x000100fdu, 0x00010038u,
};

} // namespace

uint64_t sm_replay_tap_hash_spv(const uint32_t* words, size_t word_count) {
    if (!words || word_count == 0) return 0ull;
    uint64_t h = 14695981039346656037ull;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(words);
    const size_t n = word_count * 4u;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

uint64_t sm_replay_tap_buf_key(uint64_t rec_buf_id, uint64_t offset) {
    if (rec_buf_id == 0ull) return 0ull;
    return rec_buf_id ^ (offset * 0x9E3779B97F4A7C15ull);
}

static inline uint64_t mix64_tap(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27u)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31u);
}

uint64_t sm_replay_tap_stable_instance_key(const SmReplayTapDrawMeta& dm) {
    const uint64_t shader_sig = mix64_tap(dm.vs_hash ^ mix64_tap(dm.fs_hash));
    if (dm.ind_geo_key != 0ull) {
        return mix64_tap(dm.ind_geo_key ^ shader_sig);
    }
    if (dm.ind_key != 0ull) {
        return mix64_tap(dm.ind_key ^ shader_sig);
    }
    uint64_t geo = mix64_tap(dm.vb0_key ^ mix64_tap(dm.ib_key));
    geo ^= mix64_tap((static_cast<uint64_t>(dm.cnt) << 32u) | static_cast<uint64_t>(dm.inst));
    return mix64_tap(geo ^ shader_sig);
}

void sm_replay_tap_parse_hex_csv(const char* csv, std::unordered_set<uint64_t>& out) {
    if (!csv || !*csv) return;
    const char* p = csv;
    while (*p) {
        while (*p == ' ' || *p == ',' || *p == ';') ++p;
        if (!*p) break;
        char* end = nullptr;
        uint64_t v = strtoull(p, &end, 16);
        if (end != p && v != 0ull) out.insert(v);
        if (end == p) break;
        p = end;
    }
}

void sm_replay_tap_parse_dec_csv(const char* csv, std::unordered_set<uint32_t>& out) {
    if (!csv || !*csv) return;
    const char* p = csv;
    while (*p) {
        while (*p == ' ' || *p == ',' || *p == ';') ++p;
        if (!*p) break;
        char* end = nullptr;
        unsigned long v = strtoul(p, &end, 10);
        if (end != p) out.insert(static_cast<uint32_t>(v));
        if (end == p) break;
        p = end;
    }
}

bool sm_replay_tap_parse_roi(const char* spec, uint32_t& x0, uint32_t& y0, uint32_t& x1, uint32_t& y1, float& min_z) {
    if (!spec || !*spec) return false;
    uint32_t a = 0, b = 0, c = 0, d = 0;
    float mz = 0.04f;
    int got = sscanf(spec, "%u,%u,%u,%u,%f", &a, &b, &c, &d, &mz);
    if (got < 4) return false;
    if (c < a) std::swap(a, c);
    if (d < b) std::swap(b, d);
    x0 = a; y0 = b; x1 = c; y1 = d;
    if (got >= 5) min_z = mz;
    return true;
}

bool sm_replay_tap_is_depth_format(uint32_t vk_format) {
    return vk_format == kFmtD16Unorm || vk_format == kFmtX8D24Unorm ||
           vk_format == kFmtD32Sfloat || vk_format == kFmtD16UnormS8Uint ||
           vk_format == kFmtD24UnormS8Uint || vk_format == kFmtD32SfloatS8Uint;
}

uint32_t sm_replay_tap_format_bpp(uint32_t vk_format, bool is_depth_aspect) {
    if (is_depth_aspect) {
        switch (vk_format) {
            case kFmtD16Unorm:
            case kFmtD16UnormS8Uint:
                return 2u;
            case kFmtX8D24Unorm:
            case kFmtD24UnormS8Uint:
            case kFmtD32Sfloat:
            case kFmtD32SfloatS8Uint:
                return 4u;
            default:
                return 0u;
        }
    }
    switch (vk_format) {
        case kFmtR8Unorm:
        case kFmtR8Uint:
            return 1u;
        case kFmtR8G8Unorm:
        case kFmtR16Unorm:
        case kFmtR16Uint:
        case kFmtR16Sfloat:
            return 2u;
        case kFmtR8G8B8A8Unorm:
        case kFmtR8G8B8A8Snorm:
        case kFmtR8G8B8A8Uint:
        case kFmtR8G8B8A8Srgb:
        case kFmtB8G8R8A8Unorm:
        case kFmtB8G8R8A8Srgb:
        case kFmtA2R10G10B10Unorm:
        case kFmtA2B10G10R10Unorm:
        case kFmtB10G11R11Ufloat:
        case kFmtR16G16Unorm:
        case kFmtR16G16Snorm:
        case kFmtR16G16Uint:
        case kFmtR16G16Sfloat:
        case kFmtR32Uint:
        case kFmtR32Sint:
        case kFmtR32Sfloat:
            return 4u;
        case kFmtR16G16B16A16Unorm:
        case kFmtR16G16B16A16Snorm:
        case kFmtR16G16B16A16Uint:
        case kFmtR16G16B16A16Sfloat:
        case kFmtR32G32Uint:
        case kFmtR32G32Sfloat:
            return 8u;
        case kFmtR32G32B32A32Uint:
        case kFmtR32G32B32A32Sfloat:
            return 16u;
        default:
            return 0u;
    }
}

void sm_replay_tap_encode_draw_id_rgba(uint32_t draw_id, float out_rgba[4]) {
    out_rgba[0] = static_cast<float>(draw_id & 0xFFu) / 255.0f;
    out_rgba[1] = static_cast<float>((draw_id >> 8u) & 0xFFu) / 255.0f;
    out_rgba[2] = static_cast<float>((draw_id >> 16u) & 0xFFu) / 255.0f;
    out_rgba[3] = 1.0f;
}

void sm_replay_tap_unpack_id_rgba8(const uint8_t* rgba8, size_t pixel_count, uint32_t* out_ids) {
    if (!rgba8 || !out_ids) return;
    for (size_t i = 0; i < pixel_count; ++i) {
        const uint8_t* p = rgba8 + i * 4u;
        if (p[3] == 0u) {
            out_ids[i] = SM_REPLAY_TAP_NO_DRAW;
        } else {
            out_ids[i] = static_cast<uint32_t>(p[0]) |
                         (static_cast<uint32_t>(p[1]) << 8u) |
                         (static_cast<uint32_t>(p[2]) << 16u);
        }
    }
}

const uint32_t* sm_replay_tap_id_fs_spirv(size_t& out_word_count) {
    out_word_count = sizeof(kIdFsSpirv) / sizeof(kIdFsSpirv[0]);
    return kIdFsSpirv;
}

bool sm_replay_tap_is_gbuf_candidate(const SmReplayTapRpLog& rp, const SmReplayTapConfig& cfg) {
    if (rp.draw_count == 0u || rp.width < 640u || rp.height < 360u) return false;
    if (cfg.gbuf_rp >= 0) return static_cast<int32_t>(rp.rp_idx) == cfg.gbuf_rp;
    // Auto-detect opaque MRT GBuffer pass (>=2 color targets + depth, non-blend, non-swapchain, non-fullscreen-quad)
    if (rp.any_blend) return false;
    if (rp.draw_count <= 2u && rp.vert_count <= 8ull && rp.mesh_draw_count == 0u) return false;
    if (rp.color_count < 2u || rp.depth_fmt == kFmtUndefined) return false;
    if (rp.color_swapchain[0]) return false;
    return true;
}

bool sm_replay_tap_is_preui_candidate(const SmReplayTapRpLog& rp, const SmReplayTapConfig& cfg) {
    if (!cfg.preui_enabled) return false;
    if (rp.draw_count == 0u || rp.width < 640u || rp.height < 360u) return false;
    if (cfg.preui_rp >= 0) return static_cast<int32_t>(rp.rp_idx) == cfg.preui_rp;
    if (cfg.preui_first_fs != 0ull) return false; // handled mid-pass on matching FS
    if (rp.color_count != 1u) return false;
    if (rp.color_swapchain[0]) return true;
    const uint32_t f0 = rp.color_fmts[0];
    const bool ldr_fmt = (f0 == kFmtR8G8B8A8Unorm || f0 == kFmtR8G8B8A8Srgb ||
                          f0 == kFmtB8G8R8A8Unorm || f0 == kFmtB8G8R8A8Srgb || f0 == kFmtA2B10G10R10Unorm);
    return rp.depth_fmt == kFmtUndefined && ldr_fmt;
}

bool sm_replay_tap_should_skip_draw(const SmReplayTapDrawMeta& dm,
                                    const SmReplayTapConfig& cfg,
                                    const std::unordered_set<uint32_t>* extra_skip_draws,
                                    const std::unordered_set<uint64_t>* extra_skip_vb0,
                                    const std::unordered_set<uint64_t>* extra_skip_ib,
                                    const std::unordered_set<uint64_t>* extra_skip_ind) {
    if (!cfg.skip_draws.empty() && cfg.skip_draws.count(dm.draw_id) != 0) return true;
    if (extra_skip_draws && !extra_skip_draws->empty() && extra_skip_draws->count(dm.draw_id) != 0) return true;
    if (dm.fs_hash && !cfg.skip_fs.empty() && cfg.skip_fs.count(dm.fs_hash) != 0) return true;
    if (dm.vs_hash && !cfg.skip_vs.empty() && cfg.skip_vs.count(dm.vs_hash) != 0) return true;
    if (dm.vb0_key && !cfg.skip_vb0.empty() && cfg.skip_vb0.count(dm.vb0_key) != 0) return true;
    if (dm.ib_key && !cfg.skip_ib.empty() && cfg.skip_ib.count(dm.ib_key) != 0) return true;
    if (dm.ind_key && !cfg.skip_ind.empty() && cfg.skip_ind.count(dm.ind_key) != 0) return true;
    if (dm.vb0_key && extra_skip_vb0 && !extra_skip_vb0->empty() && extra_skip_vb0->count(dm.vb0_key) != 0) return true;
    if (dm.ib_key && extra_skip_ib && !extra_skip_ib->empty() && extra_skip_ib->count(dm.ib_key) != 0) return true;
    if (dm.ind_key && extra_skip_ind && !extra_skip_ind->empty() && extra_skip_ind->count(dm.ind_key) != 0) return true;
    if (dm.asset_id != 0u && !cfg.skip_asset_ids.empty() && cfg.skip_asset_ids.count(dm.asset_id) != 0) return true;
    return false;
}

SmReplayTapAutoRoiResult sm_replay_tap_auto_roi_select(
    const uint32_t* draw_ids,
    const float* depth_f32,
    uint32_t width, uint32_t height,
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
    float min_z, uint32_t min_px, uint32_t min_pct,
    std::unordered_set<uint32_t>& out_draw_ids,
    std::vector<uint8_t>* out_mask_u8) {
    SmReplayTapAutoRoiResult res{};
    if (!draw_ids || width == 0u || height == 0u) return res;

    const bool reverse_z = (min_z >= 0.0f);
    const float z_thresh = reverse_z ? min_z : -min_z;

    std::unordered_map<uint32_t, uint32_t> tot_px;
    std::unordered_map<uint32_t, uint32_t> roi_px;
    for (uint32_t y = 0; y < height; ++y) {
        const bool in_y = (y >= y0 && y <= y1);
        const size_t row = static_cast<size_t>(y) * width;
        for (uint32_t x = 0; x < width; ++x) {
            const uint32_t did = draw_ids[row + x];
            if (did == SM_REPLAY_TAP_NO_DRAW) continue;
            tot_px[did]++;
            if (in_y && x >= x0 && x <= x1) {
                bool z_ok = true;
                if (depth_f32) {
                    const float z = depth_f32[row + x];
                    z_ok = reverse_z ? (z >= z_thresh) : (z <= z_thresh);
                }
                if (z_ok) roi_px[did]++;
            }
        }
    }

    for (const auto& kv : roi_px) {
        const uint32_t did = kv.first;
        const uint32_t rpx = kv.second;
        const uint32_t tpx = tot_px[did];
        if (rpx >= min_px && static_cast<uint64_t>(rpx) * 100ull >= static_cast<uint64_t>(tpx) * static_cast<uint64_t>(min_pct)) {
            if (out_draw_ids.insert(did).second) {
                res.selected_draws++;
                res.selected_pixels += tpx;
            }
        }
    }

    if (out_mask_u8) {
        const size_t npix = static_cast<size_t>(width) * height;
        out_mask_u8->assign(npix, 0u);
        for (size_t i = 0; i < npix; ++i) {
            const uint32_t did = draw_ids[i];
            if (did != SM_REPLAY_TAP_NO_DRAW && out_draw_ids.count(did) != 0) {
                (*out_mask_u8)[i] = 255u;
            }
        }
    }
    return res;
}

bool sm_replay_tap_write_bin(const std::string& path,
                             const SmReplayTapFileHeader& hdr,
                             const void* payload, size_t bytes) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = (fwrite(&hdr, sizeof(hdr), 1, f) == 1);
    if (ok && payload && bytes > 0) ok = (fwrite(payload, 1, bytes, f) == bytes);
    fclose(f);
    return ok;
}

bool sm_replay_tap_write_pass_map_json(const std::string& path,
                                       uint64_t frame_id,
                                       const std::vector<SmReplayTapRpLog>& rps,
                                       size_t copy_count,
                                       size_t staging_bytes) {
    FILE* jf = fopen(path.c_str(), "w");
    if (!jf) return false;
    fprintf(jf, "{\"frame_id\":%llu,\"rp_count\":%zu,\"copies\":%zu,\"staging_mb\":%.2f,\"rps\":[\n",
            static_cast<unsigned long long>(frame_id), rps.size(), copy_count,
            static_cast<double>(staging_bytes) / (1024.0 * 1024.0));
    for (size_t i = 0; i < rps.size(); ++i) {
        const auto& r = rps[i];
        fprintf(jf, "  {\"rp\":%u,\"w\":%u,\"h\":%u,\"cc\":%u,\"dyn\":%d,\"draws\":%u,\"mesh_draws\":%u,\"verts\":%llu,"
                    "\"blend\":%d,\"dwrite\":%d,\"dfmt\":%u,"
                    "\"first_vs\":\"%016llx\",\"first_fs\":\"%016llx\","
                    "\"last_vs\":\"%016llx\",\"last_fs\":\"%016llx\",\"cfmts\":[",
                r.rp_idx, r.width, r.height, r.color_count, static_cast<int>(r.is_dynamic),
                r.draw_count, r.mesh_draw_count, static_cast<unsigned long long>(r.vert_count),
                static_cast<int>(r.any_blend), static_cast<int>(r.any_depth_write), r.depth_fmt,
                static_cast<unsigned long long>(r.first_vs), static_cast<unsigned long long>(r.first_fs),
                static_cast<unsigned long long>(r.last_vs), static_cast<unsigned long long>(r.last_fs));
        for (uint32_t c = 0; c < r.color_count && c < SM_REPLAY_TAP_MAX_MRT; ++c)
            fprintf(jf, "%s%u", c ? "," : "", r.color_fmts[c]);
        fprintf(jf, "],\"cswap\":[");
        for (uint32_t c = 0; c < r.color_count && c < SM_REPLAY_TAP_MAX_MRT; ++c)
            fprintf(jf, "%s%d", c ? "," : "", static_cast<int>(r.color_swapchain[c]));
        fprintf(jf, "],\"uniq_fs\":[");
        for (size_t u = 0; u < r.uniq_fs.size(); ++u)
            fprintf(jf, "%s\"%016llx\"", u ? "," : "", static_cast<unsigned long long>(r.uniq_fs[u]));
        fprintf(jf, "]}%s\n", (i + 1 < rps.size()) ? "," : "");
    }
    fprintf(jf, "]}\n");
    fclose(jf);
    return true;
}

void sm_replay_tap_build_locked_mask(
    const uint32_t* draw_ids, size_t pixel_count,
    const std::vector<SmReplayTapDrawMeta>& draws,
    const SmReplayTapConfig& cfg,
    std::vector<uint8_t>& out_mask_u8,
    size_t& out_selected_draws,
    size_t& out_selected_pixels) {
    out_mask_u8.assign(pixel_count, 0u);
    out_selected_draws = 0u;
    out_selected_pixels = 0u;
    if (!draw_ids || pixel_count == 0u || draws.empty()) return;

    std::unordered_set<uint32_t> matched_dids;
    for (const auto& dm : draws) {
        if (sm_replay_tap_should_skip_draw(dm, cfg, nullptr, nullptr, nullptr, nullptr)) {
            matched_dids.insert(dm.draw_id);
        }
    }
    if (matched_dids.empty()) return;
    out_selected_draws = matched_dids.size();
    for (size_t i = 0; i < pixel_count; ++i) {
        const uint32_t id = draw_ids[i];
        if (id != SM_REPLAY_TAP_NO_DRAW && matched_dids.count(id) != 0u) {
            out_mask_u8[i] = 255u;
            out_selected_pixels++;
        }
    }
}

static void write_json_escaped(FILE* f, const std::string& s) {
    fputc('"', f);
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { fputc('\\', f); fputc(c, f); }
        else if (c < 0x20u) fprintf(f, "\\u%04x", c);
        else fputc(c, f);
    }
    fputc('"', f);
}

bool sm_replay_tap_write_draws_jsonl(const std::string& path,
                                     const std::vector<SmReplayTapDrawMeta>& draws,
                                     const SmAssetIndex* opt_assets) {
    FILE* df = fopen(path.c_str(), "w");
    if (!df) return false;
    for (const auto& d : draws) {
        const uint64_t sk = sm_replay_tap_stable_instance_key(d);
        fprintf(df, "{\"id\":%u,\"rp\":%u,\"pipe\":\"%016llx\",\"vs\":\"%016llx\",\"fs\":\"%016llx\","
                    "\"idx\":%u,\"cnt\":%u,\"inst\":%u,\"vb0\":\"%016llx\",\"ib\":\"%016llx\",\"ind\":\"%016llx\","
                    "\"pc\":\"%016llx\",\"ind_geo\":\"%016llx\",\"stable_id\":\"%016llx\"",
                d.draw_id, d.rp_idx, static_cast<unsigned long long>(d.pipe_id),
                static_cast<unsigned long long>(d.vs_hash), static_cast<unsigned long long>(d.fs_hash),
                static_cast<unsigned>(d.indexed), d.cnt, d.inst,
                static_cast<unsigned long long>(d.vb0_key),
                static_cast<unsigned long long>(d.ib_key),
                static_cast<unsigned long long>(d.ind_key),
                static_cast<unsigned long long>(d.pc_hash),
                static_cast<unsigned long long>(d.ind_geo_key),
                static_cast<unsigned long long>(sk));
        if (d.ib_slice_hash != 0ull) {
            fprintf(df, ",\"ib_hash\":\"%016llx\"", static_cast<unsigned long long>(d.ib_slice_hash));
        }
        if (d.asset_id != 0u) {
            fprintf(df, ",\"asset_id\":%u", d.asset_id);
            if (opt_assets) {
                if (const SmAssetEntry* ae = opt_assets->get(d.asset_id)) {
                    fputs(",\"asset_path\":", df); write_json_escaped(df, ae->path);
                    fputs(",\"asset_group\":", df); write_json_escaped(df, ae->group);
                }
            }
        }
        fputs("}\n", df);
    }
    fclose(df);
    return true;
}

bool sm_replay_tap_write_stable_id_ppm(const std::string& path,
                                       uint32_t width, uint32_t height,
                                       const uint32_t* draw_ids,
                                       const std::vector<SmReplayTapDrawMeta>& draws) {
    if (!draw_ids || width == 0u || height == 0u) return false;
    const size_t npix = static_cast<size_t>(width) * height;
    std::vector<uint8_t> rgb(npix * 3u, 0u);

    // Precompute RGB color per draw_id from its temporally-stable 64-bit instance key
    uint32_t max_did = 0u;
    for (const auto& d : draws) {
        if (d.draw_id > max_did && d.draw_id < 2000000u) max_did = d.draw_id;
    }
    std::vector<uint32_t> lut(static_cast<size_t>(max_did) + 1u, 0u);
    for (const auto& d : draws) {
        if (d.draw_id <= max_did) {
            const uint64_t h = sm_replay_tap_stable_instance_key(d);
            const uint8_t r = static_cast<uint8_t>(48u + ((h      ) & 0xBFu));
            const uint8_t g = static_cast<uint8_t>(48u + ((h >>  8) & 0xBFu));
            const uint8_t b = static_cast<uint8_t>(48u + ((h >> 16) & 0xBFu));
            lut[d.draw_id] = (1u << 24u) | (static_cast<uint32_t>(r)) |
                             (static_cast<uint32_t>(g) << 8u) | (static_cast<uint32_t>(b) << 16u);
        }
    }
    for (size_t i = 0; i < npix; ++i) {
        const uint32_t id = draw_ids[i];
        if (id == SM_REPLAY_TAP_NO_DRAW) continue;
        uint32_t c = (id <= max_did) ? lut[id] : 0u;
        if (c == 0u) {
            uint32_t h = (id + 1u) * 2654435761u;
            rgb[i * 3 + 0] = static_cast<uint8_t>(48u + ((h      ) & 0xBFu));
            rgb[i * 3 + 1] = static_cast<uint8_t>(48u + ((h >>  8) & 0xBFu));
            rgb[i * 3 + 2] = static_cast<uint8_t>(48u + ((h >> 16) & 0xBFu));
        } else {
            rgb[i * 3 + 0] = static_cast<uint8_t>(c & 0xFFu);
            rgb[i * 3 + 1] = static_cast<uint8_t>((c >> 8u) & 0xFFu);
            rgb[i * 3 + 2] = static_cast<uint8_t>((c >> 16u) & 0xFFu);
        }
    }
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    fprintf(f, "P6\n%u %u\n255\n", width, height);
    fwrite(rgb.data(), 1, rgb.size(), f);
    fclose(f);
    return true;
}

bool sm_replay_tap_write_hw_inst_ppm(const std::string& path,
                                     uint32_t width, uint32_t height,
                                     const uint32_t* inst_rgba32,
                                     const uint32_t* draw_ids,
                                     const std::vector<SmReplayTapDrawMeta>& draws) {
    if (!inst_rgba32 || width == 0u || height == 0u) return false;
    const size_t npix = static_cast<size_t>(width) * height;
    std::vector<uint8_t> rgb(npix * 3u, 0u);

    uint32_t max_did = 0u;
    for (const auto& d : draws) {
        if (d.draw_id > max_did && d.draw_id < 2000000u) max_did = d.draw_id;
    }
    std::vector<uint64_t> draw_fallback(static_cast<size_t>(max_did) + 1u, 0ull);
    for (const auto& d : draws) {
        if (d.draw_id <= max_did) draw_fallback[d.draw_id] = sm_replay_tap_stable_instance_key(d);
    }

    // Pass 1 (O(N) linear scan, <1ms): Detect whether each draw is a single-object draw (1 unique piv_hash
    // across all its pixels — e.g. Yasuke, guards, moving NPCs) vs a multi-instance batch (banners, 151 trees,
    // building tiles, Mesh Shader walls/roads). Single-object draws keep their motion-invariant stable_id
    // (0 color drift even when walking/running across the map!), while multi-instance batches split per piv_hash!
    std::vector<uint32_t> first_piv(static_cast<size_t>(max_did) + 1u, 0u);
    std::vector<uint8_t>  draw_multi_piv(static_cast<size_t>(max_did) + 1u, 0u);
    if (draw_ids) {
        for (size_t i = 0; i < npix; ++i) {
            const uint32_t did = draw_ids[i];
            const uint32_t piv = inst_rgba32[i * 4 + 1];
            if (did == SM_REPLAY_TAP_NO_DRAW || did > max_did || piv == 0u) continue;
            if (first_piv[did] == 0u) first_piv[did] = piv;
            else if (first_piv[did] != piv) draw_multi_piv[did] = 1u;
        }
    }

    for (size_t i = 0; i < npix; ++i) {
        const uint32_t mat_idx   = inst_rgba32[i * 4 + 0];
        const uint32_t piv_hash  = inst_rgba32[i * 4 + 1];
        const uint32_t raw_inst  = inst_rgba32[i * 4 + 2];
        const uint32_t pipe_tag  = inst_rgba32[i * 4 + 3];
        const uint32_t did       = draw_ids ? draw_ids[i] : SM_REPLAY_TAP_NO_DRAW;
        if (mat_idx == 0u && piv_hash == 0u && raw_inst == 0u && pipe_tag == 0u && did == SM_REPLAY_TAP_NO_DRAW) {
            continue;
        }
        const bool is_valid_did = (did != SM_REPLAY_TAP_NO_DRAW && did <= max_did && draw_fallback[did] != 0ull);
        const bool is_multi_inst = (!is_valid_did) || (draw_multi_piv[did] != 0u);
        uint64_t key = 0ull;
        if (piv_hash != 0u && is_multi_inst) {
            // Multi-instance batch (banners, 151 trees, building tiles, Mesh Shader walls): split by hardware 3D world pivot / persistent ID!
            key = mix64_tap(static_cast<uint64_t>(piv_hash) ^ 0xA5A5A5A55A5A5A5Aull);
        } else if (is_valid_did) {
            // Single-instance draw (moving characters, Yasuke, guards, NPCs): rock-solid motion-invariant stable draw/asset key!
            key = draw_fallback[did];
        } else if (piv_hash != 0u) {
            key = mix64_tap(static_cast<uint64_t>(piv_hash) ^ 0xA5A5A5A55A5A5A5Aull);
        } else if (mat_idx != 0u) {
            key = mix64_tap(static_cast<uint64_t>(mat_idx) ^ (static_cast<uint64_t>(pipe_tag) << 32u));
        } else if (raw_inst != 0u) {
            key = mix64_tap(static_cast<uint64_t>(raw_inst) ^ (static_cast<uint64_t>(pipe_tag) << 32u));
        } else {
            key = mix64_tap(static_cast<uint64_t>(pipe_tag) ^ (static_cast<uint64_t>(did) << 32u));
        }
        rgb[i * 3 + 0] = static_cast<uint8_t>(48u + ((key      ) & 0xBFu));
        rgb[i * 3 + 1] = static_cast<uint8_t>(48u + ((key >>  8) & 0xBFu));
        rgb[i * 3 + 2] = static_cast<uint8_t>(48u + ((key >> 16) & 0xBFu));
    }
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    fprintf(f, "P6\n%u %u\n255\n", width, height);
    fwrite(rgb.data(), 1, rgb.size(), f);
    fclose(f);
    return true;
}

bool sm_replay_tap_write_preview_ppm(const std::string& path,
                                     uint32_t width, uint32_t height,
                                     uint32_t vk_format, uint32_t att_idx,
                                     const void* data, size_t bytes,
                                     const float* opt_depth_f32) {
    if (!data || width == 0u || height == 0u) return false;
    const size_t npix = static_cast<size_t>(width) * height;
    std::vector<uint8_t> rgb(npix * 3u, 0u);
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(data);

    if (att_idx == SM_REPLAY_TAP_ATT_MASK && bytes >= npix) {
        for (size_t i = 0; i < npix; ++i) {
            uint8_t v = raw[i];
            rgb[i * 3 + 0] = v; rgb[i * 3 + 1] = v; rgb[i * 3 + 2] = v;
        }
    } else if (att_idx == SM_REPLAY_TAP_ATT_DRAWID && bytes >= npix * 4u) {
        const uint32_t* ids = reinterpret_cast<const uint32_t*>(data);
        for (size_t i = 0; i < npix; ++i) {
            uint32_t id = ids[i];
            if (id == SM_REPLAY_TAP_NO_DRAW) continue;
            uint32_t h = (id + 1u) * 2654435761u;
            rgb[i * 3 + 0] = static_cast<uint8_t>(48u + ((h      ) & 0xBFu));
            rgb[i * 3 + 1] = static_cast<uint8_t>(48u + ((h >>  8) & 0xBFu));
            rgb[i * 3 + 2] = static_cast<uint8_t>(48u + ((h >> 16) & 0xBFu));
        }
    } else if (att_idx == SM_REPLAY_TAP_ATT_DEPTH && bytes >= npix * 4u) {
        const float* z = reinterpret_cast<const float*>(data);
        for (size_t i = 0; i < npix; ++i) {
            float v = z[i];
            // Log-boost near/mid values (works cleanly for Reverse-Z 0..1)
            float g = (std::isfinite(v) && v > 0.0f) ? std::pow(std::min(1.0f, v), 0.25f) : 0.0f;
            uint8_t c = clamp_u8(g);
            rgb[i * 3 + 0] = c; rgb[i * 3 + 1] = c; rgb[i * 3 + 2] = c;
        }
    } else if ((vk_format == kFmtR8G8B8A8Unorm || vk_format == kFmtR8G8B8A8Srgb) && bytes >= npix * 4u) {
        for (size_t i = 0; i < npix; ++i) {
            rgb[i * 3 + 0] = raw[i * 4 + 0];
            rgb[i * 3 + 1] = raw[i * 4 + 1];
            rgb[i * 3 + 2] = raw[i * 4 + 2];
        }
    } else if ((vk_format == kFmtB8G8R8A8Unorm || vk_format == kFmtB8G8R8A8Srgb) && bytes >= npix * 4u) {
        for (size_t i = 0; i < npix; ++i) {
            rgb[i * 3 + 0] = raw[i * 4 + 2];
            rgb[i * 3 + 1] = raw[i * 4 + 1];
            rgb[i * 3 + 2] = raw[i * 4 + 0];
        }
    } else if (vk_format == kFmtA2B10G10R10Unorm && bytes >= npix * 4u) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(data);
        for (size_t i = 0; i < npix; ++i) {
            uint32_t v = p[i];
            rgb[i * 3 + 0] = static_cast<uint8_t>(((v      ) & 0x3FFu) >> 2u);
            rgb[i * 3 + 1] = static_cast<uint8_t>(((v >> 10) & 0x3FFu) >> 2u);
            rgb[i * 3 + 2] = static_cast<uint8_t>(((v >> 20) & 0x3FFu) >> 2u);
        }
    } else if (vk_format == kFmtB10G11R11Ufloat && bytes >= npix * 4u) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(data);
        for (size_t i = 0; i < npix; ++i) {
            uint32_t v = p[i];
            rgb[i * 3 + 0] = tonemap_u8(decode_ufloat_n(v & 0x7FFu, 6u));
            rgb[i * 3 + 1] = tonemap_u8(decode_ufloat_n((v >> 11) & 0x7FFu, 6u));
            rgb[i * 3 + 2] = tonemap_u8(decode_ufloat_n((v >> 22) & 0x3FFu, 5u));
        }
    } else if (vk_format == kFmtR16G16B16A16Sfloat && bytes >= npix * 8u) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(data);
        for (size_t i = 0; i < npix; ++i) {
            rgb[i * 3 + 0] = tonemap_u8(half_to_float(p[i * 4 + 0]));
            rgb[i * 3 + 1] = tonemap_u8(half_to_float(p[i * 4 + 1]));
            rgb[i * 3 + 2] = tonemap_u8(half_to_float(p[i * 4 + 2]));
        }
    } else if (vk_format == kFmtR16G16Sfloat && bytes >= npix * 4u) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(data);
        for (size_t i = 0; i < npix; ++i) {
            // Visualize Motion Vectors / 2-ch normals around 0.5
            rgb[i * 3 + 0] = clamp_u8(half_to_float(p[i * 2 + 0]) * 8.0f + 0.5f);
            rgb[i * 3 + 1] = clamp_u8(half_to_float(p[i * 2 + 1]) * 8.0f + 0.5f);
            rgb[i * 3 + 2] = 128u;
        }
    } else if (vk_format == kFmtR32Sfloat && bytes >= npix * 4u) {
        const float* p = reinterpret_cast<const float*>(data);
        for (size_t i = 0; i < npix; ++i) {
            uint8_t c = tonemap_u8(p[i]);
            rgb[i * 3 + 0] = c; rgb[i * 3 + 1] = c; rgb[i * 3 + 2] = c;
        }
    } else {
        return false; // unsupported preview format (raw .bin still written!)
    }

    // Mask out uninitialized LOAD_OP_DONT_CARE sky pixels (reverse-Z depth == 0.0) in GBuffer MRT color previews
    if (opt_depth_f32 && att_idx < SM_REPLAY_TAP_MAX_MRT) {
        for (size_t i = 0; i < npix; ++i) {
            if (!(opt_depth_f32[i] > 0.0f)) {
                rgb[i * 3 + 0] = 0u;
                rgb[i * 3 + 1] = 0u;
                rgb[i * 3 + 2] = 0u;
            }
        }
    }

    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    fprintf(f, "P6\n%u %u\n255\n", width, height);
    fwrite(rgb.data(), 1, rgb.size(), f);
    fclose(f);
    return true;
}
