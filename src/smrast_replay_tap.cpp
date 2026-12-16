#include "smrast_replay_tap.h"
#include "smrast_asset_index.h"
#include "smrast_spirv_ir.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdarg>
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
    auto parse_u32 = [](const char*& p, uint32_t& out) -> bool {
        if (*p < '0' || *p > '9') return false;
        errno = 0;
        char* end = nullptr;
        unsigned long v = std::strtoul(p, &end, 10);
        if (end == p || errno == ERANGE || v > UINT32_MAX) return false;
        out = static_cast<uint32_t>(v);
        p = end;
        return true;
    };
    const char* p = spec;
    uint32_t a = 0, b = 0, c = 0, d = 0;
    if (!parse_u32(p, a) || *p++ != ',') return false;
    if (!parse_u32(p, b) || *p++ != ',') return false;
    if (!parse_u32(p, c) || *p++ != ',') return false;
    if (!parse_u32(p, d)) return false;
    bool has_mz = false;
    float mz = 0.04f;
    if (*p == ',') {
        ++p;
        if (!*p || (*p != '-' && *p != '+' && *p != '.' && (*p < '0' || *p > '9'))) return false;
        errno = 0;
        char* end = nullptr;
        mz = std::strtof(p, &end);
        if (end == p || *end != '\0' || errno == ERANGE || !std::isfinite(mz)) return false;
        has_mz = true;
    } else if (*p != '\0') {
        return false;
    }
    if (c < a) std::swap(a, c);
    if (d < b) std::swap(b, d);
    x0 = a; y0 = b; x1 = c; y1 = d;
    if (has_mz) min_z = mz;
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
        uint32_t v = 0u;
        std::memcpy(&v, rgba8 + i * 4u, sizeof(v));
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        const uint8_t* p = rgba8 + i * 4u;
        out_ids[i] = (p[3] == 0u)
            ? SM_REPLAY_TAP_NO_DRAW
            : (static_cast<uint32_t>(p[0]) |
               (static_cast<uint32_t>(p[1]) << 8u) |
               (static_cast<uint32_t>(p[2]) << 16u));
#else
        out_ids[i] = (v & 0xFF000000u) ? (v & 0x00FFFFFFu) : SM_REPLAY_TAP_NO_DRAW;
#endif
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
    if (rp.draw_count <= 2u && rp.vert_count <= 8ull && rp.mesh_draw_count == 0u && rp.indirect_draw_count == 0u) return false;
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

    const size_t npix = static_cast<size_t>(width) * height;
    constexpr uint32_t kFlatDidLimit = 2000000u;
    uint32_t max_did = 0u;
    bool any_valid = false;
    for (size_t i = 0; i < npix; ++i) {
        const uint32_t did = draw_ids[i];
        if (did != SM_REPLAY_TAP_NO_DRAW) {
            any_valid = true;
            if (did > max_did) max_did = did;
        }
    }

    if (!any_valid) {
        if (out_mask_u8) out_mask_u8->assign(npix, 0u);
        return res;
    }

    const uint32_t rx0 = (x0 <= x1 && x0 < width) ? x0 : width;
    const uint32_t rx1_excl = (x0 <= x1 && x0 < width)
        ? static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(x1) + 1ull, width))
        : rx0;
    const uint32_t ry0 = (y0 <= y1 && y0 < height) ? y0 : height;
    const uint32_t ry1_excl = (y0 <= y1 && y0 < height)
        ? static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(y1) + 1ull, height))
        : ry0;

    if (max_did < kFlatDidLimit) {
        const size_t n_did = static_cast<size_t>(max_did) + 1u;
        std::vector<uint32_t> tot_px(n_did, 0u);
        std::vector<uint32_t> roi_px(n_did, 0u);
        for (size_t i = 0; i < npix; ++i) {
            const uint32_t did = draw_ids[i];
            if (did != SM_REPLAY_TAP_NO_DRAW) tot_px[did]++;
        }
        if (rx0 < rx1_excl && ry0 < ry1_excl) {
            if (!depth_f32) {
                for (uint32_t y = ry0; y < ry1_excl; ++y) {
                    const uint32_t* drow = draw_ids + static_cast<size_t>(y) * width;
                    for (uint32_t x = rx0; x < rx1_excl; ++x) {
                        const uint32_t did = drow[x];
                        if (did != SM_REPLAY_TAP_NO_DRAW) roi_px[did]++;
                    }
                }
            } else if (reverse_z) {
                for (uint32_t y = ry0; y < ry1_excl; ++y) {
                    const size_t row = static_cast<size_t>(y) * width;
                    const uint32_t* drow = draw_ids + row;
                    const float* zrow = depth_f32 + row;
                    for (uint32_t x = rx0; x < rx1_excl; ++x) {
                        const uint32_t did = drow[x];
                        if (did != SM_REPLAY_TAP_NO_DRAW && zrow[x] >= z_thresh) roi_px[did]++;
                    }
                }
            } else {
                for (uint32_t y = ry0; y < ry1_excl; ++y) {
                    const size_t row = static_cast<size_t>(y) * width;
                    const uint32_t* drow = draw_ids + row;
                    const float* zrow = depth_f32 + row;
                    for (uint32_t x = rx0; x < rx1_excl; ++x) {
                        const uint32_t did = drow[x];
                        if (did != SM_REPLAY_TAP_NO_DRAW && zrow[x] <= z_thresh) roi_px[did]++;
                    }
                }
            }
        }
        for (size_t did = 0; did < n_did; ++did) {
            const uint32_t rpx = roi_px[did];
            if (rpx == 0u) continue;
            const uint32_t tpx = tot_px[did];
            if (rpx >= min_px && static_cast<uint64_t>(rpx) * 100ull >= static_cast<uint64_t>(tpx) * static_cast<uint64_t>(min_pct)) {
                if (out_draw_ids.insert(static_cast<uint32_t>(did)).second) {
                    res.selected_draws++;
                    res.selected_pixels += tpx;
                }
            }
        }
        if (out_mask_u8) {
            std::vector<uint8_t> sel_lut(n_did, 0u);
            for (uint32_t d : out_draw_ids) {
                if (d < n_did) sel_lut[d] = 255u;
            }
            out_mask_u8->resize(npix);
            uint8_t* mp = out_mask_u8->data();
            for (size_t i = 0; i < npix; ++i) {
                const uint32_t did = draw_ids[i];
                mp[i] = (did != SM_REPLAY_TAP_NO_DRAW) ? sel_lut[did] : 0u;
            }
        }
    } else {
        std::unordered_map<uint32_t, uint32_t> tot_px;
        std::unordered_map<uint32_t, uint32_t> roi_px;
        for (uint32_t y = 0; y < height; ++y) {
            const bool in_y = (y >= ry0 && y < ry1_excl);
            const size_t row = static_cast<size_t>(y) * width;
            for (uint32_t x = 0; x < width; ++x) {
                const uint32_t did = draw_ids[row + x];
                if (did == SM_REPLAY_TAP_NO_DRAW) continue;
                tot_px[did]++;
                if (in_y && x >= rx0 && x < rx1_excl) {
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
            out_mask_u8->assign(npix, 0u);
            for (size_t i = 0; i < npix; ++i) {
                const uint32_t did = draw_ids[i];
                if (did != SM_REPLAY_TAP_NO_DRAW && out_draw_ids.count(did) != 0) {
                    (*out_mask_u8)[i] = 255u;
                }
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

static void append_fmt(std::string& out, const char* fmt, ...) {
    char stack_buf[512];
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    const int n = std::vsnprintf(stack_buf, sizeof(stack_buf), fmt, ap);
    va_end(ap);
    if (n <= 0) {
        va_end(ap2);
        return;
    }
    if (static_cast<size_t>(n) < sizeof(stack_buf)) {
        out.append(stack_buf, static_cast<size_t>(n));
    } else {
        std::string tmp(static_cast<size_t>(n) + 1u, '\0');
        std::vsnprintf(tmp.data(), tmp.size(), fmt, ap2);
        out.append(tmp.data(), static_cast<size_t>(n));
    }
    va_end(ap2);
}

static bool write_text_file(const std::string& path, const std::string& body) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = body.empty() || (fwrite(body.data(), 1u, body.size(), f) == body.size());
    if (fclose(f) != 0) ok = false;
    return ok;
}

std::string sm_replay_tap_format_pass_map_json(uint64_t frame_id,
                                               const std::vector<SmReplayTapRpLog>& rps,
                                               size_t copy_count,
                                               size_t staging_bytes) {
    std::string out;
    out.reserve(rps.size() * 256u + 128u);
    append_fmt(out, "{\"frame_id\":%llu,\"rp_count\":%zu,\"copies\":%zu,\"staging_mb\":%.2f,\"rps\":[\n",
               static_cast<unsigned long long>(frame_id), rps.size(), copy_count,
               static_cast<double>(staging_bytes) / (1024.0 * 1024.0));
    for (size_t i = 0; i < rps.size(); ++i) {
        const auto& r = rps[i];
        append_fmt(out, "  {\"rp\":%u,\"w\":%u,\"h\":%u,\"cc\":%u,\"dyn\":%d,\"draws\":%u,\"mesh_draws\":%u,\"verts\":%llu,"
                        "\"blend\":%d,\"dwrite\":%d,\"dfmt\":%u,"
                        "\"first_vs\":\"%016llx\",\"first_fs\":\"%016llx\","
                        "\"last_vs\":\"%016llx\",\"last_fs\":\"%016llx\",\"cfmts\":[",
                   r.rp_idx, r.width, r.height, r.color_count, static_cast<int>(r.is_dynamic),
                   r.draw_count, r.mesh_draw_count, static_cast<unsigned long long>(r.vert_count),
                   static_cast<int>(r.any_blend), static_cast<int>(r.any_depth_write), r.depth_fmt,
                   static_cast<unsigned long long>(r.first_vs), static_cast<unsigned long long>(r.first_fs),
                   static_cast<unsigned long long>(r.last_vs), static_cast<unsigned long long>(r.last_fs));
        for (uint32_t c = 0; c < r.color_count && c < SM_REPLAY_TAP_MAX_MRT; ++c)
            append_fmt(out, "%s%u", c ? "," : "", r.color_fmts[c]);
        out.append("],\"cswap\":[");
        for (uint32_t c = 0; c < r.color_count && c < SM_REPLAY_TAP_MAX_MRT; ++c)
            append_fmt(out, "%s%d", c ? "," : "", static_cast<int>(r.color_swapchain[c]));
        out.append("],\"uniq_fs\":[");
        for (size_t u = 0; u < r.uniq_fs.size(); ++u)
            append_fmt(out, "%s\"%016llx\"", u ? "," : "", static_cast<unsigned long long>(r.uniq_fs[u]));
        append_fmt(out, "]}%s\n", (i + 1 < rps.size()) ? "," : "");
    }
    out.append("]}\n");
    return out;
}

bool sm_replay_tap_write_pass_map_json(const std::string& path,
                                       uint64_t frame_id,
                                       const std::vector<SmReplayTapRpLog>& rps,
                                       size_t copy_count,
                                       size_t staging_bytes) {
    return write_text_file(path, sm_replay_tap_format_pass_map_json(frame_id, rps, copy_count, staging_bytes));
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

static void append_json_escaped(std::string& out, const std::string& s) {
    out.push_back('"');
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(static_cast<char>(c)); }
        else if (c < 0x20u) append_fmt(out, "\\u%04x", c);
        else out.push_back(static_cast<char>(c));
    }
    out.push_back('"');
}

std::string sm_replay_tap_format_draws_jsonl(const std::vector<SmReplayTapDrawMeta>& draws,
                                             const SmAssetIndex* opt_assets) {
    std::string out;
    out.reserve(draws.size() * 256u);
    for (const auto& d : draws) {
        const uint64_t sk = sm_replay_tap_stable_instance_key(d);
        append_fmt(out, "{\"id\":%u,\"rp\":%u,\"pipe\":\"%016llx\",\"vs\":\"%016llx\",\"fs\":\"%016llx\","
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
            append_fmt(out, ",\"ib_hash\":\"%016llx\"", static_cast<unsigned long long>(d.ib_slice_hash));
        }
        if (d.asset_id != 0u) {
            append_fmt(out, ",\"asset_id\":%u", d.asset_id);
            if (opt_assets) {
                if (const SmAssetEntry* ae = opt_assets->get(d.asset_id)) {
                    out.append(",\"asset_path\":"); append_json_escaped(out, ae->path);
                    out.append(",\"asset_group\":"); append_json_escaped(out, ae->group);
                }
            }
        }
        out.append("}\n");
    }
    return out;
}

bool sm_replay_tap_write_draws_jsonl(const std::string& path,
                                     const std::vector<SmReplayTapDrawMeta>& draws,
                                     const SmAssetIndex* opt_assets) {
    return write_text_file(path, sm_replay_tap_format_draws_jsonl(draws, opt_assets));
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

bool sm_replay_tap_write_entity_ppm(const std::string& path,
                                    uint32_t width, uint32_t height,
                                    const uint64_t* entity_uids) {
    if (!entity_uids || width == 0u || height == 0u) return false;
    const size_t npix = static_cast<size_t>(width) * height;
    std::vector<uint8_t> rgb(npix * 3u, 0u);
    for (size_t i = 0; i < npix; ++i) {
        const uint64_t uid = entity_uids[i];
        if (uid == 0ull) continue;
        const uint64_t h = mix64_tap(uid);
        rgb[i * 3 + 0] = static_cast<uint8_t>(48u + ((h      ) & 0xBFu));
        rgb[i * 3 + 1] = static_cast<uint8_t>(48u + ((h >>  8) & 0xBFu));
        rgb[i * 3 + 2] = static_cast<uint8_t>(48u + ((h >> 16) & 0xBFu));
    }
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    fprintf(f, "P6\n%u %u\n255\n", width, height);
    fwrite(rgb.data(), 1, rgb.size(), f);
    fclose(f);
    return true;
}

std::string sm_replay_tap_format_gbuf_meta_json(uint64_t frame_id,
                                                int32_t normal_att,
                                                const uint32_t normal_votes[SM_REPLAY_TAP_MAX_MRT],
                                                const uint32_t vel_votes[SM_REPLAY_TAP_MAX_MRT],
                                                uint32_t color_count,
                                                const uint32_t color_fmts[SM_REPLAY_TAP_MAX_MRT],
                                                uint32_t primary_rp,
                                                uint32_t width,
                                                uint32_t height) {
    std::string out;
    out.reserve(256u);
    append_fmt(out, "{\"frame_id\":%llu,", static_cast<unsigned long long>(frame_id));
    if (primary_rp != UINT32_MAX && width > 0u && height > 0u) {
        append_fmt(out, "\"rp_idx\":%u,\"width\":%u,\"height\":%u,", primary_rp, width, height);
    }
    append_fmt(out, "\"normal_att\":%d,\"color_count\":%u,\"color_fmts\":[", normal_att, color_count);
    for (uint32_t i = 0; i < color_count && i < SM_REPLAY_TAP_MAX_MRT; ++i)
        append_fmt(out, "%s%u", i ? "," : "", color_fmts[i]);
    out.append("],\"normal_votes\":[");
    for (uint32_t i = 0; i < SM_REPLAY_TAP_MAX_MRT; ++i)
        append_fmt(out, "%s%u", i ? "," : "", normal_votes[i]);
    out.append("],\"packed_velocity_votes\":[");
    for (uint32_t i = 0; i < SM_REPLAY_TAP_MAX_MRT; ++i)
        append_fmt(out, "%s%u", i ? "," : "", vel_votes[i]);
    out.append("]}\n");
    return out;
}

bool sm_replay_tap_write_gbuf_meta_json(const std::string& path,
                                        uint64_t frame_id,
                                        int32_t normal_att,
                                        const uint32_t normal_votes[SM_REPLAY_TAP_MAX_MRT],
                                        const uint32_t vel_votes[SM_REPLAY_TAP_MAX_MRT],
                                        uint32_t color_count,
                                        const uint32_t color_fmts[SM_REPLAY_TAP_MAX_MRT],
                                        uint32_t primary_rp,
                                        uint32_t width,
                                        uint32_t height) {
    return write_text_file(path, sm_replay_tap_format_gbuf_meta_json(
        frame_id, normal_att, normal_votes, vel_votes, color_count, color_fmts, primary_rp, width, height));
}

namespace {
template <typename LookupDsFn, typename LookupImgFn>
SmReplayTapAssetResolveStats resolve_pixel_assets_impl(
    uint32_t width, uint32_t height,
    const uint32_t* asset_rgba32,
    const uint32_t* draw_ids,
    const std::vector<SmReplayTapDrawMeta>& draws,
    LookupDsFn&& lookup_ds_img,
    LookupImgFn&& lookup_img_info,
    const SmAssetIndex* opt_asset_index,
    std::vector<uint64_t>& out_asset_hashes,
    std::vector<uint8_t>* opt_out_prov_u8,
    std::vector<uint32_t>* opt_out_asset_ids,
    std::vector<uint64_t>* opt_out_img_ids,
    const std::unordered_map<uint64_t, const uint32_t*>* opt_rt_prov_pixels,
    std::vector<uint32_t>* opt_out_group_ids) {
    SmReplayTapAssetResolveStats st{};
    const size_t npix = static_cast<size_t>(width) * height;
    if (!asset_rgba32 || npix == 0u) {
        out_asset_hashes.assign(npix, 0ull);
        if (opt_out_prov_u8) opt_out_prov_u8->assign(npix, static_cast<uint8_t>(SM_ASSET_PROV_NONE));
        if (opt_out_asset_ids) opt_out_asset_ids->assign(npix, 0u);
        if (opt_out_img_ids) opt_out_img_ids->assign(npix, 0ull);
        if (opt_out_group_ids) opt_out_group_ids->assign(npix, 0u);
        return st;
    }
    // Single-pass fill (resize avoids redundant zero-fill before writing every pixel 0..npix-1).
    out_asset_hashes.resize(npix);
    if (opt_out_prov_u8) opt_out_prov_u8->resize(npix);
    if (opt_out_asset_ids) opt_out_asset_ids->resize(npix);
    if (opt_out_img_ids) opt_out_img_ids->resize(npix);
    if (opt_out_group_ids) opt_out_group_ids->resize(npix);

    uint32_t max_did = 0u;
    for (const auto& d : draws) if (d.draw_id > max_did) max_did = d.draw_id;
    std::vector<const SmReplayTapDrawMeta*> draw_lut(max_did + 1u, nullptr);
    std::vector<uint64_t> cand_ds[4];
    bool cand_ds_overflow[4] = {false, false, false, false};
    bool any_7mrt_draws = false;
    for (const auto& d : draws) {
        draw_lut[d.draw_id] = &d;
        if (d.is_7mrt) any_7mrt_draws = true;
    }
    for (const auto& d : draws) {
        if (any_7mrt_draws && !d.is_7mrt) continue;
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint64_t h = d.bound_ds[s];
            if (h == 0ull || cand_ds_overflow[s]) continue;
            auto& v = cand_ds[s];
            if (std::find(v.begin(), v.end(), h) == v.end()) {
                if (v.size() < 32u) v.push_back(h);
                else { v.clear(); cand_ds_overflow[s] = true; }
            }
        }
    }

    auto is_verified_ev = [](uint8_t ev) noexcept -> bool {
        // smrast::common::EvidenceClass:
        // 0=Unsupported, 1=SampledFingerprint, 2=UniqueFingerprintInSnapshot,
        // 3=FullContentDigest, 4=VerifiedNativeReference, 5=Ambiguous
        return ev == 2u || ev == 3u || ev == 4u;
    };

    struct SlotInfo {
        uint64_t img_id = 0ull;
        uint64_t content_hash = 0ull;
        SmAssetLookupTag tag{};
        bool     is_gpu_gen = false;
    };

    auto resolve_slot = [&](const SmReplayTapDrawMeta* dm, uint32_t idx, uint32_t sb) -> SlotInfo {
        SlotInfo s{};
        if ((sb & 0x80000000u) == 0u) return s;
        const uint32_t set_i  = (sb >> 16u) & 0xFFu;
        const uint32_t bind_i = sb & 0xFFFFu;
        if (set_i >= 4u) return s;
        auto lookup_img_in_ds = [&](uint64_t dsid) -> uint64_t {
            if (dsid == 0ull) return 0ull;
            return lookup_ds_img(dsid, bind_i, idx);
        };
        uint64_t resolved_img = 0ull;
        if (dm) {
            resolved_img = lookup_img_in_ds(dm->bound_ds[set_i]);
        } else if (!cand_ds[set_i].empty()) {
            bool all_agree = true;
            for (uint64_t cds : cand_ds[set_i]) {
                const uint64_t img = lookup_img_in_ds(cds);
                if (img == 0ull) { all_agree = false; break; }
                if (resolved_img == 0ull) resolved_img = img;
                else if (resolved_img != img) { all_agree = false; break; }
            }
            if (!all_agree) resolved_img = 0ull;
        }
        if (resolved_img == 0ull) return s;
        s.img_id = resolved_img;
        SmTapImgMetaInfo mi{};
        if (lookup_img_info(s.img_id, mi)) {
            if (mi.asset_tag.hit) {
                s.tag = mi.asset_tag;
            } else if (mi.asset_id != 0u) {
                s.tag.hit = true;
                s.tag.cand_count = 1u;
                s.tag.unique_asset_id = mi.asset_id;
                s.tag.asset_evidence = 2u; // UniqueFingerprintInSnapshot (SMAS01 legacy)
                if (opt_asset_index) {
                    if (const SmAssetEntry* ae = opt_asset_index->get(s.tag.unique_asset_id)) {
                        s.tag.canonical_group_hash = ae->group_hash ? ae->group_hash : mix64_tap(static_cast<uint64_t>(s.tag.unique_asset_id));
                        if (ae->group_hash != 0ull) s.tag.group_evidence = 2u;
                    }
                }
            }
            s.content_hash = mi.content_hash;
            s.is_gpu_gen = mi.is_gpu_gen;
        }
        return s;
    };

    std::unordered_set<uint64_t> uniq_assets;
    std::unordered_set<uint64_t> uniq_imgs;
    uniq_assets.reserve(1024u);
    uniq_imgs.reserve(1024u);

    // Exact 1-entry scanline fast path + 4096-entry direct-mapped memo table (pure deterministic memoization;
    // bypassed whenever per-pixel RT taint provenance is read!).
    struct MemoEntry {
        uint32_t did = SM_REPLAY_TAP_NO_DRAW;
        uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
        uint16_t flags = 0u;
        uint8_t  prov = SM_ASSET_PROV_NONE;
        uint8_t  valid = 0u;
        uint32_t epoch = 0u;
        uint64_t out_h = 0ull;
        uint64_t out_img = 0ull;
        uint32_t out_aid = 0u;
        uint32_t out_gid = 0u;
    };
    constexpr size_t kMemoSize = 4096u;
    constexpr size_t kMemoMask = kMemoSize - 1u;
    thread_local std::vector<MemoEntry> memo(kMemoSize);
    thread_local uint32_t memo_epoch = 0u;
    if (++memo_epoch == 0u) {
        for (auto& e : memo) e.epoch = 0u;
        memo_epoch = 1u;
    }
    MemoEntry last{};
    uint64_t* const out_h_ptr = out_asset_hashes.data();
    uint8_t*  const out_p_ptr = opt_out_prov_u8 ? opt_out_prov_u8->data() : nullptr;
    uint32_t* const out_a_ptr = opt_out_asset_ids ? opt_out_asset_ids->data() : nullptr;
    uint64_t* const out_i_ptr = opt_out_img_ids ? opt_out_img_ids->data() : nullptr;
    uint32_t* const out_g_ptr = opt_out_group_ids ? opt_out_group_ids->data() : nullptr;
    auto add_memo_stats = [&](const MemoEntry& e, uint64_t cnt) {
        const uint16_t fl = e.flags;
        if (fl & (1u << 0u)) st.tex_resolved_px      += cnt;
        if (fl & (1u << 2u)) st.fingerprint_avail_px += cnt;
        if (fl & (1u << 3u)) st.candidate_hit_px     += cnt;
        if (fl & (1u << 4u)) st.unique_candidate_px  += cnt;
        if (fl & (1u << 5u)) st.verified_asset_px    += cnt;
        if (fl & (1u << 6u)) st.verified_group_px    += cnt;
        if (fl & (1u << 8u)) st.unsupported_px       += cnt;
        if (e.prov == SM_ASSET_PROV_SMAS01) {
            st.smas_hit_px += cnt;
            if (fl & (1u << 1u)) st.geom_hit_px += cnt;
        } else if (e.prov == SM_ASSET_PROV_STATIC_HASH) {
            st.static_hash_px += cnt;
        } else if (e.prov == SM_ASSET_PROV_GPU_RT) {
            st.gpu_rt_px += cnt;
        } else if (e.prov == SM_ASSET_PROV_AMBIGUOUS || ((fl >> 7u) & 1u)) {
            st.ambiguous_px += cnt;
        } else {
            st.unaccounted_px += cnt;
        }
    };
    auto emit_memo = [&](size_t pi, const MemoEntry& e) {
        out_h_ptr[pi] = e.out_h;
        if (out_p_ptr) out_p_ptr[pi] = e.prov;
        if (out_a_ptr) out_a_ptr[pi] = e.out_aid;
        if (out_i_ptr) out_i_ptr[pi] = e.out_img;
        if (out_g_ptr) out_g_ptr[pi] = e.out_gid;
        add_memo_stats(e, 1u);
    };
    uint64_t last_run = 0u;
    auto flush_last_run = [&]() {
        if (last_run > 0u) { add_memo_stats(last, last_run); last_run = 0u; }
    };

    for (size_t i = 0; i < npix; ++i) {
        const uint32_t w0 = asset_rgba32[i * 4 + 0];
        const uint32_t w1 = asset_rgba32[i * 4 + 1];
        const uint32_t w2 = asset_rgba32[i * 4 + 2];
        const uint32_t w3 = asset_rgba32[i * 4 + 3];
        if ((w1 | w3) == 0u) {
            out_h_ptr[i] = 0ull;
            if (out_p_ptr) out_p_ptr[i] = static_cast<uint8_t>(SM_ASSET_PROV_NONE);
            if (out_a_ptr) out_a_ptr[i] = 0u;
            if (out_i_ptr) out_i_ptr[i] = 0ull;
            if (out_g_ptr) out_g_ptr[i] = 0u;
            continue;
        }
        st.covered_px++;

        const uint32_t did = draw_ids ? draw_ids[i] : SM_REPLAY_TAP_NO_DRAW;
        if (last.valid && did == last.did && w0 == last.w0 && w1 == last.w1 && w2 == last.w2 && w3 == last.w3) {
            out_h_ptr[i] = last.out_h;
            if (out_p_ptr) out_p_ptr[i] = last.prov;
            if (out_a_ptr) out_a_ptr[i] = last.out_aid;
            if (out_i_ptr) out_i_ptr[i] = last.out_img;
            if (out_g_ptr) out_g_ptr[i] = last.out_gid;
            last_run++;
            continue;
        }
        flush_last_run();
        const uint64_t hk = (static_cast<uint64_t>(did) * 0x9e3779b97f4a7c15ull) ^
                            (static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32)) ^
                            ((static_cast<uint64_t>(w2) | (static_cast<uint64_t>(w3) << 32)) * 0xbf58476d1ce4e5b9ull);
        const size_t mslot = static_cast<size_t>(mix64_tap(hk)) & kMemoMask;
        const MemoEntry& me = memo[mslot];
        if (me.epoch == memo_epoch && me.did == did && me.w0 == w0 && me.w1 == w1 && me.w2 == w2 && me.w3 == w3) {
            last = me;
            out_h_ptr[i] = last.out_h;
            if (out_p_ptr) out_p_ptr[i] = last.prov;
            if (out_a_ptr) out_a_ptr[i] = last.out_aid;
            if (out_i_ptr) out_i_ptr[i] = last.out_img;
            if (out_g_ptr) out_g_ptr[i] = last.out_gid;
            last_run = 1u;
            continue;
        }

        const SmReplayTapDrawMeta* dm = (did != SM_REPLAY_TAP_NO_DRAW && did <= max_did) ? draw_lut[did] : nullptr;
        SlotInfo s0 = resolve_slot(dm, w0, w1);
        SlotInfo s1 = resolve_slot(dm, w2, w3);

        uint64_t final_h = 0ull;
        uint32_t final_aid = 0u;
        uint32_t final_gid = 0u;
        uint64_t final_img = s0.img_id ? s0.img_id : s1.img_id;
        uint8_t  prov = SM_ASSET_PROV_UNACCOUNTED;
        bool     used_rt_prov = false;
        bool     geom_hit = false;
        bool     fp_avail = false;
        bool     cand_hit = false;
        bool     uniq_cand = false;
        bool     ver_asset = false;
        bool     ver_group = false;
        bool     ambig = false;
        bool     unsup = false;

        auto apply_tag = [&](const SmAssetLookupTag& tag, uint64_t fallback_hash, uint64_t img_id) {
            fp_avail = true;
            cand_hit = true;
            final_img = img_id;
            final_gid = tag.canonical_group_id;
            if (tag.cand_count == 1u && tag.unique_asset_id != 0u) {
                uniq_cand = true;
                final_aid = tag.unique_asset_id;
                final_h = tag.canonical_group_hash ? tag.canonical_group_hash
                        : (fallback_hash ? fallback_hash : mix64_tap(static_cast<uint64_t>(tag.unique_asset_id)));
                ver_asset = is_verified_ev(tag.asset_evidence);
                ver_group = (tag.canonical_group_id != 0u && is_verified_ev(tag.group_evidence));
                prov = SM_ASSET_PROV_SMAS01;
            } else {
                // Multi-candidate match (N11): NEVER promote to unique asset or verified_asset!
                // If all candidates share ONE verified canonical_group_id, emit true group_id & verified_group!
                ambig = true;
                final_aid = 0u;
                final_h = tag.canonical_group_hash ? tag.canonical_group_hash : 0ull;
                ver_group = (tag.canonical_group_id != 0u && is_verified_ev(tag.group_evidence));
                prov = SM_ASSET_PROV_AMBIGUOUS;
            }
        };

        // 1. Exact Draw-Level Geometry SMAS match (Mesh IB topology -> LODSelector -> Part Entity)
        if (dm && (dm->asset_cand_count > 0u || dm->asset_id != 0u)) {
            SmAssetLookupTag dtag{};
            dtag.hit = true;
            dtag.cand_count = dm->asset_cand_count ? dm->asset_cand_count : 1u;
            dtag.unique_asset_id = (dtag.cand_count == 1u) ? dm->asset_id : 0u;
            dtag.canonical_group_id = dm->canonical_group_id;
            dtag.canonical_group_hash = dm->asset_group_hash;
            dtag.asset_evidence = (dtag.cand_count == 1u)
                ? (dm->asset_cand_count ? dm->asset_evidence : 2u)
                : 5u;
            dtag.group_evidence = dm->asset_cand_count ? dm->group_evidence : (dm->canonical_group_id ? 2u : 0u);
            if (dtag.canonical_group_hash == 0ull && dtag.unique_asset_id != 0u && opt_asset_index) {
                if (const SmAssetEntry* ae = opt_asset_index->get(dtag.unique_asset_id)) {
                    dtag.canonical_group_hash = ae->group_hash ? ae->group_hash : mix64_tap(static_cast<uint64_t>(dtag.unique_asset_id));
                }
            }
            if (dtag.unique_asset_id != 0u || dtag.canonical_group_id != 0u || dtag.cand_count > 1u) {
                apply_tag(dtag, dm->ib_slice_hash, s0.img_id ? s0.img_id : s1.img_id);
                geom_hit = (prov == SM_ASSET_PROV_SMAS01);
            }
        }

        // 2..6. Pixel-Level Texture SMAS match -> Static Hash -> RT Taint Inheritance -> GPU RT -> Unaccounted
        if (!cand_hit) {
            if (s0.tag.hit) {
                apply_tag(s0.tag, s0.content_hash, s0.img_id);
            } else if (s1.tag.hit) {
                apply_tag(s1.tag, s1.content_hash, s1.img_id);
            } else if (s0.content_hash != 0ull) {
                fp_avail = true;
                final_h = s0.content_hash; final_img = s0.img_id;
                prov = SM_ASSET_PROV_STATIC_HASH;
            } else if (s1.content_hash != 0ull) {
                fp_avail = true;
                final_h = s1.content_hash; final_img = s1.img_id;
                prov = SM_ASSET_PROV_STATIC_HASH;
            } else if (s0.is_gpu_gen || s1.is_gpu_gen) {
                final_img = s0.is_gpu_gen ? s0.img_id : s1.img_id;
                prov = SM_ASSET_PROV_GPU_RT;
                if (opt_rt_prov_pixels && opt_asset_index) {
                    const uint64_t cands[2] = {s0.is_gpu_gen ? s0.img_id : 0ull, s1.is_gpu_gen ? s1.img_id : 0ull};
                    for (uint64_t rt_img : cands) {
                        if (!rt_img) continue;
                        auto rtit = opt_rt_prov_pixels->find(rt_img);
                        if (rtit != opt_rt_prov_pixels->end() && rtit->second != nullptr) {
                            used_rt_prov = true;
                            const uint32_t inh_aid = rtit->second[i];
                            if (inh_aid == SM_TAINT_MULTIPLE_SENTINEL) {
                                final_h = 0ull;
                                final_aid = 0u;
                                final_gid = 0u;
                                final_img = rt_img;
                                ambig = true;
                                prov = SM_ASSET_PROV_AMBIGUOUS;
                                break;
                            }
                            if (inh_aid != 0u) {
                                if (const SmAssetEntry* ae = opt_asset_index->get(inh_aid)) {
                                    if (ae->group_hash != 0ull) {
                                        final_h = ae->group_hash;
                                        final_aid = inh_aid;
                                        final_img = rt_img;
                                        fp_avail = true;
                                        cand_hit = true;
                                        uniq_cand = true;
                                        ver_asset = true;
                                        prov = SM_ASSET_PROV_SMAS01;
                                        st.rt_inherited_px++;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        const bool tex_ok = (s0.img_id != 0ull || s1.img_id != 0ull);
        MemoEntry cur{};
        cur.did = did; cur.w0 = w0; cur.w1 = w1; cur.w2 = w2; cur.w3 = w3;
        cur.flags = static_cast<uint16_t>(
            (tex_ok ? (1u << 0u) : 0u) |
            (geom_hit ? (1u << 1u) : 0u) |
            (fp_avail ? (1u << 2u) : 0u) |
            (cand_hit ? (1u << 3u) : 0u) |
            (uniq_cand ? (1u << 4u) : 0u) |
            (ver_asset ? (1u << 5u) : 0u) |
            (ver_group ? (1u << 6u) : 0u) |
            (ambig ? (1u << 7u) : 0u) |
            (unsup ? (1u << 8u) : 0u));
        cur.prov = prov;
        cur.valid = used_rt_prov ? 0u : 1u;
        cur.out_h = final_h;
        cur.out_img = final_img;
        cur.out_aid = final_aid;
        cur.out_gid = final_gid;
        if (!used_rt_prov) {
            cur.epoch = memo_epoch; memo[mslot] = cur;
            last = cur;
        } else {
            last.valid = 0u;
        }
        if (s0.img_id) uniq_imgs.insert(s0.img_id);
        if (s1.img_id) uniq_imgs.insert(s1.img_id);
        if (final_h) uniq_assets.insert(final_h);
        emit_memo(i, cur);
    }

    flush_last_run();
    st.unique_assets = uniq_assets.size();
    st.unique_imgs = uniq_imgs.size();
    return st;
}
} // namespace

SmReplayTapAssetResolveStats sm_replay_tap_resolve_pixel_assets_cb(
    uint32_t width, uint32_t height,
    const uint32_t* asset_rgba32,
    const uint32_t* draw_ids,
    const std::vector<SmReplayTapDrawMeta>& draws,
    SmTapLookupDsImgFn lookup_ds_img,
    SmTapLookupImgInfoFn lookup_img_info,
    void* lookup_ctx,
    const SmAssetIndex* opt_asset_index,
    std::vector<uint64_t>& out_asset_hashes,
    std::vector<uint8_t>* opt_out_prov_u8,
    std::vector<uint32_t>* opt_out_asset_ids,
    std::vector<uint64_t>* opt_out_img_ids,
    const std::unordered_map<uint64_t, const uint32_t*>* opt_rt_prov_pixels,
    std::vector<uint32_t>* opt_out_group_ids) {
    return resolve_pixel_assets_impl(
        width, height, asset_rgba32, draw_ids, draws,
        [&](uint64_t dsid, uint32_t b, uint32_t idx) -> uint64_t { return lookup_ds_img(lookup_ctx, dsid, b, idx); },
        [&](uint64_t img_id, SmTapImgMetaInfo& out) -> bool { return lookup_img_info(lookup_ctx, img_id, out); },
        opt_asset_index, out_asset_hashes, opt_out_prov_u8, opt_out_asset_ids, opt_out_img_ids,
        opt_rt_prov_pixels, opt_out_group_ids);
}

SmReplayTapAssetResolveStats sm_replay_tap_resolve_pixel_assets(
    uint32_t width, uint32_t height,
    const uint32_t* asset_rgba32,
    const uint32_t* draw_ids,
    const std::vector<SmReplayTapDrawMeta>& draws,
    const SmDsImgViewMap& ds_img_views,
    const std::unordered_map<uint64_t, uint64_t>& view_to_img,
    const std::unordered_map<uint64_t, uint64_t>& img_content_hash,
    const std::unordered_map<uint64_t, uint32_t>& img_asset_id,
    const std::unordered_set<uint64_t>& img_is_gpu_gen,
    const SmAssetIndex* opt_asset_index,
    std::vector<uint64_t>& out_asset_hashes,
    std::vector<uint8_t>* opt_out_prov_u8,
    std::vector<uint32_t>* opt_out_asset_ids,
    std::vector<uint64_t>* opt_out_img_ids,
    const std::unordered_map<uint64_t, const uint32_t*>* opt_rt_prov_pixels,
    const SmDsImgViewMap* opt_frame_ds_snaps,
    const std::unordered_map<uint64_t, SmAssetLookupTag>* opt_img_asset_tag,
    std::vector<uint32_t>* opt_out_group_ids) {
    auto l_ds = [&](uint64_t dsid, uint32_t bind_i, uint32_t idx) -> uint64_t {
        const SmDsImgViewMap& src_map = ((dsid & 0x8000000000000000ull) != 0ull && opt_frame_ds_snaps)
            ? *opt_frame_ds_snaps : ds_img_views;
        auto dsit = src_map.find(dsid);
        if (dsit == src_map.end()) return 0ull;
        auto bit = dsit->second.find(bind_i);
        if (bit == dsit->second.end() || idx >= bit->second.size()) return 0ull;
        const uint64_t vid = bit->second[idx];
        if (vid == 0ull) return 0ull;
        auto vit = view_to_img.find(vid);
        return (vit != view_to_img.end()) ? vit->second : 0ull;
    };
    auto l_img = [&](uint64_t img_id, SmTapImgMetaInfo& out) -> bool {
        if (opt_img_asset_tag) {
            auto tit = opt_img_asset_tag->find(img_id);
            if (tit != opt_img_asset_tag->end() && tit->second.hit) out.asset_tag = tit->second;
        }
        if (!out.asset_tag.hit) {
            auto ait = img_asset_id.find(img_id);
            if (ait != img_asset_id.end()) out.asset_id = ait->second;
        }
        auto hit = img_content_hash.find(img_id);
        if (hit != img_content_hash.end()) out.content_hash = hit->second;
        out.is_gpu_gen = (img_is_gpu_gen.count(img_id) != 0u);
        return true;
    };
    return resolve_pixel_assets_impl(
        width, height, asset_rgba32, draw_ids, draws, l_ds, l_img,
        opt_asset_index, out_asset_hashes, opt_out_prov_u8, opt_out_asset_ids, opt_out_img_ids,
        opt_rt_prov_pixels, opt_out_group_ids);
}

bool sm_replay_tap_write_asset_prov_ppm(const std::string& path,
                                        uint32_t width, uint32_t height,
                                        const uint8_t* prov_u8) {
    if (!prov_u8 || width == 0u || height == 0u) return false;
    const size_t npix = static_cast<size_t>(width) * height;
    std::vector<uint8_t> rgb(npix * 3u, 0u);
    for (size_t i = 0; i < npix; ++i) {
        switch (prov_u8[i]) {
            case SM_ASSET_PROV_SMAS01:      rgb[i*3+0] =  40u; rgb[i*3+1] = 210u; rgb[i*3+2] =  80u; break; // Green: exact .forge/SMAS01 match
            case SM_ASSET_PROV_STATIC_HASH: rgb[i*3+0] =  50u; rgb[i*3+1] = 130u; rgb[i*3+2] = 240u; break; // Blue: exact CopyBufToImg static hash
            case SM_ASSET_PROV_GPU_RT:      rgb[i*3+0] = 245u; rgb[i*3+1] = 200u; rgb[i*3+2] =  30u; break; // Yellow: GPU-generated RT/StorageImage
            case SM_ASSET_PROV_UNACCOUNTED: rgb[i*3+0] = 255u; rgb[i*3+1] =  20u; rgb[i*3+2] =  20u; break; // Red: fail-closed unaccounted!
            case SM_ASSET_PROV_AMBIGUOUS:   rgb[i*3+0] = 255u; rgb[i*3+1] = 128u; rgb[i*3+2] =  20u; break; // Orange: ProvenanceState::Multiple conflict
            default: break; // Black: sky/no geometry
        }
    }
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    fprintf(f, "P6\n%u %u\n255\n", width, height);
    fwrite(rgb.data(), 1, rgb.size(), f);
    fclose(f);
    return true;
}

bool sm_replay_tap_preview_format_supported(uint32_t vk_format, uint32_t att_idx) noexcept {
    if (att_idx == SM_REPLAY_TAP_ATT_MASK || att_idx == SM_REPLAY_TAP_ATT_DRAWID || att_idx == SM_REPLAY_TAP_ATT_DEPTH) {
        return true;
    }
    return vk_format == kFmtR8G8B8A8Unorm || vk_format == kFmtR8G8B8A8Srgb ||
           vk_format == kFmtB8G8R8A8Unorm || vk_format == kFmtB8G8R8A8Srgb ||
           vk_format == kFmtA2B10G10R10Unorm || vk_format == kFmtB10G11R11Ufloat ||
           vk_format == kFmtR16G16B16A16Sfloat || vk_format == kFmtR16G16Sfloat ||
           vk_format == kFmtR32Sfloat;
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
    } else if (att_idx == SM_REPLAY_TAP_ATT_DEPTH &&
               ((vk_format == kFmtD16Unorm && bytes >= npix * 2u) || bytes >= npix * 4u)) {
        const bool is_d24 = (vk_format == kFmtD24UnormS8Uint || vk_format == kFmtX8D24Unorm);
        const bool is_d16 = (vk_format == kFmtD16Unorm);
        const float* zf = reinterpret_cast<const float*>(data);
        const uint32_t* zu = reinterpret_cast<const uint32_t*>(data);
        const uint16_t* z16 = reinterpret_cast<const uint16_t*>(data);
        for (size_t i = 0; i < npix; ++i) {
            float v = is_d24 ? (static_cast<float>(zu[i] & 0x00FFFFFFu) / 16777215.0f)
                    : is_d16 ? (static_cast<float>(z16[i]) / 65535.0f)
                             : zf[i];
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
