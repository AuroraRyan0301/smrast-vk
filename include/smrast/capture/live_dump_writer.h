#pragma once

#include <vulkan/vulkan.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace smrast::capture {

inline uint8_t live_f16_to_u8(uint16_t h) noexcept {
    uint32_t sign = (h >> 15) & 1u;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    float f = 0.0f;
    if (exp == 0u) {
        f = std::ldexp((float)mant, -24);
    } else if (exp == 31u) {
        f = (mant == 0u) ? (sign ? 0.0f : 1.0f) : 0.0f;
    } else {
        f = std::ldexp((float)(mant | 0x400u), (int)exp - 25);
    }
    if (sign) f = -f;
    float v = std::max(0.0f, std::min(1.0f, f));
    return (uint8_t)std::lround(v * 255.0f);
}

inline void convert_live_pixels_to_rgb24(const uint8_t* src, uint32_t w, uint32_t h,
                                         VkFormat fmt, std::vector<uint8_t>& rgb_scratch) {
    const size_t n = (size_t)w * (size_t)h;
    rgb_scratch.resize(n * 3u);
    uint8_t* dst = rgb_scratch.data();
    const bool is_bgra = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB);
    if (fmt == VK_FORMAT_R16G16B16A16_SFLOAT) {
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) {
            dst[i * 3u + 0u] = live_f16_to_u8(sp[i * 4u + 0u]);
            dst[i * 3u + 1u] = live_f16_to_u8(sp[i * 4u + 1u]);
            dst[i * 3u + 2u] = live_f16_to_u8(sp[i * 4u + 2u]);
        }
    } else if (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
        const uint32_t* sp = reinterpret_cast<const uint32_t*>(src);
        for (size_t i = 0; i < n; ++i) {
            uint32_t v = sp[i];
            dst[i * 3u + 0u] = (uint8_t)(((v >> 0u) & 0x3FFu) >> 2u);
            dst[i * 3u + 1u] = (uint8_t)(((v >> 10u) & 0x3FFu) >> 2u);
            dst[i * 3u + 2u] = (uint8_t)(((v >> 20u) & 0x3FFu) >> 2u);
        }
    } else if (is_bgra) {
        for (size_t i = 0; i < n; ++i) {
            dst[i * 3u + 0u] = src[i * 4u + 2u];
            dst[i * 3u + 1u] = src[i * 4u + 1u];
            dst[i * 3u + 2u] = src[i * 4u + 0u];
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            dst[i * 3u + 0u] = src[i * 4u + 0u];
            dst[i * 3u + 1u] = src[i * 4u + 1u];
            dst[i * 3u + 2u] = src[i * 4u + 2u];
        }
    }
}

inline bool write_live_ppm_atomic(const std::string& path, uint32_t w, uint32_t h,
                                  const uint8_t* rgb24) {
    if (path.empty() || w == 0u || h == 0u || !rgb24) return false;
    std::string tmp_path = path + ".tmp";
    FILE* f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) return false;
    char hdr[64];
    int hlen = std::snprintf(hdr, sizeof(hdr), "P6\n%u %u\n255\n", w, h);
    const size_t bytes = (size_t)w * (size_t)h * 3u;
    bool ok = (hlen > 0 &&
               std::fwrite(hdr, 1u, (size_t)hlen, f) == (size_t)hlen &&
               std::fwrite(rgb24, 1u, bytes, f) == bytes);
    if (std::fclose(f) != 0) ok = false;
    if (!ok) {
        std::remove(tmp_path.c_str());
        return false;
    }
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    return true;
}

// =============================================================================
// Hardware Z-Buffer Readback Format ("SMZ1") + Nearest-Stride Downsampler
// =============================================================================
static constexpr uint32_t kSmzMaxWidth  = 518u;
static constexpr uint32_t kSmzMaxHeight = 294u;

struct SmzHeader {
    char     magic[4];    // {'S','M','Z','1'}
    uint32_t width;       // downsampled output width (<= 518), or 0 if no depth buffer
    uint32_t height;      // downsampled output height (<= 294), or 0 if no depth buffer
    uint32_t src_width;   // original hardware depth image width
    uint32_t src_height;  // original hardware depth image height
    uint32_t vk_format;   // VkFormat
    uint32_t flags;       // bit 0: is_reversed_z (has_clear ? clear_z < 0.5f : true), bit 1: has_clear
    float    clear_z;     // hardware depth clear value
};
static_assert(sizeof(SmzHeader) == 32, "SmzHeader must be 32 bytes");

inline uint32_t make_smz_flags(bool has_clear, float clear_z) noexcept {
    const bool is_reversed_z = has_clear ? (clear_z < 0.5f) : true;
    return (is_reversed_z ? 1u : 0u) | (has_clear ? 2u : 0u);
}

inline uint32_t depth_format_bytes_per_pixel(VkFormat fmt) noexcept {
    switch (fmt) {
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_D16_UNORM_S8_UINT:
            return 2u;
        case VK_FORMAT_X8_D24_UNORM_PACK32:
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_D32_SFLOAT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return 4u;
        default:
            return 0u;
    }
}

inline float decode_depth_pixel_f32(const uint8_t* src, size_t idx, VkFormat fmt) noexcept {
    switch (fmt) {
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_D16_UNORM_S8_UINT: {
            uint16_t v = 0u;
            std::memcpy(&v, src + idx * 2u, sizeof(v));
            return static_cast<float>(v) / 65535.0f;
        }
        case VK_FORMAT_X8_D24_UNORM_PACK32:
        case VK_FORMAT_D24_UNORM_S8_UINT: {
            uint32_t v = 0u;
            std::memcpy(&v, src + idx * 4u, sizeof(v));
            return static_cast<float>(v & 0x00FFFFFFu) / 16777215.0f;
        }
        case VK_FORMAT_D32_SFLOAT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT: {
            float v = 0.0f;
            std::memcpy(&v, src + idx * 4u, sizeof(v));
            return v;
        }
        default:
            return 0.0f;
    }
}

// Convert hardware depth pixels copied with VK_IMAGE_ASPECT_DEPTH_BIT into f32 NDC depth.
// When src_w > 518 || src_h > 294, downsamples to 518x294 using exact center-pixel nearest
// sampling (NEVER bilinear — zero ghost walls at depth discontinuities).
inline void convert_depth_to_f32_nearest(const uint8_t* src, uint32_t src_w, uint32_t src_h,
                                         VkFormat fmt, std::vector<float>& out_pixels,
                                         uint32_t& out_w, uint32_t& out_h) {
    if (!src || src_w == 0u || src_h == 0u || depth_format_bytes_per_pixel(fmt) == 0u) {
        out_w = 0u;
        out_h = 0u;
        out_pixels.clear();
        return;
    }
    const bool need_ds = (src_w > kSmzMaxWidth || src_h > kSmzMaxHeight);
    out_w = need_ds ? kSmzMaxWidth : src_w;
    out_h = need_ds ? kSmzMaxHeight : src_h;
    out_pixels.resize(static_cast<size_t>(out_w) * static_cast<size_t>(out_h));
    float* dst = out_pixels.data();
    for (uint32_t y = 0u; y < out_h; ++y) {
        const uint32_t sy = need_ds
            ? std::min<uint32_t>(src_h - 1u, static_cast<uint32_t>((static_cast<uint64_t>(y) * src_h + (src_h / 2u)) / out_h))
            : y;
        const size_t row_off = static_cast<size_t>(sy) * static_cast<size_t>(src_w);
        const size_t dst_off = static_cast<size_t>(y) * static_cast<size_t>(out_w);
        for (uint32_t x = 0u; x < out_w; ++x) {
            const uint32_t sx = need_ds
                ? std::min<uint32_t>(src_w - 1u, static_cast<uint32_t>((static_cast<uint64_t>(x) * src_w + (src_w / 2u)) / out_w))
                : x;
            dst[dst_off + x] = decode_depth_pixel_f32(src, row_off + sx, fmt);
        }
    }
}

inline bool write_live_smz_atomic(const std::string& path, const SmzHeader& hdr, const float* pixels) {
    if (path.empty()) return false;
    const size_t n = static_cast<size_t>(hdr.width) * static_cast<size_t>(hdr.height);
    if (n > 0u && !pixels) return false;
    std::string tmp_path = path + ".tmp";
    FILE* f = std::fopen(tmp_path.c_str(), "wb");
    if (!f) return false;
    bool ok = (std::fwrite(&hdr, sizeof(SmzHeader), 1u, f) == 1u);
    if (ok && n > 0u && pixels != nullptr) {
        ok = (std::fwrite(pixels, sizeof(float), n, f) == n);
    }
    if (std::fclose(f) != 0) ok = false;
    if (!ok) {
        std::remove(tmp_path.c_str());
        return false;
    }
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        return false;
    }
    return true;
}

static constexpr uint32_t kLiveDumpSlotCount = 4u;

struct LiveDumpSlotBookkeeping {
    bool in_flight = false;
    bool poisoned = false;
};

// Pick the next non-poisoned slot in [0, kLiveDumpSlotCount) starting from cursor.
// Returns false if every slot has been poisoned (caller fails closed without UAF).
inline bool pick_live_dump_slot(const LiveDumpSlotBookkeeping slots[kLiveDumpSlotCount],
                                uint32_t cursor, uint32_t& out_slot) noexcept {
    for (uint32_t i = 0u; i < kLiveDumpSlotCount; ++i) {
        const uint32_t cand = (cursor + i) % kLiveDumpSlotCount;
        if (!slots[cand].poisoned) {
            out_slot = cand;
            return true;
        }
    }
    return false;
}

// Update slot state after WaitForFences completes: only VK_SUCCESS releases the slot;
// timeout/device-lost poisons it permanently so GPU-active cb/buf/fence are never reused.
inline void finish_live_dump_slot_wait(LiveDumpSlotBookkeeping& sl, VkResult wait_res) noexcept {
    if (wait_res == VK_SUCCESS) {
        sl.in_flight = false;
    } else {
        sl.poisoned = true;
    }
}

inline bool live_dump_ring_drained(const LiveDumpSlotBookkeeping slots[kLiveDumpSlotCount],
                                   bool queue_empty) noexcept {
    if (!queue_empty) return false;
    for (uint32_t i = 0u; i < kLiveDumpSlotCount; ++i) {
        if (slots[i].in_flight && !slots[i].poisoned) return false;
    }
    return true;
}

} // namespace smrast::capture
