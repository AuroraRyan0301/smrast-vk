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
