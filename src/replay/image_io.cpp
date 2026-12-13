#include "smrast/replay/image_io.h"
#include "smrast/common/checked_math.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace smrast::replay {

bool write_ppm(const std::string& path, uint32_t w, uint32_t h, const uint8_t* rgba, VkFormat fmt) {
    if (!rgba || w == 0u || h == 0u) return false;
    uint64_t row_bytes_u64 = 0, total_rgba = 0;
    if (!smrast::common::checked_mul_u64(w, 3ull, row_bytes_u64)) return false;
    if (!smrast::common::checked_mul_u64(static_cast<uint64_t>(w) * 4ull, h, total_rgba)) return false;
    (void)total_rgba;

    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    fprintf(f, "P6\n%u %u\n255\n", w, h);
    const bool is_bgra = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB);
    const bool is_10bit = (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
    const bool is_10bit_bgr = (fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
    std::vector<uint8_t> row(static_cast<size_t>(row_bytes_u64));
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* s = rgba + static_cast<size_t>(y) * static_cast<size_t>(w) * 4u;
        for (uint32_t x = 0; x < w; ++x) {
            if (is_10bit) {
                uint32_t p = 0;
                std::memcpy(&p, s + static_cast<size_t>(x) * 4u, 4u);
                const uint8_t c0 = static_cast<uint8_t>(((p >> 0u) & 1023u) * 255u / 1023u);
                const uint8_t c1 = static_cast<uint8_t>(((p >> 10u) & 1023u) * 255u / 1023u);
                const uint8_t c2 = static_cast<uint8_t>(((p >> 20u) & 1023u) * 255u / 1023u);
                row[static_cast<size_t>(x) * 3u + 0u] = is_10bit_bgr ? c2 : c0;
                row[static_cast<size_t>(x) * 3u + 1u] = c1;
                row[static_cast<size_t>(x) * 3u + 2u] = is_10bit_bgr ? c0 : c2;
            } else if (is_bgra) {
                row[static_cast<size_t>(x) * 3u + 0u] = s[static_cast<size_t>(x) * 4u + 2u];
                row[static_cast<size_t>(x) * 3u + 1u] = s[static_cast<size_t>(x) * 4u + 1u];
                row[static_cast<size_t>(x) * 3u + 2u] = s[static_cast<size_t>(x) * 4u + 0u];
            } else {
                row[static_cast<size_t>(x) * 3u + 0u] = s[static_cast<size_t>(x) * 4u + 0u];
                row[static_cast<size_t>(x) * 3u + 1u] = s[static_cast<size_t>(x) * 4u + 1u];
                row[static_cast<size_t>(x) * 3u + 2u] = s[static_cast<size_t>(x) * 4u + 2u];
            }
        }
        if (fwrite(row.data(), 1, row.size(), f) != row.size()) {
            fclose(f);
            return false;
        }
    }
    fclose(f);
    return true;
}

} // namespace smrast::replay
