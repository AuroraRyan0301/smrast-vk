#pragma once
// Unified HW Vulkan + SW SmRast Frame Driver & Conformance Contract (Section 5.4).
// Both hardware Vulkan ICDs (NVIDIA/AMD/Intel) and software compute rasterizer
// (libvulkan_smrast.so) emit identical FrozenFrame bundles through TapOutputPipeline
// and are validated against the same layered conformance gates.

#include "smrast/tap/visibility_provider.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <queue>
#include <string>
#include <utility>
#include <vector>

namespace smrast::replay {

struct BackendFingerprint {
    std::string backend_kind;      // "hw_vulkan" | "sw_smrast"
    std::string icd_path;
    std::string device_name;
    std::string device_uuid_hex;
    uint32_t vendor_id = 0u;
    uint32_t device_id = 0u;
    uint32_t driver_version = 0u;
    uint32_t api_version = 0u;
    uint32_t gpu_index = 0u;
};

struct FrozenFrame {
    uint64_t frame_id = 0u;
    uint32_t width = 0u;
    uint32_t height = 0u;
    BackendFingerprint backend{};
    uint64_t completion_ticket = 0u;
    bool complete = false;

    std::vector<uint8_t>  rgb_rgba8;          // width * height * 4 (RGBA8)
    std::vector<float>    depth_f32;          // width * height (D32_SFLOAT)
    std::vector<uint32_t> draw_id_u32;        // width * height
    std::vector<uint64_t> asset_id_u64;       // width * height
    std::vector<uint32_t> group_id_u32;       // width * height
    std::vector<uint8_t>  provenance_u8;      // width * height
};

inline constexpr uint32_t kFrozenFrameNoDraw = 0xFFFFFFFFu; // Canonical background sentinel (draw_id=0 is VALID!)

struct ConformanceThresholds {
    double min_rgb_psnr_db = 50.0;
    uint32_t max_rgb_p99_abs_err = 1u;
    uint32_t max_rgb_abs_err = 2u;
    uint32_t max_depth_interior_ulp = 2u;
    uint32_t max_depth_edge_ulp = 4u;
    float max_depth_near_zero_abs = 1e-5f;
    uint64_t max_depth_connected_anom_px = 0u;
    bool require_nonempty_fg = true;
    bool require_exact_id_parity = true;
    bool require_depth_plane = true;
    bool require_draw_id_plane = true;
};

struct ConformanceReport {
    bool passed = false;
    bool incomplete = false;
    std::string failure_reason;
    double rgb_psnr_db = 0.0;
    uint32_t rgb_p99_abs_err = 0u;
    uint32_t rgb_max_abs_err = 0u;
    uint32_t depth_max_ulp = 0u;
    uint32_t depth_interior_max_ulp = 0u;
    uint32_t depth_edge_max_ulp = 0u;
    float depth_near_zero_max_abs = 0.0f;
    uint64_t depth_nan_inf_count = 0u;
    uint64_t depth_max_connected_anom_px = 0u;
    uint64_t fg_pixels_hw = 0u;
    uint64_t fg_pixels_sw = 0u;
    double coverage_xor_ratio = 0.0;
    uint64_t draw_id_mismatches = 0u;
    uint64_t asset_id_mismatches = 0u;
    uint64_t group_id_mismatches = 0u;
};

inline uint32_t float_ulp_diff(float a, float b) noexcept {
    if (std::isnan(a) || std::isnan(b)) return 0xFFFFFFFFu;
    if (a == b) return 0u; // treats +0.0f == -0.0f
    int32_t ia = 0, ib = 0;
    std::memcpy(&ia, &a, 4u);
    std::memcpy(&ib, &b, 4u);
    if (ia < 0) ia = static_cast<int32_t>(0x80000000u - static_cast<uint32_t>(ia));
    if (ib < 0) ib = static_cast<int32_t>(0x80000000u - static_cast<uint32_t>(ib));
    int64_t d = static_cast<int64_t>(ia) - static_cast<int64_t>(ib);
    return static_cast<uint32_t>(d < 0 ? -d : d);
}

inline ConformanceReport evaluate_hw_vs_sw_conformance(const FrozenFrame& hw,
                                                       const FrozenFrame& sw,
                                                       const ConformanceThresholds& th = {}) {
    ConformanceReport r{};
    if (!hw.complete || !sw.complete || hw.width == 0u || hw.height == 0u ||
        hw.width != sw.width || hw.height != sw.height) {
        r.incomplete = true;
        r.failure_reason = "incomplete_or_dimension_mismatch";
        return r;
    }
    if (hw.frame_id != sw.frame_id) {
        r.incomplete = true;
        r.failure_reason = "frame_id_mismatch";
        return r;
    }
    const size_t npix = static_cast<size_t>(hw.width) * static_cast<size_t>(hw.height);
    if (hw.rgb_rgba8.size() != npix * 4u || sw.rgb_rgba8.size() != npix * 4u) {
        r.incomplete = true;
        r.failure_reason = "missing_rgb_plane";
        return r;
    }
    if (th.require_depth_plane && (hw.depth_f32.size() != npix || sw.depth_f32.size() != npix)) {
        r.incomplete = true;
        r.failure_reason = "missing_depth_plane";
        return r;
    }
    if (th.require_draw_id_plane && (hw.draw_id_u32.size() != npix || sw.draw_id_u32.size() != npix)) {
        r.incomplete = true;
        r.failure_reason = "missing_draw_id_plane";
        return r;
    }
    // 1. RGB 8-bit error histogram (R, G, B channels)
    uint64_t hist[256]{};
    double sse = 0.0;
    for (size_t i = 0; i < npix; ++i) {
        for (size_t c = 0; c < 3u; ++c) {
            int d = static_cast<int>(hw.rgb_rgba8[i * 4u + c]) - static_cast<int>(sw.rgb_rgba8[i * 4u + c]);
            uint32_t ad = static_cast<uint32_t>(d < 0 ? -d : d);
            hist[ad < 256u ? ad : 255u]++;
            if (ad > r.rgb_max_abs_err) r.rgb_max_abs_err = ad;
            sse += static_cast<double>(d) * static_cast<double>(d);
        }
    }
    const uint64_t total_ch = static_cast<uint64_t>(npix) * 3u;
    const double mse = sse / static_cast<double>(total_ch);
    r.rgb_psnr_db = (mse == 0.0) ? 99.0 : (10.0 * std::log10((255.0 * 255.0) / mse));
    uint64_t acc = 0u;
    const uint64_t p99_target = (total_ch * 99u + 99u) / 100u;
    for (uint32_t v = 0; v < 256u; ++v) {
        acc += hist[v];
        if (acc >= p99_target) { r.rgb_p99_abs_err = v; break; }
    }

    // 2. Depth D32_SFLOAT ULP diff (interior vs edge + near-zero abs + largest connected anomaly block)
    if (!hw.depth_f32.empty() || !sw.depth_f32.empty()) {
        if (hw.depth_f32.size() != npix || sw.depth_f32.size() != npix) {
            r.incomplete = true;
            r.failure_reason = "missing_depth_plane";
            return r;
        }
        const uint32_t w = hw.width;
        const uint32_t h = hw.height;
        const bool has_draw = (hw.draw_id_u32.size() == npix && sw.draw_id_u32.size() == npix);
        std::vector<uint8_t> anom(npix, 0u);
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                const size_t i = static_cast<size_t>(y) * w + x;
                const float hz = hw.depth_f32[i];
                const float sz = sw.depth_f32[i];
                if (!std::isfinite(hz) || !std::isfinite(sz)) {
                    r.depth_nan_inf_count++;
                    anom[i] = 1u;
                    continue;
                }
                const float az = std::min(std::fabs(hz), std::fabs(sz));
                if (az < 1e-3f) {
                    const float ae = std::fabs(hz - sz);
                    if (ae > r.depth_near_zero_max_abs) r.depth_near_zero_max_abs = ae;
                }
                bool is_edge = false;
                if (has_draw) {
                    const uint32_t d0 = hw.draw_id_u32[i];
                    if (sw.draw_id_u32[i] != d0) {
                        is_edge = true;
                    } else if (x > 0 && hw.draw_id_u32[i - 1] != d0) {
                        is_edge = true;
                    } else if (x + 1 < w && hw.draw_id_u32[i + 1] != d0) {
                        is_edge = true;
                    } else if (y > 0 && hw.draw_id_u32[i - w] != d0) {
                        is_edge = true;
                    } else if (y + 1 < h && hw.draw_id_u32[i + w] != d0) {
                        is_edge = true;
                    }
                }
                const uint32_t u = float_ulp_diff(hz, sz);
                if (u > r.depth_max_ulp) r.depth_max_ulp = u;
                if (is_edge) {
                    if (u > r.depth_edge_max_ulp) r.depth_edge_max_ulp = u;
                    if (u > th.max_depth_edge_ulp) anom[i] = 1u;
                } else {
                    if (u > r.depth_interior_max_ulp) r.depth_interior_max_ulp = u;
                    if (u > th.max_depth_interior_ulp) anom[i] = 1u;
                }
            }
        }
        // Largest 4-connected anomalous depth block (Section 5.4)
        std::vector<uint8_t> vis(npix, 0u);
        std::queue<uint32_t> q;
        for (size_t i = 0; i < npix; ++i) {
            if (!anom[i] || vis[i]) continue;
            uint64_t comp = 0u;
            vis[i] = 1u;
            q.push(static_cast<uint32_t>(i));
            while (!q.empty()) {
                uint32_t cur = q.front(); q.pop();
                comp++;
                uint32_t cx = cur % w, cy = cur / w;
                const int dx[4] = {-1, 1, 0, 0};
                const int dy[4] = {0, 0, -1, 1};
                for (int k = 0; k < 4; ++k) {
                    int nx = static_cast<int>(cx) + dx[k];
                    int ny = static_cast<int>(cy) + dy[k];
                    if (nx < 0 || ny < 0 || nx >= static_cast<int>(w) || ny >= static_cast<int>(h)) continue;
                    size_t ni = static_cast<size_t>(ny) * w + static_cast<size_t>(nx);
                    if (anom[ni] && !vis[ni]) {
                        vis[ni] = 1u;
                        q.push(static_cast<uint32_t>(ni));
                    }
                }
            }
            if (comp > r.depth_max_connected_anom_px) r.depth_max_connected_anom_px = comp;
        }
    }

    // 3. DrawID / AssetID / GroupID exact canonical parity & non-empty foreground check
    if (!hw.draw_id_u32.empty() || !sw.draw_id_u32.empty()) {
        if (hw.draw_id_u32.size() != npix || sw.draw_id_u32.size() != npix) {
            r.incomplete = true;
            r.failure_reason = "missing_draw_id_plane";
            return r;
        }
        uint64_t cov_xor = 0u, cov_union = 0u;
        for (size_t i = 0; i < npix; ++i) {
            // R3-07: Canonical background sentinel is 0xFFFFFFFFu (draw_id=0 is a VALID foreground draw!).
            const bool fh = (hw.draw_id_u32[i] != kFrozenFrameNoDraw);
            const bool fs = (sw.draw_id_u32[i] != kFrozenFrameNoDraw);
            if (fh) r.fg_pixels_hw++;
            if (fs) r.fg_pixels_sw++;
            if (fh || fs) cov_union++;
            if (fh != fs) cov_xor++;
            if (hw.draw_id_u32[i] != sw.draw_id_u32[i]) r.draw_id_mismatches++;
        }
        r.coverage_xor_ratio = (cov_union > 0u) ? (static_cast<double>(cov_xor) / static_cast<double>(cov_union)) : 0.0;
    }
    if (!hw.asset_id_u64.empty() || !sw.asset_id_u64.empty()) {
        if (hw.asset_id_u64.size() != npix || sw.asset_id_u64.size() != npix) {
            r.incomplete = true;
            r.failure_reason = "missing_asset_id_plane";
            return r;
        }
        for (size_t i = 0; i < npix; ++i) {
            if (hw.asset_id_u64[i] != sw.asset_id_u64[i]) r.asset_id_mismatches++;
        }
    }
    if (!hw.group_id_u32.empty() || !sw.group_id_u32.empty()) {
        if (hw.group_id_u32.size() != npix || sw.group_id_u32.size() != npix) {
            r.incomplete = true;
            r.failure_reason = "missing_group_id_plane";
            return r;
        }
        for (size_t i = 0; i < npix; ++i) {
            if (hw.group_id_u32[i] != sw.group_id_u32[i]) r.group_id_mismatches++;
        }
    }

    if (th.require_nonempty_fg && (r.fg_pixels_hw == 0u || r.fg_pixels_sw == 0u)) {
        r.incomplete = true;
        r.failure_reason = "empty_foreground";
        return r;
    }
    if (r.rgb_psnr_db < th.min_rgb_psnr_db) { r.failure_reason = "rgb_psnr_below_threshold"; return r; }
    if (r.rgb_p99_abs_err > th.max_rgb_p99_abs_err) { r.failure_reason = "rgb_p99_above_threshold"; return r; }
    if (r.rgb_max_abs_err > th.max_rgb_abs_err) { r.failure_reason = "rgb_max_above_threshold"; return r; }
    if (r.depth_nan_inf_count != 0u) { r.failure_reason = "depth_nan_or_inf"; return r; }
    if (r.depth_near_zero_max_abs > th.max_depth_near_zero_abs) { r.failure_reason = "depth_near_zero_above_threshold"; return r; }
    if (r.depth_interior_max_ulp > th.max_depth_interior_ulp) { r.failure_reason = "depth_interior_ulp_above_threshold"; return r; }
    if (r.depth_edge_max_ulp > th.max_depth_edge_ulp) { r.failure_reason = "depth_edge_ulp_above_threshold"; return r; }
    if (r.depth_max_connected_anom_px > th.max_depth_connected_anom_px) { r.failure_reason = "depth_connected_anom_above_threshold"; return r; }
    if (th.require_exact_id_parity &&
        (r.draw_id_mismatches != 0u || r.asset_id_mismatches != 0u || r.group_id_mismatches != 0u)) {
        r.failure_reason = "canonical_id_mismatch";
        return r;
    }
    r.passed = true;
    return r;
}

class RenderFrameDriver {
public:
    virtual ~RenderFrameDriver() = default;
    virtual BackendFingerprint fingerprint() const = 0;
    virtual bool begin_frame(uint64_t frame_id) = 0;
    virtual bool end_frame_and_freeze(FrozenFrame& out_frame) = 0;
};

} // namespace smrast::replay
