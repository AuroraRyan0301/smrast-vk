#include "smrast/replay/snapshot.h"
#include "smrast_calllog.h"
#include "smrast_asset_index.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif
#include <errno.h>
#include <sys/stat.h>
#include <unistd.h>

namespace smrast::replay {

namespace {

inline void push_u8(std::vector<uint8_t>& b, uint8_t v) { b.push_back(v); }
inline void push_u16(std::vector<uint8_t>& b, uint16_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 2u);
}
inline void push_u32(std::vector<uint8_t>& b, uint32_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 4u);
}
inline void push_u64(std::vector<uint8_t>& b, uint64_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + 8u);
}
inline void push_str(std::vector<uint8_t>& b, const std::string& s) {
    push_u32(b, static_cast<uint32_t>(s.size()));
    b.insert(b.end(), s.begin(), s.end());
}

struct BufRd {
    const uint8_t* p = nullptr;
    size_t n = 0u;
    size_t off = 0u;
    bool u8(uint8_t& v) { if (off + 1u > n) return false; v = p[off++]; return true; }
    bool u16(uint16_t& v) { if (off + 2u > n) return false; std::memcpy(&v, p + off, 2u); off += 2u; return true; }
    bool u32(uint32_t& v) { if (off + 4u > n) return false; std::memcpy(&v, p + off, 4u); off += 4u; return true; }
    bool u64(uint64_t& v) { if (off + 8u > n) return false; std::memcpy(&v, p + off, 8u); off += 8u; return true; }
    bool str(std::string& s, size_t max_len = 65536u) {
        uint32_t len = 0u;
        if (!u32(len) || len > max_len || off + len > n) return false;
        s.assign(reinterpret_cast<const char*>(p + off), len);
        off += len;
        return true;
    }
};

void encode_header_body(const SnapshotHeader& hdr, std::vector<uint8_t>& b) {
    b.clear();
    b.reserve(512u);
    push_u32(b, hdr.flags);
    push_u64(b, hdr.frame_id);
    push_u32(b, hdr.init_chunk_count);
    push_u8(b, hdr.seen_mq);
    push_u8(b, hdr.seen_compiled_hint);
    push_u16(b, hdr.cur_frame_safe_depth);
    push_str(b, hdr.trace_digest_sha256);
    push_str(b, hdr.device_uuid_hex);
    push_str(b, hdr.driver_version_str);
    push_u32(b, hdr.driver_version);
    push_str(b, hdr.icd_kind);
    push_str(b, hdr.gpu_name);
    push_u32(b, hdr.counts.mems);
    push_u32(b, hdr.counts.bufs);
    push_u32(b, hdr.counts.imgs);
    push_u32(b, hdr.counts.views);
    push_u32(b, hdr.counts.bviews);
    push_u32(b, hdr.counts.samps);
    push_u32(b, hdr.counts.mods);
    push_u32(b, hdr.counts.dsls);
    push_u32(b, hdr.counts.pls);
    push_u32(b, hdr.counts.rps);
    push_u32(b, hdr.counts.fbs);
    push_u32(b, hdr.counts.pipes);
    push_u32(b, hdr.counts.dss);
    push_u32(b, hdr.counts.qpools);
    push_u32(b, hdr.counts.sems);
    push_u32(b, hdr.counts.asses);
    push_u32(b, hdr.counts.micromaps);
}

bool decode_header_body(const uint8_t* data, size_t len, SnapshotHeader& out) {
    BufRd r{data, len, 0u};
    if (!r.u32(out.flags) ||
        !r.u64(out.frame_id) ||
        !r.u32(out.init_chunk_count) ||
        !r.u8(out.seen_mq) ||
        !r.u8(out.seen_compiled_hint) ||
        !r.u16(out.cur_frame_safe_depth) ||
        !r.str(out.trace_digest_sha256) ||
        !r.str(out.device_uuid_hex) ||
        !r.str(out.driver_version_str) ||
        !r.u32(out.driver_version) ||
        !r.str(out.icd_kind) ||
        !r.str(out.gpu_name) ||
        !r.u32(out.counts.mems) ||
        !r.u32(out.counts.bufs) ||
        !r.u32(out.counts.imgs) ||
        !r.u32(out.counts.views) ||
        !r.u32(out.counts.bviews) ||
        !r.u32(out.counts.samps) ||
        !r.u32(out.counts.mods) ||
        !r.u32(out.counts.dsls) ||
        !r.u32(out.counts.pls) ||
        !r.u32(out.counts.rps) ||
        !r.u32(out.counts.fbs) ||
        !r.u32(out.counts.pipes) ||
        !r.u32(out.counts.dss) ||
        !r.u32(out.counts.qpools) ||
        !r.u32(out.counts.sems) ||
        !r.u32(out.counts.asses) ||
        !r.u32(out.counts.micromaps)) {
        return false;
    }
    return r.off == len;
}

} // namespace

bool snap_vk_query_values_per_slot(VkQueryType qtype, VkQueryPipelineStatisticFlags pstats, uint32_t& out_vals) noexcept {
    switch (qtype) {
        case VK_QUERY_TYPE_OCCLUSION:
        case VK_QUERY_TYPE_TIMESTAMP:
            out_vals = 1u;
            return true;
        case VK_QUERY_TYPE_PIPELINE_STATISTICS:
            out_vals = static_cast<uint32_t>(__builtin_popcount(static_cast<uint32_t>(pstats)));
            return true;
#ifdef VK_EXT_transform_feedback
        case VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT:
            out_vals = 2u;
            return true;
#endif
#ifdef VK_EXT_primitives_generated_query
        case VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT:
            out_vals = 1u;
            return true;
#endif
#ifdef VK_EXT_mesh_shader
        case VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT:
            out_vals = 1u;
            return true;
#endif
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR:
        case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR:
        case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR:
        case VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR:
            out_vals = 1u;
            return true;
#endif
        default:
            out_vals = 0u;
            return false;
    }
}

void snap_format_query_result(const uint64_t* vals, uint32_t vals_per_slot,
                              VkQueryResultFlags flags, std::vector<uint8_t>& out_bytes) {
    const bool is64 = (flags & VK_QUERY_RESULT_64_BIT) != 0u;
    const bool with_avail = (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0u;
    const size_t elem_sz = is64 ? 8u : 4u;
    const size_t total_elems = static_cast<size_t>(vals_per_slot) + (with_avail ? 1u : 0u);
    const size_t base = out_bytes.size();
    out_bytes.resize(base + total_elems * elem_sz);
    uint8_t* dst = out_bytes.data() + base;
    for (uint32_t i = 0u; i < vals_per_slot; ++i) {
        if (is64) {
            const uint64_t v = vals[i];
            std::memcpy(dst, &v, 8u);
            dst += 8u;
        } else {
            const uint32_t v = static_cast<uint32_t>(vals[i]);
            std::memcpy(dst, &v, 4u);
            dst += 4u;
        }
    }
    if (with_avail) {
        if (is64) {
            const uint64_t av = 1ull;
            std::memcpy(dst, &av, 8u);
        } else {
            const uint32_t av = 1u;
            std::memcpy(dst, &av, 4u);
        }
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
static bool snap_is_all_zero_avx2(const uint8_t* data, size_t len) noexcept {
    size_t i = 0u;
    while (i + 128u <= len) {
        __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 0u));
        __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 32u));
        __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 64u));
        __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 96u));
        __m256i acc = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
        if (!_mm256_testz_si256(acc, acc)) return false;
        i += 128u;
    }
    while (i + 32u <= len) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
        if (!_mm256_testz_si256(v, v)) return false;
        i += 32u;
    }
    while (i + 8u <= len) {
        uint64_t a;
        std::memcpy(&a, data + i, 8u);
        if (a != 0ull) return false;
        i += 8u;
    }
    while (i < len) {
        if (data[i++] != 0u) return false;
    }
    return true;
}
#endif

bool snap_is_all_zero(const uint8_t* data, size_t len) noexcept {
    if (!data || len == 0u) return true;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool s_has_avx2 = __builtin_cpu_supports("avx2");
    if (s_has_avx2 && len >= 64u) {
        return snap_is_all_zero_avx2(data, len);
    }
#endif
    size_t i = 0u;
    while (i + 32u <= len) {
        uint64_t a, b, c, d;
        std::memcpy(&a, data + i, 8u);
        std::memcpy(&b, data + i + 8u, 8u);
        std::memcpy(&c, data + i + 16u, 8u);
        std::memcpy(&d, data + i + 24u, 8u);
        if ((a | b | c | d) != 0ull) return false;
        i += 32u;
    }
    while (i + 8u <= len) {
        uint64_t a;
        std::memcpy(&a, data + i, 8u);
        if (a != 0ull) return false;
        i += 8u;
    }
    while (i < len) {
        if (data[i++] != 0u) return false;
    }
    return true;
}

bool snap_vk_format_aspect_info(VkFormat fmt, SnapFormatAspectInfo& out) noexcept {
    out = SnapFormatAspectInfo{};
    const uint32_t f = static_cast<uint32_t>(fmt);
    // Depth / Stencil formats (Vulkan 1.3 spec copy aspect byte sizes)
    switch (fmt) {
        case VK_FORMAT_D16_UNORM:
            out.aspect_count = 1u;
            out.aspects[0] = VK_IMAGE_ASPECT_DEPTH_BIT;
            out.block_w[0] = 1u; out.block_h[0] = 1u; out.block_bytes[0] = 2u;
            out.is_depth_stencil = true;
            return true;
        case VK_FORMAT_X8_D24_UNORM_PACK32:
        case VK_FORMAT_D32_SFLOAT:
            out.aspect_count = 1u;
            out.aspects[0] = VK_IMAGE_ASPECT_DEPTH_BIT;
            out.block_w[0] = 1u; out.block_h[0] = 1u; out.block_bytes[0] = 4u;
            out.is_depth_stencil = true;
            return true;
        case VK_FORMAT_S8_UINT:
            out.aspect_count = 1u;
            out.aspects[0] = VK_IMAGE_ASPECT_STENCIL_BIT;
            out.block_w[0] = 1u; out.block_h[0] = 1u; out.block_bytes[0] = 1u;
            out.is_depth_stencil = true;
            return true;
        case VK_FORMAT_D16_UNORM_S8_UINT:
            out.aspect_count = 2u;
            out.aspects[0] = VK_IMAGE_ASPECT_DEPTH_BIT;
            out.block_w[0] = 1u; out.block_h[0] = 1u; out.block_bytes[0] = 2u;
            out.aspects[1] = VK_IMAGE_ASPECT_STENCIL_BIT;
            out.block_w[1] = 1u; out.block_h[1] = 1u; out.block_bytes[1] = 1u;
            out.is_depth_stencil = true;
            return true;
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            out.aspect_count = 2u;
            out.aspects[0] = VK_IMAGE_ASPECT_DEPTH_BIT;
            out.block_w[0] = 1u; out.block_h[0] = 1u; out.block_bytes[0] = 4u;
            out.aspects[1] = VK_IMAGE_ASPECT_STENCIL_BIT;
            out.block_w[1] = 1u; out.block_h[1] = 1u; out.block_bytes[1] = 1u;
            out.is_depth_stencil = true;
            return true;
        default:
            break;
    }

    // Standard color / BCn formats via shared table
    uint32_t bw = 0u, bh = 0u, bb = 0u;
    if (sm_asset_vk_format_block_info(f, bw, bh, bb)) {
        out.aspect_count = 1u;
        out.aspects[0] = VK_IMAGE_ASPECT_COLOR_BIT;
        out.block_w[0] = bw; out.block_h[0] = bh; out.block_bytes[0] = bb;
        out.is_compressed = (bw > 1u || bh > 1u);
        return true;
    }

    // Additional uncompressed / packed / ETC2 / ASTC Vulkan 1.3 color formats
    auto set_color = [&](uint32_t w, uint32_t h, uint32_t bytes, bool comp) -> bool {
        out.aspect_count = 1u;
        out.aspects[0] = VK_IMAGE_ASPECT_COLOR_BIT;
        out.block_w[0] = w; out.block_h[0] = h; out.block_bytes[0] = bytes;
        out.is_compressed = comp;
        return true;
    };
    switch (f) {
        case 1u: return set_color(1u, 1u, 1u, false); // R4G4_UNORM_PACK8
        case 23u: case 24u: case 25u: case 26u: case 27u: case 28u: case 29u: // R8G8B8_*
        case 30u: case 31u: case 32u: case 33u: case 34u: case 35u: case 36u: // B8G8R8_*
            return set_color(1u, 1u, 3u, false);
        case 84u: case 85u: case 86u: case 87u: case 88u: case 89u: case 90u: // R16G16B16_*
            return set_color(1u, 1u, 6u, false);
        case 104u: case 105u: case 106u: // R32G32B32_*
            return set_color(1u, 1u, 12u, false);
        case 113u: case 114u: case 115u: // R64G64_*
            return set_color(1u, 1u, 16u, false);
        case 116u: case 117u: case 118u: // R64G64B64_*
            return set_color(1u, 1u, 24u, false);
        case 119u: case 120u: case 121u: // R64G64B64A64_*
            return set_color(1u, 1u, 32u, false);
        case 1000470001u: // VK_FORMAT_A8_UNORM_KHR (maintenance5)
            return set_color(1u, 1u, 1u, false);
        case 1000340000u: case 1000340001u: // A4R4G4B4 / A4B4G4R4_UNORM_PACK16_EXT
        case 1000470000u:                   // VK_FORMAT_A1B5G5R5_UNORM_PACK16_KHR (maintenance5)
        case 1000156007u: case 1000156017u: // R10X6_UNORM_PACK16 / R12X4_UNORM_PACK16
            return set_color(1u, 1u, 2u, false);
        case 1000156033u: case 1000156034u: // R10X6G10X6 / R12X4G12X4
            return set_color(1u, 1u, 4u, false);
        case 1000156035u: case 1000156036u: // R10X6G10X6B10X6A10X6 / R12X4G12X4B12X4A12X4
            return set_color(1u, 1u, 8u, false);
        case 1000066000u: return set_color(4u, 4u, 16u, true);  // ASTC_4x4_SFLOAT_BLOCK
        case 1000066001u: return set_color(5u, 4u, 16u, true);
        case 1000066002u: return set_color(5u, 5u, 16u, true);
        case 1000066003u: return set_color(6u, 5u, 16u, true);
        case 1000066004u: return set_color(6u, 6u, 16u, true);
        case 1000066005u: return set_color(8u, 5u, 16u, true);
        case 1000066006u: return set_color(8u, 6u, 16u, true);
        case 1000066007u: return set_color(8u, 8u, 16u, true);
        case 1000066008u: return set_color(10u, 5u, 16u, true);
        case 1000066009u: return set_color(10u, 6u, 16u, true);
        case 1000066010u: return set_color(10u, 8u, 16u, true);
        case 1000066011u: return set_color(10u, 10u, 16u, true);
        case 1000066012u: return set_color(12u, 10u, 16u, true);
        case 1000066013u: return set_color(12u, 12u, 16u, true);
        // ETC2 / EAC (4x4)
        case 147u: case 148u: case 149u: case 150u: case 153u: case 154u:
            return set_color(4u, 4u, 8u, true);
        case 151u: case 152u: case 155u: case 156u:
            return set_color(4u, 4u, 16u, true);
        // ASTC (16 bytes per block)
        case 157u: case 158u: return set_color(4u, 4u, 16u, true);
        case 159u: case 160u: return set_color(5u, 4u, 16u, true);
        case 161u: case 162u: return set_color(5u, 5u, 16u, true);
        case 163u: case 164u: return set_color(6u, 5u, 16u, true);
        case 165u: case 166u: return set_color(6u, 6u, 16u, true);
        case 167u: case 168u: return set_color(8u, 5u, 16u, true);
        case 169u: case 170u: return set_color(8u, 6u, 16u, true);
        case 171u: case 172u: return set_color(8u, 8u, 16u, true);
        case 173u: case 174u: return set_color(10u, 5u, 16u, true);
        case 175u: case 176u: return set_color(10u, 6u, 16u, true);
        case 177u: case 178u: return set_color(10u, 8u, 16u, true);
        case 179u: case 180u: return set_color(10u, 10u, 16u, true);
        case 181u: case 182u: return set_color(12u, 10u, 16u, true);
        case 183u: case 184u: return set_color(12u, 12u, 16u, true);
        default:
            return false;
    }
}

VkFormat snap_vk_format_srgb_to_unorm(VkFormat fmt) noexcept {
    switch (fmt) {
        case VK_FORMAT_R8_SRGB: return VK_FORMAT_R8_UNORM;
        case VK_FORMAT_R8G8_SRGB: return VK_FORMAT_R8G8_UNORM;
        case VK_FORMAT_R8G8B8_SRGB: return VK_FORMAT_R8G8B8_UNORM;
        case VK_FORMAT_B8G8R8_SRGB: return VK_FORMAT_B8G8R8_UNORM;
        case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
        case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
        case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
        default: return fmt;
    }
}

SnapMsaaClass snap_vk_format_msaa_class(VkFormat fmt) noexcept {
    SnapFormatAspectInfo fi{};
    if (!snap_vk_format_aspect_info(fmt, fi) || fi.is_compressed) return SnapMsaaClass::Unsupported;
    if (fi.is_depth_stencil) {
        if (fi.aspect_count == 2u) return SnapMsaaClass::DepthStencil;
        if (fi.aspects[0] == VK_IMAGE_ASPECT_DEPTH_BIT) return SnapMsaaClass::DepthOnly;
        if (fi.aspects[0] == VK_IMAGE_ASPECT_STENCIL_BIT) return SnapMsaaClass::StencilOnly;
        return SnapMsaaClass::Unsupported;
    }
    switch (fmt) {
        case VK_FORMAT_R8_UINT: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8B8_UINT: case VK_FORMAT_B8G8R8_UINT:
        case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_B8G8R8A8_UINT: case VK_FORMAT_A8B8G8R8_UINT_PACK32:
        case VK_FORMAT_A2R10G10B10_UINT_PACK32: case VK_FORMAT_A2B10G10R10_UINT_PACK32:
        case VK_FORMAT_R16_UINT: case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16B16_UINT: case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R32_UINT: case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32B32_UINT: case VK_FORMAT_R32G32B32A32_UINT:
            return SnapMsaaClass::ColorUint;
        case VK_FORMAT_R8_SINT: case VK_FORMAT_R8G8_SINT: case VK_FORMAT_R8G8B8_SINT: case VK_FORMAT_B8G8R8_SINT:
        case VK_FORMAT_R8G8B8A8_SINT: case VK_FORMAT_B8G8R8A8_SINT: case VK_FORMAT_A8B8G8R8_SINT_PACK32:
        case VK_FORMAT_A2R10G10B10_SINT_PACK32: case VK_FORMAT_A2B10G10R10_SINT_PACK32:
        case VK_FORMAT_R16_SINT: case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R16G16B16_SINT: case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R32_SINT: case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32B32_SINT: case VK_FORMAT_R32G32B32A32_SINT:
            return SnapMsaaClass::ColorSint;
        default:
            return SnapMsaaClass::ColorFloat;
    }
}

bool snap_calc_subres_bytes(uint32_t w, uint32_t h, uint32_t d,
                            uint32_t bw, uint32_t bh, uint32_t bbytes,
                            uint64_t& out_bytes) noexcept {
    if (w == 0u || h == 0u || d == 0u || bw == 0u || bh == 0u || bbytes == 0u) return false;
    const uint64_t bx = (static_cast<uint64_t>(w) + bw - 1ull) / bw;
    const uint64_t by = (static_cast<uint64_t>(h) + bh - 1ull) / bh;
    uint64_t t1 = 0ull, t2 = 0ull, t3 = 0ull;
    if (!smrast::common::checked_mul_u64(bx, by, t1)) return false;
    if (!smrast::common::checked_mul_u64(t1, static_cast<uint64_t>(d), t2)) return false;
    if (!smrast::common::checked_mul_u64(t2, static_cast<uint64_t>(bbytes), t3)) return false;
    out_bytes = t3;
    return true;
}

// ============================================================================
// SnapshotObjectTracker
// ============================================================================

void SnapshotObjectTracker::clear() {
    next_seq_ = 1ull;
    nodes_.clear();
    for (auto& m : live_) m.clear();
    sparse_buf_binds_.clear();
    sparse_img_opaque_binds_.clear();
    sparse_img_tile_binds_.clear();
    ds_slots_.clear();
}

uint64_t SnapshotObjectTracker::lookup_live_node(SnapObjKind kind, uint64_t obj_id) const noexcept {
    if (obj_id == 0ull) return 0ull;
    const auto& m = live_[static_cast<size_t>(kind)];
    auto it = m.find(obj_id);
    return (it != m.end()) ? it->second : 0ull;
}

void SnapshotObjectTracker::add_ref(uint64_t nid) {
    if (nid == 0ull) return;
    auto it = nodes_.find(nid);
    if (it != nodes_.end()) it->second.ref_count++;
}

void SnapshotObjectTracker::release_ref(uint64_t nid) {
    if (nid == 0ull) return;
    std::vector<uint64_t> stack;
    stack.push_back(nid);
    while (!stack.empty()) {
        const uint64_t cur = stack.back();
        stack.pop_back();
        auto it = nodes_.find(cur);
        if (it == nodes_.end()) continue;
        if (it->second.ref_count > 1u) {
            it->second.ref_count--;
            continue;
        }
        std::vector<uint64_t> deps = std::move(it->second.dep_node_ids);
        nodes_.erase(it);
        for (uint64_t d : deps) {
            if (d != 0ull) stack.push_back(d);
        }
    }
}

void SnapshotObjectTracker::release_sparse_for_buf(uint64_t buf_id) {
    auto it = sparse_buf_binds_.find(buf_id);
    if (it == sparse_buf_binds_.end()) return;
    for (const auto& kv : it->second) release_ref(kv.second.mem_node_id);
    sparse_buf_binds_.erase(it);
}

void SnapshotObjectTracker::release_sparse_for_img(uint64_t img_id) {
    auto oit = sparse_img_opaque_binds_.find(img_id);
    if (oit != sparse_img_opaque_binds_.end()) {
        for (const auto& kv : oit->second) release_ref(kv.second.mem_node_id);
        sparse_img_opaque_binds_.erase(oit);
    }
    auto tit = sparse_img_tile_binds_.find(img_id);
    if (tit != sparse_img_tile_binds_.end()) {
        for (const auto& b : tit->second) release_ref(b.mem_node_id);
        sparse_img_tile_binds_.erase(tit);
    }
}

void SnapshotObjectTracker::record_create(SnapObjKind kind, uint64_t obj_id, uint8_t op,
                                          const uint8_t* payload, size_t len,
                                          const std::vector<SnapObjRef>& deps) {
    const uint64_t nid = next_seq_++;
    // Resolve dependency live node IDs BEFORE overwriting live_[kind][obj_id]
    // (handles self-kind dependencies such as RT pipeline library references cleanly).
    std::vector<uint64_t> dep_nids;
    dep_nids.reserve(deps.size());
    for (const auto& d : deps) {
        if (d.id == 0ull) continue;
        const uint64_t dnid = lookup_live_node(d.kind, d.id);
        if (dnid != 0ull) dep_nids.push_back(dnid);
    }

    auto& lm = live_[static_cast<size_t>(kind)];
    auto oit = lm.find(obj_id);
    if (oit != lm.end()) {
        const uint64_t old_nid = oit->second;
        auto nit = nodes_.find(old_nid);
        if (nit != nodes_.end()) {
            nit->second.is_live = false;
            nit->second.destroy_seq = nid;
        }
        lm.erase(oit);
        release_ref(old_nid);
        if (kind == SnapObjKind::Buffer) release_sparse_for_buf(obj_id);
        else if (kind == SnapObjKind::Image) release_sparse_for_img(obj_id);
        else if (kind == SnapObjKind::DescriptorSet) ds_slots_.erase(obj_id);
    }

    Node node{};
    node.node_id = nid;
    node.kind = kind;
    node.obj_id = obj_id;
    node.op = op;
    if (payload && len > 0u) node.payload.assign(payload, payload + len);
    node.dep_node_ids = std::move(dep_nids);
    node.is_live = true;
    node.ref_count = 1u;
    for (uint64_t dnid : node.dep_node_ids) add_ref(dnid);
    nodes_.emplace(nid, std::move(node));
    lm[obj_id] = nid;
}

void SnapshotObjectTracker::record_attach(SnapObjKind kind, uint64_t obj_id, uint8_t op,
                                          const uint8_t* payload, size_t len,
                                          const std::vector<SnapObjRef>& extra_deps) {
    const uint64_t nid = lookup_live_node(kind, obj_id);
    if (nid == 0ull) return;
    auto nit = nodes_.find(nid);
    if (nit == nodes_.end()) return;
    const uint64_t seq = next_seq_++;
    for (const auto& d : extra_deps) {
        if (d.id == 0ull) continue;
        const uint64_t dnid = lookup_live_node(d.kind, d.id);
        if (dnid != 0ull) {
            add_ref(dnid);
            nit->second.dep_node_ids.push_back(dnid);
        }
    }
    AttachedOp att{};
    att.seq = seq;
    att.op = op;
    if (payload && len > 0u) att.payload.assign(payload, payload + len);
    nit->second.attaches.push_back(std::move(att));
}

void SnapshotObjectTracker::record_destroy(SnapObjKind kind, uint64_t obj_id, uint8_t destroy_op,
                                           const uint8_t* destroy_payload, size_t destroy_len) {
    if (kind == SnapObjKind::Buffer) release_sparse_for_buf(obj_id);
    else if (kind == SnapObjKind::Image) release_sparse_for_img(obj_id);
    else if (kind == SnapObjKind::DescriptorSet) ds_slots_.erase(obj_id);

    auto& lm = live_[static_cast<size_t>(kind)];
    auto oit = lm.find(obj_id);
    if (oit == lm.end()) return;
    const uint64_t old_nid = oit->second;
    lm.erase(oit);

    auto nit = nodes_.find(old_nid);
    if (nit != nodes_.end()) {
        nit->second.is_live = false;
        nit->second.has_explicit_destroy = true;
        nit->second.destroy_seq = next_seq_++;
        nit->second.destroy_op = destroy_op;
        if (destroy_payload && destroy_len > 0u) {
            nit->second.destroy_payload.assign(destroy_payload, destroy_payload + destroy_len);
        }
    }
    release_ref(old_nid);
}

void SnapshotObjectTracker::apply_sparse_mem_interval(SparseMemIntervalMap& imap, SnapSparseMemBind b) {
    if (b.size == 0ull) return;
    const uint32_t dom = (b.flags & VK_SPARSE_MEMORY_BIND_METADATA_BIT);
    const uint64_t L = b.res_offset;
    const uint64_t R = (L <= (UINT64_MAX - b.size)) ? (L + b.size) : UINT64_MAX;
    b.mem_node_id = (b.mem_id != 0ull) ? lookup_live_node(SnapObjKind::Memory, b.mem_id) : 0ull;

    // Locate first existing interval in same metadata domain that can intersect [L, R)
    auto it = imap.lower_bound(std::make_pair(dom, L));
    if (it != imap.begin()) {
        auto prev = std::prev(it);
        if (prev->first.first == dom) {
            const uint64_t prev_hi = (prev->second.res_offset <= (UINT64_MAX - prev->second.size))
                ? (prev->second.res_offset + prev->second.size) : UINT64_MAX;
            if (prev_hi > L) it = prev;
        }
    }

    while (it != imap.end() && it->first.first == dom && it->second.res_offset < R) {
        SnapSparseMemBind old = it->second;
        const uint64_t old_lo = old.res_offset;
        const uint64_t old_hi = (old_lo <= (UINT64_MAX - old.size)) ? (old_lo + old.size) : UINT64_MAX;
        it = imap.erase(it);

        const bool has_left = (old_lo < L);
        const bool has_right = (old_hi > R);
        if (!has_left && !has_right) {
            release_ref(old.mem_node_id);
        } else {
            // Two remainders share old's backing memory -> bump refcount for the extra split entry.
            if (has_left && has_right && old.mem_node_id != 0ull) {
                add_ref(old.mem_node_id);
            }
            if (has_left) {
                SnapSparseMemBind left = old;
                left.size = L - old_lo;
                imap.emplace(std::make_pair(dom, left.res_offset), left);
            }
            if (has_right) {
                SnapSparseMemBind right = old;
                const uint64_t delta = R - old_lo;
                right.res_offset = R;
                right.size = old_hi - R;
                right.mem_offset += delta;
                imap.emplace(std::make_pair(dom, right.res_offset), right);
            }
        }
    }

    // Fresh sparse resources start unbound on replay, so NULL unbinds (mem_id == 0) only erase.
    if (b.mem_id != 0ull) {
        if (b.mem_node_id != 0ull) add_ref(b.mem_node_id);
        imap.emplace(std::make_pair(dom, L), b);
    }
}

void SnapshotObjectTracker::record_sparse_buf_bind(uint64_t buf_id, const SnapSparseMemBind& bind) {
    if (lookup_live_node(SnapObjKind::Buffer, buf_id) == 0ull) return;
    if (bind.size == 0ull) return;
    auto& imap = sparse_buf_binds_[buf_id];
    apply_sparse_mem_interval(imap, bind);
    if (imap.empty()) sparse_buf_binds_.erase(buf_id);
}

void SnapshotObjectTracker::record_sparse_img_opaque_bind(uint64_t img_id, const SnapSparseMemBind& bind) {
    if (lookup_live_node(SnapObjKind::Image, img_id) == 0ull) return;
    if (bind.size == 0ull) return;
    auto& imap = sparse_img_opaque_binds_[img_id];
    apply_sparse_mem_interval(imap, bind);
    if (imap.empty()) sparse_img_opaque_binds_.erase(img_id);
}

void SnapshotObjectTracker::record_sparse_img_tile_bind(uint64_t img_id, const SnapSparseImgBind& bind) {
    if (lookup_live_node(SnapObjKind::Image, img_id) == 0ull) return;
    if (bind.extent.width == 0u || bind.extent.height == 0u || bind.extent.depth == 0u) return;
    SnapSparseImgBind b = bind;
    b.mem_node_id = (b.mem_id != 0ull) ? lookup_live_node(SnapObjKind::Memory, b.mem_id) : 0ull;

    const int64_t bx0 = static_cast<int64_t>(b.offset.x);
    const int64_t by0 = static_cast<int64_t>(b.offset.y);
    const int64_t bz0 = static_cast<int64_t>(b.offset.z);
    const int64_t bx1 = bx0 + static_cast<int64_t>(b.extent.width);
    const int64_t by1 = by0 + static_cast<int64_t>(b.extent.height);
    const int64_t bz1 = bz0 + static_cast<int64_t>(b.extent.depth);

    auto& vec = sparse_img_tile_binds_[img_id];
    size_t write_idx = 0u;
    for (size_t i = 0u; i < vec.size(); ++i) {
        const auto& ex = vec[i];
        const bool same_subres =
            ((ex.subresource.aspectMask & b.subresource.aspectMask) != 0u) &&
            (ex.subresource.mipLevel == b.subresource.mipLevel) &&
            (ex.subresource.arrayLayer == b.subresource.arrayLayer);
        bool intersects = false;
        if (same_subres) {
            const int64_t ex0 = static_cast<int64_t>(ex.offset.x);
            const int64_t ey0 = static_cast<int64_t>(ex.offset.y);
            const int64_t ez0 = static_cast<int64_t>(ex.offset.z);
            const int64_t ex1 = ex0 + static_cast<int64_t>(ex.extent.width);
            const int64_t ey1 = ey0 + static_cast<int64_t>(ex.extent.height);
            const int64_t ez1 = ez0 + static_cast<int64_t>(ex.extent.depth);
            intersects = (ex0 < bx1 && bx0 < ex1) && (ey0 < by1 && by0 < ey1) && (ez0 < bz1 && bz0 < ez1);
        }
        if (intersects) {
            release_ref(ex.mem_node_id);
        } else {
            if (write_idx != i) vec[write_idx] = vec[i];
            ++write_idx;
        }
    }
    vec.resize(write_idx);

    if (b.mem_id != 0ull) {
        if (b.mem_node_id != 0ull) add_ref(b.mem_node_id);
        vec.push_back(b);
    } else if (vec.empty()) {
        sparse_img_tile_binds_.erase(img_id);
    }
}

void SnapshotObjectTracker::clear_ds(uint64_t ds_id) {
    ds_slots_.erase(ds_id);
}

void SnapshotObjectTracker::record_ds_write(uint64_t ds_id, uint32_t binding, uint32_t elem,
                                            const SnapDsSlot& slot) {
    auto& bs = ds_slots_[ds_id].get_or_add(binding);
    if (elem == 0u && bs.dense.empty()) {
        bs.slot0 = slot;
    } else if (elem < DsBindingSlots::kDenseLimit) {
        bs.ensure_dense(static_cast<size_t>(elem) + 1u);
        bs.dense[elem] = slot;
    } else {
        bs.sparse[elem] = slot;
    }
}

void SnapshotObjectTracker::record_ds_write_batch(uint64_t ds_id, uint32_t binding, uint32_t start_elem,
                                                  const SnapDsSlot* slots, uint32_t count) {
    if (!slots || count == 0u) return;
    auto& bs = ds_slots_[ds_id].get_or_add(binding);
    if (count == 1u && start_elem == 0u && bs.dense.empty()) {
        bs.slot0 = slots[0];
        return;
    }
    if (start_elem < DsBindingSlots::kDenseLimit && count <= DsBindingSlots::kDenseLimit - start_elem) {
        bs.ensure_dense(static_cast<size_t>(start_elem) + count);
        std::memcpy(bs.dense.data() + start_elem, slots, static_cast<size_t>(count) * sizeof(SnapDsSlot));
    } else {
        for (uint32_t k = 0u; k < count; ++k) {
            const uint32_t e = start_elem + k;
            if (e < DsBindingSlots::kDenseLimit) {
                bs.ensure_dense(static_cast<size_t>(e) + 1u);
                bs.dense[e] = slots[k];
            } else {
                bs.sparse[e] = slots[k];
            }
        }
    }
}

void SnapshotObjectTracker::record_ds_update_vk_batch(uint32_t write_cnt, const VkWriteDescriptorSet* writes,
                                                      uint32_t copy_cnt, const VkCopyDescriptorSet* copies) {
    if (writes && write_cnt > 0u) {
        uint64_t last_ds_id = 0ull;
        DsSetSlots* last_set = nullptr;
        for (uint32_t i = 0u; i < write_cnt; ++i) {
            const auto& w = writes[i];
            if (!w.dstSet || w.descriptorCount == 0u) continue;
            uint8_t kind = 0u;
            switch (w.descriptorType) {
                case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
                case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
                case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
                case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
                    kind = 1u; break;
                case VK_DESCRIPTOR_TYPE_SAMPLER:
                case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
                case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
                case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
                case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
                    kind = 2u; break;
                case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
                case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
                    kind = 3u; break;
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
                    kind = 4u; break;
#endif
                default: kind = 0u; break;
            }
            if (kind == 0u) continue;
            const uint64_t ds_id = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(w.dstSet));
            if (ds_id != last_ds_id || !last_set) {
                last_ds_id = ds_id;
                last_set = &ds_slots_[ds_id];
            }
            DsBindingSlots& bs = last_set->get_or_add(w.dstBinding);
            const uint32_t start = w.dstArrayElement;
            const uint32_t cnt = w.descriptorCount;
            const uint32_t dt = static_cast<uint32_t>(w.descriptorType);
            const bool single_slot0 = (start == 0u && cnt == 1u && bs.dense.empty());
            const bool all_dense = !single_slot0 && (start < DsBindingSlots::kDenseLimit && cnt <= DsBindingSlots::kDenseLimit - start);
            SnapDsSlot* dst_ptr = nullptr;
            if (single_slot0) {
                dst_ptr = &bs.slot0;
            } else if (all_dense) {
                bs.ensure_dense(static_cast<size_t>(start) + cnt);
                dst_ptr = bs.dense.data() + start;
            }

            if (kind == 1u && w.pBufferInfo) {
                if (dst_ptr) {
                    for (uint32_t k = 0u; k < cnt; ++k) {
                        const auto& bi = w.pBufferInfo[k];
                        dst_ptr[k] = SnapDsSlot{1u, dt, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(bi.buffer)), bi.offset, bi.range};
                    }
                } else {
                    for (uint32_t k = 0u; k < cnt; ++k) {
                        const auto& bi = w.pBufferInfo[k];
                        const uint32_t e = start + k;
                        SnapDsSlot sl{1u, dt, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(bi.buffer)), bi.offset, bi.range};
                        if (e < DsBindingSlots::kDenseLimit) { bs.ensure_dense(static_cast<size_t>(e) + 1u); bs.dense[e] = sl; }
                        else bs.sparse[e] = sl;
                    }
                }
            } else if (kind == 2u && w.pImageInfo) {
                if (dst_ptr) {
                    for (uint32_t k = 0u; k < cnt; ++k) {
                        const auto& ii = w.pImageInfo[k];
                        dst_ptr[k] = SnapDsSlot{2u, dt,
                            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ii.sampler)),
                            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ii.imageView)),
                            static_cast<uint64_t>(ii.imageLayout)};
                    }
                } else {
                    for (uint32_t k = 0u; k < cnt; ++k) {
                        const auto& ii = w.pImageInfo[k];
                        const uint32_t e = start + k;
                        SnapDsSlot sl{2u, dt,
                            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ii.sampler)),
                            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ii.imageView)),
                            static_cast<uint64_t>(ii.imageLayout)};
                        if (e < DsBindingSlots::kDenseLimit) { bs.ensure_dense(static_cast<size_t>(e) + 1u); bs.dense[e] = sl; }
                        else bs.sparse[e] = sl;
                    }
                }
            } else if (kind == 3u && w.pTexelBufferView) {
                if (dst_ptr) {
                    for (uint32_t k = 0u; k < cnt; ++k) {
                        dst_ptr[k] = SnapDsSlot{3u, dt, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(w.pTexelBufferView[k])), 0ull, 0ull};
                    }
                } else {
                    for (uint32_t k = 0u; k < cnt; ++k) {
                        const uint32_t e = start + k;
                        SnapDsSlot sl{3u, dt, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(w.pTexelBufferView[k])), 0ull, 0ull};
                        if (e < DsBindingSlots::kDenseLimit) { bs.ensure_dense(static_cast<size_t>(e) + 1u); bs.dense[e] = sl; }
                        else bs.sparse[e] = sl;
                    }
                }
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
            } else if (kind == 4u) {
                const VkWriteDescriptorSetAccelerationStructureKHR* asw = nullptr;
                for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(w.pNext); n; n = n->pNext) {
                    if (n->sType == VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR) {
                        asw = reinterpret_cast<const VkWriteDescriptorSetAccelerationStructureKHR*>(n);
                        break;
                    }
                }
                if (asw && asw->pAccelerationStructures) {
                    const uint32_t n_as = std::min(cnt, asw->accelerationStructureCount);
                    if (dst_ptr) {
                        for (uint32_t k = 0u; k < n_as; ++k) {
                            dst_ptr[k] = SnapDsSlot{4u, dt, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(asw->pAccelerationStructures[k])), 0ull, 0ull};
                        }
                    } else {
                        for (uint32_t k = 0u; k < n_as; ++k) {
                            const uint32_t e = start + k;
                            SnapDsSlot sl{4u, dt, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(asw->pAccelerationStructures[k])), 0ull, 0ull};
                            if (e < DsBindingSlots::kDenseLimit) { bs.ensure_dense(static_cast<size_t>(e) + 1u); bs.dense[e] = sl; }
                            else bs.sparse[e] = sl;
                        }
                    }
                }
#endif
            }
        }
    }
    if (copies && copy_cnt > 0u) {
        for (uint32_t i = 0u; i < copy_cnt; ++i) {
            const auto& cp = copies[i];
            if (!cp.srcSet || !cp.dstSet || cp.descriptorCount == 0u) continue;
            record_ds_copy(
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cp.srcSet)), cp.srcBinding, cp.srcArrayElement,
                static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cp.dstSet)), cp.dstBinding, cp.dstArrayElement,
                cp.descriptorCount);
        }
    }
}

void SnapshotObjectTracker::record_ds_copy(uint64_t src_ds, uint32_t sb, uint32_t sae,
                                           uint64_t dst_ds, uint32_t db, uint32_t dae, uint32_t count) {
    if (count == 0u) return;
    if (src_ds == dst_ds && sb == db && sae == dae) return;

    if (count == 1u) {
        SnapDsSlot sl{};
        auto sit = ds_slots_.find(src_ds);
        if (sit != ds_slots_.end()) {
            if (const DsBindingSlots* sbs = sit->second.find(sb)) sl = sbs->read_elem(sae);
        }
        auto& dbs = ds_slots_[dst_ds].get_or_add(db);
        if (dae == 0u && dbs.dense.empty()) {
            dbs.slot0 = sl;
        } else if (dae < DsBindingSlots::kDenseLimit) {
            dbs.ensure_dense(static_cast<size_t>(dae) + 1u);
            dbs.dense[dae] = sl;
        } else {
            if (sl.kind != 0u) dbs.sparse[dae] = sl;
            else dbs.sparse.erase(dae);
        }
        return;
    }

    const bool dst_dense_ok = (dae < DsBindingSlots::kDenseLimit && count <= DsBindingSlots::kDenseLimit - dae);
    if (src_ds == dst_ds && sb == db && dst_dense_ok &&
        sae < DsBindingSlots::kDenseLimit && count <= DsBindingSlots::kDenseLimit - sae) {
        auto& dbs = ds_slots_[dst_ds].get_or_add(db);
        const size_t max_need = std::max<size_t>(static_cast<size_t>(sae) + count, static_cast<size_t>(dae) + count);
        dbs.ensure_dense(max_need);
        std::memmove(dbs.dense.data() + dae, dbs.dense.data() + sae, static_cast<size_t>(count) * sizeof(SnapDsSlot));
        return;
    }
    if (dst_dense_ok && (src_ds != dst_ds || sb != db)) {
        DsBindingSlots& dbs = ds_slots_[dst_ds].get_or_add(db);
        dbs.ensure_dense(static_cast<size_t>(dae) + count);
        const DsBindingSlots* sbs = nullptr;
        auto sit = ds_slots_.find(src_ds);
        if (sit != ds_slots_.end()) sbs = sit->second.find(sb);
        if (!sbs) {
            std::fill_n(dbs.dense.data() + dae, count, SnapDsSlot{});
            return;
        }
        if (!sbs->dense.empty() && sae < sbs->dense.size() && count <= sbs->dense.size() - sae) {
            std::memcpy(dbs.dense.data() + dae, sbs->dense.data() + sae, static_cast<size_t>(count) * sizeof(SnapDsSlot));
            return;
        }
        for (uint32_t k = 0u; k < count; ++k) {
            dbs.dense[dae + k] = sbs->read_elem(sae + k);
        }
        return;
    }

    thread_local std::vector<SnapDsSlot> tmp;
    tmp.assign(count, SnapDsSlot{});
    auto sit = ds_slots_.find(src_ds);
    if (sit != ds_slots_.end()) {
        if (const DsBindingSlots* sbs = sit->second.find(sb)) {
            for (uint32_t k = 0u; k < count; ++k) tmp[k] = sbs->read_elem(sae + k);
        }
    }
    auto& dbs = ds_slots_[dst_ds].get_or_add(db);
    if (dst_dense_ok) {
        dbs.ensure_dense(static_cast<size_t>(dae) + count);
        std::memcpy(dbs.dense.data() + dae, tmp.data(), static_cast<size_t>(count) * sizeof(SnapDsSlot));
    } else {
        for (uint32_t k = 0u; k < count; ++k) {
            const uint32_t de = dae + k;
            if (de < DsBindingSlots::kDenseLimit) {
                dbs.ensure_dense(static_cast<size_t>(de) + 1u);
                dbs.dense[de] = tmp[k];
            } else {
                if (tmp[k].kind != 0u) dbs.sparse[de] = tmp[k];
                else dbs.sparse.erase(de);
            }
        }
    }
}

void SnapshotObjectTracker::build_compacted_object_stream(std::vector<uint8_t>& out_stream,
                                                          uint64_t* out_node_count) const {
    out_stream.clear();
    struct Ev {
        uint64_t seq = 0ull;
        uint8_t op = 0u;
        const std::vector<uint8_t>* payload = nullptr;
    };
    std::vector<Ev> evs;
    evs.reserve(nodes_.size() * 2u);
    size_t est_bytes = 0u;
    for (const auto& kv : nodes_) {
        const Node& n = kv.second;
        evs.push_back({n.node_id, n.op, &n.payload});
        est_bytes += 1u + n.payload.size();
        for (const auto& att : n.attaches) {
            evs.push_back({att.seq, att.op, &att.payload});
            est_bytes += 1u + att.payload.size();
        }
        if (!n.is_live && n.has_explicit_destroy && n.destroy_op != 0u) {
            evs.push_back({n.destroy_seq, n.destroy_op, &n.destroy_payload});
            est_bytes += 1u + n.destroy_payload.size();
        }
    }
    std::sort(evs.begin(), evs.end(), [](const Ev& a, const Ev& b) { return a.seq < b.seq; });
    out_stream.reserve(est_bytes);
    for (const auto& e : evs) {
        out_stream.push_back(e.op);
        if (e.payload && !e.payload->empty()) {
            out_stream.insert(out_stream.end(), e.payload->begin(), e.payload->end());
        }
    }
    if (out_node_count) *out_node_count = static_cast<uint64_t>(nodes_.size());
}

void SnapshotObjectTracker::build_compacted_ds_stream(
    std::vector<uint8_t>& out_stream,
    const std::unordered_set<uint64_t>& live_bufs,
    const std::unordered_set<uint64_t>& live_views,
    const std::unordered_set<uint64_t>& live_samps,
    const std::unordered_set<uint64_t>& live_bviews,
    const std::unordered_set<uint64_t>& live_asses,
    uint64_t* out_live_slots,
    uint64_t* out_pruned_dead_slots) const {
    out_stream.clear();
    uint64_t live_cnt = 0ull, pruned_cnt = 0ull;

    auto is_slot_live = [&](const SnapDsSlot& s) -> bool {
        if (s.kind == 1u) {
            return (s.id0 == 0ull || live_bufs.count(s.id0) != 0u);
        }
        if (s.kind == 2u) {
            const VkDescriptorType dt = static_cast<VkDescriptorType>(s.desc_type);
            if (dt == VK_DESCRIPTOR_TYPE_SAMPLER) {
                return (s.id0 == 0ull || live_samps.count(s.id0) != 0u);
            }
            if (dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
                // id0 (sampler) may be 0 when DSL specifies an immutable sampler
                const bool samp_ok = (s.id0 == 0ull || live_samps.count(s.id0) != 0u);
                const bool view_ok = (s.id1 == 0ull || live_views.count(s.id1) != 0u);
                return samp_ok && view_ok;
            }
            return (s.id1 == 0ull || live_views.count(s.id1) != 0u);
        }
        if (s.kind == 3u) {
            return (s.id0 == 0ull || live_bviews.count(s.id0) != 0u);
        }
        if (s.kind == 4u) {
            return (s.id0 == 0ull || live_asses.count(s.id0) != 0u);
        }
        return false;
    };

    struct WriteRun {
        uint64_t ds_id = 0ull;
        uint32_t binding = 0u;
        uint32_t start_elem = 0u;
        uint32_t desc_type = 0u;
        uint8_t kind = 0u;
        std::vector<SnapDsSlot> slots;
    };
    std::vector<WriteRun> runs;

    std::vector<uint64_t> ds_ids;
    ds_ids.reserve(ds_slots_.size());
    for (const auto& kv : ds_slots_) {
        if (lookup_live_node(SnapObjKind::DescriptorSet, kv.first) != 0ull) ds_ids.push_back(kv.first);
    }
    std::sort(ds_ids.begin(), ds_ids.end());

    for (uint64_t dsid : ds_ids) {
        const auto& set_slots = ds_slots_.at(dsid);
        auto emit_binding = [&](uint32_t b, const DsBindingSlots& bs) {
            auto emit_slot = [&](uint32_t e, const SnapDsSlot& sl) {
                if (sl.kind == 0u) return;
                if (!is_slot_live(sl)) {
                    pruned_cnt++;
                    return;
                }
                live_cnt++;
                if (!runs.empty()) {
                    auto& prev = runs.back();
                    if (prev.ds_id == dsid && prev.binding == b &&
                        prev.desc_type == sl.desc_type && prev.kind == sl.kind &&
                        prev.start_elem + static_cast<uint32_t>(prev.slots.size()) == e &&
                        prev.slots.size() < 4096u) {
                        prev.slots.push_back(sl);
                        return;
                    }
                }
                WriteRun wr{};
                wr.ds_id = dsid;
                wr.binding = b;
                wr.start_elem = e;
                wr.desc_type = sl.desc_type;
                wr.kind = sl.kind;
                wr.slots.push_back(sl);
                runs.push_back(std::move(wr));
            };
            if (bs.dense.empty()) {
                if (bs.slot0.kind != 0u) emit_slot(0u, bs.slot0);
            } else {
                for (size_t e = 0u; e < bs.dense.size(); ++e) {
                    if (bs.dense[e].kind != 0u) emit_slot(static_cast<uint32_t>(e), bs.dense[e]);
                }
            }
            if (!bs.sparse.empty()) {
                std::vector<uint32_t> elems;
                elems.reserve(bs.sparse.size());
                for (const auto& ekv : bs.sparse) elems.push_back(ekv.first);
                std::sort(elems.begin(), elems.end());
                for (uint32_t e : elems) emit_slot(e, bs.sparse.at(e));
            }
        };
        for (uint32_t b = 0u; b < static_cast<uint32_t>(set_slots.direct.size()); ++b) {
            emit_binding(b, set_slots.direct[b]);
        }
        if (!set_slots.extra.empty()) {
            std::vector<uint32_t> bindings;
            bindings.reserve(set_slots.extra.size());
            for (const auto& bkv : set_slots.extra) bindings.push_back(bkv.first);
            std::sort(bindings.begin(), bindings.end());
            for (uint32_t b : bindings) emit_binding(b, set_slots.extra.at(b));
        }
    }

    // Emit chunked SMCL_OP_UPDATE_DS batches (<= 4096 writes per opcode)
    constexpr size_t kMaxWritesPerOp = 4096u;
    for (size_t i = 0u; i < runs.size(); ) {
        const size_t batch = std::min<size_t>(kMaxWritesPerOp, runs.size() - i);
        push_u8(out_stream, SMCL_OP_UPDATE_DS);
        push_u32(out_stream, static_cast<uint32_t>(batch));
        for (size_t j = 0u; j < batch; ++j) {
            const auto& r = runs[i + j];
            push_u64(out_stream, r.ds_id);
            push_u32(out_stream, r.binding);
            push_u32(out_stream, r.start_elem);
            push_u32(out_stream, static_cast<uint32_t>(r.slots.size()));
            push_u32(out_stream, r.desc_type);
            push_u8(out_stream, r.kind);
            if (r.kind == 1u) {
                for (const auto& sl : r.slots) {
                    push_u64(out_stream, sl.id0);
                    push_u64(out_stream, sl.id1);
                    push_u64(out_stream, sl.id2);
                }
            } else if (r.kind == 2u) {
                for (const auto& sl : r.slots) {
                    push_u64(out_stream, sl.id0);
                    push_u64(out_stream, sl.id1);
                    push_u32(out_stream, static_cast<uint32_t>(sl.id2));
                }
            } else if (r.kind == 3u || r.kind == 4u) {
                for (const auto& sl : r.slots) {
                    push_u64(out_stream, sl.id0);
                }
            }
        }
        i += batch;
    }

    if (out_live_slots) *out_live_slots = live_cnt;
    if (out_pruned_dead_slots) *out_pruned_dead_slots = pruned_cnt;
}

// ============================================================================
// SnapshotWriter
// ============================================================================

SnapshotWriter::~SnapshotWriter() {
    if (!finished_) abort();
}

void SnapshotWriter::io_worker_loop() {
    for (;;) {
        std::vector<uint8_t> buf;
        {
            std::unique_lock<std::mutex> lk(io_mtx_);
            io_cv_.wait(lk, [&] { return !io_queue_.empty() || io_stop_ || io_abort_; });
            if (io_abort_) return;
            if (io_queue_.empty()) {
                if (io_stop_) return;
                continue;
            }
            buf = std::move(io_queue_.front());
            io_queue_.pop_front();
        }
        bool ok = true;
        if (!buf.empty()) {
            if (std::fwrite(buf.data(), 1u, buf.size(), fp_) != buf.size()) {
                ok = false;
            } else {
                sha_.update(buf.data(), buf.size());
            }
        }
        {
            std::lock_guard<std::mutex> lk(io_mtx_);
            if (!ok && !io_failed_) {
                io_failed_ = true;
                io_err_ = "failed writing snapshot bytes";
            }
            if (io_free_.size() < 4u && buf.capacity() <= 40u * 1024u * 1024u) {
                buf.clear();
                io_free_.push_back(std::move(buf));
            }
        }
        io_drain_cv_.notify_all();
    }
}

bool SnapshotWriter::stop_and_join_io(bool drain, std::string* err_out) {
    if (io_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(io_mtx_);
            if (drain) io_stop_ = true;
            else io_abort_ = true;
        }
        io_cv_.notify_all();
        io_thread_.join();
    }
    io_queue_.clear();
    io_free_.clear();
    if (drain && io_failed_) {
        if (err_out) *err_out = io_err_.empty() ? "failed writing snapshot bytes" : io_err_;
        return false;
    }
    return true;
}

std::vector<uint8_t> SnapshotWriter::acquire_io_buf(size_t reserve_bytes) {
    std::vector<uint8_t> buf;
    {
        std::lock_guard<std::mutex> lk(io_mtx_);
        if (!io_free_.empty()) {
            buf = std::move(io_free_.back());
            io_free_.pop_back();
        }
    }
    buf.clear();
    if (buf.capacity() < reserve_bytes) buf.reserve(reserve_bytes);
    return buf;
}

bool SnapshotWriter::enqueue_io_buf(std::vector<uint8_t>&& buf, std::string* err_out) {
    if (!fp_) {
        if (err_out) *err_out = "snapshot writer not open";
        return false;
    }
    const size_t n = buf.size();
    total_written_bytes_ += static_cast<uint64_t>(n);
    if (!io_thread_.joinable()) {
        return write_raw_sync(buf.data(), n, err_out);
    }
    {
        std::unique_lock<std::mutex> lk(io_mtx_);
        io_drain_cv_.wait(lk, [&] { return io_queue_.size() < 2u || io_failed_ || io_abort_; });
        if (io_failed_) {
            if (err_out) *err_out = io_err_.empty() ? "failed writing snapshot bytes" : io_err_;
            return false;
        }
        io_queue_.push_back(std::move(buf));
    }
    io_cv_.notify_one();
    return true;
}

bool SnapshotWriter::write_raw_sync(const uint8_t* p, size_t n, std::string* err_out) {
    if (!fp_) {
        if (err_out) *err_out = "snapshot writer not open";
        return false;
    }
    if (n > 0u && std::fwrite(p, 1u, n, fp_) != n) {
        if (err_out) *err_out = "failed writing snapshot bytes";
        return false;
    }
    if (n > 0u) sha_.update(p, n);
    return true;
}

void SnapshotWriter::abort() {
    (void)stop_and_join_io(/*drain=*/false, nullptr);
    if (fp_) {
        std::fclose(fp_);
        fp_ = nullptr;
    }
    if (!tmp_path_.empty()) {
        unlink(tmp_path_.c_str());
        tmp_path_.clear();
    }
    io_stop_ = false;
    io_abort_ = false;
    io_failed_ = false;
    io_err_.clear();
    finished_ = false;
}

bool SnapshotWriter::open(const std::string& path, const SnapshotHeader& hdr,
                          int zstd_level, int zstd_workers, std::string* err_out) {
    abort();
    if (path.empty()) {
        if (err_out) *err_out = "empty snapshot path";
        return false;
    }
    final_path_ = path;
    tmp_path_ = path + ".tmp." + std::to_string(static_cast<unsigned long long>(getpid()));
    fp_ = std::fopen(tmp_path_.c_str(), "wb");
    if (!fp_) {
        if (err_out) *err_out = "failed opening snapshot tmp file: " + tmp_path_;
        tmp_path_.clear();
        return false;
    }
    io_buf_.resize(4u * 1024u * 1024u);
    std::setvbuf(fp_, reinterpret_cast<char*>(io_buf_.data()), _IOFBF, io_buf_.size());

    sha_.reset();
    has_zstd_ = zstd_enc_.init(zstd_level, zstd_workers);
    total_raw_bytes_ = 0ull;
    total_comp_bytes_ = 0ull;
    total_written_bytes_ = 0ull;
    finished_ = false;
    io_stop_ = false;
    io_abort_ = false;
    io_failed_ = false;
    io_err_.clear();

    std::vector<uint8_t> hbody;
    encode_header_body(hdr, hbody);
    std::vector<uint8_t> preamble;
    preamble.reserve(16u + hbody.size());
    push_u64(preamble, kSnapshotMagic);
    push_u32(preamble, kSnapshotVersion);
    push_u32(preamble, static_cast<uint32_t>(hbody.size()));
    preamble.insert(preamble.end(), hbody.begin(), hbody.end());
    if (!write_raw_sync(preamble.data(), preamble.size(), err_out)) {
        abort();
        return false;
    }
    total_written_bytes_ += static_cast<uint64_t>(preamble.size());

    io_thread_ = std::thread(&SnapshotWriter::io_worker_loop, this);
    return true;
}

bool SnapshotWriter::write_section(uint32_t tag,
                                   const uint8_t* prefix, size_t prefix_len,
                                   const uint8_t* data, size_t data_len,
                                   bool allow_zero_opt,
                                   std::string* err_out,
                                   bool* out_was_zero) {
    if (out_was_zero) *out_was_zero = false;
    if (!fp_) {
        if (err_out) *err_out = "snapshot writer not open";
        return false;
    }
    uint8_t codec = kSnapCodecRaw;
    const uint8_t* payload_ptr = data;
    uint64_t comp_len = static_cast<uint64_t>(data_len);

    if (data_len == 0u) {
        codec = kSnapCodecRaw;
        comp_len = 0ull;
    } else if (allow_zero_opt && snap_is_all_zero(data, data_len)) {
        codec = kSnapCodecAllZero;
        payload_ptr = nullptr;
        comp_len = 0ull;
        if (out_was_zero) *out_was_zero = true;
    } else if (has_zstd_ && data_len >= 128u) {
        if (zstd_enc_.compress_buffer(data, data_len, comp_scratch_) && comp_scratch_.size() < data_len) {
            codec = kSnapCodecZstd;
            payload_ptr = comp_scratch_.data();
            comp_len = static_cast<uint64_t>(comp_scratch_.size());
        }
    }

    // Section header (25 bytes): tag(4) + codec(1) + prefix_len(4) + data_raw_len(8) + data_comp_len(8)
    uint8_t sh[25];
    std::memcpy(sh + 0u, &tag, 4u);
    sh[4u] = codec;
    const uint32_t pl32 = static_cast<uint32_t>(prefix_len);
    std::memcpy(sh + 5u, &pl32, 4u);
    const uint64_t drl = static_cast<uint64_t>(data_len);
    std::memcpy(sh + 9u, &drl, 8u);
    std::memcpy(sh + 17u, &comp_len, 8u);

    const size_t pkt_sz = sizeof(sh) + prefix_len + static_cast<size_t>(comp_len);
    std::vector<uint8_t> pkt = acquire_io_buf(pkt_sz);
    pkt.resize(pkt_sz);
    std::memcpy(pkt.data(), sh, sizeof(sh));
    if (prefix_len > 0u) std::memcpy(pkt.data() + sizeof(sh), prefix, prefix_len);
    if (comp_len > 0u) std::memcpy(pkt.data() + sizeof(sh) + prefix_len, payload_ptr, static_cast<size_t>(comp_len));

    if (!enqueue_io_buf(std::move(pkt), err_out)) return false;

    total_raw_bytes_ += static_cast<uint64_t>(prefix_len) + drl;
    total_comp_bytes_ += static_cast<uint64_t>(prefix_len) + comp_len;
    return true;
}

bool SnapshotWriter::write_preencoded_section(uint32_t tag, uint8_t codec,
                                              const uint8_t* prefix, size_t prefix_len,
                                              uint64_t data_raw_len,
                                              const uint8_t* comp_data, size_t comp_len,
                                              std::string* err_out) {
    if (!fp_) {
        if (err_out) *err_out = "snapshot writer not open";
        return false;
    }
    total_raw_bytes_ += data_raw_len;
    total_comp_bytes_ += static_cast<uint64_t>(comp_len);
    uint8_t sh[25];
    const uint32_t pl32 = static_cast<uint32_t>(prefix_len);
    const uint64_t cl64 = static_cast<uint64_t>(comp_len);
    std::memcpy(sh + 0u,  &tag,          4u);
    sh[4u] = codec;
    std::memcpy(sh + 5u,  &pl32,         4u);
    std::memcpy(sh + 9u,  &data_raw_len, 8u);
    std::memcpy(sh + 17u, &cl64,         8u);

    const size_t pkt_sz = sizeof(sh) + prefix_len + comp_len;
    std::vector<uint8_t> pkt = acquire_io_buf(pkt_sz);
    pkt.resize(pkt_sz);
    std::memcpy(pkt.data(), sh, sizeof(sh));
    if (prefix_len > 0u) std::memcpy(pkt.data() + sizeof(sh), prefix, prefix_len);
    if (comp_len > 0u) std::memcpy(pkt.data() + sizeof(sh) + prefix_len, comp_data, comp_len);
    return enqueue_io_buf(std::move(pkt), err_out);
}

bool SnapshotWriter::finish(std::string& out_sha256_hex, std::string* err_out) {
    if (!fp_) {
        if (err_out) *err_out = "snapshot writer not open";
        return false;
    }
    uint8_t end_pref[16];
    std::memcpy(end_pref + 0u, &total_raw_bytes_, 8u);
    std::memcpy(end_pref + 8u, &total_comp_bytes_, 8u);
    if (!write_section(kSnapSecEnd, end_pref, sizeof(end_pref), nullptr, 0u, false, err_out)) {
        abort();
        return false;
    }
    if (!stop_and_join_io(/*drain=*/true, err_out)) {
        abort();
        return false;
    }
    const auto digest = sha_.final();
    out_sha256_hex = smrast::common::sha256_hex(digest);
    // Write trailing 32-byte SHA-256 seal (unhashed)
    if (std::fwrite(digest.data(), 1u, 32u, fp_) != 32u) {
        if (err_out) *err_out = "failed writing snapshot SHA-256 seal";
        abort();
        return false;
    }
    total_written_bytes_ += 32ull;
    const bool cok = (std::fclose(fp_) == 0);
    fp_ = nullptr;
    if (!cok) {
        unlink(tmp_path_.c_str());
        tmp_path_.clear();
        if (err_out) *err_out = "failed closing snapshot file";
        return false;
    }
    if (rename(tmp_path_.c_str(), final_path_.c_str()) != 0) {
        unlink(tmp_path_.c_str());
        tmp_path_.clear();
        if (err_out) *err_out = "failed atomic rename of snapshot file";
        return false;
    }
    tmp_path_.clear();
    finished_ = true;
    return true;
}

// ============================================================================
// SnapshotReader & Verifiers
// ============================================================================

SnapshotReader::~SnapshotReader() {
    close();
}

void SnapshotReader::add_cas_dir(const std::string& dir) {
    if (dir.empty()) return;
    if (std::find(cas_dirs_.begin(), cas_dirs_.end(), dir) == cas_dirs_.end()) {
        cas_dirs_.push_back(dir);
    }
}

void SnapshotReader::close() {
    if (fp_) {
        std::fclose(fp_);
        fp_ = nullptr;
    }
}

bool SnapshotReader::read_raw_unhashed(uint8_t* dst, size_t n, std::string* err_out) {
    if (n == 0u) return true;
    if (!fp_) {
        if (err_out) *err_out = "snapshot reader not open";
        return false;
    }
    if (std::fread(dst, 1u, n, fp_) != n) {
        if (err_out) *err_out = "truncated snapshot file";
        return false;
    }
    bytes_read_ += static_cast<uint64_t>(n);
    return true;
}

bool SnapshotReader::read_raw_hashed(uint8_t* dst, size_t n, std::string* err_out) {
    if (!read_raw_unhashed(dst, n, err_out)) return false;
    sha_.update(dst, n);
    return true;
}

bool SnapshotReader::open(const std::string& path, const ZstdDec& zstd, SnapshotHeader& out_hdr,
                          std::string* err_out) {
    close();
    out_hdr = SnapshotHeader{};
    zstd_ = &zstd;
    eof_verified_ = false;
    bytes_read_ = 0ull;
    {
        const size_t slash = path.find_last_of('/');
        const std::string sdir = (slash == std::string::npos) ? std::string(".") : path.substr(0u, slash);
        add_cas_dir(sdir + "/snap_cas");
        add_cas_dir(sdir + "/../snap_cas");
        if (const char* env_cas = std::getenv("SMRAST_SNAP_CAS_DIR"); env_cas && env_cas[0]) {
            add_cas_dir(env_cas);
        }
    }

    struct stat st{};
    if (stat(path.c_str(), &st) != 0 || st.st_size < 48) {
        if (err_out) *err_out = "snapshot file missing or too small: " + path;
        return false;
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
    fp_ = std::fopen(path.c_str(), "rb");
    if (!fp_) {
        if (err_out) *err_out = "failed opening snapshot: " + path;
        return false;
    }
    io_buf_.resize(4u * 1024u * 1024u);
    std::setvbuf(fp_, reinterpret_cast<char*>(io_buf_.data()), _IOFBF, io_buf_.size());
    sha_.reset();

    uint8_t pre[16];
    if (!read_raw_hashed(pre, sizeof(pre), err_out)) { close(); return false; }
    uint64_t magic = 0ull;
    uint32_t ver = 0u, hlen = 0u;
    std::memcpy(&magic, pre + 0u, 8u);
    std::memcpy(&ver, pre + 8u, 4u);
    std::memcpy(&hlen, pre + 12u, 4u);
    if (magic != kSnapshotMagic || ver != kSnapshotVersion) {
        if (err_out) *err_out = "invalid snapshot magic or version";
        close();
        return false;
    }
    if (hlen > 16u * 1024u * 1024u || 16ull + hlen + 32ull > file_size_) {
        if (err_out) *err_out = "invalid or truncated snapshot header length";
        close();
        return false;
    }
    std::vector<uint8_t> hbody(hlen);
    if (!read_raw_hashed(hbody.data(), hlen, err_out)) { close(); return false; }
    out_hdr.version = ver;
    if (!decode_header_body(hbody.data(), hbody.size(), out_hdr)) {
        if (err_out) *err_out = "corrupt snapshot header metadata";
        close();
        return false;
    }
    return true;
}

bool SnapshotReader::next_section(SnapshotSectionView& out_sec, bool& out_eof, std::string* err_out) {
    out_eof = false;
    out_sec = SnapshotSectionView{};
    if (!fp_) {
        if (err_out) *err_out = "snapshot reader not open";
        return false;
    }
    if (eof_verified_) {
        out_eof = true;
        return true;
    }

    uint8_t sh[25];
    if (!read_raw_hashed(sh, sizeof(sh), err_out)) return false;
    uint32_t tag = 0u, pl32 = 0u;
    uint8_t codec = sh[4u];
    uint64_t drl = 0ull, clen = 0ull;
    std::memcpy(&tag, sh + 0u, 4u);
    std::memcpy(&pl32, sh + 5u, 4u);
    std::memcpy(&drl, sh + 9u, 8u);
    std::memcpy(&clen, sh + 17u, 8u);

    constexpr uint64_t kMaxSingleSection = 1024ull * 1024ull * 1024ull; // 1 GiB safety cap per section
    if (pl32 > 64u * 1024u * 1024u || drl > kMaxSingleSection || clen > kMaxSingleSection) {
        if (err_out) *err_out = "snapshot section exceeds size safety bound";
        return false;
    }
    if (bytes_read_ + pl32 + clen + 32ull > file_size_) {
        if (err_out) *err_out = "truncated snapshot section payload";
        return false;
    }

    out_sec.tag = tag;
    out_sec.codec = codec;
    out_sec.prefix_len = pl32;
    out_sec.data_raw_len = drl;
    if (pl32 > 0u) {
        out_sec.prefix.resize(pl32);
        if (!read_raw_hashed(out_sec.prefix.data(), pl32, err_out)) return false;
    }

    if (codec == kSnapCodecAllZero) {
        if (clen != 0ull) {
            if (err_out) *err_out = "malformed ALL_ZERO snapshot section with non-zero comp_len";
            return false;
        }
        out_sec.data.clear();
    } else if (codec == kSnapCodecRaw) {
        if (clen != drl) {
            if (err_out) *err_out = "malformed RAW snapshot section (comp_len != raw_len)";
            return false;
        }
        out_sec.data.resize(static_cast<size_t>(drl));
        if (drl > 0ull && !read_raw_hashed(out_sec.data.data(), static_cast<size_t>(drl), err_out)) return false;
    } else if (codec == kSnapCodecZstd) {
        comp_scratch_.resize(static_cast<size_t>(clen));
        if (clen > 0ull && !read_raw_hashed(comp_scratch_.data(), static_cast<size_t>(clen), err_out)) return false;
        if (!zstd_ || !zstd_->decompress_buffer(comp_scratch_.data(), comp_scratch_.size(), out_sec.data,
                                                static_cast<size_t>(drl)) ||
            out_sec.data.size() != static_cast<size_t>(drl)) {
            if (err_out) *err_out = "snapshot Zstd decompression failed or size mismatch";
            return false;
        }
    } else if (codec == kSnapCodecCasChunks) {
        constexpr size_t kEntBytes = 37u;
        comp_scratch_.resize(static_cast<size_t>(clen));
        if (clen < 4ull || !read_raw_hashed(comp_scratch_.data(), static_cast<size_t>(clen), err_out)) {
            if (err_out && err_out->empty()) *err_out = "truncated CAS chunk table";
            return false;
        }
        uint32_t nchk = 0u;
        std::memcpy(&nchk, comp_scratch_.data(), 4u);
        if (static_cast<uint64_t>(nchk) * kEntBytes + 4ull != clen) {
            if (err_out) *err_out = "malformed CAS chunk table length";
            return false;
        }
        out_sec.data.resize(static_cast<size_t>(drl));
        uint64_t dst_off = 0ull;
        std::vector<uint8_t> chk_raw;
        for (uint32_t ci = 0u; ci < nchk; ++ci) {
            const uint8_t* ep = comp_scratch_.data() + 4u + static_cast<size_t>(ci) * kEntBytes;
            const uint8_t cflags = ep[0u];
            uint32_t cl32 = 0u;
            std::memcpy(&cl32, ep + 1u, 4u);
            const uint8_t* want_sha = ep + 5u;
            if (dst_off + cl32 > drl) {
                if (err_out) *err_out = "CAS chunk exceeds section raw_len";
                return false;
            }
            if (cflags == 1u) {
                if (cl32 > 0u) std::memset(out_sec.data.data() + dst_off, 0, cl32);
                dst_off += cl32;
                continue;
            }
            if (cflags != 0u) {
                if (err_out) *err_out = "unknown CAS chunk entry flags";
                return false;
            }
            if (!zstd_) {
                if (err_out) *err_out = "zstd decoder unavailable for CAS chunk";
                return false;
            }
            static const char kHex[] = "0123456789abcdef";
            char fname[48];
            for (int bi = 0; bi < 16; ++bi) {
                fname[bi * 2]     = kHex[(want_sha[bi] >> 4) & 0xFu];
                fname[bi * 2 + 1] = kHex[want_sha[bi] & 0xFu];
            }
            std::memcpy(fname + 32, ".snchk.zst", 11);
            std::string found;
            struct stat cst{};
            for (const auto& cdir : cas_dirs_) {
                std::string cand = cdir + "/" + fname;
                if (stat(cand.c_str(), &cst) == 0 && S_ISREG(cst.st_mode)) {
                    found = std::move(cand);
                    break;
                }
            }
            if (found.empty()) {
                if (err_out) *err_out = std::string("missing snapshot CAS chunk: ") + fname;
                return false;
            }
            chk_raw.clear();
            if (!zstd_->read_file(found, chk_raw) || chk_raw.size() != static_cast<size_t>(cl32)) {
                if (err_out) *err_out = std::string("corrupt or size-mismatched CAS chunk: ") + found;
                return false;
            }
            const auto got_sha = smrast::common::sha256_bytes(chk_raw.data(), chk_raw.size());
            if (std::memcmp(got_sha.data(), want_sha, 32u) != 0) {
                if (err_out) *err_out = std::string("CAS chunk SHA-256 integrity mismatch: ") + found;
                return false;
            }
            if (cl32 > 0u) std::memcpy(out_sec.data.data() + dst_off, chk_raw.data(), cl32);
            dst_off += cl32;
        }
        if (dst_off != drl) {
            if (err_out) *err_out = "CAS chunk total length mismatch";
            return false;
        }
    } else {
        if (err_out) *err_out = "unknown snapshot section codec";
        return false;
    }

    if (tag == kSnapSecEnd) {
        if (bytes_read_ + 32ull != file_size_) {
            if (err_out) *err_out = "unexpected trailing bytes after snapshot SEC_END";
            return false;
        }
        uint8_t file_digest[32];
        if (!read_raw_unhashed(file_digest, 32u, err_out)) return false;
        const auto computed = sha_.final();
        if (std::memcmp(computed.data(), file_digest, 32u) != 0) {
            if (err_out) *err_out = "snapshot SHA-256 integrity verification failed (corrupted or tampered)";
            return false;
        }
        eof_verified_ = true;
        out_eof = true;
    }
    return true;
}

bool inspect_replay_snapshot_header(const std::string& path, SnapshotHeader& out_hdr,
                                    std::string* err_out) {
    out_hdr = SnapshotHeader{};
    struct stat st{};
    if (stat(path.c_str(), &st) != 0 || st.st_size < 48) {
        if (err_out) *err_out = "snapshot file missing or too small: " + path;
        return false;
    }
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (err_out) *err_out = "failed opening snapshot: " + path;
        return false;
    }
    uint8_t pre[16];
    const bool ok_pre = (std::fread(pre, 1u, 16u, f) == 16u);
    if (!ok_pre) {
        std::fclose(f);
        if (err_out) *err_out = "failed reading snapshot preamble";
        return false;
    }
    uint64_t magic = 0ull;
    uint32_t ver = 0u, hlen = 0u;
    std::memcpy(&magic, pre + 0u, 8u);
    std::memcpy(&ver, pre + 8u, 4u);
    std::memcpy(&hlen, pre + 12u, 4u);
    if (magic != kSnapshotMagic || ver != kSnapshotVersion) {
        std::fclose(f);
        if (err_out) *err_out = "invalid snapshot magic or version";
        return false;
    }
    if (hlen > 16u * 1024u * 1024u || 16ull + hlen + 32ull > static_cast<uint64_t>(st.st_size)) {
        std::fclose(f);
        if (err_out) *err_out = "truncated snapshot header";
        return false;
    }
    std::vector<uint8_t> hbody(hlen);
    const bool ok_h = (std::fread(hbody.data(), 1u, hlen, f) == hlen);
    std::fclose(f);
    if (!ok_h || !decode_header_body(hbody.data(), hbody.size(), out_hdr)) {
        if (err_out) *err_out = "corrupt snapshot header metadata";
        return false;
    }
    out_hdr.version = ver;
    return true;
}

bool verify_replay_snapshot_file(const std::string& path, SnapshotHeader& out_hdr,
                                 std::string* err_out) {
    out_hdr = SnapshotHeader{};
    struct stat st{};
    if (stat(path.c_str(), &st) != 0 || st.st_size < 48) {
        if (err_out) *err_out = "snapshot file missing or too small: " + path;
        return false;
    }
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (err_out) *err_out = "failed opening snapshot: " + path;
        return false;
    }
    smrast::common::Sha256Stream sha;
    uint8_t pre[16];
    if (std::fread(pre, 1u, 16u, f) != 16u) {
        std::fclose(f);
        if (err_out) *err_out = "failed reading snapshot preamble";
        return false;
    }
    sha.update(pre, 16u);
    uint64_t magic = 0ull;
    uint32_t ver = 0u, hlen = 0u;
    std::memcpy(&magic, pre + 0u, 8u);
    std::memcpy(&ver, pre + 8u, 4u);
    std::memcpy(&hlen, pre + 12u, 4u);
    if (magic != kSnapshotMagic || ver != kSnapshotVersion) {
        std::fclose(f);
        if (err_out) *err_out = "invalid snapshot magic or version";
        return false;
    }
    if (hlen > 16u * 1024u * 1024u || 16ull + hlen + 32ull > fsz) {
        std::fclose(f);
        if (err_out) *err_out = "truncated snapshot header";
        return false;
    }
    std::vector<uint8_t> hbody(hlen);
    if (std::fread(hbody.data(), 1u, hlen, f) != hlen) {
        std::fclose(f);
        if (err_out) *err_out = "truncated snapshot header body";
        return false;
    }
    sha.update(hbody.data(), hbody.size());
    out_hdr.version = ver;
    if (!decode_header_body(hbody.data(), hbody.size(), out_hdr)) {
        std::fclose(f);
        if (err_out) *err_out = "corrupt snapshot header metadata";
        return false;
    }

    uint64_t rem = (fsz - 32ull) - (16ull + hlen);
    std::vector<uint8_t> chunk(4u * 1024u * 1024u);
    while (rem > 0ull) {
        const size_t want = static_cast<size_t>(std::min<uint64_t>(rem, chunk.size()));
        if (std::fread(chunk.data(), 1u, want, f) != want) {
            std::fclose(f);
            if (err_out) *err_out = "I/O error while verifying snapshot integrity";
            return false;
        }
        sha.update(chunk.data(), want);
        rem -= want;
    }
    uint8_t file_digest[32];
    if (std::fread(file_digest, 1u, 32u, f) != 32u) {
        std::fclose(f);
        if (err_out) *err_out = "truncated snapshot SHA-256 seal";
        return false;
    }
    std::fclose(f);

    const auto computed = sha.final();
    if (std::memcmp(computed.data(), file_digest, 32u) != 0) {
        if (err_out) *err_out = "snapshot SHA-256 integrity verification failed (corrupted or tampered)";
        return false;
    }
    out_hdr.snapshot_sha256_hex = smrast::common::sha256_hex(computed);
    return true;
}

bool is_replay_snapshot_file(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    uint64_t magic = 0ull;
    const bool ok = (std::fread(&magic, 1u, 8u, f) == 8u);
    std::fclose(f);
    return ok && magic == kSnapshotMagic;
}


namespace {

const std::array<uint64_t, 256>& snap_gear_table() noexcept {
    static const std::array<uint64_t, 256> tbl = []() {
        std::array<uint64_t, 256> t{};
        uint64_t s = 0x9E3779B97F4A7C15ull;
        for (size_t i = 0; i < 256u; ++i) {
            uint64_t z = (s += 0x9E3779B97F4A7C15ull);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            t[i] = z ^ (z >> 31);
        }
        return t;
    }();
    return tbl;
}

size_t fastcdc_next_chunk(const uint8_t* data, size_t len) noexcept {
    constexpr size_t kMin = 32u * 1024u;
    constexpr size_t kAvg = 64u * 1024u;
    constexpr size_t kMax = 256u * 1024u;
    constexpr uint64_t kMaskS = (1ull << 18) - 1ull;
    constexpr uint64_t kMaskL = (1ull << 14) - 1ull;
    if (len <= kMin) return len;
    const size_t lim = std::min(len, kMax);
    const size_t mid = std::min(lim, kAvg);
    const auto& gear = snap_gear_table();
    uint64_t fp = 0ull;
    size_t i = kMin;
    for (; i < mid; ++i) {
        fp = (fp << 1) + gear[data[i]];
        if ((fp & kMaskS) == 0ull) return i + 1u;
    }
    for (; i < lim; ++i) {
        fp = (fp << 1) + gear[data[i]];
        if ((fp & kMaskL) == 0ull) return i + 1u;
    }
    return lim;
}

bool snap_mkdir_p(const std::string& dir) {
    if (dir.empty()) return false;
    struct stat st{};
    if (stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return true;
    std::string cur;
    size_t pos = 0u;
    if (dir[0] == '/') { cur = "/"; pos = 1u; }
    while (pos <= dir.size()) {
        size_t sl = dir.find('/', pos);
        std::string part = (sl == std::string::npos) ? dir.substr(pos) : dir.substr(pos, sl - pos);
        if (!part.empty()) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur += part;
            if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
        }
        if (sl == std::string::npos) break;
        pos = sl + 1u;
    }
    return true;
}

} // namespace

bool snap_compress_to_cas(const std::string& src_path, const std::string& dst_path,
                          const std::string& cas_dir, int zstd_level, int zstd_workers,
                          SnapCasStats& out_stats, std::string* err_out) {
    out_stats = SnapCasStats{};
    struct stat sst{};
    if (stat(src_path.c_str(), &sst) != 0 || !S_ISREG(sst.st_mode)) {
        if (err_out) *err_out = "source snapshot missing: " + src_path;
        return false;
    }
    out_stats.src_file_bytes = static_cast<uint64_t>(sst.st_size);

    ZstdDec dec;
    if (!dec.init()) {
        if (err_out) *err_out = "libzstd.so.1 unavailable for snapshot compression";
        return false;
    }
    SnapshotReader reader;
    if (!cas_dir.empty()) reader.add_cas_dir(cas_dir);
    SnapshotHeader hdr{};
    if (!reader.open(src_path, dec, hdr, err_out)) return false;

    const bool use_cas = !cas_dir.empty();
    if (use_cas && !snap_mkdir_p(cas_dir)) {
        if (err_out) *err_out = "failed creating snapshot CAS dir: " + cas_dir;
        return false;
    }

    ZstdEnc chunk_enc;
    if (use_cas && !chunk_enc.init(zstd_level, std::min(zstd_workers, 4))) {
        if (err_out) *err_out = "libzstd.so.1 encoder unavailable for snapshot CAS";
        return false;
    }

    SnapshotWriter writer;
    if (!writer.open(dst_path, hdr, zstd_level, zstd_workers, err_out)) return false;

    std::vector<uint8_t> cas_table;
    std::vector<uint8_t> comp_buf;
    static const char kHex[] = "0123456789abcdef";

    bool eof = false;
    SnapshotSectionView sec;
    while (!eof) {
        if (!reader.next_section(sec, eof, err_out)) {
            writer.abort();
            return false;
        }
        if (sec.tag == kSnapSecEnd) break;

        const bool is_bulk = (sec.tag == kSnapSecMemChunk ||
                              sec.tag == kSnapSecImgSubres ||
                              sec.tag == kSnapSecImgBatch ||
                              sec.tag == kSnapSecAsBlob);
        // Only MEMC and IMSR natively emit kSnapCodecAllZero; IMSB and ASBL expect
        // their raw payload buffer intact (matching mid_session_tracker & engine_snapshot).
        const bool allow_zero_opt = (sec.tag == kSnapSecMemChunk ||
                                     sec.tag == kSnapSecImgSubres);
        if (use_cas && is_bulk && !sec.is_all_zero() && sec.data.size() >= 4u * 1024u) {
            out_stats.raw_bulk_bytes += sec.data.size();
            cas_table.clear();
            cas_table.resize(4u, 0u);
            uint32_t nchk = 0u;
            size_t off = 0u;
            const size_t total = sec.data.size();
            while (off < total) {
                const uint8_t* ptr = sec.data.data() + off;
                const size_t rem = total - off;
                size_t clen = 0u;
                bool is_zero_chk = false;
                // Detect >=16 KiB all-zero runs (at 4 KiB stride) so zero-padded VRAM collapses to 0 bytes in CAS!
                if (rem >= 16384u && snap_is_all_zero(ptr, 16384u)) {
                    size_t zlen = 16384u;
                    const size_t zmax = std::min<size_t>(rem, 4u * 1024u * 1024u);
                    while (zlen + 4096u <= zmax && snap_is_all_zero(ptr + zlen, 4096u)) {
                        zlen += 4096u;
                    }
                    if (zlen < zmax && snap_is_all_zero(ptr + zlen, zmax - zlen)) {
                        zlen = zmax;
                    }
                    clen = zlen;
                    is_zero_chk = true;
                } else {
                    clen = fastcdc_next_chunk(ptr, rem);
                    // Trim trailing >=16 KiB zero run out of a non-zero chunk so next iteration emits ALL_ZERO cleanly
                    if (clen >= 32768u && snap_is_all_zero(ptr + clen - 16384u, 16384u)) {
                        size_t trim = 16384u;
                        while (clen - trim >= 16384u + 4096u && snap_is_all_zero(ptr + clen - trim - 4096u, 4096u)) {
                            trim += 4096u;
                        }
                        clen -= trim;
                    }
                    is_zero_chk = snap_is_all_zero(ptr, clen);
                }
                const uint32_t cl32 = static_cast<uint32_t>(clen);
                out_stats.cas_chunks_total++;
                if (is_zero_chk) {
                    out_stats.zero_chunk_bytes += clen;
                    const size_t pos = cas_table.size();
                    cas_table.resize(pos + 37u, 0u);
                    cas_table[pos] = 1u;
                    std::memcpy(cas_table.data() + pos + 1u, &cl32, 4u);
                } else {
                    const auto sha = smrast::common::sha256_bytes(ptr, clen);
                    char fname[48];
                    for (int bi = 0; bi < 16; ++bi) {
                        fname[bi * 2]     = kHex[(sha[bi] >> 4) & 0xFu];
                        fname[bi * 2 + 1] = kHex[sha[bi] & 0xFu];
                    }
                    std::memcpy(fname + 32, ".snchk.zst", 11);
                    const std::string cpath = cas_dir + "/" + fname;
                    struct stat cst{};
                    if (stat(cpath.c_str(), &cst) == 0 && S_ISREG(cst.st_mode) && cst.st_size > 0) {
                        out_stats.cas_chunks_reused++;
                        out_stats.cas_reused_raw_bytes += clen;
                    } else {
                        if (!chunk_enc.compress_buffer(ptr, clen, comp_buf)) {
                            if (err_out) *err_out = "CAS chunk Zstd compression failed";
                            writer.abort();
                            return false;
                        }
                        const std::string ctmp = cpath + ".tmp." +
                            std::to_string(static_cast<unsigned long long>(getpid()));
                        FILE* cf = std::fopen(ctmp.c_str(), "wb");
                        if (!cf) {
                            if (err_out) *err_out = "failed opening CAS chunk tmp: " + ctmp;
                            writer.abort();
                            return false;
                        }
                        const bool wok = (std::fwrite(comp_buf.data(), 1u, comp_buf.size(), cf) == comp_buf.size()) &&
                                         (std::fclose(cf) == 0);
                        if (!wok) {
                            unlink(ctmp.c_str());
                            if (err_out) *err_out = "failed writing CAS chunk: " + ctmp;
                            writer.abort();
                            return false;
                        }
                        if (rename(ctmp.c_str(), cpath.c_str()) != 0) {
                            unlink(ctmp.c_str());
                            if (stat(cpath.c_str(), &cst) != 0) {
                                if (err_out) *err_out = "failed committing CAS chunk: " + cpath;
                                writer.abort();
                                return false;
                            }
                        } else {
                            out_stats.cas_chunks_new++;
                            out_stats.cas_new_disk_bytes += comp_buf.size();
                        }
                    }
                    const size_t pos = cas_table.size();
                    cas_table.resize(pos + 37u);
                    cas_table[pos] = 0u;
                    std::memcpy(cas_table.data() + pos + 1u, &cl32, 4u);
                    std::memcpy(cas_table.data() + pos + 5u, sha.data(), 32u);
                }
                nchk++;
                off += clen;
            }
            std::memcpy(cas_table.data(), &nchk, 4u);
            if (!writer.write_preencoded_section(sec.tag, kSnapCodecCasChunks,
                                                 sec.prefix.empty() ? nullptr : sec.prefix.data(), sec.prefix.size(),
                                                 sec.data.size(),
                                                 cas_table.data(), cas_table.size(), err_out)) {
                writer.abort();
                return false;
            }
        } else if (sec.is_all_zero()) {
            if (!writer.write_preencoded_section(sec.tag, kSnapCodecAllZero,
                                                 sec.prefix.empty() ? nullptr : sec.prefix.data(), sec.prefix.size(),
                                                 sec.data_raw_len, nullptr, 0u, err_out)) {
                writer.abort();
                return false;
            }
        } else {
            if (!writer.write_section(sec.tag,
                                      sec.prefix.empty() ? nullptr : sec.prefix.data(), sec.prefix.size(),
                                      sec.data.empty() ? nullptr : sec.data.data(), sec.data.size(),
                                      allow_zero_opt, err_out)) {
                writer.abort();
                return false;
            }
        }
    }

    std::string out_sha;
    if (!writer.finish(out_sha, err_out)) return false;
    out_stats.dst_file_bytes = writer.total_disk_bytes();
    return true;
}

} // namespace smrast::replay
