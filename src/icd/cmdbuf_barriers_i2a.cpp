// cmdbuf_barriers_i2a.cpp — Barriers, MRT clears, image-to-attach/attach-to-image sync, layered stack, and stencil sync
#include "cmdbuf_local.h"
static inline void sm_emit_planned_barrier(SmCommandBuffer* scb, const smrast::icd::PlannedBarrier& pb) {
    if (!pb.emit) return;
    using namespace smrast::icd;
    VkPipelineStageFlags src_s = 0u, dst_s = 0u;
    VkAccessFlags src_a = 0u, dst_a = 0u;
    if (pb.src_stages & kStageCompute)  { src_s |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT; src_a |= VK_ACCESS_SHADER_WRITE_BIT; }
    if (pb.src_stages & kStageTransfer) { src_s |= VK_PIPELINE_STAGE_TRANSFER_BIT;       src_a |= VK_ACCESS_TRANSFER_WRITE_BIT; }
    if (pb.dst_stages & kStageCompute)  { dst_s |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT; dst_a |= VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT; }
    if (pb.dst_stages & kStageTransfer) { dst_s |= VK_PIPELINE_STAGE_TRANSFER_BIT;       dst_a |= VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT; }
    if (pb.dst_stages & kStageIndirect) { dst_s |= VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;  dst_a |= VK_ACCESS_INDIRECT_COMMAND_READ_BIT; }
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, src_a, dst_a};
    scb->dev->fn.CmdPipelineBarrier(scb->real_cb, src_s, dst_s, 0, 1, &mb, 0, nullptr, 0, nullptr);
}
void emit_compute_barrier(SmCommandBuffer* scb) { sm_emit_planned_barrier(scb, scb->barriers.plan_compute_barrier()); }
void emit_xfer_to_compute_barrier(SmCommandBuffer* scb, bool include_indirect) { sm_emit_planned_barrier(scb, scb->barriers.plan_xfer_to_compute(include_indirect)); }
void emit_pure_compute_barrier(SmCommandBuffer* scb) { sm_emit_planned_barrier(scb, scb->barriers.plan_pure_compute()); }
void emit_bin_to_indirect_barrier(SmCommandBuffer* scb) { sm_emit_planned_barrier(scb, scb->barriers.plan_bin_to_indirect()); }
void sm_flush_deferred_bar_for_xfer(SmCommandBuffer* scb) { sm_emit_planned_barrier(scb, scb->barriers.plan_flush_deferred_xfer()); }
void sm_flush_deferred_bar_for_ind(SmCommandBuffer* scb) { sm_emit_planned_barrier(scb, scb->barriers.plan_flush_deferred_ind()); }
void sm_flush_deferred_bar_end_cb(SmCommandBuffer* scb) { sm_emit_planned_barrier(scb, scb->barriers.plan_flush_deferred_end_cb()); }
void emit_compute_ready_barrier(SmCommandBuffer* scb) { sm_emit_planned_barrier(scb, scb->barriers.plan_compute_ready()); }
void emit_draw_end_barrier(SmCommandBuffer* scb) { sm_emit_planned_barrier(scb, scb->barriers.plan_draw_end()); }

static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x3FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}
static uint32_t f32_to_uf11_host(float v) {
    if (std::isnan(v) || !(v > 0.0f)) return 0u;
    if (std::isinf(v) || v >= 65024.0f) return 0x7BFu;
    uint32_t u; memcpy(&u, &v, 4);
    uint32_t e = (u >> 23) & 255u;
    if (e < 113u) return (uint32_t)(v * 1048576.0f);
    return std::min(((e - 112u) << 6) | ((u >> 17) & 63u), 0x7BFu);
}
static uint32_t f32_to_uf10_host(float v) {
    if (std::isnan(v) || !(v > 0.0f)) return 0u;
    if (std::isinf(v) || v >= 64512.0f) return 0x3DFu;
    uint32_t u; memcpy(&u, &v, 4);
    uint32_t e = (u >> 23) & 255u;
    if (e < 113u) return (uint32_t)(v * 524288.0f);
    return std::min(((e - 112u) << 5) | ((u >> 18) & 31u), 0x3DFu);
}
void pack_clear_words(const VkClearColorValue& cv, VkFormat fmt, uint32_t out[4]) {
    out[0] = out[1] = out[2] = out[3] = 0;
    uint32_t fc = sm_format_code(fmt);
    const float* f = cv.float32;
    auto cl01 = [](float x){ return x < 0.f ? 0.f : (x > 1.f ? 1.f : x); };
    auto cl11 = [](float x){ return x < -1.f ? -1.f : (x > 1.f ? 1.f : x); };
    auto sn8  = [&](float x){ return (uint32_t)(uint8_t)(int8_t)(cl11(x) * 127.f); };
    auto un16 = [&](float x){ return (uint32_t)(uint16_t)(cl01(x) * 65535.f + 0.5f); };
    auto sn16 = [&](float x){ return (uint32_t)(uint16_t)(int16_t)(cl11(x) * 32767.f); };

    if (fc == 4u) { // RGBA16F
        out[0] = (uint32_t)f32_to_f16(f[0]) | ((uint32_t)f32_to_f16(f[1]) << 16);
        out[1] = (uint32_t)f32_to_f16(f[2]) | ((uint32_t)f32_to_f16(f[3]) << 16);
    } else if (fc == 5u) { // R11G11B10F
        out[0] = f32_to_uf11_host(f[0]) | (f32_to_uf11_host(f[1]) << 11) | (f32_to_uf10_host(f[2]) << 22);
    } else if (fc == 6u) { // R32F
        memcpy(&out[0], &f[0], 4);
    } else if (fc == 7u) { // RG16F
        out[0] = (uint32_t)f32_to_f16(f[0]) | ((uint32_t)f32_to_f16(f[1]) << 16);
    } else if (fc == 8u) { // RGBA32F
        memcpy(out, f, 16);
    } else if (fc == 10u) { // RG32F
        memcpy(out, f, 8);
    } else if (fc == 11u) { // R32_UINT / R32_SINT
        out[0] = cv.uint32[0];
    } else if (fc == 9u) { // RGB10A2
        out[0] = (uint32_t)(cl01(f[0])*1023.f+0.5f) | ((uint32_t)(cl01(f[1])*1023.f+0.5f)<<10)
               | ((uint32_t)(cl01(f[2])*1023.f+0.5f)<<20) | ((uint32_t)(cl01(f[3])*3.f+0.5f)<<30);
    } else if (fc == 12u) { // RGBA8_SNORM
        out[0] = sn8(f[0]) | (sn8(f[1]) << 8) | (sn8(f[2]) << 16) | (sn8(f[3]) << 24);
    } else if (fc == 13u) { // RG16_UNORM
        out[0] = un16(f[0]) | (un16(f[1]) << 16);
    } else if (fc == 14u) { // RG16_SNORM
        out[0] = sn16(f[0]) | (sn16(f[1]) << 16);
    } else if (fc == 15u) { // RGBA16_UNORM
        out[0] = un16(f[0]) | (un16(f[1]) << 16);
        out[1] = un16(f[2]) | (un16(f[3]) << 16);
    } else if (fc == 16u) { // RGBA16_SNORM
        out[0] = sn16(f[0]) | (sn16(f[1]) << 16);
        out[1] = sn16(f[2]) | (sn16(f[3]) << 16);
    } else if (fc == 17u) { // R8_UNORM / R8_UINT (replicate 1B x 4)
        uint32_t b = (fmt == VK_FORMAT_R8_UINT || fmt == VK_FORMAT_R8_SINT)
                     ? (cv.uint32[0] & 0xFFu) : ((uint32_t)(cl01(f[0]) * 255.f + 0.5f) & 0xFFu);
        out[0] = b | (b << 8) | (b << 16) | (b << 24);
    } else if (fc == 21u) { // R8_SNORM (replicate 1B x 4)
        uint32_t b = sn8(f[0]) & 0xFFu;
        out[0] = b | (b << 8) | (b << 16) | (b << 24);
    } else if (fc == 18u) { // RG8_UNORM (replicate 2B x 2)
        uint32_t w = ((uint32_t)(cl01(f[0])*255.f+0.5f) & 0xFFu) | (((uint32_t)(cl01(f[1])*255.f+0.5f) & 0xFFu) << 8);
        out[0] = w | (w << 16);
    } else if (fc == 22u) { // RG8_SNORM (replicate 2B x 2)
        uint32_t w = (sn8(f[0]) & 0xFFu) | ((sn8(f[1]) & 0xFFu) << 8);
        out[0] = w | (w << 16);
    } else if (fc == 19u) { // R16_SFLOAT (replicate 2B x 2)
        uint32_t w = (uint32_t)f32_to_f16(f[0]);
        out[0] = w | (w << 16);
    } else if (fc == 20u) { // R16_UNORM / R16_UINT (replicate 2B x 2)
        uint32_t w = (fmt == VK_FORMAT_R16_UINT || fmt == VK_FORMAT_R16_SINT)
                     ? (cv.uint32[0] & 0xFFFFu) : un16(f[0]);
        out[0] = w | (w << 16);
    } else if (fc == 23u) { // R16_SNORM (replicate 2B x 2)
        uint32_t w = sn16(f[0]) & 0xFFFFu;
        out[0] = w | (w << 16);
    } else if (fc == 24u) { // RG8_UINT / SINT (replicate 2B x 2)
        uint32_t w = (cv.uint32[0] & 0xFFu) | ((cv.uint32[1] & 0xFFu) << 8);
        out[0] = w | (w << 16);
    } else if (fc == 25u) { // RGBA8_UINT / SINT
        out[0] = (cv.uint32[0]&0xFFu)|((cv.uint32[1]&0xFFu)<<8)|((cv.uint32[2]&0xFFu)<<16)|((cv.uint32[3]&0xFFu)<<24);
    } else if (fc == 26u) { // RG16_UINT / SINT
        out[0] = (cv.uint32[0]&0xFFFFu)|((cv.uint32[1]&0xFFFFu)<<16);
    } else if (fc == 27u) { // RGBA16_UINT / SINT
        out[0] = (cv.uint32[0]&0xFFFFu)|((cv.uint32[1]&0xFFFFu)<<16);
        out[1] = (cv.uint32[2]&0xFFFFu)|((cv.uint32[3]&0xFFFFu)<<16);
    } else if (fc == 28u) { // RG32_UINT / SINT
        out[0] = cv.uint32[0]; out[1] = cv.uint32[1];
    } else if (fc == 29u) { // RGBA32_UINT / SINT
        memcpy(out, cv.uint32, 16);
    } else if (fc == 30u) { // A2B10G10R10_UINT
        out[0] = (cv.uint32[0]&1023u)|((cv.uint32[1]&1023u)<<10)|((cv.uint32[2]&1023u)<<20)|((cv.uint32[3]&3u)<<30);
    } else if (fc == 31u) { // R5G6B5_UNORM (replicate 2B x 2)
        uint32_t w = ((uint32_t)(cl01(f[0])*31.f+0.5f)<<11)|((uint32_t)(cl01(f[1])*63.f+0.5f)<<5)|((uint32_t)(cl01(f[2])*31.f+0.5f));
        out[0] = w | (w << 16);
    } else if (fc == 32u) { // R4G4B4A4_UNORM (replicate 2B x 2)
        uint32_t w = ((uint32_t)(cl01(f[0])*15.f+0.5f)<<12)|((uint32_t)(cl01(f[1])*15.f+0.5f)<<8)|((uint32_t)(cl01(f[2])*15.f+0.5f)<<4)|((uint32_t)(cl01(f[3])*15.f+0.5f));
        out[0] = w | (w << 16);
    } else {
        out[0] = pack_clear_color(cv, fmt);
    }
}

// =============================================================================
// Core RenderPass / Dynamic Rendering (8x MRT + 33 Formats + 8-bit Stencil!)
// =============================================================================
namespace {
struct SmClearBdaPC {
    uint64_t dst_bda;
    uint32_t num_u32;
    uint32_t pad0;
    uint32_t val[4];
};
static_assert(sizeof(SmClearBdaPC) == 32u, "SmClearBdaPC must match smrast_clear_bda.comp push_constant (32B)");

struct SmBdaCopyPC {
    uint64_t src_bda;
    uint64_t dst_bda;
    uint64_t desc_or_size;
    uint32_t count;
    uint32_t pad0;
};
static_assert(sizeof(SmBdaCopyPC) == 32u, "SmBdaCopyPC must match smrast_bda_copy.comp push_constant (32B)");

static inline void dispatch_glsl_bda_clear(SmCommandBuffer* scb, uint64_t dst_bda, uint64_t byte_size,
                                           uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
    auto* dev = scb->dev;
    const uint32_t num_u32 = (uint32_t)(byte_size >> 2u);
    if (num_u32 == 0u) return;
    const bool aligned16 = ((dst_bda & 15ULL) == 0ULL);
    const uint32_t n_items = aligned16 ? ((num_u32 + 3u) >> 2u) : num_u32;
    const uint32_t max_g = std::max(1u, sm_get_persistent_wgs(dev));
    const uint32_t grid = std::max(1u, std::min<uint32_t>((n_items + 255u) >> 8u, max_g));
    SmClearBdaPC pc = { dst_bda, num_u32, 0u, { v0, v1, v2, v3 } };
    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.clear_bda_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    dev->fn.CmdDispatch(scb->real_cb, grid, 1u, 1u);
}
} // namespace

bool sm_try_glsl_bda_clear(SmCommandBuffer* scb,
                           SmImage* const col_imgs[SM_MAX_MRT],
                           SmImage* dep_img,
                           uint32_t W, uint32_t H_px,
                           uint32_t clear_mask,
                           const uint32_t clear_words[SM_MAX_MRT][4],
                           float clear_depth,
                           uint32_t clear_stencil,
                           bool is_partial) {
    auto* dev = scb->dev;
#ifdef VK_EXT_descriptor_buffer
    if (scb->db_bound_count > 0u || scb->comp_db_set_mask != 0u || scb->comp_db_embedded_mask != 0u) return false;
#endif
    if (!dev->has_bda || dev->rast.clear_bda_pipe == VK_NULL_HANDLE || dev->rast.clear_bda_pl == VK_NULL_HANDLE) return false;
    if (is_partial || W == 0u || H_px == 0u) return false;

    const uint32_t clr_tx = (W + 15u) / 16u;
    const uint32_t clr_ty = (H_px + 15u) / 16u;
    const uint64_t total_px = (uint64_t)W * (uint64_t)H_px;
    constexpr uint64_t kMaxClearBytes = (uint64_t)0xFFFFFFFFULL * 4ULL;

    uint64_t col_bytes[SM_MAX_MRT] = {};
    uint32_t col_bc[SM_MAX_MRT] = {};
    for (uint32_t i = 0u; i < SM_MAX_MRT; ++i) {
        if (!(clear_mask & (1u << i)) || !col_imgs[i]) continue;
        const uint32_t bc = sm_format_bpp_code(col_imgs[i]->format);
        const uint32_t bpp = sm_format_bpp(col_imgs[i]->format);
        if (bc == 3u && clear_words[i][0] != 0u) return false;
        if (bc == 4u && (clear_words[i][0] & 0xFFFFu) != (clear_words[i][0] >> 16u)) return false;
        if (col_imgs[i]->attach_bda == 0ULL || (col_imgs[i]->attach_bda & 3ULL) != 0ULL) return false;
        if (col_imgs[i]->linear_aliased && (col_imgs[i]->row_pitch_bytes == 0u || (bpp > 0u && (col_imgs[i]->row_pitch_bytes & (bpp - 1u)) != 0u)))
            return false;
        const uint64_t bytes = col_imgs[i]->linear_aliased
                               ? ((uint64_t)col_imgs[i]->row_pitch_bytes * H_px)
                               : (((total_px * bpp) + 3ULL) & ~3ULL);
        if (bytes == 0ULL || (bytes & 3ULL) != 0ULL || bytes > kMaxClearBytes) return false;
        col_bytes[i] = bytes;
        col_bc[i] = bc;
    }
    if ((clear_mask & 256u) && dep_img) {
        if (dep_img->attach_bda == 0ULL || (dep_img->attach_bda & 3ULL) != 0ULL || total_px * 4ULL > kMaxClearBytes) return false;
        if (dep_img->hiz_buf && (dep_img->hiz_bda == 0ULL || (dep_img->hiz_bda & 3ULL) != 0ULL)) return false;
    }
    auto& CS = dev->rast.slot(scb->cur_rast_slot);
    if ((clear_mask & 512u) && (CS.vis_bda == 0ULL || (CS.vis_bda & 3ULL) != 0ULL || CS.tile_count_bda == 0ULL || (CS.tile_count_bda & 3ULL) != 0ULL || total_px * 8ULL > kMaxClearBytes))
        return false;
    if ((clear_mask & 1024u) && dep_img && dep_img->stencil_buf && (dep_img->stencil_bda == 0ULL || (dep_img->stencil_bda & 3ULL) != 0ULL || total_px * 4ULL > kMaxClearBytes))
        return false;

    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.clear_bda_pipe);
    for (uint32_t i = 0u; i < SM_MAX_MRT; ++i) {
        if (!(clear_mask & (1u << i)) || !col_imgs[i]) continue;
        if (col_bc[i] == 1u) {
            dispatch_glsl_bda_clear(scb, col_imgs[i]->attach_bda, col_bytes[i],
                                    clear_words[i][0], clear_words[i][1], clear_words[i][0], clear_words[i][1]);
        } else if (col_bc[i] == 2u) {
            dispatch_glsl_bda_clear(scb, col_imgs[i]->attach_bda, col_bytes[i],
                                    clear_words[i][0], clear_words[i][1], clear_words[i][2], clear_words[i][3]);
        } else {
            const uint32_t w0 = clear_words[i][0];
            dispatch_glsl_bda_clear(scb, col_imgs[i]->attach_bda, col_bytes[i], w0, w0, w0, w0);
        }
    }
    if ((clear_mask & 256u) && dep_img) {
        uint32_t dbits = 0u;
        memcpy(&dbits, &clear_depth, 4);
        dispatch_glsl_bda_clear(scb, dep_img->attach_bda, total_px * 4ULL, dbits, dbits, dbits, dbits);
        if (dep_img->hiz_buf && dep_img->hiz_bda) {
            dispatch_glsl_bda_clear(scb, dep_img->hiz_bda, (uint64_t)clr_tx * clr_ty * 8ULL, dbits, dbits, dbits, dbits);
        }
    }
    if (clear_mask & 512u) {
        dispatch_glsl_bda_clear(scb, CS.vis_bda, total_px * 8ULL, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        const uint64_t tc_bytes = (uint64_t)(clr_tx * clr_ty * 2u + 8u) * 4ULL;
        dispatch_glsl_bda_clear(scb, CS.tile_count_bda, tc_bytes, 0u, 0u, 0u, 0u);
    }
    if ((clear_mask & 1024u) && dep_img && dep_img->stencil_buf && dep_img->stencil_bda) {
        const uint32_t sv = clear_stencil & 0xFFu;
        dispatch_glsl_bda_clear(scb, dep_img->stencil_bda, total_px * 4ULL, sv, sv, sv, sv);
    }
    return true;
}

bool sm_try_glsl_bda_clear_u32_range(SmCommandBuffer* scb,
                                     uint64_t dst_bda,
                                     uint64_t byte_size,
                                     uint32_t value) {
    auto* dev = scb->dev;
#ifdef VK_EXT_descriptor_buffer
    if (scb->db_bound_count > 0u || scb->comp_db_set_mask != 0u || scb->comp_db_embedded_mask != 0u) return false;
#endif
    if (!dev->has_bda || dev->rast.clear_bda_pipe == VK_NULL_HANDLE || dev->rast.clear_bda_pl == VK_NULL_HANDLE) return false;
    if (dst_bda == 0ULL || (dst_bda & 3ULL) != 0ULL || byte_size == 0ULL || (byte_size & 3ULL) != 0ULL ||
        byte_size > (uint64_t)0xFFFFFFFFULL * 4ULL) return false;
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.clear_bda_pipe);
    dispatch_glsl_bda_clear(scb, dst_bda, byte_size, value, value, value, value);
    return true;
}

bool sm_try_glsl_bda_copy_buf(SmCommandBuffer* scb,
                              uint64_t src_bda,
                              uint64_t dst_bda,
                              uint64_t byte_size) {
    auto* dev = scb->dev;
#ifdef VK_EXT_descriptor_buffer
    if (scb->db_bound_count > 0u || scb->comp_db_set_mask != 0u || scb->comp_db_embedded_mask != 0u) return false;
#endif
    if (!dev->has_bda || dev->rast.bda_copy_pipe == VK_NULL_HANDLE || dev->rast.bda_copy_pl == VK_NULL_HANDLE) return false;
    if (src_bda == 0ULL || dst_bda == 0ULL || byte_size == 0ULL) return false;
    if (((src_bda | dst_bda | byte_size) & 3ULL) != 0ULL || byte_size > (uint64_t)0xFFFFFFFFULL * 4ULL) return false;
    const uint64_t align_or = src_bda | dst_bda | byte_size;
    const uint64_t n_items = ((align_or & 15ULL) == 0ULL) ? (byte_size >> 4u) : (byte_size >> 2u);
    const uint32_t max_g = std::max(1u, sm_get_persistent_wgs(dev));
    const uint32_t grid = (uint32_t)std::max<uint64_t>(1ULL, std::min<uint64_t>((n_items + 255ULL) >> 8u, max_g));
    SmBdaCopyPC pc = { src_bda, dst_bda, byte_size, 0u, 0u };
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.bda_copy_pipe);
    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.bda_copy_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    dev->fn.CmdDispatch(scb->real_cb, grid, 1u, 1u);
    return true;
}

bool sm_try_glsl_bda_copy_batch(SmCommandBuffer* scb,
                                uint64_t src_bda,
                                uint64_t dst_bda,
                                const VkBufferCopy* regions,
                                uint32_t count) {
    static_assert(sizeof(VkBufferCopy) == 24u && offsetof(VkBufferCopy, srcOffset) == 0u &&
                  offsetof(VkBufferCopy, dstOffset) == 8u && offsetof(VkBufferCopy, size) == 16u,
                  "VkBufferCopy layout must match smrast_bda_copy.comp (24 bytes)");
    auto* dev = scb->dev;
    auto& R = dev->rast;
#ifdef VK_EXT_descriptor_buffer
    if (scb->db_bound_count > 0u || scb->comp_db_set_mask != 0u || scb->comp_db_embedded_mask != 0u) return false;
#endif
    if (!dev->has_bda || R.bda_copy_pipe == VK_NULL_HANDLE || R.bda_copy_pl == VK_NULL_HANDLE ||
        !R.copy_desc_ptr || R.copy_desc_bda == 0ULL) return false;
    if (src_bda == 0ULL || dst_bda == 0ULL || !regions || count == 0u || count > (SmRasterEngine::MAX_COPY_DESCS >> 2u)) return false;
    const uint32_t base = sm_ring_alloc_range(dev, R.copy_desc_ring, count);
    memcpy(R.copy_desc_ptr + base, regions, (size_t)count * sizeof(VkBufferCopy));
    const uint64_t desc_bda = R.copy_desc_bda + (uint64_t)base * sizeof(VkBufferCopy);
    const uint32_t grid = (count + 7u) >> 3u;
    SmBdaCopyPC pc = { src_bda, dst_bda, desc_bda, count, 0u };
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, R.bda_copy_pipe);
    dev->fn.CmdPushConstants(scb->real_cb, R.bda_copy_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    dev->fn.CmdDispatch(scb->real_cb, grid, 1u, 1u);
    return true;
}

bool sm_try_glsl_bda_copy_batch_abs(SmCommandBuffer* scb,
                                    const VkBufferCopy* abs_regions,
                                    uint32_t count) {
    static_assert(sizeof(VkBufferCopy) == 24u && offsetof(VkBufferCopy, srcOffset) == 0u &&
                  offsetof(VkBufferCopy, dstOffset) == 8u && offsetof(VkBufferCopy, size) == 16u,
                  "VkBufferCopy layout must match smrast_bda_copy.comp (24 bytes)");
    auto* dev = scb->dev;
    auto& R = dev->rast;
#ifdef VK_EXT_descriptor_buffer
    if (scb->db_bound_count > 0u || scb->comp_db_set_mask != 0u || scb->comp_db_embedded_mask != 0u) return false;
#endif
    if (!dev->has_bda || R.bda_copy_pipe == VK_NULL_HANDLE || R.bda_copy_pl == VK_NULL_HANDLE ||
        !R.copy_desc_ptr || R.copy_desc_bda == 0ULL) return false;
    if (!abs_regions || count == 0u || count > (SmRasterEngine::MAX_COPY_DESCS >> 2u)) return false;
    const uint32_t base = sm_ring_alloc_range(dev, R.copy_desc_ring, count);
    memcpy(R.copy_desc_ptr + base, abs_regions, (size_t)count * sizeof(VkBufferCopy));
    const uint64_t desc_bda = R.copy_desc_bda + (uint64_t)base * sizeof(VkBufferCopy);
    const uint32_t grid = (count + 7u) >> 3u;
    SmBdaCopyPC pc = { 0ULL, 0ULL, desc_bda, count, 0u };
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, R.bda_copy_pipe);
    dev->fn.CmdPushConstants(scb->real_cb, R.bda_copy_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    dev->fn.CmdDispatch(scb->real_cb, grid, 1u, 1u);
    return true;
}

void sm_begin_pass_clear_mrt(SmCommandBuffer* scb, SmImage* col_imgs[SM_MAX_MRT], SmImage* dep_img,
                                    uint32_t W, uint32_t H, uint32_t clear_mask,
                                    const uint32_t clear_words[SM_MAX_MRT][4], float clear_depth, uint32_t clear_stencil,
                                    const uint32_t clear_rect[4]) {
    auto* dev = scb->dev;
    const uint32_t rslot = scb->cur_rast_slot;
    bool is_partial = (clear_rect != nullptr && clear_rect[2] > clear_rect[0] && clear_rect[3] > clear_rect[1]);
    SM_GRAPH("RP_BEGIN(cb=%p slot=%u %ux%u clr=0x%x dep=%p(lay=%d/%u mip=%d lin=%d) col0=%p(lay=%d/%u mip=%d lin=%d))",
             (void*)scb, rslot, W, H, clear_mask,
             (void*)dep_img, dep_img ? dep_img->attach_layer : -1, dep_img ? dep_img->array_layers : 0u,
             dep_img ? dep_img->attach_mip : -1, dep_img ? (int)dep_img->linear_aliased : 0,
             (void*)col_imgs[0], col_imgs[0] ? col_imgs[0]->attach_layer : -1, col_imgs[0] ? col_imgs[0]->array_layers : 0u,
             col_imgs[0] ? col_imgs[0]->attach_mip : -1, col_imgs[0] ? (int)col_imgs[0]->linear_aliased : 0);
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
        if (col_imgs[i]) {
            sm_ensure_image_attach_buf(dev, col_imgs[i]);
            if (clear_mask & (1u << i)) {
                col_imgs[i]->attach_dirty = true;
                scb->pass_wrote_col[i] = true;
            }
        }
    }
    uint32_t clr_tx = (W + 15u) / 16u;
    uint32_t clr_ty = (H + 15u) / 16u;
    if (dep_img) {
        sm_ensure_image_attach_buf(dev, dep_img);
        if (dep_img->has_stencil && dep_img->stencil_buf == VK_NULL_HANDLE) sm_ensure_image_stencil_buf(dev, dep_img);
        if (clear_mask & 256u) {
            dep_img->attach_dirty = true;
            scb->pass_wrote_dep = true;
        }
        if (clear_mask & 1024u) { dep_img->stencil_dirty = true; scb->pass_wrote_stn = true; }
    }

    if (g_sm_prof_en) g_sm_prof.rp_begins.fetch_add(1, std::memory_order_relaxed);
    if (clear_mask == 0u) {
        if (g_sm_prof_en) g_sm_prof.rp_skip_clears.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    sm_ensure_slot_vis_ready(scb, W, H, rslot);
    auto& S = dev->rast.slot(rslot);
    if (!scb->wave_rt_jobs.empty()) {
        if (is_partial) {
            SmImage* clr_cols[SM_MAX_MRT] = {nullptr};
            for (uint32_t i = 0; i < SM_MAX_MRT; ++i)
                if (clear_mask & (1u << i)) clr_cols[i] = col_imgs[i];
            SmImage* clr_dep = (clear_mask & (256u | 1024u)) ? dep_img : nullptr;
            int16_t ctx0 = (int16_t)(clear_rect[0] >> 4);
            int16_t cty0 = (int16_t)(clear_rect[1] >> 4);
            int16_t ctx1 = (int16_t)((clear_rect[2] + 15u) >> 4);
            int16_t cty1 = (int16_t)((clear_rect[3] + 15u) >> 4);
            sm_wave_flush_if_rt_overlap(scb, clr_dep, clr_cols, ctx0, cty0, ctx1, cty1);
        } else {
            for (uint32_t i = 0; i < SM_MAX_MRT; ++i)
                if ((clear_mask & (1u << i)) && col_imgs[i]) sm_wave_flush_if_img(scb, col_imgs[i], "clear_col");
            if ((clear_mask & (256u | 1024u)) && dep_img) sm_wave_flush_if_img(scb, dep_img, "clear_dep");
        }
    }
    // Update dep_img Hi-Z metadata AFTER flushing any pending WaveRT jobs on dep_img
    // (otherwise a flushed WaveRT job's hiz_update re-arms hiz_has_occluders = true right before the Clear!).
    if (dep_img && (clear_mask & 256u)) {
        if (is_partial) {
            dep_img->hiz_valid = false;
        } else if (dep_img->hiz_buf) {
            dep_img->hiz_valid = true;
            dep_img->hiz_has_occluders = false;
            dep_img->hiz_tx = clr_tx;
            dep_img->hiz_ty = clr_ty;
        }
    }
    if (g_sm_prof_en) g_sm_prof.rp_clears.fetch_add(1, std::memory_order_relaxed);
    SmXrayGpuScope _xg_clr(scb, 6, "Clear(%ux%u mask=0x%x)", W, H, clear_mask);

    bool can_dma_clear = (!is_partial && (clear_mask & 512u) == 0u);
    const bool glsl_bda_clr_ok = (dev->has_bda && dev->rast.clear_bda_pipe != VK_NULL_HANDLE);
    bool can_tma_fast  = (!is_partial && (clear_mask & 512u) == 0u && ((dev->hopper.ready && dev->hopper.use_tma_clear) || glsl_bda_clr_ok));
    SmImage* clr_rg_imgs[10];
    uint16_t clr_rg_mips[10];
    uint16_t clr_rg_lays[10];
    uint32_t clr_rg_cnt = 0u;
    bool clr_rg_ok = true;
    if (can_dma_clear || can_tma_fast) {
        for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
            if (!(clear_mask & (1u << i)) || !col_imgs[i]) continue;
            if (!sm_img_rg_alias_trackable(col_imgs[i])) clr_rg_ok = false;
            else if (clr_rg_cnt < 10u) { clr_rg_imgs[clr_rg_cnt] = col_imgs[i]; clr_rg_mips[clr_rg_cnt] = 0xFFFFu; clr_rg_lays[clr_rg_cnt] = 0xFFFFu; clr_rg_cnt++; }
            uint32_t bc = sm_format_bpp_code(col_imgs[i]->format);
            if (bc == 1u && clear_words[i][0] != clear_words[i][1]) { can_dma_clear = false; }
            if (bc == 2u && (clear_words[i][0] != clear_words[i][1] || clear_words[i][0] != clear_words[i][2] || clear_words[i][0] != clear_words[i][3])) { can_dma_clear = false; }
            if (bc == 3u || bc == 4u) {
                uint32_t w = clear_words[i][0];
                if (bc == 3u && w != 0u) { can_dma_clear = false; can_tma_fast = false; }
                if (bc == 4u && (w & 0xFFFFu) != (w >> 16u)) { can_dma_clear = false; can_tma_fast = false; }
            }
        }
        if ((clear_mask & (256u | 1024u)) && dep_img) {
            if (!sm_img_rg_alias_trackable(dep_img)) clr_rg_ok = false;
            else if (clr_rg_cnt < 10u) { clr_rg_imgs[clr_rg_cnt] = dep_img; clr_rg_mips[clr_rg_cnt] = 0xFFFFu; clr_rg_lays[clr_rg_cnt] = 0xFFFFu; clr_rg_cnt++; }
        }
    }
    // Wave 3D-3 / 3H-6: Prefer Pure-Compute Hopper TMA Clear BEFORE CmdFillBuffer -> 0 TRANSFER barriers & RG-tracked disjoint Clear/Quad overlap!
    if (can_tma_fast) {
        static const bool kNoRgBarElideClr = (false);
        bool clr_xfer_haz = scb->barriers.xfer_for(smrast::icd::kStageCompute) && scb->barriers.xfer_img_dirty;
        bool need_clr_bar = (kNoRgBarElideClr || !clr_rg_ok || clr_xfer_haz || scb->barriers.comp_img_unknown);
        if (!need_clr_bar && scb->barriers.comp_for(smrast::icd::kStageCompute)) {
            for (uint32_t c = 0u; c < clr_rg_cnt && !need_clr_bar; ++c)
                { auto _cm = sm_img_mem_span(clr_rg_imgs[c]); need_clr_bar = scb->barriers.has_comp_img_conflict(clr_rg_imgs[c], 0u, 0xFFFFu, 0u, 0xFFFFu, true, &_cm); }
        }
        if (need_clr_bar) emit_compute_ready_barrier(scb);
        if (sm_hopper_try_clear(scb, col_imgs, dep_img, W, H, clear_mask, clear_words, clear_depth, clear_stencil, is_partial, clear_rect) ||
            sm_try_glsl_bda_clear(scb, col_imgs, dep_img, W, H, clear_mask, clear_words, clear_depth, clear_stencil, is_partial)) {
            scb->comp_state_dirty = true;
            if (!kNoRgBarElideClr && clr_rg_ok)
                sm_cb_mark_comp_tracked_multi(scb, clr_rg_imgs, clr_rg_mips, clr_rg_lays, clr_rg_cnt, nullptr, 0u, false);
            else
                sm_cb_mark_comp(scb);
            return;
        }
    }
    if (can_dma_clear) {
        emit_compute_barrier(scb);
        for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
            if ((clear_mask & (1u << i)) && col_imgs[i] && col_imgs[i]->attach_buf) {
                VkDeviceSize bpp = sm_format_bpp(col_imgs[i]->format);
                VkDeviceSize fsz = col_imgs[i]->linear_aliased
                                   ? (col_imgs[i]->row_pitch_bytes * H)
                                   : (((VkDeviceSize)W * H * bpp + 3ULL) & ~3ULL);
                dev->fn.CmdFillBuffer(scb->real_cb, col_imgs[i]->attach_buf, 0, fsz, clear_words[i][0]);
            }
        }
        if ((clear_mask & 256u) && dep_img && dep_img->attach_buf) {
            uint32_t dbits = 0u; memcpy(&dbits, &clear_depth, 4);
            dev->fn.CmdFillBuffer(scb->real_cb, dep_img->attach_buf, 0, (VkDeviceSize)W * H * 4ULL, dbits);
            if (dep_img->hiz_buf)
                dev->fn.CmdFillBuffer(scb->real_cb, dep_img->hiz_buf, 0, (VkDeviceSize)clr_tx * clr_ty * 8ULL, dbits);
        }
        if ((clear_mask & 1024u) && dep_img && dep_img->stencil_buf) {
            dev->fn.CmdFillBuffer(scb->real_cb, dep_img->stencil_buf, 0, (VkDeviceSize)W * H * 4ULL, clear_stencil & 0xFFu);
        }
        sm_cb_mark_xfer(scb);
        return;
    }

    // Hopper TMA Async Bulk Clear Fast-Path (zero descriptor sets, 4TB/s HBM3 TMA bulk stores!)
    emit_compute_ready_barrier(scb);
    if (sm_hopper_try_clear(scb, col_imgs, dep_img, W, H, clear_mask, clear_words, clear_depth, clear_stencil, is_partial, clear_rect) ||
        sm_try_glsl_bda_clear(scb, col_imgs, dep_img, W, H, clear_mask, clear_words, clear_depth, clear_stencil, is_partial)) {
        scb->comp_state_dirty = true;
        sm_cb_mark_comp(scb);
        return;
    }

    uint32_t cslot = 0;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        cslot = dev->rast.clear_cursor % SmRasterEngine::MAX_AUX_SLOTS;
        dev->rast.clear_cursor++;

        auto* cubo = reinterpret_cast<SmClearUBO*>((uint8_t*)dev->rast.clr_ubo_ptr + cslot * sizeof(SmClearUBO));
        cubo->width = W;
        cubo->height = H;
        cubo->clear_mask = clear_mask;
        cubo->clear_depth = clear_depth;
        cubo->clear_stencil = clear_stencil & 0xFFu;
        cubo->tiles_x = clr_tx;
        cubo->tiles_y = clr_ty;
        cubo->hiz_en  = (!is_partial && dep_img && dep_img->hiz_buf) ? 1u : 0u;
        for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
            cubo->rt_bpp_code[i] = col_imgs[i] ? sm_format_bpp_code(col_imgs[i]->format) : 0u;
            cubo->rt_stride_px[i] = (col_imgs[i] && col_imgs[i]->linear_aliased) ? col_imgs[i]->row_stride_px : W;
            for (uint32_t k = 0; k < 4; ++k) cubo->rt_clear[i][k] = clear_words[i][k];
        }
        if (is_partial) {
            cubo->clear_rect[0] = clear_rect[0]; cubo->clear_rect[1] = clear_rect[1];
            cubo->clear_rect[2] = clear_rect[2]; cubo->clear_rect[3] = clear_rect[3];
        } else {
            cubo->clear_rect[0] = cubo->clear_rect[1] = cubo->clear_rect[2] = cubo->clear_rect[3] = 0u;
        }

        VkDescriptorBufferInfo bi[14];
        for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
            bi[i] = {col_imgs[i] ? col_imgs[i]->attach_buf : dev->rast.dummy_buf, 0, VK_WHOLE_SIZE};
        }
        bi[8]  = {dep_img ? dep_img->attach_buf : dev->rast.dummy_buf, 0, VK_WHOLE_SIZE};
        bi[9]  = {S.vis_buf, 0, VK_WHOLE_SIZE};
        bi[10] = {(dep_img && dep_img->stencil_buf) ? dep_img->stencil_buf : dev->rast.dummy_buf, 0, VK_WHOLE_SIZE};
        bi[11] = {dev->rast.clr_ubo_buf, cslot * sizeof(SmClearUBO), sizeof(SmClearUBO)};
        bi[12] = {(dep_img && dep_img->hiz_buf) ? dep_img->hiz_buf : dev->rast.dummy_buf, 0, VK_WHOLE_SIZE};
        bi[13] = {S.tile_count_buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet ws[14];
        for (uint32_t i = 0; i < 14; ++i) {
            ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.clear_ds[cslot], i, 0, 1,
                     (i == 11) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[i]};
        }
        dev->fn.UpdateDescriptorSets(dev->real_dev, 14, ws, 0, nullptr);
    }

    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.clear_pipe);
    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.clear_pl, 0, 1, &dev->rast.clear_ds[cslot], 0, nullptr);
    uint32_t dw = is_partial ? (clear_rect[2] - clear_rect[0]) : W;
    uint32_t dh = is_partial ? (clear_rect[3] - clear_rect[1]) : H;
    dev->fn.CmdDispatch(scb->real_cb, (dw + 15u) / 16u, (dh + 15u) / 16u, 1);
    scb->comp_state_dirty = true;
    sm_cb_mark_comp(scb);
}

static void sm_sync_audit_rec(const char* dir, const SmImage* img) {
    static const bool kSyncAudit = (sm_config().sync_audit);
    if (!__builtin_expect(kSyncAudit, 0) || !img) return;
    static std::mutex s_mtx;
    static std::unordered_map<std::string, uint32_t> s_cnt;
    static uint32_t s_tot = 0u;
    char key[96];
    snprintf(key, sizeof(key), "%s %ux%u fmt=%d m=%u l=%u t=%d u=0x%x ag=%d",
             dir, img->extent.width, img->extent.height, (int)img->format,
             img->mip_levels, img->array_layers, (int)img->image_type,
             (unsigned)img->usage, (int)sm_img_always_general(img));
    std::lock_guard<std::mutex> lk(s_mtx);
    s_cnt[key]++;
    if ((++s_tot % 4000u) == 0u) {
        std::vector<std::pair<uint32_t, std::string>> v;
        v.reserve(s_cnt.size());
        for (const auto& kv : s_cnt) v.push_back({kv.second, kv.first});
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
        fprintf(stderr, "[SmSyncAudit] total=%u top12:\n", s_tot);
        for (size_t i = 0; i < v.size() && i < 12u; ++i)
            fprintf(stderr, "  %6u | %s\n", v[i].first, v[i].second.c_str());
        fflush(stderr);
    }
}

struct SmImgSyncPC {
    uint32_t buf_lo, buf_hi, w, h, d, z_off, wpp, dir;
};

static VkDescriptorSet sm_get_img_sync_ds(SmDevice* dev, VkImageView view) {
    auto& R = dev->rast;
    if (R.img_sync_ds.empty() || !view) return VK_NULL_HANDLE;
    const uint64_t key = (uint64_t)(uintptr_t)view;
    {
        std::shared_lock<std::shared_mutex> lk(R.ds_pool_mtx);
        auto it = R.img_sync_ds_cache.find(key);
        if (it != R.img_sync_ds_cache.end()) return it->second;
    }
    std::unique_lock<std::shared_mutex> lk(R.ds_pool_mtx);
    auto it = R.img_sync_ds_cache.find(key);
    if (it != R.img_sync_ds_cache.end()) return it->second;
    if (R.img_sync_ds_cache.size() >= SmRasterEngine::MAX_AUX_SLOTS) R.img_sync_ds_cache.clear();
    uint32_t slot = R.img_sync_cursor++ % (uint32_t)R.img_sync_ds.size();
    VkDescriptorSet ds = R.img_sync_ds[slot];
    VkDescriptorImageInfo dii{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0u, 0u, 1u,
                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dii, nullptr, nullptr};
    dev->fn.UpdateDescriptorSets(dev->real_dev, 1u, &wds, 0u, nullptr);
    R.img_sync_ds_cache.emplace(key, ds);
    return ds;
}

struct SmImgSyncDispatch {
    SmImage* img = nullptr;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    uint64_t bda = 0;
    uint32_t w = 0, h = 0, d = 1, z_off = 0, wpp = 0, dir = 0;
    bool is_3d = false;
};

static bool sm_try_build_img_sync(SmDevice* dev, SmImage* img, uint64_t buf_bda,
                                  uint32_t mip, uint32_t layer, uint32_t w, uint32_t h, uint32_t d,
                                  uint32_t dir, SmImgSyncDispatch& out) {
    if (!dev || !img || !img->compute_sync_ok || !sm_img_always_general(img) || buf_bda == 0ULL) return false;
    if (w == 0u || h == 0u || d == 0u) return false;
    VkFormat raw_fmt = sm_raw_uint_sync_fmt(img->format);
    if (raw_fmt == VK_FORMAT_UNDEFINED) return false;
    const uint32_t wpp = sm_format_exact_bpp(img->format) >> 2u;
    if (wpp != 1u && wpp != 2u && wpp != 4u) return false;
    const bool is_3d = (img->image_type == VK_IMAGE_TYPE_3D);
    if (!is_3d && d > 1u) return false;
    VkPipeline pipe = is_3d ? dev->rast.img_sync_3d_pipe : dev->rast.img_sync_2d_pipe;
    if (!pipe || !dev->rast.img_sync_pl) return false;
    VkImageView view = sm_get_compute_sync_view(dev, img, raw_fmt, mip, layer, is_3d);
    if (!view) return false;
    VkDescriptorSet ds = sm_get_img_sync_ds(dev, view);
    if (!ds) return false;
    out = {img, pipe, ds, buf_bda, w, h, d, is_3d ? layer : 0u, wpp, dir, is_3d};
    return true;
}

static void sm_exec_img_sync_batch(SmCommandBuffer* scb, const SmImgSyncDispatch* jobs, uint32_t n) {
    if (n == 0u) return;
    auto* dev = scb->dev;
    for (uint32_t i = 0u; i < n; ++i) sm_ensure_always_general_inited(scb, jobs[i].img);
    if (scb->barriers.xfer_for(smrast::icd::kStageCompute)) emit_xfer_to_compute_barrier(scb);
    emit_pure_compute_barrier(scb);
    VkPipeline cur_pipe = VK_NULL_HANDLE;
    for (uint32_t i = 0u; i < n; ++i) {
        const auto& j = jobs[i];
        if (j.pipe != cur_pipe) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, j.pipe);
            cur_pipe = j.pipe;
        }
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.img_sync_pl, 0u, 1u, &j.ds, 0u, nullptr);
        SmImgSyncPC pc{(uint32_t)(j.bda & 0xFFFFFFFFULL), (uint32_t)(j.bda >> 32), j.w, j.h, j.d, j.z_off, j.wpp, j.dir};
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.img_sync_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        if (j.is_3d)
            dev->fn.CmdDispatch(scb->real_cb, (j.w + 7u) / 8u, (j.h + 7u) / 8u, (j.d + 3u) / 4u);
        else
            dev->fn.CmdDispatch(scb->real_cb, (j.w + 15u) / 16u, (j.h + 15u) / 16u, 1u);
    }
    sm_cb_mark_comp(scb);
    emit_pure_compute_barrier(scb);
    scb->comp_state_dirty = true;
}

void sm_sync_image_to_attach(SmCommandBuffer* scb, SmImage* img, VkImageLayout cur_layout, uint32_t mip, uint32_t layer) {
    if (!img || !img->real_img || img->extent.width == 0 || img->extent.height == 0) return;
    if (img->linear_aliased) {
        // v0.8/v1.6/v28 Zero-Copy: real_img & attach_buf share identical physical VkDeviceMemory!
        if (scb->barriers.xfer_for(smrast::icd::kStageCompute)) emit_xfer_to_compute_barrier(scb);
        else if (scb->barriers.comp_for(smrast::icd::kStageCompute)) emit_pure_compute_barrier(scb);
        img->attach_dirty = true;
        img->attach_mip = 0;
        img->attach_layer = 0;
        return;
    }
    sm_wave_flush_if_img(scb, img);
    if (g_sm_prof_en) g_sm_prof.sync_i2a.fetch_add(1, std::memory_order_relaxed);
    sm_sync_audit_rec("I2A", img);
    SM_GRAPH("SYNC_I2A(cb=%p img=%p %ux%u lay=%u/%u mip=%u)",
             (void*)scb, (void*)img, img->extent.width >> mip, img->extent.height >> mip, layer, img->array_layers, mip);
    SmXrayGpuScope _xg_i2a(scb, 5, "SyncI2A(%ux%u fmt=%d m=%u/%u l=%u/%u t=%d)",
                           img->extent.width >> mip, img->extent.height >> mip, (int)img->format,
                           mip, img->mip_levels, layer, img->array_layers, (int)img->image_type);
    sm_ensure_image_attach_buf(scb->dev, img);
    auto* dev = scb->dev;
    uint32_t mw = std::max(1u, img->extent.width >> mip);
    uint32_t mh = std::max(1u, img->extent.height >> mip);
    bool is_3d = (img->image_type == VK_IMAGE_TYPE_3D);
    uint32_t bar_lay = is_3d ? 0u : layer;
    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, bar_lay, 1};
    bic.imageOffset = {0, 0, is_3d ? (int32_t)layer : 0};
    bic.imageExtent = {mw, mh, 1};
    SmImgSyncDispatch cjob{};
    if (sm_try_build_img_sync(dev, img, img->attach_bda, mip, layer, mw, mh, 1u, 1u, cjob)) {
        sm_exec_img_sync_batch(scb, &cjob, 1u);
        img->attach_dirty = true;
        img->attach_mip = (int32_t)mip;
        img->attach_layer = (int32_t)layer;
        if (img->is_depth) img->hiz_valid = false;
        return;
    }
    if (sm_img_always_general(img)) {
        sm_ensure_always_general_inited(scb, img);
        emit_compute_barrier(scb);
        dev->fn.CmdCopyImageToBuffer(scb->real_cb, img->real_img, VK_IMAGE_LAYOUT_GENERAL, img->attach_buf, 1, &bic);
        VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
        dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, 1, &post_mb, 0, nullptr, 0, nullptr);
    } else {
        VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            sanitize_layout(cur_layout), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_img,
            {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, bar_lay, 1}};
        dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, 0, nullptr, 0, nullptr, 1, &bar);
        dev->fn.CmdCopyImageToBuffer(scb->real_cb, img->real_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img->attach_buf, 1, &bic);
        // v1.6 Single merged post-barrier (eliminates duplicate back-to-back emit_compute_barrier on every SyncI2A!)
        VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
        bar.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT; bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; bar.newLayout = sanitize_layout(cur_layout);
        dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, 1, &post_mb, 0, nullptr, 1, &bar);
    }
    sm_cb_clear_xfer(scb);
    img->attach_dirty = true;
    img->attach_mip = (int32_t)mip;
    img->attach_layer = (int32_t)layer;
    if (img->is_depth) img->hiz_valid = false;
}


void sm_sync_images_to_attach_batch(SmCommandBuffer* scb, const SmI2AJob* jobs, uint32_t count) {
    if (count == 0u) return;
    if (count == 1u) {
        sm_sync_image_to_attach(scb, jobs[0].img, jobs[0].cur_layout, jobs[0].mip, jobs[0].layer);
        return;
    }
    auto* dev = scb->dev;
    SmI2AJob active[12];
    uint32_t n = 0u;
    // Flush pending WaveRT jobs referencing any target image first, and check for duplicate images.
    for (uint32_t i = 0u; i < count && n < 12u; ++i) {
        SmImage* img = jobs[i].img;
        if (!img || !img->real_img || img->extent.width == 0 || img->extent.height == 0) continue;
        if (img->linear_aliased) continue;
        sm_wave_flush_if_img(scb, img);
    }
    for (uint32_t i = 0u; i < count && n < 12u; ++i) {
        SmImage* img = jobs[i].img;
        if (!img || !img->real_img || img->extent.width == 0 || img->extent.height == 0) continue;
        if (img->linear_aliased) {
            if (scb->barriers.xfer_for(smrast::icd::kStageCompute)) emit_xfer_to_compute_barrier(scb);
            else if (scb->barriers.comp_for(smrast::icd::kStageCompute)) emit_pure_compute_barrier(scb);
            img->attach_dirty = true;
            img->attach_mip = 0;
            img->attach_layer = 0;
            continue;
        }
        bool dup_same = false;
        for (uint32_t j = 0u; j < n; ++j) {
            if (active[j].img == img) {
                if (active[j].mip == jobs[i].mip && active[j].layer == jobs[i].layer) {
                    dup_same = true;
                    break;
                }
                // Different subresources of the same SmImage cannot share one attach_buf concurrently.
                for (uint32_t k = 0u; k < count; ++k)
                    sm_sync_image_to_attach(scb, jobs[k].img, jobs[k].cur_layout, jobs[k].mip, jobs[k].layer);
                return;
            }
        }
        if (dup_same) continue;
        sm_ensure_image_attach_buf(dev, img);
        active[n++] = jobs[i];
    }
    if (n == 0u) return;
    if (n == 1u) {
        sm_sync_image_to_attach(scb, active[0].img, active[0].cur_layout, active[0].mip, active[0].layer);
        return;
    }
    if (g_sm_prof_en) g_sm_prof.sync_i2a.fetch_add(n, std::memory_order_relaxed);
    for (uint32_t ii = 0u; ii < n; ++ii) sm_sync_audit_rec("I2A", active[ii].img);
    SmXrayGpuScope _xg_i2a(scb, 5, "SyncI2ABatch(n=%u %ux%u fmt=%d)",
                           n, active[0].img->extent.width >> active[0].mip,
                           active[0].img->extent.height >> active[0].mip, (int)active[0].img->format);
    SmImgSyncDispatch cjobs[12];
    uint32_t ncjobs = 0u;
    uint32_t nrem = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        SmImage* img = active[i].img;
        uint32_t mw = std::max(1u, img->extent.width >> active[i].mip);
        uint32_t mh = std::max(1u, img->extent.height >> active[i].mip);
        SmImgSyncDispatch cj{};
        if (sm_try_build_img_sync(dev, img, img->attach_bda, active[i].mip, active[i].layer, mw, mh, 1u, 1u, cj)) {
            cjobs[ncjobs++] = cj;
            img->attach_dirty = true;
            img->attach_mip = (int32_t)active[i].mip;
            img->attach_layer = (int32_t)active[i].layer;
            if (img->is_depth) img->hiz_valid = false;
        } else {
            active[nrem++] = active[i];
        }
    }
    if (ncjobs > 0u) sm_exec_img_sync_batch(scb, cjobs, ncjobs);
    n = nrem;
    if (n == 0u) return;
    VkImageMemoryBarrier pre[12], post[12];
    uint32_t npre = 0u, npost = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        SmImage* img = active[i].img;
        bool is_3d = (img->image_type == VK_IMAGE_TYPE_3D);
        uint32_t bar_lay = is_3d ? 0u : active[i].layer;
        if (sm_img_always_general(img)) {
            if (!img->real_layout_inited) {
                pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_img,
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
                img->real_layout_inited = true;
            }
        } else {
            VkImageLayout sl = sanitize_layout(active[i].cur_layout);
            pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                sl, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_img,
                {VK_IMAGE_ASPECT_COLOR_BIT, active[i].mip, 1, bar_lay, 1}};
            post[npost++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_TRANSFER_READ_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sl,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_img,
                {VK_IMAGE_ASPECT_COLOR_BIT, active[i].mip, 1, bar_lay, 1}};
        }
    }
    // Unconditional memory barrier: protects all attach_buf writes against prior Compute/Transfer
    // reads & writes even when none of the batched images are always_general, and keeps cb_comp_for_xfer=false sound.
    VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1u, &pre_mb,
        0, nullptr, npre, npre ? pre : nullptr);
    for (uint32_t i = 0u; i < n; ++i) {
        SmImage* img = active[i].img;
        uint32_t mw = std::max(1u, img->extent.width >> active[i].mip);
        uint32_t mh = std::max(1u, img->extent.height >> active[i].mip);
        bool is_3d = (img->image_type == VK_IMAGE_TYPE_3D);
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, active[i].mip, is_3d ? 0u : active[i].layer, 1};
        bic.imageOffset = {0, 0, is_3d ? (int32_t)active[i].layer : 0};
        bic.imageExtent = {mw, mh, 1};
        VkImageLayout src_lay = sm_img_always_general(img) ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        dev->fn.CmdCopyImageToBuffer(scb->real_cb, img->real_img, src_lay, img->attach_buf, 1, &bic);
    }
    VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 1, &post_mb, 0, nullptr, npost, npost ? post : nullptr);
    sm_cb_clear_xfer(scb);
    scb->barriers.clear_comp_for_xfer();
    for (uint32_t i = 0u; i < n; ++i) {
        SmImage* img = active[i].img;
        img->attach_dirty = true;
        img->attach_mip = (int32_t)active[i].mip;
        img->attach_layer = (int32_t)active[i].layer;
        if (img->is_depth) img->hiz_valid = false;
    }
}
void sm_flush_deferred_i2a(SmCommandBuffer* scb, uint32_t mask) {
    if (!scb || !scb->in_dyn_rendering) return;
    for (uint32_t i = 0; i < scb->dyn_col_count && i < SM_MAX_MRT; ++i) {
        if ((mask & (1u << i)) && scb->deferred_i2a_col[i]) {
            scb->deferred_i2a_col[i] = false;
            if (scb->dyn_col_imgs[i]) {
                sm_sync_image_to_attach(scb, scb->dyn_col_imgs[i], scb->dyn_col_layout[i], scb->dyn_col_mip[i], scb->dyn_col_lay[i]);
            }
            scb->col_attach_authoritative[i] = true;
        }
    }
}

void sm_sync_attach_to_image(SmCommandBuffer* scb, SmImage* img, VkImageLayout target_layout, uint32_t mip, uint32_t layer) {
    if (!img || img->is_swapchain || !img->real_img || !img->attach_buf) return;
    auto* dev = scb->dev;
    if (img->linear_aliased) {
        // v1.3/v1.6 Zero-Copy Permanent GENERAL Residency: attach_buf IS real_img's dedicated memory!
        if (g_sm_prof_en) g_sm_prof.sync_a2i_skip.fetch_add(1, std::memory_order_relaxed);
        if (!img->real_layout_inited) {
            sm_wave_flush_if_img(scb, img);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                               VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
            VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_img,
                {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            dev->fn.CmdPipelineBarrier(scb->real_cb,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 1, &mb, 0, nullptr, 1, &bar);
            img->real_layout_inited = true;
            scb->barriers.on_external_barrier(true, true, true, true, false, true, true);
        } else {
            emit_compute_ready_barrier(scb);
        }
        return;
    }
    sm_wave_flush_if_img(scb, img);
    if (g_sm_prof_en) g_sm_prof.sync_a2i.fetch_add(1, std::memory_order_relaxed);
    sm_sync_audit_rec("A2I", img);
    uint32_t mw = std::max(1u, img->extent.width >> mip);
    uint32_t mh = std::max(1u, img->extent.height >> mip);
    bool is_3d = (img->image_type == VK_IMAGE_TYPE_3D);
    uint32_t bar_lay = is_3d ? 0u : layer;
    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, bar_lay, 1};
    bic.imageOffset = {0, 0, is_3d ? (int32_t)layer : 0};
    bic.imageExtent = {mw, mh, 1};
    SmImgSyncDispatch cjob{};
    if (sm_try_build_img_sync(dev, img, img->attach_bda, mip, layer, mw, mh, 1u, 0u, cjob)) {
        sm_exec_img_sync_batch(scb, &cjob, 1u);
        return;
    }
    if (sm_img_always_general(img)) {
        sm_ensure_always_general_inited(scb, img);
        VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
        dev->fn.CmdPipelineBarrier(scb->real_cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1, &pre_mb, 0, nullptr, 0, nullptr);
        scb->barriers.clear_comp_for_xfer();
        dev->fn.CmdCopyBufferToImage(scb->real_cb, img->attach_buf, img->real_img, VK_IMAGE_LAYOUT_GENERAL, 1, &bic);
        VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
        dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, 1, &post_mb, 0, nullptr, 0, nullptr);
    } else {
        // v1.6 Single merged pre-barrier (eliminates back-to-back emit_compute_barrier + image barrier!)
        VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
        VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            is_3d ? sanitize_layout(target_layout) : VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_img,
            {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, bar_lay, 1}};
        dev->fn.CmdPipelineBarrier(scb->real_cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1, &pre_mb, 0, nullptr, 1, &bar);
        scb->barriers.clear_comp_for_xfer();
        dev->fn.CmdCopyBufferToImage(scb->real_cb, img->attach_buf, img->real_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
        bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; bar.newLayout = sanitize_layout(target_layout);
        dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, 0, nullptr, 0, nullptr, 1, &bar);
    }
}


void sm_sync_attaches_batch(SmCommandBuffer* scb, const SmSyncJob* jobs, uint32_t count) {
    if (count == 0) return;
    if (!scb->wave_rt_jobs.empty()) {
        for (uint32_t i = 0; i < count; ++i) {
            if (jobs[i].sm_img) sm_wave_flush_if_img(scb, jobs[i].sm_img);
            else { sm_wave_flush_all(scb, 1u); break; }
        }
    }
    auto* dev = scb->dev;
    if (g_sm_prof_en) g_sm_prof.sync_a2i.fetch_add(count, std::memory_order_relaxed);
    for (uint32_t ii = 0u; ii < count; ++ii) sm_sync_audit_rec("A2I", jobs[ii].sm_img);
    SM_GRAPH("SYNC_A2I(cb=%p n=%u %ux%u dst0=%p lay0=%u mip0=%u)",
             (void*)scb, count, jobs[0].mw, jobs[0].mh, (void*)jobs[0].dst_img, jobs[0].layer, jobs[0].mip);
    SmXrayGpuScope _xg_a2i(scb, 4, "SyncA2I(n=%u %ux%u fmt=%d m=%u/%u l=%u/%u t=%d)",
                           count, jobs[0].mw, jobs[0].mh,
                           jobs[0].sm_img ? (int)jobs[0].sm_img->format : -1,
                           jobs[0].mip, jobs[0].sm_img ? jobs[0].sm_img->mip_levels : 0u,
                           jobs[0].layer, jobs[0].sm_img ? jobs[0].sm_img->array_layers : 0u,
                           jobs[0].sm_img ? (int)jobs[0].sm_img->image_type : -1);
    uint32_t n_all = std::min(count, 12u);
    SmImgSyncDispatch cjobs[12];
    uint32_t ncjobs = 0u;
    SmSyncJob rem_jobs[12];
    uint32_t nrem = 0u;
    for (uint32_t i = 0u; i < n_all; ++i) {
        SmImage* si = jobs[i].sm_img;
        SmImgSyncDispatch cj{};
        if (si && jobs[i].src_buf == si->attach_buf &&
            sm_try_build_img_sync(dev, si, si->attach_bda, jobs[i].mip, jobs[i].layer, jobs[i].mw, jobs[i].mh, 1u, 0u, cj)) {
            cjobs[ncjobs++] = cj;
        } else {
            rem_jobs[nrem++] = jobs[i];
        }
    }
    if (ncjobs > 0u) sm_exec_img_sync_batch(scb, cjobs, ncjobs);
    if (nrem == 0u) return;
    jobs = rem_jobs;
    uint32_t n = nrem;
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    VkImageMemoryBarrier pre[12], post[12];
    uint32_t npre = 0u, npost = 0u;
    bool any_gen = false;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t bl = jobs[i].is_3d ? 0u : jobs[i].layer;
        if (jobs[i].sm_img && sm_img_always_general(jobs[i].sm_img)) {
            any_gen = true;
            if (!jobs[i].sm_img->real_layout_inited) {
                pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                               VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, jobs[i].dst_img,
                               {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
                jobs[i].sm_img->real_layout_inited = true;
            }
            continue;
        }
        pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                       jobs[i].is_3d ? sanitize_layout(jobs[i].target_layout) : VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, jobs[i].dst_img,
                       {VK_IMAGE_ASPECT_COLOR_BIT, jobs[i].mip, 1, bl, 1}};
        post[npost++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, sanitize_layout(jobs[i].target_layout),
                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, jobs[i].dst_img,
                         {VK_IMAGE_ASPECT_COLOR_BIT, jobs[i].mip, 1, bl, 1}};
    }
    dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, npre, npre ? pre : nullptr);
    scb->barriers.clear_comp_for_xfer();
    for (uint32_t i = 0; i < n; ++i) {
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, jobs[i].mip, jobs[i].is_3d ? 0u : jobs[i].layer, 1};
        bic.imageOffset = {0, 0, jobs[i].is_3d ? (int32_t)jobs[i].layer : 0};
        bic.imageExtent = {jobs[i].mw, jobs[i].mh, 1};
        VkImageLayout dst_lay = (jobs[i].sm_img && sm_img_always_general(jobs[i].sm_img))
                                ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        dev->fn.CmdCopyBufferToImage(scb->real_cb, jobs[i].src_buf, jobs[i].dst_img, dst_lay, 1, &bic);
    }
    VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_TRANSFER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, any_gen ? 1u : 0u, any_gen ? &post_mb : nullptr, 0, nullptr, npost, npost ? post : nullptr);
}


void sm_abort_layered_stack(SmCommandBuffer* scb) {
    if (!scb || !scb->layered_stack_active) {
        if (scb) scb->layered_stack_in_draw = false;
        return;
    }
    for (uint32_t r = 0; r < scb->layered_stack_nc && r < SM_MAX_MRT; ++r) {
        SmImage* c = scb->layered_stack_imgs[r];
        if (c) {
            c->attach_buf = scb->layered_stack_orig_buf[r];
            c->attach_bda = scb->layered_stack_orig_bda[r];
        }
        scb->layered_stack_imgs[r] = nullptr;
        scb->layered_stack_orig_buf[r] = VK_NULL_HANDLE;
        scb->layered_stack_orig_bda[r] = 0;
    }
    scb->layered_stack_active = false;
    scb->layered_stack_in_draw = false;
    scb->layered_stack_nc = 0;
}

bool sm_begin_layered_stack(SmCommandBuffer* scb, uint32_t l_w, uint32_t l_h, uint32_t lc, uint32_t l_nc,
                            SmImage* l_cols[SM_MAX_MRT], const uint32_t l_cmips[SM_MAX_MRT], const uint32_t l_clbase[SM_MAX_MRT]) {
    auto* dev = scb->dev;
    for (uint32_t r = 0; r < l_nc; ++r) {
        if (!l_cols[r]) continue;
        VkDeviceSize need_sz = (VkDeviceSize)l_w * l_h * lc * sm_format_bpp(l_cols[r]->format);
        if (!sm_ensure_layered_stack_buf(dev, r, need_sz)) return false;
    }
    if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 1u);
    scb->layered_stack_w = l_w;
    scb->layered_stack_h = l_h;
    scb->layered_stack_lc = lc;
    scb->layered_stack_nc = l_nc;
    for (uint32_t r = 0; r < l_nc; ++r) {
        SmImage* c = l_cols[r];
        scb->layered_stack_imgs[r] = c;
        scb->layered_stack_mips[r] = l_cmips[r];
        scb->layered_stack_lbases[r] = l_clbase[r];
        scb->layered_stack_orig_buf[r] = VK_NULL_HANDLE;
        scb->layered_stack_orig_bda[r] = 0;
        if (!c) continue;
        sm_ensure_image_attach_buf(dev, c);
        sm_cancel_pending_sync(scb, c, true, false);
        scb->deferred_i2a_col[r] = false;
        scb->layered_stack_orig_buf[r] = c->attach_buf;
        scb->layered_stack_orig_bda[r] = c->attach_bda;
        c->attach_buf = dev->rast.layered_stack_buf[r];
        c->attach_bda = dev->rast.layered_stack_bda[r];
    }
    for (uint32_t r = l_nc; r < SM_MAX_MRT; ++r) {
        scb->layered_stack_imgs[r] = nullptr;
        scb->layered_stack_orig_buf[r] = VK_NULL_HANDLE;
        scb->layered_stack_orig_bda[r] = 0;
    }
    scb->layered_stack_active = true;

    const bool s0_touched = (!scb->did_layered_sync && (scb->layered_touched_mask & 1ULL) != 0ULL);
    uint32_t full_clear_mask = 0u;
    uint32_t part_clear_mask = 0u;
    uint32_t load_full_mask = 0u;
    uint32_t load_s0_mask = 0u;
    for (uint32_t r = 0; r < l_nc; ++r) {
        if (!l_cols[r]) continue;
        if (!scb->did_layered_sync && ((scb->layered_clear_mask & (1u << r)) != 0u)) {
            if (s0_touched) {
                load_s0_mask |= (1u << r);
                part_clear_mask |= (1u << r);
            } else {
                full_clear_mask |= (1u << r);
            }
        } else if (scb->did_layered_sync || scb->layered_col_load_op[r] == VK_ATTACHMENT_LOAD_OP_LOAD) {
            load_full_mask |= (1u << r);
        } else if (s0_touched) {
            load_s0_mask |= (1u << r);
        }
    }

    if ((load_full_mask | load_s0_mask) != 0u) {
        SmXrayGpuScope _xg_li2a(scb, 5, "SyncI2A_Stack(%ux%ux%u f=0x%x s0=0x%x)", l_w, l_h, lc, load_full_mask, load_s0_mask);
        SmImgSyncDispatch cs_jobs[SM_MAX_MRT];
        uint32_t n_cs = 0u;
        uint32_t cs_mask = 0u;
        for (uint32_t r = 0; r < l_nc; ++r) {
            if (!((load_full_mask | load_s0_mask) & (1u << r))) continue;
            SmImage* c = l_cols[r];
            const uint32_t cnt = ((load_s0_mask & (1u << r)) != 0u) ? 1u : lc;
            SmImgSyncDispatch cj{};
            if (sm_try_build_img_sync(dev, c, dev->rast.layered_stack_bda[r], l_cmips[r], l_clbase[r], l_w, l_h, cnt, 1u, cj)) {
                if (g_sm_prof_en) g_sm_prof.sync_i2a.fetch_add(1, std::memory_order_relaxed);
                sm_sync_audit_rec("I2A_CS", c);
                cs_jobs[n_cs++] = cj;
                cs_mask |= (1u << r);
            }
        }
        if (n_cs > 0u) sm_exec_img_sync_batch(scb, cs_jobs, n_cs);
        load_full_mask &= ~cs_mask;
        load_s0_mask   &= ~cs_mask;
        if ((load_full_mask | load_s0_mask) == 0u) {
            // All stack slices copied via compute shader.
        } else {
        VkImageMemoryBarrier pre[SM_MAX_MRT * 2];
        VkImageMemoryBarrier post[SM_MAX_MRT * 2];
        uint32_t npre = 0u, npost = 0u;
        bool any_gen = false;
        for (uint32_t r = 0; r < l_nc; ++r) {
            if (!((load_full_mask | load_s0_mask) & (1u << r))) continue;
            SmImage* c = l_cols[r];
            if (g_sm_prof_en) g_sm_prof.sync_i2a.fetch_add(1, std::memory_order_relaxed);
            sm_sync_audit_rec("I2A", c);
            if (sm_img_always_general(c)) {
                sm_ensure_always_general_inited(scb, c);
                any_gen = true;
                continue;
            }
            const bool is_3d = (c->image_type == VK_IMAGE_TYPE_3D);
            const bool is_s0 = ((load_s0_mask & (1u << r)) != 0u);
            VkImageLayout base_l = scb->did_layered_sync
                ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                : (scb->in_dyn_rendering ? sanitize_layout(scb->dyn_col_layout[r]) : VK_IMAGE_LAYOUT_GENERAL);
            if (is_3d) {
                VkImageLayout sl = (is_s0 || s0_touched) ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : base_l;
                pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    sl, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], 1, 0u, 1u}};
                post[npost++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sl, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], 1, 0u, 1u}};
            } else if (is_s0) {
                pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], 1, l_clbase[r], 1u}};
                post[npost++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], 1, l_clbase[r], 1u}};
            } else if (s0_touched && base_l != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], 1, l_clbase[r], 1u}};
                pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    base_l, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], 1, l_clbase[r] + 1u, lc - 1u}};
                post[npost++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], 1, l_clbase[r], 1u}};
                post[npost++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, base_l,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], 1, l_clbase[r] + 1u, lc - 1u}};
            } else {
                pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    base_l, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], 1, l_clbase[r], lc}};
                post[npost++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, base_l, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], 1, l_clbase[r], lc}};
            }
        }
        VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
        dev->fn.CmdPipelineBarrier(scb->real_cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, (any_gen || npre == 0u) ? 1u : 0u, (any_gen || npre == 0u) ? &pre_mb : nullptr,
            0, nullptr, npre, npre ? pre : nullptr);
        for (uint32_t r = 0; r < l_nc; ++r) {
            if (!((load_full_mask | load_s0_mask) & (1u << r))) continue;
            SmImage* c = l_cols[r];
            const bool is_3d = (c->image_type == VK_IMAGE_TYPE_3D);
            const uint32_t cnt = ((load_s0_mask & (1u << r)) != 0u) ? 1u : lc;
            VkBufferImageCopy bic{};
            bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], is_3d ? 0u : l_clbase[r], is_3d ? 1u : cnt};
            bic.imageOffset = {0, 0, is_3d ? (int32_t)l_clbase[r] : 0};
            bic.imageExtent = {l_w, l_h, is_3d ? cnt : 1u};
            VkImageLayout sl = sm_img_always_general(c) ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            dev->fn.CmdCopyImageToBuffer(scb->real_cb, c->real_img, sl, dev->rast.layered_stack_buf[r], 1, &bic);
        }
        VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
        dev->fn.CmdPipelineBarrier(scb->real_cb,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1u, &post_mb, 0, nullptr, npost, npost ? post : nullptr);
        sm_cb_clear_xfer(scb);
        }
    }

    if (full_clear_mask != 0u) {
        sm_begin_pass_clear_mrt(scb, l_cols, nullptr, l_w, l_h * lc, full_clear_mask,
                                scb->layered_clear_words, scb->layered_clear_depth, scb->layered_clear_stencil);
    }
    if (part_clear_mask != 0u) {
        const uint32_t crect[4] = {0u, l_h, l_w, l_h * lc};
        sm_begin_pass_clear_mrt(scb, l_cols, nullptr, l_w, l_h * lc, part_clear_mask,
                                scb->layered_clear_words, scb->layered_clear_depth, scb->layered_clear_stencil, crect);
    }
    return true;
}

void sm_flush_deferred_clear_col0(SmCommandBuffer* scb) {
    if (!scb || !scb->deferred_clear_col0) return;
    scb->deferred_clear_col0 = false;
    SmImage* img0 = scb->deferred_clear_img0;
    scb->deferred_clear_img0 = nullptr;
    if (!img0) return;
    SmImage* cols[SM_MAX_MRT] = {};
    cols[0] = img0;
    uint32_t cwords[SM_MAX_MRT][4] = {};
    memcpy(cwords[0], scb->deferred_clear_words0, 16u);
    sm_begin_pass_clear_mrt(scb, cols, nullptr, scb->deferred_clear_w, scb->deferred_clear_h, 1u, cwords, 1.0f, 0u);
}

void sm_flush_layered_stack(SmCommandBuffer* scb) {
    if (scb && scb->deferred_clear_col0) sm_flush_deferred_clear_col0(scb);
    if (!scb || !scb->layered_stack_active || scb->layered_stack_in_draw) return;
    sm_flush_draw_batch(scb);
    auto* dev = scb->dev;
    const uint32_t w = scb->layered_stack_w;
    const uint32_t h = scb->layered_stack_h;
    const uint32_t lc = scb->layered_stack_lc;
    const uint32_t nc = scb->layered_stack_nc;
    SmXrayGpuScope _xg_la2i(scb, 4, "SyncA2I_Stack(%ux%ux%u nc=%u)", w, h, lc, nc);
    SmImgSyncDispatch cs_jobs[SM_MAX_MRT];
    uint32_t n_cs = 0u;
    for (uint32_t r = 0; r < nc && r < SM_MAX_MRT; ++r) {
        SmImage* c = scb->layered_stack_imgs[r];
        if (!c || !c->real_img) continue;
        SmImgSyncDispatch cj{};
        if (sm_try_build_img_sync(dev, c, dev->rast.layered_stack_bda[r], scb->layered_stack_mips[r], scb->layered_stack_lbases[r], w, h, lc, 0u, cj)) {
            if (!scb->wave_rt_jobs.empty()) sm_wave_flush_if_img(scb, c);
            if (g_sm_prof_en) g_sm_prof.sync_a2i.fetch_add(1, std::memory_order_relaxed);
            sm_sync_audit_rec("A2I_CS", c);
            cs_jobs[n_cs++] = cj;
            c->attach_buf = scb->layered_stack_orig_buf[r];
            c->attach_bda = scb->layered_stack_orig_bda[r];
            c->attach_mip = (int32_t)scb->layered_stack_mips[r];
            c->attach_layer = (int32_t)(scb->layered_stack_lbases[r] + lc - 1u);
            c->attach_dirty = false;
            c->real_img_dirty_external = false;
            scb->layered_stack_imgs[r] = nullptr;
            scb->layered_stack_orig_buf[r] = VK_NULL_HANDLE;
            scb->layered_stack_orig_bda[r] = 0;
        }
    }
    if (n_cs > 0u) sm_exec_img_sync_batch(scb, cs_jobs, n_cs);
    bool any_rem_stack = false;
    for (uint32_t r = 0; r < nc && r < SM_MAX_MRT; ++r) if (scb->layered_stack_imgs[r] && scb->layered_stack_imgs[r]->real_img) any_rem_stack = true;
    if (any_rem_stack) {
    VkImageMemoryBarrier pre[SM_MAX_MRT];
    VkImageMemoryBarrier post[SM_MAX_MRT];
    uint32_t npre = 0u, npost = 0u;
    for (uint32_t r = 0; r < nc && r < SM_MAX_MRT; ++r) {
        SmImage* c = scb->layered_stack_imgs[r];
        if (!c || !c->real_img) continue;
        if (!scb->wave_rt_jobs.empty()) sm_wave_flush_if_img(scb, c);
        if (g_sm_prof_en) g_sm_prof.sync_a2i.fetch_add(1, std::memory_order_relaxed);
        sm_sync_audit_rec("A2I", c);
        if (sm_img_always_general(c)) {
            if (!c->real_layout_inited) {
                pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    0, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
                c->real_layout_inited = true;
            }
            continue;
        }
        const bool is_3d = (c->image_type == VK_IMAGE_TYPE_3D);
        const uint32_t mip = scb->layered_stack_mips[r];
        const uint32_t lbase = scb->layered_stack_lbases[r];
        const uint32_t max_l = is_3d ? std::max(1u, c->extent.depth >> mip) : c->array_layers;
        VkImageLayout old_l = (is_3d && (lbase > 0u || lc < max_l)) ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
        pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            old_l, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, is_3d ? 0u : lbase, is_3d ? 1u : lc}};
        post[npost++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, is_3d ? 0u : lbase, is_3d ? 1u : lc}};
    }
    VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1u, &pre_mb, 0, nullptr, npre, npre ? pre : nullptr);
    for (uint32_t r = 0; r < nc && r < SM_MAX_MRT; ++r) {
        SmImage* c = scb->layered_stack_imgs[r];
        if (!c || !c->real_img) continue;
        const bool is_3d = (c->image_type == VK_IMAGE_TYPE_3D);
        const uint32_t mip = scb->layered_stack_mips[r];
        const uint32_t lbase = scb->layered_stack_lbases[r];
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, is_3d ? 0u : lbase, is_3d ? 1u : lc};
        bic.imageOffset = {0, 0, is_3d ? (int32_t)lbase : 0};
        bic.imageExtent = {w, h, is_3d ? lc : 1u};
        VkImageLayout dl = sm_img_always_general(c) ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        dev->fn.CmdCopyBufferToImage(scb->real_cb, dev->rast.layered_stack_buf[r], c->real_img, dl, 1, &bic);
        c->attach_buf = scb->layered_stack_orig_buf[r];
        c->attach_bda = scb->layered_stack_orig_bda[r];
        c->attach_mip = (int32_t)mip;
        c->attach_layer = (int32_t)(lbase + lc - 1u);
        c->attach_dirty = false;
        c->real_img_dirty_external = false;
        scb->layered_stack_imgs[r] = nullptr;
        scb->layered_stack_orig_buf[r] = VK_NULL_HANDLE;
        scb->layered_stack_orig_bda[r] = 0;
    }
    VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 1u, &post_mb, 0, nullptr, npost, npost ? post : nullptr);
    sm_cb_clear_xfer(scb);
    }
    scb->did_layered_sync = true;
    scb->layered_touched_mask |= (lc >= 64u) ? ~0ULL : ((1ULL << lc) - 1ULL);
    scb->layered_stack_active = false;
    scb->layered_stack_nc = 0;
}

bool sm_has_pending_sync(SmCommandBuffer* scb, SmImage* img, uint32_t mip, uint32_t lay, bool check_stencil) {
    for (const auto& e : scb->pending_syncs)
        if (e.img == img && (check_stencil ? e.stencil : e.color) && e.mip == mip && e.layer == lay) return true;
    return false;
}
void sm_cancel_pending_sync(SmCommandBuffer* scb, SmImage* img, bool color, bool stencil) {
    if (!img || scb->pending_syncs.empty()) return;
    size_t w = 0;
    for (size_t i = 0; i < scb->pending_syncs.size(); ++i) {
        auto& e = scb->pending_syncs[i];
        if (e.img == img) {
            if (color) e.color = false;
            if (stencil) e.stencil = false;
        }
        if (e.color || e.stencil) scb->pending_syncs[w++] = e;
    }
    scb->pending_syncs.resize(w);
}

void sm_mark_pending_sync(SmCommandBuffer* scb, SmImage* img, bool color_or_depth, bool stencil,
                                 uint32_t mip, uint32_t lay, VkImageLayout target_layout, bool defer_barrier) {
    if (!img || img->is_swapchain) return;
    bool add_col = false;
    bool add_stn = false;
    if (color_or_depth && img->real_img && img->attach_buf) {
        if (img->linear_aliased) {
            // v1.3/v1.6/v2.0 Zero-Copy Permanent GENERAL Residency: init layout ONCE; coalesce redundant barriers!
            // On VK_KHR_dynamic_rendering (defer_barrier=true), no implicit external subpass dep exists so
            // let the immediately-following vkCmdPipelineBarrier2 / next draw emit ONE single exact barrier!
            if (!img->real_layout_inited) {
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
                VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_img,
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 1, &mb, 0, nullptr, 1, &bar);
                img->real_layout_inited = true;
                scb->barriers.on_external_barrier(true, true, true, true, false, true, true);
            } else if (!defer_barrier) {
                if (scb->barriers.xfer_for(smrast::icd::kStageCompute)) emit_xfer_to_compute_barrier(scb);
                else if (scb->barriers.comp_for(smrast::icd::kStageCompute)) emit_pure_compute_barrier(scb);
            }
            if (g_sm_prof_en) g_sm_prof.sync_a2i_skip.fetch_add(1, std::memory_order_relaxed);
        } else {
            add_col = true;
        }
    }
    if (stencil && img->has_stencil && img->stencil_buf && img->real_stencil_img) {
        if (img->stencil_linear_aliased) {
            if (!img->stencil_layout_inited) {
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
                VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_stencil_img,
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 1, &mb, 0, nullptr, 1, &bar);
                img->stencil_layout_inited = true;
                scb->barriers.on_external_barrier(true, true, true, true, false, true, true);
            } else if (!defer_barrier) {
                if (scb->barriers.xfer_for(smrast::icd::kStageCompute)) emit_xfer_to_compute_barrier(scb);
                else if (scb->barriers.comp_for(smrast::icd::kStageCompute)) emit_pure_compute_barrier(scb);
            }
            if (g_sm_prof_en) g_sm_prof.sync_a2i_skip.fetch_add(1, std::memory_order_relaxed);
        } else {
            add_stn = true;
        }
    }
    if (!add_col && !add_stn) return;
    for (auto& e : scb->pending_syncs) {
        if (e.img == img) {
            if (e.mip != mip || e.layer != lay) {
                sm_flush_pending_syncs(scb, img);
                break;
            }
            if (add_col) e.color = true;
            if (add_stn) e.stencil = true;
            e.layout = target_layout;
            return;
        }
    }
    scb->pending_syncs.push_back({img, mip, lay, target_layout, add_col, add_stn});
}

void sm_flush_pending_syncs(SmCommandBuffer* scb, SmImage* only_img) {
    if (scb->pending_syncs.empty()) return;
    SmSyncJob jobs[12];
    uint32_t njobs = 0;
    auto flush_jobs = [&]() {
        if (njobs > 0) { sm_sync_attaches_batch(scb, jobs, njobs); njobs = 0; }
    };
    size_t write_i = 0;
    for (size_t i = 0; i < scb->pending_syncs.size(); ++i) {
        auto e = scb->pending_syncs[i];
        SmImage* img = e.img;
        if (!img || (only_img && img != only_img)) {
            if (img && (e.color || e.stencil))
                scb->pending_syncs[write_i++] = e;
            continue;
        }
        uint32_t mw = std::max(1u, img->extent.width >> e.mip);
        uint32_t mh = std::max(1u, img->extent.height >> e.mip);
        if (e.color && img->real_img && img->attach_buf) {
            if (njobs >= 12) flush_jobs();
            jobs[njobs++] = {img->attach_buf, img->real_img, mw, mh, e.mip, e.layer, e.layout, img->image_type == VK_IMAGE_TYPE_3D, img};
        }
        if (e.stencil && img->real_stencil_img && img->stencil_buf) {
            if (njobs >= 12) flush_jobs();
            jobs[njobs++] = {img->stencil_buf, img->real_stencil_img, mw, mh, e.mip, e.layer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false, img};
        }
    }
    scb->pending_syncs.resize(write_i);
    flush_jobs();
}

void sm_sync_image_to_stencil(SmCommandBuffer* scb, SmImage* img, VkImageLayout cur_layout, uint32_t mip, uint32_t layer) {
    if (!img || !img->has_stencil || img->extent.width == 0 || img->extent.height == 0) return;
    sm_ensure_image_stencil_buf(scb->dev, img);
    if (img->stencil_linear_aliased) {
        if (scb->barriers.xfer_for(smrast::icd::kStageCompute)) emit_xfer_to_compute_barrier(scb);
        else if (scb->barriers.comp_for(smrast::icd::kStageCompute)) emit_pure_compute_barrier(scb);
        img->stencil_dirty = true;
        img->stencil_mip = 0;
        img->stencil_layer = 0;
        return;
    }
    sm_wave_flush_if_img(scb, img);
    if (!img->real_stencil_img || !img->stencil_buf) return;
    auto* dev = scb->dev;
    uint32_t mw = std::max(1u, img->extent.width >> mip);
    uint32_t mh = std::max(1u, img->extent.height >> mip);
    VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
        sanitize_layout(cur_layout), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_stencil_img,
        {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, layer, 1}};
    dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &bar);
    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1};
    bic.imageExtent = {mw, mh, 1};
    dev->fn.CmdCopyImageToBuffer(scb->real_cb, img->real_stencil_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img->stencil_buf, 1, &bic);
    VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    bar.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT; bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; bar.newLayout = sanitize_layout(cur_layout);
    dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 1, &post_mb, 0, nullptr, 1, &bar);
    sm_cb_clear_xfer(scb);
    img->stencil_dirty = true;
    img->stencil_mip = (int32_t)mip;
    img->stencil_layer = (int32_t)layer;
}

void sm_sync_stencil_to_image(SmCommandBuffer* scb, SmImage* img, VkImageLayout target_layout, uint32_t mip, uint32_t layer) {
    if (!img || !img->has_stencil || !img->stencil_buf) return;
    sm_ensure_image_stencil_buf(scb->dev, img);
    if (!img->real_stencil_img) return;
    if (img->stencil_linear_aliased) {
        if (!img->stencil_layout_inited) {
            sm_wave_flush_if_img(scb, img);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
            VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_stencil_img,
                {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 1, &mb, 0, nullptr, 1, &bar);
            img->stencil_layout_inited = true;
            scb->barriers.on_external_barrier(true, true, true, true, false, true, true);
        } else {
            emit_compute_ready_barrier(scb);
        }
        return;
    }
    sm_wave_flush_if_img(scb, img);
    auto* dev = scb->dev;
    uint32_t mw = std::max(1u, img->extent.width >> mip);
    uint32_t mh = std::max(1u, img->extent.height >> mip);
    VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_TRANSFER_READ_BIT};
    VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_stencil_img,
        {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, layer, 1}};
    dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 1, &pre_mb, 0, nullptr, 1, &bar);
    scb->barriers.clear_comp_for_xfer();
    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1};
    bic.imageExtent = {mw, mh, 1};
    dev->fn.CmdCopyBufferToImage(scb->real_cb, img->stencil_buf, img->real_stencil_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
    bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; bar.newLayout = sanitize_layout(target_layout);
    dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &bar);
    sm_cb_clear_xfer(scb);
}


