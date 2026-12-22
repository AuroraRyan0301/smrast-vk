#pragma once

// ============================================================================
// smrast_cmdbuf_internal.h — Shared Helpers Across Command-Buffer TUs
// (smrast_cmdbuf.cpp, smrast_cmdbuf_draw.cpp, smrast_cmdbuf_sync.cpp)
// ============================================================================

#include "smrast_icd_internal.h"

struct SmSyncJob {
    VkBuffer src_buf;
    VkImage  dst_img;
    uint32_t mw, mh, mip, layer;
    VkImageLayout target_layout;
    bool is_3d = false;
    SmImage* sm_img = nullptr;
};

static inline uint32_t sm_wave_rp_exclude_mask(const SmCommandBuffer* scb) {
    uint32_t m = scb->wave_rp_mdi_slot_mask;
    if (scb->wave_rp_slot_op   > 0u) m |= (1u << scb->wave_rp_slot_op);
    if (scb->wave_rp_slot_op2  > 0u) m |= (1u << scb->wave_rp_slot_op2);
    if (scb->wave_rp_slot_disc > 0u) m |= (1u << scb->wave_rp_slot_disc);
    return m;
}

static inline uint8_t sm_vk_to_stage_bits(VkPipelineStageFlags s) {
    uint8_t b = smrast::icd::kStageNone;
    if (s & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) b |= smrast::icd::kStageCompute;
    if (s & VK_PIPELINE_STAGE_TRANSFER_BIT)       b |= smrast::icd::kStageTransfer;
    if (s & VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT)  b |= smrast::icd::kStageIndirect;
    return b;
}

static inline uint64_t sm_vk_buf_key(VkBuffer b) {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(b));
}

static inline void sm_cb_clear_comp_img_track(SmCommandBuffer* scb) {
    scb->barriers.clear_comp_img_track();
}

static inline bool sm_img_rg_alias_trackable(const SmImage* si) noexcept {
    return si != nullptr && (!si->has_mem_alias_overlap || (si->bound_mem != VK_NULL_HANDLE && si->bound_size > 0ULL));
}
static inline smrast::icd::TrackedImgMem sm_img_mem_span(const SmImage* si) noexcept {
    if (si && si->bound_mem != VK_NULL_HANDLE && si->bound_size > 0ULL) {
        return { (uint64_t)(uintptr_t)si->bound_mem, (uint64_t)si->bound_off, (uint64_t)si->bound_off + (uint64_t)si->bound_size };
    }
    return {};
}
static inline void sm_cb_mark_comp_tracked_multi(SmCommandBuffer* scb,
                                                 SmImage* const* wr_imgs, const uint16_t* wr_mips, const uint16_t* wr_lays, uint32_t wr_cnt,
                                                 SmImage* const* rd_imgs, uint32_t rd_cnt, bool wrote_ssbo = false) {
    smrast::icd::TrackedImgMem wr_mems[smrast::icd::BarrierTracker::kMaxCompWrImgs];
    smrast::icd::TrackedImgMem rd_mems[smrast::icd::BarrierTracker::kMaxCompRdImgs];
    const uint32_t wc = std::min<uint32_t>(wr_cnt, smrast::icd::BarrierTracker::kMaxCompWrImgs);
    const uint32_t rc = std::min<uint32_t>(rd_cnt, smrast::icd::BarrierTracker::kMaxCompRdImgs);
    for (uint32_t i = 0u; i < wc; ++i) wr_mems[i] = sm_img_mem_span(wr_imgs ? wr_imgs[i] : nullptr);
    for (uint32_t i = 0u; i < rc; ++i) rd_mems[i] = sm_img_mem_span(rd_imgs ? rd_imgs[i] : nullptr);
    scb->barriers.mark_comp_tracked(reinterpret_cast<const void* const*>(wr_imgs), wr_mips, wr_lays, wr_cnt,
                                    reinterpret_cast<const void* const*>(rd_imgs), rd_cnt, wrote_ssbo,
                                    wc ? wr_mems : nullptr, rc ? rd_mems : nullptr);
}

static inline void sm_cb_mark_comp_tracked(SmCommandBuffer* scb, SmImage* wr_img, uint16_t wr_mip, uint16_t wr_lay,
                                           SmImage* const* rd_imgs, uint32_t rd_cnt) {
    sm_cb_mark_comp_tracked_multi(scb, wr_img ? &wr_img : nullptr, &wr_mip, &wr_lay, wr_img ? 1u : 0u, rd_imgs, rd_cnt, false);
}

static inline void sm_cb_clear_xfer_comp(SmCommandBuffer* scb) {
    scb->barriers.clear_xfer_comp();
}

static inline void sm_cb_clear_xfer(SmCommandBuffer* scb) {
    scb->barriers.clear_xfer_all_except_ind();
}

static inline void sm_cb_mark_xfer_buf(SmCommandBuffer* scb, VkBuffer dst) {
    scb->barriers.mark_xfer_buf(sm_vk_buf_key(dst));
}

static inline bool sm_cb_xfer_any(const SmCommandBuffer* scb) {
    return scb->barriers.has_xfer_any();
}

static inline void sm_ensure_slot_vis_ready(SmCommandBuffer* scb, uint32_t W, uint32_t H, uint32_t slot_idx, bool need_vis = true) {
    auto* dev = scb->dev;
    auto& S = dev->rast.slot(slot_idx);
    const uint32_t max_d = (slot_idx == 0u) ? 16384u : 8192u;
    const bool vis_short = need_vis && ((uint64_t)std::min(W, max_d) * (uint64_t)std::min(H, max_d) > S.vis_cap_px);
    if (W > S.cur_w || H > S.cur_h || S.vis_buf == VK_NULL_HANDLE || vis_short) {
        if (!sm_ensure_vis_size(dev, W, H, slot_idx, need_vis)) {
            fprintf(stderr, "[SmRast] ERROR: sm_ensure_vis_size failed (OOM?) slot=%u %ux%u\n", slot_idx, W, H);
            return;
        }
    }
    if (S.vis_buf == VK_NULL_HANDLE || S.tile_count_buf == VK_NULL_HANDLE) return;
    bool need_vis_init = false;
    if (!S.vis_inited) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        if (!S.vis_inited) {
            S.vis_inited = true;
            need_vis_init = true;
        }
    }
    if (need_vis_init) {
        dev->fn.CmdFillBuffer(scb->real_cb, S.vis_buf, 0, VK_WHOLE_SIZE, 0xFFFFFFFFu);
        dev->fn.CmdFillBuffer(scb->real_cb, S.tile_count_buf, 0, VK_WHOLE_SIZE, 0u);
        sm_cb_mark_xfer(scb);
        emit_compute_barrier(scb);
    }
}

static inline bool sm_layout_needs_image_sync(VkImageLayout lay) {
    return lay == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT ||
           lay == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_GENERAL ||
           lay == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
}

// Cross-TU functions defined in smrast_cmdbuf.cpp
uint32_t sm_wave_alloc_slot(SmCommandBuffer* scb, uint32_t exclude_mask = 0u);
void sm_wave_flush_if_img(SmCommandBuffer* scb, SmImage* img, const char* tag = "img");
void sm_wave_flush_if_buf_write(SmCommandBuffer* scb, VkBuffer real_buf,
                                VkDeviceSize w_off = 0ULL, VkDeviceSize w_end = UINT64_MAX,
                                const char* tag = "buf", bool require_war = false,
                                bool allow_ring_pass = false);
void sm_wave_flush_for_ds(SmCommandBuffer* scb, uint32_t set_mask, const VkDescriptorSet sets[16],
                          const SmPushDescSet push_descs[16], bool is_compute);
void sm_emit_qadd(SmCommandBuffer* scb, uint64_t bda, uint32_t base_slot, uint32_t mask, const uint32_t vals[16]);
void sm_flush_deferred_bar_for_xfer(SmCommandBuffer* scb);
void sm_flush_deferred_bar_for_ind(SmCommandBuffer* scb);
bool sm_try_glsl_bda_clear(SmCommandBuffer* scb,
                           SmImage* const col_imgs[SM_MAX_MRT],
                           SmImage* dep_img,
                           uint32_t W, uint32_t H_px,
                           uint32_t clear_mask,
                           const uint32_t clear_words[SM_MAX_MRT][4],
                           float clear_depth,
                           uint32_t clear_stencil,
                           bool is_partial);
bool sm_try_glsl_bda_clear_u32_range(SmCommandBuffer* scb,
                                     uint64_t dst_bda,
                                     uint64_t byte_size,
                                     uint32_t value);
bool sm_try_glsl_bda_copy_buf(SmCommandBuffer* scb,
                              uint64_t src_bda,
                              uint64_t dst_bda,
                              uint64_t byte_size);
bool sm_try_glsl_bda_copy_batch(SmCommandBuffer* scb,
                                uint64_t src_bda,
                                uint64_t dst_bda,
                                const VkBufferCopy* regions,
                                uint32_t count);
bool sm_try_glsl_bda_copy_batch_abs(SmCommandBuffer* scb,
                                    const VkBufferCopy* abs_regions,
                                    uint32_t count);
void sm_begin_pass_clear_mrt(SmCommandBuffer* scb, SmImage* col_imgs[SM_MAX_MRT], SmImage* dep_img,
                             uint32_t W, uint32_t H, uint32_t clear_mask,
                             const uint32_t clear_words[SM_MAX_MRT][4], float clear_depth, uint32_t clear_stencil = 0u,
                             const uint32_t clear_rect[4] = nullptr);
void sm_sync_attach_to_image(SmCommandBuffer* scb, SmImage* img, VkImageLayout target_layout, uint32_t mip = 0, uint32_t layer = 0);
void sm_sync_attaches_batch(SmCommandBuffer* scb, const SmSyncJob* jobs, uint32_t count);
bool sm_ensure_layered_stack_buf(SmDevice* dev, uint32_t slot_r, VkDeviceSize need_sz);
bool sm_begin_layered_stack(SmCommandBuffer* scb, uint32_t l_w, uint32_t l_h, uint32_t lc, uint32_t l_nc,
                            SmImage* l_cols[SM_MAX_MRT], const uint32_t l_cmips[SM_MAX_MRT], const uint32_t l_clbase[SM_MAX_MRT]);
void sm_flush_layered_stack(SmCommandBuffer* scb);
void sm_flush_deferred_clear_col0(SmCommandBuffer* scb);
void sm_abort_layered_stack(SmCommandBuffer* scb);
void sm_flush_pending_syncs(SmCommandBuffer* scb, SmImage* only_img = nullptr);
void sm_sync_image_to_stencil(SmCommandBuffer* scb, SmImage* img, VkImageLayout cur_layout, uint32_t mip = 0, uint32_t layer = 0);
void sm_sync_stencil_to_image(SmCommandBuffer* scb, SmImage* img, VkImageLayout target_layout, uint32_t mip = 0, uint32_t layer = 0);
void sm_sync_dyn_local_read(SmCommandBuffer* scb);

// Cross-TU functions defined in smrast_cmdbuf_draw.cpp
void sm_replay_push_descs(SmDevice* dev, VkCommandBuffer real_cb, VkPipelineLayout layout, uint32_t set, SmPushDescSet& pds);

// Cross-TU functions defined in smrast_cmdbuf_sync.cpp
void sm_invalidate_storage_image_attaches(SmDevice* dev);
void sm_dispatch_buf_convert(SmCommandBuffer* scb,
                             VkBuffer src_buf, VkDeviceSize src_off,
                             VkBuffer dst_buf, VkDeviceSize dst_off,
                             uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh,
                             int32_t sx0, int32_t sy0, int32_t dx0, int32_t dy0,
                             uint32_t copy_w, uint32_t copy_h,
                             uint32_t sfc, uint32_t dfc,
                             uint32_t sstride, uint32_t dstride,
                             bool dst_visible_to_host,
                             uint32_t lin_mode = 2u);
