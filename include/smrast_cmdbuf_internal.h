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

static inline void sm_cb_clear_comp_img_track(SmCommandBuffer* scb) {
    scb->cb_comp_wr_cnt = 0;
    scb->cb_comp_rd_cnt = 0;
    scb->cb_comp_img_unknown = false;
    scb->cb_comp_ssbo_dirty = false;
}

static inline void sm_cb_mark_comp_tracked_multi(SmCommandBuffer* scb,
                                                 SmImage* const* wr_imgs, const uint16_t* wr_mips, const uint16_t* wr_lays, uint32_t wr_cnt,
                                                 SmImage* const* rd_imgs, uint32_t rd_cnt, bool wrote_ssbo = false) {
    scb->cb_comp_for_comp = true;
    scb->cb_comp_for_xfer = true;
    scb->cb_comp_for_ind  = true;
    if (wrote_ssbo) scb->cb_comp_ssbo_dirty = true;
    if (scb->cb_comp_img_unknown) return;
    for (uint32_t i = 0u; i < wr_cnt; ++i) {
        SmImage* wi = wr_imgs[i];
        if (!wi) continue;
        uint16_t wm = wr_mips ? wr_mips[i] : 0xFFFFu;
        uint16_t wl = wr_lays ? wr_lays[i] : 0xFFFFu;
        bool seen = false;
        for (uint32_t j = 0u; j < scb->cb_comp_wr_cnt; ++j) {
            if (scb->cb_comp_wr_imgs[j].img == wi && scb->cb_comp_wr_imgs[j].mip == wm && scb->cb_comp_wr_imgs[j].lay == wl) {
                seen = true; break;
            }
        }
        if (!seen) {
            if (scb->cb_comp_wr_cnt < 32u) scb->cb_comp_wr_imgs[scb->cb_comp_wr_cnt++] = {wi, wm, wl};
            else { scb->cb_comp_img_unknown = true; return; }
        }
    }
    for (uint32_t i = 0u; i < rd_cnt; ++i) {
        SmImage* ri = rd_imgs[i];
        if (!ri) continue;
        bool seen = false;
        for (uint32_t j = 0u; j < scb->cb_comp_rd_cnt; ++j) {
            if (scb->cb_comp_rd_imgs[j] == ri) { seen = true; break; }
        }
        if (!seen) {
            if (scb->cb_comp_rd_cnt < 64u) scb->cb_comp_rd_imgs[scb->cb_comp_rd_cnt++] = ri;
            else { scb->cb_comp_img_unknown = true; return; }
        }
    }
}

static inline void sm_cb_mark_comp_tracked(SmCommandBuffer* scb, SmImage* wr_img, uint16_t wr_mip, uint16_t wr_lay,
                                           SmImage* const* rd_imgs, uint32_t rd_cnt) {
    sm_cb_mark_comp_tracked_multi(scb, wr_img ? &wr_img : nullptr, &wr_mip, &wr_lay, wr_img ? 1u : 0u, rd_imgs, rd_cnt, false);
}

static inline bool sm_cb_comp_img_sub_overlaps(const SmCommandBuffer::SmCompImgSub& w, SmImage* img,
                                               uint32_t m0, uint32_t mc, uint32_t l0, uint32_t lc) {
    if (w.img != img) return false;
    if (w.mip != 0xFFFFu && (w.mip < m0 || w.mip >= m0 + mc)) return false;
    if (w.lay != 0xFFFFu && (w.lay < l0 || w.lay >= l0 + lc)) return false;
    return true;
}

static inline void sm_cb_clear_xfer_comp(SmCommandBuffer* scb) {
    scb->cb_xfer_for_comp = false;
    scb->cb_xfer_dirty = false;
    scb->cb_xfer_wr_buf_cnt = 0u;
    scb->cb_xfer_img_dirty = false;
    scb->cb_xfer_buf_overflow = false;
}

static inline void sm_cb_clear_xfer(SmCommandBuffer* scb) {
    sm_cb_clear_xfer_comp(scb);
    scb->cb_xfer_for_xfer = false;
}

static inline void sm_cb_mark_xfer_buf(SmCommandBuffer* scb, VkBuffer dst) {
    scb->cb_xfer_for_comp = true;
    scb->cb_xfer_for_xfer = true;
    scb->cb_xfer_for_ind  = true;
    scb->cb_bda_cpy_need_bar = true;
    scb->cb_xfer_dirty = true;
    if (!dst) { scb->cb_xfer_buf_overflow = true; return; }
    for (uint32_t i = 0u; i < scb->cb_xfer_wr_buf_cnt; ++i)
        if (scb->cb_xfer_wr_bufs[i] == dst) return;
    if (scb->cb_xfer_wr_buf_cnt < 8u) scb->cb_xfer_wr_bufs[scb->cb_xfer_wr_buf_cnt++] = dst;
    else scb->cb_xfer_buf_overflow = true;
}

static inline bool sm_cb_xfer_any(const SmCommandBuffer* scb) {
    return scb->cb_xfer_for_comp || scb->cb_xfer_for_xfer || scb->cb_xfer_for_ind || scb->cb_xfer_dirty;
}

static inline void sm_ensure_slot_vis_ready(SmCommandBuffer* scb, uint32_t W, uint32_t H, uint32_t slot_idx) {
    auto* dev = scb->dev;
    auto& S = dev->rast.slot(slot_idx);
    if (W > S.cur_w || H > S.cur_h || S.vis_buf == VK_NULL_HANDLE) {
        if (!sm_ensure_vis_size(dev, W, H, slot_idx)) {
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
