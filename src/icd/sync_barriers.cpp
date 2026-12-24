// sync_barriers.cpp — PipelineBarrier, PipelineBarrier2, and barrier tracking
#include "sync_local.h"

static inline void sm_barrier2_flush_pending_syncs(SmCommandBuffer* scb, const VkDependencyInfo* di,
                                                   uint8_t* synced_in_bar, uint8_t* stn_synced_in_bar) {
    if (scb->pending_syncs.empty()) return;
    constexpr VkAccessFlags2 kAttachOnlyAccess =
        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr VkAccessFlags2 kAttachWrite2 =
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr VkPipelineStageFlags2 kAttachSrc2 =
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
    if (di->imageMemoryBarrierCount > 0) {
        SmSyncJob jobs[12];
        uint32_t njobs = 0;
        auto flush_jobs = [&]() { if (njobs > 0) { sm_sync_attaches_batch(scb, jobs, njobs); njobs = 0; } };
        for (uint32_t i = 0; i < di->imageMemoryBarrierCount; ++i) {
            const auto& b = di->pImageMemoryBarriers[i];
            auto* si = from_h<SmImage>(b.image);
            if (!si) continue;
            if (!sm_layout_needs_image_sync(b.newLayout) && b.oldLayout == b.newLayout) continue;
            if (sm_layout_needs_image_sync(b.newLayout)) {
                const uint32_t b_m0 = b.subresourceRange.baseMipLevel;
                const uint32_t b_mc = (b.subresourceRange.levelCount == VK_REMAINING_MIP_LEVELS) ? (si->mip_levels > b_m0 ? si->mip_levels - b_m0 : 1u) : b.subresourceRange.levelCount;
                const uint32_t b_l0 = b.subresourceRange.baseArrayLayer;
                const uint32_t b_lc = (b.subresourceRange.layerCount == VK_REMAINING_ARRAY_LAYERS) ? (si->array_layers > b_l0 ? si->array_layers - b_l0 : 1u) : b.subresourceRange.layerCount;
                const bool b_single_sub = (b_mc == 1u && b_lc == 1u);
                for (auto& e : scb->pending_syncs) {
                    if (e.img != si || (!e.color && !e.stencil)) continue;
                    if (e.mip < b_m0 || e.mip >= b_m0 + b_mc) continue;
                    if (si->image_type != VK_IMAGE_TYPE_3D && (e.layer < b_l0 || e.layer >= b_l0 + b_lc)) continue;
                    uint32_t mw = std::max(1u, si->extent.width >> e.mip), mh = std::max(1u, si->extent.height >> e.mip);
                    if (e.color && si->real_img && si->attach_buf) {
                        if (njobs >= 12) flush_jobs();
                        VkImageLayout jlay = b_single_sub ? b.newLayout : ((b.oldLayout != VK_IMAGE_LAYOUT_UNDEFINED) ? b.oldLayout : e.layout);
                        jobs[njobs++] = {si->attach_buf, si->real_img, mw, mh, e.mip, e.layer, jlay, si->image_type == VK_IMAGE_TYPE_3D, si};
                        e.color = false;
                        if (b_single_sub) synced_in_bar[i] = 1u;
                    }
                    if (e.stencil && si->real_stencil_img && si->stencil_buf) {
                        if (njobs >= 12) flush_jobs();
                        jobs[njobs++] = {si->stencil_buf, si->real_stencil_img, mw, mh, e.mip, e.layer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false, si};
                        e.stencil = false;
                        if (b_single_sub) stn_synced_in_bar[i] = 1u;
                    }
                }
            }
        }
        size_t w = 0;
        for (auto& e : scb->pending_syncs) if (e.color || e.stencil) scb->pending_syncs[w++] = e;
        scb->pending_syncs.resize(w);
        flush_jobs();
    }
    if (di->memoryBarrierCount > 0 && !scb->pending_syncs.empty()) {
        bool need_mb_sync = false;
        for (uint32_t i = 0; i < di->memoryBarrierCount && !need_mb_sync; ++i) {
            const auto& m = di->pMemoryBarriers[i];
            if (((m.srcAccessMask & (kAttachWrite2 | VK_ACCESS_2_MEMORY_WRITE_BIT)) != 0ULL) &&
                ((m.srcStageMask & kAttachSrc2) != 0ULL) &&
                ((m.dstAccessMask & ~kAttachOnlyAccess) != 0ULL)) {
                need_mb_sync = true;
            }
        }
        if (need_mb_sync) sm_flush_pending_syncs(scb);
    }
}

static inline bool sm_barrier2_handle_lin_only(SmCommandBuffer* scb, const VkDependencyInfo* di,
                                               bool lin_has_src_write, bool lin_dst_xfer, bool lin_dst_host) {
    if (lin_dst_host) return false;
    static const bool kNoBar2RarOpt = (false);
    if (!lin_dst_xfer) {
        if (!scb->barriers.comp_for(smrast::icd::kStageCompute) && !scb->barriers.xfer_img_dirty) return true;
        if (!scb->barriers.xfer_img_dirty) {
            static const bool kNoRgBarElide2 = (false);
            if (!kNoRgBarElide2 && !scb->barriers.comp_img_unknown) {
                bool any_conflict = false;
                constexpr VkAccessFlags2 kWriteDst2 =
                    VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                    VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
                for (uint32_t i = 0; i < di->imageMemoryBarrierCount && !any_conflict; ++i) {
                    const auto& b = di->pImageMemoryBarriers[i];
                    auto* si = from_h<SmImage>(b.image);
                    if (!si || !si->real_img) continue;
                    if (!sm_img_rg_alias_trackable(si)) { any_conflict = true; break; }
                    const uint32_t m0 = b.subresourceRange.baseMipLevel;
                    const uint32_t mc = (b.subresourceRange.levelCount == VK_REMAINING_MIP_LEVELS) ? (si->mip_levels > m0 ? si->mip_levels - m0 : 1u) : b.subresourceRange.levelCount;
                    const uint32_t l0 = b.subresourceRange.baseArrayLayer;
                    const uint32_t lc = (b.subresourceRange.layerCount == VK_REMAINING_ARRAY_LAYERS) ? (si->array_layers > l0 ? si->array_layers - l0 : 1u) : b.subresourceRange.layerCount;
                    const auto _sm2 = sm_img_mem_span(si);
                    any_conflict = scb->barriers.has_comp_img_conflict(si, m0, mc, l0, lc, (b.dstAccessMask & kWriteDst2) != 0ULL, &_sm2);
                }
                if (!any_conflict) return true;
            }
            if (!kNoBar2RarOpt && !lin_has_src_write) {
                scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr, 0, nullptr, 0, nullptr);
                return true;
            }
            if (scb->barriers.comp_for(smrast::icd::kStageCompute)) emit_pure_compute_barrier(scb);
            return true;
        }
        emit_xfer_to_compute_barrier(scb);
        return true;
    }
    if (!scb->barriers.comp_for(smrast::icd::kStageCompute | smrast::icd::kStageTransfer) && !scb->barriers.xfer_for(smrast::icd::kStageCompute | smrast::icd::kStageTransfer)) return true;
    emit_compute_barrier(scb);
    return true;
}

static inline void sm_barrier2_update_cb_tracking(SmCommandBuffer* scb, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS,
                                                  uint32_t n_mbs, const VkMemoryBarrier* mbs_ptr) {
    if (n_mbs > 0u) {
        VkAccessFlags cov_s = 0, cov_d = 0;
        for (uint32_t i = 0; i < n_mbs; ++i) { cov_s |= mbs_ptr[i].srcAccessMask; cov_d |= mbs_ptr[i].dstAccessMask; }
        const bool s_comp = (srcS & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) != 0u &&
                            (cov_s & (VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT)) != 0u;
        const bool s_xfer = (srcS & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u &&
                            (cov_s & (VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT)) != 0u;
        const bool d_comp_rw = (dstS & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) != 0u &&
                               ((cov_d & VK_ACCESS_MEMORY_READ_BIT) || (cov_d & VK_ACCESS_SHADER_READ_BIT)) &&
                               ((cov_d & VK_ACCESS_MEMORY_WRITE_BIT) || (cov_d & VK_ACCESS_SHADER_WRITE_BIT));
        const bool d_xfer_rw = (dstS & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u &&
                               ((cov_d & VK_ACCESS_MEMORY_READ_BIT) || (cov_d & VK_ACCESS_TRANSFER_READ_BIT)) &&
                               ((cov_d & VK_ACCESS_MEMORY_WRITE_BIT) || (cov_d & VK_ACCESS_TRANSFER_WRITE_BIT));
        const bool d_ind_r = (dstS & VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT) != 0u &&
                             ((cov_d & VK_ACCESS_MEMORY_READ_BIT) || (cov_d & VK_ACCESS_INDIRECT_COMMAND_READ_BIT));
        scb->barriers.on_external_barrier(s_comp, s_xfer, d_comp_rw, d_xfer_rw, d_ind_r,
                                          (dstS & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u, true);
    } else if ((dstS & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u) {
        scb->barriers.on_external_barrier(false, false, false, false, false, true, false);
    }
}

// VK_KHR_synchronization2 / Vulkan 1.3 core (sanitizes all graphics stages -> COMPUTE on H20 qf[2]!)
VKAPI_ATTR void VKAPI_CALL sm_CmdPipelineBarrier2(VkCommandBuffer cb, const VkDependencyInfo* di) {
    SmCpuScope _cs_b2(g_sm_cpu_prof.bar_ns, &g_sm_cpu_prof.bar_n);
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BARRIER;
        if (di) {
            uint32_t mbc = di->pMemoryBarriers ? di->memoryBarrierCount : 0u;
            uint32_t bbc = di->pBufferMemoryBarriers ? di->bufferMemoryBarrierCount : 0u;
            uint32_t ibc = di->pImageMemoryBarriers ? di->imageMemoryBarrierCount : 0u;
            c.u[2] = (uint32_t)di->dependencyFlags;
            c.u[3] = mbc; c.u[4] = bbc; c.u[5] = ibc; c.u[6] = 2u; // Sync2 lossless payload
            size_t tot = mbc * sizeof(VkMemoryBarrier2) + bbc * sizeof(VkBufferMemoryBarrier2) + ibc * sizeof(VkImageMemoryBarrier2);
            c.blob.resize(tot);
            uint8_t* p = c.blob.data();
            for (uint32_t i = 0; i < mbc; ++i) {
                VkMemoryBarrier2 m = di->pMemoryBarriers[i]; m.pNext = nullptr;
                memcpy(p, &m, sizeof(m)); p += sizeof(m);
            }
            for (uint32_t i = 0; i < bbc; ++i) {
                VkBufferMemoryBarrier2 b = di->pBufferMemoryBarriers[i]; b.pNext = nullptr;
                memcpy(p, &b, sizeof(b)); p += sizeof(b);
            }
            for (uint32_t i = 0; i < ibc; ++i) {
                VkImageMemoryBarrier2 im = di->pImageMemoryBarriers[i]; im.pNext = nullptr;
                memcpy(p, &im, sizeof(im)); p += sizeof(im);
            }
        }
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (!scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    sm_flush_layered_stack(scb);
    if (scb->in_dyn_rendering) sm_sync_dyn_local_read(scb);
    sm_barrier2_flush_deferred_and_waves(scb, di);
    if (scb->rp_buckets_deferred && scb->pending_syncs.empty() &&
        di->bufferMemoryBarrierCount == 0u && !sm_cb_xfer_any(scb) && !scb->barriers.comp_for(smrast::icd::kStageCompute)) {
        return; // Zero GPU commands emitted since last barrier & deferred RP still open!
    }
    if (scb->in_render_pass) sm_sync_subpass_inputs(scb);
    // Zero-heap-allocation stack arrays for <=16 barriers (99.9% of DX12 Bar2 calls!)
    uint8_t synced_stk[16] = {}, stn_synced_stk[16] = {};
    std::vector<uint8_t> synced_heap, stn_synced_heap;
    uint8_t* synced_in_bar = synced_stk;
    uint8_t* stn_synced_in_bar = stn_synced_stk;
    if (__builtin_expect(di->imageMemoryBarrierCount > 16u, 0)) {
        synced_heap.assign(di->imageMemoryBarrierCount, 0u);
        stn_synced_heap.assign(di->imageMemoryBarrierCount, 0u);
        synced_in_bar = synced_heap.data();
        stn_synced_in_bar = stn_synced_heap.data();
    }
    sm_barrier2_flush_pending_syncs(scb, di, synced_in_bar, stn_synced_in_bar);

    static const bool kNoBar2RarOpt = (false);
    constexpr VkAccessFlags2 kAnyWriteAccess2 =
        VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT |
        VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT |
        VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT;

    VkMemoryBarrier mbs_stk[17];
    VkBufferMemoryBarrier bbs_stk[16];
    VkImageMemoryBarrier ibs_stk[32];
    std::vector<VkMemoryBarrier> mbs_heap;
    std::vector<VkBufferMemoryBarrier> bbs_heap;
    std::vector<VkImageMemoryBarrier> ibs_heap;
    uint32_t n_mbs = 0u, n_bbs = 0u, n_ibs = 0u;
    auto push_mb = [&](const VkMemoryBarrier& v) {
        if (!mbs_heap.empty()) { mbs_heap.push_back(v); n_mbs = (uint32_t)mbs_heap.size(); }
        else if (n_mbs < 17u)  { mbs_stk[n_mbs++] = v; }
        else { mbs_heap.assign(mbs_stk, mbs_stk + n_mbs); mbs_heap.push_back(v); n_mbs = (uint32_t)mbs_heap.size(); }
    };
    auto push_bb = [&](const VkBufferMemoryBarrier& v) {
        if (!bbs_heap.empty()) { bbs_heap.push_back(v); n_bbs = (uint32_t)bbs_heap.size(); }
        else if (n_bbs < 16u)  { bbs_stk[n_bbs++] = v; }
        else { bbs_heap.assign(bbs_stk, bbs_stk + n_bbs); bbs_heap.push_back(v); n_bbs = (uint32_t)bbs_heap.size(); }
    };
    auto push_ib = [&](const VkImageMemoryBarrier& v) {
        if (!ibs_heap.empty()) { ibs_heap.push_back(v); n_ibs = (uint32_t)ibs_heap.size(); }
        else if (n_ibs < 32u)  { ibs_stk[n_ibs++] = v; }
        else { ibs_heap.assign(ibs_stk, ibs_stk + n_ibs); ibs_heap.push_back(v); n_ibs = (uint32_t)ibs_heap.size(); }
    };

    VkPipelineStageFlags srcS = 0u;
    VkPipelineStageFlags dstS = 0u;
    bool has_war_exec = false;
    for (uint32_t i = 0; i < di->memoryBarrierCount; ++i) {
        const auto& bm = di->pMemoryBarriers[i];
        constexpr VkAccessFlags2 kCrossDomainRead2 =
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_HOST_READ_BIT |
            VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT |
            VK_ACCESS_2_INDEX_READ_BIT | VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
            VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT;
        constexpr VkPipelineStageFlags2 kCrossDomainStage2 =
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_HOST_BIT |
            VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT |
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT |
            VK_PIPELINE_STAGE_2_RESOLVE_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT |
            VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT;
        const bool is_chained_vis =
            ((bm.dstAccessMask & kCrossDomainRead2) != 0ULL) ||
            ((bm.dstStageMask & kCrossDomainStage2) != 0ULL);
        if (!kNoBar2RarOpt && !is_chained_vis && (bm.srcAccessMask != 0ULL || bm.dstAccessMask != 0ULL) &&
            (bm.srcAccessMask & kAnyWriteAccess2) == 0ULL) {
            if ((bm.dstAccessMask & kAnyWriteAccess2) == 0ULL) continue;
            srcS |= sanitize_stage2_to_stage1(bm.srcStageMask);
            dstS |= sanitize_stage2_to_stage1(bm.dstStageMask);
            has_war_exec = true;
            continue;
        }
        VkAccessFlags sa_extra = 0u;
        if (is_chained_vis && (bm.srcAccessMask & kAnyWriteAccess2) == 0ULL) {
            const uint8_t req_dst_bits = sm_vk_to_stage_bits(sanitize_stage2_to_stage1(bm.dstStageMask));
            if (scb->barriers.comp_for(req_dst_bits)) {
                srcS |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                sa_extra |= VK_ACCESS_SHADER_WRITE_BIT;
            }
            if (scb->barriers.xfer_for(req_dst_bits)) {
                srcS |= VK_PIPELINE_STAGE_TRANSFER_BIT;
                sa_extra |= VK_ACCESS_TRANSFER_WRITE_BIT;
            }
        }
        VkAccessFlags sa = sanitize_access_mask2(bm.srcAccessMask) | sa_extra;
        VkAccessFlags da = sanitize_access_mask2(bm.dstAccessMask);
        srcS |= sanitize_stage2_to_stage1(bm.srcStageMask);
        dstS |= sanitize_stage2_to_stage1(bm.dstStageMask);
        ensure_stage_covers_access(srcS, sa);
        ensure_stage_covers_access(dstS, da);
        push_mb({VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, sa, da});
    }
    for (uint32_t i = 0; i < di->bufferMemoryBarrierCount; ++i) {
        const auto& b = di->pBufferMemoryBarriers[i];
        auto* sb = from_h<SmBuffer>(b.buffer);
        if (!sb || !sb->real_buf) continue;
        constexpr VkAccessFlags2 kCrossDomainReadB2 =
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_HOST_READ_BIT |
            VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT |
            VK_ACCESS_2_INDEX_READ_BIT | VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
            VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT;
        constexpr VkPipelineStageFlags2 kCrossDomainStageB2 =
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_HOST_BIT |
            VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT |
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT |
            VK_PIPELINE_STAGE_2_RESOLVE_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT |
            VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT;
        const bool is_chained_vis_b =
            ((b.dstAccessMask & kCrossDomainReadB2) != 0ULL) ||
            ((b.dstStageMask & kCrossDomainStageB2) != 0ULL);
        if (!kNoBar2RarOpt && !is_chained_vis_b && (b.srcAccessMask != 0ULL || b.dstAccessMask != 0ULL) &&
            (b.srcAccessMask & kAnyWriteAccess2) == 0ULL) {
            if ((b.dstAccessMask & kAnyWriteAccess2) == 0ULL) continue;
            srcS |= sanitize_stage2_to_stage1(b.srcStageMask);
            dstS |= sanitize_stage2_to_stage1(b.dstStageMask);
            has_war_exec = true;
            continue;
        }
        VkAccessFlags sa_extra_b = 0u;
        if (is_chained_vis_b && (b.srcAccessMask & kAnyWriteAccess2) == 0ULL) {
            const uint8_t req_dst_bits = sm_vk_to_stage_bits(sanitize_stage2_to_stage1(b.dstStageMask));
            if (scb->barriers.comp_for(req_dst_bits)) {
                srcS |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                sa_extra_b |= VK_ACCESS_SHADER_WRITE_BIT;
            }
            if (scb->barriers.xfer_for(req_dst_bits)) {
                srcS |= VK_PIPELINE_STAGE_TRANSFER_BIT;
                sa_extra_b |= VK_ACCESS_TRANSFER_WRITE_BIT;
            }
        }
        VkAccessFlags sa = sanitize_access_mask2(b.srcAccessMask) | sa_extra_b;
        VkAccessFlags da = sanitize_access_mask2(b.dstAccessMask);
        srcS |= sanitize_stage2_to_stage1(b.srcStageMask);
        dstS |= sanitize_stage2_to_stage1(b.dstStageMask);
        ensure_stage_covers_access(srcS, sa);
        ensure_stage_covers_access(dstS, da);
        push_bb({VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                 sa, da, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 sb->real_buf, b.offset, b.size});
    }
    bool need_lin_mb = false, lin_has_src_write = false;
    bool lin_dst_xfer = false, lin_dst_all_cmd = false, lin_dst_host = false;
    for (uint32_t i = 0; i < di->imageMemoryBarrierCount; ++i) {
        const auto& b = di->pImageMemoryBarriers[i];
        auto* si = from_h<SmImage>(b.image);
        if (!si || !si->real_img) continue;
        VkAccessFlags sa = sanitize_access_mask2(b.srcAccessMask);
        VkAccessFlags da = sanitize_access_mask2(b.dstAccessMask);
        if (sm_img_always_general(si)) {
            if (b.dstStageMask & (VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT |
                                  VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT |
                                  VK_PIPELINE_STAGE_2_RESOLVE_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT)) {
                lin_dst_xfer = true;
            } else if (b.dstStageMask & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) {
                lin_dst_all_cmd = true;
            }
            if (b.dstStageMask & VK_PIPELINE_STAGE_2_HOST_BIT) lin_dst_host = true;
            bool did_init = false;
            if (!si->real_layout_inited) {
                srcS |= sanitize_stage2_to_stage1(b.srcStageMask);
                dstS |= sanitize_stage2_to_stage1(b.dstStageMask);
                ensure_stage_covers_access(srcS, sa);
                ensure_stage_covers_access(dstS, da);
                push_ib({VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, sa, da,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, si->real_img,
                         {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}});
                si->real_layout_inited = true;
                did_init = true;
            }
            if (si->stencil_linear_aliased && si->real_stencil_img && !si->stencil_layout_inited) {
                srcS |= sanitize_stage2_to_stage1(b.srcStageMask);
                dstS |= sanitize_stage2_to_stage1(b.dstStageMask);
                ensure_stage_covers_access(srcS, sa);
                ensure_stage_covers_access(dstS, da);
                push_ib({VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, sa, da,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, si->real_stencil_img,
                         {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}});
                si->stencil_layout_inited = true;
                did_init = true;
            }
            const bool is_pure_rar = !did_init && !kNoBar2RarOpt &&
                (b.srcAccessMask != 0ULL || b.dstAccessMask != 0ULL) &&
                (b.srcAccessMask & kAnyWriteAccess2) == 0ULL && (b.dstAccessMask & kAnyWriteAccess2) == 0ULL;
            if (!is_pure_rar) {
                need_lin_mb = true;
                if (kNoBar2RarOpt || (b.srcAccessMask & kAnyWriteAccess2) != 0ULL ||
                    (b.srcAccessMask == 0ULL && b.dstAccessMask == 0ULL)) {
                    lin_has_src_write = true;
                }
            }
            continue;
        }
        VkImageSubresourceRange sr = b.subresourceRange;
        bool has_stn = si->has_stencil && si->real_stencil_img && (sr.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT);
        if (si->is_depth) sr.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        VkImageLayout oldL = synced_in_bar[i] ? sanitize_layout(b.newLayout) : sanitize_layout(b.oldLayout);
        VkImageLayout newL = sanitize_layout(b.newLayout);
        if (!kNoBar2RarOpt && !has_stn && si->real_layout_inited && oldL == newL &&
            (b.srcAccessMask != 0ULL || b.dstAccessMask != 0ULL) &&
            (b.srcAccessMask & kAnyWriteAccess2) == 0ULL) {
            if ((b.dstAccessMask & kAnyWriteAccess2) == 0ULL) continue;
            srcS |= sanitize_stage2_to_stage1(b.srcStageMask);
            dstS |= sanitize_stage2_to_stage1(b.dstStageMask);
            has_war_exec = true;
            continue;
        }
        srcS |= sanitize_stage2_to_stage1(b.srcStageMask);
        dstS |= sanitize_stage2_to_stage1(b.dstStageMask);
        ensure_stage_covers_access(srcS, sa);
        ensure_stage_covers_access(dstS, da);
        si->real_layout_inited = true;
        VkImageMemoryBarrier imb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, sa, da, oldL, newL,
                                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, si->real_img, sr};
        push_ib(imb);
        if (has_stn) {
            if (si->stencil_linear_aliased) {
                if (!si->stencil_layout_inited) {
                    imb.image = si->real_stencil_img;
                    imb.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    imb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                    imb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    push_ib(imb);
                    si->stencil_layout_inited = true;
                }
            } else {
                imb.image = si->real_stencil_img;
                imb.oldLayout = stn_synced_in_bar[i] ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : sanitize_layout(b.oldLayout);
                imb.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                push_ib(imb);
            }
        }
    }
    if (need_lin_mb) {
        if (lin_dst_all_cmd && !lin_dst_xfer) {
            scb->barriers.defer_dst(smrast::icd::kStageTransfer | smrast::icd::kStageIndirect);
        }
        if (n_mbs == 0u && n_bbs == 0u && n_ibs == 0u && !has_war_exec &&
            sm_barrier2_handle_lin_only(scb, di, lin_has_src_write, lin_dst_xfer, lin_dst_host)) {
            return;
        }
        const bool lin_need_xfer_src = scb->barriers.xfer_for(smrast::icd::kStageCompute) || (lin_dst_xfer && scb->barriers.xfer_for(smrast::icd::kStageTransfer)) || (lin_dst_host && sm_cb_xfer_any(scb));
        VkAccessFlags lin_sa = lin_has_src_write
            ? (VK_ACCESS_SHADER_WRITE_BIT | (lin_need_xfer_src ? (VkAccessFlags)VK_ACCESS_TRANSFER_WRITE_BIT : (VkAccessFlags)0u))
            : (VkAccessFlags)0u;
        VkAccessFlags lin_da = lin_has_src_write
            ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
               (lin_dst_xfer ? (VkAccessFlags)(VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT) : (VkAccessFlags)0u) |
               (lin_dst_host ? (VkAccessFlags)VK_ACCESS_HOST_READ_BIT : (VkAccessFlags)0u))
            : (VkAccessFlags)0u;
        srcS |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (lin_need_xfer_src ? (VkPipelineStageFlags)VK_PIPELINE_STAGE_TRANSFER_BIT : (VkPipelineStageFlags)0u);
        dstS |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                (lin_dst_xfer ? (VkPipelineStageFlags)VK_PIPELINE_STAGE_TRANSFER_BIT : (VkPipelineStageFlags)0u) |
                (lin_dst_host ? (VkPipelineStageFlags)VK_PIPELINE_STAGE_HOST_BIT : (VkPipelineStageFlags)0u);
        if (lin_sa != 0u || lin_da != 0u) push_mb({VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, lin_sa, lin_da});
    }
    VkMemoryBarrier* mbs_ptr = mbs_heap.empty() ? mbs_stk : mbs_heap.data();
    VkBufferMemoryBarrier* bbs_ptr = bbs_heap.empty() ? bbs_stk : bbs_heap.data();
    VkImageMemoryBarrier* ibs_ptr = ibs_heap.empty() ? ibs_stk : ibs_heap.data();
    if (n_mbs == 0u && n_bbs == 0u && n_ibs == 0u && !need_lin_mb && !has_war_exec) return;
    if (scb->barriers.comp_emulated_xfer && (srcS & (VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT)) != 0u) {
        srcS |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        for (uint32_t i = 0; i < n_mbs; ++i)
            if (mbs_ptr[i].srcAccessMask & (VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT))
                mbs_ptr[i].srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
        for (uint32_t i = 0; i < n_bbs; ++i)
            if (bbs_ptr[i].srcAccessMask & (VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT))
                bbs_ptr[i].srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
        for (uint32_t i = 0; i < n_ibs; ++i)
            if (ibs_ptr[i].srcAccessMask & (VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT))
                ibs_ptr[i].srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
    }
    if (n_bbs == 0u && !(dstS & VK_PIPELINE_STAGE_HOST_BIT)) {
        bool ib_src_xfer = false, ib_dst_xfer = false;
        for (uint32_t i = 0; i < n_ibs; ++i) {
            if (ibs_ptr[i].oldLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ||
                ibs_ptr[i].oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) ib_src_xfer = true;
            if (ibs_ptr[i].newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ||
                ibs_ptr[i].newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) ib_dst_xfer = true;
        }
        if (n_ibs == 0u && dstS == VK_PIPELINE_STAGE_TRANSFER_BIT &&
            (srcS == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT ||
             (srcS == (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT) && !scb->barriers.xfer_for(smrast::icd::kStageTransfer)))) {
            scb->barriers.defer_dst(smrast::icd::kStageTransfer);
            return;
        }
        const VkPipelineStageFlags defer_bits = dstS & (VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT);
        const bool can_defer_v28 =
            ((srcS & ~(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT)) == 0u && srcS != 0u);
        if (can_defer_v28 && !ib_dst_xfer &&
            (dstS & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) != 0u && defer_bits != 0u &&
            (dstS & ~(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT)) == 0u) {
            bool all_mb_keep_comp = true;
            constexpr VkAccessFlags kNonCompDst = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
            for (uint32_t i = 0; i < n_mbs; ++i)
                if (mbs_ptr[i].dstAccessMask != 0u && (mbs_ptr[i].dstAccessMask & ~kNonCompDst) == 0u) { all_mb_keep_comp = false; break; }
            for (uint32_t i = 0; i < n_ibs && all_mb_keep_comp; ++i)
                if (ibs_ptr[i].dstAccessMask != 0u && (ibs_ptr[i].dstAccessMask & ~kNonCompDst) == 0u) { all_mb_keep_comp = false; break; }
            if (all_mb_keep_comp) {
                scb->barriers.defer_dst(sm_vk_to_stage_bits(defer_bits));
                dstS = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                auto narrow_da = [&](VkAccessFlags& da, VkAccessFlags& sa) {
                    da &= ~kNonCompDst;
                    if (da & VK_ACCESS_MEMORY_READ_BIT)  da = (da & ~VK_ACCESS_MEMORY_READ_BIT)  | VK_ACCESS_SHADER_READ_BIT;
                    if (da & VK_ACCESS_MEMORY_WRITE_BIT) da = (da & ~VK_ACCESS_MEMORY_WRITE_BIT) | VK_ACCESS_SHADER_WRITE_BIT;
                    if (sa & VK_ACCESS_MEMORY_WRITE_BIT) {
                        sa = (sa & ~VK_ACCESS_MEMORY_WRITE_BIT) | VK_ACCESS_SHADER_WRITE_BIT |
                             ((srcS & VK_PIPELINE_STAGE_TRANSFER_BIT) ? (VkAccessFlags)VK_ACCESS_TRANSFER_WRITE_BIT : (VkAccessFlags)0u);
                    }
                };
                for (uint32_t i = 0; i < n_mbs; ++i) narrow_da(mbs_ptr[i].dstAccessMask, mbs_ptr[i].srcAccessMask);
                for (uint32_t i = 0; i < n_ibs; ++i) narrow_da(ibs_ptr[i].dstAccessMask, ibs_ptr[i].srcAccessMask);
            }
        }
        const uint8_t dst_bits = sm_vk_to_stage_bits(dstS);
        const bool need_xsrc_for_dst = ib_src_xfer || scb->barriers.xfer_for(dst_bits);
        if (!need_xsrc_for_dst && (srcS & VK_PIPELINE_STAGE_TRANSFER_BIT)) {
            srcS &= ~VK_PIPELINE_STAGE_TRANSFER_BIT;
            for (uint32_t i = 0; i < n_mbs; ++i)
                mbs_ptr[i].srcAccessMask &= ~(VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            for (uint32_t i = 0; i < n_ibs; ++i)
                ibs_ptr[i].srcAccessMask &= ~(VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            if (n_ibs == 0u && srcS == 0u) return;
        }
        if (n_ibs == 0u && !scb->barriers.comp_for(dst_bits) && !scb->barriers.xfer_for(dst_bits)) return;
    } else if (n_bbs == 0u && n_ibs == 0u &&
        !(dstS & (VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT))) {
        const bool dst_xfer = (dstS & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u;
        if (!dst_xfer) {
            if (!scb->barriers.comp_for(smrast::icd::kStageCompute) && !scb->barriers.xfer_for(smrast::icd::kStageCompute)) return;
            if (!scb->barriers.xfer_for(smrast::icd::kStageCompute) && (srcS & VK_PIPELINE_STAGE_TRANSFER_BIT)) {
                srcS &= ~VK_PIPELINE_STAGE_TRANSFER_BIT;
                for (uint32_t i = 0; i < n_mbs; ++i) mbs_ptr[i].srcAccessMask &= ~(VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
                if (srcS == 0u) srcS = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            }
        } else {
            if (!scb->barriers.comp_for(smrast::icd::kStageCompute | smrast::icd::kStageTransfer) && !scb->barriers.xfer_for(smrast::icd::kStageCompute | smrast::icd::kStageTransfer)) return;
        }
    }
    if (srcS == 0u) srcS = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    if (dstS == 0u) dstS = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    static const bool kBarProf = (sm_config().bar_prof);
    if (__builtin_expect(kBarProf, 0)) {
        static std::atomic<uint64_t> bp_emit{0}, bp_mb{0}, bp_bb{0}, bp_ib{0}, bp_ib_same{0}, bp_war{0}, bp_lin{0};
        static std::atomic<uint64_t> bp_mb_cs{0}, bp_mb_cs_nobda{0}, bp_mb_xfer{0};
        bp_emit.fetch_add(1, std::memory_order_relaxed);
        if (n_mbs) {
            bp_mb.fetch_add(1, std::memory_order_relaxed);
            if (n_bbs == 0u && n_ibs == 0u && srcS == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT && dstS == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) {
                bp_mb_cs.fetch_add(1, std::memory_order_relaxed);
                if (!scb->cur_comp_pipe || scb->cur_comp_pipe->bda_write_mode == 0u)
                    bp_mb_cs_nobda.fetch_add(1, std::memory_order_relaxed);
            } else if ((srcS | dstS) & VK_PIPELINE_STAGE_TRANSFER_BIT) {
                bp_mb_xfer.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (n_bbs) bp_bb.fetch_add(1, std::memory_order_relaxed);
        if (n_ibs) {
            bp_ib.fetch_add(1, std::memory_order_relaxed);
            bool all_same = true;
            for (uint32_t ii = 0; ii < n_ibs; ++ii) if (ibs_ptr[ii].oldLayout != ibs_ptr[ii].newLayout) { all_same = false; break; }
            if (all_same) bp_ib_same.fetch_add(1, std::memory_order_relaxed);
        }
        if (has_war_exec && n_mbs == 0u && n_bbs == 0u && n_ibs == 0u) bp_war.fetch_add(1, std::memory_order_relaxed);
        if (need_lin_mb) bp_lin.fetch_add(1, std::memory_order_relaxed);
        uint64_t n_e = bp_emit.load(std::memory_order_relaxed);
        if ((n_e % 20000ULL) == 0ULL) {
            fprintf(stderr, "[SmBar2-PROF] emit=%llu (mb=%llu[cs2cs=%llu nobda=%llu xfer=%llu] bb=%llu ib=%llu[sameLay=%llu] warOnly=%llu linMb=%llu)\n",
                    (unsigned long long)n_e, (unsigned long long)bp_mb.load(std::memory_order_relaxed),
                    (unsigned long long)bp_mb_cs.load(std::memory_order_relaxed),
                    (unsigned long long)bp_mb_cs_nobda.load(std::memory_order_relaxed),
                    (unsigned long long)bp_mb_xfer.load(std::memory_order_relaxed),
                    (unsigned long long)bp_bb.load(std::memory_order_relaxed), (unsigned long long)bp_ib.load(std::memory_order_relaxed),
                    (unsigned long long)bp_ib_same.load(std::memory_order_relaxed), (unsigned long long)bp_war.load(std::memory_order_relaxed),
                    (unsigned long long)bp_lin.load(std::memory_order_relaxed));
            fflush(stderr);
        }
    }
    scb->dev->fn.CmdPipelineBarrier(scb->real_cb, srcS, dstS, di->dependencyFlags,
                                    n_mbs, mbs_ptr, n_bbs, bbs_ptr, n_ibs, ibs_ptr);
    sm_barrier2_update_cb_tracking(scb, srcS, dstS, n_mbs, mbs_ptr);
}

VKAPI_ATTR VkResult VKAPI_CALL sm_QueueSubmit2(
        VkQueue queue, uint32_t count, const VkSubmitInfo2* submits, VkFence fence) {
    if (__builtin_expect(sm_trace_sync_on(), 0)) {
        fprintf(stderr, "[SmSync] QueueSubmit2(q=%p, n=%u, fence=%p)", (void*)queue, count, (void*)fence);
        for (uint32_t i = 0; i < count; ++i) {
            fprintf(stderr, " [%u:cb=%u w(", i, submits[i].commandBufferInfoCount);
            for (uint32_t j = 0; j < submits[i].waitSemaphoreInfoCount; ++j)
                fprintf(stderr, "%s%p=%llu", j ? "," : "", (void*)submits[i].pWaitSemaphoreInfos[j].semaphore, (unsigned long long)submits[i].pWaitSemaphoreInfos[j].value);
            fprintf(stderr, ") s(");
            for (uint32_t j = 0; j < submits[i].signalSemaphoreInfoCount; ++j)
                fprintf(stderr, "%s%p=%llu", j ? "," : "", (void*)submits[i].pSignalSemaphoreInfos[j].semaphore, (unsigned long long)submits[i].pSignalSemaphoreInfos[j].value);
            fprintf(stderr, ")]");
        }
        fprintf(stderr, "\n"); fflush(stderr);
    }
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_sfence();
#endif
    auto* q = reinterpret_cast<SmQueue*>(queue);
    if (sm_graph_dump_active()) {
        for (uint32_t i = 0; i < count; ++i) {
            fprintf(stderr, "[SmGraph] SUBMIT2(sub=%u/%u ncb=%u wait=%u sig=%u fence=%p cbs=",
                    i, count, submits[i].commandBufferInfoCount, submits[i].waitSemaphoreInfoCount,
                    submits[i].signalSemaphoreInfoCount, (void*)fence);
            for (uint32_t j = 0; j < submits[i].commandBufferInfoCount; ++j)
                fprintf(stderr, "%s%p", j ? "," : "", (void*)submits[i].pCommandBufferInfos[j].commandBuffer);
            fprintf(stderr, ")\n");
        }
    }
    if (__builtin_expect(g_sm_tap_enabled, 0)) {
        for (uint32_t i = 0; i < count; ++i) {
            if (submits[i].commandBufferInfoCount > 0 && submits[i].pCommandBufferInfos) {
                std::vector<SmCommandBuffer*> scbs(submits[i].commandBufferInfoCount);
                for (uint32_t j = 0; j < submits[i].commandBufferInfoCount; ++j)
                    scbs[j] = reinterpret_cast<SmCommandBuffer*>(submits[i].pCommandBufferInfos[j].commandBuffer);
                sm_tap_on_submit(scbs.data(), (uint32_t)scbs.size());
            }
        }
    }
    if (__builtin_expect(g_sm_calllog_enabled, 0)) {
        for (uint32_t i = 0; i < count; ++i) {
            if (submits[i].commandBufferInfoCount > 0 && submits[i].pCommandBufferInfos) {
                std::vector<void*> scbs(submits[i].commandBufferInfoCount);
                for (uint32_t j = 0; j < submits[i].commandBufferInfoCount; ++j)
                    scbs[j] = reinterpret_cast<void*>(submits[i].pCommandBufferInfos[j].commandBuffer);
                sm_calllog_on_submit(scbs.data(), (uint32_t)scbs.size());
            }
        }
    }
    if (q->dev->fn.QueueSubmit2) {
        bool has_dag_segs = false;
        for (uint32_t i = 0; i < count && !has_dag_segs; ++i) {
            for (uint32_t j = 0; j < submits[i].commandBufferInfoCount; ++j) {
                if (!reinterpret_cast<SmCommandBuffer*>(submits[i].pCommandBufferInfos[j].commandBuffer)->dag_segs.empty()) {
                    has_dag_segs = true;
                    break;
                }
            }
        }
        if (has_dag_segs) {
            VkResult r = sm_dag_execute_submit2(q, count, submits, fence);
            if (r == VK_SUCCESS) {
                VkSemaphore tl_s = VK_NULL_HANDLE; uint64_t tl_v = 0ull;
                for (uint32_t si = count; si > 0u && !tl_s; --si) {
                    const auto& sb = submits[si - 1u];
                    for (uint32_t k = 0u; k < sb.signalSemaphoreInfoCount && sb.pSignalSemaphoreInfos; ++k) {
                        if (sb.pSignalSemaphoreInfos[k].semaphore && sb.pSignalSemaphoreInfos[k].value > 0ull) {
                            tl_s = sb.pSignalSemaphoreInfos[k].semaphore; tl_v = sb.pSignalSemaphoreInfos[k].value;
                        }
                    }
                }
                sm_rings_record_submit(q->dev, q, fence, tl_s, tl_v);
                if (__builtin_expect(sm_config().ring_strict && sm_rings_any_overflow(q->dev), 0)) {
                    sm_rings_print_summary(q->dev);
                    r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
                }
            }
            if (g_sm_prof_en) g_sm_prof.submits.fetch_add(1, std::memory_order_relaxed);
            sm_xray_on_submit(q);
            return r;
        }
        // Forward directly to native vkQueueSubmit2 so 64-bit Timeline Semaphores & values work 100% natively!
        std::vector<VkSubmitInfo2> mod(count);
        std::vector<std::vector<VkSemaphoreSubmitInfo>> wsems(count), ssems(count);
        std::vector<std::vector<VkCommandBufferSubmitInfo>> cbs(count);
        for (uint32_t i = 0; i < count; ++i) {
            mod[i] = submits[i];
            if (submits[i].waitSemaphoreInfoCount > 0 && submits[i].pWaitSemaphoreInfos) {
                wsems[i].assign(submits[i].pWaitSemaphoreInfos, submits[i].pWaitSemaphoreInfos + submits[i].waitSemaphoreInfoCount);
                const bool widen_xfer = sm_has_compute_bda_copy(q->dev);
                constexpr VkPipelineStageFlags2 kXfer2 = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                for (auto& ws : wsems[i]) { ws.stageMask = sanitize_stage_mask2(ws.stageMask); if (widen_xfer && (ws.stageMask & kXfer2)) ws.stageMask |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT; }
                mod[i].pWaitSemaphoreInfos = wsems[i].data();
            }
            if (submits[i].commandBufferInfoCount > 0 && submits[i].pCommandBufferInfos) {
                cbs[i].assign(submits[i].pCommandBufferInfos, submits[i].pCommandBufferInfos + submits[i].commandBufferInfoCount);
                for (auto& cb : cbs[i]) cb.commandBuffer = reinterpret_cast<SmCommandBuffer*>(cb.commandBuffer)->real_cb;
                mod[i].pCommandBufferInfos = cbs[i].data();
            }
            if (submits[i].signalSemaphoreInfoCount > 0 && submits[i].pSignalSemaphoreInfos) {
                ssems[i].assign(submits[i].pSignalSemaphoreInfos, submits[i].pSignalSemaphoreInfos + submits[i].signalSemaphoreInfoCount);
                const bool widen_xfer_s = sm_has_compute_bda_copy(q->dev);
                constexpr VkPipelineStageFlags2 kXfer2S = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                for (auto& ss : ssems[i]) { ss.stageMask = sanitize_stage_mask2(ss.stageMask); if (widen_xfer_s && (ss.stageMask & kXfer2S)) ss.stageMask |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT; }
                mod[i].pSignalSemaphoreInfos = ssems[i].data();
            }
        }
        uint64_t t0_s2 = g_sm_tldiag_env ? sm_prof_now_us() : 0;
        VkResult r = VK_SUCCESS;
        {
            std::lock_guard<std::mutex> qlk(q->mtx);
            r = q->dev->fn.QueueSubmit2(q->real_q, count, mod.data(), fence);
            static const bool kFaultSync = (sm_config().fault_sync);
            if (g_sm_fault_trace_en && kFaultSync && r == VK_SUCCESS && count > 0) {
                bool has_cb = false;
                for (uint32_t i = 0; i < count; ++i)
                    if (submits[i].commandBufferInfoCount > 0) { has_cb = true; break; }
                if (has_cb) {
                    VkResult wr = q->dev->fn.QueueWaitIdle(q->real_q);
                    if (wr != VK_SUCCESS) {
                        sm_fault_bc_dump("QueueSubmit2/QueueWaitIdle", wr);
                        r = wr;
                    }
                }
            }
        }
        if (r == VK_SUCCESS) {
            VkSemaphore tl_s = VK_NULL_HANDLE; uint64_t tl_v = 0ull;
            for (uint32_t si = count; si > 0u && !tl_s; --si) {
                const auto& sb = submits[si - 1u];
                for (uint32_t k = 0u; k < sb.signalSemaphoreInfoCount && sb.pSignalSemaphoreInfos; ++k) {
                    if (sb.pSignalSemaphoreInfos[k].semaphore && sb.pSignalSemaphoreInfos[k].value > 0ull) {
                        tl_s = sb.pSignalSemaphoreInfos[k].semaphore; tl_v = sb.pSignalSemaphoreInfos[k].value;
                    }
                }
            }
            sm_rings_record_submit(q->dev, q, fence, tl_s, tl_v);
            if (__builtin_expect(sm_config().ring_strict && sm_rings_any_overflow(q->dev), 0)) {
                sm_rings_print_summary(q->dev);
                r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
            }
        }
        if (r != VK_SUCCESS) sm_fault_bc_dump("QueueSubmit2", r);
        if (g_sm_tldiag_env) {
            uint64_t sv0 = (count && submits[0].signalSemaphoreInfoCount >= 1 && submits[0].pSignalSemaphoreInfos) ? submits[0].pSignalSemaphoreInfos[0].value : 0ull;
            uint64_t sv1 = (count && submits[0].signalSemaphoreInfoCount >= 2 && submits[0].pSignalSemaphoreInfos) ? submits[0].pSignalSemaphoreInfos[1].value : 0ull;
            sm_tldiag_rec("SUBMIT2", t0_s2, sm_prof_now_us() - t0_s2, count ? submits[0].commandBufferInfoCount : 0, sv0, sv1);
        }
        if (g_sm_prof_en) g_sm_prof.submits.fetch_add(1, std::memory_order_relaxed);
        sm_xray_on_submit(q);
        SM_TRACE("QueueSubmit2(n=%u, cb0=%u, w0=%u, s0=%u, sval0=%llu, fence=%p) -> %d",
                 count, count ? submits[0].commandBufferInfoCount : 0,
                 count ? submits[0].waitSemaphoreInfoCount : 0,
                 count ? submits[0].signalSemaphoreInfoCount : 0,
                 (count && submits[0].signalSemaphoreInfoCount && submits[0].pSignalSemaphoreInfos) ? (unsigned long long)submits[0].pSignalSemaphoreInfos[0].value : 0ull,
                 (void*)fence, (int)r);
        if (r == VK_ERROR_DEVICE_LOST) { q->dev->device_lost.store(true, std::memory_order_release); sm_dump_device_fault(q->dev, q, "QueueSubmit2", r); }
        if (r != VK_SUCCESS) fprintf(stderr, "[SmRast] ERROR: QueueSubmit2 returned %d\n", (int)r);
        return r;
    }
    // Fallback preserving Timeline Semaphore values via VkTimelineSemaphoreSubmitInfo
    std::vector<VkSubmitInfo> sis(count);
    std::vector<VkTimelineSemaphoreSubmitInfo> tsis(count);
    std::vector<std::vector<VkCommandBuffer>> cbs(count);
    std::vector<std::vector<VkSemaphore>> wsems(count), ssems(count);
    std::vector<std::vector<uint64_t>> wvals(count), svals(count);
    std::vector<std::vector<VkPipelineStageFlags>> wstages(count);
    for (uint32_t i = 0; i < count; ++i) {
        sis[i].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        tsis[i].sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        for (uint32_t j = 0; j < submits[i].waitSemaphoreInfoCount; ++j) {
            wsems[i].push_back(submits[i].pWaitSemaphoreInfos[j].semaphore);
            wvals[i].push_back(submits[i].pWaitSemaphoreInfos[j].value);
            wstages[i].push_back(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
        for (uint32_t j = 0; j < submits[i].commandBufferInfoCount; ++j) {
            cbs[i].push_back(reinterpret_cast<SmCommandBuffer*>(submits[i].pCommandBufferInfos[j].commandBuffer)->real_cb);
        }
        for (uint32_t j = 0; j < submits[i].signalSemaphoreInfoCount; ++j) {
            ssems[i].push_back(submits[i].pSignalSemaphoreInfos[j].semaphore);
            svals[i].push_back(submits[i].pSignalSemaphoreInfos[j].value);
        }
        tsis[i].waitSemaphoreValueCount = (uint32_t)wvals[i].size();
        tsis[i].pWaitSemaphoreValues = wvals[i].data();
        tsis[i].signalSemaphoreValueCount = (uint32_t)svals[i].size();
        tsis[i].pSignalSemaphoreValues = svals[i].data();
        sis[i].pNext = &tsis[i];
        sis[i].waitSemaphoreCount = (uint32_t)wsems[i].size();
        sis[i].pWaitSemaphores = wsems[i].data();
        sis[i].pWaitDstStageMask = wstages[i].data();
        sis[i].commandBufferCount = (uint32_t)cbs[i].size();
        sis[i].pCommandBuffers = cbs[i].data();
        sis[i].signalSemaphoreCount = (uint32_t)ssems[i].size();
        sis[i].pSignalSemaphores = ssems[i].data();
    }
    return q->dev->fn.QueueSubmit(q->real_q, count, sis.data(), fence);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdPipelineBarrier(
        VkCommandBuffer cb, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS, VkDependencyFlags dep,
        uint32_t mbc, const VkMemoryBarrier* mbs, uint32_t bbc, const VkBufferMemoryBarrier* bbs,
        uint32_t ibc, const VkImageMemoryBarrier* ibs) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BARRIER;
        uint32_t mbc_s = mbs ? mbc : 0u;
        uint32_t bbc_s = bbs ? bbc : 0u;
        uint32_t ibc_s = ibs ? ibc : 0u;
        c.u[0] = (uint32_t)srcS; c.u[1] = (uint32_t)dstS; c.u[2] = (uint32_t)dep;
        c.u[3] = mbc_s; c.u[4] = bbc_s; c.u[5] = ibc_s; c.u[6] = 1u; // Sync1 lossless payload
        size_t tot = mbc_s * sizeof(VkMemoryBarrier) + bbc_s * sizeof(VkBufferMemoryBarrier) + ibc_s * sizeof(VkImageMemoryBarrier);
        c.blob.resize(tot);
        uint8_t* p = c.blob.data();
        for (uint32_t i = 0; i < mbc_s; ++i) {
            VkMemoryBarrier m = mbs[i]; m.pNext = nullptr;
            memcpy(p, &m, sizeof(m)); p += sizeof(m);
        }
        for (uint32_t i = 0; i < bbc_s; ++i) {
            VkBufferMemoryBarrier b = bbs[i]; b.pNext = nullptr;
            memcpy(p, &b, sizeof(b)); p += sizeof(b);
        }
        for (uint32_t i = 0; i < ibc_s; ++i) {
            VkImageMemoryBarrier im = ibs[i]; im.pNext = nullptr;
            memcpy(p, &im, sizeof(im)); p += sizeof(im);
        }
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (!scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    sm_flush_layered_stack(scb);
    if (scb->in_dyn_rendering) sm_sync_dyn_local_read(scb);
    constexpr VkAccessFlags kAttachOnlyA =
        VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr VkAccessFlags kBufWriteA =
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    constexpr VkAccessFlags kHostA = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT;
    constexpr VkAccessFlags kAttachWrite1 =
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr VkPipelineStageFlags kAttachSrc1 =
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    if (scb->rp_buckets_deferred) {
        bool must_flush_rp = false;
        for (uint32_t i = 0; i < bbc && !must_flush_rp; ++i)
            if ((bbs[i].dstAccessMask & kBufWriteA) != 0u) must_flush_rp = true;
        for (uint32_t i = 0; i < mbc && !must_flush_rp; ++i) {
            if ((mbs[i].dstAccessMask & kHostA) != 0u) must_flush_rp = true;
            else if (scb->deferred_rp_has_opt_sync &&
                     ((mbs[i].srcAccessMask & (kAttachWrite1 | VK_ACCESS_MEMORY_WRITE_BIT)) != 0u) &&
                     ((srcS & kAttachSrc1) != 0u) && ((mbs[i].dstAccessMask & ~kAttachOnlyA) != 0u))
                must_flush_rp = true;
        }
        for (uint32_t i = 0; i < ibc && !must_flush_rp; ++i) {
            auto* si = from_h<SmImage>(ibs[i].image);
            if (!si) continue;
            bool is_def_att = (si == scb->deferred_rp_dep);
            for (uint32_t r = 0; !is_def_att && r < scb->deferred_rp_col_cnt; ++r)
                if (si == scb->deferred_rp_cols[r]) is_def_att = true;
            if (is_def_att) {
                if (si->linear_aliased) {
                    if ((ibs[i].dstAccessMask & kHostA) != 0u || !si->real_layout_inited) must_flush_rp = true;
                } else {
                    if (sm_layout_needs_image_sync(ibs[i].newLayout) ||
                        ibs[i].oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
                        (ibs[i].dstAccessMask & ~kAttachOnlyA) != 0u || (ibs[i].dstAccessMask & kHostA) != 0u)
                        must_flush_rp = true;
                }
            }
        }
        if (must_flush_rp) {
            scb->rp_buckets_deferred = false;
            if (g_sm_prof_en) g_sm_prof.wave_xrp_bar.fetch_add(1, std::memory_order_relaxed);
            sm_flush_draw_batch(scb);
        }
    } else {
        sm_flush_draw_batch(scb);
    }
    if (!scb->wave_rt_jobs.empty()) {
        constexpr VkPipelineStageFlags kSrcFsStage =
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
        constexpr VkPipelineStageFlags kDstXferStage =
            VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        const bool is_war_xfer_stage = ((srcS & kSrcFsStage) != 0u && (dstS & kDstXferStage) != 0u);
        static const bool kNoLazyBarWave1 = (false);
        const bool any_ovf_imgs1 = scb->dev->any_ds_imgs_overflow.load(std::memory_order_relaxed);
        for (uint32_t i = 0; i < ibc; ++i) {
            auto* si = from_h<SmImage>(ibs[i].image);
            if (!si) continue;
            const bool need_img_wf = (kNoLazyBarWave1 || !si->linear_aliased || !si->real_layout_inited ||
                                      si->has_mem_alias_overlap || any_ovf_imgs1 ||
                                      (ibs[i].dstAccessMask & kHostA) != 0u);
            if (need_img_wf &&
                (sm_layout_needs_image_sync(ibs[i].newLayout) || (ibs[i].dstAccessMask & ~kAttachOnlyA) != 0u ||
                 (ibs[i].dstAccessMask & kHostA) != 0u)) {
                sm_wave_flush_if_img(scb, si, "bar1_img");
            }
        }
        for (uint32_t i = 0; i < bbc; ++i) {
            auto* sb = from_h<SmBuffer>(bbs[i].buffer);
            if (sb && sb->real_buf && ((bbs[i].dstAccessMask & kBufWriteA) != 0u || is_war_xfer_stage))
                sm_wave_flush_if_buf_write(scb, sb->real_buf, bbs[i].offset,
                                           (bbs[i].size == VK_WHOLE_SIZE) ? UINT64_MAX : (bbs[i].offset + bbs[i].size), "bar");
        }
        if (!scb->wave_rt_jobs.empty() && mbc > 0) {
            constexpr VkPipelineStageFlags kDstCompStage =
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            bool any_aliased = false, any_fs_job = false;
            for (const auto& j : scb->wave_rt_jobs) {
                if (j.has_fs) any_fs_job = true;
                if (j.dep_img && j.dep_img->has_mem_alias_overlap) any_aliased = true;
                for (uint32_t r = 0; r < SM_MAX_MRT && !any_aliased; ++r)
                    if (j.col_imgs[r] && j.col_imgs[r]->has_mem_alias_overlap) any_aliased = true;
            }
            for (uint32_t i = 0; i < mbc; ++i) {
                bool bindless_raw = sm_dx12_barrier_sync_enabled() &&
                                    scb->dev->any_ds_imgs_overflow.load(std::memory_order_relaxed) &&
                                    ((mbs[i].srcAccessMask & kAttachOnlyA) != 0u) && ((mbs[i].dstAccessMask & ~kAttachOnlyA) != 0u);
                bool bindless_war = sm_dx12_barrier_sync_enabled() && any_fs_job &&
                                    (scb->dev->any_ds_bufs_overflow.load(std::memory_order_relaxed) ||
                                     scb->dev->any_app_cs_uses_bda.load(std::memory_order_relaxed)) &&
                                    ((srcS & kSrcFsStage) != 0u) &&
                                    ((dstS & kDstCompStage) != 0u) && ((mbs[i].dstAccessMask & kBufWriteA) != 0u);
                bool alias_raw = any_aliased && ((mbs[i].dstAccessMask & ~kAttachOnlyA) != 0u) &&
                                 ((mbs[i].srcAccessMask & (kAttachWrite1 | VK_ACCESS_MEMORY_WRITE_BIT)) != 0u) &&
                                 ((srcS & kAttachSrc1) != 0u);
                if ((mbs[i].dstAccessMask & kHostA) != 0u || alias_raw ||
                    bindless_raw || bindless_war) {
                    sm_wave_flush_all(scb, bindless_war ? 2u : 0u);
                    break;
                }
            }
        }
        if (!scb->wave_rt_jobs.empty() && is_war_xfer_stage && (mbc > 0u || (bbc == 0u && ibc == 0u))) {
            if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 80u) {
                fprintf(stderr, "[WaveDiag] BAR_WAR_XFER cb=%p jobs=%zu src=0x%x dst=0x%x mbc=%u\n",
                        (void*)scb, scb->wave_rt_jobs.size(), (unsigned)srcS, (unsigned)dstS, mbc);
            }
            for (auto& j : scb->wave_rt_jobs) j.war_xfer_synced = true;
        }
    }
    if (sm_dx12_barrier_sync_enabled()) {
        constexpr VkAccessFlags kExtImgWrite =
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        constexpr VkPipelineStageFlags kCompSrc =
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT |
            VK_PIPELINE_STAGE_TRANSFER_BIT;
        constexpr VkPipelineStageFlags kAttachDst =
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        for (uint32_t i = 0; i < ibc; ++i) {
            auto* si = from_h<SmImage>(ibs[i].image);
            if (!si || si->linear_aliased || si->is_swapchain) continue;
            bool ext_wr = ((ibs[i].srcAccessMask & kExtImgWrite) != 0u) ||
                          (((ibs[i].srcAccessMask & VK_ACCESS_MEMORY_WRITE_BIT) != 0u) &&
                           ((srcS & (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT)) != 0u));
            if (ext_wr ||
                ((si->usage & VK_IMAGE_USAGE_STORAGE_BIT) && ibs[i].oldLayout == VK_IMAGE_LAYOUT_GENERAL &&
                 ibs[i].newLayout != VK_IMAGE_LAYOUT_GENERAL)) {
                si->attach_dirty = false;
                si->real_img_dirty_external = true;
            }
        }
        for (uint32_t i = 0; i < mbc; ++i) {
            if ((srcS & kCompSrc) != 0u && (mbs[i].srcAccessMask & kExtImgWrite) != 0u &&
                (dstS & kAttachDst) != 0u) {
                sm_invalidate_storage_image_attaches(scb->dev);
                break;
            }
        }
    }
    if (scb->rp_buckets_deferred && scb->pending_syncs.empty() &&
        bbc == 0u && !sm_cb_xfer_any(scb) && !scb->barriers.comp_for(smrast::icd::kStageCompute)) {
        return;
    }
    if (scb->in_render_pass) sm_sync_subpass_inputs(scb);
    std::vector<bool> synced_in_bar(ibc, false);
    if (!scb->pending_syncs.empty()) {
        if (ibc > 0) {
            SmSyncJob jobs[12];
            uint32_t njobs = 0;
            auto flush_jobs = [&]() { if (njobs > 0) { sm_sync_attaches_batch(scb, jobs, njobs); njobs = 0; } };
            for (uint32_t i = 0; i < ibc; ++i) {
                const auto& b = ibs[i];
                auto* si = from_h<SmImage>(b.image);
                if (!si) continue;
                if (sm_layout_needs_image_sync(b.newLayout)) {
                    const uint32_t b_m0 = b.subresourceRange.baseMipLevel;
                    const uint32_t b_mc = (b.subresourceRange.levelCount == VK_REMAINING_MIP_LEVELS) ? (si->mip_levels > b_m0 ? si->mip_levels - b_m0 : 1u) : b.subresourceRange.levelCount;
                    const uint32_t b_l0 = b.subresourceRange.baseArrayLayer;
                    const uint32_t b_lc = (b.subresourceRange.layerCount == VK_REMAINING_ARRAY_LAYERS) ? (si->array_layers > b_l0 ? si->array_layers - b_l0 : 1u) : b.subresourceRange.layerCount;
                    const bool b_single_sub = (b_mc == 1u && b_lc == 1u);
                    for (auto& e : scb->pending_syncs) {
                        if (e.img != si || (!e.color && !e.stencil)) continue;
                        if (e.mip < b_m0 || e.mip >= b_m0 + b_mc) continue;
                        if (si->image_type != VK_IMAGE_TYPE_3D && (e.layer < b_l0 || e.layer >= b_l0 + b_lc)) continue;
                        uint32_t mw = std::max(1u, si->extent.width >> e.mip), mh = std::max(1u, si->extent.height >> e.mip);
                        if (e.color && si->real_img && si->attach_buf) {
                            if (njobs >= 12) flush_jobs();
                            VkImageLayout jlay = b_single_sub ? b.newLayout : ((b.oldLayout != VK_IMAGE_LAYOUT_UNDEFINED) ? b.oldLayout : e.layout);
                            jobs[njobs++] = {si->attach_buf, si->real_img, mw, mh, e.mip, e.layer, jlay, si->image_type == VK_IMAGE_TYPE_3D, si};
                            e.color = false;
                            if (b_single_sub) synced_in_bar[i] = true;
                        }
                        if (e.stencil && si->real_stencil_img && si->stencil_buf) {
                            if (njobs >= 12) flush_jobs();
                            jobs[njobs++] = {si->stencil_buf, si->real_stencil_img, mw, mh, e.mip, e.layer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false, si};
                            e.stencil = false;
                        }
                    }
                }
            }
            size_t w = 0;
            for (auto& e : scb->pending_syncs) if (e.color || e.stencil) scb->pending_syncs[w++] = e;
            scb->pending_syncs.resize(w);
            flush_jobs();
        }
        if (mbc > 0 && !scb->pending_syncs.empty()) {
            bool need_mb_sync = false;
            for (uint32_t i = 0; i < mbc && !need_mb_sync; ++i) {
                if (((mbs[i].srcAccessMask & (kAttachWrite1 | VK_ACCESS_MEMORY_WRITE_BIT)) != 0u) &&
                    ((srcS & kAttachSrc1) != 0u) && ((mbs[i].dstAccessMask & ~kAttachOnlyA) != 0u)) {
                    need_mb_sync = true;
                }
            }
            if (need_mb_sync) sm_flush_pending_syncs(scb);
        }
    }
    std::vector<VkMemoryBarrier> mmb(mbs, mbs + mbc);
    for (auto& b : mmb) { b.srcAccessMask = sanitize_access_mask(b.srcAccessMask); b.dstAccessMask = sanitize_access_mask(b.dstAccessMask); }
    std::vector<VkBufferMemoryBarrier> mbb(bbs, bbs + bbc);
    for (auto& b : mbb) {
        b.buffer = from_h<SmBuffer>(b.buffer)->real_buf;
        b.srcAccessMask = sanitize_access_mask(b.srcAccessMask);
        b.dstAccessMask = sanitize_access_mask(b.dstAccessMask);
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    }
    std::vector<VkImageMemoryBarrier> mib;
    mib.reserve(ibc * 2);
    bool need_lin_mb = false;
    for (uint32_t i = 0; i < ibc; ++i) {
        VkImageMemoryBarrier b = ibs[i];
        auto* si = from_h<SmImage>(b.image);
        if (sm_img_always_general(si)) {
            if (!si->real_layout_inited) {
                b.image = si->real_img;
                b.srcAccessMask = sanitize_access_mask(b.srcAccessMask);
                b.dstAccessMask = sanitize_access_mask(b.dstAccessMask);
                b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
                mib.push_back(b);
                si->real_layout_inited = true;
            }
            if (si->stencil_linear_aliased && si->real_stencil_img && !si->stencil_layout_inited) {
                VkImageMemoryBarrier sb = b;
                sb.image = si->real_stencil_img;
                sb.srcAccessMask = sanitize_access_mask(b.srcAccessMask);
                sb.dstAccessMask = sanitize_access_mask(b.dstAccessMask);
                sb.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                sb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                sb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                sb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                sb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                mib.push_back(sb);
                si->stencil_layout_inited = true;
            }
            need_lin_mb = true;
            continue;
        }
        bool has_stn = si->has_stencil && si->real_stencil_img && (b.subresourceRange.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT);
        b.image = si->real_img;
        b.srcAccessMask = sanitize_access_mask(b.srcAccessMask);
        b.dstAccessMask = sanitize_access_mask(b.dstAccessMask);
        b.oldLayout = synced_in_bar[i] ? sanitize_layout(b.newLayout) : sanitize_layout(b.oldLayout);
        si->real_layout_inited = true;
        b.newLayout = sanitize_layout(b.newLayout);
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        if (si->is_depth) b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        mib.push_back(b);
        if (has_stn) {
            if (si->stencil_linear_aliased) {
                if (!si->stencil_layout_inited) {
                    b.image = si->real_stencil_img;
                    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    mib.push_back(b);
                    si->stencil_layout_inited = true;
                }
            } else {
                b.image = si->real_stencil_img;
                b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                mib.push_back(b);
            }
        }
    }
    if (need_lin_mb) {
        VkPipelineStageFlags san_dst_c = sanitize_stage_mask(dstS);
        if (mmb.empty() && bbc == 0 && mib.empty() && !(san_dst_c & VK_PIPELINE_STAGE_HOST_BIT)) {
            // v1.6 Coalesce redundant linear_aliased-only barriers emitted by DXVK/apps!
            bool dst_needs_xfer = (san_dst_c & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u;
            if (!dst_needs_xfer) {
                if (!scb->barriers.comp_for(smrast::icd::kStageCompute) && !scb->barriers.xfer_img_dirty) return;
                if (!scb->barriers.xfer_img_dirty) {
                    static const bool kNoRgBarElide1 = (false);
                    if (!kNoRgBarElide1 && !scb->barriers.comp_img_unknown) {
                        bool any_conflict = false;
                        constexpr VkAccessFlags kWriteDst1 =
                            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                            VK_ACCESS_MEMORY_WRITE_BIT;
                        for (uint32_t i = 0; i < ibc && !any_conflict; ++i) {
                            const auto& b = ibs[i];
                            auto* si = from_h<SmImage>(b.image);
                            if (!si || !si->real_img) continue;
                            if (!sm_img_rg_alias_trackable(si)) { any_conflict = true; break; }
                            const uint32_t m0 = b.subresourceRange.baseMipLevel;
                            const uint32_t mc = (b.subresourceRange.levelCount == VK_REMAINING_MIP_LEVELS) ? (si->mip_levels > m0 ? si->mip_levels - m0 : 1u) : b.subresourceRange.levelCount;
                            const uint32_t l0 = b.subresourceRange.baseArrayLayer;
                            const uint32_t lc = (b.subresourceRange.layerCount == VK_REMAINING_ARRAY_LAYERS) ? (si->array_layers > l0 ? si->array_layers - l0 : 1u) : b.subresourceRange.layerCount;
                            const auto _sm1 = sm_img_mem_span(si);
                            any_conflict = scb->barriers.has_comp_img_conflict(si, m0, mc, l0, lc, (b.dstAccessMask & kWriteDst1) != 0u, &_sm1);
                        }
                        if (!any_conflict) return; // Wave 3D-3/3I: Disjoint Sync1 always_general barrier elided!
                    }
                    if (scb->barriers.comp_for(smrast::icd::kStageCompute)) emit_pure_compute_barrier(scb);
                    return;
                }
                emit_xfer_to_compute_barrier(scb);
                return;
            }
            if (!scb->barriers.comp_for(smrast::icd::kStageCompute | smrast::icd::kStageTransfer) && !scb->barriers.xfer_for(smrast::icd::kStageCompute | smrast::icd::kStageTransfer)) return;
            emit_compute_barrier(scb);
            return;
        }
        mmb.push_back({VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT});
    }
    VkPipelineStageFlags san_src = sanitize_stage_mask(srcS);
    VkPipelineStageFlags san_dst = sanitize_stage_mask(dstS);
    if (need_lin_mb) {
        san_src |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        san_dst |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    }
    if (scb->barriers.comp_emulated_xfer && (san_src & (VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT)) != 0u) {
        san_src |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        for (auto& m : mmb) if (m.srcAccessMask & (VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT)) m.srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
        for (auto& b : mbb) if (b.srcAccessMask & (VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT)) b.srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
        for (auto& im : mib) if (im.srcAccessMask & (VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT)) im.srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
    }
    scb->dev->fn.CmdPipelineBarrier(scb->real_cb, san_src, san_dst, dep,
                                    (uint32_t)mmb.size(), mmb.data(), bbc, mbb.data(), (uint32_t)mib.size(), mib.data());
    sm_barrier2_update_cb_tracking(scb, san_src, san_dst, (uint32_t)mmb.size(), mmb.empty() ? nullptr : mmb.data());
}

