// sync_clear_state.cpp — Fill/update/clear, blit, and dynamic graphics state commands
#include "sync_local.h"

VKAPI_ATTR void VKAPI_CALL sm_CmdFillBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize s, uint32_t v) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::FILL_BUF; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = o; c.off[1] = s; c.u[0] = v;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (!scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    if (scb->rp_buckets_deferred) {
        scb->rp_buckets_deferred = false;
        if (g_sm_prof_en) g_sm_prof.wave_xrp_cpy.fetch_add(1, std::memory_order_relaxed);
        sm_flush_draw_batch(scb);
        emit_compute_barrier(scb);
    }
    auto* sb = from_h<SmBuffer>(b);
    sm_wave_flush_if_buf_write(scb, sb->real_buf, o, (s == VK_WHOLE_SIZE) ? UINT64_MAX : (o + s), "fillbuf");
    sm_bump_idx_cache_gen_range(scb->dev, sb, o, s);
    sm_flush_deferred_bar_for_xfer(scb);
    {
        SmXrayGpuScope _xg_fb(scb, 6, "FillBuf(b=%llu)", (unsigned long long)s);
        scb->dev->fn.CmdFillBuffer(scb->real_cb, sb->real_buf, o, s, v);
    }
    sm_cb_mark_xfer(scb);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdUpdateBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize s, const void* d) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::UPD_BUF; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = o; c.off[1] = s;
        if (s && d) { c.blob.resize((size_t)s); memcpy(c.blob.data(), d, (size_t)s); }
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (!scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    if (scb->rp_buckets_deferred) {
        scb->rp_buckets_deferred = false;
        if (g_sm_prof_en) g_sm_prof.wave_xrp_cpy.fetch_add(1, std::memory_order_relaxed);
        sm_flush_draw_batch(scb);
        emit_compute_barrier(scb);
    }
    auto* sb = from_h<SmBuffer>(b);
    sm_wave_flush_if_buf_write(scb, sb->real_buf, o, o + s, "updbuf");
    sm_bump_idx_cache_gen_range(scb->dev, sb, o, s);
    sm_flush_deferred_bar_for_xfer(scb);
    {
        SmXrayGpuScope _xg_ub(scb, 6, "UpdBuf(b=%llu)", (unsigned long long)s);
        scb->dev->fn.CmdUpdateBuffer(scb->real_cb, sb->real_buf, o, s, d);
    }
    sm_cb_mark_xfer(scb);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdClearColorImage(VkCommandBuffer cb, VkImage i, VkImageLayout l, const VkClearColorValue* c, uint32_t n, const VkImageSubresourceRange* r) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd cmd{}; cmd.type = SmSecCmd::CLR_COL; cmd.h[0] = (uint64_t)(uintptr_t)i; cmd.u[0] = (uint32_t)l; cmd.u[1] = n;
        cmd.blob.resize(sizeof(VkClearColorValue) + n * sizeof(VkImageSubresourceRange));
        if (c) memcpy(cmd.blob.data(), c, sizeof(VkClearColorValue));
        if (n && r) memcpy(cmd.blob.data() + sizeof(VkClearColorValue), r, n * sizeof(VkImageSubresourceRange));
        scb->sec_cmds.push_back(std::move(cmd));
        return;
    }
    if (!scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    sm_flush_draw_batch(scb);
    auto* img = from_h<SmImage>(i);
    sm_wave_flush_if_img(scb, img);
    sm_flush_pending_syncs(scb);
    sm_flush_deferred_bar_for_xfer(scb);
    if (scb->has_gfx_rp) emit_compute_barrier(scb);
    bool full_sub0 = (img->mip_levels == 1 && img->array_layers == 1 && img->image_type != VK_IMAGE_TYPE_3D);
    if (!full_sub0 && n == 1 && r && r[0].baseMipLevel == 0 && r[0].baseArrayLayer == 0 &&
        (r[0].levelCount == 1 || r[0].levelCount == VK_REMAINING_MIP_LEVELS) &&
        (r[0].layerCount == 1 || r[0].layerCount == VK_REMAINING_ARRAY_LAYERS) &&
        img->attach_mip == 0 && img->attach_layer == 0 && img->image_type != VK_IMAGE_TYPE_3D) {
        full_sub0 = true;
    }
    if (img->attach_buf && (full_sub0 || img->linear_aliased)) {
        uint32_t cw[SM_MAX_MRT][4] = {{0}};
        pack_clear_words(*c, img->format, cw[0]);
        SmImage* cols[SM_MAX_MRT] = {img};
        sm_begin_pass_clear_mrt(scb, cols, nullptr, img->extent.width, img->extent.height, 1u, cw, 1.0f, 0u);
        img->real_img_dirty_external = false;
    } else if (!img->linear_aliased) {
        img->attach_dirty = false;
        img->real_img_dirty_external = true;
    }
    if (img->real_img && !img->linear_aliased) {
        sm_ensure_always_general_inited(scb, img);
        scb->dev->fn.CmdClearColorImage(scb->real_cb, img->real_img, sm_img_always_general(img) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(l), c, n, r);
        sm_cb_mark_xfer(scb);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdClearDepthStencilImage(VkCommandBuffer cb, VkImage i, VkImageLayout l, const VkClearDepthStencilValue* ds, uint32_t n, const VkImageSubresourceRange* r) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd cmd{}; cmd.type = SmSecCmd::CLR_DEP; cmd.h[0] = (uint64_t)(uintptr_t)i; cmd.u[0] = (uint32_t)l; cmd.u[1] = n;
        cmd.blob.resize(sizeof(VkClearDepthStencilValue) + n * sizeof(VkImageSubresourceRange));
        if (ds) memcpy(cmd.blob.data(), ds, sizeof(VkClearDepthStencilValue));
        if (n && r) memcpy(cmd.blob.data() + sizeof(VkClearDepthStencilValue), r, n * sizeof(VkImageSubresourceRange));
        scb->sec_cmds.push_back(std::move(cmd));
        return;
    }
    if (!scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    sm_flush_draw_batch(scb);
    auto* img = from_h<SmImage>(i);
    sm_wave_flush_if_img(scb, img);
    sm_flush_pending_syncs(scb);
    sm_flush_deferred_bar_for_xfer(scb);
    if (scb->has_gfx_rp) emit_compute_barrier(scb);
    VkImageAspectFlags amask = (n > 0 && r) ? r[0].aspectMask : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
    uint32_t mip = (n > 0 && r) ? r[0].baseMipLevel : 0u;
    uint32_t lay = (n > 0 && r) ? r[0].baseArrayLayer : 0u;
    uint32_t mw = std::max(1u, img->extent.width >> mip);
    uint32_t mh = std::max(1u, img->extent.height >> mip);
    VkImageLayout dst_l = (l == VK_IMAGE_LAYOUT_UNDEFINED) ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : sanitize_layout(l);
    if (amask & VK_IMAGE_ASPECT_DEPTH_BIT) {
        sm_cancel_pending_sync(scb, img, true, false);
        sm_ensure_image_attach_buf(scb->dev, img);
        uint32_t dbits = 0; memcpy(&dbits, &ds->depth, 4);
        scb->dev->fn.CmdFillBuffer(scb->real_cb, img->attach_buf, 0, (VkDeviceSize)mw * mh * 4, dbits);
        sm_cb_mark_xfer(scb);
        img->attach_dirty = true; img->attach_mip = (int32_t)mip; img->attach_layer = (int32_t)lay;
        img->hiz_valid = false;
        sm_sync_attach_to_image(scb, img, dst_l, mip, lay);
    }
    if ((amask & VK_IMAGE_ASPECT_STENCIL_BIT) && img->has_stencil) {
        sm_cancel_pending_sync(scb, img, false, true);
        sm_ensure_image_stencil_buf(scb->dev, img);
        scb->dev->fn.CmdFillBuffer(scb->real_cb, img->stencil_buf, 0, (VkDeviceSize)mw * mh * 4, ds->stencil & 0xFFu);
        sm_cb_mark_xfer(scb);
        img->stencil_dirty = true; img->stencil_mip = (int32_t)mip; img->stencil_layer = (int32_t)lay;
        sm_sync_stencil_to_image(scb, img, dst_l, mip, lay);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBlitImage(
        VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl,
        uint32_t regionCount, const VkImageBlit* regions, VkFilter filter) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BLIT_IMG; c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d;
        c.u[0] = (uint32_t)sl; c.u[1] = (uint32_t)dl; c.u[2] = regionCount; c.u[3] = (uint32_t)filter;
        if (regionCount && regions) { c.blob.resize(regionCount * sizeof(VkImageBlit)); memcpy(c.blob.data(), regions, regionCount * sizeof(VkImageBlit)); }
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (!scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    sm_flush_draw_batch(scb);
    if (g_sm_prof_en) g_sm_prof.blits.fetch_add(1, std::memory_order_relaxed);
    auto* dev = scb->dev;
    auto* si = from_h<SmImage>(s);
    auto* di = from_h<SmImage>(d);
    sm_wave_flush_if_img(scb, si);
    sm_wave_flush_if_img(scb, di);
    sm_flush_pending_syncs(scb);
    sm_flush_deferred_bar_for_xfer(scb);
    if (di) sm_cancel_pending_sync(scb, di, true, false);
    if (!si || !di || regionCount == 0 || !regions) return;
    std::vector<VkImageBlit> scaled_regions;
    if (si->msaa_scale > 1u || di->msaa_scale > 1u) {
        scaled_regions.assign(regions, regions + regionCount);
        int32_t sm = (int32_t)si->msaa_scale, dm = (int32_t)di->msaa_scale;
        for (auto& reg : scaled_regions) {
            reg.srcOffsets[0].x *= sm; reg.srcOffsets[0].y *= sm;
            reg.srcOffsets[1].x *= sm; reg.srcOffsets[1].y *= sm;
            reg.dstOffsets[0].x *= dm; reg.dstOffsets[0].y *= dm;
            reg.dstOffsets[1].x *= dm; reg.dstOffsets[1].y *= dm;
        }
        regions = scaled_regions.data();
    }
    SM_TRACE("BlitImage(s=%ux%u f=%d ad=%d -> d=%ux%u f=%d sc=%d n=%u)",
             si->extent.width, si->extent.height, (int)si->format, (int)si->attach_dirty,
             di->extent.width, di->extent.height, (int)di->format, (int)di->is_swapchain, regionCount);
    uint32_t si_st0 = si->linear_aliased ? si->row_stride_px : si->extent.width;
    uint32_t di_st0 = di->linear_aliased ? di->row_stride_px : di->extent.width;
    bool fast_full_copy = (regionCount == 1u && si != di &&
                           si->image_type != VK_IMAGE_TYPE_3D && di->image_type != VK_IMAGE_TYPE_3D &&
                           regions[0].srcSubresource.mipLevel == 0u && regions[0].dstSubresource.mipLevel == 0u &&
                           regions[0].srcSubresource.baseArrayLayer == 0u && regions[0].dstSubresource.baseArrayLayer == 0u &&
                           regions[0].srcSubresource.layerCount == 1u && regions[0].dstSubresource.layerCount == 1u &&
                           si->attach_buf && di->attach_buf && si->format == di->format &&
                           si_st0 == di_st0 &&
                           si->extent.width == di->extent.width && si->extent.height == di->extent.height &&
                           regions[0].srcOffsets[0].x == 0 && regions[0].srcOffsets[0].y == 0 &&
                           regions[0].srcOffsets[1].x == (int32_t)si->extent.width && regions[0].srcOffsets[1].y == (int32_t)si->extent.height &&
                           regions[0].dstOffsets[0].x == 0 && regions[0].dstOffsets[0].y == 0 &&
                           regions[0].dstOffsets[1].x == (int32_t)di->extent.width && regions[0].dstOffsets[1].y == (int32_t)di->extent.height);
    if (fast_full_copy) {
        if (!si->is_swapchain && !si->linear_aliased && si->real_img) {
            sm_sync_image_to_attach(scb, si, sl, 0u, 0u);
        }
        uint32_t bpp = si->is_depth ? 4u : sm_format_bpp(si->format);
        VkDeviceSize csz = si->linear_aliased ? (si->row_pitch_bytes * si->extent.height)
                                              : ((VkDeviceSize)si->extent.width * si->extent.height * bpp);
        emit_compute_barrier(scb);
        VkBufferCopy bc{0, 0, csz};
        dev->fn.CmdCopyBuffer(scb->real_cb, si->attach_buf, di->attach_buf, 1, &bc);
        sm_cb_mark_xfer(scb);
        di->attach_dirty = true;
        di->attach_mip = 0;
        di->attach_layer = 0;
        di->real_img_dirty_external = false;
        sm_sync_attach_to_image(scb, di, dl, 0u, 0u);
        return;
    }
    sm_ensure_image_attach_buf(dev, si);
    sm_ensure_image_attach_buf(dev, di);
    if (si->attach_buf && di->attach_buf) {
        uint32_t src_fc = si->is_depth ? 6u : sm_format_code(si->format);
        uint32_t dst_fc = di->is_depth ? 6u : sm_format_code(di->format);
        uint32_t sbpp   = si->is_depth ? 4u : sm_format_bpp(si->format);
        for (uint32_t ri = 0; ri < regionCount; ++ri) {
            const auto& reg = regions[ri];
            int dw = std::abs(reg.dstOffsets[1].x - reg.dstOffsets[0].x);
            int dh = std::abs(reg.dstOffsets[1].y - reg.dstOffsets[0].y);
            if (dw <= 0 || dh <= 0) continue;
            uint32_t smip   = reg.srcSubresource.mipLevel;
            uint32_t dmip   = reg.dstSubresource.mipLevel;
            uint32_t sw_mip = std::max(1u, si->extent.width  >> smip);
            uint32_t sh_mip = std::max(1u, si->extent.height >> smip);
            uint32_t dw_mip = std::max(1u, di->extent.width  >> dmip);
            uint32_t dh_mip = std::max(1u, di->extent.height >> dmip);
            uint32_t si_st  = (si->linear_aliased && smip == 0u) ? si->row_stride_px : sw_mip;
            uint32_t di_st  = (di->linear_aliased && dmip == 0u) ? di->row_stride_px : dw_mip;
            bool is_3d_s = (si->image_type == VK_IMAGE_TYPE_3D);
            bool is_3d_d = (di->image_type == VK_IMAGE_TYPE_3D);
            uint32_t sl_cnt = (reg.srcSubresource.layerCount == VK_REMAINING_ARRAY_LAYERS)
                              ? (si->array_layers > reg.srcSubresource.baseArrayLayer ? si->array_layers - reg.srcSubresource.baseArrayLayer : 1u)
                              : std::max(1u, reg.srcSubresource.layerCount);
            uint32_t dl_cnt = (reg.dstSubresource.layerCount == VK_REMAINING_ARRAY_LAYERS)
                              ? (di->array_layers > reg.dstSubresource.baseArrayLayer ? di->array_layers - reg.dstSubresource.baseArrayLayer : 1u)
                              : std::max(1u, reg.dstSubresource.layerCount);
            uint32_t dz_cnt = is_3d_d ? (uint32_t)std::max(1, std::abs(reg.dstOffsets[1].z - reg.dstOffsets[0].z)) : 1u;
            uint32_t lcnt   = (is_3d_s || is_3d_d) ? dz_cnt : std::min(sl_cnt, dl_cnt);
            bool full_dst = (std::min(reg.dstOffsets[0].x, reg.dstOffsets[1].x) <= 0 &&
                             std::min(reg.dstOffsets[0].y, reg.dstOffsets[1].y) <= 0 &&
                             std::max(reg.dstOffsets[0].x, reg.dstOffsets[1].x) >= (int)dw_mip &&
                             std::max(reg.dstOffsets[0].y, reg.dstOffsets[1].y) >= (int)dh_mip);
            for (uint32_t li = 0; li < lcnt; ++li) {
                uint32_t slay = is_3d_s
                    ? (uint32_t)std::clamp(reg.srcOffsets[0].z + (int)((li * (uint32_t)std::max(1, std::abs(reg.srcOffsets[1].z - reg.srcOffsets[0].z))) / std::max(1u, lcnt)),
                                           0, (int)std::max(1u, si->extent.depth >> smip) - 1)
                    : (reg.srcSubresource.baseArrayLayer + li);
                uint32_t dlay = is_3d_d
                    ? (uint32_t)std::clamp(std::min(reg.dstOffsets[0].z, reg.dstOffsets[1].z) + (int)li,
                                           0, (int)std::max(1u, di->extent.depth >> dmip) - 1)
                    : (reg.dstSubresource.baseArrayLayer + li);
                if (!si->is_swapchain && !si->linear_aliased && si->real_img) {
                    sm_sync_image_to_attach(scb, si, sl, smip, slay);
                }
                VkBuffer src_buf = si->attach_buf;
                if (si->attach_buf == di->attach_buf) {
                    VkDeviceSize sbytes = std::max<VkDeviceSize>(16, (VkDeviceSize)si_st * sh_mip * sbpp);
                    VkBuffer sc_buf = sm_ensure_blit_scratch(dev, sbytes);
                    if (sc_buf != VK_NULL_HANDLE) {
                        emit_compute_barrier(scb);
                        VkBufferCopy bc{0, 0, sbytes};
                        dev->fn.CmdCopyBuffer(scb->real_cb, si->attach_buf, sc_buf, 1, &bc);
                        sm_cb_mark_xfer(scb);
                        src_buf = sc_buf;
                    }
                }
                if (!full_dst && !di->is_swapchain && !di->linear_aliased && di->real_img) {
                    sm_sync_image_to_attach(scb, di, dl, dmip, dlay);
                }
                uint32_t bslot = 0;
                {
                    std::lock_guard<std::mutex> lk(dev->mtx);
                    bslot = dev->rast.blit_cursor % SmRasterEngine::MAX_AUX_SLOTS;
                    dev->rast.blit_cursor++;
                    VkDescriptorBufferInfo bi[2] = {
                        {src_buf, 0, VK_WHOLE_SIZE},
                        {di->attach_buf, 0, VK_WHOLE_SIZE},
                    };
                    VkWriteDescriptorSet ws[2] = {
                        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.blit_ds[bslot], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[0]},
                        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.blit_ds[bslot], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[1]},
                    };
                    dev->fn.UpdateDescriptorSets(dev->real_dev, 2, ws, 0, nullptr);
                }
                struct {
                    uint32_t sw, sh, dw, dh;
                    int32_t sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1;
                    uint32_t sfc, dfc, lin, pad;
                    uint32_t sstride, dstride;
                } pc = {
                    sw_mip, sh_mip, dw_mip, dh_mip,
                    reg.srcOffsets[0].x, reg.srcOffsets[0].y, reg.srcOffsets[1].x, reg.srcOffsets[1].y,
                    reg.dstOffsets[0].x, reg.dstOffsets[0].y, reg.dstOffsets[1].x, reg.dstOffsets[1].y,
                    src_fc, dst_fc,
                    (filter == VK_FILTER_LINEAR) ? 1u : 0u, 0u,
                    si_st, di_st
                };
                emit_compute_barrier(scb);
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.blit_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.blit_pl, 0, 1, &dev->rast.blit_ds[bslot], 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.blit_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                dev->fn.CmdDispatch(scb->real_cb, ((uint32_t)dw + 15) / 16, ((uint32_t)dh + 15) / 16, 1);
                sm_cb_mark_comp(scb);
                scb->comp_state_dirty = true;
                emit_compute_barrier(scb);
                di->attach_dirty = true;
                di->attach_mip = (int32_t)dmip;
                di->attach_layer = (int32_t)dlay;
                di->real_img_dirty_external = false;
                sm_sync_attach_to_image(scb, di, dl, dmip, dlay);
            }
        }
        return;
    }
    if (si->real_img && di->real_img) {
        sm_ensure_always_general_inited(scb, si);
        sm_ensure_always_general_inited(scb, di);
        VkImageCopy ic{};
        ic.srcSubresource = regions[0].srcSubresource;
        ic.dstSubresource = regions[0].dstSubresource;
        ic.extent = { std::min(si->extent.width, di->extent.width), std::min(si->extent.height, di->extent.height), 1 };
        dev->fn.CmdCopyImage(scb->real_cb, si->real_img, sm_img_always_general(si) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(sl),
                             di->real_img, sm_img_always_general(di) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(dl), 1, &ic);
        sm_cb_mark_xfer(scb);
    }
}

// VK_EXT_extended_dynamic_state / Vulkan 1.3 core
VKAPI_ATTR void VKAPI_CALL sm_CmdSetCullMode(VkCommandBuffer cb, VkCullModeFlags m) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_CULL; c.u[0] = m; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_cull = true; scb->dyn_cull = m; scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetFrontFace(VkCommandBuffer cb, VkFrontFace f) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_FF; c.u[0] = (uint32_t)f; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_front_face = true; scb->dyn_front_face = f; scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetPrimitiveTopology(VkCommandBuffer cb, VkPrimitiveTopology t) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_TOPO; c.u[0] = (uint32_t)t; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_topo = true; scb->dyn_topo = t; scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetViewportWithCount(VkCommandBuffer cb, uint32_t count, const VkViewport* vps) {
    if (count == 0 || !vps) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_VP; c.u[0] = 0; c.u[1] = count; c.u[2] = 1u;
        c.blob.resize(count * sizeof(VkViewport)); memcpy(c.blob.data(), vps, count * sizeof(VkViewport));
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    sm_CmdSetViewport(cb, 0, count, vps);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetScissorWithCount(VkCommandBuffer cb, uint32_t count, const VkRect2D* scs) {
    if (count == 0 || !scs) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_SC; c.u[0] = 0; c.u[1] = count; c.u[2] = 1u;
        c.blob.resize(count * sizeof(VkRect2D)); memcpy(c.blob.data(), scs, count * sizeof(VkRect2D));
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    sm_CmdSetScissor(cb, 0, count, scs);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBindVertexBuffers2(
        VkCommandBuffer cb, uint32_t first, uint32_t count, const VkBuffer* bufs, const VkDeviceSize* offs,
        const VkDeviceSize* pSizes, const VkDeviceSize* pStrides) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_CmdBindVertexBuffers(cb, first, count, bufs, offs);
    if ((pStrides || pSizes) && scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BIND_VB2_STRIDE; c.u[0] = first; c.u[1] = count;
        c.u[2] = pStrides ? 1u : 0u;
        c.u[3] = pSizes ? 1u : 0u;
        size_t sz_st = pStrides ? count * sizeof(VkDeviceSize) : 0u;
        size_t sz_sz = pSizes   ? count * sizeof(VkDeviceSize) : 0u;
        c.blob.resize(sz_st + sz_sz);
        if (pStrides) memcpy(c.blob.data(), pStrides, sz_st);
        if (pSizes)   memcpy(c.blob.data() + sz_st, pSizes, sz_sz);
        scb->sec_cmds.push_back(std::move(c));
    }
    if (pStrides && !scb->is_secondary) {
        bool str_changed = false;
        for (uint32_t i = 0; i < count && (first + i) < SM_MAX_VTX_BINDINGS; ++i) {
            uint32_t ns = (uint32_t)pStrides[i];
            if (!scb->has_dyn_vtx_stride[first + i] || scb->dyn_vtx_strides[first + i] != ns) str_changed = true;
            scb->dyn_vtx_strides[first + i] = ns;
            scb->has_dyn_vtx_stride[first + i] = true;
        }
        if (str_changed) scb->fast_ind.valid = false;
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthTestEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_DTEST; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_depth_test = true; scb->dyn_depth_test = (e != 0); scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthWriteEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_DWRITE; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_depth_write = true; scb->dyn_depth_write = (e != 0); scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthCompareOp(VkCommandBuffer cb, VkCompareOp op) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_DOP; c.u[0] = (uint32_t)op; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_depth_op = true; scb->dyn_depth_op = op; scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthBoundsTestEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_DB_EN; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_depth_bounds_en = true; scb->dyn_depth_bounds_en = (e != 0); scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetStencilTestEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_STEST; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_stencil_test = true; scb->dyn_stencil_test = (e != 0); scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetStencilOp(VkCommandBuffer cb, VkStencilFaceFlags mask, VkStencilOp failOp, VkStencilOp passOp, VkStencilOp depthFailOp, VkCompareOp cmpOp) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_SOP; c.u[0]=mask; c.u[1]=failOp; c.u[2]=passOp; c.u[3]=depthFailOp; c.u[4]=cmpOp;
        scb->sec_cmds.push_back(std::move(c)); return;
    }
    if (mask & VK_STENCIL_FACE_FRONT_BIT) { scb->has_dyn_stencil_op[0] = true; scb->dyn_stencil_fail[0] = failOp; scb->dyn_stencil_pass[0] = passOp; scb->dyn_stencil_dfail[0] = depthFailOp; scb->dyn_stencil_cmp[0] = cmpOp; }
    if (mask & VK_STENCIL_FACE_BACK_BIT)  { scb->has_dyn_stencil_op[1] = true; scb->dyn_stencil_fail[1] = failOp; scb->dyn_stencil_pass[1] = passOp; scb->dyn_stencil_dfail[1] = depthFailOp; scb->dyn_stencil_cmp[1] = cmpOp; }
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetRasterizerDiscardEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_RDISC; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_rast_discard = true; scb->dyn_rast_discard = (e != 0); scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthBiasEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_DBIAS_EN; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_depth_bias_en = true; scb->dyn_depth_bias_en = (e != 0); scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetPrimitiveRestartEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_PREST; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_prim_restart = true; scb->dyn_prim_restart = (e != 0); scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBeginConditionalRenderingEXT(VkCommandBuffer cb, const VkConditionalRenderingBeginInfoEXT* info) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb || !info || info->buffer == VK_NULL_HANDLE) return;
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BEGIN_COND_REND;
        c.h[0] = (uint64_t)(uintptr_t)info->buffer; c.off[0] = info->offset; c.u[0] = (uint32_t)info->flags;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    sm_flush_draw_batch(scb);
    scb->cond_render_active   = true;
    scb->cond_render_buf      = from_h<SmBuffer>(info->buffer);
    scb->cond_render_off      = info->offset;
    scb->cond_render_inverted = (info->flags & VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT) != 0;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdEndConditionalRenderingEXT(VkCommandBuffer cb) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb) return;
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::END_COND_REND;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    sm_flush_draw_batch(scb);
    scb->cond_render_active   = false;
    scb->cond_render_buf      = nullptr;
    scb->cond_render_off      = 0;
    scb->cond_render_inverted = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBindTransformFeedbackBuffersEXT(
        VkCommandBuffer cb, uint32_t firstBinding, uint32_t bindingCount,
        const VkBuffer* pBuffers, const VkDeviceSize* pOffsets, const VkDeviceSize* pSizes) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb || !pBuffers || !pOffsets) return;
    sm_flush_draw_batch(scb);
    for (uint32_t i = 0; i < bindingCount; ++i) {
        uint32_t b = firstBinding + i;
        if (b >= 4u) continue;
        SmBuffer* sb = pBuffers[i] ? from_h<SmBuffer>(pBuffers[i]) : nullptr;
        if (sb) sm_disable_idx_cache(scb->dev, sb, "xfb");
        scb->xfb_bufs[b]  = sb;
        scb->xfb_offs[b]  = pOffsets[i];
        VkDeviceSize rem  = (sb && sb->size > pOffsets[i]) ? (sb->size - pOffsets[i]) : 0;
        scb->xfb_sizes[b] = (pSizes && pSizes[i] != VK_WHOLE_SIZE) ? std::min(pSizes[i], rem) : rem;
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBeginTransformFeedbackEXT(
        VkCommandBuffer cb, uint32_t firstCounterBuffer, uint32_t counterBufferCount,
        const VkBuffer* pCounterBuffers, const VkDeviceSize* pCounterBufferOffsets) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb) return;
    sm_flush_draw_batch(scb);
    if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 0u);
    auto* dev = scb->dev;
    dev->fn.CmdFillBuffer(scb->real_cb, dev->rast.xfb_state_buf, 0, 16, 0u);
    if (pCounterBuffers) {
        for (uint32_t i = 0; i < counterBufferCount; ++i) {
            uint32_t b = firstCounterBuffer + i;
            if (b >= 4u || pCounterBuffers[i] == VK_NULL_HANDLE) continue;
            auto* cb_buf = from_h<SmBuffer>(pCounterBuffers[i]);
            if (cb_buf && cb_buf->real_buf) {
                VkDeviceSize off = pCounterBufferOffsets ? pCounterBufferOffsets[i] : 0;
                VkBufferCopy bc{off, (VkDeviceSize)b * 4u, 4u};
                dev->fn.CmdCopyBuffer(scb->real_cb, cb_buf->real_buf, dev->rast.xfb_state_buf, 1, &bc);
            }
        }
    }
    sm_cb_mark_xfer(scb);
    emit_compute_barrier(scb);
    scb->xfb_active = true;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdEndTransformFeedbackEXT(
        VkCommandBuffer cb, uint32_t firstCounterBuffer, uint32_t counterBufferCount,
        const VkBuffer* pCounterBuffers, const VkDeviceSize* pCounterBufferOffsets) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb) return;
    sm_flush_draw_batch(scb);
    auto* dev = scb->dev;
    if (pCounterBuffers) {
        emit_compute_barrier(scb);
        for (uint32_t i = 0; i < counterBufferCount; ++i) {
            uint32_t b = firstCounterBuffer + i;
            if (b >= 4u || pCounterBuffers[i] == VK_NULL_HANDLE) continue;
            auto* cb_buf = from_h<SmBuffer>(pCounterBuffers[i]);
            if (cb_buf && cb_buf->real_buf) {
                sm_bump_idx_cache_gen(dev, cb_buf);
                VkDeviceSize off = pCounterBufferOffsets ? pCounterBufferOffsets[i] : 0;
                VkBufferCopy bc{(VkDeviceSize)b * 4u, off, 4u};
                dev->fn.CmdCopyBuffer(scb->real_cb, dev->rast.xfb_state_buf, cb_buf->real_buf, 1, &bc);
            }
        }
        sm_cb_mark_xfer(scb);
        emit_compute_barrier(scb);
    }
    scb->xfb_active = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndirectByteCountEXT(
        VkCommandBuffer cb, uint32_t instanceCount, uint32_t firstInstance,
        VkBuffer counterBuffer, VkDeviceSize counterBufferOffset, uint32_t counterOffset, uint32_t vertexStride) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb || !counterBuffer || instanceCount == 0 || vertexStride == 0) return;
    sm_flush_draw_batch(scb);
    auto* dev = scb->dev;
    auto* cb_buf = from_h<SmBuffer>(counterBuffer);
    if (!cb_buf || !cb_buf->real_buf) return;
    auto& S0 = dev->rast.slot(0u);
    uint32_t params[4] = { counterOffset, vertexStride, instanceCount, firstInstance };
    dev->fn.CmdUpdateBuffer(scb->real_cb, S0.ind_disp_buf, 4136u * 4u, 16u, params);
    sm_cb_mark_xfer(scb);
    emit_compute_barrier(scb);

    VkDescriptorSet ids = VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        ids = dev->rast.ind_prep_ds[dev->rast.ind_cursor % dev->rast.ind_prep_ds.size()];
        dev->rast.ind_cursor++;
        VkBuffer ibufs[7] = { cb_buf->real_buf, dev->rast.vs_ubo_buf, S0.tile_count_buf, S0.ind_disp_buf, dev->rast.dummy_buf, dev->rast.dummy_buf, dev->rast.mega_meta_buf };
        VkDescriptorBufferInfo bi[7];
        VkWriteDescriptorSet ws[7];
        for (uint32_t k = 0; k < 7u; ++k) {
            bi[k] = {ibufs[k], 0, VK_WHOLE_SIZE};
            ws[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ids, k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[k]};
        }
        dev->fn.UpdateDescriptorSets(dev->real_dev, 7, ws, 0, nullptr);
    }
    struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } ipc = {
        (uint32_t)(counterBufferOffset >> 2), 0u, 0u, 0u, 0u, 0u, 0u, 0xFFFFFFFFu, 0u, 0xFFFFFFFDu, 0xFFFFFFFFu
    };
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &ids, 0, nullptr);
    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
    dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
    sm_cb_mark_comp(scb);
    emit_compute_barrier(scb);
    scb->comp_state_dirty = true;

    SmBuffer tmp_ind{};
    tmp_ind.real_buf = S0.ind_disp_buf;
    tmp_ind.size = 32768;
    sm_execute_draw_core(scb, 0, 1, 0, 0, 0, false, &tmp_ind, 4128u * 4u, nullptr, 0, 0);
    scb->fast_ind.valid = false;
}

void sm_barrier2_flush_deferred_and_waves(SmCommandBuffer* scb, const VkDependencyInfo* di) {
    constexpr VkAccessFlags2 kAttachOnlyAccess =
        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr VkAccessFlags2 kBufWriteAccess =
        VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
        VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    constexpr VkAccessFlags2 kHostAccess = VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT;
    constexpr VkAccessFlags2 kAttachWrite2 =
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr VkPipelineStageFlags2 kAttachSrc2 =
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
    if (scb->rp_buckets_deferred) {
        bool must_flush_rp = false;
        const char* xrp_bar_why = nullptr;
        for (uint32_t i = 0; i < di->bufferMemoryBarrierCount && !must_flush_rp; ++i) {
            if ((di->pBufferMemoryBarriers[i].dstAccessMask & kBufWriteAccess) != 0ULL) { must_flush_rp = true; xrp_bar_why = "bb"; }
        }
        for (uint32_t i = 0; i < di->memoryBarrierCount && !must_flush_rp; ++i) {
            const auto& m = di->pMemoryBarriers[i];
            if ((m.dstAccessMask & kHostAccess) != 0ULL) { must_flush_rp = true; xrp_bar_why = "mb_host"; }
            else if (scb->deferred_rp_has_opt_sync &&
                     ((m.srcAccessMask & (kAttachWrite2 | VK_ACCESS_2_MEMORY_WRITE_BIT)) != 0ULL) &&
                     ((m.srcStageMask & kAttachSrc2) != 0ULL) &&
                     ((m.dstAccessMask & ~kAttachOnlyAccess) != 0ULL)) {
                must_flush_rp = true; xrp_bar_why = "mb_opt";
            }
        }
        for (uint32_t i = 0; i < di->imageMemoryBarrierCount && !must_flush_rp; ++i) {
            const auto& b = di->pImageMemoryBarriers[i];
            auto* si = from_h<SmImage>(b.image);
            if (!si) continue;
            bool is_def_att = (si == scb->deferred_rp_dep);
            for (uint32_t r = 0; !is_def_att && r < scb->deferred_rp_col_cnt; ++r)
                if (si == scb->deferred_rp_cols[r]) is_def_att = true;
            if (is_def_att) {
                if (si->linear_aliased) {
                    if ((b.dstAccessMask & kHostAccess) != 0ULL || !si->real_layout_inited) {
                        must_flush_rp = true; xrp_bar_why = "ib_att";
                    }
                } else {
                    if (sm_layout_needs_image_sync(b.newLayout) ||
                        b.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
                        (b.dstAccessMask & ~kAttachOnlyAccess) != 0ULL ||
                        (b.dstAccessMask & kHostAccess) != 0ULL) {
                        must_flush_rp = true; xrp_bar_why = "ib_opt";
                    }
                }
            }
        }
        if (must_flush_rp) {
            scb->rp_buckets_deferred = false;
            if (g_sm_prof_en) g_sm_prof.wave_xrp_bar.fetch_add(1, std::memory_order_relaxed);
            if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 80u) {
                fprintf(stderr, "[WaveDiag] XRP_BAR2(%s) cb=%p mb=%u bb=%u ib=%u\n",
                        xrp_bar_why ? xrp_bar_why : "?", (void*)scb,
                        di->memoryBarrierCount, di->bufferMemoryBarrierCount, di->imageMemoryBarrierCount);
            }
            sm_flush_draw_batch(scb);
        }
    } else {
        sm_flush_draw_batch(scb);
    }
    if (!scb->wave_rt_jobs.empty()) {
        constexpr VkPipelineStageFlags2 kSrcFsStage2 =
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
        constexpr VkPipelineStageFlags2 kDstXferStage2 =
            VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT |
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        static const bool kNoLazyBarWave2 = (false);
        const bool any_ovf_imgs2 = scb->dev->any_ds_imgs_overflow.load(std::memory_order_relaxed);
        for (uint32_t i = 0; i < di->imageMemoryBarrierCount; ++i) {
            const auto& b = di->pImageMemoryBarriers[i];
            auto* si = from_h<SmImage>(b.image);
            if (!si) continue;
            const bool need_img_wf = (kNoLazyBarWave2 || !si->linear_aliased || !si->real_layout_inited ||
                                      si->has_mem_alias_overlap || any_ovf_imgs2 ||
                                      (b.dstAccessMask & kHostAccess) != 0ULL);
            if (need_img_wf &&
                (sm_layout_needs_image_sync(b.newLayout) || (b.dstAccessMask & ~kAttachOnlyAccess) != 0ULL ||
                 (b.dstAccessMask & kHostAccess) != 0ULL)) {
                sm_wave_flush_if_img(scb, si, "bar2_img");
            }
        }
        for (uint32_t i = 0; i < di->bufferMemoryBarrierCount; ++i) {
            const auto& b = di->pBufferMemoryBarriers[i];
            auto* sb = from_h<SmBuffer>(b.buffer);
            bool is_war_xfer = ((b.srcStageMask & kSrcFsStage2) != 0ULL && (b.dstStageMask & kDstXferStage2) != 0ULL);
            if (sb && sb->real_buf && ((b.dstAccessMask & kBufWriteAccess) != 0ULL || is_war_xfer))
                sm_wave_flush_if_buf_write(scb, sb->real_buf, b.offset,
                                           (b.size == VK_WHOLE_SIZE) ? UINT64_MAX : (b.offset + b.size), "bar2");
        }
        if (!scb->wave_rt_jobs.empty() && di->memoryBarrierCount > 0) {
            constexpr VkPipelineStageFlags2 kDstCompStage2 =
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            bool any_aliased = false, any_fs_job = false;
            for (const auto& j : scb->wave_rt_jobs) {
                if (j.has_fs) any_fs_job = true;
                if (j.dep_img && j.dep_img->has_mem_alias_overlap) any_aliased = true;
                for (uint32_t r = 0; r < SM_MAX_MRT && !any_aliased; ++r)
                    if (j.col_imgs[r] && j.col_imgs[r]->has_mem_alias_overlap) any_aliased = true;
            }
            for (uint32_t i = 0; i < di->memoryBarrierCount; ++i) {
                const auto& m = di->pMemoryBarriers[i];
                VkAccessFlags2 sa = m.srcAccessMask;
                VkAccessFlags2 da = m.dstAccessMask;
                bool bindless_raw = sm_dx12_barrier_sync_enabled() &&
                                    scb->dev->any_ds_imgs_overflow.load(std::memory_order_relaxed) &&
                                    ((sa & kAttachOnlyAccess) != 0ULL) && ((da & ~kAttachOnlyAccess) != 0ULL);
                bool bindless_war = sm_dx12_barrier_sync_enabled() && any_fs_job &&
                                    (scb->dev->any_ds_bufs_overflow.load(std::memory_order_relaxed) ||
                                     scb->dev->any_app_cs_uses_bda.load(std::memory_order_relaxed)) &&
                                    ((m.srcStageMask & kSrcFsStage2) != 0ULL) &&
                                    ((m.dstStageMask & kDstCompStage2) != 0ULL) && ((da & kBufWriteAccess) != 0ULL);
                bool alias_raw = any_aliased && ((da & ~kAttachOnlyAccess) != 0ULL) &&
                                 ((sa & (kAttachWrite2 | VK_ACCESS_2_MEMORY_WRITE_BIT)) != 0ULL) &&
                                 ((m.srcStageMask & kAttachSrc2) != 0ULL);
                if ((da & kHostAccess) != 0ULL || alias_raw || bindless_raw || bindless_war) {
                    sm_wave_flush_all(scb, bindless_war ? 2u : 0u);
                    break;
                }
                if ((m.srcStageMask & kSrcFsStage2) != 0ULL && (m.dstStageMask & kDstXferStage2) != 0ULL) {
                    if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 80u) {
                        fprintf(stderr, "[WaveDiag] BAR2_WAR_XFER cb=%p jobs=%zu src=0x%llx dst=0x%llx da=0x%llx\n",
                                (void*)scb, scb->wave_rt_jobs.size(), (unsigned long long)m.srcStageMask,
                                (unsigned long long)m.dstStageMask, (unsigned long long)da);
                    }
                    for (auto& j : scb->wave_rt_jobs) j.war_xfer_synced = true;
                }
            }
        }
    }
    if (sm_dx12_barrier_sync_enabled()) {
        constexpr VkAccessFlags2 kExtImgWrite2 =
            VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
            VK_ACCESS_2_TRANSFER_WRITE_BIT;
        constexpr VkPipelineStageFlags2 kCompSrc2 =
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
            VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
            VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT;
        constexpr VkPipelineStageFlags2 kAttachDst2Strict =
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        for (uint32_t i = 0; i < di->imageMemoryBarrierCount; ++i) {
            const auto& b = di->pImageMemoryBarriers[i];
            auto* si = from_h<SmImage>(b.image);
            if (!si || si->linear_aliased || si->is_swapchain) continue;
            bool ext_wr = ((b.srcAccessMask & kExtImgWrite2) != 0ULL) ||
                          (((b.srcAccessMask & VK_ACCESS_2_MEMORY_WRITE_BIT) != 0ULL) &&
                           ((b.srcStageMask & (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                                               VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT)) != 0ULL));
            if (ext_wr ||
                ((si->usage & VK_IMAGE_USAGE_STORAGE_BIT) && b.oldLayout == VK_IMAGE_LAYOUT_GENERAL &&
                 b.newLayout != VK_IMAGE_LAYOUT_GENERAL)) {
                si->attach_dirty = false;
                si->real_img_dirty_external = true;
            }
        }
        for (uint32_t i = 0; i < di->memoryBarrierCount; ++i) {
            const auto& m = di->pMemoryBarriers[i];
            const bool dst_att_ok = ((m.dstStageMask & kAttachDst2Strict) != 0ULL) &&
                                    ((m.dstAccessMask & (kAttachOnlyAccess | VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT)) != 0ULL);
            if (scb->ran_bindless_comp && (m.srcStageMask & kCompSrc2) != 0ULL && (m.srcAccessMask & kExtImgWrite2) != 0ULL && dst_att_ok) {
                sm_invalidate_storage_image_attaches(scb->dev);
                scb->ran_bindless_comp = false;
                break;
            }
        }
    }
}

