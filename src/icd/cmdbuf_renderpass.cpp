// cmdbuf_renderpass.cpp — RenderPass, RenderPass2, subpass sync, and dynamic rendering commands
#include "cmdbuf_local.h"
void sm_sync_subpass_inputs(SmCommandBuffer* scb) {
    if (!scb || !scb->in_render_pass || !scb->cur_rp || !scb->cur_fb) return;
    if (scb->cur_subpass >= scb->cur_rp->subpasses.size()) return;
    const auto& sp = scb->cur_rp->subpasses[scb->cur_subpass];
    if (sp.input_attach_idxs.empty()) return;
    if (!scb->wave_rt_jobs.empty()) {
        if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 200u)
            fprintf(stderr, "[WaveDiag] FLUSH_INPUT_ATTACH cb=%p jobs=%zu\n", (void*)scb, scb->wave_rt_jobs.size());
        sm_wave_flush_all(scb, 1u);
    }
    bool synced_lin = false;
    for (int idx : sp.input_attach_idxs) {
        if (idx < 0 || idx >= (int)scb->cur_fb->attachments.size()) continue;
        SmImageView* iv = scb->cur_fb->attachments[idx];
        SmImage* im = iv ? iv->image : nullptr;
        if (!im || im->is_swapchain) continue;
        uint32_t lay = (im->image_type == VK_IMAGE_TYPE_3D) ? iv->slice_offset : iv->base_layer;
        if (im->linear_aliased) {
            if (!im->real_layout_inited && im->real_img) {
                VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im->real_img,
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bar);
                im->real_layout_inited = true;
            }
            synced_lin = true;
        } else {
            if (im->attach_dirty && im->real_img && im->attach_buf) {
                sm_sync_attach_to_image(scb, im, VK_IMAGE_LAYOUT_GENERAL, iv->base_mip, lay);
            } else if (!im->real_layout_inited && im->real_img) {
                VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    0, VK_ACCESS_SHADER_READ_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im->real_img,
                    {VK_IMAGE_ASPECT_COLOR_BIT, iv->base_mip, 1, lay, 1}};
                scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr, 0, nullptr, 1, &bar);
                im->real_layout_inited = true;
            }
        }
        if (im->has_stencil && im->stencil_dirty && im->real_stencil_img && im->stencil_buf) {
            sm_sync_stencil_to_image(scb, im, VK_IMAGE_LAYOUT_GENERAL, iv->base_mip, lay);
        }
    }
    if (synced_lin) emit_compute_barrier(scb);
}

void sm_sync_dyn_local_read(SmCommandBuffer* scb) {
    if (!scb || !scb->in_dyn_rendering) return;
    sm_flush_draw_batch(scb);
    if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 1u);
    auto sync_one = [&](SmImage* im, uint32_t mip, uint32_t lay) {
        if (!im || im->is_swapchain) return;
        if (im->linear_aliased) {
            if (!im->real_layout_inited && im->real_img) {
                VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im->real_img,
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bar);
                im->real_layout_inited = true;
            }
        } else if (im->attach_dirty && im->real_img && im->attach_buf) {
            sm_sync_attach_to_image(scb, im, VK_IMAGE_LAYOUT_GENERAL, mip, lay);
        } else if (!im->real_layout_inited && im->real_img) {
            VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                0, VK_ACCESS_SHADER_READ_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im->real_img,
                {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, lay, 1}};
            scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
                VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &bar);
            im->real_layout_inited = true;
        }
        if (im->has_stencil && im->stencil_dirty && im->real_stencil_img && im->stencil_buf) {
            sm_sync_stencil_to_image(scb, im, VK_IMAGE_LAYOUT_GENERAL, mip, lay);
        }
    };
    for (uint32_t i = 0; i < scb->dyn_col_count && i < SM_MAX_MRT; ++i) {
        sync_one(scb->dyn_col_imgs[i], scb->dyn_col_mip[i], scb->dyn_col_lay[i]);
    }
    if (scb->dyn_dep_img) {
        uint32_t dmip = scb->dyn_dep_view ? scb->dyn_dep_view->base_mip : 0u;
        uint32_t dlay = scb->dyn_dep_view ? scb->dyn_dep_view->base_layer : 0u;
        sync_one(scb->dyn_dep_img, dmip, dlay);
    }
    emit_compute_barrier(scb);
}

void sm_resolve_subpass_attachments(SmCommandBuffer* scb) {
    if (!scb || !scb->in_render_pass || !scb->cur_rp || !scb->cur_fb) return;
    if (scb->cur_subpass >= scb->cur_rp->subpasses.size()) return;
    const auto& sp = scb->cur_rp->subpasses[scb->cur_subpass];
    if (!scb->wave_rt_jobs.empty()) {
        for (uint32_t i = 0; i < sp.color_attach_count && i < SM_MAX_MRT; ++i)
            if (sp.color_attach_idxs[i] >= 0 && sp.resolve_attach_idxs[i] >= 0) { sm_wave_flush_all(scb, 1u); break; }
    }
    for (uint32_t i = 0; i < sp.color_attach_count && i < SM_MAX_MRT; ++i) {
        int cidx = sp.color_attach_idxs[i];
        int ridx = sp.resolve_attach_idxs[i];
        if (cidx < 0 || ridx < 0) continue;
        if (cidx >= (int)scb->cur_fb->attachments.size() || ridx >= (int)scb->cur_fb->attachments.size()) continue;
        SmImageView* civ = scb->cur_fb->attachments[cidx];
        SmImageView* riv = scb->cur_fb->attachments[ridx];
        SmImage* sim = civ ? civ->image : nullptr;
        SmImage* dim = riv ? riv->image : nullptr;
        if (!sim || !dim || sim == dim) continue;
        sm_ensure_image_attach_buf(scb->dev, sim);
        sm_ensure_image_attach_buf(scb->dev, dim);
        if (!sim->attach_buf || !dim->attach_buf) continue;
        uint32_t sw = std::max(1u, sim->extent.width >> civ->base_mip);
        uint32_t sh = std::max(1u, sim->extent.height >> civ->base_mip);
        uint32_t dw = std::max(1u, dim->extent.width >> riv->base_mip);
        uint32_t dh = std::max(1u, dim->extent.height >> riv->base_mip);
        if (sim->msaa_scale == 2u && dim->msaa_scale == 1u && sw == dw * 2u && sh == dh * 2u) {
            int32_t rx0 = std::clamp<int32_t>(scb->cur_rp_area.offset.x >> 1, 0, (int32_t)dw);
            int32_t ry0 = std::clamp<int32_t>(scb->cur_rp_area.offset.y >> 1, 0, (int32_t)dh);
            int32_t rx1 = std::clamp<int32_t>((scb->cur_rp_area.offset.x + (int32_t)scb->cur_rp_area.extent.width) >> 1, rx0, (int32_t)dw);
            int32_t ry1 = std::clamp<int32_t>((scb->cur_rp_area.offset.y + (int32_t)scb->cur_rp_area.extent.height) >> 1, ry0, (int32_t)dh);
            if (rx1 <= rx0 || ry1 <= ry0) continue;
            sm_resolve_msaa4_buf(scb, sim, dim, civ->base_mip, riv->base_mip,
                                 rx0 * 2, ry0 * 2, rx1 * 2, ry1 * 2, rx0, ry0, rx1, ry1);
            dim->attach_dirty = true;
            dim->attach_mip = (int32_t)riv->base_mip;
            dim->attach_layer = (int32_t)((dim->image_type == VK_IMAGE_TYPE_3D) ? riv->slice_offset : riv->base_layer);
            continue;
        }
        int32_t rx0 = std::clamp<int32_t>(scb->cur_rp_area.offset.x, 0, (int32_t)std::min(sw, dw));
        int32_t ry0 = std::clamp<int32_t>(scb->cur_rp_area.offset.y, 0, (int32_t)std::min(sh, dh));
        int32_t rx1 = std::clamp<int32_t>(scb->cur_rp_area.offset.x + (int32_t)scb->cur_rp_area.extent.width, rx0, (int32_t)std::min(sw, dw));
        int32_t ry1 = std::clamp<int32_t>(scb->cur_rp_area.offset.y + (int32_t)scb->cur_rp_area.extent.height, ry0, (int32_t)std::min(sh, dh));
        if (rx1 <= rx0 || ry1 <= ry0) continue;
        uint32_t bpp = sm_format_bpp(dim->format);
        uint32_t sstride = sim->linear_aliased ? sim->row_stride_px : sw;
        uint32_t dstride = dim->linear_aliased ? dim->row_stride_px : dw;
        sm_dispatch_buf_convert(scb, sim->attach_buf, 0, dim->attach_buf, 0,
                                sw, sh, dw, dh, rx0, ry0, rx0, ry0,
                                (uint32_t)(rx1 - rx0), (uint32_t)(ry1 - ry0),
                                bpp, bpp, sstride, dstride, false, 3u);
        dim->attach_dirty = true;
        dim->attach_mip = (int32_t)riv->base_mip;
        dim->attach_layer = (int32_t)((dim->image_type == VK_IMAGE_TYPE_3D) ? riv->slice_offset : riv->base_layer);
    }
}

VKAPI_ATTR void VKAPI_CALL sm_CmdBeginRenderPass(
        VkCommandBuffer cb, const VkRenderPassBeginInfo* bi, VkSubpassContents) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary && bi) {
        SmSecCmd c{}; c.type = SmSecCmd::BEGIN_RP;
        c.h[0] = (uint64_t)(uintptr_t)bi->renderPass;
        c.h[1] = (uint64_t)(uintptr_t)bi->framebuffer;
        c.i[0] = bi->renderArea.offset.x; c.i[1] = bi->renderArea.offset.y;
        c.u[0] = bi->renderArea.extent.width; c.u[1] = bi->renderArea.extent.height;
        c.u[2] = bi->clearValueCount;
        if (bi->clearValueCount > 0 && bi->pClearValues) {
            c.blob.resize(bi->clearValueCount * sizeof(VkClearValue));
            memcpy(c.blob.data(), bi->pClearValues, c.blob.size());
        }
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (!scb->has_gfx_rp) {
        scb->has_gfx_rp = true;
        scb->dev->recording_gfx_cbs.fetch_add(1, std::memory_order_relaxed);
    }
    sm_flush_draw_batch(scb);
    auto* rp  = from_h<SmRenderPass>(bi->renderPass);
    auto* fb  = from_h<SmFramebuffer>(bi->framebuffer);
    scb->in_render_pass = true;
    scb->in_dyn_rendering = false;
    if (scb->deferred_clear_col0) sm_flush_deferred_clear_col0(scb);
    scb->cur_rp = rp;
    scb->cur_fb = fb;
    scb->cur_rp_area = bi->renderArea;
    {
        uint32_t rp_msaa = 1u;
        for (auto* aiv : fb->attachments)
            if (aiv && aiv->image && aiv->image->msaa_scale > rp_msaa) rp_msaa = aiv->image->msaa_scale;
        if (rp_msaa > 1u) {
            scb->cur_rp_area.offset.x *= (int32_t)rp_msaa;
            scb->cur_rp_area.offset.y *= (int32_t)rp_msaa;
            scb->cur_rp_area.extent.width *= rp_msaa;
            scb->cur_rp_area.extent.height *= rp_msaa;
        }
    }
    scb->cur_subpass = 0;
    scb->cur_view_mask = !rp->subpasses.empty() ? rp->subpasses[0].view_mask : 0u;
    scb->cur_view_index = 0;
    scb->cur_layer_count = std::max(1u, fb->layers);
    scb->cur_target_layer = 0u;
    scb->layer_filter_active = false;
    scb->did_layered_sync = false;
    scb->layered_clear_mask = 0u;
    scb->layered_touched_mask = 0ULL;
    scb->layered_dep_load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    scb->layered_stn_load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
        scb->pass_wrote_col[i] = false;
        scb->layered_col_load_op[i] = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    }
    scb->pass_wrote_dep = false;
    scb->pass_wrote_stn = false;
    scb->last_draw_pipe = nullptr;

    SmImage* col_imgs[SM_MAX_MRT] = {nullptr};
    uint32_t clear_words[SM_MAX_MRT][4] = {{0}};
    uint32_t clear_mask = 0u;
    float clear_depth = 1.0f;
    uint32_t clear_stencil = 0u;
    SmImage* dep_img = nullptr;

    // Track per-CB same-subresource freshness before flushing non-attachment pending syncs
    std::vector<bool> att_same_cb(rp->attachments.size(), false);
    for (size_t idx = 0; idx < rp->attachments.size() && idx < fb->attachments.size(); ++idx) {
        SmImageView* iv = fb->attachments[idx];
        SmImage* im = iv ? iv->image : nullptr;
        if (!im) continue;
        uint32_t lay = (im->image_type == VK_IMAGE_TYPE_3D) ? iv->slice_offset : iv->base_layer;
        att_same_cb[idx] = sm_has_pending_sync(scb, im, iv->base_mip, lay);
    }
    if (!scb->pending_syncs.empty()) {
        SmSyncJob jobs[12];
        uint32_t njobs = 0;
        auto flush_jobs = [&]() { if (njobs > 0) { sm_sync_attaches_batch(scb, jobs, njobs); njobs = 0; } };
        size_t w = 0;
        for (size_t i = 0; i < scb->pending_syncs.size(); ++i) {
            auto e = scb->pending_syncs[i];
            SmImage* img = e.img;
            if (!img) continue;
            bool keep_col = false, keep_stn = false;
            for (size_t idx = 0; idx < rp->attachments.size() && idx < fb->attachments.size(); ++idx) {
                SmImageView* iv = fb->attachments[idx];
                if (!iv || iv->image != img) continue;
                uint32_t lay = (img->image_type == VK_IMAGE_TYPE_3D) ? iv->slice_offset : iv->base_layer;
                VkImageLayout il = rp->attachments[idx].initialLayout;
                if (e.mip == iv->base_mip && e.layer == lay && !sm_layout_needs_image_sync(il)) {
                    if (e.color && rp->attachments[idx].storeOp == VK_ATTACHMENT_STORE_OP_STORE) keep_col = true;
                    if (e.stencil && is_depth_format(rp->attachments[idx].format) &&
                        rp->attachments[idx].stencilStoreOp == VK_ATTACHMENT_STORE_OP_STORE) keep_stn = true;
                }
            }
            uint32_t mw = std::max(1u, img->extent.width >> e.mip);
            uint32_t mh = std::max(1u, img->extent.height >> e.mip);
            if (e.color && !keep_col && img->real_img && img->attach_buf) {
                if (njobs >= 12) flush_jobs();
                jobs[njobs++] = {img->attach_buf, img->real_img, mw, mh, e.mip, e.layer, e.layout, img->image_type == VK_IMAGE_TYPE_3D, img};
                e.color = false;
            }
            if (e.stencil && !keep_stn && img->real_stencil_img && img->stencil_buf) {
                if (njobs >= 12) flush_jobs();
                jobs[njobs++] = {img->stencil_buf, img->real_stencil_img, mw, mh, e.mip, e.layer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false, img};
                e.stencil = false;
            }
            if (e.color || e.stencil) scb->pending_syncs[w++] = e;
        }
        scb->pending_syncs.resize(w);
        flush_jobs();
    }

    // Clear or Load ALL attachments across all subpasses (not just subpass 0!)
    uint32_t clr_slot = 0;
    for (size_t idx = 0; idx < rp->attachments.size() && idx < fb->attachments.size(); ++idx) {
        SmImageView* iv = fb->attachments[idx];
        SmImage* im = iv ? iv->image : nullptr;
        if (!im) continue;
        uint32_t lay = (im->image_type == VK_IMAGE_TYPE_3D) ? iv->slice_offset : iv->base_layer;
        constexpr VkAttachmentLoadOp kLoadNone = (VkAttachmentLoadOp)1000400000;
        if (is_depth_format(rp->attachments[idx].format)) {
            if (!dep_img) dep_img = im;
            if (rp->attachments[idx].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR && bi->clearValueCount > (uint32_t)idx) {
                clear_mask |= 256u;
                clear_depth = bi->pClearValues[idx].depthStencil.depth;
                im->attach_mip = (int32_t)iv->base_mip;
                im->attach_layer = (int32_t)lay;
                im->real_img_dirty_external = false;
                sm_cancel_pending_sync(scb, im, true, false);
            } else if ((rp->attachments[idx].loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || rp->attachments[idx].loadOp == kLoadNone) && !att_same_cb[idx] && im->real_img) {
                bool resident_ok = (!im->is_aliased && !(im->usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
                                    im->attach_dirty && im->attach_mip == (int32_t)iv->base_mip &&
                                    im->attach_layer == (int32_t)lay && !im->real_img_dirty_external &&
                                    scb->dev->recording_gfx_cbs.load(std::memory_order_relaxed) <= 1);
                if (!resident_ok) sm_sync_image_to_attach(scb, im, rp->attachments[idx].initialLayout, iv->base_mip, lay);
                else im->real_img_dirty_external = false;
            } else {
                im->attach_mip = (int32_t)iv->base_mip;
                im->attach_layer = (int32_t)lay;
                if (rp->attachments[idx].loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
                    im->real_img_dirty_external = false;
                    sm_cancel_pending_sync(scb, im, true, false);
                }
            }
            if (im->has_stencil) {
                if (rp->attachments[idx].stencilLoadOp == VK_ATTACHMENT_LOAD_OP_CLEAR && bi->clearValueCount > (uint32_t)idx) {
                    clear_mask |= 1024u;
                    clear_stencil = bi->pClearValues[idx].depthStencil.stencil & 0xFFu;
                    im->stencil_mip = (int32_t)iv->base_mip;
                    im->stencil_layer = (int32_t)lay;
                    sm_cancel_pending_sync(scb, im, false, true);
                } else if ((rp->attachments[idx].stencilLoadOp == VK_ATTACHMENT_LOAD_OP_LOAD || rp->attachments[idx].stencilLoadOp == kLoadNone) &&
                           (!im->stencil_dirty || im->stencil_mip != (int32_t)iv->base_mip || im->stencil_layer != (int32_t)lay) &&
                           im->real_stencil_img) {
                    sm_sync_image_to_stencil(scb, im, rp->attachments[idx].initialLayout, iv->base_mip, lay);
                } else {
                    im->stencil_mip = (int32_t)iv->base_mip;
                    im->stencil_layer = (int32_t)lay;
                    if (rp->attachments[idx].stencilLoadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE)
                        sm_cancel_pending_sync(scb, im, false, true);
                }
            }
        } else if (clr_slot < SM_MAX_MRT) {
            col_imgs[clr_slot] = im;
            if (rp->attachments[idx].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR && bi->clearValueCount > (uint32_t)idx) {
                clear_mask |= (1u << clr_slot);
                pack_clear_words(bi->pClearValues[idx].color, im->format, clear_words[clr_slot]);
                im->attach_mip = (int32_t)iv->base_mip;
                im->attach_layer = (int32_t)lay;
                im->real_img_dirty_external = false;
                sm_cancel_pending_sync(scb, im, true, false);
            } else if ((rp->attachments[idx].loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || rp->attachments[idx].loadOp == kLoadNone) &&
                       (!im->is_swapchain || im->real_layout_inited) && !att_same_cb[idx] && im->real_img) {
                bool resident_ok = (!im->is_aliased && !im->is_swapchain && !(im->usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
                                    im->attach_dirty && im->attach_mip == (int32_t)iv->base_mip &&
                                    im->attach_layer == (int32_t)lay && !im->real_img_dirty_external &&
                                    scb->dev->recording_gfx_cbs.load(std::memory_order_relaxed) <= 1);
                if (!resident_ok) sm_sync_image_to_attach(scb, im, rp->attachments[idx].initialLayout, iv->base_mip, lay);
                else im->real_img_dirty_external = false;
            } else {
                im->attach_mip = (int32_t)iv->base_mip;
                im->attach_layer = (int32_t)lay;
                if (rp->attachments[idx].loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
                    im->real_img_dirty_external = false;
                    sm_cancel_pending_sync(scb, im, true, false);
                }
            }
            clr_slot++;
        }
    }
    SM_XRAY("BeginRenderPass(%ux%u, nc=%u, fmt0=%d, dep=%d, cmask=0x%x)",
            fb->width, fb->height, rp->color_attach_count,
            col_imgs[0] ? (int)col_imgs[0]->format : -1,
            dep_img ? (int)dep_img->format : -1, clear_mask);
    if (scb->cur_layer_count > 1u) {
        scb->layered_clear_mask = clear_mask;
        memcpy(scb->layered_clear_words, clear_words, sizeof(clear_words));
        scb->layered_clear_depth = clear_depth;
        scb->layered_clear_stencil = clear_stencil;
        uint32_t c_idx = 0u;
        for (size_t idx = 0; idx < rp->attachments.size() && idx < fb->attachments.size(); ++idx) {
            if (!fb->attachments[idx] || !fb->attachments[idx]->image) continue;
            if (is_depth_format(rp->attachments[idx].format)) {
                scb->layered_dep_load_op = rp->attachments[idx].loadOp;
                scb->layered_stn_load_op = rp->attachments[idx].stencilLoadOp;
            } else if (c_idx < SM_MAX_MRT) {
                scb->layered_col_load_op[c_idx++] = rp->attachments[idx].loadOp;
            }
        }
    }
    sm_begin_pass_clear_mrt(scb, col_imgs, dep_img, fb->width, fb->height, clear_mask, clear_words, clear_depth, clear_stencil);
    sm_sync_subpass_inputs(scb);
    if (__builtin_expect(g_sm_tap_enabled, 0)) sm_tap_on_begin_rp(scb);
    if (__builtin_expect(g_sm_calllog_enabled, 0) && scb->in_dyn_rendering) {
        VkRenderingInfo ri_cl{}; ri_cl.renderArea.extent = {scb->dyn_w, scb->dyn_h}; ri_cl.colorAttachmentCount = scb->dyn_col_count;
        sm_calllog_on_begin_rendering(scb, &ri_cl);
    }
}

VKAPI_ATTR void VKAPI_CALL sm_CmdEndRenderPass(VkCommandBuffer cb) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::END_RP; scb->sec_cmds.push_back(std::move(c)); return; }
    sm_flush_layered_stack(scb);
    sm_flush_draw_batch(scb);
    sm_resolve_subpass_attachments(scb);
    if (__builtin_expect(g_sm_tap_enabled, 0) && g_sm_tap_mode.load(std::memory_order_acquire) != 0) {
        if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 4u);
        sm_tap_on_end_rp(scb);
    }
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_end_rendering(scb);
    if (scb->cur_rp && scb->cur_fb) {
        bool is_multiview = (scb->cur_view_mask != 0u);
        SmSyncJob jobs[12];
        uint32_t njobs = 0;
        for (size_t idx = 0; idx < scb->cur_rp->attachments.size() && idx < scb->cur_fb->attachments.size(); ++idx) {
            SmImageView* iv = scb->cur_fb->attachments[idx];
            SmImage* im = iv ? iv->image : nullptr;
            if (!im) continue;
            if (is_multiview && im->array_layers > 1) continue; // already synced per-view layer in draw fan-out
            if (scb->did_layered_sync && (im->array_layers > 1 || im->image_type == VK_IMAGE_TYPE_3D)) continue; // already synced per-layer in GS draw fan-out
            uint32_t mip = iv->base_mip;
            uint32_t lay = (im->image_type == VK_IMAGE_TYPE_3D) ? iv->slice_offset : iv->base_layer;
            uint32_t mw = std::max(1u, im->extent.width >> mip), mh = std::max(1u, im->extent.height >> mip);
            VkImageLayout fl = scb->cur_rp->attachments[idx].finalLayout;
            bool store_ok = (scb->cur_rp->attachments[idx].storeOp == VK_ATTACHMENT_STORE_OP_STORE);
            bool readable = ((im->usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) == 0) ||
                            (im->usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_STORAGE_BIT)) ||
                            im->is_aliased || im->array_layers > 1 || im->mip_levels > 1 || im->image_type == VK_IMAGE_TYPE_3D;
            if (is_depth_format(scb->cur_rp->attachments[idx].format)) {
                bool sstore = (scb->cur_rp->attachments[idx].stencilStoreOp == VK_ATTACHMENT_STORE_OP_STORE);
                bool want_d = im->real_img && im->attach_buf && im->attach_dirty && store_ok && readable;
                bool want_s = scb->pass_wrote_stn && sstore && im->has_stencil && im->stencil_buf && im->real_stencil_img;
                if (sm_layout_needs_image_sync(fl)) {
                    if (want_d && !im->linear_aliased && njobs < 12) { sm_cancel_pending_sync(scb, im, true, false); jobs[njobs++] = {im->attach_buf, im->real_img, mw, mh, mip, lay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, im->image_type == VK_IMAGE_TYPE_3D, im}; }
                    else if (want_d && im->linear_aliased) { sm_mark_pending_sync(scb, im, true, false, mip, lay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL); }
                    if (want_s && !im->stencil_linear_aliased && njobs < 12) { sm_cancel_pending_sync(scb, im, false, true); jobs[njobs++] = {im->stencil_buf, im->real_stencil_img, mw, mh, mip, lay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false, im}; }
                    else if (want_s && im->stencil_linear_aliased) { sm_mark_pending_sync(scb, im, false, true, mip, lay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL); }
                } else if (want_d || want_s) {
                    sm_mark_pending_sync(scb, im, want_d, want_s, mip, lay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                }
                if (!store_ok && !im->linear_aliased && !sm_has_pending_sync(scb, im, mip, lay, false))
                    im->attach_dirty = false;
                if (!sstore && !sm_has_pending_sync(scb, im, mip, lay, true))
                    im->stencil_dirty = false;
            } else {
                if (!im->is_swapchain && im->real_img && im->attach_buf && im->attach_dirty && store_ok && readable) {
                    if (sm_layout_needs_image_sync(fl) && !im->linear_aliased && njobs < 12) {
                        sm_cancel_pending_sync(scb, im, true, false);
                        jobs[njobs++] = {im->attach_buf, im->real_img, mw, mh, mip, lay, fl, im->image_type == VK_IMAGE_TYPE_3D, im};
                    } else {
                        sm_mark_pending_sync(scb, im, true, false, mip, lay, fl);
                    }
                } else {
                    if (!store_ok && !im->linear_aliased && !sm_has_pending_sync(scb, im, mip, lay, false))
                        im->attach_dirty = false;
                    if (!im->is_swapchain && g_sm_prof_en)
                        g_sm_prof.sync_a2i_skip.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
        sm_sync_attaches_batch(scb, jobs, njobs);
        // Clear-only layered render pass (no GS layered draws): replicate cleared layer 0 attach_buf to layers 1..layer_count-1
        if (scb->cur_layer_count > 1u && !scb->did_layered_sync && !is_multiview && scb->layered_clear_mask != 0u) {
            uint32_t c_idx = 0u;
            for (size_t idx = 0; idx < scb->cur_rp->attachments.size() && idx < scb->cur_fb->attachments.size(); ++idx) {
                SmImageView* iv = scb->cur_fb->attachments[idx];
                SmImage* im = iv ? iv->image : nullptr;
                if (!im || im->is_swapchain || !im->real_img) continue;
                bool is_dep = is_depth_format(scb->cur_rp->attachments[idx].format);
                bool clr_this = is_dep ? ((scb->layered_clear_mask & 256u) != 0u) : (c_idx < SM_MAX_MRT && ((scb->layered_clear_mask & (1u << c_idx)) != 0u));
                if (!is_dep) c_idx++;
                if (!clr_this || !(im->array_layers > 1 || im->image_type == VK_IMAGE_TYPE_3D)) continue;
                uint32_t mip = iv->base_mip;
                uint32_t blay = (im->image_type == VK_IMAGE_TYPE_3D) ? iv->slice_offset : iv->base_layer;
                uint32_t max_l = (im->image_type == VK_IMAGE_TYPE_3D) ? std::max(1u, im->extent.depth >> mip) : im->array_layers;
                for (uint32_t lay = 1u; lay < scb->cur_layer_count && (blay + lay) < max_l; ++lay) {
                    if (im->attach_buf)
                        sm_sync_attach_to_image(scb, im, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, mip, blay + lay);
                    if (is_dep && (scb->layered_clear_mask & 1024u) && im->has_stencil && im->stencil_buf && im->real_stencil_img)
                        sm_sync_stencil_to_image(scb, im, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, mip, blay + lay);
                }
            }
        }
        if (scb->barriers.xfer_for(smrast::icd::kStageCompute)) emit_xfer_to_compute_barrier(scb);
        else if (scb->barriers.comp_for(smrast::icd::kStageCompute)) emit_pure_compute_barrier(scb);
    }
    scb->in_render_pass = false;
    scb->cur_view_mask = 0;
    scb->cur_layer_count = 1u;
    scb->cur_target_layer = 0u;
    scb->layer_filter_active = false;
    scb->did_layered_sync = false;
    scb->layered_touched_mask = 0ULL;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CreateRenderPass2(
        VkDevice d, const VkRenderPassCreateInfo2* ci, const VkAllocationCallbacks* a, VkRenderPass* out) {
    auto* rp = new SmRenderPass();
    for (uint32_t i = 0; i < ci->attachmentCount; ++i) {
        VkAttachmentDescription ad{};
        ad.flags = ci->pAttachments[i].flags;
        ad.format = ci->pAttachments[i].format;
        ad.samples = ci->pAttachments[i].samples;
        ad.loadOp = ci->pAttachments[i].loadOp;
        ad.storeOp = ci->pAttachments[i].storeOp;
        ad.stencilLoadOp = ci->pAttachments[i].stencilLoadOp;
        ad.stencilStoreOp = ci->pAttachments[i].stencilStoreOp;
        ad.initialLayout = ci->pAttachments[i].initialLayout;
        ad.finalLayout = ci->pAttachments[i].finalLayout;
        rp->attachments.push_back(ad);
    }
    rp->subpasses.resize(ci->subpassCount);
    for (uint32_t s = 0; s < ci->subpassCount; ++s) {
        const auto& sp = ci->pSubpasses[s];
        auto& dst = rp->subpasses[s];
        dst.view_mask = sp.viewMask;
        dst.color_attach_count = std::min(sp.colorAttachmentCount, SM_MAX_MRT);
        for (uint32_t i = 0; i < dst.color_attach_count; ++i) {
            if (sp.pColorAttachments && sp.pColorAttachments[i].attachment != VK_ATTACHMENT_UNUSED)
                dst.color_attach_idxs[i] = (int)sp.pColorAttachments[i].attachment;
            if (sp.pResolveAttachments && sp.pResolveAttachments[i].attachment != VK_ATTACHMENT_UNUSED)
                dst.resolve_attach_idxs[i] = (int)sp.pResolveAttachments[i].attachment;
        }
        if (sp.pDepthStencilAttachment && sp.pDepthStencilAttachment->attachment != VK_ATTACHMENT_UNUSED)
            dst.depth_attach_idx = (int)sp.pDepthStencilAttachment->attachment;
        for (uint32_t i = 0; i < sp.inputAttachmentCount && sp.pInputAttachments; ++i) {
            if (sp.pInputAttachments[i].attachment != VK_ATTACHMENT_UNUSED)
                dst.input_attach_idxs.push_back((int)sp.pInputAttachments[i].attachment);
        }
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(sp.pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR) {
                const auto* vsr = reinterpret_cast<const VkFragmentShadingRateAttachmentInfoKHR*>(n);
                if (vsr->pFragmentShadingRateAttachment &&
                    vsr->pFragmentShadingRateAttachment->attachment != VK_ATTACHMENT_UNUSED) {
                    dst.vrs_attach_idx = (int)vsr->pFragmentShadingRateAttachment->attachment;
                    dst.vrs_texel_w = std::max(1u, vsr->shadingRateAttachmentTexelSize.width);
                    dst.vrs_texel_h = std::max(1u, vsr->shadingRateAttachmentTexelSize.height);
                }
            }
        }
    }
    if (!rp->subpasses.empty()) {
        rp->color_attach_count = rp->subpasses[0].color_attach_count;
        for (uint32_t i = 0; i < SM_MAX_MRT; ++i) rp->color_attach_idxs[i] = rp->subpasses[0].color_attach_idxs[i];
        rp->depth_attach_idx = rp->subpasses[0].depth_attach_idx;
    }
    (void)d; (void)a;
    *out = to_h<VkRenderPass>(rp);
    if (__builtin_expect(g_sm_calllog_enabled, 0) && ci) {
        std::vector<VkAttachmentDescription> atts(ci->attachmentCount);
        for (uint32_t i = 0; i < ci->attachmentCount; ++i) {
            const auto& s = ci->pAttachments[i];
            atts[i] = {s.flags, s.format, s.samples, s.loadOp, s.storeOp, s.stencilLoadOp, s.stencilStoreOp, s.initialLayout, s.finalLayout};
        }
        std::vector<std::vector<VkAttachmentReference>> col_refs(ci->subpassCount), inp_refs(ci->subpassCount);
        std::vector<VkAttachmentReference> dep_refs(ci->subpassCount);
        std::vector<VkSubpassDescription> sps(ci->subpassCount);
        for (uint32_t s = 0; s < ci->subpassCount; ++s) {
            const auto& sp = ci->pSubpasses[s];
            sps[s].flags = sp.flags; sps[s].pipelineBindPoint = sp.pipelineBindPoint;
            col_refs[s].resize(sp.colorAttachmentCount);
            for (uint32_t c = 0; c < sp.colorAttachmentCount; ++c) col_refs[s][c] = {sp.pColorAttachments[c].attachment, sp.pColorAttachments[c].layout};
            sps[s].colorAttachmentCount = sp.colorAttachmentCount; sps[s].pColorAttachments = col_refs[s].data();
            inp_refs[s].resize(sp.inputAttachmentCount);
            for (uint32_t k = 0; k < sp.inputAttachmentCount; ++k) inp_refs[s][k] = {sp.pInputAttachments[k].attachment, sp.pInputAttachments[k].layout};
            sps[s].inputAttachmentCount = sp.inputAttachmentCount; sps[s].pInputAttachments = inp_refs[s].data();
            if (sp.pDepthStencilAttachment) {
                dep_refs[s] = {sp.pDepthStencilAttachment->attachment, sp.pDepthStencilAttachment->layout};
                sps[s].pDepthStencilAttachment = &dep_refs[s];
            }
        }
        VkRenderPassCreateInfo rp1{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, ci->flags,
            (uint32_t)atts.size(), atts.data(), (uint32_t)sps.size(), sps.data(), 0, nullptr};
        sm_calllog_on_create_render_pass(*out, &rp1);
    }
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBeginRenderPass2(VkCommandBuffer cb, const VkRenderPassBeginInfo* bi, const VkSubpassBeginInfo*) {
    sm_CmdBeginRenderPass(cb, bi, VK_SUBPASS_CONTENTS_INLINE);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdEndRenderPass2(VkCommandBuffer cb, const VkSubpassEndInfo*) {
    sm_CmdEndRenderPass(cb);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdNextSubpass2(VkCommandBuffer cb, const VkSubpassBeginInfo*, const VkSubpassEndInfo*) {
    sm_CmdNextSubpass(cb, VK_SUBPASS_CONTENTS_INLINE);
}

static inline bool sm_dyn_try_merge_cross_rp(SmCommandBuffer* scb, const VkRenderingInfo* ri,
                                             bool dyn_resuming, bool merged_col_wrote[SM_MAX_MRT],
                                             bool& merged_dep_wrote) {
    if (!scb->rp_buckets_deferred) {
        sm_flush_draw_batch(scb);
        return false;
    }
    constexpr VkAttachmentLoadOp kDynLoadNonePre = (VkAttachmentLoadOp)1000400000;
    bool match = (!dyn_resuming && ri->viewMask == 0u && !scb->rp_buckets.empty() && scb->rp_pool_reorderable);
    uint32_t chk_nc = std::min(ri->colorAttachmentCount, SM_MAX_MRT);
    if (chk_nc != scb->deferred_rp_col_cnt) match = false;
    SmImage* chk_dep = nullptr;
    uint32_t chk_dmip = 0u, chk_dlay = 0u;
    if (match && ri->pDepthAttachment && ri->pDepthAttachment->imageView != VK_NULL_HANDLE) {
        auto* iv = from_h<SmImageView>(ri->pDepthAttachment->imageView);
        chk_dep = iv ? iv->image : nullptr;
        chk_dmip = iv ? iv->base_mip : 0u;
        chk_dlay = iv ? iv->base_layer : 0u;
        VkAttachmentLoadOp dlo = ri->pDepthAttachment->loadOp;
        if (dlo == VK_ATTACHMENT_LOAD_OP_CLEAR || (chk_dep && !chk_dep->linear_aliased && dlo != VK_ATTACHMENT_LOAD_OP_LOAD && dlo != kDynLoadNonePre))
            match = false;
    }
    if (match && ri->pStencilAttachment && ri->pStencilAttachment->imageView != VK_NULL_HANDLE) {
        if (ri->pStencilAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) match = false;
        auto* siv = from_h<SmImageView>(ri->pStencilAttachment->imageView);
        if (!chk_dep && siv) { chk_dep = siv->image; chk_dmip = siv->base_mip; chk_dlay = siv->base_layer; }
    }
    if (match && (chk_dep != scb->deferred_rp_dep || chk_dmip != scb->deferred_rp_dep_mip || chk_dlay != scb->deferred_rp_dep_lay))
        match = false;
    if (match && chk_dep) {
        if (chk_dep->linear_aliased) {
            if (!chk_dep->real_layout_inited) match = false;
        } else {
            if (!chk_dep->attach_buf || chk_dep->real_img_dirty_external) match = false;
        }
    }
    for (uint32_t i = 0; match && i < chk_nc; ++i) {
        SmImage* cimg = nullptr; uint32_t cmip = 0u, clay = 0u;
        if (ri->pColorAttachments && ri->pColorAttachments[i].imageView != VK_NULL_HANDLE) {
            auto* iv = from_h<SmImageView>(ri->pColorAttachments[i].imageView);
            cimg = iv ? iv->image : nullptr;
            cmip = iv ? iv->base_mip : 0u;
            clay = (cimg && iv) ? ((cimg->image_type == VK_IMAGE_TYPE_3D) ? iv->slice_offset : iv->base_layer) : 0u;
            VkAttachmentLoadOp clo = ri->pColorAttachments[i].loadOp;
            if (clo == VK_ATTACHMENT_LOAD_OP_CLEAR ||
                (cimg && !cimg->linear_aliased && clo != VK_ATTACHMENT_LOAD_OP_LOAD && clo != kDynLoadNonePre) ||
                ri->pColorAttachments[i].resolveImageView != VK_NULL_HANDLE) match = false;
        }
        if (cimg != scb->deferred_rp_cols[i] || cmip != scb->deferred_rp_col_mips[i] || clay != scb->deferred_rp_col_lays[i])
            match = false;
        if (cimg) {
            if (cimg->is_swapchain) match = false;
            else if (cimg->linear_aliased) {
                if (!cimg->real_layout_inited) match = false;
            } else {
                if (!cimg->attach_buf || cimg->real_img_dirty_external) match = false;
            }
        }
    }
    if (match) {
        for (uint32_t i = 0; i < chk_nc && i < SM_MAX_MRT; ++i) {
            merged_col_wrote[i] = scb->deferred_rp_col_wrote[i];
            scb->deferred_rp_col_sync[i] = false;
            scb->deferred_rp_col_wrote[i] = false;
        }
        merged_dep_wrote = scb->deferred_rp_dep_wrote;
        scb->deferred_rp_dep_sync = false;
        scb->deferred_rp_dep_wrote = false;
        scb->deferred_rp_has_opt_sync = false;
        scb->rp_buckets_deferred = false;
        if (g_sm_prof_en) g_sm_prof.wave_cross_rp_merged.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    scb->rp_buckets_deferred = false;
    if (g_sm_prof_en) g_sm_prof.wave_xrp_nomatch.fetch_add(1, std::memory_order_relaxed);
    if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 80u) {
        fprintf(stderr, "[WaveDiag] XRP_NOMATCH cb=%p nc=%u/%u dep=%p/%p dmip=%u/%u clrD=%d res=%d\n",
                (void*)scb, chk_nc, scb->deferred_rp_col_cnt, (void*)chk_dep, (void*)scb->deferred_rp_dep,
                chk_dmip, scb->deferred_rp_dep_mip,
                (ri->pDepthAttachment ? (int)ri->pDepthAttachment->loadOp : -1), (int)dyn_resuming);
    }
    sm_flush_draw_batch(scb);
    return false;
}

static inline void sm_dyn_flush_non_bound_pending_syncs(
        SmCommandBuffer* scb, const VkRenderingInfo* ri,
        const uint32_t col_eff_mip[SM_MAX_MRT], const uint32_t col_eff_lay[SM_MAX_MRT],
        const VkImageLayout col_layout[SM_MAX_MRT], uint32_t dep_mip, uint32_t dep_lay,
        VkImageLayout dep_layout, const SmImageView* stn_iv, VkImageLayout stn_layout) {
    if (scb->pending_syncs.empty()) return;
    SmSyncJob jobs[12];
    uint32_t njobs = 0;
    auto flush_jobs = [&]() { if (njobs > 0) { sm_sync_attaches_batch(scb, jobs, njobs); njobs = 0; } };
    size_t w = 0;
    for (size_t i = 0; i < scb->pending_syncs.size(); ++i) {
        auto e = scb->pending_syncs[i];
        SmImage* img = e.img;
        if (!img) continue;
        bool keep_col = false;
        bool keep_stn = false;
        if (img == scb->dyn_dep_img) {
            if (e.color && ri->pDepthAttachment && ri->pDepthAttachment->imageView != VK_NULL_HANDLE &&
                e.mip == dep_mip && e.layer == dep_lay && !sm_layout_needs_image_sync(dep_layout)) {
                keep_col = true;
            }
            if (e.stencil && stn_iv &&
                e.mip == stn_iv->base_mip && e.layer == stn_iv->base_layer && !sm_layout_needs_image_sync(stn_layout)) {
                keep_stn = true;
            }
        }
        for (uint32_t r = 0; !keep_col && r < scb->dyn_col_count && r < SM_MAX_MRT; ++r) {
            if (img == scb->dyn_col_imgs[r] && e.color &&
                e.mip == col_eff_mip[r] && e.layer == col_eff_lay[r] && !sm_layout_needs_image_sync(col_layout[r])) {
                keep_col = true;
            }
        }
        uint32_t mw = std::max(1u, img->extent.width >> e.mip);
        uint32_t mh = std::max(1u, img->extent.height >> e.mip);
        if (e.color && !keep_col && img->real_img && img->attach_buf) {
            if (njobs >= 12) flush_jobs();
            jobs[njobs++] = {img->attach_buf, img->real_img, mw, mh, e.mip, e.layer, e.layout, img->image_type == VK_IMAGE_TYPE_3D, img};
            e.color = false;
        }
        if (e.stencil && !keep_stn && img->real_stencil_img && img->stencil_buf) {
            if (njobs >= 12) flush_jobs();
            jobs[njobs++] = {img->stencil_buf, img->real_stencil_img, mw, mh, e.mip, e.layer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false, img};
            e.stencil = false;
        }
        if (e.color || e.stencil) scb->pending_syncs[w++] = e;
    }
    scb->pending_syncs.resize(w);
    flush_jobs();
}

static inline void sm_dyn_apply_attachment_loads(
        SmCommandBuffer* scb, const VkRenderingInfo* ri, uint32_t nc, bool dyn_resuming,
        const bool has_col_same_cb[SM_MAX_MRT], const uint32_t col_eff_mip[SM_MAX_MRT],
        const uint32_t col_eff_lay[SM_MAX_MRT], const VkImageLayout col_layout[SM_MAX_MRT],
        bool has_dep_same_cb, uint32_t dep_mip, uint32_t dep_lay, VkImageLayout dep_layout,
        const SmImageView* stn_iv, VkImageLayout stn_layout, bool has_stn_same_cb,
        uint32_t& clear_mask, uint32_t clear_words[SM_MAX_MRT][4], float& clear_depth, uint32_t& clear_stencil) {
    constexpr VkAttachmentLoadOp kDynLoadNone = (VkAttachmentLoadOp)1000400000;
    SmI2AJob batch_i2a[SM_MAX_MRT + 1];
    uint32_t n_batch_i2a = 0u;
    for (uint32_t i = 0; i < nc; ++i) {
        auto* ci_img = scb->dyn_col_imgs[i];
        auto* iv = scb->dyn_col_views[i];
        if (!ci_img || !iv) continue;
        VkFormat eff_fmt = (iv->format != VK_FORMAT_UNDEFINED) ? iv->format : ci_img->format;
        VkAttachmentLoadOp eff_lo = dyn_resuming ? VK_ATTACHMENT_LOAD_OP_LOAD : ri->pColorAttachments[i].loadOp;
        if (eff_lo == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            clear_mask |= (1u << i);
            pack_clear_words(ri->pColorAttachments[i].clearValue.color, eff_fmt, clear_words[i]);
            ci_img->attach_mip = (int32_t)col_eff_mip[i];
            ci_img->attach_layer = (int32_t)col_eff_lay[i];
            ci_img->real_img_dirty_external = false;
            scb->col_attach_authoritative[i] = true;
            sm_cancel_pending_sync(scb, ci_img, true, false);
        } else if ((eff_lo == VK_ATTACHMENT_LOAD_OP_LOAD || eff_lo == kDynLoadNone) &&
                   (!ci_img->is_swapchain || ci_img->real_layout_inited) &&
                   !has_col_same_cb[i] && ci_img->real_img) {
            const bool col_stor_ok = !(ci_img->usage & VK_IMAGE_USAGE_STORAGE_BIT) ||
                                     sm_dx12_barrier_sync_enabled();
            bool resident_ok = (!dyn_resuming && !ci_img->has_mem_alias_overlap && !ci_img->is_swapchain &&
                                col_stor_ok &&
                                ci_img->attach_dirty && ci_img->attach_mip == (int32_t)col_eff_mip[i] &&
                                ci_img->attach_layer == (int32_t)col_eff_lay[i] && !ci_img->real_img_dirty_external &&
                                scb->dev->recording_gfx_cbs.load(std::memory_order_relaxed) <= 1);
            if (!resident_ok) {
                const bool defer_layered_i2a = (scb->cur_layer_count > 1u && scb->cur_view_mask == 0u &&
                    !ci_img->linear_aliased && !ci_img->is_swapchain &&
                    (ci_img->image_type == VK_IMAGE_TYPE_3D || ci_img->array_layers > 1u));
                if ((nc == 1u && i == 0u && ci_img->direct_storage_ok && !ci_img->linear_aliased &&
                     !ci_img->is_swapchain && scb->dyn_res_imgs[0] == nullptr && scb->cur_view_mask == 0u &&
                     scb->cur_layer_count == 1u && ci_img->image_type == VK_IMAGE_TYPE_2D) || defer_layered_i2a) {
                    scb->deferred_i2a_col[i] = true;
                    scb->col_attach_authoritative[i] = false;
                } else {
                    if (n_batch_i2a < SM_MAX_MRT + 1)
                        batch_i2a[n_batch_i2a++] = {ci_img, col_layout[i], col_eff_mip[i], col_eff_lay[i]};
                    else
                        sm_sync_image_to_attach(scb, ci_img, col_layout[i], col_eff_mip[i], col_eff_lay[i]);
                    scb->col_attach_authoritative[i] = true;
                }
            } else {
                ci_img->real_img_dirty_external = false;
                scb->col_attach_authoritative[i] = true;
            }
        } else {
            ci_img->attach_mip = (int32_t)col_eff_mip[i];
            ci_img->attach_layer = (int32_t)col_eff_lay[i];
            if (has_col_same_cb[i]) scb->col_attach_authoritative[i] = true;
            if (eff_lo == VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
                ci_img->real_img_dirty_external = false;
                sm_cancel_pending_sync(scb, ci_img, true, false);
            }
        }
    }
    if (ri->pDepthAttachment && ri->pDepthAttachment->imageView != VK_NULL_HANDLE && scb->dyn_dep_img) {
        auto* di_img = scb->dyn_dep_img;
        VkAttachmentLoadOp eff_lo = dyn_resuming ? VK_ATTACHMENT_LOAD_OP_LOAD : ri->pDepthAttachment->loadOp;
        if (eff_lo == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            clear_mask |= 256u;
            clear_depth = ri->pDepthAttachment->clearValue.depthStencil.depth;
            di_img->attach_mip = (int32_t)dep_mip;
            di_img->attach_layer = (int32_t)dep_lay;
            di_img->real_img_dirty_external = false;
            sm_cancel_pending_sync(scb, di_img, true, false);
        } else if ((eff_lo == VK_ATTACHMENT_LOAD_OP_LOAD || eff_lo == kDynLoadNone) &&
                   !has_dep_same_cb && di_img->real_img) {
            bool resident_ok = (!dyn_resuming && !di_img->has_mem_alias_overlap &&
                                !(di_img->usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
                                di_img->attach_dirty && di_img->attach_mip == (int32_t)dep_mip &&
                                di_img->attach_layer == (int32_t)dep_lay && !di_img->real_img_dirty_external &&
                                scb->dev->recording_gfx_cbs.load(std::memory_order_relaxed) <= 1);
            if (!resident_ok) {
                if (n_batch_i2a < SM_MAX_MRT + 1)
                    batch_i2a[n_batch_i2a++] = {di_img, dep_layout, dep_mip, dep_lay};
                else
                    sm_sync_image_to_attach(scb, di_img, dep_layout, dep_mip, dep_lay);
            } else di_img->real_img_dirty_external = false;
        } else {
            di_img->attach_mip = (int32_t)dep_mip;
            di_img->attach_layer = (int32_t)dep_lay;
            if (eff_lo == VK_ATTACHMENT_LOAD_OP_DONT_CARE) {
                di_img->real_img_dirty_external = false;
                sm_cancel_pending_sync(scb, di_img, true, false);
            }
        }
    }
    if (n_batch_i2a > 0u) sm_sync_images_to_attach_batch(scb, batch_i2a, n_batch_i2a);
    if (stn_iv && scb->dyn_dep_img) {
        bool sub_changed = (scb->dyn_dep_img->stencil_mip != (int32_t)stn_iv->base_mip ||
                            scb->dyn_dep_img->stencil_layer != (int32_t)stn_iv->base_layer);
        VkAttachmentLoadOp eff_lo = dyn_resuming ? VK_ATTACHMENT_LOAD_OP_LOAD : ri->pStencilAttachment->loadOp;
        if (eff_lo == VK_ATTACHMENT_LOAD_OP_CLEAR) {
            clear_mask |= 1024u;
            clear_stencil = ri->pStencilAttachment->clearValue.depthStencil.stencil & 0xFFu;
            scb->dyn_dep_img->stencil_mip = (int32_t)stn_iv->base_mip;
            scb->dyn_dep_img->stencil_layer = (int32_t)stn_iv->base_layer;
            sm_cancel_pending_sync(scb, scb->dyn_dep_img, false, true);
        } else if ((eff_lo == VK_ATTACHMENT_LOAD_OP_LOAD || eff_lo == kDynLoadNone) &&
                   !has_stn_same_cb && (dyn_resuming || !scb->dyn_dep_img->stencil_dirty || sub_changed) &&
                   scb->dyn_dep_img->real_stencil_img) {
            sm_sync_image_to_stencil(scb, scb->dyn_dep_img, stn_layout, stn_iv->base_mip, stn_iv->base_layer);
        } else {
            scb->dyn_dep_img->stencil_mip = (int32_t)stn_iv->base_mip;
            scb->dyn_dep_img->stencil_layer = (int32_t)stn_iv->base_layer;
            if (eff_lo == VK_ATTACHMENT_LOAD_OP_DONT_CARE)
                sm_cancel_pending_sync(scb, scb->dyn_dep_img, false, true);
        }
    }
}

// VK_KHR_dynamic_rendering (supports up to 8 MRT Color Attachments + HDR + Mip/Layer Views!)
VKAPI_ATTR void VKAPI_CALL sm_CmdBeginRendering(VkCommandBuffer cb, const VkRenderingInfo* ri) {
    SmCpuScope _cs_brp(g_sm_cpu_prof.rp_ns, &g_sm_cpu_prof.rp_n);
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    scb->fast_ind.valid = false;
    if (scb->is_secondary && ri) {
        SmSecCmd c{};
        c.type = SmSecCmd::BEGIN_REND;
        uint32_t nc = (ri->pColorAttachments) ? ri->colorAttachmentCount : 0u;
        uint32_t has_dep = (ri->pDepthAttachment != nullptr) ? 1u : 0u;
        uint32_t has_stn = (ri->pStencilAttachment != nullptr) ? 1u : 0u;
        c.u[0] = nc; c.u[1] = has_dep; c.u[2] = has_stn;
        size_t sz = sizeof(VkRenderingInfo) + nc * sizeof(VkRenderingAttachmentInfo) +
                    (has_dep + has_stn) * sizeof(VkRenderingAttachmentInfo);
        c.blob.resize(sz);
        size_t off = 0;
        memcpy(c.blob.data() + off, ri, sizeof(VkRenderingInfo)); off += sizeof(VkRenderingInfo);
        if (nc > 0) { memcpy(c.blob.data() + off, ri->pColorAttachments, nc * sizeof(VkRenderingAttachmentInfo)); off += nc * sizeof(VkRenderingAttachmentInfo); }
        if (has_dep) { memcpy(c.blob.data() + off, ri->pDepthAttachment, sizeof(VkRenderingAttachmentInfo)); off += sizeof(VkRenderingAttachmentInfo); }
        if (has_stn) { memcpy(c.blob.data() + off, ri->pStencilAttachment, sizeof(VkRenderingAttachmentInfo)); }
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (!scb->has_gfx_rp) {
        scb->has_gfx_rp = true;
        scb->dev->recording_gfx_cbs.fetch_add(1, std::memory_order_relaxed);
    }
    const bool dyn_resuming   = ((ri->flags & VK_RENDERING_RESUMING_BIT) != 0);
    const bool dyn_suspending = ((ri->flags & VK_RENDERING_SUSPENDING_BIT) != 0);
    bool merged_col_wrote[SM_MAX_MRT] = {false};
    bool merged_dep_wrote = false;
    const bool merged_cross_rp = sm_dyn_try_merge_cross_rp(scb, ri, dyn_resuming, merged_col_wrote, merged_dep_wrote);

    if (scb->deferred_clear_col0) sm_flush_deferred_clear_col0(scb);
    scb->in_render_pass = false;
    scb->in_dyn_rendering = true;
    scb->cur_view_mask = ri->viewMask;
    scb->cur_view_index = 0;
    scb->cur_layer_count = std::max(1u, ri->layerCount);
    scb->cur_target_layer = 0u;
    scb->layer_filter_active = false;
    scb->did_layered_sync = false;
    scb->layered_clear_mask = 0u;
    scb->layered_touched_mask = 0ULL;
    scb->layered_dep_load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    scb->layered_stn_load_op = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
        scb->layered_col_load_op[i] = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        scb->dyn_col_imgs[i] = nullptr; scb->dyn_col_views[i] = nullptr; scb->dyn_res_imgs[i] = nullptr;
        scb->dyn_col_store[i] = true; scb->pass_wrote_col[i] = merged_cross_rp && merged_col_wrote[i];
        scb->dyn_col_layout[i] = VK_IMAGE_LAYOUT_UNDEFINED; scb->dyn_col_mip[i] = 0u; scb->dyn_col_lay[i] = 0u;
        scb->deferred_i2a_col[i] = false; scb->col_attach_authoritative[i] = merged_cross_rp && (i < scb->deferred_rp_col_cnt && scb->deferred_rp_cols[i] != nullptr);
        scb->pass_wrote_direct_img[i] = false;
    }
    scb->dyn_suspending = dyn_suspending;
    scb->dyn_dep_store = true; scb->dyn_stn_store = true;
    scb->pass_wrote_dep = merged_cross_rp && merged_dep_wrote; scb->pass_wrote_stn = false;
    scb->last_draw_pipe = nullptr;
    scb->dyn_col_count = 0;
    scb->dyn_dep_img = nullptr;
    scb->dyn_dep_view = nullptr;
    scb->dyn_vrs_img = nullptr;
    scb->dyn_vrs_view = nullptr;
    scb->dyn_vrs_texel_w = 16u;
    scb->dyn_vrs_texel_h = 16u;
    scb->has_dyn_att_locs = false;
    scb->has_dyn_in_att_idxs = false;
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) { scb->dyn_att_locs[i] = i; scb->dyn_in_att_idxs[i] = i; }
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ri->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR) {
            const auto* rvsr = reinterpret_cast<const VkRenderingFragmentShadingRateAttachmentInfoKHR*>(n);
            if (rvsr->imageView != VK_NULL_HANDLE) {
                auto* iv = from_h<SmImageView>(rvsr->imageView);
                scb->dyn_vrs_view = iv;
                scb->dyn_vrs_img  = iv ? iv->image : nullptr;
                scb->dyn_vrs_texel_w = std::max(1u, rvsr->shadingRateAttachmentTexelSize.width);
                scb->dyn_vrs_texel_h = std::max(1u, rvsr->shadingRateAttachmentTexelSize.height);
            }
        }
    }
    scb->dyn_w = ri->renderArea.offset.x + ri->renderArea.extent.width;
    scb->dyn_h = ri->renderArea.offset.y + ri->renderArea.extent.height;

    uint32_t clear_words[SM_MAX_MRT][4] = {{0}};
    uint32_t clear_mask = 0u;
    float clear_depth = 1.0f;
    uint32_t clear_stencil = 0u;
    bool got_dim = false;

    uint32_t nc = std::min(ri->colorAttachmentCount, SM_MAX_MRT);
    scb->dyn_col_count = nc;
    bool has_col_same_cb[SM_MAX_MRT] = {false};
    uint32_t col_eff_mip[SM_MAX_MRT] = {0};
    uint32_t col_eff_lay[SM_MAX_MRT] = {0};
    VkImageLayout col_layout[SM_MAX_MRT] = {VK_IMAGE_LAYOUT_UNDEFINED};
    for (uint32_t i = 0; i < nc; ++i) {
        if (ri->pColorAttachments && ri->pColorAttachments[i].imageView != VK_NULL_HANDLE) {
            auto* iv = from_h<SmImageView>(ri->pColorAttachments[i].imageView);
            scb->dyn_col_views[i] = iv;
            scb->dyn_col_imgs[i] = iv->image;
            scb->dyn_col_store[i] = dyn_suspending || (ri->pColorAttachments[i].storeOp == VK_ATTACHMENT_STORE_OP_STORE);
            if (ri->pColorAttachments[i].resolveImageView != VK_NULL_HANDLE)
                scb->dyn_res_imgs[i] = from_h<SmImageView>(ri->pColorAttachments[i].resolveImageView)->image;
            if (scb->dyn_col_imgs[i]) {
                auto* ci_img = scb->dyn_col_imgs[i];
                if (!got_dim) {
                    scb->dyn_w = std::max(1u, ci_img->extent.width >> iv->base_mip);
                    scb->dyn_h = std::max(1u, ci_img->extent.height >> iv->base_mip);
                    got_dim = true;
                }
                col_eff_mip[i] = iv->base_mip;
                col_eff_lay[i] = (ci_img->image_type == VK_IMAGE_TYPE_3D) ? iv->slice_offset : iv->base_layer;
                col_layout[i]  = ri->pColorAttachments[i].imageLayout;
                scb->dyn_col_mip[i]    = col_eff_mip[i];
                scb->dyn_col_lay[i]    = col_eff_lay[i];
                scb->dyn_col_layout[i] = col_layout[i];
                has_col_same_cb[i] = merged_cross_rp || sm_has_pending_sync(scb, ci_img, col_eff_mip[i], col_eff_lay[i]);
            }
        }
    }
    bool has_dep_same_cb = false;
    uint32_t dep_mip = 0, dep_lay = 0;
    VkImageLayout dep_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (ri->pDepthAttachment && ri->pDepthAttachment->imageView != VK_NULL_HANDLE) {
        auto* iv = from_h<SmImageView>(ri->pDepthAttachment->imageView);
        scb->dyn_dep_view = iv;
        scb->dyn_dep_img = iv->image;
        scb->dyn_dep_store = dyn_suspending || (ri->pDepthAttachment->storeOp == VK_ATTACHMENT_STORE_OP_STORE);
        if (scb->dyn_dep_img) {
            if (!got_dim) {
                scb->dyn_w = std::max(1u, scb->dyn_dep_img->extent.width >> iv->base_mip);
                scb->dyn_h = std::max(1u, scb->dyn_dep_img->extent.height >> iv->base_mip);
                got_dim = true;
            }
            dep_mip = iv->base_mip;
            dep_lay = iv->base_layer;
            dep_layout = ri->pDepthAttachment->imageLayout;
            has_dep_same_cb = merged_cross_rp || sm_has_pending_sync(scb, scb->dyn_dep_img, dep_mip, dep_lay);
        }
    }
    SmImageView* stn_iv = nullptr;
    VkImageLayout stn_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool has_stn_same_cb = false;
    if (ri->pStencilAttachment && ri->pStencilAttachment->imageView != VK_NULL_HANDLE) {
        scb->dyn_stn_store = dyn_suspending || (ri->pStencilAttachment->storeOp == VK_ATTACHMENT_STORE_OP_STORE);
        stn_iv = from_h<SmImageView>(ri->pStencilAttachment->imageView);
        stn_layout = ri->pStencilAttachment->imageLayout;
        if (!scb->dyn_dep_img) {
            scb->dyn_dep_view = stn_iv;
            scb->dyn_dep_img = stn_iv->image;
            if (!got_dim && scb->dyn_dep_img) {
                scb->dyn_w = std::max(1u, scb->dyn_dep_img->extent.width >> stn_iv->base_mip);
                scb->dyn_h = std::max(1u, scb->dyn_dep_img->extent.height >> stn_iv->base_mip);
                got_dim = true;
            }
        }
        if (scb->dyn_dep_img) {
            scb->dyn_dep_img->has_stencil = true;
            has_stn_same_cb = sm_has_pending_sync(scb, scb->dyn_dep_img, stn_iv->base_mip, stn_iv->base_layer, true);
        }
    }

    sm_dyn_flush_non_bound_pending_syncs(scb, ri, col_eff_mip, col_eff_lay, col_layout, dep_mip, dep_lay, dep_layout, stn_iv, stn_layout);
    sm_dyn_apply_attachment_loads(scb, ri, nc, dyn_resuming, has_col_same_cb, col_eff_mip, col_eff_lay, col_layout,
                                  has_dep_same_cb, dep_mip, dep_lay, dep_layout, stn_iv, stn_layout, has_stn_same_cb,
                                  clear_mask, clear_words, clear_depth, clear_stencil);

    if (!got_dim) {
        scb->dyn_w = std::min(scb->dyn_w, 16384u);
        scb->dyn_h = std::min(scb->dyn_h, 16384u);
    }
    if (scb->dyn_w == 0) scb->dyn_w = 1;
    if (scb->dyn_h == 0) scb->dyn_h = 1;
    SM_TRACE("BeginRendering(%ux%u, nc=%u, fmt0=%d, mip0=%u, sc0=%d, dep=%d, cmask=0x%x, area=%ux%u)",
             scb->dyn_w, scb->dyn_h, scb->dyn_col_count,
             scb->dyn_col_views[0] ? (int)scb->dyn_col_views[0]->format : -1,
             scb->dyn_col_views[0] ? scb->dyn_col_views[0]->base_mip : 0u,
             scb->dyn_col_imgs[0] ? (int)scb->dyn_col_imgs[0]->is_swapchain : 0,
             scb->dyn_dep_img ? (int)scb->dyn_dep_img->format : -1,
             clear_mask, ri->renderArea.extent.width, ri->renderArea.extent.height);
    SM_XRAY("BeginRendering(%ux%u nc=%u fmts=[%d/%d,%d/%d,%d/%d,%d/%d] lin=[%d,%d] dep=%d stn=%d sc0=%d cmask=0x%x lo0=%d)",
            scb->dyn_w, scb->dyn_h, scb->dyn_col_count,
            scb->dyn_col_imgs[0] ? (int)scb->dyn_col_imgs[0]->format : -1,
            scb->dyn_col_views[0] ? (int)scb->dyn_col_views[0]->format : -1,
            scb->dyn_col_imgs[1] ? (int)scb->dyn_col_imgs[1]->format : -1,
            scb->dyn_col_views[1] ? (int)scb->dyn_col_views[1]->format : -1,
            scb->dyn_col_imgs[2] ? (int)scb->dyn_col_imgs[2]->format : -1,
            scb->dyn_col_views[2] ? (int)scb->dyn_col_views[2]->format : -1,
            scb->dyn_col_imgs[3] ? (int)scb->dyn_col_imgs[3]->format : -1,
            scb->dyn_col_views[3] ? (int)scb->dyn_col_views[3]->format : -1,
            scb->dyn_col_imgs[0] ? (int)scb->dyn_col_imgs[0]->linear_aliased : 0,
            scb->dyn_col_imgs[1] ? (int)scb->dyn_col_imgs[1]->linear_aliased : 0,
            scb->dyn_dep_img ? (int)scb->dyn_dep_img->format : -1,
            (scb->dyn_dep_img && scb->dyn_dep_img->has_stencil) ? 1 : 0,
            scb->dyn_col_imgs[0] ? (int)scb->dyn_col_imgs[0]->is_swapchain : 0,
            clear_mask, (ri->colorAttachmentCount > 0 && ri->pColorAttachments) ? (int)ri->pColorAttachments[0].loadOp : -1);
    if (scb->cur_layer_count > 1u) {
        scb->layered_clear_mask = clear_mask;
        memcpy(scb->layered_clear_words, clear_words, sizeof(clear_words));
        scb->layered_clear_depth = clear_depth;
        scb->layered_clear_stencil = clear_stencil;
        for (uint32_t i = 0; i < nc; ++i) {
            if (ri->pColorAttachments && ri->pColorAttachments[i].imageView != VK_NULL_HANDLE)
                scb->layered_col_load_op[i] = dyn_resuming ? VK_ATTACHMENT_LOAD_OP_LOAD : ri->pColorAttachments[i].loadOp;
        }
        if (ri->pDepthAttachment && ri->pDepthAttachment->imageView != VK_NULL_HANDLE)
            scb->layered_dep_load_op = dyn_resuming ? VK_ATTACHMENT_LOAD_OP_LOAD : ri->pDepthAttachment->loadOp;
        if (ri->pStencilAttachment && ri->pStencilAttachment->imageView != VK_NULL_HANDLE)
            scb->layered_stn_load_op = dyn_resuming ? VK_ATTACHMENT_LOAD_OP_LOAD : ri->pStencilAttachment->loadOp;
    }
    static const bool kNoDeferClear = (getenv("SMRAST_NO_DEFER_CLEAR") != nullptr && atoi(getenv("SMRAST_NO_DEFER_CLEAR")) != 0);
    bool can_defer_c0 = false;
    if (!kNoDeferClear && !g_sm_tap_enabled && clear_mask == 1u && !merged_cross_rp &&
        !dyn_resuming && !dyn_suspending && scb->cur_layer_count == 1u && scb->cur_view_mask == 0u &&
        scb->dyn_col_imgs[0] != nullptr && !scb->dyn_col_imgs[0]->is_swapchain &&
        scb->dyn_col_imgs[0]->msaa_scale <= 1u &&
        ri->renderArea.offset.x == 0 && ri->renderArea.offset.y == 0 &&
        ri->renderArea.extent.width == scb->dyn_w && ri->renderArea.extent.height == scb->dyn_h) {
        VkFormat ef0 = (scb->dyn_col_views[0] && scb->dyn_col_views[0]->format != VK_FORMAT_UNDEFINED)
                       ? scb->dyn_col_views[0]->format : scb->dyn_col_imgs[0]->format;
        uint32_t bc0 = sm_format_bpp_code(ef0);
        if (bc0 <= 2u && bc0 == sm_format_bpp_code(scb->dyn_col_imgs[0]->format)) can_defer_c0 = true;
    }
    if (can_defer_c0) {
        sm_begin_pass_clear_mrt(scb, scb->dyn_col_imgs, scb->dyn_dep_img, scb->dyn_w, scb->dyn_h, 0u, clear_words, clear_depth, clear_stencil);
        scb->dyn_col_imgs[0]->attach_dirty = true;
        scb->pass_wrote_col[0] = true;
        if (!scb->wave_rt_jobs.empty()) sm_wave_flush_if_img(scb, scb->dyn_col_imgs[0], "clear_col");
        scb->deferred_clear_col0 = true;
        scb->deferred_clear_img0 = scb->dyn_col_imgs[0];
        scb->deferred_clear_w = scb->dyn_w;
        scb->deferred_clear_h = scb->dyn_h;
        memcpy(scb->deferred_clear_words0, clear_words[0], 16u);
    } else {
        sm_begin_pass_clear_mrt(scb, scb->dyn_col_imgs, scb->dyn_dep_img, scb->dyn_w, scb->dyn_h, clear_mask, clear_words, clear_depth, clear_stencil);
    }
    if (__builtin_expect(g_sm_tap_enabled, 0)) sm_tap_on_begin_rp(scb);
    if (__builtin_expect(g_sm_calllog_enabled, 0) && scb->in_dyn_rendering) {
        VkRenderingInfo ri_cl{}; ri_cl.renderArea.extent = {scb->dyn_w, scb->dyn_h}; ri_cl.colorAttachmentCount = scb->dyn_col_count;
        sm_calllog_on_begin_rendering(scb, &ri_cl);
    }
}

VKAPI_ATTR void VKAPI_CALL sm_CmdEndRendering(VkCommandBuffer cb) {
    SmCpuScope _cs_erp(g_sm_cpu_prof.rp_ns, &g_sm_cpu_prof.rp_n);
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    scb->fast_ind.valid = false;
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::END_REND; scb->sec_cmds.push_back(std::move(c)); return; }
    sm_flush_layered_stack(scb);
    // v2.0/v5 Pillar A: Cross-RP Batch Coalescing for back-to-back linear_aliased & OPTIMAL Dynamic Rendering passes!
    bool can_defer_rp = false;
    bool defer_has_opt = false;
    if (sm_cross_rp_enabled(scb) && !(__builtin_expect(g_sm_tap_enabled, 0) && g_sm_tap_mode.load(std::memory_order_acquire) != 0) &&
        scb->in_dyn_rendering && !scb->dyn_suspending && scb->cur_view_mask == 0u && scb->cur_layer_count == 1u &&
        !scb->rp_buckets.empty() && scb->rp_pool_reorderable &&
        !scb->batch.active && !scb->occ_batch.active && scb->blend_mats.empty() && !scb->light_batch.active && scb->mesh_wave.empty() && !scb->pass_wrote_stn) {
        can_defer_rp = true;
        for (uint32_t i = 0; i < scb->dyn_col_count && i < SM_MAX_MRT; ++i) {
            SmImage* col = scb->dyn_col_imgs[i];
            if (scb->dyn_res_imgs[i] != nullptr) { can_defer_rp = false; break; }
            if (!col) continue;
            if (col->is_swapchain) { can_defer_rp = false; break; }
            if (col->linear_aliased) {
                if (!col->real_layout_inited) { can_defer_rp = false; break; }
            } else {
                if (!col->attach_buf || scb->pass_wrote_direct_img[i] || scb->deferred_i2a_col[i]) {
                    can_defer_rp = false; break;
                }
                defer_has_opt = true;
            }
        }
        if (can_defer_rp && scb->dyn_dep_img) {
            auto* di = scb->dyn_dep_img;
            if (di->linear_aliased) {
                if (!di->real_layout_inited) can_defer_rp = false;
            } else {
                if (!di->attach_buf) can_defer_rp = false;
                else defer_has_opt = true;
            }
        }
    }
    if (can_defer_rp) {
        scb->rp_buckets_deferred = true;
        scb->deferred_rp_has_opt_sync = false;
        scb->deferred_rp_w = scb->dyn_w;
        scb->deferred_rp_h = scb->dyn_h;
        scb->deferred_rp_dep = scb->dyn_dep_img;
        scb->deferred_rp_dep_mip = scb->dyn_dep_view ? scb->dyn_dep_view->base_mip : 0u;
        scb->deferred_rp_dep_lay = scb->dyn_dep_view ? scb->dyn_dep_view->base_layer : 0u;
        scb->deferred_rp_dep_wrote = scb->pass_wrote_dep;
        scb->deferred_rp_dep_sync = false;
        if (scb->dyn_dep_img && !scb->dyn_dep_img->linear_aliased) {
            auto* di = scb->dyn_dep_img;
            bool dep_readable = ((di->usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) == 0) ||
                                (di->usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_STORAGE_BIT)) ||
                                di->is_aliased || di->array_layers > 1 || di->mip_levels > 1;
            if (di->real_img && di->attach_buf && scb->pass_wrote_dep && scb->dyn_dep_store && dep_readable) {
                scb->deferred_rp_dep_sync = true;
                scb->deferred_rp_has_opt_sync = true;
            }
        }
        scb->deferred_rp_col_cnt = scb->dyn_col_count;
        for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
            SmImage* col = (i < scb->dyn_col_count) ? scb->dyn_col_imgs[i] : nullptr;
            SmImageView* iv = (i < scb->dyn_col_count) ? scb->dyn_col_views[i] : nullptr;
            scb->deferred_rp_cols[i] = col;
            scb->deferred_rp_col_mips[i] = iv ? iv->base_mip : 0u;
            scb->deferred_rp_col_lays[i] = (col && iv) ? ((col->image_type == VK_IMAGE_TYPE_3D) ? iv->slice_offset : iv->base_layer) : 0u;
            scb->deferred_rp_col_wrote[i] = (col != nullptr && scb->pass_wrote_col[i]);
            scb->deferred_rp_col_sync[i] = false;
            if (col && !col->linear_aliased && !col->is_swapchain) {
                bool readable = ((col->usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) == 0) ||
                                (col->usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_STORAGE_BIT)) ||
                                col->is_aliased || col->array_layers > 1 || col->mip_levels > 1 || col->image_type == VK_IMAGE_TYPE_3D;
                if (col->real_img && col->attach_buf && scb->pass_wrote_col[i] && scb->dyn_col_store[i] && readable) {
                    scb->deferred_rp_col_sync[i] = true;
                    scb->deferred_rp_has_opt_sync = true;
                }
            }
        }
        (void)defer_has_opt;
        if (g_sm_prof_en) g_sm_prof.wave_cross_rp_defer.fetch_add(1, std::memory_order_relaxed);
        scb->in_dyn_rendering = false;
        scb->dyn_suspending = false;
        scb->cur_view_mask = 0;
        return;
    }
    sm_flush_draw_batch(scb);
    if (__builtin_expect(g_sm_tap_enabled, 0) && g_sm_tap_mode.load(std::memory_order_acquire) != 0) {
        if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 4u);
        sm_tap_on_end_rp(scb);
    }
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_end_rendering(scb);
    if (scb->in_dyn_rendering) {
        SmSyncJob immediate_jobs[12];
        uint32_t njobs = 0;
        for (uint32_t i = 0; i < scb->dyn_col_count && i < SM_MAX_MRT; ++i) {
            SmImage* col = scb->dyn_col_imgs[i];
            SmImageView* iv = scb->dyn_col_views[i];
            uint32_t mip = iv ? iv->base_mip : 0u;
            uint32_t lay = (col && iv) ? ((col->image_type == VK_IMAGE_TYPE_3D) ? iv->slice_offset : iv->base_layer) : 0u;
            if (col) {
                SmImage* res = scb->dyn_res_imgs[i];
                bool readable = ((col->usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) == 0) ||
                                (col->usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_STORAGE_BIT)) ||
                                col->is_aliased || col->array_layers > 1 || col->mip_levels > 1 || col->image_type == VK_IMAGE_TYPE_3D;
                bool mv_already_synced = (scb->cur_view_mask != 0u && col->array_layers > 1) ||
                                         (scb->did_layered_sync && (col->array_layers > 1 || col->image_type == VK_IMAGE_TYPE_3D));
                if (!mv_already_synced && !col->is_swapchain && col->real_img && col->attach_buf && scb->pass_wrote_col[i] && scb->dyn_col_store[i] && readable) {
                    // v0.7/v2.0 Lazy Sync + Lazy DynamicRendering Barrier: defer until PipelineBarrier2 / consumer!
                    sm_mark_pending_sync(scb, col, true, false, mip, lay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, true);
                } else if (!col->is_swapchain && g_sm_prof_en) {
                    g_sm_prof.sync_a2i_skip.fetch_add(1, std::memory_order_relaxed);
                }
                if (!scb->dyn_suspending && res && col->attach_buf) {
                    sm_wave_flush_if_img(scb, col);
                    sm_wave_flush_if_img(scb, res);
                    sm_ensure_image_attach_buf(scb->dev, res);
                    if (col->msaa_scale == 2u && res->msaa_scale == 1u &&
                        col->extent.width == res->extent.width * 2u && col->extent.height == res->extent.height * 2u &&
                        res->attach_buf) {
                        uint32_t sw = std::max(1u, col->extent.width >> mip);
                        uint32_t sh = std::max(1u, col->extent.height >> mip);
                        uint32_t dw = std::max(1u, res->extent.width >> mip);
                        uint32_t dh = std::max(1u, res->extent.height >> mip);
                        sm_resolve_msaa4_buf(scb, col, res, mip, mip, 0, 0, (int32_t)sw, (int32_t)sh, 0, 0, (int32_t)dw, (int32_t)dh);
                        res->attach_dirty = true;
                        res->attach_mip = (int32_t)mip;
                        res->attach_layer = (int32_t)lay;
                        res->real_img_dirty_external = false;
                        if (!res->is_swapchain && res->real_img) {
                            if (res->linear_aliased) sm_sync_attach_to_image(scb, res, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, 0);
                            else if (njobs < 12) immediate_jobs[njobs++] = {res->attach_buf, res->real_img, dw, dh, mip, lay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, res->image_type == VK_IMAGE_TYPE_3D, res};
                        }
                    } else if (col->format == res->format && col->extent.width == res->extent.width && col->extent.height == res->extent.height) {
                        uint32_t c_st = col->linear_aliased ? col->row_stride_px : col->extent.width;
                        uint32_t r_st = res->linear_aliased ? res->row_stride_px : res->extent.width;
                        uint32_t bpp = sm_format_bpp(col->format);
                        if (c_st == r_st) {
                            emit_compute_barrier(scb);
                            VkDeviceSize csz = col->linear_aliased ? (col->row_pitch_bytes * col->extent.height)
                                                                   : ((VkDeviceSize)col->extent.width * col->extent.height * bpp);
                            VkBufferCopy bc{0, 0, csz};
                            scb->dev->fn.CmdCopyBuffer(scb->real_cb, col->attach_buf, res->attach_buf, 1, &bc);
                            res->attach_dirty = true;
                            if (!res->is_swapchain && res->real_img) {
                                if (res->linear_aliased) sm_sync_attach_to_image(scb, res, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, 0);
                                else if (njobs < 12) immediate_jobs[njobs++] = {res->attach_buf, res->real_img, std::max(1u, res->extent.width >> mip), std::max(1u, res->extent.height >> mip), mip, lay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, res->image_type == VK_IMAGE_TYPE_3D, res};
                            }
                        } else if (col->linear_aliased && col->real_img && res->is_swapchain) {
                            sm_sync_attach_to_image(scb, col, VK_IMAGE_LAYOUT_GENERAL, 0, 0);
                            VkBufferImageCopy bic{};
                            bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                            bic.imageExtent = {col->extent.width, col->extent.height, 1};
                            scb->dev->fn.CmdCopyImageToBuffer(scb->real_cb, col->real_img, VK_IMAGE_LAYOUT_GENERAL, res->attach_buf, 1, &bic);
                            res->attach_dirty = true;
                        } else if (col->real_img && res->real_img) {
                            if (col->linear_aliased) sm_sync_attach_to_image(scb, col, VK_IMAGE_LAYOUT_GENERAL, 0, 0);
                            VkImageCopy ic{};
                            ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, lay, 1};
                            ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, lay, 1};
                            ic.extent = {std::max(1u, col->extent.width >> mip), std::max(1u, col->extent.height >> mip), 1};
                            scb->dev->fn.CmdCopyImage(scb->real_cb, col->real_img, VK_IMAGE_LAYOUT_GENERAL, res->real_img, VK_IMAGE_LAYOUT_GENERAL, 1, &ic);
                            if (res->linear_aliased) { res->attach_dirty = true; res->real_layout_inited = true; }
                            else sm_sync_image_to_attach(scb, res, VK_IMAGE_LAYOUT_GENERAL, mip, lay);
                        }
                    }
                }
            }
        }
        if (scb->dyn_dep_img) {
            uint32_t dmip = scb->dyn_dep_view ? scb->dyn_dep_view->base_mip : 0u;
            uint32_t dlay = scb->dyn_dep_view ? scb->dyn_dep_view->base_layer : 0u;
            auto* di = scb->dyn_dep_img;
            bool dep_readable = ((di->usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) == 0) ||
                                (di->usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_STORAGE_BIT)) ||
                                di->is_aliased || di->array_layers > 1 || di->mip_levels > 1;
            bool want_d = di->real_img && di->attach_buf && scb->pass_wrote_dep && scb->dyn_dep_store && dep_readable &&
                          !(scb->did_layered_sync && di->array_layers > 1);
            bool want_s = scb->pass_wrote_stn && scb->dyn_stn_store && di->has_stencil && di->stencil_buf && di->real_stencil_img &&
                          !(scb->did_layered_sync && di->array_layers > 1);
            if (want_d || want_s) {
                sm_mark_pending_sync(scb, di, want_d, want_s, dmip, dlay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, true);
            }
        }
        sm_sync_attaches_batch(scb, immediate_jobs, njobs);
        // Clear-only layered DynamicRendering pass (no GS layered draws): sync cleared layer 0 attach_buf to layers 1..layerCount-1
        if (scb->cur_layer_count > 1u && !scb->did_layered_sync && scb->cur_view_mask == 0u && scb->layered_clear_mask != 0u) {
            for (uint32_t i = 0; i < scb->dyn_col_count && i < SM_MAX_MRT; ++i) {
                SmImage* col = scb->dyn_col_imgs[i];
                SmImageView* iv = scb->dyn_col_views[i];
                if (!col || !iv || col->is_swapchain || !col->real_img || !col->attach_buf || !scb->dyn_col_store[i]) continue;
                if ((scb->layered_clear_mask & (1u << i)) == 0u || !(col->array_layers > 1 || col->image_type == VK_IMAGE_TYPE_3D)) continue;
                uint32_t mip = iv->base_mip;
                uint32_t blay = (col->image_type == VK_IMAGE_TYPE_3D) ? iv->slice_offset : iv->base_layer;
                uint32_t max_l = (col->image_type == VK_IMAGE_TYPE_3D) ? std::max(1u, col->extent.depth >> mip) : col->array_layers;
                for (uint32_t lay = 1u; lay < scb->cur_layer_count && (blay + lay) < max_l; ++lay)
                    sm_sync_attach_to_image(scb, col, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, mip, blay + lay);
            }
            if (scb->dyn_dep_img && scb->dyn_dep_view && scb->dyn_dep_img->array_layers > 1) {
                auto* di = scb->dyn_dep_img;
                uint32_t dmip = scb->dyn_dep_view->base_mip;
                uint32_t dblay = scb->dyn_dep_view->base_layer;
                for (uint32_t lay = 1u; lay < scb->cur_layer_count && (dblay + lay) < di->array_layers; ++lay) {
                    if ((scb->layered_clear_mask & 256u) && scb->dyn_dep_store && di->real_img && di->attach_buf)
                        sm_sync_attach_to_image(scb, di, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, dmip, dblay + lay);
                    if ((scb->layered_clear_mask & 1024u) && scb->dyn_stn_store && di->has_stencil && di->stencil_buf && di->real_stencil_img)
                        sm_sync_stencil_to_image(scb, di, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, dmip, dblay + lay);
                }
            }
        }
    }
    scb->in_dyn_rendering = false;
    scb->dyn_suspending = false;
    scb->cur_view_mask = 0;
    scb->cur_layer_count = 1u;
    scb->cur_target_layer = 0u;
    scb->layer_filter_active = false;
    scb->did_layered_sync = false;
    scb->layered_touched_mask = 0ULL;
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
        scb->deferred_i2a_col[i] = false;
        scb->col_attach_authoritative[i] = false;
        scb->pass_wrote_direct_img[i] = false;
    }
}

