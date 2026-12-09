// smrast_cmdbuf_draw.cpp — Draw Execution, MDI, Pipeline/Descriptor Binding & Dynamic State
#include "smrast_cmdbuf_internal.h"

void sm_replay_push_descs(SmDevice* dev, VkCommandBuffer real_cb, VkPipelineLayout layout, uint32_t set, SmPushDescSet& pds) {
    if (!pds.active || pds.writes.empty() || !dev->fn.CmdPushDescriptorSetKHR) return;
    for (size_t i = 0; i < pds.writes.size(); ++i) {
        pds.writes[i].pBufferInfo      = pds.bufs[i].empty() ? nullptr : pds.bufs[i].data();
        pds.writes[i].pImageInfo       = pds.imgs[i].empty() ? nullptr : pds.imgs[i].data();
        pds.writes[i].pTexelBufferView = pds.bvs[i].empty()  ? nullptr : pds.bvs[i].data();
    }
    dev->fn.CmdPushDescriptorSetKHR(real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, set,
                                    (uint32_t)pds.writes.size(), pds.writes.data());
}

static uint32_t sm_pack_stencil_cfg(const VkStencilOpState& st) {
    return ((uint32_t)st.compareOp & 7u) |
           (((uint32_t)st.failOp & 7u) << 3u) |
           (((uint32_t)st.passOp & 7u) << 6u) |
           (((uint32_t)st.depthFailOp & 7u) << 9u) |
           ((st.compareMask & 0xFFu) << 16u) |
           ((st.writeMask & 0xFFu) << 24u);
}
void sm_execute_draw_core(SmCommandBuffer* scb, uint32_t vert_or_idx_count, uint32_t instance_count,
                          uint32_t first_vert_or_idx, int32_t vertex_offset, uint32_t first_instance,
                          bool indexed, SmBuffer* indirect_buf, VkDeviceSize indirect_offset,
                          SmBuffer* count_buf, VkDeviceSize count_offset, uint32_t draw_idx,
                          const SmMeshDrawArgs* mesh_args) {
    SmCpuScope _cs_drw(g_sm_cpu_prof.draw_ns, &g_sm_cpu_prof.draw_n);
    // VK_KHR_multiview: fan out draw across all active views in cur_view_mask!
    if (scb->cur_view_mask != 0u) {
        uint32_t vm = scb->cur_view_mask;
        scb->cur_view_mask = 0u;
        for (uint32_t v = 0; v < 32u; ++v) {
            if (!(vm & (1u << v))) continue;
            scb->cur_view_index = v;
            sm_execute_draw_core(scb, vert_or_idx_count, instance_count, first_vert_or_idx, vertex_offset, first_instance,
                                 indexed, indirect_buf, indirect_offset, count_buf, count_offset, draw_idx, mesh_args);
            sm_flush_draw_batch(scb);
            if (scb->in_dyn_rendering) {
                for (uint32_t r = 0; r < scb->dyn_col_count && r < SM_MAX_MRT; ++r) {
                    SmImage* col = scb->dyn_col_imgs[r];
                    uint32_t mip = scb->dyn_col_views[r] ? scb->dyn_col_views[r]->base_mip : 0u;
                    if (col && col->array_layers > 1 && col->array_layers > v && !col->is_swapchain)
                        sm_sync_attach_to_image(scb, col, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, mip, v);
                }
            } else if (scb->cur_rp && scb->cur_fb) {
                const SmSubpassDesc* spd = (scb->cur_subpass < scb->cur_rp->subpasses.size()) ? &scb->cur_rp->subpasses[scb->cur_subpass] : nullptr;
                uint32_t nc = spd ? spd->color_attach_count : scb->cur_rp->color_attach_count;
                for (uint32_t r = 0; r < nc && r < SM_MAX_MRT; ++r) {
                    int idx = spd ? spd->color_attach_idxs[r] : scb->cur_rp->color_attach_idxs[r];
                    if (idx >= 0 && idx < (int)scb->cur_fb->attachments.size()) {
                        SmImageView* iv = scb->cur_fb->attachments[idx];
                        SmImage* col = iv ? iv->image : nullptr;
                        uint32_t mip = iv ? iv->base_mip : 0u;
                        if (col && col->array_layers > 1 && col->array_layers > v && !col->is_swapchain)
                            sm_sync_attach_to_image(scb, col, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, mip, v);
                    }
                }
            }
        }
        scb->cur_view_mask = vm;
        return;
    }

    // Layered Rendering (Vulkan gl_Layer in Geometry Shader: Cube Maps, 2D Arrays, 3D Slices):
    // Fan out across layers 0..cur_layer_count-1, filtering GS emitted primitives by gl_Layer == cur_target_layer
    // and syncing each layer to its exact subresource slice in real_img.
    {
        SmPipeline* lp_check = scb->cur_gfx_pipe;
        if (lp_check && !lp_check->is_compute && !lp_check->gfx_compiled.load(std::memory_order_acquire))
            sm_ensure_gfx_pipe_compiled(scb->dev, lp_check);
        if (scb->cur_layer_count > 1u && scb->cur_view_mask == 0u && !scb->layer_filter_active &&
            lp_check && ((lp_check->has_gs && lp_check->gs_writes_layer) || (lp_check->has_mesh && lp_check->mesh_writes_layer))) {
            sm_flush_draw_batch(scb);
            uint32_t lc = scb->cur_layer_count;
            SmImage* l_cols[SM_MAX_MRT] = {nullptr};
            uint32_t l_cmips[SM_MAX_MRT] = {0};
            uint32_t l_clbase[SM_MAX_MRT] = {0};
            uint32_t l_nc = 0;
            SmImage* l_dep = nullptr;
            uint32_t l_dmip = 0, l_dlbase = 0;
            uint32_t l_w = 1, l_h = 1;
            if (scb->in_dyn_rendering) {
                l_nc = std::min(scb->dyn_col_count, SM_MAX_MRT);
                l_w = scb->dyn_w; l_h = scb->dyn_h;
                for (uint32_t r = 0; r < l_nc; ++r) {
                    l_cols[r] = scb->dyn_col_imgs[r];
                    if (scb->dyn_col_views[r] && l_cols[r]) {
                        l_cmips[r] = scb->dyn_col_views[r]->base_mip;
                        l_clbase[r] = (l_cols[r]->image_type == VK_IMAGE_TYPE_3D) ? scb->dyn_col_views[r]->slice_offset : scb->dyn_col_views[r]->base_layer;
                    }
                }
                l_dep = scb->dyn_dep_img;
                if (scb->dyn_dep_view && l_dep) {
                    l_dmip = scb->dyn_dep_view->base_mip;
                    l_dlbase = scb->dyn_dep_view->base_layer;
                }
            } else if (scb->cur_rp && scb->cur_fb) {
                const SmSubpassDesc* spd = (scb->cur_subpass < scb->cur_rp->subpasses.size()) ? &scb->cur_rp->subpasses[scb->cur_subpass] : nullptr;
                l_nc = std::min(spd ? spd->color_attach_count : scb->cur_rp->color_attach_count, SM_MAX_MRT);
                l_w = scb->cur_fb->width; l_h = scb->cur_fb->height;
                for (uint32_t r = 0; r < l_nc; ++r) {
                    int idx = spd ? spd->color_attach_idxs[r] : scb->cur_rp->color_attach_idxs[r];
                    if (idx >= 0 && idx < (int)scb->cur_fb->attachments.size() && scb->cur_fb->attachments[idx]) {
                        auto* iv = scb->cur_fb->attachments[idx];
                        l_cols[r] = iv->image;
                        if (l_cols[r]) {
                            l_cmips[r] = iv->base_mip;
                            l_clbase[r] = (l_cols[r]->image_type == VK_IMAGE_TYPE_3D) ? iv->slice_offset : iv->base_layer;
                        }
                    }
                }
                int didx = spd ? spd->depth_attach_idx : scb->cur_rp->depth_attach_idx;
                if (didx >= 0 && didx < (int)scb->cur_fb->attachments.size() && scb->cur_fb->attachments[didx]) {
                    auto* iv = scb->cur_fb->attachments[didx];
                    l_dep = iv->image;
                    if (l_dep) { l_dmip = iv->base_mip; l_dlbase = iv->base_layer; }
                }
            }
            if (!scb->did_layered_sync) {
                for (uint32_t r = 0; r < l_nc; ++r) {
                    SmImage* c = l_cols[r];
                    if (c && !c->is_swapchain && c->real_img && c->attach_buf &&
                        (c->array_layers > 1 || c->image_type == VK_IMAGE_TYPE_3D) &&
                        scb->pass_wrote_col[r]) {
                        sm_sync_attach_to_image(scb, c, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, l_cmips[r], l_clbase[r]);
                        scb->layered_touched_mask |= 1ULL;
                    }
                }
                if (l_dep && l_dep->real_img && l_dep->attach_buf && l_dep->array_layers > 1 && scb->pass_wrote_dep) {
                    sm_sync_attach_to_image(scb, l_dep, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, l_dmip, l_dlbase);
                    scb->layered_touched_mask |= 1ULL;
                }
                if (l_dep && l_dep->has_stencil && l_dep->stencil_buf && l_dep->real_stencil_img && l_dep->array_layers > 1 && scb->pass_wrote_stn) {
                    sm_sync_stencil_to_image(scb, l_dep, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, l_dmip, l_dlbase);
                    scb->layered_touched_mask |= 1ULL;
                }
            }
            uint32_t saved_view = scb->cur_view_index;
            // Wave 3D-4 / 3H-2: 6-Face Layered Cubemap Batched Scratch-Buffer Path (supports CLEAR, DONT_CARE, AND LOAD_OP_LOAD!)
            static const bool kNoCubeBatch = (sm_config().no_cube6_batch);
            SmImage* c0_img = (l_nc == 1u) ? l_cols[0] : nullptr;
            const bool fast_cube6 = (!kNoCubeBatch && lc > 1u && lc <= 6u && l_nc == 1u && l_dep == nullptr &&
                                     c0_img && !c0_img->is_swapchain && !c0_img->linear_aliased && c0_img->real_img &&
                                     !scb->did_layered_sync && !scb->pass_wrote_col[0] &&
                                     (c0_img->array_layers > 1 || c0_img->image_type == VK_IMAGE_TYPE_3D) &&
                                     scb->dev->rast.cubemap_face_buf[lc - 1u] != VK_NULL_HANDLE &&
                                     ((uint64_t)l_w * (uint64_t)l_h * sm_format_bpp(c0_img->format) <= 65536ULL));
            if (fast_cube6) {
                auto* dev_c = scb->dev;
                if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 1u);
                sm_ensure_image_attach_buf(dev_c, c0_img);
                scb->deferred_i2a_col[0] = false;
                VkBuffer orig_abuf = c0_img->attach_buf;
                uint64_t orig_abda = c0_img->attach_bda;
                uint32_t orig_slot = scb->cur_rast_slot;
                SmSyncJob cube_jobs[6];
                uint32_t ncube = 0u;
                uint32_t max_l = (c0_img->image_type == VK_IMAGE_TYPE_3D) ? std::max(1u, c0_img->extent.depth >> l_cmips[0]) : c0_img->array_layers;
                const bool need_cube_load = ((scb->layered_clear_mask & 1u) == 0u &&
                                             scb->layered_col_load_op[0] == VK_ATTACHMENT_LOAD_OP_LOAD);
                if (need_cube_load) {
                    const bool is_3d = (c0_img->image_type == VK_IMAGE_TYPE_3D);
                    uint32_t load_cnt = 0u;
                    for (uint32_t lay = 0u; lay < lc; ++lay)
                        if (l_clbase[0] + lay < max_l) load_cnt++;
                    if (load_cnt > 0u) {
                        if (g_sm_prof_en) g_sm_prof.sync_i2a.fetch_add(load_cnt, std::memory_order_relaxed);
                        SmXrayGpuScope _xg_ci2a(scb, 5, "SyncI2A_Cube(%ux%u n=%u)", l_w, l_h, load_cnt);
                        if (sm_img_always_general(c0_img)) {
                            sm_ensure_always_general_inited(scb, c0_img);
                            emit_compute_barrier(scb);
                            for (uint32_t lay = 0u; lay < lc; ++lay) {
                                uint32_t tlay = l_clbase[0] + lay;
                                if (tlay >= max_l) continue;
                                VkBufferImageCopy bic{};
                                bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[0], is_3d ? 0u : tlay, 1};
                                bic.imageOffset = {0, 0, is_3d ? (int32_t)tlay : 0};
                                bic.imageExtent = {l_w, l_h, 1};
                                dev_c->fn.CmdCopyImageToBuffer(scb->real_cb, c0_img->real_img, VK_IMAGE_LAYOUT_GENERAL,
                                                               dev_c->rast.cubemap_face_buf[lay], 1, &bic);
                            }
                            VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_TRANSFER_WRITE_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
                            dev_c->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                         0, 1, &post_mb, 0, nullptr, 0, nullptr);
                        } else {
                            VkImageLayout src_l = scb->in_dyn_rendering ? sanitize_layout(scb->dyn_col_layout[0]) : VK_IMAGE_LAYOUT_GENERAL;
                            VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                src_l, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, c0_img->real_img,
                                {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[0], 1, is_3d ? 0u : l_clbase[0], is_3d ? 1u : load_cnt}};
                            dev_c->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &bar);
                            for (uint32_t lay = 0u; lay < lc; ++lay) {
                                uint32_t tlay = l_clbase[0] + lay;
                                if (tlay >= max_l) continue;
                                VkBufferImageCopy bic{};
                                bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[0], is_3d ? 0u : tlay, 1};
                                bic.imageOffset = {0, 0, is_3d ? (int32_t)tlay : 0};
                                bic.imageExtent = {l_w, l_h, 1};
                                dev_c->fn.CmdCopyImageToBuffer(scb->real_cb, c0_img->real_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                               dev_c->rast.cubemap_face_buf[lay], 1, &bic);
                            }
                            VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_TRANSFER_WRITE_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
                            bar.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                            bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
                            bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; bar.newLayout = src_l;
                            dev_c->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                         0, 1, &post_mb, 0, nullptr, 1, &bar);
                        }
                        sm_cb_clear_xfer(scb);
                    }
                }
                for (uint32_t lay = 0; lay < lc; ++lay) {
                    uint32_t tlay = l_clbase[0] + lay;
                    if (tlay >= max_l) continue;
                    c0_img->attach_buf = dev_c->rast.cubemap_face_buf[lay];
                    c0_img->attach_bda = dev_c->rast.cubemap_face_bda[lay];
                    if (dev_c->rast.num_slots > lc) scb->cur_rast_slot = 1u + lay;
                    if (scb->layered_clear_mask & 1u) {
                        sm_begin_pass_clear_mrt(scb, l_cols, nullptr, l_w, l_h, 1u,
                                                scb->layered_clear_words, scb->layered_clear_depth, scb->layered_clear_stencil);
                    }
                    scb->layer_filter_active = true;
                    scb->cur_target_layer = lay;
                    scb->cur_view_index = lay;
                    sm_execute_draw_core(scb, vert_or_idx_count, instance_count, first_vert_or_idx, vertex_offset, first_instance,
                                         indexed, indirect_buf, indirect_offset, count_buf, count_offset, draw_idx);
                    sm_flush_draw_batch(scb, false);
                    scb->layer_filter_active = false;
                    cube_jobs[ncube++] = {dev_c->rast.cubemap_face_buf[lay], c0_img->real_img, l_w, l_h,
                                          l_cmips[0], tlay, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                          c0_img->image_type == VK_IMAGE_TYPE_3D, c0_img};
                    c0_img->attach_mip = (int32_t)l_cmips[0];
                    c0_img->attach_layer = (int32_t)tlay;
                    if (lay < 64u) scb->layered_touched_mask |= (1ULL << lay);
                }
                c0_img->attach_buf = orig_abuf;
                c0_img->attach_bda = orig_abda;
                scb->cur_rast_slot = orig_slot;
                if (ncube > 0u) sm_sync_attaches_batch(scb, cube_jobs, ncube);
                scb->cur_view_index = saved_view;
                scb->cur_target_layer = 0u;
                scb->did_layered_sync = true;
                return;
            }
            for (uint32_t lay = 0; lay < lc; ++lay) {
                const bool already_touched = (lay < 64u) ? ((scb->layered_touched_mask & (1ULL << lay)) != 0ULL) : true;
                const bool need_init = !(lay == 0u && !scb->did_layered_sync);
                if (need_init) {
                    uint32_t cm = 0u;
                    for (uint32_t r = 0; r < l_nc; ++r) {
                        SmImage* c = l_cols[r];
                        if (!c || c->is_swapchain || !c->real_img || !(c->array_layers > 1 || c->image_type == VK_IMAGE_TYPE_3D)) continue;
                        uint32_t max_l = (c->image_type == VK_IMAGE_TYPE_3D) ? std::max(1u, c->extent.depth >> l_cmips[r]) : c->array_layers;
                        uint32_t tlay = l_clbase[r] + lay;
                        if (tlay >= max_l) continue;
                        if (!already_touched && ((scb->layered_clear_mask & (1u << r)) != 0u)) {
                            cm |= (1u << r);
                        } else if (already_touched || scb->layered_col_load_op[r] == VK_ATTACHMENT_LOAD_OP_LOAD) {
                            VkImageLayout src_l = already_touched ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                                  : (scb->in_dyn_rendering ? scb->dyn_col_layout[r] : VK_IMAGE_LAYOUT_GENERAL);
                            sm_sync_image_to_attach(scb, c, src_l, l_cmips[r], tlay);
                        }
                    }
                    if (l_dep && l_dep->real_img && l_dep->array_layers > 1) {
                        uint32_t tlay = l_dlbase + lay;
                        if (tlay < l_dep->array_layers) {
                            if (!already_touched && ((scb->layered_clear_mask & 256u) != 0u)) {
                                cm |= 256u;
                            } else if (already_touched || scb->layered_dep_load_op == VK_ATTACHMENT_LOAD_OP_LOAD) {
                                sm_sync_image_to_attach(scb, l_dep, already_touched ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL, l_dmip, tlay);
                            }
                            if (l_dep->has_stencil && l_dep->real_stencil_img) {
                                if (!already_touched && ((scb->layered_clear_mask & 1024u) != 0u)) {
                                    cm |= 1024u;
                                } else if (already_touched || scb->layered_stn_load_op == VK_ATTACHMENT_LOAD_OP_LOAD) {
                                    sm_sync_image_to_stencil(scb, l_dep, already_touched ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL, l_dmip, tlay);
                                }
                            }
                        }
                    }
                    if (cm != 0u) {
                        sm_begin_pass_clear_mrt(scb, l_cols, l_dep, l_w, l_h, cm,
                                                scb->layered_clear_words, scb->layered_clear_depth, scb->layered_clear_stencil);
                    }
                }
                scb->layer_filter_active = true;
                scb->cur_target_layer = lay;
                scb->cur_view_index = lay;
                sm_execute_draw_core(scb, vert_or_idx_count, instance_count, first_vert_or_idx, vertex_offset, first_instance,
                                     indexed, indirect_buf, indirect_offset, count_buf, count_offset, draw_idx, mesh_args);
                sm_flush_draw_batch(scb);
                scb->layer_filter_active = false;
                for (uint32_t r = 0; r < l_nc; ++r) {
                    SmImage* c = l_cols[r];
                    if (!c || c->is_swapchain || !c->real_img || !c->attach_buf || !(c->array_layers > 1 || c->image_type == VK_IMAGE_TYPE_3D)) continue;
                    uint32_t max_l = (c->image_type == VK_IMAGE_TYPE_3D) ? std::max(1u, c->extent.depth >> l_cmips[r]) : c->array_layers;
                    uint32_t tlay = l_clbase[r] + lay;
                    if (tlay < max_l) {
                        sm_sync_attach_to_image(scb, c, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, l_cmips[r], tlay);
                        c->attach_mip = (int32_t)l_cmips[r];
                        c->attach_layer = (int32_t)tlay;
                    }
                }
                if (l_dep && l_dep->real_img && l_dep->attach_buf && l_dep->array_layers > 1) {
                    uint32_t tlay = l_dlbase + lay;
                    if (tlay < l_dep->array_layers) {
                        if (scb->pass_wrote_dep || (scb->layered_clear_mask & 256u))
                            sm_sync_attach_to_image(scb, l_dep, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, l_dmip, tlay);
                        if (l_dep->has_stencil && l_dep->stencil_buf && l_dep->real_stencil_img &&
                            (scb->pass_wrote_stn || (scb->layered_clear_mask & 1024u)))
                            sm_sync_stencil_to_image(scb, l_dep, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, l_dmip, tlay);
                        l_dep->attach_mip = (int32_t)l_dmip;
                        l_dep->attach_layer = (int32_t)tlay;
                    }
                }
                if (lay < 64u) scb->layered_touched_mask |= (1ULL << lay);
            }
            scb->cur_view_index = saved_view;
            scb->cur_target_layer = 0u;
            scb->did_layered_sync = true;
            return;
        }
    }

    auto* dev = scb->dev;
    auto* pipe = scb->cur_gfx_pipe;
    const bool is_mesh_draw = (mesh_args != nullptr);
    bool is_indirect = (!is_mesh_draw && indirect_buf != nullptr);
    // v2.0 Strike 5.9: Hot Indirect Draw Fast-Path (~15-25 ns/draw instead of ~545 ns/draw!)
    if (!is_mesh_draw && is_indirect && scb->fast_ind.valid &&
        pipe == scb->fast_ind.pipe &&
        indexed == scb->fast_ind.indexed &&
        indirect_buf == scb->fast_ind.ind_buf &&
        count_buf == scb->fast_ind.cnt_buf &&
        scb->fast_ind.bk_idx < scb->rp_buckets.size() &&
        dev->rast.ds_cache_gen.load(std::memory_order_acquire) == scb->fast_ind.ds_gen &&
        dev->ds_res_gen.load(std::memory_order_acquire) == scb->fast_ind.res_gen &&
        dev->ds_dyn_ubo_gen.load(std::memory_order_acquire) == scb->fast_ind.dyn_gen) {
        auto& B = scb->rp_buckets[scb->fast_ind.bk_idx];
        if (B.active && B.draws.size() < scb->fast_ind.max_k &&
            scb->rp_pool_draws < ((!sm_config().no_opt_v9) ? 32768u : 16384u) &&
            (!scb->fast_ind.inc_dep || scb->wave_rp_op_dep_draws < SM_MEGA_MAX_DRAWS)) {
            if (scb->fast_ind.vtx_off_dirty) {
                for (uint32_t b = 0; b < 4u; ++b) {
                    scb->fast_ind.vs_tmp.vtx_offsets[b]    = (uint32_t)scb->vtx_offsets[b];
                    scb->fast_ind.vs_tmp.vtx_offsets_hi[b] = (uint32_t)scb->vtx_offsets[b + 4u];
                }
                scb->fast_ind.vtx_off_dirty = false;
            }
            if (scb->fast_ind.idx_off_dirty) {
                scb->fast_ind.vs_tmp.idx_buf_offset = (uint32_t)scb->idx_offset;
                scb->fast_ind.bd_tmpl.idx_byte_off  = (uint32_t)scb->idx_offset;
                scb->fast_ind.bd_tmpl.idx_max_elem  = (indexed && scb->idx_buf && scb->idx_buf->size > scb->idx_offset)
                    ? (uint32_t)std::min<uint64_t>((scb->idx_buf->size - scb->idx_offset) / scb->fast_ind.idx_esz, 0xFFFFFFFFULL) : 0u;
                uint32_t fi_bda_ep = 0u;
                scb->fast_ind.bd_tmpl.idx_cache_gen = indexed
                    ? sm_query_idx_cache_gen_indirect(dev, scb, pipe, scb->idx_buf, scb->idx_offset, fi_bda_ep) : 0u;
                scb->fast_ind.bd_tmpl.idx_bda_epoch = fi_bda_ep;
                scb->fast_ind.idx_off_dirty = false;
            }
            if (scb->draw_cursor_cur >= scb->draw_cursor_end) {
                uint32_t base = dev->rast.draw_cursor.fetch_add(64u, std::memory_order_relaxed);
                scb->draw_cursor_cur = base;
                scb->draw_cursor_end = base + 64u;
            }
            uint32_t slot = (scb->draw_cursor_cur++) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
            scb->fast_ind.vs_tmp.draw_id    = draw_idx;
            scb->fast_ind.vs_tmp.vs_pad2[0] = slot;
            memcpy((uint8_t*)dev->rast.vs_ubo_ptr + slot * sizeof(SmVsParamsUBO),
                   &scb->fast_ind.vs_tmp, offsetof(SmVsParamsUBO, vs_pad2) + sizeof(uint32_t));
            B.draws.push_back(scb->fast_ind.bd_tmpl);
            SmBatchedDraw& bd = B.draws.back();
            bd.vs_slot     = slot;
            bd.ind_w_off   = (uint32_t)(indirect_offset >> 2);
            bd.count_w_off = count_buf ? (uint32_t)(count_offset >> 2) : 0xFFFFFFFFu;
            bd.draw_idx    = draw_idx;
        bd.tap_global_draw_id = scb->tap_cur_draw_id;
            bd.tap_global_draw_id = scb->tap_cur_draw_id;
            scb->rp_pool_draws++;
            if (scb->fast_ind.inc_dep) scb->wave_rp_op_dep_draws++;
            if (g_sm_prof_en) {
                scb->prof_draws_total++;
                scb->prof_draws_ind++;
                scb->prof_draws_batch++;
                scb->prof_disp_opt++;
                if (scb->fast_ind.is_no_fs_pipe) scb->prof_draws_dep++;
            }
            if (g_sm_cpu_prof_env) g_sm_cpu_prof.draw_fast_n.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        scb->fast_ind.valid = false;
    }
    VkBuffer ind_real_buf = is_indirect ? indirect_buf->real_buf : VK_NULL_HANDLE;
    VkBuffer cnt_real_buf = count_buf ? count_buf->real_buf : VK_NULL_HANDLE;
    uint32_t eff_count_w_off = count_buf ? (uint32_t)(count_offset >> 2) : 0xFFFFFFFFu;
    if (!pipe) return;
    if (pipe->bda_write_mode != 0u) {
        sm_flush_draw_batch(scb);
        if (dev->idx_cache_any_bda_queried.load(std::memory_order_acquire)) {
            dev->bda_write_epoch.fetch_add(1, std::memory_order_release);
        }
    }
    sm_ensure_gfx_pipe_compiled(dev, pipe);
    if (is_mesh_draw) {
        if (!pipe->has_mesh || !pipe->mesh_comp_pipe) return;
        if (!mesh_args->is_indirect && (mesh_args->gx == 0u || mesh_args->gy == 0u || mesh_args->gz == 0u)) return;
    } else {
        if (!pipe->vs_comp_pipe && !pipe->has_dyn_vtx_input) return;
    }
    const uint32_t dmask = pipe->dyn_state_mask;
    const uint32_t dmask2 = pipe->dyn_state_mask2;
    bool eff_rast_discard = ((dmask & (1u << 19u)) && scb->has_dyn_rast_discard) ? scb->dyn_rast_discard : pipe->rasterizer_discard;
    bool do_xfb = (!is_mesh_draw && scb->xfb_active && pipe->has_xfb);
    const bool pstats_active = (scb->active_pstats_qp != nullptr && scb->active_pstats_qp->occ_bda != 0ULL);
    const bool pstats_fs_active = (pstats_active && ((scb->active_pstats_qp->pstats_flags & VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT) != 0u));
    const bool pgen_active = (scb->active_pgen_qp != nullptr && scb->active_pgen_qp->occ_bda != 0ULL && scb->active_pgen_stream == 0u);
    const bool mesh_pgen_active = (scb->active_mesh_pgen_qp != nullptr && scb->active_mesh_pgen_qp->occ_bda != 0ULL);
    if (eff_rast_discard && !do_xfb && !pstats_active && !pgen_active && !mesh_pgen_active) return;
    if (!is_mesh_draw && !is_indirect && (vert_or_idx_count == 0 || instance_count == 0)) return;

    // VK_EXT_conditional_rendering: 100% pure-compute predicate evaluation inside ind_prep.comp
    // (orthogonal to count_buf so DrawIndexedIndirectCount + SetPredication works cleanly without Hopper Xid 13!).
    VkBuffer cond_real_buf = VK_NULL_HANDLE;
    uint32_t eff_cond_w_off = 0xFFFFFFFFu;
    if (!is_mesh_draw && scb->cond_render_active && scb->cond_render_buf && scb->cond_render_buf->real_buf) {
        sm_flush_draw_batch(scb);
        if (!is_indirect) {
            uint32_t cmd5[5] = { vert_or_idx_count, instance_count, first_vert_or_idx,
                                 indexed ? (uint32_t)vertex_offset : first_instance, first_instance };
            auto& S0 = dev->rast.slot(0u);
            dev->fn.CmdUpdateBuffer(scb->real_cb, S0.ind_disp_buf, 16640u, 20u, cmd5);
            sm_cb_mark_xfer(scb);
            emit_compute_barrier(scb);
            is_indirect = true;
            ind_real_buf = S0.ind_disp_buf;
            indirect_offset = 16640u;
        }
        cond_real_buf = scb->cond_render_buf->real_buf;
        eff_cond_w_off = ((uint32_t)(scb->cond_render_off >> 2) & 0x3FFFFFFFu) |
                         0x80000000u | (scb->cond_render_inverted ? 0x40000000u : 0u);
    }

    SmImage* col_imgs[SM_MAX_MRT] = {nullptr};
    SmImageView* col_views[SM_MAX_MRT] = {nullptr};
    uint32_t loc_to_att[SM_MAX_MRT] = {0,1,2,3,4,5,6,7};
    bool dyn_lr_remapped = false;
    SmImage* dep_img = nullptr;
    SmImage* eff_vrs_img = nullptr;
    uint32_t eff_vrs_tw = 16u, eff_vrs_th = 16u, eff_vrs_mip = 0u, eff_vrs_lay = 0u;
    uint32_t W = 0, H = 0, num_col = 0;
    if (scb->in_dyn_rendering) {
        uint32_t raw_nc = std::min<uint32_t>(scb->dyn_col_count, SM_MAX_MRT);
        dyn_lr_remapped = scb->has_dyn_att_locs || pipe->has_rend_att_locs;
        if (dyn_lr_remapped) {
            for (uint32_t i = 0; i < SM_MAX_MRT; ++i) loc_to_att[i] = 0xFFFFFFFFu;
            const uint32_t* map_arr = scb->has_dyn_att_locs ? scb->dyn_att_locs : pipe->rend_att_locs;
            for (uint32_t att = 0; att < raw_nc; ++att) {
                uint32_t loc = map_arr[att];
                if (loc < SM_MAX_MRT) {
                    col_imgs[loc]  = scb->dyn_col_imgs[att];
                    col_views[loc] = scb->dyn_col_views[att];
                    loc_to_att[loc] = att;
                    num_col = std::max(num_col, loc + 1u);
                }
            }
        } else {
            num_col = raw_nc;
            for (uint32_t i = 0; i < num_col; ++i) {
                col_imgs[i]  = scb->dyn_col_imgs[i];
                col_views[i] = scb->dyn_col_views[i];
                loc_to_att[i] = i;
            }
        }
        dep_img = scb->dyn_dep_img;
        if (scb->dyn_vrs_img) {
            eff_vrs_img = scb->dyn_vrs_img;
            eff_vrs_tw  = scb->dyn_vrs_texel_w;
            eff_vrs_th  = scb->dyn_vrs_texel_h;
            eff_vrs_mip = scb->dyn_vrs_view ? scb->dyn_vrs_view->base_mip : 0u;
            eff_vrs_lay = scb->dyn_vrs_view ? scb->dyn_vrs_view->base_layer : 0u;
        }
        W = scb->dyn_w; H = scb->dyn_h;
    } else if (scb->cur_rp && scb->cur_fb) {
        auto* rp = scb->cur_rp;
        auto* fb = scb->cur_fb;
        W = fb->width; H = fb->height;
        const SmSubpassDesc* spd = (scb->cur_subpass < rp->subpasses.size()) ? &rp->subpasses[scb->cur_subpass] : nullptr;
        uint32_t nc = spd ? spd->color_attach_count : rp->color_attach_count;
        num_col = std::min<uint32_t>(nc, SM_MAX_MRT);
        for (uint32_t i = 0; i < num_col; ++i) {
            int idx = spd ? spd->color_attach_idxs[i] : rp->color_attach_idxs[i];
            if (idx >= 0 && idx < (int)fb->attachments.size()) {
                col_imgs[i]  = fb->attachments[idx]->image;
                col_views[i] = fb->attachments[idx];
            }
        }
        int didx = spd ? spd->depth_attach_idx : rp->depth_attach_idx;
        dep_img = (didx >= 0 && didx < (int)fb->attachments.size()) ? fb->attachments[didx]->image : nullptr;
        if (spd && spd->vrs_attach_idx >= 0 && spd->vrs_attach_idx < (int)fb->attachments.size()) {
            SmImageView* viv = fb->attachments[spd->vrs_attach_idx];
            if (viv && viv->image) {
                eff_vrs_img = viv->image;
                eff_vrs_tw  = spd->vrs_texel_w;
                eff_vrs_th  = spd->vrs_texel_h;
                eff_vrs_mip = viv->base_mip;
                eff_vrs_lay = viv->base_layer;
            }
        }
    } else {
        return;
    }

    VkPrimitiveTopology eff_topo = ((dmask & (1u << 11u)) && scb->has_dyn_topo) ? scb->dyn_topo : pipe->topology;
    uint32_t topo_code = 0;
    uint32_t tris_per_inst = 0, verts_per_inst = 0, total_verts = 0, total_tris = 0;
    if (eff_topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP)               topo_code = 1;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN)            topo_code = 2;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_LINE_LIST)               topo_code = 3;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP)              topo_code = 4;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_POINT_LIST)              topo_code = 5;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY)     topo_code = 6;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY)    topo_code = 7;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY) topo_code = 8;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY)topo_code = 9;
    else if (eff_topo == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST)                   topo_code = 10;
    if (is_mesh_draw) {
        topo_code = pipe->mesh_out_topo;
        total_verts = 65536u;
        total_tris  = 65536u;
    } else if (!is_indirect) {
        if (topo_code == 10) {
            uint32_t icp = std::max(1u, pipe->patch_control_points);
            if (vert_or_idx_count < icp) return;
            tris_per_inst = vert_or_idx_count / icp; verts_per_inst = tris_per_inst * icp;
        } else if (topo_code == 0) {
            if (vert_or_idx_count < 3) return;
            tris_per_inst = vert_or_idx_count / 3; verts_per_inst = tris_per_inst * 3;
        } else if (topo_code == 1 || topo_code == 2) {
            if (vert_or_idx_count < 3) return;
            tris_per_inst = vert_or_idx_count - 2; verts_per_inst = vert_or_idx_count;
        } else if (topo_code == 3) {
            if (vert_or_idx_count < 2) return;
            tris_per_inst = vert_or_idx_count / 2; verts_per_inst = tris_per_inst * 2;
        } else if (topo_code == 4) {
            if (vert_or_idx_count < 2) return;
            tris_per_inst = vert_or_idx_count - 1; verts_per_inst = vert_or_idx_count;
        } else if (topo_code == 5) {
            tris_per_inst = vert_or_idx_count; verts_per_inst = vert_or_idx_count;
        } else if (topo_code == 6) {
            if (vert_or_idx_count < 4) return;
            tris_per_inst = vert_or_idx_count / 4; verts_per_inst = tris_per_inst * 4;
        } else if (topo_code == 7) {
            if (vert_or_idx_count < 4) return;
            tris_per_inst = vert_or_idx_count - 3; verts_per_inst = vert_or_idx_count;
        } else if (topo_code == 8) {
            if (vert_or_idx_count < 6) return;
            tris_per_inst = vert_or_idx_count / 6; verts_per_inst = tris_per_inst * 6;
        } else { // TRIANGLE_STRIP_WITH_ADJACENCY
            if (vert_or_idx_count < 6) return;
            tris_per_inst = (vert_or_idx_count - 4) / 2; verts_per_inst = vert_or_idx_count;
        }
        if (tris_per_inst == 0) return;
        uint32_t max_inst_v = SM_MAX_DRAW_VERTS / verts_per_inst;
        uint32_t max_inst_t = SM_MAX_DRAW_TRIS / tris_per_inst;
        uint32_t eff_inst = std::min(instance_count, std::max(1u, std::min(max_inst_v, max_inst_t)));
        total_verts = std::min(verts_per_inst * eff_inst, SM_MAX_DRAW_VERTS);
        total_tris  = std::min(tris_per_inst  * eff_inst, SM_MAX_DRAW_TRIS);
    }

    // Wave A1: Exact GPU-ordered PipelineStatistics & PrimitivesGenerated counters (including with rasterizerDiscardEnable!)
    if (!is_mesh_draw && !is_indirect && (pstats_active || pgen_active)) {
        const bool q_use_tess = (pipe->has_tess && pipe->tes_comp_pipe != VK_NULL_HANDLE);
        const bool q_use_gs   = (pipe->has_gs && pipe->gs_comp_pipe != VK_NULL_HANDLE);
        if (pstats_active) {
            uint32_t pf = scb->active_pstats_qp->pstats_flags;
            uint32_t qvals[16] = {};
            uint32_t qmask = 0u;
            if (pf & VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT)   { qvals[0] = vert_or_idx_count * instance_count; qmask |= (1u << 0u); }
            if (pf & VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT) { qvals[1] = total_tris; qmask |= (1u << 1u); }
            if (pf & VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT) { qvals[2] = total_verts; qmask |= (1u << 2u); }
            if (q_use_gs && (pf & VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_INVOCATIONS_BIT)) { qvals[3] = total_tris * std::max(1u, pipe->gs_invocations); qmask |= (1u << 3u); }
            if (q_use_gs && (pf & VK_QUERY_PIPELINE_STATISTIC_GEOMETRY_SHADER_PRIMITIVES_BIT))  { qvals[4] = total_tris; qmask |= (1u << 4u); }
            if (!eff_rast_discard && (pf & VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT)) { qvals[5] = total_tris; qmask |= (1u << 5u); }
            if (!eff_rast_discard && (pf & VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT))  { qvals[6] = total_tris; qmask |= (1u << 6u); }
            if (q_use_tess && pipe->has_tcs && (pf & VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_CONTROL_SHADER_PATCHES_BIT)) { qvals[8] = total_tris; qmask |= (1u << 8u); }
            if (q_use_tess && (pf & VK_QUERY_PIPELINE_STATISTIC_TESSELLATION_EVALUATION_SHADER_INVOCATIONS_BIT)) { qvals[9] = total_tris * 3u; qmask |= (1u << 9u); }
            if (qmask != 0u) {
                sm_flush_draw_batch(scb);
                sm_emit_qadd(scb, scb->active_pstats_qp->occ_bda, scb->active_pstats_idx * 16u, qmask, qvals);
            }
        }
        if (pgen_active && total_tris > 0u) {
            uint32_t qvals[16] = {};
            qvals[0] = total_tris;
            sm_flush_draw_batch(scb);
            sm_emit_qadd(scb, scb->active_pgen_qp->occ_bda, scb->active_pgen_idx * 4u, 1u, qvals);
        }
    }
    if (eff_rast_discard && !do_xfb && !(is_mesh_draw && (pstats_active || pgen_active || mesh_pgen_active))) return;

    bool has_any_attach = (dep_img != nullptr);
    for (uint32_t r = 0; !has_any_attach && r < num_col; ++r)
        if (col_imgs[r] != nullptr) has_any_attach = true;
    uint32_t pass_msaa = (dep_img && dep_img->msaa_scale > 1u) ? dep_img->msaa_scale : 1u;
    bool pass_msaa_2x  = (dep_img && dep_img->msaa_scale > 1u && dep_img->samples == VK_SAMPLE_COUNT_2_BIT);
    for (uint32_t r = 0; pass_msaa == 1u && r < num_col; ++r) {
        if (col_imgs[r] && col_imgs[r]->msaa_scale > 1u) {
            pass_msaa = col_imgs[r]->msaa_scale;
            pass_msaa_2x = (col_imgs[r]->samples == VK_SAMPLE_COUNT_2_BIT);
        }
    }
    // Core variableMultisampleRate: attachmentless subpasses honor pipe->rasterization_samples (2x/4x)!
    if (!has_any_attach && pipe->rasterization_samples > VK_SAMPLE_COUNT_1_BIT) {
        pass_msaa = 2u;
        pass_msaa_2x = (pipe->rasterization_samples == VK_SAMPLE_COUNT_2_BIT);
        W = std::min(W * pass_msaa, 8192u);
        H = std::min(H * pass_msaa, 8192u);
    }
    bool vp_from_app = false;
    VkViewport vp{};
    if ((dmask & (1u << 0u)) || !pipe->has_static_vp) {
        if (scb->has_vp) { vp = scb->cur_vp; vp_from_app = true; }
        else if (pipe->has_static_vp) { vp = pipe->static_vp; vp_from_app = true; }
        else { vp = VkViewport{0, 0, (float)W, (float)H, 0.0f, 1.0f}; }
    } else {
        vp = pipe->static_vp; vp_from_app = true;
    }
    if (vp_from_app && pass_msaa > 1u) {
        vp.x *= (float)pass_msaa; vp.y *= (float)pass_msaa;
        vp.width *= (float)pass_msaa; vp.height *= (float)pass_msaa;
    }
    bool sc_from_app = false;
    VkRect2D sc{};
    if ((dmask & (1u << 1u)) || !pipe->has_static_scissor) {
        if (scb->has_scissor) { sc = scb->cur_scissor; sc_from_app = true; }
        else if (pipe->has_static_scissor) { sc = pipe->static_scissor; sc_from_app = true; }
        else { sc = VkRect2D{{0, 0}, {W, H}}; }
    } else {
        sc = pipe->static_scissor; sc_from_app = true;
    }
    if (sc_from_app && pass_msaa > 1u) {
        sc.offset.x = (int32_t)std::clamp<int64_t>((int64_t)sc.offset.x * pass_msaa, -(int64_t)W, (int64_t)W);
        sc.offset.y = (int32_t)std::clamp<int64_t>((int64_t)sc.offset.y * pass_msaa, -(int64_t)H, (int64_t)H);
        sc.extent.width  = (uint32_t)std::min<uint64_t>((uint64_t)sc.extent.width  * pass_msaa, (uint64_t)W * 2u);
        sc.extent.height = (uint32_t)std::min<uint64_t>((uint64_t)sc.extent.height * pass_msaa, (uint64_t)H * 2u);
    }
    if (!has_any_attach) {
        double vpw = (double)vp.x + (vp.width  < 0.0f ? -(double)vp.width  : (double)vp.width);
        double vph = (double)vp.y + (vp.height < 0.0f ? -(double)vp.height : (double)vp.height);
        uint32_t vw = (uint32_t)std::clamp<int64_t>((int64_t)(vpw + 0.9999), 1, 8192);
        uint32_t vh = (uint32_t)std::clamp<int64_t>((int64_t)(vph + 0.9999), 1, 8192);
        W = std::min(W, vw);
        H = std::min(H, vh);
    }
    bool use_tess            = (!is_mesh_draw && pipe->has_tess && pipe->tes_comp_pipe != VK_NULL_HANDLE);
    bool use_gs              = (!is_mesh_draw && pipe->has_gs && pipe->gs_comp_pipe != VK_NULL_HANDLE);
    bool use_mesh            = (is_mesh_draw && pipe->has_mesh && pipe->mesh_comp_pipe != VK_NULL_HANDLE);
    bool use_emit            = (use_tess || use_gs || use_mesh);
    uint32_t rslot           = (use_emit || do_xfb || scb->cond_render_active) ? 0u : scb->cur_rast_slot;
    sm_ensure_slot_vis_ready(scb, W, H, 0u);
    const auto& S_init       = dev->rast.slot(0u);
    uint32_t tx = (W + 15) / 16, ty = (H + 15) / 16;
    VkBuffer dep_buf = dep_img ? dep_img->attach_buf : dev->rast.dummy_buf;
    if (dep_img && dep_img->has_stencil && dep_img->stencil_buf == VK_NULL_HANDLE) sm_ensure_image_stencil_buf(dev, dep_img);
    VkBuffer stn_buf = (dep_img && dep_img->stencil_buf) ? dep_img->stencil_buf : dev->rast.dummy_buf;
    int sc_x0 = (int)std::clamp<int64_t>((int64_t)sc.offset.x, 0, (int64_t)W);
    int sc_y0 = (int)std::clamp<int64_t>((int64_t)sc.offset.y, 0, (int64_t)H);
    int sc_x1 = (int)std::clamp<int64_t>((int64_t)sc.offset.x + (int64_t)sc.extent.width,  0, (int64_t)W);
    int sc_y1 = (int)std::clamp<int64_t>((int64_t)sc.offset.y + (int64_t)sc.extent.height, 0, (int64_t)H);

    VkCullModeFlags eff_cull = ((dmask & (1u << 9u))  && scb->has_dyn_cull)            ? scb->dyn_cull            : pipe->cull_mode;
    VkFrontFace eff_ff       = ((dmask & (1u << 10u)) && scb->has_dyn_front_face)      ? scb->dyn_front_face      : pipe->front_face;
    bool eff_dtest           = ((dmask & (1u << 13u)) && scb->has_dyn_depth_test)      ? scb->dyn_depth_test      : pipe->depth_test;
    bool eff_dwrite          = (((dmask & (1u << 14u)) && scb->has_dyn_depth_write)    ? scb->dyn_depth_write     : pipe->depth_write) && eff_dtest;
    VkCompareOp eff_dop      = ((dmask & (1u << 15u)) && scb->has_dyn_depth_op)        ? scb->dyn_depth_op        : pipe->depth_op;
    bool eff_db_en           = (((dmask & (1u << 16u)) && scb->has_dyn_depth_bounds_en) ? scb->dyn_depth_bounds_en : pipe->depth_bounds_test) && (dep_img != nullptr);
    float eff_min_db         = ((dmask & (1u << 5u))  && scb->has_dyn_depth_bounds)    ? scb->dyn_min_depth_bounds : pipe->min_depth_bounds;
    float eff_max_db         = ((dmask & (1u << 5u))  && scb->has_dyn_depth_bounds)    ? scb->dyn_max_depth_bounds : pipe->max_depth_bounds;
    bool eff_stest           = ((dmask & (1u << 17u)) && scb->has_dyn_stencil_test)    ? scb->dyn_stencil_test    : pipe->stencil_test;
    bool eff_dbias_en        = ((dmask & (1u << 20u)) && scb->has_dyn_depth_bias_en)   ? scb->dyn_depth_bias_en   : pipe->depth_bias_enable;
    float eff_dbias_const    = ((dmask & (1u << 3u))  && scb->has_dyn_depth_bias)      ? scb->dyn_depth_bias_const : pipe->depth_bias_const;
    float eff_dbias_clamp    = ((dmask & (1u << 3u))  && scb->has_dyn_depth_bias)      ? scb->dyn_depth_bias_clamp : pipe->depth_bias_clamp;
    float eff_dbias_slope    = ((dmask & (1u << 3u))  && scb->has_dyn_depth_bias)      ? scb->dyn_depth_bias_slope : pipe->depth_bias_slope;
    VkDepthBiasRepresentationEXT eff_dbias_repr = ((dmask & (1u << 3u)) && scb->has_dyn_depth_bias_repr)
                                                  ? scb->dyn_depth_bias_repr : pipe->depth_bias_repr;
    bool eff_dbias_active    = eff_dbias_en && (dep_img != nullptr) && (eff_dbias_const != 0.0f || eff_dbias_slope != 0.0f);
    bool eff_dbias_float     = eff_dbias_active && (eff_dbias_repr == VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT);
    uint32_t eff_cwm[SM_MAX_MRT];
    bool any_cwe_disabled = false;
    for (uint32_t r = 0; r < SM_MAX_MRT; ++r) {
        uint32_t att = loc_to_att[r];
        if (att >= SM_MAX_MRT) { eff_cwm[r] = 0u; continue; }
        bool cwe = ((dmask2 & (1u << 0u)) && scb->has_dyn_cwe)
                   ? ((att < scb->dyn_cwe_cnt) ? scb->dyn_cwe[att] : true)
                   : pipe->color_write_enable[att];
        eff_cwm[r] = cwe ? (pipe->color_write_mask[att] & 0xFu) : 0u;
        if (!cwe) any_cwe_disabled = true;
    }
    // Wave A2: Conservative Raster, Custom Sample Locations, VRS, Advanced Blend, ROV Interlock, Post-Depth Coverage
    const uint32_t eff_cons_mode  = pipe->cons_rast_mode;
    const float    eff_cons_extra = (eff_cons_mode == 1u) ? pipe->cons_over_extra : 0.0f;
    const bool     eff_sample_locs_en = ((dmask2 & (1u << 9u)) && scb->has_dyn_sample_locs_en) ? scb->dyn_sample_locs_en : pipe->sample_locs_en;
    float eff_sample_locs[4][2];
    if ((dmask2 & (1u << 5u)) && scb->has_dyn_sample_locs) {
        memcpy(eff_sample_locs, scb->dyn_sample_locs, sizeof(eff_sample_locs));
    } else {
        memcpy(eff_sample_locs, pipe->sample_locs, sizeof(eff_sample_locs));
    }
    const uint32_t eff_vrs_w = ((dmask2 & (1u << 6u)) && scb->has_dyn_vrs) ? scb->dyn_vrs_w : pipe->vrs_w;
    const uint32_t eff_vrs_h = ((dmask2 & (1u << 6u)) && scb->has_dyn_vrs) ? scb->dyn_vrs_h : pipe->vrs_h;
    const VkFragmentShadingRateCombinerOpKHR eff_vrs_comb0 = ((dmask2 & (1u << 6u)) && scb->has_dyn_vrs) ? scb->dyn_vrs_comb[0] : pipe->vrs_comb[0];
    const VkFragmentShadingRateCombinerOpKHR eff_vrs_comb1 = ((dmask2 & (1u << 6u)) && scb->has_dyn_vrs) ? scb->dyn_vrs_comb[1] : pipe->vrs_comb[1];
    if (eff_vrs_img && eff_vrs_img->real_img) {
        sm_ensure_image_attach_buf(dev, eff_vrs_img);
        if (!eff_vrs_img->linear_aliased) {
            sm_flush_draw_batch(scb);
            sm_sync_image_to_attach(scb, eff_vrs_img, VK_IMAGE_LAYOUT_GENERAL, eff_vrs_mip, eff_vrs_lay);
        }
    }
    const bool eff_vrs_active = (eff_vrs_w > 1u || eff_vrs_h > 1u || pipe->vs_writes_prim_vrs ||
                                 (eff_vrs_img != nullptr && eff_vrs_img->attach_bda != 0ULL));
    const bool wave_a2_m4 = (pipe->fs_comp_pipe != VK_NULL_HANDLE && !pipe->is_null_fs_stencil &&
                             (eff_cons_mode != 0u || eff_sample_locs_en || eff_vrs_active ||
                              pipe->has_adv_blend || pipe->fs_sem.has_fragment_interlock ||
                              pipe->fs_sem.has_post_depth_coverage));
    uint32_t cons_pad = 0u;
    if (eff_cons_mode == 1u) cons_pad = (eff_cons_extra > 0.5f) ? 3u : 2u;
    else if (eff_sample_locs_en) cons_pad = 1u;
    bool eff_drect_en   = ((dmask2 & (1u << 2u)) && scb->has_dyn_drect_en) ? scb->dyn_drect_en : pipe->discard_rect_enable;
    bool eff_drect_excl = (((dmask2 & (1u << 3u)) && scb->has_dyn_drect_mode) ? scb->dyn_drect_mode : pipe->discard_rect_mode) == VK_DISCARD_RECTANGLE_MODE_EXCLUSIVE_EXT;
    uint32_t eff_drect_cnt = pipe->discard_rect_count;
    VkRect2D eff_drects[8] = {};
    if (eff_drect_en) {
        if ((dmask2 & (1u << 1u)) && scb->has_dyn_drect) {
            if (eff_drect_cnt == 0u && scb->dyn_drect_mask != 0u)
                eff_drect_cnt = (uint32_t)(32 - __builtin_clz(scb->dyn_drect_mask));
            eff_drect_cnt = std::min(eff_drect_cnt, 8u);
            for (uint32_t k = 0; k < eff_drect_cnt; ++k)
                eff_drects[k] = (scb->dyn_drect_mask & (1u << k)) ? scb->dyn_drects[k] : pipe->discard_rects[k];
        } else {
            eff_drect_cnt = std::min(eff_drect_cnt, 8u);
            for (uint32_t k = 0; k < eff_drect_cnt; ++k) eff_drects[k] = pipe->discard_rects[k];
        }
    }
    const SmPipeline::SmDynVsEntry* dyn_vs = nullptr;
    if (pipe->has_dyn_vtx_input && scb->has_dyn_vtx_input) {
        dyn_vs = sm_get_dyn_vs_pipe(dev, pipe, scb->dyn_vtx_input, scb->dyn_vtx_input_hash);
    }
    if (!use_mesh && !dyn_vs && !pipe->vs_comp_pipe) return;
    const uint32_t  eff_used_vb_mask      = dyn_vs ? dyn_vs->used_vb_mask : pipe->used_vb_mask;
    const uint32_t  eff_vtx_inst_mask     = dyn_vs ? dyn_vs->inst_mask    : pipe->vtx_inst_rate_mask;
    const uint32_t* eff_vtx_base_strides  = dyn_vs ? dyn_vs->strides      : pipe->vtx_binding_strides;
    const bool wave_a1_no_fast = (eff_drect_en || pstats_fs_active || (dyn_vs != nullptr) || any_cwe_disabled ||
                                  pipe->alpha_to_one || wave_a2_m4 || dyn_lr_remapped);
    bool eff_prim_restart    = ((dmask & (1u << 21u)) && scb->has_dyn_prim_restart)    ? scb->dyn_prim_restart    : pipe->prim_restart;
    float eff_line_width     = ((dmask & (1u << 2u))  && scb->has_dyn_line_width)      ? scb->dyn_line_width      : pipe->line_width;
    bool use_late_z          = (pipe->fs_writes_depth && eff_dtest && dep_img != nullptr);
    bool occ_active          = (scb->active_occ_qp != nullptr && scb->active_occ_qp->occ_buf != VK_NULL_HANDLE);
    uint32_t bin_topo_code   = use_mesh ? pipe->mesh_out_topo : (use_gs ? pipe->gs_out_topo : (use_tess ? pipe->tes_out_topo : topo_code));
    bool poly_non_fill       = ((bin_topo_code <= 2u || bin_topo_code == 8u || bin_topo_code == 9u) && pipe->polygon_mode != VK_POLYGON_MODE_FILL);
    bool use_prim_bin        = ((bin_topo_code >= 3u && bin_topo_code <= 7u) || poly_non_fill);
    // v2.0 Step 4.1: Spec-exact viewport clip intersection for filled triangles!
    // Vulkan/DX11 frustum clipping (-w<=x,y<=w) guarantees every rasterized fragment lies inside viewport [vx0,vx1]x[vy0,vy1].
    // Intersecting scissor with viewport both eliminates guard-band bleed across shadow-atlas quadrants AND gives
    // WaveRT exact disjoint tile-bboxes (tx0..ty1) so multi-cascade shadow passes execute concurrently in WaveRT(N=3..4)!
    if (!use_prim_bin && !(vp.x == 0.0f && vp.y == 0.0f && vp.width == (float)W && vp.height == (float)H)) {
        float vx0 = std::min(vp.x, vp.x + vp.width);
        float vx1 = std::max(vp.x, vp.x + vp.width);
        float vy0 = std::min(vp.y, vp.y + vp.height);
        float vy1 = std::max(vp.y, vp.y + vp.height);
        int ivx0 = (int)std::clamp<int64_t>((int64_t)std::floor(vx0), 0, (int64_t)W);
        int ivy0 = (int)std::clamp<int64_t>((int64_t)std::floor(vy0), 0, (int64_t)H);
        int ivx1 = (int)std::clamp<int64_t>((int64_t)std::ceil(vx1),  0, (int64_t)W);
        int ivy1 = (int)std::clamp<int64_t>((int64_t)std::ceil(vy1),  0, (int64_t)H);
        sc_x0 = std::max(sc_x0, ivx0);
        sc_y0 = std::max(sc_y0, ivy0);
        sc_x1 = std::min(sc_x1, ivx1);
        sc_y1 = std::min(sc_y1, ivy1);
    }
    bool is_line_draw        = (bin_topo_code == 3u || bin_topo_code == 4u || bin_topo_code == 6u || bin_topo_code == 7u ||
                                (poly_non_fill && pipe->polygon_mode == VK_POLYGON_MODE_LINE));
    uint32_t eff_line_mode   = 0u;
    if (is_line_draw) {
        if (pipe->line_rast_mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM_EXT) eff_line_mode = 1u;
        else if (pipe->line_rast_mode == VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_EXT) eff_line_mode = 2u;
    }
    bool eff_line_stipple_en = is_line_draw && pipe->line_stipple_enable;
    uint32_t eff_stipple_factor  = eff_line_stipple_en
        ? std::clamp(((dmask & (1u << 22u)) && scb->has_dyn_line_stipple) ? scb->dyn_line_stipple_factor : pipe->line_stipple_factor, 1u, 256u)
        : 1u;
    uint16_t eff_stipple_pattern = eff_line_stipple_en
        ? (((dmask & (1u << 22u)) && scb->has_dyn_line_stipple) ? scb->dyn_line_stipple_pattern : pipe->line_stipple_pattern)
        : 0xFFFFu;
    uint32_t eff_line_stipple_cfg = (uint32_t)eff_stipple_pattern |
                                    ((eff_stipple_factor & 0x1FFu) << 16u) |
                                    (eff_line_stipple_en ? (1u << 25u) : 0u) |
                                    ((is_line_draw && eff_line_mode == 2u) ? (1u << 26u) : 0u);

    if (!pipe->fs_comp_pipe && !occ_active && !eff_drect_en && !do_xfb && (!eff_dwrite || dep_img == nullptr)) return;
    if (eff_dwrite && dep_img) { dep_img->attach_dirty = true; scb->pass_wrote_dep = true; }
    bool can_use_hiz = (dep_img != nullptr && dep_img->hiz_valid && dep_img->hiz_buf != VK_NULL_HANDLE &&
                        dep_img->hiz_tx == tx && dep_img->hiz_ty == ty);
    bool any_blend = false;
    for (uint32_t r = 0; r < num_col; ++r) {
        uint32_t att = loc_to_att[r];
        if (att < SM_MAX_MRT && col_imgs[r] && pipe->blend_enable[att] && !pipe->logic_op_enable && eff_cwm[r] != 0u) {
            bool is_adv = (sm_encode_blend_op(pipe->color_blend_op[att]) >= 16u ||
                           sm_encode_blend_op(pipe->alpha_blend_op[att]) >= 16u);
            bool noop_blend = !is_adv &&
                              (pipe->src_color_blend[att] == VK_BLEND_FACTOR_ONE &&
                               pipe->dst_color_blend[att] == VK_BLEND_FACTOR_ZERO &&
                               pipe->color_blend_op[att]  == VK_BLEND_OP_ADD &&
                               pipe->src_alpha_blend[att] == VK_BLEND_FACTOR_ONE &&
                               pipe->dst_alpha_blend[att] == VK_BLEND_FACTOR_ZERO &&
                               pipe->alpha_blend_op[att]  == VK_BLEND_OP_ADD);
            if (!noop_blend) { any_blend = true; break; }
        }
    }
    bool has_push_desc = false;
    uint32_t fs_non_bl_mask = pipe->fs_used_set_mask & ~pipe->fs_bindless_set_mask;
    bool dyn_off_fit = (pipe->layout->sm_set_index <= 8u &&
                        scb->push_size <= ((pipe->fs_batched_push_ok || pipe->vs_batched_push_ok) ? 128u : 256u));
    for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 16u; ++s) {
        if (scb->gfx_push_descs[s].active) {
            if ((fs_non_bl_mask & (1u << s)) != 0u || (pipe->vs_used_set_mask & (1u << s)) != 0u)
                has_push_desc = true;
        }
        if ((scb->gfx_set_mask & (1u << s)) && scb->gfx_dyn_counts[s] > 8u) dyn_off_fit = false;
    }
    VkStencilOpState eff_sf  = pipe->stencil_front;
    VkStencilOpState eff_sb  = pipe->stencil_back;
    if ((dmask & (1u << 18u)) && scb->has_dyn_stencil_op[0])    { eff_sf.failOp = scb->dyn_stencil_fail[0]; eff_sf.passOp = scb->dyn_stencil_pass[0]; eff_sf.depthFailOp = scb->dyn_stencil_dfail[0]; eff_sf.compareOp = scb->dyn_stencil_cmp[0]; }
    if ((dmask & (1u << 18u)) && scb->has_dyn_stencil_op[1])    { eff_sb.failOp = scb->dyn_stencil_fail[1]; eff_sb.passOp = scb->dyn_stencil_pass[1]; eff_sb.depthFailOp = scb->dyn_stencil_dfail[1]; eff_sb.compareOp = scb->dyn_stencil_cmp[1]; }
    if ((dmask & (1u << 8u))  && scb->has_dyn_stencil_ref[0])   eff_sf.reference   = scb->dyn_stencil_ref[0];
    if ((dmask & (1u << 8u))  && scb->has_dyn_stencil_ref[1])   eff_sb.reference   = scb->dyn_stencil_ref[1];
    if ((dmask & (1u << 6u))  && scb->has_dyn_stencil_cmask[0]) eff_sf.compareMask = scb->dyn_stencil_cmask[0];
    if ((dmask & (1u << 6u))  && scb->has_dyn_stencil_cmask[1]) eff_sb.compareMask = scb->dyn_stencil_cmask[1];
    if ((dmask & (1u << 7u))  && scb->has_dyn_stencil_wmask[0]) eff_sf.writeMask   = scb->dyn_stencil_wmask[0];
    if ((dmask & (1u << 7u))  && scb->has_dyn_stencil_wmask[1]) eff_sb.writeMask   = scb->dyn_stencil_wmask[1];

    bool needs_stencil_dfail = eff_stest && dep_img != nullptr && dep_img->has_stencil && eff_dtest &&
                               (((eff_sf.writeMask & 0xFFu) != 0u &&
                                 (eff_sf.depthFailOp != VK_STENCIL_OP_KEEP || eff_sf.failOp != VK_STENCIL_OP_KEEP)) ||
                                ((eff_sb.writeMask & 0xFFu) != 0u &&
                                 (eff_sb.depthFailOp != VK_STENCIL_OP_KEEP || eff_sb.failOp != VK_STENCIL_OP_KEEP)));
    bool use_prebin_hiz = !use_late_z && !needs_stencil_dfail && can_use_hiz && dep_img->hiz_has_occluders && eff_dtest &&
                          (eff_dop == VK_COMPARE_OP_LESS || eff_dop == VK_COMPARE_OP_EQUAL ||
                           eff_dop == VK_COMPARE_OP_LESS_OR_EQUAL ||
                           eff_dop == VK_COMPARE_OP_GREATER || eff_dop == VK_COMPARE_OP_GREATER_OR_EQUAL);

    auto is_non_accum_pass_op = [](VkStencilOp op) {
        return op == VK_STENCIL_OP_KEEP || op == VK_STENCIL_OP_ZERO || op == VK_STENCIL_OP_REPLACE;
    };
    auto face_batch_ok = [&](const VkStencilOpState& s) {
        if ((s.writeMask & 0xFFu) == 0u) return true;
        if (s.failOp != VK_STENCIL_OP_KEEP || s.depthFailOp != VK_STENCIL_OP_KEEP) return false;
        if (s.passOp == VK_STENCIL_OP_KEEP) return true;
        return (s.compareOp == VK_COMPARE_OP_ALWAYS && is_non_accum_pass_op(s.passOp));
    };
    bool stencil_batch_ok = (!eff_stest || dep_img == nullptr || !dep_img->has_stencil) ||
                            (face_batch_ok(eff_sf) && face_batch_ok(eff_sb));

    bool depth_ordered_op = eff_dtest && dep_img != nullptr &&
                            (eff_dop == VK_COMPARE_OP_LESS || eff_dop == VK_COMPARE_OP_LESS_OR_EQUAL ||
                             eff_dop == VK_COMPARE_OP_GREATER || eff_dop == VK_COMPARE_OP_GREATER_OR_EQUAL);
    bool equal_prepass_op = (!eff_dwrite && eff_dtest && dep_img != nullptr && eff_dop == VK_COMPARE_OP_EQUAL);

    bool any_col_rt = false;
    for (uint32_t r = 0; r < num_col; ++r)
        if (col_imgs[r] && eff_cwm[r] != 0u) { any_col_rt = true; break; }
    // v1.6 Effective Depth-Only Detection: when nc==0 / colorWriteMask==0 and FS has no discard/depth/sampleMask/side-effects!
    const bool eff_no_fs = (pipe->fs_comp_pipe == nullptr)
        ? (!eff_drect_en && !occ_active)
        : (!any_col_rt && !pipe->fs_has_discard_or_depth && !pipe->fs_sem.writes_sample_mask &&
           !pipe->fs_sem.has_side_effects() && !eff_stest && !occ_active && !eff_drect_en && !pstats_fs_active && !wave_a2_m4);
    auto stn_fq_ok = [](const VkStencilOpState& s) {
        return (s.writeMask & 0xFFu) == 0u ||
               (s.failOp == VK_STENCIL_OP_KEEP && s.depthFailOp == VK_STENCIL_OP_KEEP);
    };
    bool fq_ro_stest_ok = (!eff_stest || dep_img == nullptr || !dep_img->has_stencil) ||
                          (stn_fq_ok(eff_sf) && stn_fq_ok(eff_sb) &&
                           (eff_cull != VK_CULL_MODE_NONE ||
                            (eff_sf.compareOp == eff_sb.compareOp &&
                             (eff_sf.compareMask & 0xFFu) == (eff_sb.compareMask & 0xFFu) &&
                             (eff_sf.reference & 0xFFu) == (eff_sb.reference & 0xFFu) &&
                             (eff_sf.writeMask & 0xFFu) == (eff_sb.writeMask & 0xFFu) &&
                             eff_sf.passOp == eff_sb.passOp)));
    const uint32_t max_batch_tris = 262144u;
    bool direct_2d      = (!is_indirect && !use_gs && total_tris >= max_batch_tris);
    static const bool kNoFqDepthWrite = (sm_config().no_fq_depth_write);
    bool fq_no_depth    = (!eff_dtest || dep_img == nullptr) && (!eff_dwrite || dep_img == nullptr);
    bool fq_ro_dtest    = (eff_dtest && dep_img != nullptr && !eff_dwrite && !pipe->fs_writes_depth && fq_ro_stest_ok);
    bool fq_1tri_depth  = (!kNoFqDepthWrite && total_tris == 1u && dep_img != nullptr && !eff_db_en && fq_ro_stest_ok);
    static const bool kOptV13QuadOcc = (!sm_config().no_opt_v13);
    bool fused_quad_elig = (!is_indirect && !use_emit && !poly_non_fill && (kOptV13QuadOcc || !occ_active) && !do_xfb &&
                            topo_code <= 2u && total_tris <= 2u &&
                            !eff_no_fs && pipe->fs_comp_pipe != nullptr && !pipe->is_null_fs_stencil &&
                            (fq_no_depth || fq_ro_dtest || fq_1tri_depth));
    bool blend_peel_elig = (any_blend && !fused_quad_elig && !direct_2d &&
                            !poly_non_fill && !use_late_z && !occ_active && !eff_no_fs && pipe->fs_comp_pipe != nullptr &&
                            !pipe->is_null_fs_stencil && (is_indirect || use_emit || total_tris > 2u));
    static const bool kSinglePassPeelDraw = (!sm_config().no_sp_peel);
    static const bool kBatchBlendPeel     = (!sm_config().no_batch_blend);
    const uint64_t init_vis_cap_px = S_init.vis_cap_px ? S_init.vis_cap_px : ((uint64_t)S_init.cur_w * (uint64_t)S_init.cur_h);
    const uint32_t max_bpeels_cur = sm_clamp_kdp_to_vis(sm_blend_peel_layers(eff_dtest && dep_img != nullptr), W, H, init_vis_cap_px);
    const bool sp_bpeel_elig = blend_peel_elig && kSinglePassPeelDraw && max_bpeels_cur >= 2u &&
                               ((uint64_t)max_bpeels_cur * (uint64_t)W * (uint64_t)H <= init_vis_cap_px);
    bool batchable_blend_elig = (kBatchBlendPeel && sp_bpeel_elig && !use_emit && !pipe->logic_op_enable &&
                                 stencil_batch_ok && !needs_stencil_dfail && !do_xfb && !eff_rast_discard &&
                                 !pipe->fs_writes_depth && !scb->cond_render_active &&
                                 (is_indirect || total_tris < max_batch_tris) && dyn_off_fit && !has_push_desc);

    // Correctness-First Dual-Pipeline Dispatch (Reference Path vs Optimized Path)
    SmDrawDispatchInput disp_in{};
    disp_in.fs_sem              = pipe->fs_sem;
    disp_in.has_fs              = !eff_no_fs;
    disp_in.any_blend           = any_blend;
    disp_in.logic_op_enable     = pipe->logic_op_enable;
    disp_in.stencil_batch_ok    = stencil_batch_ok;
    disp_in.needs_stencil_dfail = needs_stencil_dfail;
    disp_in.depth_ordered_op    = depth_ordered_op;
    disp_in.equal_prepass_op    = equal_prepass_op;
    disp_in.batchable_blend     = batchable_blend_elig;
    disp_in.use_late_z          = use_late_z;
    disp_in.use_emit            = use_emit;
    disp_in.poly_non_fill       = poly_non_fill;
    disp_in.do_xfb              = do_xfb;
    disp_in.rast_discard        = eff_rast_discard;
    disp_in.occ_active          = occ_active;
    disp_in.cond_render_active  = scb->cond_render_active;
    disp_in.is_indirect         = is_indirect;
    disp_in.has_push_desc       = has_push_desc;
    disp_in.dyn_off_fit         = dyn_off_fit;
    disp_in.topo_code           = topo_code;
    disp_in.total_tris          = total_tris;
    disp_in.max_batch_tris      = max_batch_tris;

    static const bool kOptV11MsaaFast = (!sm_config().no_opt_v11);
    const SmRasterPathMode rmode = (!kOptV11MsaaFast && pass_msaa > 1u) ? SmRasterPathMode::REFERENCE : sm_get_raster_path_mode();
    const SmDispatchDecision disp = sm_evaluate_draw_dispatch_fast(disp_in, rmode);
    static const bool kDebugDispatch = (sm_config().debug_dispatch);
    if (g_sm_prof_en || kDebugDispatch) {
        if (disp.use_reference_path) {
            g_sm_prof.dispatch_reference.fetch_add(1, std::memory_order_relaxed);
            switch (disp.reason) {
                case SmDispatchFallbackReason::FORCED_REFERENCE:      g_sm_prof.fb_forced_ref.fetch_add(1, std::memory_order_relaxed); break;
                case SmDispatchFallbackReason::FRAGMENT_SIDE_EFFECTS: g_sm_prof.fb_side_effects.fetch_add(1, std::memory_order_relaxed); break;
                case SmDispatchFallbackReason::FRAGMENT_INTERLOCK:    g_sm_prof.fb_interlock.fetch_add(1, std::memory_order_relaxed); break;
                case SmDispatchFallbackReason::ALPHA_BLENDING:        g_sm_prof.fb_blend.fetch_add(1, std::memory_order_relaxed); break;
                case SmDispatchFallbackReason::COMPLEX_STENCIL:       g_sm_prof.fb_stencil.fetch_add(1, std::memory_order_relaxed); break;
                case SmDispatchFallbackReason::FRAG_DEPTH_WRITE:      g_sm_prof.fb_frag_depth.fetch_add(1, std::memory_order_relaxed); break;
                default:                                              g_sm_prof.fb_other.fetch_add(1, std::memory_order_relaxed); break;
            }
        } else {
            scb->prof_disp_opt++;
        }
    }

    if (!disp.allow_hiz_cull || pass_msaa > 1u || eff_drect_en || wave_a2_m4) { can_use_hiz = false; use_prebin_hiz = false; }
    bool can_batch      = disp.allow_mega_batch && !use_prim_bin && !wave_a1_no_fast;
    bool fused_quad     = disp.allow_fused_quad && fused_quad_elig && !can_batch && !wave_a1_no_fast;
    static const bool kNoVsFsQuadFuse = (sm_config().no_vsfs_quad);
    static const bool kNoVsQuadFuse = (sm_config().no_vs_quad_fuse);
    static const bool kNoQuadInline = (sm_config().no_quad_inline);
    bool vs_quad_elig = (!kNoVsQuadFuse && fused_quad && !occ_active && !use_emit && instance_count == 1u &&
                         vert_or_idx_count <= 6u && !pipe->vs_writes_clip_dist && !pipe->vs_writes_cull_dist &&
                         !eff_dbias_active && !wave_a1_no_fast && !(topo_code == 2u && eff_prim_restart) &&
                         (pipe->depth_clip || fq_no_depth || (vp.minDepth == 0.0f && vp.maxDepth == 1.0f)));
    bool vsfs_quad_elig = (!kNoVsFsQuadFuse && vs_quad_elig && !indexed && !pipe->vs_writes_point_size &&
                           !pipe->fs_sem.has_side_effects());
    VkPipeline vsfs_pipe = vsfs_quad_elig ? sm_get_vsfs_quad_pipe(dev, pipe) : VK_NULL_HANDLE;
    uint64_t vsfs_vb_bda[2] = {0ULL, 0ULL};
    uint32_t vsfs_vb_stride[2] = {0u, 0u};
    uint32_t vsfs_vb_sub[2] = {0u, 0u};
    uint32_t vsfs_inst_mask = 0u;
    if (vsfs_pipe != VK_NULL_HANDLE) {
        bool vb_ok = true;
        for (uint8_t k = 0u; k < pipe->vsfs_vb_count; ++k) {
            uint32_t b = pipe->vsfs_vb_binds[k];
            if (b >= SM_MAX_VTX_BINDINGS || !scb->vtx_bufs[b] || scb->vtx_bufs[b]->bda_addr == 0ULL) { vb_ok = false; break; }
            uint32_t st = ((dmask & (1u << 12u)) && scb->has_dyn_vtx_stride[b]) ? scb->dyn_vtx_strides[b] : pipe->vtx_binding_strides[b];
            bool is_inst = ((pipe->vtx_inst_rate_mask & (1u << b)) != 0u);
            if (is_inst) vsfs_inst_mask |= (1u << k);
            uint64_t elem_max = is_inst ? (uint64_t)first_instance : (uint64_t)(first_vert_or_idx + total_verts - 1u);
            uint64_t base_addr = scb->vtx_bufs[b]->bda_addr + scb->vtx_offsets[b];
            uint64_t pad = ((base_addr & 3ULL) != 0ULL || (st & 3u) != 0u) ? 4ULL : 0ULL;
            uint64_t need_bytes = scb->vtx_offsets[b] + elem_max * (uint64_t)st + (uint64_t)pipe->vsfs_vb_min_elem_bytes[k] + pad;
            if (need_bytes > scb->vtx_bufs[b]->size) { vb_ok = false; break; }
            vsfs_vb_bda[k]    = base_addr & ~3ULL;
            vsfs_vb_sub[k]    = (uint32_t)(base_addr & 3ULL);
            vsfs_vb_stride[k] = st;
        }
        if (!vb_ok) vsfs_pipe = VK_NULL_HANDLE;
    }
    bool vsfs_quad_fused = (vsfs_pipe != VK_NULL_HANDLE);
    VkPipeline vs_qf_pipe = (!vsfs_quad_fused && vs_quad_elig) ? sm_get_vs_quad_fuse_pipe(dev, pipe) : VK_NULL_HANDLE;
    bool vs_quad_fused = (vs_qf_pipe != VK_NULL_HANDLE);
    bool fused_quad_inline = (!vsfs_quad_fused && !vs_quad_fused && !kNoQuadInline && fused_quad && !occ_active && !use_emit && instance_count == 1u &&
                              vert_or_idx_count <= 6u && !pipe->vs_writes_clip_dist && !pipe->vs_writes_cull_dist &&
                              !eff_dbias_active && !(topo_code == 2u && eff_prim_restart) &&
                              ((uint64_t)W * (uint64_t)H <= 16384ULL) &&
                              (pipe->depth_clip || fq_no_depth || (vp.minDepth == 0.0f && vp.maxDepth == 1.0f)));
    uint32_t q_rej_mask = 0u;
    if (fused_quad && !vsfs_quad_fused) {
        if (pipe->vs_writes_clip_dist || pipe->vs_writes_cull_dist) q_rej_mask |= 1u;
        if (eff_dbias_active) q_rej_mask |= 2u;
        if (!pipe->depth_clip && !fq_no_depth) q_rej_mask |= 4u;
        if (indexed) q_rej_mask |= 8u;
        if (pipe->vs_writes_point_size || pipe->fs_sem.has_side_effects()) q_rej_mask |= 16u;
        if (vsfs_quad_elig && vsfs_pipe == VK_NULL_HANDLE) q_rej_mask |= 32u;
        if (!vs_quad_elig && q_rej_mask == 0u) q_rej_mask |= 64u;
    }
    // Exact back-to-front GPU blending peeling for multi-tri alpha-blended draws (including GS emitted draws; disabled when FS has side effects!).
    if (wave_a2_m4) direct_2d = false;
    bool blend_peel     = disp.allow_blend_peel && !wave_a2_m4 &&
                          (any_blend && !fused_quad && !direct_2d &&
                           !poly_non_fill && !use_late_z && !occ_active && !eff_no_fs && pipe->fs_comp_pipe != nullptr &&
                           !pipe->is_null_fs_stencil && (is_indirect || use_emit || total_tris > 2u));
    // Exact multi-triangle Tile-SRAM Mode 4 for DepthReplacing (gl_FragDepth) shaders with Late-Z depth testing AND Wave A2 features!
    static const bool kNoFusedDepth = (sm_config().no_fused_depth);
    bool want_fused_depth_m4 = (wave_a2_m4 && dev->has_bda && !eff_no_fs && pipe->fs_comp_pipe != VK_NULL_HANDLE && !pipe->is_null_fs_stencil) ||
                               (!kNoFusedDepth && dev->has_bda && use_late_z && !fused_quad && !direct_2d &&
                                !poly_non_fill && !eff_stest && !eff_no_fs && !blend_peel &&
                                pipe->fs_comp_pipe != VK_NULL_HANDLE && pipe->fs_fused_depth_ok &&
                                !pipe->is_null_fs_stencil);
    const bool use_sp_bpeel = blend_peel && disp.allow_sp_bpeel && kSinglePassPeelDraw &&
                              ((uint64_t)max_bpeels_cur * (uint64_t)W * (uint64_t)H <= init_vis_cap_px);
    const bool stipple_peel = (eff_line_stipple_en && !blend_peel && !want_fused_depth_m4 && !fused_quad && !direct_2d && !use_late_z &&
                               !occ_active && !eff_no_fs && pipe->fs_comp_pipe != nullptr && !pipe->is_null_fs_stencil &&
                               ((uint64_t)3u * (uint64_t)W * (uint64_t)H <= init_vis_cap_px));
    bool batchable_blend = can_batch && batchable_blend_elig;
    bool small_tri_coop = disp.allow_small_tri_coop && !wave_a1_no_fast && !eff_dbias_float &&
                          (!is_indirect && !use_emit && !poly_non_fill && !do_xfb && !fused_quad && !blend_peel && !want_fused_depth_m4 && !pipe->fs_has_discard && topo_code <= 2u && total_tris <= 24u);
    static const bool kNoFineStencil = (sm_config().no_fine_stencil);
    const bool ref_mode_forced = (rmode == SmRasterPathMode::REFERENCE);
    // Exact order-independence check for 1-pass inline stencil-only rasterization (supports Carmack's Reverse & bitplane marking 100% exactly!)
    auto stn_ops_commute = [&]() -> bool {
        if (!is_indirect && total_tris <= 1u) return true;
        uint32_t grp = 0u; // 1=wrap(INCR_WRAP/DECR_WRAP), 2=invert, 3=const(ZERO/REPLACE same ref)
        uint32_t const_val = 0xFFFFFFFFu, const_wm = 0xFFFFFFFFu;
        auto chk_face = [&](const VkStencilOpState& s) -> bool {
            uint32_t wm = s.writeMask & 0xFFu;
            if (wm == 0u) return true;
            bool cmp_indep = (s.compareOp == VK_COMPARE_OP_ALWAYS || s.compareOp == VK_COMPARE_OP_NEVER ||
                              ((wm & (s.compareMask & 0xFFu)) == 0u));
            if (!cmp_indep) return false;
            VkStencilOp ops[3] = { s.failOp, s.passOp, s.depthFailOp };
            for (int k = 0; k < 3; ++k) {
                VkStencilOp op = ops[k];
                if (op == VK_STENCIL_OP_KEEP) continue;
                if (op == VK_STENCIL_OP_INCREMENT_AND_WRAP || op == VK_STENCIL_OP_DECREMENT_AND_WRAP) {
                    if (grp != 0u && grp != 1u) return false;
                    if (const_wm != 0xFFFFFFFFu && const_wm != wm) return false;
                    grp = 1u; const_wm = wm;
                } else if (op == VK_STENCIL_OP_INVERT) {
                    if (grp != 0u && grp != 2u) return false;
                    grp = 2u;
                } else if (op == VK_STENCIL_OP_ZERO || op == VK_STENCIL_OP_REPLACE) {
                    uint32_t v = (op == VK_STENCIL_OP_ZERO) ? 0u : (s.reference & 0xFFu);
                    if (grp != 0u && grp != 3u) return false;
                    if (const_val != 0xFFFFFFFFu && (const_val != v || const_wm != wm)) return false;
                    grp = 3u; const_val = v; const_wm = wm;
                } else {
                    return false; // INCR_SAT / DECR_SAT are non-commutative across interleaved ++/--!
                }
            }
            return true;
        };
        if (!(eff_cull & VK_CULL_MODE_FRONT_BIT) && !chk_face(eff_sf)) return false;
        if (!(eff_cull & VK_CULL_MODE_BACK_BIT)  && !chk_face(eff_sb)) return false;
        return true;
    };
    // Exact unconditional-overwrite check: compareOp==ALWAYS + passOp/depthFailOp in {ZERO, REPLACE}
    // -> every covering tri overwrites writeMask independently of prior stencil, so ONLY the last covering tri (max tid) wins!
    auto stn_ow_last_ok = [&]() -> bool {
        uint32_t wm_common = 0xFFFFFFFFu;
        bool any_active = false;
        auto chk_ow = [&](const VkStencilOpState& s) -> bool {
            uint32_t wm = s.writeMask & 0xFFu;
            if (wm == 0u) return true;
            if (s.compareOp != VK_COMPARE_OP_ALWAYS) return false;
            auto is_ow = [](VkStencilOp op) { return op == VK_STENCIL_OP_ZERO || op == VK_STENCIL_OP_REPLACE; };
            if (!is_ow(s.passOp)) return false;
            if (eff_dtest && dep_img != nullptr && !is_ow(s.depthFailOp)) return false;
            if (wm_common != 0xFFFFFFFFu && wm_common != wm) return false;
            wm_common = wm;
            any_active = true;
            return true;
        };
        if (!(eff_cull & VK_CULL_MODE_FRONT_BIT) && !chk_ow(eff_sf)) return false;
        if (!(eff_cull & VK_CULL_MODE_BACK_BIT)  && !chk_ow(eff_sb)) return false;
        return any_active;
    };
    const bool stn_comm = eff_stest ? stn_ops_commute() : true;
    const bool stn_ow_last = (eff_stest && !stn_comm) ? stn_ow_last_ok() : false;
    const bool stencil_only_fine = (!kNoFineStencil && !ref_mode_forced && !can_batch &&
                                    !any_col_rt && !eff_dwrite && eff_stest &&
                                    dep_img != nullptr && dep_img->stencil_buf != VK_NULL_HANDLE &&
                                    !pipe->fs_has_discard_or_depth && !pipe->fs_sem.writes_sample_mask &&
                                    !pipe->fs_sem.has_side_effects() && !occ_active && !use_late_z &&
                                    !blend_peel && !stipple_peel && !fused_quad && (stn_comm || stn_ow_last));
    const bool early_stn = (!kNoFineStencil && !ref_mode_forced && !stencil_only_fine && !eff_no_fs &&
                            !pipe->fs_sem.has_side_effects() &&
                            eff_stest && !eff_dwrite && dep_img != nullptr && dep_img->stencil_buf != VK_NULL_HANDLE &&
                            !use_late_z && !fused_quad && !stipple_peel && (!blend_peel || use_sp_bpeel) &&
                            eff_sf.failOp == VK_STENCIL_OP_KEEP && eff_sb.failOp == VK_STENCIL_OP_KEEP &&
                            eff_sf.depthFailOp == VK_STENCIL_OP_KEEP && eff_sb.depthFailOp == VK_STENCIL_OP_KEEP);
    const bool can_compact_stn = early_stn && !direct_2d && !occ_active &&
                                 ((uint64_t)2u * (uint64_t)tx * (uint64_t)ty <= (uint64_t)S_init.cap_active_tiles);
    const uint32_t stn_fc_packed = eff_stest ? sm_pack_stencil_cfg(eff_sf) : 0u;
    const uint32_t stn_bc_packed = eff_stest ? sm_pack_stencil_cfg(eff_sb) : 0u;
    const uint32_t stn_rf_packed = eff_stest ? ((eff_sf.reference & 0xFFu) | ((eff_sb.reference & 0xFFu) << 8u)) : 0u;
    auto stn_can_write = [](const VkStencilOpState& s) {
        return (s.writeMask & 0xFFu) != 0u &&
               (s.failOp != VK_STENCIL_OP_KEEP || s.passOp != VK_STENCIL_OP_KEEP || s.depthFailOp != VK_STENCIL_OP_KEEP);
    };
    // Opt 15.2 + Opt 20.2: Multi-Query Direct Occlusion-Count Batcher (peel_mode==7, 100% Vulkan-spec exact, 0 vis_px, 0 FS!)
    // Includes fullscreen quads: persistent 78-CTA s_cta_occ reduction cuts 28,800 contended atomics -> 78 (3.58ms -> ~0.04ms)!
    static const bool kNoOccBatch = (sm_config().no_occ_batch);
    const bool occ_stn_ro = !eff_stest || (!stn_can_write(eff_sf) && !stn_can_write(eff_sb));
    bool occ_direct_ok = (!kNoOccBatch && !ref_mode_forced && occ_active && !wave_a1_no_fast && !eff_dbias_float &&
                          pass_msaa == 1u && !any_col_rt && !eff_dwrite &&
                          !pipe->fs_has_discard_or_depth && !pipe->fs_sem.has_side_effects() &&
                          !pipe->fs_sem.writes_sample_mask && occ_stn_ro &&
                          topo_code <= 2u && !use_emit && !use_prim_bin && !poly_non_fill &&
                          !do_xfb && !eff_rast_discard && !scb->cond_render_active &&
                          !has_push_desc && dyn_off_fit &&
                          (!eff_stest || (dep_img != nullptr && dep_img->stencil_buf != VK_NULL_HANDLE)) &&
                          (is_indirect || total_tris < 131072u));
    static const bool kNoLightCoalesce = (sm_config().no_light_coalesce);
    static const bool kNoDpxBinL       = (sm_config().hopper_no_dpx_bin);
    static const bool kNoFipL          = (sm_config().hopper_no_fused_ip);
    const uint32_t kLightMaxPairsEnv = sm_config().light_max_pairs;
    const uint64_t l_vis_cap_px = S_init.vis_cap_px ? S_init.vis_cap_px : ((uint64_t)S_init.cur_w * (uint64_t)S_init.cur_h);
    const uint32_t l_kmax = (W > 0u && H > 0u) ? std::min<uint32_t>(63u, (uint32_t)(l_vis_cap_px / ((uint64_t)W * (uint64_t)H))) : 0u;
    const uint32_t l_max_pairs = (kLightMaxPairsEnv > 0u) ? std::min(kLightMaxPairsEnv, l_kmax) : l_kmax;
    const uint32_t l_cur_hits = std::max(1u, instance_count) * ((eff_cull == VK_CULL_MODE_NONE) ? 2u : 1u);
    const bool light_pre_ok = (!kNoLightCoalesce && !kNoDpxBinL && !kNoFipL && !ref_mode_forced &&
                               pass_msaa == 1u && !is_indirect && eff_stest && disp.allow_persistent_ws &&
                               pipe->layout->sm_set_index <= 8u);
    bool light_sets_fit = light_pre_ok;
    if (light_sets_fit) {
        for (uint32_t s = 0; s < pipe->layout->sm_set_index; ++s) {
            if ((scb->gfx_set_mask & (1u << s)) && scb->gfx_dyn_counts[s] > 8u) { light_sets_fit = false; break; }
        }
    }
    const bool can_light_coalesce = (!kNoLightCoalesce && !kNoDpxBinL && !kNoFipL && !ref_mode_forced && !wave_a1_no_fast && !eff_dbias_float &&
                                     pass_msaa == 1u &&
                                     disp.allow_persistent_ws && light_sets_fit &&
                                     dev->hopper.ready && dev->hopper.use_dpx_fine &&
                                     dev->hopper.fn_def_light != VK_NULL_HANDLE &&
                                     dev->hopper.fn_dpx_bin != VK_NULL_HANDLE &&
                                     dev->hopper.fn_fused_ip != VK_NULL_HANDLE &&
                                     l_kmax >= 2u && l_cur_hits <= l_max_pairs && !is_indirect && !use_emit && !use_prim_bin &&
                                     !use_gs && !use_tess && !do_xfb && !occ_active && !scb->cond_render_active &&
                                     !eff_rast_discard && !eff_db_en && !eff_dwrite && eff_stest && !poly_non_fill &&
                                     !has_push_desc &&
                                     topo_code <= 2u && total_tris > 0u && total_tris <= 1024u &&
                                     !pipe->vs_writes_clip_dist && !pipe->vs_writes_cull_dist && !pipe->vs_writes_point_size &&
                                     !pipe->logic_op_enable && !pipe->fs_sem.writes_sample_mask && !pipe->fs_sem.has_side_effects() &&
                                     !pipe->fs_writes_depth &&
                                     dep_img != nullptr && dep_img->has_stencil && dep_img->stencil_bda != 0ULL &&
                                     (!dep_img->linear_aliased || dep_img->row_stride_px == W) &&
                                     (!eff_dtest || dep_img->attach_bda != 0ULL) &&
                                     ((uint64_t)2u * (uint64_t)tx * (uint64_t)ty <= (uint64_t)S_init.cap_active_tiles));
    bool is_light_mark = (can_light_coalesce && !any_col_rt &&
                          !pipe->fs_has_discard_or_depth &&
                          (stn_comm || stn_ow_last) &&
                          (stn_can_write(eff_sf) || stn_can_write(eff_sb)));
    bool is_light_shade_cand = (can_light_coalesce && scb->light_batch.active && scb->light_batch.has_pending_mark &&
                                any_col_rt && any_blend && !eff_no_fs && pipe->fs_comp_pipe != VK_NULL_HANDLE &&
                                !stn_can_write(eff_sf) && !stn_can_write(eff_sb) &&
                                scb->light_batch.W == W && scb->light_batch.H == H &&
                                scb->light_batch.dep_img == dep_img);
    // Fail-closed bindless material packing: if ANY bound resource cannot be represented in bindless tables
    // (table full, unsupported view type, or VS 16-bit TBUF overflow), force single-draw direct-descriptor fallback!
    SmBindlessMatEntry cur_mat_entry;
    bool has_cur_mat_entry = false;
    bool force_nobind = false;
    const bool need_cur_mat = (!vsfs_quad_fused && (pipe->fs_bindless_ok || pipe->vs_bindless_ok));
    if (need_cur_mat) {
        SmCpuScope _cs_dm(g_sm_cpu_prof.draw_mat_ns);
        has_cur_mat_entry = sm_pack_bindless_mat_entry(dev, scb, pipe, cur_mat_entry);
        if (!has_cur_mat_entry) {
            force_nobind = true;
            can_batch = false;
            occ_direct_ok = false;
            batchable_blend = false;
            is_light_mark = false;
            is_light_shade_cand = false;
            fused_quad = false;
            vs_quad_fused = false;
            fused_quad_inline = false;
            want_fused_depth_m4 = false;
            sm_ensure_nobind_pipes(dev, pipe);
        }
    }
    const bool use_fs_nobind = (force_nobind && pipe->fs_bindless_ok && pipe->fs_nobind_pipe != VK_NULL_HANDLE);
    const bool use_vs_nobind = (force_nobind && pipe->vs_bindless_ok && pipe->vs_nobind_pipe != VK_NULL_HANDLE);
    if (!can_batch && !occ_direct_ok && !(is_light_mark || is_light_shade_cand)) {
        if (g_sm_diag_en) {
            if (scb->batch.active || scb->occ_batch.active || !scb->rp_buckets.empty() || !scb->blend_mats.empty()) g_sm_prof.brk_ext.fetch_add(1, std::memory_order_relaxed);
            if (any_blend) g_sm_prof.nb_blend.fetch_add(1, std::memory_order_relaxed);
            else if (!(depth_ordered_op || equal_prepass_op)) g_sm_prof.nb_dtest.fetch_add(1, std::memory_order_relaxed);
            else if (has_push_desc) g_sm_prof.nb_pushdesc.fetch_add(1, std::memory_order_relaxed);
            else g_sm_prof.nb_other.fetch_add(1, std::memory_order_relaxed);
        }
        sm_flush_draw_batch(scb, false);
    } else if ((is_light_mark || is_light_shade_cand) &&
               (scb->batch.active || scb->occ_batch.active || !scb->rp_buckets.empty() || !scb->blend_mats.empty())) {
        sm_flush_draw_batch(scb, false);
    } else if (occ_direct_ok && (scb->batch.active || !scb->rp_buckets.empty() || !scb->blend_mats.empty() || scb->light_batch.active)) {
        sm_flush_draw_batch(scb, false);
    }
    // v2.0 Pillar B: Exact GFX descriptor-set RAW check (only for non-batched draws; batched draws check once at flush!)
    if (!can_batch && !scb->wave_rt_jobs.empty() && !scb->wave_gfx_sets_clean) {
        sm_wave_flush_for_ds(scb, scb->gfx_set_mask, scb->gfx_sets, scb->gfx_push_descs, false);
        scb->wave_gfx_sets_clean = true;
    }
    if (occ_direct_ok && dep_img && !scb->wave_rt_jobs.empty()) {
        sm_wave_flush_if_img(scb, dep_img);
    }
    static const bool kEnableRpReorderPre = (!sm_config().no_rp_reorder);
    const bool pers_mega_pre = disp.allow_persistent_ws && ((sm_get_pers_mask(dev) & 0x01u) != 0u);
    const bool stn_writes_pre = eff_stest && dep_img && dep_img->has_stencil && (stn_can_write(eff_sf) || stn_can_write(eff_sb));
    const bool stn_reorder_ok_pre = !eff_stest || !stn_writes_pre ||
                                    (stencil_batch_ok && eff_sf.compareOp == VK_COMPARE_OP_ALWAYS && eff_sb.compareOp == VK_COMPARE_OP_ALWAYS);
    const bool reorder_ok_pre = can_batch && pass_msaa == 1u && kEnableRpReorderPre && pers_mega_pre && !batchable_blend && stn_reorder_ok_pre &&
                                ((eff_dwrite && depth_ordered_op) || equal_prepass_op);
    uint64_t pkey_pre = 1469598103934665603ULL;
    if (reorder_ok_pre) {
        auto pmix = [&](uint64_t v) { pkey_pre ^= v; pkey_pre *= 1099511628211ULL; };
        pmix(((uint64_t)W << 32) | H);
        pmix((uint64_t)(uintptr_t)dep_img);
        pmix(num_col);
        for (uint32_t r = 0; r < num_col; ++r) pmix((uint64_t)(uintptr_t)col_imgs[r]);
        pmix(((uint64_t)eff_dwrite << 1) | ((uint64_t)eff_dop << 2) | ((uint64_t)eff_stest << 6) |
             ((uint64_t)can_use_hiz << 7) | ((uint64_t)eff_db_en << 8) | ((uint64_t)(pass_msaa > 1u) << 9));
        if (eff_db_en) {
            uint32_t mb0 = 0, mb1 = 0; memcpy(&mb0, &eff_min_db, 4); memcpy(&mb1, &eff_max_db, 4);
            pmix(((uint64_t)mb0 << 32) | mb1);
        }
        if (scb->batch.active || !scb->blend_mats.empty()) sm_flush_draw_batch(scb, false);
        if (!scb->rp_buckets.empty() && (!scb->rp_pool_reorderable || scb->rp_pool_key != pkey_pre ||
                                         scb->rp_pool_draws >= 16384u || scb->rp_buckets.size() >= 256u)) {
            sm_flush_draw_batch(scb, false);
        }
    }
    const bool wave_on = sm_wave_cwd_enabled(dev, scb);
    if (wave_on) {
        if (reorder_ok_pre && !use_emit && !do_xfb && !scb->cond_render_active) {
            if (scb->force_new_mdi_bucket) {
                rslot = sm_wave_alloc_slot(scb, sm_wave_rp_exclude_mask(scb));
                if (rslot == 0u && !scb->rp_buckets.empty()) {
                    sm_flush_draw_batch(scb, false);
                    rslot = sm_wave_alloc_slot(scb, sm_wave_rp_exclude_mask(scb));
                }
                if (rslot != 0u) scb->wave_rp_mdi_slot_mask |= (1u << rslot);
            } else {
                const bool is_disc_draw = (!eff_no_fs && pipe->fs_has_discard);
                if (is_disc_draw) {
                    bool need_disc_roll = (scb->wave_rp_slot_disc != 0u) &&
                                          (scb->wave_rp_disc_draws >= SM_MEGA_MAX_DRAWS || scb->wave_rp_disc_mats >= SM_NANITE_MAX_MATS);
                    if (need_disc_roll) {
                        scb->wave_rp_mdi_slot_mask |= (1u << scb->wave_rp_slot_disc);
                        uint32_t ns = sm_wave_alloc_slot(scb, sm_wave_rp_exclude_mask(scb));
                        if (ns == 0u && !scb->rp_buckets.empty()) {
                            sm_flush_draw_batch(scb, false);
                            ns = sm_wave_alloc_slot(scb, sm_wave_rp_exclude_mask(scb));
                        }
                        if (ns != 0u) {
                            scb->wave_rp_slot_disc = ns;
                            scb->wave_rp_disc_draws = 0u;
                            scb->wave_rp_disc_mats = 0u;
                        }
                    }
                    if (scb->wave_rp_slot_disc == 0u)
                        scb->wave_rp_slot_disc = sm_wave_alloc_slot(scb, sm_wave_rp_exclude_mask(scb));
                    rslot = scb->wave_rp_slot_disc;
                } else {
                    // Opt 15.0a: Count ALL opaque draws (depth-only AND color-opaque) so >2048-draw color MegaBatches roll slots cleanly!
                    bool need_op_roll = (scb->wave_rp_slot_op != 0u) &&
                                        (scb->wave_rp_op_dep_draws >= SM_MEGA_MAX_DRAWS || scb->wave_rp_op_col_mats >= SM_NANITE_MAX_MATS);
                    if (need_op_roll) {
                        scb->wave_rp_mdi_slot_mask |= (1u << scb->wave_rp_slot_op);
                        uint32_t ns = sm_wave_alloc_slot(scb, sm_wave_rp_exclude_mask(scb));
                        if (ns == 0u && !scb->rp_buckets.empty()) {
                            sm_flush_draw_batch(scb, false);
                            ns = sm_wave_alloc_slot(scb, sm_wave_rp_exclude_mask(scb));
                        }
                        if (ns != 0u) {
                            scb->wave_rp_slot_op = ns;
                            scb->wave_rp_op_dep_draws = 0u;
                            scb->wave_rp_op_col_mats = 0u;
                        }
                    }
                    if (scb->wave_rp_slot_op == 0u)
                        scb->wave_rp_slot_op = sm_wave_alloc_slot(scb, sm_wave_rp_exclude_mask(scb));
                    rslot = scb->wave_rp_slot_op;
                }
            }
        } else {
            rslot = 0u;
        }
    }
    if (is_light_mark || is_light_shade_cand || occ_direct_ok) rslot = 0u;
    uint32_t req_v = is_indirect ? 4000000u : (total_verts + 900000u);
    uint32_t req_t = is_indirect ? 1800000u : (total_tris * (use_prim_bin ? (poly_non_fill ? 6u : 2u) : 1u) + 390000u);
    {
        auto& S_pre = dev->rast.slot(rslot);
        bool grow_vis  = (S_pre.vis_buf != VK_NULL_HANDLE && (W > S_pre.cur_w || H > S_pre.cur_h));
        bool grow_geom = (S_pre.clip_vert_buf != VK_NULL_HANDLE && (req_v > S_pre.cap_verts || req_t > S_pre.cap_tris));
        if (grow_vis || grow_geom) {
            if (scb->batch.active || scb->occ_batch.active || !scb->rp_buckets.empty() || !scb->blend_mats.empty() || scb->light_batch.active)
                sm_flush_draw_batch(scb, false);
            if ((scb->wave_busy_slot_mask & (1u << rslot)) != 0u)
                sm_wave_flush_all(scb, 3u);
            if (wave_on && reorder_ok_pre && !use_emit && !do_xfb && !scb->cond_render_active) {
                if (scb->force_new_mdi_bucket) {
                    if (rslot != 0u) scb->wave_rp_mdi_slot_mask |= (1u << rslot);
                } else if (!eff_no_fs && pipe->fs_has_discard) {
                    scb->wave_rp_slot_disc = rslot;
                } else {
                    scb->wave_rp_slot_op   = rslot;
                }
            }
        }
    }
    if (rslot != 0u) sm_ensure_slot_vis_ready(scb, W, H, rslot);
    auto& S = dev->rast.slot(rslot);
    if (req_v > S.cap_verts || req_t > S.cap_tris || S.clip_vert_buf == VK_NULL_HANDLE) {
        sm_ensure_geom_capacity(dev, req_v, req_t, rslot);
        scb->last_vs_ds = VK_NULL_HANDLE;
    }
    const uint32_t cap_tiles = S.tiles_x * S.tiles_y;
    if (!can_batch && !(is_light_mark || is_light_shade_cand) && !scb->wave_rt_jobs.empty()) {
        sm_wave_flush_if_rt_overlap(scb, dep_img, col_imgs,
                                    (int16_t)(std::max(0, sc_x0) >> 4), (int16_t)(std::max(0, sc_y0) >> 4),
                                    (int16_t)((sc_x1 + 15) >> 4), (int16_t)((sc_y1 + 15) >> 4));
    }
    if (g_sm_prof_en) {
        scb->prof_draws_total++;
        if (fused_quad || small_tri_coop) scb->prof_draws_small++;
        if (is_indirect)         scb->prof_draws_ind++;
        if (!pipe->fs_comp_pipe) scb->prof_draws_dep++;
        if (can_batch)           scb->prof_draws_batch++;
    }
    VkBuffer hiz_buf = can_use_hiz ? dep_img->hiz_buf : dev->rast.dummy_buf;
    if (eff_stest && dep_img && dep_img->has_stencil && (stn_can_write(eff_sf) || stn_can_write(eff_sb))) {
        dep_img->stencil_dirty = true;
        scb->pass_wrote_stn = true;
    }

    SM_XRAY("  Draw(v=%u inst=%u idx=%d ind=%d gs=%d fs=%d dt=%d dw=%d st=%d bl0=%d wm0=0x%x)",
            vert_or_idx_count, instance_count, (int)indexed, (int)is_indirect, (int)use_gs,
            pipe->fs_comp_pipe ? 1 : 0, (int)eff_dtest, (int)eff_dwrite, (int)eff_stest,
            (int)pipe->blend_enable[0], pipe->color_write_mask[0]);
    if (eff_stest && !can_batch && !stencil_only_fine) {
        SM_XRAY("    [STN-DIAG] any_col=%d wm=[0x%x,0x%x] comm=%d smask=%d fse=%d fsd=%d cull=%u sf=(op=%u,%u,%u,%u cm=0x%x wm=0x%x r=%u) sb=(op=%u,%u,%u,%u cm=0x%x wm=0x%x r=%u)",
                (int)any_col_rt, pipe->color_write_mask[0], pipe->color_write_mask[1], (int)stn_ops_commute(),
                (int)pipe->fs_sem.writes_sample_mask, (int)pipe->fs_sem.has_side_effects(), (int)pipe->fs_has_discard_or_depth,
                (unsigned)eff_cull,
                (unsigned)eff_sf.compareOp, (unsigned)eff_sf.failOp, (unsigned)eff_sf.passOp, (unsigned)eff_sf.depthFailOp,
                eff_sf.compareMask & 0xFFu, eff_sf.writeMask & 0xFFu, eff_sf.reference & 0xFFu,
                (unsigned)eff_sb.compareOp, (unsigned)eff_sb.failOp, (unsigned)eff_sb.passOp, (unsigned)eff_sb.depthFailOp,
                eff_sb.compareMask & 0xFFu, eff_sb.writeMask & 0xFFu, eff_sb.reference & 0xFFu);
    }

    // Geometry capacity already ensured above (with flush-before-grow safety); compute clip reserve bases
    uint32_t extra_v_base = (S.cap_verts > 1000000u) ? (S.cap_verts - 900000u) : (S.cap_verts * 3u / 4u);
    uint32_t extra_t_base = (S.cap_tris  > 500000u)  ? (S.cap_tris  - 390000u) : (S.cap_tris  * 3u / 4u);

    auto alloc_draw_slot = [&]() -> uint32_t {
        if (scb->draw_cursor_cur >= scb->draw_cursor_end) {
            uint32_t base = dev->rast.draw_cursor.fetch_add(64u, std::memory_order_relaxed);
            scb->draw_cursor_cur = base;
            scb->draw_cursor_end = base + 64u;
        }
        return (scb->draw_cursor_cur++) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
    };
    uint32_t slot = alloc_draw_slot();
    uint32_t fs_dyn_ubo_byte_off = 0, vs_dyn_ubo_byte_off = 0;
    VkBuffer fs_dyn_ubo_real_buf = dev->rast.dummy_buf;
    VkBuffer vs_dyn_ubo_real_buf = dev->rast.dummy_buf;
    bool need_fs_du = (pipe->fs_batched_dyn_ubo_ok && pipe->fs_dyn_ubo_set < 16u && (scb->gfx_set_mask & (1u << pipe->fs_dyn_ubo_set)));
    bool need_vs_du = (pipe->vs_batched_dyn_ubo_ok && pipe->vs_dyn_ubo_set < 16u && (scb->gfx_set_mask & (1u << pipe->vs_dyn_ubo_set)));
    if (need_fs_du || need_vs_du) {
        // v2.0 Lock-free per-CB 2-entry MRU dynamic UBO lookup (eliminates per-draw dev->mtx contention!)
        uint64_t du_gen = dev->ds_dyn_ubo_gen.load(std::memory_order_acquire);
        if (scb->dyn_ubo_mru_gen != du_gen) {
            scb->dyn_ubo_mru_gen = du_gen;
            scb->dyn_ubo_mru_key[0] = scb->dyn_ubo_mru_key[1] = 0;
            scb->dyn_ubo_mru_buf[0] = scb->dyn_ubo_mru_buf[1] = VK_NULL_HANDLE;
            scb->dyn_ubo_mru_off[0] = scb->dyn_ubo_mru_off[1] = 0;
        }
        uint64_t fk = need_fs_du ? sm_ds_bind_key(scb->gfx_sets[pipe->fs_dyn_ubo_set], pipe->fs_dyn_ubo_binding) : 0;
        uint64_t vk = need_vs_du ? sm_ds_bind_key(scb->gfx_sets[pipe->vs_dyn_ubo_set], pipe->vs_dyn_ubo_binding) : 0;
        bool f_hit = !need_fs_du || (scb->dyn_ubo_mru_key[0] == fk && scb->dyn_ubo_mru_buf[0] != VK_NULL_HANDLE);
        bool v_hit = !need_vs_du || (scb->dyn_ubo_mru_key[1] == vk && scb->dyn_ubo_mru_buf[1] != VK_NULL_HANDLE);
        if (!f_hit || !v_hit) {
            std::lock_guard<std::mutex> lk(dev->mtx);
            if (!f_hit) {
                auto mit = dev->ds_meta_map.find(scb->gfx_sets[pipe->fs_dyn_ubo_set]);
                if (mit != dev->ds_meta_map.end() && mit->second) {
                    for (const auto& e : mit->second->dyn) {
                        if (e.binding == pipe->fs_dyn_ubo_binding && e.rec.real_buf != VK_NULL_HANDLE) {
                            auto bit = dev->live_buf_id.find(e.rec.real_buf);
                            if (bit != dev->live_buf_id.end() && bit->second == e.rec.res_id) {
                                mit->second->dyn_cached = true;
                                scb->dyn_ubo_mru_key[0] = fk;
                                scb->dyn_ubo_mru_buf[0] = e.rec.real_buf;
                                scb->dyn_ubo_mru_off[0] = e.rec.base_offset;
                                f_hit = true;
                            }
                            break;
                        }
                    }
                }
            }
            if (!v_hit) {
                auto mit = dev->ds_meta_map.find(scb->gfx_sets[pipe->vs_dyn_ubo_set]);
                if (mit != dev->ds_meta_map.end() && mit->second) {
                    for (const auto& e : mit->second->dyn) {
                        if (e.binding == pipe->vs_dyn_ubo_binding && e.rec.real_buf != VK_NULL_HANDLE) {
                            auto bit = dev->live_buf_id.find(e.rec.real_buf);
                            if (bit != dev->live_buf_id.end() && bit->second == e.rec.res_id) {
                                mit->second->dyn_cached = true;
                                scb->dyn_ubo_mru_key[1] = vk;
                                scb->dyn_ubo_mru_buf[1] = e.rec.real_buf;
                                scb->dyn_ubo_mru_off[1] = e.rec.base_offset;
                                v_hit = true;
                            }
                            break;
                        }
                    }
                }
            }
        }
        if (need_fs_du && f_hit) {
            fs_dyn_ubo_real_buf = scb->dyn_ubo_mru_buf[0];
            uint32_t dyn_off = (pipe->fs_dyn_ubo_slot < scb->gfx_dyn_counts[pipe->fs_dyn_ubo_set])
                               ? scb->gfx_dyn_offs[pipe->fs_dyn_ubo_set][pipe->fs_dyn_ubo_slot] : 0u;
            fs_dyn_ubo_byte_off = (uint32_t)scb->dyn_ubo_mru_off[0] + dyn_off;
        }
        if (need_vs_du && v_hit) {
            vs_dyn_ubo_real_buf = scb->dyn_ubo_mru_buf[1];
            uint32_t dyn_off = (pipe->vs_dyn_ubo_slot < scb->gfx_dyn_counts[pipe->vs_dyn_ubo_set])
                               ? scb->gfx_dyn_offs[pipe->vs_dyn_ubo_set][pipe->vs_dyn_ubo_slot] : 0u;
            vs_dyn_ubo_byte_off = (uint32_t)scb->dyn_ubo_mru_off[1] + dyn_off;
        }
    }
    uint32_t single_bp_slot = 0;
    if (!vsfs_quad_fused && !can_batch && (pipe->fs_batched_push_ok || pipe->fs_batched_dyn_ubo_ok || (pipe->fs_bindless_ok && !use_fs_nobind) || pipe->vs_batched_push_ok || (pipe->vs_bindless_ok && !use_vs_nobind))) {
        single_bp_slot = dev->rast.batch_meta_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
        if ((pipe->fs_batched_push_ok || pipe->vs_batched_push_ok) && scb->push_size > 0)
            memcpy((uint8_t*)dev->rast.batch_push_ptr + (size_t)single_bp_slot * 128u, scb->push_data, std::min(scb->push_size, 128u));
        if (pipe->fs_batched_dyn_ubo_ok)
            dev->rast.batch_dyn_off_ptr[single_bp_slot] = fs_dyn_ubo_byte_off;
        if (has_cur_mat_entry && pipe->vs_bindless_ok && !use_vs_nobind)
            memcpy(dev->rast.bindless_mat_ptr + single_bp_slot, &cur_mat_entry, sizeof(SmBindlessMatEntry));
        else if (has_cur_mat_entry && pipe->fs_bindless_ok && !use_fs_nobind)
            memcpy(dev->rast.bindless_mat_ptr + single_bp_slot, &cur_mat_entry, offsetof(SmBindlessMatEntry, vs_ubo_lo));
    }

    // L1-buffered VS UBO build + single contiguous memcpy into Write-Combined PCIe BAR (skipped 100% on vsfs_quad_fused!)
    auto* vs_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + slot * sizeof(SmVsParamsUBO));
    SmVsParamsUBO vs_tmp;
    if (!vsfs_quad_fused) {
    SmCpuScope _cs_du(g_sm_cpu_prof.draw_ubo_ns);
    vs_tmp.vertex_count       = total_verts;
    vs_tmp.first_vertex       = indexed ? 0 : first_vert_or_idx;
    vs_tmp.instance_idx       = first_instance;
    vs_tmp.indexed            = indexed ? (scb->idx_type == VK_INDEX_TYPE_UINT16 ? 1u : (scb->idx_type == VK_INDEX_TYPE_UINT8_EXT ? 3u : 2u)) : 0u;
    vs_tmp.first_index        = indexed ? first_vert_or_idx : 0;
    vs_tmp.vertex_offset      = vertex_offset;
    vs_tmp.vert_stride_vec4   = use_emit ? pipe->vs_out_stride_vec4 : pipe->vert_stride_vec4;
    vs_tmp.idx_buf_offset     = (uint32_t)scb->idx_offset;
    vs_tmp.verts_per_instance = verts_per_inst;
    vs_tmp.vtx_inst_rate_mask = eff_vtx_inst_mask;
    vs_tmp.prim_restart_en    = (indexed && eff_prim_restart) ? 1u : 0u;
    vs_tmp.clip_vert_base     = 0u;
    vs_tmp.view_index         = scb->cur_view_index;
    vs_tmp.draw_id            = draw_idx;
    vs_tmp.vs_pad[0]          = 0u;
    vs_tmp.vs_pad[1]          = single_bp_slot;
    vs_tmp.vs_dyn_ubo_off     = vs_dyn_ubo_byte_off;
    vs_tmp.vs_pad2[0]         = slot;
    for (uint32_t b = 0; b < 4u; ++b) {
        vs_tmp.vtx_offsets[b]    = (uint32_t)scb->vtx_offsets[b];
        vs_tmp.vtx_strides[b]    = ((dmask & (1u << 12u)) && scb->has_dyn_vtx_stride[b]) ? scb->dyn_vtx_strides[b] : eff_vtx_base_strides[b];
        vs_tmp.vtx_offsets_hi[b] = (uint32_t)scb->vtx_offsets[b + 4u];
        vs_tmp.vtx_strides_hi[b] = ((dmask & (1u << 12u)) && scb->has_dyn_vtx_stride[b + 4u]) ? scb->dyn_vtx_strides[b + 4u] : eff_vtx_base_strides[b + 4u];
    }
    if (vs_quad_fused) {
        uint32_t qm = (total_tris & 15u) | ((topo_code & 7u) << 4u) |
                      ((eff_cull & VK_CULL_MODE_BACK_BIT) ? 256u : 0u) |
                      ((eff_cull & VK_CULL_MODE_FRONT_BIT) ? 512u : 0u) |
                      ((eff_ff == VK_FRONT_FACE_CLOCKWISE) ? 1024u : 0u) |
                      (!pipe->depth_clip ? 2048u : 0u) |
                      (pipe->last_provoking_vertex ? 4096u : 0u) |
                      ((indexed && eff_prim_restart) ? 8192u : 0u) |
                      (pipe->fs_uses_flat_or_primid ? 16384u : 0u) |
                      ((pass_msaa > 1u) ? 32768u : 0u);
        vs_tmp.vs_pad2[1] = qm;
        vs_tmp.vs_pad2[2] = (W & 0xFFFFu) | ((H & 0xFFFFu) << 16u);
        float qvp[4] = { vp.x, vp.y, vp.width, vp.height };
        int32_t qsc[4] = { sc_x0, sc_y0, sc_x1, sc_y1 };
        float qz[4]  = { vp.minDepth, vp.maxDepth, 0.0f, 0.0f };
        memcpy(&vs_tmp.vs_pad2[3],  qvp, 16u);
        memcpy(&vs_tmp.vs_pad2[7],  qsc, 16u);
        memcpy(&vs_tmp.vs_pad2[11], qz,  16u);
        memcpy(vs_ubo, &vs_tmp, offsetof(SmVsParamsUBO, vs_pad2) + 15u * sizeof(uint32_t));
    } else {
        memcpy(vs_ubo, &vs_tmp, offsetof(SmVsParamsUBO, vs_pad2) + sizeof(uint32_t));
    }
    }

    bool use_tess_gs           = (use_tess && use_gs);
    uint32_t emit_out_topo     = use_mesh ? pipe->mesh_out_topo : (use_gs ? pipe->gs_out_topo : (use_tess ? pipe->tes_out_topo : 0u));
    uint32_t gs_verts_per_prim = (emit_out_topo == 5u) ? 1u : ((emit_out_topo == 3u) ? 2u : 3u);
    uint32_t gs_extra_v_base   = (dev->rast.cap_gs_verts > 1000000u) ? (dev->rast.cap_gs_verts - 900000u) : (dev->rast.cap_gs_verts / 4u);
    uint32_t tes_vpp           = (pipe->tes_out_topo == 5u) ? 1u : ((pipe->tes_out_topo == 3u) ? 2u : 3u);
    uint32_t tes_max_out_prims = std::min(extra_t_base, gs_extra_v_base / tes_vpp);
    uint32_t gs_max_out_prims  = use_tess_gs ? std::min(extra_t_base, extra_v_base / gs_verts_per_prim)
                                             : std::min(extra_t_base, gs_extra_v_base / gs_verts_per_prim);
    if (use_tess) {
        uint32_t icp = std::max(1u, pipe->patch_control_points);
        uint32_t ocp = pipe->has_tcs ? std::max(1u, pipe->tcs_out_cp) : icp;
        uint32_t psz = pipe->tcs_patch_stride_vec4 + ocp * pipe->tcs_vert_stride_vec4;
        auto* ts_ubo = reinterpret_cast<SmTessParamsUBO*>((uint8_t*)dev->rast.tess_ubo_ptr + slot * sizeof(SmTessParamsUBO));
        ts_ubo->num_patches           = is_indirect ? 0xFFFFFFFFu : total_tris;
        ts_ubo->in_cp                 = icp;
        ts_ubo->out_cp                = ocp;
        ts_ubo->vs_stride_vec4        = pipe->vs_out_stride_vec4;
        ts_ubo->tcs_vert_stride_vec4  = pipe->tcs_vert_stride_vec4;
        ts_ubo->tcs_patch_stride_vec4 = pipe->tcs_patch_stride_vec4;
        ts_ubo->tes_out_stride_vec4   = use_gs ? pipe->tes_out_stride_vec4 : pipe->vert_stride_vec4;
        ts_ubo->max_out_prims         = tes_max_out_prims;
        ts_ubo->clip_vert_base        = 0u;
        ts_ubo->domain                = pipe->tes_domain;
        ts_ubo->spacing               = pipe->tes_spacing;
        ts_ubo->flags                 = (pipe->tes_ccw ? 1u : 0u) | (pipe->tes_point_mode ? 2u : 0u) | (pipe->has_tcs ? 4u : 0u);
        ts_ubo->view_index            = scb->cur_view_index;
        ts_ubo->max_patch_slots       = std::max(1u, dev->rast.cap_tess_patch_vec4 / std::max(1u, psz));
        ts_ubo->pad0                  = (pipe->vs_stage_clip_count & 15u) | ((pipe->tcs_clip_count & 15u) << 4u);
        ts_ubo->pad1                  = 0u;
    }
    if (use_gs) {
        auto* gs_ubo = reinterpret_cast<SmGsParamsUBO*>((uint8_t*)dev->rast.gs_ubo_ptr + slot * sizeof(SmGsParamsUBO));
        gs_ubo->prim_count     = (is_indirect || use_tess) ? 0xFFFFFFFFu : total_tris;
        gs_ubo->prims_per_inst = tris_per_inst;
        gs_ubo->verts_per_inst = verts_per_inst;
        gs_ubo->topo_code      = use_tess ? pipe->tes_out_topo : topo_code;
        gs_ubo->vs_stride_vec4 = use_tess ? pipe->tes_out_stride_vec4 : pipe->vs_out_stride_vec4;
        gs_ubo->gs_stride_vec4 = pipe->vert_stride_vec4;
        gs_ubo->max_out_prims  = gs_max_out_prims;
        gs_ubo->invocations    = pipe->gs_invocations;
        gs_ubo->meta_idx       = cap_tiles;
        gs_ubo->clip_vert_base = 0u;
        gs_ubo->last_pv        = pipe->last_provoking_vertex ? 1u : 0u;
        uint32_t gs_in_cc      = use_tess ? (pipe->tes_writes_clip_dist ? pipe->tes_clip_count : 0u) : pipe->vs_stage_clip_count;
        gs_ubo->flags          = ((!use_tess && indexed && eff_prim_restart) ? 1u : 0u) | ((gs_in_cc & 15u) << 4u) |
                                 (scb->layer_filter_active ? (0x100u | ((scb->cur_target_layer & 0xFFFFu) << 16u)) : 0u);
    }
    if (use_mesh) {
        auto* gs_ubo = reinterpret_cast<SmGsParamsUBO*>((uint8_t*)dev->rast.gs_ubo_ptr + slot * sizeof(SmGsParamsUBO));
        SmGsParamsUBO mu{};
        const bool q_layer_ok = (!scb->layer_filter_active || scb->cur_target_layer == 0u);
        const bool q_pstats   = q_layer_ok && pstats_active;
        const bool q_pgen     = q_layer_ok && pgen_active;
        const bool q_mpgen    = q_layer_ok && mesh_pgen_active;
        mu.topo_code      = pipe->mesh_out_topo;
        mu.gs_stride_vec4 = pipe->vert_stride_vec4;
        mu.max_out_prims  = gs_max_out_prims;
        mu.meta_idx       = cap_tiles;
        mu.last_pv        = pipe->last_provoking_vertex ? 1u : 0u;
        mu.flags          = (pipe->has_task ? 1u : 0u) |
                            (q_pstats ? 2u : 0u) |
                            (q_pgen   ? 4u : 0u) |
                            (q_mpgen  ? 8u : 0u) |
                            (eff_rast_discard ? 16u : 0u) |
                            (scb->layer_filter_active ? (0x100u | ((scb->cur_target_layer & 0xFFFFu) << 16u)) : 0u);
        mu.task_pay_bda_lo = (uint32_t)(dev->rast.mesh_task_bda & 0xFFFFFFFFULL);
        mu.task_pay_bda_hi = (uint32_t)(dev->rast.mesh_task_bda >> 32);
        if (q_pstats) {
            uint64_t pa = scb->active_pstats_qp->occ_bda + (uint64_t)scb->active_pstats_idx * 16ULL * 8ULL;
            mu.pstats_bda_lo = (uint32_t)(pa & 0xFFFFFFFFULL);
            mu.pstats_bda_hi = (uint32_t)(pa >> 32);
        }
        if (q_pgen) {
            uint64_t ga = scb->active_pgen_qp->occ_bda + (uint64_t)scb->active_pgen_idx * 4ULL * 8ULL;
            mu.pgen_bda_lo = (uint32_t)(ga & 0xFFFFFFFFULL);
            mu.pgen_bda_hi = (uint32_t)(ga >> 32);
        }
        if (q_mpgen) {
            uint64_t ma = scb->active_mesh_pgen_qp->occ_bda + (uint64_t)scb->active_mesh_pgen_idx * 8ULL;
            mu.mesh_pgen_bda_lo = (uint32_t)(ma & 0xFFFFFFFFULL);
            mu.mesh_pgen_bda_hi = (uint32_t)(ma >> 32);
        }
        mu.draw_id    = mesh_args->draw_idx;
        mu.view_index = scb->cur_view_index;
        mu.max_tasks  = 1020u;
        memcpy(gs_ubo, &mu, sizeof(SmGsParamsUBO));
    }

    // v2.0/v4/v5 Zero-Copy Direct imageStore Fast-Path (0 SyncI2A + 0 SyncA2I + 0 TRANSFER drains on OPTIMAL RTs!)
    static const bool kNoOptV4Direct = (sm_config().no_opt_v4);
    static const bool kNoOptV5Direct = (sm_config().no_opt_v5);
    VkImageView direct_rt0_view = VK_NULL_HANDLE;
    bool can_direct_img_quad = false;
    const bool direct_rt0_mode_ok = vsfs_quad_fused ||
        (!kNoOptV4Direct && pass_msaa == 1u && !can_batch && !blend_peel && !want_fused_depth_m4 &&
         !stipple_peel && !stencil_only_fine && !eff_no_fs && pipe->fs_comp_pipe != VK_NULL_HANDLE);
    if (direct_rt0_mode_ok && dev->has_storage_write_no_fmt && dev->rast.dummy_storage_view != VK_NULL_HANDLE &&
        !any_blend && !pipe->logic_op_enable && (!eff_dwrite || !kNoOptV5Direct) && !eff_stest &&
        scb->in_dyn_rendering && scb->dyn_col_count == 1u && scb->cur_view_mask == 0u && scb->cur_layer_count == 1u &&
        scb->dyn_res_imgs[0] == nullptr && !scb->col_attach_authoritative[0] &&
        col_imgs[0] != nullptr && col_imgs[0]->direct_storage_ok &&
        !col_imgs[0]->linear_aliased && !col_imgs[0]->is_swapchain &&
        col_imgs[0]->image_type == VK_IMAGE_TYPE_2D && col_imgs[0]->real_img != VK_NULL_HANDLE &&
        (eff_cwm[0] & 0xFu) == 0xFu && !eff_drect_en && !pstats_fs_active && !dyn_lr_remapped && !wave_a2_m4) {
        VkFormat dfmt = (col_views[0] && col_views[0]->format != VK_FORMAT_UNDEFINED)
                        ? col_views[0]->format : col_imgs[0]->format;
        if (sm_is_direct_storage_fmt(dfmt) &&
            (sm_get_optimal_fmt_feats(dev, dfmt) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0u) {
            direct_rt0_view = sm_get_direct_storage_view(dev, col_imgs[0], dfmt, scb->dyn_col_mip[0], scb->dyn_col_lay[0]);
            if (direct_rt0_view != VK_NULL_HANDLE) can_direct_img_quad = true;
        }
    }
    if (!can_direct_img_quad) {
        sm_flush_deferred_i2a(scb);
        // Mark color attachments dirty (cheap), and defer 480B WC PCIe fs_ubo write so batched draws #1..K-1 skip it 100%!
        for (uint32_t r = 0; r < num_col; ++r) {
            uint32_t att = loc_to_att[r];
            if (col_imgs[r] && eff_cwm[r] != 0u) {
                col_imgs[r]->attach_dirty = true;
                if (att < SM_MAX_MRT) {
                    scb->pass_wrote_col[att] = true;
                    scb->col_attach_authoritative[att] = true;
                }
            }
        }
    } else {
        // Direct imageStore writes straight into real_img: keep attach_buf non-authoritative (0 SyncI2A & 0 SyncA2I!)
        // Mark deferred_i2a_col[0]=true so if a later blended draw enters the same RP, it pulls our pixels first!
        col_imgs[0]->attach_dirty = false;
        scb->deferred_i2a_col[0] = true;
        col_imgs[0]->real_img_dirty_external = true;
        scb->pass_wrote_direct_img[0] = true;
        scb->deferred_i2a_col[0] = true;
    }
    // v2.0 Zero-Atomic 64-bit 8x8 Bitmask Painter64 / Depth64 Fast-Path (W<=64, H<=64!)
    static const bool kNoPainter64 = (sm_config().hopper_no_painter64);
    static const bool kNoDepth64   = (sm_config().hopper_no_depth64);
    const bool s_painter_only_pre = (!eff_dtest || dep_img == nullptr || use_late_z || eff_dop == VK_COMPARE_OP_ALWAYS);
    const bool s_depth64_ok = (!kNoDepth64 && !s_painter_only_pre && eff_dtest && dep_img != nullptr && dep_img->attach_bda != 0ULL && !use_late_z &&
                               dev->hopper.fn_depth64_fine != VK_NULL_HANDLE &&
                               (eff_dop == VK_COMPARE_OP_LESS || eff_dop == VK_COMPARE_OP_LESS_OR_EQUAL ||
                                eff_dop == VK_COMPARE_OP_GREATER || eff_dop == VK_COMPARE_OP_GREATER_OR_EQUAL));
    const bool s_p64_ok = (s_painter_only_pre && dev->hopper.fn_painter64_fine != VK_NULL_HANDLE);
    const uint64_t p64_need_bytes = (uint64_t)(((total_tris + 31u) >> 5) * 32u +
                                               ((((total_tris + 31u) >> 5) + 31u) & ~31u) + 8192u) * 8ULL;
    if (want_fused_depth_m4 && (S.tile_count_bda == 0ULL || S.tile_bins_bda == 0ULL)) want_fused_depth_m4 = false;
    static const bool kNoEqualKdp1S = (sm_config().no_equal_kdp1);
    const bool s_equal_disc_1lay = (!kNoEqualKdp1S && !eff_dwrite && eff_dtest && dep_img != nullptr && eff_dop == VK_COMPARE_OP_EQUAL);
    const uint64_t s_vis_cap_px = S.vis_cap_px ? S.vis_cap_px : ((uint64_t)S.cur_w * (uint64_t)S.cur_h);
    const uint32_t s_kDP = sm_clamp_kdp_to_vis(sm_discard_peel_layers(), W, H, s_vis_cap_px);
    const bool discard_peel = (!can_batch && !is_light_mark && !blend_peel && !stipple_peel &&
                               !want_fused_depth_m4 && !fused_quad && !direct_2d && !stencil_only_fine &&
                               !use_late_z && !occ_active && !eff_no_fs &&
                               pipe->fs_comp_pipe != nullptr && !pipe->is_null_fs_stencil &&
                               pipe->fs_has_discard && !s_equal_disc_1lay &&
                               !pipe->fs_sem.has_side_effects() &&
                               (is_indirect || use_emit || total_tris > 1u) &&
                               s_kDP >= 2u && ((uint64_t)s_kDP * (uint64_t)W * (uint64_t)H <= s_vis_cap_px));
    const bool use_painter64 = (!kNoPainter64 && pass_msaa == 1u && !ref_mode_forced && !can_batch && !want_fused_depth_m4 && !discard_peel && !wave_a1_no_fast && !eff_dbias_float &&
                                !(is_light_mark || is_light_shade_cand) &&
                                dev->hopper.ready && dev->hopper.fn_painter64_bin != VK_NULL_HANDLE &&
                                W > 0u && H > 0u && W <= 64u && H <= 64u && tx > 0u && ty > 0u && tx <= 4u && ty <= 4u &&
                                (s_p64_ok || s_depth64_ok) && !eff_stest && !blend_peel && !stipple_peel &&
                                !stencil_only_fine && !early_stn && !occ_active && !scb->cond_render_active &&
                                !is_indirect && !use_emit && !use_prim_bin && !use_gs && !use_tess && !do_xfb &&
                                !eff_rast_discard && !fused_quad && !small_tri_coop && !poly_non_fill &&
                                !pipe->vs_writes_clip_dist && !pipe->vs_writes_cull_dist && !pipe->vs_writes_point_size &&
                                (!eff_db_en || (dep_img != nullptr && dep_img->attach_bda != 0ULL)) &&
                                topo_code <= 2u && !(topo_code == 2u && eff_prim_restart) &&
                                total_tris >= 64u && total_tris <= 65536u &&
                                S.clip_vert_bda != 0ULL && S.tri_setup_bda != 0ULL &&
                                S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL &&
                                S.vis_bda != 0ULL && S.ind_disp_bda != 0ULL &&
                                p64_need_bytes <= (uint64_t)cap_tiles * (uint64_t)SM_MAX_TRIS_PER_TILE * 4ULL);
    if (use_painter64) direct_2d = true;

    auto write_fs_ubo_to_slot = [&](uint32_t dst_slot, uint32_t p_in, uint32_t p_out, uint32_t p_hdr, bool keep_vis = false, uint32_t ws_cur_packed = 0u, uint32_t sp_peel_bits = 0u, SmFsParamsUBO* out_cpu = nullptr) {
        SmFsParamsUBO fu{};
        fu.width = W;
        fu.height = H;
        fu.vert_stride_vec4 = pipe->vert_stride_vec4;
        fu.depth_write = (eff_dwrite && dep_img != nullptr) ? 1u : 0u;
        fu.rt_active_mask = 0;
        bool fq_stn_dtest_inline = (fused_quad && (fq_ro_dtest || (fq_1tri_depth && eff_dtest)) && eff_stest && dep_img && dep_img->stencil_buf &&
                                    (stn_can_write(eff_sf) || stn_can_write(eff_sb)));
        fu.stencil_enable = (eff_stest ? 1u : 0u) | ((dep_img && dep_img->stencil_buf) ? 2u : 0u) |
                            ((needs_stencil_dfail || fq_stn_dtest_inline) ? (4u | (((uint32_t)eff_dop & 7u) << 4u)) : 0u);
        fu.stencil_front_cfg = sm_pack_stencil_cfg(eff_sf);
        fu.stencil_back_cfg  = sm_pack_stencil_cfg(eff_sb);
        fu.stencil_refs = (eff_sf.reference & 0xFFu) | ((eff_sb.reference & 0xFFu) << 8u);
        fu.tiles_x = tx;
        fu.direct_2d = can_batch ? 0u : (fused_quad_inline ? 3u : (fused_quad ? 2u : (direct_2d ? 1u : 0u)));
        fu.batch_push_base = single_bp_slot;
        for (int k = 0; k < 4; ++k)
            fu.blend_const[k] = ((dmask & (1u << 4u)) && scb->has_dyn_blend_const) ? scb->dyn_blend_const[k] : pipe->blend_constants[k];
        for (uint32_t r = 0; r < SM_MAX_MRT; ++r) {
            uint32_t att = loc_to_att[r];
            if (col_imgs[r] && eff_cwm[r] != 0u && att < SM_MAX_MRT) {
                fu.rt_active_mask |= (1u << r);
                VkFormat rf = (col_views[r] && col_views[r]->format != VK_FORMAT_UNDEFINED)
                              ? col_views[r]->format : col_imgs[r]->format;
                fu.rt_fmt[r] = sm_format_code(rf);
            } else {
                fu.rt_fmt[r] = 0;
            }
            uint32_t ba = (att < SM_MAX_MRT) ? att : r;
            fu.rt_blend_en[r]   = (pipe->blend_enable[ba] && !pipe->logic_op_enable) ? 1u : 0u;
            fu.rt_src_blend[r]  = (uint32_t)pipe->src_color_blend[ba];
            fu.rt_dst_blend[r]  = (uint32_t)pipe->dst_color_blend[ba];
            fu.rt_blend_op[r]   = sm_encode_blend_op(pipe->color_blend_op[ba]);
            fu.rt_src_alpha[r]  = (uint32_t)pipe->src_alpha_blend[ba];
            fu.rt_dst_alpha[r]  = (uint32_t)pipe->dst_alpha_blend[ba];
            fu.rt_alpha_op[r]   = sm_encode_blend_op(pipe->alpha_blend_op[ba]);
            fu.rt_write_mask[r] = eff_cwm[r] & 0xFu;
            fu.rt_stride_px[r]  = (col_imgs[r] && col_imgs[r]->linear_aliased) ? col_imgs[r]->row_stride_px : W;
        }
        fu.extra_cfg2 = ((eff_ff == VK_FRONT_FACE_CLOCKWISE) ? 1u : 0u) |
                        (pipe->alpha_to_one ? 2u : 0u) |
                        (eff_drect_en ? (4u | (eff_drect_excl ? 8u : 0u) | ((eff_drect_cnt & 15u) << 4u)) : 0u) |
                        (pstats_fs_active ? 256u : 0u) |
                        (pipe->fs_sem.has_fragment_interlock ? 512u : 0u) |
                        (pipe->fs_sem.has_post_depth_coverage ? 1024u : 0u) |
                        (eff_sample_locs_en ? 2048u : 0u) |
                        ((eff_cons_mode & 3u) << 12u) |
                        (eff_vrs_active ? 16384u : 0u) |
                        ((pipe->last_provoking_vertex && topo_code <= 1u) ? 32768u : 0u);
        if (eff_sample_locs_en) {
            memcpy(fu.sample_locs, eff_sample_locs, sizeof(fu.sample_locs));
        }
        fu.cons_over_extra = eff_cons_extra;
        if (eff_vrs_active) {
            auto vrs_l2 = [](uint32_t v) -> uint32_t { return (v >= 4u) ? 2u : ((v >= 2u) ? 1u : 0u); };
            fu.vrs_comb_ops = ((uint32_t)eff_vrs_comb0 & 7u) |
                              (((uint32_t)eff_vrs_comb1 & 7u) << 4u) |
                              ((vrs_l2(eff_vrs_h) & 3u) << 8u) |
                              ((vrs_l2(eff_vrs_w) & 3u) << 10u) |
                              (pipe->vs_writes_prim_vrs ? 4096u : 0u) |
                              ((eff_vrs_img && eff_vrs_img->attach_bda != 0ULL) ? 8192u : 0u);
            if (eff_vrs_img && eff_vrs_img->attach_bda != 0ULL) {
                fu.vrs_img_bda_lo = (uint32_t)(eff_vrs_img->attach_bda & 0xFFFFFFFFULL);
                fu.vrs_img_bda_hi = (uint32_t)(eff_vrs_img->attach_bda >> 32);
                fu.vrs_texel_w    = std::max(1u, eff_vrs_tw);
                fu.vrs_texel_h    = std::max(1u, eff_vrs_th);
                fu.vrs_stride     = eff_vrs_img->linear_aliased ? eff_vrs_img->row_stride_px
                                                                : std::max(1u, eff_vrs_img->extent.width >> eff_vrs_mip);
            }
        }
        fu.adv_blend_cfg = (pipe->adv_src_premul ? 1u : 0u) |
                           (pipe->adv_dst_premul ? 2u : 0u) |
                           (((uint32_t)pipe->adv_overlap & 3u) << 2u);
        if (pstats_fs_active) {
            fu.pstats_query_slot = scb->active_pstats_idx * 16u + 7u;
            fu.pstats_bda_lo     = (uint32_t)(scb->active_pstats_qp->occ_bda & 0xFFFFFFFFULL);
            fu.pstats_bda_hi     = (uint32_t)(scb->active_pstats_qp->occ_bda >> 32);
        }
        if (eff_drect_en) {
            for (uint32_t k = 0; k < eff_drect_cnt && k < 8u; ++k) {
                fu.discard_rects[k][0] = eff_drects[k].offset.x;
                fu.discard_rects[k][1] = eff_drects[k].offset.y;
                fu.discard_rects[k][2] = (int32_t)std::min<int64_t>((int64_t)eff_drects[k].offset.x + (int64_t)eff_drects[k].extent.width, (int64_t)INT32_MAX);
                fu.discard_rects[k][3] = (int32_t)std::min<int64_t>((int64_t)eff_drects[k].offset.y + (int64_t)eff_drects[k].extent.height, (int64_t)INT32_MAX);
            }
        }
        fu.peel_in_base  = p_in;
        fu.peel_out_base = p_out;
        fu.peel_out_hdr  = p_hdr;
        uint32_t pre_fs_cc = pipe->vs_writes_clip_dist ? pipe->vs_clip_count : 0u;
        bool fq_need_dtest = (fused_quad && (fq_ro_dtest || (fq_1tri_depth && eff_dtest)) && eff_dop != VK_COMPARE_OP_ALWAYS);
        static const bool kNoPfMsaa2 = (sm_config().no_pf_msaa2);
        const bool allow_pf_msaa2 = (!pipe->sample_shading && !kNoPfMsaa2);
        const uint32_t msaa_ec = (pass_msaa > 1u)
            ? (0x01000000u | (pipe->sample_shading ? 0x02000000u : 0u) |
               (pass_msaa_2x ? (0x04000000u | (allow_pf_msaa2 ? 0x10000000u : 0u)) : 0u))
            : 0u;
        fu.extra_cfg     = (pipe->logic_op_enable ? (1u | (((uint32_t)pipe->logic_op & 15u) << 1u)) : 0u) |
                           ((use_late_z || fq_need_dtest) ? (32u | (((uint32_t)eff_dop & 7u) << 6u)) : 0u) |
                           ((eff_db_en && (fused_quad || use_late_z)) ? 512u : 0u) |
                           (occ_active ? 1024u : 0u) |
                           (keep_vis ? 2048u : 0u) |
                           ((pre_fs_cc & 15u) << 16u) |
                           msaa_ec |
                           (can_direct_img_quad ? 0x80000000u : 0u) |
                           sp_peel_bits;
        fu.occ_query_idx   = occ_active ? scb->active_occ_idx : 0u;
        fu.depth_bounds[0] = eff_min_db;
        fu.depth_bounds[1] = eff_max_db;
        fu.view_index        = scb->cur_view_index;
        fu.ws_cursor_idx     = ws_cur_packed;
        fu.mat_filter_id     = 0u;
        fu.line_stipple_cfg  = eff_line_stipple_cfg;
        if (fused_quad_inline || vsfs_quad_fused) {
            fu.quad_vp[0] = vp.x; fu.quad_vp[1] = vp.y; fu.quad_vp[2] = vp.width; fu.quad_vp[3] = vp.height;
            fu.quad_sc[0] = sc_x0; fu.quad_sc[1] = sc_y0; fu.quad_sc[2] = sc_x1; fu.quad_sc[3] = sc_y1;
            fu.quad_z[0]  = vp.minDepth; fu.quad_z[1] = vp.maxDepth;
            fu.quad_meta  = (total_tris & 15u) | ((topo_code & 7u) << 4u) |
                            ((eff_cull & VK_CULL_MODE_BACK_BIT) ? 256u : 0u) |
                            ((eff_cull & VK_CULL_MODE_FRONT_BIT) ? 512u : 0u) |
                            ((eff_ff == VK_FRONT_FACE_CLOCKWISE) ? 1024u : 0u) |
                            (!pipe->depth_clip ? 2048u : 0u) |
                            (pipe->last_provoking_vertex ? 4096u : 0u) |
                            ((indexed && eff_prim_restart) ? 8192u : 0u);
        }
        if (vsfs_quad_fused) {
            fu.qv_vb0_lo     = (uint32_t)(vsfs_vb_bda[0] & 0xFFFFFFFFULL);
            fu.qv_vb0_hi     = (uint32_t)(vsfs_vb_bda[0] >> 32);
            fu.qv_vb1_lo     = (uint32_t)(vsfs_vb_bda[1] & 0xFFFFFFFFULL);
            fu.qv_vb1_hi     = (uint32_t)(vsfs_vb_bda[1] >> 32);
            fu.qv_vb0_stride = vsfs_vb_stride[0];
            fu.qv_vb1_stride = vsfs_vb_stride[1];
            fu.qv_vcount     = (total_verts & 0xFFu) | ((vsfs_inst_mask & 3u) << 8u) |
                               ((vsfs_vb_sub[0] & 3u) << 16u) | ((vsfs_vb_sub[1] & 3u) << 18u);
            fu.qv_fvert      = first_vert_or_idx;
            fu.qv_finst      = first_instance;
            fu.qv_draw_id    = draw_idx;
        } else {
            fu.qv_vb0_lo = fu.qv_vb0_hi = fu.qv_vb1_lo = fu.qv_vb1_hi = 0u;
            fu.qv_vb0_stride = fu.qv_vb1_stride = fu.qv_vcount = fu.qv_fvert = fu.qv_finst = fu.qv_draw_id = 0u;
        }
        if (out_cpu) *out_cpu = fu;
        memcpy((uint8_t*)dev->rast.fs_ubo_ptr + dst_slot * sizeof(SmFsParamsUBO), &fu, sizeof(SmFsParamsUBO));
        return fu.extra_cfg;
    };
    const uint32_t pmask = disp.allow_persistent_ws ? sm_get_pers_mask(dev) : 0u;
    const bool pers_mega  = (pmask & 0x01u) != 0u;
    const bool pers_fs    = (pmask & 0x04u) != 0u;
    const bool pers_bpeel = !use_fs_nobind && ((pmask & 0x10u) != 0u);
    static const bool kNoOptV34Draw3dPers = (sm_config().no_opt_v34_draw3d_pers);
    static const bool kNoOptV34M464       = (sm_config().no_opt_v34_m4_64);
    const bool single_compact_stn = (!can_batch && can_compact_stn);
    const bool s_ws_rst_ok = (!kNoOptV34Draw3dPers)
        ? (is_indirect || S.direct_reset_ds != VK_NULL_HANDLE)
        : (S.direct_reset_ds != VK_NULL_HANDLE && !is_indirect && !use_emit);
    const bool small_pers_fine = (!can_batch && !blend_peel && !discard_peel && !direct_2d && !fused_quad && !use_prim_bin && ((pmask & 0x02u) != 0u) &&
                                  (small_tri_coop || s_ws_rst_ok));
    const bool sp_bpeel_pers   = (!can_batch && !is_light_mark && use_sp_bpeel && !direct_2d && !fused_quad && !use_prim_bin &&
                                  ((pmask & 0x02u) != 0u) && s_ws_rst_ok);
    const bool sp_dpeel_pers   = (!kNoOptV34Draw3dPers && !can_batch && !is_light_mark && discard_peel && !direct_2d && !fused_quad && !use_prim_bin &&
                                  ((pmask & 0x02u) != 0u) && s_ws_rst_ok);
    const bool m4_yslice_ok    = (!wave_a2_m4 && !can_batch && !is_light_mark && want_fused_depth_m4 &&
                                  !any_col_rt && !any_blend && eff_dwrite && !eff_stest &&
                                  !pipe->fs_sem.has_side_effects() && !is_indirect &&
                                  (eff_dop == VK_COMPARE_OP_LESS || eff_dop == VK_COMPARE_OP_LESS_OR_EQUAL ||
                                   eff_dop == VK_COMPARE_OP_GREATER || eff_dop == VK_COMPARE_OP_GREATER_OR_EQUAL) &&
                                  tx * ty > 0u && tx * ty <= (kNoOptV34M464 ? 32u : 64u) && total_tris >= 1024u);
    const bool s_pers_fs_elig  = (!kNoOptV34Draw3dPers && !can_batch && !is_light_mark && !use_fs_nobind && !eff_no_fs &&
                                  pipe->fs_comp_pipe != VK_NULL_HANDLE && pers_fs && !single_compact_stn && !direct_2d &&
                                  !fused_quad && !use_prim_bin && !want_fused_depth_m4 && !stipple_peel && !stencil_only_fine &&
                                  (small_pers_fine || sp_bpeel_pers || sp_dpeel_pers));
    VkPipeline s_fs_p1         = VK_NULL_HANDLE;
    bool small_pers_fs         = false;
    if (s_pers_fs_elig) {
        VkPipeline p1 = sm_get_fs_mode_pipe(dev, pipe, 1u, false);
        if (p1 != VK_NULL_HANDLE && p1 != pipe->fs_comp_pipe) {
            s_fs_p1 = p1;
            small_pers_fs = true;
        }
    } else if (!use_fs_nobind && small_pers_fine && pipe->is_null_fs_stencil && !can_compact_stn) {
        VkPipeline p1 = sm_get_fs_mode_pipe(dev, pipe, 1u, false);
        if (p1 != VK_NULL_HANDLE && p1 != pipe->fs_comp_pipe) {
            s_fs_p1 = p1;
            small_pers_fs = true;
        }
    }
    // v2.0 Exact scissor tile-origin tightening for vsfs_quad_fused & fused_quad_inline
    static const bool kEnableQuadTighten = (!sm_config().no_quad_tighten);
    int32_t  q_ex0 = std::max<int32_t>(sc_x0, 0);
    int32_t  q_ey0 = std::max<int32_t>(sc_y0, 0);
    int32_t  q_ex1 = std::min<int32_t>(sc_x1, (int32_t)W);
    int32_t  q_ey1 = std::min<int32_t>(sc_y1, (int32_t)H);
    uint32_t q_tx0 = 0u, q_ty0 = 0u, q_tnx = tx, q_tny = ty, q_tile_org = 0u;
    if (!can_batch && !is_light_mark && (vsfs_quad_fused || fused_quad_inline)) {
        if (q_ex0 >= q_ex1 || q_ey0 >= q_ey1) return; // empty scissor -> 0 pixels
        if (kEnableQuadTighten) {
            q_tx0 = (uint32_t)(q_ex0 / 16);
            q_ty0 = (uint32_t)(q_ey0 / 16);
            q_tnx = (uint32_t)((q_ex1 - 1) / 16) - q_tx0 + 1u;
            q_tny = (uint32_t)((q_ey1 - 1) / 16) - q_ty0 + 1u;
            q_tile_org = (q_tx0 & 0xFFFFu) | ((q_ty0 & 0xFFFFu) << 16u);
        }
    }
    uint32_t bp_fs_slots[6] = {slot, slot, slot, slot, slot, slot};
    uint32_t s_bp_ovf_slot = slot;
    uint32_t s_dp_ovf_slot = slot;
    uint32_t s_slot_extra_cfg = 0u;
    const bool s_sp_bpeel_ovf = (!can_batch && !is_light_mark && blend_peel && use_sp_bpeel && !single_compact_stn &&
                                 (is_indirect || use_emit || total_tris > max_bpeels_cur) &&
                                 sm_sp_ovf_fits(S, tx * ty, false, false, max_bpeels_cur, true));
    const uint32_t s_bp_clean_base = s_sp_bpeel_ovf ? sm_sp_ovf_clean_base(tx * ty, false, false, max_bpeels_cur) : 0u;
    const bool s_sp_dpeel_ovf = (discard_peel && !single_compact_stn &&
                                 (is_indirect || use_emit || total_tris > s_kDP) &&
                                 sm_sp_ovf_fits(S, tx * ty, false, false, s_kDP, false));
    const uint32_t s_dp_clean_base = s_sp_dpeel_ovf ? sm_sp_ovf_clean_base(tx * ty, false, false, s_kDP) : 0u;
    if (!can_batch && !is_light_mark) {
        if (blend_peel) {
            if (use_sp_bpeel) {
                uint32_t sp_bits = sm_fs_sp_k_bits(max_bpeels_cur) | 32768u | (s_sp_bpeel_ovf ? 8388608u : 0u);
                s_slot_extra_cfg = write_fs_ubo_to_slot(slot, single_compact_stn ? (tx * ty) : 0u, 0u, 0u, false,
                                                        small_pers_fs ? (SM_DC_WS_FS_0 | (8u << 16u)) : 0u, sp_bits);
                if (s_sp_bpeel_ovf) {
                    uint32_t nt = tx * ty;
                    s_bp_ovf_slot = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
                    write_fs_ubo_to_slot(s_bp_ovf_slot, s_bp_clean_base + 3u * nt, 0u, 0u, false, 0u, sp_bits);
                }
            } else {
                uint32_t num_tiles = tx * ty;
                bp_fs_slots[0] = slot;
                for (uint32_t it = 1u; it < 6u; ++it)
                    bp_fs_slots[it] = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
                for (uint32_t it = 0u; it < 6u; ++it) {
                    uint32_t hdr = (it == 0u) ? 8u : (SM_DC_PEEL_HDR_BASE + (it - 1u) * 4u);
                    uint32_t ws  = pers_bpeel ? ((SM_DC_WS_PEEL_FS + it) | (hdr << 16u)) : 0u;
                    uint32_t ec  = write_fs_ubo_to_slot(bp_fs_slots[it], it * num_tiles, 0u, 0u, true, ws);
                    if (it == 0u) s_slot_extra_cfg = ec;
                }
            }
        } else if (discard_peel) {
            uint32_t sp_bits = sm_fs_sp_k_bits(s_kDP) | (s_sp_dpeel_ovf ? 8388608u : 0u);
            s_slot_extra_cfg = write_fs_ubo_to_slot(slot, single_compact_stn ? (tx * ty) : 0u, 0u, 0u, false,
                                                    small_pers_fs ? (SM_DC_WS_FS_0 | (8u << 16u)) : 0u, sp_bits);
            if (s_sp_dpeel_ovf) {
                uint32_t nt = tx * ty;
                s_dp_ovf_slot = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
                write_fs_ubo_to_slot(s_dp_ovf_slot, s_dp_clean_base + 3u * nt, 0u, 0u, false, 0u, sp_bits);
            }
        } else if (stipple_peel) {
            write_fs_ubo_to_slot(slot, 0u, 0u, 0u, false, 0u, (3u << 12u));
        } else {
            uint32_t p_in_val = (vsfs_quad_fused || fused_quad_inline) ? q_tile_org : (single_compact_stn ? (tx * ty) : 0u);
            s_slot_extra_cfg = write_fs_ubo_to_slot(slot, p_in_val, 0u, 0u, false, small_pers_fs ? (SM_DC_WS_FS_0 | (8u << 16u)) : 0u);
        }
    }

    // v1.2/v2.0 Lock-Free Per-CB MRU + Direct-Mapped Descriptor Set Resolver (eliminates 99.9% of dev->mtx locks!)
    uint64_t cur_gen = dev->rast.ds_cache_gen.load(std::memory_order_acquire);
    if (scb->mru_gen != cur_gen) {
        scb->mru_gen = cur_gen;
        memset(scb->mru_key, 0, sizeof(scb->mru_key));
        memset(scb->mru_ds, 0, sizeof(scb->mru_ds));
        memset(scb->vs_ds_mru_key, 0, sizeof(scb->vs_ds_mru_key));
        memset(scb->vs_ds_mru_val, 0, sizeof(scb->vs_ds_mru_val));
        memset(scb->ind_ds_mru_key, 0, sizeof(scb->ind_ds_mru_key));
        memset(scb->ind_ds_mru_val, 0, sizeof(scb->ind_ds_mru_val));
        scb->last_vs_ds = VK_NULL_HANDLE;
        scb->last_vs_rslot = 0xFFFFFFFFu;
        scb->last_ind_ds = VK_NULL_HANDLE;
        scb->last_ind_rslot = 0xFFFFFFFFu;
    }
    auto get_cached_ds = [&](int mru_idx, std::unordered_map<uint64_t, VkDescriptorSet>& cache,
                             const std::vector<VkDescriptorSet>& pool, uint32_t& cursor,
                             const VkBuffer* bufs, uint32_t n, int dyn_binding, VkDeviceSize dyn_range,
                             VkImageView extra_storage_view = VK_NULL_HANDLE) -> VkDescriptorSet {
        SmCpuScope _cs_dds(g_sm_cpu_prof.draw_ds_ns);
        uint64_t key = sm_hash_bufs(bufs, n);
        if (extra_storage_view != VK_NULL_HANDLE) {
            key ^= (uint64_t)(uintptr_t)extra_storage_view;
            key *= 0x100000001b3ULL;
        }
        const uint32_t hmix = (uint32_t)(key ^ (key >> 16) ^ (key >> 32));
        if (mru_idx == 0) {
            uint32_t slot128 = hmix & 127u;
            if (scb->vs_ds_mru_key[slot128] == key && scb->vs_ds_mru_val[slot128] != VK_NULL_HANDLE)
                return scb->vs_ds_mru_val[slot128];
        } else if (mru_idx == 7) {
            uint32_t slot64 = hmix & 63u;
            if (scb->ind_ds_mru_key[slot64] == key && scb->ind_ds_mru_val[slot64] != VK_NULL_HANDLE)
                return scb->ind_ds_mru_val[slot64];
        } else if (mru_idx >= 0 && mru_idx < 8) {
            uint32_t slot64 = hmix & 63u;
            if (scb->mru_key[mru_idx][slot64] == key && scb->mru_ds[mru_idx][slot64] != VK_NULL_HANDLE)
                return scb->mru_ds[mru_idx][slot64];
        }
        VkDescriptorSet ds = VK_NULL_HANDLE;
        {
            std::shared_lock<std::shared_mutex> rlk(dev->rast.ds_pool_mtx);
            auto it = cache.find(key);
            if (it != cache.end()) ds = it->second;
        }
        if (ds == VK_NULL_HANDLE) {
            std::unique_lock<std::shared_mutex> wlk(dev->rast.ds_pool_mtx);
            auto it = cache.find(key);
            if (it != cache.end()) {
                ds = it->second;
            } else {
                if (cache.size() >= SmRasterEngine::MAX_DS_RING / 2) {
                    cache.clear();
                    dev->rast.ds_cache_gen.fetch_add(1, std::memory_order_release);
                }
                ds = pool[cursor % pool.size()];
                cursor++;
                VkDescriptorBufferInfo bi[20];
                VkDescriptorImageInfo  dii{};
                VkWriteDescriptorSet ws[21];
                uint32_t nw = n;
                for (uint32_t i = 0; i < n; ++i) {
                    bool is_dyn = ((int)i == dyn_binding);
                    bi[i] = {bufs[i], 0, is_dyn ? dyn_range : VK_WHOLE_SIZE};
                    ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, i, 0, 1,
                             is_dyn ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                             nullptr, &bi[i]};
                }
                if (extra_storage_view != VK_NULL_HANDLE) {
                    dii = {VK_NULL_HANDLE, extra_storage_view, VK_IMAGE_LAYOUT_GENERAL};
                    ws[nw++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, n, 0, 1,
                                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dii, nullptr, nullptr};
                }
                dev->fn.UpdateDescriptorSets(dev->real_dev, nw, ws, 0, nullptr);
                cache[key] = ds;
            }
        }
        if (mru_idx == 0) {
            uint32_t slot128 = hmix & 127u;
            scb->vs_ds_mru_key[slot128] = key; scb->vs_ds_mru_val[slot128] = ds;
        } else if (mru_idx == 7) {
            uint32_t slot64 = hmix & 63u;
            scb->ind_ds_mru_key[slot64] = key; scb->ind_ds_mru_val[slot64] = ds;
        } else if (mru_idx >= 0 && mru_idx < 8) {
            uint32_t slot64 = hmix & 63u;
            scb->mru_key[mru_idx][slot64] = key; scb->mru_ds[mru_idx][slot64] = ds;
        }
        return ds;
    };

    VkDescriptorSet cur_vs_ds = VK_NULL_HANDLE;
    if (!vsfs_quad_fused) {
        const uint32_t used_vb_mask = eff_used_vb_mask;
        const VkBuffer cur_idx_rb = (indexed && scb->idx_buf) ? scb->idx_buf->real_buf : dev->rast.dummy_buf;
        bool vs_fast_hit = (scb->last_vs_ds != VK_NULL_HANDLE &&
                            scb->last_vs_rslot == rslot &&
                            scb->last_vs_vb_mask == used_vb_mask &&
                            scb->last_vs_clip_buf == S.clip_vert_buf &&
                            scb->last_vs_tri_buf == S.tri_setup_buf &&
                            scb->last_vs_idx_buf == cur_idx_rb &&
                            scb->last_vs_dyn_buf == vs_dyn_ubo_real_buf);
        if (vs_fast_hit) {
            uint32_t m = used_vb_mask;
            while (m) {
                uint32_t b = (uint32_t)__builtin_ctz(m);
                m &= (m - 1u);
                VkBuffer vb = scb->vtx_bufs[b] ? scb->vtx_bufs[b]->real_buf : dev->rast.dummy_buf;
                if (scb->last_vs_vbs[b] != vb) { vs_fast_hit = false; break; }
            }
        }
        if (vs_fast_hit) {
            cur_vs_ds = scb->last_vs_ds;
        } else {
            auto get_vb = [&](uint32_t b) -> VkBuffer {
                return ((used_vb_mask & (1u << b)) && scb->vtx_bufs[b]) ? scb->vtx_bufs[b]->real_buf : dev->rast.dummy_buf;
            };
            VkBuffer vbufs[18] = {
                S.clip_vert_buf, cur_idx_rb,
                get_vb(0), get_vb(1), get_vb(2), get_vb(3), get_vb(4), get_vb(5), get_vb(6), get_vb(7),
                dev->rast.vs_ubo_buf,
                dev->rast.vs_ubo_buf,
                dev->rast.mega_meta_buf,
                S.ind_disp_buf,
                dev->rast.batch_push_buf,
                vs_dyn_ubo_real_buf,
                S.tri_setup_buf,
                dev->rast.bindless_mat_buf
            };
            cur_vs_ds = get_cached_ds(0, dev->rast.vs_ds_cache, dev->rast.vs_int_ds, dev->rast.vs_ds_cursor, vbufs, 18, 10, sizeof(SmVsParamsUBO));
            scb->last_vs_ds = cur_vs_ds;
            scb->last_vs_rslot = rslot;
            scb->last_vs_vb_mask = used_vb_mask;
            scb->last_vs_clip_buf = S.clip_vert_buf;
            scb->last_vs_tri_buf = S.tri_setup_buf;
            scb->last_vs_idx_buf = cur_idx_rb;
            scb->last_vs_dyn_buf = vs_dyn_ubo_real_buf;
            for (uint32_t b = 0; b < SM_MAX_VTX_BINDINGS; ++b) scb->last_vs_vbs[b] = vbufs[2u + b];
        }
    }

    VkDescriptorSet cur_gs_ds = VK_NULL_HANDLE, cur_tess_ds = VK_NULL_HANDLE, cur_gs_fin_ds = VK_NULL_HANDLE;
    if (use_tess) {
        VkBuffer tbufs[5] = {
            S.clip_vert_buf, dev->rast.gs_vert_buf, S.ind_disp_buf,
            dev->rast.tess_ubo_buf, dev->rast.tess_patch_buf
        };
        cur_tess_ds = get_cached_ds(-1, dev->rast.gs_ds_cache, dev->rast.gs_int_ds, dev->rast.gs_ds_cursor, tbufs, 5, 3, sizeof(SmTessParamsUBO));
    }
    if (use_gs) {
        VkBuffer gbufs[5] = {
            use_tess_gs ? dev->rast.gs_vert_buf : S.clip_vert_buf,
            use_tess_gs ? S.clip_vert_buf : dev->rast.gs_vert_buf,
            S.ind_disp_buf,
            dev->rast.gs_ubo_buf, S.tile_count_buf
        };
        cur_gs_ds = get_cached_ds(1, dev->rast.gs_ds_cache, dev->rast.gs_int_ds, dev->rast.gs_ds_cursor, gbufs, 5, 3, sizeof(SmGsParamsUBO));
    }
    if (use_mesh) {
        VkBuffer mbufs[5] = {
            dev->rast.mesh_task_buf ? dev->rast.mesh_task_buf : dev->rast.dummy_buf,
            dev->rast.gs_vert_buf,
            S.ind_disp_buf,
            dev->rast.gs_ubo_buf,
            S.tile_count_buf
        };
        cur_gs_ds = get_cached_ds(1, dev->rast.gs_ds_cache, dev->rast.gs_int_ds, dev->rast.gs_ds_cursor, mbufs, 5, 3, sizeof(SmGsParamsUBO));
    }
    if (use_emit) {
        VkBuffer gfbufs[7] = {
            dev->rast.dummy_buf, dev->rast.vs_ubo_buf, S.tile_count_buf,
            S.ind_disp_buf, dev->rast.dummy_buf, dev->rast.dummy_buf, dev->rast.mega_meta_buf
        };
        cur_gs_fin_ds = get_cached_ds(-1, dev->rast.ind_prep_ds_cache, dev->rast.ind_prep_ds, dev->rast.ind_cursor, gfbufs, 7, -1, 0);
    }

    bool use_gs_vbuf = (use_emit && !use_tess_gs);
    VkBuffer active_vert_buf = use_gs_vbuf ? dev->rast.gs_vert_buf : S.clip_vert_buf;
    VkDescriptorSet cur_fs_ds = VK_NULL_HANDLE;
    auto resolve_fs_ds = [&]() -> VkDescriptorSet {
        if (cur_fs_ds != VK_NULL_HANDLE || !(pipe->fs_comp_pipe || occ_active || eff_drect_en)) return cur_fs_ds;
        VkBuffer fbufs[20];
        fbufs[0] = active_vert_buf;
        fbufs[1] = S.tri_setup_buf;
        fbufs[2] = S.vis_buf;
        for (uint32_t r = 0; r < SM_MAX_MRT; ++r)
            fbufs[3 + r] = (col_imgs[r] && col_imgs[r]->attach_buf) ? col_imgs[r]->attach_buf : dev->rast.dummy_buf;
        fbufs[11] = dep_buf;
        fbufs[12] = stn_buf;
        fbufs[13] = dev->rast.fs_ubo_buf;
        fbufs[14] = S.active_tiles_buf;
        fbufs[15] = dev->rast.batch_push_buf;
        fbufs[16] = fs_dyn_ubo_real_buf;
        fbufs[17] = dev->rast.batch_dyn_off_buf;
        fbufs[18] = S.ind_disp_buf;
        fbufs[19] = occ_active ? scb->active_occ_qp->occ_buf : dev->rast.dummy_buf;
        VkImageView eff_sview = (can_direct_img_quad && direct_rt0_view) ? direct_rt0_view : dev->rast.dummy_storage_view;
        cur_fs_ds = get_cached_ds(2, dev->rast.fs_ds_cache, dev->rast.fs_int_ds, dev->rast.fs_ds_cursor, fbufs, 20, 13, sizeof(SmFsParamsUBO), eff_sview);
        return cur_fs_ds;
    };

    VkDescriptorSet cur_bin_ds = VK_NULL_HANDLE;
    VkDescriptorSet cur_fine_ds = VK_NULL_HANDLE;
    auto resolve_bin_fine_ds = [&]() {
        if (vsfs_quad_fused || cur_bin_ds != VK_NULL_HANDLE) return;
        VkBuffer bbufs[10] = {
            active_vert_buf, S.tri_setup_buf, S.tile_count_buf, S.tile_bins_buf,
            S.vis_buf, dep_buf, S.active_tiles_buf, S.ind_disp_buf, hiz_buf, dev->rast.mega_meta_buf
        };
        cur_bin_ds = get_cached_ds(3, dev->rast.bin_ds_cache, dev->rast.bin_ds, dev->rast.bin_ds_cursor, bbufs, 10, -1, 0);
        VkBuffer fnbufs[10] = {bbufs[1], bbufs[2], bbufs[3], bbufs[4], bbufs[5], bbufs[6], bbufs[8], S.ind_disp_buf, stn_buf,
                               occ_active ? scb->active_occ_qp->occ_buf : dev->rast.dummy_buf};
        cur_fine_ds = get_cached_ds(4, dev->rast.fine_ds_cache, dev->rast.fine_ds, dev->rast.fine_ds_cursor, fnbufs, 10, -1, 0);
    };

    VkDescriptorSet cur_dep_ds = VK_NULL_HANDLE;
    auto resolve_dep_ds = [&]() -> VkDescriptorSet {
        if (cur_dep_ds != VK_NULL_HANDLE || !(eff_no_fs && !occ_active && !eff_drect_en)) return cur_dep_ds;
        VkBuffer dbufs[5] = {S.tri_setup_buf, S.vis_buf, dep_buf, S.active_tiles_buf, S.ind_disp_buf};
        cur_dep_ds = get_cached_ds(5, dev->rast.dep_ds_cache, dev->rast.depth_only_ds, dev->rast.dep_ds_cursor, dbufs, 5, -1, 0);
        return cur_dep_ds;
    };

    VkDescriptorSet cur_hiz_ds = VK_NULL_HANDLE;
    auto resolve_hiz_ds = [&]() -> VkDescriptorSet {
        if (cur_hiz_ds != VK_NULL_HANDLE || !(can_batch || (eff_dwrite && can_use_hiz))) return cur_hiz_ds;
        VkBuffer hbufs[5] = {S.active_tiles_buf, dep_buf, hiz_buf, S.ind_disp_buf, S.vis_buf};
        cur_hiz_ds = get_cached_ds(6, dev->rast.hiz_ds_cache, dev->rast.hiz_update_ds, dev->rast.hiz_ds_cursor, hbufs, 5, -1, 0);
        return cur_hiz_ds;
    };

    // v2.0 Step 4.2/4.3: Defer bin/fine/fs/dep/hiz DS resolution to bucket open (!B.active) on batched draws (~50x fewer calls!)
    const bool defer_batched_ds = ((can_batch || occ_direct_ok) && !(is_light_mark || is_light_shade_cand));
    if (!defer_batched_ds) {
        resolve_fs_ds();
        resolve_bin_fine_ds();
        resolve_dep_ds();
        resolve_hiz_ds();
    }

    VkDescriptorSet cur_ind_ds = VK_NULL_HANDLE;
    if (is_indirect) {
        const VkBuffer eff_cnt_rb  = cnt_real_buf ? cnt_real_buf : dev->rast.dummy_buf;
        const VkBuffer eff_cond_rb = cond_real_buf ? cond_real_buf : dev->rast.dummy_buf;
        if (scb->last_ind_ds != VK_NULL_HANDLE &&
            scb->last_ind_rslot == rslot &&
            scb->last_ind_tc_buf == S.tile_count_buf &&
            scb->last_ind_buf == ind_real_buf &&
            scb->last_ind_cnt_buf == eff_cnt_rb &&
            scb->last_ind_cond_buf == eff_cond_rb) {
            cur_ind_ds = scb->last_ind_ds;
        } else {
            VkBuffer ibufs[7] = {
                ind_real_buf, dev->rast.vs_ubo_buf, S.tile_count_buf,
                S.ind_disp_buf, eff_cnt_rb, eff_cond_rb, dev->rast.mega_meta_buf
            };
            cur_ind_ds = get_cached_ds(7, dev->rast.ind_prep_ds_cache, dev->rast.ind_prep_ds, dev->rast.ind_cursor, ibufs, 7, -1, 0);
            scb->last_ind_ds = cur_ind_ds;
            scb->last_ind_rslot = rslot;
            scb->last_ind_tc_buf = S.tile_count_buf;
            scb->last_ind_buf = ind_real_buf;
            scb->last_ind_cnt_buf = eff_cnt_rb;
            scb->last_ind_cond_buf = eff_cond_rb;
        }
    }

    // --- Build bin/fine flags & route batchable draws (opaque + GPU depth-peeling discard!) into Uber-Batcher! ---
    SmDrawFlagInput dfi{};
    dfi.cull_back             = (eff_cull & VK_CULL_MODE_BACK_BIT) != 0u;
    dfi.cull_front            = (eff_cull & VK_CULL_MODE_FRONT_BIT) != 0u;
    dfi.front_cw              = (eff_ff == VK_FRONT_FACE_CLOCKWISE);
    dfi.depth_test            = eff_dtest;
    dfi.needs_stencil_dfail   = needs_stencil_dfail;
    dfi.has_depth_img         = (dep_img != nullptr);
    dfi.depth_op              = (uint32_t)eff_dop;
    dfi.bin_topo_code         = bin_topo_code;
    dfi.depth_clip            = pipe->depth_clip;
    dfi.depth_bias_active     = eff_dbias_active;
    if (eff_dbias_repr == VK_DEPTH_BIAS_REPRESENTATION_FLOAT_EXT) {
        dfi.dbias_repr = SmDepthBiasReprKind::FLOAT;
    } else if (eff_dbias_repr == VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORCE_UNORM_EXT) {
        dfi.dbias_repr = SmDepthBiasReprKind::FORCE_UNORM;
    } else {
        dfi.dbias_repr = SmDepthBiasReprKind::LEAST_REP_FORMAT;
    }
    if (dep_img) {
        if (dep_img->format == VK_FORMAT_D32_SFLOAT || dep_img->format == VK_FORMAT_D32_SFLOAT_S8_UINT)
            dfi.depth_fmt = SmDepthFormatKind::FLOAT32;
        else if (dep_img->format == VK_FORMAT_D16_UNORM || dep_img->format == VK_FORMAT_D16_UNORM_S8_UINT)
            dfi.depth_fmt = SmDepthFormatKind::UNORM16;
    }
    dfi.use_prebin_hiz        = use_prebin_hiz;
    dfi.vs_writes_point_size  = pipe->vs_writes_point_size;
    dfi.direct_2d             = direct_2d;
    dfi.depth_bounds_en       = eff_db_en;
    dfi.pass_msaa             = pass_msaa;
    dfi.pass_msaa_2x          = pass_msaa_2x;
    dfi.last_provoking_vertex = pipe->last_provoking_vertex;
    dfi.indexed               = indexed;
    dfi.prim_restart          = eff_prim_restart;
    dfi.vs_writes_clip_dist   = pipe->vs_writes_clip_dist;
    dfi.vs_clip_count         = pipe->vs_clip_count;
    dfi.vs_writes_cull_dist   = pipe->vs_writes_cull_dist;
    dfi.vs_cull_count         = pipe->vs_cull_count;
    dfi.use_late_z            = use_late_z;
    dfi.blend_peel            = blend_peel;
    dfi.want_fused_depth_m4   = want_fused_depth_m4;
    dfi.poly_non_fill         = poly_non_fill;
    dfi.poly_is_line          = (pipe->polygon_mode == VK_POLYGON_MODE_LINE);
    dfi.gs_or_mesh_prim_id    = (use_gs || use_mesh) && pipe->gs_writes_prim_id;
    dfi.is_line_draw          = is_line_draw;
    dfi.line_mode             = eff_line_mode;
    dfi.line_stipple_en       = eff_line_stipple_en;
    dfi.cons_pad              = cons_pad;
    const SmDrawFlagOutput dfo = sm_build_draw_flags(dfi);
    uint32_t rflags       = dfo.rflags;
    uint32_t rflags2      = dfo.rflags2;
    uint32_t fine_rflags2 = dfo.fine_rflags2;

    // v1.9/v2.0 Multi-FS Coalesced Deferred Lighting Pool (Mark A_p + Shade B_p pairs -> 1 Mega-VS + 1 Bin + 1 In-Register Stencil Fine + 1..8 FS!)
    if (is_light_mark || is_light_shade_cand) {
        auto fill_light_bd = [&](SmBatchedDraw& bd) {
            bd.is_indirect = false;
            bd.ind_prep_ds = VK_NULL_HANDLE;
            bd.ind_buf_bda = 0ULL;
            bd.cnt_buf_bda = 0ULL;
            bd.ind_w_off   = 0xFFFFFFFFu;
            bd.count_w_off = 0xFFFFFFFFu;
            bd.draw_idx    = draw_idx;
        bd.tap_global_draw_id = scb->tap_cur_draw_id;
            bd.tap_global_draw_id = scb->tap_cur_draw_id;
            bd.indexed     = indexed ? 1u : 0u;
            bd.topo_code   = topo_code;
            bd.vs_slot = slot; bd.total_verts = total_verts; bd.total_tris = total_tris;
            bd.tris_per_inst = tris_per_inst; bd.verts_per_inst = verts_per_inst;
            bd.clip_vert_base = 0u; bd.tri_setup_base = 0u;
            bd.bin_rflags  = rflags & ~(8192u | 32768u);
            bd.bin_rflags2 = rflags2 | SM_BIN_F2_NO_CURAST_BYPASS;
            bd.min_db = eff_min_db; bd.max_db = eff_max_db;
            bd.clip_cull_slot = 0u;
            bd.vs_pipe = pipe->vs_comp_pipe;
            bd.vs_layout = pipe->vs_canon_layout ? pipe->vs_canon_layout : pipe->layout->sm_vs_layout;
            bd.sm_set_index = pipe->layout->sm_set_index; bd.vs_ds = cur_vs_ds;
            uint32_t max_s_l = std::min<uint32_t>(pipe->layout->sm_set_index, 8u);
            bd.app_set_mask = scb->gfx_set_mask & ((max_s_l == 8u) ? 0xFFu : ((1u << max_s_l) - 1u));
            for (uint32_t am = bd.app_set_mask; am; ) {
                uint32_t s = (uint32_t)__builtin_ctz(am);
                am &= (am - 1u);
                bd.app_sets[s] = scb->gfx_sets[s];
                uint32_t dc = std::min<uint32_t>(scb->gfx_dyn_counts[s], SmBatchedDraw::MAX_DYN);
                bd.app_dyn_cnt[s] = dc;
                for (uint32_t k = 0; k < dc; ++k) bd.app_dyn_off[s][k] = scb->gfx_dyn_offs[s][k];
            }
            sm_bd_store_push(scb, bd, scb->push_data, scb->push_size);
            bd.fs_dyn_ubo_byte_off = fs_dyn_ubo_byte_off;
            bd.vs_dyn_ubo_byte_off = vs_dyn_ubo_byte_off;
            if (has_cur_mat_entry) {
                bd.mat_pool_idx = (int32_t)scb->batch_mat_pool.size();
                scb->batch_mat_pool.push_back(cur_mat_entry);
                bd.has_mat_entry = true;
            } else {
                bd.mat_pool_idx = -1;
                bd.has_mat_entry = false;
            }
            bd.vs_owner_pipe       = pipe;
            bd.vs_pl = pipe->layout;
            bd.vs_run_key = sm_compute_vs_run_key(bd, scb->batch_push_pool.empty() ? nullptr : scb->batch_push_pool.data());
            bd.vp = vp; bd.sc_x0 = sc_x0; bd.sc_y0 = sc_y0; bd.sc_x1 = sc_x1; bd.sc_y1 = sc_y1;
            bd.dbias_const = eff_dbias_const; bd.dbias_slope = eff_dbias_slope;
            bd.dbias_clamp = eff_dbias_clamp; bd.line_width = eff_line_width;
            bd.idx_bda = 0ULL; bd.idx_byte_off = 0u; bd.idx_first = 0u; bd.idx_max_elem = 0u;
            bd.idx_cache_gen = 0u; bd.idx_type_code = 0u; bd.idx_prim_restart = false;
        };
        auto& L = scb->light_batch;
        const bool eff_dtest_dep = (eff_dtest && dep_img != nullptr);
        const uint32_t l_slot_tpt = sm_slot_max_tris_per_tile(S, tx, ty);
        const uint64_t l_act_vis_cap = L.active
            ? (dev->rast.slot(L.slot_id).vis_cap_px ? dev->rast.slot(L.slot_id).vis_cap_px
                                                    : ((uint64_t)dev->rast.slot(L.slot_id).cur_w * (uint64_t)dev->rast.slot(L.slot_id).cur_h))
            : l_vis_cap_px;
        const uint32_t l_act_kmax = (W > 0u && H > 0u)
            ? std::min<uint32_t>(l_max_pairs, std::min<uint32_t>(63u, (uint32_t)(l_act_vis_cap / ((uint64_t)W * (uint64_t)H)))) : 0u;
        static const bool kLightDiag = (sm_config().perf_diag);
        static std::atomic<uint32_t> s_light_diag_n{0u};
        if (is_light_mark) {
            bool need_lflush = L.active && (
                L.has_pending_mark ||
                L.pairs.size() >= l_act_kmax ||
                L.accum_hits >= l_act_kmax ||
                L.W != W || L.H != H || L.dep_img != dep_img ||
                L.mark_dop != (uint32_t)eff_dop || L.mark_dtest != eff_dtest_dep ||
                L.mark_comm_mode != stn_comm ||
                L.mark_stn_front_cfg != stn_fc_packed || L.mark_stn_back_cfg != stn_bc_packed ||
                L.mark_stn_refs != stn_rf_packed ||
                L.accum_verts + total_verts > std::min(extra_v_base, 2800000u) ||
                L.accum_tris  + total_tris  > std::min(extra_t_base, std::min(l_slot_tpt, 65536u)));
            if (need_lflush) {
                if (kLightDiag && s_light_diag_n.fetch_add(1, std::memory_order_relaxed) < 60u) {
                    fprintf(stderr, "[LightDiag] MARK_FLUSH pairs=%zu/%u hits=%u pend=%d WH=%ux%u->%ux%u dep=%d dop=%u->%u dt=%d->%d comm=%d->%d fc=%08x->%08x bc=%08x->%08x ref=%08x->%08x v=%u+%u t=%u+%u\n",
                            L.pairs.size(), l_act_kmax, L.accum_hits, (int)L.has_pending_mark,
                            L.W, L.H, W, H, (int)(L.dep_img != dep_img),
                            L.mark_dop, (uint32_t)eff_dop, (int)L.mark_dtest, (int)eff_dtest_dep,
                            (int)L.mark_comm_mode, (int)stn_comm,
                            L.mark_stn_front_cfg, stn_fc_packed, L.mark_stn_back_cfg, stn_bc_packed,
                            L.mark_stn_refs, stn_rf_packed,
                            L.accum_verts, total_verts, L.accum_tris, total_tris);
                }
                sm_flush_light_batch(scb);
            }
            if (!L.active) {
                L.active = true;
                L.slot_id = rslot;
                L.has_pending_mark = false;
                L.W = W; L.H = H; L.tx = tx; L.ty = ty;
                L.extra_v_base = extra_v_base; L.extra_t_base = extra_t_base;
                L.dep_img = dep_img;
                for (uint32_t r = 0; r < SM_MAX_MRT; ++r) L.col_imgs[r] = col_imgs[r];
                L.col_count = 0u;
                L.mark_dop = (uint32_t)eff_dop;
                L.mark_dtest = eff_dtest_dep;
                L.mark_comm_mode = stn_comm;
                L.mark_stn_front_cfg = stn_fc_packed;
                L.mark_stn_back_cfg  = stn_bc_packed;
                L.mark_stn_refs      = stn_rf_packed;
                L.mark_vert_stride   = pipe->vert_stride_vec4;
                L.shade_vert_stride  = 2u;
                L.shade_dtest        = false;
                L.shade_dtest_mask   = 0ULL;
                L.fs_mats.clear();
                L.pairs.clear();
                L.accum_verts = 0u;
                L.accum_tris  = 0u;
                L.accum_hits  = 0u;
            } else {
                L.mark_vert_stride = std::max(L.mark_vert_stride, pipe->vert_stride_vec4);
            }
            fill_light_bd(L.pending_mark);
            L.has_pending_mark = true;
            L.accum_verts += total_verts;
            L.accum_tris  += total_tris;
            return;
        } else {
            float cur_bc[4];
            for (int k = 0; k < 4; ++k)
                cur_bc[k] = ((dmask & (1u << 4u)) && scb->has_dyn_blend_const) ? scb->dyn_blend_const[k] : pipe->blend_constants[k];
            const uint32_t eff_max_pairs = l_act_kmax;
            VkPipelineLayout cur_l_fpl = pipe->fs_canon_layout ? pipe->fs_canon_layout : pipe->layout->sm_fs_layout;
            auto light_mat_matches = [&](const SmCommandBuffer::SmLightFsMat& fm) -> bool {
                const SmPipeline* lp = fm.fs_owner_pipe;
                bool lpipe_compat = (lp == pipe);
                if (!lpipe_compat && lp && lp->fs_comp_pipe == pipe->fs_comp_pipe && fm.fs_layout == cur_l_fpl &&
                    lp->layout->sm_set_index == pipe->layout->sm_set_index &&
                    lp->fs_used_set_mask == pipe->fs_used_set_mask &&
                    lp->fs_bindless_set_mask == pipe->fs_bindless_set_mask &&
                    lp->fs_bindless_ok == pipe->fs_bindless_ok &&
                    lp->fs_uses_push_constants == pipe->fs_uses_push_constants &&
                    lp->fs_batched_push_ok == pipe->fs_batched_push_ok &&
                    lp->fs_batched_dyn_ubo_ok == pipe->fs_batched_dyn_ubo_ok &&
                    lp->fs_dyn_ubo_set == pipe->fs_dyn_ubo_set &&
                    lp->fs_dyn_ubo_slot == pipe->fs_dyn_ubo_slot &&
                    lp->logic_op_enable == pipe->logic_op_enable &&
                    memcmp(lp->blend_enable, pipe->blend_enable, sizeof(lp->blend_enable)) == 0 &&
                    memcmp(lp->src_color_blend, pipe->src_color_blend, sizeof(lp->src_color_blend)) == 0 &&
                    memcmp(lp->dst_color_blend, pipe->dst_color_blend, sizeof(lp->dst_color_blend)) == 0 &&
                    memcmp(lp->color_blend_op, pipe->color_blend_op, sizeof(lp->color_blend_op)) == 0 &&
                    memcmp(lp->src_alpha_blend, pipe->src_alpha_blend, sizeof(lp->src_alpha_blend)) == 0 &&
                    memcmp(lp->dst_alpha_blend, pipe->dst_alpha_blend, sizeof(lp->dst_alpha_blend)) == 0 &&
                    memcmp(lp->alpha_blend_op, pipe->alpha_blend_op, sizeof(lp->alpha_blend_op)) == 0 &&
                    memcmp(lp->color_write_mask, pipe->color_write_mask, sizeof(lp->color_write_mask)) == 0) {
                    lpipe_compat = true;
                }
                if (!lpipe_compat || fm.fs_pipe != pipe->fs_comp_pipe ||
                    fm.fs_layout != cur_l_fpl || fm.fs_ds != cur_fs_ds ||
                    memcmp(fm.shade_blend_const, cur_bc, 16) != 0) return false;
                uint32_t nbl = pipe->fs_used_set_mask & ~pipe->fs_bindless_set_mask;
                for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 8u; ++s) {
                    if (!(nbl & (1u << s))) continue;
                    bool ma = (fm.fs_app_set_mask & (1u << s)) != 0u;
                    bool mb = (scb->gfx_set_mask & (1u << s)) != 0u;
                    if (ma != mb) return false;
                    if (ma) {
                        if (fm.fs_app_sets[s] != scb->gfx_sets[s] || fm.fs_app_dyn_cnt[s] != scb->gfx_dyn_counts[s]) return false;
                        for (uint32_t k = 0; k < scb->gfx_dyn_counts[s] && k < SmBatchedDraw::MAX_DYN; ++k) {
                            if (pipe->fs_batched_dyn_ubo_ok && s == pipe->fs_dyn_ubo_set && k == pipe->fs_dyn_ubo_slot) continue;
                            if (fm.fs_app_dyn_off[s][k] != scb->gfx_dyn_offs[s][k]) return false;
                        }
                    }
                }
                if (pipe->fs_uses_push_constants && !pipe->fs_batched_push_ok) {
                    uint32_t psz = std::min<uint32_t>(scb->push_size, 256u);
                    if (fm.fs_push_size != psz || (psz > 0 && memcmp(fm.fs_push_data, scb->push_data, psz) != 0))
                        return false;
                }
                return true;
            };
            auto blend_src_indep_dst = [](VkBlendFactor f) -> bool {
                return f != VK_BLEND_FACTOR_DST_COLOR && f != VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR &&
                       f != VK_BLEND_FACTOR_DST_ALPHA && f != VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA &&
                       f != VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
            };
            auto pipe_blend_additive_comm = [&](const SmPipeline* p) -> bool {
                if (!p || p->logic_op_enable || p->fs_sem.has_side_effects()) return false;
                for (uint32_t r = 0; r < num_col && r < SM_MAX_MRT; ++r) {
                    if (!col_imgs[r] || (p->color_write_mask[r] & 0xFu) == 0u) continue;
                    if (!p->blend_enable[r]) return false;
                    if ((p->color_write_mask[r] & 7u) != 0u) {
                        if (p->color_blend_op[r] != VK_BLEND_OP_ADD ||
                            p->dst_color_blend[r] != VK_BLEND_FACTOR_ONE ||
                            !blend_src_indep_dst(p->src_color_blend[r])) return false;
                    }
                    if ((p->color_write_mask[r] & 8u) != 0u) {
                        if (p->alpha_blend_op[r] != VK_BLEND_OP_ADD ||
                            p->dst_alpha_blend[r] != VK_BLEND_FACTOR_ONE ||
                            !blend_src_indep_dst(p->src_alpha_blend[r])) return false;
                    }
                }
                return true;
            };
            bool shade_compat = (L.active && L.has_pending_mark &&
                                 L.W == W && L.H == H && L.dep_img == dep_img &&
                                 L.pairs.size() < eff_max_pairs &&
                                 L.accum_hits + l_cur_hits <= eff_max_pairs &&
                                 L.accum_verts + total_verts <= std::min(extra_v_base, 2800000u) &&
                                 L.accum_tris  + total_tris  <= std::min(extra_t_base, std::min(l_slot_tpt, 65536u)));
            bool need_new_mat = L.pairs.empty();
            uint32_t cur_mat_id = 0u;
            if (shade_compat && !L.pairs.empty()) {
                bool base_state_ok = ((!eff_dtest_dep || !L.shade_dtest || L.shade_dop == (uint32_t)eff_dop) &&
                                      L.shade_stn_front_cfg == stn_fc_packed && L.shade_stn_back_cfg == stn_bc_packed &&
                                      L.shade_stn_refs == stn_rf_packed);
                if (base_state_ok) {
                    for (uint32_t r = 0; r < SM_MAX_MRT; ++r) {
                        if (L.col_imgs[r] != col_imgs[r]) { base_state_ok = false; break; }
                    }
                }
                if (!base_state_ok || L.fs_mats.empty()) {
                    if (kLightDiag && s_light_diag_n.fetch_add(1, std::memory_order_relaxed) < 60u) {
                        bool col_diff = false;
                        for (uint32_t r = 0; r < SM_MAX_MRT; ++r) if (L.col_imgs[r] != col_imgs[r]) col_diff = true;
                        fprintf(stderr, "[LightDiag] SHADE_STATE_SPLIT pairs=%zu dop=%u->%u dt=%d->%d fc=%08x->%08x bc=%08x->%08x ref=%08x->%08x col=%d\n",
                                L.pairs.size(), L.shade_dop, (uint32_t)eff_dop, (int)L.shade_dtest, (int)eff_dtest_dep,
                                L.shade_stn_front_cfg, stn_fc_packed, L.shade_stn_back_cfg, stn_bc_packed,
                                L.shade_stn_refs, stn_rf_packed, (int)col_diff);
                    }
                    shade_compat = false;
                } else if (light_mat_matches(L.fs_mats.back())) {
                    cur_mat_id = (uint32_t)(L.fs_mats.size() - 1u);
                    need_new_mat = false;
                } else {
                    // v2.0 Strike 5.8: Multi-FS Commutative-Additive DeferredLightBatch!
                    // Only append new mat_id (= L.fs_mats.size()) so pairs have strictly non-decreasing mat_id!
                    static const bool kNoMultiFsLight = (sm_config().no_multifs_light);
                    if (!kNoMultiFsLight && L.fs_mats.size() < SmCommandBuffer::SM_LIGHT_MAX_MATS &&
                        pipe_blend_additive_comm(L.fs_mats[0].fs_owner_pipe) &&
                        pipe_blend_additive_comm(pipe)) {
                        need_new_mat = true;
                        cur_mat_id = (uint32_t)L.fs_mats.size();
                    } else {
                        if (kLightDiag && s_light_diag_n.fetch_add(1, std::memory_order_relaxed) < 60u) {
                            fprintf(stderr, "[LightDiag] SHADE_MAT_SPLIT pairs=%zu mats=%zu add0=%d add1=%d\n",
                                    L.pairs.size(), L.fs_mats.size(),
                                    (int)pipe_blend_additive_comm(L.fs_mats[0].fs_owner_pipe),
                                    (int)pipe_blend_additive_comm(pipe));
                        }
                        shade_compat = false;
                    }
                }
            }
            if (!shade_compat && L.active && L.has_pending_mark && !L.pairs.empty() &&
                L.W == W && L.H == H && L.dep_img == dep_img && eff_max_pairs >= 1u &&
                L.pending_mark.total_verts + total_verts <= std::min(extra_v_base, 2800000u) &&
                L.pending_mark.total_tris  + total_tris  <= std::min(extra_t_base, 65536u)) {
                // v2.0 Strike 5.6: Zero-Spill FS-Switch Preservation!
                // Flush prior L.pairs cleanly with um=0 (0 HBM3 stencil writeback!), then pair saved_mark
                // with this new-FS Shade draw as pair #0 of a fresh DeferredLightBatch (eliminates MegaBatch stnc=1)!
                SmBatchedDraw saved_mark = std::move(L.pending_mark);
                uint32_t s_slot = L.slot_id, s_W = L.W, s_H = L.H, s_tx = L.tx, s_ty = L.ty;
                uint32_t s_evb = L.extra_v_base, s_etb = L.extra_t_base;
                SmImage* s_dep = L.dep_img;
                uint32_t s_mdop = L.mark_dop, s_mfc = L.mark_stn_front_cfg, s_mbc = L.mark_stn_back_cfg;
                uint32_t s_mref = L.mark_stn_refs, s_mvs = saved_mark.vs_owner_pipe ? saved_mark.vs_owner_pipe->vert_stride_vec4 : L.mark_vert_stride;
                bool     s_mdt = L.mark_dtest, s_mcm = L.mark_comm_mode;
                L.has_pending_mark = false;
                sm_flush_light_batch(scb);
                L.active = true;
                L.slot_id = s_slot;
                L.W = s_W; L.H = s_H; L.tx = s_tx; L.ty = s_ty;
                L.extra_v_base = s_evb; L.extra_t_base = s_etb;
                L.dep_img = s_dep;
                for (uint32_t r = 0; r < SM_MAX_MRT; ++r) L.col_imgs[r] = nullptr;
                L.col_count = 0u;
                L.mark_dop = s_mdop; L.mark_dtest = s_mdt; L.mark_comm_mode = s_mcm;
                L.mark_stn_front_cfg = s_mfc; L.mark_stn_back_cfg = s_mbc; L.mark_stn_refs = s_mref;
                L.mark_vert_stride = s_mvs;
                L.shade_vert_stride = 2u;
                L.shade_dtest = false;
                L.shade_dtest_mask = 0ULL;
                L.fs_mats.clear();
                L.pairs.clear();
                L.pending_mark = std::move(saved_mark);
                L.has_pending_mark = true;
                L.accum_verts = L.pending_mark.total_verts;
                L.accum_tris  = L.pending_mark.total_tris;
                L.accum_hits  = 0u;
                shade_compat = true;
                need_new_mat = true;
                cur_mat_id = 0u;
            }
            if (shade_compat) {
                if (L.pairs.empty()) {
                    for (uint32_t r = 0; r < SM_MAX_MRT; ++r) L.col_imgs[r] = col_imgs[r];
                    L.shade_dop           = (uint32_t)eff_dop;
                    L.shade_dtest         = eff_dtest_dep;
                    L.shade_dtest_mask    = eff_dtest_dep ? 1ULL : 0ULL;
                    L.shade_stn_front_cfg = stn_fc_packed;
                    L.shade_stn_back_cfg  = stn_bc_packed;
                    L.shade_stn_refs      = stn_rf_packed;
                    L.shade_vert_stride   = pipe->vert_stride_vec4;
                    need_new_mat = true;
                    cur_mat_id = 0u;
                } else {
                    if (eff_dtest_dep) {
                        if (!L.shade_dtest) { L.shade_dtest = true; L.shade_dop = (uint32_t)eff_dop; }
                        L.shade_dtest_mask |= (1ULL << L.pairs.size());
                    }
                    L.shade_vert_stride = std::max(L.shade_vert_stride, pipe->vert_stride_vec4);
                }
                if (need_new_mat) {
                    SmCommandBuffer::SmLightFsMat fm{};
                    fm.fs_owner_pipe       = pipe;
                    fm.fs_pipe             = pipe->fs_comp_pipe;
                    fm.fs_layout           = cur_l_fpl;
                    fm.fs_ds               = cur_fs_ds;
                    fm.fs_sm_set_index     = pipe->layout->sm_set_index;
                    fm.fs_app_set_mask     = scb->gfx_set_mask;
                    for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 8u; ++s) {
                        fm.fs_app_sets[s]    = scb->gfx_sets[s];
                        fm.fs_app_dyn_cnt[s] = scb->gfx_dyn_counts[s];
                        for (uint32_t k = 0; k < scb->gfx_dyn_counts[s] && k < SmBatchedDraw::MAX_DYN; ++k) fm.fs_app_dyn_off[s][k] = scb->gfx_dyn_offs[s][k];
                    }
                    fm.fs_push_size = std::min<uint32_t>(scb->push_size, 256u);
                    if (fm.fs_push_size > 0) memcpy(fm.fs_push_data, scb->push_data, fm.fs_push_size);
                    fm.fs_slot = slot;
                    memcpy(fm.shade_blend_const, cur_bc, 16);
                    write_fs_ubo_to_slot(slot, 0u, 0u, 0u, false, 0u, 0u, &fm.fs_ubo_cpu);
                    cur_mat_id = (uint32_t)L.fs_mats.size();
                    L.fs_mats.push_back(fm);
                }
                L.pairs.emplace_back();
                L.pairs.back().mark = L.pending_mark;
                fill_light_bd(L.pairs.back().shade);
                L.pairs.back().mat_id = (uint8_t)cur_mat_id;
                L.has_pending_mark = false;
                L.accum_verts += total_verts;
                L.accum_tris  += total_tris;
                L.accum_hits  += l_cur_hits;
                if (L.pairs.size() >= eff_max_pairs || L.accum_hits >= eff_max_pairs) sm_flush_light_batch(scb);
                return;
            }
            // Incompatible Shade draw: flush prior pairs + pending_mark to HBM3 stencil, then execute this Shade draw normally!
            sm_flush_light_batch(scb);
        }
    }

    if (can_batch || occ_direct_ok) {
        if (scb->light_batch.active) sm_flush_light_batch(scb);
        if (!occ_direct_ok && scb->occ_batch.active) sm_flush_one_batch(scb, scb->occ_batch);
        uint64_t fhash = 1469598103934665603ULL;
        auto mix64 = [&](uint64_t v) { fhash ^= v; fhash *= 1099511628211ULL; };
        mix64((uint64_t)(uintptr_t)(occ_direct_ok ? (void*)scb->active_occ_qp : (void*)(eff_no_fs ? VK_NULL_HANDLE : pipe->fs_comp_pipe)));
        mix64((uint64_t)rslot | ((uint64_t)occ_direct_ok << 32u));
        mix64((uint64_t)(uintptr_t)S.clip_vert_buf);
        mix64((uint64_t)(uintptr_t)S.vis_buf);
        mix64((uint64_t)(uintptr_t)dep_buf);
        mix64((uint64_t)(uintptr_t)stn_buf);
        mix64((uint64_t)(uintptr_t)hiz_buf);
        if (!eff_no_fs) {
            mix64(num_col);
            for (uint32_t r = 0; r < num_col; ++r)
                mix64((uint64_t)(uintptr_t)(col_imgs[r] ? col_imgs[r]->attach_buf : VK_NULL_HANDLE));
            mix64((uint64_t)(uintptr_t)fs_dyn_ubo_real_buf);
        }
        mix64(((uint64_t)eff_dwrite << 1) | ((uint64_t)can_use_hiz << 2) | ((uint64_t)eff_dop << 3) |
              ((uint64_t)eff_stest << 16) |
              ((uint64_t)(!eff_no_fs && pipe->fs_has_discard) << 17) | ((uint64_t)eff_db_en << 18) |
              ((uint64_t)batchable_blend << 19) | ((uint64_t)eff_dtest << 20) |
              ((uint64_t)(pipe->vs_writes_clip_dist ? pipe->vs_clip_count : 0u) << 24));
        if (batchable_blend) {
            for (uint32_t r = 0; r < SM_MAX_MRT; ++r) {
                mix64(((uint64_t)pipe->blend_enable[r]) | ((uint64_t)pipe->src_color_blend[r] << 1) |
                      ((uint64_t)pipe->dst_color_blend[r] << 6) | ((uint64_t)pipe->color_blend_op[r] << 11) |
                      ((uint64_t)pipe->src_alpha_blend[r] << 14) | ((uint64_t)pipe->dst_alpha_blend[r] << 19) |
                      ((uint64_t)pipe->alpha_blend_op[r] << 24));
            }
            for (int k = 0; k < 4; ++k) {
                float bc = ((dmask & (1u << 4u)) && scb->has_dyn_blend_const) ? scb->dyn_blend_const[k] : pipe->blend_constants[k];
                uint32_t bcu = 0; memcpy(&bcu, &bc, 4); mix64(bcu);
            }
        }
        if (eff_db_en) {
            uint32_t mb0 = 0, mb1 = 0; memcpy(&mb0, &eff_min_db, 4); memcpy(&mb1, &eff_max_db, 4);
            mix64(((uint64_t)mb0 << 32) | mb1);
        }
        if (eff_stest) {
            mix64(stn_fc_packed);
            mix64(stn_bc_packed);
            mix64(stn_rf_packed);
        }
        if (!eff_no_fs && pipe->fs_comp_pipe) {
            VkPipelineLayout eff_fs_pl = pipe->fs_canon_layout ? pipe->fs_canon_layout : pipe->layout->sm_fs_layout;
            mix64((uint64_t)(uintptr_t)eff_fs_pl);
            uint32_t eff_non_bl_mask = pipe->fs_used_set_mask & ~pipe->fs_bindless_set_mask;
            mix64((uint64_t)(scb->gfx_set_mask & eff_non_bl_mask));
            for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 8u; ++s) {
                if (!(eff_non_bl_mask & (1u << s))) continue; // v1.3 Cross-Material Bindless Mega-Batching!
                if (scb->gfx_set_mask & (1u << s)) {
                    mix64((uint64_t)(uintptr_t)scb->gfx_sets[s]);
                    mix64(scb->gfx_dyn_counts[s]);
                    for (uint32_t k = 0; k < scb->gfx_dyn_counts[s]; ++k) {
                        if (pipe->fs_batched_dyn_ubo_ok && s == pipe->fs_dyn_ubo_set && k == pipe->fs_dyn_ubo_slot) continue;
                        mix64(scb->gfx_dyn_offs[s][k]);
                    }
                }
            }
            if (pipe->fs_uses_push_constants && !pipe->fs_batched_push_ok && scb->push_size > 0) {
                mix64(scb->push_size);
                for (uint32_t p = 0; p < scb->push_size; p += 4) {
                    uint32_t w = 0; memcpy(&w, scb->push_data + p, std::min(4u, scb->push_size - p)); mix64(w);
                }
            }
            for (uint32_t r = 0; r < num_col; ++r) mix64(pipe->color_write_mask[r]);
        }

        // v1.4 Render-Pass Multi-Bucket Opaque-First / Discard-Second Coalescing Pool + Nanite Multi-FS
        //   AND Strict-Order Multi-FS BlendPeel Pool (coalesces heterogeneous blended decals/UI in exact API order!)
        static const bool kEnableRpReorder   = (!sm_config().no_rp_reorder);
        static const bool kEnableNaniteBlend = (!sm_config().no_nanite_blend);
        static const bool kEnableRoPainter   = (!sm_config().no_ro_painter);
        bool stn_writes = eff_stest && dep_img && dep_img->has_stencil && (stn_can_write(eff_sf) || stn_can_write(eff_sb));
        bool stn_reorder_ok = !eff_stest || !stn_writes ||
                              (stencil_batch_ok && eff_sf.compareOp == VK_COMPARE_OP_ALWAYS && eff_sb.compareOp == VK_COMPARE_OP_ALWAYS);
        bool reorder_ok = kEnableRpReorder && pass_msaa == 1u && pers_mega && !batchable_blend && stn_reorder_ok &&
                          ((eff_dwrite && depth_ordered_op) || equal_prepass_op);
        const uint32_t b_num_tiles = tx * ty;
        const uint32_t b_max_mats = (b_num_tiles > 0u && S.cap_active_tiles > b_num_tiles)
                                    ? std::min<uint32_t>(SM_NANITE_MAX_MATS, (S.cap_active_tiles / b_num_tiles) - 1u) : 0u;
        static const bool kEnableNaniteIndBlend = (sm_config().nanite_ind_blend);
        static const bool kOptV8RoStnBlend = (!sm_config().no_opt_v8);
        const bool m4_blend_pool_ok = (dev->has_bda && sm_get_raster_path_mode() != SmRasterPathMode::REFERENCE &&
                                       pipe->fs_fused_blend_ok && !pipe->fs_writes_depth &&
                                       !pipe->fs_sem.has_side_effects() &&
                                       (!sm_config().no_fused_blend));
        const bool dw_m4_blend_ok = (eff_dtest && eff_dwrite && m4_blend_pool_ok);
        bool blend_pool_ok = kEnableNaniteBlend && (pass_msaa == 1u || m4_blend_pool_ok) && pers_mega && batchable_blend &&
                             (!eff_stest || (kOptV8RoStnBlend && !stn_writes) || m4_blend_pool_ok) &&
                             (!(!is_indirect && total_tris >= 512u) || m4_blend_pool_ok) &&
                             (kEnableNaniteIndBlend || !(eff_dtest && (is_indirect || total_tris >= 32u)) || dw_m4_blend_ok || (m4_blend_pool_ok && !eff_dwrite)) &&
                             pipe->fs_comp_pipe != VK_NULL_HANDLE && !dev->rast.hiz_update_ds.empty() && b_max_mats >= 2u;
        uint32_t ro_rt_mask = 0u;
        uint32_t ro_wm_sig = 0u;
        for (uint32_t r = 0; r < num_col && r < 8u; ++r) {
            if (col_imgs[r] && (pipe->color_write_mask[r] & 0xFu) != 0u) {
                ro_rt_mask |= (1u << r);
                ro_wm_sig  |= ((pipe->color_write_mask[r] & 0xFu) << (r * 4u));
            }
        }
        bool ro_dop_ok = (!eff_dtest || dep_img == nullptr || depth_ordered_op ||
                          eff_dop == VK_COMPARE_OP_ALWAYS || eff_dop == VK_COMPARE_OP_EQUAL);
        bool ro_painter_pool_ok = kEnableRoPainter && kEnableNaniteBlend && pass_msaa == 1u && pers_mega && !any_blend && !batchable_blend &&
                                  !eff_dwrite && ro_dop_ok && !eff_stest && !pipe->fs_has_discard && !eff_no_fs &&
                                  !pipe->logic_op_enable && ro_wm_sig != 0u &&
                                  pipe->fs_comp_pipe != VK_NULL_HANDLE && !dev->rast.hiz_update_ds.empty() && b_max_mats >= 2u;
        uint32_t max_k = pers_mega ? SM_MEGA_MAX_DRAWS : 255u;
        SmDrawBatch* Bptr = nullptr;
        if (occ_direct_ok) {
            auto& OB = scb->occ_batch;
            bool will_ind = OB.is_indirect || is_indirect;
            bool compat = OB.active && OB.is_occ_direct && OB.occ_qp == scb->active_occ_qp &&
                          OB.fs_state_hash == fhash && OB.W == W && OB.H == H && OB.slot_id == rslot &&
                          OB.draws.size() < 512u &&
                          (will_ind ||
                           (OB.accum_verts + total_verts <= std::min(extra_v_base, 2800000u) &&
                            OB.accum_tris  + total_tris  <= std::min(extra_t_base, 1200000u)));
            if (OB.active && !compat) sm_flush_one_batch(scb, OB);
            Bptr = &OB;
        } else if (reorder_ok) {
            uint64_t pkey = pkey_pre;
            scb->rp_pool_key = pkey;
            scb->rp_pool_reorderable = true;
            const uint32_t nbk = (uint32_t)scb->rp_buckets.size();
            uint32_t hit_idx = UINT32_MAX;
            if (!scb->force_new_mdi_bucket) {
                if (scb->rp_last_bk < nbk && scb->rp_bucket_hash[scb->rp_last_bk] == fhash && scb->rp_bucket_slot[scb->rp_last_bk] == rslot) {
                    auto& bk = scb->rp_buckets[scb->rp_last_bk];
                    if (bk.active && !bk.is_mdi_gpu_compact && bk.W == W && bk.H == H) hit_idx = scb->rp_last_bk;
                }
                if (hit_idx == UINT32_MAX) {
                    for (uint32_t bi = 0; bi < nbk; ++bi) {
                        if (scb->rp_bucket_hash[bi] == fhash && scb->rp_bucket_slot[bi] == rslot) {
                            auto& bk = scb->rp_buckets[bi];
                            if (bk.active && !bk.is_mdi_gpu_compact && bk.W == W && bk.H == H) { hit_idx = bi; break; }
                        }
                    }
                }
            }
            if (hit_idx != UINT32_MAX) {
                auto& bk = scb->rp_buckets[hit_idx];
                bool will_ind = bk.is_indirect || is_indirect;
                bool bk_full = (bk.draws.size() >= max_k) ||
                               (!will_ind && (bk.accum_verts + total_verts > std::min(extra_v_base, 2800000u) ||
                                              bk.accum_tris  + total_tris  > std::min(extra_t_base, 1200000u)));
                if (bk_full) {
                    scb->rp_pool_draws -= std::min(scb->rp_pool_draws, (uint32_t)bk.draws.size());
                    sm_flush_one_batch(scb, bk);
                }
                scb->rp_last_bk = hit_idx;
                Bptr = &bk;
            }
            bool is_new_bk = false;
            if (!Bptr) {
                uint32_t nidx = (uint32_t)scb->rp_buckets.size();
                if (!scb->rp_bucket_pool.empty()) {
                    scb->rp_buckets.push_back(std::move(scb->rp_bucket_pool.back()));
                    scb->rp_bucket_pool.pop_back();
                } else {
                    scb->rp_buckets.emplace_back();
                }
                if (nidx < 256u) { scb->rp_bucket_hash[nidx] = fhash; scb->rp_bucket_slot[nidx] = rslot; }
                scb->rp_last_bk = nidx;
                Bptr = &scb->rp_buckets.back();
                Bptr->active = false;
                is_new_bk = true;
            }
            scb->rp_pool_draws++;
            if (wave_on) {
                if (!(!eff_no_fs && pipe->fs_has_discard)) {
                    if (rslot == scb->wave_rp_slot_op) {
                        scb->wave_rp_op_dep_draws++;
                        if (!(eff_no_fs || !pipe->fs_comp_pipe) && is_new_bk) scb->wave_rp_op_col_mats++;
                    }
                } else if (rslot == scb->wave_rp_slot_disc) {
                    scb->wave_rp_disc_draws++;
                    if (is_new_bk) scb->wave_rp_disc_mats++;
                }
            }
        } else if (blend_pool_ok || ro_painter_pool_ok) {
            if (scb->batch.active || !scb->rp_buckets.empty()) sm_flush_draw_batch(scb, false);
            constexpr uint32_t kFineMask = SM_RFLAG_FINE_KEY_MASK;
            uint64_t bkey = 1469598103934665603ULL;
            auto bmix = [&](uint64_t v) { bkey ^= v; bkey *= 1099511628211ULL; };
            // For batchable_blend (bpeel k=6 / Wave 3G Mode 4 runs), each material/run has its own FS pipe, depth/stencil state & UBO!
            // Only ro_painter (single highest-tid winner per pixel) requires matching RT/write-mask signatures!
            const bool m4_hetero_ok = batchable_blend && m4_blend_pool_ok;
            bmix((uint64_t)batchable_blend |
                 ((uint64_t)m4_hetero_ok << 3) |
                 (m4_hetero_ok ? 0ULL : (((uint64_t)eff_dwrite << 1) | ((uint64_t)eff_stest << 2))) |
                 ((uint64_t)pass_msaa << 4) |
                 ((uint64_t)num_col << 24) |
                 (batchable_blend ? 0ULL : (((uint64_t)ro_rt_mask << 8) | ((uint64_t)ro_wm_sig << 32))));
            for (uint32_t r = 0; r < num_col; ++r) bmix((uint64_t)(uintptr_t)col_imgs[r]);
            bmix(((uint64_t)W << 32) | H);
            bmix((uint64_t)rslot);
            bmix((uint64_t)(uintptr_t)S.clip_vert_buf);
            bmix((uint64_t)(uintptr_t)S.vis_buf);
            bmix((uint64_t)(uintptr_t)dep_buf);
            bmix((uint64_t)(uintptr_t)stn_buf);
            bmix((uint64_t)(uintptr_t)hiz_buf);
            bmix((uint64_t)(uintptr_t)dep_img);
            if (!m4_hetero_ok) {
                bmix(((uint64_t)eff_dtest << 0) | ((uint64_t)(rflags & kFineMask) << 1) | ((uint64_t)fine_rflags2 << 32));
                bmix((uint64_t)eff_stest);
                if (eff_stest) {
                    bmix(stn_fc_packed);
                    bmix(stn_bc_packed);
                    bmix(stn_rf_packed);
                }
                if (eff_db_en) {
                    uint32_t mb0 = 0, mb1 = 0; memcpy(&mb0, &eff_min_db, 4); memcpy(&mb1, &eff_max_db, 4);
                    bmix(((uint64_t)mb0 << 32) | mb1);
                }
            } else {
                bmix((uint64_t)(rflags & 32768u));
            }
            int mi = -1;
            if (!scb->blend_mats.empty() && scb->blend_pool_key == bkey) {
                for (int idx = 0; idx < (int)scb->blend_mats.size(); ++idx) {
                    if (scb->blend_mats[idx].active && scb->blend_mats[idx].fs_state_hash == fhash &&
                        scb->blend_mats[idx].W == W && scb->blend_mats[idx].H == H) { mi = idx; break; }
                }
            }
            bool will_ind = scb->blend_any_ind || is_indirect;
            bool need_bflush = !scb->blend_mats.empty() && (
                scb->blend_pool_key != bkey ||
                scb->blend_order.size() >= max_k ||
                (mi < 0 && scb->blend_mats.size() >= b_max_mats) ||
                (!will_ind && (scb->blend_accum_verts + total_verts > std::min(extra_v_base, 2800000u) ||
                               scb->blend_accum_tris  + total_tris  > std::min(extra_t_base, 1200000u))));
            if (need_bflush) {
                sm_flush_draw_batch(scb, false);
                mi = -1;
            }
            if (mi < 0) {
                mi = (int)scb->blend_mats.size();
                if (!scb->blend_mat_pool.empty()) {
                    scb->blend_mats.push_back(std::move(scb->blend_mat_pool.back()));
                    scb->blend_mat_pool.pop_back();
                    scb->blend_mats.back().active = false;
                } else {
                    scb->blend_mats.emplace_back();
                }
            }
            scb->blend_pool_key = bkey;
            Bptr = &scb->blend_mats[mi];
            scb->blend_order.emplace_back((uint16_t)mi, (uint16_t)Bptr->draws.size());
            scb->blend_accum_verts += total_verts;
            scb->blend_accum_tris  += total_tris;
            if (is_indirect) scb->blend_any_ind = true;
        } else {
            if (!scb->rp_buckets.empty() || !scb->blend_mats.empty()) sm_flush_draw_batch(scb, false);
            auto& B = scb->batch;
            bool ind_mismatch = (!pers_mega && B.is_indirect != is_indirect);
            bool will_be_ind  = B.is_indirect || is_indirect;
            const uint32_t b_tri_cap = std::min(extra_t_base, 1200000u);
            bool need_flush = B.active && (ind_mismatch || B.fs_state_hash != fhash || B.W != W || B.H != H ||
                              B.draws.size() >= max_k ||
                              (!will_be_ind && (B.accum_verts + total_verts > std::min(extra_v_base, 2800000u) ||
                                                B.accum_tris  + total_tris  > b_tri_cap)));
            if (need_flush) {
                if (g_sm_diag_en) {
                    resolve_bin_fine_ds(); resolve_fs_ds(); resolve_dep_ds();
                    if (ind_mismatch) g_sm_prof.brk_ind.fetch_add(1, std::memory_order_relaxed);
                    else if (B.draws.size() >= max_k || (!will_be_ind && (B.accum_verts + total_verts > std::min(extra_v_base, 2800000u) || B.accum_tris + total_tris > b_tri_cap)))
                        g_sm_prof.brk_cap.fetch_add(1, std::memory_order_relaxed);
                    else if ((B.fs_owner_pipe ? B.fs_owner_pipe->fs_comp_pipe : VK_NULL_HANDLE) != (eff_no_fs ? VK_NULL_HANDLE : pipe->fs_comp_pipe)) {
                        g_sm_prof.brk_fspipe.fetch_add(1, std::memory_order_relaxed);
                        static std::atomic<int> brk_fsp_log{0};
                        if (brk_fsp_log.fetch_add(1, std::memory_order_relaxed) < 20) {
                            fprintf(stderr, "[BRK-FSPIPE] blend=%d dtest=%d dwr=%d dop=%d stest=%d stn_wr=%d disc=%d ind=%d tris=%u ro_ok=%d bl_ok=%d reord=%d nrts=%u p_m=%d\n",
                                    (int)batchable_blend, (int)eff_dtest, (int)eff_dwrite, (int)eff_dop,
                                    (int)eff_stest, (int)stn_writes, (int)(!eff_no_fs && pipe->fs_has_discard),
                                    (int)is_indirect, total_tris, (int)ro_painter_pool_ok, (int)blend_pool_ok,
                                    (int)reorder_ok, num_col, (int)pers_mega);
                        }
                    }
                    else if (B.bin_ds != cur_bin_ds || B.fine_ds != cur_fine_ds || (!eff_no_fs ? (B.fs_ds != cur_fs_ds) : (B.dep_ds != cur_dep_ds)) || B.W != W || B.H != H)
                        g_sm_prof.brk_rtds.fetch_add(1, std::memory_order_relaxed);
                    else {
                        bool set_diff = false;
                        if (pipe->fs_comp_pipe) {
                            uint32_t nbl = pipe->fs_used_set_mask & ~pipe->fs_bindless_set_mask;
                            for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 8u; ++s) {
                                if (!(nbl & (1u << s))) continue;
                                if (((B.fs_app_set_mask & (1u << s)) != (scb->gfx_set_mask & (1u << s))) ||
                                    ((scb->gfx_set_mask & (1u << s)) && B.fs_app_sets[s] != scb->gfx_sets[s])) { set_diff = true; break; }
                            }
                        }
                        if (set_diff) g_sm_prof.brk_nonbl_set.fetch_add(1, std::memory_order_relaxed);
                        else if (pipe->fs_comp_pipe && pipe->fs_uses_push_constants && !pipe->fs_batched_push_ok &&
                                 (B.fs_push_size != scb->push_size || (scb->push_size > 0 && memcmp(B.fs_push_data, scb->push_data, scb->push_size) != 0)))
                            g_sm_prof.brk_push.fetch_add(1, std::memory_order_relaxed);
                        else g_sm_prof.brk_state.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                sm_flush_one_batch(scb, B);
            }
            Bptr = &B;
        }
        auto& B = *Bptr;
        if (!B.active) {
            resolve_bin_fine_ds();
            resolve_fs_ds();
            resolve_dep_ds();
            resolve_hiz_ds();
            B.active = true;
            B.slot_id = rslot;
            B.is_indirect = is_indirect;
            B.is_occ_direct = occ_direct_ok;
            B.occ_qp = occ_direct_ok ? scb->active_occ_qp : nullptr;
            B.is_mdi_gpu_compact = false;
            B.fs_has_discard = !occ_direct_ok && !eff_no_fs && pipe->fs_has_discard;
            B.is_blend_peel = !occ_direct_ok && batchable_blend;
            B.eff_dtest = eff_dtest;
            B.eff_stest = eff_stest;
            B.has_col_rt = !occ_direct_ok && any_col_rt;
            B.fs_owner_pipe = (occ_direct_ok || eff_no_fs) ? nullptr : pipe;
            B.W = W; B.H = H; B.tx = tx; B.ty = ty;
            B.vert_stride_vec4 = pipe->vert_stride_vec4;
            B.fs_slot = slot;
            B.stn_front_cfg = stn_fc_packed;
            B.stn_back_cfg  = stn_bc_packed;
            B.stn_refs      = stn_rf_packed;
            B.stn_flags     = occ_direct_ok ? (eff_stest ? 1u : 0u) : (can_compact_stn ? 3u : (early_stn ? 1u : 0u));
            if (occ_direct_ok) {
                B.fs_extra_cfg = 0u;
            } else if (B.is_blend_peel) {
                uint32_t sp_bits = sm_fs_sp_k_bits(max_bpeels_cur) | 32768u;
                B.fs_extra_cfg = write_fs_ubo_to_slot(slot, 0u, 0u, 0u, false, 0u, sp_bits, &B.fs_ubo_cpu);
            } else if (B.fs_has_discard) {
                const uint32_t kDiscardPeelsColor = sm_discard_peel_layers();
                static const bool kNoEqualKdp1D = (sm_config().no_equal_kdp1);
                const bool equal_disc_1lay = (!kNoEqualKdp1D && !eff_dwrite && eff_dtest && eff_dop == VK_COMPARE_OP_EQUAL);
                const uint64_t vis_cap_px = S.vis_cap_px ? S.vis_cap_px : ((uint64_t)S.cur_w * (uint64_t)S.cur_h);
                const uint32_t kDP = equal_disc_1lay ? 1u : sm_clamp_kdp_to_vis(kDiscardPeelsColor, W, H, vis_cap_px);
                if (equal_disc_1lay) {
                    B.fs_peel_slots[0] = slot;
                    B.fs_extra_cfg = write_fs_ubo_to_slot(slot, 0u, 0u, 0u, false, pers_fs ? (SM_DC_WS_FS_0 | (8u << 16u)) : 0u, 0u, &B.fs_ubo_cpu);
                } else if (kSinglePassPeelDraw && kDP <= 10u && ((uint64_t)kDP * (uint64_t)W * (uint64_t)H <= vis_cap_px)) {
                    B.fs_peel_slots[0] = slot;
                    B.fs_extra_cfg = write_fs_ubo_to_slot(slot, 0u, 0u, 0u, false, pers_fs ? (SM_DC_WS_FS_0 | (8u << 16u)) : 0u, sm_fs_sp_k_bits(kDP), &B.fs_ubo_cpu);
                } else {
                    B.fs_peel_slots[0] = slot;
                    for (uint32_t it = 1u; it < 4u; ++it)
                        B.fs_peel_slots[it] = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
                    uint32_t num_tiles = tx * ty;
                    for (uint32_t it = 0u; it < 4u; ++it) {
                        uint32_t in_hdr  = (it == 0u) ? 8u : (SM_DC_PEEL_HDR_BASE + (it - 1u) * 4u);
                        uint32_t out_hdr = (it < 3u)  ? (SM_DC_PEEL_HDR_BASE + it * 4u) : 0u;
                        uint32_t out_b   = (it < 3u)  ? ((it + 1u) * num_tiles) : 0u;
                        uint32_t ws      = pers_fs ? ((SM_DC_WS_PEEL_FS + it) | (in_hdr << 16u)) : 0u;
                        uint32_t ec = write_fs_ubo_to_slot(B.fs_peel_slots[it], it * num_tiles, out_b, out_hdr, false, ws, 0u, (it == 0u) ? &B.fs_ubo_cpu : nullptr);
                        if (it == 0u) B.fs_extra_cfg = ec;
                    }
                }
            } else {
                B.fs_extra_cfg = write_fs_ubo_to_slot(slot, 0u, 0u, 0u, false, pers_fs ? (SM_DC_WS_FS_0 | (8u << 16u)) : 0u, 0u, &B.fs_ubo_cpu);
            }
            B.fine_rflags = rflags;
            B.fine_rflags2 = fine_rflags2;
            B.min_db = eff_min_db; B.max_db = eff_max_db;
            B.extra_v_base = extra_v_base;
            B.extra_t_base = extra_t_base;
            B.eff_dwrite = eff_dwrite;
            B.can_use_hiz = can_use_hiz;
            B.dep_img = dep_img;
            for (uint32_t r = 0; r < SM_MAX_MRT; ++r) B.col_imgs[r] = col_imgs[r];
            B.bin_ds = cur_bin_ds; B.fine_ds = cur_fine_ds; B.fs_ds = cur_fs_ds;
            B.dep_ds = cur_dep_ds; B.hiz_ds = cur_hiz_ds;
            B.fs_app_set_mask = scb->gfx_set_mask;
            memset(B.fs_app_sets, 0, sizeof(B.fs_app_sets));
            memset(B.fs_app_dyn_cnt, 0, sizeof(B.fs_app_dyn_cnt));
            for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 8u; ++s) {
                B.fs_app_sets[s] = scb->gfx_sets[s];
                B.fs_app_dyn_cnt[s] = scb->gfx_dyn_counts[s];
                for (uint32_t k = 0; k < scb->gfx_dyn_counts[s] && k < SmBatchedDraw::MAX_DYN; ++k) B.fs_app_dyn_off[s][k] = scb->gfx_dyn_offs[s][k];
            }
            B.fs_push_size = std::min<uint32_t>(scb->push_size, 256u);
            if (B.fs_push_size > 0) memcpy(B.fs_push_data, scb->push_data, B.fs_push_size);
            B.fs_state_hash = fhash;
            B.accum_verts = 0; B.accum_tris = 0;
            B.draws.clear();
            if (B.draws.capacity() < 16u) B.draws.reserve(16u);
        }
        if (is_indirect && !B.is_indirect) B.is_indirect = true;
        if (pipe->vert_stride_vec4 > B.vert_stride_vec4) B.vert_stride_vec4 = pipe->vert_stride_vec4;
        uint32_t cv_base = B.is_indirect ? 0u : B.accum_verts;
        uint32_t ts_base = B.is_indirect ? 0u : B.accum_tris;
        if (cv_base != 0u) vs_ubo->clip_vert_base = cv_base;
        B.draws.emplace_back();
        SmBatchedDraw& bd = B.draws.back();
        bd.is_indirect = is_indirect;
        bd.ind_prep_ds = is_indirect ? cur_ind_ds : VK_NULL_HANDLE;
        bd.ind_buf_bda = (is_indirect && indirect_buf) ? indirect_buf->bda_addr : 0ULL;
        bd.cnt_buf_bda = (is_indirect && count_buf)    ? count_buf->bda_addr    : 0ULL;
        bd.ind_w_off   = is_indirect ? (uint32_t)(indirect_offset >> 2) : 0xFFFFFFFFu;
        bd.count_w_off = is_indirect ? eff_count_w_off : 0xFFFFFFFFu;
        bd.draw_idx    = draw_idx;
        bd.tap_global_draw_id = scb->tap_cur_draw_id;
        bd.indexed     = indexed ? 1u : 0u;
        bd.topo_code   = topo_code;
        bd.vs_slot = slot; bd.total_verts = total_verts; bd.total_tris = total_tris;
        bd.tris_per_inst = tris_per_inst; bd.verts_per_inst = verts_per_inst;
        bd.clip_vert_base = cv_base; bd.tri_setup_base = ts_base;
        bd.bin_rflags = rflags;
        bd.bin_rflags2 = rflags2;
        bd.min_db = eff_min_db; bd.max_db = eff_max_db;
        bd.clip_cull_slot = 0u;
        bd.vs_pipe = pipe->vs_comp_pipe;
        bd.vs_layout = pipe->vs_canon_layout ? pipe->vs_canon_layout : pipe->layout->sm_vs_layout;
        bd.sm_set_index = pipe->layout->sm_set_index; bd.vs_ds = cur_vs_ds;
        {
            uint32_t max_s_b = std::min<uint32_t>(pipe->layout->sm_set_index, 8u);
            bd.app_set_mask = scb->gfx_set_mask & ((max_s_b == 8u) ? 0xFFu : ((1u << max_s_b) - 1u));
            for (uint32_t am = bd.app_set_mask; am; ) {
                uint32_t s = (uint32_t)__builtin_ctz(am);
                am &= (am - 1u);
                bd.app_sets[s] = scb->gfx_sets[s];
                uint32_t dc = std::min<uint32_t>(scb->gfx_dyn_counts[s], SmBatchedDraw::MAX_DYN);
                bd.app_dyn_cnt[s] = dc;
                for (uint32_t k = 0; k < dc; ++k) bd.app_dyn_off[s][k] = scb->gfx_dyn_offs[s][k];
            }
        }
        sm_bd_store_push(scb, bd, scb->push_data, scb->push_size);
        bd.fs_dyn_ubo_byte_off = fs_dyn_ubo_byte_off;
        bd.vs_dyn_ubo_byte_off = vs_dyn_ubo_byte_off;
        if (need_cur_mat && has_cur_mat_entry) {
            bd.mat_pool_idx = (int32_t)scb->batch_mat_pool.size();
            scb->batch_mat_pool.push_back(cur_mat_entry);
            bd.has_mat_entry = true;
        } else {
            bd.mat_pool_idx = -1;
            bd.has_mat_entry = false;
        }
        bd.vs_owner_pipe       = pipe;
        bd.vs_pl = pipe->layout;
        bd.vs_run_key = sm_compute_vs_run_key(bd, scb->batch_push_pool.empty() ? nullptr : scb->batch_push_pool.data());
        bd.vp = vp; bd.sc_x0 = sc_x0; bd.sc_y0 = sc_y0; bd.sc_x1 = sc_x1; bd.sc_y1 = sc_y1;
        bd.dbias_const = eff_dbias_const; bd.dbias_slope = eff_dbias_slope;
        bd.dbias_clamp = eff_dbias_clamp; bd.line_width = eff_line_width;
        uint32_t idx_tc = indexed ? (scb->idx_type == VK_INDEX_TYPE_UINT16 ? 1u : (scb->idx_type == VK_INDEX_TYPE_UINT8_EXT ? 3u : 2u)) : 0u;
        uint32_t idx_esz = (idx_tc == 1u) ? 2u : ((idx_tc == 3u) ? 1u : 4u);
        bd.idx_bda          = (indexed && scb->idx_buf) ? scb->idx_buf->bda_addr : 0ULL;
        bd.idx_byte_off     = indexed ? (uint32_t)scb->idx_offset : 0u;
        bd.idx_first        = indexed ? first_vert_or_idx : 0u;
        bd.idx_max_elem     = (indexed && scb->idx_buf && scb->idx_buf->size > scb->idx_offset)
                              ? (uint32_t)std::min<uint64_t>((scb->idx_buf->size - scb->idx_offset) / idx_esz, 0xFFFFFFFFULL) : 0u;
        uint32_t ic_gen = 0u;
        uint32_t ic_bda_ep = 0u;
        if (indexed && scb->idx_buf) {
            if (is_indirect) {
                ic_gen = sm_query_idx_cache_gen_indirect(dev, scb, pipe, scb->idx_buf, scb->idx_offset, ic_bda_ep);
            } else {
                VkDeviceSize ic_off = scb->idx_offset + (VkDeviceSize)first_vert_or_idx * (VkDeviceSize)idx_esz;
                VkDeviceSize ic_rng = (VkDeviceSize)vert_or_idx_count * (VkDeviceSize)idx_esz;
                ic_gen = sm_query_idx_cache_gen(dev, scb, pipe, scb->idx_buf, ic_off, ic_rng);
            }
        }
        bd.idx_cache_gen    = ic_gen;
        bd.idx_bda_epoch    = ic_bda_ep;
        bd.idx_type_code    = (uint8_t)idx_tc;
        bd.idx_prim_restart = (indexed && eff_prim_restart);
        bd.occ_query_idx    = occ_direct_ok ? scb->active_occ_idx : 0u;
        B.accum_verts += total_verts;
        B.accum_tris  += total_tris;
        if (is_indirect && reorder_ok && !use_emit && !do_xfb && !scb->cond_render_active && !occ_active &&
            pipe->bda_write_mode == 0u && scb->rp_last_bk < scb->rp_buckets.size() &&
            Bptr == &scb->rp_buckets[scb->rp_last_bk]) {
            auto& fi = scb->fast_ind;
            fi.valid         = true;
            fi.vtx_off_dirty = false;
            fi.idx_off_dirty = false;
            fi.indexed       = indexed;
            fi.inc_dep       = (wave_on && rslot == scb->wave_rp_slot_op && !(!eff_no_fs && pipe->fs_has_discard) && (eff_no_fs || !pipe->fs_comp_pipe));
            fi.is_no_fs_pipe = (!pipe->fs_comp_pipe);
            fi.pipe          = pipe;
            fi.ind_buf       = indirect_buf;
            fi.cnt_buf       = count_buf;
            fi.bk_idx        = scb->rp_last_bk;
            fi.max_k         = max_k;
            fi.idx_esz       = idx_esz;
            fi.ds_gen        = cur_gen;
            fi.res_gen       = dev->ds_res_gen.load(std::memory_order_acquire);
            fi.dyn_gen       = dev->ds_dyn_ubo_gen.load(std::memory_order_acquire);
            fi.vs_tmp        = vs_tmp;
            fi.bd_tmpl       = bd;
        } else {
            scb->fast_ind.valid = false;
        }
        return;
    }

    // --- PASS 0: Single-draw non-batched path (0 CmdUpdateBuffer on fused_quad / small_tri_coop / idx_scan!) ---
    if (!scb->wave_rt_jobs.empty()) {
        sm_wave_flush_if_rt_overlap(scb, dep_img, col_imgs,
                                    (int16_t)(sc_x0 >> 4), (int16_t)(sc_y0 >> 4),
                                    (int16_t)((sc_x1 + 15) >> 4), (int16_t)((sc_y1 + 15) >> 4), "single_draw");
    }
    static const bool kNoDirectDepth = (sm_config().no_direct_depth);
    const bool direct_depth_only = (!kNoDirectDepth && !ref_mode_forced && eff_no_fs &&
                                    (is_indirect || total_tris >= 64u) &&
                                    !occ_active && !eff_stest && !eff_db_en && eff_dwrite && dep_img != nullptr &&
                                    (!dep_img->linear_aliased || dep_img->row_stride_px == W) &&
                                    depth_ordered_op && !use_emit && !use_prim_bin && !do_xfb && !eff_rast_discard &&
                                    !fused_quad && !small_tri_coop && topo_code <= 2u &&
                                    (uint64_t)W * (uint64_t)H <= 16384ULL);
    if (direct_depth_only) rflags2 |= SM_BIN_F2_DIRECT_DEPTH_ONLY;
    if (!vsfs_quad_fused) {
        emit_compute_ready_barrier(scb); // flush any deferred compute/transfer hazard without duplicating draw-end barrier!
    }
    SM_GRAPH("DRAW_SINGLE(cb=%p slot=%u %ux%u t=%u fq=%d p64=%d stn=%d dep=%p col0=%p)",
             (void*)scb, rslot, W, H, total_tris, vsfs_quad_fused ? 2 : (int)fused_quad,
             (int)use_painter64, (int)stencil_only_fine, (void*)dep_img, (void*)col_imgs[0]);
    if (g_sm_diag_en && is_indirect && pipe->fs_sem.has_side_effects()) {
        static std::atomic<uint32_t> s_se_diag_n{0};
        uint32_t sn = s_se_diag_n.fetch_add(1, std::memory_order_relaxed);
        if (sn < 24u) {
            fprintf(stderr, "[SmDiag-SE] #%u pipe=%p %ux%u ef=%d sbw=%d siw=%d atm=%d il=%d dtest=%d dw=%d dop=%u ncol=%u fsd=%d bl=%d stn=%d\n",
                    sn, (void*)pipe, W, H, (int)pipe->fs_sem.has_early_fragment_tests,
                    (int)pipe->fs_sem.has_storage_buffer_write, (int)pipe->fs_sem.has_storage_image_write,
                    (int)pipe->fs_sem.has_atomic_ops, (int)pipe->fs_sem.has_fragment_interlock,
                    (int)eff_dtest, (int)eff_dwrite, (uint32_t)eff_dop, num_col,
                    (int)pipe->fs_has_discard, (int)any_blend, (int)eff_stest);
        }
    }
    SmXrayGpuScope _xg_drw(scb, is_indirect ? 1 : ((fused_quad || small_tri_coop) ? 2 : 0),
        "Draw(%ux%u v=%u i=%u t=%u idx=%d fq=%d sc=%d fsd=%d wd=%d occ=%d bl=%d bp=%d sp=%d ovf=%d se=%d stn=%d dft=%d rsn=%d)",
        W, H, vert_or_idx_count, instance_count, total_tris, (int)indexed,
        vsfs_quad_fused ? 2 : (vs_quad_fused ? 3 : (int)fused_quad), (int)small_tri_coop,
        (int)pipe->fs_has_discard, (int)pipe->fs_writes_depth, (int)occ_active, (int)any_blend,
        (int)blend_peel, (int)use_sp_bpeel, (int)s_sp_bpeel_ovf, (int)pipe->fs_sem.has_side_effects(),
        (int)eff_stest, (int)dyn_off_fit, (int)disp.reason);
    if (can_direct_img_quad) {
        if (sm_img_always_general(col_imgs[0])) {
            if (!col_imgs[0]->real_layout_inited) {
                sm_ensure_always_general_inited(scb, col_imgs[0]);
            }
            scb->dyn_col_layout[0] = VK_IMAGE_LAYOUT_GENERAL;
        } else if (sanitize_layout(scb->dyn_col_layout[0]) != VK_IMAGE_LAYOUT_GENERAL) {
            VkImageMemoryBarrier ibar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | (scb->cb_xfer_for_comp ? (VkAccessFlags)VK_ACCESS_TRANSFER_WRITE_BIT : (VkAccessFlags)0u),
                VK_ACCESS_SHADER_WRITE_BIT,
                sanitize_layout(scb->dyn_col_layout[0]), VK_IMAGE_LAYOUT_GENERAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, col_imgs[0]->real_img,
                {VK_IMAGE_ASPECT_COLOR_BIT, scb->dyn_col_mip[0], 1, scb->dyn_col_lay[0], 1}};
            dev->fn.CmdPipelineBarrier(scb->real_cb,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (scb->cb_xfer_for_comp ? (VkPipelineStageFlags)VK_PIPELINE_STAGE_TRANSFER_BIT : (VkPipelineStageFlags)0u),
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ibar);
            scb->dyn_col_layout[0] = VK_IMAGE_LAYOUT_GENERAL;
        }
    }
    if (vsfs_quad_fused) {
        // Wave 3B-2/3F: Render-Graph per-image & exact-VB hazard check -> elides redundant barriers across multi-RT & VB-backed Draw(fq=2) passes!
        static const bool kNoRgBarElide = (sm_config().no_rg_barrier_elide);
        SmImage* rg_rd_imgs[32];
        uint32_t rg_rd_cnt = 0u;
        SmImage* rg_wr_imgs[SM_MAX_MRT];
        uint16_t rg_wr_mips[SM_MAX_MRT];
        uint16_t rg_wr_lays[SM_MAX_MRT];
        uint32_t rg_wr_cnt = 0u;
        auto fq_stn_writes = [](const VkStencilOpState& s) -> bool {
            return (s.writeMask & 0xFFu) != 0u &&
                   (s.failOp != VK_STENCIL_OP_KEEP || s.passOp != VK_STENCIL_OP_KEEP || s.depthFailOp != VK_STENCIL_OP_KEEP);
        };
        const bool quad_stn_writes = eff_stest && dep_img && dep_img->has_stencil && (fq_stn_writes(eff_sf) || fq_stn_writes(eff_sb));
        bool can_rg_track = (!kNoRgBarElide && num_col >= 1u && num_col <= SM_MAX_MRT &&
                             !pipe->fs_sem.has_side_effects() && !eff_dwrite && !quad_stn_writes && !occ_active &&
                             !scb->cond_render_active);
        for (uint32_t r = 0u; r < num_col && can_rg_track; ++r) {
            if (!col_imgs[r] || (pipe->color_write_mask[r] & 0xFu) == 0u) continue;
            if (col_imgs[r]->has_mem_alias_overlap || !((r == 0u && can_direct_img_quad) || col_imgs[r]->linear_aliased)) {
                can_rg_track = false;
                break;
            }
            rg_wr_imgs[rg_wr_cnt] = col_imgs[r];
            rg_wr_mips[rg_wr_cnt] = (r == 0u && can_direct_img_quad) ? (uint16_t)scb->dyn_col_mip[0] : (uint16_t)0u;
            rg_wr_lays[rg_wr_cnt] = (r == 0u && can_direct_img_quad) ? (uint16_t)scb->dyn_col_lay[0] : (uint16_t)0u;
            rg_wr_cnt++;
        }
        if (rg_wr_cnt == 0u) can_rg_track = false;
        if (can_rg_track && (eff_dtest || eff_stest) && dep_img) {
            if (dep_img->has_mem_alias_overlap) can_rg_track = false;
            else if (rg_rd_cnt < 32u) rg_rd_imgs[rg_rd_cnt++] = dep_img;
            else can_rg_track = false;
        }
        bool quad_reads_ssbo = (pipe->vs_uses_bindless_heap || scb->cond_render_active);
        bool quad_xfer_haz = scb->cb_xfer_dirty && (scb->cb_xfer_img_dirty || scb->cb_xfer_buf_overflow ||
                                                    pipe->vs_uses_bindless_heap || scb->cond_render_active);
        auto xfer_hits_buf = [&](VkBuffer b) -> bool {
            for (uint32_t xi = 0u; xi < scb->cb_xfer_wr_buf_cnt; ++xi)
                if (scb->cb_xfer_wr_bufs[xi] == b) return true;
            return false;
        };
        for (uint8_t b = 0u; b < pipe->vsfs_vb_count; ++b) {
            uint8_t vb_slot = pipe->vsfs_vb_binds[b];
            SmBuffer* vbb = (vb_slot < SM_MAX_VTX_BINDINGS) ? scb->vtx_bufs[vb_slot] : nullptr;
            if (!vbb ||
                (vbb->app_usage & (VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT)) != 0u ||
                vbb->app_bda_queried.load(std::memory_order_relaxed)) {
                quad_reads_ssbo = true;
            }
            if (scb->cb_xfer_dirty && !quad_xfer_haz && (!vbb || xfer_hits_buf(vbb->real_buf))) quad_xfer_haz = true;
        }
        if (can_rg_track) {
            std::lock_guard<std::mutex> dlk(dev->mtx);
            for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 16u && can_rg_track; ++s) {
                if (scb->gfx_set_mask & (1u << s)) {
                    const auto* dm = sm_find_ds_meta_locked(dev, scb->gfx_sets[s]);
                    if (!dm || dm->imgs_overflow || dm->has_storage_img) { can_rg_track = false; break; }
                    if (dm->bufs_overflow) { quad_reads_ssbo = true; if (scb->cb_xfer_dirty) quad_xfer_haz = true; }
                    else {
                        for (const auto& br : dm->bufs) {
                            if (!br.is_ubo) quad_reads_ssbo = true;
                            if (scb->cb_xfer_dirty && !quad_xfer_haz && xfer_hits_buf(br.buf)) quad_xfer_haz = true;
                        }
                    }
                    for (SmImage* ri : dm->imgs) {
                        if (!ri) continue;
                        if (ri->has_mem_alias_overlap || rg_rd_cnt >= 32u) { can_rg_track = false; break; }
                        rg_rd_imgs[rg_rd_cnt++] = ri;
                    }
                } else if (scb->gfx_push_descs[s].active) {
                    can_rg_track = false;
                }
            }
        }
        bool need_q_bar = (!can_rg_track || quad_xfer_haz || scb->cb_comp_img_unknown ||
                           (scb->cb_comp_ssbo_dirty && quad_reads_ssbo));
        if (!need_q_bar && scb->cb_comp_for_comp) {
            for (uint32_t i = 0; i < scb->cb_comp_wr_cnt && !need_q_bar; ++i) {
                const auto& w = scb->cb_comp_wr_imgs[i];
                for (uint32_t wi = 0u; wi < rg_wr_cnt; ++wi) {
                    if (sm_cb_comp_img_sub_overlaps(w, rg_wr_imgs[wi], rg_wr_mips[wi], 1u, rg_wr_lays[wi], 1u)) { need_q_bar = true; break; }
                }
                if (need_q_bar) break;
                for (uint32_t r = 0; r < rg_rd_cnt; ++r) {
                    if (w.img == rg_rd_imgs[r]) { need_q_bar = true; break; }
                }
            }
            for (uint32_t r = 0; r < scb->cb_comp_rd_cnt && !need_q_bar; ++r) {
                for (uint32_t wi = 0u; wi < rg_wr_cnt; ++wi) {
                    if (scb->cb_comp_rd_imgs[r] == rg_wr_imgs[wi]) { need_q_bar = true; break; }
                }
            }
        }
        if (need_q_bar) emit_compute_ready_barrier(scb);
        // v1.8/v2.0 True 1-Dispatch Fused VS+FS Quad (+ Permanent GENERAL Direct imageStore -> 0 per-mip layout barriers!)
        uint32_t fs_dyn_off = slot * (uint32_t)sizeof(SmFsParamsUBO);
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, vsfs_pipe);
        for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 16u; ++s) {
            if (scb->gfx_set_mask & (1u << s)) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_fs_layout,
                                              s, 1, &scb->gfx_sets[s], scb->gfx_dyn_counts[s],
                                              scb->gfx_dyn_counts[s] ? scb->gfx_dyn_offs[s] : nullptr);
            } else if (scb->gfx_push_descs[s].active) {
                sm_replay_push_descs(dev, scb->real_cb, pipe->layout->sm_fs_layout, s, scb->gfx_push_descs[s]);
            }
        }
        if (scb->push_size > 0 && !pipe->layout->push_ranges.empty()) {
            for (const auto& pr : pipe->layout->push_ranges) {
                if (pr.offset < scb->push_size) {
                    uint32_t sz = std::min(pr.size, scb->push_size - pr.offset);
                    if (sz > 0)
                        dev->fn.CmdPushConstants(scb->real_cb, pipe->layout->sm_fs_layout, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, scb->push_data + pr.offset);
                }
            }
        }
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_fs_layout,
                                      pipe->layout->sm_set_index, 1, &cur_fs_ds, 1, &fs_dyn_off);
        dev->fn.CmdDispatch(scb->real_cb, q_tnx, q_tny, 1);
        if (eff_dwrite && dep_img) dep_img->hiz_valid = false;
        if (can_rg_track) sm_cb_mark_comp_tracked_multi(scb, rg_wr_imgs, rg_wr_mips, rg_wr_lays, rg_wr_cnt, rg_rd_imgs, rg_rd_cnt, false);
        else              sm_cb_mark_comp(scb);
        scb->comp_state_dirty = true;
        sm_advance_rast_slot(scb);
        return;
    }
    if (blend_peel || discard_peel || stencil_only_fine || early_stn) rflags2 |= SM_BIN_F2_NO_CURAST_BYPASS;
    bool need_bpeel_rst = (blend_peel && !use_sp_bpeel) || s_sp_bpeel_ovf || s_sp_dpeel_ovf || single_compact_stn;
    bool use_single_idx_reuse = sm_idx_reuse_enabled(dev, rslot) && indexed && !is_indirect &&
                                !use_emit && !use_prim_bin && !do_xfb && !fused_quad && !small_tri_coop &&
                                topo_code <= 2u && !(topo_code == 2u && eff_prim_restart) &&
                                total_verts >= 65536u && verts_per_inst >= 256u &&
                                total_verts >= verts_per_inst && ((total_verts % verts_per_inst) == 0u) &&
                                scb->idx_buf != nullptr && scb->idx_buf->bda_addr != 0ULL;
    if (fused_quad) {
        rflags |= SM_RFLAG_LARGE_TILE_FAST;
    } else if (small_tri_coop) {
        rflags |= SM_RFLAG_SMALL_TRI_DIRECT;
    } else if (use_single_idx_reuse) {
        // v1.5 Fused GPU-Driven Indexed VS Vertex Reuse Scan + Single-Draw Reset (0 extra barriers!)
        uint32_t idx_tc = (scb->idx_type == VK_INDEX_TYPE_UINT16) ? 1u : (scb->idx_type == VK_INDEX_TYPE_UINT8_EXT ? 3u : 2u);
        uint32_t idx_esz = (idx_tc == 1u) ? 2u : ((idx_tc == 3u) ? 1u : 4u);
        uint32_t max_elem = (scb->idx_buf->size > scb->idx_offset)
                            ? (uint32_t)std::min<uint64_t>((scb->idx_buf->size - scb->idx_offset) / idx_esz, 0xFFFFFFFFULL) : 0u;
        uint32_t eff_inst = total_verts / verts_per_inst;
        uint32_t num_scan_wgs = std::clamp<uint32_t>((verts_per_inst + 1023u) / 1024u, 1u, sm_get_persistent_wgs(dev));
        uint32_t rfl = 4u | (need_bpeel_rst ? (1u | (pers_bpeel ? 2u : 0u)) : 0u) |
                       ((small_pers_fine || sp_bpeel_pers || sp_dpeel_pers || m4_yslice_ok) ? 2u : 0u);
        uint32_t tf  = (idx_tc & 3u) | (eff_prim_restart ? 4u : 0u) | (rfl << 8u);
        SmIdxScanPC spc = {
            0u,
            (uint32_t)(scb->idx_buf->bda_addr & 0xFFFFFFFFULL),
            (uint32_t)(scb->idx_buf->bda_addr >> 32),
            (uint32_t)scb->idx_offset,
            first_vert_or_idx,
            verts_per_inst,
            eff_inst,
            tf,
            slot,
            num_scan_wgs,
            cap_tiles,
            max_elem
        };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pl, 0, 1, &S.idx_scan_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.idx_scan_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
        dev->fn.CmdDispatch(scb->real_cb, num_scan_wgs, 1, 1);
        emit_bin_to_indirect_barrier(scb);
    } else if (S.direct_reset_ds && (!is_indirect || (kNoOptV34Draw3dPers && (need_bpeel_rst || use_emit)))) {
        // v1.4 Pure-Compute Inline Single-Draw Reset (0 vkCmdUpdateBuffer DMA handoffs!)
        uint32_t rfl = (need_bpeel_rst ? (1u | (pers_bpeel ? 2u : 0u)) : 0u) |
                       ((small_pers_fine || sp_bpeel_pers || sp_dpeel_pers || m4_yslice_ok) ? 2u : 0u);
        struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } rpc = {
            0u, 0u, cap_tiles, rfl, 0u, 0u, 0u, 0xFFFFFFFFu, 0u, 0xFFFFFFF9u, 0u
        };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &S.direct_reset_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
        dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
        // Wave 3F: When !is_indirect, non-indirect VS only reads VBs/UBOs -> overlap 1-CTA reset with VS (barrier after VS covers both!)
        if (is_indirect) emit_pure_compute_barrier(scb);
    } else {
        if (need_bpeel_rst) {
            sm_zero_peel_hdrs_buf(dev, scb->real_cb, S.ind_disp_buf);
            if (pers_bpeel) {
                static const uint32_t kZeroWs[32] = {0u};
                dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_BASE * 4u, 128u, kZeroWs);
            }
            sm_cb_mark_xfer(scb);
            emit_compute_barrier(scb);
        }
        if (use_emit) {
            static const uint32_t kZeroMeta[2] = {0u, 0u};
            static const uint32_t kZeroActAndGs[8] = {0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.tile_count_buf, (VkDeviceSize)cap_tiles * 4, 8, kZeroMeta);
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, 32, 32, kZeroActAndGs);
            sm_cb_mark_xfer(scb);
            emit_compute_barrier(scb);
        } else if (!is_indirect) {
            static const uint32_t kZeroMeta[2] = {0u, 0u};
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.tile_count_buf, (VkDeviceSize)cap_tiles * 4, 8, kZeroMeta);
            if (!direct_2d) {
                static const uint32_t kZeroActiveDisp[4] = {0u, 1u, 1u, 0u};
                dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, 32, 16, kZeroActiveDisp);
            }
            sm_cb_mark_xfer(scb);
        }
    }

    if (is_indirect) {
        if (cond_real_buf != VK_NULL_HANDLE) emit_compute_barrier(scb);
        uint32_t eff_ind_topo = topo_code | ((topo_code == 10u ? std::max(1u, pipe->patch_control_points) : 0u) << 8u);
        struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } ipc = {
            (uint32_t)(indirect_offset >> 2),
            (uint32_t)((slot * sizeof(SmVsParamsUBO)) >> 2),
            cap_tiles, indexed ? 1u : 0u, eff_ind_topo, extra_v_base, extra_t_base,
            eff_count_w_off, draw_idx, 0xFFFFFFFFu, eff_cond_w_off
        };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &cur_ind_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
        dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT};
        dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    auto bind_app_sets_and_push = [&](VkPipelineLayout pl_layout) {
        for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 16; ++s) {
            if (scb->gfx_set_mask & (1u << s)) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl_layout,
                                              s, 1, &scb->gfx_sets[s], scb->gfx_dyn_counts[s],
                                              scb->gfx_dyn_counts[s] ? scb->gfx_dyn_offs[s] : nullptr);
            } else if (scb->gfx_push_descs[s].active) {
                sm_replay_push_descs(dev, scb->real_cb, pl_layout, s, scb->gfx_push_descs[s]);
            }
        }
        if (scb->push_size > 0 && !pipe->layout->push_ranges.empty()) {
            for (const auto& pr : pipe->layout->push_ranges) {
                if (pr.offset < scb->push_size) {
                    uint32_t sz = std::min(pr.size, scb->push_size - pr.offset);
                    if (sz > 0)
                        dev->fn.CmdPushConstants(scb->real_cb, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, scb->push_data + pr.offset);
                }
            }
        }
    };
    const VkPipelineLayout single_fs_pl = use_fs_nobind ? pipe->layout->sm_fs_layout
                                                        : (pipe->fs_canon_layout ? pipe->fs_canon_layout : pipe->layout->sm_fs_layout);
    const bool bind_fs_bl_ds = (!use_fs_nobind && pipe->fs_bindless_ok && dev->rast.bindless_ds != VK_NULL_HANDLE);
    auto bind_fs_app_sets_and_push = [&]() {
        const uint32_t eff_mask = (use_fs_nobind || !pipe->fs_canon_layout) ? 0xFFFFFFFFu : (pipe->fs_used_set_mask & ~pipe->fs_bindless_set_mask);
        for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 16u; ++s) {
            if (s < 32u && !(eff_mask & (1u << s))) continue;
            if (scb->gfx_set_mask & (1u << s)) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                              s, 1, &scb->gfx_sets[s], scb->gfx_dyn_counts[s],
                                              scb->gfx_dyn_counts[s] ? scb->gfx_dyn_offs[s] : nullptr);
            } else if (scb->gfx_push_descs[s].active) {
                sm_replay_push_descs(dev, scb->real_cb, single_fs_pl, s, scb->gfx_push_descs[s]);
            }
        }
        if ((use_fs_nobind || !pipe->fs_canon_layout || (pipe->fs_uses_push_constants && !pipe->fs_batched_push_ok)) &&
            scb->push_size > 0 && !pipe->layout->push_ranges.empty()) {
            for (const auto& pr : pipe->layout->push_ranges) {
                if (pr.offset < scb->push_size) {
                    uint32_t sz = std::min(pr.size, scb->push_size - pr.offset);
                    if (sz > 0)
                        dev->fn.CmdPushConstants(scb->real_cb, single_fs_pl, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, scb->push_data + pr.offset);
                }
            }
        }
    };

    // --- PASS 1: Lowered Task+Mesh OR Vertex Compute Shader on H20 78 SMs! ---
    uint32_t vs_dyn_off = slot * (uint32_t)sizeof(SmVsParamsUBO);
    uint32_t gs_dyn_off = slot * (uint32_t)sizeof(SmGsParamsUBO);
    uint32_t fs_dyn_off = slot * (uint32_t)sizeof(SmFsParamsUBO);
    if (use_mesh) {
        // Wave A3: GPU-driven Mesh Prep (resets mesh_task_buf, disp_cmds[8..15], tile_counts[cap_tiles..+1], reads indirect/count)
        struct {
            uint64_t task_buf_bda, disp_cmds_bda, tile_cnt_bda, ind_buf_bda, cnt_buf_bda;
            uint32_t meta_idx, draw_idx, ind_stride, gx, gy, gz, flags;
        } mpc{};
        mpc.task_buf_bda  = dev->rast.mesh_task_bda;
        mpc.disp_cmds_bda = S.ind_disp_bda;
        mpc.tile_cnt_bda  = S.tile_count_bda;
        mpc.ind_buf_bda   = (mesh_args->is_indirect && mesh_args->ind_buf) ? (mesh_args->ind_buf->bda_addr + mesh_args->ind_off) : 0ULL;
        mpc.cnt_buf_bda   = (mesh_args->is_indirect && mesh_args->cnt_buf) ? (mesh_args->cnt_buf->bda_addr + mesh_args->cnt_off) : 0ULL;
        mpc.meta_idx      = cap_tiles;
        mpc.draw_idx      = mesh_args->draw_idx;
        mpc.ind_stride    = mesh_args->ind_stride;
        mpc.gx            = mesh_args->gx;
        mpc.gy            = mesh_args->gy;
        mpc.gz            = mesh_args->gz;
        mpc.flags         = 1u | (mesh_args->is_indirect ? 2u : 0u) | ((mesh_args->is_indirect && mesh_args->cnt_buf) ? 4u : 0u);
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.mesh_prep_pipe);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.mesh_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
        dev->fn.CmdDispatch(scb->real_cb, 1u, 1u, 1u);
        emit_bin_to_indirect_barrier(scb);

        if (pipe->has_task && pipe->task_comp_pipe) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->task_comp_pipe);
            bind_app_sets_and_push(pipe->layout->sm_gs_layout);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_gs_layout,
                                          pipe->layout->sm_set_index, 1, &cur_gs_ds, 1, &gs_dyn_off);
            if (mesh_args->is_indirect) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 0);
            else                        dev->fn.CmdDispatch(scb->real_cb, mesh_args->gx, mesh_args->gy, mesh_args->gz);
            emit_bin_to_indirect_barrier(scb);
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->mesh_comp_pipe);
            bind_app_sets_and_push(pipe->layout->sm_gs_layout);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_gs_layout,
                                          pipe->layout->sm_set_index, 1, &cur_gs_ds, 1, &gs_dyn_off);
            dev->fn.CmdDispatchIndirect(scb->real_cb, dev->rast.mesh_task_buf, 0);
        } else {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->mesh_comp_pipe);
            bind_app_sets_and_push(pipe->layout->sm_gs_layout);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_gs_layout,
                                          pipe->layout->sm_set_index, 1, &cur_gs_ds, 1, &gs_dyn_off);
            if (mesh_args->is_indirect) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 0);
            else                        dev->fn.CmdDispatch(scb->real_cb, mesh_args->gx, mesh_args->gy, mesh_args->gz);
        }
        emit_pure_compute_barrier(scb);
        if (eff_rast_discard) {
            sm_cb_mark_comp(scb);
            scb->comp_state_dirty = true;
            return;
        }
    } else {
    const bool using_dyn_vs = (dyn_vs != nullptr && dyn_vs->pipe != VK_NULL_HANDLE);
    VkPipelineLayout use_single_vs_pl = (using_dyn_vs || use_vs_nobind) ? pipe->layout->sm_vs_layout
                                                      : (pipe->vs_canon_layout ? pipe->vs_canon_layout : pipe->layout->sm_vs_layout);
    VkPipeline use_single_vs_pipe = using_dyn_vs ? dyn_vs->pipe
                                                 : (use_vs_nobind ? pipe->vs_nobind_pipe : (vs_quad_fused ? vs_qf_pipe : pipe->vs_comp_pipe));
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, use_single_vs_pipe);
    const uint32_t eff_vs_set_mask = (using_dyn_vs || use_vs_nobind) ? 0xFFFFFFFFu : pipe->vs_used_set_mask;
    for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 16u; ++s) {
        if ((eff_vs_set_mask & (1u << s)) == 0u) continue;
        if (scb->gfx_set_mask & (1u << s)) {
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, use_single_vs_pl,
                                          s, 1, &scb->gfx_sets[s], scb->gfx_dyn_counts[s],
                                          scb->gfx_dyn_counts[s] ? scb->gfx_dyn_offs[s] : nullptr);
        } else if (scb->gfx_push_descs[s].active) {
            sm_replay_push_descs(dev, scb->real_cb, use_single_vs_pl, s, scb->gfx_push_descs[s]);
        }
    }
    if ((using_dyn_vs || use_vs_nobind || pipe->vs_uses_push_constants) && scb->push_size > 0 && !pipe->layout->push_ranges.empty()) {
        for (const auto& pr : pipe->layout->push_ranges) {
            if (pr.offset < scb->push_size) {
                uint32_t sz = std::min(pr.size, scb->push_size - pr.offset);
                if (sz > 0)
                    dev->fn.CmdPushConstants(scb->real_cb, use_single_vs_pl, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, scb->push_data + pr.offset);
            }
        }
    }
    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, use_single_vs_pl,
                                  pipe->layout->sm_set_index, 1, &cur_vs_ds, 1, &vs_dyn_off);
    if (!using_dyn_vs && !use_vs_nobind && pipe->vs_uses_bindless_heap && dev->rast.bindless_ds && pipe->layout->sm_set_index < 15u) {
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, use_single_vs_pl,
                                      pipe->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
    }
    {
        static const bool kXraySubS = (sm_config().xray_sub);
        SmXrayGpuScope _xg_vs((g_sm_fault_trace_en || direct_2d || is_indirect || (kXraySubS && (W == 1280u && total_tris == 7200u))) ? scb : nullptr,
                              7, "  -> VS(v=%u inst=%u ind=%d)",
                              vert_or_idx_count, instance_count, (int)is_indirect);
        if (is_indirect)               dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 0);
        else if (use_single_idx_reuse) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_IDX_VS_IND * 4u);
        else                           dev->fn.CmdDispatch(scb->real_cb, (total_verts + 127) / 128, 1, 1);
    }
    if (fused_quad || small_tri_coop || is_indirect || use_single_idx_reuse || S.direct_reset_ds != VK_NULL_HANDLE)
        emit_pure_compute_barrier(scb);
    else {
        sm_cb_mark_comp(scb);
        emit_compute_barrier(scb);
    }
    } // end else (!use_mesh)

    // --- PASS 1.2 & 1.3: Compute-Emulated Tessellation Shaders (TCS + Fixed-Function GPU Patch Tessellator + TES) ---
    uint32_t tess_dyn_off = slot * (uint32_t)sizeof(SmTessParamsUBO);
    if (use_tess) {
        static const bool kXraySubT = (sm_config().xray_sub);
        if (pipe->has_tcs && pipe->tcs_comp_pipe) {
            SmXrayGpuScope _xg_tcs((g_sm_fault_trace_en || kXraySubT) ? scb : nullptr, 7, "  -> TCS(p=%u)", total_tris);
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->tcs_comp_pipe);
            bind_app_sets_and_push(pipe->layout->sm_gs_layout);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_gs_layout,
                                          pipe->layout->sm_set_index, 1, &cur_tess_ds, 1, &tess_dyn_off);
            if (is_indirect) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 16u * 4u);
            else             dev->fn.CmdDispatch(scb->real_cb, std::max(1u, total_tris), 1, 1);
            emit_pure_compute_barrier(scb);
        }
        {
            SmXrayGpuScope _xg_tes((g_sm_fault_trace_en || kXraySubT) ? scb : nullptr, 7, "  -> TES(p=%u)", total_tris);
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->tes_comp_pipe);
            bind_app_sets_and_push(pipe->layout->sm_gs_layout);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_gs_layout,
                                          pipe->layout->sm_set_index, 1, &cur_tess_ds, 1, &tess_dyn_off);
            // Opt 14.1: 1 workgroup (64 threads) per patch for parallel row-cached 1-atomic TES!
            if (is_indirect) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 16u * 4u);
            else             dev->fn.CmdDispatch(scb->real_cb, std::max(1u, total_tris), 1, 1);
            emit_pure_compute_barrier(scb);
        }
    }

    // --- PASS 1.4: Tess -> GS Finalize (when BOTH Tessellation + Geometry Shaders are active!) ---
    if (use_tess_gs) {
        struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } tfpc = {
            0u, 0u, cap_tiles, tes_vpp, pipe->tes_out_topo, gs_extra_v_base, tes_max_out_prims,
            0xFFFFFFFFu, std::max(1u, pipe->gs_invocations), 0xFFFFFFFEu, 0xFFFFFFFFu
        };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &cur_gs_fin_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tfpc), &tfpc);
        dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
        emit_bin_to_indirect_barrier(scb);
    }

    // --- PASS 1.5: Compute-Emulated Geometry Shader ---
    if (use_gs) {
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->gs_comp_pipe);
        bind_app_sets_and_push(pipe->layout->sm_gs_layout);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_gs_layout,
                                      pipe->layout->sm_set_index, 1, &cur_gs_ds, 1, &gs_dyn_off);
        if (is_indirect || use_tess) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 16);
        else                         dev->fn.CmdDispatch(scb->real_cb, (total_tris * pipe->gs_invocations + 63u) / 64u, 1, 1);
        emit_pure_compute_barrier(scb);
    }

    // --- PASS 1.6: GPU-Driven Tess/GS Finalize (ZERO CPU Readback!) ---
    static const bool kNoOptV33PfpD = (sm_config().no_opt_v33_pfp);
    bool gs_fin_ind_bar_done = true;
    if (use_emit) {
        struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } gfpc = {
            0u, 0u, cap_tiles, gs_verts_per_prim, bin_topo_code, use_gs_vbuf ? gs_extra_v_base : extra_v_base, gs_max_out_prims,
            0xFFFFFFFFu, 1u, 0xFFFFFFFEu, 0xFFFFFFFFu
        };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &cur_gs_fin_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gfpc), &gfpc);
        dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
        if (!kNoOptV33PfpD && !do_xfb && pass_msaa == 1u && !use_prim_bin && !fused_quad && !small_tri_coop && !direct_depth_only && !use_gs_vbuf) {
            emit_pure_compute_barrier(scb);
            gs_fin_ind_bar_done = false;
        } else {
            emit_bin_to_indirect_barrier(scb);
            gs_fin_ind_bar_done = true;
        }
    }

    // --- PASS 1.7: Compute-Emulated VK_EXT_transform_feedback (Stream Output) Capture! ---
    if (do_xfb) {
        uint32_t xslot = dev->rast.xfb_meta_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_AUX_SLOTS;
        auto* xm = reinterpret_cast<SmXfbDrawMeta*>((uint8_t*)dev->rast.xfb_meta_ptr + (size_t)xslot * sizeof(SmXfbDrawMeta));
        SmXfbDrawMeta tmp{};
        bool xfb_ind = (is_indirect || use_emit);
        uint32_t xfb_vpp = (bin_topo_code == 5u) ? 1u
                         : ((bin_topo_code == 3u || bin_topo_code == 4u || bin_topo_code == 6u || bin_topo_code == 7u) ? 2u : 3u);
        uint32_t xfb_out_verts = total_tris * xfb_vpp;
        tmp.vert_count      = xfb_ind ? 0xFFFFFFFFu : xfb_out_verts;
        tmp.vert_stride_v4  = pipe->vert_stride_vec4;
        tmp.attr_cnt        = std::min<uint32_t>((uint32_t)pipe->xfb_attrs.size(), 32u);
        tmp.verts_per_prim  = xfb_vpp;
        tmp.pad0            = (bin_topo_code & 0xFFu) | (pipe->last_provoking_vertex ? 256u : 0u);
        tmp.pad1            = (!xfb_ind && instance_count > 1u) ? ((tris_per_inst & 0xFFFFu) | ((verts_per_inst & 0xFFFFu) << 16u)) : 0u;
        for (uint32_t b = 0; b < 4u; ++b) {
            tmp.dst_byte_offs[b] = (uint32_t)scb->xfb_offs[b];
            tmp.dst_max_bytes[b] = scb->xfb_bufs[b] ? (uint32_t)std::min<VkDeviceSize>(scb->xfb_sizes[b], scb->xfb_bufs[b]->size - scb->xfb_offs[b]) : 0u;
            tmp.strides[b]       = scb->xfb_bufs[b] ? pipe->xfb_strides[b] : 0u;
        }
        tmp.meta_idx  = cap_tiles;
        tmp.query_idx = (scb->active_xfb_qp && scb->active_xfb_qp->occ_buf) ? scb->active_xfb_idx : 0xFFFFFFFFu;
        for (uint32_t a = 0; a < tmp.attr_cnt; ++a) {
            const auto& at = pipe->xfb_attrs[a];
            tmp.attrs[a][0] = at.src_vec4;
            tmp.attrs[a][1] = at.src_comp;
            tmp.attrs[a][2] = (at.dst_buf & 3u) | ((at.n_comps & 7u) << 8u);
            tmp.attrs[a][3] = at.dst_off;
        }
        memcpy(xm, &tmp, sizeof(SmXfbDrawMeta));

        VkDescriptorSet xds = VK_NULL_HANDLE;
        {
            std::lock_guard<std::mutex> lk(dev->mtx);
            xds = dev->rast.xfb_ds[dev->rast.xfb_ds_cursor % dev->rast.xfb_ds.size()];
            dev->rast.xfb_ds_cursor++;
            VkBuffer xbufs[9] = {
                active_vert_buf,
                scb->xfb_bufs[0] ? scb->xfb_bufs[0]->real_buf : dev->rast.dummy_buf,
                scb->xfb_bufs[1] ? scb->xfb_bufs[1]->real_buf : dev->rast.dummy_buf,
                scb->xfb_bufs[2] ? scb->xfb_bufs[2]->real_buf : dev->rast.dummy_buf,
                scb->xfb_bufs[3] ? scb->xfb_bufs[3]->real_buf : dev->rast.dummy_buf,
                dev->rast.xfb_meta_buf,
                dev->rast.xfb_state_buf,
                S.tile_count_buf,
                (scb->active_xfb_qp && scb->active_xfb_qp->occ_buf) ? scb->active_xfb_qp->occ_buf : dev->rast.dummy_buf
            };
            VkDescriptorBufferInfo bi[9];
            VkWriteDescriptorSet ws[9];
            for (uint32_t k = 0; k < 9u; ++k) {
                bi[k] = {xbufs[k], 0, (k == 5u) ? sizeof(SmXfbDrawMeta) : VK_WHOLE_SIZE};
                ws[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, xds, k, 0, 1,
                         (k == 5u) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                         nullptr, &bi[k]};
            }
            dev->fn.UpdateDescriptorSets(dev->real_dev, 9, ws, 0, nullptr);
        }
        uint32_t x_dyn_off = xslot * (uint32_t)sizeof(SmXfbDrawMeta);
        uint32_t phase0 = 0u, phase1 = 1u;
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.xfb_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.xfb_pl, 0, 1, &xds, 1, &x_dyn_off);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.xfb_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &phase0);
        if (xfb_ind) dev->fn.CmdDispatch(scb->real_cb, 1024u, 1, 1);
        else         dev->fn.CmdDispatch(scb->real_cb, (xfb_out_verts + 63u) / 64u, 1, 1);
        emit_pure_compute_barrier(scb);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.xfb_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &phase1);
        dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
        sm_cb_mark_comp(scb);
        emit_compute_barrier(scb);
        if (eff_rast_discard) {
            scb->comp_state_dirty = true;
            return;
        }
    }

    // --- PASS 2+3 (+4+5 if depth-only): Hopper Single-Launch Co-Resident Persistent Uber-Kernel ---
    // Collapses Bin -> Barrier -> Fine (-> Barrier -> DepthOnly -> Barrier -> HiZ) into ONE inline PTX launch!
    bool hopper_uber_done = false;
    bool hopper_uber_dep_hiz_done = false;
    bool painter64_bin_ok = false;
    static const bool kEnableHopperUber = sm_config().hopper_uber;
    if (kEnableHopperUber && pass_msaa == 1u && !eff_dbias_float && !use_painter64 && !fused_quad_inline && !fused_quad && !small_tri_coop && !use_prim_bin &&
        !is_indirect && !use_emit && !use_single_idx_reuse && !blend_peel && !discard_peel && !want_fused_depth_m4 && !stipple_peel && !use_gs_vbuf &&
        !direct_depth_only && !stencil_only_fine && !early_stn &&
        !occ_active && (rflags2 & (SM_BIN_F2_GS_PRIM_ID | SM_BIN_F2_TOPO_BIT3)) == 0u && total_tris > 0u) {
        bool u_has_fs = (!eff_no_fs && pipe->fs_comp_pipe != VK_NULL_HANDLE);
        uint32_t u_dop = (rflags >> 4u) & 7u;
        bool u_can_fuse_dep = (!u_has_fs && eff_dwrite && dep_img != nullptr &&
                               (rflags & 8u) != 0u && (u_dop == 1u || u_dop == 3u || u_dop == 4u || u_dop == 6u));
        uint32_t u_fuse_bits = sm_fine_fuse_depth_bits(u_can_fuse_dep, can_use_hiz);
        uint64_t u_dep_bda = dep_img ? dep_img->attach_bda : dev->rast.dummy_buf_bda;
        uint64_t u_hiz_bda = (dep_img && dep_img->hiz_bda) ? dep_img->hiz_bda : dev->rast.dummy_buf_bda;
        const uint32_t s_max_tpt = sm_slot_max_tris_per_tile(S, tx, ty);
        if (sm_hopper_try_uber_bin_fine_hiz(
                scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
                S.tile_bins_bda, S.vis_bda, u_dep_bda, S.active_tiles_bda,
                u_hiz_bda, S.ind_disp_bda, total_tris, pipe->vert_stride_vec4,
                W, H, tx, ty, s_max_tpt, rflags, rflags, fine_rflags2 | u_fuse_bits,
                vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth,
                sc_x0, sc_y0, sc_x1, sc_y1, tris_per_inst, verts_per_inst,
                eff_min_db, eff_max_db, cap_tiles, S.sync_bda)) {
            hopper_uber_done = true;
            hopper_uber_dep_hiz_done = u_can_fuse_dep;
            if (u_has_fs || !u_can_fuse_dep) emit_bin_to_indirect_barrier(scb);
            else if (can_use_hiz && dep_img) dep_img->hiz_has_occluders = true;
        }
    }

    // v1.7 Hopper Zero-Bin Single-Launch Small-Tri Stencil-Only Fast-Path (<= 12 tris: skips Bin + Bin->Fine barrier!)
    if (pass_msaa == 1u && stencil_only_fine && small_tri_coop && !is_indirect && !use_emit && instance_count == 1u &&
        total_tris > 0u && total_tris <= 12u && topo_code <= 2u && !(topo_code == 2u && eff_prim_restart) &&
        !pipe->vs_writes_clip_dist && !pipe->vs_writes_cull_dist && !eff_dbias_active && !use_gs_vbuf &&
        dep_img != nullptr && dep_img->stencil_bda != 0ULL) {
        uint32_t stn_rflags = rflags | ((eff_dtest && dep_img != nullptr) ? 8u : 0u);
        uint64_t s_dep_bda = dep_img ? dep_img->attach_bda : dev->rast.dummy_buf_bda;
        if (sm_hopper_try_small_stencil_only(
                scb, S.clip_vert_bda, s_dep_bda, dep_img->stencil_bda,
                total_tris, pipe->vert_stride_vec4, W, H, tx, ty,
                stn_rflags, rflags2,
                vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth,
                sc_x0, sc_y0, sc_x1, sc_y1, eff_min_db, eff_max_db,
                stn_fc_packed, stn_bc_packed, stn_rf_packed, stn_ow_last ? 4u : 0u)) {
            sm_cb_mark_comp(scb);
            scb->comp_state_dirty = true;
            sm_advance_rast_slot(scb);
            return;
        }
    }

    // --- PASS 2: CUDARaster Binning + Fused Quad + Coop Small-Tri + Hi-Z + CuRast + Clip/Cull + Wireframe/Points ---
    const uint32_t s_max_tpt = sm_slot_max_tris_per_tile(S, tx, ty);
    const bool s_defer_ind_bar = (!kNoOptV34Draw3dPers && !direct_2d && !fused_quad && pass_msaa == 1u &&
                                  (small_pers_fine || sp_bpeel_pers || sp_dpeel_pers || m4_yslice_ok));
    bool s_ind_bar_done = true;
    if (!fused_quad_inline && !vs_quad_fused && !hopper_uber_done) {
        bool bin_is_ind = is_indirect || use_emit;
        uint32_t single_bin_f2 = rflags2 | (use_single_idx_reuse ? 4194304u : 0u) |
                                 ((fused_quad && pipe->fs_uses_flat_or_primid) ? 8388608u : 0u);
        SmBinPC bpc = { bin_is_ind ? 0xFFFFFFFFu : total_tris, pipe->vert_stride_vec4, W, H, tx, ty, s_max_tpt, rflags,
                        vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth, sc_x0, sc_y0, sc_x1, sc_y1,
                        tris_per_inst, verts_per_inst, use_gs_vbuf ? gs_extra_v_base : extra_v_base, extra_t_base,
                        eff_dbias_const, eff_dbias_slope, eff_dbias_clamp, eff_line_width, 0u, 0u,
                        single_bin_f2, eff_min_db, eff_max_db, cap_tiles };

        {
            static const bool kXraySubS = (sm_config().xray_sub);
            SmXrayGpuScope _xg_bin((g_sm_fault_trace_en || direct_2d || is_indirect || (kXraySubS && ((W == 64u && H == 64u && total_tris >= 1000u) || (W == 1280u && total_tris == 7200u)))) ? scb : nullptr, 7, "  -> Bin(tris=%u ind=%d d2d=%d)", total_tris, (int)bin_is_ind, (int)direct_2d);
            uint64_t sb_dep_bda = dep_img ? dep_img->attach_bda : dev->rast.dummy_buf_bda;
            uint64_t sb_hiz_bda = (dep_img && dep_img->hiz_bda) ? dep_img->hiz_bda : dev->rast.dummy_buf_bda;
            uint32_t sb_ctas = bin_is_ind
                ? std::min<uint32_t>(std::max(1u, dev->hopper.sm_count * 5u), 1024u)
                : std::max<uint32_t>(1u, (total_tris + 127u) / 128u);
            bool s_hopper_bin_ok = false;
            if (pass_msaa == 1u && use_painter64 && !bin_is_ind && !use_prim_bin && !fused_quad && !small_tri_coop && !direct_depth_only && !use_gs_vbuf) {
                painter64_bin_ok = sm_hopper_try_painter64_bin(
                    scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
                    S.tile_bins_bda, S.ind_disp_bda,
                    total_tris, pipe->vert_stride_vec4, W, H, rflags, single_bin_f2,
                    vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth,
                    sc_x0, sc_y0, sc_x1, sc_y1, tris_per_inst, verts_per_inst,
                    extra_v_base, extra_t_base, eff_dbias_const, eff_dbias_slope, eff_dbias_clamp, cap_tiles);
                s_hopper_bin_ok = painter64_bin_ok;
            }
            if (!s_hopper_bin_ok && pass_msaa == 1u && !eff_dbias_float && cons_pad == 0u && !use_prim_bin && !fused_quad && !small_tri_coop && !direct_depth_only && !use_gs_vbuf) {
                s_hopper_bin_ok = sm_hopper_try_dpx_bin(
                    scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
                    S.tile_bins_bda, S.vis_bda, sb_dep_bda, S.active_tiles_bda,
                    S.ind_disp_bda, sb_hiz_bda, dev->rast.mega_meta_bda, 0ULL,
                    bin_is_ind ? 0xFFFFFFFFu : total_tris, pipe->vert_stride_vec4, W, H, tx, ty, s_max_tpt,
                    rflags, single_bin_f2, vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth,
                    sc_x0, sc_y0, sc_x1, sc_y1, tris_per_inst, verts_per_inst, extra_v_base, extra_t_base,
                    eff_dbias_const, eff_dbias_slope, eff_dbias_clamp, eff_min_db, eff_max_db,
                    0u, 0u, cap_tiles, sb_ctas);
            }
            if (!s_hopper_bin_ok) {
                if (bin_is_ind && !gs_fin_ind_bar_done) emit_bin_to_indirect_barrier(scb);
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        use_prim_bin ? dev->rast.prim_bin_pipe : (use_single_idx_reuse ? dev->rast.bin_bda_pipe : dev->rast.bin_pipe));
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.bin_pl, 0, 1, &cur_bin_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.bin_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
                if (bin_is_ind) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 16);
                else            dev->fn.CmdDispatch(scb->real_cb, (fused_quad || small_tri_coop) ? 1u : ((total_tris + 63) / 64), 1, 1);
            }
        }
        if (direct_depth_only) {
            dep_img->hiz_valid = false;
            sm_cb_mark_comp(scb);
            scb->comp_state_dirty = true;
            sm_advance_rast_slot(scb);
            return;
        }
        if (direct_2d || fused_quad) {
            emit_pure_compute_barrier(scb);
        } else if (s_defer_ind_bar) {
            emit_pure_compute_barrier(scb);
            s_ind_bar_done = false;
        } else {
            emit_bin_to_indirect_barrier(scb);
        }
    }

    auto ensure_s_ind_bar = [&]() {
        if (!s_ind_bar_done) {
            emit_bin_to_indirect_barrier(scb);
            s_ind_bar_done = true;
        }
    };
    const uint32_t s_tile_wgs_all = std::min<uint32_t>(sm_get_persistent_wgs(dev), std::max<uint32_t>(1u, tx * ty));
    const bool s_pers_dh = (!kNoOptV34Draw3dPers && !direct_2d && !fused_quad &&
                            (small_pers_fine || sp_bpeel_pers || sp_dpeel_pers || (m4_yslice_ok && S.direct_reset_ds != VK_NULL_HANDLE)));

    // --- PASS 3 & 4: Fine Rasterizer + Inline Stencil-Only / Early-Stencil Compaction / Blend-Peeling / Null-FS / Depth-Only ---
    const uint32_t s_stn_fl = single_compact_stn ? 3u : (early_stn ? 1u : 0u);
    if (stencil_only_fine) {
        // v1.6 1-Pass Inline Stencil-Only Rasterization (ZERO vis_px, ZERO FS dispatch, ZERO Fine->FS barrier!)
        uint32_t s_fine_ws = sm_fine_ws_flags2(small_pers_fine, SM_DC_WS_FINE_0, SM_DC_WS_BASE);
        uint32_t stn_rflags = rflags | ((eff_dtest && dep_img != nullptr) ? 8u : 0u);
        SmFinePC fpc = { W, H, tx, s_max_tpt, stn_rflags, ty,
                         6u, 0u, eff_min_db, eff_max_db, fine_rflags2 | s_fine_ws, cap_tiles,
                         stn_fc_packed, stn_bc_packed, stn_rf_packed, stn_ow_last ? 4u : 0u };
        uint64_t s_dep_bda = dep_img ? dep_img->attach_bda : dev->rast.dummy_buf_bda;
        uint64_t s_stn_bda = dep_img ? dep_img->stencil_bda : 0ULL;
        uint32_t s_tile_wgs = s_tile_wgs_all;
        if (pass_msaa > 1u || !sm_hopper_try_fine_stencil(
                scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                s_dep_bda, S.active_tiles_bda, S.ind_disp_bda, s_stn_bda,
                W, H, tx, ty, s_max_tpt,
                fpc.flags, fpc.flags2, eff_min_db, eff_max_db, cap_tiles,
                fpc.stn_front_cfg, fpc.stn_back_cfg, fpc.stn_refs, fpc.stn_flags, s_tile_wgs)) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &cur_fine_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
            if (direct_2d)            dev->fn.CmdDispatch(scb->real_cb, tx, ty, 1);
            else if (small_pers_fine) dev->fn.CmdDispatch(scb->real_cb, s_tile_wgs, 1, 1);
            else {
                ensure_s_ind_bar();
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
            }
        }
        emit_draw_end_barrier(scb);
        scb->comp_state_dirty = true;
        sm_advance_rast_slot(scb);
        return;
    } else if (blend_peel) {
        static const bool kNoFusedBlendS = (sm_config().no_fused_blend);
        const bool can_s_fused_m4 = (!kNoFusedBlendS && !ref_mode_forced && !use_fs_nobind && !pstats_fs_active && dev->has_bda &&
                                     (!eff_stest || (dep_img != nullptr && dep_img->stencil_buf != VK_NULL_HANDLE)) &&
                                     !pipe->fs_writes_depth &&
                                     pipe->fs_fused_blend_ok &&
                                     S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL);
        const uint32_t s_m4_vm = sm_m4_var_mask(eff_stest, (dep_img != nullptr && dep_img->stencil_buf != VK_NULL_HANDLE),
                                                eff_dwrite, eff_dtest,
                                                eff_db_en || ((s_slot_extra_cfg & 512u) != 0u),
                                                dep_img != nullptr, s_slot_extra_cfg);
        VkPipeline s_m4_pipe = can_s_fused_m4 ? sm_get_fs_m4_pipe(dev, pipe, s_m4_vm, false) : VK_NULL_HANDLE;
        if (s_m4_pipe != VK_NULL_HANDLE && s_m4_pipe != pipe->fs_comp_pipe) {
            auto* fup = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + slot * sizeof(SmFsParamsUBO));
            fup->peel_in_base  = 0u;
            fup->ws_cursor_idx = 0u;
            fup->mat_filter_id = 0u;
            fup->extra_cfg     = (s_slot_extra_cfg & ~8388608u) | 32768u;
            if (eff_stest && ((rflags & 8u) != 0u)) {
                fup->stencil_enable = (eff_stest ? 1u : 0u) | ((dep_img && dep_img->stencil_buf) ? 2u : 0u) |
                                      4u | (((uint32_t)eff_dop & 7u) << 4u);
            }
            fup->qv_vb0_lo     = (uint32_t)(S.tile_count_bda & 0xFFFFFFFFULL);
            fup->qv_vb0_hi     = (uint32_t)(S.tile_count_bda >> 32);
            fup->qv_vb1_lo     = (uint32_t)(S.tile_bins_bda & 0xFFFFFFFFULL);
            fup->qv_vb1_hi     = (uint32_t)(S.tile_bins_bda >> 32);
            fup->qv_vb0_stride = s_max_tpt;
            fup->qv_vb1_stride = cap_tiles;
            fup->qv_vcount     = rflags;
            fup->qv_fvert      = ty;
            fup->qv_finst      = fine_rflags2;
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, s_m4_pipe);
            bind_fs_app_sets_and_push();
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                          pipe->layout->sm_set_index, 1, &cur_fs_ds, 1, &fs_dyn_off);
            if (pipe->fs_bindless_ok && dev->rast.bindless_ds) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                              pipe->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
            }
            {
                SmXrayGpuScope _xg_m4b(g_sm_fault_trace_en ? scb : nullptr, 7, "  -> M4FusedBlend(t=%u fsd=%d)", total_tris, (int)pipe->fs_has_discard);
                ensure_s_ind_bar();
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
            }
            emit_pure_compute_barrier(scb);
        } else {
        const uint32_t max_bpeels = max_bpeels_cur;
        if (use_sp_bpeel) {
            static const bool kXraySubS = (sm_config().xray_sub);
            uint32_t s_bp_ws = sp_bpeel_pers ? (4u | ((SM_DC_WS_FINE_0 - SM_DC_WS_BASE) << 3u)) : 0u;
            SmFinePC fpc = { W, H, tx, s_max_tpt, rflags, ty,
                             5u, 0u, eff_min_db, eff_max_db,
                             fine_rflags2 | SM_FINE_F2_BLEND_ORDER | s_bp_ws | sm_fine_sp_k_bits(max_bpeels) |
                             (s_sp_bpeel_ovf ? (0x00040000u | (1u << 20u)) : 0u), cap_tiles,
                             stn_fc_packed, stn_bc_packed, stn_rf_packed, s_stn_fl };
            uint64_t s_dep_bda = dep_img ? dep_img->attach_bda : dev->rast.dummy_buf_bda;
            uint64_t s_stn_bda = dep_img ? dep_img->stencil_bda : 0ULL;
            uint32_t s_tile_wgs = s_tile_wgs_all;
            {
                SmXrayGpuScope _xg_bfn((g_sm_fault_trace_en || (kXraySubS && (is_indirect || (W == 1280u && total_tris == 7200u)))) ? scb : nullptr, 7, "  -> BPeelFine(k=%u ovf=%d)", max_bpeels, (int)s_sp_bpeel_ovf);
                if (pass_msaa > 1u || !sm_hopper_try_fine_bpeel(
                        scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                        S.vis_bda, s_dep_bda, S.active_tiles_bda, S.ind_disp_bda, s_stn_bda,
                        W, H, tx, ty, s_max_tpt,
                        fpc.flags, fpc.flags2, eff_min_db, eff_max_db, cap_tiles,
                        fpc.stn_front_cfg, fpc.stn_back_cfg, fpc.stn_refs, fpc.stn_flags, s_tile_wgs)) {
                    fpc.flags2 &= ~s_bp_ws;
                    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &cur_fine_ds, 0, nullptr);
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                    ensure_s_ind_bar();
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
                }
            }
            if (single_compact_stn) emit_bin_to_indirect_barrier(scb);
            else                    emit_pure_compute_barrier(scb);

            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    small_pers_fs ? s_fs_p1 : (use_fs_nobind ? pipe->fs_nobind_pipe : pipe->fs_comp_pipe));
            bind_fs_app_sets_and_push();
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                          pipe->layout->sm_set_index, 1, &cur_fs_ds, 1, &fs_dyn_off);
            if (bind_fs_bl_ds) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                              pipe->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
            }
            {
                SmXrayGpuScope _xg_bfs((g_sm_fault_trace_en || (kXraySubS && (is_indirect || (W == 1280u && total_tris == 7200u)))) ? scb : nullptr, 7, "  -> BPeelFS(k=%u ovf=%d)", max_bpeels, (int)s_sp_bpeel_ovf);
                if (small_pers_fs) {
                    dev->fn.CmdDispatch(scb->real_cb, s_tile_wgs, 1, 1);
                } else {
                    if (!single_compact_stn) ensure_s_ind_bar();
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf,
                                                single_compact_stn ? ((VkDeviceSize)SM_DC_PEEL_HDR_BASE * 4u) : 32u);
                }
            }
            if (s_sp_bpeel_ovf) {
                const uint32_t n_ovf = sm_sp_ovf_rounds_for_k(max_bpeels, true);
                SmXrayGpuScope _xg_bovf((g_sm_fault_trace_en || (kXraySubS && is_indirect)) ? scb : nullptr, 7, "  -> BPeelOvf(r=%u)", n_ovf);
                const uint32_t nt = tx * ty;
                emit_bin_to_indirect_barrier(scb);
                for (uint32_t r = 1u; r <= n_ovf; ++r) {
                    const uint32_t pp = (r - 1u) & 1u;
                    const uint32_t in_base = s_bp_clean_base + (1u + pp) * nt;
                    const VkDeviceSize in_hdr_off = (VkDeviceSize)sm_sp_ovf_peel_hdr(r) * 4u;
                    const VkDeviceSize fs_hdr_off = (VkDeviceSize)sm_sp_ovf_fs_hdr(r) * 4u;
                    const bool is_last = (r == n_ovf);
                    uint32_t cf2 = fine_rflags2 | SM_FINE_F2_BLEND_ORDER | sm_fine_sp_k_bits(max_bpeels) | SM_FINE_F2_SP_CONT_ROUND |
                                   (is_last ? (0x00800000u | sm_sp_ovf_sel_bits(r)) : (0x00040000u | sm_sp_ovf_sel_bits(r + 1u)));
                    SmFinePC cfpc = { W, H, tx, s_max_tpt, rflags, ty,
                                      5u, in_base, eff_min_db, eff_max_db, cf2, cap_tiles,
                                      stn_fc_packed, stn_bc_packed, stn_rf_packed, s_stn_fl };
                    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &cur_fine_ds, 0, nullptr);
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cfpc), &cfpc);
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, in_hdr_off);
                    emit_bin_to_indirect_barrier(scb);

                    uint32_t ovf_off = s_bp_ovf_slot * (uint32_t)sizeof(SmFsParamsUBO);
                    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, use_fs_nobind ? pipe->fs_nobind_pipe : pipe->fs_comp_pipe);
                    bind_fs_app_sets_and_push();
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                                  pipe->layout->sm_set_index, 1, &cur_fs_ds, 1, &ovf_off);
                    if (bind_fs_bl_ds) {
                        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                                      pipe->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
                    }
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, fs_hdr_off);
                    emit_pure_compute_barrier(scb);
                }
                SmFinePC clpc = { W, H, tx, s_max_tpt, rflags, ty,
                                  3u, s_bp_clean_base, eff_min_db, eff_max_db, sm_fine_sp_k_bits(max_bpeels), cap_tiles };
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &cur_fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(clpc), &clpc);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(SM_DC_PEEL_HDR_BASE + 16u) * 4u);
            }
            emit_pure_compute_barrier(scb);
        } else {
            const uint32_t mp_bpeels = std::min<uint32_t>(max_bpeels, 6u);
            const uint32_t num_tiles = tx * ty;
            const uint32_t tile_wgs  = std::min<uint32_t>(sm_get_persistent_wgs(dev), std::max<uint32_t>(1u, num_tiles));
            const VkDeviceSize disp_offs[6] = {
                32u, (SM_DC_PEEL_HDR_BASE + 0u) * 4u, (SM_DC_PEEL_HDR_BASE + 4u) * 4u,
                (SM_DC_PEEL_HDR_BASE + 8u) * 4u, (SM_DC_PEEL_HDR_BASE + 12u) * 4u, (SM_DC_PEEL_HDR_BASE + 16u) * 4u
            };
            const uint32_t peel_hdrs[6] = {
                SM_DC_PEEL_HDR_BASE + 0u, SM_DC_PEEL_HDR_BASE + 4u, SM_DC_PEEL_HDR_BASE + 8u,
                SM_DC_PEEL_HDR_BASE + 12u, SM_DC_PEEL_HDR_BASE + 16u, 0u
            };
            for (uint32_t iter = 0u; iter < mp_bpeels; ++iter) {
                uint32_t ws_f2 = pers_bpeel ? (4u | (((SM_DC_WS_PEEL_FINE + iter) - SM_DC_WS_BASE) << 3u) | (iter << 8u)) : 0u;
                uint32_t out_h = (iter + 1u < mp_bpeels) ? peel_hdrs[iter] : 0u;
                SmFinePC fpc = { W, H, tx, s_max_tpt, rflags, ty,
                                 (iter == 0u) ? 1u : 2u, iter * num_tiles, eff_min_db, eff_max_db,
                                 fine_rflags2 | SM_FINE_F2_BLEND_ORDER | ws_f2 | (out_h << 16u), cap_tiles };
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &cur_fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                {
                    SmXrayGpuScope _xg_mpf(g_sm_fault_trace_en ? scb : nullptr, 7, "  -> MPBPeelFine(it=%u/%u p=%d)", iter, mp_bpeels, (int)pers_bpeel);
                    if (pers_bpeel) {
                        dev->fn.CmdDispatch(scb->real_cb, tile_wgs, 1, 1);
                    } else {
                        if (iter == 0u) ensure_s_ind_bar();
                        dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, disp_offs[iter]);
                    }
                }
                if (pers_bpeel || iter + 1u == mp_bpeels) emit_pure_compute_barrier(scb);
                else                                      emit_bin_to_indirect_barrier(scb);

                uint32_t bp_off = bp_fs_slots[iter] * (uint32_t)sizeof(SmFsParamsUBO);
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        use_fs_nobind ? pipe->fs_nobind_pipe : (pers_bpeel ? sm_get_fs_mode_pipe(dev, pipe, 1u) : pipe->fs_comp_pipe));
                bind_fs_app_sets_and_push();
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                              pipe->layout->sm_set_index, 1, &cur_fs_ds, 1, &bp_off);
                if (bind_fs_bl_ds) {
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                                  pipe->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
                }
                {
                    SmXrayGpuScope _xg_mpfs(g_sm_fault_trace_en ? scb : nullptr, 7, "  -> MPBPeelFS(it=%u/%u p=%d)", iter, max_bpeels, (int)pers_bpeel);
                    if (pers_bpeel) {
                        dev->fn.CmdDispatch(scb->real_cb, tile_wgs, 1, 1);
                    } else {
                        if (iter == 0u) ensure_s_ind_bar();
                        dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, disp_offs[iter]);
                    }
                }
                emit_pure_compute_barrier(scb);
            }
            // Mode 3 cleanup: clears tile_counts, active flags, AND vis_px on all active tiles -> guaranteed 0 VisBuf leaks!
            uint32_t clean_ws_f2 = pers_bpeel ? (4u | ((SM_DC_WS_PEEL_CLEAN - SM_DC_WS_BASE) << 3u)) : 0u;
            SmFinePC cpc = { W, H, tx, s_max_tpt, rflags, ty, 3u, 0u, eff_min_db, eff_max_db, fine_rflags2 | clean_ws_f2, cap_tiles };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &cur_fine_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
            if (pers_bpeel) {
                dev->fn.CmdDispatch(scb->real_cb, tile_wgs, 1, 1);
            } else {
                ensure_s_ind_bar();
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32);
            }
            emit_pure_compute_barrier(scb);
        }
        } // end else (fallback sp_blend / multipass blend_peel)
    } else if (stipple_peel) {
        SmFinePC fpc = { W, H, tx, s_max_tpt, rflags, ty,
                         4u, 0u, eff_min_db, eff_max_db,
                         fine_rflags2 | (3u << 13u), cap_tiles };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &cur_fine_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
        ensure_s_ind_bar();
        dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
        emit_pure_compute_barrier(scb);

        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, use_fs_nobind ? pipe->fs_nobind_pipe : pipe->fs_comp_pipe);
        bind_fs_app_sets_and_push();
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                      pipe->layout->sm_set_index, 1, &cur_fs_ds, 1, &fs_dyn_off);
        if (bind_fs_bl_ds) {
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                          pipe->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
        }
        dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
        emit_pure_compute_barrier(scb);
    } else if (discard_peel) {
        uint32_t s_dp_ws = sp_dpeel_pers ? (4u | ((SM_DC_WS_FINE_0 - SM_DC_WS_BASE) << 3u)) : 0u;
        SmFinePC fpc = { W, H, tx, s_max_tpt, rflags, ty,
                         4u, 0u, eff_min_db, eff_max_db,
                         fine_rflags2 | s_dp_ws | sm_fine_sp_k_bits(s_kDP) | (s_sp_dpeel_ovf ? (0x00040000u | (1u << 20u)) : 0u),
                         cap_tiles, stn_fc_packed, stn_bc_packed, stn_rf_packed, s_stn_fl };
        uint64_t s_dep_bda = dep_img ? dep_img->attach_bda : dev->rast.dummy_buf_bda;
        uint64_t s_hiz_bda = (dep_img && dep_img->hiz_bda) ? dep_img->hiz_bda : dev->rast.dummy_buf_bda;
        uint32_t s_tile_wgs = s_tile_wgs_all;
        if (ref_mode_forced || pass_msaa > 1u || s_stn_fl != 0u ||
            !sm_hopper_try_fine_sp(scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                                   S.vis_bda, s_dep_bda, S.active_tiles_bda, s_hiz_bda, S.ind_disp_bda,
                                   W, H, tx, ty, s_max_tpt,
                                   fpc.flags, fpc.flags2, eff_min_db, eff_max_db, cap_tiles, s_tile_wgs)) {
            fpc.flags2 &= ~s_dp_ws;
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &cur_fine_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
            ensure_s_ind_bar();
            dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
        }
        if (single_compact_stn) emit_bin_to_indirect_barrier(scb);
        else                    emit_pure_compute_barrier(scb);

        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                small_pers_fs ? s_fs_p1 : (use_fs_nobind ? pipe->fs_nobind_pipe : pipe->fs_comp_pipe));
        bind_fs_app_sets_and_push();
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                      pipe->layout->sm_set_index, 1, &cur_fs_ds, 1, &fs_dyn_off);
        if (bind_fs_bl_ds) {
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                          pipe->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
        }
        if (small_pers_fs) {
            dev->fn.CmdDispatch(scb->real_cb, s_tile_wgs, 1, 1);
        } else {
            if (!single_compact_stn) ensure_s_ind_bar();
            dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf,
                                        single_compact_stn ? ((VkDeviceSize)SM_DC_PEEL_HDR_BASE * 4u) : 32u);
        }
        if (s_sp_dpeel_ovf) {
            const uint32_t n_ovf = sm_sp_ovf_rounds_for_k(s_kDP, false);
            const uint32_t nt = tx * ty;
            emit_bin_to_indirect_barrier(scb);
            for (uint32_t r = 1u; r <= n_ovf; ++r) {
                const uint32_t pp = (r - 1u) & 1u;
                const uint32_t in_base = s_dp_clean_base + (1u + pp) * nt;
                const uint32_t in_hdr_w = sm_sp_ovf_peel_hdr(r);
                const VkDeviceSize in_hdr_off = (VkDeviceSize)in_hdr_w * 4u;
                const VkDeviceSize fs_hdr_off = (VkDeviceSize)sm_sp_ovf_fs_hdr(r) * 4u;
                const bool is_last = (r == n_ovf);
                uint32_t cf2 = fine_rflags2 | sm_fine_sp_k_bits(s_kDP) | SM_FINE_F2_SP_CONT_ROUND |
                               (is_last ? (0x00800000u | sm_sp_ovf_sel_bits(r)) : (0x00040000u | sm_sp_ovf_sel_bits(r + 1u)));
                const uint32_t ovf_ws_f2 = sm_fine_ws_flags2(true, SM_DC_WS_PEEL_FINE + (r - 1u), SM_DC_WS_BASE);
                if (ref_mode_forced || pass_msaa > 1u || s_stn_fl != 0u ||
                    !sm_hopper_try_fine_sp(scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                                           S.vis_bda, s_dep_bda, S.active_tiles_bda, s_hiz_bda, S.ind_disp_bda,
                                           W, H, tx, ty, s_max_tpt,
                                           rflags, cf2 | ovf_ws_f2, eff_min_db, eff_max_db, cap_tiles, s_tile_wgs,
                                           in_base, in_hdr_w)) {
                    SmFinePC cfpc = { W, H, tx, s_max_tpt, rflags, ty,
                                      4u, in_base, eff_min_db, eff_max_db, cf2, cap_tiles,
                                      stn_fc_packed, stn_bc_packed, stn_rf_packed, s_stn_fl };
                    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &cur_fine_ds, 0, nullptr);
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cfpc), &cfpc);
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, in_hdr_off);
                }
                emit_bin_to_indirect_barrier(scb);

                uint32_t ovf_off = s_dp_ovf_slot * (uint32_t)sizeof(SmFsParamsUBO);
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, use_fs_nobind ? pipe->fs_nobind_pipe : pipe->fs_comp_pipe);
                bind_fs_app_sets_and_push();
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                              pipe->layout->sm_set_index, 1, &cur_fs_ds, 1, &ovf_off);
                if (bind_fs_bl_ds) {
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                                  pipe->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
                }
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, fs_hdr_off);
                emit_pure_compute_barrier(scb);
            }
            SmFinePC clpc = { W, H, tx, s_max_tpt, rflags, ty,
                              3u, s_dp_clean_base, eff_min_db, eff_max_db, sm_fine_sp_k_bits(s_kDP), cap_tiles };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &cur_fine_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(clpc), &clpc);
            dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(SM_DC_PEEL_HDR_BASE + 16u) * 4u);
        }
        emit_pure_compute_barrier(scb);
    } else if (want_fused_depth_m4) {
        const uint32_t s_m4_vm = sm_m4_var_mask(eff_stest, (dep_img != nullptr && dep_img->stencil_buf != VK_NULL_HANDLE),
                                                eff_dwrite, eff_dtest,
                                                eff_db_en || ((s_slot_extra_cfg & 512u) != 0u),
                                                dep_img != nullptr, s_slot_extra_cfg);
        VkPipeline s_m4_pipe = !pstats_fs_active ? sm_get_fs_m4_pipe(dev, pipe, s_m4_vm, false) : VK_NULL_HANDLE;
        if (s_m4_pipe != VK_NULL_HANDLE && s_m4_pipe != pipe->fs_comp_pipe) {
            auto* fup = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + slot * sizeof(SmFsParamsUBO));
            fup->peel_in_base  = 0u;
            fup->ws_cursor_idx = 0u;
            fup->extra_cfg     = (s_slot_extra_cfg & ~8388608u) | (any_blend ? 32768u : 0u);
            fup->qv_vb0_lo     = (uint32_t)(S.tile_count_bda & 0xFFFFFFFFULL);
            fup->qv_vb0_hi     = (uint32_t)(S.tile_count_bda >> 32);
            fup->qv_vb1_lo     = (uint32_t)(S.tile_bins_bda & 0xFFFFFFFFULL);
            fup->qv_vb1_hi     = (uint32_t)(S.tile_bins_bda >> 32);
            fup->qv_vb0_stride = s_max_tpt;
            fup->qv_vb1_stride = cap_tiles;
            fup->qv_vcount     = rflags;
            fup->qv_fvert      = ty;
            fup->qv_finst      = fine_rflags2;
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, s_m4_pipe);
            bind_fs_app_sets_and_push();
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                          pipe->layout->sm_set_index, 1, &cur_fs_ds, 1, &fs_dyn_off);
            if (pipe->fs_bindless_ok && dev->rast.bindless_ds) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                              pipe->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
            }
            if (m4_yslice_ok) {
                const uint32_t nt = tx * ty;
                const uint32_t y_slices = (nt <= 16u) ? ((total_tris >= 2048u) ? 16u : 8u)
                                        : ((nt <= 32u) ? ((total_tris >= 2048u) ? 8u : 4u)
                                                       : ((total_tris >= 2048u) ? 6u : 4u));
                dev->fn.CmdDispatch(scb->real_cb, nt, y_slices, 1u);
                emit_pure_compute_barrier(scb);
                if (nt > 32u) {
                    // Opt 34.1: Cached SM_FS_MODE=4 shaders self-clear tile_counts[0..31]; clear [32..nt-1] + active flags here!
                    const uint32_t fl_start = (cap_tiles + 8u + 32u) & ~3u;
                    const uint32_t fl_words = (cap_tiles + 8u + nt) - fl_start;
                    if (S.tile_count_bda != 0ULL &&
                        sm_hopper_try_clear_u32_range(scb, S.tile_count_bda + 32u * 4ULL, (uint64_t)(nt - 32u) * 4ULL, 0u) &&
                        sm_hopper_try_clear_u32_range(scb, S.tile_count_bda + (uint64_t)fl_start * 4ULL, (uint64_t)fl_words * 4ULL, 0u)) {
                        emit_pure_compute_barrier(scb);
                    } else {
                        emit_compute_barrier(scb);
                        dev->fn.CmdFillBuffer(scb->real_cb, S.tile_count_buf, 32u * 4u, (VkDeviceSize)(nt - 32u) * 4u, 0u);
                        dev->fn.CmdFillBuffer(scb->real_cb, S.tile_count_buf, (VkDeviceSize)(cap_tiles + 8u + 32u) * 4u, (VkDeviceSize)(nt - 32u) * 4u, 0u);
                        sm_cb_mark_xfer(scb);
                        emit_xfer_to_compute_barrier(scb);
                    }
                }
            } else {
                ensure_s_ind_bar();
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
                emit_pure_compute_barrier(scb);
            }
        }
    } else {
        if (!fused_quad && !hopper_uber_done) {
            uint32_t s_fine_ws = sm_fine_ws_flags2(small_pers_fine, SM_DC_WS_FINE_0, SM_DC_WS_BASE);
            SmFinePC fpc = { W, H, tx, s_max_tpt, rflags, ty,
                             0u, 0u, eff_min_db, eff_max_db, fine_rflags2 | s_fine_ws, cap_tiles,
                             stn_fc_packed, stn_bc_packed, stn_rf_packed, s_stn_fl };
            uint64_t s_dep_bda = dep_img ? dep_img->attach_bda : dev->rast.dummy_buf_bda;
            uint64_t s_hiz_bda = (dep_img && dep_img->hiz_bda) ? dep_img->hiz_bda : dev->rast.dummy_buf_bda;
            uint32_t s_tile_wgs = s_tile_wgs_all;
            static const bool kXraySubS = (sm_config().xray_sub);
            SmXrayGpuScope _xg_fn((g_sm_fault_trace_en || direct_2d || is_indirect || (kXraySubS && ((W == 64u && H == 64u && total_tris >= 1000u) || (W == 1280u && total_tris == 7200u)))) ? scb : nullptr, 7, "  -> Fine(%ux%u d2d=%d)", W, H, (int)direct_2d);
            bool s_painter_only = (((rflags & 8u) == 0u) || use_late_z || (((rflags >> 4u) & 7u) == 7u));
            bool s_hopper_fine_ok = false;
            uint64_t s_stn_bda = dep_img ? dep_img->stencil_bda : 0ULL;
            if (painter64_bin_ok) {
                if (s_depth64_ok) {
                    s_hopper_fine_ok = sm_hopper_try_depth64_fine(
                        scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                        S.vis_bda, s_dep_bda, total_tris, W, H, tx, ty, fpc.flags,
                        eff_min_db, eff_max_db, cap_tiles);
                } else {
                    // CRITICAL: when use_late_z (fs_writes_depth=1), clear eff_dtest bit 3 (8u) so hopper_painter64_fine
                    // executes TRUE strict-descending painter mode with immediate full-subtile coverage early-exit!
                    uint32_t p64_flags = s_painter_only ? (fpc.flags & ~8u) : fpc.flags;
                    s_hopper_fine_ok = sm_hopper_try_painter64_fine(
                        scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                        S.vis_bda, s_dep_bda, total_tris, W, H, tx, ty, p64_flags,
                        eff_min_db, eff_max_db, cap_tiles);
                }
            }
            if (!s_hopper_fine_ok && pass_msaa == 1u && s_stn_fl == 0u && s_painter_only && tx * ty <= 64u) {
                s_hopper_fine_ok = sm_hopper_try_painter_subtile_fine(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, s_dep_bda, W, H, tx, ty, s_max_tpt,
                    fpc.flags, fpc.flags2, eff_min_db, eff_max_db, cap_tiles, S.sync_bda);
            }
            if (!s_hopper_fine_ok && pass_msaa == 1u) {
                s_hopper_fine_ok = sm_hopper_try_fine_v17(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, s_dep_bda, S.active_tiles_bda, s_hiz_bda, S.ind_disp_bda, s_stn_bda,
                    W, H, tx, ty, s_max_tpt,
                    fpc.flags, fpc.flags2, eff_min_db, eff_max_db, cap_tiles,
                    fpc.stn_front_cfg, fpc.stn_back_cfg, fpc.stn_refs, fpc.stn_flags, s_tile_wgs);
            }
            if (!s_hopper_fine_ok && pass_msaa == 1u && s_stn_fl == 0u && !s_painter_only && (fpc.flags & 65536u) == 0u) {
                s_hopper_fine_ok = sm_hopper_try_fine(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, s_dep_bda, S.active_tiles_bda, s_hiz_bda, S.ind_disp_bda,
                    W, H, tx, ty, s_max_tpt,
                    fpc.flags, fpc.flags2, eff_min_db, eff_max_db, cap_tiles, s_tile_wgs);
            }
            if (!s_hopper_fine_ok) {
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &cur_fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                if (direct_2d)            dev->fn.CmdDispatch(scb->real_cb, tx, ty, 1);
                else if (small_pers_fine) dev->fn.CmdDispatch(scb->real_cb, s_tile_wgs, 1, 1);
                else {
                    ensure_s_ind_bar();
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
                }
            }
            if (single_compact_stn) emit_bin_to_indirect_barrier(scb);
            else                    emit_pure_compute_barrier(scb);
        }

        // --- PASS 4: Hybrid Active-Tile / Coherent-2D / SpecConst Dedicated Fused-Quad FS (SM_FS_MODE=2/3) ---
        if (!eff_no_fs && pipe->fs_comp_pipe) {
            if (__builtin_expect(g_sm_tap_enabled && scb->tap_in_gbuf_rp, 0) && !fused_quad) {
                uint32_t gid = scb->tap_cur_draw_id;
                sm_tap_stamp_vis_ids(scb, rslot, W, H, &gid, 1u, gid);
            }
            VkPipeline fs_exec_pipe = use_fs_nobind
                ? pipe->fs_nobind_pipe
                : (fused_quad_inline
                    ? sm_get_fs_mode_pipe(dev, pipe, 3u)
                    : (fused_quad
                        ? sm_get_fs_mode_pipe(dev, pipe, 2u)
                        : (small_pers_fs ? s_fs_p1 : pipe->fs_comp_pipe)));
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fs_exec_pipe);
            bind_fs_app_sets_and_push();
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                          pipe->layout->sm_set_index, 1, &cur_fs_ds, 1, &fs_dyn_off);
            if (bind_fs_bl_ds) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                              pipe->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
            }
            {
                static const bool kXraySubS = (sm_config().xray_sub);
                SmXrayGpuScope _xg_fs((g_sm_fault_trace_en || direct_2d || is_indirect || (kXraySubS && ((W == 64u && H == 64u && total_tris >= 1000u) || (W == 1280u && total_tris == 7200u)))) ? scb : nullptr,
                                      7, "  -> FS(%ux%u d2d=%d p=%p)", W, H, (int)direct_2d, (void*)pipe);
                if (fused_quad_inline)            dev->fn.CmdDispatch(scb->real_cb, q_tnx, q_tny, 1);
                else if (direct_2d || fused_quad) dev->fn.CmdDispatch(scb->real_cb, tx, ty, 1);
                else if (small_pers_fs)           dev->fn.CmdDispatch(scb->real_cb, s_tile_wgs_all, 1, 1);
                else {
                    if (!single_compact_stn) ensure_s_ind_bar();
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf,
                                                single_compact_stn ? ((VkDeviceSize)SM_DC_PEEL_HDR_BASE * 4u) : 32u);
                }
            }
            if (fused_quad && eff_dwrite && dep_img) dep_img->hiz_valid = false;
            bool do_hiz_upd = !fused_quad && eff_dwrite && can_use_hiz && !(pipe->fs_has_discard_or_depth && depth_ordered_op);
            if (do_hiz_upd) emit_pure_compute_barrier(scb);
        } else if ((occ_active || eff_drect_en) && dev->rast.null_fs_occ_pipe) {
            // Null-FS Occlusion Query draw: count passing samples into sm_occ_counts AND clear vis_px (0 VisBuf leaks!)
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.null_fs_occ_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.null_fs_occ_pl,
                                          0, 1, &cur_fs_ds, 1, &fs_dyn_off);
            if (direct_2d) {
                dev->fn.CmdDispatch(scb->real_cb, tx, ty, 1);
            } else {
                ensure_s_ind_bar();
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32);
            }
            if (eff_dwrite && can_use_hiz) emit_pure_compute_barrier(scb);
        } else if (!hopper_uber_dep_hiz_done) {
            const uint32_t s_dep_ws = s_pers_dh ? SM_DC_WS_FS_0 : 0u;
            struct { uint32_t w, h, dwrite, tx, ty, ws_cursor; } dpc = {
                W, H, ((eff_dwrite && dep_img != nullptr) ? 1u : 0u) | ((pass_msaa > 1u) ? (2u | (pass_msaa_2x ? 4u : 0u)) : 0u), tx | (direct_2d ? 0x80000000u : 0u), ty, s_dep_ws
            };
            uint64_t s_dep_bda = dep_img ? dep_img->attach_bda : dev->rast.dummy_buf_bda;
            if (pass_msaa > 1u || !sm_hopper_try_depth_only(scb, S.tri_setup_bda, S.vis_bda, s_dep_bda,
                                          S.active_tiles_bda, S.ind_disp_bda,
                                          dpc.w, dpc.h, dpc.dwrite, tx, ty, direct_2d, s_dep_ws, s_tile_wgs_all)) {
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.depth_only_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.depth_only_pl, 0, 1, &cur_dep_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.depth_only_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
                if (direct_2d)     dev->fn.CmdDispatch(scb->real_cb, tx, ty, 1);
                else if (s_pers_dh) dev->fn.CmdDispatch(scb->real_cb, s_tile_wgs_all, 1, 1);
                else {
                    ensure_s_ind_bar();
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32);
                }
            }
            if (eff_dwrite && can_use_hiz) emit_pure_compute_barrier(scb);
        }
    }

    // --- PASS 5: Incremental Coarse Hi-Z Refresh ---
    if (!fused_quad && !hopper_uber_dep_hiz_done && eff_dwrite && can_use_hiz && !(!eff_no_fs && pipe->fs_comp_pipe && pipe->fs_has_discard_or_depth && depth_ordered_op && !want_fused_depth_m4)) {
        const uint32_t s_hiz_ws = s_pers_dh ? SM_DC_WS_HIZ : 0u;
        struct { uint32_t w, h, tx, d2d, ty, ws_cursor; } hpc = { W, H, tx, direct_2d ? 1u : 0u, ty, s_hiz_ws };
        uint64_t s_dep_bda = dep_img ? dep_img->attach_bda : dev->rast.dummy_buf_bda;
        uint64_t s_hiz_bda = (dep_img && dep_img->hiz_bda) ? dep_img->hiz_bda : dev->rast.dummy_buf_bda;
        if (!sm_hopper_try_hiz_update(scb, S.active_tiles_bda, s_dep_bda, s_hiz_bda,
                                      S.ind_disp_bda, S.vis_bda,
                                      hpc.w, hpc.h, hpc.tx, hpc.ty, hpc.d2d, s_hiz_ws, s_tile_wgs_all)) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.hiz_update_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.hiz_update_pl, 0, 1, &cur_hiz_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.hiz_update_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hpc), &hpc);
            if (direct_2d)      dev->fn.CmdDispatch(scb->real_cb, tx, ty, 1);
            else if (s_pers_dh) dev->fn.CmdDispatch(scb->real_cb, s_tile_wgs_all, 1, 1);
            else {
                ensure_s_ind_bar();
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32);
            }
        }
        dep_img->hiz_has_occluders = true;
    }
    sm_cb_mark_comp(scb);
    scb->comp_state_dirty = true;
    sm_advance_rast_slot(scb);
}

static void sm_execute_draw_compute(SmCommandBuffer* scb, uint32_t vert_or_idx_count, uint32_t instance_count,
                                    uint32_t first_vert_or_idx, int32_t vertex_offset, uint32_t first_instance, bool indexed) {
    sm_execute_draw_core(scb, vert_or_idx_count, instance_count, first_vert_or_idx, vertex_offset, first_instance, indexed, nullptr, 0);
}
void sm_execute_mdi_fast(SmCommandBuffer* scb, SmBuffer* sb, VkDeviceSize offset,
                         SmBuffer* ctb, VkDeviceSize countOff, uint32_t drawCount,
                         uint32_t stride, bool indexed) {
    if (drawCount == 0u || !sb) return;
    if (drawCount == 1u) {
        sm_execute_draw_core(scb, 0, 1, 0, 0, 0, indexed, sb, offset, ctb, countOff, 0u);
        return;
    }
    auto* dev = scb->dev;
    static const bool kMdiGpuCompact = (!sm_config().no_mdi_compact);
    const uint32_t kMdiCompactMin = sm_config().mdi_compact_min;
    const bool can_gpu_compact = (kMdiGpuCompact && (ctb != nullptr || drawCount >= kMdiCompactMin) &&
                                  dev->has_bda && dev->rast.mdi_compact_pipe != VK_NULL_HANDLE &&
                                  dev->rast.mega_meta_bda != 0ULL && dev->rast.vs_ubo_bda != 0ULL &&
                                  sb->bda_addr != 0ULL && (!ctb || ctb->bda_addr != 0ULL) &&
                                  (stride & 3u) == 0u && stride >= (indexed ? 20u : 16u) &&
                                  sm_wave_cwd_enabled(dev, scb) &&
                                  (sm_get_pers_mask(dev) & 0x01u) != 0u);
    uint32_t base_i = 0u;
    if (can_gpu_compact) {
        static const bool kOptV10MdiLockstep = (!sm_config().no_opt_v10);
        if (!kOptV10MdiLockstep && !scb->rp_buckets.empty()) sm_flush_draw_batch(scb);
        while (base_i < drawCount) {
            uint32_t chunk = std::min<uint32_t>(drawCount - base_i, 2048u);
            // Record 1 template draw through full validation pipeline
            if (kOptV10MdiLockstep) scb->force_new_mdi_bucket = true;
            sm_execute_draw_core(scb, 0, 1, 0, 0, 0, indexed, sb, offset + (VkDeviceSize)base_i * stride, ctb, countOff, base_i);
            scb->force_new_mdi_bucket = false;
            bool promoted = false;
            if (scb->fast_ind.valid && scb->fast_ind.bk_idx < scb->rp_buckets.size()) {
                auto& B = scb->rp_buckets[scb->fast_ind.bk_idx];
                const bool batch_has_fs = (B.fs_owner_pipe && B.fs_owner_pipe->fs_comp_pipe != VK_NULL_HANDLE);
                const bool batch_early_stn = ((B.stn_flags & 1u) != 0u) && batch_has_fs;
                const bool small_dep = (!batch_has_fs && (uint64_t)B.W * (uint64_t)B.H <= 16384ULL);
                const bool any_vs_sf = (B.draws.size() == 1u && B.draws[0].vs_owner_pipe &&
                                        (B.draws[0].vs_owner_pipe->vs_has_side_effects || B.draws[0].vs_owner_pipe->bda_write_mode != 0u));
                const bool any_fs_sf = (B.fs_owner_pipe && B.fs_owner_pipe->fs_sem.has_side_effects());
                bool discard_fip_ok = !B.fs_has_discard || !batch_has_fs;
                if (!discard_fip_ok && B.slot_id != 0u) {
                    const auto& S_chk = dev->rast.slot(B.slot_id);
                    const uint32_t fine_dop = sm_rflag_depth_op(B.fine_rflags);
                    static const bool kSinglePassPeelMdi = (!sm_config().no_sp_peel);
                    static const bool kNoEqualKdp1Mdi    = (sm_config().no_equal_kdp1);
                    const bool eq_disc = (!kNoEqualKdp1Mdi && !B.eff_dwrite && ((B.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && fine_dop == 2u);
                    const uint64_t vcap = S_chk.vis_cap_px ? S_chk.vis_cap_px : ((uint64_t)S_chk.cur_w * (uint64_t)S_chk.cur_h);
                    const uint32_t kdp = eq_disc ? 1u : sm_clamp_kdp_to_vis(sm_discard_peel_layers(), B.W, B.H, vcap);
                    discard_fip_ok = eq_disc || (kSinglePassPeelMdi && kdp <= 10u && ((uint64_t)kdp * (uint64_t)B.W * (uint64_t)B.H <= vcap));
                }
                if (B.active && B.draws.size() == 1u && B.slot_id != 0u &&
                    !B.is_blend_peel && discard_fip_ok && !batch_early_stn && !small_dep &&
                    !any_vs_sf && !any_fs_sf &&
                    dev->rast.slot(B.slot_id).tile_count_bda != 0ULL &&
                    dev->rast.slot(B.slot_id).ind_disp_bda != 0ULL) {
                    // Allocate a contiguous vs_ubo ring slice [vslot_base .. vslot_base + chunk - 1]
                    uint32_t vslot_base = sm_alloc_ring_range(dev->rast.draw_cursor, chunk, SmRasterEngine::MAX_DRAWS_IN_FLIGHT);
                    uint32_t old_slot = B.draws[0].vs_slot;
                    if (vslot_base != old_slot) {
                        memcpy((uint8_t*)dev->rast.vs_ubo_ptr + (size_t)vslot_base * sizeof(SmVsParamsUBO),
                               (uint8_t*)dev->rast.vs_ubo_ptr + (size_t)old_slot * sizeof(SmVsParamsUBO),
                               sizeof(SmVsParamsUBO));
                        B.draws[0].vs_slot = vslot_base;
                    }
                    B.is_mdi_gpu_compact = true;
                    B.mdi_indexed        = indexed;
                    B.mdi_ind_bda        = sb->bda_addr + offset + (VkDeviceSize)base_i * stride;
                    B.mdi_cnt_bda        = ctb ? (ctb->bda_addr + countOff) : 0ULL;
                    B.mdi_draw_count     = chunk;
                    B.mdi_base_draw_id   = base_i;
                    B.mdi_stride_words   = stride >> 2;
                    B.mdi_vslot_base     = vslot_base;
                    if (g_sm_prof_en && chunk > 1u) {
                        scb->prof_draws_total += (chunk - 1u);
                        scb->prof_draws_ind   += (chunk - 1u);
                        scb->prof_draws_batch += (chunk - 1u);
                        scb->prof_disp_opt    += (chunk - 1u);
                        if (scb->fast_ind.is_no_fs_pipe) scb->prof_draws_dep += (chunk - 1u);
                    }
                    scb->fast_ind.valid = false;
                    // Opt 10.3: Under lockstep multi-MDI batching, leave B queued in scb->rp_buckets
                    // on its own wave slot so Pillar B1 dispatches all mdi_compact + MegaVS in parallel!
                    if (!kOptV10MdiLockstep) sm_flush_draw_batch(scb);
                    base_i += chunk;
                    promoted = true;
                }
            }
            if (!promoted) {
                // Fallback for non-batchable / discard / blend-peel draws: continue remaining draws via fast CPU loop
                ++base_i;
                break;
            }
        }
        if (base_i >= drawCount) return;
        // Fall through to fast CPU loop for remaining draws [base_i .. drawCount)
    }
    const uint32_t cnt_w_off = ctb ? (uint32_t)(countOff >> 2) : 0xFFFFFFFFu;
    const uint32_t ubo_copy_sz = (uint32_t)(offsetof(SmVsParamsUBO, vs_pad2) + sizeof(uint32_t));
    uint32_t i = can_gpu_compact ? base_i : 0u;
    while (i < drawCount) {
        auto& fi = scb->fast_ind;
        if (fi.valid &&
            scb->cur_gfx_pipe == fi.pipe &&
            indexed == fi.indexed &&
            sb == fi.ind_buf &&
            ctb == fi.cnt_buf &&
            fi.bk_idx < scb->rp_buckets.size() &&
            dev->rast.ds_cache_gen.load(std::memory_order_acquire) == fi.ds_gen &&
            dev->ds_res_gen.load(std::memory_order_acquire) == fi.res_gen &&
            dev->ds_dyn_ubo_gen.load(std::memory_order_acquire) == fi.dyn_gen) {
            auto& B = scb->rp_buckets[fi.bk_idx];
            static const uint32_t kRpPoolCapMdi = (!sm_config().no_opt_v9) ? 32768u : 16384u;
            if (B.active && B.draws.size() < fi.max_k && scb->rp_pool_draws < kRpPoolCapMdi &&
                (!fi.inc_dep || scb->wave_rp_op_dep_draws < SM_MEGA_MAX_DRAWS)) {
                if (fi.vtx_off_dirty) {
                    for (uint32_t b = 0; b < 4u; ++b) {
                        fi.vs_tmp.vtx_offsets[b]    = (uint32_t)scb->vtx_offsets[b];
                        fi.vs_tmp.vtx_offsets_hi[b] = (uint32_t)scb->vtx_offsets[b + 4u];
                    }
                    fi.vtx_off_dirty = false;
                }
                if (fi.idx_off_dirty) {
                    fi.vs_tmp.idx_buf_offset = (uint32_t)scb->idx_offset;
                    fi.bd_tmpl.idx_byte_off  = (uint32_t)scb->idx_offset;
                    fi.bd_tmpl.idx_max_elem  = (indexed && scb->idx_buf && scb->idx_buf->size > scb->idx_offset)
                        ? (uint32_t)std::min<uint64_t>((scb->idx_buf->size - scb->idx_offset) / fi.idx_esz, 0xFFFFFFFFULL) : 0u;
                    fi.idx_off_dirty = false;
                }
                uint32_t avail = drawCount - i;
                avail = std::min<uint32_t>(avail, fi.max_k - (uint32_t)B.draws.size());
                avail = std::min<uint32_t>(avail, kRpPoolCapMdi - scb->rp_pool_draws);
                if (fi.inc_dep) avail = std::min<uint32_t>(avail, SM_MEGA_MAX_DRAWS - scb->wave_rp_op_dep_draws);
                if (avail > 0u) {
                    uint32_t base_slot = dev->rast.draw_cursor.fetch_add(avail, std::memory_order_relaxed);
                    B.draws.reserve(B.draws.size() + avail);
                    uint8_t* ubo_base = reinterpret_cast<uint8_t*>(dev->rast.vs_ubo_ptr);
                    for (uint32_t k = 0u; k < avail; ++k) {
                        uint32_t di = i + k;
                        uint32_t slot = (base_slot + k) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
                        fi.vs_tmp.draw_id    = di;
                        fi.vs_tmp.vs_pad2[0] = slot;
                        memcpy(ubo_base + (size_t)slot * sizeof(SmVsParamsUBO), &fi.vs_tmp, ubo_copy_sz);
                        B.draws.push_back(fi.bd_tmpl);
                        SmBatchedDraw& bd = B.draws.back();
                        bd.vs_slot            = slot;
                        bd.ind_w_off          = (uint32_t)((offset + (VkDeviceSize)di * stride) >> 2);
                        bd.count_w_off        = cnt_w_off;
                        bd.draw_idx           = di;
                        bd.tap_global_draw_id = scb->tap_cur_draw_id;
                    }
                    scb->rp_pool_draws += avail;
                    if (fi.inc_dep) scb->wave_rp_op_dep_draws += avail;
                    if (g_sm_prof_en) {
                        scb->prof_draws_total += avail;
                        scb->prof_draws_ind   += avail;
                        scb->prof_draws_batch += avail;
                        scb->prof_disp_opt    += avail;
                        if (fi.is_no_fs_pipe) scb->prof_draws_dep += avail;
                    }
                    if (g_sm_cpu_prof_env) g_sm_cpu_prof.draw_fast_n.fetch_add(avail, std::memory_order_relaxed);
                    i += avail;
                    continue;
                }
            }
            fi.valid = false;
        }
        sm_execute_draw_core(scb, 0, 1, 0, 0, 0, indexed, sb, offset + (VkDeviceSize)i * stride, ctb, countOff, i);
        ++i;
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndirect(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize offset, uint32_t drawCount, uint32_t stride) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::DRAW_IND; c.h[0] = (uint64_t)(uintptr_t)buf; c.off[0] = offset; c.u[0] = drawCount; c.u[1] = stride;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    auto* sb = from_h<SmBuffer>(buf);
    uint64_t ind_key = sb ? ((uint64_t)(uintptr_t)sb->real_buf ^ (offset * 0x9E3779B97F4A7C15ull)) : 0ull;
    if (__builtin_expect(g_sm_tap_enabled, 0) && sm_tap_on_draw(scb, 0, drawCount, false, sm_flush_draw_batch, ind_key)) return;
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_draw(scb, SMCL_OP_DRAW_IND, drawCount, stride, 0, 0, 0, (uint64_t)(uintptr_t)buf, offset);
    uint32_t st = stride ? stride : sizeof(VkDrawIndirectCommand);
    sm_execute_mdi_fast(scb, sb, offset, nullptr, 0, drawCount, st, false);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndexedIndirect(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize offset, uint32_t drawCount, uint32_t stride) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::DRAW_IDX_IND; c.h[0] = (uint64_t)(uintptr_t)buf; c.off[0] = offset; c.u[0] = drawCount; c.u[1] = stride;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    auto* sb = from_h<SmBuffer>(buf);
    uint64_t ind_key = sb ? ((uint64_t)(uintptr_t)sb->real_buf ^ (offset * 0x9E3779B97F4A7C15ull)) : 0ull;
    if (__builtin_expect(g_sm_tap_enabled, 0) && sm_tap_on_draw(scb, 0, drawCount, true, sm_flush_draw_batch, ind_key)) return;
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_draw(scb, SMCL_OP_DRAW_IDX_IND, drawCount, stride, 0, 0, 0, (uint64_t)(uintptr_t)buf, offset);
    uint32_t st = stride ? stride : sizeof(VkDrawIndexedIndirectCommand);
    sm_execute_mdi_fast(scb, sb, offset, nullptr, 0, drawCount, st, true);
}

VKAPI_ATTR void VKAPI_CALL sm_CmdBindPipeline(VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipeline p) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BIND_PIPE; c.u[0] = (uint32_t)bp; c.h[0] = (uint64_t)(uintptr_t)p;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    auto* sp = from_h<SmPipeline>(p);
    if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        if (scb->cur_gfx_pipe != sp) scb->fast_ind.valid = false;
        scb->cur_gfx_pipe = sp;
    } else if (bp == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
        scb->cur_rt_pipe = sp;
        if (sp && sp->real_compute_pipe)
            scb->dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, sp->real_compute_pipe);
    } else {
        scb->cur_comp_pipe = sp;
        scb->dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, sp->real_compute_pipe);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBindDescriptorSets(
        VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout layout, uint32_t firstSet,
        uint32_t count, const VkDescriptorSet* sets, uint32_t dynCount, const uint32_t* dynOffs) {
    SmCpuScope _cs_bds(g_sm_cpu_prof.bind_ds_ns, &g_sm_cpu_prof.bind_ds_n);
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BIND_DS; c.u[0] = (uint32_t)bp; c.u[1] = firstSet; c.u[2] = count;
        c.h[0] = (uint64_t)(uintptr_t)layout;
        c.blob.resize(count * sizeof(VkDescriptorSet));
        if (count && sets) memcpy(c.blob.data(), sets, count * sizeof(VkDescriptorSet));
        if (dynCount && dynOffs) c.dyn_offs.assign(dynOffs, dynOffs + dynCount);
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    auto* pl = from_h<SmPipelineLayout>(layout);
    auto record_sets = [&](VkDescriptorSet dst_sets[16], uint32_t& dst_mask, uint32_t dst_dyn_counts[16],
                           uint32_t dst_dyn_offs[16][SmCommandBuffer::MAX_DYN_OFFS_PER_SET]) {
        uint32_t dyn_cursor = 0;
        for (uint32_t i = 0; i < count && (firstSet + i) < 16; ++i) {
            uint32_t s = firstSet + i;
            dst_sets[s] = sets[i];
            if (sets[i] != VK_NULL_HANDLE) dst_mask |= (1u << s);
            else dst_mask &= ~(1u << s);
            dst_dyn_counts[s] = 0;
            if (dynCount > 0 && dynOffs && pl && s < pl->app_dsl_dyn_counts.size()) {
                uint32_t need = pl->app_dsl_dyn_counts[s];
                if (count == 1 && need == 0) need = dynCount;
                uint32_t take = std::min(need, std::min(SmCommandBuffer::MAX_DYN_OFFS_PER_SET,
                                                        (dyn_cursor < dynCount) ? (dynCount - dyn_cursor) : 0u));
                dst_dyn_counts[s] = take;
                for (uint32_t j = 0; j < take; ++j) dst_dyn_offs[s][j] = dynOffs[dyn_cursor + j];
                dyn_cursor += take;
            }
        }
    };
    if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS) {
        SM_TRACE("BindDescSets(GFX first=%u n=%u dyn=%u)", firstSet, count, dynCount);
        bool set_changed = false;
        bool dyn_changed = (dynCount > 0);
        for (uint32_t i = 0; i < count && (firstSet + i) < 16; ++i) {
            uint32_t s = firstSet + i;
            if (scb->gfx_sets[s] != sets[i] || scb->gfx_push_descs[s].active) set_changed = true;
            if (scb->gfx_dyn_counts[s] != 0u) dyn_changed = true;
        }
        if (set_changed || dyn_changed) scb->fast_ind.valid = false;
        record_sets(scb->gfx_sets, scb->gfx_set_mask, scb->gfx_dyn_counts, scb->gfx_dyn_offs);
        if (set_changed) scb->wave_gfx_sets_clean = false;
        for (uint32_t i = 0; i < count && (firstSet + i) < 16; ++i) {
            uint32_t s = firstSet + i;
            scb->gfx_push_descs[s].active = false;
            scb->gfx_push_descs[s].writes.clear(); scb->gfx_push_descs[s].bufs.clear();
            scb->gfx_push_descs[s].imgs.clear();   scb->gfx_push_descs[s].bvs.clear();
            scb->gfx_push_descs[s].recs.clear();
        }
    } else if (bp == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
        record_sets(scb->rt_sets, scb->rt_set_mask, scb->rt_dyn_counts, scb->rt_dyn_offs);
    } else {
        record_sets(scb->comp_sets, scb->comp_set_mask, scb->comp_dyn_counts, scb->comp_dyn_offs);
        for (uint32_t i = 0; i < count && (firstSet + i) < 16; ++i) {
            uint32_t s = firstSet + i;
            scb->comp_push_descs[s].active = false;
            scb->comp_push_descs[s].writes.clear(); scb->comp_push_descs[s].bufs.clear();
            scb->comp_push_descs[s].imgs.clear();   scb->comp_push_descs[s].bvs.clear();
            scb->comp_push_descs[s].recs.clear();
        }
        scb->dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
            pl->real_layout, firstSet, count, sets, dynCount, dynOffs);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdPushDescriptorSetKHR(
        VkCommandBuffer cb, VkPipelineBindPoint bp, VkPipelineLayout layout, uint32_t set,
        uint32_t writeCount, const VkWriteDescriptorSet* pWrites) {
    if (!pWrites || writeCount == 0 || set >= 16) return;
    SM_TRACE("PushDescSet(bp=%d set=%u n=%u b0=%u type0=%d)", (int)bp, set, writeCount, pWrites[0].dstBinding, (int)pWrites[0].descriptorType);
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::PUSH_DESC;
        c.h[0] = (uint64_t)(uintptr_t)layout;
        c.u[0] = (uint32_t)bp; c.u[1] = set; c.u[2] = writeCount;
        // Pack strictly according to w.descriptorType (Vulkan spec: other union pointers may hold garbage!)
        auto desc_kind = [](VkDescriptorType dt) -> int {
            switch (dt) {
                case VK_DESCRIPTOR_TYPE_SAMPLER:
                case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
                case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
                case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
                case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: return 2;
                case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
                case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: return 3;
                case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
                case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
                case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
                case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: return 1;
                default: return 0;
            }
        };
        size_t pay = writeCount * sizeof(VkWriteDescriptorSet);
        for (uint32_t i = 0; i < writeCount; ++i) {
            const auto& w = pWrites[i];
            int k = desc_kind(w.descriptorType);
            if (k == 2 && w.pImageInfo) pay += w.descriptorCount * sizeof(VkDescriptorImageInfo);
            else if (k == 1 && w.pBufferInfo) pay += w.descriptorCount * sizeof(VkDescriptorBufferInfo);
            else if (k == 3 && w.pTexelBufferView) pay += w.descriptorCount * sizeof(VkBufferView);
        }
        c.blob.resize(pay);
        memcpy(c.blob.data(), pWrites, writeCount * sizeof(VkWriteDescriptorSet));
        auto* ws_dst = reinterpret_cast<VkWriteDescriptorSet*>(c.blob.data());
        size_t off = writeCount * sizeof(VkWriteDescriptorSet);
        for (uint32_t i = 0; i < writeCount; ++i) {
            const auto& w = pWrites[i];
            int k = desc_kind(w.descriptorType);
            ws_dst[i].pNext = nullptr;
            ws_dst[i].pImageInfo = nullptr; ws_dst[i].pBufferInfo = nullptr; ws_dst[i].pTexelBufferView = nullptr;
            if (k == 2 && w.pImageInfo) {
                ws_dst[i].pImageInfo = reinterpret_cast<const VkDescriptorImageInfo*>((uintptr_t)1);
                size_t sz = w.descriptorCount * sizeof(VkDescriptorImageInfo); memcpy(c.blob.data() + off, w.pImageInfo, sz); off += sz;
            } else if (k == 1 && w.pBufferInfo) {
                ws_dst[i].pBufferInfo = reinterpret_cast<const VkDescriptorBufferInfo*>((uintptr_t)1);
                size_t sz = w.descriptorCount * sizeof(VkDescriptorBufferInfo); memcpy(c.blob.data() + off, w.pBufferInfo, sz); off += sz;
            } else if (k == 3 && w.pTexelBufferView) {
                ws_dst[i].pTexelBufferView = reinterpret_cast<const VkBufferView*>((uintptr_t)1);
                size_t sz = w.descriptorCount * sizeof(VkBufferView); memcpy(c.blob.data() + off, w.pTexelBufferView, sz); off += sz;
            }
        }
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    auto* pl = from_h<SmPipelineLayout>(layout);
    SmPushDescSet& dst = (bp == VK_PIPELINE_BIND_POINT_GRAPHICS) ? scb->gfx_push_descs[set] : scb->comp_push_descs[set];
    if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS) { scb->gfx_set_mask &= ~(1u << set); scb->gfx_push_gen[set]++; scb->wave_gfx_sets_clean = false; scb->fast_ind.valid = false; }
    else scb->comp_set_mask &= ~(1u << set);
    if (dst.layout != layout) {
        dst.writes.clear(); dst.bufs.clear(); dst.imgs.clear(); dst.sm_imgs.clear(); dst.bvs.clear(); dst.recs.clear();
        dst.layout = layout;
    }
    dst.active = true;

    std::vector<VkWriteDescriptorSet> batch_w;
    std::vector<std::vector<VkDescriptorBufferInfo>> batch_b(writeCount);
    std::vector<std::vector<VkDescriptorImageInfo>>  batch_i(writeCount);
    std::vector<std::vector<SmImage*>>               batch_si(writeCount);
    std::vector<std::vector<VkBufferView>>           batch_v(writeCount);
    batch_w.reserve(writeCount);

    for (uint32_t i = 0; i < writeCount; ++i) {
        VkWriteDescriptorSet w = pWrites[i];
        w.dstSet = VK_NULL_HANDLE;
        bool was_input_att = (w.descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
        if (was_input_att) w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        VkDescriptorType dt = w.descriptorType;
        bool is_buf = (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                       dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
        bool is_img = (dt == VK_DESCRIPTOR_TYPE_SAMPLER || dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                       dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || dt == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                       dt == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
        bool is_bv  = (dt == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER);
        if (is_buf && w.pBufferInfo && w.descriptorCount > 0) {
            batch_b[i].assign(w.pBufferInfo, w.pBufferInfo + w.descriptorCount);
            uint64_t bda0 = 0;
            VkDeviceSize bsz0 = 0;
            for (size_t k = 0; k < batch_b[i].size(); ++k) {
                auto& bi = batch_b[i][k];
                if (bi.buffer) {
                    auto* sb = from_h<SmBuffer>(bi.buffer);
                    if (dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
                        sm_disable_idx_cache(scb->dev, sb, "push_ssbo", bi.offset, bi.range);
                    }
                    if (k == 0) { bda0 = sb->bda_addr; bsz0 = sb->size; }
                    bi.buffer = sb->real_buf;
                } else { bi.buffer = VK_NULL_HANDLE; bi.offset = 0; bi.range = VK_WHOLE_SIZE; }
            }
            SM_TRACE("  PushDescBuf[%u] bind=%u buf=%p off=%llu range=%llu", i, w.dstBinding, (void*)batch_b[i][0].buffer, (unsigned long long)batch_b[i][0].offset, (unsigned long long)batch_b[i][0].range);
            w.pBufferInfo = batch_b[i].data(); w.pImageInfo = nullptr; w.pTexelBufferView = nullptr;
            SmDsResourceRec rec{};
            rec.type = dt; rec.real_buf = batch_b[i][0].buffer; rec.bda_addr = bda0;
            rec.base_off = batch_b[i][0].offset; rec.range = batch_b[i][0].range; rec.buf_size = bsz0;
            batch_w.push_back(w);
            int found = -1;
            for (size_t k = 0; k < dst.writes.size(); ++k) {
                if (dst.writes[k].dstBinding == w.dstBinding && dst.writes[k].dstArrayElement == w.dstArrayElement &&
                    dst.writes[k].descriptorCount == w.descriptorCount) { found = (int)k; break; }
            }
            if (found >= 0) { dst.writes[found] = w; dst.bufs[found] = batch_b[i]; dst.imgs[found] = batch_i[i]; dst.sm_imgs[found] = batch_si[i]; dst.bvs[found] = batch_v[i]; dst.recs[found] = rec; }
            else { dst.writes.push_back(w); dst.bufs.push_back(batch_b[i]); dst.imgs.push_back(batch_i[i]); dst.sm_imgs.push_back(batch_si[i]); dst.bvs.push_back(batch_v[i]); dst.recs.push_back(rec); }
            continue;
        } else if (is_img && w.pImageInfo && w.descriptorCount > 0) {
            batch_i[i].assign(w.pImageInfo, w.pImageInfo + w.descriptorCount);
            batch_si[i].resize(batch_i[i].size(), nullptr);
            bool is_2d_view0 = true;
            bool is_3d_view0 = false;
            bool is_cube_view0 = false;
            bool is_cubearr_view0 = false;
            bool is_2darr_view0 = false;
            bool is_uint_view0 = false;
            for (size_t idx_ii = 0; idx_ii < batch_i[i].size(); ++idx_ii) {
                auto& ii = batch_i[i][idx_ii];
                if (dt != VK_DESCRIPTOR_TYPE_SAMPLER) {
                    bool is_lin = false;
                    if (ii.imageView) {
                        auto* iv = from_h<SmImageView>(ii.imageView);
                        if (idx_ii == 0) {
                            is_2d_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_2D);
                            is_3d_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_3D);
                            is_cube_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_CUBE);
                            is_cubearr_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY);
                            is_2darr_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY);
                            is_uint_view0 = (iv->is_stencil_view || sm_format_tbuf_kind(iv->format) == 1u);
                        }
                        if (iv->image) { iv->image->ever_bound_in_ds = true; batch_si[i][idx_ii] = iv->image; is_lin = iv->is_stencil_view ? iv->image->stencil_linear_aliased : sm_img_always_general(iv->image); }
                        ii.imageView = iv->real_view;
                    }
                    ii.imageLayout = (is_lin || was_input_att) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(ii.imageLayout);
                }
            }
            w.pImageInfo = batch_i[i].data(); w.pBufferInfo = nullptr; w.pTexelBufferView = nullptr;
            SmDsResourceRec rec{};
            rec.type = dt; rec.real_view = batch_i[i][0].imageView; rec.real_samp = batch_i[i][0].sampler; rec.layout = batch_i[i][0].imageLayout;
            if (scb->dev->rast.has_bindless && w.dstArrayElement == 0u && w.descriptorCount == 1u) {
                if (dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && is_2d_view0 && !is_uint_view0)
                    rec.bl_tex_idx = sm_bindless_reg_tex(scb->dev, rec.real_view, rec.real_samp, rec.layout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_2d_view0 && !is_uint_view0)
                    rec.bl_img_idx = sm_bindless_reg_img(scb->dev, rec.real_view, rec.layout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_2d_view0 && is_uint_view0)
                    rec.bl_uimg2d_idx = sm_bindless_reg_uimg2d(scb->dev, rec.real_view, rec.layout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_3d_view0 && !is_uint_view0)
                    rec.bl_img3d_idx = sm_bindless_reg_img3d(scb->dev, rec.real_view, rec.layout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_3d_view0 && is_uint_view0)
                    rec.bl_uimg3d_idx = sm_bindless_reg_uimg3d(scb->dev, rec.real_view, rec.layout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_2darr_view0 && !is_uint_view0)
                    rec.bl_img2darr_idx = sm_bindless_reg_img2darr(scb->dev, rec.real_view, rec.layout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_cube_view0 && !is_uint_view0)
                    rec.bl_cube_idx = sm_bindless_reg_cube(scb->dev, rec.real_view, rec.layout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_cubearr_view0 && !is_uint_view0)
                    rec.bl_cubearr_idx = sm_bindless_reg_cubearr(scb->dev, rec.real_view, rec.layout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLER)
                    rec.bl_samp_idx = sm_bindless_reg_samp(scb->dev, rec.real_samp);
            }
            batch_w.push_back(w);
            int found = -1;
            for (size_t k = 0; k < dst.writes.size(); ++k) {
                if (dst.writes[k].dstBinding == w.dstBinding && dst.writes[k].dstArrayElement == w.dstArrayElement &&
                    dst.writes[k].descriptorCount == w.descriptorCount) { found = (int)k; break; }
            }
            if (found >= 0) { dst.writes[found] = w; dst.bufs[found] = batch_b[i]; dst.imgs[found] = batch_i[i]; dst.sm_imgs[found] = batch_si[i]; dst.bvs[found] = batch_v[i]; dst.recs[found] = rec; }
            else { dst.writes.push_back(w); dst.bufs.push_back(batch_b[i]); dst.imgs.push_back(batch_i[i]); dst.sm_imgs.push_back(batch_si[i]); dst.bvs.push_back(batch_v[i]); dst.recs.push_back(rec); }
            continue;
        } else if (is_bv && w.pTexelBufferView && w.descriptorCount > 0) {
            batch_v[i].assign(w.pTexelBufferView, w.pTexelBufferView + w.descriptorCount);
            SmDsResourceRec bv_rec{};
            if (dt == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER && scb->dev->rast.has_bindless_tbuf &&
                w.dstArrayElement == 0u && w.descriptorCount >= 1u) {
                bv_rec.type = dt; bv_rec.real_bview = batch_v[i][0];
                if (bv_rec.real_bview != VK_NULL_HANDLE)
                    bv_rec.bl_tbuf_idx = sm_bindless_reg_tbuf(scb->dev, bv_rec.real_bview, bv_rec.bl_tbuf_kind, &bv_rec.res_id);
            }
            if (dt == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
                for (VkBufferView bv : batch_v[i]) {
                    if (bv != VK_NULL_HANDLE) {
                        SmBuffer* sb = nullptr;
                        {
                            std::lock_guard<std::mutex> lk(scb->dev->mtx);
                            auto it = scb->dev->buf_view_meta.find(bv);
                            if (it != scb->dev->buf_view_meta.end()) sb = it->second.buf;
                        }
                        if (sb) sm_disable_idx_cache(scb->dev, sb, "push_stex");
                    }
                }
            }
            w.pTexelBufferView = batch_v[i].data(); w.pBufferInfo = nullptr; w.pImageInfo = nullptr;
            batch_w.push_back(w);
            int found = -1;
            for (size_t k = 0; k < dst.writes.size(); ++k) {
                if (dst.writes[k].dstBinding == w.dstBinding && dst.writes[k].dstArrayElement == w.dstArrayElement &&
                    dst.writes[k].descriptorCount == w.descriptorCount) { found = (int)k; break; }
            }
            if (found >= 0) { dst.writes[found] = w; dst.bufs[found] = batch_b[i]; dst.imgs[found] = batch_i[i]; dst.sm_imgs[found] = batch_si[i]; dst.bvs[found] = batch_v[i]; dst.recs[found] = bv_rec; }
            else { dst.writes.push_back(w); dst.bufs.push_back(batch_b[i]); dst.imgs.push_back(batch_i[i]); dst.sm_imgs.push_back(batch_si[i]); dst.bvs.push_back(batch_v[i]); dst.recs.push_back(bv_rec); }
            continue;
        }
        batch_w.push_back(w);

        // Update/replace matching (dstBinding, dstArrayElement, descriptorCount) entry in dst
        int found = -1;
        for (size_t k = 0; k < dst.writes.size(); ++k) {
            if (dst.writes[k].dstBinding == w.dstBinding && dst.writes[k].dstArrayElement == w.dstArrayElement &&
                dst.writes[k].descriptorCount == w.descriptorCount) { found = (int)k; break; }
        }
        if (found >= 0) {
            dst.writes[found] = w;
            dst.bufs[found] = batch_b[i]; dst.imgs[found] = batch_i[i]; dst.sm_imgs[found] = batch_si[i]; dst.bvs[found] = batch_v[i]; dst.recs[found] = SmDsResourceRec{};
        } else {
            dst.writes.push_back(w);
            dst.bufs.push_back(batch_b[i]); dst.imgs.push_back(batch_i[i]); dst.sm_imgs.push_back(batch_si[i]); dst.bvs.push_back(batch_v[i]); dst.recs.push_back(SmDsResourceRec{});
        }
    }
    if (bp == VK_PIPELINE_BIND_POINT_COMPUTE && scb->dev->fn.CmdPushDescriptorSetKHR && pl && pl->real_layout) {
        scb->dev->fn.CmdPushDescriptorSetKHR(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl->real_layout, set,
                                             (uint32_t)batch_w.size(), batch_w.data());
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdPushDescriptorSetWithTemplateKHR(
        VkCommandBuffer cb, VkDescriptorUpdateTemplate tmpl, VkPipelineLayout layout, uint32_t set, const void* data) {
    if (!tmpl || !data) return;
    auto* t = from_h<SmDescriptorUpdateTemplate>(tmpl);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(data);
    std::vector<VkWriteDescriptorSet> writes;
    std::vector<std::vector<VkDescriptorBufferInfo>> bufs(t->entries.size());
    std::vector<std::vector<VkDescriptorImageInfo>>  imgs(t->entries.size());
    std::vector<std::vector<VkBufferView>>           bvs(t->entries.size());
    writes.reserve(t->entries.size());
    for (size_t i = 0; i < t->entries.size(); ++i) {
        const auto& e = t->entries[i];
        if (e.descriptorCount == 0) continue;
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstBinding = e.dstBinding; w.dstArrayElement = e.dstArrayElement;
        w.descriptorCount = e.descriptorCount; w.descriptorType = e.descriptorType;
        switch (e.descriptorType) {
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
                bufs[i].resize(e.descriptorCount);
                for (uint32_t k = 0; k < e.descriptorCount; ++k)
                    bufs[i][k] = *reinterpret_cast<const VkDescriptorBufferInfo*>(base + e.offset + k * e.stride);
                w.pBufferInfo = bufs[i].data(); writes.push_back(w); break;
            }
            case VK_DESCRIPTOR_TYPE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
                imgs[i].resize(e.descriptorCount);
                for (uint32_t k = 0; k < e.descriptorCount; ++k)
                    imgs[i][k] = *reinterpret_cast<const VkDescriptorImageInfo*>(base + e.offset + k * e.stride);
                w.pImageInfo = imgs[i].data(); writes.push_back(w); break;
            }
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
                bvs[i].resize(e.descriptorCount);
                for (uint32_t k = 0; k < e.descriptorCount; ++k)
                    bvs[i][k] = *reinterpret_cast<const VkBufferView*>(base + e.offset + k * e.stride);
                w.pTexelBufferView = bvs[i].data(); writes.push_back(w); break;
            }
            default: break;
        }
    }
    if (!writes.empty()) sm_CmdPushDescriptorSetKHR(cb, t->bind_point, layout, set, (uint32_t)writes.size(), writes.data());
}
VKAPI_ATTR void VKAPI_CALL sm_CmdPushConstants(
        VkCommandBuffer cb, VkPipelineLayout layout, VkShaderStageFlags stages, uint32_t offset, uint32_t size, const void* values) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::PUSH_CONST; c.h[0] = (uint64_t)(uintptr_t)layout;
        c.u[0] = stages; c.u[1] = offset; c.u[2] = size;
        if (size && values) { c.blob.resize(size); memcpy(c.blob.data(), values, size); }
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    SM_TRACE("PushConst(stages=0x%x off=%u sz=%u)", (unsigned)stages, offset, size);
    const VkShaderStageFlags kGfxStages = VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_VERTEX_BIT |
        VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
        VK_SHADER_STAGE_GEOMETRY_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
        VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT;
    const VkShaderStageFlags kRtStages = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
        VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR |
        VK_SHADER_STAGE_INTERSECTION_BIT_KHR | VK_SHADER_STAGE_CALLABLE_BIT_KHR;
    if ((stages & kGfxStages) && offset + size <= sizeof(scb->push_data)) {
        scb->fast_ind.valid = false;
        memcpy(scb->push_data + offset, values, size);
        if (offset + size > scb->push_size) scb->push_size = offset + size;
    }
    if ((stages & kRtStages) && offset + size <= sizeof(scb->rt_push_data)) {
        memcpy(scb->rt_push_data + offset, values, size);
        if (offset + size > scb->rt_push_size) scb->rt_push_size = offset + size;
    }
    if (stages & VK_SHADER_STAGE_COMPUTE_BIT) {
        if (offset + size <= sizeof(scb->comp_push_data)) {
            memcpy(scb->comp_push_data + offset, values, size);
            if (offset + size > scb->comp_push_size) scb->comp_push_size = offset + size;
        }
        scb->dev->fn.CmdPushConstants(scb->real_cb, from_h<SmPipelineLayout>(layout)->real_layout,
                                      VK_SHADER_STAGE_COMPUTE_BIT, offset, size, values);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBindDescriptorSets2KHR(VkCommandBuffer cb, const VkBindDescriptorSetsInfoKHR* info) {
    if (!info) return;
    if (info->stageFlags & (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_VERTEX_BIT |
                            VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
                            VK_SHADER_STAGE_GEOMETRY_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
                            VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT)) {
        sm_CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, info->layout, info->firstSet,
                                 info->descriptorSetCount, info->pDescriptorSets, info->dynamicOffsetCount, info->pDynamicOffsets);
    }
    if (info->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
        sm_CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, info->layout, info->firstSet,
                                 info->descriptorSetCount, info->pDescriptorSets, info->dynamicOffsetCount, info->pDynamicOffsets);
    }
    if (info->stageFlags & (VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
                            VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR |
                            VK_SHADER_STAGE_INTERSECTION_BIT_KHR | VK_SHADER_STAGE_CALLABLE_BIT_KHR)) {
        sm_CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, info->layout, info->firstSet,
                                 info->descriptorSetCount, info->pDescriptorSets, info->dynamicOffsetCount, info->pDynamicOffsets);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdPushConstants2KHR(VkCommandBuffer cb, const VkPushConstantsInfoKHR* info) {
    if (!info) return;
    sm_CmdPushConstants(cb, info->layout, info->stageFlags, info->offset, info->size, info->pValues);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetViewport(VkCommandBuffer cb, uint32_t first, uint32_t count, const VkViewport* vps) {
    if (count == 0 || !vps) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_VP; c.u[0] = first; c.u[1] = count;
        c.blob.resize(count * sizeof(VkViewport)); memcpy(c.blob.data(), vps, count * sizeof(VkViewport));
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    for (uint32_t i = 0; i < count && (first + i) < 16u; ++i) scb->cur_vps[first + i] = vps[i];
    if (first == 0) { scb->cur_vp = vps[0]; scb->has_vp = true; }
    if (first + count > scb->cur_vp_count) scb->cur_vp_count = std::min(16u, first + count);
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetScissor(VkCommandBuffer cb, uint32_t first, uint32_t count, const VkRect2D* scs) {
    if (count == 0 || !scs) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_SC; c.u[0] = first; c.u[1] = count;
        c.blob.resize(count * sizeof(VkRect2D)); memcpy(c.blob.data(), scs, count * sizeof(VkRect2D));
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    for (uint32_t i = 0; i < count && (first + i) < 16u; ++i) scb->cur_scissors[first + i] = scs[i];
    if (first == 0) { scb->cur_scissor = scs[0]; scb->has_scissor = true; }
    if (first + count > scb->cur_sc_count) scb->cur_sc_count = std::min(16u, first + count);
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBindVertexBuffers(VkCommandBuffer cb, uint32_t first, uint32_t count, const VkBuffer* bufs, const VkDeviceSize* offs) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BIND_VB; c.u[0] = first; c.u[1] = count;
        c.blob.resize(count * (sizeof(VkBuffer) + sizeof(VkDeviceSize)));
        if (count) {
            memcpy(c.blob.data(), bufs, count * sizeof(VkBuffer));
            memcpy(c.blob.data() + count * sizeof(VkBuffer), offs, count * sizeof(VkDeviceSize));
        }
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    bool buf_changed = false;
    bool off_changed = false;
    for (uint32_t i = 0; i < count && (first + i) < SM_MAX_VTX_BINDINGS; ++i) {
        SmBuffer* nb = from_h<SmBuffer>(bufs[i]);
        if (scb->vtx_bufs[first + i] != nb) { scb->vtx_bufs[first + i] = nb; buf_changed = true; }
        if (scb->vtx_offsets[first + i] != offs[i]) { scb->vtx_offsets[first + i] = offs[i]; off_changed = true; }
    }
    if (buf_changed) scb->fast_ind.valid = false;
    else if (off_changed) scb->fast_ind.vtx_off_dirty = true;
    SM_TRACE("BindVB(first=%u n=%u b0=%p off0=%llu)", first, count, count ? (void*)bufs[0] : nullptr, count ? (unsigned long long)offs[0] : 0ull);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBindIndexBuffer(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off, VkIndexType type) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BIND_IB; c.h[0] = (uint64_t)(uintptr_t)buf; c.off[0] = off; c.u[0] = (uint32_t)type;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    SmBuffer* nb = from_h<SmBuffer>(buf);
    if (scb->idx_buf != nb || scb->idx_type != type) scb->fast_ind.valid = false;
    else if (scb->idx_offset != off) scb->fast_ind.idx_off_dirty = true;
    scb->idx_buf = nb;
    scb->idx_offset = off;
    scb->idx_type = type;
    SM_TRACE("BindIB(buf=%p off=%llu type=%d)", (void*)buf, (unsigned long long)off, (int)type);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBindIndexBuffer2KHR(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off, VkDeviceSize, VkIndexType type) {
    sm_CmdBindIndexBuffer(cb, buf, off, type);
}
VKAPI_ATTR void VKAPI_CALL sm_GetRenderingAreaGranularityKHR(VkDevice, const VkRenderingAreaInfoKHR*, VkExtent2D* pGranularity) {
    if (pGranularity) *pGranularity = {16, 16};
}
VKAPI_ATTR void VKAPI_CALL sm_GetImageSubresourceLayout2KHR(VkDevice d, VkImage i, const VkImageSubresource2KHR* sr, VkSubresourceLayout2KHR* l) {
    if (l && sr) sm_GetImageSubresourceLayout(d, i, &sr->imageSubresource, &l->subresourceLayout);
}
VKAPI_ATTR void VKAPI_CALL sm_GetDeviceImageSubresourceLayoutKHR(VkDevice, const VkDeviceImageSubresourceInfoKHR* info, VkSubresourceLayout2KHR* l) {
    if (l) {
        memset(&l->subresourceLayout, 0, sizeof(l->subresourceLayout));
        if (info && info->pCreateInfo) {
            uint32_t bpp = sm_format_exact_bpp(info->pCreateInfo->format);
            l->subresourceLayout.rowPitch = (VkDeviceSize)info->pCreateInfo->extent.width * bpp;
            l->subresourceLayout.size = l->subresourceLayout.rowPitch * info->pCreateInfo->extent.height;
        }
    }
}
static bool sm_try_split_non_opaque_draw(SmCommandBuffer* scb, uint32_t count, uint32_t ic,
                                         uint32_t first, int32_t voff, uint32_t fi, bool indexed) {
    auto* pipe = scb->cur_gfx_pipe;
    if (!pipe || pipe->is_compute || count < 3u || ic == 0u) return false;
    if (!scb->in_render_pass && !scb->in_dyn_rendering) return false;
    bool any_blend = false;
    for (uint32_t r = 0; r < SM_MAX_MRT; ++r) {
        if (pipe->blend_enable[r]) { any_blend = true; break; }
    }
    // Only auto-split giant direct alpha-blended draws (>2048 tris so every tile fits Tile-SRAM Mode 4 sort with 0 tile_bins overflow!)
    // Do NOT fragment normal screen-spread foliage discard meshes (3K-15K tris across 3600 tiles = ~5 tris/tile).
    if (!any_blend) return false;
    VkPrimitiveTopology topo = ((pipe->dyn_state_mask & (1u << 12u)) && scb->has_dyn_topo) ? scb->dyn_topo : pipe->topology;
    if (topo != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST) return false;
    uint32_t W = scb->in_dyn_rendering ? scb->dyn_w : (scb->cur_fb ? scb->cur_fb->width  : 0u);
    uint32_t H = scb->in_dyn_rendering ? scb->dyn_h : (scb->cur_fb ? scb->cur_fb->height : 0u);
    if (W == 0u || H == 0u) return false;
    uint32_t tx = (W + 15u) / 16u, ty = (H + 15u) / 16u;
    const auto& S = scb->dev->rast.slot(scb->cur_rast_slot);
    uint32_t max_tpt = sm_slot_max_tris_per_tile(S, tx, ty);
    uint32_t chunk_tris = std::min(max_tpt, 2048u);
    uint32_t tpi = count / 3u;
    if (tpi == 0u || (uint64_t)tpi * (uint64_t)ic <= (uint64_t)chunk_tris) return false;
    // Ensure lazy/async graphics compilation has finished before inspecting reflected stage/FS metadata
    // (has_gs, has_tess, has_mesh, fs_uses_flat_or_primid); otherwise Frame 1 draws can be wrongly split.
    sm_ensure_gfx_pipe_compiled(scb->dev, pipe);
    if (pipe->has_gs || pipe->has_tess || pipe->has_mesh) return false;
    if (ic == 1u && !pipe->fs_uses_flat_or_primid) {
        for (uint32_t done_t = 0u; done_t < tpi; ) {
            uint32_t step_t = std::min(chunk_tris, tpi - done_t);
            sm_execute_draw_compute(scb, step_t * 3u, 1u, first + done_t * 3u, voff, fi, indexed);
            done_t += step_t;
        }
        return true;
    }
    if (ic > 1u && tpi <= chunk_tris) {
        uint32_t step_i = std::max(1u, chunk_tris / tpi);
        for (uint32_t done_i = 0u; done_i < ic; ) {
            uint32_t cur_i = std::min(step_i, ic - done_i);
            sm_execute_draw_compute(scb, count, cur_i, first, voff, fi + done_i, indexed);
            done_i += cur_i;
        }
        return true;
    }
    return false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdDraw(VkCommandBuffer cb, uint32_t vc, uint32_t ic, uint32_t fv, uint32_t fi) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::DRAW; c.u[0] = vc; c.u[1] = ic; c.u[2] = fv; c.u[3] = fi;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (__builtin_expect(g_sm_tap_enabled, 0) && sm_tap_on_draw(scb, vc, ic, false, sm_flush_draw_batch)) return;
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_draw(scb, SMCL_OP_DRAW, vc, ic, fv, 0, fi, 0, 0);
    if (sm_try_split_non_opaque_draw(scb, vc, ic, fv, 0, fi, false)) return;
    sm_execute_draw_compute(scb, vc, ic, fv, 0, fi, false);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndexed(VkCommandBuffer cb, uint32_t idxc, uint32_t ic, uint32_t fidx, int32_t voff, uint32_t fi) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::DRAW_IDX; c.u[0] = idxc; c.u[1] = ic; c.u[2] = fidx; c.i[0] = voff; c.u[3] = fi;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (__builtin_expect(g_sm_tap_enabled, 0) && sm_tap_on_draw(scb, idxc, ic, true, sm_flush_draw_batch)) return;
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_draw(scb, SMCL_OP_DRAW_IDX, idxc, ic, fidx, voff, fi, 0, 0);
    if (sm_try_split_non_opaque_draw(scb, idxc, ic, fidx, voff, fi, true)) return;
    sm_execute_draw_compute(scb, idxc, ic, fidx, voff, fi, true);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawMultiEXT(
        VkCommandBuffer cb, uint32_t drawCount, const VkMultiDrawInfoEXT* pVertexInfo,
        uint32_t instanceCount, uint32_t firstInstance, uint32_t stride) {
    if (!pVertexInfo || drawCount == 0 || instanceCount == 0) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    const uint8_t* p = reinterpret_cast<const uint8_t*>(pVertexInfo);
    for (uint32_t i = 0; i < drawCount; ++i) {
        const auto* info = reinterpret_cast<const VkMultiDrawInfoEXT*>(p + (size_t)i * stride);
        if (scb->is_secondary) {
            SmSecCmd c{}; c.type = SmSecCmd::DRAW;
            c.u[0] = info->vertexCount; c.u[1] = instanceCount; c.u[2] = info->firstVertex; c.u[3] = firstInstance; c.u[4] = i;
            scb->sec_cmds.push_back(std::move(c));
        } else {
            sm_execute_draw_core(scb, info->vertexCount, instanceCount, info->firstVertex, 0, firstInstance, false, nullptr, 0, nullptr, 0, i);
        }
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawMultiIndexedEXT(
        VkCommandBuffer cb, uint32_t drawCount, const VkMultiDrawIndexedInfoEXT* pIndexInfo,
        uint32_t instanceCount, uint32_t firstInstance, uint32_t stride, const int32_t* pVertexOffset) {
    if (!pIndexInfo || drawCount == 0 || instanceCount == 0) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    const uint8_t* p = reinterpret_cast<const uint8_t*>(pIndexInfo);
    for (uint32_t i = 0; i < drawCount; ++i) {
        const auto* info = reinterpret_cast<const VkMultiDrawIndexedInfoEXT*>(p + (size_t)i * stride);
        int32_t voff = pVertexOffset ? *pVertexOffset : info->vertexOffset;
        if (scb->is_secondary) {
            SmSecCmd c{}; c.type = SmSecCmd::DRAW_IDX;
            c.u[0] = info->indexCount; c.u[1] = instanceCount; c.u[2] = info->firstIndex; c.i[0] = voff; c.u[3] = firstInstance; c.u[4] = i;
            scb->sec_cmds.push_back(std::move(c));
        } else {
            sm_execute_draw_core(scb, info->indexCount, instanceCount, info->firstIndex, voff, firstInstance, true, nullptr, 0, nullptr, 0, i);
        }
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawMeshTasksEXT(VkCommandBuffer cb, uint32_t gx, uint32_t gy, uint32_t gz) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::DRAW_MESH_TASKS; c.u[0] = gx; c.u[1] = gy; c.u[2] = gz;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (gx == 0u || gy == 0u || gz == 0u) return;
    SmMeshDrawArgs ma{};
    ma.gx = gx; ma.gy = gy; ma.gz = gz; ma.is_indirect = false; ma.draw_idx = 0u;
    sm_execute_draw_core(scb, 0u, 1u, 0u, 0, 0u, false, nullptr, 0u, nullptr, 0u, 0u, &ma);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawMeshTasksIndirectEXT(
        VkCommandBuffer cb, VkBuffer buffer, VkDeviceSize offset, uint32_t drawCount, uint32_t stride) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::DRAW_MESH_TASKS_IND;
        c.h[0] = (uint64_t)(uintptr_t)buffer; c.off[0] = offset; c.u[0] = drawCount; c.u[1] = stride;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (!buffer || drawCount == 0u) return;
    auto* sb = from_h<SmBuffer>(buffer);
    uint32_t eff_stride = stride ? stride : 12u;
    for (uint32_t i = 0; i < drawCount; ++i) {
        SmMeshDrawArgs ma{};
        ma.is_indirect = true; ma.ind_buf = sb; ma.ind_off = offset; ma.ind_stride = eff_stride; ma.draw_idx = i;
        sm_execute_draw_core(scb, 0u, 1u, 0u, 0, 0u, false, nullptr, 0u, nullptr, 0u, i, &ma);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawMeshTasksIndirectCountEXT(
        VkCommandBuffer cb, VkBuffer buffer, VkDeviceSize offset,
        VkBuffer countBuffer, VkDeviceSize countBufferOffset, uint32_t maxDrawCount, uint32_t stride) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::DRAW_MESH_TASKS_IND_CNT;
        c.h[0] = (uint64_t)(uintptr_t)buffer; c.h[1] = (uint64_t)(uintptr_t)countBuffer;
        c.off[0] = offset; c.off[1] = countBufferOffset; c.u[0] = maxDrawCount; c.u[1] = stride;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (!buffer || !countBuffer || maxDrawCount == 0u) return;
    auto* sb = from_h<SmBuffer>(buffer);
    auto* cb_buf = from_h<SmBuffer>(countBuffer);
    uint32_t eff_stride = stride ? stride : 12u;
    for (uint32_t i = 0; i < maxDrawCount; ++i) {
        SmMeshDrawArgs ma{};
        ma.is_indirect = true; ma.ind_buf = sb; ma.ind_off = offset; ma.ind_stride = eff_stride;
        ma.cnt_buf = cb_buf; ma.cnt_off = countBufferOffset; ma.draw_idx = i;
        sm_execute_draw_core(scb, 0u, 1u, 0u, 0, 0u, false, nullptr, 0u, nullptr, 0u, i, &ma);
    }
}

