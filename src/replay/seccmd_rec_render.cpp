// Part of libsmrast_replay (seccmd_rec_render: RenderPass & DynamicRendering command recording)
#include "smrast/replay/seccmd_ctx.h"

namespace smrast::replay {

bool VkReplayEngine::record_seccmd_render_pass(VkCommandBuffer cb, const SmSecCmd& cmd, SecCmdRecCtx& ctx) {
    auto& last_vb = ctx.last_vb; (void)last_vb;
    auto& last_vb_off = ctx.last_vb_off; (void)last_vb_off;
    auto& ended_suspended = ctx.ended_suspended; (void)ended_suspended;
    auto& active_cr = ctx.active_cr; (void)active_cr;
    auto& has_gfx_pipe = ctx.has_gfx_pipe; (void)has_gfx_pipe;
    auto& has_comp_pipe = ctx.has_comp_pipe; (void)has_comp_pipe;
    auto& cur_cr = ctx.cur_cr; (void)cur_cr;
    auto& last_gfx_ds_cmds = ctx.last_gfx_ds_cmds; (void)last_gfx_ds_cmds;
    auto& has_last_gfx_ds = ctx.has_last_gfx_ds; (void)has_last_gfx_ds;
    auto& last_ib_cmd = ctx.last_ib_cmd; (void)last_ib_cmd;
    auto& has_last_ib_cmd = ctx.has_last_ib_cmd; (void)has_last_ib_cmd;
    auto& last_vp_cmd = ctx.last_vp_cmd; (void)last_vp_cmd;
    auto& has_last_vp_cmd = ctx.has_last_vp_cmd; (void)has_last_vp_cmd;
    auto& last_sc_cmd = ctx.last_sc_cmd; (void)last_sc_cmd;
    auto& has_last_sc_cmd = ctx.has_last_sc_cmd; (void)has_last_sc_cmd;
    auto& last_bconst = ctx.last_bconst; (void)last_bconst;
    auto& has_last_bconst = ctx.has_last_bconst; (void)has_last_bconst;
    auto& rp7_rec = ctx.rp7_rec; (void)rp7_rec;
    auto& rp7_init_pipe = ctx.rp7_init_pipe; (void)rp7_init_pipe;
    auto& rp7_init_ds = ctx.rp7_init_ds; (void)rp7_init_ds;
    auto& rp7_init_has_ds = ctx.rp7_init_has_ds; (void)rp7_init_has_ds;
    auto& rp7_init_vb = ctx.rp7_init_vb; (void)rp7_init_vb;
    auto& rp7_init_vbo = ctx.rp7_init_vbo; (void)rp7_init_vbo;
    auto& rp7_init_ib = ctx.rp7_init_ib; (void)rp7_init_ib;
    auto& rp7_init_has_ib = ctx.rp7_init_has_ib; (void)rp7_init_has_ib;
    auto& rp7_init_vp = ctx.rp7_init_vp; (void)rp7_init_vp;
    auto& rp7_init_has_vp = ctx.rp7_init_has_vp; (void)rp7_init_has_vp;
    auto& rp7_init_sc = ctx.rp7_init_sc; (void)rp7_init_sc;
    auto& rp7_init_has_sc = ctx.rp7_init_has_sc; (void)rp7_init_has_sc;
    auto& rp7_ri = ctx.rp7_ri; (void)rp7_ri;
    auto& rp7_dep = ctx.rp7_dep; (void)rp7_dep;
    auto& rp7_stn = ctx.rp7_stn; (void)rp7_stn;
    auto& rp7_has_dep = ctx.rp7_has_dep; (void)rp7_has_dep;
    auto& rp7_has_stn = ctx.rp7_has_stn; (void)rp7_has_stn;
    auto& rp7_dep_fmt = ctx.rp7_dep_fmt; (void)rp7_dep_fmt;
    auto& rp7_cmds = ctx.rp7_cmds; (void)rp7_cmds;
    auto& rp7_dids = ctx.rp7_dids; (void)rp7_dids;
    const bool tap_on = ctx.tap_on; (void)tap_on;
    const bool tap_norm = ctx.tap_norm; (void)tap_norm;
    const bool tap_id = ctx.tap_id; (void)tap_id;
    const bool tap_hide = ctx.tap_hide; (void)tap_hide;
    const bool want_rp7_save = ctx.want_rp7_save; (void)want_rp7_save;
    auto& span_has_buf_se = ctx.span_has_buf_se; (void)span_has_buf_se;
    const bool tap_hide_cont = ctx.tap_hide_cont; (void)tap_hide_cont;
    const bool disable_rp7_global = ctx.disable_rp7_global; (void)disable_rp7_global;
    const Cursor& c = *ctx.cur_cursor; (void)c;
    const uint32_t idx = ctx.cur_idx; (void)idx;
    const uint32_t n = ctx.cur_n; (void)n;
    auto& saved_ri = ctx.saved_ri; (void)saved_ri;
    auto& saved_cols = ctx.saved_cols; (void)saved_cols;
    auto& saved_dep = ctx.saved_dep; (void)saved_dep;
    auto& saved_stn = ctx.saved_stn; (void)saved_stn;
    auto& saved_has_dep = ctx.saved_has_dep; (void)saved_has_dep;
    auto& saved_has_stn = ctx.saved_has_stn; (void)saved_has_stn;
    switch (cmd.type) {
            case SmSecCmd::BEGIN_RP: {
                if (__builtin_expect(tap_on, 0)) {
                    uint32_t rp_idx = tap_frame.next_rp_idx++;
                    tap_frame.in_rp = true;
                    tap_frame.cur_rp_is_dynamic = false;
                    tap_frame.cur_rp_suspended = false;
                    tap_frame.cur_rp_idx = rp_idx;
                    if (tap_id) {
                        VkRenderPass use_id_rp = tap_id_rp;
                        VkFramebuffer use_id_fb = tap_id_fb;
                        VkFormat use_id_dfmt = tap_frame.id_target_depth_fmt;
                        if (rp_idx < tap_frame.rps.size()) {
                            auto snit = tap_frame.id_depth_snaps.find(tap_frame.rps[rp_idx].dep_img_id);
                            if (snit != tap_frame.id_depth_snaps.end()) {
                                use_id_rp = snit->second.legacy_rp;
                                use_id_fb = snit->second.legacy_fb;
                                use_id_dfmt = snit->second.fmt;
                            }
                        }
                        if (tap_frame.id_target_rps.count(rp_idx) != 0 && use_id_rp && use_id_fb) {
                            tap_frame.cur_id_depth_fmt = use_id_dfmt;
                            if (!tap_frame.id_color_cleared) {
                                VkImageMemoryBarrier b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, tap_id_img,
                                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                                CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b0);
                                VkClearColorValue zc{};
                                VkImageSubresourceRange srr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                                CmdClearColorImage(cb, tap_id_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zc, 1, &srr);
                                VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, tap_id_img,
                                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                                CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);
                                tap_frame.id_color_cleared = true;
                            }
                            VkRenderPassBeginInfo irbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
                            irbi.renderPass = use_id_rp;
                            irbi.framebuffer = use_id_fb;
                            irbi.renderArea = {{0, 0}, {tap_id_w, tap_id_h}};
                            CmdBeginRenderPass(cb, &irbi, VK_SUBPASS_CONTENTS_INLINE);
                            if (tap_frame.cur_gfx_pipe_id != 0) {
                                VkPipeline idp = get_or_create_id_pipe(tap_frame.cur_gfx_pipe_id, use_id_dfmt, false);
                                has_gfx_pipe = (idp != VK_NULL_HANDLE);
                                if (idp) CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, idp);
                            }
                        }
                        break;
                    }
                    if (tap_norm) {
                        SmReplayTapRpLog rl{};
                        rl.rp_idx = rp_idx;
                        rl.width = cmd.u[0];
                        rl.height = cmd.u[1];
                        rl.is_dynamic = false;
                        tap_frame.cur_col_cnt = 0;
                        tap_frame.cur_dep_view = 0;
                        tap_frame.cur_dep_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                        auto rpm_it = rp_metas.find(cmd.h[0]);
                        auto fbm_it = fb_metas.find(cmd.h[1]);
                        if (fbm_it != fb_metas.end()) {
                            if (rl.width == 0) rl.width = fbm_it->second.w;
                            if (rl.height == 0) rl.height = fbm_it->second.h;
                        }
                        if (rpm_it != rp_metas.end() && fbm_it != fb_metas.end()) {
                            const auto& rpm = rpm_it->second;
                            const auto& fbm = fbm_it->second;
                            for (int32_t ci : rpm.col_idxs) {
                                if (ci >= 0 && (size_t)ci < fbm.view_ids.size() && rl.color_count < SM_REPLAY_TAP_MAX_MRT) {
                                    uint64_t vid = fbm.view_ids[(size_t)ci];
                                    uint32_t k = rl.color_count++;
                                    tap_frame.cur_col_views[k] = vid;
                                    tap_frame.cur_col_layouts[k] = ((size_t)ci < rpm.att_final_layouts.size()) ? rpm.att_final_layouts[(size_t)ci] : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                                    rl.color_fmts[k] = ((size_t)ci < rpm.att_fmts.size()) ? (uint32_t)rpm.att_fmts[(size_t)ci] : 0u;
                                    auto vit = view_metas.find(vid);
                                    if (vit != view_metas.end()) {
                                        if (k == 0u) rl.col0_img_id = vit->second.img_id;
                                        auto imit = img_metas.find(vit->second.img_id);
                                        if (imit != img_metas.end()) rl.color_swapchain[k] = imit->second.is_swapchain;
                                    }
                                }
                            }
                            tap_frame.cur_col_cnt = rl.color_count;
                            if (rpm.dep_idx >= 0 && (size_t)rpm.dep_idx < fbm.view_ids.size()) {
                                tap_frame.cur_dep_view = fbm.view_ids[(size_t)rpm.dep_idx];
                                if ((size_t)rpm.dep_idx < rpm.att_final_layouts.size())
                                    tap_frame.cur_dep_layout = rpm.att_final_layouts[(size_t)rpm.dep_idx];
                                if ((size_t)rpm.dep_idx < rpm.att_fmts.size())
                                    rl.depth_fmt = (uint32_t)rpm.att_fmts[(size_t)rpm.dep_idx];
                                auto dvit = view_metas.find(tap_frame.cur_dep_view);
                                if (dvit != view_metas.end()) rl.dep_img_id = dvit->second.img_id;
                            }
                        }
                        tap_frame.cur_rp_w = rl.width;
                        tap_frame.cur_rp_h = rl.height;
                        tap_frame.rps.push_back(std::move(rl));
                    }
                }
                if (__builtin_expect(asset_tag_active, 0)) {
                    auto fbm_it = fb_metas.find(cmd.h[1]);
                    if (fbm_it != fb_metas.end()) {
                        for (uint64_t vid : fbm_it->second.view_ids) {
                            if (!vid) continue;
                            auto v2i = view_to_img_id.find(vid);
                            if (v2i != view_to_img_id.end()) {
                                auto imit = img_metas.find(v2i->second);
                                if (imit != img_metas.end()) mark_img_write_ops(v2i->second, imit->second, (1u << 4u));
                            }
                        }
                    }
                }
                VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
                rbi.renderPass = lookup(rps, cmd.h[0]);
                rbi.framebuffer = lookup(fbs, cmd.h[1]);
                rbi.renderArea = {{cmd.i[0], cmd.i[1]}, {cmd.u[0], cmd.u[1]}};
                rbi.clearValueCount = cmd.u[2];
                rbi.pClearValues = (cmd.u[2] && cmd.blob_size() >= cmd.u[2] * sizeof(VkClearValue))
                    ? reinterpret_cast<const VkClearValue*>(cmd.blob_data()) : nullptr;
                if (__builtin_expect(tap_norm && tap_frame.deferred_gbuf_cnt > 0u, 0)) {
                    auto fbm_it = fb_metas.find(cmd.h[1]);
                    if (fbm_it != fb_metas.end()) {
                        uint32_t fmask = 0u;
                        for (uint64_t vid : fbm_it->second.view_ids) {
                            if (!vid) continue;
                            auto v2i = view_to_img_id.find(vid);
                            if (v2i == view_to_img_id.end()) continue;
                            for (uint32_t di = 0u; di <= SM_REPLAY_TAP_MAX_MRT; ++di) {
                                if (tap_frame.deferred_gbuf[di].active && tap_frame.deferred_gbuf[di].img_id == v2i->second) fmask |= (1u << di);
                            }
                        }
                        if (fmask) tap_flush_deferred_gbuf_mask(cb, fmask, active_cr, &cur_cr);
                    }
                }
                if (rbi.renderPass && rbi.framebuffer) {
                    CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
                    ctx.in_any_rp = true;
                    ctx.cur_rp_id = cmd.h[0];
                    ctx.cur_fb_id = cmd.h[1];
                }
                break;
            }
            case SmSecCmd::END_RP: {
                ctx.in_any_rp = false;
                if (__builtin_expect(tap_id, 0)) {
                    if (tap_frame.in_rp && tap_frame.id_target_rps.count(tap_frame.cur_rp_idx) != 0) CmdEndRenderPass(cb);
                    tap_frame.in_rp = false;
                    break;
                }
                CmdEndRenderPass(cb);
                if (ctx.cur_rp_id != 0ull && ctx.cur_fb_id != 0ull) {
                    auto rfit = rp_final_layouts.find(ctx.cur_rp_id);
                    auto fvit = fb_att_views.find(ctx.cur_fb_id);
                    if (rfit != rp_final_layouts.end() && fvit != fb_att_views.end()) {
                        const size_t natt = std::min(rfit->second.size(), fvit->second.size());
                        for (size_t ai = 0u; ai < natt; ++ai) {
                            const VkImageLayout fl = rfit->second[ai];
                            if (fl == VK_IMAGE_LAYOUT_UNDEFINED) continue;
                            auto ivit = img_view_recs.find(fvit->second[ai]);
                            if (ivit == img_view_recs.end()) continue;
                            VkImage aim = lookup(imgs, ivit->second.iid);
                            if (aim) set_img_layout_range(aim, ivit->second.vci.subresourceRange, fl);
                        }
                    }
                    ctx.cur_rp_id = 0ull;
                    ctx.cur_fb_id = 0ull;
                }
                if (__builtin_expect(tap_norm, 0)) {
                    tap_on_rp_end(cb);
                }
                if (__builtin_expect(tap_on, 0)) tap_frame.in_rp = false;
                break;
            }
            case SmSecCmd::NEXT_SUBPASS: {
                if (__builtin_expect(tap_id, 0)) break; // ID pass uses a single-subpass replacement RP
                if (ctx.in_any_rp && CmdNextSubpass) {
                    CmdNextSubpass(cb, VK_SUBPASS_CONTENTS_INLINE);
                }
                break;
            }
            case SmSecCmd::BEGIN_REND: {
                ctx.in_any_rp = true;
                if (CmdBeginRendering && cmd.blob_size() >= sizeof(VkRenderingInfo)) {
                    VkRenderingInfo ri{};
                    size_t off = 0;
                    std::memcpy(&ri, cmd.blob_data() + off, sizeof(VkRenderingInfo)); off += sizeof(VkRenderingInfo);
                    ri.pNext = nullptr;
                    uint32_t nc = cmd.u[0], has_dep = cmd.u[1], has_stn = cmd.u[2];
                    std::vector<VkRenderingAttachmentInfo> cols(nc);
                    std::vector<uint64_t> col_vids(nc, 0);
                    auto mark_att_write = [&](uint64_t raw_vid, uint32_t bit) {
                        if (!raw_vid) return;
                        auto v2i = view_to_img_id.find(raw_vid);
                        if (v2i != view_to_img_id.end()) {
                            auto imit = img_metas.find(v2i->second);
                            if (imit != img_metas.end()) mark_img_write_ops(v2i->second, imit->second, (1u << bit));
                        }
                    };
                    for (uint32_t k = 0; k < nc; ++k) {
                        std::memcpy(&cols[k], cmd.blob_data() + off, sizeof(VkRenderingAttachmentInfo));
                        off += sizeof(VkRenderingAttachmentInfo);
                        cols[k].pNext = nullptr;
                        col_vids[k] = (uint64_t)(uintptr_t)cols[k].imageView;
                        const uint64_t res_vid = (uint64_t)(uintptr_t)cols[k].resolveImageView;
                        if (__builtin_expect(asset_tag_active, 0)) {
                            if (col_vids[k]) mark_att_write(col_vids[k], 4u);
                            if (res_vid) mark_att_write(res_vid, 3u);
                        }
                        cols[k].imageView = lookup(views, col_vids[k]);
                        if (res_vid) cols[k].resolveImageView = lookup(views, res_vid);
                    }
                    ri.colorAttachmentCount = nc;
                    ri.pColorAttachments = nc ? cols.data() : nullptr;
                    VkRenderingAttachmentInfo dep{}, stn{};
                    uint64_t dep_vid = 0;
                    if (has_dep) {
                        std::memcpy(&dep, cmd.blob_data() + off, sizeof(VkRenderingAttachmentInfo)); off += sizeof(VkRenderingAttachmentInfo);
                        dep.pNext = nullptr;
                        dep_vid = (uint64_t)(uintptr_t)dep.imageView;
                        const uint64_t dres_vid = (uint64_t)(uintptr_t)dep.resolveImageView;
                        if (__builtin_expect(asset_tag_active, 0)) {
                            if (dep_vid && dep.storeOp == VK_ATTACHMENT_STORE_OP_STORE) mark_att_write(dep_vid, 4u);
                            if (dres_vid) mark_att_write(dres_vid, 3u);
                        }
                        dep.imageView = lookup(views, dep_vid);
                        if (dres_vid) dep.resolveImageView = lookup(views, dres_vid);
                        ri.pDepthAttachment = &dep;
                    } else ri.pDepthAttachment = nullptr;
                    if (has_stn) {
                        std::memcpy(&stn, cmd.blob_data() + off, sizeof(VkRenderingAttachmentInfo)); off += sizeof(VkRenderingAttachmentInfo);
                        stn.pNext = nullptr;
                        const uint64_t stn_vid = (uint64_t)(uintptr_t)stn.imageView;
                        const uint64_t sres_vid = (uint64_t)(uintptr_t)stn.resolveImageView;
                        if (__builtin_expect(asset_tag_active, 0)) {
                            if (stn_vid && stn.storeOp == VK_ATTACHMENT_STORE_OP_STORE) mark_att_write(stn_vid, 4u);
                            if (sres_vid) mark_att_write(sres_vid, 3u);
                        }
                        stn.imageView = lookup(views, stn_vid);
                        if (sres_vid) stn.resolveImageView = lookup(views, sres_vid);
                        ri.pStencilAttachment = &stn;
                    } else ri.pStencilAttachment = nullptr;
                    VkRenderingFragmentShadingRateAttachmentInfoKHR fsr_att{VK_STRUCTURE_TYPE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR};
                    if (cmd.u[3] != 0u && off + sizeof(VkRenderingFragmentShadingRateAttachmentInfoKHR) <= cmd.blob_size()) {
                        std::memcpy(&fsr_att, cmd.blob_data() + off, sizeof(fsr_att));
                        off += sizeof(fsr_att);
                        fsr_att.pNext = nullptr;
                        fsr_att.imageView = lookup(views, (uint64_t)(uintptr_t)fsr_att.imageView);
                        if (has_fsr && fsr_att.imageView != VK_NULL_HANDLE) {
                            ri.pNext = &fsr_att;
                        }
                    }
                    const bool is_res = ((ri.flags & VK_RENDERING_RESUMING_BIT) != 0);
                    const bool is_susp = ((ri.flags & VK_RENDERING_SUSPENDING_BIT) != 0);
                    ended_suspended = is_susp;
                    if (__builtin_expect(tap_on, 0)) {
                        if (!is_res || !tap_frame.in_rp) {
                            tap_frame.cur_rp_idx = tap_frame.next_rp_idx++;
                        }
                        tap_frame.in_rp = true;
                        tap_frame.cur_rp_is_dynamic = true;
                        tap_frame.cur_rp_suspended = is_susp;
                        if (tap_id) {
                            ended_suspended = false;
                            VkImageView use_id_dview = tap_id_depth_view;
                            VkFormat use_id_dfmt = tap_frame.id_target_depth_fmt;
                            if (tap_frame.cur_rp_idx < tap_frame.rps.size()) {
                                auto snit = tap_frame.id_depth_snaps.find(tap_frame.rps[tap_frame.cur_rp_idx].dep_img_id);
                                if (snit != tap_frame.id_depth_snaps.end()) {
                                    use_id_dview = snit->second.view;
                                    use_id_dfmt = snit->second.fmt;
                                }
                            }
                            if (tap_frame.id_target_rps.count(tap_frame.cur_rp_idx) != 0 && tap_id_view && use_id_dview) {
                                tap_frame.cur_id_depth_fmt = use_id_dfmt;
                                // Snapshot live GPU indirect draw buffers right BEFORE this RP begins (after its culling compute pass, before any later pass overwrites it!)
                                if (CmdCopyBuffer && rb_buf && !tap_frame.id_ind_copies.empty() && tap_frame.id_ind_copied_rps.insert(tap_frame.cur_rp_idx).second) {
                                    bool any_for_rp = false;
                                    for (const auto& ic : tap_frame.id_ind_copies) {
                                        if (ic.rp_idx == tap_frame.cur_rp_idx) { any_for_rp = true; break; }
                                    }
                                    if (any_for_rp) {
                                        VkMemoryBarrier imb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                            VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
                                        CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                           0, 1, &imb, 0, nullptr, 0, nullptr);
                                        for (auto& ic : tap_frame.id_ind_copies) {
                                            if (ic.rp_idx == tap_frame.cur_rp_idx) {
                                                VkBufferCopy bc{ic.src_off, ic.dst_off, ic.copy_bytes};
                                                CmdCopyBuffer(cb, ic.buf, rb_buf, 1, &bc);
                                                ic.copied = true;
                                            }
                                        }
                                        VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
                                        CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                                                           0, 1, &post_mb, 0, nullptr, 0, nullptr);
                                    }
                                }
                                bool first_entry = !tap_frame.id_color_cleared;
                                if (first_entry) {
                                    VkImageMemoryBarrier b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, tap_id_img,
                                        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                                    CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                                       0, 0, nullptr, 0, nullptr, 1, &b0);
                                    tap_frame.id_color_cleared = true;
                                }
                                VkRenderingAttachmentInfo id_col{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                                id_col.imageView = tap_id_view;
                                id_col.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                                id_col.loadOp = first_entry ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
                                id_col.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                                id_col.clearValue.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
                                VkRenderingAttachmentInfo id_dep{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                                id_dep.imageView = use_id_dview;
                                id_dep.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
                                id_dep.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                                id_dep.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                                VkRenderingInfo id_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
                                id_ri.flags = ri.flags & ~(VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT);
                                id_ri.renderArea = {{0, 0}, {tap_id_w, tap_id_h}};
                                id_ri.layerCount = 1u;
                                id_ri.colorAttachmentCount = 1u;
                                id_ri.pColorAttachments = &id_col;
                                id_ri.pDepthAttachment = &id_dep;
                                CmdBeginRendering(cb, &id_ri);
                                if (tap_frame.cur_gfx_pipe_id != 0) {
                                    VkPipeline idp = get_or_create_id_pipe(tap_frame.cur_gfx_pipe_id, use_id_dfmt, true);
                                    has_gfx_pipe = (idp != VK_NULL_HANDLE);
                                    if (idp) CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, idp);
                                }
                            }
                            break;
                        }
                        if (tap_norm) {
                            if (!is_res || tap_frame.cur_rp_idx >= tap_frame.rps.size()) {
                                SmReplayTapRpLog rl{};
                                rl.rp_idx = tap_frame.cur_rp_idx;
                                rl.width = ri.renderArea.extent.width;
                                rl.height = ri.renderArea.extent.height;
                                rl.is_dynamic = true;
                                tap_frame.cur_col_cnt = 0;
                                for (uint32_t k = 0; k < nc && k < SM_REPLAY_TAP_MAX_MRT; ++k) {
                                    tap_frame.cur_col_views[k] = col_vids[k];
                                    tap_frame.cur_col_layouts[k] = cols[k].imageLayout;
                                    if (col_vids[k]) {
                                        auto vit = view_metas.find(col_vids[k]);
                                        if (vit != view_metas.end()) {
                                            if (k == 0u) rl.col0_img_id = vit->second.img_id;
                                            rl.color_fmts[k] = (uint32_t)vit->second.fmt;
                                            auto imit = img_metas.find(vit->second.img_id);
                                            if (imit != img_metas.end()) {
                                                rl.color_swapchain[k] = imit->second.is_swapchain;
                                                if (rl.width == 0) rl.width = imit->second.w;
                                                if (rl.height == 0) rl.height = imit->second.h;
                                            }
                                        }
                                    }
                                }
                                rl.color_count = std::min(nc, SM_REPLAY_TAP_MAX_MRT);
                                tap_frame.cur_col_cnt = rl.color_count;
                                tap_frame.cur_dep_view = dep_vid;
                                tap_frame.cur_dep_layout = has_dep ? dep.imageLayout : VK_IMAGE_LAYOUT_UNDEFINED;
                                if (dep_vid) {
                                    auto vit = view_metas.find(dep_vid);
                                    if (vit != view_metas.end()) {
                                        rl.dep_img_id = vit->second.img_id;
                                        rl.depth_fmt = (uint32_t)vit->second.fmt;
                                        if (rl.depth_fmt == 0) {
                                            auto imit = img_metas.find(vit->second.img_id);
                                            if (imit != img_metas.end()) rl.depth_fmt = (uint32_t)imit->second.fmt;
                                        }
                                    }
                                }
                                tap_frame.cur_rp_w = rl.width;
                                tap_frame.cur_rp_h = rl.height;
                                tap_frame.rps.push_back(std::move(rl));
                            }
                            if (tap_cfg.preui_enabled && tap_cfg.preui_first_fs != 0) {
                                saved_ri = ri;
                                saved_cols = cols;
                                saved_has_dep = (has_dep != 0);
                                saved_has_stn = (has_stn != 0);
                                if (saved_has_dep) saved_dep = dep;
                                if (saved_has_stn) saved_stn = stn;
                            }
                            // Track B: Single-Pass Inline Pixel-Level Asset Provenance (+ DrawID MRT when nc <= 6, zero heuristics!)
                            // Supports nc=1..7 (including UE5 7-MRT BasePass) AND dynamic/TSR internal render resolution!
                            tap_frame.cur_rp_inline_id = false;
                            tap_frame.cur_rp_inline_draw_only = false;
                            const bool want_inline_id = tap_cfg.asset_mrt_enabled || tap_cfg.id_pass_enabled || tap_cfg.auto_roi_enabled;
                            const bool draw_only_mode = !tap_cfg.asset_mrt_enabled;
                            if (want_inline_id && has_dep && nc >= 1u && nc <= 7u && ri.layerCount <= 1u &&
                                (!draw_only_mode || !tap_frame.id_target_gbuf_closed || tap_cfg.gbuf_rp >= 0)) {
                                bool any_sw = false;
                                const auto& cur_rl = tap_frame.rps.back();
                                for (uint32_t k = 0; k < nc && k < SM_REPLAY_TAP_MAX_MRT; ++k) {
                                    if (cur_rl.color_swapchain[k]) { any_sw = true; break; }
                                }
                                const uint32_t f0 = cur_rl.color_fmts[0];
                                const bool is_visbuf_rp = (nc <= 2u && f0 == (uint32_t)VK_FORMAT_R32_UINT);
                                // Any >=4-MRT pass with depth is a Deferred GBuffer BasePass (covers both Anvil col0=RGBA8
                                // and UE4/UE5 col0=SceneColor B10G11R11/RGBA16F + GBufferA..E!).
                                const bool is_gbuf_rp = (nc >= 4u && cur_rl.dep_img_id != 0ull);
                                const bool is_non_hdr_scene_rp = is_gbuf_rp ||
                                    (nc >= 1u && nc <= 6u &&
                                     f0 != (uint32_t)VK_FORMAT_R16G16B16A16_SFLOAT &&
                                     f0 != (uint32_t)VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
                                     f0 != (uint32_t)VK_FORMAT_R8_UNORM &&
                                     f0 != (uint32_t)VK_FORMAT_R16_SFLOAT &&
                                     f0 != (uint32_t)VK_FORMAT_R32_SFLOAT &&
                                     cur_rl.dep_img_id != 0ull);
                                const bool explicit_draw_rp = (draw_only_mode && tap_cfg.gbuf_rp >= 0);
                                const bool explicit_draw_match = explicit_draw_rp && (cur_rl.rp_idx == (uint32_t)tap_cfg.gbuf_rp);
                                uint32_t tgt_w = 0u, tgt_h = 0u;
                                bool tgt_ready = false;
                                if (draw_only_mode) {
                                    const bool full_area = (cur_rl.width == ri.renderArea.extent.width && cur_rl.height == ri.renderArea.extent.height);
                                    if (!any_sw && full_area && cur_rl.depth_fmt != 0u) {
                                        if (explicit_draw_match && cur_rl.width >= 64u && cur_rl.height >= 64u) {
                                            if ((!tap_frame.inline_draw_only_view || tap_frame.inline_draw_only_w != cur_rl.width || tap_frame.inline_draw_only_h != cur_rl.height) &&
                                                ensure_tap_id_targets(cur_rl.width, cur_rl.height, (VkFormat)cur_rl.depth_fmt, false)) {
                                                tap_frame.inline_draw_only_img = tap_id_img;
                                                tap_frame.inline_draw_only_view = tap_id_view;
                                                tap_frame.inline_draw_only_w = cur_rl.width;
                                                tap_frame.inline_draw_only_h = cur_rl.height;
                                                tap_frame.inline_draw_cleared = false;
                                                tap_frame.inline_draw_only_used = false;
                                                tap_frame.inline_draw_only_rps.clear();
                                                tap_frame.inline_id_draws = 0; tap_frame.inline_id_rps = 0;
                                            }
                                        } else if (!explicit_draw_rp && (is_visbuf_rp || is_gbuf_rp) && cur_rl.width >= 320u && cur_rl.height >= 240u) {
                                            const uint64_t new_area = (uint64_t)cur_rl.width * cur_rl.height;
                                            const uint64_t old_area = (uint64_t)tap_frame.inline_draw_only_w * tap_frame.inline_draw_only_h;
                                            if ((!tap_frame.inline_draw_only_view || new_area > old_area) &&
                                                ensure_tap_id_targets(cur_rl.width, cur_rl.height, (VkFormat)cur_rl.depth_fmt, false)) {
                                                tap_frame.inline_draw_only_img = tap_id_img;
                                                tap_frame.inline_draw_only_view = tap_id_view;
                                                tap_frame.inline_draw_only_w = cur_rl.width;
                                                tap_frame.inline_draw_only_h = cur_rl.height;
                                                tap_frame.inline_draw_cleared = false;
                                                tap_frame.inline_draw_only_used = false;
                                                tap_frame.inline_draw_only_rps.clear();
                                                tap_frame.inline_primary_dep_img = 0ull;
                                                tap_frame.inline_primary_gbuf_col0_img = 0ull;
                                                tap_frame.inline_id_draws = 0; tap_frame.inline_id_rps = 0;
                                            }
                                        }
                                    }
                                    tgt_w = tap_frame.inline_draw_only_w;
                                    tgt_h = tap_frame.inline_draw_only_h;
                                    tgt_ready = (tap_frame.inline_draw_only_view != VK_NULL_HANDLE) && (!explicit_draw_rp || explicit_draw_match);
                                } else {
                                    // Dynamically match internal 3D scene resolution (handles TSR/FSR/DLSS 60% scale as well as native 1080p!)
                                    if (!any_sw && !tap_frame.inline_asset_cleared && (is_visbuf_rp || is_gbuf_rp) &&
                                        cur_rl.width >= 320u && cur_rl.height >= 240u &&
                                        cur_rl.width == ri.renderArea.extent.width && cur_rl.height == ri.renderArea.extent.height) {
                                        if (tap_asset_w != cur_rl.width || tap_asset_h != cur_rl.height) {
                                            ensure_tap_inline_asset_targets(cur_rl.width, cur_rl.height);
                                        }
                                    } else if (tap_asset_w == 0u || tap_asset_h == 0u) {
                                        for (const auto& ikv : img_metas) {
                                            if (ikv.second.is_swapchain && ikv.second.w >= 320u && ikv.second.h >= 240u) {
                                                ensure_tap_inline_asset_targets(ikv.second.w, ikv.second.h);
                                                break;
                                            }
                                        }
                                    }
                                    tgt_w = tap_asset_w;
                                    tgt_h = tap_asset_h;
                                    tgt_ready = (tap_asset_view != VK_NULL_HANDLE && tap_asset_draw_view != VK_NULL_HANDLE);
                                }
                                if (!any_sw && tgt_ready &&
                                    cur_rl.width == tgt_w && cur_rl.height == tgt_h &&
                                    ri.renderArea.extent.width == tgt_w && ri.renderArea.extent.height == tgt_h) {
                                    uint64_t col0_img_id = 0ull;
                                    if (nc >= 1u && tap_frame.cur_col_views[0] != 0ull) {
                                        auto cvit = view_metas.find(tap_frame.cur_col_views[0]);
                                        if (cvit != view_metas.end()) col0_img_id = cvit->second.img_id;
                                    }
                                    if ((is_visbuf_rp || is_gbuf_rp || (nc >= 2u && is_non_hdr_scene_rp)) && cur_rl.dep_img_id != 0ull) {
                                        if (tap_frame.inline_primary_dep_img == 0ull) tap_frame.inline_primary_dep_img = cur_rl.dep_img_id;
                                    }
                                    const bool same_primary_dep = (tap_frame.inline_primary_dep_img == 0ull ||
                                                                   cur_rl.dep_img_id == tap_frame.inline_primary_dep_img);
                                    if (is_gbuf_rp && same_primary_dep && col0_img_id != 0ull && tap_frame.inline_primary_gbuf_col0_img == 0ull) {
                                        tap_frame.inline_primary_gbuf_col0_img = col0_img_id;
                                    }
                                    const bool writes_gbuf_col0 = (tap_frame.inline_primary_gbuf_col0_img == 0ull ||
                                                                   col0_img_id == tap_frame.inline_primary_gbuf_col0_img);
                                    const bool is_visbuf_resolve_rp = (is_gbuf_rp && !same_primary_dep &&
                                                                       tap_frame.inline_primary_gbuf_col0_img != 0ull &&
                                                                       col0_img_id == tap_frame.inline_primary_gbuf_col0_img);
                                    if (explicit_draw_match || (is_non_hdr_scene_rp && same_primary_dep && writes_gbuf_col0) || is_visbuf_resolve_rp) {
                                    if (draw_only_mode) {
                                        if (!tap_frame.inline_draw_cleared && tap_frame.inline_draw_only_img) {
                                            VkImageMemoryBarrier b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, tap_frame.inline_draw_only_img,
                                                {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                                            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                                               0, 0, nullptr, 0, nullptr, 1, &b0);
                                        }
                                        VkRenderingAttachmentInfo draw_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                                        draw_att.imageView = tap_frame.inline_draw_only_view;
                                        draw_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                                        draw_att.loadOp = tap_frame.inline_draw_cleared ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
                                        draw_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                                        draw_att.clearValue.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
                                        cols.push_back(draw_att);
                                        tap_frame.inline_draw_cleared = true;
                                        tap_frame.inline_draw_only_used = true;
                                        tap_frame.inline_draw_only_rps.insert(tap_frame.cur_rp_idx);
                                        ri.colorAttachmentCount = nc + 1u;
                                        ri.pColorAttachments = cols.data();
                                    } else {
                                        const bool has_draw_mrt = (nc <= 6u);
                                        if (!has_draw_mrt) {
                                            tap_frame.inline_has_7mrt = true;
                                            tap_frame.inline_7mrt_shadow_done = false;
                                            tap_frame.inline_7mrt_rps.insert(tap_frame.cur_rp_idx);
                                        }
                                        bool first_entry = !tap_frame.inline_asset_cleared;
                                        if (first_entry) {
                                            VkImageMemoryBarrier bs[2]{};
                                            VkImage ims[2] = {tap_asset_img, tap_asset_draw_img};
                                            for (uint32_t bi_i = 0; bi_i < 2u; ++bi_i) {
                                                bs[bi_i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, ims[bi_i],
                                                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                                            }
                                            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                                               0, 0, nullptr, 0, nullptr, 2, bs);
                                            tap_frame.inline_asset_cleared = true;
                                            tap_frame.inline_id_cleared = true;
                                        }
                                        VkRenderingAttachmentInfo asset_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                                        asset_att.imageView = tap_asset_view;
                                        asset_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                                        asset_att.loadOp = first_entry ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
                                        asset_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                                        asset_att.clearValue.color.uint32[0] = 0u; asset_att.clearValue.color.uint32[1] = 0u;
                                        asset_att.clearValue.color.uint32[2] = 0u; asset_att.clearValue.color.uint32[3] = 0u;
                                        cols.push_back(asset_att);
                                        if (has_draw_mrt) {
                                            VkRenderingAttachmentInfo draw_att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                                            draw_att.imageView = tap_asset_draw_view;
                                            draw_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                                            draw_att.loadOp = tap_frame.inline_draw_cleared ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
                                            draw_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                                            draw_att.clearValue.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
                                            cols.push_back(draw_att);
                                            tap_frame.inline_draw_cleared = true;
                                        }
                                        ri.colorAttachmentCount = nc + (has_draw_mrt ? 2u : 1u);
                                        ri.pColorAttachments = cols.data();
                                    }
                                    tap_frame.cur_rp_inline_id = true;
                                    tap_frame.cur_rp_inline_draw_only = draw_only_mode;
                                    tap_frame.cur_rp_orig_nc = nc;
                                    for (uint32_t k = 0; k < nc && k < SM_REPLAY_TAP_MAX_MRT; ++k) {
                                        tap_frame.cur_rp_orig_fmts[k] = (VkFormat)cur_rl.color_fmts[k];
                                    }
                                    tap_frame.cur_rp_dep_fmt = (VkFormat)cur_rl.depth_fmt;
                                    tap_frame.cur_rp_stn_fmt = has_stn ? (VkFormat)cur_rl.depth_fmt : VK_FORMAT_UNDEFINED;
                                    if (!is_res) tap_frame.inline_id_rps++;
                                    }
                                }
                            }
                            // Universal Render-Graph BDA Taint: prepare intermediate RT output descriptor BEFORE CmdBeginRendering
                            tap_frame.cur_rp_tainted = false;
                            tap_frame.cur_gfx_pipe_tainted = false;
                            tap_frame.cur_rp_any_sw = false;
                            tap_frame.cur_rp_out_slice = {};
                            tap_frame.cur_rp_out_slice_fresh = false;
                            tap_frame.cur_rp_out_img_cnt = 0u;
                            if (__builtin_expect(taint_ready && !tap_frame.cur_rp_inline_id && !tap_frame.rps.empty(), 0)) {
                                const auto& trl = tap_frame.rps.back();
                                for (uint32_t k = 0; k < nc && k < SM_REPLAY_TAP_MAX_MRT; ++k) {
                                    if (trl.color_swapchain[k]) { tap_frame.cur_rp_any_sw = true; break; }
                                }
                                if (!tap_frame.cur_rp_any_sw && nc > 0u &&
                                    (!taint_dirty_gpu_bufs.empty() || !taint_dirty_imgs.empty())) {
                                    uint32_t out_cnt = 0u;
                                    for (uint32_t k = 0; k < nc && k < SM_REPLAY_TAP_MAX_MRT; ++k) {
                                        uint64_t ci = 0ull;
                                        if (col_vids[k]) {
                                            auto v2i = view_to_img_id.find(col_vids[k]);
                                            if (v2i != view_to_img_id.end()) ci = v2i->second;
                                        }
                                        if (ci) {
                                            if (cols[k].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR) {
                                                taint_on_img_clear(cb, ci, active_cr, &cur_cr);
                                            }
                                            tap_frame.cur_rp_out_imgs[out_cnt++] = ci;
                                        }
                                    }
                                    tap_frame.cur_rp_out_img_cnt = out_cnt;
                                    const uint32_t rw = trl.width, rh = trl.height;
                                    if (out_cnt > 0u && rw > 0u && rh > 0u && rw <= 8192u && rh <= 8192u) {
                                        // Reuse existing slice ONLY if all color attachments share the exact same slice & dimensions
                                        TaintImgSlice reuse_sl{};
                                        bool can_reuse = true;
                                        for (uint32_t k = 0; k < out_cnt; ++k) {
                                            auto sit = taint_img_slices.find(tap_frame.cur_rp_out_imgs[k]);
                                            if (sit == taint_img_slices.end() || sit->second.w != rw || sit->second.h != rh) {
                                                can_reuse = false; break;
                                            }
                                            if (k == 0u) reuse_sl = sit->second;
                                            else if (sit->second.base_word != reuse_sl.base_word) { can_reuse = false; break; }
                                        }
                                        if (can_reuse && reuse_sl.base_word != 0u) {
                                            // Also verify no external image shares this slice unless all members are attached here
                                            auto rit = taint_slice_ref_cnt.find(reuse_sl.base_word);
                                            if (rit != taint_slice_ref_cnt.end() && rit->second > out_cnt) can_reuse = false;
                                        }
                                        if (can_reuse && reuse_sl.base_word != 0u) {
                                            tap_frame.cur_rp_out_slice = reuse_sl;
                                            tap_frame.cur_rp_out_slice_fresh = false;
                                        } else {
                                            const uint64_t n = (uint64_t)rw * (uint64_t)rh;
                                            if (taint_next_img_word + n <= (uint64_t)taint_img_prov_words) {
                                                tap_frame.cur_rp_out_slice = {taint_next_img_word, rw, rh};
                                                tap_frame.cur_rp_out_slice_fresh = true;
                                                taint_next_img_word += (uint32_t)n;
                                            }
                                        }
                                        if (tap_frame.cur_rp_out_slice.base_word != 0u) {
                                            uint32_t desc[4] = {
                                                tap_frame.cur_rp_out_slice.base_word,
                                                tap_frame.cur_rp_out_slice.w,
                                                tap_frame.cur_rp_out_slice.h,
                                                0u
                                            };
                                            if (active_cr && CmdEndConditionalRenderingEXT) CmdEndConditionalRenderingEXT(cb);
                                            CmdUpdateBuffer(cb, taint_cur_out_rt_buf, 0, 16u, desc);
                                            VkMemoryBarrier umb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
                                            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                                               0, 1, &umb, 0, nullptr, 0, nullptr);
                                            if (active_cr && CmdBeginConditionalRenderingEXT) CmdBeginConditionalRenderingEXT(cb, &cur_cr);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (__builtin_expect(tap_norm && tap_frame.deferred_gbuf_cnt > 0u && !is_res, 0)) {
                        auto vid_to_iid = [&](uint64_t vid) -> uint64_t {
                            if (!vid) return 0ull;
                            auto it = view_to_img_id.find(vid);
                            return (it != view_to_img_id.end()) ? it->second : 0ull;
                        };
                        uint64_t c_iids[SM_REPLAY_TAP_MAX_MRT]{};
                        uint32_t omask = 0u;
                        auto mark_iid = [&](uint64_t iid) {
                            if (!iid) return;
                            for (uint32_t di = 0u; di <= SM_REPLAY_TAP_MAX_MRT; ++di) {
                                if (tap_frame.deferred_gbuf[di].active && tap_frame.deferred_gbuf[di].img_id == iid) omask |= (1u << di);
                            }
                        };
                        const bool has_cur_rl = !tap_frame.rps.empty();
                        const auto* cur_rl_p = has_cur_rl ? &tap_frame.rps.back() : nullptr;
                        for (uint32_t k = 0u; k < nc && k < SM_REPLAY_TAP_MAX_MRT; ++k) {
                            const uint64_t ci = vid_to_iid(col_vids[k]);
                            c_iids[k] = ci;
                            if (cols[k].loadOp != VK_ATTACHMENT_LOAD_OP_LOAD || cols[k].storeOp != VK_ATTACHMENT_STORE_OP_NONE) {
                                mark_iid(ci);
                            }
                            if (cols[k].resolveImageView != VK_NULL_HANDLE) {
                                const uint64_t rvi = (uint64_t)(uintptr_t)reinterpret_cast<const VkRenderingAttachmentInfo*>(
                                    cmd.blob_data() + sizeof(VkRenderingInfo) + k * sizeof(VkRenderingAttachmentInfo))->resolveImageView;
                                mark_iid(vid_to_iid(rvi));
                            }
                        }
                        const uint64_t d_iid = has_dep ? vid_to_iid(dep_vid) : 0ull;
                        if (has_dep && d_iid) {
                            const bool dep_ro_lay =
                                (dep.imageLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL ||
                                 dep.imageLayout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL ||
                                 dep.imageLayout == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL);
                            if (dep.loadOp != VK_ATTACHMENT_LOAD_OP_LOAD ||
                                (dep.storeOp != VK_ATTACHMENT_STORE_OP_NONE && !dep_ro_lay)) {
                                mark_iid(d_iid);
                            }
                            if (dep.resolveImageView != VK_NULL_HANDLE) {
                                const uint64_t drvi = (uint64_t)(uintptr_t)reinterpret_cast<const VkRenderingAttachmentInfo*>(
                                    cmd.blob_data() + sizeof(VkRenderingInfo) + nc * sizeof(VkRenderingAttachmentInfo))->resolveImageView;
                                mark_iid(vid_to_iid(drvi));
                            }
                        }
                        if (omask != 0u) {
                            uint32_t keep_mask = 0u;
                            if (!is_susp && !tap_frame.id_target_gbuf_closed && tap_cfg.gbuf_rp < 0 &&
                                cur_rl_p && nc >= 2u && nc >= tap_frame.deferred_gbuf_col_cnt &&
                                cur_rl_p->depth_fmt != 0u && !cur_rl_p->color_swapchain[0] &&
                                cur_rl_p->width >= 640u && cur_rl_p->height >= 360u) {
                                const uint64_t area = (uint64_t)cur_rl_p->width * (uint64_t)cur_rl_p->height;
                                const uint64_t darea = (uint64_t)tap_frame.deferred_gbuf_w * (uint64_t)tap_frame.deferred_gbuf_h;
                                const bool same_res = (cur_rl_p->width == tap_frame.deferred_gbuf_w && cur_rl_p->height == tap_frame.deferred_gbuf_h);
                                const bool same_dep = (same_res && tap_frame.deferred_gbuf_dep_img_id != 0ull && d_iid == tap_frame.deferred_gbuf_dep_img_id);
                                const bool same_c0 = (same_res && tap_frame.deferred_gbuf_col0_img_id != 0ull && c_iids[0] == tap_frame.deferred_gbuf_col0_img_id);
                                const bool vis_res = (!same_dep && same_c0 && nc >= 4u && tap_frame.deferred_gbuf_col_cnt >= 4u);
                                const bool better_geo = (!vis_res && (area > darea || (same_res && nc > tap_frame.deferred_gbuf_col_cnt)));
                                if (better_geo || same_dep || vis_res) {
                                    // Peek ahead to END_REND to verify this RP matches sm_replay_tap_is_gbuf_candidate.
                                    static constexpr size_t kPreI = sizeof(cmd.u);
                                    static constexpr size_t kPreH = sizeof(cmd.u) + sizeof(cmd.i) + sizeof(cmd.f);
                                    static constexpr size_t kPostH = sizeof(cmd.h) - sizeof(uint64_t) + sizeof(cmd.off);
                                    Cursor pk = c;
                                    bool cur_b0 = false;
                                    if (tap_frame.cur_gfx_pipe_id) {
                                        auto pmi = pipe_metas.find(tap_frame.cur_gfx_pipe_id);
                                        if (pmi != pipe_metas.end()) cur_b0 = pmi->second.blend0;
                                    }
                                    uint32_t p_draws = 0u, p_mesh = 0u, p_ind = 0u;
                                    uint64_t p_verts = 0ull;
                                    bool p_blend = false, p_end = false;
                                    for (uint32_t pi = idx + 1u; pi < n && pk.ok; ++pi) {
                                        const auto pt = (SmSecCmd::Type)pk.u8();
                                        const uint8_t* pu = pk.bytes(kPreI);
                                        if (!pu) break;
                                        if (!pk.bytes(kPreH - kPreI)) break;
                                        const uint64_t h0 = pk.u64();
                                        if (!pk.bytes(kPostH)) break;
                                        const uint32_t pbl = pk.u32();
                                        if (pbl && !pk.bytes(pbl)) break;
                                        const uint32_t pdc = pk.u32();
                                        if (pdc && !pk.bytes((size_t)pdc * 4u)) break;
                                        if (pt == SmSecCmd::END_REND) { p_end = true; break; }
                                        if (pt == SmSecCmd::BEGIN_REND || pt == SmSecCmd::BEGIN_RP) break;
                                        if (pt == SmSecCmd::BIND_PIPE) {
                                            uint32_t bp = 0u; std::memcpy(&bp, pu, 4u);
                                            if ((VkPipelineBindPoint)bp == VK_PIPELINE_BIND_POINT_GRAPHICS) {
                                                auto pmi = pipe_metas.find(h0);
                                                cur_b0 = (pmi != pipe_metas.end() && pmi->second.blend0);
                                            }
                                        } else if (pt == SmSecCmd::DRAW || pt == SmSecCmd::DRAW_IDX) {
                                            uint32_t u0 = 0u, u1 = 0u;
                                            std::memcpy(&u0, pu, 4u); std::memcpy(&u1, pu + 4u, 4u);
                                            p_draws++; p_verts += (uint64_t)u0 * (uint64_t)(u1 ? u1 : 1u);
                                            if (cur_b0) { p_blend = true; break; }
                                        } else if (pt == SmSecCmd::DRAW_IND || pt == SmSecCmd::DRAW_IDX_IND ||
                                                   pt == SmSecCmd::DRAW_IND_CNT || pt == SmSecCmd::DRAW_IDX_IND_CNT) {
                                            p_draws++; p_ind++;
                                            if (cur_b0) { p_blend = true; break; }
                                        } else if (pt == SmSecCmd::DRAW_MESH_TASKS || pt == SmSecCmd::DRAW_MESH_TASKS_IND ||
                                                   pt == SmSecCmd::DRAW_MESH_TASKS_IND_CNT) {
                                            p_draws++; p_mesh++;
                                            if (cur_b0) { p_blend = true; break; }
                                        }
                                    }
                                    const bool p_fsq = (p_draws <= 2u && p_verts <= 8ull && p_mesh == 0u && p_ind == 0u);
                                    if (p_end && p_draws > 0u && !p_blend && !p_fsq) {
                                        for (uint32_t di = 0u; di < nc && di < SM_REPLAY_TAP_MAX_MRT; ++di) {
                                            if (tap_frame.deferred_gbuf[di].active && tap_frame.deferred_gbuf[di].img_id == c_iids[di]) {
                                                keep_mask |= (1u << di);
                                            }
                                        }
                                        if (better_geo) {
                                            // Strictly better GBuffer replaces all deferred slots on tap_on_rp_end.
                                            keep_mask = omask;
                                        } else if (same_dep && tap_frame.deferred_gbuf[SM_REPLAY_TAP_MAX_MRT].active &&
                                                   tap_frame.deferred_gbuf[SM_REPLAY_TAP_MAX_MRT].img_id == d_iid) {
                                            keep_mask |= (1u << SM_REPLAY_TAP_MAX_MRT);
                                        }
                                    }
                                }
                            }
                            const uint32_t fmask = omask & ~keep_mask;
                            if (fmask) tap_flush_deferred_gbuf_mask(cb, fmask, active_cr, &cur_cr);
                        }
                    }
                    if (__builtin_expect(!disable_rp7_global && !is_vkd3d_trace && tap_norm && tap_frame.cur_rp_inline_id && !tap_frame.cur_rp_inline_draw_only && tap_frame.cur_rp_orig_nc == 7u &&
                                         has_dep && !is_res && !is_susp, 0)) {
                        rp7_rec = true;
                        rp7_init_pipe = tap_frame.cur_gfx_pipe_id;
                        for (int si = 0; si < 4; ++si) { rp7_init_has_ds[si] = has_last_gfx_ds[si]; if (has_last_gfx_ds[si]) rp7_init_ds[si] = last_gfx_ds_cmds[si]; }
                        std::memcpy(rp7_init_vb, last_vb, sizeof(last_vb));
                        std::memcpy(rp7_init_vbo, last_vb_off, sizeof(last_vb_off));
                        rp7_init_has_ib = has_last_ib_cmd; if (has_last_ib_cmd) rp7_init_ib = last_ib_cmd;
                        rp7_init_has_vp = has_last_vp_cmd; if (has_last_vp_cmd) rp7_init_vp = last_vp_cmd;
                        rp7_init_has_sc = has_last_sc_cmd; if (has_last_sc_cmd) rp7_init_sc = last_sc_cmd;
                        rp7_ri = {VK_STRUCTURE_TYPE_RENDERING_INFO};
                        rp7_ri.renderArea = ri.renderArea;
                        rp7_ri.layerCount = ri.layerCount ? ri.layerCount : 1u;
                        rp7_ri.viewMask = ri.viewMask;
                        rp7_has_dep = true;
                        rp7_dep = dep;
                        rp7_dep.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                        rp7_dep.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
                        rp7_dep.resolveMode = VK_RESOLVE_MODE_NONE;
                        rp7_dep.resolveImageView = VK_NULL_HANDLE;
                        rp7_has_stn = (has_stn != 0);
                        if (rp7_has_stn) {
                            rp7_stn = stn;
                            rp7_stn.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                            rp7_stn.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
                            rp7_stn.resolveMode = VK_RESOLVE_MODE_NONE;
                            rp7_stn.resolveImageView = VK_NULL_HANDLE;
                        }
                        rp7_dep_fmt = tap_frame.cur_rp_dep_fmt;
                        rp7_cmds.clear();
                        rp7_dids.clear();
                    } else {
                        rp7_rec = false;
                    }
                    CmdBeginRendering(cb, &ri);
                    if (__builtin_expect(tap_norm && tap_frame.cur_rp_inline_id && tap_frame.cur_gfx_pipe_id != 0, 0)) {
                        VkPipeline ip = get_or_create_inline_asset_pipe(tap_frame.cur_gfx_pipe_id, tap_frame.cur_rp_orig_fmts,
                            tap_frame.cur_rp_orig_nc, tap_frame.cur_rp_dep_fmt, tap_frame.cur_rp_stn_fmt, tap_frame.cur_rp_inline_draw_only);
                        has_gfx_pipe = (ip != VK_NULL_HANDLE);
                        if (ip) CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, ip);
                    }
                }
                break;
            }
            case SmSecCmd::END_REND: {
                ctx.in_any_rp = false;
                if (__builtin_expect(tap_id, 0)) {
                    if (tap_frame.in_rp && tap_frame.id_target_rps.count(tap_frame.cur_rp_idx) != 0 && CmdEndRendering) {
                        CmdEndRendering(cb);
                    }
                    if (!tap_frame.cur_rp_suspended) tap_frame.in_rp = false;
                    break;
                }
                if (CmdEndRendering) CmdEndRendering(cb);
                if (__builtin_expect(tap_norm && taint_ready && !tap_frame.cur_rp_suspended, 0)) {
                    if (tap_frame.cur_rp_tainted) {
                        if (active_cr && CmdEndConditionalRenderingEXT) CmdEndConditionalRenderingEXT(cb);
                        VkMemoryBarrier tmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
                        CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                           0, 1, &tmb, 0, nullptr, 0, nullptr);
                        if (active_cr && CmdBeginConditionalRenderingEXT) CmdBeginConditionalRenderingEXT(cb, &cur_cr);
                    } else if (tap_frame.cur_rp_out_slice_fresh && tap_frame.cur_rp_out_slice.base_word != 0u) {
                        const uint32_t expected_end = tap_frame.cur_rp_out_slice.base_word +
                                                      tap_frame.cur_rp_out_slice.w * tap_frame.cur_rp_out_slice.h;
                        if (taint_next_img_word == expected_end) {
                            taint_next_img_word = tap_frame.cur_rp_out_slice.base_word;
                        }
                    }
                    tap_frame.cur_rp_tainted = false;
                    tap_frame.cur_gfx_pipe_tainted = false;
                    tap_frame.cur_rp_out_slice = {};
                    tap_frame.cur_rp_out_slice_fresh = false;
                    tap_frame.cur_rp_out_img_cnt = 0u;
                }
                if (__builtin_expect(tap_norm, 0) && !tap_frame.cur_rp_suspended) {
                    // Snapshot live VkDrawIndexedIndirectCommand structs before later passes reuse the indirect buffer
                    if (tap_frame.cur_rp_inline_id && !tap_frame.cur_rp_ind_ib_draws.empty() && CmdCopyBuffer) {
                        const VkDeviceSize align_off = (tap_frame.staging_cursor + 15ull) & ~15ull;
                        const VkDeviceSize need_bytes = (VkDeviceSize)tap_frame.cur_rp_ind_ib_draws.size() * 20ull;
                        if (ensure_tap_staging(align_off + need_bytes) && align_off + need_bytes <= tap_staging_cap) {
                            if (active_cr && CmdEndConditionalRenderingEXT) CmdEndConditionalRenderingEXT(cb);
                            VkMemoryBarrier imb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
                            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                               0, 1, &imb, 0, nullptr, 0, nullptr);
                            VkDeviceSize cur_off = align_off;
                            for (auto& idr : tap_frame.cur_rp_ind_ib_draws) {
                                VkBuffer ind_vk = lookup(bufs, idr.ind_buf_id);
                                auto bsit = buf_sizes.find(idr.ind_buf_id);
                                if (!ind_vk || bsit == buf_sizes.end() || idr.ind_off + 20ull > bsit->second) continue;
                                idr.staging_off = cur_off;
                                VkBufferCopy bc{idr.ind_off, cur_off, 20ull};
                                CmdCopyBuffer(cb, ind_vk, tap_staging_buf, 1, &bc);
                                tap_frame.ind_ib_copies.push_back(idr);
                                cur_off += 20ull;
                            }
                            tap_frame.staging_cursor = (cur_off + 15ull) & ~15ull;
                            if (active_cr && CmdBeginConditionalRenderingEXT) CmdBeginConditionalRenderingEXT(cb, &cur_cr);
                        }
                        tap_frame.cur_rp_ind_ib_draws.clear();
                    }
                    if (rp7_rec) {
                        rp7_rec = false;
                        if (!rp7_dids.empty() && CmdBeginRendering && CmdEndRendering && tap_asset_draw_view && ensure_tap_id_fs()) {
                            if (active_cr && CmdEndConditionalRenderingEXT) CmdEndConditionalRenderingEXT(cb);
                            VkMemoryBarrier dmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT};
                            CmdPipelineBarrier(cb,
                                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                0, 1, &dmb, 0, nullptr, 0, nullptr);
                            VkRenderingAttachmentInfo datt{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                            datt.imageView = tap_asset_draw_view;
                            datt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                            datt.loadOp = tap_frame.inline_draw_cleared ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
                            datt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                            datt.clearValue.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
                            tap_frame.inline_draw_cleared = true;
                            tap_frame.inline_7mrt_rps.erase(tap_frame.cur_rp_idx);
                            tap_frame.inline_7mrt_shadow_done = tap_frame.inline_7mrt_rps.empty();
                            rp7_ri.colorAttachmentCount = 1u;
                            rp7_ri.pColorAttachments = &datt;
                            rp7_ri.pDepthAttachment = rp7_has_dep ? &rp7_dep : nullptr;
                            rp7_ri.pStencilAttachment = rp7_has_stn ? &rp7_stn : nullptr;
                            CmdBeginRendering(cb, &rp7_ri);

                            bool sh_has_pipe = false;
                            if (rp7_init_pipe != 0ull) {
                                VkPipeline idp = get_or_create_id_pipe(rp7_init_pipe, rp7_dep_fmt, true);
                                sh_has_pipe = (idp != VK_NULL_HANDLE);
                                if (idp) CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, idp);
                            }
                            auto emit_ds = [&](const SmSecCmd& c2) {
                                VkPipelineLayout pl = lookup(pls, c2.h[0]);
                                uint32_t cnt = c2.u[2];
                                if (!pl || !cnt) return;
                                scratch_ds.resize(cnt);
                                const uint64_t* raw_s = reinterpret_cast<const uint64_t*>(c2.blob.data());
                                for (uint32_t k = 0; k < cnt; ++k) scratch_ds[k] = lookup(dss, raw_s[k]);
                                CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, c2.u[1], cnt, scratch_ds.data(),
                                                      (uint32_t)c2.dyn_offs.size(), c2.dyn_offs.empty() ? nullptr : c2.dyn_offs.data());
                            };
                            bool mod_ds[4]{false, false, false, false}, mod_vb = false, mod_ib = false, mod_vp = false, mod_sc = false, mod_vb2 = false;
                            for (const auto& sc : rp7_cmds) {
                                if (sc.type == SmSecCmd::BIND_DS && sc.u[1] < 4u) {
                                    for (uint32_t k = 0; k < sc.u[2] && sc.u[1] + k < 4u; ++k) mod_ds[sc.u[1] + k] = true;
                                } else if (sc.type == SmSecCmd::BIND_VB) mod_vb = true;
                                else if (sc.type == SmSecCmd::BIND_VB2_STRIDE) mod_vb2 = true;
                                else if (sc.type == SmSecCmd::BIND_IB) mod_ib = true;
                                else if (sc.type == SmSecCmd::SET_VP) mod_vp = true;
                                else if (sc.type == SmSecCmd::SET_SC) mod_sc = true;
                            }
                            for (int si = 0; si < 4; ++si) if (mod_ds[si] && rp7_init_has_ds[si]) emit_ds(rp7_init_ds[si]);
                            if (mod_vb && !mod_vb2) {
                                for (uint32_t vi = 0; vi < 16u; ++vi) {
                                    if (rp7_init_vb[vi]) CmdBindVertexBuffers(cb, vi, 1, &rp7_init_vb[vi], &rp7_init_vbo[vi]);
                                }
                            }
                            if (mod_ib && rp7_init_has_ib) {
                                VkBuffer ib = lookup(bufs, rp7_init_ib.h[0]);
                                if (ib) CmdBindIndexBuffer(cb, ib, rp7_init_ib.off[0], (VkIndexType)rp7_init_ib.u[0]);
                            }
                            if (mod_vp && rp7_init_has_vp && !rp7_init_vp.blob.empty()) {
                                if (rp7_init_vp.u[2] == 1u && CmdSetViewportWithCount)
                                    CmdSetViewportWithCount(cb, rp7_init_vp.u[1], reinterpret_cast<const VkViewport*>(rp7_init_vp.blob.data()));
                                else
                                    CmdSetViewport(cb, rp7_init_vp.u[0], rp7_init_vp.u[1], reinterpret_cast<const VkViewport*>(rp7_init_vp.blob.data()));
                            }
                            if (mod_sc && rp7_init_has_sc && !rp7_init_sc.blob.empty()) {
                                if (rp7_init_sc.u[2] == 1u && CmdSetScissorWithCount)
                                    CmdSetScissorWithCount(cb, rp7_init_sc.u[1], reinterpret_cast<const VkRect2D*>(rp7_init_sc.blob.data()));
                                else
                                    CmdSetScissor(cb, rp7_init_sc.u[0], rp7_init_sc.u[1], reinterpret_cast<const VkRect2D*>(rp7_init_sc.blob.data()));
                            }
                            VkBuffer sh_vb[16]{}; VkDeviceSize sh_vbo[16]{};
                            std::memcpy(sh_vb, rp7_init_vb, sizeof(sh_vb));
                            std::memcpy(sh_vbo, rp7_init_vbo, sizeof(sh_vbo));
                            size_t sh_di = 0u;
                            bool sh_cr = false;
                            auto set_sh_did = [&]() -> bool {
                                if (sh_di >= rp7_dids.size()) return false;
                                uint32_t did = rp7_dids[sh_di++];
                                if (CmdSetBlendConstants) {
                                    float bc[4];
                                    sm_replay_tap_encode_draw_id_rgba(did, bc);
                                    CmdSetBlendConstants(cb, bc);
                                }
                                return sh_has_pipe;
                            };
                            for (const auto& sc : rp7_cmds) {
                                switch (sc.type) {
                                    case SmSecCmd::BIND_PIPE: {
                                        VkPipeline idp = get_or_create_id_pipe(sc.h[0], rp7_dep_fmt, true);
                                        sh_has_pipe = (idp != VK_NULL_HANDLE);
                                        if (idp) CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, idp);
                                        break;
                                    }
                                    case SmSecCmd::BIND_DS: emit_ds(sc); break;
                                    case SmSecCmd::PUSH_CONST: {
                                        VkPipelineLayout pl = lookup(pls, sc.h[0]);
                                        if (pl && !sc.blob.empty()) {
                                            if (!bda_reloc.empty()) {
                                                std::vector<uint8_t> tmp = sc.blob;
                                                relocate_bda_bytes(tmp.data(), tmp.size());
                                                CmdPushConstants(cb, pl, (VkShaderStageFlags)sc.u[0], sc.u[1], sc.u[2], tmp.data());
                                            } else {
                                                CmdPushConstants(cb, pl, (VkShaderStageFlags)sc.u[0], sc.u[1], sc.u[2], sc.blob.data());
                                            }
                                        }
                                        break;
                                    }
                                    case SmSecCmd::SET_VP:
                                        if (!sc.blob.empty()) {
                                            if (sc.u[2] == 1u && CmdSetViewportWithCount)
                                                CmdSetViewportWithCount(cb, sc.u[1], reinterpret_cast<const VkViewport*>(sc.blob.data()));
                                            else
                                                CmdSetViewport(cb, sc.u[0], sc.u[1], reinterpret_cast<const VkViewport*>(sc.blob.data()));
                                        }
                                        break;
                                    case SmSecCmd::SET_SC:
                                        if (!sc.blob.empty()) {
                                            if (sc.u[2] == 1u && CmdSetScissorWithCount)
                                                CmdSetScissorWithCount(cb, sc.u[1], reinterpret_cast<const VkRect2D*>(sc.blob.data()));
                                            else
                                                CmdSetScissor(cb, sc.u[0], sc.u[1], reinterpret_cast<const VkRect2D*>(sc.blob.data()));
                                        }
                                        break;
                                    case SmSecCmd::SET_CULL: if (CmdSetCullMode) CmdSetCullMode(cb, (VkCullModeFlags)sc.u[0]); break;
                                    case SmSecCmd::SET_FF:   if (CmdSetFrontFace) CmdSetFrontFace(cb, (VkFrontFace)sc.u[0]); break;
                                    case SmSecCmd::SET_TOPO: if (CmdSetPrimitiveTopology) CmdSetPrimitiveTopology(cb, (VkPrimitiveTopology)sc.u[0]); break;
                                    case SmSecCmd::SET_DBIAS_EN: if (CmdSetDepthBiasEnable) CmdSetDepthBiasEnable(cb, sc.u[0]); break;
                                    case SmSecCmd::SET_DBIAS:  if (CmdSetDepthBias) CmdSetDepthBias(cb, sc.f[0], sc.f[1], sc.f[2]); break;
                                    case SmSecCmd::SET_DBIAS2:
                                        if (CmdSetDepthBias2EXT && has_dbias_ctrl) {
                                            VkDepthBiasRepresentationInfoEXT dri{VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT, nullptr,
                                                (VkDepthBiasRepresentationEXT)sc.u[0], sc.u[1] ? VK_TRUE : VK_FALSE};
                                            VkDepthBiasInfoEXT dbi{VK_STRUCTURE_TYPE_DEPTH_BIAS_INFO_EXT, &dri, sc.f[0], sc.f[1], sc.f[2]};
                                            CmdSetDepthBias2EXT(cb, &dbi);
                                        } else if (CmdSetDepthBias) {
                                            CmdSetDepthBias(cb, sc.f[0], sc.f[1], sc.f[2]);
                                        }
                                        break;
                                    case SmSecCmd::SET_PREST: if (CmdSetPrimitiveRestartEnable) CmdSetPrimitiveRestartEnable(cb, sc.u[0]); break;
                                    case SmSecCmd::SET_LW:    if (CmdSetLineWidth) CmdSetLineWidth(cb, sc.f[0]); break;
                                    case SmSecCmd::SET_LSTIP: if (CmdSetLineStippleEXT) CmdSetLineStippleEXT(cb, sc.u[0], (uint16_t)sc.u[1]); break;
                                    case SmSecCmd::BIND_VB: {
                                        uint32_t first = sc.u[0], cnt = sc.u[1];
                                        const uint64_t* bs = reinterpret_cast<const uint64_t*>(sc.blob.data());
                                        const VkDeviceSize* offs = reinterpret_cast<const VkDeviceSize*>(sc.blob.data() + cnt * 8);
                                        scratch_vb.resize(cnt); scratch_vbo.resize(cnt);
                                        for (uint32_t k = 0; k < cnt; ++k) {
                                            VkBuffer b = lookup(bufs, bs[k]);
                                            scratch_vb[k] = b ? b : dummy_buf;
                                            scratch_vbo[k] = b ? offs[k] : 0;
                                            if (first + k < 16u) { sh_vb[first + k] = scratch_vb[k]; sh_vbo[first + k] = scratch_vbo[k]; }
                                        }
                                        CmdBindVertexBuffers(cb, first, cnt, scratch_vb.data(), scratch_vbo.data());
                                        break;
                                    }
                                    case SmSecCmd::BIND_VB2_STRIDE: {
                                        uint32_t first = sc.u[0], cnt = sc.u[1];
                                        bool has_st = (sc.u[2] != 0u || (sc.u[2] == 0u && sc.u[3] == 0u));
                                        bool has_sz = (sc.u[3] != 0u);
                                        size_t off = 0u;
                                        const VkDeviceSize* strides = nullptr;
                                        const VkDeviceSize* sizes = nullptr;
                                        if (has_st && cnt > 0 && sc.blob.size() >= off + cnt * sizeof(VkDeviceSize)) {
                                            strides = reinterpret_cast<const VkDeviceSize*>(sc.blob.data() + off); off += cnt * sizeof(VkDeviceSize);
                                        }
                                        if (has_sz && cnt > 0 && sc.blob.size() >= off + cnt * sizeof(VkDeviceSize)) {
                                            sizes = reinterpret_cast<const VkDeviceSize*>(sc.blob.data() + off);
                                        }
                                        if (CmdBindVertexBuffers2 && cnt > 0 && (strides || sizes)) {
                                            scratch_vb.resize(cnt); scratch_vbo.resize(cnt);
                                            for (uint32_t k = 0; k < cnt; ++k) {
                                                scratch_vb[k] = (first + k < 16u && sh_vb[first + k]) ? sh_vb[first + k] : dummy_buf;
                                                scratch_vbo[k] = (first + k < 16u) ? sh_vbo[first + k] : 0;
                                            }
                                            CmdBindVertexBuffers2(cb, first, cnt, scratch_vb.data(), scratch_vbo.data(), sizes, strides);
                                        }
                                        break;
                                    }
                                    case SmSecCmd::BIND_IB: {
                                        VkBuffer b = lookup(bufs, sc.h[0]);
                                        if (b) CmdBindIndexBuffer(cb, b, sc.off[0], (VkIndexType)sc.u[0]);
                                        break;
                                    }
                                    case SmSecCmd::BEGIN_COND_REND: {
                                        VkBuffer b = lookup(bufs, sc.h[0]);
                                        if (b && CmdBeginConditionalRenderingEXT && has_cond_rend) {
                                            VkConditionalRenderingBeginInfoEXT cr{VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT, nullptr,
                                                b, sc.off[0], (VkConditionalRenderingFlagsEXT)sc.u[0]};
                                            CmdBeginConditionalRenderingEXT(cb, &cr);
                                            sh_cr = true;
                                        }
                                        break;
                                    }
                                    case SmSecCmd::END_COND_REND:
                                        if (CmdEndConditionalRenderingEXT && has_cond_rend && sh_cr) {
                                            CmdEndConditionalRenderingEXT(cb);
                                            sh_cr = false;
                                        }
                                        break;
                                    case SmSecCmd::DRAW:
                                        if (set_sh_did()) CmdDraw(cb, sc.u[0], sc.u[1], sc.u[2], sc.u[3]);
                                        break;
                                    case SmSecCmd::DRAW_IDX:
                                        if (set_sh_did()) CmdDrawIndexed(cb, sc.u[0], sc.u[1], sc.u[2], (int32_t)sc.u[3], sc.u[4]);
                                        break;
                                    case SmSecCmd::DRAW_IND: {
                                        VkBuffer b = lookup(bufs, sc.h[0]);
                                        if (set_sh_did() && b) CmdDrawIndirect(cb, b, sc.off[0], sc.u[0], sc.u[1]);
                                        break;
                                    }
                                    case SmSecCmd::DRAW_IDX_IND: {
                                        VkBuffer b = lookup(bufs, sc.h[0]);
                                        if (set_sh_did() && b) CmdDrawIndexedIndirect(cb, b, sc.off[0], sc.u[0], sc.u[1]);
                                        break;
                                    }
                                    case SmSecCmd::DRAW_IND_CNT: {
                                        VkBuffer b = lookup(bufs, sc.h[0]), cb_b = lookup(bufs, sc.h[1]);
                                        if (set_sh_did() && b && cb_b && CmdDrawIndirectCount)
                                            CmdDrawIndirectCount(cb, b, sc.off[0], cb_b, sc.off[1], sc.u[0], sc.u[1]);
                                        break;
                                    }
                                    case SmSecCmd::DRAW_IDX_IND_CNT: {
                                        VkBuffer b = lookup(bufs, sc.h[0]), cb_b = lookup(bufs, sc.h[1]);
                                        if (set_sh_did() && b && cb_b && CmdDrawIndexedIndirectCount)
                                            CmdDrawIndexedIndirectCount(cb, b, sc.off[0], cb_b, sc.off[1], sc.u[0], sc.u[1]);
                                        break;
                                    }
                                    case SmSecCmd::DRAW_MESH_TASKS:
                                        if (set_sh_did() && CmdDrawMeshTasksEXT && has_mesh) CmdDrawMeshTasksEXT(cb, sc.u[0], sc.u[1], sc.u[2]);
                                        break;
                                    case SmSecCmd::DRAW_MESH_TASKS_IND: {
                                        VkBuffer b = lookup(bufs, sc.h[0]);
                                        if (set_sh_did() && b && CmdDrawMeshTasksIndirectEXT && has_mesh)
                                            CmdDrawMeshTasksIndirectEXT(cb, b, sc.off[0], sc.u[0], sc.u[1]);
                                        break;
                                    }
                                    case SmSecCmd::DRAW_MESH_TASKS_IND_CNT: {
                                        VkBuffer b = lookup(bufs, sc.h[0]), cb_b = lookup(bufs, sc.h[1]);
                                        if (set_sh_did() && b && cb_b && CmdDrawMeshTasksIndirectCountEXT && has_mesh)
                                            CmdDrawMeshTasksIndirectCountEXT(cb, b, sc.off[0], cb_b, sc.off[1], sc.u[0], sc.u[1]);
                                        break;
                                    }
                                    default: break;
                                }
                            }
                            if (sh_cr && CmdEndConditionalRenderingEXT) CmdEndConditionalRenderingEXT(cb);
                            CmdEndRendering(cb);
                            if (tap_frame.cur_gfx_pipe_id != 0ull) {
                                VkPipeline orig_p = resolve_pipe(tap_frame.cur_gfx_pipe_id);
                                if (orig_p) CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, orig_p);
                            }
                            if (has_last_bconst && CmdSetBlendConstants) CmdSetBlendConstants(cb, last_bconst);
                            if (active_cr && CmdBeginConditionalRenderingEXT) CmdBeginConditionalRenderingEXT(cb, &cur_cr);
                        }
                        rp7_cmds.clear();
                        rp7_dids.clear();
                    }
                    tap_on_rp_end(cb);
                }
                if (__builtin_expect(tap_on, 0) && !tap_frame.cur_rp_suspended) {
                    if (tap_norm && tap_frame.cur_rp_inline_id) {
                        if (tap_frame.cur_gfx_pipe_id != 0ull) {
                            VkPipeline orig_p = resolve_pipe(tap_frame.cur_gfx_pipe_id);
                            if (orig_p) CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, orig_p);
                        }
                        if (has_last_bconst && CmdSetBlendConstants) CmdSetBlendConstants(cb, last_bconst);
                    }
                    tap_frame.in_rp = false;
                    tap_frame.cur_rp_inline_id = false;
                    tap_frame.cur_rp_inline_draw_only = false;
                }
                break;
            }
        default: return false;
    }
    return true;
}

} // namespace smrast::replay
