// Part of libsmrast_replay (seccmd_rec_sync_rt: transfer, clear, barrier, query, and ray-tracing command recording)
#include "smrast/replay/seccmd_ctx.h"

namespace smrast::replay {

bool VkReplayEngine::record_seccmd_transfer_sync_rt(VkCommandBuffer cb, const SmSecCmd& cmd, SecCmdRecCtx& ctx) {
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
    auto& saved_ri = ctx.saved_ri; (void)saved_ri;
    auto& saved_cols = ctx.saved_cols; (void)saved_cols;
    auto& saved_dep = ctx.saved_dep; (void)saved_dep;
    auto& saved_stn = ctx.saved_stn; (void)saved_stn;
    auto& saved_has_dep = ctx.saved_has_dep; (void)saved_has_dep;
    auto& saved_has_stn = ctx.saved_has_stn; (void)saved_has_stn;
    auto& cur_comp_pipe_id_vvl = ctx.cur_comp_pipe_id_vvl; (void)cur_comp_pipe_id_vvl;
    auto& cur_comp_set_pls = ctx.cur_comp_set_pls; (void)cur_comp_set_pls;
    auto& cur_comp_set_dsids = ctx.cur_comp_set_dsids; (void)cur_comp_set_dsids;
    auto& comp_ds_restores = ctx.comp_ds_restores; (void)comp_ds_restores;
    switch (cmd.type) {
            case SmSecCmd::COPY_BUF: {
                VkBuffer s = lookup(bufs, cmd.h[0]), d = lookup(bufs, cmd.h[1]);
                if (s && d && cmd.u[0]) {
                    if (__builtin_expect(pending_ind_ib_epochs != 0u, 0)) flush_pending_ind_ib_for_buf(cmd.h[1]);
                    res_versions.on_buf_write(cmd.h[1]);
                    const auto* regs = reinterpret_cast<const VkBufferCopy*>(cmd.blob_data());
                    if (__builtin_expect(asset_tag_active, 0)) {
                        if (ib_slice_cached_bufs.count(cmd.h[1]) != 0u) {
                            for (uint32_t ri = 0; ri < cmd.u[0]; ++ri) {
                                invalidate_ib_slice_cache_range(cmd.h[1], regs[ri].dstOffset, regs[ri].size);
                            }
                        }
                        size_t savail = 0;
                        const uint8_t* sp = get_buf_cpu_bytes(cmd.h[0], savail);
                        auto dsit = buf_sizes.find(cmd.h[1]);
                        if (sp && dsit != buf_sizes.end() && dsit->second <= 64ull * 1024ull * 1024ull) {
                            auto& dst_sh = buf_cpu_shadows[cmd.h[1]];
                            if (dst_sh.size() < (size_t)dsit->second) dst_sh.resize((size_t)dsit->second, 0u);
                            for (uint32_t ri = 0; ri < cmd.u[0]; ++ri) {
                                if (regs[ri].srcOffset + regs[ri].size <= savail &&
                                    regs[ri].dstOffset + regs[ri].size <= dst_sh.size()) {
                                    std::memcpy(dst_sh.data() + regs[ri].dstOffset, sp + regs[ri].srcOffset, (size_t)regs[ri].size);
                                }
                            }
                        }
                    }
                    CmdCopyBuffer(cb, s, d, cmd.u[0], regs);
                }
                break;
            }
            case SmSecCmd::COPY_BUF_TO_IMG: {
                VkBuffer s = lookup(bufs, cmd.h[0]); VkImage d = lookup(imgs, cmd.h[1]);
                if (s && d && cmd.u[1]) {
                    if (__builtin_expect(tap_norm && tap_frame.deferred_gbuf_cnt > 0u, 0)) tap_flush_deferred_gbuf_img(cb, cmd.h[1], active_cr, &cur_cr);
                    res_versions.on_img_write(cmd.h[1]);
                    const auto* regs = reinterpret_cast<const VkBufferImageCopy*>(cmd.blob_data());
                    if (__builtin_expect(asset_tag_active, 0)) {
                        tag_copy_buf_to_img_assets(cmd.h[0], cmd.h[1], cmd.u[1], regs);
                    }
                    CmdCopyBufferToImage(cb, s, d, (VkImageLayout)cmd.u[0], cmd.u[1], regs);
                }
                break;
            }
            case SmSecCmd::COPY_IMG_TO_BUF: {
                VkImage s = lookup(imgs, cmd.h[0]); VkBuffer d = lookup(bufs, cmd.h[1]);
                if (s && d && cmd.u[1]) {
                    if (__builtin_expect(pending_ind_ib_epochs != 0u, 0)) flush_pending_ind_ib_for_buf(cmd.h[1]);
                    CmdCopyImageToBuffer(cb, s, (VkImageLayout)cmd.u[0], d, cmd.u[1], reinterpret_cast<const VkBufferImageCopy*>(cmd.blob_data()));
                }
                break;
            }
            case SmSecCmd::FILL_BUF: {
                VkBuffer b = lookup(bufs, cmd.h[0]);
                if (b) { if (__builtin_expect(pending_ind_ib_epochs != 0u, 0)) flush_pending_ind_ib_for_buf(cmd.h[0]); res_versions.on_buf_write(cmd.h[0]); CmdFillBuffer(cb, b, cmd.off[0], cmd.off[1], cmd.u[0]); }
                break;
            }
            case SmSecCmd::UPD_BUF: {
                VkBuffer b = lookup(bufs, cmd.h[0]);
                if (b && !cmd.blob_empty()) { if (__builtin_expect(pending_ind_ib_epochs != 0u, 0)) flush_pending_ind_ib_for_buf(cmd.h[0]); res_versions.on_buf_write(cmd.h[0]); CmdUpdateBuffer(cb, b, cmd.off[0], cmd.off[1], cmd.blob_data()); }
                break;
            }
            case SmSecCmd::CLEAR_ATT: {
                uint32_t ac = cmd.u[0], rc = cmd.u[1];
                if (ac && rc) {
                    const auto* atts = reinterpret_cast<const VkClearAttachment*>(cmd.blob_data());
                    const auto* rects = reinterpret_cast<const VkClearRect*>(cmd.blob_data() + ac * sizeof(VkClearAttachment));
                    CmdClearAttachments(cb, ac, atts, rc, rects);
                }
                break;
            }
            case SmSecCmd::CLR_COL: {
                VkImage im = lookup(imgs, cmd.h[0]);
                if (asset_tag_active) {
                    auto mit = img_metas.find(cmd.h[0]);
                    if (mit != img_metas.end()) mark_img_write_ops(cmd.h[0], mit->second, (1u << 6u));
                }
                if (__builtin_expect(tap_norm && taint_ready, 0)) {
                    taint_on_img_clear(cb, cmd.h[0], active_cr, &cur_cr);
                }
                if (im && cmd.u[1]) {
                    if (__builtin_expect(tap_norm && tap_frame.deferred_gbuf_cnt > 0u, 0)) tap_flush_deferred_gbuf_img(cb, cmd.h[0], active_cr, &cur_cr);
                    CmdClearColorImage(cb, im, (VkImageLayout)cmd.u[0],
                        reinterpret_cast<const VkClearColorValue*>(cmd.blob_data()), cmd.u[1],
                        reinterpret_cast<const VkImageSubresourceRange*>(cmd.blob_data() + sizeof(VkClearColorValue)));
                }
                break;
            }
            case SmSecCmd::CLR_DEP: {
                VkImage im = lookup(imgs, cmd.h[0]);
                if (im && cmd.u[1]) {
                    if (__builtin_expect(tap_norm && tap_frame.deferred_gbuf_cnt > 0u, 0)) tap_flush_deferred_gbuf_img(cb, cmd.h[0], active_cr, &cur_cr);
                    CmdClearDepthStencilImage(cb, im, (VkImageLayout)cmd.u[0],
                        reinterpret_cast<const VkClearDepthStencilValue*>(cmd.blob_data()), cmd.u[1],
                        reinterpret_cast<const VkImageSubresourceRange*>(cmd.blob_data() + sizeof(VkClearDepthStencilValue)));
                }
                break;
            }
            case SmSecCmd::BLIT_IMG: {
                VkImage s = lookup(imgs, cmd.h[0]), d = lookup(imgs, cmd.h[1]);
                if (asset_tag_active) {
                    auto mit = img_metas.find(cmd.h[1]);
                    if (mit != img_metas.end()) mark_img_write_ops(cmd.h[1], mit->second, (1u << 2u));
                }
                if (s && d && cmd.u[2]) {
                    if (__builtin_expect(tap_norm && tap_frame.deferred_gbuf_cnt > 0u, 0)) tap_flush_deferred_gbuf_img(cb, cmd.h[1], active_cr, &cur_cr);
                    CmdBlitImage(cb, s, (VkImageLayout)cmd.u[0], d, (VkImageLayout)cmd.u[1], cmd.u[2],
                        reinterpret_cast<const VkImageBlit*>(cmd.blob_data()), (VkFilter)cmd.u[3]);
                }
                break;
            }
            case SmSecCmd::COPY_IMG: {
                VkImage s = lookup(imgs, cmd.h[0]), d = lookup(imgs, cmd.h[1]);
                if (asset_tag_active) {
                    auto mit = img_metas.find(cmd.h[1]);
                    if (mit != img_metas.end()) mark_img_write_ops(cmd.h[1], mit->second, (1u << 1u));
                    auto sit = img_content_hash.find(cmd.h[0]);
                    if (sit != img_content_hash.end() && sit->second != 0ull) {
                        const uint32_t sdim = img_content_hash_dim[cmd.h[0]];
                        const uint8_t sdeg = img_content_hash_degen[cmd.h[0]];
                        uint32_t& ddim = img_content_hash_dim[cmd.h[1]];
                        uint8_t& ddeg = img_content_hash_degen[cmd.h[1]];
                        if (should_replace_content_hash(ddim, ddeg, sdim, sdeg)) {
                            img_content_hash[cmd.h[1]] = sit->second;
                            cow_sync_img_hash(cmd.h[1], sit->second);
                            ddim = sdim;
                            ddeg = sdeg;
                        }
                        auto sait = img_asset_id.find(cmd.h[0]);
                        if (sait != img_asset_id.end() && sait->second != 0u && img_asset_id[cmd.h[1]] == 0u) {
                            img_asset_id[cmd.h[1]] = sait->second;
                            cow_sync_img_asset_id(cmd.h[1], sait->second);
                        }
                        auto stit = img_asset_tag.find(cmd.h[0]);
                        if (stit != img_asset_tag.end() && stit->second.hit && !img_asset_tag[cmd.h[1]].hit) {
                            img_asset_tag[cmd.h[1]] = stit->second;
                            cow_sync_img_tag(cmd.h[1], stit->second);
                        }
                    }
                }
                if (s && d && cmd.u[2] && CmdCopyImage) {
                    if (__builtin_expect(tap_norm && tap_frame.deferred_gbuf_cnt > 0u, 0)) tap_flush_deferred_gbuf_img(cb, cmd.h[1], active_cr, &cur_cr);
                    CmdCopyImage(cb, s, (VkImageLayout)cmd.u[0], d, (VkImageLayout)cmd.u[1], cmd.u[2],
                        reinterpret_cast<const VkImageCopy*>(cmd.blob_data()));
                }
                break;
            }
            case SmSecCmd::RESOLVE_IMG: {
                VkImage s = lookup(imgs, cmd.h[0]), d = lookup(imgs, cmd.h[1]);
                if (asset_tag_active) {
                    auto mit = img_metas.find(cmd.h[1]);
                    if (mit != img_metas.end()) mark_img_write_ops(cmd.h[1], mit->second, (1u << 3u));
                }
                if (s && d && cmd.u[2] && CmdResolveImage) {
                    if (__builtin_expect(tap_norm && tap_frame.deferred_gbuf_cnt > 0u, 0)) tap_flush_deferred_gbuf_img(cb, cmd.h[1], active_cr, &cur_cr);
                    CmdResolveImage(cb, s, (VkImageLayout)cmd.u[0], d, (VkImageLayout)cmd.u[1], cmd.u[2],
                        reinterpret_cast<const VkImageResolve*>(cmd.blob_data()));
                }
                break;
            }
            case SmSecCmd::BARRIER: {
                // Per Vulkan spec (VK_EXT_conditional_rendering), pipeline barriers always execute
                // unconditionally. Temporarily pausing/resuming conditional rendering around barriers
                // is 100% spec-equivalent and avoids an NVIDIA Blackwell driver deadlock when a
                // barrier immediately follows a conditional vkCmdDispatch.
                struct CrBarrierGuard {
                    VkCommandBuffer cb; bool active;
                    PFN_vkCmdEndConditionalRenderingEXT pEnd;
                    PFN_vkCmdBeginConditionalRenderingEXT pBeg;
                    const VkConditionalRenderingBeginInfoEXT* cr;
                    CrBarrierGuard(VkCommandBuffer c, bool a, PFN_vkCmdEndConditionalRenderingEXT e,
                                   PFN_vkCmdBeginConditionalRenderingEXT b, const VkConditionalRenderingBeginInfoEXT* i)
                        : cb(c), active(a), pEnd(e), pBeg(b), cr(i) { if (active && pEnd) pEnd(cb); }
                    ~CrBarrierGuard() { if (active && pBeg) pBeg(cb, cr); }
                } _crg(cb, active_cr, CmdEndConditionalRenderingEXT, CmdBeginConditionalRenderingEXT, &cur_cr);
                const bool chk_def_gbuf = (__builtin_expect(tap_norm && tap_frame.deferred_gbuf_cnt > 0u && !tap_frame.in_rp, 0));
                if (cmd.u[6] == 1u) {
                    uint32_t mbc = cmd.u[3], bbc = cmd.u[4], ibc = cmd.u[5];
                    size_t need = mbc * sizeof(VkMemoryBarrier) + bbc * sizeof(VkBufferMemoryBarrier) + ibc * sizeof(VkImageMemoryBarrier);
                    if (cmd.blob_size() >= need) {
                        const uint8_t* p = cmd.blob_data();
                        auto& mbs = scratch_mb1; mbs.resize(mbc);
                        if (mbc) { std::memcpy(mbs.data(), p, mbc * sizeof(VkMemoryBarrier)); p += mbc * sizeof(VkMemoryBarrier); }
                        bool any_mb_sw = false;
                        for (auto& m : mbs) {
                            m.pNext = nullptr;
                            if (chk_def_gbuf && (m.dstAccessMask & (VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT)) != 0u) any_mb_sw = true;
                        }
                        auto& bbs = scratch_bb1; bbs.clear(); if (bbs.capacity() < bbc) bbs.reserve(bbc);
                        for (uint32_t k = 0; k < bbc; ++k) {
                            VkBufferMemoryBarrier b{}; std::memcpy(&b, p, sizeof(b)); p += sizeof(b);
                            b.pNext = nullptr;
                            b.buffer = lookup(bufs, (uint64_t)(uintptr_t)b.buffer);
                            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            if (b.buffer) bbs.push_back(b);
                        }
                        auto& ibs = scratch_ib1; ibs.clear(); if (ibs.capacity() < ibc) ibs.reserve(ibc);
                        uint32_t fmask = 0u;
                        static constexpr VkAccessFlags kDefFlushAcc1 =
                            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                        for (uint32_t k = 0; k < ibc; ++k) {
                            VkImageMemoryBarrier im{}; std::memcpy(&im, p, sizeof(im)); p += sizeof(im);
                            im.pNext = nullptr;
                            im.oldLayout = sanitize_replay_img_layout(im.oldLayout);
                            const uint64_t raw_iid = (uint64_t)(uintptr_t)im.image;
                            im.image = lookup(imgs, raw_iid);
                            im.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            im.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            if (im.image) {
                                if (chk_def_gbuf &&
                                    (im.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
                                     im.newLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
                                     im.newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL ||
                                     im.newLayout == VK_IMAGE_LAYOUT_GENERAL ||
                                     (im.dstAccessMask & kDefFlushAcc1) != 0u)) {
                                    for (uint32_t di = 0u; di <= SM_REPLAY_TAP_MAX_MRT; ++di) {
                                        if (tap_frame.deferred_gbuf[di].active && tap_frame.deferred_gbuf[di].img_id == raw_iid) fmask |= (1u << di);
                                    }
                                }
                                if (__builtin_expect(asset_tag_active, 0) &&
                                    im.newLayout == VK_IMAGE_LAYOUT_GENERAL &&
                                    (im.dstAccessMask & VK_ACCESS_SHADER_WRITE_BIT) != 0u) {
                                    auto imit = img_metas.find(raw_iid);
                                    if (imit != img_metas.end() && (imit->second.orig_usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u)
                                        mark_img_write_ops(raw_iid, imit->second, (1u << 5u));
                                }
                                ibs.push_back(im);
                            }
                        }
                        if (any_mb_sw && tap_frame.deferred_gbuf_cnt > 0u) {
                            for (uint32_t di = 0u; di <= SM_REPLAY_TAP_MAX_MRT; ++di) {
                                const auto& dg = tap_frame.deferred_gbuf[di];
                                if (!dg.active) continue;
                                auto vit = view_metas.find(dg.req.view_id);
                                VkImage gim = (vit != view_metas.end()) ? lookup(imgs, vit->second.img_id) : VK_NULL_HANDLE;
                                if (gim && get_img_layout_subres(gim, vit->second.base_mip, vit->second.base_layer, dg.req.cur_lay) == VK_IMAGE_LAYOUT_GENERAL) {
                                    fmask |= (1u << di);
                                }
                            }
                        }
                        if (fmask) tap_flush_deferred_gbuf_mask(cb, fmask, false, nullptr);
                        for (const auto& im : ibs) set_img_layout_range(im.image, im.subresourceRange, im.newLayout);
                        CmdPipelineBarrier(cb, (VkPipelineStageFlags)cmd.u[0], (VkPipelineStageFlags)cmd.u[1],
                                           (VkDependencyFlags)cmd.u[2],
                                           (uint32_t)mbs.size(), mbs.empty() ? nullptr : mbs.data(),
                                           (uint32_t)bbs.size(), bbs.empty() ? nullptr : bbs.data(),
                                           (uint32_t)ibs.size(), ibs.empty() ? nullptr : ibs.data());
                        break;
                    }
                } else if (cmd.u[6] == 2u) {
                    uint32_t mbc = cmd.u[3], bbc = cmd.u[4], ibc = cmd.u[5];
                    size_t need = mbc * sizeof(VkMemoryBarrier2) + bbc * sizeof(VkBufferMemoryBarrier2) + ibc * sizeof(VkImageMemoryBarrier2);
                    if (cmd.blob_size() >= need) {
                        const uint8_t* p = cmd.blob_data();
                        auto& mbs = scratch_mb2; mbs.resize(mbc);
                        if (mbc) { std::memcpy(mbs.data(), p, mbc * sizeof(VkMemoryBarrier2)); p += mbc * sizeof(VkMemoryBarrier2); }
                        bool any_mb_sw = false;
                        static constexpr VkAccessFlags2 kDefFlushMb2 =
                            VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
                        for (auto& m : mbs) {
                            m.pNext = nullptr;
                            if (chk_def_gbuf && (m.dstAccessMask & kDefFlushMb2) != 0ull) any_mb_sw = true;
                        }
                        auto& bbs = scratch_bb2; bbs.clear(); if (bbs.capacity() < bbc) bbs.reserve(bbc);
                        for (uint32_t k = 0; k < bbc; ++k) {
                            VkBufferMemoryBarrier2 b{}; std::memcpy(&b, p, sizeof(b)); p += sizeof(b);
                            b.pNext = nullptr;
                            b.buffer = lookup(bufs, (uint64_t)(uintptr_t)b.buffer);
                            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            if (b.buffer) bbs.push_back(b);
                        }
                        auto& ibs = scratch_ib2; ibs.clear(); if (ibs.capacity() < ibc) ibs.reserve(ibc);
                        uint32_t fmask = 0u;
                        static constexpr VkAccessFlags2 kDefFlushAcc2 =
                            VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                            VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
                        for (uint32_t k = 0; k < ibc; ++k) {
                            VkImageMemoryBarrier2 im{}; std::memcpy(&im, p, sizeof(im)); p += sizeof(im);
                            im.pNext = nullptr;
                            im.oldLayout = sanitize_replay_img_layout(im.oldLayout);
                            const uint64_t raw_iid = (uint64_t)(uintptr_t)im.image;
                            im.image = lookup(imgs, raw_iid);
                            im.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            im.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                            if (im.image) {
                                if (chk_def_gbuf &&
                                    (im.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
                                     im.newLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
                                     im.newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL ||
                                     im.newLayout == VK_IMAGE_LAYOUT_GENERAL ||
                                     (im.dstAccessMask & kDefFlushAcc2) != 0ull)) {
                                    for (uint32_t di = 0u; di <= SM_REPLAY_TAP_MAX_MRT; ++di) {
                                        if (tap_frame.deferred_gbuf[di].active && tap_frame.deferred_gbuf[di].img_id == raw_iid) fmask |= (1u << di);
                                    }
                                }
                                if (__builtin_expect(asset_tag_active, 0) &&
                                    im.newLayout == VK_IMAGE_LAYOUT_GENERAL &&
                                    (im.dstAccessMask & (VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)) != 0ull) {
                                    auto imit = img_metas.find(raw_iid);
                                    if (imit != img_metas.end() && (imit->second.orig_usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u)
                                        mark_img_write_ops(raw_iid, imit->second, (1u << 5u));
                                }
                                ibs.push_back(im);
                            }
                        }
                        if (any_mb_sw && tap_frame.deferred_gbuf_cnt > 0u) {
                            for (uint32_t di = 0u; di <= SM_REPLAY_TAP_MAX_MRT; ++di) {
                                const auto& dg = tap_frame.deferred_gbuf[di];
                                if (!dg.active) continue;
                                auto vit = view_metas.find(dg.req.view_id);
                                VkImage gim = (vit != view_metas.end()) ? lookup(imgs, vit->second.img_id) : VK_NULL_HANDLE;
                                if (gim && get_img_layout_subres(gim, vit->second.base_mip, vit->second.base_layer, dg.req.cur_lay) == VK_IMAGE_LAYOUT_GENERAL) {
                                    fmask |= (1u << di);
                                }
                            }
                        }
                        if (fmask) tap_flush_deferred_gbuf_mask(cb, fmask, false, nullptr);
                        for (const auto& im : ibs) set_img_layout_range(im.image, im.subresourceRange, im.newLayout);
                        if (CmdPipelineBarrier2 && has_sync2) {
                            VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                            di.dependencyFlags = (VkDependencyFlags)cmd.u[2];
                            di.memoryBarrierCount = (uint32_t)mbs.size();
                            di.pMemoryBarriers = mbs.empty() ? nullptr : mbs.data();
                            di.bufferMemoryBarrierCount = (uint32_t)bbs.size();
                            di.pBufferMemoryBarriers = bbs.empty() ? nullptr : bbs.data();
                            di.imageMemoryBarrierCount = (uint32_t)ibs.size();
                            di.pImageMemoryBarriers = ibs.empty() ? nullptr : ibs.data();
                            CmdPipelineBarrier2(cb, &di);
                            break;
                        } else {
                            std::vector<VkImageMemoryBarrier> ib1; ib1.reserve(ibs.size());
                            for (const auto& im : ibs) {
                                ib1.push_back({VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                    VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                    im.oldLayout, im.newLayout, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                    im.image, im.subresourceRange});
                            }
                            VkMemoryBarrier mb1{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                               (VkDependencyFlags)cmd.u[2], 1, &mb1, 0, nullptr,
                                               (uint32_t)ib1.size(), ib1.empty() ? nullptr : ib1.data());
                            break;
                        }
                    }
                }
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT};
                CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                break;
            }
            case SmSecCmd::PUSH_DESC: {
                if (CmdPushDescriptorSetKHR && cmd.u[2] > 0 && cmd.blob_size() >= cmd.u[2] * sizeof(VkWriteDescriptorSet)) {
                    VkPipelineLayout pl = lookup(pls, cmd.h[0]);
                    uint32_t wc = cmd.u[2];
                    uint64_t push_snap_id = 0ull;
                    const bool track_push_img = (tap_cfg.asset_mrt_enabled && tap_frame.active &&
                        cmd.u[0] == (uint32_t)VK_PIPELINE_BIND_POINT_GRAPHICS && cmd.u[1] < 4u);
                    if (track_push_img) {
                        push_snap_id = 0x8000000000000000ull | (++tap_frame.ds_snap_seq);
                        uint64_t prev_id = tap_frame.cur_bound_ds[cmd.u[1]];
                        if (prev_id != 0ull) {
                            if ((prev_id & 0x8000000000000000ull) != 0ull) {
                                auto pit = tap_frame.ds_snaps.find(prev_id);
                                if (pit != tap_frame.ds_snaps.end()) tap_frame.ds_snaps[push_snap_id] = pit->second;
                            } else {
                                if (const CowDsBindings* pit = ds_img_views.find(prev_id)) tap_frame.ds_snaps[push_snap_id] = *pit;
                            }
                        }
                        tap_frame.cur_bound_ds[cmd.u[1]] = push_snap_id;
                    }
                    auto& ws = scratch_pd_ws;
                    auto& out_ws = scratch_pd_out_ws;
                    auto& refs = scratch_pd_refs;
                    auto& bis = scratch_pd_bis;
                    auto& iis = scratch_pd_iis;
                    auto& tvs = scratch_pd_tvs;
                    ws.resize(wc);
                    out_ws.clear();
                    refs.clear();
                    bis.clear();
                    iis.clear();
                    tvs.clear();
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                    auto& as_flat = scratch_pd_as;
                    auto& as_writes = scratch_pd_asw;
                    as_flat.clear();
                    as_writes.clear();
#endif
                    const uint8_t* bdata = cmd.blob_data();
                    const size_t bsz = cmd.blob_size();
                    std::memcpy(ws.data(), bdata, wc * sizeof(VkWriteDescriptorSet));
                    size_t off = wc * sizeof(VkWriteDescriptorSet);
                    for (uint32_t k = 0; k < wc; ++k) {
                        bool has_as_w = (ws[k].pNext == (const void*)(uintptr_t)1u);
                        ws[k].pNext = nullptr;
                        ws[k].dstSet = VK_NULL_HANDLE;
                        uint32_t dc = ws[k].descriptorCount;
                        bool has_i = (ws[k].pImageInfo != nullptr);
                        bool has_b = (ws[k].pBufferInfo != nullptr);
                        bool has_t = (ws[k].pTexelBufferView != nullptr);
                        ws[k].pImageInfo = nullptr; ws[k].pBufferInfo = nullptr; ws[k].pTexelBufferView = nullptr;
                        if (has_as_w && off + dc * sizeof(uint64_t) <= bsz) {
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                            const size_t aoff = as_flat.size();
                            as_flat.resize(aoff + dc);
                            for (uint32_t j = 0; j < dc; ++j) {
                                uint64_t r_as = 0;
                                std::memcpy(&r_as, bdata + off, 8); off += 8;
                                as_flat[aoff + j] = r_as ? lookup(asses, r_as) : VK_NULL_HANDLE;
                            }
                            if (has_as && dc > 0) {
                                const size_t aw_idx = as_writes.size();
                                as_writes.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR, nullptr, dc, nullptr});
                                // Encode aoff in pAccelerationStructures temporarily as integer offset? Better: fixup via refs!
                                // Store aoff in refs and aw_idx via two-step fixup:
                                (void)aw_idx;
                                refs.push_back({4u, aoff});
                                out_ws.push_back(ws[k]);
                            }
#else
                            off += dc * sizeof(uint64_t);
#endif
                        } else if (has_i && off + dc * sizeof(VkDescriptorImageInfo) <= bsz) {
                            const size_t ioff = iis.size();
                            iis.resize(ioff + dc);
                            std::memcpy(iis.data() + ioff, bdata + off, dc * sizeof(VkDescriptorImageInfo));
                            off += dc * sizeof(VkDescriptorImageInfo);
                            for (uint32_t j = 0; j < dc; ++j) {
                                auto& ii = iis[ioff + j];
                                uint64_t r_smp = (uint64_t)(uintptr_t)ii.sampler;
                                uint64_t r_iv  = (uint64_t)(uintptr_t)ii.imageView;
                                if (__builtin_expect(track_push_img && push_snap_id && ws[k].descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER, 0)) {
                                    tap_frame.ds_snaps[push_snap_id].get_or_add(ws[k].dstBinding).set((size_t)ws[k].dstArrayElement + j, r_iv);
                                }
                                VkSampler smp = r_smp ? lookup(samps, r_smp) : VK_NULL_HANDLE;
                                VkImageView iv = r_iv ? lookup(views, r_iv) : VK_NULL_HANDLE;
                                if (r_iv && !iv) stat_missing_handle++;
                                if (ws[k].descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER) {
                                    ii.sampler = smp ? smp : dummy_samp;
                                    ii.imageView = VK_NULL_HANDLE;
                                } else if (ws[k].descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
                                    ii.sampler = smp ? smp : dummy_samp;
                                    ii.imageView = iv ? iv : ((r_iv == 0 && has_null_desc) ? VK_NULL_HANDLE : dummy_view);
                                } else {
                                    ii.sampler = VK_NULL_HANDLE;
                                    ii.imageView = iv ? iv : ((r_iv == 0 && has_null_desc) ? VK_NULL_HANDLE : dummy_view);
                                }
                                if (ii.imageLayout == VK_IMAGE_LAYOUT_UNDEFINED) ii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                            }
                            if (dc > 0) {
                                refs.push_back({2u, ioff});
                                out_ws.push_back(ws[k]);
                            }
                        } else if (has_b && off + dc * sizeof(VkDescriptorBufferInfo) <= bsz) {
                            const size_t boff = bis.size();
                            bis.resize(boff + dc);
                            std::memcpy(bis.data() + boff, bdata + off, dc * sizeof(VkDescriptorBufferInfo));
                            off += dc * sizeof(VkDescriptorBufferInfo);
                            for (uint32_t j = 0; j < dc; ++j) {
                                auto& bi = bis[boff + j];
                                uint64_t r_b = (uint64_t)(uintptr_t)bi.buffer;
                                VkBuffer b = r_b ? lookup(bufs, r_b) : VK_NULL_HANDLE;
                                if (b) bi.buffer = b;
                                else if (r_b == 0 && has_null_desc) { bi.buffer = VK_NULL_HANDLE; bi.offset = 0; bi.range = VK_WHOLE_SIZE; }
                                else { if (r_b) stat_missing_handle++; bi.buffer = dummy_buf; bi.offset = 0; bi.range = 256; }
                            }
                            if (dc > 0) {
                                refs.push_back({1u, boff});
                                out_ws.push_back(ws[k]);
                            }
                        } else if (has_t && off + dc * sizeof(VkBufferView) <= bsz) {
                            const size_t toff = tvs.size();
                            tvs.resize(toff + dc);
                            std::memcpy(tvs.data() + toff, bdata + off, dc * sizeof(VkBufferView));
                            off += dc * sizeof(VkBufferView);
                            for (uint32_t j = 0; j < dc; ++j) {
                                uint64_t r_bv = (uint64_t)(uintptr_t)tvs[toff + j];
                                VkBufferView bv = r_bv ? lookup(bviews, r_bv) : VK_NULL_HANDLE;
                                if (r_bv && !bv) stat_missing_handle++;
                                tvs[toff + j] = bv ? bv : ((r_bv == 0 && has_null_desc) ? VK_NULL_HANDLE : dummy_bview);
                            }
                            if (dc > 0) {
                                refs.push_back({3u, toff});
                                out_ws.push_back(ws[k]);
                            }
                        }
                    }
                    // Fix up flat pointers after all vector appends (zero pointer invalidation)
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                    size_t aw_cursor = 0u;
#endif
                    for (size_t k = 0; k < out_ws.size(); ++k) {
                        const auto& rf = refs[k];
                        if (rf.kind == 1u) out_ws[k].pBufferInfo = bis.data() + rf.off;
                        else if (rf.kind == 2u) out_ws[k].pImageInfo = iis.data() + rf.off;
                        else if (rf.kind == 3u) out_ws[k].pTexelBufferView = tvs.data() + rf.off;
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                        else if (rf.kind == 4u) {
                            as_writes[aw_cursor].pAccelerationStructures = as_flat.data() + rf.off;
                            out_ws[k].pNext = &as_writes[aw_cursor];
                            aw_cursor++;
                        }
#endif
                    }
                    if (pl && !out_ws.empty()) CmdPushDescriptorSetKHR(cb, (VkPipelineBindPoint)cmd.u[0], pl, cmd.u[1], (uint32_t)out_ws.size(), out_ws.data());
                }
                break;
            }
            // v4.0 QueryPool Commands
            case SmSecCmd::RESET_QPOOL: {
                VkQueryPool qp = lookup(qpools, cmd.h[0]);
                if (qp && CmdResetQueryPool) {
                    CmdResetQueryPool(cb, qp, cmd.u[0], cmd.u[1]);
                    qpool_dirty.mark_clean(cmd.h[0], cmd.u[0], cmd.u[1]);
                    clear_snap_qpool_slots(cmd.h[0], cmd.u[0], cmd.u[1]);
                    if (__builtin_expect(snapshot_recording, 0)) clear_snap_qpool_deferred(cmd.h[0], cmd.u[0], cmd.u[1]);
                    stat_qpool_ops++;
                }
                break;
            }
            case SmSecCmd::BEGIN_Q: {
                VkQueryPool qp = lookup(qpools, cmd.h[0]);
                if (qp && CmdBeginQuery) {
                    if (!ctx.in_any_rp && CmdResetQueryPool && qpool_dirty.is_dirty(cmd.h[0], cmd.u[0])) {
                        CmdResetQueryPool(cb, qp, cmd.u[0], 1u);
                        qpool_dirty.mark_clean(cmd.h[0], cmd.u[0], 1u);
                    }
                    CmdBeginQuery(cb, qp, cmd.u[0], (VkQueryControlFlags)cmd.u[1]);
                    qpool_dirty.mark_dirty(cmd.h[0], cmd.u[0]);
                    clear_snap_qpool_slots(cmd.h[0], cmd.u[0], 1u);
                    if (__builtin_expect(snapshot_recording, 0)) clear_snap_qpool_deferred(cmd.h[0], cmd.u[0], 1u);
                    stat_qpool_ops++;
                }
                break;
            }
            case SmSecCmd::END_Q: {
                VkQueryPool qp = lookup(qpools, cmd.h[0]);
                if (qp && CmdEndQuery) { CmdEndQuery(cb, qp, cmd.u[0]); stat_qpool_ops++; }
                break;
            }
            case SmSecCmd::BEGIN_Q_IDX: {
                VkQueryPool qp = lookup(qpools, cmd.h[0]);
                if (qp && CmdBeginQueryIndexedEXT) {
                    if (!ctx.in_any_rp && CmdResetQueryPool && qpool_dirty.is_dirty(cmd.h[0], cmd.u[0])) {
                        CmdResetQueryPool(cb, qp, cmd.u[0], 1u);
                        qpool_dirty.mark_clean(cmd.h[0], cmd.u[0], 1u);
                    }
                    CmdBeginQueryIndexedEXT(cb, qp, cmd.u[0], (VkQueryControlFlags)cmd.u[1], cmd.u[2]);
                    qpool_dirty.mark_dirty(cmd.h[0], cmd.u[0]);
                    clear_snap_qpool_slots(cmd.h[0], cmd.u[0], 1u);
                    if (__builtin_expect(snapshot_recording, 0)) clear_snap_qpool_deferred(cmd.h[0], cmd.u[0], 1u);
                    stat_qpool_ops++;
                }
                break;
            }
            case SmSecCmd::END_Q_IDX: {
                VkQueryPool qp = lookup(qpools, cmd.h[0]);
                if (qp && CmdEndQueryIndexedEXT) { CmdEndQueryIndexedEXT(cb, qp, cmd.u[0], cmd.u[1]); stat_qpool_ops++; }
                break;
            }
            case SmSecCmd::COPY_QPOOL_RES: {
                VkQueryPool qp = lookup(qpools, cmd.h[0]);
                VkBuffer dst = lookup(bufs, cmd.h[1]);
                if (qp && dst && CmdCopyQueryPoolResults) {
                    auto sqit = __builtin_expect(!snap_qpool_avail.empty(), 0)
                                    ? snap_qpool_avail.find(cmd.h[0])
                                    : snap_qpool_avail.end();
                    if (__builtin_expect(sqit == snap_qpool_avail.end(), 1)) {
                        CmdCopyQueryPoolResults(cb, qp, cmd.u[0], cmd.u[1], dst, cmd.off[0], cmd.off[1], (VkQueryResultFlags)cmd.u[2]);
                    } else {
                        const uint32_t fq = cmd.u[0], qc = cmd.u[1];
                        const VkDeviceSize base_off = cmd.off[0], stride = cmd.off[1];
                        const VkQueryResultFlags qfl = (VkQueryResultFlags)cmd.u[2];
                        const auto& sp = sqit->second;
                        bool wrote_any_snap = false;
                        std::vector<uint8_t> tmp;
                        uint32_t i = 0u;
                        while (i < qc) {
                            const uint32_t q = fq + i;
                            auto sit = sp.slot_to_idx.find(q);
                            if (sit != sp.slot_to_idx.end()) {
                                tmp.clear();
                                snap_format_query_result(
                                    sp.values.data() + static_cast<size_t>(sit->second) * sp.vals_per_slot,
                                    sp.vals_per_slot, qfl, tmp);
                                if (!tmp.empty() && CmdUpdateBuffer) {
                                    const size_t elem_sz = tmp.size();
                                    uint32_t run = 1u;
                                    if (stride == elem_sz) {
                                        while (i + run < qc && tmp.size() + elem_sz <= 65536u) {
                                            auto nsit = sp.slot_to_idx.find(fq + i + run);
                                            if (nsit == sp.slot_to_idx.end()) break;
                                            snap_format_query_result(
                                                sp.values.data() + static_cast<size_t>(nsit->second) * sp.vals_per_slot,
                                                sp.vals_per_slot, qfl, tmp);
                                            run++;
                                        }
                                    }
                                    CmdUpdateBuffer(cb, dst, base_off + static_cast<VkDeviceSize>(i) * stride,
                                                    static_cast<VkDeviceSize>(tmp.size()), tmp.data());
                                    wrote_any_snap = true;
                                    i += run;
                                } else {
                                    i++;
                                }
                            } else {
                                uint32_t run = 1u;
                                while (i + run < qc && sp.slot_to_idx.find(fq + i + run) == sp.slot_to_idx.end()) run++;
                                CmdCopyQueryPoolResults(cb, qp, fq + i, run, dst,
                                                        base_off + static_cast<VkDeviceSize>(i) * stride, stride, qfl);
                                i += run;
                            }
                        }
                        if (wrote_any_snap) {
                            if (has_sync2 && CmdPipelineBarrier2) {
                                VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
                                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                    VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT};
                                VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1u, &mb, 0, nullptr, 0, nullptr};
                                CmdPipelineBarrier2(cb, &di);
                            } else if (CmdPipelineBarrier) {
                                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
                                CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                   0, 1u, &mb, 0, nullptr, 0, nullptr);
                            }
                        }
                    }
                    stat_qpool_ops++;
                }
                break;
            }
            case SmSecCmd::WRITE_TS: {
                VkQueryPool qp = lookup(qpools, cmd.h[0]);
                if (qp && CmdWriteTimestamp) {
                    if (!ctx.in_any_rp && CmdResetQueryPool && qpool_dirty.is_dirty(cmd.h[0], cmd.u[1])) {
                        CmdResetQueryPool(cb, qp, cmd.u[1], 1u);
                        qpool_dirty.mark_clean(cmd.h[0], cmd.u[1], 1u);
                    }
                    CmdWriteTimestamp(cb, (VkPipelineStageFlagBits)cmd.u[0], qp, cmd.u[1]);
                    qpool_dirty.mark_dirty(cmd.h[0], cmd.u[1]);
                    clear_snap_qpool_slots(cmd.h[0], cmd.u[1], 1u);
                    if (__builtin_expect(snapshot_recording, 0)) clear_snap_qpool_deferred(cmd.h[0], cmd.u[1], 1u);
                    stat_qpool_ops++;
                }
                break;
            }
            case SmSecCmd::WRITE_TS2: {
                VkQueryPool qp = lookup(qpools, cmd.h[0]);
                if (qp) {
                    if (!ctx.in_any_rp && CmdResetQueryPool && qpool_dirty.is_dirty(cmd.h[0], cmd.u[0])) {
                        CmdResetQueryPool(cb, qp, cmd.u[0], 1u);
                        qpool_dirty.mark_clean(cmd.h[0], cmd.u[0], 1u);
                    }
                    if (CmdWriteTimestamp2 && has_sync2) { CmdWriteTimestamp2(cb, (VkPipelineStageFlags2)cmd.off[0], qp, cmd.u[0]); stat_qpool_ops++; }
                    else if (CmdWriteTimestamp) { CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qp, cmd.u[0]); stat_qpool_ops++; }
                    qpool_dirty.mark_dirty(cmd.h[0], cmd.u[0]);
                    clear_snap_qpool_slots(cmd.h[0], cmd.u[0], 1u);
                    if (__builtin_expect(snapshot_recording, 0)) clear_snap_qpool_deferred(cmd.h[0], cmd.u[0], 1u);
                }
                break;
            }
            // v4.0 Ray Tracing (AS + TraceRays) & Micromap Commands
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
            case SmSecCmd::BUILD_AS:
            case SmSecCmd::BUILD_AS_IND: {
                if (has_as && CmdBuildAccelerationStructuresKHR && !cmd.blob_empty()) {
                    auto reloc_bda = [&](uint64_t a) -> uint64_t {
                        return bda_reloc.translate_addr(a);
                    };
                    Cursor bc{cmd.blob_data(), cmd.blob_size(), 0, true};
                    uint32_t icnt = cmd.u[0];
                    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> b_infos;
                    std::vector<std::vector<VkAccelerationStructureGeometryKHR>> b_geoms(icnt);
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
                    std::vector<std::vector<VkAccelerationStructureTrianglesOpacityMicromapEXT>> b_omms(icnt);
#endif
                    std::vector<std::vector<VkAccelerationStructureBuildRangeInfoKHR>> b_ranges(icnt);
                    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> p_ranges;
                    std::vector<VkDeviceAddress> ind_addrs;
                    std::vector<uint32_t> ind_strides;
                    std::vector<std::vector<uint32_t>> max_prims(icnt);
                    std::vector<const uint32_t*> p_max_prims;
                    b_infos.reserve(icnt);
                    VkDeviceSize max_scratch_need = 0;
                    for (uint32_t i = 0; i < icnt && bc.ok; ++i) {
                        VkAccelerationStructureBuildGeometryInfoKHR bi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
                        bi.type = (VkAccelerationStructureTypeKHR)bc.u32();
                        bi.flags = (VkBuildAccelerationStructureFlagsKHR)bc.u32();
                        bi.mode = (VkBuildAccelerationStructureModeKHR)bc.u32();
                        uint64_t r_src = bc.u64(), r_dst = bc.u64(), r_scr = bc.u64();
                        bi.srcAccelerationStructure = r_src ? lookup(asses, r_src) : VK_NULL_HANDLE;
                        bi.dstAccelerationStructure = r_dst ? lookup(asses, r_dst) : VK_NULL_HANDLE;
                        if (__builtin_expect(snapshot_recording && r_dst != 0ull && bi.dstAccelerationStructure != VK_NULL_HANDLE, 0)) {
                            snap_as_built_ids.insert(r_dst);
                            snap_as_build_seq[r_dst] = ++snap_as_build_seq_cur;
                        }
                        bi.scratchData.deviceAddress = reloc_bda(r_scr);
                        uint32_t gc = bc.u32();
                        b_geoms[i].resize(gc);
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
                        b_omms[i].resize(gc);
#endif
                        for (uint32_t g = 0; g < gc && bc.ok; ++g) {
                            auto& gm = b_geoms[i][g];
                            gm = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
                            gm.geometryType = (VkGeometryTypeKHR)bc.u32();
                            gm.flags = (VkGeometryFlagsKHR)bc.u32();
                            if (gm.geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
                                auto& t = gm.geometry.triangles;
                                t.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                                t.vertexFormat = (VkFormat)bc.u32();
                                t.vertexData.deviceAddress = reloc_bda(bc.u64());
                                t.vertexStride = bc.u64();
                                t.maxVertex = bc.u32();
                                t.indexType = (VkIndexType)bc.u32();
                                t.indexData.deviceAddress = reloc_bda(bc.u64());
                                t.transformData.deviceAddress = reloc_bda(bc.u64());
                                uint8_t has_omm_g = bc.u8();
                                if (has_omm_g) {
                                    uint64_t mm_id = bc.u64();
                                    uint32_t it = bc.u32();
                                    uint64_t ib_a = reloc_bda(bc.u64());
                                    uint64_t ib_s = bc.u64();
                                    uint32_t bt = bc.u32();
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
                                    if (has_omm) {
                                        auto& o = b_omms[i][g];
                                        o = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT};
                                        o.micromap = mm_id ? lookup(micromaps, mm_id) : VK_NULL_HANDLE;
                                        o.indexType = (VkIndexType)it;
                                        o.indexBuffer.deviceAddress = ib_a;
                                        o.indexStride = ib_s;
                                        o.baseTriangle = bt;
                                        t.pNext = &o;
                                    }
#else
                                    (void)mm_id; (void)it; (void)ib_a; (void)ib_s; (void)bt;
#endif
                                }
                            } else if (gm.geometryType == VK_GEOMETRY_TYPE_AABBS_KHR) {
                                auto& a = gm.geometry.aabbs;
                                a.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
                                a.data.deviceAddress = reloc_bda(bc.u64());
                                a.stride = bc.u64();
                            } else if (gm.geometryType == VK_GEOMETRY_TYPE_INSTANCES_KHR) {
                                auto& in = gm.geometry.instances;
                                in.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
                                in.arrayOfPointers = bc.u32() ? VK_TRUE : VK_FALSE;
                                in.data.deviceAddress = reloc_bda(bc.u64());
                            }
                        }
                        bi.geometryCount = gc;
                        bi.pGeometries = gc ? b_geoms[i].data() : nullptr;
                        if (cmd.type == SmSecCmd::BUILD_AS) {
                            b_ranges[i].resize(gc);
                            if (gc) {
                                const uint8_t* rp = bc.bytes(gc * sizeof(VkAccelerationStructureBuildRangeInfoKHR));
                                if (rp) std::memcpy(b_ranges[i].data(), rp, gc * sizeof(VkAccelerationStructureBuildRangeInfoKHR));
                            }
                            if (bi.dstAccelerationStructure) {
                                if (GetAccelerationStructureBuildSizesKHR && gc > 0) {
                                    std::vector<uint32_t> pc(gc);
                                    for (uint32_t g = 0; g < gc; ++g) pc[g] = b_ranges[i][g].primitiveCount;
                                    VkAccelerationStructureBuildSizesInfoKHR si{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
                                    GetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bi, pc.data(), &si);
                                    VkDeviceSize need = (bi.mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR) ? si.updateScratchSize : si.buildScratchSize;
                                    if (need > max_scratch_need) max_scratch_need = need;
                                }
                                b_infos.push_back(bi);
                                p_ranges.push_back(b_ranges[i].data());
                            }
                        } else {
                            uint64_t ia = reloc_bda(bc.u64());
                            uint32_t is = bc.u32();
                            max_prims[i].resize(gc);
                            if (gc) {
                                const uint8_t* mp = bc.bytes(gc * sizeof(uint32_t));
                                if (mp) std::memcpy(max_prims[i].data(), mp, gc * sizeof(uint32_t));
                            }
                            if (bi.dstAccelerationStructure) {
                                if (GetAccelerationStructureBuildSizesKHR && gc > 0) {
                                    VkAccelerationStructureBuildSizesInfoKHR si{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
                                    GetAccelerationStructureBuildSizesKHR(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bi, max_prims[i].data(), &si);
                                    VkDeviceSize need = (bi.mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR) ? si.updateScratchSize : si.buildScratchSize;
                                    if (need > max_scratch_need) max_scratch_need = need;
                                }
                                b_infos.push_back(bi);
                                ind_addrs.push_back(ia);
                                ind_strides.push_back(is);
                                p_max_prims.push_back(max_prims[i].data());
                            }
                        }
                    }
                    if (!b_infos.empty()) {
                        // On software RT (has_as_cr == false), substitute target-sized scratch buffer so cross-ICD builds never OOB!
                        if (!has_as_cr && max_scratch_need > 0) {
                            if (rt_scratch_bda == 0 || max_scratch_need > rt_scratch_cap)
                                ensure_rt_scratch(max_scratch_need);
                            if (rt_scratch_bda != 0 && max_scratch_need <= rt_scratch_cap) {
                                for (auto& bi : b_infos) bi.scratchData.deviceAddress = rt_scratch_bda;
                            }
                        }
                        if (cmd.type == SmSecCmd::BUILD_AS) {
                            CmdBuildAccelerationStructuresKHR(cb, (uint32_t)b_infos.size(), b_infos.data(), p_ranges.data());
                        } else if (CmdBuildAccelerationStructuresIndirectKHR) {
                            CmdBuildAccelerationStructuresIndirectKHR(cb, (uint32_t)b_infos.size(), b_infos.data(),
                                                                      ind_addrs.data(), ind_strides.data(), p_max_prims.data());
                        }
                        stat_as_built += b_infos.size();
                    }
                }
                break;
            }
            case SmSecCmd::COPY_AS: {
                if (has_as && CmdCopyAccelerationStructureKHR) {
                    VkAccelerationStructureKHR s = lookup(asses, cmd.h[0]), d = lookup(asses, cmd.h[1]);
                    if (s && d) {
                        VkCopyAccelerationStructureInfoKHR ci{VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR, nullptr, s, d, (VkCopyAccelerationStructureModeKHR)cmd.u[0]};
                        CmdCopyAccelerationStructureKHR(cb, &ci);
                        if (__builtin_expect(snapshot_recording && cmd.h[1] != 0ull, 0)) {
                            snap_as_built_ids.insert(cmd.h[1]);
                            snap_as_build_seq[cmd.h[1]] = ++snap_as_build_seq_cur;
                        }
                    }
                }
                break;
            }
            case SmSecCmd::WRITE_AS_PROPS: {
                if (has_as && CmdWriteAccelerationStructuresPropertiesKHR && cmd.u[0] > 0 && cmd.blob_size() >= cmd.u[0] * 8u) {
                    VkQueryPool qp = lookup(qpools, cmd.h[0]);
                    const uint64_t* ids = reinterpret_cast<const uint64_t*>(cmd.blob_data());
                    std::vector<VkAccelerationStructureKHR> live_as;
                    for (uint32_t i = 0; i < cmd.u[0]; ++i) {
                        VkAccelerationStructureKHR a = lookup(asses, ids[i]);
                        if (a) live_as.push_back(a);
                    }
                    if (qp && !live_as.empty()) {
                        const uint32_t qcnt = static_cast<uint32_t>(live_as.size());
                        if (!ctx.in_any_rp && CmdResetQueryPool) {
                            bool any_d = false;
                            for (uint32_t qi = 0; qi < qcnt; ++qi) {
                                if (qpool_dirty.is_dirty(cmd.h[0], cmd.u[2] + qi)) { any_d = true; break; }
                            }
                            if (any_d) {
                                CmdResetQueryPool(cb, qp, cmd.u[2], qcnt);
                                qpool_dirty.mark_clean(cmd.h[0], cmd.u[2], qcnt);
                            }
                        }
                        CmdWriteAccelerationStructuresPropertiesKHR(cb, qcnt, live_as.data(),
                                                                    (VkQueryType)cmd.u[1], qp, cmd.u[2]);
                        for (uint32_t qi = 0; qi < qcnt; ++qi) qpool_dirty.mark_dirty(cmd.h[0], cmd.u[2] + qi);
                        clear_snap_qpool_slots(cmd.h[0], cmd.u[2], qcnt);
                        if (__builtin_expect(snapshot_recording, 0)) clear_snap_qpool_deferred(cmd.h[0], cmd.u[2], qcnt);
                    }
                }
                break;
            }
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
            case SmSecCmd::TRACE_RAYS: {
                if (!ctx.has_rt_pipe_bound) {
                    static uint32_t s_unb_rt_warn = 0u;
                    if (s_unb_rt_warn++ < 4u) {
                        std::fprintf(stderr, "[replay] WARN: skipping TRACE_RAYS with no bound RT pipeline\n");
                    }
                    break;
                }
                if (has_rt_pipe && CmdTraceRaysKHR && cmd.blob_size() >= 4 * sizeof(VkStridedDeviceAddressRegionKHR)) {
                    VkStridedDeviceAddressRegionKHR regs[4];
                    std::memcpy(regs, cmd.blob_data(), sizeof(regs));
                    if (!bda_reloc.empty()) {
                        for (int r = 0; r < 4; ++r) {
                            regs[r].deviceAddress = bda_reloc.translate_addr(regs[r].deviceAddress);
                        }
                    }
                    CmdTraceRaysKHR(cb, &regs[0], &regs[1], &regs[2], &regs[3], cmd.u[0], cmd.u[1], cmd.u[2]);
                    stat_trace_rays++;
                }
                break;
            }
            case SmSecCmd::TRACE_RAYS_IND: {
                if (!ctx.has_rt_pipe_bound) {
                    static uint32_t s_unb_rt_ind_warn = 0u;
                    if (s_unb_rt_ind_warn++ < 4u) {
                        std::fprintf(stderr, "[replay] WARN: skipping TRACE_RAYS_IND with no bound RT pipeline\n");
                    }
                    break;
                }
                if (has_rt_pipe && CmdTraceRaysIndirectKHR && cmd.blob_size() >= 4 * sizeof(VkStridedDeviceAddressRegionKHR)) {
                    VkStridedDeviceAddressRegionKHR regs[4];
                    std::memcpy(regs, cmd.blob_data(), sizeof(regs));
                    uint64_t ia = cmd.off[0];
                    if (!bda_reloc.empty()) {
                        for (int r = 0; r < 4; ++r) {
                            regs[r].deviceAddress = bda_reloc.translate_addr(regs[r].deviceAddress);
                        }
                        ia = bda_reloc.translate_addr(ia);
                    }
                    CmdTraceRaysIndirectKHR(cb, &regs[0], &regs[1], &regs[2], &regs[3], ia);
                    stat_trace_rays++;
                }
                break;
            }
#ifdef VK_KHR_RAY_TRACING_MAINTENANCE_1_EXTENSION_NAME
            case SmSecCmd::TRACE_RAYS_IND2: {
                if (!ctx.has_rt_pipe_bound) {
                    static uint32_t s_unb_rt_ind2_warn = 0u;
                    if (s_unb_rt_ind2_warn++ < 4u) {
                        std::fprintf(stderr, "[replay] WARN: skipping TRACE_RAYS_IND2 with no bound RT pipeline\n");
                    }
                    break;
                }
                if (has_rt_pipe && has_rt_trace_ind2 && CmdTraceRaysIndirect2KHR) {
                    uint64_t ia = bda_reloc.translate_addr(cmd.off[0]);
                    CmdTraceRaysIndirect2KHR(cb, ia);
                    stat_trace_rays++;
                }
                break;
            }
#endif
            case SmSecCmd::SET_RT_STACK_SIZE:
                if (ctx.has_rt_pipe_bound && has_rt_pipe && CmdSetRayTracingPipelineStackSizeKHR) {
                    CmdSetRayTracingPipelineStackSizeKHR(cb, cmd.u[0]);
                }
                break;
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
            case SmSecCmd::BUILD_MICROMAP: {
                if (has_omm && CmdBuildMicromapsEXT && !cmd.blob_empty()) {
                    auto reloc_bda = [&](uint64_t a) -> uint64_t {
                        return bda_reloc.translate_addr(a);
                    };
                    Cursor mc{cmd.blob_data(), cmd.blob_size(), 0, true};
                    uint32_t icnt = cmd.u[0];
                    std::vector<VkMicromapBuildInfoEXT> infos;
                    std::vector<std::vector<VkMicromapUsageEXT>> usages(icnt);
                    for (uint32_t i = 0; i < icnt && mc.ok; ++i) {
                        VkMicromapBuildInfoEXT m{VK_STRUCTURE_TYPE_MICROMAP_BUILD_INFO_EXT};
                        m.type = (VkMicromapTypeEXT)mc.u32();
                        m.flags = (VkBuildMicromapFlagsEXT)mc.u32();
                        m.mode = (VkBuildMicromapModeEXT)mc.u32();
                        m.dstMicromap = lookup(micromaps, mc.u64());
                        uint32_t uc = mc.u32();
                        usages[i].resize(uc);
                        if (uc) {
                            const uint8_t* up = mc.bytes(uc * sizeof(VkMicromapUsageEXT));
                            if (up) std::memcpy(usages[i].data(), up, uc * sizeof(VkMicromapUsageEXT));
                        }
                        m.usageCountsCount = uc;
                        m.pUsageCounts = uc ? usages[i].data() : nullptr;
                        m.data.deviceAddress = reloc_bda(mc.u64());
                        m.scratchData.deviceAddress = reloc_bda(mc.u64());
                        m.triangleArray.deviceAddress = reloc_bda(mc.u64());
                        m.triangleArrayStride = mc.u64();
                        if (m.dstMicromap) infos.push_back(m);
                    }
                    if (!infos.empty()) CmdBuildMicromapsEXT(cb, (uint32_t)infos.size(), infos.data());
                }
                break;
            }
#endif
        default: return false;
    }
    return true;
}

} // namespace smrast::replay
