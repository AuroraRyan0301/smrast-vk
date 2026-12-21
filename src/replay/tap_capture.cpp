// Part of libsmrast_replay (tap_capture: image copy recording, RP end hooks, async epoch/staging harvest)
#include "smrast/replay/replay_engine.h"

namespace smrast::replay {

void VkReplayEngine::tap_record_img_copies(VkCommandBuffer cb, const TapImgCopyReq* reqs, size_t count) {
    if (!reqs || count == 0u) return;
    constexpr size_t kMaxBatch = SM_REPLAY_TAP_MAX_MRT + 2u;
    struct Prepared {
        TapImgCopyReq req;
        VkImage im = VK_NULL_HANDLE;
        uint32_t base_mip = 0u, base_layer = 0u;
        uint32_t w = 0u, h = 0u, bpp = 4u;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        uint64_t bytes = 0ull, off = 0ull;
        VkImageAspectFlags bar_asp = 0u, cpy_asp = 0u;
        VkImageLayout eff_lay = VK_IMAGE_LAYOUT_UNDEFINED;
        size_t reuse_idx = SIZE_MAX;
        bool reuse_buf = false;
        bool use_dev = false;
    };
    Prepared items[kMaxBatch];
    size_t n = 0u;
    bool any_waw = false;
    for (size_t ri = 0u; ri < count && n < kMaxBatch; ++ri) {
        const TapImgCopyReq& r = reqs[ri];
        if (!r.view_id) continue;
        auto vit = view_metas.find(r.view_id);
        if (vit == view_metas.end()) continue;
        const ViewMeta& vm = vit->second;
        VkImage im = lookup(imgs, vm.img_id);
        auto imit = img_metas.find(vm.img_id);
        if (!im || imit == img_metas.end() || !imit->second.can_xfer_src || imit->second.samples > 1u) continue;
        const uint32_t w = std::max(1u, imit->second.w >> vm.base_mip);
        const uint32_t h = std::max(1u, imit->second.h >> vm.base_mip);
        const VkFormat fmt = (vm.fmt != VK_FORMAT_UNDEFINED) ? vm.fmt : imit->second.fmt;
        const uint32_t bpp = sm_replay_tap_format_bpp((uint32_t)fmt, r.is_depth);
        const uint64_t bytes = (uint64_t)w * (uint64_t)h * (uint64_t)bpp;
        size_t reuse_idx = SIZE_MAX;
        bool reuse_buf = false;
        uint64_t off = (tap_frame.staging_cursor + 255ull) & ~255ull;
        if (r.overwrite_gbuf_slot) {
            auto sit = tap_frame.gbuf_copy_slot.find(r.att_idx);
            if (sit != tap_frame.gbuf_copy_slot.end() && sit->second < tap_frame.copies.size()) {
                reuse_idx = sit->second;
                const auto& prev = tap_frame.copies[reuse_idx];
                if (prev.bytes >= bytes && prev.w == w && prev.h == h) {
                    reuse_buf = true;
                    off = prev.staging_off;
                }
            }
        }
        bool use_dev = false;
        if (reuse_buf) {
            any_waw = true;
            tap_frame.overwrite_count++;
            tap_frame.overwrite_bytes += bytes;
            use_dev = tap_frame.copies[reuse_idx].in_dev_scratch;
            if (use_dev && tap_dev_scratch[tap_dev_scratch_idx & 1u].buf == VK_NULL_HANDLE) continue;
        } else {
            if (r.overwrite_gbuf_slot && tap_dev_scratch_active && ensure_tap_dev_scratch(off + bytes)) {
                use_dev = true;
            } else {
                if (!ensure_tap_staging(off + bytes) || off + bytes > tap_staging_cap) continue;
            }
            tap_frame.staging_cursor = off + bytes;
        }
        if (use_dev) tap_frame.has_dev_scratch_copies = true;
        Prepared& p = items[n++];
        p.req = r; p.im = im; p.base_mip = vm.base_mip; p.base_layer = vm.base_layer;
        p.w = w; p.h = h; p.bpp = bpp; p.fmt = fmt; p.bytes = bytes; p.off = off;
        p.bar_asp = tap_full_aspect(fmt, r.is_depth);
        p.cpy_asp = r.is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        p.eff_lay = (r.cur_lay != VK_IMAGE_LAYOUT_UNDEFINED) ? r.cur_lay
            : (r.is_depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        p.reuse_idx = reuse_idx; p.reuse_buf = reuse_buf; p.use_dev = use_dev;
    }
    if (n == 0u) return;

    auto layout_stages = [](VkImageLayout lay, bool is_depth, bool is_pre) -> VkPipelineStageFlags {
        if (lay == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
            return VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        }
        if (lay == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL ||
            lay == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL ||
            lay == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL ||
            lay == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL ||
            lay == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL ||
            lay == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL) {
            return (is_pre ? VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                           : (VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT)) |
                   VK_PIPELINE_STAGE_TRANSFER_BIT;
        }
        if (lay == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL || lay == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            return VK_PIPELINE_STAGE_TRANSFER_BIT;
        }
        (void)is_depth;
        return VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    };

    VkImageMemoryBarrier pre[kMaxBatch]{};
    VkImageMemoryBarrier post[kMaxBatch]{};
    uint32_t nb = 0u;
    VkPipelineStageFlags pre_src = 0u, post_dst = 0u;
    for (size_t i = 0u; i < n; ++i) {
        const Prepared& p = items[i];
        if (p.eff_lay == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) continue;
        bool dup = false;
        for (uint32_t j = 0u; j < nb; ++j) {
            if (pre[j].image == p.im &&
                pre[j].subresourceRange.baseMipLevel == p.base_mip &&
                pre[j].subresourceRange.baseArrayLayer == p.base_layer) {
                dup = true; break;
            }
        }
        if (dup) continue;
        pre[nb] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            p.eff_lay, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, p.im,
            {p.bar_asp, p.base_mip, 1u, p.base_layer, 1u}};
        post[nb] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, p.eff_lay,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, p.im,
            {p.bar_asp, p.base_mip, 1u, p.base_layer, 1u}};
        pre_src |= layout_stages(p.eff_lay, p.req.is_depth, true);
        post_dst |= layout_stages(p.eff_lay, p.req.is_depth, false);
        nb++;
    }
    if (nb > 0u || any_waw) {
        VkMemoryBarrier waw{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
        if (any_waw) pre_src |= VK_PIPELINE_STAGE_TRANSFER_BIT;
        CmdPipelineBarrier(cb, pre_src, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           0, any_waw ? 1u : 0u, any_waw ? &waw : nullptr, 0, nullptr, nb, nb ? pre : nullptr);
    }
    for (size_t i = 0u; i < n; ++i) {
        const Prepared& p = items[i];
        VkBufferImageCopy reg{};
        reg.bufferOffset = p.off;
        reg.imageSubresource = {p.cpy_asp, p.base_mip, p.base_layer, 1u};
        reg.imageExtent = {p.w, p.h, 1u};
        VkBuffer dst_buf = p.use_dev ? tap_dev_scratch[tap_dev_scratch_idx & 1u].buf : tap_staging_buf;
        CmdCopyImageToBuffer(cb, p.im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_buf, 1, &reg);
    }
    if (nb > 0u) {
        CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, post_dst,
                           0, 0, nullptr, 0, nullptr, nb, post);
    }
    for (size_t i = 0u; i < n; ++i) {
        const Prepared& p = items[i];
        TapCopyRec cr{};
        cr.rp_idx = p.req.rp_idx;
        cr.att_idx = p.req.att_idx;
        cr.tag = p.req.tag;
        cr.w = p.w; cr.h = p.h;
        cr.fmt = p.fmt; cr.bpp = p.bpp;
        cr.staging_off = p.off; cr.bytes = p.bytes;
        cr.in_dev_scratch = p.use_dev;
        if (p.reuse_idx != SIZE_MAX) {
            tap_frame.copies[p.reuse_idx] = std::move(cr);
            if (p.req.is_depth) tap_frame.id_depth_copy_idx = p.reuse_idx;
        } else {
            const size_t new_idx = tap_frame.copies.size();
            if (p.req.is_depth) tap_frame.id_depth_copy_idx = new_idx;
            if (p.req.overwrite_gbuf_slot) tap_frame.gbuf_copy_slot[p.req.att_idx] = new_idx;
            tap_frame.copies.push_back(std::move(cr));
        }
    }
}

void VkReplayEngine::tap_record_img_copy(VkCommandBuffer cb, uint32_t rp_idx, uint32_t att_idx, const char* tag, uint64_t view_id, VkImageLayout cur_lay, bool is_depth, bool overwrite_gbuf_slot) {
    TapImgCopyReq r{rp_idx, att_idx, tag, view_id, cur_lay, is_depth, overwrite_gbuf_slot};
    tap_record_img_copies(cb, &r, 1u);
}

void VkReplayEngine::tap_flush_deferred_gbuf_mask(VkCommandBuffer cb, uint32_t mask, bool pause_cr, const VkConditionalRenderingBeginInfoEXT* cr) {
    if (tap_frame.deferred_gbuf_cnt == 0u || mask == 0u) return;
    TapImgCopyReq reqs[SM_REPLAY_TAP_MAX_MRT + 1u];
    std::string tags[SM_REPLAY_TAP_MAX_MRT + 1u];
    size_t n = 0u;
    for (uint32_t i = 0u; i <= SM_REPLAY_TAP_MAX_MRT; ++i) {
        if ((mask & (1u << i)) == 0u) continue;
        auto& dg = tap_frame.deferred_gbuf[i];
        if (!dg.active) continue;
        tags[n] = dg.tag;
        reqs[n] = dg.req;
        auto vit = view_metas.find(dg.req.view_id);
        if (vit != view_metas.end()) {
            VkImage im = lookup(imgs, vit->second.img_id);
            if (im) reqs[n].cur_lay = get_img_layout_subres(im, vit->second.base_mip, vit->second.base_layer, dg.req.cur_lay);
        }
        reqs[n].tag = tags[n].c_str();
        dg.active = false;
        dg.img_id = 0ull;
        tap_frame.deferred_gbuf_cnt--;
        n++;
    }
    if (n == 0u) return;
    if (pause_cr && cr && CmdEndConditionalRenderingEXT) CmdEndConditionalRenderingEXT(cb);
    tap_record_img_copies(cb, reqs, n);
    if (pause_cr && cr && CmdBeginConditionalRenderingEXT) CmdBeginConditionalRenderingEXT(cb, cr);
}

void VkReplayEngine::tap_flush_deferred_gbuf_img(VkCommandBuffer cb, uint64_t img_id, bool pause_cr, const VkConditionalRenderingBeginInfoEXT* cr) {
    if (tap_frame.deferred_gbuf_cnt == 0u || img_id == 0ull) return;
    uint32_t mask = 0u;
    for (uint32_t i = 0u; i <= SM_REPLAY_TAP_MAX_MRT; ++i) {
        if (tap_frame.deferred_gbuf[i].active && tap_frame.deferred_gbuf[i].img_id == img_id) mask |= (1u << i);
    }
    if (mask) tap_flush_deferred_gbuf_mask(cb, mask, pause_cr, cr);
}

void VkReplayEngine::flush_pending_ind_ib_for_buf(uint64_t buf_id) {
    if (pending_ind_ib_epochs == 0u || buf_id == 0ull) return;
    for (uint32_t s = 0u; s < active_tap_rb_slots; ++s) {
        auto& ep = pending_tap_epochs[s];
        if (ep.pending && !ep.pending_ind_ib_bufs.empty() && ep.pending_ind_ib_bufs.count(buf_id) != 0u) {
            auto bsi = buf_sizes.find(buf_id);
            if (bsi != buf_sizes.end() && bsi->second > 0ull && bsi->second <= (16ull << 20)) tap_dyn_ind_ib_bufs.insert(buf_id);
            (void)harvest_pending_tap_epoch(s, /*async_offload=*/true, /*allow_defer=*/false);
        }
    }
}

void VkReplayEngine::flush_pending_ind_ib_for_mem(uint64_t mem_id) {
    if (pending_ind_ib_epochs == 0u || mem_id == 0ull) return;
    for (uint32_t s = 0u; s < active_tap_rb_slots; ++s) {
        auto& ep = pending_tap_epochs[s];
        if (ep.pending && !ep.pending_ind_ib_mems.empty() && ep.pending_ind_ib_mems.count(mem_id) != 0u) {
            for (uint64_t bid : ep.pending_ind_ib_bufs) {
                if (res_versions.buf_mem_id(bid) == mem_id) {
                    auto bsi = buf_sizes.find(bid);
                    if (bsi != buf_sizes.end() && bsi->second > 0ull && bsi->second <= (16ull << 20)) tap_dyn_ind_ib_bufs.insert(bid);
                }
            }
            (void)harvest_pending_tap_epoch(s, /*async_offload=*/true, /*allow_defer=*/false);
        }
    }
}

void VkReplayEngine::tap_snapshot_ds_before_mutate(uint64_t dsid) {
    if (!tap_cfg.asset_mrt_enabled || !tap_frame.active || dsid == 0ull) return;
    auto rit = tap_frame.ds_ref_draws.find(dsid);
    if (rit == tap_frame.ds_ref_draws.end() || rit->second.empty()) return;
    const uint64_t snap_id = 0x8000000000000000ull | (++tap_frame.ds_snap_seq);
    if (const CowDsBindings* dit = ds_img_views.find(dsid)) tap_frame.ds_snaps[snap_id] = *dit;
    for (const auto& pr : rit->second) {
        if (pr.first < tap_frame.draws.size() && pr.second < 4u) {
            tap_frame.draws[pr.first].bound_ds[pr.second] = snap_id;
        }
    }
    tap_frame.ds_ref_draws.erase(rit);
}

void VkReplayEngine::tap_copy_depth_for_id(VkCommandBuffer cb, uint32_t rp_idx, uint32_t draw_count, uint32_t color_count, bool is_dynamic, uint64_t dep_view_id, VkImageLayout dep_lay, bool update_primary_meta, uint64_t col0_img_id) {
    if (!dep_view_id || !CmdCopyImage) return;
    auto vit = view_metas.find(dep_view_id);
    if (vit == view_metas.end()) return;
    const ViewMeta& vm = vit->second;
    VkImage src_im = lookup(imgs, vm.img_id);
    auto imit = img_metas.find(vm.img_id);
    if (!src_im || imit == img_metas.end() || !imit->second.can_xfer_src || imit->second.samples > 1u) return;
    uint32_t w = std::max(1u, imit->second.w >> vm.base_mip);
    uint32_t h = std::max(1u, imit->second.h >> vm.base_mip);
    VkFormat fmt = imit->second.fmt;
    const bool need_legacy = !is_dynamic;

    TapIdDepthSnap snap{};
    if (update_primary_meta) {
        if (!ensure_tap_id_targets(w, h, fmt, need_legacy)) return;
        snap = TapIdDepthSnap{tap_id_depth_img, tap_id_depth_view, tap_id_rp, tap_id_fb, fmt, w, h};
    } else {
        if (!tap_id_img || !tap_id_view || tap_id_w != w || tap_id_h != h) {
            if (tap_frame.id_target_w != 0u && (tap_frame.id_target_w != w || tap_frame.id_target_h != h)) return;
            if (!ensure_tap_id_targets(w, h, fmt, need_legacy)) return;
        }
        auto existing = tap_frame.id_depth_snaps.find(vm.img_id);
        if (existing != tap_frame.id_depth_snaps.end() &&
            existing->second.w == w && existing->second.h == h && existing->second.fmt == fmt &&
            (!need_legacy || (existing->second.legacy_rp && existing->second.legacy_fb))) {
            snap = existing->second;
        } else if (vm.img_id == tap_frame.id_target_dep_img_id && tap_id_depth_img &&
                   tap_id_depth_fmt == fmt && (!need_legacy || (tap_id_rp && tap_id_fb))) {
            snap = TapIdDepthSnap{tap_id_depth_img, tap_id_depth_view, tap_id_rp, tap_id_fb, fmt, w, h};
        } else {
            auto slit = tap_frame.id_aux_depth_slots.find(vm.img_id);
            uint32_t slot = (slit != tap_frame.id_aux_depth_slots.end()) ? slit->second : (++tap_frame.id_aux_depth_next_slot);
            if (!ensure_tap_id_aux_depth(w, h, fmt, slot, need_legacy, snap)) return;
            tap_frame.id_aux_depth_slots[vm.img_id] = slot;
        }
    }
    VkImage dst_im = snap.img;

    VkImageAspectFlags asp = tap_full_aspect(fmt, true);
    VkImageLayout eff_lay = (dep_lay != VK_IMAGE_LAYOUT_UNDEFINED) ? dep_lay : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkImageMemoryBarrier pre[2]{};
    uint32_t pre_cnt = 0;
    if (eff_lay != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        pre[pre_cnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            eff_lay, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, src_im,
            {asp, vm.base_mip, 1u, vm.base_layer, 1u}};
    }
    pre[pre_cnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        0, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, dst_im,
        {asp, 0u, 1u, 0u, 1u}};
    CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       0, 0, nullptr, 0, nullptr, pre_cnt, pre);

    VkImageCopy ic{};
    ic.srcSubresource = {asp, vm.base_mip, vm.base_layer, 1u};
    ic.dstSubresource = {asp, 0u, 0u, 1u};
    ic.extent = {w, h, 1u};
    CmdCopyImage(cb, src_im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);

    VkImageMemoryBarrier post[2]{};
    uint32_t post_cnt = 0;
    if (eff_lay != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        post[post_cnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, eff_lay,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, src_im,
            {asp, vm.base_mip, 1u, vm.base_layer, 1u}};
    }
    post[post_cnt++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, dst_im,
        {asp, 0u, 1u, 0u, 1u}};
    CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                       0, 0, nullptr, 0, nullptr, post_cnt, post);

    tap_frame.id_depth_snaps[vm.img_id] = snap;
    if (update_primary_meta) {
        if (!tap_frame.id_target_gbuf_closed) tap_frame.id_target_rp = rp_idx;
        if (draw_count > tap_frame.id_target_draws) tap_frame.id_target_draws = draw_count;
        if (color_count > tap_frame.id_target_max_cc) tap_frame.id_target_max_cc = color_count;
        tap_frame.id_target_dep_img_id = vm.img_id;
        if (col0_img_id != 0ull) tap_frame.id_target_col0_img_id = col0_img_id;
        tap_frame.id_target_is_dynamic = is_dynamic;
        tap_frame.id_target_w = w;
        tap_frame.id_target_h = h;
        tap_frame.id_target_depth_fmt = fmt;
    } else if (tap_frame.id_target_rp == UINT32_MAX) {
        tap_frame.id_target_rp = rp_idx;
        tap_frame.id_target_is_dynamic = is_dynamic;
        tap_frame.id_target_w = w;
        tap_frame.id_target_h = h;
        tap_frame.id_target_depth_fmt = fmt;
    }
}

void VkReplayEngine::tap_on_rp_end(VkCommandBuffer cb) {
    if (!tap_frame.active || tap_frame.pass_mode != TapPassMode::NORMAL || !tap_frame.in_rp) return;
    if (tap_frame.cur_rp_idx >= tap_frame.rps.size()) return;
    const SmReplayTapRpLog& rp = tap_frame.rps[tap_frame.cur_rp_idx];
    const bool is_gbuf = sm_replay_tap_is_gbuf_candidate(rp, tap_cfg);
    const bool is_preui = (!tap_frame.preui_captured && sm_replay_tap_is_preui_candidate(rp, tap_cfg));

    // Track the primary GBuffer depth target (preferring higher resolution & MRT count) and update
    // tap_id_depth_img after EVERY opaque geometry bucket sharing that same depth image so ID-Pass
    // sees the complete final visible depth of all buckets (static world + characters + foliage + hair).
    // Close the auto GBuffer BasePass window once a single-RT blended HDR lighting pass writes to col0
    // (e.g. UE5 SceneColor deferred lighting before post-lighting SingleLayerWater), so post-lighting MRT
    // passes cannot hijack primary_gbuf_rp or overwrite unlit SceneColor.
    if (tap_cfg.gbuf_rp < 0 && !is_gbuf && !tap_frame.id_target_gbuf_closed &&
        tap_frame.id_target_col0_img_id != 0ull && rp.color_count == 1u && rp.any_blend &&
        rp.col0_img_id == tap_frame.id_target_col0_img_id &&
        (rp.color_fmts[0] == (uint32_t)VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
         rp.color_fmts[0] == (uint32_t)VK_FORMAT_R16G16B16A16_SFLOAT)) {
        tap_frame.id_target_gbuf_closed = true;
    }

    const bool same_primary_depth = (tap_frame.id_target_dep_img_id != 0 &&
                                     rp.dep_img_id == tap_frame.id_target_dep_img_id &&
                                     rp.width == tap_frame.id_target_w && rp.height == tap_frame.id_target_h);
    const bool same_primary_col0 = (tap_frame.id_target_col0_img_id != 0 &&
                                    rp.col0_img_id == tap_frame.id_target_col0_img_id &&
                                    rp.width == tap_frame.id_target_w && rp.height == tap_frame.id_target_h);
    // VisBuffer / Nanite / Micropolygon material-resolve RP writes the same GBuffer col0 while testing
    // against a separate MaterialDepth buffer; keep primary SceneDepth intact and snapshot aux depth for ID-Pass.
    const bool is_visbuf_resolve_gbuf = (is_gbuf && !same_primary_depth && same_primary_col0 &&
                                         rp.color_count >= 4u && tap_frame.id_target_max_cc >= 4u);
    const bool is_better_gbuf = (is_gbuf && !is_visbuf_resolve_gbuf && !tap_frame.id_target_gbuf_closed &&
                                 (tap_frame.id_target_rp == UINT32_MAX ||
                                  (tap_cfg.gbuf_rp < 0 &&
                                   ((uint64_t)rp.width * rp.height > (uint64_t)tap_frame.id_target_w * tap_frame.id_target_h ||
                                    ((uint64_t)rp.width * rp.height == (uint64_t)tap_frame.id_target_w * tap_frame.id_target_h &&
                                     rp.color_count > tap_frame.id_target_max_cc)))));
    if (is_better_gbuf) {
        tap_frame.id_depth_snaps.clear();
        tap_frame.id_aux_depth_slots.clear();
        tap_frame.id_aux_depth_next_slot = 0u;
    }
    const bool is_same_gbuf_bucket = (is_gbuf && same_primary_depth &&
                                      (rp.any_depth_write || rp.color_count >= tap_frame.id_target_max_cc));
    const bool need_7mrt_id_depth = (tap_cfg.asset_mrt_enabled && tap_frame.inline_7mrt_rps.count(rp.rp_idx) != 0);
    const bool need_id_pass_depth = ((!tap_cfg.asset_mrt_enabled && (tap_cfg.id_pass_enabled || tap_cfg.auto_roi_enabled)) || need_7mrt_id_depth);
    const bool is_primary_depth_update = (is_better_gbuf || (is_same_gbuf_bucket && !tap_frame.id_target_gbuf_closed));
    const bool want_depth_snap = is_primary_depth_update || is_same_gbuf_bucket || is_visbuf_resolve_gbuf || need_7mrt_id_depth;
    const bool skip_inline_id_depth = (!tap_cfg.asset_mrt_enabled && tap_cfg.id_pass_enabled &&
                                       !tap_cfg.auto_roi_enabled && !tap_cfg.dual_hide_enabled &&
                                       rp.is_dynamic && tap_frame.inline_draw_only_rps.count(rp.rp_idx) != 0);
    if (need_id_pass_depth && !skip_inline_id_depth && tap_frame.cur_dep_view != 0 && want_depth_snap) {
        const bool upd_primary = is_primary_depth_update && !need_7mrt_id_depth;
        const bool upd_col0 = is_better_gbuf || tap_frame.id_target_col0_img_id == 0ull;
        tap_copy_depth_for_id(cb, rp.rp_idx, rp.draw_count, rp.color_count, rp.is_dynamic,
                              tap_frame.cur_dep_view, tap_frame.cur_dep_layout,
                              upd_primary, upd_col0 ? rp.col0_img_id : 0ull);
    } else if (skip_inline_id_depth && is_primary_depth_update && rp.draw_count > tap_frame.id_target_draws) {
        tap_frame.id_target_draws = rp.draw_count;
    }
    if (is_better_gbuf && rp.dep_img_id != 0) {
        tap_frame.id_target_rp = rp.rp_idx;
        tap_frame.id_target_dep_img_id = rp.dep_img_id;
        if (rp.col0_img_id != 0ull) tap_frame.id_target_col0_img_id = rp.col0_img_id;
        tap_frame.id_target_is_dynamic = rp.is_dynamic;
        tap_frame.id_target_w = rp.width;
        tap_frame.id_target_h = rp.height;
        tap_frame.id_target_depth_fmt = (VkFormat)rp.depth_fmt;
        if (rp.color_count > tap_frame.id_target_max_cc) tap_frame.id_target_max_cc = rp.color_count;
    } else if ((is_visbuf_resolve_gbuf || (is_gbuf && same_primary_depth)) &&
               !tap_frame.id_target_gbuf_closed && rp.color_count >= tap_frame.id_target_max_cc) {
        tap_frame.id_target_rp = rp.rp_idx;
        if (rp.color_count > tap_frame.id_target_max_cc) tap_frame.id_target_max_cc = rp.color_count;
    }
    const bool primary_gbuf_mrt = (tap_cfg.gbuf_rp >= 0) ? is_gbuf
        : (is_gbuf && !tap_frame.id_target_gbuf_closed &&
           (tap_frame.id_target_dep_img_id == 0 ||
            ((same_primary_depth || is_visbuf_resolve_gbuf || is_better_gbuf) &&
             rp.color_count >= tap_frame.id_target_max_cc)));
    // Invalidate any premature auto Pre-UI lock captured before a later primary GBuffer bucket.
    if (tap_cfg.preui_enabled && tap_cfg.preui_rp < 0 && primary_gbuf_mrt) {
        tap_frame.preui_captured = false;
    }
    const bool need_gbuf_copy = (tap_cfg.gbuf_enabled && primary_gbuf_mrt);
    const bool need_roi_depth_only = (!need_gbuf_copy && tap_cfg.auto_roi_enabled && !tap_frame.id_target_gbuf_closed && (is_better_gbuf || is_same_gbuf_bucket));
    if (need_gbuf_copy) {
        if (tap_frame.id_target_dep_img_id == 0) {
            tap_frame.id_target_dep_img_id = rp.dep_img_id;
            if (rp.col0_img_id != 0ull) tap_frame.id_target_col0_img_id = rp.col0_img_id;
            tap_frame.id_target_w = rp.width;
            tap_frame.id_target_h = rp.height;
            tap_frame.id_target_max_cc = rp.color_count;
            tap_frame.id_target_rp = rp.rp_idx;
        }
        const bool reuse = (tap_cfg.gbuf_rp < 0);
        static const bool kNoDeferGbuf = (getenv("SMRAST_NO_DEFER_GBUF") != nullptr && atoi(getenv("SMRAST_NO_DEFER_GBUF")) != 0);
        const bool defer_ok = (reuse && !kNoDeferGbuf && rp.is_dynamic && !tap_frame.cur_rp_suspended);
        const bool has_dep_already = (tap_frame.id_depth_copy_idx != UINT64_MAX) || tap_frame.deferred_gbuf[SM_REPLAY_TAP_MAX_MRT].active;
        char tags[SM_REPLAY_TAP_MAX_MRT][32];
        TapImgCopyReq batch_reqs[SM_REPLAY_TAP_MAX_MRT + 1u];
        size_t nb_reqs = 0u;
        auto stage_or_queue = [&](uint32_t slot_idx, uint32_t att_idx, const char* tag_s, uint64_t vid, VkImageLayout lay, bool is_dep) {
            if (!vid) return;
            if (defer_ok && lay != VK_IMAGE_LAYOUT_GENERAL) {
                auto vit = view_metas.find(vid);
                if (vit != view_metas.end()) {
                    auto imit = img_metas.find(vit->second.img_id);
                    if (imit != img_metas.end() && imit->second.can_xfer_src && imit->second.samples <= 1u) {
                        auto& dg = tap_frame.deferred_gbuf[slot_idx];
                        if (!dg.active) tap_frame.deferred_gbuf_cnt++;
                        dg.active = true;
                        dg.img_id = vit->second.img_id;
                        dg.tag = tag_s;
                        dg.req = {rp.rp_idx, att_idx, dg.tag.c_str(), vid, lay, is_dep, true};
                        return;
                    }
                }
            }
            if (tap_frame.deferred_gbuf[slot_idx].active) {
                tap_frame.deferred_gbuf[slot_idx].active = false;
                tap_frame.deferred_gbuf[slot_idx].img_id = 0ull;
                tap_frame.deferred_gbuf_cnt--;
            }
            batch_reqs[nb_reqs++] = {rp.rp_idx, att_idx, tag_s, vid, lay, is_dep, reuse};
        };
        if (is_better_gbuf && tap_frame.deferred_gbuf_cnt > 0u) {
            for (uint32_t i = tap_frame.cur_col_cnt; i < SM_REPLAY_TAP_MAX_MRT; ++i) {
                if (tap_frame.deferred_gbuf[i].active) {
                    tap_frame.deferred_gbuf[i].active = false;
                    tap_frame.deferred_gbuf[i].img_id = 0ull;
                    tap_frame.deferred_gbuf_cnt--;
                }
            }
        }
        for (uint32_t i = 0; i < tap_frame.cur_col_cnt && i < SM_REPLAY_TAP_MAX_MRT; ++i) {
            snprintf(tags[i], sizeof(tags[i]), "gbuf_col%u", i);
            stage_or_queue(i, i, tags[i], tap_frame.cur_col_views[i], tap_frame.cur_col_layouts[i], false);
        }
        if (tap_frame.cur_dep_view && (!is_visbuf_resolve_gbuf || !has_dep_already)) {
            stage_or_queue(SM_REPLAY_TAP_MAX_MRT, SM_REPLAY_TAP_ATT_DEPTH, "gbuf_depth", tap_frame.cur_dep_view, tap_frame.cur_dep_layout, true);
        }
        if (tap_frame.deferred_gbuf_cnt > 0u) {
            tap_frame.deferred_gbuf_col_cnt = tap_frame.id_target_max_cc ? tap_frame.id_target_max_cc : tap_frame.cur_col_cnt;
            tap_frame.deferred_gbuf_w = tap_frame.id_target_w ? tap_frame.id_target_w : rp.width;
            tap_frame.deferred_gbuf_h = tap_frame.id_target_h ? tap_frame.id_target_h : rp.height;
            tap_frame.deferred_gbuf_dep_img_id = tap_frame.id_target_dep_img_id ? tap_frame.id_target_dep_img_id : rp.dep_img_id;
            tap_frame.deferred_gbuf_col0_img_id = tap_frame.id_target_col0_img_id ? tap_frame.id_target_col0_img_id : rp.col0_img_id;
        }
        if (nb_reqs > 0u) tap_record_img_copies(cb, batch_reqs, nb_reqs);
    } else if (need_roi_depth_only && tap_frame.cur_dep_view) {
        tap_record_img_copy(cb, rp.rp_idx, SM_REPLAY_TAP_ATT_DEPTH, "gbuf_depth", tap_frame.cur_dep_view, tap_frame.cur_dep_layout, true, true);
    }
    // In auto Pre-UI mode, only capture full-res post-GBuffer 2D passes (overwrite in-place until first blended UI pass)
    if (is_preui && !primary_gbuf_mrt && tap_frame.cur_col_cnt > 0 && tap_frame.cur_col_views[0]) {
        bool ok_preui = (tap_cfg.preui_rp >= 0) ||
                        (rp.width >= 1280u && rp.height >= 720u &&
                         (tap_frame.id_target_rp == UINT32_MAX || rp.rp_idx > tap_frame.id_target_rp));
        if (ok_preui) {
            tap_record_img_copy(cb, rp.rp_idx, SM_REPLAY_TAP_ATT_PREUI, "preui",
                                tap_frame.cur_col_views[0], tap_frame.cur_col_layouts[0], false, (tap_cfg.preui_rp < 0));
            if (tap_cfg.preui_rp >= 0 || rp.any_blend) tap_frame.preui_captured = true;
        }
    }
}

void VkReplayEngine::poll_completed_tap_epochs() {
    const uint64_t rns = prof_tap_resolve_ns.exchange(0ull, std::memory_order_relaxed);
    if (rns > 0ull) prof_tap_resolve_ms += static_cast<double>(rns) * 1e-6;
    VkSemaphore rsem = readback_sem();
    if (!GetSemaphoreCounterValue || !rsem || device_lost) return;
    bool any_pending = false;
    for (uint32_t s = 0u; s < active_tap_rb_slots; ++s) {
        if (pending_tap_epochs[s].pending && !smrast::tap::tap_epoch_is_faulted(pending_tap_epochs[s].state)) {
            any_pending = true;
            break;
        }
    }
    if (!any_pending) return;
    uint64_t cur = 0ull;
    if (GetSemaphoreCounterValue(dev, rsem, &cur) != VK_SUCCESS) return;
    if (cur > last_present_waited_val) last_present_waited_val = cur;
    uint32_t order[kTapRbSlots];
    uint32_t cnt = 0u;
    for (uint32_t s = 0u; s < active_tap_rb_slots; ++s) {
        const auto& ep = pending_tap_epochs[s];
        if (ep.pending && !smrast::tap::tap_epoch_is_faulted(ep.state) && ep.wait_sem_val <= cur) {
            order[cnt++] = s;
        }
    }
    for (uint32_t i = 1u; i < cnt; ++i) {
        const uint32_t key = order[i];
        uint32_t j = i;
        while (j > 0u && (pending_tap_epochs[key].fid < pending_tap_epochs[order[j - 1u]].fid ||
                          (pending_tap_epochs[key].fid == pending_tap_epochs[order[j - 1u]].fid &&
                           pending_tap_epochs[key].wait_sem_val < pending_tap_epochs[order[j - 1u]].wait_sem_val))) {
            order[j] = order[j - 1u];
            --j;
        }
        order[j] = key;
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        (void)harvest_pending_tap_epoch(order[i], /*async_offload=*/true, /*allow_defer=*/true);
    }
}

bool VkReplayEngine::harvest_pending_tap_epoch(uint32_t slot, bool async_offload, bool allow_defer) {
    if (slot >= active_tap_rb_slots) return false;
    PendingTapAssetEpoch& ep = pending_tap_epochs[slot];
    if (smrast::tap::tap_epoch_is_faulted(ep.state)) return false;
    if (!ep.pending) return true;
    const uint8_t* slot_ptr = rb_ring[slot].ptr;
    for (int stage = 0; stage < 2; ++stage) {
        // Wait for GPU completion BEFORE clearing pending or touching slot memory (N01).
        if (VkSemaphore rsem = readback_sem(); ep.wait_sem_val > 0ull && WaitSemaphores && rsem && ep.wait_sem_val > last_present_waited_val) {
            if (device_lost) {
                if (!ep.pending_ind_ib_bufs.empty() || !ep.pending_ind_ib_mems.empty()) { ep.pending_ind_ib_bufs.clear(); ep.pending_ind_ib_mems.clear(); if (pending_ind_ib_epochs > 0u) pending_ind_ib_epochs--; }
                ep.state = smrast::tap::TapEpochState::FaultedLeaked;
                sync_faulted = true;
                return false;
            }
            const auto hwt0 = std::chrono::steady_clock::now();
            VkSemaphoreWaitInfo swi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &rsem, &ep.wait_sem_val};
            VkResult wr = WaitSemaphores(dev, &swi, 30000000000ull);
            prof_tap_harvest_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - hwt0).count();
            if (wr != VK_SUCCESS) {
                // Quarantine slot permanently: NEVER clear ep.pending or reuse/destroy rb_ring[slot]!
                ep.state = smrast::tap::TapEpochState::FaultedLeaked;
                sync_faulted = true;
                fprintf(stderr, "[replay] ERROR: harvest_pending_tap_epoch(slot=%u fid=%llu) WaitSemaphores r=%d (slot quarantined)\n",
                        slot, (unsigned long long)ep.fid, (int)wr);
                if (!ep.pending_ind_ib_bufs.empty() || !ep.pending_ind_ib_mems.empty()) { ep.pending_ind_ib_bufs.clear(); ep.pending_ind_ib_mems.clear(); if (pending_ind_ib_epochs > 0u) pending_ind_ib_epochs--; }
                if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
                return false;
            }
            if (ep.wait_sem_val > last_present_waited_val) last_present_waited_val = ep.wait_sem_val;
        }
        ep.state = smrast::tap::TapEpochState::Complete;
        slot_ptr = rb_ring[slot].ptr;
        if (!slot_ptr || ep.w == 0u || ep.h == 0u) {
            if (ep.write_draws_jsonl && !ep.tap_dir.empty()) {
                char jpath[512];
                snprintf(jpath, sizeof(jpath), "%s/f%06llu_draws.jsonl", ep.tap_dir.c_str(), (unsigned long long)ep.fid);
                tap_writer.enqueue_atomic_text(
                    jpath, sm_replay_tap_format_draws_jsonl(ep.draws, asset_index.empty() ? nullptr : &asset_index));
            }
            if (!ep.pending_ind_ib_bufs.empty() || !ep.pending_ind_ib_mems.empty()) { ep.pending_ind_ib_bufs.clear(); ep.pending_ind_ib_mems.clear(); if (pending_ind_ib_epochs > 0u) pending_ind_ib_epochs--; }
            ep.pending = false;
            ep.state = smrast::tap::TapEpochState::Free;
            return true;
        }
        if (!ep.ib_miss_copies.empty()) {
            const uint8_t* ib_base = ep.ib_miss_from_aux ? tap_ib_miss_ring[slot].ptr : slot_ptr;
            if (ib_base) {
                for (const auto& mc : ep.ib_miss_copies) {
                    const uint8_t* ptr = ib_base + mc.rb_off;
                    IbSliceTag tag{};
                    if (mc.key.idx_type) {
                        const uint32_t* hd = reinterpret_cast<const uint32_t*>(ptr);
                        const uint32_t* tl = mc.tail_n ? (hd + mc.head_n) : nullptr;
                        tag.hash = sm_asset_hash_ib_head_tail_u32(hd, mc.head_n, tl, mc.tail_n, mc.key.idx_cnt);
                    } else {
                        const uint16_t* hd = reinterpret_cast<const uint16_t*>(ptr);
                        const uint16_t* tl = mc.tail_n ? (hd + mc.head_n) : nullptr;
                        tag.hash = sm_asset_hash_ib_head_tail_u16(hd, mc.head_n, tl, mc.tail_n, mc.key.idx_cnt);
                    }
                    if (tag.hash != 0ull) {
                        stat_asset_ib_hashed++;
                        if (mc.key.idx_cnt >= 48u) {
                            tag.lookup = lookup_ib_tag_o1(tag.hash);
                            tag.asset_id = tag.lookup.unique_asset_id;
                            if (tag.lookup.hit) stat_asset_ib_hits++;
                        }
                    }
                    ib_slice_cache[mc.key] = tag;
                    ib_slice_cached_bufs.insert(mc.key.ib_id);
                }
                ep.ib_miss_total += ep.ib_miss_copies.size();
            }
            ep.ib_miss_copies.clear();
            ep.ib_miss_from_aux = false;
        }
        if (stage == 0 && !ep.pending_ind_ib.empty()) {
            std::vector<IbMissCopyRec> new_misses;
            std::unordered_set<IbSliceKey, IbSliceKeyHash> seen_m;
            VkDeviceSize aux_off = 0ull;
            ep.pending_ib_draws.reserve(ep.pending_ib_draws.size() + ep.pending_ind_ib.size());
            for (const auto& pi : ep.pending_ind_ib) {
                if (pi.draw_vec_idx >= ep.draws.size() || pi.rb_off + 20ull > rb_ring[slot].cap) continue;
                uint32_t w[5]{};
                std::memcpy(w, slot_ptr + pi.rb_off, 20u);
                const uint32_t idx_cnt = w[0], inst_cnt = w[1], first_idx = w[2];
                if (idx_cnt < 3u || inst_cnt == 0u) continue;
                const uint32_t tbit = (pi.ib_type == 1u) ? 1u : 0u;
                const uint64_t boff = pi.ib_off + (uint64_t)first_idx * (tbit ? 4ull : 2ull);
                const IbSliceKey key{pi.ib_buf_id, boff, idx_cnt, tbit, pi.ib_buf_ver};
                auto cit = ib_slice_cache.find(key);
                if (cit != ib_slice_cache.end()) {
                    apply_ib_tag_to_draw(ep.draws[pi.draw_vec_idx], cit->second);
                    continue;
                }
                ep.pending_ib_draws.push_back({pi.draw_vec_idx, key});
                if (!seen_m.insert(key).second) continue;
                const uint64_t elem_sz = tbit ? 4ull : 2ull;
                const uint64_t need_ib = (uint64_t)idx_cnt * elem_sz;
                const uint32_t head_n = std::min<uint32_t>(idx_cnt, 256u);
                const uint32_t tail_start = (idx_cnt > 256u) ? std::max<uint32_t>(256u, idx_cnt - 64u) : idx_cnt;
                const uint32_t tail_n = idx_cnt - tail_start;
                auto snit = ep.ib_rb_snap_off.find(key.ib_id);
                if (snit != ep.ib_rb_snap_off.end()) {
                    const uint64_t base_off = snit->second;
                    if (boff <= rb_ring[slot].cap - base_off && need_ib <= rb_ring[slot].cap - base_off - boff) {
                        const uint8_t* ptr = slot_ptr + base_off + boff;
                        IbSliceTag tag{};
                        if (tbit) {
                            const uint32_t* hd = reinterpret_cast<const uint32_t*>(ptr);
                            const uint32_t* tl = tail_n ? (hd + tail_start) : nullptr;
                            tag.hash = sm_asset_hash_ib_head_tail_u32(hd, head_n, tl, tail_n, idx_cnt);
                        } else {
                            const uint16_t* hd = reinterpret_cast<const uint16_t*>(ptr);
                            const uint16_t* tl = tail_n ? (hd + tail_start) : nullptr;
                            tag.hash = sm_asset_hash_ib_head_tail_u16(hd, head_n, tl, tail_n, idx_cnt);
                        }
                        if (tag.hash != 0ull) {
                            stat_asset_ib_hashed++;
                            if (idx_cnt >= 48u) {
                                tag.lookup = lookup_ib_tag_o1(tag.hash);
                                tag.asset_id = tag.lookup.unique_asset_id;
                                if (tag.lookup.hit) stat_asset_ib_hits++;
                            }
                        }
                        ib_slice_cache[key] = tag;
                        ib_slice_cached_bufs.insert(key.ib_id);
                        ep.ib_miss_total++;
                    }
                    continue;
                }
                if (get_buf_content_ver(key.ib_id) != pi.ib_buf_ver) continue;
                VkBuffer vk_ib = lookup(bufs, key.ib_id);
                auto bsit = buf_sizes.find(key.ib_id);
                if (!vk_ib || bsit == buf_sizes.end() || boff > bsit->second || need_ib > bsit->second - boff) continue;
                const VkDeviceSize copy_bytes = (VkDeviceSize)(head_n + tail_n) * elem_sz;
                new_misses.push_back({key, vk_ib, head_n, tail_start, tail_n, aux_off});
                aux_off += (copy_bytes + 15ull) & ~15ull;
            }
            ep.pending_ind_ib.clear();
            if (!ep.pending_ind_ib_bufs.empty() || !ep.pending_ind_ib_mems.empty()) { ep.pending_ind_ib_bufs.clear(); ep.pending_ind_ib_mems.clear(); if (pending_ind_ib_epochs > 0u) pending_ind_ib_epochs--; }
            if (!new_misses.empty() && aux_off > 0ull && CmdCopyBuffer &&
                seen_mq && !schedule_single_queue && WaitSemaphores && readback_sem() &&
                ensure_slot_buf(tap_ib_miss_ring[slot], aux_off)) {
                VkBuffer aux_dst = tap_ib_miss_ring[slot].buf;
                auto ticket = submit_mq_readback_cmd([&](VkCommandBuffer cbuf) {
                    for (const auto& mc : new_misses) {
                        const VkDeviceSize esz = mc.key.idx_type ? 4ull : 2ull;
                        VkBufferCopy bcs[2]{};
                        uint32_t nbc = 1u;
                        bcs[0] = {mc.key.byte_off, mc.rb_off, (VkDeviceSize)mc.head_n * esz};
                        if (mc.tail_n > 0u) {
                            bcs[1] = {mc.key.byte_off + (VkDeviceSize)mc.tail_start * esz,
                                      mc.rb_off + (VkDeviceSize)mc.head_n * esz,
                                      (VkDeviceSize)mc.tail_n * esz};
                            nbc = 2u;
                        }
                        CmdCopyBuffer(cbuf, mc.vk_buf, aux_dst, nbc, bcs);
                    }
                }, /*wait_all_lanes=*/false);
                if (ticket) {
                    if (tap_rb_sem) {
                        require_upload_rb_wait(*ticket);
                        require_render_rb_wait(*ticket);
                    }
                    ep.ib_miss_copies = std::move(new_misses);
                    ep.ib_miss_from_aux = true;
                    ep.wait_sem_val = *ticket;
                    ep.state = smrast::tap::TapEpochState::Submitted;
                    if (allow_defer) return true;
                    continue;
                }
            }
        }
        break;
    }
    if (!ep.pending_ib_draws.empty()) {
        for (const auto& pd : ep.pending_ib_draws) {
            if (pd.draw_vec_idx >= ep.draws.size()) continue;
            auto& dm = ep.draws[pd.draw_vec_idx];
            if (dm.ib_slice_hash != 0ull) continue;
            auto cit = ib_slice_cache.find(pd.key);
            if (cit != ib_slice_cache.end()) {
                apply_ib_tag_to_draw(dm, cit->second);
            }
        }
    }
    const size_t px_cnt = static_cast<size_t>(ep.w) * static_cast<size_t>(ep.h);

    uint32_t gpu_red_cov = 0u, gpu_red_uniq = 0u, gpu_red_ovf = 0u, gpu_red_draw = 0u, gpu_red_prov = 0u;
    if (ep.run_gpu_reduce && tap_reduce_ptr[slot]) {
        TapReduceHeader rh{};
        std::memcpy(&rh, tap_reduce_ptr[slot], sizeof(rh));
        gpu_red_cov = rh.total_covered_px;
        gpu_red_uniq = rh.unique_entry_count;
        gpu_red_ovf = rh.table_overflow_px;
        gpu_red_draw = rh.draw_covered_px;
        gpu_red_prov = rh.prov_covered_px;
    }

    // Snapshot immutable bundle metadata on the main thread; worker only reads ep_ptr, slot_ptr (guarded), and read-only asset_index.
    smrast::tap::TapBundleEmitInput bin_tpl{};
    bin_tpl.out_dir = ep.tap_dir;
    bin_tpl.frame_id = ep.fid;
    bin_tpl.width = ep.w;
    bin_tpl.height = ep.h;
    bin_tpl.export_previews = tap_cfg.export_previews;
    bin_tpl.export_format = static_cast<smrast::tap::TapExportFormat>(tap_cfg.export_format);
    bin_tpl.backend = smrast::tap::detect_visibility_backend(active_icd_path, active_device_name);
    bin_tpl.icd_path = active_icd_path;
    bin_tpl.device_name = active_device_name;
    bin_tpl.trace_dir = active_trace_dir;
    if (smas02_index.is_open()) {
        const auto& sinfo = smas02_index.info();
        bin_tpl.snapshot.snapshot_format = "SMAS02";
        bin_tpl.snapshot.snapshot_digest = sinfo.sha256_hex;
        bin_tpl.snapshot.game_id = sinfo.game_id;
        bin_tpl.snapshot.build_id = sinfo.build_id;
        bin_tpl.snapshot.database_revision = sinfo.database_revision;
        bin_tpl.snapshot.asset_count = sinfo.asset_count;
        bin_tpl.snapshot.group_count = sinfo.group_count;
        bin_tpl.snapshot.snapshot_path = resolver_ctx.frozen ? resolver_ctx.cas_uri : tap_cfg.asset_index_path;
    } else {
        bin_tpl.snapshot.snapshot_format = asset_index.empty() ? "none" : "SMAS01_LEGACY";
        bin_tpl.snapshot.asset_count = asset_index.asset_count();
        bin_tpl.snapshot.snapshot_path = tap_cfg.asset_index_path;
    }
    const SmAssetIndex* asset_idx_ptr = asset_index.empty() ? nullptr : &asset_index;
    const SmAssetIndex* resolve_idx_ptr = asset_index.asset_count() > 0u ? &asset_index : nullptr;
    const uint64_t fid_val = ep.fid;
    char man_buf[128];
    std::snprintf(man_buf, sizeof(man_buf), "f%06llu_manifest.json", (unsigned long long)fid_val);
    const std::string man_key = ep.tap_dir + "/" + man_buf;

    auto ep_ptr = std::make_shared<PendingTapAssetEpoch>(std::move(ep));
    ep = PendingTapAssetEpoch{};
    ep.pending = false;
    ep.state = smrast::tap::TapEpochState::Free;
    ep.wait_sem_val = 0ull;

    std::shared_ptr<void> rb_guard = acquire_rb_slot_guard(slot);
    auto run_resolve_and_build = [this, slot, slot_ptr, px_cnt, ep_ptr, rb_guard,
                                  bin_tpl = std::move(bin_tpl), asset_idx_ptr, resolve_idx_ptr,
                                  gpu_red_cov, gpu_red_uniq, gpu_red_ovf, gpu_red_draw, gpu_red_prov,
                                  async_offload](
                                     uint32_t exr_threads, std::string& err_out,
                                     uint64_t& files_out, uint64_t& bytes_out) mutable -> bool {
        std::vector<smrast::tap::AsyncTapWriter::Job> tx_planes;
        smrast::tap::AsyncTapWriter::Job commit_job{};
        bool has_bundle = false;
        std::unique_ptr<TapResolveScratch> rscr;
        {
            std::lock_guard<std::mutex> lk(tap_resolve_pool_mu);
            if (!tap_resolve_pool.empty()) { rscr = std::move(tap_resolve_pool.back()); tap_resolve_pool.pop_back(); }
        }
        if (!rscr) rscr = std::make_unique<TapResolveScratch>();
        struct ScratchReturn {
            VkReplayEngine* e; std::unique_ptr<TapResolveScratch>& s;
            ~ScratchReturn() {
                if (!s) return;
                std::lock_guard<std::mutex> lk(e->tap_resolve_pool_mu);
                if (e->tap_resolve_pool.size() < 4u) e->tap_resolve_pool.push_back(std::move(s));
            }
        } _sr_guard{this, rscr};
        {
            const PendingTapAssetEpoch& cep = *ep_ptr;
            const uint32_t* asset_u32 = reinterpret_cast<const uint32_t*>(slot_ptr);
            auto& draw_ids = rscr->draw_ids;
            draw_ids.resize(px_cnt);
            sm_replay_tap_unpack_id_rgba8(slot_ptr + cep.draw_off, px_cnt, draw_ids.data());
            if (cep.draw_ids_7mrt.size() == px_cnt) {
                for (size_t i = 0; i < px_cnt; ++i) {
                    if (draw_ids[i] == SM_REPLAY_TAP_NO_DRAW && cep.draw_ids_7mrt[i] != SM_REPLAY_TAP_NO_DRAW) {
                        draw_ids[i] = cep.draw_ids_7mrt[i];
                    }
                }
            }
            std::unordered_map<uint64_t, const uint32_t*> rt_prov_pixels;
            for (const auto& kv : cep.rt_img_rb_off) {
                rt_prov_pixels[kv.first] = reinterpret_cast<const uint32_t*>(slot_ptr + kv.second);
            }

            // Section 5.2 (v2:309): Resolve pixels strictly against epoch-frozen snapshots captured at submit time!
            const auto rt0 = std::chrono::steady_clock::now();
            auto& pixel_asset_hashes = rscr->pixel_asset_hashes;
            auto& pixel_prov_u8 = rscr->pixel_prov_u8;
            auto& pixel_asset_ids = rscr->pixel_asset_ids;
            auto& pixel_group_ids = rscr->pixel_group_ids;
            auto& pixel_img_ids = rscr->pixel_img_ids;
            std::unordered_map<uint64_t, smrast::tap::ImageLegendMeta> used_legend_meta;
            used_legend_meta.reserve(512u);
            struct CowResolveCtx {
                const PendingTapAssetEpoch* ep;
                const smrast::asset::Smas02MmapIndex* smas02;
                std::unordered_map<uint64_t, smrast::tap::ImageLegendMeta>* legend;
                std::unordered_map<uint64_t, SmTapImgMetaInfo> img_cache;
                uint64_t last_dsid = 0ull;
                const CowDsBindings* last_ds = nullptr;
            } rctx{&cep, &smas02_index, &used_legend_meta, {}, 0ull, nullptr};
            rctx.img_cache.reserve(512u);
            auto cb_ds = [](void* vc, uint64_t dsid, uint32_t bind_i, uint32_t idx) -> uint64_t {
                auto* rc = static_cast<CowResolveCtx*>(vc);
                const CowDsBindings* b = nullptr;
                if (dsid == rc->last_dsid) {
                    b = rc->last_ds;
                } else {
                    if ((dsid & 0x8000000000000000ull) != 0ull) {
                        auto it = rc->ep->ds_snaps.find(dsid);
                        b = (it != rc->ep->ds_snaps.end()) ? &it->second : nullptr;
                    } else {
                        b = rc->ep->frozen_ds_snap.find(dsid);
                    }
                    rc->last_dsid = dsid;
                    rc->last_ds = b;
                }
                if (!b) return 0ull;
                const CowPagedU64* arr = b->find(bind_i);
                if (!arr) return 0ull;
                const uint64_t vid = arr->get(idx);
                if (vid == 0ull) return 0ull;
                const uint64_t* iid = rc->ep->frozen_view_to_img_snap.find(vid);
                return iid ? *iid : 0ull;
            };
            auto cb_img = [](void* vc, uint64_t img_id, SmTapImgMetaInfo& out) -> bool {
                auto* rc = static_cast<CowResolveCtx*>(vc);
                auto cit = rc->img_cache.find(img_id);
                if (cit != rc->img_cache.end()) { out = cit->second; return true; }
                constexpr uint32_t kGpuGenMask = (1u << 2u) | (1u << 3u) | (1u << 4u) | (1u << 5u);
                SmTapImgMetaInfo mi{};
                if (const FrozenImgRec* rec = rc->ep->frozen_img_rec_snap.find(img_id)) {
                    if (rec->has_meta) {
                        mi.is_gpu_gen = ((rec->write_ops & kGpuGenMask) != 0u);
                        (*rc->legend)[img_id] = {rec->fmt, rec->w, rec->h, rec->write_ops};
                    }
                    mi.content_hash = rec->content_hash;
                    mi.asset_id = rec->asset_id;
                    mi.asset_tag = rec->asset_tag;
                    if (rc->ep->use_manuka && rec->content_hash != 0ull) {
                        const auto r = rc->smas02->lookup(rec->content_hash, SmAssetFingerprintKind::TexMipV2);
                        if (r.found) {
                            SmAssetLookupTag t{};
                            t.hit = true;
                            t.unique_asset_id = r.unique_asset_id;
                            t.canonical_group_id = r.canonical_group_id;
                            t.canonical_group_hash = r.canonical_group_hash;
                            t.cand_count = r.cand_count;
                            t.asset_evidence = static_cast<uint8_t>(r.asset_evidence);
                            t.group_evidence = static_cast<uint8_t>(r.group_evidence);
                            mi.asset_tag = t;
                            if (t.unique_asset_id != 0u) mi.asset_id = t.unique_asset_id;
                        }
                    }
                }
                rc->img_cache.emplace(img_id, mi);
                out = mi;
                return true;
            };
            SmReplayTapAssetResolveStats astats = sm_replay_tap_resolve_pixel_assets_cb(
                cep.w, cep.h, asset_u32, draw_ids.data(), cep.draws,
                cb_ds, cb_img, &rctx,
                resolve_idx_ptr,
                pixel_asset_hashes, &pixel_prov_u8, &pixel_asset_ids, &pixel_img_ids,
                rt_prov_pixels.empty() ? nullptr : &rt_prov_pixels,
                &pixel_group_ids);
            // Release readback slot immediately so the GPU can reuse it while EXR/disk I/O completes.
            rb_guard.reset();
            const uint64_t dt_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - rt0).count());

            if (async_offload) {
                prof_tap_resolve_ns.fetch_add(dt_ns, std::memory_order_relaxed);
            } else {
                prof_tap_resolve_ms += static_cast<double>(dt_ns) * 1e-6;
            }

            bin_tpl.opt_asset_index = asset_idx_ptr;
            bin_tpl.opt_img_meta = &used_legend_meta;
            bin_tpl.draw_ids = draw_ids.data();
            bin_tpl.pixel_asset_hashes = pixel_asset_hashes.data();
            bin_tpl.pixel_prov_u8 = pixel_prov_u8.data();
            bin_tpl.pixel_asset_ids = pixel_asset_ids.data();
            bin_tpl.pixel_group_ids = pixel_group_ids.data();
            bin_tpl.pixel_img_ids = pixel_img_ids.data();
            bin_tpl.stats = astats;
            if (cep.write_draws_jsonl && !cep.tap_dir.empty()) {
                char jpath[512];
                snprintf(jpath, sizeof(jpath), "%s/f%06llu_draws.jsonl", cep.tap_dir.c_str(), (unsigned long long)cep.fid);
                tx_planes.push_back(smrast::tap::AsyncTapWriter::make_atomic_text_job(
                    jpath, sm_replay_tap_format_draws_jsonl(cep.draws, asset_idx_ptr)));
            }
            std::vector<smrast::tap::AsyncTapWriter::Job> bundle_planes;
            has_bundle = smrast::tap::build_tap_asset_bundle_jobs(bin_tpl, bundle_planes, commit_job);
            if (has_bundle) {
                for (auto& bj : bundle_planes) tx_planes.push_back(std::move(bj));
            }

            const size_t total_static = astats.fingerprint_avail_px;
            printf("[smrast_replay --tap] Asset-MRT f%06llu (slot=%u): covered=%zu tex_res=%zu smas=%zu (geom=%zu rt_inh=%zu ver_asset=%zu ver_grp=%zu) static_hash=%zu gpu_rt=%zu ambig=%zu unaccounted=%zu (static_tot=%zu, uniq_assets=%zu, uniq_imgs=%zu, ib_miss=%zu, gpu_red=%u(draw=%u,prov=%u)/%u/ovf%u, rps=%u, draws=%llu, pipes=%llu/%llu)\n",
                   (unsigned long long)cep.fid, slot, astats.covered_px, astats.tex_resolved_px,
                   astats.smas_hit_px, astats.geom_hit_px, astats.rt_inherited_px,
                   astats.verified_asset_px, astats.verified_group_px, astats.static_hash_px,
                   astats.gpu_rt_px, astats.ambiguous_px, astats.unaccounted_px,
                   total_static, astats.unique_assets, astats.unique_imgs, cep.ib_miss_total,
                   gpu_red_cov, gpu_red_draw, gpu_red_prov, gpu_red_uniq, gpu_red_ovf,
                   cep.inline_id_rps, (unsigned long long)cep.inline_id_draws,
                   (unsigned long long)cep.id_pipes_ok, (unsigned long long)cep.id_pipes_fail);
            fflush(stdout);
        }
        ep_ptr.reset();
        if (!has_bundle) return true;
        if (!async_offload) {
            tap_writer.enqueue_frame_transaction(std::move(tx_planes), std::move(commit_job));
            return true;
        }
        (void)exr_threads;
        // 0u delegates EXR ZIPS encoding to the shared FIFO work-stealing pool in exr_writer.cpp.
        return tap_writer.run_frame_transaction_inline(
            std::move(tx_planes), std::move(commit_job), /*exr_threads=*/0u, err_out, files_out, bytes_out);
    };

    if (async_offload) {
        const size_t acct = px_cnt * ((bin_tpl.export_format == smrast::tap::TapExportFormat::BOTH) ? 32ull : 24ull);
        tap_writer.enqueue_custom_task(man_key, acct, std::move(run_resolve_and_build));
    } else {
        std::string err;
        uint64_t fw = 0u, bw = 0u;
        (void)run_resolve_and_build(0u, err, fw, bw);
    }
    return true;
}

bool VkReplayEngine::flush_all_pending_tap_epochs() {
    // Harvest in ascending frame order; returns false if any slot timed out / faulted (N01).
    bool ok = true;
    uint32_t order[kTapRbSlots];
    uint32_t cnt = 0u;
    for (uint32_t s = 0u; s < active_tap_rb_slots; ++s) {
        if (smrast::tap::tap_epoch_is_faulted(pending_tap_epochs[s].state)) { ok = false; continue; }
        if (pending_tap_epochs[s].pending) order[cnt++] = s;
    }
    for (uint32_t i = 1u; i < cnt; ++i) {
        const uint32_t key = order[i];
        uint32_t j = i;
        while (j > 0u && (pending_tap_epochs[key].fid < pending_tap_epochs[order[j - 1u]].fid ||
                          (pending_tap_epochs[key].fid == pending_tap_epochs[order[j - 1u]].fid &&
                           pending_tap_epochs[key].wait_sem_val < pending_tap_epochs[order[j - 1u]].wait_sem_val))) {
            order[j] = order[j - 1u];
            --j;
        }
        order[j] = key;
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (!harvest_pending_tap_epoch(order[i], /*async_offload=*/true)) ok = false;
    }
    for (uint32_t s = 0u; s < active_tap_rb_slots; ++s) {
        wait_rb_slot_cpu_idle(s);
    }
    uint32_t sorder[kTapStagingSlots];
    uint32_t scnt = 0u;
    const uint32_t nstg = std::clamp<uint32_t>(active_tap_staging_slots, 1u, kTapStagingSlots);
    for (uint32_t s = 0u; s < nstg; ++s) {
        if (tap_staging_pending[s].faulted) { ok = false; continue; }
        if (tap_staging_pending[s].pending) sorder[scnt++] = s;
    }
    for (uint32_t i = 1u; i < scnt; ++i) {
        const uint32_t key = sorder[i];
        uint32_t j = i;
        while (j > 0u && (tap_staging_pending[key].fid < tap_staging_pending[sorder[j - 1u]].fid ||
                          (tap_staging_pending[key].fid == tap_staging_pending[sorder[j - 1u]].fid &&
                           tap_staging_pending[key].wait_sem_val < tap_staging_pending[sorder[j - 1u]].wait_sem_val))) {
            sorder[j] = sorder[j - 1u];
            --j;
        }
        sorder[j] = key;
    }
    for (uint32_t i = 0u; i < scnt; ++i) {
        if (!harvest_pending_tap_staging(sorder[i])) ok = false;
    }
    for (uint32_t s = 0u; s < nstg; ++s) {
        wait_staging_slot_cpu_idle(s);
    }
    const uint64_t rns = prof_tap_resolve_ns.exchange(0ull, std::memory_order_relaxed);
    if (rns > 0ull) prof_tap_resolve_ms += static_cast<double>(rns) * 1e-6;
    if (!flush_all_pending_present_readbacks()) ok = false;
    return ok;
}

void VkReplayEngine::tap_begin_frame(uint64_t fid, bool want_tap) {
    if (!want_tap || !tap_cfg.enabled) {
        tap_frame.active = false;
        tap_frame.pass_mode = TapPassMode::OFF;
        return;
    }
    // Non-draining TapEpoch boundary (P0-07):
    // On multi-queue traces, NEVER call drain_all_gpu() (which blocks on cross-frame async-compute queues);
    // flush pending uploads and wait ONLY on already-resolved lanes if a previous Tap frame touched staging.
    if (coal_active) flush_coalesced_mq();
    poll_completed_tap_epochs();
    poll_completed_tap_staging();
    poll_completed_present_readbacks();
    bool rotated_staging = false;
    if (tap_staging_dirty || tap_staging_pending[tap_staging_idx].pending) {
        rotated_staging = rotate_tap_staging_slot();
    }
    if (seen_mq && !schedule_single_queue) {
        flush_mq_uploads();
        if (tap_frame.active && !rotated_staging) (void)wait_resolved_mq_lanes();
    } else {
        drain_all_gpu(DrainReason::TapBoundary);
    }
    if (tap_dev_scratch_active && resource_plan.dev_scratch_slots >= 2u) {
        tap_dev_scratch_idx = (tap_dev_scratch_idx + 1u) & 1u;
        const uint64_t ds_tkt = tap_dev_scratch[tap_dev_scratch_idx].last_rb_ticket;
        if (ds_tkt > 0ull) require_render_rb_wait(ds_tkt);
    }
    if (tap_cfg.asset_mrt_enabled) {
        if (resource_plan.allow_double_asset_rt && tap_asset_ring[0].asset_img != VK_NULL_HANDLE) {
            tap_asset_idx = (tap_asset_idx + 1u) & 1u;
            const auto& as = tap_asset_ring[tap_asset_idx];
            tap_asset_img = as.asset_img; tap_asset_mem = as.asset_mem; tap_asset_view = as.asset_view;
            tap_asset_draw_img = as.draw_img; tap_asset_draw_mem = as.draw_mem; tap_asset_draw_view = as.draw_view;
            tap_asset_w = as.w; tap_asset_h = as.h;
        }
        const uint64_t atkt = tap_asset_ring[tap_asset_idx & 1u].last_rb_ticket;
        if (atkt > 0ull) require_render_rb_wait(atkt);
        if (taint_rb_ticket > 0ull) {
            require_render_rb_wait(taint_rb_ticket);
            require_upload_rb_wait(taint_rb_ticket);
            taint_rb_ticket = 0ull;
        }
    }
    tap_frame.reset_frame(fid);
    if (tap_cfg.asset_mrt_enabled) taint_begin_frame();
}

bool tap_convert_depth_roi_to_f32(const uint8_t* src, size_t bytes, VkFormat fmt,
                                         uint32_t w, uint32_t h,
                                         uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                                         float* out_f32) {
    const size_t n = (size_t)w * (size_t)h;
    if (!src || !out_f32 || n == 0) return false;
    const uint32_t rx0 = (x0 <= x1 && x0 < w) ? x0 : w;
    const uint32_t rx1_excl = (x0 <= x1 && x0 < w)
        ? (uint32_t)std::min<uint64_t>((uint64_t)x1 + 1ull, w) : rx0;
    const uint32_t ry0 = (y0 <= y1 && y0 < h) ? y0 : h;
    const uint32_t ry1_excl = (y0 <= y1 && y0 < h)
        ? (uint32_t)std::min<uint64_t>((uint64_t)y1 + 1ull, h) : ry0;
    const size_t rw = (size_t)(rx1_excl - rx0);
    if (fmt == VK_FORMAT_D32_SFLOAT || fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
        if (bytes < n * 4u) return false;
        if (rw == 0) return true;
        for (uint32_t y = ry0; y < ry1_excl; ++y) {
            const size_t off = (size_t)y * w + rx0;
            std::memcpy(out_f32 + off, src + off * 4u, rw * 4u);
        }
        return true;
    }
    if (fmt == VK_FORMAT_D16_UNORM || fmt == VK_FORMAT_D16_UNORM_S8_UINT) {
        if (bytes < n * 2u) return false;
        if (rw == 0) return true;
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(src);
        for (uint32_t y = ry0; y < ry1_excl; ++y) {
            const size_t row = (size_t)y * w;
            for (uint32_t x = rx0; x < rx1_excl; ++x) out_f32[row + x] = (float)p16[row + x] / 65535.0f;
        }
        return true;
    }
    if (fmt == VK_FORMAT_X8_D24_UNORM_PACK32 || fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
        if (bytes < n * 4u) return false;
        if (rw == 0) return true;
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(src);
        for (uint32_t y = ry0; y < ry1_excl; ++y) {
            const size_t row = (size_t)y * w;
            for (uint32_t x = rx0; x < rx1_excl; ++x) out_f32[row + x] = (float)(p32[row + x] & 0x00FFFFFFu) / 16777215.0f;
        }
        return true;
    }
    return false;
}

static bool tap_convert_depth_to_f32_impl(const uint8_t* src, size_t bytes, VkFormat fmt, uint32_t w, uint32_t h, std::vector<float>& out_f32) {
    const size_t n = (size_t)w * (size_t)h;
    if (!src || n == 0) return false;
    out_f32.resize(n);
    if (fmt == VK_FORMAT_D32_SFLOAT || fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
        if (bytes < n * 4u) return false;
        std::memcpy(out_f32.data(), src, n * 4u);
        return true;
    }
    if (fmt == VK_FORMAT_D16_UNORM || fmt == VK_FORMAT_D16_UNORM_S8_UINT) {
        if (bytes < n * 2u) return false;
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) out_f32[i] = (float)p16[i] / 65535.0f;
        return true;
    }
    if (fmt == VK_FORMAT_X8_D24_UNORM_PACK32 || fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
        if (bytes < n * 4u) return false;
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(src);
        for (size_t i = 0; i < n; ++i) out_f32[i] = (float)(p32[i] & 0x00FFFFFFu) / 16777215.0f;
        return true;
    }
    return false;
}

bool VkReplayEngine::tap_convert_depth_to_f32(const uint8_t* src, size_t bytes, VkFormat fmt, uint32_t w, uint32_t h, std::vector<float>& out_f32) {
    return tap_convert_depth_to_f32_impl(src, bytes, fmt, w, h, out_f32);
}

void VkReplayEngine::poll_completed_tap_staging() {
    VkSemaphore rsem = readback_sem();
    if (!GetSemaphoreCounterValue || !rsem || device_lost) return;
    const uint32_t nstg = std::clamp<uint32_t>(active_tap_staging_slots, 1u, kTapStagingSlots);
    bool any_pending = false;
    for (uint32_t s = 0u; s < nstg; ++s) {
        if (tap_staging_pending[s].pending && !tap_staging_pending[s].faulted) { any_pending = true; break; }
    }
    if (!any_pending) return;
    uint64_t cur = 0ull;
    if (GetSemaphoreCounterValue(dev, rsem, &cur) != VK_SUCCESS) return;
    if (cur > last_present_waited_val) last_present_waited_val = cur;
    uint32_t order[kTapStagingSlots];
    uint32_t cnt = 0u;
    for (uint32_t s = 0u; s < nstg; ++s) {
        const auto& ps = tap_staging_pending[s];
        if (ps.pending && !ps.faulted && ps.wait_sem_val <= cur) order[cnt++] = s;
    }
    for (uint32_t i = 1u; i < cnt; ++i) {
        const uint32_t key = order[i];
        uint32_t j = i;
        while (j > 0u && (tap_staging_pending[key].fid < tap_staging_pending[order[j - 1u]].fid ||
                          (tap_staging_pending[key].fid == tap_staging_pending[order[j - 1u]].fid &&
                           tap_staging_pending[key].wait_sem_val < tap_staging_pending[order[j - 1u]].wait_sem_val))) {
            order[j] = order[j - 1u];
            --j;
        }
        order[j] = key;
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        (void)harvest_pending_tap_staging(order[i]);
    }
}

bool VkReplayEngine::harvest_pending_tap_staging(uint32_t slot) {
    if (slot >= kTapStagingSlots) return false;
    PendingTapStaging& ps = tap_staging_pending[slot];
    if (ps.faulted) return false;
    if (!ps.pending) return true;
    if (VkSemaphore rsem = readback_sem(); ps.wait_sem_val > 0ull && WaitSemaphores && rsem && ps.wait_sem_val > last_present_waited_val) {
        if (device_lost) {
            ps.faulted = true;
            sync_faulted = true;
            return false;
        }
        uint64_t tv = ps.wait_sem_val;
        VkSemaphoreWaitInfo swi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &rsem, &tv};
        VkResult wr = WaitSemaphores(dev, &swi, 10000000000ull);
        if (wr != VK_SUCCESS) {
            // Quarantine staging slot permanently: never reuse/destroy a buffer the GPU may still write (N01).
            ps.faulted = true;
            sync_faulted = true;
            fprintf(stderr, "[replay] ERROR: harvest_pending_tap_staging(slot=%u fid=%llu) WaitSemaphores r=%d (slot quarantined)\n",
                    slot, (unsigned long long)ps.fid, (int)wr);
            if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
            return false;
        }
        if (tv > last_present_waited_val) last_present_waited_val = tv;
    }
    PendingTapStaging work = std::move(ps);
    ps = PendingTapStaging{};
    const uint8_t* base = tap_staging_ring[slot].ptr;
    if (!base || (work.copies.empty() && !work.has_inline_id)) return true;

    struct LazyDepth {
        uint32_t rp_idx = 0u, w = 0u, h = 0u;
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        const uint8_t* src = nullptr;
        size_t bytes = 0u;
        std::shared_ptr<void> slot_guard;
        std::once_flag once;
        std::vector<float> data;
        bool ok = false;
        const float* get() {
            std::call_once(once, [&]() {
                ok = tap_convert_depth_to_f32_impl(src, bytes, fmt, w, h, data);
                slot_guard.reset();
            });
            return ok ? data.data() : nullptr;
        }
    };
    std::unordered_map<uint32_t, std::shared_ptr<LazyDepth>> rp_depths;
    if (work.export_previews) {
        for (const auto& cr : work.copies) {
            if (cr.att_idx == SM_REPLAY_TAP_ATT_DEPTH) {
                auto ld = std::make_shared<LazyDepth>();
                ld->rp_idx = cr.rp_idx; ld->w = cr.w; ld->h = cr.h; ld->fmt = cr.fmt;
                ld->src = base + cr.staging_off; ld->bytes = (size_t)cr.bytes;
                ld->slot_guard = acquire_staging_slot_guard(slot);
                rp_depths[cr.rp_idx] = std::move(ld);
            }
        }
    }
    auto find_lazy_depth = [&](uint32_t rp_idx, uint32_t cw, uint32_t ch) -> std::shared_ptr<LazyDepth> {
        auto dit = rp_depths.find(rp_idx);
        if (dit != rp_depths.end() && dit->second->w == cw && dit->second->h == ch) return dit->second;
        for (const auto& kv : rp_depths) {
            if (kv.second->w == cw && kv.second->h == ch) return kv.second;
        }
        return nullptr;
    };
    const uint64_t fid = work.fid;
    auto enqueue_direct_bin = [&](std::string bpath, const TapCopyRec& cr) {
        SmReplayTapFileHeader hdr{SM_REPLAY_TAP_MAGIC, fid, cr.rp_idx, cr.att_idx,
                                  cr.w, cr.h, (uint32_t)cr.fmt, cr.bpp};
        const uint8_t* ptr = base + cr.staging_off;
        const size_t nbytes = (size_t)cr.bytes;
        std::shared_ptr<void> guard = acquire_staging_slot_guard(slot);
        tap_writer.enqueue_custom(bpath, 4096u, [this, bpath, hdr, ptr, nbytes, guard = std::move(guard)](
                                      std::string& err, uint64_t& out_b) mutable -> bool {
            const bool ok = smrast::tap::write_file_atomic(
                bpath,
                reinterpret_cast<const uint8_t*>(&hdr), sizeof(hdr),
                ptr, nbytes,
                tap_writer.next_seq(), err);
            guard.reset();
            if (ok) out_b = sizeof(hdr) + nbytes;
            return ok;
        });
    };
    auto enqueue_direct_preview = [&](std::string ppath, const TapCopyRec& cr, std::shared_ptr<LazyDepth> ld) {
        if (!sm_replay_tap_preview_format_supported((uint32_t)cr.fmt, cr.att_idx)) return;
        const uint8_t* ptr = base + cr.staging_off;
        const size_t nbytes = (size_t)cr.bytes;
        const uint32_t cw = cr.w, ch = cr.h, cfmt = (uint32_t)cr.fmt, catt = cr.att_idx;
        std::shared_ptr<void> guard = acquire_staging_slot_guard(slot);
        const size_t acct = (size_t)cw * (size_t)ch * 3u;
        tap_writer.enqueue_custom(ppath, acct, [ppath, cw, ch, cfmt, catt, ptr, nbytes, ld, guard = std::move(guard)](
                                      std::string& err, uint64_t& out_b) mutable -> bool {
            const float* dm = ld ? ld->get() : nullptr;
            const bool ok = sm_replay_tap_write_preview_ppm(ppath, cw, ch, cfmt, catt, ptr, nbytes, dm);
            ld.reset();
            guard.reset();
            if (!ok) {
                err = "sm_replay_tap_write_preview_ppm(" + ppath + ") failed";
                return false;
            }
            out_b = (uint64_t)cw * (uint64_t)ch * 3ull + 16ull;
            return true;
        });
    };
    for (const auto& cr : work.copies) {
        char bpath[512];
        snprintf(bpath, sizeof(bpath), "%s/f%06llu_rp%03u_%s_fmt%u.bin",
                 work.tap_dir.c_str(), (unsigned long long)fid, cr.rp_idx, cr.tag.c_str(), (unsigned)cr.fmt);
        enqueue_direct_bin(bpath, cr);
        if (work.export_previews) {
            char ppath[512];
            snprintf(ppath, sizeof(ppath), "%s/f%06llu_rp%03u_%s.ppm",
                     work.tap_dir.c_str(), (unsigned long long)fid, cr.rp_idx, cr.tag.c_str());
            auto ld = (cr.att_idx < SM_REPLAY_TAP_MAX_MRT) ? find_lazy_depth(cr.rp_idx, cr.w, cr.h) : nullptr;
            enqueue_direct_preview(ppath, cr, std::move(ld));
        }
    }
    if (work.has_inline_id && work.inline_id_w > 0u && work.inline_id_h > 0u) {
        char idpath[512];
        snprintf(idpath, sizeof(idpath), "%s/f%06llu_rp%03u_gbuf_drawid_fmt98.bin",
                 work.tap_dir.c_str(), (unsigned long long)fid, work.inline_id_rp);
        std::string drawid_path(idpath);
        const uint32_t id_rp = work.inline_id_rp, pw = work.inline_id_w, ph = work.inline_id_h;
        const size_t px_cnt = (size_t)pw * (size_t)ph;
        const uint8_t* id_rgba_ptr = base + work.inline_id_off;
        std::shared_ptr<void> guard = acquire_staging_slot_guard(slot);
        tap_writer.enqueue_custom_task(
            drawid_path, px_cnt * sizeof(uint32_t),
            [this, drawid_path, fid, id_rp, pw, ph, px_cnt, id_rgba_ptr, guard = std::move(guard)](
                uint32_t, std::string& err, uint64_t& files_out, uint64_t& bytes_out) mutable -> bool {
                std::vector<uint32_t> draw_ids(px_cnt);
                sm_replay_tap_unpack_id_rgba8(id_rgba_ptr, px_cnt, draw_ids.data());
                guard.reset();
                SmReplayTapFileHeader dhdr{SM_REPLAY_TAP_MAGIC, fid, id_rp,
                    SM_REPLAY_TAP_ATT_DRAWID, pw, ph, (uint32_t)VK_FORMAT_R32_UINT, 4u};
                if (!smrast::tap::write_file_atomic(
                        drawid_path,
                        reinterpret_cast<const uint8_t*>(&dhdr), sizeof(dhdr),
                        reinterpret_cast<const uint8_t*>(draw_ids.data()), px_cnt * sizeof(uint32_t),
                        tap_writer.next_seq(), err)) {
                    return false;
                }
                files_out += 1u;
                bytes_out += sizeof(dhdr) + px_cnt * sizeof(uint32_t);
                return true;
            });
    }
    if (work.has_normal_copy) {
        const auto& cr = work.normal_copy;
        char npath[512];
        snprintf(npath, sizeof(npath), "%s/f%06llu_gbuf_normal_fmt%u.bin",
                 work.tap_dir.c_str(), (unsigned long long)fid, (unsigned)cr.fmt);
        enqueue_direct_bin(npath, cr);
        if (work.export_previews) {
            snprintf(npath, sizeof(npath), "%s/f%06llu_gbuf_normal.ppm",
                     work.tap_dir.c_str(), (unsigned long long)fid);
            enqueue_direct_preview(npath, cr, find_lazy_depth(cr.rp_idx, cr.w, cr.h));
        }
    }
    return true;
}


} // namespace smrast::replay
