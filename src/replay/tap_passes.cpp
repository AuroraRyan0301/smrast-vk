// Part of libsmrast_replay (tap_passes: depth conversion, ID-pass/ROI, hide-pass, frame finalize)
#include "smrast/replay/replay_engine.h"

namespace smrast::replay {

bool tap_convert_depth_roi_to_f32(const uint8_t* src, size_t bytes, VkFormat fmt,
                                         uint32_t w, uint32_t h,
                                         uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                                         float* out_f32);

bool VkReplayEngine::tap_run_id_pass_and_roi(const std::string& tap_dir, std::vector<uint32_t>* opt_out_draw_ids) {
    const bool use_inline_shadow = (opt_out_draw_ids == nullptr &&
                                    tap_frame.inline_draw_only_used &&
                                    tap_frame.id_target_is_dynamic &&
                                    tap_frame.inline_draw_only_img != VK_NULL_HANDLE &&
                                    tap_frame.inline_draw_only_w > 0u && tap_frame.inline_draw_only_h > 0u &&
                                    tap_frame.id_target_w == tap_frame.inline_draw_only_w &&
                                    tap_frame.id_target_h == tap_frame.inline_draw_only_h &&
                                    tap_frame.inline_draw_only_rps.count(tap_frame.id_target_rp) != 0);
    if (tap_frame.id_target_rp == UINT32_MAX ||
        (!use_inline_shadow && (!tap_id_img || !tap_id_view || tap_frame.id_depth_snaps.empty() || tap_id_w == 0 || tap_id_h == 0))) {
        fprintf(stderr, "[smrast_replay --tap] WARN: ID-Pass skipped (no matching GBuffer+Depth RP found on f%06llu)\n",
                (unsigned long long)tap_frame.fid);
        return false;
    }
    tap_frame.id_target_rps.clear();
    tap_frame.id_max_rp = 0;
    if (!use_inline_shadow) {
        tap_frame.id_draws_exec = 0;
        tap_frame.id_pipes_ok = 0;
        tap_frame.id_pipes_fail = 0;
    }
    if (opt_out_draw_ids && !tap_frame.inline_7mrt_rps.empty()) {
        for (uint32_t rpi : tap_frame.inline_7mrt_rps) {
            if (rpi < tap_frame.rps.size() &&
                tap_frame.id_depth_snaps.find(tap_frame.rps[rpi].dep_img_id) != tap_frame.id_depth_snaps.end()) {
                tap_frame.id_target_rps.insert(rpi);
                if (rpi > tap_frame.id_max_rp) tap_frame.id_max_rp = rpi;
            }
        }
        if (tap_frame.id_target_rps.empty()) return false;
    } else if (tap_cfg.gbuf_rp >= 0) {
        tap_frame.id_target_rps.insert((uint32_t)tap_cfg.gbuf_rp);
        tap_frame.id_max_rp = (uint32_t)tap_cfg.gbuf_rp;
    } else {
        // Multi-bucket DX12/Anvil/UE5 support: include every opaque geometry RP on the primary depth
        // buffer (allowing cc >= min(max_cc, 4) so Z-prepass BasePass buckets with dw=0 and cc=6 are not
        // dropped when a single velocity bucket has cc=7) AND every VisBuffer/Nanite material-resolve RP
        // that shares the primary GBuffer col0 image with its own snapshotted MaterialDepth buffer.
        const uint32_t min_gbuf_cc = std::min<uint32_t>(tap_frame.id_target_max_cc, 4u);
        for (const auto& rl : tap_frame.rps) {
            if (rl.draw_count == 0u || rl.any_blend) continue;
            if (rl.draw_count <= 2u && rl.vert_count <= 8ull && rl.mesh_draw_count == 0u && rl.indirect_draw_count == 0u) continue;
            if (rl.width != tap_frame.id_target_w || rl.height != tap_frame.id_target_h) continue;
            if (rl.is_dynamic != tap_frame.id_target_is_dynamic) continue;
            if (tap_frame.id_depth_snaps.find(rl.dep_img_id) == tap_frame.id_depth_snaps.end()) continue;
            const bool same_dep = (rl.dep_img_id == tap_frame.id_target_dep_img_id);
            const bool is_primary_geom = same_dep && (rl.any_depth_write || (min_gbuf_cc >= 2u && rl.color_count >= min_gbuf_cc));
            const bool is_aux_gbuf = !same_dep && rl.color_count >= 4u &&
                                     tap_frame.id_target_col0_img_id != 0ull &&
                                     rl.col0_img_id == tap_frame.id_target_col0_img_id;
            if (is_primary_geom || is_aux_gbuf) {
                tap_frame.id_target_rps.insert(rl.rp_idx);
                if (rl.rp_idx > tap_frame.id_max_rp) tap_frame.id_max_rp = rl.rp_idx;
            }
        }
        if (tap_frame.id_target_rps.empty()) {
            tap_frame.id_target_rps.insert(tap_frame.id_target_rp);
            tap_frame.id_max_rp = tap_frame.id_target_rp;
        }
    }
    size_t total_cbs = 0;
    for (const auto& sr : tap_frame.frame_submits) total_cbs += sr.cbs.size();
    if (!use_inline_shadow && total_cbs == 0) return false;

    VkCommandPool id_pool = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> id_cbs;
    if (!use_inline_shadow) {
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, qf_idx};
        if (CreateCommandPool(dev, &pci, nullptr, &id_pool) != VK_SUCCESS || !id_pool) return false;
        id_cbs.assign(total_cbs, VK_NULL_HANDLE);
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, id_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, (uint32_t)total_cbs};
        if (AllocateCommandBuffers(dev, &cbai, id_cbs.data()) != VK_SUCCESS) {
            if (id_pool && DestroyCommandPool) DestroyCommandPool(dev, id_pool, nullptr);
            return false;
        }
    }
    VkImage read_id_img = use_inline_shadow ? tap_frame.inline_draw_only_img : tap_id_img;
    if (use_inline_shadow) {
        tap_id_w = tap_frame.inline_draw_only_w;
        tap_id_h = tap_frame.inline_draw_only_h;
    }

    // Plan live GPU indirect draw buffer snapshots (copied into rb_buf right before each RP executes!)
    const VkDeviceSize rgba_bytes = (VkDeviceSize)tap_id_w * (VkDeviceSize)tap_id_h * 4ull;
    tap_frame.id_ind_copies.clear();
    tap_frame.id_ind_copied_rps.clear();
    VkDeviceSize ind_cursor = (rgba_bytes + 63ull) & ~63ull;
    if (!use_inline_shadow && CmdCopyBuffer && !tap_frame.ind_reads.empty()) {
        tap_frame.id_ind_copies.reserve(tap_frame.ind_reads.size());
        for (const auto& ir : tap_frame.ind_reads) {
            if (ir.draw_idx >= tap_frame.draws.size()) continue;
            const auto& dm = tap_frame.draws[ir.draw_idx];
            if (tap_frame.id_target_rps.count(dm.rp_idx) == 0) continue;
            // Large GPU-culled multi-object static buckets (e.g. cnt=60..483 foliage/world) already have
            // 100% invariant ind_key; dynamic per-object indirect draws (cnt <= 24) suffer indirect-slot shifts!
            if (ir.cnt > 24u) continue;
            VkBuffer b = lookup(bufs, ir.buf_id);
            auto bsit = buf_sizes.find(ir.buf_id);
            if (!b || bsit == buf_sizes.end()) continue;
            const uint32_t stride = (ir.stride >= 16u && ir.stride <= 256u) ? ir.stride : 20u;
            const uint32_t n_cmds = std::max<uint32_t>(ir.cnt, 1u);
            const uint32_t need_bytes = (n_cmds - 1u) * stride + 20u;
            if (ir.off + need_bytes > bsit->second) continue;
            tap_frame.id_ind_copies.push_back({ir.draw_idx, dm.rp_idx, b, ir.off, ind_cursor, need_bytes, stride, n_cmds, ir.is_indexed, false});
            ind_cursor = (ind_cursor + need_bytes + 15ull) & ~15ull;
        }
    }
    if (!rotate_readback_slot() || !ensure_readback(ind_cursor)) {
        if (id_pool && DestroyCommandPool) DestroyCommandPool(dev, id_pool, nullptr);
        return false;
    }
    const uint32_t id_rb_slot = rb_ring_idx;

    size_t ci = 0;
    if (!use_inline_shadow) {
        tap_frame.id_color_cleared = false;
        tap_frame.reset_pass(TapPassMode::ID_PASS);
        for (const auto& sr : tap_frame.frame_submits) {
            if (!tap_frame.in_rp && tap_frame.next_rp_idx > tap_frame.id_max_rp) break;
            for (const auto& blob : sr.cbs) {
                if (!tap_frame.in_rp && tap_frame.next_rp_idx > tap_frame.id_max_rp) break;
                if (blob && ci < id_cbs.size()) {
                    const uint64_t skey = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(blob.get())) ^
                                          (static_cast<uint64_t>(tap_frame.next_rp_idx) * 0x9e3779b97f4a7c15ull);
                    auto sit = tap_frame.cb_spans.find(skey);
                    bool skip_cb = false;
                    if (sit != tap_frame.cb_spans.end() && !tap_frame.in_rp &&
                        !sit->second.susp_in && !sit->second.susp_out &&
                        !sit->second.has_buf_side_effect &&
                        sit->second.first_rp == tap_frame.next_rp_idx) {
                        skip_cb = true;
                        for (uint32_t rpi = sit->second.first_rp; rpi < sit->second.end_rp; ++rpi) {
                            if (tap_frame.id_target_rps.count(rpi) != 0u) { skip_cb = false; break; }
                        }
                        if (skip_cb) {
                            tap_frame.next_rp_idx = sit->second.end_rp;
                            tap_frame.next_draw_id = sit->second.end_draw_id;
                        }
                    }
                    if (!skip_cb) record_cb_blob_into(id_cbs[ci++], *blob, false);
                }
            }
        }
        printf("[smrast_replay --tap] ID-Pass f%06llu: targeting %zu opaque RP(s) (max_rp=%u, cbs=%zu/%zu, draws=%llu, id_pipes=%llu ok/%llu fail) on %ux%u depth fmt=%d\n",
               (unsigned long long)tap_frame.fid, tap_frame.id_target_rps.size(), tap_frame.id_max_rp,
               ci, total_cbs, (unsigned long long)tap_frame.id_draws_exec,
               (unsigned long long)tap_frame.id_pipes_ok, (unsigned long long)tap_frame.id_pipes_fail,
               tap_id_w, tap_id_h, (int)tap_id_depth_fmt);
    } else {
        printf("[smrast_replay --tap] ID-Pass f%06llu: inline draw-id MRT %zu RP(s) (draws=%llu, id_pipes=%llu ok/%llu fail) on %ux%u depth fmt=%d\n",
               (unsigned long long)tap_frame.fid, tap_frame.inline_draw_only_rps.size(),
               (unsigned long long)tap_frame.inline_id_draws,
               (unsigned long long)tap_frame.id_pipes_ok, (unsigned long long)tap_frame.id_pipes_fail,
               tap_id_w, tap_id_h, (int)tap_id_depth_fmt);
    }
    fflush(stdout);
    // Record readback of tap_id_img (R8G8B8A8_UNORM) via rb_buf and submit alongside id_cbs
    // in a single fence-waited QueueSubmit (eliminates two back-to-back QueueWaitIdle stalls).
    ResetCommandBuffer(aux_cb, 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    BeginCommandBuffer(aux_cb, &bi);
    const bool id_was_written = use_inline_shadow ? tap_frame.inline_draw_cleared : tap_frame.id_color_cleared;
    VkImageMemoryBarrier to_src{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
        id_was_written ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, read_id_img,
        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    CmdPipelineBarrier(aux_cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                       0, nullptr, 0, nullptr, 1, &to_src);
    VkBufferImageCopy reg{};
    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    reg.imageExtent = {tap_id_w, tap_id_h, 1};
    CmdCopyImageToBuffer(aux_cb, read_id_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1, &reg);
    EndCommandBuffer(aux_cb);

    std::vector<VkCommandBuffer> sub_cbs;
    sub_cbs.reserve(ci + 1u);
    for (size_t k = 0; k < ci; ++k) sub_cbs.push_back(id_cbs[k]);
    sub_cbs.push_back(aux_cb);
    VkFence id_fence = VK_NULL_HANDLE;
    if (CreateFence && WaitForFences) {
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (CreateFence(dev, &fci, nullptr, &id_fence) != VK_SUCCESS) id_fence = VK_NULL_HANDLE;
    }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = (uint32_t)sub_cbs.size();
    si.pCommandBuffers = sub_cbs.data();
    VkResult sr = QueueSubmit(q_slots[0], 1, &si, id_fence);
    bool id_done = (sr == VK_SUCCESS);
    if (sr == VK_SUCCESS && id_fence && WaitForFences) {
        VkResult wr = WaitForFences(dev, 1, &id_fence, VK_TRUE, 10000000000ull);
        if (wr != VK_SUCCESS) {
            id_done = false;
            sync_faulted = true;
            fprintf(stderr, "[replay] ERROR: tap_run_id_pass_and_roi WaitForFences r=%d\n", (int)wr);
            if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
        }
    } else if (sr == VK_SUCCESS) {
        QueueWaitIdle(q_slots[0]);
    } else {
        sync_faulted = true;
        fprintf(stderr, "[replay] ERROR: tap_run_id_pass_and_roi QueueSubmit r=%d\n", (int)sr);
        if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
    }
    if (id_done) {
        if (id_fence && DestroyFence) DestroyFence(dev, id_fence, nullptr);
        if (id_pool && DestroyCommandPool) DestroyCommandPool(dev, id_pool, nullptr);
    } else {
        pending_tap_epochs[id_rb_slot].state = smrast::tap::TapEpochState::FaultedLeaked;
        return false; // Quarantine id_fence/id_pool/rb_ring slot if GPU may still execute them (N01).
    }

    // Decode live GPU indirect draw commands into hardware-invariant geometry signature (ind_geo_key).
    // For multi-part character/prop draws (cnt = 2..12), pick the dominant active sub-mesh (argmax indexCount)
    // so culling a tiny accessory/strap never shifts the object's stable identity!
    for (const auto& ic : tap_frame.id_ind_copies) {
        if (!ic.copied) continue;
        const uint8_t* base = rb_ptr + ic.dst_off;
        uint32_t best_c0 = 0u, best_c2 = 0u, best_c3 = 0u;
        bool any_valid = false;
        for (uint32_t k = 0; k < ic.n_cmds; ++k) {
            const uint32_t* w = reinterpret_cast<const uint32_t*>(base + (size_t)k * ic.cmd_stride);
            // VkDrawIndexedIndirectCommand: {indexCount, instanceCount, firstIndex, vertexOffset, firstInstance}
            const uint32_t c0 = w[0], c1 = w[1], c2 = w[2], c3 = w[3];
            if (c0 == 0u || c1 == 0u) continue;
            if (!any_valid || c0 > best_c0 || (c0 == best_c0 && c2 < best_c2)) {
                any_valid = true;
                best_c0 = c0;
                best_c2 = c2;
                best_c3 = ic.is_indexed ? c3 : 0u;
            }
        }
        if (any_valid) {
            uint64_t gh = 14695981039346656037ull;
            uint64_t words[3] = { best_c0, best_c2, best_c3 };
            for (int wi = 0; wi < 3; ++wi) {
                gh ^= words[wi];
                gh *= 1099511628211ull;
            }
            tap_frame.draws[ic.draw_idx].ind_geo_key = gh;
        }
    }

    const size_t px_cnt = (size_t)tap_id_w * (size_t)tap_id_h;
    const bool has_locked_keys = !tap_cfg.skip_draws.empty() || !tap_cfg.skip_fs.empty() || !tap_cfg.skip_vs.empty() ||
                                 !tap_cfg.skip_vb0.empty() || !tap_cfg.skip_ib.empty() || !tap_cfg.skip_ind.empty();
    const bool can_offload_id = (opt_out_draw_ids == nullptr) &&
                                (tap_cfg.mask_only || (!tap_cfg.dual_hide_enabled && !tap_cfg.hide_continuous));
    if (can_offload_id) {
        char bpath[512];
        snprintf(bpath, sizeof(bpath), "%s/f%06llu_rp%03u_gbuf_drawid_fmt98.bin",
                 tap_dir.c_str(), (unsigned long long)tap_frame.fid, tap_frame.id_target_rp);
        std::string drawid_path(bpath);
        const uint64_t fid = tap_frame.fid;
        const uint32_t id_rp = tap_frame.id_target_rp;
        const uint32_t pw = tap_id_w, ph = tap_id_h;
        const uint8_t* id_rgba_ptr = rb_ring[id_rb_slot].ptr;
        std::shared_ptr<void> rb_guard = acquire_rb_slot_guard(id_rb_slot);
        const bool exp_prev = tap_cfg.export_previews;
        const bool auto_roi = tap_cfg.auto_roi_enabled;
        const bool hide_prop = tap_cfg.hide_propagate_mesh;
        const uint32_t rx0 = tap_cfg.roi_x0, ry0 = tap_cfg.roi_y0, rx1 = tap_cfg.roi_x1, ry1 = tap_cfg.roi_y1;
        const float rmin_z = tap_cfg.roi_min_z;
        const uint32_t rmin_px = tap_cfg.roi_min_px, rmin_pct = tap_cfg.roi_min_pct;
        const uint8_t* depth_src = nullptr;
        size_t depth_bytes = 0u;
        VkFormat depth_fmt = VK_FORMAT_UNDEFINED;
        std::shared_ptr<void> stg_guard;
        if (auto_roi && tap_frame.id_depth_copy_idx < tap_frame.copies.size() && tap_staging_ptr) {
            const auto& dc = tap_frame.copies[tap_frame.id_depth_copy_idx];
            if (dc.w == pw && dc.h == ph) {
                tap_staging_dirty = true;
                stg_guard = acquire_staging_slot_guard(tap_staging_idx);
                depth_src = tap_staging_ptr + dc.staging_off;
                depth_bytes = (size_t)dc.bytes;
                depth_fmt = dc.fmt;
            }
        }
        std::shared_ptr<std::vector<SmReplayTapDrawMeta>> draws_copy;
        if (exp_prev || has_locked_keys || (auto_roi && hide_prop)) {
            draws_copy = std::make_shared<std::vector<SmReplayTapDrawMeta>>(tap_frame.draws);
        }
        std::shared_ptr<SmReplayTapConfig> cfg_copy;
        if (has_locked_keys) cfg_copy = std::make_shared<SmReplayTapConfig>(tap_cfg);
        const size_t acct = px_cnt * sizeof(uint32_t) + (exp_prev ? px_cnt * 3u : 0u);
        tap_writer.enqueue_custom_task(
            drawid_path, acct,
            [this, drawid_path, tap_dir, fid, id_rp, pw, ph, px_cnt, id_rgba_ptr,
             rb_guard = std::move(rb_guard), stg_guard = std::move(stg_guard),
             depth_src, depth_bytes, depth_fmt, exp_prev, auto_roi, has_locked_keys, hide_prop,
             rx0, ry0, rx1, ry1, rmin_z, rmin_px, rmin_pct, draws_copy, cfg_copy](
                uint32_t, std::string& err, uint64_t& files_out, uint64_t& bytes_out) mutable -> bool {
                std::vector<uint32_t> draw_ids(px_cnt);
                sm_replay_tap_unpack_id_rgba8(id_rgba_ptr, px_cnt, draw_ids.data());
                rb_guard.reset();

                SmReplayTapFileHeader dhdr{SM_REPLAY_TAP_MAGIC, fid, id_rp,
                    SM_REPLAY_TAP_ATT_DRAWID, pw, ph, (uint32_t)VK_FORMAT_R32_UINT, 4u};
                if (!smrast::tap::write_file_atomic(
                        drawid_path,
                        reinterpret_cast<const uint8_t*>(&dhdr), sizeof(dhdr),
                        reinterpret_cast<const uint8_t*>(draw_ids.data()), px_cnt * sizeof(uint32_t),
                        tap_writer.next_seq(), err)) {
                    stg_guard.reset();
                    return false;
                }
                files_out += 1u;
                bytes_out += sizeof(dhdr) + px_cnt * sizeof(uint32_t);
                if (exp_prev) {
                    char ppath[512];
                    snprintf(ppath, sizeof(ppath), "%s/f%06llu_rp%03u_gbuf_drawid.ppm",
                             tap_dir.c_str(), (unsigned long long)fid, id_rp);
                    if (!sm_replay_tap_write_stable_id_ppm(ppath, pw, ph, draw_ids.data(), *draws_copy)) {
                        stg_guard.reset();
                        err = std::string("sm_replay_tap_write_stable_id_ppm(") + ppath + ") failed";
                        return false;
                    }
                    files_out += 1u;
                    bytes_out += (uint64_t)pw * (uint64_t)ph * 3ull + 16ull;
                }

                auto write_mask = [&](const std::vector<uint8_t>& mask_u8) -> bool {
                    if (mask_u8.size() != px_cnt) return true;
                    char mpath[512];
                    snprintf(mpath, sizeof(mpath), "%s/f%06llu_player_mask.bin", tap_dir.c_str(), (unsigned long long)fid);
                    SmReplayTapFileHeader mhdr{SM_REPLAY_TAP_MAGIC, fid, id_rp,
                        SM_REPLAY_TAP_ATT_MASK, pw, ph, (uint32_t)VK_FORMAT_R8_UNORM, 1u};
                    if (!smrast::tap::write_file_atomic(
                            mpath,
                            reinterpret_cast<const uint8_t*>(&mhdr), sizeof(mhdr),
                            mask_u8.data(), mask_u8.size(),
                            tap_writer.next_seq(), err)) {
                        return false;
                    }
                    files_out += 1u;
                    bytes_out += sizeof(mhdr) + mask_u8.size();
                    if (exp_prev) {
                        snprintf(mpath, sizeof(mpath), "%s/f%06llu_player_mask.ppm", tap_dir.c_str(), (unsigned long long)fid);
                        if (!sm_replay_tap_write_preview_ppm(mpath, pw, ph, (uint32_t)VK_FORMAT_R8_UNORM,
                                                             SM_REPLAY_TAP_ATT_MASK, mask_u8.data(), mask_u8.size())) {
                            err = std::string("sm_replay_tap_write_preview_ppm(") + mpath + ") failed";
                            return false;
                        }
                        files_out += 1u;
                        bytes_out += (uint64_t)pw * (uint64_t)ph * 3ull + 16ull;
                    }
                    return true;
                };

                if (auto_roi) {
                    std::unique_ptr<float[]> depth_f32;
                    const float* depth_ptr = nullptr;
                    if (depth_src) {
                        depth_f32.reset(new float[px_cnt]);
                        if (tap_convert_depth_roi_to_f32(depth_src, depth_bytes, depth_fmt, pw, ph,
                                                         rx0, ry0, rx1, ry1, depth_f32.get())) {
                            depth_ptr = depth_f32.get();
                        }
                    }
                    stg_guard.reset();
                    std::unordered_set<uint32_t> local_skip_draws;
                    std::vector<uint8_t> mask_u8;
                    SmReplayTapAutoRoiResult rr = sm_replay_tap_auto_roi_select(
                        draw_ids.data(), depth_ptr, pw, ph, rx0, ry0, rx1, ry1,
                        rmin_z, rmin_px, rmin_pct, local_skip_draws, &mask_u8);
                    std::unordered_set<uint64_t> pvb, pib, pind;
                    if (hide_prop && !local_skip_draws.empty() && draws_copy) {
                        for (const auto& dm : *draws_copy) {
                            if (local_skip_draws.count(dm.draw_id)) {
                                if (dm.indexed >= 2u) { if (dm.ind_key) pind.insert(dm.ind_key); }
                                else if (dm.ib_key) pib.insert(dm.ib_key);
                                else if (dm.vb0_key) pvb.insert(dm.vb0_key);
                            }
                        }
                    }
                    if (!write_mask(mask_u8)) return false;
                    printf("[smrast_replay --tap] Auto-ROI f%06llu (rp=%u, roi=%u,%u-%u,%u min_z=%.4f): selected=%zu draws (%zu px, prop_vb=%zu prop_ib=%zu prop_ind=%zu)\n",
                           (unsigned long long)fid, id_rp, rx0, ry0, rx1, ry1, rmin_z,
                           rr.selected_draws, rr.selected_pixels, pvb.size(), pib.size(), pind.size());
                    fflush(stdout);
                } else {
                    stg_guard.reset();
                    if (has_locked_keys && draws_copy && cfg_copy) {
                        std::vector<uint8_t> mask_u8;
                        size_t sel_draws = 0u, sel_px = 0u;
                        sm_replay_tap_build_locked_mask(draw_ids.data(), px_cnt, *draws_copy, *cfg_copy,
                                                        mask_u8, sel_draws, sel_px);
                        if (!write_mask(mask_u8)) return false;
                        printf("[smrast_replay --tap] Locked-Mask f%06llu (rp=%u): matched=%zu draws (%zu px)\n",
                               (unsigned long long)fid, id_rp, sel_draws, sel_px);
                        fflush(stdout);
                    }
                }
                return true;
            });
        return true;
    }

    std::vector<uint32_t> draw_ids(px_cnt, SM_REPLAY_TAP_NO_DRAW);
    sm_replay_tap_unpack_id_rgba8(rb_ptr, px_cnt, draw_ids.data());
    if (opt_out_draw_ids) {
        *opt_out_draw_ids = std::move(draw_ids);
        return true;
    }

    // Write DrawID SMTAP01 .bin + optional preview .ppm (fmt=98 = R32_UINT)
    char bpath[512];
    snprintf(bpath, sizeof(bpath), "%s/f%06llu_rp%03u_gbuf_drawid_fmt98.bin",
             tap_dir.c_str(), (unsigned long long)tap_frame.fid, tap_frame.id_target_rp);
    smrast::tap::emit_tap_raw_plane(tap_writer, bpath, tap_frame.fid, tap_frame.id_target_rp,
                                    SM_REPLAY_TAP_ATT_DRAWID, tap_id_w, tap_id_h,
                                    (uint32_t)VK_FORMAT_R32_UINT, 4u, draw_ids.data(), px_cnt * sizeof(uint32_t));
    if (tap_cfg.export_previews) {
        char ppath[512];
        snprintf(ppath, sizeof(ppath), "%s/f%06llu_rp%03u_gbuf_drawid.ppm",
                 tap_dir.c_str(), (unsigned long long)tap_frame.fid, tap_frame.id_target_rp);
        std::string ps(ppath);
        auto ids_copy = std::make_shared<std::vector<uint32_t>>(draw_ids);
        auto draws_copy = std::make_shared<std::vector<SmReplayTapDrawMeta>>(tap_frame.draws);
        const uint32_t pw = tap_id_w, ph = tap_id_h;
        const size_t acct = ids_copy->size() * sizeof(uint32_t) + draws_copy->size() * sizeof(SmReplayTapDrawMeta);
        tap_writer.enqueue_custom(ps, acct, [ps, pw, ph, ids_copy, draws_copy](std::string& err, uint64_t& bytes) -> bool {
            if (!sm_replay_tap_write_stable_id_ppm(ps, pw, ph, ids_copy->data(), *draws_copy)) {
                err = "sm_replay_tap_write_stable_id_ppm(" + ps + ") failed";
                return false;
            }
            bytes = (uint64_t)pw * (uint64_t)ph * 3ull + 16ull;
            return true;
        });
    }

    // Run Auto-ROI foreground selection OR Locked-Key exact player mask generation (synchronous Dual-Hide path)
    if (tap_cfg.auto_roi_enabled) {
        std::unique_ptr<float[]> depth_f32;
        const float* depth_ptr = nullptr;
        if (tap_frame.id_depth_copy_idx < tap_frame.copies.size() && tap_staging_ptr) {
            const auto& dc = tap_frame.copies[tap_frame.id_depth_copy_idx];
            if (dc.w == tap_id_w && dc.h == tap_id_h) {
                depth_f32.reset(new float[px_cnt]);
                if (tap_convert_depth_roi_to_f32(tap_staging_ptr + dc.staging_off, dc.bytes, dc.fmt, dc.w, dc.h,
                                                 tap_cfg.roi_x0, tap_cfg.roi_y0, tap_cfg.roi_x1, tap_cfg.roi_y1,
                                                 depth_f32.get())) {
                    depth_ptr = depth_f32.get();
                }
            }
        }
        std::vector<uint8_t> mask_u8;
        SmReplayTapAutoRoiResult rr = sm_replay_tap_auto_roi_select(
            draw_ids.data(), depth_ptr, tap_id_w, tap_id_h,
            tap_cfg.roi_x0, tap_cfg.roi_y0, tap_cfg.roi_x1, tap_cfg.roi_y1,
            tap_cfg.roi_min_z, tap_cfg.roi_min_px, tap_cfg.roi_min_pct,
            tap_frame.auto_skip_draws, &mask_u8);

        // Propagate selected mesh signatures to shadow/secondary passes if enabled.
        // Note: DX12 indirect draws share a single global mega-VB at offset 0, so for indirect/mesh
        // draws ONLY propagate exact (indirect_buf, offset) ind_key; for direct draws prefer ib_key!
        if (tap_cfg.hide_propagate_mesh && !tap_frame.auto_skip_draws.empty()) {
            for (const auto& dm : tap_frame.draws) {
                if (tap_frame.auto_skip_draws.count(dm.draw_id)) {
                    if (dm.indexed >= 2u) {
                        if (dm.ind_key) tap_frame.auto_skip_ind.insert(dm.ind_key);
                    } else if (dm.ib_key) {
                        tap_frame.auto_skip_ib.insert(dm.ib_key);
                    } else if (dm.vb0_key) {
                        tap_frame.auto_skip_vb0.insert(dm.vb0_key);
                    }
                }
            }
        }
        // Write binary Player Mask (.bin + .ppm)
        if (mask_u8.size() == px_cnt) {
            char mpath[512];
            snprintf(mpath, sizeof(mpath), "%s/f%06llu_player_mask.bin", tap_dir.c_str(), (unsigned long long)tap_frame.fid);
            SmReplayTapFileHeader mhdr{SM_REPLAY_TAP_MAGIC, tap_frame.fid, tap_frame.id_target_rp,
                SM_REPLAY_TAP_ATT_MASK, tap_id_w, tap_id_h, (uint32_t)VK_FORMAT_R8_UNORM, 1u};
            std::vector<uint8_t> mhbytes(sizeof(mhdr));
            std::memcpy(mhbytes.data(), &mhdr, sizeof(mhdr));
            if (tap_cfg.export_previews) {
                auto mcopy = std::make_shared<std::vector<uint8_t>>(mask_u8);
                tap_writer.enqueue_atomic_binary(mpath, std::move(mhbytes), std::move(mask_u8));
                snprintf(mpath, sizeof(mpath), "%s/f%06llu_player_mask.ppm", tap_dir.c_str(), (unsigned long long)tap_frame.fid);
                std::string ps(mpath);
                const uint32_t pw = tap_id_w, ph = tap_id_h;
                tap_writer.enqueue_custom(ps, mcopy->size(), [ps, pw, ph, mcopy](std::string& err, uint64_t& bytes) -> bool {
                    if (!sm_replay_tap_write_preview_ppm(ps, pw, ph, (uint32_t)VK_FORMAT_R8_UNORM,
                                                         SM_REPLAY_TAP_ATT_MASK, mcopy->data(), mcopy->size())) {
                        err = "sm_replay_tap_write_preview_ppm(" + ps + ") failed";
                        return false;
                    }
                    bytes = (uint64_t)pw * (uint64_t)ph * 3ull + 16ull;
                    return true;
                });
            } else {
                tap_writer.enqueue_atomic_binary(mpath, std::move(mhbytes), std::move(mask_u8));
            }
        }
        printf("[smrast_replay --tap] Auto-ROI f%06llu (rp=%u, roi=%u,%u-%u,%u min_z=%.4f): selected=%zu draws (%zu px, prop_vb=%zu prop_ib=%zu prop_ind=%zu)\n",
               (unsigned long long)tap_frame.fid, tap_frame.id_target_rp,
               tap_cfg.roi_x0, tap_cfg.roi_y0, tap_cfg.roi_x1, tap_cfg.roi_y1, tap_cfg.roi_min_z,
               rr.selected_draws, rr.selected_pixels,
               tap_frame.auto_skip_vb0.size(), tap_frame.auto_skip_ib.size(), tap_frame.auto_skip_ind.size());
        fflush(stdout);
    } else if (has_locked_keys) {
        std::vector<uint8_t> mask_u8;
        size_t sel_draws = 0u, sel_px = 0u;
        sm_replay_tap_build_locked_mask(draw_ids.data(), px_cnt, tap_frame.draws, tap_cfg,
                                        mask_u8, sel_draws, sel_px);
        if (mask_u8.size() == px_cnt) {
            char mpath[512];
            snprintf(mpath, sizeof(mpath), "%s/f%06llu_player_mask.bin", tap_dir.c_str(), (unsigned long long)tap_frame.fid);
            SmReplayTapFileHeader mhdr{SM_REPLAY_TAP_MAGIC, tap_frame.fid, tap_frame.id_target_rp,
                SM_REPLAY_TAP_ATT_MASK, tap_id_w, tap_id_h, (uint32_t)VK_FORMAT_R8_UNORM, 1u};
            std::vector<uint8_t> mhbytes(sizeof(mhdr));
            std::memcpy(mhbytes.data(), &mhdr, sizeof(mhdr));
            if (tap_cfg.export_previews) {
                auto mcopy = std::make_shared<std::vector<uint8_t>>(mask_u8);
                tap_writer.enqueue_atomic_binary(mpath, std::move(mhbytes), std::move(mask_u8));
                snprintf(mpath, sizeof(mpath), "%s/f%06llu_player_mask.ppm", tap_dir.c_str(), (unsigned long long)tap_frame.fid);
                std::string ps(mpath);
                const uint32_t pw = tap_id_w, ph = tap_id_h;
                tap_writer.enqueue_custom(ps, mcopy->size(), [ps, pw, ph, mcopy](std::string& err, uint64_t& bytes) -> bool {
                    if (!sm_replay_tap_write_preview_ppm(ps, pw, ph, (uint32_t)VK_FORMAT_R8_UNORM,
                                                         SM_REPLAY_TAP_ATT_MASK, mcopy->data(), mcopy->size())) {
                        err = "sm_replay_tap_write_preview_ppm(" + ps + ") failed";
                        return false;
                    }
                    bytes = (uint64_t)pw * (uint64_t)ph * 3ull + 16ull;
                    return true;
                });
            } else {
                tap_writer.enqueue_atomic_binary(mpath, std::move(mhbytes), std::move(mask_u8));
            }
        }
        printf("[smrast_replay --tap] Locked-Mask f%06llu (rp=%u): matched=%zu draws (%zu px)\n",
               (unsigned long long)tap_frame.fid, tap_frame.id_target_rp, sel_draws, sel_px);
        fflush(stdout);
    }
    return true;
}

bool VkReplayEngine::tap_run_hide_pass(uint64_t iid, uint32_t w, uint32_t h, VkFormat fmt, const std::string& tap_dir) {
    size_t total_cbs = 0;
    for (const auto& sr : tap_frame.frame_submits) total_cbs += sr.cbs.size();
    if (total_cbs == 0) return false;

    VkCommandPool h_pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, qf_idx};
    if (CreateCommandPool(dev, &pci, nullptr, &h_pool) != VK_SUCCESS || !h_pool) return false;
    std::vector<VkCommandBuffer> h_cbs(total_cbs, VK_NULL_HANDLE);
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, h_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, (uint32_t)total_cbs};
    if (AllocateCommandBuffers(dev, &cbai, h_cbs.data()) != VK_SUCCESS) {
        if (DestroyCommandPool) DestroyCommandPool(dev, h_pool, nullptr);
        return false;
    }

    tap_frame.reset_pass(TapPassMode::HIDE);
    tap_frame.hide_skipped_draws = 0;
    size_t ci = 0;
    std::vector<VkCommandBuffer> batch;
    batch.reserve(16);
    VkFence hfence = VK_NULL_HANDLE;
    if (CreateFence) {
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        CreateFence(dev, &fci, nullptr, &hfence);
    }
    bool hide_submitted = false;
    for (const auto& sr : tap_frame.frame_submits) {
        bool batch_susp = false;
        for (const auto& blob : sr.cbs) {
            if (!blob || ci >= h_cbs.size()) continue;
            VkCommandBuffer cb = h_cbs[ci++];
            batch_susp = record_cb_blob_into(cb, *blob, false);
            batch.push_back(cb);
        }
        if (!batch.empty() && !batch_susp) {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = (uint32_t)batch.size();
            si.pCommandBuffers = batch.data();
            QueueSubmit(q_slots[0], 1, &si, VK_NULL_HANDLE);
            hide_submitted = true;
            batch.clear();
        }
    }
    if (!batch.empty()) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = (uint32_t)batch.size();
        si.pCommandBuffers = batch.data();
        QueueSubmit(q_slots[0], 1, &si, hfence);
        hide_submitted = true;
        batch.clear();
    } else if (hide_submitted && hfence) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        QueueSubmit(q_slots[0], 0, &si, hfence);
    }
    bool hide_done = true;
    if (hide_submitted && hfence && WaitForFences) {
        VkResult wr = WaitForFences(dev, 1, &hfence, VK_TRUE, 10000000000ull);
        if (wr != VK_SUCCESS) {
            hide_done = false;
            sync_faulted = true;
            fprintf(stderr, "[replay] ERROR: tap_run_hide_pass WaitForFences r=%d\n", (int)wr);
            if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
        }
    } else if (hide_submitted) {
        QueueWaitIdle(q_slots[0]);
    }
    if (hide_done) {
        if (hfence && DestroyFence) DestroyFence(dev, hfence, nullptr);
        if (DestroyCommandPool) DestroyCommandPool(dev, h_pool, nullptr);
    }

    char hpath[512];
    snprintf(hpath, sizeof(hpath), "%s/replay_f%06llu_hid.ppm", tap_dir.c_str(), (unsigned long long)tap_frame.fid);
    double hmean = 0.0;
    bool ok = dump_present_ppm(iid, w, h, fmt, hpath, hmean);
    if (ok) {
        printf("[smrast_replay --tap] Hide-Pass f%06llu -> %s (skipped=%llu draws, mean=%.2f)\n",
               (unsigned long long)tap_frame.fid, hpath, (unsigned long long)tap_frame.hide_skipped_draws, hmean);
        fflush(stdout);
    }
    return ok;
}

void VkReplayEngine::tap_finish_frame(uint64_t fid, uint64_t iid, uint32_t w, uint32_t h, VkFormat fmt, const std::string& render_out) {
    if (!tap_frame.active || tap_frame.fid != fid) return;
    const std::string tap_dir = tap_cfg.out_dir.empty() ? render_out : tap_cfg.out_dir;
    mkdir(tap_dir.c_str(), 0755);
    poll_completed_tap_epochs();
    poll_completed_tap_staging();
    poll_completed_present_readbacks();

    // Because dump_present_ppm and tap_staging_ring are pipelined asynchronously on MQ traces,
    // wait on the main thread ONLY when launching dependent ID/Hide/7MRT passes, reading ind_ib_copies,
    // or when no present timeline ticket exists to track tap_frame.copies asynchronously.
    bool frame_gpu_done = (!seen_mq || schedule_single_queue);
    VkSemaphore rsem_ff = readback_sem();
    const bool mq_async_ok = (seen_mq && !schedule_single_queue && WaitSemaphores != nullptr && rsem_ff != VK_NULL_HANDLE);
    const bool have_present_ticket = (mq_async_ok && last_present_fid == fid && last_present_sem_val > 0ull);
    const bool has_skip_filters = !tap_cfg.skip_draws.empty() || !tap_cfg.skip_fs.empty() || !tap_cfg.skip_vs.empty() ||
                                  !tap_cfg.skip_vb0.empty() || !tap_cfg.skip_ib.empty() || !tap_cfg.skip_ind.empty() ||
                                  !tap_cfg.skip_asset_ids.empty();
    // Materialize any still-deferred GBuffer copies (never clobbered by a later pass):
    // copy directly from VkImage -> tap_staging_buf inside record_stg_xfer.
    struct DirectImgXfer {
        VkImage im = VK_NULL_HANDLE;
        uint32_t base_mip = 0u, base_layer = 0u, w = 0u, h = 0u;
        VkImageAspectFlags bar_asp = 0u, cpy_asp = 0u;
        VkImageLayout eff_lay = VK_IMAGE_LAYOUT_UNDEFINED;
        uint64_t off = 0ull;
    };
    std::vector<DirectImgXfer> direct_gbuf_xfers;
    if (tap_frame.deferred_gbuf_cnt > 0u) {
        direct_gbuf_xfers.reserve(tap_frame.deferred_gbuf_cnt);
        for (uint32_t i = 0u; i <= SM_REPLAY_TAP_MAX_MRT; ++i) {
            auto& dg = tap_frame.deferred_gbuf[i];
            if (!dg.active) continue;
            dg.active = false;
            dg.img_id = 0ull;
            auto vit = view_metas.find(dg.req.view_id);
            if (vit == view_metas.end()) continue;
            const ViewMeta& vm = vit->second;
            VkImage im = lookup(imgs, vm.img_id);
            auto imit = img_metas.find(vm.img_id);
            if (!im || imit == img_metas.end() || !imit->second.can_xfer_src || imit->second.samples > 1u) continue;
            const uint32_t cw = std::max(1u, imit->second.w >> vm.base_mip);
            const uint32_t ch = std::max(1u, imit->second.h >> vm.base_mip);
            const VkFormat cfmt = (vm.fmt != VK_FORMAT_UNDEFINED) ? vm.fmt : imit->second.fmt;
            const uint32_t cbpp = sm_replay_tap_format_bpp((uint32_t)cfmt, dg.req.is_depth);
            const uint64_t cbytes = (uint64_t)cw * (uint64_t)ch * (uint64_t)cbpp;
            size_t reuse_idx = SIZE_MAX;
            bool reuse_buf = false;
            uint64_t off = (tap_frame.staging_cursor + 255ull) & ~255ull;
            auto sit = tap_frame.gbuf_copy_slot.find(dg.req.att_idx);
            if (sit != tap_frame.gbuf_copy_slot.end() && sit->second < tap_frame.copies.size()) {
                reuse_idx = sit->second;
                const auto& prev = tap_frame.copies[reuse_idx];
                if (prev.bytes >= cbytes && prev.w == cw && prev.h == ch) {
                    reuse_buf = true;
                    off = prev.staging_off;
                }
            }
            if (!ensure_tap_staging(off + cbytes) || off + cbytes > tap_staging_cap) continue;
            if (!reuse_buf) tap_frame.staging_cursor = off + cbytes;
            VkImageLayout lay = get_img_layout_subres(im, vm.base_mip, vm.base_layer, dg.req.cur_lay);
            if (lay == VK_IMAGE_LAYOUT_UNDEFINED) {
                lay = dg.req.is_depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            }
            direct_gbuf_xfers.push_back({im, vm.base_mip, vm.base_layer, cw, ch,
                tap_full_aspect(cfmt, dg.req.is_depth),
                dg.req.is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, lay, off});
            TapCopyRec cr{};
            cr.rp_idx = dg.req.rp_idx; cr.att_idx = dg.req.att_idx; cr.tag = dg.tag;
            cr.w = cw; cr.h = ch; cr.fmt = cfmt; cr.bpp = cbpp;
            cr.staging_off = off; cr.bytes = cbytes; cr.in_dev_scratch = false;
            if (reuse_idx != SIZE_MAX) {
                tap_frame.copies[reuse_idx] = std::move(cr);
                if (dg.req.is_depth) tap_frame.id_depth_copy_idx = reuse_idx;
            } else {
                const size_t new_idx = tap_frame.copies.size();
                if (dg.req.is_depth) tap_frame.id_depth_copy_idx = new_idx;
                tap_frame.gbuf_copy_slot[dg.req.att_idx] = new_idx;
                tap_frame.copies.push_back(std::move(cr));
            }
        }
        tap_frame.deferred_gbuf_cnt = 0u;
    }
    const uint64_t pre_id_staging_cursor = tap_frame.staging_cursor;
    bool async_inline_id = false;
    uint64_t async_inline_id_off = 0ull;
    if (mq_async_ok && tap_cfg.id_pass_enabled && !tap_cfg.asset_mrt_enabled &&
        !tap_cfg.auto_roi_enabled && !tap_cfg.dual_hide_enabled && !tap_cfg.hide_continuous &&
        !tap_cfg.mask_only && !tap_cfg.export_previews && !has_skip_filters &&
        tap_frame.id_target_rp != UINT32_MAX &&
        tap_frame.inline_draw_only_used && tap_frame.id_target_is_dynamic &&
        tap_frame.inline_draw_only_img != VK_NULL_HANDLE &&
        tap_frame.inline_draw_only_w > 0u && tap_frame.inline_draw_only_h > 0u &&
        tap_frame.id_target_w == tap_frame.inline_draw_only_w &&
        tap_frame.id_target_h == tap_frame.inline_draw_only_h &&
        tap_frame.inline_draw_only_rps.count(tap_frame.id_target_rp) != 0) {
        const uint64_t id_bytes = (uint64_t)tap_frame.inline_draw_only_w * (uint64_t)tap_frame.inline_draw_only_h * 4ull;
        const uint64_t id_off = (tap_frame.staging_cursor + 255ull) & ~255ull;
        if (ensure_tap_staging(id_off + id_bytes) && id_off + id_bytes <= tap_staging_cap) {
            async_inline_id = true;
            async_inline_id_off = id_off;
            tap_frame.staging_cursor = id_off + id_bytes;
        }
    }
    const bool asset_mrt_will_run = (tap_cfg.asset_mrt_enabled && tap_frame.inline_asset_cleared &&
                                     tap_asset_img && tap_asset_draw_img && tap_asset_w > 0 && tap_asset_h > 0);
    const bool async_ind_ib = (mq_async_ok && asset_mrt_will_run && CmdCopyBuffer != nullptr &&
                               !tap_frame.ind_ib_copies.empty() && tap_staging_buf != VK_NULL_HANDLE);
    bool any_dev_scratch_copy = false;
    for (const auto& cr : tap_frame.copies) { if (cr.in_dev_scratch) { any_dev_scratch_copy = true; break; } }
    if (seen_mq && !schedule_single_queue) {
        const bool need_frame_gpu_done =
            (!tap_frame.copies.empty() && !have_present_ticket && !(mq_async_ok && (any_dev_scratch_copy || !direct_gbuf_xfers.empty() || async_inline_id))) ||
            (tap_cfg.id_pass_enabled && !async_inline_id) ||
            tap_cfg.auto_roi_enabled ||
            tap_cfg.dual_hide_enabled ||
            (tap_cfg.asset_mrt_enabled && asset_tag_active && !tap_frame.ind_ib_copies.empty() && !async_ind_ib) ||
            (tap_frame.inline_has_7mrt && !tap_frame.inline_7mrt_shadow_done);
        if (need_frame_gpu_done) {
            if (have_present_ticket) {
                if (last_present_sem_val > last_present_waited_val) {
                    uint64_t tv = last_present_sem_val;
                    VkSemaphoreWaitInfo swi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &rsem_ff, &tv};
                    VkResult wr = WaitSemaphores(dev, &swi, 10000000000ull);
                    if (wr != VK_SUCCESS) {
                        sync_faulted = true;
                        fprintf(stderr, "[replay] ERROR: tap_finish_frame WaitSemaphores r=%d (fid=%llu)\n",
                                (int)wr, (unsigned long long)fid);
                        if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
                        return;
                    }
                    last_present_waited_val = tv;
                }
            } else if (wait_resolved_mq_lanes() != VK_SUCCESS) {
                return;
            }
            frame_gpu_done = true;
        }
    }

    // 1. Write Pass-Map JSON asynchronously (format on worker thread, preserving exact pre-inline-ID staging_mb)
    if (tap_cfg.probe || tap_cfg.gbuf_enabled || tap_cfg.id_pass_enabled || tap_cfg.dual_hide_enabled || tap_cfg.preui_enabled) {
        char jpath[512];
        snprintf(jpath, sizeof(jpath), "%s/pass_map_f%06llu.json", tap_dir.c_str(), (unsigned long long)fid);
        std::string pm_path(jpath);
        const size_t n_copies = tap_frame.copies.size();
        const size_t stg_bytes = (size_t)pre_id_staging_cursor;
        auto rps_copy = std::make_shared<std::vector<SmReplayTapRpLog>>(tap_frame.rps);
        tap_writer.enqueue_custom(pm_path, 65536u, [this, pm_path, fid, rps_copy = std::move(rps_copy), n_copies, stg_bytes](
                                      std::string& err, uint64_t& out_b) mutable -> bool {
            std::string txt = sm_replay_tap_format_pass_map_json(fid, *rps_copy, n_copies, stg_bytes);
            rps_copy.reset();
            const bool ok = smrast::tap::write_file_atomic(
                pm_path, reinterpret_cast<const uint8_t*>(txt.data()), txt.size(), nullptr, 0u, tap_writer.next_seq(), err);
            if (ok) out_b = txt.size();
            return ok;
        });
    }

    // 2. Write Pass-1 staged GBuffer & Pre-UI planes (.bin + optional .ppm preview) directly from tap_staging_ring
    // via AsyncTapWriter workers (zero main-thread memcpy; GPU-gated asynchronously via PendingTapStaging).
    bool inline_id_handled_async = false;
    if ((tap_staging_ptr || any_dev_scratch_copy || tap_frame.has_dev_scratch_copies) && (!tap_frame.copies.empty() || async_inline_id)) {
        struct GbufRpSummary { uint32_t w = 0u, h = 0u, color_cnt = 0u; uint32_t fmts[SM_REPLAY_TAP_MAX_MRT]{}; };
        std::unordered_map<uint32_t, GbufRpSummary> gbuf_rp_info;
        for (const auto& cr : tap_frame.copies) {
            if (cr.att_idx < SM_REPLAY_TAP_MAX_MRT) {
                auto& gs = gbuf_rp_info[cr.rp_idx];
                gs.w = cr.w; gs.h = cr.h;
                if (cr.att_idx + 1u > gs.color_cnt) gs.color_cnt = cr.att_idx + 1u;
                gs.fmts[cr.att_idx] = (uint32_t)cr.fmt;
            }
        }
        bool has_normal_copy = false;
        TapCopyRec normal_copy{};
        uint32_t primary_gbuf_rp = UINT32_MAX;
        uint32_t primary_gbuf_w = 0u, primary_gbuf_h = 0u, gbuf_color_cnt = 0u;
        uint32_t gbuf_color_fmts[SM_REPLAY_TAP_MAX_MRT]{};
        for (const auto& kv : gbuf_rp_info) {
            const uint32_t rpi = kv.first;
            const auto& gs = kv.second;
            if (tap_cfg.gbuf_rp >= 0 && static_cast<int32_t>(rpi) != tap_cfg.gbuf_rp) continue;
            const uint64_t area = static_cast<uint64_t>(gs.w) * gs.h;
            const uint64_t best_area = static_cast<uint64_t>(primary_gbuf_w) * primary_gbuf_h;
            const bool better = (primary_gbuf_rp == UINT32_MAX) ||
                                (area > best_area) ||
                                (area == best_area && gs.color_cnt > gbuf_color_cnt) ||
                                (area == best_area && gs.color_cnt == gbuf_color_cnt && rpi > primary_gbuf_rp);
            if (better) {
                primary_gbuf_rp = rpi;
                primary_gbuf_w = gs.w; primary_gbuf_h = gs.h;
                gbuf_color_cnt = gs.color_cnt;
                memcpy(gbuf_color_fmts, gs.fmts, sizeof(gbuf_color_fmts));
            }
        }

        // Universal SPIR-V IR GBuffer Normal MRT Auto-Detection:
        // Vote across the primary GBuffer RP (and matching full-res buckets), rejecting packed nonlinear velocity!
        if (tap_cfg.gbuf_rp < 0 && primary_gbuf_rp != UINT32_MAX &&
            tap_frame.id_depth_copy_idx < tap_frame.copies.size()) {
            auto& dcr = tap_frame.copies[(size_t)tap_frame.id_depth_copy_idx];
            if (dcr.att_idx == SM_REPLAY_TAP_ATT_DEPTH && dcr.w == primary_gbuf_w && dcr.h == primary_gbuf_h) {
                dcr.rp_idx = primary_gbuf_rp;
            }
        }
        if (tap_cfg.gbuf_enabled && primary_gbuf_rp != UINT32_MAX && gbuf_color_cnt > 0u && !tap_fs_normal_info.empty()) {
            uint32_t normal_votes[SM_REPLAY_TAP_MAX_MRT]{};
            uint32_t vel_votes[SM_REPLAY_TAP_MAX_MRT]{};
            uint64_t primary_dep_id = tap_frame.id_target_dep_img_id;
            uint64_t primary_col0_id = tap_frame.id_target_col0_img_id;
            for (const auto& rpl : tap_frame.rps) {
                if (rpl.rp_idx == primary_gbuf_rp) {
                    if (primary_dep_id == 0ull) primary_dep_id = rpl.dep_img_id;
                    if (primary_col0_id == 0ull) primary_col0_id = rpl.col0_img_id;
                    break;
                }
            }
            std::unordered_set<uint32_t> primary_gbuf_rps;
            primary_gbuf_rps.insert(primary_gbuf_rp);
            for (const auto& rpl : tap_frame.rps) {
                if (!sm_replay_tap_is_gbuf_candidate(rpl, tap_cfg)) continue;
                if (rpl.rp_idx > primary_gbuf_rp) continue;
                if (rpl.width != primary_gbuf_w || rpl.height != primary_gbuf_h) continue;
                const bool same_dep = (primary_dep_id != 0ull && rpl.dep_img_id == primary_dep_id);
                const bool same_col0 = (primary_col0_id != 0ull && rpl.col0_img_id == primary_col0_id);
                if (!same_dep && !same_col0) continue;
                primary_gbuf_rps.insert(rpl.rp_idx);
            }
            for (const auto& d : tap_frame.draws) {
                if (!primary_gbuf_rps.count(d.rp_idx) || d.fs_hash == 0ull) continue;
                auto fit = tap_fs_normal_info.find(d.fs_hash);
                if (fit == tap_fs_normal_info.end()) continue;
                const auto& ni = fit->second;
                if (ni.normal_loc >= 0 && ni.normal_loc < (int32_t)SM_REPLAY_TAP_MAX_MRT) {
                    normal_votes[ni.normal_loc]++;
                }
                for (uint32_t k = 0; k < SM_REPLAY_TAP_MAX_MRT; ++k) {
                    if (ni.is_packed_velocity[k]) vel_votes[k]++;
                }
            }
            int32_t best_norm_att = -1;
            uint32_t best_norm_v = 0u;
            for (uint32_t k = 0; k < gbuf_color_cnt && k < SM_REPLAY_TAP_MAX_MRT; ++k) {
                if (normal_votes[k] > best_norm_v && normal_votes[k] > vel_votes[k]) {
                    best_norm_v = normal_votes[k];
                    best_norm_att = (int32_t)k;
                }
            }
            char mpath[512];
            snprintf(mpath, sizeof(mpath), "%s/f%06llu_gbuf_meta.json", tap_dir.c_str(), (unsigned long long)fid);
            tap_writer.enqueue_atomic_text(
                mpath, sm_replay_tap_format_gbuf_meta_json(fid, best_norm_att, normal_votes, vel_votes,
                                                           gbuf_color_cnt, gbuf_color_fmts,
                                                           primary_gbuf_rp, primary_gbuf_w, primary_gbuf_h));
            if (best_norm_att >= 0) {
                for (const auto& cr : tap_frame.copies) {
                    if (cr.rp_idx == primary_gbuf_rp && (int32_t)cr.att_idx == best_norm_att) {
                        has_normal_copy = true;
                        normal_copy = cr;
                        break;
                    }
                }
            }
        }
        const uint32_t stg_slot = tap_staging_idx;
        PendingTapStaging& ps = tap_staging_pending[stg_slot];
        ps = PendingTapStaging{};
        ps.pending = true;
        ps.fid = fid;
        ps.wait_sem_val = (frame_gpu_done || !have_present_ticket) ? 0ull : last_present_sem_val;
        ps.export_previews = tap_cfg.export_previews;
        ps.tap_dir = tap_dir;
        ps.copies.clear();
        ps.copies.reserve(tap_frame.copies.size());
        for (const auto& cr : tap_frame.copies) {
            if (tap_cfg.preui_rp < 0 && cr.att_idx == SM_REPLAY_TAP_ATT_PREUI &&
                primary_gbuf_rp != UINT32_MAX && cr.rp_idx <= primary_gbuf_rp) {
                continue;
            }
            ps.copies.push_back(cr);
        }
        ps.has_normal_copy = has_normal_copy;
        ps.normal_copy = std::move(normal_copy);
        if (async_inline_id) {
            ps.has_inline_id = true;
            ps.inline_id_rp = tap_frame.id_target_rp;
            ps.inline_id_w = tap_frame.inline_draw_only_w;
            ps.inline_id_h = tap_frame.inline_draw_only_h;
            ps.inline_id_off = async_inline_id_off;
        }
        auto& dss = tap_dev_scratch[tap_dev_scratch_idx & 1u];
        std::vector<VkBufferCopy> dev_copies;
        uint64_t max_dev_end = 0ull;
        bool ds_copy_ok = true;
        if ((any_dev_scratch_copy || tap_frame.has_dev_scratch_copies)) {
            stat_tap_dev_scratch_frames++;
            stat_tap_dev_scratch_overwrites += tap_frame.overwrite_count;
            if (dss.buf && CmdCopyBuffer) {
                dev_copies.reserve(ps.copies.size() + 1u);
                auto add_dev_copy = [&](const TapCopyRec& cr) {
                    if (!cr.in_dev_scratch || cr.bytes == 0ull) return;
                    for (const auto& ex : dev_copies) {
                        if (ex.srcOffset == cr.staging_off && ex.size == cr.bytes) return;
                    }
                    dev_copies.push_back({cr.staging_off, cr.staging_off, cr.bytes});
                    if (cr.staging_off + cr.bytes > max_dev_end) max_dev_end = cr.staging_off + cr.bytes;
                };
                for (const auto& cr : ps.copies) add_dev_copy(cr);
                if (ps.has_normal_copy) add_dev_copy(ps.normal_copy);
            }
        }
        if (!dev_copies.empty() && (!ensure_tap_staging(max_dev_end) || max_dev_end > tap_staging_cap)) {
            ds_copy_ok = false;
            ps.faulted = true;
            sync_faulted = true;
            fprintf(stderr, "[replay] ERROR: tap_dev_scratch flush ensure_tap_staging(%llu) failed (fid=%llu)\n",
                    (unsigned long long)max_dev_end, (unsigned long long)fid);
        }
        const bool need_stg_xfer = ds_copy_ok && (!dev_copies.empty() || !direct_gbuf_xfers.empty() || async_inline_id);
        if (need_stg_xfer) {
            VkBuffer dst_stg = tap_staging_buf;
            const bool id_written = tap_frame.inline_draw_cleared;
            VkImage id_im = tap_frame.inline_draw_only_img;
            const uint32_t id_w = tap_frame.inline_draw_only_w, id_h = tap_frame.inline_draw_only_h;
            auto record_stg_xfer = [&](VkCommandBuffer cbuf) {
                if (!dev_copies.empty()) {
                    VkMemoryBarrier bmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
                    CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       0, 1u, &bmb, 0, nullptr, 0, nullptr);
                    CmdCopyBuffer(cbuf, dss.buf, dst_stg, (uint32_t)dev_copies.size(), dev_copies.data());
                }
                if (!direct_gbuf_xfers.empty()) {
                    VkImageMemoryBarrier pre[SM_REPLAY_TAP_MAX_MRT + 1u]{};
                    VkImageMemoryBarrier post[SM_REPLAY_TAP_MAX_MRT + 1u]{};
                    uint32_t nb = 0u;
                    for (const auto& dx : direct_gbuf_xfers) {
                        if (dx.eff_lay == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) continue;
                        bool dup = false;
                        for (uint32_t j = 0u; j < nb; ++j) {
                            if (pre[j].image == dx.im && pre[j].subresourceRange.baseMipLevel == dx.base_mip &&
                                pre[j].subresourceRange.baseArrayLayer == dx.base_layer) { dup = true; break; }
                        }
                        if (dup) continue;
                        pre[nb] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                            dx.eff_lay, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, dx.im,
                            {dx.bar_asp, dx.base_mip, 1u, dx.base_layer, 1u}};
                        post[nb] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dx.eff_lay,
                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, dx.im,
                            {dx.bar_asp, dx.base_mip, 1u, dx.base_layer, 1u}};
                        nb++;
                    }
                    if (nb > 0u) {
                        CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                           0, 0, nullptr, 0, nullptr, nb, pre);
                    }
                    for (const auto& dx : direct_gbuf_xfers) {
                        VkBufferImageCopy reg{};
                        reg.bufferOffset = dx.off;
                        reg.imageSubresource = {dx.cpy_asp, dx.base_mip, dx.base_layer, 1u};
                        reg.imageExtent = {dx.w, dx.h, 1u};
                        CmdCopyImageToBuffer(cbuf, dx.im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_stg, 1u, &reg);
                    }
                    if (nb > 0u) {
                        CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                           0, 0, nullptr, 0, nullptr, nb, post);
                    }
                }
                if (async_inline_id) {
                    VkImageMemoryBarrier to_src{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                        id_written ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, id_im,
                        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                    CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       0, 0, nullptr, 0, nullptr, 1u, &to_src);
                    VkBufferImageCopy reg{};
                    reg.bufferOffset = async_inline_id_off;
                    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    reg.imageExtent = {id_w, id_h, 1};
                    CmdCopyImageToBuffer(cbuf, id_im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_stg, 1u, &reg);
                }
            };
            const bool must_sync_stg = (!mq_async_ok || tap_cfg.auto_roi_enabled || tap_cfg.dual_hide_enabled ||
                                        (tap_cfg.id_pass_enabled && !async_inline_id));
            if (mq_async_ok && !must_sync_stg) {
                auto ticket = submit_mq_readback_cmd(record_stg_xfer, /*wait_all_lanes=*/!frame_gpu_done);
                if (ticket) {
                    ps.wait_sem_val = *ticket;
                    if (!dev_copies.empty()) dss.last_rb_ticket = *ticket;
                    if (tap_rb_sem && (!direct_gbuf_xfers.empty() || async_inline_id)) {
                        require_render_rb_wait(*ticket);
                        bool need_up_w = false;
                        for (const auto& dx : direct_gbuf_xfers) {
                            auto& prev_t = present_img_rb_ticket[dx.im];
                            if (*ticket > prev_t) prev_t = *ticket;
                            if (dx.eff_lay != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
                                dx.eff_lay != VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL &&
                                dx.eff_lay != VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL &&
                                dx.eff_lay != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
                                dx.eff_lay != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
                                dx.eff_lay != VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
                                need_up_w = true;
                            }
                        }
                        if (need_up_w) require_upload_rb_wait(*ticket);
                    }
                    if (async_inline_id) {
                        inline_id_handled_async = true;
                        tap_id_w = id_w; tap_id_h = id_h;
                        printf("[smrast_replay --tap] ID-Pass f%06llu: inline draw-id MRT %zu RP(s) (draws=%llu, id_pipes=%llu ok/%llu fail) on %ux%u depth fmt=%d\n",
                               (unsigned long long)fid, tap_frame.inline_draw_only_rps.size(),
                               (unsigned long long)tap_frame.inline_id_draws,
                               (unsigned long long)tap_frame.id_pipes_ok, (unsigned long long)tap_frame.id_pipes_fail,
                               id_w, id_h, (int)tap_frame.id_target_depth_fmt);
                    }
                } else {
                    ps.pending = false;
                    sync_faulted = true;
                }
            } else {
                ResetCommandBuffer(aux_cb, 0);
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                BeginCommandBuffer(aux_cb, &bi);
                record_stg_xfer(aux_cb);
                EndCommandBuffer(aux_cb);
                if (submit_aux_cb_wait(q_slots[0]) == VK_SUCCESS) {
                    ps.wait_sem_val = 0ull;
                    if (async_inline_id) inline_id_handled_async = true;
                } else {
                    ps.pending = false;
                }
            }
        }
        sm_update_dev_scratch_hysteresis(resource_plan.allow_dev_scratch, tap_frame.overwrite_count,
                                         tap_dev_scratch_active, tap_dev_scratch_idle_streak);
        tap_staging_dirty = true;
        if (ds_copy_ok) {
            tap_staging_gpu_unwaited = (ps.pending && ps.wait_sem_val > last_present_waited_val);
            if (ps.pending && ps.wait_sem_val <= last_present_waited_val) {
                (void)harvest_pending_tap_staging(stg_slot);
            } else {
                poll_completed_tap_staging();
            }
        }
    } else if (tap_staging_dirty) {
        tap_staging_gpu_unwaited = !frame_gpu_done;
    }

    // 3. Track B Single-Pass Inline Pixel-Level Asset Provenance + DrawID MRT readback (zero heuristics!)
    bool draws_jsonl_deferred = false;
    if (tap_cfg.asset_mrt_enabled && tap_frame.inline_asset_cleared && tap_asset_img && tap_asset_draw_img && tap_asset_w > 0 && tap_asset_h > 0) {
        // For 7-MRT BasePasses (nc==7, e.g. UE4/UE5 on DX11/DX12), maxColorAttachments==8 allows only
        // the [7] Asset-MRT inline; recover exact per-pixel draw_ids via our 1-attachment depth-equal ID-Pass!
        std::vector<uint32_t> draw_ids_7mrt;
        if (tap_frame.inline_has_7mrt && !tap_frame.inline_7mrt_shadow_done) {
            tap_run_id_pass_and_roi(tap_dir, &draw_ids_7mrt);
        }
        const size_t px_cnt = (size_t)tap_asset_w * (size_t)tap_asset_h;
        const VkDeviceSize asset_bytes = (VkDeviceSize)px_cnt * 16ull;
        const VkDeviceSize draw_bytes = (VkDeviceSize)px_cnt * 4ull;
        const VkDeviceSize draw_off = (asset_bytes + 63ull) & ~63ull;
        // Collect unique full-res GPU RT provenance slices populated by BDA Render-Graph Taint
        struct RtCopyItem { uint32_t base_word = 0u; VkDeviceSize rb_off = 0ull; };
        std::vector<RtCopyItem> rt_copies;
        std::unordered_map<uint32_t, VkDeviceSize> slice_to_rb_off;
        VkDeviceSize total_rb_bytes = (draw_off + draw_bytes + 63ull) & ~63ull;
        if (taint_ready && taint_img_prov_buf && !taint_dirty_imgs.empty()) {
            for (uint64_t diid : taint_dirty_imgs) {
                auto sit = taint_img_slices.find(diid);
                if (sit == taint_img_slices.end()) continue;
                const TaintImgSlice& sl = sit->second;
                if (sl.base_word == 0u || sl.w != tap_asset_w || sl.h != tap_asset_h) continue;
                if (slice_to_rb_off.find(sl.base_word) == slice_to_rb_off.end()) {
                    slice_to_rb_off[sl.base_word] = total_rb_bytes;
                    rt_copies.push_back({sl.base_word, total_rb_bytes});
                    total_rb_bytes += ((VkDeviceSize)px_cnt * 4ull + 63ull) & ~63ull;
                }
            }
        }
        // Collect amortized O(1) unseen IB slices (head<=256 + tail<=64 indices, <=1280 B each) for this frame
        std::vector<PendingDrawIbRec> pending_ib_draws;
        std::vector<PendingIndIbRec> pending_ind_ib;
        std::vector<VkBufferCopy> ind_ib_rb_copies;
        std::vector<IbMissCopyRec> ib_miss_copies;
        std::unordered_set<IbSliceKey, IbSliceKeyHash> ib_miss_seen;
        if (asset_tag_active && (!tap_frame.ind_ib_copies.empty() || !tap_frame.direct_gpu_ib_draws.empty())) {
            pending_ib_draws.reserve(tap_frame.ind_ib_copies.size() + tap_frame.direct_gpu_ib_draws.size());
            for (const auto& dr : tap_frame.direct_gpu_ib_draws) {
                if (dr.draw_vec_idx < tap_frame.draws.size() && dr.idx_cnt >= 3u) {
                    pending_ib_draws.push_back({dr.draw_vec_idx, {dr.ib_buf_id, dr.byte_off, dr.idx_cnt, dr.ib_type & 1u, get_buf_content_ver(dr.ib_buf_id)}});
                }
            }
            if (!frame_gpu_done && async_ind_ib && tap_staging_buf != VK_NULL_HANDLE) {
                VkDeviceSize dst_off = (total_rb_bytes + 15ull) & ~15ull;
                pending_ind_ib.reserve(tap_frame.ind_ib_copies.size());
                for (const auto& ic : tap_frame.ind_ib_copies) {
                    if (ic.draw_vec_idx >= tap_frame.draws.size() || ic.staging_off + 20ull > tap_staging_cap) continue;
                    pending_ind_ib.push_back({ic.draw_vec_idx, ic.ib_buf_id, ic.ib_off, ic.ib_type,
                                              get_buf_content_ver(ic.ib_buf_id), dst_off});
                    if (!ind_ib_rb_copies.empty() &&
                        ind_ib_rb_copies.back().srcOffset + ind_ib_rb_copies.back().size == ic.staging_off &&
                        ind_ib_rb_copies.back().dstOffset + ind_ib_rb_copies.back().size == dst_off) {
                        ind_ib_rb_copies.back().size += 20ull;
                    } else {
                        ind_ib_rb_copies.push_back({ic.staging_off, dst_off, 20ull});
                    }
                    dst_off += 20ull;
                }
                if (!ind_ib_rb_copies.empty()) total_rb_bytes = (dst_off + 15ull) & ~15ull;
            } else if (tap_staging_ptr) {
                for (const auto& ic : tap_frame.ind_ib_copies) {
                    if (ic.draw_vec_idx >= tap_frame.draws.size()) continue;
                    if (ic.staging_off + 20ull > tap_staging_cap) continue;
                    uint32_t w[5]{};
                    std::memcpy(w, tap_staging_ptr + ic.staging_off, 20u);
                    const uint32_t idx_cnt = w[0], inst_cnt = w[1], first_idx = w[2];
                    if (idx_cnt < 3u || inst_cnt == 0u) continue;
                    const uint32_t tbit = (ic.ib_type == 1u) ? 1u : 0u;
                    const uint64_t boff = ic.ib_off + (uint64_t)first_idx * (tbit ? 4ull : 2ull);
                    pending_ib_draws.push_back({ic.draw_vec_idx, {ic.ib_buf_id, boff, idx_cnt, tbit, get_buf_content_ver(ic.ib_buf_id)}});
                }
            }
            for (const auto& pd : pending_ib_draws) {
                auto cit = ib_slice_cache.find(pd.key);
                if (cit != ib_slice_cache.end()) {
                    auto& dm = tap_frame.draws[pd.draw_vec_idx];
                    apply_ib_tag_to_draw(dm, cit->second);
                    continue;
                }
                if (!ib_miss_seen.insert(pd.key).second) continue;
                VkBuffer vk_ib = lookup(bufs, pd.key.ib_id);
                auto bsit = buf_sizes.find(pd.key.ib_id);
                const uint64_t elem_sz = pd.key.idx_type ? 4ull : 2ull;
                const uint64_t need_ib = (uint64_t)pd.key.idx_cnt * elem_sz;
                if (!vk_ib || bsit == buf_sizes.end() || pd.key.byte_off > bsit->second || need_ib > bsit->second - pd.key.byte_off) {
                    continue;
                }
                const uint32_t head_n = std::min<uint32_t>(pd.key.idx_cnt, 256u);
                const uint32_t tail_start = (pd.key.idx_cnt > 256u) ? std::max<uint32_t>(256u, pd.key.idx_cnt - 64u) : pd.key.idx_cnt;
                const uint32_t tail_n = pd.key.idx_cnt - tail_start;
                const VkDeviceSize copy_bytes = (VkDeviceSize)(head_n + tail_n) * elem_sz;
                ib_miss_copies.push_back({pd.key, vk_ib, head_n, tail_start, tail_n, total_rb_bytes});
                total_rb_bytes += (copy_bytes + 15ull) & ~15ull;
            }
        }
        struct IndIbSnapRec { uint64_t buf_id; VkBuffer vk_buf; VkDeviceSize sz; VkDeviceSize rb_off; };
        std::vector<IndIbSnapRec> ind_ib_snap_copies;
        if (!pending_ind_ib.empty() && !tap_dyn_ind_ib_bufs.empty()) {
            std::unordered_set<uint64_t> snap_seen;
            VkDeviceSize snap_tot = 0ull;
            for (const auto& pi : pending_ind_ib) {
                if (pi.ib_buf_id == 0ull || tap_dyn_ind_ib_bufs.count(pi.ib_buf_id) == 0u) continue;
                if (!snap_seen.insert(pi.ib_buf_id).second) continue;
                VkBuffer vk_ib = lookup(bufs, pi.ib_buf_id);
                auto bsi = buf_sizes.find(pi.ib_buf_id);
                if (!vk_ib || bsi == buf_sizes.end() || bsi->second == 0ull || bsi->second > (16ull << 20)) continue;
                if (snap_tot + bsi->second > (32ull << 20)) continue;
                const VkDeviceSize soff = (total_rb_bytes + 255ull) & ~255ull;
                ind_ib_snap_copies.push_back({pi.ib_buf_id, vk_ib, bsi->second, soff});
                total_rb_bytes = soff + bsi->second;
                snap_tot += bsi->second;
            }
        }
        if (rotate_readback_slot() && ensure_readback(total_rb_bytes)) {
            const uint32_t red_slot = rb_ring_idx;
            const bool run_gpu_reduce = ensure_tap_gpu_reducer(red_slot) && tap_reduce_ptr[red_slot] != nullptr;
            auto record_asset_rb = [&](VkCommandBuffer cbuf) {
                VkImageMemoryBarrier bs[2]{};
                VkImage ims[2] = {tap_asset_img, tap_asset_draw_img};
                if (run_gpu_reduce) {
                    for (uint32_t i = 0; i < 2u; ++i) {
                        bs[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, ims[i],
                            {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                    }
                    // Zero 32B header (except table_mask at offset 12), fill keys[] with 0xFFFFFFFF and counts[] with 0
                    CmdFillBuffer(cbuf, tap_reduce_buf[red_slot], 0, 12ull, 0u);
                    CmdFillBuffer(cbuf, tap_reduce_buf[red_slot], 12ull, 4ull, kTapReduceSlots - 1u);
                    CmdFillBuffer(cbuf, tap_reduce_buf[red_slot], 16ull, 16ull, 0u);
                    CmdFillBuffer(cbuf, tap_reduce_buf[red_slot], kTapReduceKeysOff, kTapReduceKeysBytes, 0xFFFFFFFFu);
                    CmdFillBuffer(cbuf, tap_reduce_buf[red_slot], kTapReduceCntsOff, kTapReduceCntsBytes, 0u);
                    VkMemoryBarrier rmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
                    CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                       0, 1u, &rmb, 0, nullptr, 2u, bs);
                    CmdBindPipeline(cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, tap_reduce_pipe);
                    CmdBindDescriptorSets(cbuf, VK_PIPELINE_BIND_POINT_COMPUTE, tap_reduce_pl, 0u, 1u, &tap_reduce_ds[red_slot], 0u, nullptr);
                    uint32_t pc[2] = {tap_asset_w, tap_asset_h};
                    CmdPushConstants(cbuf, tap_reduce_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, 8u, pc);
                    CmdDispatch(cbuf, (tap_asset_w + 15u) / 16u, (tap_asset_h + 15u) / 16u, 1u);
                    for (uint32_t i = 0; i < 2u; ++i) {
                        bs[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                            VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, ims[i],
                            {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                    }
                } else {
                    for (uint32_t i = 0; i < 2u; ++i) {
                        bs[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, ims[i],
                            {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                    }
                }
                VkMemoryBarrier tmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT};
                const auto& ep_ib_misses = pending_tap_epochs[red_slot].ib_miss_copies;
                const bool need_buf_bar = (run_gpu_reduce || !rt_copies.empty() || !ep_ib_misses.empty() || !ind_ib_rb_copies.empty() || !ind_ib_snap_copies.empty());
                CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                                   0, need_buf_bar ? 1u : 0u, need_buf_bar ? &tmb : nullptr, 0, nullptr, 2, bs);
                VkBufferImageCopy r0{};
                r0.bufferOffset = 0;
                r0.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                r0.imageExtent = {tap_asset_w, tap_asset_h, 1};
                CmdCopyImageToBuffer(cbuf, tap_asset_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1, &r0);
                VkBufferImageCopy r1{};
                r1.bufferOffset = draw_off;
                r1.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                r1.imageExtent = {tap_asset_w, tap_asset_h, 1};
                CmdCopyImageToBuffer(cbuf, tap_asset_draw_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1, &r1);
                for (const auto& rc : rt_copies) {
                    VkBufferCopy bc{(VkDeviceSize)rc.base_word * 4ull, rc.rb_off, (VkDeviceSize)px_cnt * 4ull};
                    CmdCopyBuffer(cbuf, taint_img_prov_buf, rb_buf, 1, &bc);
                }
                if (CmdCopyBuffer && !ind_ib_rb_copies.empty()) {
                    CmdCopyBuffer(cbuf, tap_staging_buf, rb_buf, (uint32_t)ind_ib_rb_copies.size(), ind_ib_rb_copies.data());
                }
                if (CmdCopyBuffer && !ind_ib_snap_copies.empty()) {
                    for (const auto& sc : ind_ib_snap_copies) {
                        VkBufferCopy bc{0ull, sc.rb_off, sc.sz};
                        CmdCopyBuffer(cbuf, sc.vk_buf, rb_buf, 1u, &bc);
                    }
                }
                if (CmdCopyBuffer) {
                    for (const auto& mc : ep_ib_misses) {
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
                        CmdCopyBuffer(cbuf, mc.vk_buf, rb_buf, nbc, bcs);
                    }
                }
            };
            // Populate concurrent TapEpoch slot (P0-07 / P2-03) and dispatch via unified TapOutputPipeline
            PendingTapAssetEpoch& ep = pending_tap_epochs[rb_ring_idx];
            ep = PendingTapAssetEpoch{};
            ep.fid = fid;
            ep.w = tap_asset_w;
            ep.h = tap_asset_h;
            ep.draw_off = draw_off;
            ep.run_gpu_reduce = run_gpu_reduce;
            ep.write_draws_jsonl = true;
            ep.tap_dir = tap_dir;
            ep.inline_id_rps = tap_frame.inline_id_rps;
            ep.inline_id_draws = tap_frame.inline_id_draws;
            ep.id_pipes_ok = tap_frame.id_pipes_ok;
            ep.id_pipes_fail = tap_frame.id_pipes_fail;
            ep.draws = tap_frame.draws;
            ep.ds_snaps = std::move(tap_frame.ds_snaps);
            ep.draw_ids_7mrt = std::move(draw_ids_7mrt);
            if (!rt_copies.empty()) {
                for (uint64_t diid : taint_dirty_imgs) {
                    auto sit = taint_img_slices.find(diid);
                    if (sit == taint_img_slices.end()) continue;
                    auto oit = slice_to_rb_off.find(sit->second.base_word);
                    if (oit != slice_to_rb_off.end()) ep.rt_img_rb_off[diid] = oit->second;
                }
            }
            ep.ib_miss_copies = std::move(ib_miss_copies);
            ep.pending_ib_draws = std::move(pending_ib_draws);
            ep.pending_ind_ib = std::move(pending_ind_ib);
            for (const auto& sc : ind_ib_snap_copies) ep.ib_rb_snap_off[sc.buf_id] = sc.rb_off;
            if (!ep.pending_ind_ib.empty()) {
                for (const auto& pi : ep.pending_ind_ib) {
                    if (pi.ib_buf_id != 0ull && ep.ib_rb_snap_off.count(pi.ib_buf_id) == 0u) {
                        ep.pending_ind_ib_bufs.insert(pi.ib_buf_id);
                        const uint64_t mid = res_versions.buf_mem_id(pi.ib_buf_id);
                        if (mid != 0ull) ep.pending_ind_ib_mems.insert(mid);
                    }
                }
            }

            // Section 5.2 (v2:309-310): O(1) persistent COW snapshot of binding/view/image metadata.
            // Avoids copying entire DX12 bindless heaps (~20k-500k views) on the main thread;
            // the worker resolves only the ~100-300 unique images actually visible on screen.
            {
                const auto fzt0 = std::chrono::steady_clock::now();
                ep.frozen_ds_snap = ds_img_views.snapshot();
                ep.frozen_view_to_img_snap = cow_view_to_img.snapshot();
                ep.frozen_img_rec_snap = cow_img_rec.snapshot();
                ep.use_manuka = (resolver_ctx.frozen && smas02_index.is_open() &&
                                 smas02_index.info().sha256_hex == resolver_ctx.snapshot_digest_sha256);
                prof_tap_freeze_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fzt0).count();
            }

            const uint32_t sub_slot = rb_ring_idx & 1u;
            stat_tap_slot_submits[sub_slot]++;
            if (tap_last_submit_slot >= 0 && tap_last_submit_slot != static_cast<int32_t>(sub_slot)) {
                stat_tap_slot_alternations++;
            }
            tap_last_submit_slot = static_cast<int32_t>(sub_slot);

            if (seen_mq && !schedule_single_queue && WaitSemaphores && rsem_ff) {
                auto ticket = submit_mq_readback_cmd(record_asset_rb, /*wait_all_lanes=*/true);
                if (ticket) {
                    ep.wait_sem_val = *ticket;
                    if (tap_rb_sem) {
                        tap_asset_ring[tap_asset_idx & 1u].last_rb_ticket = *ticket;
                        if (!rt_copies.empty()) taint_rb_ticket = *ticket;
                        if (!ep.ib_miss_copies.empty() || !ep.pending_ind_ib_bufs.empty() || !ind_ib_snap_copies.empty()) {
                            require_upload_rb_wait(*ticket);
                            require_render_rb_wait(*ticket);
                        }
                    }
                    ep.pending = true;
                    if (!ep.pending_ind_ib_bufs.empty() || !ep.pending_ind_ib_mems.empty()) pending_ind_ib_epochs++;
                    if (!ind_ib_rb_copies.empty() && tap_staging_idx < kTapStagingSlots) {
                        PendingTapStaging& sps = tap_staging_pending[tap_staging_idx];
                        if (!sps.pending) {
                            sps = PendingTapStaging{};
                            sps.pending = true;
                            sps.fid = fid;
                            sps.wait_sem_val = *ticket;
                        } else if (*ticket > sps.wait_sem_val) {
                            sps.wait_sem_val = *ticket;
                        }
                        tap_staging_dirty = true;
                        tap_staging_gpu_unwaited = true;
                    }
                    ep.state = smrast::tap::TapEpochState::Submitted;
                    draws_jsonl_deferred = true;
                    uint32_t pend_now = 0u;
                    for (uint32_t ps = 0u; ps < active_tap_rb_slots; ++ps) {
                        if (pending_tap_epochs[ps].pending) pend_now++;
                    }
                    if (pend_now > stat_tap_max_pending_epochs) stat_tap_max_pending_epochs = pend_now;
                } else {
                    ep.pending = false;
                    ep.state = smrast::tap::TapEpochState::Free;
                    sync_faulted = true;
                }
                // Async concurrent TapEpoch: return immediately with ZERO CPU WaitSemaphores stall!
                // Harvested on ring wrap (Frame N+2) or at replay EOF via flush_all_pending_tap_epochs().
            } else {
                ResetCommandBuffer(aux_cb, 0);
                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                BeginCommandBuffer(aux_cb, &bi);
                record_asset_rb(aux_cb);
                EndCommandBuffer(aux_cb);
                if (submit_aux_cb_wait(q_slots[0]) == VK_SUCCESS) {
                    ep.wait_sem_val = 0ull;
                    ep.pending = true;
                    ep.state = smrast::tap::TapEpochState::Submitted;
                    uint32_t pend_now = 0u;
                    for (uint32_t ps = 0u; ps < active_tap_rb_slots; ++ps) {
                        if (pending_tap_epochs[ps].pending) pend_now++;
                    }
                    if (pend_now > stat_tap_max_pending_epochs) stat_tap_max_pending_epochs = pend_now;
                    draws_jsonl_deferred = true;
                    stat_tap_immediate_harvests++;
                    harvest_pending_tap_epoch(rb_ring_idx);
                }
            }
        }
    } else if (!inline_id_handled_async && (tap_cfg.id_pass_enabled || tap_cfg.auto_roi_enabled)) {
        tap_run_id_pass_and_roi(tap_dir);
    }

    // Write Draws JSONL after ID-Pass so GPU-readback ind_geo_key & stable_id match the exported ID map!
    // (When Asset-MRT submits an epoch, draws.jsonl is committed atomically inside the epoch harvest after ib_miss_copies
    // resolves, making ib_hash emission deterministic across runs and ring depths.)
    const size_t summary_draws = tap_frame.draws.size();
    if (!draws_jsonl_deferred && (tap_cfg.probe || tap_cfg.gbuf_enabled || tap_cfg.id_pass_enabled || tap_cfg.asset_mrt_enabled || tap_cfg.dual_hide_enabled || tap_cfg.preui_enabled)) {
        char jpath[512];
        snprintf(jpath, sizeof(jpath), "%s/f%06llu_draws.jsonl", tap_dir.c_str(), (unsigned long long)fid);
        std::string dj_path(jpath);
        const SmAssetIndex* aidx = asset_index.empty() ? nullptr : &asset_index;
        auto draws_mv = std::make_shared<std::vector<SmReplayTapDrawMeta>>(std::move(tap_frame.draws));
        tap_writer.enqueue_custom(dj_path, 262144u, [this, dj_path, draws_mv = std::move(draws_mv), aidx](
                                      std::string& err, uint64_t& out_b) mutable -> bool {
            std::string txt = sm_replay_tap_format_draws_jsonl(*draws_mv, aidx);
            draws_mv.reset();
            const bool ok = smrast::tap::write_file_atomic(
                dj_path, reinterpret_cast<const uint8_t*>(txt.data()), txt.size(), nullptr, 0u, tap_writer.next_seq(), err);
            if (ok) out_b = txt.size();
            return ok;
        });
    }

    // 4. Execute Dual-Pass Hide Replay (skipped if hide_continuous already hid inline, or mask_only is set)
    bool has_any_hide = !tap_cfg.skip_draws.empty() || !tap_cfg.skip_fs.empty() || !tap_cfg.skip_vs.empty() ||
                        !tap_cfg.skip_vb0.empty() || !tap_cfg.skip_ib.empty() || !tap_cfg.skip_ind.empty() ||
                        !tap_cfg.skip_asset_ids.empty() || !tap_frame.auto_skip_draws.empty();
    if (tap_cfg.dual_hide_enabled && !tap_cfg.hide_continuous && !tap_cfg.mask_only && has_any_hide) {
        tap_run_hide_pass(iid, w, h, fmt, tap_dir);
    }

    printf("[smrast_replay --tap] Frame %llu summary: rps=%zu draws=%zu copies=%zu (%.1f MB) id_rp=%d -> %s\n",
           (unsigned long long)fid, tap_frame.rps.size(), summary_draws, tap_frame.copies.size(),
           (double)tap_frame.staging_cursor / (1024.0 * 1024.0),
           (tap_frame.id_target_rp == UINT32_MAX) ? -1 : (int)tap_frame.id_target_rp, tap_dir.c_str());
    fflush(stdout);
    tap_frame.active = false;
    tap_frame.pass_mode = TapPassMode::OFF;
}


} // namespace smrast::replay
