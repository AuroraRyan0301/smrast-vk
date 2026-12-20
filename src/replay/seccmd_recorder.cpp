// Part of libsmrast_replay (seccmd_recorder)
#include "smrast/replay/replay_engine.h"

namespace smrast::replay {

bool VkReplayEngine::record_cb_blob_into(VkCommandBuffer cb, const std::vector<uint8_t>& bin, bool do_preamble) {
    auto rt0 = std::chrono::steady_clock::now();
    Cursor c{bin.data(), bin.size(), 0, true};
    uint32_t n = c.u32();
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    BeginCommandBuffer(cb, &bi);
    if (do_preamble && !in_suspended_rp) emit_pending_preamble(cb);
    VkBuffer last_vb[16]{};
    VkDeviceSize last_vb_off[16]{};
    bool ended_suspended = false;
    bool active_cr = false;
    bool has_gfx_pipe = false, has_comp_pipe = false;
    uint64_t cur_comp_pipe_id_vvl = 0ull;
    VkPipelineLayout cur_comp_set_pls[8]{};
    uint64_t cur_comp_set_dsids[8]{};
    std::vector<CompDsRestore> comp_ds_restores;
    VkConditionalRenderingBeginInfoEXT cur_cr{VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT};
    // Exact single-CB inline shadow-ID state for 7-MRT BasePasses (nc==7, maxColorAttachments==8):
    // Re-emits ONLY the just-ended 7-MRT RP into tap_asset_draw_view immediately after CmdEndRendering,
    // while 100% of dynamic ring/uniform/indirect/descriptor buffers are guaranteed live by Vulkan spec!
    SmSecCmd last_gfx_ds_cmds[4]{};
    bool     has_last_gfx_ds[4]{false, false, false, false};
    SmSecCmd last_ib_cmd{}; bool has_last_ib_cmd = false;
    SmSecCmd last_vp_cmd{}; bool has_last_vp_cmd = false;
    SmSecCmd last_sc_cmd{}; bool has_last_sc_cmd = false;
    float    last_bconst[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool     has_last_bconst = false;
    bool     rp7_rec = false;
    uint64_t rp7_init_pipe = 0ull;
    SmSecCmd rp7_init_ds[4]{}; bool rp7_init_has_ds[4]{false, false, false, false};
    VkBuffer rp7_init_vb[16]{}; VkDeviceSize rp7_init_vbo[16]{};
    SmSecCmd rp7_init_ib{}; bool rp7_init_has_ib = false;
    SmSecCmd rp7_init_vp{}; bool rp7_init_has_vp = false;
    SmSecCmd rp7_init_sc{}; bool rp7_init_has_sc = false;
    VkRenderingInfo           rp7_ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    VkRenderingAttachmentInfo rp7_dep{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    VkRenderingAttachmentInfo rp7_stn{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    bool     rp7_has_dep = false, rp7_has_stn = false;
    VkFormat rp7_dep_fmt = VK_FORMAT_UNDEFINED;
    std::vector<SmSecCmd> rp7_cmds;
    std::vector<uint32_t> rp7_dids;

    static const bool disable_rp7_global = (getenv("SMRAST_NO_RP7") != nullptr && atoi(getenv("SMRAST_NO_RP7")) != 0);
    const bool tap_on = tap_frame.active;
    const bool tap_norm = (tap_on && tap_frame.pass_mode == TapPassMode::NORMAL);
    const bool tap_id = (tap_on && tap_frame.pass_mode == TapPassMode::ID_PASS);
    const bool tap_hide = (tap_on && tap_frame.pass_mode == TapPassMode::HIDE);
    const bool want_rp7_save = (tap_norm && tap_cfg.asset_mrt_enabled && !disable_rp7_global && !is_vkd3d_trace);
    const bool track_cb_span = (tap_norm && (tap_cfg.id_pass_enabled || tap_cfg.asset_mrt_enabled || tap_cfg.auto_roi_enabled || tap_cfg.dual_hide_enabled));
    const uint32_t span_first_rp = tap_frame.next_rp_idx;
    const bool span_susp_in = (in_suspended_rp || tap_frame.cur_rp_suspended || tap_frame.in_rp);
    bool span_has_buf_se = false;
    const bool tap_hide_cont = tap_cfg.hide_continuous && !tap_id;
    // Saved dynamic rendering info for mid-pass Pre-UI capture (--tap-preui fs:<HEX>)
    VkRenderingInfo saved_ri{};
    std::vector<VkRenderingAttachmentInfo> saved_cols;
    VkRenderingAttachmentInfo saved_dep{}, saved_stn{};
    bool saved_has_dep = false, saved_has_stn = false;
    auto tap_before_draw = [&](uint8_t idx_kind, uint32_t cnt, uint32_t inst,
                               uint32_t first_elem, int32_t vtx_off,
                               uint64_t ind_buf_id, uint64_t ind_off,
                               uint32_t ind_stride = 20u, uint8_t ind_is_indexed = 1u) -> bool {
        if (__builtin_expect(!tap_on && !tap_hide_cont, 1)) return true;
        if (!tap_on && tap_hide_cont) {
            SmReplayTapDrawMeta dm{};
            dm.pipe_id = tap_frame.cur_gfx_pipe_id;
            if (!tap_cfg.skip_fs.empty() || !tap_cfg.skip_vs.empty()) {
                auto pmit = pipe_metas.find(dm.pipe_id);
                if (pmit != pipe_metas.end()) { dm.vs_hash = pmit->second.vs_hash; dm.fs_hash = pmit->second.fs_hash; }
            }
            dm.indexed = idx_kind;
            if (tap_frame.cur_vb0_id && !tap_cfg.skip_vb0.empty()) {
                uint64_t vb_sig = tap_frame.cur_vb0_off;
                if (idx_kind == 1u) vb_sig ^= ((uint64_t)(uint32_t)vtx_off << 20);
                else if (idx_kind == 0u) vb_sig ^= ((uint64_t)first_elem << 20);
                dm.vb0_key = sm_replay_tap_buf_key(tap_frame.cur_vb0_id, vb_sig);
            }
            if (tap_frame.cur_ib_id && idx_kind == 1u) {
                if (!tap_cfg.skip_ib.empty()) {
                    dm.ib_key = sm_replay_tap_buf_key(tap_frame.cur_ib_id, tap_frame.cur_ib_off ^ ((uint64_t)first_elem << 16) ^ ((uint64_t)cnt << 40));
                }
                if (!tap_cfg.skip_asset_ids.empty()) {
                    IbSliceTag itag = resolve_ib_slice_asset(tap_frame.cur_ib_id, tap_frame.cur_ib_off, first_elem, cnt, tap_frame.cur_ib_type);
                    dm.ib_slice_hash = itag.hash;
                    dm.asset_id = itag.asset_id;
                }
            }
            if (ind_buf_id) dm.ind_key = sm_replay_tap_buf_key(ind_buf_id, ind_off);
            if (sm_replay_tap_should_skip_draw(dm, tap_cfg, nullptr, nullptr, nullptr, nullptr)) {
                tap_frame.hide_skipped_draws++;
                return false;
            }
            return true;
        }
        const uint32_t did = tap_frame.next_draw_id++;
        if (tap_id) {
            if (!tap_frame.in_rp || tap_frame.id_target_rps.count(tap_frame.cur_rp_idx) == 0 || !has_gfx_pipe) return false;
            if (CmdSetBlendConstants) {
                float bc[4];
                sm_replay_tap_encode_draw_id_rgba(did, bc);
                CmdSetBlendConstants(cb, bc);
            }
            tap_frame.id_draws_exec++;
            return true;
        }
        SmReplayTapDrawMeta dm{};
        dm.draw_id = did;
        dm.rp_idx = tap_frame.in_rp ? tap_frame.cur_rp_idx : UINT32_MAX;
        dm.pipe_id = tap_frame.cur_gfx_pipe_id;
        PipeMeta pm{};
        auto pmit = pipe_metas.find(dm.pipe_id);
        if (pmit != pipe_metas.end()) pm = pmit->second;
        dm.vs_hash = pm.vs_hash;
        dm.fs_hash = pm.fs_hash;
        dm.cnt = cnt;
        dm.inst = inst;
        dm.indexed = idx_kind;
        // Incorporate vertexOffset/firstVertex into vb0_key and firstIndex into ib_key so
        // shared DX12 mega-buffers never collide across unrelated meshes during shadow propagation!
        if (tap_frame.cur_vb0_id) {
            uint64_t vb_sig = tap_frame.cur_vb0_off;
            if (idx_kind == 1u) vb_sig ^= ((uint64_t)(uint32_t)vtx_off << 20);
            else if (idx_kind == 0u) vb_sig ^= ((uint64_t)first_elem << 20);
            dm.vb0_key = sm_replay_tap_buf_key(tap_frame.cur_vb0_id, vb_sig);
        }
        if (tap_frame.cur_ib_id && idx_kind == 1u) {
            dm.ib_key = sm_replay_tap_buf_key(tap_frame.cur_ib_id, tap_frame.cur_ib_off ^ ((uint64_t)first_elem << 16) ^ ((uint64_t)cnt << 40));
            if (asset_tag_active) {
                IbSliceTag itag = resolve_ib_slice_asset(tap_frame.cur_ib_id, tap_frame.cur_ib_off, first_elem, cnt, tap_frame.cur_ib_type);
                apply_ib_tag_to_draw(dm, itag);
            }
        }
        if (ind_buf_id) {
            dm.ind_key = sm_replay_tap_buf_key(ind_buf_id, ind_off);
        }
        if (tap_frame.cur_pc_len > 0u) {
            uint64_t pch = 14695981039346656037ull;
            for (uint32_t k = 0; k < tap_frame.cur_pc_len; ++k) {
                pch ^= static_cast<uint64_t>(tap_frame.cur_pc[k]);
                pch *= 1099511628211ull;
            }
            dm.pc_hash = pch;
        }
        for (int s = 0; s < 4; ++s) {
            dm.bound_ds[s] = tap_frame.cur_bound_ds[s];
            if (tap_cfg.asset_mrt_enabled && dm.bound_ds[s] != 0ull && (dm.bound_ds[s] & 0x8000000000000000ull) == 0ull) {
                tap_frame.ds_ref_draws[dm.bound_ds[s]].push_back({static_cast<uint32_t>(tap_frame.draws.size()), static_cast<uint8_t>(s)});
            }
        }
        if (tap_hide || tap_hide_cont) {
            if (sm_replay_tap_should_skip_draw(dm, tap_cfg, &tap_frame.auto_skip_draws,
                                               &tap_frame.auto_skip_vb0, &tap_frame.auto_skip_ib,
                                               &tap_frame.auto_skip_ind)) {
                tap_frame.hide_skipped_draws++;
                return false;
            }
            if (tap_hide) return true;
        }
        // NORMAL pass: mid-pass Pre-UI hook (before first UI FS draw inside dynamic RP)
        if (tap_norm && tap_cfg.preui_enabled && tap_cfg.preui_first_fs != 0 &&
            !tap_frame.preui_captured && tap_frame.in_rp && tap_frame.cur_rp_is_dynamic &&
            !tap_frame.cur_rp_suspended && dm.fs_hash == tap_cfg.preui_first_fs &&
            tap_frame.cur_col_cnt > 0 && tap_frame.cur_col_views[0] && CmdEndRendering && CmdBeginRendering) {
            CmdEndRendering(cb);
            tap_record_img_copy(cb, tap_frame.cur_rp_idx, SM_REPLAY_TAP_ATT_PREUI, "preui",
                                tap_frame.cur_col_views[0], tap_frame.cur_col_layouts[0], false);
            tap_frame.preui_captured = true;
            VkRenderingInfo r_res = saved_ri;
            r_res.flags &= ~(VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT);
            for (auto& ca : saved_cols) ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            r_res.pColorAttachments = saved_cols.empty() ? nullptr : saved_cols.data();
            if (saved_has_dep) { saved_dep.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD; r_res.pDepthAttachment = &saved_dep; }
            if (saved_has_stn) { saved_stn.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD; r_res.pStencilAttachment = &saved_stn; }
            CmdBeginRendering(cb, &r_res);
        }
        if (tap_norm) {
            if (tap_frame.cur_rp_inline_id) {
                bool pipe_blended = false;
                auto pmit = pipe_metas.find(tap_frame.cur_gfx_pipe_id);
                if (pmit != pipe_metas.end()) pipe_blended = pmit->second.blend0;
                if (!pipe_blended) {
                    if (CmdSetBlendConstants) {
                        float bc[4];
                        sm_replay_tap_encode_draw_id_rgba(did, bc);
                        CmdSetBlendConstants(cb, bc);
                    }
                    tap_frame.inline_id_draws++;
                } else if (has_last_bconst && CmdSetBlendConstants) {
                    CmdSetBlendConstants(cb, last_bconst);
                }
            } else if (__builtin_expect(taint_ready && tap_frame.in_rp && !tap_frame.cur_rp_any_sw &&
                                        has_gfx_pipe && tap_frame.cur_gfx_pipe_id != 0ull &&
                                        (!taint_dirty_gpu_bufs.empty() || !taint_dirty_imgs.empty()), 0)) {
                const TaintPipeReflect& gtr = taint_get_gfx_reflect(tap_frame.cur_gfx_pipe_id);
                const bool rb = gtr.vs_ref.has_ssbo_loads &&
                                taint_refs_touch_buf(gtr.vs_ref.refs, tap_frame.cur_bound_ds, false, true);
                const bool rimg = gtr.fs_ref.has_img_reads &&
                                  taint_refs_touch_dirty_img(gtr.fs_ref.refs, tap_frame.cur_bound_ds);
                if (rb || rimg) {
                    if (gtr.fs_ref.has_img_writes) {
                        taint_ensure_ref_write_imgs_dirty(gtr.fs_ref.refs, tap_frame.cur_bound_ds);
                    }
                    const bool want_out_rt = (tap_frame.cur_rp_out_slice.base_word != 0u);
                    VkPipeline tp = get_or_create_taint_gfx_pipe(tap_frame.cur_gfx_pipe_id, rb, want_out_rt);
                    if (tp) {
                        CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, tp);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
                        if (CmdSetRasterizationSamplesEXT && has_eds3_samples) {
                            auto sit = pipe_dyn_samples.find(tap_frame.cur_gfx_pipe_id);
                            if (sit != pipe_dyn_samples.end()) CmdSetRasterizationSamplesEXT(cb, sit->second);
                        }
#endif
                        tap_frame.cur_rp_tainted = true;
                        tap_frame.cur_gfx_pipe_tainted = true;
                        if (want_out_rt) {
                            const uint32_t end_w = tap_frame.cur_rp_out_slice.base_word +
                                                   tap_frame.cur_rp_out_slice.w * tap_frame.cur_rp_out_slice.h;
                            if (end_w > taint_prev_max_img_word) taint_prev_max_img_word = end_w;
                            for (uint32_t k = 0u; k < tap_frame.cur_rp_out_img_cnt; ++k) {
                                const uint64_t ci = tap_frame.cur_rp_out_imgs[k];
                                if (ci) {
                                    taint_assign_img_slice(ci, tap_frame.cur_rp_out_slice);
                                    taint_dirty_imgs.insert(ci);
                                }
                            }
                        }
                    }
                } else if (tap_frame.cur_gfx_pipe_tainted) {
                    VkPipeline orig_p = resolve_pipe(tap_frame.cur_gfx_pipe_id);
                    if (orig_p) CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, orig_p);
                    tap_frame.cur_gfx_pipe_tainted = false;
                }
            }
            const uint32_t draw_vec_idx = static_cast<uint32_t>(tap_frame.draws.size());
            tap_frame.draws.push_back(dm);
            if (tap_frame.cur_rp_inline_id && !tap_frame.cur_rp_inline_draw_only && tap_frame.cur_rp_orig_nc == 7u) tap_frame.draws[draw_vec_idx].is_7mrt = true;
            if (rp7_rec) rp7_dids.push_back(dm.draw_id);
            if (tap_frame.cur_rp_inline_id && asset_tag_active && tap_frame.cur_ib_id != 0ull) {
                if (idx_kind == 2u && ind_is_indexed != 0u && ind_buf_id != 0ull && cnt == 1u) {
                    tap_frame.cur_rp_ind_ib_draws.push_back({
                        draw_vec_idx, tap_frame.cur_ib_id, tap_frame.cur_ib_off, tap_frame.cur_ib_type,
                        ind_buf_id, ind_off, 0ull
                    });
                } else if (idx_kind == 1u && dm.ib_slice_hash == 0ull && cnt >= 3u) {
                    const uint32_t tbit = (tap_frame.cur_ib_type == 1u) ? 1u : 0u;
                    const uint64_t boff = tap_frame.cur_ib_off + (uint64_t)first_elem * (tbit ? 4ull : 2ull);
                    tap_frame.direct_gpu_ib_draws.push_back({draw_vec_idx, tap_frame.cur_ib_id, boff, cnt, tbit});
                }
            }
            if (idx_kind == 2u && ind_buf_id != 0ull && tap_cfg.id_pass_enabled) {
                tap_frame.ind_reads.push_back({draw_vec_idx, ind_buf_id, ind_off, ind_stride ? ind_stride : 20u, cnt, ind_is_indexed});
            }
            if (tap_frame.in_rp && tap_frame.cur_rp_idx < tap_frame.rps.size()) {
                auto& rl = tap_frame.rps[tap_frame.cur_rp_idx];
                rl.draw_count++;
                if (idx_kind == 3u || pm.is_mesh) rl.mesh_draw_count++;
                if (idx_kind == 2u) rl.indirect_draw_count++;
                rl.vert_count += (uint64_t)cnt * (uint64_t)(inst ? inst : 1u);
                if (pm.blend0) rl.any_blend = true;
                if (pm.depth_write) rl.any_depth_write = true;
                if (rl.first_vs == 0 && pm.vs_hash != 0) rl.first_vs = pm.vs_hash;
                if (rl.first_fs == 0 && pm.fs_hash != 0) rl.first_fs = pm.fs_hash;
                if (pm.vs_hash != 0) rl.last_vs = pm.vs_hash;
                if (pm.fs_hash != 0) {
                    rl.last_fs = pm.fs_hash;
                    if (rl.uniq_fs.size() < 64u &&
                        std::find(rl.uniq_fs.begin(), rl.uniq_fs.end(), pm.fs_hash) == rl.uniq_fs.end()) {
                        rl.uniq_fs.push_back(pm.fs_hash);
                    }
                }
            }
        }
        return true;
    };
    SmSecCmd& cmd = scratch_cmd;
    for (uint32_t idx = 0; idx < n && c.ok; ++idx) {
        cmd.type = (SmSecCmd::Type)c.u8();
        if (!c.pod(cmd.u) || !c.pod(cmd.i) || !c.pod(cmd.f) || !c.pod(cmd.h) || !c.pod(cmd.off)) break;
        uint32_t blen = c.u32();
        if (blen) {
            const uint8_t* bp = c.bytes(blen);
            if (!bp) break;
            cmd.blob.resize(blen);
            std::memcpy(cmd.blob.data(), bp, blen);
        } else {
            cmd.blob.clear();
        }
        uint32_t dcnt = c.u32();
        if (dcnt) {
            const uint8_t* dp_b = c.bytes(dcnt * 4);
            if (!dp_b) break;
            cmd.dyn_offs.resize(dcnt);
            std::memcpy(cmd.dyn_offs.data(), dp_b, dcnt * 4);
        } else {
            cmd.dyn_offs.clear();
        }
        if (__builtin_expect(tap_id, 0)) {
            // Early-out once all target GBuffer RPs have finished!
            if (!tap_frame.in_rp && tap_frame.next_rp_idx > tap_frame.id_max_rp) break;
            // Keep compute dispatches, buffer copies/fills/updates, and barriers so GPU-driven
            // indirect draw buffers, culling counts, and GPU skinning are 100% regenerated!
            // Skip image clears/copies/blits, ray-tracing, queries, and depth/blend state overrides.
            switch (cmd.type) {
                case SmSecCmd::COPY_BUF_TO_IMG: case SmSecCmd::COPY_IMG_TO_BUF:
                case SmSecCmd::CLEAR_ATT: case SmSecCmd::CLR_COL: case SmSecCmd::CLR_DEP:
                case SmSecCmd::BLIT_IMG: case SmSecCmd::COPY_IMG: case SmSecCmd::RESOLVE_IMG:
                case SmSecCmd::RESET_QPOOL: case SmSecCmd::BEGIN_Q: case SmSecCmd::END_Q:
                case SmSecCmd::BEGIN_Q_IDX: case SmSecCmd::END_Q_IDX: case SmSecCmd::COPY_QPOOL_RES:
                case SmSecCmd::WRITE_TS: case SmSecCmd::WRITE_TS2:
                case SmSecCmd::BUILD_AS: case SmSecCmd::BUILD_AS_IND: case SmSecCmd::COPY_AS:
                case SmSecCmd::WRITE_AS_PROPS: case SmSecCmd::TRACE_RAYS: case SmSecCmd::TRACE_RAYS_IND:
                case SmSecCmd::TRACE_RAYS_IND2: case SmSecCmd::SET_RT_STACK_SIZE: case SmSecCmd::BUILD_MICROMAP:
                case SmSecCmd::SET_DTEST: case SmSecCmd::SET_DWRITE: case SmSecCmd::SET_DOP:
                case SmSecCmd::SET_DB_EN: case SmSecCmd::SET_STEST: case SmSecCmd::SET_SOP:
                case SmSecCmd::SET_SREF: case SmSecCmd::SET_SCMASK: case SmSecCmd::SET_SWMASK:
                case SmSecCmd::SET_RDISC: case SmSecCmd::SET_BCONST: case SmSecCmd::SET_CWE:
                case SmSecCmd::SET_VRS: case SmSecCmd::SET_SAMPLE_LOCS:
                case SmSecCmd::SET_RAST_SAMPLES: case SmSecCmd::SET_REND_ATT_LOCS: case SmSecCmd::SET_REND_IN_ATT_IDXS:
                    continue;
                default: break;
            }
        }
        if (__builtin_expect(track_cb_span && !span_has_buf_se, 0)) {
            switch (cmd.type) {
                case SmSecCmd::DISPATCH: case SmSecCmd::DISPATCH_IND:
                case SmSecCmd::COPY_BUF: case SmSecCmd::FILL_BUF: case SmSecCmd::UPD_BUF:
                case SmSecCmd::COPY_IMG_TO_BUF: case SmSecCmd::COPY_QPOOL_RES:
                    span_has_buf_se = true;
                    break;
                default: break;
            }
        }
        if (__builtin_expect(tap_norm && cmd.type == SmSecCmd::SET_BCONST &&
                             (tap_cfg.asset_mrt_enabled || tap_cfg.id_pass_enabled || tap_cfg.auto_roi_enabled), 0)) {
            std::memcpy(last_bconst, cmd.f, 16); has_last_bconst = true;
        }
        if (__builtin_expect(want_rp7_save, 0)) {
            if (cmd.type == SmSecCmd::BIND_DS && (VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_GRAPHICS) {
                const uint32_t fs = cmd.u[1], cnt = cmd.u[2];
                if (fs < 4u) {
                    last_gfx_ds_cmds[fs] = cmd;
                    has_last_gfx_ds[fs] = true;
                    for (uint32_t k = 1u; k < cnt && fs + k < 4u; ++k) has_last_gfx_ds[fs + k] = false;
                }
            } else if (cmd.type == SmSecCmd::BIND_IB) {
                last_ib_cmd = cmd; has_last_ib_cmd = true;
            } else if (cmd.type == SmSecCmd::SET_VP) {
                last_vp_cmd = cmd; has_last_vp_cmd = true;
            } else if (cmd.type == SmSecCmd::SET_SC) {
                last_sc_cmd = cmd; has_last_sc_cmd = true;
            }
            if (rp7_rec) {
                switch (cmd.type) {
                    case SmSecCmd::BIND_PIPE:
                        if ((VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_GRAPHICS) rp7_cmds.push_back(cmd);
                        break;
                    case SmSecCmd::BIND_DS:
                        if ((VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_GRAPHICS) rp7_cmds.push_back(cmd);
                        break;
                    case SmSecCmd::PUSH_CONST:
                    case SmSecCmd::SET_VP: case SmSecCmd::SET_SC:
                    case SmSecCmd::SET_CULL: case SmSecCmd::SET_FF: case SmSecCmd::SET_TOPO:
                    case SmSecCmd::SET_DBIAS_EN: case SmSecCmd::SET_DBIAS: case SmSecCmd::SET_DBIAS2:
                    case SmSecCmd::SET_PREST: case SmSecCmd::SET_LW: case SmSecCmd::SET_LSTIP:
                    case SmSecCmd::BIND_VB: case SmSecCmd::BIND_VB2_STRIDE: case SmSecCmd::BIND_IB:
                    case SmSecCmd::BEGIN_COND_REND: case SmSecCmd::END_COND_REND:
                    case SmSecCmd::DRAW: case SmSecCmd::DRAW_IDX:
                    case SmSecCmd::DRAW_IND: case SmSecCmd::DRAW_IDX_IND:
                    case SmSecCmd::DRAW_IND_CNT: case SmSecCmd::DRAW_IDX_IND_CNT:
                    case SmSecCmd::DRAW_MESH_TASKS: case SmSecCmd::DRAW_MESH_TASKS_IND:
                    case SmSecCmd::DRAW_MESH_TASKS_IND_CNT:
                        rp7_cmds.push_back(cmd);
                        break;
                    default: break;
                }
            }
        }
        switch (cmd.type) {
            case SmSecCmd::BIND_PIPE: {
                if (__builtin_expect(tap_id, 0)) {
                    if ((VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_GRAPHICS) {
                        tap_frame.cur_gfx_pipe_id = cmd.h[0];
                        if (tap_frame.in_rp && tap_frame.id_target_rps.count(tap_frame.cur_rp_idx) != 0) {
                            const VkFormat id_dfmt = (tap_frame.cur_id_depth_fmt != VK_FORMAT_UNDEFINED) ? tap_frame.cur_id_depth_fmt : tap_frame.id_target_depth_fmt;
                            VkPipeline idp = get_or_create_id_pipe(cmd.h[0], id_dfmt, tap_frame.cur_rp_is_dynamic);
                            has_gfx_pipe = (idp != VK_NULL_HANDLE);
                            if (idp) CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, idp);
                        } else {
                            has_gfx_pipe = false;
                        }
                        break;
                    }
                    // Compute pipelines run normally in ID_PASS (for GPU-driven culling/skinning)!
                }
                if (__builtin_expect(tap_on || tap_hide_cont, 0) && (VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_GRAPHICS) {
                    tap_frame.cur_gfx_pipe_id = cmd.h[0];
                    tap_frame.cur_gfx_pipe_tainted = false;
                    if (__builtin_expect(tap_norm && tap_frame.cur_rp_inline_id, 0)) {
                        VkPipeline ip = get_or_create_inline_asset_pipe(cmd.h[0], tap_frame.cur_rp_orig_fmts,
                            tap_frame.cur_rp_orig_nc, tap_frame.cur_rp_dep_fmt, tap_frame.cur_rp_stn_fmt, tap_frame.cur_rp_inline_draw_only);
                        has_gfx_pipe = (ip != VK_NULL_HANDLE);
                        if (ip) {
                            CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, ip);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
                            if (CmdSetRasterizationSamplesEXT && has_eds3_samples) {
                                auto sit = pipe_dyn_samples.find(cmd.h[0]);
                                if (sit != pipe_dyn_samples.end()) CmdSetRasterizationSamplesEXT(cb, sit->second);
                            }
#endif
                        }
                        break;
                    }
                }
                VkPipeline p = resolve_pipe(cmd.h[0]);
                if ((VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_COMPUTE) {
                    has_comp_pipe = (p != VK_NULL_HANDLE);
                    cur_comp_pipe_id_vvl = p ? cmd.h[0] : 0ull;
                    if (__builtin_expect(tap_norm, 0)) {
                        tap_frame.cur_comp_pipe_id = cmd.h[0];
                        tap_frame.cur_comp_pipe_tainted = false;
                    }
                } else if ((VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_GRAPHICS) {
                    has_gfx_pipe = (p != VK_NULL_HANDLE);
                }
                if (p) {
                    CmdBindPipeline(cb, (VkPipelineBindPoint)cmd.u[0], p);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
                    if ((VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_GRAPHICS && CmdSetRasterizationSamplesEXT && has_eds3_samples) {
                        auto sit = pipe_dyn_samples.find(cmd.h[0]);
                        if (sit != pipe_dyn_samples.end()) CmdSetRasterizationSamplesEXT(cb, sit->second);
                    }
#endif
                }
                break;
            }
            case SmSecCmd::BIND_DS: {
                VkPipelineLayout pl = lookup(pls, cmd.h[0]);
                uint32_t cnt = cmd.u[2];
                scratch_ds.resize(cnt);
                const uint64_t* raw_s = reinterpret_cast<const uint64_t*>(cmd.blob.data());
                const uint32_t first_set = cmd.u[1];
                for (uint32_t k = 0; k < cnt; ++k) {
                    uint64_t dsid = raw_s[k];
                    scratch_ds[k] = lookup(dss, dsid);
                    if (__builtin_expect(asset_tag_active, 0) && dsid) {
                        if (taint_bound_ds_ids.insert(dsid).second && taint_ready) {
                            taint_sync_bound_ds(dsid);
                        }
                    }
                    if ((VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_COMPUTE && (first_set + k) < 8u) {
                        cur_comp_set_pls[first_set + k] = pl;
                        cur_comp_set_dsids[first_set + k] = dsid;
                    }
                    if (__builtin_expect(tap_norm, 0)) {
                        if ((VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_GRAPHICS) {
                            if (first_set + k < 4u) tap_frame.cur_bound_ds[first_set + k] = dsid;
                        } else if ((VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_COMPUTE) {
                            if (first_set + k < 4u) tap_frame.cur_comp_bound_ds[first_set + k] = dsid;
                        }
                    }
                    if (!sync_mode && dsid && (!tap_on || tap_norm)) {
                        {
                            // Track both non-UAB and UPDATE_AFTER_BIND sets: Vulkan forbids overwriting
                            // dynamically-accessed UAB slots (VUID-vkUpdateDescriptorSets-None-03047),
                            // and host-side fence waits that protected slot recycling are not replayed.
                            VkDescriptorSet live_ds = scratch_ds[k];
                            auto& st = bound_non_uab_ds[dsid];
                            if (st.live_ds != live_ds) {
                                st = DsBindEpoch{};
                                st.live_ds = live_ds;
                                st.cur_frame_seq = replay_frame_seq;
                            } else if (st.cur_frame_seq != replay_frame_seq) {
                                if (st.single_q_seq > st.prev_single_q_seq) st.prev_single_q_seq = st.single_q_seq;
                                for (uint32_t l = 0u; l < 3u; ++l) {
                                    if (st.mq_lane_val[l] > st.prev_mq_lane_val[l]) st.prev_mq_lane_val[l] = st.mq_lane_val[l];
                                }
                                st.cur_frame_seq = replay_frame_seq;
                            }
                            if (cur_rec_is_mq && cur_rec_mq_lane < 3u) {
                                if (cur_rec_mq_target_val > st.mq_lane_val[cur_rec_mq_lane])
                                    st.mq_lane_val[cur_rec_mq_lane] = cur_rec_mq_target_val;
                            } else {
                                const uint64_t tgt_seq = global_submit_seq + 1ull;
                                if (tgt_seq > st.single_q_seq) st.single_q_seq = tgt_seq;
                            }
                        }
                    }
                }
                if (pl && cnt) CmdBindDescriptorSets(cb, (VkPipelineBindPoint)cmd.u[0], pl, cmd.u[1], cnt, scratch_ds.data(),
                                                     (uint32_t)cmd.dyn_offs.size(), cmd.dyn_offs.empty() ? nullptr : cmd.dyn_offs.data());
                break;
            }
            case SmSecCmd::PUSH_CONST: {
                if (__builtin_expect(tap_norm, 0) && !cmd.blob.empty()) {
                    uint32_t poff = cmd.u[1], psz = std::min<uint32_t>(cmd.u[2], (uint32_t)cmd.blob.size());
                    if (poff < sizeof(tap_frame.cur_pc)) {
                        uint32_t ncpy = std::min<uint32_t>(psz, (uint32_t)sizeof(tap_frame.cur_pc) - poff);
                        std::memcpy(tap_frame.cur_pc + poff, cmd.blob.data(), ncpy);
                        if (poff + ncpy > tap_frame.cur_pc_len) tap_frame.cur_pc_len = poff + ncpy;
                    }
                }
                VkPipelineLayout pl = lookup(pls, cmd.h[0]);
                if (pl && !cmd.blob.empty()) {
                    if (!bda_reloc.empty()) {
                        std::vector<uint8_t> tmp = cmd.blob;
                        relocate_bda_bytes(tmp.data(), tmp.size());
                        CmdPushConstants(cb, pl, (VkShaderStageFlags)cmd.u[0], cmd.u[1], cmd.u[2], tmp.data());
                    } else {
                        CmdPushConstants(cb, pl, (VkShaderStageFlags)cmd.u[0], cmd.u[1], cmd.u[2], cmd.blob.data());
                    }
                }
                break;
            }
            case SmSecCmd::SET_VP:
                if (!cmd.blob.empty()) {
                    if (cmd.u[2] == 1u && CmdSetViewportWithCount)
                        CmdSetViewportWithCount(cb, cmd.u[1], reinterpret_cast<const VkViewport*>(cmd.blob.data()));
                    else
                        CmdSetViewport(cb, cmd.u[0], cmd.u[1], reinterpret_cast<const VkViewport*>(cmd.blob.data()));
                }
                break;
            case SmSecCmd::SET_SC:
                if (!cmd.blob.empty()) {
                    if (cmd.u[2] == 1u && CmdSetScissorWithCount)
                        CmdSetScissorWithCount(cb, cmd.u[1], reinterpret_cast<const VkRect2D*>(cmd.blob.data()));
                    else
                        CmdSetScissor(cb, cmd.u[0], cmd.u[1], reinterpret_cast<const VkRect2D*>(cmd.blob.data()));
                }
                break;
            case SmSecCmd::SET_CULL: if (CmdSetCullMode) CmdSetCullMode(cb, (VkCullModeFlags)cmd.u[0]); break;
            case SmSecCmd::SET_FF:   if (CmdSetFrontFace) CmdSetFrontFace(cb, (VkFrontFace)cmd.u[0]); break;
            case SmSecCmd::SET_TOPO: if (CmdSetPrimitiveTopology) CmdSetPrimitiveTopology(cb, (VkPrimitiveTopology)cmd.u[0]); break;
            case SmSecCmd::SET_DTEST:  if (CmdSetDepthTestEnable) CmdSetDepthTestEnable(cb, cmd.u[0]); break;
            case SmSecCmd::SET_DWRITE: if (CmdSetDepthWriteEnable) CmdSetDepthWriteEnable(cb, cmd.u[0]); break;
            case SmSecCmd::SET_DOP:    if (CmdSetDepthCompareOp) CmdSetDepthCompareOp(cb, (VkCompareOp)cmd.u[0]); break;
            case SmSecCmd::SET_DB_EN:  if (CmdSetDepthBoundsTestEnable) CmdSetDepthBoundsTestEnable(cb, cmd.u[0]); break;
            case SmSecCmd::SET_DB:     if (CmdSetDepthBounds) CmdSetDepthBounds(cb, cmd.f[0], cmd.f[1]); break;
            case SmSecCmd::SET_STEST:  if (CmdSetStencilTestEnable) CmdSetStencilTestEnable(cb, cmd.u[0]); break;
            case SmSecCmd::SET_SOP:    if (CmdSetStencilOp) CmdSetStencilOp(cb, (VkStencilFaceFlags)cmd.u[0], (VkStencilOp)cmd.u[1], (VkStencilOp)cmd.u[2], (VkStencilOp)cmd.u[3], (VkCompareOp)cmd.u[4]); break;
            case SmSecCmd::SET_SREF:   if (CmdSetStencilReference) CmdSetStencilReference(cb, (VkStencilFaceFlags)cmd.u[0], cmd.u[1]); break;
            case SmSecCmd::SET_SCMASK: if (CmdSetStencilCompareMask) CmdSetStencilCompareMask(cb, (VkStencilFaceFlags)cmd.u[0], cmd.u[1]); break;
            case SmSecCmd::SET_SWMASK: if (CmdSetStencilWriteMask) CmdSetStencilWriteMask(cb, (VkStencilFaceFlags)cmd.u[0], cmd.u[1]); break;
            case SmSecCmd::SET_DBIAS_EN: if (CmdSetDepthBiasEnable) CmdSetDepthBiasEnable(cb, cmd.u[0]); break;
            case SmSecCmd::SET_DBIAS:  if (CmdSetDepthBias) CmdSetDepthBias(cb, cmd.f[0], cmd.f[1], cmd.f[2]); break;
            case SmSecCmd::SET_RDISC:  if (CmdSetRasterizerDiscardEnable) CmdSetRasterizerDiscardEnable(cb, cmd.u[0]); break;
            case SmSecCmd::SET_PREST:  if (CmdSetPrimitiveRestartEnable) CmdSetPrimitiveRestartEnable(cb, cmd.u[0]); break;
            case SmSecCmd::SET_LW:     if (CmdSetLineWidth) CmdSetLineWidth(cb, cmd.f[0]); break;
            case SmSecCmd::SET_LSTIP:  if (CmdSetLineStippleEXT) CmdSetLineStippleEXT(cb, cmd.u[0], (uint16_t)cmd.u[1]); break;
            case SmSecCmd::SET_BCONST: if (CmdSetBlendConstants) CmdSetBlendConstants(cb, cmd.f); break;
            case SmSecCmd::BIND_VB: {
                uint32_t first = cmd.u[0], cnt = cmd.u[1];
                const uint64_t* bs = reinterpret_cast<const uint64_t*>(cmd.blob.data());
                const VkDeviceSize* offs = reinterpret_cast<const VkDeviceSize*>(cmd.blob.data() + cnt * 8);
                if (__builtin_expect(tap_on || tap_hide_cont, 0) && first == 0u && cnt >= 1u) {
                    tap_frame.cur_vb0_id = bs[0];
                    tap_frame.cur_vb0_off = offs[0];
                }
                scratch_vb.resize(cnt);
                scratch_vbo.resize(cnt);
                for (uint32_t k = 0; k < cnt; ++k) {
                    VkBuffer b = lookup(bufs, bs[k]);
                    scratch_vb[k] = b ? b : dummy_buf;
                    scratch_vbo[k] = b ? offs[k] : 0;
                    if (first + k < 16) { last_vb[first + k] = scratch_vb[k]; last_vb_off[first + k] = scratch_vbo[k]; }
                }
                CmdBindVertexBuffers(cb, first, cnt, scratch_vb.data(), scratch_vbo.data());
                break;
            }
            case SmSecCmd::BIND_VB2_STRIDE: {
                uint32_t first = cmd.u[0], cnt = cmd.u[1];
                bool has_st = (cmd.u[2] != 0u || (cmd.u[2] == 0u && cmd.u[3] == 0u));
                bool has_sz = (cmd.u[3] != 0u);
                size_t off = 0u;
                const VkDeviceSize* strides = nullptr;
                const VkDeviceSize* sizes = nullptr;
                if (has_st && cnt > 0 && cmd.blob.size() >= off + cnt * sizeof(VkDeviceSize)) {
                    strides = reinterpret_cast<const VkDeviceSize*>(cmd.blob.data() + off);
                    off += cnt * sizeof(VkDeviceSize);
                }
                if (has_sz && cnt > 0 && cmd.blob.size() >= off + cnt * sizeof(VkDeviceSize)) {
                    sizes = reinterpret_cast<const VkDeviceSize*>(cmd.blob.data() + off);
                }
                if (CmdBindVertexBuffers2 && cnt > 0 && (strides || sizes)) {
                    scratch_vb.resize(cnt);
                    scratch_vbo.resize(cnt);
                    for (uint32_t k = 0; k < cnt; ++k) {
                        scratch_vb[k] = (first + k < 16 && last_vb[first + k]) ? last_vb[first + k] : dummy_buf;
                        scratch_vbo[k] = (first + k < 16) ? last_vb_off[first + k] : 0;
                    }
                    CmdBindVertexBuffers2(cb, first, cnt, scratch_vb.data(), scratch_vbo.data(), sizes, strides);
                }
                break;
            }
            case SmSecCmd::BIND_IB: {
                if (__builtin_expect(tap_on || tap_hide_cont, 0)) {
                    tap_frame.cur_ib_id = cmd.h[0];
                    tap_frame.cur_ib_off = cmd.off[0];
                    tap_frame.cur_ib_type = cmd.u[0];
                }
                VkBuffer b = lookup(bufs, cmd.h[0]);
                if (b) CmdBindIndexBuffer(cb, b, cmd.off[0], (VkIndexType)cmd.u[0]);
                break;
            }
            case SmSecCmd::DRAW:
                if (tap_before_draw(0u, cmd.u[0], cmd.u[1], cmd.u[2], 0, 0, 0) && has_gfx_pipe)
                    CmdDraw(cb, cmd.u[0], cmd.u[1], cmd.u[2], cmd.u[3]);
                break;
            case SmSecCmd::DRAW_IDX:
                if (tap_before_draw(1u, cmd.u[0], cmd.u[1], cmd.u[2], cmd.i[0], 0, 0) && has_gfx_pipe)
                    CmdDrawIndexed(cb, cmd.u[0], cmd.u[1], cmd.u[2], cmd.i[0], cmd.u[3]);
                break;
            case SmSecCmd::DRAW_IND: {
                VkBuffer b = lookup(bufs, cmd.h[0]);
                if (tap_before_draw(2u, cmd.u[0], 1u, 0, 0, cmd.h[0], cmd.off[0], cmd.u[1], 0u) && b && has_gfx_pipe)
                    CmdDrawIndirect(cb, b, cmd.off[0], cmd.u[0], cmd.u[1]);
                break;
            }
            case SmSecCmd::DRAW_IDX_IND: {
                VkBuffer b = lookup(bufs, cmd.h[0]);
                if (tap_before_draw(2u, cmd.u[0], 1u, 0, 0, cmd.h[0], cmd.off[0], cmd.u[1], 1u) && b && has_gfx_pipe)
                    CmdDrawIndexedIndirect(cb, b, cmd.off[0], cmd.u[0], cmd.u[1]);
                break;
            }
            case SmSecCmd::DRAW_IND_CNT: {
                VkBuffer b = lookup(bufs, cmd.h[0]), cb_b = lookup(bufs, cmd.h[1]);
                if (tap_before_draw(2u, cmd.u[0], 1u, 0, 0, cmd.h[0], cmd.off[0], cmd.u[1], 0u) && b && cb_b && CmdDrawIndirectCount && has_gfx_pipe)
                    CmdDrawIndirectCount(cb, b, cmd.off[0], cb_b, cmd.off[1], cmd.u[0], cmd.u[1]);
                break;
            }
            case SmSecCmd::DRAW_IDX_IND_CNT: {
                VkBuffer b = lookup(bufs, cmd.h[0]), cb_b = lookup(bufs, cmd.h[1]);
                if (tap_before_draw(2u, cmd.u[0], 1u, 0, 0, cmd.h[0], cmd.off[0], cmd.u[1], 1u) && b && cb_b && CmdDrawIndexedIndirectCount && has_gfx_pipe)
                    CmdDrawIndexedIndirectCount(cb, b, cmd.off[0], cb_b, cmd.off[1], cmd.u[0], cmd.u[1]);
                break;
            }
            case SmSecCmd::DRAW_MESH_TASKS:
                if (tap_before_draw(3u, cmd.u[0] * cmd.u[1] * cmd.u[2], 1u, 0, 0, 0, 0) && CmdDrawMeshTasksEXT && has_mesh && has_gfx_pipe)
                    CmdDrawMeshTasksEXT(cb, cmd.u[0], cmd.u[1], cmd.u[2]);
                break;
            case SmSecCmd::DRAW_MESH_TASKS_IND: {
                VkBuffer b = lookup(bufs, cmd.h[0]);
                if (tap_before_draw(3u, cmd.u[0], 1u, 0, 0, cmd.h[0], cmd.off[0]) && b && CmdDrawMeshTasksIndirectEXT && has_mesh && has_gfx_pipe)
                    CmdDrawMeshTasksIndirectEXT(cb, b, cmd.off[0], cmd.u[0], cmd.u[1]);
                break;
            }
            case SmSecCmd::DRAW_MESH_TASKS_IND_CNT: {
                VkBuffer b = lookup(bufs, cmd.h[0]), cb_b = lookup(bufs, cmd.h[1]);
                if (tap_before_draw(3u, cmd.u[0], 1u, 0, 0, cmd.h[0], cmd.off[0]) && b && cb_b && CmdDrawMeshTasksIndirectCountEXT && has_mesh && has_gfx_pipe)
                    CmdDrawMeshTasksIndirectCountEXT(cb, b, cmd.off[0], cb_b, cmd.off[1], cmd.u[0], cmd.u[1]);
                break;
            }
            case SmSecCmd::BEGIN_COND_REND: {
                if (__builtin_expect(tap_id, 0) && (!tap_frame.in_rp || tap_frame.id_target_rps.count(tap_frame.cur_rp_idx) == 0)) break;
                VkBuffer b = lookup(bufs, cmd.h[0]);
                if (b && CmdBeginConditionalRenderingEXT && has_cond_rend) {
                    cur_cr = {VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT, nullptr,
                        b, cmd.off[0], (VkConditionalRenderingFlagsEXT)cmd.u[0]};
                    CmdBeginConditionalRenderingEXT(cb, &cur_cr);
                    active_cr = true;
                }
                break;
            }
            case SmSecCmd::END_COND_REND:
                if (CmdEndConditionalRenderingEXT && has_cond_rend && active_cr) {
                    CmdEndConditionalRenderingEXT(cb);
                    active_cr = false;
                }
                break;
            case SmSecCmd::SET_DBIAS2: {
                if (CmdSetDepthBias2EXT && has_dbias_ctrl) {
                    VkDepthBiasRepresentationInfoEXT ri{VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT, nullptr,
                        (VkDepthBiasRepresentationEXT)cmd.u[0], cmd.u[1] ? VK_TRUE : VK_FALSE};
                    VkDepthBiasInfoEXT dbi{VK_STRUCTURE_TYPE_DEPTH_BIAS_INFO_EXT, &ri, cmd.f[0], cmd.f[1], cmd.f[2]};
                    CmdSetDepthBias2EXT(cb, &dbi);
                } else if (CmdSetDepthBias) {
                    CmdSetDepthBias(cb, cmd.f[0], cmd.f[1], cmd.f[2]);
                }
                break;
            }
            case SmSecCmd::SET_VRS: {
                if (CmdSetFragmentShadingRateKHR && has_fsr) {
                    VkExtent2D fs{cmd.u[0], cmd.u[1]};
                    VkFragmentShadingRateCombinerOpKHR ops[2] = {
                        (VkFragmentShadingRateCombinerOpKHR)cmd.u[2],
                        (VkFragmentShadingRateCombinerOpKHR)cmd.u[3]
                    };
                    CmdSetFragmentShadingRateKHR(cb, &fs, ops);
                }
                break;
            }
            case SmSecCmd::SET_CWE: {
                if (CmdSetColorWriteEnableEXT && has_cwe) {
                    VkBool32 en[16]{};
                    uint32_t cnt = std::min(cmd.u[0], 14u);
                    for (uint32_t k = 0; k < cnt; ++k) en[k] = ((cmd.u[1] & (1u << k)) != 0u) ? VK_TRUE : VK_FALSE;
                    if (__builtin_expect(tap_norm && tap_frame.cur_rp_inline_id, 0)) {
                        const uint32_t extra = tap_frame.cur_rp_inline_draw_only ? 1u : ((tap_frame.cur_rp_orig_nc <= 6u) ? 2u : 1u);
                        for (uint32_t ek = 0; ek < extra && cnt < 16u; ++ek) en[cnt++] = VK_TRUE;
                    }
                    CmdSetColorWriteEnableEXT(cb, cnt, en);
                }
                break;
            }
            case SmSecCmd::SET_DRECT:
                if (CmdSetDiscardRectangleEXT && has_drect && cmd.blob.size() >= (size_t)cmd.u[1] * sizeof(VkRect2D))
                    CmdSetDiscardRectangleEXT(cb, cmd.u[0], cmd.u[1], reinterpret_cast<const VkRect2D*>(cmd.blob.data()));
                break;
            case SmSecCmd::SET_DRECT_EN:
                if (CmdSetDiscardRectangleEnableEXT && has_drect) CmdSetDiscardRectangleEnableEXT(cb, cmd.u[0] ? VK_TRUE : VK_FALSE);
                break;
            case SmSecCmd::SET_DRECT_MODE:
                if (CmdSetDiscardRectangleModeEXT && has_drect) CmdSetDiscardRectangleModeEXT(cb, (VkDiscardRectangleModeEXT)cmd.u[0]);
                break;
            case SmSecCmd::SET_VTX_IN: {
                size_t bsz = (size_t)cmd.u[0] * sizeof(VkVertexInputBindingDescription2EXT);
                size_t asz = (size_t)cmd.u[1] * sizeof(VkVertexInputAttributeDescription2EXT);
                if (CmdSetVertexInputEXT && has_vtx_in && cmd.blob.size() >= bsz + asz) {
                    const auto* bs = cmd.u[0] ? reinterpret_cast<const VkVertexInputBindingDescription2EXT*>(cmd.blob.data()) : nullptr;
                    const auto* as = cmd.u[1] ? reinterpret_cast<const VkVertexInputAttributeDescription2EXT*>(cmd.blob.data() + bsz) : nullptr;
                    CmdSetVertexInputEXT(cb, cmd.u[0], bs, cmd.u[1], as);
                }
                break;
            }
            case SmSecCmd::SET_SAMPLE_LOCS: {
                if (cmd.u[0] == 0xFFFFFFFFu) {
                    if (CmdSetSampleLocationsEnableEXT && has_sample_locs)
                        CmdSetSampleLocationsEnableEXT(cb, cmd.u[1] ? VK_TRUE : VK_FALSE);
                } else if (CmdSetSampleLocationsEXT && has_sample_locs) {
                    VkSampleLocationsInfoEXT sli{VK_STRUCTURE_TYPE_SAMPLE_LOCATIONS_INFO_EXT, nullptr,
                        (VkSampleCountFlagBits)cmd.u[1], {1u, 1u}, cmd.u[0],
                        (cmd.u[0] > 0u && cmd.blob.size() >= cmd.u[0] * sizeof(VkSampleLocationEXT))
                            ? reinterpret_cast<const VkSampleLocationEXT*>(cmd.blob.data()) : nullptr};
                    CmdSetSampleLocationsEXT(cb, &sli);
                }
                break;
            }
            case SmSecCmd::SET_PATCH_CP: {
                if (CmdSetPatchControlPointsEXT && cmd.u[0] > 0u)
                    CmdSetPatchControlPointsEXT(cb, cmd.u[0]);
                break;
            }
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
            case SmSecCmd::SET_RAST_SAMPLES: {
                if (CmdSetRasterizationSamplesEXT && has_eds3_samples && cmd.u[0] > 0u)
                    CmdSetRasterizationSamplesEXT(cb, (VkSampleCountFlagBits)cmd.u[0]);
                break;
            }
#endif
#ifdef VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME
            case SmSecCmd::SET_REND_ATT_LOCS: {
                if (CmdSetRenderingAttachmentLocationsKHR && has_dyn_rend_lr) {
                    VkRenderingAttachmentLocationInfoKHR li{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR, nullptr,
                        cmd.u[0], (cmd.u[1] && cmd.blob.size() >= cmd.u[0] * sizeof(uint32_t))
                                    ? reinterpret_cast<const uint32_t*>(cmd.blob.data()) : nullptr};
                    CmdSetRenderingAttachmentLocationsKHR(cb, &li);
                }
                break;
            }
            case SmSecCmd::SET_REND_IN_ATT_IDXS: {
                if (CmdSetRenderingInputAttachmentIndicesKHR && has_dyn_rend_lr) {
                    VkRenderingInputAttachmentIndexInfoKHR ii{VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO_KHR, nullptr,
                        cmd.u[0], (cmd.u[1] && cmd.blob.size() >= cmd.u[0] * sizeof(uint32_t))
                                    ? reinterpret_cast<const uint32_t*>(cmd.blob.data()) : nullptr, nullptr, nullptr};
                    CmdSetRenderingInputAttachmentIndicesKHR(cb, &ii);
                }
                break;
            }
#endif
            case SmSecCmd::DISPATCH:
            case SmSecCmd::DISPATCH_IND: {
                VkBuffer ind_b = (cmd.type == SmSecCmd::DISPATCH_IND) ? lookup(bufs, cmd.h[0]) : VK_NULL_HANDLE;
                if (!has_comp_pipe || (cmd.type == SmSecCmd::DISPATCH_IND && !ind_b)) break;
                bool did_taint_cs = false;
                const TaintPipeReflect* ctr_ptr = nullptr;
                if (__builtin_expect(tap_norm && taint_ready && taint_static_buf_hits > 0u && tap_frame.cur_comp_pipe_id != 0ull, 0)) {
                    const TaintPipeReflect& ctr = taint_get_comp_reflect(tap_frame.cur_comp_pipe_id);
                    if (ctr.cs_ref.has_ssbo_loads && ctr.cs_ref.has_ssbo_stores &&
                        taint_refs_touch_buf(ctr.cs_ref.refs, tap_frame.cur_comp_bound_ds, true, true)) {
                        VkPipeline tp = get_or_create_taint_comp_pipe(tap_frame.cur_comp_pipe_id);
                        if (tp) {
                            CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, tp);
                            did_taint_cs = true;
                            ctr_ptr = &ctr;
                        }
                    }
                }
                prepare_compat_comp_ds(cb, cur_comp_pipe_id_vvl, cur_comp_set_pls, cur_comp_set_dsids, comp_ds_restores);
                if (cmd.type == SmSecCmd::DISPATCH) CmdDispatch(cb, cmd.u[0], cmd.u[1], cmd.u[2]);
                else CmdDispatchIndirect(cb, ind_b, cmd.off[0]);
                for (const auto& rst : comp_ds_restores) {
                    CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, rst.pl, rst.set, 1u, &rst.orig_ds, 0u, nullptr);
                }
                if (__builtin_expect(did_taint_cs, 0)) {
                    if (active_cr && CmdEndConditionalRenderingEXT) CmdEndConditionalRenderingEXT(cb);
                    VkMemoryBarrier tmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
                    CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                       0, 1, &tmb, 0, nullptr, 0, nullptr);
                    if (active_cr && CmdBeginConditionalRenderingEXT) CmdBeginConditionalRenderingEXT(cb, &cur_cr);
                    if (ctr_ptr) taint_mark_ref_write_bufs_dirty(ctr_ptr->cs_ref.refs, tap_frame.cur_comp_bound_ds);
                    VkPipeline orig_p = resolve_pipe(tap_frame.cur_comp_pipe_id);
                    if (orig_p) CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, orig_p);
                }
                break;
            }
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
                rbi.pClearValues = (cmd.u[2] && cmd.blob.size() >= cmd.u[2] * sizeof(VkClearValue))
                    ? reinterpret_cast<const VkClearValue*>(cmd.blob.data()) : nullptr;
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
                if (rbi.renderPass && rbi.framebuffer) CmdBeginRenderPass(cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
                break;
            }
            case SmSecCmd::END_RP: {
                if (__builtin_expect(tap_id, 0)) {
                    if (tap_frame.in_rp && tap_frame.id_target_rps.count(tap_frame.cur_rp_idx) != 0) CmdEndRenderPass(cb);
                    tap_frame.in_rp = false;
                    break;
                }
                CmdEndRenderPass(cb);
                if (__builtin_expect(tap_norm, 0)) {
                    tap_on_rp_end(cb);
                }
                if (__builtin_expect(tap_on, 0)) tap_frame.in_rp = false;
                break;
            }
            case SmSecCmd::BEGIN_REND: {
                if (CmdBeginRendering && cmd.blob.size() >= sizeof(VkRenderingInfo)) {
                    VkRenderingInfo ri{};
                    size_t off = 0;
                    std::memcpy(&ri, cmd.blob.data() + off, sizeof(VkRenderingInfo)); off += sizeof(VkRenderingInfo);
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
                        std::memcpy(&cols[k], cmd.blob.data() + off, sizeof(VkRenderingAttachmentInfo));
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
                        std::memcpy(&dep, cmd.blob.data() + off, sizeof(VkRenderingAttachmentInfo)); off += sizeof(VkRenderingAttachmentInfo);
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
                        std::memcpy(&stn, cmd.blob.data() + off, sizeof(VkRenderingAttachmentInfo)); off += sizeof(VkRenderingAttachmentInfo);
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
                    if (cmd.u[3] != 0u && off + sizeof(VkRenderingFragmentShadingRateAttachmentInfoKHR) <= cmd.blob.size()) {
                        std::memcpy(&fsr_att, cmd.blob.data() + off, sizeof(fsr_att));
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
                                    cmd.blob.data() + sizeof(VkRenderingInfo) + k * sizeof(VkRenderingAttachmentInfo))->resolveImageView;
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
                                    cmd.blob.data() + sizeof(VkRenderingInfo) + nc * sizeof(VkRenderingAttachmentInfo))->resolveImageView;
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
            case SmSecCmd::COPY_BUF: {
                VkBuffer s = lookup(bufs, cmd.h[0]), d = lookup(bufs, cmd.h[1]);
                if (s && d && cmd.u[0]) {
                    if (__builtin_expect(pending_ind_ib_epochs != 0u, 0)) flush_pending_ind_ib_for_buf(cmd.h[1]);
                    res_versions.on_buf_write(cmd.h[1]);
                    const auto* regs = reinterpret_cast<const VkBufferCopy*>(cmd.blob.data());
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
                    const auto* regs = reinterpret_cast<const VkBufferImageCopy*>(cmd.blob.data());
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
                    CmdCopyImageToBuffer(cb, s, (VkImageLayout)cmd.u[0], d, cmd.u[1], reinterpret_cast<const VkBufferImageCopy*>(cmd.blob.data()));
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
                if (b && !cmd.blob.empty()) { if (__builtin_expect(pending_ind_ib_epochs != 0u, 0)) flush_pending_ind_ib_for_buf(cmd.h[0]); res_versions.on_buf_write(cmd.h[0]); CmdUpdateBuffer(cb, b, cmd.off[0], cmd.off[1], cmd.blob.data()); }
                break;
            }
            case SmSecCmd::CLEAR_ATT: {
                uint32_t ac = cmd.u[0], rc = cmd.u[1];
                if (ac && rc) {
                    const auto* atts = reinterpret_cast<const VkClearAttachment*>(cmd.blob.data());
                    const auto* rects = reinterpret_cast<const VkClearRect*>(cmd.blob.data() + ac * sizeof(VkClearAttachment));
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
                        reinterpret_cast<const VkClearColorValue*>(cmd.blob.data()), cmd.u[1],
                        reinterpret_cast<const VkImageSubresourceRange*>(cmd.blob.data() + sizeof(VkClearColorValue)));
                }
                break;
            }
            case SmSecCmd::CLR_DEP: {
                VkImage im = lookup(imgs, cmd.h[0]);
                if (im && cmd.u[1]) {
                    if (__builtin_expect(tap_norm && tap_frame.deferred_gbuf_cnt > 0u, 0)) tap_flush_deferred_gbuf_img(cb, cmd.h[0], active_cr, &cur_cr);
                    CmdClearDepthStencilImage(cb, im, (VkImageLayout)cmd.u[0],
                        reinterpret_cast<const VkClearDepthStencilValue*>(cmd.blob.data()), cmd.u[1],
                        reinterpret_cast<const VkImageSubresourceRange*>(cmd.blob.data() + sizeof(VkClearDepthStencilValue)));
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
                        reinterpret_cast<const VkImageBlit*>(cmd.blob.data()), (VkFilter)cmd.u[3]);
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
                        reinterpret_cast<const VkImageCopy*>(cmd.blob.data()));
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
                        reinterpret_cast<const VkImageResolve*>(cmd.blob.data()));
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
                    if (cmd.blob.size() >= need) {
                        const uint8_t* p = cmd.blob.data();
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
                    if (cmd.blob.size() >= need) {
                        const uint8_t* p = cmd.blob.data();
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
                if (CmdPushDescriptorSetKHR && cmd.u[2] > 0 && cmd.blob.size() >= cmd.u[2] * sizeof(VkWriteDescriptorSet)) {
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
                    std::vector<VkWriteDescriptorSet> ws(wc), out_ws;
                    std::memcpy(ws.data(), cmd.blob.data(), wc * sizeof(VkWriteDescriptorSet));
                    size_t off = wc * sizeof(VkWriteDescriptorSet);
                    std::vector<std::vector<VkDescriptorBufferInfo>> bis(wc);
                    std::vector<std::vector<VkDescriptorImageInfo>> iis(wc);
                    std::vector<std::vector<VkBufferView>> tvs(wc);
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                    std::vector<std::vector<VkAccelerationStructureKHR>> as_lists(wc);
                    std::vector<VkWriteDescriptorSetAccelerationStructureKHR> as_writes(wc);
#endif
                    for (uint32_t k = 0; k < wc; ++k) {
                        bool has_as_w = (ws[k].pNext == (const void*)(uintptr_t)1u);
                        ws[k].pNext = nullptr;
                        ws[k].dstSet = VK_NULL_HANDLE;
                        uint32_t dc = ws[k].descriptorCount;
                        bool has_i = (ws[k].pImageInfo != nullptr);
                        bool has_b = (ws[k].pBufferInfo != nullptr);
                        bool has_t = (ws[k].pTexelBufferView != nullptr);
                        ws[k].pImageInfo = nullptr; ws[k].pBufferInfo = nullptr; ws[k].pTexelBufferView = nullptr;
                        if (has_as_w && off + dc * sizeof(uint64_t) <= cmd.blob.size()) {
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                            as_lists[k].resize(dc);
                            for (uint32_t j = 0; j < dc; ++j) {
                                uint64_t r_as = 0;
                                std::memcpy(&r_as, cmd.blob.data() + off, 8); off += 8;
                                as_lists[k][j] = r_as ? lookup(asses, r_as) : VK_NULL_HANDLE;
                            }
                            if (has_as && dc > 0) {
                                as_writes[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR, nullptr, dc, as_lists[k].data()};
                                ws[k].pNext = &as_writes[k];
                                out_ws.push_back(ws[k]);
                            }
#else
                            off += dc * sizeof(uint64_t);
#endif
                        } else if (has_i && off + dc * sizeof(VkDescriptorImageInfo) <= cmd.blob.size()) {
                            iis[k].resize(dc);
                            std::memcpy(iis[k].data(), cmd.blob.data() + off, dc * sizeof(VkDescriptorImageInfo));
                            off += dc * sizeof(VkDescriptorImageInfo);
                            for (uint32_t j = 0; j < dc; ++j) {
                                uint64_t r_smp = (uint64_t)(uintptr_t)iis[k][j].sampler;
                                uint64_t r_iv  = (uint64_t)(uintptr_t)iis[k][j].imageView;
                                if (track_push_img && push_snap_id && ws[k].descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER) {
                                    tap_frame.ds_snaps[push_snap_id].get_or_add(ws[k].dstBinding).set((size_t)ws[k].dstArrayElement + j, r_iv);
                                }
                                VkSampler smp = r_smp ? lookup(samps, r_smp) : VK_NULL_HANDLE;
                                VkImageView iv = r_iv ? lookup(views, r_iv) : VK_NULL_HANDLE;
                                if (r_iv && !iv) stat_missing_handle++;
                                if (ws[k].descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER) {
                                    iis[k][j].sampler = smp ? smp : dummy_samp;
                                    iis[k][j].imageView = VK_NULL_HANDLE;
                                } else if (ws[k].descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
                                    iis[k][j].sampler = smp ? smp : dummy_samp;
                                    iis[k][j].imageView = iv ? iv : ((r_iv == 0 && has_null_desc) ? VK_NULL_HANDLE : dummy_view);
                                } else {
                                    iis[k][j].sampler = VK_NULL_HANDLE;
                                    iis[k][j].imageView = iv ? iv : ((r_iv == 0 && has_null_desc) ? VK_NULL_HANDLE : dummy_view);
                                }
                                if (iis[k][j].imageLayout == VK_IMAGE_LAYOUT_UNDEFINED) iis[k][j].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                            }
                            ws[k].pImageInfo = iis[k].data();
                            if (dc > 0) out_ws.push_back(ws[k]);
                        } else if (has_b && off + dc * sizeof(VkDescriptorBufferInfo) <= cmd.blob.size()) {
                            bis[k].resize(dc);
                            std::memcpy(bis[k].data(), cmd.blob.data() + off, dc * sizeof(VkDescriptorBufferInfo));
                            off += dc * sizeof(VkDescriptorBufferInfo);
                            for (uint32_t j = 0; j < dc; ++j) {
                                uint64_t r_b = (uint64_t)(uintptr_t)bis[k][j].buffer;
                                VkBuffer b = r_b ? lookup(bufs, r_b) : VK_NULL_HANDLE;
                                if (b) bis[k][j].buffer = b;
                                else if (r_b == 0 && has_null_desc) { bis[k][j].buffer = VK_NULL_HANDLE; bis[k][j].offset = 0; bis[k][j].range = VK_WHOLE_SIZE; }
                                else { if (r_b) stat_missing_handle++; bis[k][j].buffer = dummy_buf; bis[k][j].offset = 0; bis[k][j].range = 256; }
                            }
                            ws[k].pBufferInfo = bis[k].data();
                            if (dc > 0) out_ws.push_back(ws[k]);
                        } else if (has_t && off + dc * sizeof(VkBufferView) <= cmd.blob.size()) {
                            tvs[k].resize(dc);
                            std::memcpy(tvs[k].data(), cmd.blob.data() + off, dc * sizeof(VkBufferView));
                            off += dc * sizeof(VkBufferView);
                            for (uint32_t j = 0; j < dc; ++j) {
                                uint64_t r_bv = (uint64_t)(uintptr_t)tvs[k][j];
                                VkBufferView bv = r_bv ? lookup(bviews, r_bv) : VK_NULL_HANDLE;
                                if (r_bv && !bv) stat_missing_handle++;
                                tvs[k][j] = bv ? bv : ((r_bv == 0 && has_null_desc) ? VK_NULL_HANDLE : dummy_bview);
                            }
                            ws[k].pTexelBufferView = tvs[k].data();
                            if (dc > 0) out_ws.push_back(ws[k]);
                        }
                    }
                    if (pl && !out_ws.empty()) CmdPushDescriptorSetKHR(cb, (VkPipelineBindPoint)cmd.u[0], pl, cmd.u[1], (uint32_t)out_ws.size(), out_ws.data());
                }
                break;
            }
            // v4.0 QueryPool Commands
            case SmSecCmd::RESET_QPOOL: {
                VkQueryPool qp = lookup(qpools, cmd.h[0]);
                if (qp && CmdResetQueryPool) { CmdResetQueryPool(cb, qp, cmd.u[0], cmd.u[1]); stat_qpool_ops++; }
                break;
            }
            case SmSecCmd::BEGIN_Q: {
                VkQueryPool qp = lookup(qpools, cmd.h[0]);
                if (qp && CmdBeginQuery) { CmdBeginQuery(cb, qp, cmd.u[0], (VkQueryControlFlags)cmd.u[1]); stat_qpool_ops++; }
                break;
            }
            case SmSecCmd::END_Q: {
                VkQueryPool qp = lookup(qpools, cmd.h[0]);
                if (qp && CmdEndQuery) { CmdEndQuery(cb, qp, cmd.u[0]); stat_qpool_ops++; }
                break;
            }
            case SmSecCmd::BEGIN_Q_IDX: {
                VkQueryPool qp = lookup(qpools, cmd.h[0]);
                if (qp && CmdBeginQueryIndexedEXT) { CmdBeginQueryIndexedEXT(cb, qp, cmd.u[0], (VkQueryControlFlags)cmd.u[1], cmd.u[2]); stat_qpool_ops++; }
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
                    CmdCopyQueryPoolResults(cb, qp, cmd.u[0], cmd.u[1], dst, cmd.off[0], cmd.off[1], (VkQueryResultFlags)cmd.u[2]);
                    stat_qpool_ops++;
                }
                break;
            }
            case SmSecCmd::WRITE_TS: {
                VkQueryPool qp = lookup(qpools, cmd.h[0]);
                if (qp && CmdWriteTimestamp) { CmdWriteTimestamp(cb, (VkPipelineStageFlagBits)cmd.u[0], qp, cmd.u[1]); stat_qpool_ops++; }
                break;
            }
            case SmSecCmd::WRITE_TS2: {
                VkQueryPool qp = lookup(qpools, cmd.h[0]);
                if (qp) {
                    if (CmdWriteTimestamp2 && has_sync2) { CmdWriteTimestamp2(cb, (VkPipelineStageFlags2)cmd.off[0], qp, cmd.u[0]); stat_qpool_ops++; }
                    else if (CmdWriteTimestamp) { CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qp, cmd.u[0]); stat_qpool_ops++; }
                }
                break;
            }
            // v4.0 Ray Tracing (AS + TraceRays) & Micromap Commands
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
            case SmSecCmd::BUILD_AS:
            case SmSecCmd::BUILD_AS_IND: {
                if (has_as && CmdBuildAccelerationStructuresKHR && !cmd.blob.empty()) {
                    auto reloc_bda = [&](uint64_t a) -> uint64_t {
                        return bda_reloc.translate_addr(a);
                    };
                    Cursor bc{cmd.blob.data(), cmd.blob.size(), 0, true};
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
                        if (!has_as_cr && max_scratch_need > 0 && rt_scratch_bda != 0 && max_scratch_need <= rt_scratch_cap) {
                            for (auto& bi : b_infos) bi.scratchData.deviceAddress = rt_scratch_bda;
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
                    }
                }
                break;
            }
            case SmSecCmd::WRITE_AS_PROPS: {
                if (has_as && CmdWriteAccelerationStructuresPropertiesKHR && cmd.u[0] > 0 && cmd.blob.size() >= cmd.u[0] * 8u) {
                    VkQueryPool qp = lookup(qpools, cmd.h[0]);
                    const uint64_t* ids = reinterpret_cast<const uint64_t*>(cmd.blob.data());
                    std::vector<VkAccelerationStructureKHR> live_as;
                    for (uint32_t i = 0; i < cmd.u[0]; ++i) {
                        VkAccelerationStructureKHR a = lookup(asses, ids[i]);
                        if (a) live_as.push_back(a);
                    }
                    if (qp && !live_as.empty()) {
                        CmdWriteAccelerationStructuresPropertiesKHR(cb, (uint32_t)live_as.size(), live_as.data(),
                                                                    (VkQueryType)cmd.u[1], qp, cmd.u[2]);
                    }
                }
                break;
            }
#endif
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
            case SmSecCmd::TRACE_RAYS: {
                if (has_rt_pipe && CmdTraceRaysKHR && cmd.blob.size() >= 4 * sizeof(VkStridedDeviceAddressRegionKHR)) {
                    VkStridedDeviceAddressRegionKHR regs[4];
                    std::memcpy(regs, cmd.blob.data(), sizeof(regs));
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
                if (has_rt_pipe && CmdTraceRaysIndirectKHR && cmd.blob.size() >= 4 * sizeof(VkStridedDeviceAddressRegionKHR)) {
                    VkStridedDeviceAddressRegionKHR regs[4];
                    std::memcpy(regs, cmd.blob.data(), sizeof(regs));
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
                if (has_rt_pipe && has_rt_maint1 && CmdTraceRaysIndirect2KHR) {
                    uint64_t ia = bda_reloc.translate_addr(cmd.off[0]);
                    CmdTraceRaysIndirect2KHR(cb, ia);
                    stat_trace_rays++;
                }
                break;
            }
#endif
            case SmSecCmd::SET_RT_STACK_SIZE:
                if (has_rt_pipe && CmdSetRayTracingPipelineStackSizeKHR) CmdSetRayTracingPipelineStackSizeKHR(cb, cmd.u[0]);
                break;
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
            case SmSecCmd::BUILD_MICROMAP: {
                if (has_omm && CmdBuildMicromapsEXT && !cmd.blob.empty()) {
                    auto reloc_bda = [&](uint64_t a) -> uint64_t {
                        return bda_reloc.translate_addr(a);
                    };
                    Cursor mc{cmd.blob.data(), cmd.blob.size(), 0, true};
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
            default: break;
        }
    }
    if (__builtin_expect(track_cb_span, 0)) {
        const uint64_t skey = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&bin)) ^
                              (static_cast<uint64_t>(span_first_rp) * 0x9e3779b97f4a7c15ull);
        tap_frame.cb_spans[skey] = TapCbSpan{
            span_first_rp, tap_frame.next_rp_idx, tap_frame.next_draw_id,
            span_susp_in, (ended_suspended || tap_frame.in_rp), span_has_buf_se
        };
    }
    EndCommandBuffer(cb);
    prof_cb_rec_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rt0).count();
    return ended_suspended;
}

void VkReplayEngine::replay_cb_blob(const std::vector<uint8_t>& bin) {
    VkCommandBuffer cb = acquire_cb();
    bool ended_suspended = record_cb_blob_into(cb, bin, true);
    in_suspended_rp = ended_suspended;
    if (sync_mode) {
        if (!ended_suspended) flush_pending_cbs();
    } else if (!ended_suspended && (slots[cur_slot].cb_used - slots[cur_slot].cb_submitted) >= 12) {
        submit_current_batch(false);
    }
}

} // namespace smrast::replay
