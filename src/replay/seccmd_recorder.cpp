// Part of libsmrast_replay (seccmd_recorder)
#include "smrast/replay/seccmd_ctx.h"

namespace smrast::replay {

void VkReplayEngine::destroy_rec_ctx(SecCmdRecCtx* p) { delete p; }

bool VkReplayEngine::record_cb_blob_into(VkCommandBuffer cb, const std::vector<uint8_t>& bin, bool do_preamble) {
    auto rt0 = std::chrono::steady_clock::now();
    Cursor c{bin.data(), bin.size(), 0, true};
    uint32_t n = c.u32();
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    BeginCommandBuffer(cb, &bi);
    if (do_preamble && !in_suspended_rp) emit_pending_preamble(cb);
    if (!scratch_rec_ctx) scratch_rec_ctx = new SecCmdRecCtx();
    SecCmdRecCtx& ctx = *scratch_rec_ctx;
    ctx.reset_fast();
    ctx.in_any_rp = in_suspended_rp;
    static const bool disable_rp7_global = (getenv("SMRAST_NO_RP7") != nullptr && atoi(getenv("SMRAST_NO_RP7")) != 0);
    ctx.disable_rp7_global = disable_rp7_global;
    ctx.tap_on = tap_frame.active;
    ctx.tap_norm = (ctx.tap_on && tap_frame.pass_mode == TapPassMode::NORMAL);
    ctx.tap_id = (ctx.tap_on && tap_frame.pass_mode == TapPassMode::ID_PASS);
    ctx.tap_hide = (ctx.tap_on && tap_frame.pass_mode == TapPassMode::HIDE);
    ctx.want_rp7_save = (ctx.tap_norm && tap_cfg.asset_mrt_enabled && !disable_rp7_global && !is_vkd3d_trace);
    ctx.track_cb_span = (ctx.tap_norm && (tap_cfg.id_pass_enabled || tap_cfg.asset_mrt_enabled || tap_cfg.auto_roi_enabled || tap_cfg.dual_hide_enabled));
    const uint32_t span_first_rp = tap_frame.next_rp_idx;
    const bool span_susp_in = (in_suspended_rp || tap_frame.cur_rp_suspended || tap_frame.in_rp);
    ctx.tap_hide_cont = tap_cfg.hide_continuous && !ctx.tap_id;
    const bool track_cb_span = ctx.track_cb_span;
    auto& cur_comp_pipe_id_vvl = ctx.cur_comp_pipe_id_vvl; (void)cur_comp_pipe_id_vvl;
    auto& cur_comp_set_pls = ctx.cur_comp_set_pls; (void)cur_comp_set_pls;
    auto& cur_comp_set_dsids = ctx.cur_comp_set_dsids; (void)cur_comp_set_dsids;
    auto& comp_ds_restores = ctx.comp_ds_restores; (void)comp_ds_restores;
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
                        if (CmdSetRasterizationSamplesEXT && has_eds3_samples && !pipe_dyn_samples.empty()) {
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
    // Tiny 4-entry L1 cache for hot descriptor sets bound repeatedly inside a CB
    // (safe: record_cb_blob_into never erases/clears dss or bound_non_uab_ds, and std::unordered_map
    // guarantees pointer/reference stability across insertions).
    struct CbDsFastEntry { uint64_t id = UINT64_MAX; VkDescriptorSet ds = VK_NULL_HANDLE; DsBindEpoch* ep = nullptr; };
    CbDsFastEntry cb_ds_cache[4];
    uint32_t cb_ds_next = 0u;
    SmSecCmd& cmd = scratch_cmd;
    // Universal VVL compliance: pre-reset any dirty query slots that this CB will reuse
    // before resetting (including queries executed inside a RenderPass, where CmdResetQueryPool is illegal).
    if (__builtin_expect(!in_suspended_rp && !tap_id && n > 0u && CmdResetQueryPool && qpool_dirty.any_dirty(), 0)) {
        Cursor pc = c;
        QueryPoolDirtyTracker::CbPreResetPlanner planner(qpool_dirty);
        constexpr size_t kFixedPayload = sizeof(cmd.u) + sizeof(cmd.i) + sizeof(cmd.f) + sizeof(cmd.h) + sizeof(cmd.off);
        constexpr size_t kSkipIF = sizeof(cmd.i) + sizeof(cmd.f);
        constexpr size_t kSkipTail = sizeof(cmd.h) - sizeof(uint64_t) + sizeof(cmd.off);
        for (uint32_t qi = 0; qi < n && pc.ok; ++qi) {
            const SmSecCmd::Type qtype = static_cast<SmSecCmd::Type>(pc.u8());
            if (qtype == SmSecCmd::RESET_QPOOL || qtype == SmSecCmd::COPY_QPOOL_RES ||
                qtype == SmSecCmd::BEGIN_Q || qtype == SmSecCmd::BEGIN_Q_IDX ||
                qtype == SmSecCmd::WRITE_TS || qtype == SmSecCmd::WRITE_TS2 ||
                qtype == SmSecCmd::WRITE_AS_PROPS) {
                uint32_t qu[8]{};
                if (!pc.pod(qu)) break;
                pc.skip(kSkipIF);
                uint64_t qid = pc.u64();
                pc.skip(kSkipTail);
                if (!pc.ok) break;
                if (qtype == SmSecCmd::RESET_QPOOL) planner.note_reset(qid, qu[0], qu[1]);
                else if (qtype == SmSecCmd::COPY_QPOOL_RES) planner.note_copy_read(qid, qu[0], qu[1]);
                else if (qtype == SmSecCmd::WRITE_TS) planner.note_write(qid, qu[1]);
                else if (qtype == SmSecCmd::WRITE_AS_PROPS) { for (uint32_t k = 0; k < qu[0]; ++k) planner.note_write(qid, qu[2] + k); }
                else planner.note_write(qid, qu[0]);
            } else {
                pc.skip(kFixedPayload);
            }
            const uint32_t qblen = pc.u32();
            if (qblen) pc.skip(qblen);
            const uint32_t qdcnt = pc.u32();
            if (qdcnt) pc.skip(static_cast<size_t>(qdcnt) * 4u);
        }
        std::vector<QueryPoolDirtyTracker::ResetRange> preresets;
        planner.finalize(preresets);
        for (const auto& r : preresets) {
            VkQueryPool qp = lookup(qpools, r.qid);
            if (qp && r.count > 0u) {
                CmdResetQueryPool(cb, qp, r.first, r.count);
                qpool_dirty.mark_clean(r.qid, r.first, r.count);
                clear_snap_qpool_slots(r.qid, r.first, r.count);
                if (__builtin_expect(snapshot_recording, 0)) clear_snap_qpool_deferred(r.qid, r.first, r.count);
            }
        }
    }
    for (uint32_t idx = 0; idx < n && c.ok; ++idx) {
        cmd.type = (SmSecCmd::Type)c.u8();
        if (!c.pod(cmd.u) || !c.pod(cmd.i) || !c.pod(cmd.f) || !c.pod(cmd.h) || !c.pod(cmd.off)) break;
        uint32_t blen = c.u32();
        if (blen) {
            const uint8_t* bp = c.bytes(blen);
            if (!bp) break;
            // Zero-copy view when 8-byte aligned or for commands that exclusively read via memcpy
            if ((((uintptr_t)bp & 7u) == 0u) ||
                cmd.type == SmSecCmd::PUSH_DESC ||
                cmd.type == SmSecCmd::BARRIER ||
                cmd.type == SmSecCmd::BEGIN_REND) {
                cmd.blob_view_ptr = bp;
                cmd.blob_view_len = blen;
            } else {
                cmd.blob_view_ptr = nullptr;
                cmd.blob_view_len = 0u;
                cmd.blob.resize(blen);
                std::memcpy(cmd.blob.data(), bp, blen);
            }
        } else {
            cmd.blob_view_ptr = nullptr;
            cmd.blob_view_len = 0u;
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
            ctx.rp7_touched = true;
            cmd.materialize_blob();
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
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
                else if ((VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
                    ctx.has_rt_pipe_bound = (p != VK_NULL_HANDLE);
                }
#endif
                if (p) {
                    CmdBindPipeline(cb, (VkPipelineBindPoint)cmd.u[0], p);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
                    if ((VkPipelineBindPoint)cmd.u[0] == VK_PIPELINE_BIND_POINT_GRAPHICS && CmdSetRasterizationSamplesEXT && has_eds3_samples && !pipe_dyn_samples.empty()) {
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
                const uint64_t* raw_s = reinterpret_cast<const uint64_t*>(cmd.blob_data());
                const uint32_t first_set = cmd.u[1];
                for (uint32_t k = 0; k < cnt; ++k) {
                    uint64_t dsid = 0ull;
                    std::memcpy(&dsid, reinterpret_cast<const uint8_t*>(raw_s) + k * sizeof(uint64_t), sizeof(uint64_t));
                    CbDsFastEntry* cde = nullptr;
                    for (uint32_t ci = 0u; ci < 4u; ++ci) {
                        if (cb_ds_cache[ci].id == dsid) { cde = &cb_ds_cache[ci]; break; }
                    }
                    if (!cde) {
                        cde = &cb_ds_cache[cb_ds_next++ & 3u];
                        cde->id = dsid;
                        cde->ds = lookup(dss, dsid);
                        cde->ep = nullptr;
                    }
                    scratch_ds[k] = cde->ds;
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
                            if (!cde->ep) cde->ep = &bound_non_uab_ds[dsid];
                            auto& st = *cde->ep;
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
                if (__builtin_expect(tap_norm, 0) && !cmd.blob_empty()) {
                    uint32_t poff = cmd.u[1], psz = std::min<uint32_t>(cmd.u[2], (uint32_t)cmd.blob_size());
                    if (poff < sizeof(tap_frame.cur_pc)) {
                        uint32_t ncpy = std::min<uint32_t>(psz, (uint32_t)sizeof(tap_frame.cur_pc) - poff);
                        std::memcpy(tap_frame.cur_pc + poff, cmd.blob_data(), ncpy);
                        if (poff + ncpy > tap_frame.cur_pc_len) tap_frame.cur_pc_len = poff + ncpy;
                    }
                }
                VkPipelineLayout pl = lookup(pls, cmd.h[0]);
                if (pl && !cmd.blob_empty()) {
                    if (!bda_reloc.empty()) {
                        std::vector<uint8_t> tmp(cmd.blob_data(), cmd.blob_data() + cmd.blob_size());
                        relocate_bda_bytes(tmp.data(), tmp.size());
                        CmdPushConstants(cb, pl, (VkShaderStageFlags)cmd.u[0], cmd.u[1], cmd.u[2], tmp.data());
                    } else {
                        CmdPushConstants(cb, pl, (VkShaderStageFlags)cmd.u[0], cmd.u[1], cmd.u[2], cmd.blob_data());
                    }
                }
                break;
            }
            case SmSecCmd::SET_VP:
                if (!cmd.blob_empty()) {
                    if (cmd.u[2] == 1u && CmdSetViewportWithCount)
                        CmdSetViewportWithCount(cb, cmd.u[1], reinterpret_cast<const VkViewport*>(cmd.blob_data()));
                    else
                        CmdSetViewport(cb, cmd.u[0], cmd.u[1], reinterpret_cast<const VkViewport*>(cmd.blob_data()));
                }
                break;
            case SmSecCmd::SET_SC:
                if (!cmd.blob_empty()) {
                    if (cmd.u[2] == 1u && CmdSetScissorWithCount)
                        CmdSetScissorWithCount(cb, cmd.u[1], reinterpret_cast<const VkRect2D*>(cmd.blob_data()));
                    else
                        CmdSetScissor(cb, cmd.u[0], cmd.u[1], reinterpret_cast<const VkRect2D*>(cmd.blob_data()));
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
                const uint64_t* bs = reinterpret_cast<const uint64_t*>(cmd.blob_data());
                const VkDeviceSize* offs = reinterpret_cast<const VkDeviceSize*>(cmd.blob_data() + cnt * 8);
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
                if (has_st && cnt > 0 && cmd.blob_size() >= off + cnt * sizeof(VkDeviceSize)) {
                    strides = reinterpret_cast<const VkDeviceSize*>(cmd.blob_data() + off);
                    off += cnt * sizeof(VkDeviceSize);
                }
                if (has_sz && cnt > 0 && cmd.blob_size() >= off + cnt * sizeof(VkDeviceSize)) {
                    sizes = reinterpret_cast<const VkDeviceSize*>(cmd.blob_data() + off);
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
                if (CmdSetDiscardRectangleEXT && has_drect && cmd.blob_size() >= (size_t)cmd.u[1] * sizeof(VkRect2D))
                    CmdSetDiscardRectangleEXT(cb, cmd.u[0], cmd.u[1], reinterpret_cast<const VkRect2D*>(cmd.blob_data()));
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
                if (CmdSetVertexInputEXT && has_vtx_in && cmd.blob_size() >= bsz + asz) {
                    const auto* bs = cmd.u[0] ? reinterpret_cast<const VkVertexInputBindingDescription2EXT*>(cmd.blob_data()) : nullptr;
                    const auto* as = cmd.u[1] ? reinterpret_cast<const VkVertexInputAttributeDescription2EXT*>(cmd.blob_data() + bsz) : nullptr;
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
                        (cmd.u[0] > 0u && cmd.blob_size() >= cmd.u[0] * sizeof(VkSampleLocationEXT))
                            ? reinterpret_cast<const VkSampleLocationEXT*>(cmd.blob_data()) : nullptr};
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
                        cmd.u[0], (cmd.u[1] && cmd.blob_size() >= cmd.u[0] * sizeof(uint32_t))
                                    ? reinterpret_cast<const uint32_t*>(cmd.blob_data()) : nullptr};
                    CmdSetRenderingAttachmentLocationsKHR(cb, &li);
                }
                break;
            }
            case SmSecCmd::SET_REND_IN_ATT_IDXS: {
                if (CmdSetRenderingInputAttachmentIndicesKHR && has_dyn_rend_lr) {
                    VkRenderingInputAttachmentIndexInfoKHR ii{VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO_KHR, nullptr,
                        cmd.u[0], (cmd.u[1] && cmd.blob_size() >= cmd.u[0] * sizeof(uint32_t))
                                    ? reinterpret_cast<const uint32_t*>(cmd.blob_data()) : nullptr, nullptr, nullptr};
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
            default: {
                ctx.cur_cursor = &c;
                ctx.cur_idx = idx;
                ctx.cur_n = n;
                if (!record_seccmd_render_pass(cb, cmd, ctx)) {
                    record_seccmd_transfer_sync_rt(cb, cmd, ctx);
                }
                break;
            }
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
