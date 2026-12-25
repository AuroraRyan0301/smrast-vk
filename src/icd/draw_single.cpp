// draw_single.cpp — DrawCoreCtx non-batched single-draw execution (PASS 0..5)
#include "draw_local.h"

namespace smrast::icd {

void DrawCoreCtx::execute_single_draw() {
    auto& S = *S_ptr; (void)S;
    if (mesh_wave_elig && !m4_yslice_ok && tx * ty > 16u && S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL) {
        const uint32_t s_max_tpt_mw = sm_slot_max_tris_per_tile(S, tx, ty);
        const uint32_t s_m4_vm_mw = sm_m4_var_mask(false, false, false, false,
                                                   eff_db_en || ((s_slot_extra_cfg & 512u) != 0u),
                                                   dep_img != nullptr, s_slot_extra_cfg, false);
        VkPipeline mw_m4_pipe = sm_get_fs_m4_pipe(dev, pipe, s_m4_vm_mw, false, use_fs_nobind, false);
        if (mw_m4_pipe != VK_NULL_HANDLE && mw_m4_pipe != pipe->fs_comp_pipe) {
            auto* fup = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + slot * sizeof(SmFsParamsUBO));
            fup->peel_in_base  = 0u;
            fup->ws_cursor_idx = 0u;
            fup->mat_filter_id = 0u;
            fup->extra_cfg     = (s_slot_extra_cfg & ~8388608u);
            fup->qv_vb0_lo     = (uint32_t)(S.tile_count_bda & 0xFFFFFFFFULL);
            fup->qv_vb0_hi     = (uint32_t)(S.tile_count_bda >> 32);
            fup->qv_vb1_lo     = (uint32_t)(S.tile_bins_bda & 0xFFFFFFFFULL);
            fup->qv_vb1_hi     = (uint32_t)(S.tile_bins_bda >> 32);
            fup->qv_vb0_stride = s_max_tpt_mw;
            fup->qv_vb1_stride = cap_tiles;
            fup->qv_vcount     = rflags;
            fup->qv_fvert      = ty;
            fup->qv_finst      = fine_rflags2;

            SmMeshWaveDraw mw{};
            mw.pipe              = pipe;
            mw.rslot             = rslot;
            mw.slot              = slot;
            mw.W = W; mw.H = H; mw.tx = tx; mw.ty = ty;
            mw.cap_tiles         = cap_tiles;
            mw.s_max_tpt         = s_max_tpt_mw;
            mw.gs_verts_per_prim = gs_verts_per_prim;
            mw.bin_topo_code     = bin_topo_code;
            mw.extra_v_base      = extra_v_base;
            mw.gs_max_out_prims  = gs_max_out_prims;
            mw.mesh_is_indirect  = mesh_args->is_indirect;
            mw.mesh_gx           = mesh_args->gx;
            mw.mesh_gy           = mesh_args->gy;
            mw.mesh_gz           = mesh_args->gz;
            mw.mpc.task_buf_bda  = 0ULL; // !pipe->has_task: no task payload header to reset
            mw.mpc.disp_cmds_bda = S.ind_disp_bda;
            mw.mpc.tile_cnt_bda  = S.tile_count_bda;
            mw.mpc.ind_buf_bda   = (mesh_args->is_indirect && mesh_args->ind_buf) ? (mesh_args->ind_buf->bda_addr + mesh_args->ind_off) : 0ULL;
            mw.mpc.cnt_buf_bda   = (mesh_args->is_indirect && mesh_args->cnt_buf) ? (mesh_args->cnt_buf->bda_addr + mesh_args->cnt_off) : 0ULL;
            mw.mpc.meta_idx      = cap_tiles;
            mw.mpc.draw_idx      = mesh_args->draw_idx;
            mw.mpc.ind_stride    = mesh_args->ind_stride;
            mw.mpc.gx            = mesh_args->gx;
            mw.mpc.gy            = mesh_args->gy;
            mw.mpc.gz            = mesh_args->gz;
            mw.mpc.flags         = 1u | (mesh_args->is_indirect ? 2u : 0u) | ((mesh_args->is_indirect && mesh_args->cnt_buf) ? 4u : 0u);
            SmBinPC mw_bpc       = { 0xFFFFFFFFu, eff_vstride, W, H, tx, ty, s_max_tpt_mw, rflags,
                                     vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth,
                                     sc_x0, bin_sc_y0, sc_x1, bin_sc_y1,
                                     tris_per_inst, verts_per_inst,
                                     extra_v_base, extra_t_base,
                                     eff_dbias_const, eff_dbias_slope, eff_dbias_clamp, eff_line_width, 0u, 0u,
                                     rflags2, eff_min_db, eff_max_db, cap_tiles };
            static_assert(sizeof(SmBinPC) == sizeof(mw.bpc_words), "SmBinPC size mismatch");
            memcpy(mw.bpc_words, &mw_bpc, sizeof(SmBinPC));
            mw.bin_pipe          = sm_select_bin_pipe(dev->rast, false, mw_bpc.flags, mw_bpc.flags2, false);
            mw.m4_pipe           = mw_m4_pipe;
            mw.single_fs_pl      = use_fs_nobind ? pipe->layout->sm_fs_layout
                                                 : (pipe->fs_canon_layout ? pipe->fs_canon_layout : pipe->layout->sm_fs_layout);
            mw.use_fs_nobind     = use_fs_nobind;
            mw.bind_fs_bl_ds     = (!use_fs_nobind && pipe->fs_bindless_ok && dev->rast.bindless_ds != VK_NULL_HANDLE);
            mw.cur_gs_ds         = cur_gs_ds;
            mw.cur_gs_fin_ds     = cur_gs_fin_ds;
            mw.cur_bin_ds        = cur_bin_ds;
            mw.cur_fs_ds         = cur_fs_ds;
            mw.gfx_set_mask      = scb->gfx_set_mask;
            const uint32_t max_s = std::min<uint32_t>(pipe->layout->sm_set_index, 16u);
            for (uint32_t s = 0; s < max_s; ++s) {
                if (scb->gfx_set_mask & (1u << s)) {
                    mw.gfx_sets[s]       = scb->gfx_sets[s];
                    mw.gfx_dyn_counts[s] = scb->gfx_dyn_counts[s];
                    if (scb->gfx_dyn_counts[s] > 0u) {
                        uint32_t dc = std::min<uint32_t>(scb->gfx_dyn_counts[s], 8u);
                        memcpy(mw.gfx_dyn_offs[s], scb->gfx_dyn_offs[s], dc * sizeof(uint32_t));
                    }
                } else if (scb->gfx_push_descs[s].active) {
                    mw.gfx_push_descs[s] = scb->gfx_push_descs[s];
                }
            }
            mw.push_size = std::min<uint32_t>(scb->push_size, (uint32_t)sizeof(mw.push_data));
            if (mw.push_size > 0u) memcpy(mw.push_data, scb->push_data, mw.push_size);
            scb->mesh_wave.push_back(std::move(mw));
            return;
        }
        // Fallback if M4 pipeline unavailable: flush prior wave before running single-draw error path
        if (!scb->mesh_wave.empty()) sm_flush_mesh_wave(scb);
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
        "Draw(p=#%u %ux%u v=%u i=%u t=%u idx=%d fq=%d sc=%d fsd=%d wd=%d occ=%d bl=%d m4=%d se=%d stn=%d dft=%d rsn=%d)",
        pipe->seq_id, W, H, vert_or_idx_count, instance_count, total_tris, (int)indexed,
        vsfs_quad_fused ? 2 : (int)fused_quad, (int)small_tri_coop,
        (int)pipe->fs_has_discard, (int)pipe->fs_writes_depth, (int)occ_active, (int)any_blend,
        (int)use_mode4, (int)pipe->fs_sem.has_side_effects(),
        (int)eff_stest, (int)dyn_off_fit, (int)disp.reason);
    if (can_direct_img_quad) {
        if (sm_img_always_general(col_imgs[0])) {
            if (!col_imgs[0]->real_layout_inited) {
                sm_ensure_always_general_inited(scb, col_imgs[0]);
            }
            scb->dyn_col_layout[0] = VK_IMAGE_LAYOUT_GENERAL;
        } else if (sanitize_layout(scb->dyn_col_layout[0]) != VK_IMAGE_LAYOUT_GENERAL) {
            VkImageMemoryBarrier ibar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | (scb->barriers.xfer_for(smrast::icd::kStageCompute) ? (VkAccessFlags)VK_ACCESS_TRANSFER_WRITE_BIT : (VkAccessFlags)0u),
                VK_ACCESS_SHADER_WRITE_BIT,
                sanitize_layout(scb->dyn_col_layout[0]), VK_IMAGE_LAYOUT_GENERAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, col_imgs[0]->real_img,
                {VK_IMAGE_ASPECT_COLOR_BIT, scb->dyn_col_mip[0], 1, scb->dyn_col_lay[0], 1}};
            dev->fn.CmdPipelineBarrier(scb->real_cb,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (scb->barriers.xfer_for(smrast::icd::kStageCompute) ? (VkPipelineStageFlags)VK_PIPELINE_STAGE_TRANSFER_BIT : (VkPipelineStageFlags)0u),
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ibar);
            scb->dyn_col_layout[0] = VK_IMAGE_LAYOUT_GENERAL;
        }
    }
    if (vsfs_quad_fused) {
        // Wave 3B-2/3F: Render-Graph per-image & exact-VB hazard check -> elides redundant barriers across multi-RT & VB-backed Draw(fq=2) passes!
        static const bool kNoRgBarElide = (false);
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
            if (!col_imgs[r] || ((pipe->color_write_mask[r] & 0xFu) == 0u && !(r == 0u && absorb_dclr))) continue;
            if (!sm_img_rg_alias_trackable(col_imgs[r]) || !((r == 0u && can_direct_img_quad) || col_imgs[r]->linear_aliased)) {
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
            if (!sm_img_rg_alias_trackable(dep_img)) can_rg_track = false;
            else if (rg_rd_cnt < 32u) rg_rd_imgs[rg_rd_cnt++] = dep_img;
            else can_rg_track = false;
        }
        bool quad_reads_ssbo = (pipe->vs_uses_bindless_heap || scb->cond_render_active);
        const bool q_xfer_dirty = scb->barriers.xfer_for(smrast::icd::kStageCompute);
        bool quad_xfer_haz = q_xfer_dirty && (scb->barriers.xfer_img_dirty || scb->barriers.xfer_buf_overflow ||
                                              pipe->vs_uses_bindless_heap || scb->cond_render_active);
        auto xfer_hits_buf = [&](VkBuffer b) -> bool { return scb->barriers.xfer_hits_buf(sm_vk_buf_key(b)); };
        for (uint8_t b = 0u; b < pipe->vsfs_vb_count; ++b) {
            uint8_t vb_slot = pipe->vsfs_vb_binds[b];
            SmBuffer* vbb = (vb_slot < SM_MAX_VTX_BINDINGS) ? scb->vtx_bufs[vb_slot] : nullptr;
            if (!vbb ||
                (vbb->app_usage & (VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT)) != 0u ||
                vbb->app_bda_queried.load(std::memory_order_relaxed)) {
                quad_reads_ssbo = true;
            }
            if (q_xfer_dirty && !quad_xfer_haz && (!vbb || xfer_hits_buf(vbb->real_buf))) quad_xfer_haz = true;
        }
        if (can_rg_track) {
            std::lock_guard<std::mutex> dlk(dev->mtx);
            for (uint32_t s = 0; s < pipe->layout->sm_set_index && s < 16u && can_rg_track; ++s) {
                if (scb->gfx_set_mask & (1u << s)) {
                    const auto* dm = sm_find_ds_meta_locked(dev, scb->gfx_sets[s]);
                    if (!dm || dm->imgs_overflow || dm->has_storage_img) { can_rg_track = false; break; }
                    if (dm->bufs_overflow) { quad_reads_ssbo = true; if (q_xfer_dirty) quad_xfer_haz = true; }
                    else {
                        for (const auto& br : dm->bufs) {
                            if (!br.is_ubo) quad_reads_ssbo = true;
                            if (q_xfer_dirty && !quad_xfer_haz && xfer_hits_buf(br.buf)) quad_xfer_haz = true;
                        }
                    }
                    for (SmImage* ri : dm->imgs) {
                        if (!ri) continue;
                        if (!sm_img_rg_alias_trackable(ri) || rg_rd_cnt >= 32u) { can_rg_track = false; break; }
                        rg_rd_imgs[rg_rd_cnt++] = ri;
                    }
                } else if (scb->gfx_push_descs[s].active) {
                    can_rg_track = false;
                }
            }
        }
        smrast::icd::TrackedImgMem rg_wr_mems[SM_MAX_MRT];
        smrast::icd::TrackedImgMem rg_rd_mems[32];
        if (can_rg_track) {
            for (uint32_t i = 0u; i < rg_wr_cnt; ++i) rg_wr_mems[i] = sm_img_mem_span(rg_wr_imgs[i]);
            for (uint32_t i = 0u; i < rg_rd_cnt; ++i) rg_rd_mems[i] = sm_img_mem_span(rg_rd_imgs[i]);
        }
        bool need_q_bar = (!can_rg_track || quad_xfer_haz ||
                           scb->barriers.has_quad_conflict(
                               reinterpret_cast<const void* const*>(rg_wr_imgs), rg_wr_mips, rg_wr_lays, rg_wr_cnt,
                               reinterpret_cast<const void* const*>(rg_rd_imgs), rg_rd_cnt, quad_reads_ssbo,
                               rg_wr_cnt ? rg_wr_mems : nullptr, rg_rd_cnt ? rg_rd_mems : nullptr));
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
    if (use_mode4 || use_mode5_single || (!eff_no_fs && pipe->fs_has_discard) || stencil_only_fine || early_stn) rflags2 |= SM_BIN_F2_NO_CURAST_BYPASS;
    bool need_bpeel_rst = single_compact_stn;
    bool use_single_idx_reuse = sm_idx_reuse_enabled(dev, rslot) && indexed && !is_indirect &&
                                !pipe->vs_has_side_effects && pipe->bda_write_mode == 0u &&
                                !use_emit && !scb->layered_stack_in_draw && !use_prim_bin && !do_xfb && !fused_quad && !small_tri_coop &&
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
        uint32_t rfl = 4u | (need_bpeel_rst ? 1u : 0u) |
                       ((small_pers_fine || m4_yslice_ok) ? 2u : 0u);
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
    } else if (use_mesh && !need_bpeel_rst) {
        // mesh_prep_pipe already resets disp_cmds[8..15] and tile_counts[cap_tiles..+1]
    } else if (S.direct_reset_ds && !is_indirect) {
        // v1.4 Pure-Compute Inline Single-Draw Reset (0 vkCmdUpdateBuffer DMA handoffs!)
        uint32_t rfl = (need_bpeel_rst ? 1u : 0u) |
                       ((small_pers_fine || m4_yslice_ok) ? 2u : 0u);
        struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } rpc = {
            0u, 0u, cap_tiles, rfl, 0u, 0u, 0u, 0xFFFFFFFFu, 0u, 0xFFFFFFF9u, 0u
        };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &S.direct_reset_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
        dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
        // Wave 3F: When !is_indirect, non-indirect VS only reads VBs/UBOs -> overlap 1-CTA reset with VS (barrier after VS covers both!)
    } else {
        if (need_bpeel_rst) {
            sm_zero_peel_hdrs_buf(dev, scb->real_cb, S.ind_disp_buf);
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
    const bool fs_use_db = (pipe->uses_desc_buf || pipe->layout->uses_desc_buf);
    auto bind_gs_stage_sets_and_push = [&](const VkBuffer* int_bufs, uint32_t dyn_off, uint32_t dyn_sz, VkDescriptorSet legacy_ds) {
#ifdef VK_EXT_descriptor_buffer
        if (fs_use_db) {
            sm_bind_gfx_db_stage(dev, scb, pipe->layout->sm_gs_layout, pipe->layout->sm_set_index, 1,
                                 int_bufs, 5u, 3, dyn_off, dyn_sz, VK_NULL_HANDLE, 0xFFFFFFFFu);
            if (scb->push_size > 0 && !pipe->layout->push_ranges.empty()) {
                for (const auto& pr : pipe->layout->push_ranges) {
                    if (pr.offset < scb->push_size) {
                        uint32_t sz = std::min(pr.size, scb->push_size - pr.offset);
                        if (sz > 0)
                            dev->fn.CmdPushConstants(scb->real_cb, pipe->layout->sm_gs_layout, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, scb->push_data + pr.offset);
                    }
                }
            }
            return;
        }
#endif
        bind_app_sets_and_push(pipe->layout->sm_gs_layout);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_gs_layout,
                                      pipe->layout->sm_set_index, 1, &legacy_ds, 1, &dyn_off);
    };
    auto bind_fs_app_sets_and_push = [&](uint32_t dyn_off_override = UINT32_MAX) {
        const uint32_t eff_mask = (use_fs_nobind || !pipe->fs_canon_layout) ? 0xFFFFFFFFu : (pipe->fs_used_set_mask & ~pipe->fs_bindless_set_mask);
        const uint32_t use_doff = (dyn_off_override == UINT32_MAX) ? (slot * (uint32_t)sizeof(SmFsParamsUBO)) : dyn_off_override;
#ifdef VK_EXT_descriptor_buffer
        if (fs_use_db) {
            sm_bind_gfx_db_stage(dev, scb, single_fs_pl, pipe->layout->sm_set_index, 2,
                                 db_fbufs, 20u, 13, use_doff, (uint32_t)sizeof(SmFsParamsUBO),
                                 db_fs_sview, eff_mask);
        } else
#endif
        {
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
            bind_gs_stage_sets_and_push(db_gbufs, gs_dyn_off, (uint32_t)sizeof(SmGsParamsUBO), cur_gs_ds);
            if (mesh_args->is_indirect) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 0);
            else                        dev->fn.CmdDispatch(scb->real_cb, mesh_args->gx, mesh_args->gy, mesh_args->gz);
            emit_bin_to_indirect_barrier(scb);
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->mesh_comp_pipe);
            bind_gs_stage_sets_and_push(db_gbufs, gs_dyn_off, (uint32_t)sizeof(SmGsParamsUBO), cur_gs_ds);
            dev->fn.CmdDispatchIndirect(scb->real_cb, dev->rast.mesh_task_buf, 0);
        } else {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->mesh_comp_pipe);
            bind_gs_stage_sets_and_push(db_gbufs, gs_dyn_off, (uint32_t)sizeof(SmGsParamsUBO), cur_gs_ds);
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
                                                 : (use_vs_nobind ? pipe->vs_nobind_pipe : pipe->vs_comp_pipe);
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, use_single_vs_pipe);
    const uint32_t eff_vs_set_mask = (using_dyn_vs || use_vs_nobind) ? 0xFFFFFFFFu : pipe->vs_used_set_mask;
    const bool use_db_pipe = (pipe->uses_desc_buf || pipe->layout->uses_desc_buf);
#ifdef VK_EXT_descriptor_buffer
    if (use_db_pipe) {
        sm_bind_gfx_db_stage(dev, scb, use_single_vs_pl, pipe->layout->sm_set_index, 0,
                             db_vbufs, 26u, 10, vs_dyn_off, (uint32_t)sizeof(SmVsParamsUBO),
                             VK_NULL_HANDLE, eff_vs_set_mask);
    } else
#endif
    {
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
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, use_single_vs_pl,
                                      pipe->layout->sm_set_index, 1, &cur_vs_ds, 1, &vs_dyn_off);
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
    if (!using_dyn_vs && !use_vs_nobind && pipe->vs_uses_bindless_heap && dev->rast.bindless_ds && pipe->layout->sm_set_index < 15u) {
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, use_single_vs_pl,
                                      pipe->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
    }
    {
        static const bool kXraySubS = (sm_config().xray_sub);
        SmXrayGpuScope _xg_vs((g_sm_fault_trace_en || g_sm_dev_fault_en || direct_2d || is_indirect || (kXraySubS && (W == 1280u && total_tris == 7200u))) ? scb : nullptr,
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
            bind_gs_stage_sets_and_push(db_tbufs, tess_dyn_off, (uint32_t)sizeof(SmTessParamsUBO), cur_tess_ds);
            if (is_indirect) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 16u * 4u);
            else             dev->fn.CmdDispatch(scb->real_cb, std::max(1u, total_tris), 1, 1);
            emit_pure_compute_barrier(scb);
        }
        {
            SmXrayGpuScope _xg_tes((g_sm_fault_trace_en || kXraySubT) ? scb : nullptr, 7, "  -> TES(p=%u)", total_tris);
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->tes_comp_pipe);
            if (!fs_use_db) bind_app_sets_and_push(pipe->layout->sm_gs_layout);
            const bool det_tess = (pipe->tes_point_mode == 0u && pipe->tes_out_topo == 0u &&
                                   (pipe->tes_domain == 0u || pipe->tes_domain == 1u) &&
                                   pipe->tcs_patch_stride_vec4 >= 2u &&
                                   dev->rast.tess_ubo_ptr != nullptr);
            if (det_tess) {
                // 3-pass deterministic TES (count -> exclusive prefix scan -> emit) preserves Vulkan strict
                // patch_id primitive order instead of arbitrary WG atomicAdd order (fixes overlapping blend nondet).
                const uint32_t slot_cnt  = scb->draw_slab.alloc_one(dev->rast.draw_ring, 64u, sm_rings_try_reclaim, dev);
                const uint32_t slot_scan = scb->draw_slab.alloc_one(dev->rast.draw_ring, 64u, sm_rings_try_reclaim, dev);
                const uint32_t slot_emit = scb->draw_slab.alloc_one(dev->rast.draw_ring, 64u, sm_rings_try_reclaim, dev);
                const auto* base_ubo = reinterpret_cast<const SmTessParamsUBO*>((const uint8_t*)dev->rast.tess_ubo_ptr + tess_dyn_off);
                auto* u_cnt  = reinterpret_cast<SmTessParamsUBO*>((uint8_t*)dev->rast.tess_ubo_ptr + slot_cnt  * sizeof(SmTessParamsUBO));
                auto* u_scan = reinterpret_cast<SmTessParamsUBO*>((uint8_t*)dev->rast.tess_ubo_ptr + slot_scan * sizeof(SmTessParamsUBO));
                auto* u_emit = reinterpret_cast<SmTessParamsUBO*>((uint8_t*)dev->rast.tess_ubo_ptr + slot_emit * sizeof(SmTessParamsUBO));
                *u_cnt  = *base_ubo; u_cnt->flags  |= 8u;  // count_only
                *u_scan = *base_ubo; u_scan->flags |= 32u; // prefix_scan
                *u_emit = *base_ubo; u_emit->flags |= 16u; // det_base
                uint32_t off_cnt  = slot_cnt  * (uint32_t)sizeof(SmTessParamsUBO);
                uint32_t off_scan = slot_scan * (uint32_t)sizeof(SmTessParamsUBO);
                uint32_t off_emit = slot_emit * (uint32_t)sizeof(SmTessParamsUBO);
                // Pass A: count_only (1 thread/patch, skips control-point loads)
                if (fs_use_db) bind_gs_stage_sets_and_push(db_tbufs, off_cnt, (uint32_t)sizeof(SmTessParamsUBO), cur_tess_ds);
                else dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_gs_layout,
                                                   pipe->layout->sm_set_index, 1, &cur_tess_ds, 1, &off_cnt);
                if (is_indirect) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 16u * 4u);
                else             dev->fn.CmdDispatch(scb->real_cb, std::max(1u, total_tris), 1, 1);
                emit_pure_compute_barrier(scb);
                // Pass B: exclusive prefix scan over [0, min(num_patches, max_patch_slots))
                if (fs_use_db) bind_gs_stage_sets_and_push(db_tbufs, off_scan, (uint32_t)sizeof(SmTessParamsUBO), cur_tess_ds);
                else dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_gs_layout,
                                                   pipe->layout->sm_set_index, 1, &cur_tess_ds, 1, &off_scan);
                dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
                emit_pure_compute_barrier(scb);
                // Pass C: parallel row-cached TES emit using deterministic base offset
                if (fs_use_db) bind_gs_stage_sets_and_push(db_tbufs, off_emit, (uint32_t)sizeof(SmTessParamsUBO), cur_tess_ds);
                else dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_gs_layout,
                                                   pipe->layout->sm_set_index, 1, &cur_tess_ds, 1, &off_emit);
                if (is_indirect) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 16u * 4u);
                else             dev->fn.CmdDispatch(scb->real_cb, std::max(1u, total_tris), 1, 1);
                emit_pure_compute_barrier(scb);
            } else {
                if (fs_use_db) bind_gs_stage_sets_and_push(db_tbufs, tess_dyn_off, (uint32_t)sizeof(SmTessParamsUBO), cur_tess_ds);
                else dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_gs_layout,
                                                   pipe->layout->sm_set_index, 1, &cur_tess_ds, 1, &tess_dyn_off);
                // Opt 14.1: 1 workgroup (64 threads) per patch for parallel row-cached TES!
                if (is_indirect) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 16u * 4u);
                else             dev->fn.CmdDispatch(scb->real_cb, std::max(1u, total_tris), 1, 1);
                emit_pure_compute_barrier(scb);
            }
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
        bind_gs_stage_sets_and_push(db_gbufs, gs_dyn_off, (uint32_t)sizeof(SmGsParamsUBO), cur_gs_ds);
        if (is_indirect || use_tess) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 16);
        else                         dev->fn.CmdDispatch(scb->real_cb, (total_tris * pipe->gs_invocations + 63u) / 64u, 1, 1);
        emit_pure_compute_barrier(scb);
    }

    // --- PASS 1.6: GPU-Driven Tess/GS Finalize (ZERO CPU Readback!) ---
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
        if (!do_xfb && pass_msaa == 1u && !use_prim_bin && !fused_quad && !small_tri_coop && !direct_depth_only && !use_gs_vbuf) {
            emit_pure_compute_barrier(scb);
            gs_fin_ind_bar_done = false;
        } else {
            emit_bin_to_indirect_barrier(scb);
            gs_fin_ind_bar_done = true;
        }
    }

    // --- PASS 1.7: Compute-Emulated VK_EXT_transform_feedback (Stream Output) Capture! ---
    if (do_xfb) {
        uint32_t xslot = sm_ring_alloc_one(dev, dev->rast.xfb_meta_ring);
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
    if (kEnableHopperUber && pass_msaa == 1u && !eff_dbias_float && !use_painter64 && !fused_quad && !small_tri_coop && !use_prim_bin &&
        !is_indirect && !use_emit && !scb->layered_stack_in_draw && !use_single_idx_reuse && !use_mode4 && !use_gs_vbuf &&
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
        if (eff_vstride <= SM_VERT_STRIDE_VEC4 && !sm_needs_unorm_depth_eq(rflags, fine_rflags2) && sm_hopper_try_uber_bin_fine_hiz(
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
        !pipe->vs_writes_clip_dist && !pipe->vs_writes_cull_dist && !eff_dbias_active && !use_gs_vbuf && !scb->layered_stack_in_draw &&
        dep_img != nullptr && dep_img->stencil_bda != 0ULL) {
        uint32_t stn_rflags = rflags | ((eff_dtest && dep_img != nullptr) ? 8u : 0u);
        uint64_t s_dep_bda = dep_img ? dep_img->attach_bda : dev->rast.dummy_buf_bda;
        if (eff_vstride <= SM_VERT_STRIDE_VEC4 && sm_hopper_try_small_stencil_only(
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
    const bool m4_direct_ok = (!m4_yslice_ok && tx * ty > 0u && tx * ty <= 16u);
    const bool s_defer_ind_bar = (!direct_2d && !fused_quad &&
                                  ((pass_msaa == 1u && (small_pers_fine || m4_yslice_ok)) ||
                                   ((use_mode4 || use_mode5_single) && m4_direct_ok)));
    bool s_ind_bar_done = true;
    if (!hopper_uber_done) {
        bool bin_is_ind = is_indirect || use_emit;
        uint32_t single_bin_f2 = rflags2 | (use_single_idx_reuse ? 4194304u : 0u) |
                                 ((fused_quad && pipe->fs_uses_flat_or_primid) ? 8388608u : 0u) |
                                 (scb->layered_stack_in_draw ? (gs_bypass_layer ? SM_BIN_F2_LAYER_FROM_ATTR : 0x20000000u) : 0u);
        float bin_min_db = eff_min_db, bin_max_db = eff_max_db;
        if (gs_bypass_layer) {
            single_bin_f2 &= ~SM_BIN_F2_DEPTH_BOUNDS_EN;
            // Encode in [0.5, 1.0) IEEE-754 mantissa (0x3F000000) to avoid denormal/NaN canonicalization.
            uint32_t lh_lc = 0x3F000000u | (scb->layered_stack_h & 0x3FFFu) | ((scb->layered_stack_lc & 0x1FFu) << 14u);
            uint32_t lf    = 0x3F000000u | (uint32_t)pipe->gs_layer_in_loc | (((uint32_t)pipe->gs_layer_in_comp & 3u) << 8u);
            memcpy(&bin_min_db, &lh_lc, 4u);
            memcpy(&bin_max_db, &lf, 4u);
        }
        SmBinPC bpc = { bin_is_ind ? 0xFFFFFFFFu : total_tris, eff_vstride, W, H, tx, ty, s_max_tpt, rflags,
                        vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth, sc_x0, bin_sc_y0, sc_x1, bin_sc_y1,
                        (scb->layered_stack_in_draw && !gs_bypass_layer) ? scb->layered_stack_h : tris_per_inst, verts_per_inst,
                        use_gs_vbuf ? gs_extra_v_base : extra_v_base, extra_t_base,
                        eff_dbias_const, eff_dbias_slope, eff_dbias_clamp, eff_line_width, 0u, 0u,
                        single_bin_f2, bin_min_db, bin_max_db, cap_tiles };

        {
            static const bool kXraySubS = (sm_config().xray_sub);
            SmXrayGpuScope _xg_bin((g_sm_fault_trace_en || g_sm_dev_fault_en || direct_2d || is_indirect || (kXraySubS && (use_mode4 || use_emit || total_tris >= 1000u || W >= 4096u))) ? scb : nullptr, 7, "  -> Bin(tris=%u ind=%d d2d=%d)", total_tris, (int)bin_is_ind, (int)direct_2d);
            uint64_t sb_dep_bda = dep_img ? dep_img->attach_bda : dev->rast.dummy_buf_bda;
            uint64_t sb_hiz_bda = (dep_img && dep_img->hiz_bda) ? dep_img->hiz_bda : dev->rast.dummy_buf_bda;
            uint32_t sb_ctas = bin_is_ind
                ? std::min<uint32_t>(std::max(1u, dev->hopper.sm_count * 5u), 1024u)
                : std::max<uint32_t>(1u, (total_tris + 127u) / 128u);
            bool s_hopper_bin_ok = false;
            if (eff_vstride <= SM_VERT_STRIDE_VEC4 && pass_msaa == 1u && use_painter64 && !bin_is_ind && !use_prim_bin && !fused_quad && !small_tri_coop && !direct_depth_only && !use_gs_vbuf && !scb->layered_stack_in_draw) {
                painter64_bin_ok = sm_hopper_try_painter64_bin(
                    scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
                    S.tile_bins_bda, S.ind_disp_bda,
                    total_tris, pipe->vert_stride_vec4, W, H, rflags, single_bin_f2,
                    vp.x, vp.y, vp.width, vp.height, vp.minDepth, vp.maxDepth,
                    sc_x0, sc_y0, sc_x1, sc_y1, tris_per_inst, verts_per_inst,
                    extra_v_base, extra_t_base, eff_dbias_const, eff_dbias_slope, eff_dbias_clamp, cap_tiles);
                s_hopper_bin_ok = painter64_bin_ok;
            }
            if (!s_hopper_bin_ok && eff_vstride <= SM_VERT_STRIDE_VEC4 && pass_msaa == 1u && !eff_dbias_float && cons_pad == 0u && !use_prim_bin && !fused_quad && !small_tri_coop && !direct_depth_only && !use_gs_vbuf && !scb->layered_stack_in_draw) {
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
                const uint32_t bin_by = (!bin_is_ind && !use_prim_bin && !scb->layered_stack_in_draw)
                    ? sm_bin_stripe_y(dev->rast, S, use_single_idx_reuse, total_tris, tx, ty, bpc.flags, bpc.flags2, bpc.extra_vert_base, bpc.extra_tri_base) : 1u;
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        use_prim_bin ? dev->rast.prim_bin_pipe : sm_select_bin_pipe(dev->rast, use_single_idx_reuse, bpc.flags, bpc.flags2, bin_by > 1u));
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.bin_pl, 0, 1, &cur_bin_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.bin_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
                if (bin_is_ind) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 16);
                else            dev->fn.CmdDispatch(scb->real_cb, (fused_quad || small_tri_coop) ? 1u : ((total_tris + 63u) / 64u), bin_by, 1u);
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
    const bool s_pers_dh = (!direct_2d && !fused_quad &&
                            (small_pers_fine || (m4_yslice_ok && S.direct_reset_ds != VK_NULL_HANDLE)));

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
    } else if (use_mode5_single && s_m5_pipe != VK_NULL_HANDLE) {
        auto* fup = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + slot * sizeof(SmFsParamsUBO));
        fup->peel_in_base  = 0u;
        fup->ws_cursor_idx = 0u;
        fup->mat_filter_id = 0u;
        fup->extra_cfg     = (s_slot_extra_cfg & ~((7u << 12u) | 32768u | 8388608u | 0x08000000u)) |
                             (any_col_rt ? 0x08000000u : 0u) | ((!eff_dwrite && any_col_rt) ? 8388608u : 0u);
        if (m4_direct_ok) fup->extra_cfg2 = s_slot_fs_cpu.extra_cfg2 | 65536u;
        fup->qv_vb0_lo     = (uint32_t)(S.tile_count_bda & 0xFFFFFFFFULL);
        fup->qv_vb0_hi     = (uint32_t)(S.tile_count_bda >> 32);
        fup->qv_vb1_lo     = (uint32_t)(S.tile_bins_bda & 0xFFFFFFFFULL);
        fup->qv_vb1_hi     = (uint32_t)(S.tile_bins_bda >> 32);
        fup->qv_vb0_stride = s_max_tpt;
        fup->qv_vb1_stride = cap_tiles;
        fup->qv_vcount     = rflags;
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, s_m5_pipe);
        bind_fs_app_sets_and_push();
        if (!fs_use_db) {
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                      pipe->layout->sm_set_index, 1, &cur_fs_ds, 1, &fs_dyn_off);
        }
        if (bind_fs_bl_ds) {
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                          pipe->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
        }
        if (m4_direct_ok) {
            dev->fn.CmdDispatch(scb->real_cb, tx * ty, 1u, 1u);
        } else {
            ensure_s_ind_bar();
            dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
        }
        emit_pure_compute_barrier(scb);
        if (any_col_rt) {
            uint32_t s_b = sm_ring_alloc_one(dev, dev->rast.draw_ring);
            SmFsParamsUBO fu1{};
            write_fs_ubo_to_slot(s_b, 0u, 0u, 0u, false, 0u, 0u, &fu1);
            auto* fup1 = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + s_b * sizeof(SmFsParamsUBO));
            fup1->mat_filter_id = 0u;
            fup1->direct_2d     = m4_direct_ok ? 1u : 0u;
            fup1->extra_cfg     = (fu1.extra_cfg & ~((7u << 12u) | 32768u | 0x08000000u | 2048u));
            uint32_t fs_dyn_off_b = s_b * (uint32_t)sizeof(SmFsParamsUBO);
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->fs_comp_pipe);
            if (fs_use_db) bind_fs_app_sets_and_push(fs_dyn_off_b);
            else dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                               pipe->layout->sm_set_index, 1, &cur_fs_ds, 1, &fs_dyn_off_b);
            if (m4_direct_ok) {
                dev->fn.CmdDispatch(scb->real_cb, tx, ty, 1u);
            } else {
                ensure_s_ind_bar();
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
            }
            if (eff_dwrite && can_use_hiz) emit_pure_compute_barrier(scb);
        }
    } else if (use_mode4) {
        uint32_t s_m4_vm = sm_m4_var_mask(eff_stest, (dep_img != nullptr && dep_img->stencil_buf != VK_NULL_HANDLE),
                                          eff_dwrite, eff_dtest,
                                          eff_db_en || ((s_slot_extra_cfg & 512u) != 0u),
                                          dep_img != nullptr, s_slot_extra_cfg, pstats_fs_active);
        if (wave_a2_m4 && ((s_m4_vm >> 3u) & 3u) == 2u) s_m4_vm = (s_m4_vm & 39u) | (3u << 3u);
        VkPipeline s_m4_pipe = (dev->has_bda && S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL)
                               ? sm_get_fs_m4_pipe(dev, pipe, s_m4_vm, false, use_fs_nobind, wave_a2_m4)
                               : VK_NULL_HANDLE;
        if (s_m4_pipe != VK_NULL_HANDLE && s_m4_pipe != pipe->fs_comp_pipe) {
            auto* fup = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + slot * sizeof(SmFsParamsUBO));
            fup->peel_in_base  = 0u;
            fup->ws_cursor_idx = 0u;
            fup->mat_filter_id = 0u;
            fup->extra_cfg     = (s_slot_extra_cfg & ~8388608u) | (any_blend ? 32768u : 0u);
            if (m4_direct_ok) fup->extra_cfg2 = s_slot_fs_cpu.extra_cfg2 | 65536u;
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
            if (!fs_use_db) {
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                          pipe->layout->sm_set_index, 1, &cur_fs_ds, 1, &fs_dyn_off);
            }
            if (bind_fs_bl_ds) {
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
                        (sm_hopper_try_clear_u32_range(scb, S.tile_count_bda + 32u * 4ULL, (uint64_t)(nt - 32u) * 4ULL, 0u) ||
                         sm_try_glsl_bda_clear_u32_range(scb, S.tile_count_bda + 32u * 4ULL, (uint64_t)(nt - 32u) * 4ULL, 0u)) &&
                        (sm_hopper_try_clear_u32_range(scb, S.tile_count_bda + (uint64_t)fl_start * 4ULL, (uint64_t)fl_words * 4ULL, 0u) ||
                         sm_try_glsl_bda_clear_u32_range(scb, S.tile_count_bda + (uint64_t)fl_start * 4ULL, (uint64_t)fl_words * 4ULL, 0u))) {
                        emit_pure_compute_barrier(scb);
                    } else {
                        emit_compute_barrier(scb);
                        dev->fn.CmdFillBuffer(scb->real_cb, S.tile_count_buf, 32u * 4u, (VkDeviceSize)(nt - 32u) * 4u, 0u);
                        dev->fn.CmdFillBuffer(scb->real_cb, S.tile_count_buf, (VkDeviceSize)(cap_tiles + 8u + 32u) * 4u, (VkDeviceSize)(nt - 32u) * 4u, 0u);
                        sm_cb_mark_xfer(scb);
                        emit_xfer_to_compute_barrier(scb);
                    }
                }
            } else if (m4_direct_ok) {
                static const bool kXraySubM4 = (sm_config().xray_sub);
                SmXrayGpuScope _xg_m4((g_sm_fault_trace_en || g_sm_dev_fault_en || kXraySubM4) ? scb : nullptr, 7, "  -> M4Dir(p=#%u vm=0x%x sl=%u ds=%u bp=%u cap=%u tpt=%u)",
                                      pipe->seq_id, s_m4_vm, rslot, slot, single_bp_slot, cap_tiles, s_max_tpt);
                dev->fn.CmdDispatch(scb->real_cb, tx * ty, 1u, 1u);
                emit_pure_compute_barrier(scb);
            } else {
                static const bool kXraySubM4f = (sm_config().xray_sub);
                SmXrayGpuScope _xg_m4((g_sm_fault_trace_en || g_sm_dev_fault_en || kXraySubM4f) ? scb : nullptr, 7, "  -> M4Fused(p=#%u vm=0x%x sl=%u ds=%u bp=%u cap=%u tpt=%u hiz=%d)",
                                      pipe->seq_id, s_m4_vm, rslot, slot, single_bp_slot, cap_tiles, s_max_tpt, (int)can_use_hiz);
                ensure_s_ind_bar();
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
                emit_pure_compute_barrier(scb);
            }
        } else {
            fprintf(stderr, "[SmRast ERROR] Mode-4 untruncated shader unavailable for single draw (pipe=#%u blend=%d disc=%d stipple=%d latez=%d nobind=%d bda=%d)\n",
                    pipe->seq_id, (int)any_blend, (int)pipe->fs_has_discard, (int)eff_line_stipple_en,
                    (int)use_late_z, (int)use_fs_nobind, (int)dev->has_bda);
            sm_record_dropped_draw(dev, "single_draw_mode4_unavailable");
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
            SmXrayGpuScope _xg_fn((g_sm_fault_trace_en || g_sm_dev_fault_en || direct_2d || is_indirect || (kXraySubS && ((W == 64u && H == 64u && total_tris >= 1000u) || (W == 1280u && total_tris == 7200u)))) ? scb : nullptr, 7, "  -> Fine(%ux%u d2d=%d)", W, H, (int)direct_2d);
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
            const bool s_allow_ptx_fine = !sm_needs_unorm_depth_eq(fpc.flags, fpc.flags2);
            if (s_allow_ptx_fine && !s_hopper_fine_ok && pass_msaa == 1u) {
                s_hopper_fine_ok = sm_hopper_try_fine_v17(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, s_dep_bda, S.active_tiles_bda, s_hiz_bda, S.ind_disp_bda, s_stn_bda,
                    W, H, tx, ty, s_max_tpt,
                    fpc.flags, fpc.flags2, eff_min_db, eff_max_db, cap_tiles,
                    fpc.stn_front_cfg, fpc.stn_back_cfg, fpc.stn_refs, fpc.stn_flags, s_tile_wgs);
            }
            if (s_allow_ptx_fine && !s_hopper_fine_ok && pass_msaa == 1u && s_stn_fl == 0u && !s_painter_only && (fpc.flags & 65536u) == 0u) {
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
                : (fused_quad
                    ? sm_get_fs_mode_pipe(dev, pipe, 2u)
                    : (small_pers_fs ? s_fs_p1 : pipe->fs_comp_pipe));
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fs_exec_pipe);
            bind_fs_app_sets_and_push();
            if (!fs_use_db) {
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                          pipe->layout->sm_set_index, 1, &cur_fs_ds, 1, &fs_dyn_off);
            }
            if (bind_fs_bl_ds) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, single_fs_pl,
                                              pipe->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
            }
            {
                static const bool kXraySubS = (sm_config().xray_sub);
                SmXrayGpuScope _xg_fs((g_sm_fault_trace_en || g_sm_dev_fault_en || direct_2d || is_indirect || (kXraySubS && ((W == 64u && H == 64u && total_tris >= 1000u) || (W == 1280u && total_tris == 7200u)))) ? scb : nullptr,
                                      7, "  -> FS(%ux%u d2d=%d p=%p)", W, H, (int)direct_2d, (void*)pipe);
                if (direct_2d || fused_quad) dev->fn.CmdDispatch(scb->real_cb, tx, ty, 1);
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
    if (!fused_quad && !hopper_uber_dep_hiz_done && eff_dwrite && can_use_hiz && !(!eff_no_fs && pipe->fs_comp_pipe && pipe->fs_has_discard_or_depth && depth_ordered_op && !use_mode4 && !use_mode5_single)) {
        const bool hiz_d2d = direct_2d || ((use_mode4 || use_mode5_single) && m4_direct_ok);
        const uint32_t s_hiz_ws = (s_pers_dh && !hiz_d2d) ? SM_DC_WS_HIZ : 0u;
        struct { uint32_t w, h, tx, d2d, ty, ws_cursor; } hpc = { W, H, tx, hiz_d2d ? 1u : 0u, ty, s_hiz_ws };
        uint64_t s_dep_bda = dep_img ? dep_img->attach_bda : dev->rast.dummy_buf_bda;
        uint64_t s_hiz_bda = (dep_img && dep_img->hiz_bda) ? dep_img->hiz_bda : dev->rast.dummy_buf_bda;
        if (!sm_hopper_try_hiz_update(scb, S.active_tiles_bda, s_dep_bda, s_hiz_bda,
                                      S.ind_disp_bda, S.vis_bda,
                                      hpc.w, hpc.h, hpc.tx, hpc.ty, hpc.d2d, s_hiz_ws, s_tile_wgs_all)) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.hiz_update_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.hiz_update_pl, 0, 1, &cur_hiz_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.hiz_update_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hpc), &hpc);
            if (hiz_d2d)        dev->fn.CmdDispatch(scb->real_cb, tx, ty, 1);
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

} // namespace smrast::icd

void sm_flush_mesh_wave(SmCommandBuffer* scb) {
    if (!scb || scb->mesh_wave.empty()) return;
    auto* dev = scb->dev;
    auto wave = std::move(scb->mesh_wave);
    scb->mesh_wave.clear();
    const uint32_t N = (uint32_t)wave.size();
    emit_compute_ready_barrier(scb);
    {
        SmXrayGpuScope _xg_mw(scb, 1, "MeshWave(N=%u %ux%u)", N, wave[0].W, wave[0].H);

        // Stage 1: GPU-driven Mesh Prep across all N independent slots in parallel
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.mesh_prep_pipe);
        for (uint32_t i = 0; i < N; ++i) {
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.mesh_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT,
                                     0u, sizeof(wave[i].mpc), &wave[i].mpc);
            dev->fn.CmdDispatch(scb->real_cb, 1u, 1u, 1u);
        }
        emit_bin_to_indirect_barrier(scb);

        // Stage 2: Mesh shaders across all N slots concurrently
        {
            static const bool kXraySubMw = (sm_config().xray_sub);
            SmXrayGpuScope _xg_m(kXraySubMw ? scb : nullptr, 7, "  -> MW.Mesh(N=%u)", N);
            VkPipeline last_mp = VK_NULL_HANDLE;
            for (uint32_t i = 0; i < N; ++i) {
                auto& w = wave[i];
                auto* pipe = w.pipe;
                auto& S = dev->rast.slot(w.rslot);
                if (pipe->mesh_comp_pipe != last_mp) {
                    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->mesh_comp_pipe);
                    last_mp = pipe->mesh_comp_pipe;
                }
                const uint32_t max_s = std::min<uint32_t>(pipe->layout->sm_set_index, 16u);
                for (uint32_t s = 0; s < max_s; ++s) {
                    if (w.gfx_set_mask & (1u << s)) {
                        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_gs_layout,
                                                      s, 1, &w.gfx_sets[s], w.gfx_dyn_counts[s],
                                                      w.gfx_dyn_counts[s] ? w.gfx_dyn_offs[s] : nullptr);
                    } else if (w.gfx_push_descs[s].active) {
                        sm_replay_push_descs(dev, scb->real_cb, pipe->layout->sm_gs_layout, s, w.gfx_push_descs[s]);
                    }
                }
                if (w.push_size > 0u && !pipe->layout->push_ranges.empty()) {
                    for (const auto& pr : pipe->layout->push_ranges) {
                        if (pr.offset < w.push_size) {
                            uint32_t sz = std::min(pr.size, w.push_size - pr.offset);
                            if (sz > 0u)
                                dev->fn.CmdPushConstants(scb->real_cb, pipe->layout->sm_gs_layout,
                                                         VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, w.push_data + pr.offset);
                        }
                    }
                }
                uint32_t gs_dyn_off = w.slot * (uint32_t)sizeof(SmGsParamsUBO);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout->sm_gs_layout,
                                              pipe->layout->sm_set_index, 1, &w.cur_gs_ds, 1, &gs_dyn_off);
                if (w.mesh_is_indirect) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 0u);
                else                    dev->fn.CmdDispatch(scb->real_cb, w.mesh_gx, w.mesh_gy, w.mesh_gz);
            }
        }
        emit_pure_compute_barrier(scb);

        // Stage 3: Emit Finalize (0xFFFFFFFEu) across all N slots concurrently
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
        for (uint32_t i = 0; i < N; ++i) {
            auto& w = wave[i];
            struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } gfpc = {
                0u, 0u, w.cap_tiles, w.gs_verts_per_prim, w.bin_topo_code, w.extra_v_base, w.gs_max_out_prims,
                0xFFFFFFFFu, 1u, 0xFFFFFFFEu, 0xFFFFFFFFu
            };
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &w.cur_gs_fin_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(gfpc), &gfpc);
            dev->fn.CmdDispatch(scb->real_cb, 1u, 1u, 1u);
        }
        emit_bin_to_indirect_barrier(scb);

        // Stage 4: Binning across all N slots concurrently
        {
            static const bool kXraySubMw = (sm_config().xray_sub);
            SmXrayGpuScope _xg_b(kXraySubMw ? scb : nullptr, 7, "  -> MW.Bin(N=%u)", N);
            VkPipeline last_bp = VK_NULL_HANDLE;
            for (uint32_t i = 0; i < N; ++i) {
                auto& w = wave[i];
                auto& S = dev->rast.slot(w.rslot);
                if (w.bin_pipe != last_bp) {
                    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, w.bin_pipe);
                    last_bp = w.bin_pipe;
                }
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.bin_pl, 0, 1, &w.cur_bin_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.bin_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(w.bpc_words), w.bpc_words);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 16u);
            }
        }
        emit_bin_to_indirect_barrier(scb);

        // Stage 5: Mode-4 Fused atomic FS across all N slots concurrently (self-clears each slot's active tiles!)
        {
            static const bool kXraySubMw = (sm_config().xray_sub);
            SmXrayGpuScope _xg_f(kXraySubMw ? scb : nullptr, 7, "  -> MW.M4(N=%u)", N);
            VkPipeline last_fp = VK_NULL_HANDLE;
            for (uint32_t i = 0; i < N; ++i) {
                auto& w = wave[i];
                auto* pipe = w.pipe;
                auto& S = dev->rast.slot(w.rslot);
                if (w.m4_pipe != last_fp) {
                    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, w.m4_pipe);
                    last_fp = w.m4_pipe;
                }
                const uint32_t eff_mask = (w.use_fs_nobind || !pipe->fs_canon_layout) ? 0xFFFFFFFFu : (pipe->fs_used_set_mask & ~pipe->fs_bindless_set_mask);
                const uint32_t max_s = std::min<uint32_t>(pipe->layout->sm_set_index, 16u);
                for (uint32_t s = 0; s < max_s; ++s) {
                    if (s < 32u && !(eff_mask & (1u << s))) continue;
                    if (w.gfx_set_mask & (1u << s)) {
                        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, w.single_fs_pl,
                                                      s, 1, &w.gfx_sets[s], w.gfx_dyn_counts[s],
                                                      w.gfx_dyn_counts[s] ? w.gfx_dyn_offs[s] : nullptr);
                    } else if (w.gfx_push_descs[s].active) {
                        sm_replay_push_descs(dev, scb->real_cb, w.single_fs_pl, s, w.gfx_push_descs[s]);
                    }
                }
                if ((w.use_fs_nobind || !pipe->fs_canon_layout || (pipe->fs_uses_push_constants && !pipe->fs_batched_push_ok)) &&
                    w.push_size > 0u && !pipe->layout->push_ranges.empty()) {
                    for (const auto& pr : pipe->layout->push_ranges) {
                        if (pr.offset < w.push_size) {
                            uint32_t sz = std::min(pr.size, w.push_size - pr.offset);
                            if (sz > 0u)
                                dev->fn.CmdPushConstants(scb->real_cb, w.single_fs_pl,
                                                         VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, w.push_data + pr.offset);
                        }
                    }
                }
                uint32_t fs_dyn_off = w.slot * (uint32_t)sizeof(SmFsParamsUBO);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, w.single_fs_pl,
                                              pipe->layout->sm_set_index, 1, &w.cur_fs_ds, 1, &fs_dyn_off);
                if (w.bind_fs_bl_ds) {
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, w.single_fs_pl,
                                                  pipe->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
                }
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
            }
        }
        emit_pure_compute_barrier(scb);
    }
    sm_cb_mark_comp(scb);
    scb->comp_state_dirty = true;
}
