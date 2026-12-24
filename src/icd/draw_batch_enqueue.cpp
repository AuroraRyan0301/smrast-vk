// draw_batch_enqueue.cpp — DrawCoreCtx DS MRU resolution, deferred lighting, and batch routing
#include "draw_local.h"

namespace smrast::icd {

bool DrawCoreCtx::resolve_ds_and_try_batch() {
    auto& S = *S_ptr; (void)S;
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
                VkDescriptorBufferInfo bi[28];
                VkDescriptorImageInfo  dii{};
                VkWriteDescriptorSet ws[29];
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

    cur_vs_ds = VK_NULL_HANDLE;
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
        const bool need_db_bufs = (pipe && (pipe->uses_desc_buf || (pipe->layout && pipe->layout->uses_desc_buf)));
        if (vs_fast_hit && !need_db_bufs) {
            cur_vs_ds = scb->last_vs_ds;
        } else {
            auto get_vb = [&](uint32_t b) -> VkBuffer {
                return ((used_vb_mask & (1u << b)) && scb->vtx_bufs[b]) ? scb->vtx_bufs[b]->real_buf : dev->rast.dummy_buf;
            };
            VkBuffer vbufs[26] = {
                S.clip_vert_buf, cur_idx_rb,
                get_vb(0), get_vb(1), get_vb(2), get_vb(3), get_vb(4), get_vb(5), get_vb(6), get_vb(7),
                dev->rast.vs_ubo_buf,
                dev->rast.vs_ubo_buf,
                dev->rast.mega_meta_buf,
                S.ind_disp_buf,
                dev->rast.batch_push_buf,
                vs_dyn_ubo_real_buf,
                S.tri_setup_buf,
                dev->rast.bindless_mat_buf,
                get_vb(8), get_vb(9), get_vb(10), get_vb(11), get_vb(12), get_vb(13), get_vb(14), get_vb(15)
            };
            if (need_db_bufs) memcpy(db_vbufs, vbufs, sizeof(vbufs));
            cur_vs_ds = get_cached_ds(0, dev->rast.vs_ds_cache, dev->rast.vs_int_ds, dev->rast.vs_ds_cursor, vbufs, 26, 10, sizeof(SmVsParamsUBO));
            scb->last_vs_ds = cur_vs_ds;
            scb->last_vs_rslot = rslot;
            scb->last_vs_vb_mask = used_vb_mask;
            scb->last_vs_clip_buf = S.clip_vert_buf;
            scb->last_vs_tri_buf = S.tri_setup_buf;
            scb->last_vs_idx_buf = cur_idx_rb;
            scb->last_vs_dyn_buf = vs_dyn_ubo_real_buf;
            for (uint32_t b = 0; b < SM_MAX_VTX_BINDINGS; ++b) scb->last_vs_vbs[b] = vbufs[b < 8u ? (2u + b) : (10u + b)];
        }
    }

    cur_gs_ds = VK_NULL_HANDLE; cur_tess_ds = VK_NULL_HANDLE; cur_gs_fin_ds = VK_NULL_HANDLE;
    if (use_tess) {
        VkBuffer tbufs[5] = {
            S.clip_vert_buf, dev->rast.gs_vert_buf, S.ind_disp_buf,
            dev->rast.tess_ubo_buf, dev->rast.tess_patch_buf
        };
        memcpy(db_tbufs, tbufs, sizeof(tbufs));
        cur_tess_ds = get_cached_ds(-1, dev->rast.gs_ds_cache, dev->rast.gs_int_ds, dev->rast.gs_ds_cursor, tbufs, 5, 3, sizeof(SmTessParamsUBO));
    }
    if (use_gs) {
        VkBuffer gbufs[5] = {
            use_tess_gs ? dev->rast.gs_vert_buf : S.clip_vert_buf,
            use_tess_gs ? S.clip_vert_buf : dev->rast.gs_vert_buf,
            S.ind_disp_buf,
            dev->rast.gs_ubo_buf, S.tile_count_buf
        };
        memcpy(db_gbufs, gbufs, sizeof(gbufs));
        cur_gs_ds = get_cached_ds(1, dev->rast.gs_ds_cache, dev->rast.gs_int_ds, dev->rast.gs_ds_cursor, gbufs, 5, 3, sizeof(SmGsParamsUBO));
    }
    if (use_mesh) {
        VkBuffer mbufs[5] = {
            dev->rast.mesh_task_buf ? dev->rast.mesh_task_buf : dev->rast.dummy_buf,
            S.clip_vert_buf,
            S.ind_disp_buf,
            dev->rast.gs_ubo_buf,
            S.tile_count_buf
        };
        memcpy(db_gbufs, mbufs, sizeof(mbufs));
        cur_gs_ds = get_cached_ds(1, dev->rast.gs_ds_cache, dev->rast.gs_int_ds, dev->rast.gs_ds_cursor, mbufs, 5, 3, sizeof(SmGsParamsUBO));
    }
    if (use_emit) {
        VkBuffer gfbufs[7] = {
            dev->rast.dummy_buf, dev->rast.vs_ubo_buf, S.tile_count_buf,
            S.ind_disp_buf, dev->rast.dummy_buf, dev->rast.dummy_buf, dev->rast.mega_meta_buf
        };
        cur_gs_fin_ds = get_cached_ds(-1, dev->rast.ind_prep_ds_cache, dev->rast.ind_prep_ds, dev->rast.ind_cursor, gfbufs, 7, -1, 0);
    }

    use_gs_vbuf = (use_emit && !use_tess_gs && !use_mesh);
    active_vert_buf = use_gs_vbuf ? dev->rast.gs_vert_buf : S.clip_vert_buf;
    cur_fs_ds = VK_NULL_HANDLE;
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
        memcpy(db_fbufs, fbufs, sizeof(fbufs));
        db_fs_sview = eff_sview;
        cur_fs_ds = get_cached_ds(2, dev->rast.fs_ds_cache, dev->rast.fs_int_ds, dev->rast.fs_ds_cursor, fbufs, 20, 13, sizeof(SmFsParamsUBO), eff_sview);
        return cur_fs_ds;
    };

    cur_bin_ds = VK_NULL_HANDLE;
    cur_fine_ds = VK_NULL_HANDLE;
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

    cur_dep_ds = VK_NULL_HANDLE;
    auto resolve_dep_ds = [&]() -> VkDescriptorSet {
        if (cur_dep_ds != VK_NULL_HANDLE || !(eff_no_fs && !occ_active && !eff_drect_en)) return cur_dep_ds;
        VkBuffer dbufs[5] = {S.tri_setup_buf, S.vis_buf, dep_buf, S.active_tiles_buf, S.ind_disp_buf};
        cur_dep_ds = get_cached_ds(5, dev->rast.dep_ds_cache, dev->rast.depth_only_ds, dev->rast.dep_ds_cursor, dbufs, 5, -1, 0);
        return cur_dep_ds;
    };

    cur_hiz_ds = VK_NULL_HANDLE;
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

    cur_ind_ds = VK_NULL_HANDLE;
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
    dfi.use_mode4             = use_mode4;
    dfi.poly_non_fill         = poly_non_fill;
    dfi.poly_is_line          = (pipe->polygon_mode == VK_POLYGON_MODE_LINE);
    dfi.gs_or_mesh_prim_id    = (use_gs || use_mesh) && pipe->gs_writes_prim_id;
    dfi.is_line_draw          = is_line_draw;
    dfi.line_mode             = eff_line_mode;
    dfi.line_stipple_en       = eff_line_stipple_en;
    dfi.cons_pad              = cons_pad;
    const SmDrawFlagOutput dfo = sm_build_draw_flags(dfi);
    rflags = dfo.rflags;
    rflags2 = dfo.rflags2;
    fine_rflags2 = dfo.fine_rflags2;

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
            return true;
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
                    static const bool kNoMultiFsLight = (false);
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
                return true;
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
        if (scb->layered_stack_in_draw && gs_bypass_layer) {
            const uint32_t lh_lc = 0x3F000000u | (scb->layered_stack_h & 0x3FFFu) | ((scb->layered_stack_lc & 0x1FFu) << 14u);
            const uint32_t lf    = 0x3F000000u | (uint32_t)pipe->gs_layer_in_loc | (((uint32_t)pipe->gs_layer_in_comp & 3u) << 8u);
            mix64(0x4C4159535441434BULL);
            mix64(((uint64_t)lh_lc << 32u) | lf);
        }

        // v1.4 Render-Pass Multi-Bucket Opaque-First / Discard-Second Coalescing Pool + Nanite Multi-FS
        //   AND Strict-Order Multi-FS BlendPeel Pool (coalesces heterogeneous blended decals/UI in exact API order!)
        static const bool kEnableRpReorder   = (true);
        static const bool kEnableNaniteBlend = (true);
        static const bool kEnableRoPainter   = (true);
        bool stn_writes = eff_stest && dep_img && dep_img->has_stencil && (stn_can_write(eff_sf) || stn_can_write(eff_sb));
        bool stn_reorder_ok = !eff_stest || !stn_writes ||
                              (stencil_batch_ok && eff_sf.compareOp == VK_COMPARE_OP_ALWAYS && eff_sb.compareOp == VK_COMPARE_OP_ALWAYS);
        bool reorder_ok = kEnableRpReorder && !scb->layered_stack_in_draw && pass_msaa == 1u && pers_mega && !batchable_blend && stn_reorder_ok &&
                          ((eff_dwrite && depth_ordered_op) || equal_prepass_op);
        const uint32_t b_num_tiles = tx * ty;
        const uint32_t b_max_mats = (b_num_tiles > 0u && S.cap_active_tiles > b_num_tiles)
                                    ? std::min<uint32_t>(SM_NANITE_MAX_MATS, (S.cap_active_tiles / b_num_tiles) - 1u) : 0u;
        const uint32_t b_max_m4_mats = (b_num_tiles > 0u && S.cap_active_tiles >= b_num_tiles &&
                                        (extra_t_base + 390000u <= 0x00FFFFFFu))
                                       ? SM_NANITE_MAX_MATS : b_max_mats;
        static const bool kEnableNaniteIndBlend = (false);
        const bool m4_blend_pool_ok = (dev->has_bda && S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL &&
                                       (pipe->fs_fused_blend_ok || pipe->fs_fused_depth_ok) &&
                                       !pipe->fs_sem.has_fragment_interlock &&
                                       (!eff_stest || (dep_img != nullptr && dep_img->stencil_buf != VK_NULL_HANDLE)));
        const bool dw_m4_blend_ok = (eff_dtest && eff_dwrite && m4_blend_pool_ok);
        bool blend_pool_ok = kEnableNaniteBlend && !scb->layered_stack_in_draw && (pass_msaa == 1u || m4_blend_pool_ok) && pers_mega && batchable_blend &&
                             (!eff_stest || !stn_writes || m4_blend_pool_ok) &&
                             (!(!is_indirect && total_tris >= 512u) || m4_blend_pool_ok) &&
                             (kEnableNaniteIndBlend || !(eff_dtest && (is_indirect || total_tris >= 32u)) || dw_m4_blend_ok || (m4_blend_pool_ok && !eff_dwrite)) &&
                             pipe->fs_comp_pipe != VK_NULL_HANDLE && !dev->rast.hiz_update_ds.empty() &&
                             (m4_blend_pool_ok ? b_max_m4_mats : b_max_mats) >= 2u;
        uint32_t ro_rt_mask = 0u;
        uint32_t ro_wm_sig = 0u;
        for (uint32_t r = 0; r < num_col && r < 8u; ++r) {
            if (col_imgs[r] && (pipe->color_write_mask[r] & 0xFu) != 0u) {
                ro_rt_mask |= (1u << r);
                ro_wm_sig  |= ((pipe->color_write_mask[r] & 0xFu) << (r * 4u));
            }
        }
        const uint64_t vis_cap_px_enq = S.vis_cap_px ? S.vis_cap_px : ((uint64_t)S.cur_w * (uint64_t)S.cur_h);
        const uint32_t b_max_m5_mats = (b_num_tiles > 0u && S.cap_active_tiles > b_num_tiles)
                                       ? std::min<uint32_t>(SM_NANITE_MAX_MATS, ((S.cap_active_tiles / b_num_tiles) - 1u) / 2u) : 0u;
        // K2b: Concurrent Multi-FS Mode-5 RO-depth pool for non-SE, non-blended alpha-tested draws:
        //   All M sliced alpha-test Mode-5 dispatches run barrier-free concurrently via atomicMin(vis_px, ~tri_id),
        //   then all M full PBR FS dispatches run barrier-free concurrently shading only the winning pixel!
        const bool ro_m5_pool_ok = sm_mode5_enabled() && kEnableNaniteBlend && !scb->layered_stack_in_draw &&
                                   pass_msaa == 1u && pers_mega && !any_blend && !batchable_blend &&
                                   !eff_dwrite && depth_ordered_op && !equal_prepass_op &&
                                   pipe->fs_has_discard && pipe->fs_mode5_atest_ok &&
                                   !pipe->fs_writes_depth && !pipe->fs_sem.has_side_effects() &&
                                   !eff_no_fs && !pipe->logic_op_enable && any_col_rt && ro_wm_sig != 0u &&
                                   !occ_active && sm_stn_ro_depth_ok(eff_stest, stn_fc_packed, stn_bc_packed) &&
                                   dev->has_bda && S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL &&
                                   ((uint64_t)W * (uint64_t)H <= vis_cap_px_enq) &&
                                   (extra_t_base + 390000u <= 0x00FFFFFFu) &&
                                   pipe->fs_comp_pipe != VK_NULL_HANDLE && !dev->rast.hiz_update_ds.empty() && b_max_m5_mats >= 2u;
        // K2: Fallback strict-order Mode-4 N.M4Runs pool for RO-depth stencil/discard draws ineligible for Mode-5
        const bool ro_m4_pool_ok = !ro_m5_pool_ok && kEnableNaniteBlend && !scb->layered_stack_in_draw &&
                                   (pass_msaa == 1u || m4_blend_pool_ok) && pers_mega &&
                                   !any_blend && !batchable_blend && !eff_dwrite &&
                                   (pipe->fs_has_discard || eff_stest) &&
                                   !eff_no_fs && !pipe->logic_op_enable && m4_blend_pool_ok &&
                                   pipe->fs_comp_pipe != VK_NULL_HANDLE && !dev->rast.hiz_update_ds.empty() && b_max_m4_mats >= 2u;
        bool ro_dop_ok = (!eff_dtest || dep_img == nullptr || depth_ordered_op ||
                          eff_dop == VK_COMPARE_OP_ALWAYS || eff_dop == VK_COMPARE_OP_EQUAL);
        bool ro_painter_pool_ok = kEnableRoPainter && kEnableNaniteBlend && !scb->layered_stack_in_draw && pass_msaa == 1u && pers_mega && !any_blend && !batchable_blend &&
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
        } else if (blend_pool_ok || ro_m5_pool_ok || ro_m4_pool_ok || ro_painter_pool_ok) {
            if (scb->batch.active || !scb->rp_buckets.empty()) sm_flush_draw_batch(scb, false);
            constexpr uint32_t kFineMask = SM_RFLAG_FINE_KEY_MASK;
            uint64_t bkey = 1469598103934665603ULL;
            auto bmix = [&](uint64_t v) { bkey ^= v; bkey *= 1099511628211ULL; };
            // For strict-order Mode 4 runs (blend_pool_ok / ro_m4_pool_ok), each material/run has its own FS pipe, depth/stencil state & UBO!
            // Only ro_painter / ro_m5 (single highest-tid winner per pixel) require matching RT/write-mask signatures!
            const bool use_m4_pool = blend_pool_ok || ro_m4_pool_ok;
            const bool m4_hetero_ok = use_m4_pool && m4_blend_pool_ok;
            const uint32_t eff_b_max_mats = ro_m5_pool_ok ? b_max_m5_mats : ((use_m4_pool && m4_blend_pool_ok) ? b_max_m4_mats : b_max_mats);
            bmix((uint64_t)use_m4_pool |
                 ((uint64_t)ro_m5_pool_ok << 6) |
                 ((uint64_t)m4_hetero_ok << 3) |
                 (m4_hetero_ok ? 0ULL : (((uint64_t)eff_dwrite << 1) | ((uint64_t)eff_stest << 2) | ((uint64_t)stn_writes << 7))) |
                 ((uint64_t)pass_msaa << 4) |
                 ((uint64_t)num_col << 24) |
                 (use_m4_pool ? 0ULL : (((uint64_t)ro_rt_mask << 8) | ((uint64_t)ro_wm_sig << 32))));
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
                    if (!ro_m5_pool_ok) bmix(stn_rf_packed);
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
            const bool cur_attachless_atomic = (!any_col_rt && !eff_dwrite && !eff_stest && pipe != nullptr &&
                                                pipe->fs_sem.has_atomic_ops &&
                                                !pipe->fs_sem.has_storage_image_write &&
                                                !pipe->fs_sem.has_storage_buffer_write &&
                                                !pipe->fs_sem.has_fragment_interlock);
            const bool pool_attachless_atomic = (scb->blend_mats.empty() || scb->blend_all_attachless_atomic) && cur_attachless_atomic;
            bool will_ind = scb->blend_any_ind || is_indirect;
            const uint32_t b_max_runs = std::min<uint32_t>(64u, eff_b_max_mats);
            const bool would_new_run = scb->blend_order.empty() || mi < 0 || scb->blend_order.back().first != (uint16_t)mi;
            bool need_bflush = !scb->blend_mats.empty() && (
                scb->blend_pool_key != bkey ||
                scb->blend_order.size() >= sm_max_coalesced_draws(will_ind, max_k) ||
                (mi < 0 && scb->blend_mats.size() >= eff_b_max_mats) ||
                (use_m4_pool && !pool_attachless_atomic && would_new_run && scb->blend_run_count >= b_max_runs) ||
                (!will_ind && (scb->blend_accum_verts + total_verts > std::min(extra_v_base, 2800000u) ||
                               scb->blend_accum_tris  + total_tris  > std::min(extra_t_base, 1200000u))));
            if (need_bflush) {
                sm_flush_draw_batch(scb, false);
                mi = -1;
            }
            if (scb->blend_mats.empty()) scb->blend_all_attachless_atomic = cur_attachless_atomic;
            else if (!cur_attachless_atomic) scb->blend_all_attachless_atomic = false;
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
            if (scb->blend_order.empty() || scb->blend_order.back().first != (uint16_t)mi)
                scb->blend_run_count++;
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
            B.is_blend_peel = !occ_direct_ok && (batchable_blend || ro_m4_pool_ok);
            B.eff_dtest = eff_dtest;
            B.eff_stest = eff_stest;
            B.has_col_rt = !occ_direct_ok && any_col_rt;
            B.fs_owner_pipe = (occ_direct_ok || eff_no_fs) ? nullptr : pipe;
            B.W = W; B.H = H; B.tx = tx; B.ty = ty;
            B.vert_stride_vec4 = eff_vstride;
            B.fs_slot = slot;
            B.stn_front_cfg = stn_fc_packed;
            B.stn_back_cfg  = stn_bc_packed;
            B.stn_refs      = stn_rf_packed;
            B.stn_flags     = occ_direct_ok ? (eff_stest ? 1u : 0u) : (can_compact_stn ? 3u : (early_stn ? 1u : 0u));
            if (occ_direct_ok) {
                B.fs_extra_cfg = 0u;
            } else if (B.is_blend_peel) {
                B.fs_extra_cfg = write_fs_ubo_to_slot(slot, 0u, 0u, 0u, false, 0u, 32768u, &B.fs_ubo_cpu);
            } else {
                B.fs_peel_slots[0] = slot;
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
        if (eff_vstride > B.vert_stride_vec4) B.vert_stride_vec4 = eff_vstride;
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
        if (scb->layered_stack_in_draw && gs_bypass_layer) {
            bd.bin_rflags2 = (rflags2 & ~SM_BIN_F2_DEPTH_BOUNDS_EN) | SM_BIN_F2_LAYER_FROM_ATTR;
            const uint32_t lh_lc = 0x3F000000u | (scb->layered_stack_h & 0x3FFFu) | ((scb->layered_stack_lc & 0x1FFu) << 14u);
            const uint32_t lf    = 0x3F000000u | (uint32_t)pipe->gs_layer_in_loc | (((uint32_t)pipe->gs_layer_in_comp & 3u) << 8u);
            memcpy(&bd.min_db, &lh_lc, 4u);
            memcpy(&bd.max_db, &lf, 4u);
        }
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
        bd.vp = vp; bd.sc_x0 = sc_x0; bd.sc_y0 = bin_sc_y0; bd.sc_x1 = sc_x1; bd.sc_y1 = bin_sc_y1;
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
        return true;
    }

    return false;
}

} // namespace smrast::icd
