// smrast_cmdbuf.cpp — CommandPool/CommandBuffer lifecycle, Barriers, Clears/Blits & Draw recording
#include "smrast_cmdbuf_internal.h"

// =============================================================================
// Command Pools, Command Buffers, Sync, Barriers & GPU Compute Rasterization!
// =============================================================================
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateCommandPool(VkDevice d, const VkCommandPoolCreateInfo* ci, const VkAllocationCallbacks* a, VkCommandPool* p) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    VkCommandPoolCreateInfo m = *ci;
    m.queueFamilyIndex = dev->pd->backend_compute_qf;
    return dev->fn.CreateCommandPool(dev->real_dev, &m, a, p);
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyCommandPool(VkDevice d, VkCommandPool p, const VkAllocationCallbacks* a) {
    reinterpret_cast<SmDevice*>(d)->fn.DestroyCommandPool(reinterpret_cast<SmDevice*>(d)->real_dev, p, a);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_ResetCommandPool(VkDevice d, VkCommandPool p, VkCommandPoolResetFlags f) {
    return reinterpret_cast<SmDevice*>(d)->fn.ResetCommandPool(reinterpret_cast<SmDevice*>(d)->real_dev, p, f);
}

VKAPI_ATTR VkResult VKAPI_CALL sm_AllocateCommandBuffers(VkDevice d, const VkCommandBufferAllocateInfo* ai, VkCommandBuffer* outs) {
    if (!d || !ai || (ai->commandBufferCount > 0 && !outs)) return VK_ERROR_INITIALIZATION_FAILED;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    bool is_sec = (ai->level == VK_COMMAND_BUFFER_LEVEL_SECONDARY);
    std::vector<VkCommandBuffer> rcbs(ai->commandBufferCount, VK_NULL_HANDLE);
    if (!is_sec) {
        VkResult r = dev->fn.AllocateCommandBuffers(dev->real_dev, ai, rcbs.data());
        if (r != VK_SUCCESS) return r;
    }
    for (uint32_t i = 0; i < ai->commandBufferCount; ++i) {
        auto* scb = new (std::nothrow) SmCommandBuffer();
        if (!scb) {
            for (uint32_t j = 0; j < i; ++j) {
                delete reinterpret_cast<SmCommandBuffer*>(outs[j]);
                outs[j] = VK_NULL_HANDLE;
            }
            if (!is_sec && !rcbs.empty()) {
                dev->fn.FreeCommandBuffers(dev->real_dev, ai->commandPool, ai->commandBufferCount, rcbs.data());
            }
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        set_loader_magic_value(scb);
        scb->dev = dev;
        scb->real_cb = rcbs[i];
        scb->owner_real_pool = ai->commandPool;
        scb->is_secondary = is_sec;
        outs[i] = reinterpret_cast<VkCommandBuffer>(scb);
    }
    return VK_SUCCESS;
}
static void sm_release_cb_cluster_extras(SmCommandBuffer* scb) {
    if (!scb->extra_real_cbs.empty() && scb->owner_real_pool != VK_NULL_HANDLE) {
        scb->dev->fn.FreeCommandBuffers(scb->dev->real_dev, scb->owner_real_pool,
                                        (uint32_t)scb->extra_real_cbs.size(), scb->extra_real_cbs.data());
        scb->extra_real_cbs.clear();
    }
    scb->cluster_segs.clear();
    scb->dag_segs.clear();
    scb->dag_cur_pred_cnt = 0;
}
VKAPI_ATTR void VKAPI_CALL sm_FreeCommandBuffers(VkDevice d, VkCommandPool p, uint32_t n, const VkCommandBuffer* cbs) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    std::vector<VkCommandBuffer> rcbs;
    rcbs.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        auto* scb = reinterpret_cast<SmCommandBuffer*>(cbs[i]);
        sm_abort_layered_stack(scb);
        if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_reset_cb(scb);
        sm_release_cb_cluster_extras(scb);
        if (scb->real_cb != VK_NULL_HANDLE) rcbs.push_back(scb->real_cb);
        delete scb;
    }
    if (!rcbs.empty()) dev->fn.FreeCommandBuffers(dev->real_dev, p, (uint32_t)rcbs.size(), rcbs.data());
}
VKAPI_ATTR VkResult VKAPI_CALL sm_BeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo* bi) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_abort_layered_stack(scb);
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_reset_cb(scb);
    sm_release_cb_cluster_extras(scb);
    scb->one_time_submit = (bi != nullptr && (bi->flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT) != 0);
    scb->ran_bindless_comp = false;
    scb->sec_cmds.clear();
    scb->in_render_pass = false;
    scb->in_dyn_rendering = false;
    scb->deferred_clear_col0 = false;
    scb->deferred_clear_img0 = nullptr;
    scb->cur_subpass = 0;
    scb->cur_view_mask = 0;
    scb->cur_view_index = 0;
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) { scb->dyn_col_imgs[i] = nullptr; scb->dyn_col_views[i] = nullptr; scb->dyn_res_imgs[i] = nullptr; }
    scb->dyn_col_count = 0;
    scb->dyn_dep_img = nullptr;
    scb->dyn_dep_view = nullptr;
    scb->cur_gfx_pipe = nullptr;
    scb->cur_comp_pipe = nullptr;
    scb->cur_rt_pipe = nullptr;
    scb->has_vp = false;
    scb->has_scissor = false;
    scb->cur_vp_count = 1;
    scb->cur_sc_count = 1;
    scb->has_dyn_cull = false;
    scb->has_dyn_front_face = false;
    scb->has_dyn_topo = false;
    scb->has_dyn_depth_test = false;
    scb->has_dyn_depth_write = false;
    scb->has_dyn_depth_op = false;
    scb->has_dyn_depth_bounds_en = false;
    scb->has_dyn_depth_bounds = false;
    scb->has_dyn_depth_bias = false;
    scb->has_dyn_depth_bias_repr = false;
    scb->has_dyn_depth_bias_en = false;
    scb->has_dyn_cwe = false;
    scb->dyn_cwe_cnt = 0;
    scb->has_dyn_drect = false;
    scb->dyn_drect_mask = 0;
    scb->has_dyn_drect_en = false;
    scb->has_dyn_drect_mode = false;
    scb->has_dyn_vtx_input = false;
    scb->dyn_vtx_input_hash = 0;
    scb->has_dyn_rast_discard = false;
    scb->has_dyn_prim_restart = false;
    scb->has_dyn_line_width = false;
    scb->has_dyn_line_stipple = false;
    scb->has_dyn_blend_const = false;
    scb->has_dyn_sample_locs = false;
    scb->has_dyn_sample_locs_en = false;
    scb->has_dyn_vrs = false;
    scb->dyn_vrs_img = nullptr;
    scb->dyn_vrs_view = nullptr;
    scb->dyn_vrs_texel_w = 16u;
    scb->dyn_vrs_texel_h = 16u;
    scb->has_dyn_att_locs = false;
    scb->has_dyn_in_att_idxs = false;
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) { scb->dyn_att_locs[i] = i; scb->dyn_in_att_idxs[i] = i; }
    scb->has_dyn_stencil_test = false;
    scb->active_occ_qp = nullptr;
    scb->active_occ_idx = 0;
    scb->active_xfb_qp = nullptr;
    scb->active_xfb_idx = 0;
    scb->active_pstats_qp = nullptr;
    scb->active_pstats_idx = 0;
    scb->active_pgen_qp = nullptr;
    scb->active_pgen_idx = 0;
    scb->active_pgen_stream = 0;
    scb->active_mesh_pgen_qp = nullptr;
    scb->active_mesh_pgen_idx = 0;
    scb->cond_render_active = false;
    scb->cond_render_buf = nullptr;
    scb->cond_render_off = 0;
    scb->cond_render_inverted = false;
    scb->xfb_active = false;
    for (int b = 0; b < 4; ++b) { scb->xfb_bufs[b] = nullptr; scb->xfb_offs[b] = 0; scb->xfb_sizes[b] = 0; }
    for (int f = 0; f < 2; ++f) {
        scb->has_dyn_stencil_op[f] = false;
        scb->has_dyn_stencil_ref[f] = false;
        scb->has_dyn_stencil_cmask[f] = false;
        scb->has_dyn_stencil_wmask[f] = false;
    }
    scb->gfx_set_mask = 0;
    memset(scb->gfx_dyn_counts, 0, sizeof(scb->gfx_dyn_counts));
    memset(scb->has_dyn_vtx_stride, 0, sizeof(scb->has_dyn_vtx_stride));
    memset(scb->vtx_bufs, 0, sizeof(scb->vtx_bufs));
    memset(scb->vtx_offsets, 0, sizeof(scb->vtx_offsets));
    scb->idx_buf = nullptr;
    scb->idx_offset = 0;
    scb->push_size = 0;
    scb->comp_set_mask = 0;
    memset(scb->comp_dyn_counts, 0, sizeof(scb->comp_dyn_counts));
    scb->comp_push_size = 0;
    scb->comp_state_dirty = false;
    scb->rt_set_mask = 0;
    memset(scb->rt_dyn_counts, 0, sizeof(scb->rt_dyn_counts));
    scb->rt_push_size = 0;
    for (int s = 0; s < 16; ++s) {
        scb->gfx_push_descs[s].active = false; scb->gfx_push_descs[s].layout = VK_NULL_HANDLE;
        scb->gfx_push_descs[s].writes.clear(); scb->gfx_push_descs[s].bufs.clear();
        scb->gfx_push_descs[s].imgs.clear();   scb->gfx_push_descs[s].sm_imgs.clear(); scb->gfx_push_descs[s].bvs.clear(); scb->gfx_push_descs[s].recs.clear();
        scb->comp_push_descs[s].active = false; scb->comp_push_descs[s].layout = VK_NULL_HANDLE;
        scb->comp_push_descs[s].writes.clear(); scb->comp_push_descs[s].bufs.clear();
        scb->comp_push_descs[s].imgs.clear();   scb->comp_push_descs[s].sm_imgs.clear(); scb->comp_push_descs[s].bvs.clear(); scb->comp_push_descs[s].recs.clear();
    }
    scb->batch.active = false;
    scb->batch.draws.clear();
    scb->rp_buckets.clear();
    scb->rp_last_bk = 0u;
    scb->fast_ind.valid = false;
    scb->draw_slab.reset();
    scb->prof_draws_total = scb->prof_draws_small = scb->prof_draws_ind = 0u;
    scb->prof_draws_dep = scb->prof_draws_batch = scb->prof_disp_opt = 0u;
    scb->last_vs_ds = VK_NULL_HANDLE;
    scb->last_vs_rslot = 0xFFFFFFFFu;
    scb->last_ind_ds = VK_NULL_HANDLE;
    scb->last_ind_rslot = 0xFFFFFFFFu;
    scb->rp_pool_key = 0;
    scb->rp_pool_reorderable = false;
    scb->rp_pool_draws = 0;
    scb->rp_buckets_deferred = false;
    scb->deferred_rp_has_opt_sync = false;
    scb->deferred_rp_dep_sync = false;
    scb->deferred_rp_dep_wrote = false;
    scb->deferred_rp_w = 0u; scb->deferred_rp_h = 0u;
    scb->deferred_rp_dep = nullptr; scb->deferred_rp_dep_mip = 0u; scb->deferred_rp_dep_lay = 0u;
    scb->deferred_rp_col_cnt = 0u;
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
        scb->deferred_rp_cols[i] = nullptr; scb->deferred_rp_col_mips[i] = 0u; scb->deferred_rp_col_lays[i] = 0u;
        scb->deferred_rp_col_sync[i] = false; scb->deferred_rp_col_wrote[i] = false;
    }
    scb->wave_rt_jobs.clear();
    scb->wave_ring_writes.clear();
    scb->wave_busy_slot_mask = 0u;
    scb->wave_next_slot = 1u;
    scb->wave_rp_slot_op = 0u;
    scb->wave_rp_slot_op2 = 0u;
    scb->wave_rp_slot_disc = 0u;
    scb->wave_rp_mdi_slot_mask = 0u;
    scb->force_new_mdi_bucket = false;
    scb->wave_rp_op_dep_draws = 0u;
    scb->wave_rp_op_col_mats = 0u;
    scb->wave_rp_disc_draws = 0u;
    scb->wave_rp_disc_mats = 0u;
    scb->wave_gfx_sets_clean = false;
    scb->wave_in_flush = false;
    scb->blend_mats.clear();
    scb->blend_order.clear();
    scb->blend_pool_key = 0;
    scb->blend_accum_verts = 0;
    scb->blend_accum_tris = 0;
    scb->blend_any_ind = false;
    scb->light_batch.active = false;
    scb->light_batch.has_pending_mark = false;
    scb->light_batch.fs_mats.clear();
    scb->light_batch.pairs.clear();
    scb->light_batch.accum_verts = 0;
    scb->light_batch.accum_tris = 0;
    scb->light_batch.accum_hits = 0;
    scb->occ_batch.active = false;
    scb->occ_batch.is_occ_direct = false;
    scb->deferred_clear_col0 = false;
    scb->deferred_clear_img0 = nullptr;
    scb->occ_batch.occ_qp = nullptr;
    scb->occ_batch.draws.clear();
    scb->occ_batch.accum_verts = 0;
    scb->occ_batch.accum_tris = 0;
    scb->batch_mat_pool.clear();
    scb->batch_push_pool.clear();
    scb->pending_syncs.clear();
    scb->mat_mru_gen = 0;
    scb->dyn_ubo_mru_gen = 0;
    scb->cb_comp_for_comp = true;
    scb->cb_comp_for_xfer = true;
    scb->cb_comp_for_ind  = true;
    scb->cb_xfer_for_comp = true;
    scb->cb_xfer_for_xfer = true;
    scb->cb_xfer_for_ind  = true;
    scb->cb_comp_emulated_xfer = false;
    scb->cb_bda_cpy_need_bar = true;
    scb->cb_deferred_bar_dst = 0u;
    for (uint32_t s = 0u; s < 16u; ++s) scb->gfx_push_gen[s]++;
    scb->cb_xfer_dirty    = true;
    scb->cb_xfer_wr_buf_cnt = 0u;
    scb->cb_xfer_img_dirty = true;
    scb->cb_xfer_buf_overflow = true;
    scb->cb_comp_wr_cnt   = 0;
    scb->cb_comp_rd_cnt   = 0;
    scb->cb_comp_img_unknown = true;
    scb->cur_rast_slot    = 0u;
    scb->calllog_mirror   = false;
    if (scb->is_secondary) return VK_SUCCESS;
    if (!scb->is_recording) {
        scb->is_recording = true;
        scb->dev->recording_cbs.fetch_add(1, std::memory_order_relaxed);
    }
    VkResult r = scb->dev->fn.BeginCommandBuffer(scb->real_cb, bi);
    if (__builtin_expect(r == VK_SUCCESS &&
                         (g_sm_calllog_enabled && sm_calllog_is_recording()), 0)) {
        scb->calllog_mirror = true;
        scb->is_secondary = true;
        scb->sec_cmds.clear();
    }
    return r;
}

// =============================================================================
// v2.0 Pillar A (Cross-RP Coalescing) + Pillar B (Single-Queue Hopper CWD Wave Engine)
// =============================================================================
static inline bool sm_cross_rp_enabled(const SmCommandBuffer* scb) {
    static const bool kNoCrossRp = (sm_config().no_cross_rp);
    return !kNoCrossRp && scb != nullptr && !scb->is_secondary && !scb->tap_in_gbuf_rp;
}
bool sm_wave_cwd_enabled(const SmDevice* dev, const SmCommandBuffer* scb) {
    static const bool kNoWaveCwd = (sm_config().no_wave_cwd);
    static const bool kWantCluster = (sm_config().hopper_cluster);
    return !kNoWaveCwd && !kWantCluster && dev != nullptr && scb != nullptr &&
           !scb->is_secondary && !scb->tap_in_gbuf_rp && dev->rast.num_slots >= 4u && scb->cluster_segs.empty();
}
bool sm_wave_rects_overlap(int16_t ax0, int16_t ay0, int16_t ax1, int16_t ay1,
                                         int16_t bx0, int16_t by0, int16_t bx1, int16_t by1) {
    return (ax0 < bx1) && (bx0 < ax1) && (ay0 < by1) && (by0 < ay1);
}
bool sm_wave_job_writes_img(const SmWaveRtJob& j, const SmImage* img) {
    if (!img) return false;
    if (j.dep_img == img) return true;
    for (uint32_t r = 0; r < SM_MAX_MRT; ++r)
        if (j.col_imgs[r] == img) return true;
    return false;
}
static inline bool sm_wave_job_dep_only_mono(const SmWaveRtJob& j, uint32_t& out_dir) {
    if (j.has_fs || !j.can_fuse_dep || !j.dpx_bin_ok || !j.dep_img || j.dep_img->attach_bda == 0ULL ||
        !j.eff_dwrite || j.is_nanite || j.is_discard ||
        (j.fine_rflags2 & SM_FINE_F2_LATE_Z) != 0u || (j.fine_rflags & SM_RFLAG_DEPTH_TEST) == 0u)
        return false;
    for (uint32_t r = 0; r < SM_MAX_MRT; ++r)
        if (j.col_imgs[r] != nullptr) return false;
    uint32_t dop = sm_rflag_depth_op(j.fine_rflags);
    if (dop == 1u || dop == 3u) { out_dir = 1u; return true; } // LESS / LEQUAL -> monotonic min
    if (dop == 4u || dop == 6u) { out_dir = 2u; return true; } // GREATER / GEQUAL -> monotonic max
    return false;
}
static inline bool sm_wave_job_m5_dep_mono(const SmWaveRtJob& j, uint32_t& out_dir) {
    if (!j.mode5_atest || j.mode5_vis || !j.dep_img || !j.eff_dwrite || j.is_blend_peel ||
        (j.fine_rflags2 & SM_FINE_F2_LATE_Z) != 0u || (j.fine_rflags & SM_RFLAG_DEPTH_TEST) == 0u)
        return false;
    for (uint32_t r = 0; r < SM_MAX_MRT; ++r)
        if (j.col_imgs[r] != nullptr) return false;
    uint32_t dop = sm_rflag_depth_op(j.fine_rflags);
    if (dop == 1u || dop == 3u) { out_dir = 1u; return true; }
    if (dop == 4u || dop == 6u) { out_dir = 2u; return true; }
    return false;
}
bool sm_wave_jobs_conflict(const SmWaveRtJob& a, const SmWaveRtJob& b, bool allow_atomic_dep) {
    if (a.slot_id == b.slot_id) return true;
    bool img_hit = (a.dep_img && sm_wave_job_writes_img(b, a.dep_img));
    for (uint32_t r = 0; !img_hit && r < SM_MAX_MRT; ++r)
        if (a.col_imgs[r] && sm_wave_job_writes_img(b, a.col_imgs[r])) img_hit = true;
    if (!img_hit) return false;
    if (!sm_wave_rects_overlap(a.tx0, a.ty0, a.tx1, a.ty1, b.tx0, b.ty0, b.tx1, b.ty1)) return false;
    if (allow_atomic_dep) {
        uint32_t da = 0u, db = 0u;
        if (sm_wave_job_dep_only_mono(a, da) && sm_wave_job_dep_only_mono(b, db) &&
            a.dep_img == b.dep_img && da == db)
            return false; // 100% commutative via fire-and-forget red.global.min/max.u32!
    }
    {
        uint32_t da = 0u, db = 0u;
        if (sm_wave_job_m5_dep_mono(a, da) && sm_wave_job_m5_dep_mono(b, db) &&
            a.dep_img == b.dep_img && da == db)
            return false; // 100% commutative Mode-5 depth-only shadows via atomicMin/Max!
    }
    return true;
}
void sm_wave_add_fs_read_buf(SmWaveRtJob& j, VkBuffer buf, VkDeviceSize off, VkDeviceSize end, bool is_texel_slab) {
    if (buf == VK_NULL_HANDLE) return;
    for (auto& r : j.fs_read_bufs) {
        if (r.buf == buf && r.off <= end && off <= r.end) {
            r.off = std::min(r.off, off);
            r.end = std::max(r.end, end);
            r.is_texel_slab = (r.is_texel_slab && is_texel_slab);
            return;
        }
    }
    j.fs_read_bufs.push_back({buf, off, end, is_texel_slab});
}
bool sm_wave_diag_enabled() {
    static const bool en = (sm_config().wave_diag);
    return en && (g_sm_xray_frames.load(std::memory_order_relaxed) > 0 || g_sm_tldiag_frames.load(std::memory_order_relaxed) > 0);
}
std::atomic<uint32_t> g_wave_diag_cnt{0};
// reason_code: 0=generic, 1=img, 2=buf, 3=slot_full, 4=end_cb


uint32_t sm_wave_alloc_slot(SmCommandBuffer* scb, uint32_t exclude_mask) {
    auto* dev = scb->dev;
    if (!sm_wave_cwd_enabled(dev, scb)) return scb->cur_rast_slot;
    const uint32_t nslots = dev->rast.num_slots; // >= 4 (12 on >=64 GiB H20)
    const uint32_t nwave = nslots - 1u;          // Slots 1 .. nslots-1
    auto try_pick = [&](uint32_t forbidden) -> uint32_t {
        for (uint32_t step = 0u; step < nwave; ++step) {
            uint32_t s = 1u + ((scb->wave_next_slot - 1u + step) % nwave);
            if ((forbidden & (1u << s)) == 0u) {
                scb->wave_next_slot = 1u + (s % nwave);
                return s;
            }
        }
        return 0u;
    };
    uint32_t s = try_pick(scb->wave_busy_slot_mask | exclude_mask);
    if (s != 0u) return s;
    // Pop only the front non-conflicting wave (preserving remaining multi-cascade jobs for N=3/N=4 concurrency!)
    while (s == 0u && !scb->wave_rt_jobs.empty()) {
        sm_wave_flush_one_wave(scb, 3u);
        s = try_pick(scb->wave_busy_slot_mask | exclude_mask);
    }
    return s;
}

void sm_wave_flush_if_img(SmCommandBuffer* scb, SmImage* img, const char* tag) {
    if (!img || scb->wave_rt_jobs.empty() || scb->wave_in_flush) return;
    for (const auto& j : scb->wave_rt_jobs) {
        if (sm_wave_job_writes_img(j, img)) {
            if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 200u) {
                fprintf(stderr, "[WaveDiag] FLUSH_IMG(%s) cb=%p jobs=%zu img=%p(%ux%u fmt=%d lay=%u) hit_slot=%u(%ux%u)\n",
                        tag, (void*)scb, scb->wave_rt_jobs.size(), (void*)img,
                        img->extent.width, img->extent.height, (int)img->format, img->array_layers,
                        j.slot_id, j.W, j.H);
            }
            sm_wave_flush_all(scb, 1u);
            return;
        }
    }
}

void sm_wave_flush_if_rt_overlap(SmCommandBuffer* scb, SmImage* dep_img, SmImage* const col_imgs[SM_MAX_MRT],
                                        int16_t tx0, int16_t ty0, int16_t tx1, int16_t ty1, const char* tag) {
    if (scb->wave_rt_jobs.empty() || scb->wave_in_flush) return;
    for (const auto& j : scb->wave_rt_jobs) {
        bool img_hit = (dep_img && sm_wave_job_writes_img(j, dep_img));
        for (uint32_t r = 0; !img_hit && col_imgs && r < SM_MAX_MRT; ++r)
            if (col_imgs[r] && sm_wave_job_writes_img(j, col_imgs[r])) img_hit = true;
        if (img_hit && sm_wave_rects_overlap(j.tx0, j.ty0, j.tx1, j.ty1, tx0, ty0, tx1, ty1)) {
            if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 200u) {
                fprintf(stderr, "[WaveDiag] FLUSH_RT_OVL(%s) cb=%p jobs=%zu dep=%p col0=%p req=[%d..%d,%d..%d] hit_tb=[%d..%d,%d..%d]\n",
                        tag, (void*)scb, scb->wave_rt_jobs.size(), (void*)dep_img,
                        (void*)(col_imgs ? col_imgs[0] : nullptr),
                        (int)tx0, (int)tx1, (int)ty0, (int)ty1,
                        (int)j.tx0, (int)j.tx1, (int)j.ty0, (int)j.ty1);
            }
            sm_wave_flush_all(scb, 1u);
            return;
        }
    }
}

void sm_wave_flush_if_buf_write(SmCommandBuffer* scb, VkBuffer real_buf,
                                VkDeviceSize w_off, VkDeviceSize w_end,
                                const char* tag, bool require_war,
                                bool allow_ring_pass) {
    if (real_buf == VK_NULL_HANDLE || scb->wave_rt_jobs.empty() || scb->wave_in_flush) return;
    static const bool kNoRingCopyPass = (sm_config().no_ring_copy_pass);
    const bool ring_cand = (allow_ring_pass && !kNoRingCopyPass &&
                            w_end != UINT64_MAX && w_end > w_off &&
                            (w_end - w_off) <= 1048576ULL && (w_off & 65535ULL) == 0ULL);
    bool ring_overlap = false;
    if (ring_cand) {
        for (const auto& pw : scb->wave_ring_writes) {
            if (pw.buf == real_buf && pw.off < w_end && w_off < pw.end) { ring_overlap = true; break; }
        }
    }
    bool ring_passed = false;
    for (const auto& j : scb->wave_rt_jobs) {
        if (!j.has_fs) continue;
        if (require_war && !j.war_xfer_synced) continue;
        if (j.fs_reads_any_buf) {
            sm_wave_flush_all(scb, 2u);
            return;
        }
        for (const auto& r : j.fs_read_bufs) {
            if (r.buf == real_buf && r.off < w_end && w_off < r.end) {
                if (ring_cand && !ring_overlap && r.is_texel_slab) {
                    ring_passed = true;
                    continue;
                }
                if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 80u) {
                    fprintf(stderr, "[WaveDiag] FLUSH_BUF(%s) cb=%p jobs=%zu hit buf=%p w=[%llu..%llu) r=[%llu..%llu) war=%d tslab=%d rovl=%d\n",
                            tag, (void*)scb, scb->wave_rt_jobs.size(), (void*)real_buf,
                            (unsigned long long)w_off, (unsigned long long)w_end,
                            (unsigned long long)r.off, (unsigned long long)r.end,
                            (int)j.war_xfer_synced, (int)r.is_texel_slab, (int)ring_overlap);
                }
                sm_wave_flush_all(scb, 2u);
                return;
            }
        }
    }
    if (ring_passed) {
        scb->wave_ring_writes.push_back({real_buf, w_off, w_end, false});
    }
}

void sm_wave_flush_for_ds(SmCommandBuffer* scb, uint32_t set_mask, const VkDescriptorSet sets[16],
                                 const SmPushDescSet push_descs[16], bool is_compute) {
    if (scb->wave_rt_jobs.empty() || scb->wave_in_flush) return;
    auto* dev = scb->dev;
    bool hit_img = false, hit_buf = false;
    SmImage* dbg_img = nullptr;
    VkBuffer dbg_buf = VK_NULL_HANDLE;
    VkDeviceSize dbg_wo = 0, dbg_we = 0, dbg_ro = 0, dbg_re = 0;
    uint32_t dbg_wb = 0, dbg_wdyn = 0, dbg_wubo = 0;
    // Opt 10.1: Check lock-free ds_fast_cache first so DX12 bindless sets / empty sets skip dev->mtx completely!
    const bool dx12_bar = sm_dx12_barrier_sync_enabled();
    uint32_t lock_set_mask = 0u;
    for (uint32_t s = 0; s < 16u; ++s) {
        if ((set_mask & (1u << s)) && sets[s] != VK_NULL_HANDLE) {
            uint32_t fl = 0u; uint64_t pm = 0ULL; bool ue = false, me = false;
            int r = sm_ds_fast_lookup(dev, sets[s], fl, pm, ue, me);
            if (r == 0 && me) continue;
            if (r == 1) {
                const bool img_hit  = ((fl & 0x20u) != 0u) && !(dx12_bar && (fl & 0x01u) != 0u);
                const bool simg_hit = is_compute && ((fl & 0x04u) != 0u) && ((fl & 0x20u) == 0u);
                const bool buf_hit  = is_compute && ((fl & 0x40u) != 0u) && !(dx12_bar && (fl & 0x02u) != 0u);
                if (!img_hit && !simg_hit && !buf_hit) continue;
            }
            lock_set_mask |= (1u << s);
        }
    }
    if (lock_set_mask != 0u) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        for (uint32_t s = 0; s < 16u && !hit_img && !hit_buf; ++s) {
            if ((lock_set_mask & (1u << s)) && sets[s] != VK_NULL_HANDLE) {
                const auto* dm = sm_find_ds_meta_locked(dev, sets[s]);
                if (dm) {
                    if (dm->imgs_overflow) {
                        // DX12 / vkd3d-proton global Bindless Descriptor Heap (>64 images):
                        // Explicit vkCmdPipelineBarrier(2) per-image/global barriers already flush every
                        // transitioned RT in wave_rt_jobs; do NOT kill 20-slot Wave Engine concurrency here!
                        if (!sm_dx12_barrier_sync_enabled()) {
                            hit_img = true; break;
                        }
                    } else {
                        for (SmImage* im : dm->imgs) {
                            for (const auto& j : scb->wave_rt_jobs) {
                                if (sm_wave_job_writes_img(j, im)) { hit_img = true; dbg_img = im; break; }
                            }
                            if (hit_img) break;
                        }
                    }
                    if (is_compute && !hit_img) {
                        if (dm->has_storage_img && dm->imgs.empty() && !dm->imgs_overflow) {
                            hit_img = true; break;
                        }
                        if (dm->bufs_overflow) {
                            if (!sm_dx12_barrier_sync_enabled()) {
                                for (const auto& j : scb->wave_rt_jobs) { if (j.has_fs) { hit_buf = true; break; } }
                                if (hit_buf) break;
                            }
                        }
                        const SmPipelineLayout* cpl = scb->cur_comp_pipe ? scb->cur_comp_pipe->layout : nullptr;
                        for (const auto& br : dm->bufs) {
                            if (!br.writable) continue;
                            VkDeviceSize wo = br.off, we = br.end;
                            if (br.is_dyn) {
                                bool resolved = false;
                                if (!br.is_array && br.end != UINT64_MAX && br.end >= br.off &&
                                    cpl && s < cpl->app_dsl_dyn_slots.size()) {
                                    for (const auto& ds : cpl->app_dsl_dyn_slots[s]) {
                                        if (ds.binding == br.binding && ds.count == 1u &&
                                            ds.dslot < scb->comp_dyn_counts[s] &&
                                            ds.dslot < SmCommandBuffer::MAX_DYN_OFFS_PER_SET) {
                                            VkDeviceSize d = (VkDeviceSize)scb->comp_dyn_offs[s][ds.dslot];
                                            wo = br.off + d;
                                            we = br.end + d;
                                            resolved = true;
                                            break;
                                        }
                                    }
                                }
                                if (!resolved) { wo = 0ULL; we = UINT64_MAX; }
                            }
                            for (const auto& j : scb->wave_rt_jobs) {
                                if (!j.has_fs) continue;
                                if (j.fs_reads_any_buf) { hit_buf = true; dbg_buf = br.buf; break; }
                                for (const auto& r : j.fs_read_bufs) {
                                    if (r.buf == br.buf && r.off < we && wo < r.end) {
                                        hit_buf = true; dbg_buf = br.buf;
                                        dbg_wo = wo; dbg_we = we; dbg_ro = r.off; dbg_re = r.end;
                                        dbg_wb = br.binding; dbg_wdyn = br.is_dyn; dbg_wubo = br.is_ubo;
                                        break;
                                    }
                                }
                                if (hit_buf) break;
                            }
                            if (hit_buf) break;
                        }
                    }
                }
            }
        }
    }
    if (!hit_img && !hit_buf && push_descs) {
        for (uint32_t s = 0; s < 16u && !hit_img && !hit_buf; ++s) {
            if (!push_descs[s].active) continue;
            for (size_t wi = 0; wi < push_descs[s].writes.size() && !hit_img && !hit_buf; ++wi) {
                const auto& w = push_descs[s].writes[wi];
                if (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                    w.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                    w.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                    w.descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
                    if (wi >= push_descs[s].sm_imgs.size()) {
                        hit_img = true; break;
                    }
                    for (SmImage* im : push_descs[s].sm_imgs[wi]) {
                        if (!im) continue;
                        for (const auto& j : scb->wave_rt_jobs) {
                            if (sm_wave_job_writes_img(j, im)) { hit_img = true; dbg_img = im; break; }
                        }
                        if (hit_img) break;
                    }
                }
                if (is_compute && (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                                   w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)) {
                    if (wi >= push_descs[s].bufs.size()) {
                        for (const auto& j : scb->wave_rt_jobs) { if (j.has_fs) { hit_buf = true; break; } }
                    } else {
                        for (const auto& bi : push_descs[s].bufs[wi]) {
                            if (bi.buffer == VK_NULL_HANDLE) continue;
                            VkDeviceSize wo = bi.offset;
                            VkDeviceSize we = (bi.range == VK_WHOLE_SIZE || bi.range == 0u) ? UINT64_MAX : (bi.offset + bi.range);
                            if (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) { wo = 0ULL; we = UINT64_MAX; }
                            for (const auto& j : scb->wave_rt_jobs) {
                                if (!j.has_fs) continue;
                                if (j.fs_reads_any_buf) { hit_buf = true; dbg_buf = bi.buffer; break; }
                                for (const auto& r : j.fs_read_bufs) {
                                    if (r.buf == bi.buffer && r.off < we && wo < r.end) {
                                        hit_buf = true; dbg_buf = bi.buffer;
                                        dbg_wo = wo; dbg_we = we; dbg_ro = r.off; dbg_re = r.end;
                                        break;
                                    }
                                }
                                if (hit_buf) break;
                            }
                            if (hit_buf) break;
                        }
                    }
                } else if (is_compute && w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
                    for (const auto& j : scb->wave_rt_jobs) { if (j.has_fs) { hit_buf = true; break; } }
                }
            }
        }
    }
    if (hit_img) {
        if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 80u) {
            fprintf(stderr, "[WaveDiag] FLUSH_DS_IMG(comp=%d) cb=%p jobs=%zu img=%p\n",
                    (int)is_compute, (void*)scb, scb->wave_rt_jobs.size(), (void*)dbg_img);
        }
        sm_wave_flush_all(scb, 1u);
    } else if (hit_buf) {
        if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 80u) {
            fprintf(stderr, "[WaveDiag] FLUSH_DS_BUF(comp=%d) cb=%p jobs=%zu buf=%p wb=%u dyn=%u ubo=%u w=[%llu..%llu) r=[%llu..%llu)\n",
                    (int)is_compute, (void*)scb, scb->wave_rt_jobs.size(), (void*)dbg_buf,
                    dbg_wb, dbg_wdyn, dbg_wubo,
                    (unsigned long long)dbg_wo, (unsigned long long)dbg_we,
                    (unsigned long long)dbg_ro, (unsigned long long)dbg_re);
        }
        sm_wave_flush_all(scb, 2u);
    }
}

void sm_advance_rast_slot(SmCommandBuffer* scb) {
    if (!scb || scb->dev->rast.num_slots <= 1u) return;
    if (sm_wave_cwd_enabled(scb->dev, scb)) return; // Wave engine allocates per-job slots explicitly!
    if (scb->batch.active || scb->occ_batch.active || scb->light_batch.active || !scb->blend_mats.empty()) return;
    for (const auto& bk : scb->rp_buckets) if (bk.active) return;
    scb->cur_rast_slot = scb->dev->rast.slot_cursor.fetch_add(1, std::memory_order_relaxed) % scb->dev->rast.num_slots;
}
void sm_cb_mark_comp(SmCommandBuffer* scb) {
    scb->cb_comp_for_comp = true;
    scb->cb_comp_for_xfer = true;
    scb->cb_comp_for_ind  = true;
    scb->cb_comp_img_unknown = true;
    scb->cb_comp_ssbo_dirty = true;
}
void sm_cb_mark_xfer(SmCommandBuffer* scb) {
    scb->cb_xfer_for_comp = true;
    scb->cb_xfer_for_xfer = true;
    scb->cb_xfer_for_ind  = true;
    scb->cb_bda_cpy_need_bar = true;
    scb->cb_xfer_dirty = true;
    scb->cb_xfer_img_dirty = true;
}
static void sm_flush_deferred_bar_end_cb(SmCommandBuffer* scb);
static void sm_flatten_sec_cmds_for_calllog(const std::vector<SmSecCmd>& in, std::vector<SmSecCmd>& out, uint32_t depth = 0u) {
    if (depth >= 32u) return;
    for (const auto& c : in) {
        if (c.type == SmSecCmd::EXEC_CMDS) {
            uint32_t cnt = c.u[0];
            if (c.blob.size() >= (size_t)cnt * sizeof(VkCommandBuffer)) {
                const auto* child_cbs = reinterpret_cast<const VkCommandBuffer*>(c.blob.data());
                for (uint32_t k = 0; k < cnt; ++k) {
                    auto* child = reinterpret_cast<SmCommandBuffer*>(child_cbs[k]);
                    if (child && child->is_secondary)
                        sm_flatten_sec_cmds_for_calllog(child->sec_cmds, out, depth + 1u);
                }
            }
        } else {
            out.push_back(c);
        }
    }
}
VKAPI_ATTR VkResult VKAPI_CALL sm_EndCommandBuffer(VkCommandBuffer cb) {
    SmCpuScope _cs_ecb(g_sm_cpu_prof.endcb_ns, &g_sm_cpu_prof.endcb_n);
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (__builtin_expect(scb->calllog_mirror, 0)) {
        std::vector<SmSecCmd> saved = std::move(scb->sec_cmds);
        scb->sec_cmds.clear();
        scb->is_secondary = false;
        scb->calllog_mirror = false;
        sm_replay_cmds_vec(scb, saved);
        bool has_exec = false;
        for (const auto& c : saved) if (c.type == SmSecCmd::EXEC_CMDS) { has_exec = true; break; }
        if (has_exec) {
            std::vector<SmSecCmd> flat;
            flat.reserve(saved.size());
            sm_flatten_sec_cmds_for_calllog(saved, flat);
            sm_calllog_register_cb(scb, flat);
        } else {
            sm_calllog_register_cb(scb, saved);
        }
    }
    if (scb->is_secondary) return VK_SUCCESS;
    sm_flush_layered_stack(scb);
    sm_flush_draw_batch(scb);
    scb->fast_ind.valid = false;
    scb->draw_slab.reset();
    if (g_sm_prof_en && scb->prof_draws_total > 0u) {
        g_sm_prof.draws_total.fetch_add(scb->prof_draws_total, std::memory_order_relaxed);
        if (scb->prof_draws_small) g_sm_prof.draws_small_tri.fetch_add(scb->prof_draws_small, std::memory_order_relaxed);
        if (scb->prof_draws_ind)   g_sm_prof.draws_indirect.fetch_add(scb->prof_draws_ind, std::memory_order_relaxed);
        if (scb->prof_draws_dep)   g_sm_prof.draws_depth_only.fetch_add(scb->prof_draws_dep, std::memory_order_relaxed);
        if (scb->prof_draws_batch) g_sm_prof.draws_batchable.fetch_add(scb->prof_draws_batch, std::memory_order_relaxed);
        if (scb->prof_disp_opt)    g_sm_prof.dispatch_optimized.fetch_add(scb->prof_disp_opt, std::memory_order_relaxed);
        scb->prof_draws_total = scb->prof_draws_small = scb->prof_draws_ind = 0u;
        scb->prof_draws_dep = scb->prof_draws_batch = scb->prof_disp_opt = 0u;
    }
    if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 4u);
    sm_flush_pending_syncs(scb);
    if (scb->ran_bindless_comp) {
        sm_invalidate_storage_image_attaches(scb->dev);
        scb->ran_bindless_comp = false;
    }
    sm_flush_deferred_bar_end_cb(scb);
    if (scb->cb_comp_emulated_xfer) { emit_compute_barrier(scb); scb->cb_comp_emulated_xfer = false; }
    if (scb->has_gfx_rp) emit_compute_barrier(scb);
    if (scb->is_recording) {
        scb->is_recording = false;
        scb->dev->recording_cbs.fetch_sub(1, std::memory_order_relaxed);
    }
    if (scb->has_gfx_rp) {
        scb->has_gfx_rp = false;
        scb->dev->recording_gfx_cbs.fetch_sub(1, std::memory_order_relaxed);
    }
    return scb->dev->fn.EndCommandBuffer(scb->real_cb);
}
void sm_recycle_batch_vec(std::vector<SmDrawBatch>& active_vec, std::vector<SmDrawBatch>& pool_vec) {
    for (auto& bk : active_vec) {
        bk.active = false;
        bk.is_mdi_gpu_compact = false;
        bk.draws.clear();
        bk.accum_verts = 0u;
        bk.accum_tris  = 0u;
        if (pool_vec.size() < 128u) pool_vec.push_back(std::move(bk));
    }
    active_vec.clear();
}
VKAPI_ATTR VkResult VKAPI_CALL sm_ResetCommandBuffer(VkCommandBuffer cb, VkCommandBufferResetFlags f) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_abort_layered_stack(scb);
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_reset_cb(scb);
    sm_release_cb_cluster_extras(scb);
    scb->sec_cmds.clear();
    sm_recycle_batch_vec(scb->rp_buckets, scb->rp_bucket_pool);
    sm_recycle_batch_vec(scb->blend_mats, scb->blend_mat_pool);
    scb->rp_last_bk = 0u;
    scb->fast_ind.valid = false;
    scb->draw_slab.reset();
    scb->prof_draws_total = scb->prof_draws_small = scb->prof_draws_ind = 0u;
    scb->prof_draws_dep = scb->prof_draws_batch = scb->prof_disp_opt = 0u;
    scb->last_vs_ds = VK_NULL_HANDLE;
    scb->last_vs_rslot = 0xFFFFFFFFu;
    scb->last_ind_ds = VK_NULL_HANDLE;
    scb->last_ind_rslot = 0xFFFFFFFFu;
    scb->rp_buckets_deferred = false;
    scb->ran_bindless_comp = false;
    scb->wave_rt_jobs.clear();
    scb->wave_ring_writes.clear();
    scb->wave_busy_slot_mask = 0u;
    scb->wave_next_slot = 1u;
    scb->wave_rp_slot_op = scb->wave_rp_slot_op2 = scb->wave_rp_slot_disc = 0u;
    scb->wave_rp_mdi_slot_mask = 0u;
    scb->force_new_mdi_bucket = false;
    scb->wave_rp_op_dep_draws = scb->wave_rp_op_col_mats = 0u;
    scb->wave_rp_disc_draws = scb->wave_rp_disc_mats = 0u;
    scb->wave_gfx_sets_clean = false;
    scb->wave_in_flush = false;
    scb->light_batch.active = false;
    scb->light_batch.has_pending_mark = false;
    scb->light_batch.fs_mats.clear();
    scb->light_batch.pairs.clear();
    scb->light_batch.accum_verts = 0;
    scb->light_batch.accum_tris = 0;
    scb->light_batch.accum_hits = 0;
    scb->occ_batch.active = false;
    scb->occ_batch.is_occ_direct = false;
    scb->deferred_clear_col0 = false;
    scb->deferred_clear_img0 = nullptr;
    scb->occ_batch.occ_qp = nullptr;
    scb->occ_batch.draws.clear();
    scb->occ_batch.accum_verts = 0;
    scb->occ_batch.accum_tris = 0;
    scb->batch_mat_pool.clear();
    scb->batch_push_pool.clear();
    scb->cur_rast_slot = 0u;
    if (scb->is_recording) {
        scb->is_recording = false;
        scb->dev->recording_cbs.fetch_sub(1, std::memory_order_relaxed);
    }
    if (scb->has_gfx_rp) {
        scb->has_gfx_rp = false;
        scb->dev->recording_gfx_cbs.fetch_sub(1, std::memory_order_relaxed);
    }
    if (scb->is_secondary) return VK_SUCCESS;
    return scb->dev->fn.ResetCommandBuffer(scb->real_cb, f);
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CreateFence(VkDevice d, const VkFenceCreateInfo* ci, const VkAllocationCallbacks* a, VkFence* f) {
    return reinterpret_cast<SmDevice*>(d)->fn.CreateFence(reinterpret_cast<SmDevice*>(d)->real_dev, ci, a, f);
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyFence(VkDevice d, VkFence f, const VkAllocationCallbacks* a) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    sm_rings_on_fence_done(dev, f);
    dev->fn.DestroyFence(dev->real_dev, f, a);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_ResetFences(VkDevice d, uint32_t n, const VkFence* f) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (f) for (uint32_t i = 0u; i < n; ++i) sm_rings_on_fence_done(dev, f[i]);
    return dev->fn.ResetFences(dev->real_dev, n, f);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_GetFenceStatus(VkDevice d, VkFence f) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    VkResult r = dev->fn.GetFenceStatus(dev->real_dev, f);
    if (r == VK_SUCCESS) sm_rings_on_fence_done(dev, f);
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_WaitForFences(VkDevice d, uint32_t n, const VkFence* f, VkBool32 all, uint64_t t) {
    SM_TRACE("WaitForFences(n=%u, timeout=%llu) enter", n, (unsigned long long)t);
    SM_TRACE_SYNC("WaitForFences(n=%u, f0=%p, all=%u, t=%llu) enter", n, n ? (void*)f[0] : nullptr, (unsigned)all, (unsigned long long)t);
    uint64_t t0 = (g_sm_prof_en || g_sm_tldiag_env) ? sm_prof_now_us() : 0;
    auto* wdev = reinterpret_cast<SmDevice*>(d);
    VkResult r = wdev->fn.WaitForFences(wdev->real_dev, n, f, all, t);
    if (r == VK_SUCCESS && all == VK_TRUE && f) {
        for (uint32_t i = 0u; i < n; ++i) sm_rings_on_fence_done(wdev, f[i]);
    }
    if (r == VK_ERROR_DEVICE_LOST || (r == VK_TIMEOUT && t >= 2000000000ull)) sm_dump_device_fault(wdev, nullptr, "WaitForFences", r);
    if (g_sm_prof_en || g_sm_tldiag_env) {
        uint64_t dt = sm_prof_now_us() - t0;
        if (g_sm_prof_en) g_sm_prof.wait_fences_us.fetch_add(dt, std::memory_order_relaxed);
        sm_tldiag_rec("WAIT_FENCE", t0, dt, n, t, (uint64_t)r);
    }
    SM_TRACE("WaitForFences -> %d", (int)r);
    SM_TRACE_SYNC("WaitForFences -> %d", (int)r);
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateSemaphore(VkDevice d, const VkSemaphoreCreateInfo* ci, const VkAllocationCallbacks* a, VkSemaphore* s) {
    return reinterpret_cast<SmDevice*>(d)->fn.CreateSemaphore(reinterpret_cast<SmDevice*>(d)->real_dev, ci, a, s);
}
VKAPI_ATTR void VKAPI_CALL sm_DestroySemaphore(VkDevice d, VkSemaphore s, const VkAllocationCallbacks* a) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    sm_rings_on_semaphore_destroy(dev, s);
    dev->fn.DestroySemaphore(dev->real_dev, s, a);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_GetSemaphoreCounterValue(VkDevice d, VkSemaphore s, uint64_t* v) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.GetSemaphoreCounterValue) {
        fprintf(stderr, "[SmRast] ERROR: vkGetSemaphoreCounterValue unsupported by backend device!\n");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    return dev->fn.GetSemaphoreCounterValue(dev->real_dev, s, v);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_WaitSemaphores(VkDevice d, const VkSemaphoreWaitInfo* wi, uint64_t t) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.WaitSemaphores) {
        fprintf(stderr, "[SmRast] ERROR: vkWaitSemaphores unsupported by backend device!\n");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    uint64_t wval0 = (wi && wi->semaphoreCount && wi->pValues) ? wi->pValues[0] : 0ull;
    SM_TRACE("WaitSemaphores(n=%u, val0=%llu, timeout=%llu) enter", wi ? wi->semaphoreCount : 0, (unsigned long long)wval0, (unsigned long long)t);
    SM_TRACE_SYNC("WaitSemaphores(n=%u, s0=%p, val0=%llu, t=%llu) enter", wi ? wi->semaphoreCount : 0, (wi && wi->semaphoreCount) ? (void*)wi->pSemaphores[0] : nullptr, (unsigned long long)wval0, (unsigned long long)t);
    uint64_t t0 = (g_sm_prof_en || g_sm_tldiag_env) ? sm_prof_now_us() : 0;
    VkResult r = dev->fn.WaitSemaphores(dev->real_dev, wi, t);
    if (r == VK_SUCCESS && wi && (wi->flags & VK_SEMAPHORE_WAIT_ANY_BIT) == 0u && wi->pSemaphores && wi->pValues) {
        for (uint32_t i = 0u; i < wi->semaphoreCount; ++i) sm_rings_on_timeline_done(dev, wi->pSemaphores[i], wi->pValues[i]);
    }
    if (r == VK_ERROR_DEVICE_LOST || (r == VK_TIMEOUT && t >= 2000000000ull)) sm_dump_device_fault(dev, nullptr, "WaitSemaphores", r);
    if (g_sm_prof_en || g_sm_tldiag_env) {
        uint64_t dt = sm_prof_now_us() - t0;
        if (g_sm_prof_en) g_sm_prof.wait_sems_us.fetch_add(dt, std::memory_order_relaxed);
        sm_tldiag_rec("WAIT_SEM", t0, dt, wi ? wi->semaphoreCount : 0, wval0, (uint64_t)r);
    }
    SM_TRACE("WaitSemaphores -> %d", (int)r);
    SM_TRACE_SYNC("WaitSemaphores -> %d", (int)r);
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_SignalSemaphore(VkDevice d, const VkSemaphoreSignalInfo* si) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.SignalSemaphore) {
        fprintf(stderr, "[SmRast] ERROR: vkSignalSemaphore unsupported by backend device!\n");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    return dev->fn.SignalSemaphore(dev->real_dev, si);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateEvent(VkDevice d, const VkEventCreateInfo* ci, const VkAllocationCallbacks* a, VkEvent* e) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.CreateEvent) {
        fprintf(stderr, "[SmRast] ERROR: vkCreateEvent unsupported by backend device!\n");
        if (e) *e = VK_NULL_HANDLE;
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    return dev->fn.CreateEvent(dev->real_dev, ci, a, e);
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyEvent(VkDevice d, VkEvent e, const VkAllocationCallbacks* a) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (dev->fn.DestroyEvent) dev->fn.DestroyEvent(dev->real_dev, e, a);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_GetEventStatus(VkDevice d, VkEvent e) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.GetEventStatus) {
        fprintf(stderr, "[SmRast] ERROR: vkGetEventStatus unsupported by backend device!\n");
        return VK_ERROR_DEVICE_LOST;
    }
    return dev->fn.GetEventStatus(dev->real_dev, e);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_SetEvent(VkDevice d, VkEvent e) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.SetEvent) {
        fprintf(stderr, "[SmRast] ERROR: vkSetEvent unsupported by backend device!\n");
        return VK_ERROR_DEVICE_LOST;
    }
    return dev->fn.SetEvent(dev->real_dev, e);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_ResetEvent(VkDevice d, VkEvent e) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.ResetEvent) {
        fprintf(stderr, "[SmRast] ERROR: vkResetEvent unsupported by backend device!\n");
        return VK_ERROR_DEVICE_LOST;
    }
    return dev->fn.ResetEvent(dev->real_dev, e);
}
static inline bool sm_is_u64_single_query(VkQueryType t) {
    return t == VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT ||
           t == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR ||
           t == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR ||
           t == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR ||
           t == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR ||
           t == VK_QUERY_TYPE_MICROMAP_SERIALIZATION_SIZE_EXT ||
           t == VK_QUERY_TYPE_MICROMAP_COMPACTED_SIZE_EXT;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateQueryPool(VkDevice d, const VkQueryPoolCreateInfo* ci, const VkAllocationCallbacks* a, VkQueryPool* qp) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.CreateQueryPool) {
        fprintf(stderr, "[SmRast] ERROR: vkCreateQueryPool unsupported by backend device!\n");
        if (qp) *qp = VK_NULL_HANDLE;
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkQueryPoolCreateInfo m = *ci;
    if (m.queryType != VK_QUERY_TYPE_TIMESTAMP) {
        m.queryType = VK_QUERY_TYPE_TIMESTAMP;
        m.pipelineStatistics = 0;
    }
    VkQueryPool rqp = VK_NULL_HANDLE;
    VkResult r = dev->fn.CreateQueryPool(dev->real_dev, &m, a, &rqp);
    if (r != VK_SUCCESS) return r;
    auto* sqp = new SmQueryPool();
    sqp->real_qp = rqp;
    sqp->orig_type = ci->queryType;
    sqp->query_count = ci->queryCount;
    sqp->pstats_flags = (ci->queryType == VK_QUERY_TYPE_PIPELINE_STATISTICS) ? ci->pipelineStatistics : 0u;
    bool need_gpu_buf = (ci->queryType == VK_QUERY_TYPE_OCCLUSION ||
                         ci->queryType == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT ||
                         ci->queryType == VK_QUERY_TYPE_PIPELINE_STATISTICS ||
                         ci->queryType == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT ||
                         sm_is_u64_single_query(ci->queryType));
    if (need_gpu_buf && ci->queryCount > 0) {
        uint32_t stride_u32 = 1u;
        if (ci->queryType == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) stride_u32 = 2u;
        else if (ci->queryType == VK_QUERY_TYPE_PIPELINE_STATISTICS)      stride_u32 = 32u; // 16 x uint64
        else if (ci->queryType == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT) stride_u32 = 8u;  // 4 x uint64
        else if (sm_is_u64_single_query(ci->queryType))                   stride_u32 = 2u;  // 1 x uint64
        sqp->query_stride_u32 = stride_u32;
        VkDeviceSize bsz = std::max<VkDeviceSize>(256, (VkDeviceSize)ci->queryCount * stride_u32 * 4u);
        VkBufferUsageFlags bu = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bool want_bda = dev->has_bda && (dev->fn.GetBufferDeviceAddress != nullptr);
        if (want_bda) bu |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bsz, bu, VK_SHARING_MODE_EXCLUSIVE};
        auto cleanup_qp_fail = [&](VkResult err_r) -> VkResult {
            if (sqp->occ_buf) dev->fn.DestroyBuffer(dev->real_dev, sqp->occ_buf, nullptr);
            if (sqp->occ_mem) dev->fn.FreeMemory(dev->real_dev, sqp->occ_mem, nullptr);
            if (auto dfn = (PFN_vkDestroyQueryPool)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkDestroyQueryPool")) {
                if (sqp->real_qp) dfn(dev->real_dev, sqp->real_qp, a);
            }
            delete sqp;
            if (qp) *qp = VK_NULL_HANDLE;
            return err_r;
        };
        VkResult rb = dev->fn.CreateBuffer(dev->real_dev, &bci, nullptr, &sqp->occ_buf);
        if (rb != VK_SUCCESS) return cleanup_qp_fail(rb);
        VkMemoryRequirements mr{};
        dev->fn.GetBufferMemoryRequirements(dev->real_dev, sqp->occ_buf, &mr);
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
                                      VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, want_bda ? (void*)&afi : nullptr, mr.size,
            sm_find_mem_type(dev->pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
        rb = dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &sqp->occ_mem);
        if (rb != VK_SUCCESS) return cleanup_qp_fail(rb);
        rb = dev->fn.BindBufferMemory(dev->real_dev, sqp->occ_buf, sqp->occ_mem, 0);
        if (rb != VK_SUCCESS) return cleanup_qp_fail(rb);
        if (want_bda) {
            VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, sqp->occ_buf};
            sqp->occ_bda = dev->fn.GetBufferDeviceAddress(dev->real_dev, &bdai);
        }
        void* p = nullptr;
        rb = dev->fn.MapMemory(dev->real_dev, sqp->occ_mem, 0, bsz, 0, &p);
        if (rb != VK_SUCCESS || !p) return cleanup_qp_fail(rb != VK_SUCCESS ? rb : VK_ERROR_MEMORY_MAP_FAILED);
        sqp->occ_ptr = reinterpret_cast<uint32_t*>(p);
        memset(sqp->occ_ptr, 0, (size_t)bsz);
    }
    *qp = to_h<VkQueryPool>(sqp);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyQueryPool(VkDevice d, VkQueryPool qp, const VkAllocationCallbacks* a) {
    if (!qp) return;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sqp = from_h<SmQueryPool>(qp);
    auto fn = (PFN_vkDestroyQueryPool)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkDestroyQueryPool");
    if (fn && sqp->real_qp) fn(dev->real_dev, sqp->real_qp, a);
    if (sqp->occ_buf) {
        sm_invalidate_ds_caches(dev);
        dev->fn.DestroyBuffer(dev->real_dev, sqp->occ_buf, nullptr);
    }
    if (sqp->occ_mem) dev->fn.FreeMemory(dev->real_dev, sqp->occ_mem, nullptr);
    delete sqp;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_GetQueryPoolResults(VkDevice d, VkQueryPool qp, uint32_t firstQuery, uint32_t count, size_t sz, void* data, VkDeviceSize stride, VkQueryResultFlags fl) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sqp = qp ? from_h<SmQueryPool>(qp) : nullptr;
    uint64_t t0_q = g_sm_tldiag_env ? sm_prof_now_us() : 0;
    if (sqp && sqp->orig_type == VK_QUERY_TYPE_TIMESTAMP && sqp->real_qp) {
        auto fn = (PFN_vkGetQueryPoolResults)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetQueryPoolResults");
        if (fn) {
            VkResult r = fn(dev->real_dev, sqp->real_qp, firstQuery, count, sz, data, stride, fl);
            if (g_sm_tldiag_env) sm_tldiag_rec("QPR_TS", t0_q, sm_prof_now_us() - t0_q, count, fl, (uint64_t)r);
            return r;
        }
    }
    if (!data || sz == 0) return VK_SUCCESS;
    memset(data, 0, sz);
    if (sqp && sqp->orig_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT && sqp->occ_ptr) {
        if (fl & VK_QUERY_RESULT_WAIT_BIT) dev->fn.DeviceWaitIdle(dev->real_dev);
        if (g_sm_tldiag_env) sm_tldiag_rec("QPR_XFB", t0_q, sm_prof_now_us() - t0_q, count, fl, 0);
        bool is64 = (fl & VK_QUERY_RESULT_64_BIT) != 0;
        bool with_avail = (fl & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
        size_t elem = is64 ? 8 : 4;
        size_t st = stride ? (size_t)stride : (with_avail ? elem * 3 : elem * 2);
        uint8_t* dst = reinterpret_cast<uint8_t*>(data);
        for (uint32_t i = 0; i < count; ++i) {
            size_t off = (size_t)i * st;
            uint32_t qidx = firstQuery + i;
            uint64_t v0 = (qidx < sqp->query_count) ? (uint64_t)sqp->occ_ptr[qidx * 2u + 0u] : 0ULL;
            uint64_t v1 = (qidx < sqp->query_count) ? (uint64_t)sqp->occ_ptr[qidx * 2u + 1u] : 0ULL;
            if (off + elem * 2 <= sz) {
                if (is64) { memcpy(dst + off, &v0, 8); memcpy(dst + off + 8, &v1, 8); }
                else      { uint32_t a = (uint32_t)v0, b = (uint32_t)v1; memcpy(dst + off, &a, 4); memcpy(dst + off + 4, &b, 4); }
            }
            if (with_avail && off + elem * 3 <= sz) {
                if (is64) { uint64_t av = 1; memcpy(dst + off + 16, &av, 8); }
                else      { uint32_t av = 1; memcpy(dst + off + 8, &av, 4); }
            }
        }
        return VK_SUCCESS;
    }
    if (sqp && sqp->orig_type == VK_QUERY_TYPE_OCCLUSION && sqp->occ_ptr) {
        if (fl & VK_QUERY_RESULT_WAIT_BIT) dev->fn.DeviceWaitIdle(dev->real_dev);
        if (g_sm_tldiag_env) sm_tldiag_rec("QPR_OCC", t0_q, sm_prof_now_us() - t0_q, count, fl, 0);
        bool is64 = (fl & VK_QUERY_RESULT_64_BIT) != 0;
        bool with_avail = (fl & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
        size_t elem = is64 ? 8 : 4;
        size_t st = stride ? (size_t)stride : (with_avail ? elem * 2 : elem);
        uint8_t* dst = reinterpret_cast<uint8_t*>(data);
        for (uint32_t i = 0; i < count; ++i) {
            size_t off = (size_t)i * st;
            uint32_t qidx = firstQuery + i;
            uint64_t v = (qidx < sqp->query_count) ? (uint64_t)sqp->occ_ptr[qidx] : 0ULL;
            if (off + elem <= sz) {
                if (is64) { memcpy(dst + off, &v, 8); }
                else      { uint32_t v32 = (uint32_t)v; memcpy(dst + off, &v32, 4); }
            }
            if (with_avail && off + elem * 2 <= sz) {
                if (is64) { uint64_t av = 1; memcpy(dst + off + 8, &av, 8); }
                else      { uint32_t av = 1; memcpy(dst + off + 4, &av, 4); }
            }
        }
        return VK_SUCCESS;
    }
    if (sqp && sqp->orig_type == VK_QUERY_TYPE_PIPELINE_STATISTICS && sqp->occ_ptr) {
        if (fl & VK_QUERY_RESULT_WAIT_BIT) dev->fn.DeviceWaitIdle(dev->real_dev);
        bool is64 = (fl & VK_QUERY_RESULT_64_BIT) != 0;
        bool with_avail = (fl & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
        uint32_t nvals = (uint32_t)__builtin_popcount(sqp->pstats_flags);
        size_t elem = is64 ? 8 : 4;
        size_t st = stride ? (size_t)stride : (size_t)(nvals + (with_avail ? 1u : 0u)) * elem;
        const uint64_t* src64 = reinterpret_cast<const uint64_t*>(sqp->occ_ptr);
        uint8_t* dst = reinterpret_cast<uint8_t*>(data);
        for (uint32_t i = 0; i < count; ++i) {
            size_t off = (size_t)i * st;
            uint32_t qidx = firstQuery + i;
            uint32_t k = 0;
            uint32_t m = sqp->pstats_flags;
            while (m != 0u) {
                uint32_t b = (uint32_t)__builtin_ctz(m);
                m &= (m - 1u);
                uint64_t v = (qidx < sqp->query_count && b < 16u) ? src64[(size_t)qidx * 16u + b] : 0ULL;
                if (off + (size_t)(k + 1u) * elem <= sz) {
                    if (is64) { memcpy(dst + off + (size_t)k * 8u, &v, 8); }
                    else      { uint32_t v32 = (uint32_t)v; memcpy(dst + off + (size_t)k * 4u, &v32, 4); }
                }
                ++k;
            }
            if (with_avail && off + (size_t)(k + 1u) * elem <= sz) {
                if (is64) { uint64_t av = 1; memcpy(dst + off + (size_t)k * 8u, &av, 8); }
                else      { uint32_t av = 1; memcpy(dst + off + (size_t)k * 4u, &av, 4); }
            }
        }
        return VK_SUCCESS;
    }
    if (sqp && (sqp->orig_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT || sm_is_u64_single_query(sqp->orig_type)) && sqp->occ_ptr) {
        if (fl & VK_QUERY_RESULT_WAIT_BIT) dev->fn.DeviceWaitIdle(dev->real_dev);
        bool is64 = (fl & VK_QUERY_RESULT_64_BIT) != 0;
        bool with_avail = (fl & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
        size_t elem = is64 ? 8 : 4;
        size_t st = stride ? (size_t)stride : (with_avail ? elem * 2 : elem);
        const uint64_t* src64 = reinterpret_cast<const uint64_t*>(sqp->occ_ptr);
        uint32_t stride_u64 = (sqp->orig_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT) ? 4u : 1u;
        uint8_t* dst = reinterpret_cast<uint8_t*>(data);
        for (uint32_t i = 0; i < count; ++i) {
            size_t off = (size_t)i * st;
            uint32_t qidx = firstQuery + i;
            uint64_t v = (qidx < sqp->query_count) ? src64[(size_t)qidx * stride_u64] : 0ULL;
            if (off + elem <= sz) {
                if (is64) { memcpy(dst + off, &v, 8); }
                else      { uint32_t v32 = (uint32_t)v; memcpy(dst + off, &v32, 4); }
            }
            if (with_avail && off + elem * 2 <= sz) {
                if (is64) { uint64_t av = 1; memcpy(dst + off + 8, &av, 8); }
                else      { uint32_t av = 1; memcpy(dst + off + 4, &av, 4); }
            }
        }
        return VK_SUCCESS;
    }
    static std::atomic<uint64_t> g_ts{1000000};
    bool is64 = (fl & VK_QUERY_RESULT_64_BIT) != 0;
    bool with_avail = (fl & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
    size_t elem = is64 ? 8 : 4;
    size_t st = stride ? (size_t)stride : (with_avail ? elem * 2 : elem);
    uint8_t* dst = reinterpret_cast<uint8_t*>(data);
    for (uint32_t i = 0; i < count; ++i) {
        size_t off = (size_t)i * st;
        uint64_t v = (sqp && sqp->orig_type == VK_QUERY_TYPE_TIMESTAMP) ? g_ts.fetch_add(1000) : 0ULL;
        if (off + elem <= sz) {
            if (is64) { memcpy(dst + off, &v, 8); }
            else      { uint32_t val = (uint32_t)v; memcpy(dst + off, &val, 4); }
        }
        if (with_avail && off + elem * 2 <= sz) {
            if (is64) { uint64_t av = 1; memcpy(dst + off + 8, &av, 8); }
            else      { uint32_t av = 1; memcpy(dst + off + 4, &av, 4); }
        }
    }
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_ResetQueryPool(VkDevice d, VkQueryPool qp, uint32_t f, uint32_t c) {
    if (!qp) return;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sqp = from_h<SmQueryPool>(qp);
    if (sqp->occ_ptr && f < sqp->query_count) {
        uint32_t n = std::min(c, sqp->query_count - f);
        uint32_t words = std::max(1u, sqp->query_stride_u32);
        memset(sqp->occ_ptr + (size_t)f * words, 0, (size_t)n * words * 4u);
    }
    auto fn = (PFN_vkResetQueryPool)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkResetQueryPool");
    if (fn && sqp->real_qp) fn(dev->real_dev, sqp->real_qp, f, c);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateBufferView(VkDevice d, const VkBufferViewCreateInfo* ci, const VkAllocationCallbacks* a, VkBufferView* bv) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.CreateBufferView) {
        fprintf(stderr, "[SmRast] ERROR: vkCreateBufferView unsupported by backend device!\n");
        if (bv) *bv = VK_NULL_HANDLE;
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    auto* sb = from_h<SmBuffer>(ci->buffer);
    VkBufferViewCreateInfo m = *ci;
    m.buffer = sb->real_buf;
    VkResult r = dev->fn.CreateBufferView(dev->real_dev, &m, a, bv);
    if (r == VK_SUCCESS && bv && *bv != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        VkDeviceSize bve = (ci->range == VK_WHOLE_SIZE) ? UINT64_MAX : (ci->offset + ci->range);
        uint64_t rid = dev->next_res_id.fetch_add(1, std::memory_order_relaxed);
        dev->buf_view_meta[*bv] = {sb, ci->offset, bve, rid, {0u, 0u, 0u}, sm_format_tbuf_kind(ci->format)};
        if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_create_buffer_view(*bv, ci);
        sb->live_bviews.push_back(*bv);
    }
    return r;
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyBufferView(VkDevice d, VkBufferView bv, const VkAllocationCallbacks* a) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (bv != VK_NULL_HANDLE) {
        if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_destroy_obj(SMCL_DESTROY_BVIEW, (uint64_t)(uintptr_t)bv);
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto bit = dev->buf_view_meta.find(bv);
        if (bit != dev->buf_view_meta.end()) {
            SmBuffer* sb = bit->second.buf;
            if (sb && !sb->live_bviews.empty()) {
                auto& v = sb->live_bviews;
                v.erase(std::remove(v.begin(), v.end(), bv), v.end());
            }
            dev->buf_view_meta.erase(bit);
        }
        // v2.0 O(1) invalidation: ZERO O(N) scan of ds_res_bindings (eliminates 6.2ms/frame dxvk-queue GPU blackout!)
        if (dev->rast.has_bindless_tbuf) {
            uint32_t bh = (uint32_t)((((uintptr_t)bv >> 4) * 2654435761u) & 63u);
            if (dev->tbuf_bl_cache[bh].bv == bv) { dev->tbuf_bl_cache[bh].bv = VK_NULL_HANDLE; dev->tbuf_bl_cache[bh].slot = 0u; }
            bool was_reg = false;
            for (int k = 0; k < 3; ++k) {
                if (sm_bl_erase_and_free(dev->rast.bl_tbuf_map[k], bv, dev->rast.bl_tbuf_free[k])) was_reg = true;
            }
            if (was_reg) {
                dev->ds_res_gen.fetch_add(1, std::memory_order_release);
                dev->ds_destroy_gen.fetch_add(1, std::memory_order_release);
            }
        }
    }
    if (dev->fn.DestroyBufferView) {
        dev->fn.DestroyBufferView(dev->real_dev, bv, a);
    } else {
        auto fn = (PFN_vkDestroyBufferView)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkDestroyBufferView");
        if (fn) fn(dev->real_dev, bv, a);
    }
}
VKAPI_ATTR VkDeviceAddress VKAPI_CALL sm_GetBufferDeviceAddress(VkDevice d, const VkBufferDeviceAddressInfo* info) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sb = from_h<SmBuffer>(info->buffer);
    sb->app_bda_queried.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        bool affects_ib = ((sb->app_usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT) != 0);
        if (sb->bound_mem != VK_NULL_HANDLE && sb->size > 0) {
            const VkDeviceSize s0 = sb->bound_off, e0 = sb->bound_off + sb->size;
            dev->bda_queried_ranges.push_back({sb->bound_mem, s0, e0});
            for (SmBuffer* ib : dev->idx_cache_bufs) {
                if (!ib) continue;
                if (ib == sb || (ib->bound_mem == sb->bound_mem && ib->bound_off < e0 && s0 < ib->bound_off + ib->size)) {
                    ib->app_bda_queried.store(true, std::memory_order_release);
                    affects_ib = true;
                }
            }
        }
        if (affects_ib) dev->idx_cache_any_bda_queried.store(true, std::memory_order_release);
    }
    VkBufferDeviceAddressInfo m = *info;
    m.buffer = sb->real_buf;
    VkDeviceAddress addr = 0;
    if (dev->fn.GetBufferDeviceAddress) addr = dev->fn.GetBufferDeviceAddress(dev->real_dev, &m);
    else {
        auto fn = (PFN_vkGetBufferDeviceAddress)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetBufferDeviceAddress");
        addr = fn ? fn(dev->real_dev, &m) : 0;
    }
    if (addr != 0 && sb->bda_addr == 0) sb->bda_addr = addr;
    if (__builtin_expect(g_sm_dev_fault_en, 0) && addr != 0) sm_fault_bda_track(dev, sb->real_buf, addr, sb->size, "SmBufBDA");
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_get_bda(info->buffer, addr);
    return addr;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateDescriptorUpdateTemplate(VkDevice, const VkDescriptorUpdateTemplateCreateInfo* ci, const VkAllocationCallbacks*, VkDescriptorUpdateTemplate* out) {
    auto* t = new SmDescriptorUpdateTemplate();
    if (ci) {
        t->bind_point = ci->pipelineBindPoint;
        if (ci->descriptorUpdateEntryCount > 0 && ci->pDescriptorUpdateEntries) {
            t->entries.assign(ci->pDescriptorUpdateEntries, ci->pDescriptorUpdateEntries + ci->descriptorUpdateEntryCount);
        }
    }
    *out = to_h<VkDescriptorUpdateTemplate>(t);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyDescriptorUpdateTemplate(VkDevice, VkDescriptorUpdateTemplate t, const VkAllocationCallbacks*) {
    if (t) delete from_h<SmDescriptorUpdateTemplate>(t);
}
VKAPI_ATTR void VKAPI_CALL sm_UpdateDescriptorSetWithTemplate(VkDevice d, VkDescriptorSet ds, VkDescriptorUpdateTemplate tmpl, const void* data) {
    if (!tmpl || !data) return;
    auto* t = from_h<SmDescriptorUpdateTemplate>(tmpl);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(data);
    const size_t ne = t->entries.size();
    bool fast_ok = (ne <= 128u);
    for (size_t i = 0; fast_ok && i < ne; ++i) {
        if (t->entries[i].descriptorCount > 1u) fast_ok = false;
    }
    if (fast_ok) {
        VkWriteDescriptorSet writes[128];
        VkDescriptorBufferInfo bufs[128];
        VkDescriptorImageInfo  imgs[128];
        VkBufferView           bvs[128];
        uint32_t nw = 0;
        for (size_t i = 0; i < ne; ++i) {
            const auto& e = t->entries[i];
            if (e.descriptorCount == 0) continue;
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = ds; w.dstBinding = e.dstBinding; w.dstArrayElement = e.dstArrayElement;
            w.descriptorCount = 1u; w.descriptorType = e.descriptorType;
            switch (e.descriptorType) {
                case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
                case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
                case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
                case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
                    bufs[nw] = *reinterpret_cast<const VkDescriptorBufferInfo*>(base + e.offset);
                    w.pBufferInfo = &bufs[nw]; writes[nw++] = w; break;
                case VK_DESCRIPTOR_TYPE_SAMPLER:
                case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
                case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
                case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
                case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
                    imgs[nw] = *reinterpret_cast<const VkDescriptorImageInfo*>(base + e.offset);
                    w.pImageInfo = &imgs[nw]; writes[nw++] = w; break;
                case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
                case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
                    bvs[nw] = *reinterpret_cast<const VkBufferView*>(base + e.offset);
                    w.pTexelBufferView = &bvs[nw]; writes[nw++] = w; break;
                default: break;
            }
        }
        if (nw > 0) sm_UpdateDescriptorSets(d, nw, writes, 0, nullptr);
        return;
    }

    std::vector<VkWriteDescriptorSet> writes;
    std::vector<std::vector<VkDescriptorBufferInfo>> bufs(ne);
    std::vector<std::vector<VkDescriptorImageInfo>>  imgs(ne);
    std::vector<std::vector<VkBufferView>>           bvs(ne);
    writes.reserve(ne);
    for (size_t i = 0; i < ne; ++i) {
        const auto& e = t->entries[i];
        if (e.descriptorCount == 0) continue;
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = ds;
        w.dstBinding = e.dstBinding;
        w.dstArrayElement = e.dstArrayElement;
        w.descriptorCount = e.descriptorCount;
        w.descriptorType = e.descriptorType;
        switch (e.descriptorType) {
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
                bufs[i].resize(e.descriptorCount);
                for (uint32_t k = 0; k < e.descriptorCount; ++k) {
                    const auto* src = reinterpret_cast<const VkDescriptorBufferInfo*>(base + e.offset + k * e.stride);
                    bufs[i][k] = *src;
                }
                w.pBufferInfo = bufs[i].data();
                writes.push_back(w);
                break;
            }
            case VK_DESCRIPTOR_TYPE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
                imgs[i].resize(e.descriptorCount);
                for (uint32_t k = 0; k < e.descriptorCount; ++k) {
                    const auto* src = reinterpret_cast<const VkDescriptorImageInfo*>(base + e.offset + k * e.stride);
                    imgs[i][k] = *src;
                }
                w.pImageInfo = imgs[i].data();
                writes.push_back(w);
                break;
            }
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
                bvs[i].resize(e.descriptorCount);
                for (uint32_t k = 0; k < e.descriptorCount; ++k) {
                    const auto* src = reinterpret_cast<const VkBufferView*>(base + e.offset + k * e.stride);
                    bvs[i][k] = *src;
                }
                w.pTexelBufferView = bvs[i].data();
                writes.push_back(w);
                break;
            }
            default: break;
        }
    }
    if (!writes.empty()) sm_UpdateDescriptorSets(d, (uint32_t)writes.size(), writes.data(), 0, nullptr);
}
static VkPipelineStageFlagBits sanitize_ts_stage(VkPipelineStageFlagBits s) {
    if (s == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT) return VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    if (s == VK_PIPELINE_STAGE_TRANSFER_BIT) return VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (s == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) return VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    return VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
}
static VkPipelineStageFlags2 sanitize_ts_stage2(VkPipelineStageFlags2 s) {
    if (s == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT || s == VK_PIPELINE_STAGE_2_NONE) return VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    if (s & (VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT))
        return VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    if (s & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) return VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    return VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
}
void sm_emit_qadd(SmCommandBuffer* scb, uint64_t bda, uint32_t base_slot, uint32_t mask, const uint32_t vals[16]) {
    if (!scb || !scb->dev || bda == 0ULL || mask == 0u) return;
    auto* dev = scb->dev;
    if (!dev->rast.qadd_pipe || !dev->rast.qadd_pl) return;
    struct { uint64_t bda; uint32_t base_slot; uint32_t mask; uint32_t vals[16]; } pc{};
    pc.bda = bda;
    pc.base_slot = base_slot;
    pc.mask = mask;
    memcpy(pc.vals, vals, sizeof(pc.vals));
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.qadd_pipe);
    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.qadd_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
    scb->comp_state_dirty = true;
    sm_cb_mark_comp(scb);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdResetQueryPool(VkCommandBuffer cb, VkQueryPool qp, uint32_t firstQuery, uint32_t queryCount) {
    if (!qp || queryCount == 0) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    auto* sqp = from_h<SmQueryPool>(qp);
    if (sqp->occ_buf && firstQuery < sqp->query_count &&
        (sqp->orig_type == VK_QUERY_TYPE_OCCLUSION ||
         sqp->orig_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT ||
         sqp->orig_type == VK_QUERY_TYPE_PIPELINE_STATISTICS ||
         sqp->orig_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT ||
         sm_is_u64_single_query(sqp->orig_type))) {
        sm_flush_draw_batch(scb);
        uint32_t n = std::min(queryCount, sqp->query_count - firstQuery);
        VkDeviceSize bpe = (VkDeviceSize)std::max(1u, sqp->query_stride_u32) * 4u;
        scb->dev->fn.CmdFillBuffer(scb->real_cb, sqp->occ_buf, (VkDeviceSize)firstQuery * bpe, (VkDeviceSize)n * bpe, 0u);
        sm_cb_mark_xfer(scb);
        emit_compute_barrier(scb);
    }
    if (!sqp->real_qp) return;
    auto fn = (PFN_vkCmdResetQueryPool)scb->dev->pd->inst->fn.GetDeviceProcAddr(scb->dev->real_dev, "vkCmdResetQueryPool");
    if (fn) fn(scb->real_cb, sqp->real_qp, firstQuery, queryCount);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBeginQuery(VkCommandBuffer cb, VkQueryPool qp, uint32_t query, VkQueryControlFlags flags) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BEGIN_Q; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = query; c.u[1] = flags;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (!qp) return;
    auto* sqp = from_h<SmQueryPool>(qp);
    if (sqp->orig_type == VK_QUERY_TYPE_OCCLUSION && sqp->occ_buf && query < sqp->query_count) {
        if (scb->batch.active || !scb->rp_buckets.empty() || !scb->blend_mats.empty() || scb->light_batch.active ||
            scb->rp_buckets_deferred || (scb->occ_batch.active && scb->occ_batch.occ_qp != sqp)) {
            sm_flush_draw_batch(scb);
        }
        scb->active_occ_qp = sqp;
        scb->active_occ_idx = query;
    } else if (sqp->orig_type == VK_QUERY_TYPE_PIPELINE_STATISTICS && sqp->occ_buf && query < sqp->query_count) {
        sm_flush_draw_batch(scb);
        scb->active_pstats_qp = sqp;
        scb->active_pstats_idx = query;
    } else if (sqp->orig_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT && sqp->occ_buf && query < sqp->query_count) {
        sm_flush_draw_batch(scb);
        scb->active_pgen_qp = sqp;
        scb->active_pgen_idx = query;
        scb->active_pgen_stream = 0u;
    } else if (sqp->orig_type == VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT && sqp->occ_buf && query < sqp->query_count) {
        sm_flush_draw_batch(scb);
        scb->active_mesh_pgen_qp = sqp;
        scb->active_mesh_pgen_idx = query;
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdEndQuery(VkCommandBuffer cb, VkQueryPool qp, uint32_t query) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::END_Q; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = query;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (!qp) return;
    auto* sqp = from_h<SmQueryPool>(qp);
    if (scb->active_occ_qp == sqp) {
        if (!scb->occ_batch.active) sm_flush_draw_batch(scb);
        scb->active_occ_qp = nullptr;
        scb->active_occ_idx = 0;
    } else if (scb->active_pstats_qp == sqp) {
        sm_flush_draw_batch(scb);
        scb->active_pstats_qp = nullptr;
        scb->active_pstats_idx = 0;
    } else if (scb->active_pgen_qp == sqp) {
        sm_flush_draw_batch(scb);
        scb->active_pgen_qp = nullptr;
        scb->active_pgen_idx = 0;
        scb->active_pgen_stream = 0;
    } else if (scb->active_mesh_pgen_qp == sqp) {
        sm_flush_draw_batch(scb);
        scb->active_mesh_pgen_qp = nullptr;
        scb->active_mesh_pgen_idx = 0;
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdWriteTimestamp(VkCommandBuffer cb, VkPipelineStageFlagBits stage, VkQueryPool qp, uint32_t query) {
    if (!qp) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    static const bool kStrictTsFlush = sm_config().strict_ts_flush;
    if (kStrictTsFlush) {
        if (scb->rp_buckets_deferred) sm_flush_draw_batch(scb);
        if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 0u);
    }
    auto* sqp = from_h<SmQueryPool>(qp);
    if (!sqp->real_qp) return;
    auto fn = scb->dev->fn.CmdWriteTimestamp;
    if (fn) fn(scb->real_cb, sanitize_ts_stage(stage), sqp->real_qp, query);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdWriteTimestamp2(VkCommandBuffer cb, VkPipelineStageFlags2 stage, VkQueryPool qp, uint32_t query) {
    if (!qp) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    static const bool kStrictTsFlush2 = sm_config().strict_ts_flush;
    if (kStrictTsFlush2) {
        if (scb->rp_buckets_deferred) sm_flush_draw_batch(scb);
        if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 0u);
    }
    auto* sqp = from_h<SmQueryPool>(qp);
    if (!sqp->real_qp) return;
    auto fn2 = scb->dev->fn.CmdWriteTimestamp2;
    if (fn2) {
        fn2(scb->real_cb, sanitize_ts_stage2(stage), sqp->real_qp, query);
    } else {
        auto fn = scb->dev->fn.CmdWriteTimestamp;
        if (fn) fn(scb->real_cb, sanitize_ts_stage((VkPipelineStageFlagBits)(stage & 0xFFFFFFFFu)), sqp->real_qp, query);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyQueryPoolResults(
        VkCommandBuffer cb, VkQueryPool qp, uint32_t firstQuery, uint32_t queryCount,
        VkBuffer dstBuffer, VkDeviceSize dstOffset, VkDeviceSize stride, VkQueryResultFlags flags) {
    if (!qp || !dstBuffer || queryCount == 0) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->rp_buckets_deferred) sm_flush_draw_batch(scb);
    sm_flush_deferred_bar_for_xfer(scb);
    auto* sqp = from_h<SmQueryPool>(qp);
    auto* dst = from_h<SmBuffer>(dstBuffer);
    if (!dst || !dst->real_buf) return;
    sm_wave_flush_if_buf_write(scb, dst->real_buf);
    sm_bump_idx_cache_gen(scb->dev, dst);
    if (sqp->orig_type == VK_QUERY_TYPE_TIMESTAMP && sqp->real_qp) {
        auto fn = (PFN_vkCmdCopyQueryPoolResults)scb->dev->pd->inst->fn.GetDeviceProcAddr(scb->dev->real_dev, "vkCmdCopyQueryPoolResults");
        if (fn) {
            fn(scb->real_cb, sqp->real_qp, firstQuery, queryCount, dst->real_buf, dstOffset, stride, flags);
            return;
        }
    }
    bool is64 = (flags & VK_QUERY_RESULT_64_BIT) != 0;
    bool with_avail = (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
    VkDeviceSize elem = is64 ? 8 : 4;
    VkDeviceSize st = stride ? stride : (with_avail ? elem * 2 : elem);
    if (sqp->orig_type == VK_QUERY_TYPE_OCCLUSION && sqp->occ_buf && firstQuery < sqp->query_count) {
        sm_flush_draw_batch(scb);
        emit_compute_barrier(scb);
        uint32_t n = std::min(queryCount, sqp->query_count - firstQuery);
        if (!is64 && !with_avail && st == 4u) {
            VkBufferCopy bc{(VkDeviceSize)firstQuery * 4u, dstOffset, (VkDeviceSize)n * 4u};
            scb->dev->fn.CmdCopyBuffer(scb->real_cb, sqp->occ_buf, dst->real_buf, 1, &bc);
            sm_cb_mark_xfer(scb);
        } else {
            VkDeviceSize total = (VkDeviceSize)n * st;
            if ((dstOffset % 4) == 0 && total >= 4) {
                scb->dev->fn.CmdFillBuffer(scb->real_cb, dst->real_buf, dstOffset, (total + 3) & ~3ULL, 0u);
                sm_cb_mark_xfer(scb);
            }
            emit_compute_barrier(scb);
            std::vector<VkBufferCopy> bcs(n);
            for (uint32_t i = 0; i < n; ++i)
                bcs[i] = {(VkDeviceSize)(firstQuery + i) * 4u, dstOffset + (VkDeviceSize)i * st, 4u};
            scb->dev->fn.CmdCopyBuffer(scb->real_cb, sqp->occ_buf, dst->real_buf, n, bcs.data());
            if (with_avail) {
                uint64_t one64 = 1ULL; uint32_t one32 = 1u;
                for (uint32_t i = 0; i < n; ++i)
                    scb->dev->fn.CmdUpdateBuffer(scb->real_cb, dst->real_buf, dstOffset + (VkDeviceSize)i * st + elem, elem, is64 ? (const void*)&one64 : (const void*)&one32);
            }
            sm_cb_mark_xfer(scb);
        }
        emit_compute_barrier(scb);
        return;
    }
    if ((sqp->orig_type == VK_QUERY_TYPE_PIPELINE_STATISTICS || sqp->orig_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT ||
         sm_is_u64_single_query(sqp->orig_type)) &&
        sqp->occ_bda != 0ULL && dst->bda_addr != 0ULL && scb->dev->rast.qadd_pipe && firstQuery < sqp->query_count) {
        sm_flush_draw_batch(scb);
        emit_compute_barrier(scb);
        uint32_t n = std::min(queryCount, sqp->query_count - firstQuery);
        bool is_ps = (sqp->orig_type == VK_QUERY_TYPE_PIPELINE_STATISTICS);
        uint32_t stat_mask = is_ps ? sqp->pstats_flags : 1u;
        uint32_t nvals = (uint32_t)__builtin_popcount(stat_mask);
        VkDeviceSize q_st = stride ? stride : (VkDeviceSize)(nvals + (with_avail ? 1u : 0u)) * elem;
        uint64_t dst_va = dst->bda_addr + dstOffset;
        struct { uint64_t bda; uint32_t base_slot; uint32_t mask; uint32_t vals[16]; } qpc{};
        qpc.bda = sqp->occ_bda;
        qpc.base_slot = 0u;
        qpc.mask = 0x80000000u; // COPY mode
        qpc.vals[0] = (uint32_t)(dst_va & 0xFFFFFFFFULL);
        qpc.vals[1] = (uint32_t)(dst_va >> 32);
        qpc.vals[2] = firstQuery;
        qpc.vals[3] = n;
        qpc.vals[4] = is_ps ? 16u : ((sqp->orig_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT) ? 4u : 1u);
        qpc.vals[5] = (uint32_t)q_st;
        qpc.vals[6] = stat_mask;
        qpc.vals[7] = (is64 ? 1u : 0u) | (with_avail ? 2u : 0u);
        scb->dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, scb->dev->rast.qadd_pipe);
        scb->dev->fn.CmdPushConstants(scb->real_cb, scb->dev->rast.qadd_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qpc), &qpc);
        scb->dev->fn.CmdDispatch(scb->real_cb, n, 1, 1);
        scb->comp_state_dirty = true;
        sm_cb_mark_comp(scb);
        emit_compute_barrier(scb);
        return;
    }
    VkDeviceSize total = (VkDeviceSize)queryCount * st;
    if (total > 0 && total <= 65536 && (dstOffset % 4) == 0 && (total % 4) == 0) {
        std::vector<uint8_t> tmp((size_t)total, 0);
        for (uint32_t i = 0; i < queryCount; ++i) {
            size_t off = (size_t)i * (size_t)st;
            if (with_avail && off + elem * 2 <= tmp.size()) {
                if (is64) { uint64_t av = 1; memcpy(tmp.data() + off + 8, &av, 8); }
                else      { uint32_t av = 1; memcpy(tmp.data() + off + 4, &av, 4); }
            }
        }
        scb->dev->fn.CmdUpdateBuffer(scb->real_cb, dst->real_buf, dstOffset, total, tmp.data());
        sm_cb_mark_xfer(scb);
    } else if (total >= 4 && (dstOffset % 4) == 0) {
        scb->dev->fn.CmdFillBuffer(scb->real_cb, dst->real_buf, dstOffset, (total + 3) & ~3ULL, 0u);
        sm_cb_mark_xfer(scb);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyBuffer2(VkCommandBuffer cb, const VkCopyBufferInfo2* ci) {
    std::vector<VkBufferCopy> r(ci->regionCount);
    for (uint32_t i = 0; i < ci->regionCount; ++i) r[i] = {ci->pRegions[i].srcOffset, ci->pRegions[i].dstOffset, ci->pRegions[i].size};
    sm_CmdCopyBuffer(cb, ci->srcBuffer, ci->dstBuffer, ci->regionCount, r.data());
}
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyImage2(VkCommandBuffer cb, const VkCopyImageInfo2* ci) {
    std::vector<VkImageCopy> r(ci->regionCount);
    for (uint32_t i = 0; i < ci->regionCount; ++i)
        r[i] = {ci->pRegions[i].srcSubresource, ci->pRegions[i].srcOffset, ci->pRegions[i].dstSubresource, ci->pRegions[i].dstOffset, ci->pRegions[i].extent};
    sm_CmdCopyImage(cb, ci->srcImage, ci->srcImageLayout, ci->dstImage, ci->dstImageLayout, ci->regionCount, r.data());
}
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyBufferToImage2(VkCommandBuffer cb, const VkCopyBufferToImageInfo2* ci) {
    std::vector<VkBufferImageCopy> r(ci->regionCount);
    for (uint32_t i = 0; i < ci->regionCount; ++i)
        r[i] = {ci->pRegions[i].bufferOffset, ci->pRegions[i].bufferRowLength, ci->pRegions[i].bufferImageHeight,
                ci->pRegions[i].imageSubresource, ci->pRegions[i].imageOffset, ci->pRegions[i].imageExtent};
    sm_CmdCopyBufferToImage(cb, ci->srcBuffer, ci->dstImage, ci->dstImageLayout, ci->regionCount, r.data());
}
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyImageToBuffer2(VkCommandBuffer cb, const VkCopyImageToBufferInfo2* ci) {
    std::vector<VkBufferImageCopy> r(ci->regionCount);
    for (uint32_t i = 0; i < ci->regionCount; ++i)
        r[i] = {ci->pRegions[i].bufferOffset, ci->pRegions[i].bufferRowLength, ci->pRegions[i].bufferImageHeight,
                ci->pRegions[i].imageSubresource, ci->pRegions[i].imageOffset, ci->pRegions[i].imageExtent};
    sm_CmdCopyImageToBuffer(cb, ci->srcImage, ci->srcImageLayout, ci->dstBuffer, ci->regionCount, r.data());
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBlitImage2(VkCommandBuffer cb, const VkBlitImageInfo2* ci) {
    std::vector<VkImageBlit> r(ci->regionCount);
    for (uint32_t i = 0; i < ci->regionCount; ++i) {
        r[i].srcSubresource = ci->pRegions[i].srcSubresource;
        r[i].srcOffsets[0] = ci->pRegions[i].srcOffsets[0]; r[i].srcOffsets[1] = ci->pRegions[i].srcOffsets[1];
        r[i].dstSubresource = ci->pRegions[i].dstSubresource;
        r[i].dstOffsets[0] = ci->pRegions[i].dstOffsets[0]; r[i].dstOffsets[1] = ci->pRegions[i].dstOffsets[1];
    }
    sm_CmdBlitImage(cb, ci->srcImage, ci->srcImageLayout, ci->dstImage, ci->dstImageLayout, ci->regionCount, r.data(), ci->filter);
}
static void sm_resolve_msaa4_buf(SmCommandBuffer* scb, SmImage* si, SmImage* di,
                                 uint32_t smip, uint32_t dmip,
                                 int32_t sx0, int32_t sy0, int32_t sx1, int32_t sy1,
                                 int32_t dx0, int32_t dy0, int32_t dx1, int32_t dy1) {
    auto* dev = scb->dev;
    if (!si || !di || !si->attach_buf || !di->attach_buf) return;
    int dw = std::abs(dx1 - dx0), dh = std::abs(dy1 - dy0);
    if (dw <= 0 || dh <= 0) return;
    uint32_t sw_mip = std::max(1u, si->extent.width >> smip);
    uint32_t sh_mip = std::max(1u, si->extent.height >> smip);
    uint32_t dw_mip = std::max(1u, di->extent.width >> dmip);
    uint32_t dh_mip = std::max(1u, di->extent.height >> dmip);
    uint32_t si_st = (si->linear_aliased && smip == 0u) ? si->row_stride_px : sw_mip;
    uint32_t di_st = (di->linear_aliased && dmip == 0u) ? di->row_stride_px : dw_mip;
    uint32_t src_fc = si->is_depth ? 6u : sm_format_code(si->format);
    uint32_t dst_fc = di->is_depth ? 6u : sm_format_code(di->format);
    uint32_t bslot = 0;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        bslot = dev->rast.blit_cursor % SmRasterEngine::MAX_AUX_SLOTS;
        dev->rast.blit_cursor++;
        VkDescriptorBufferInfo bi[2] = { {si->attach_buf, 0, VK_WHOLE_SIZE}, {di->attach_buf, 0, VK_WHOLE_SIZE} };
        VkWriteDescriptorSet ws[2] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.blit_ds[bslot], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[0]},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.blit_ds[bslot], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[1]},
        };
        dev->fn.UpdateDescriptorSets(dev->real_dev, 2, ws, 0, nullptr);
    }
    auto is_int_fmt = [](VkFormat f) noexcept {
        switch (f) {
            case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT:
            case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
            case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT:
            case VK_FORMAT_B8G8R8A8_UINT: case VK_FORMAT_B8G8R8A8_SINT:
            case VK_FORMAT_A2B10G10R10_UINT_PACK32: case VK_FORMAT_A2R10G10B10_UINT_PACK32:
            case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT:
            case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT:
            case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_SINT:
            case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT:
            case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT:
            case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT:
                return true;
            default: return false;
        }
    };
    const bool int_resolve = is_int_fmt(si->format) || is_int_fmt(di->format);
    uint32_t resolve_filter = int_resolve ? 5u : ((si->samples == VK_SAMPLE_COUNT_2_BIT) ? 4u : 1u);
    if (int_resolve) {
        src_fc = sm_format_bpp(si->format);
        dst_fc = sm_format_bpp(di->format);
    }
    struct {
        uint32_t sw, sh, dw, dh;
        int32_t sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1;
        uint32_t sfc, dfc, lin, pad;
        uint32_t sstride, dstride;
    } pc = { sw_mip, sh_mip, dw_mip, dh_mip, sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1,
             src_fc, dst_fc, resolve_filter, 0u, si_st, di_st };
    emit_compute_barrier(scb);
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.blit_pipe);
    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.blit_pl, 0, 1, &dev->rast.blit_ds[bslot], 0, nullptr);
    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.blit_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    dev->fn.CmdDispatch(scb->real_cb, ((uint32_t)dw + 15u) / 16u, ((uint32_t)dh + 15u) / 16u, 1u);
    sm_cb_mark_comp(scb);
    scb->comp_state_dirty = true;
    emit_compute_barrier(scb);
}

VKAPI_ATTR void VKAPI_CALL sm_CmdResolveImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t n, const VkImageResolve* r) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        if (n > 0 && r) {
            SmSecCmd c{}; c.type = SmSecCmd::RESOLVE_IMG;
            c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d;
            c.u[0] = (uint32_t)sl; c.u[1] = (uint32_t)dl; c.u[2] = n;
            c.blob.resize(n * sizeof(VkImageResolve));
            memcpy(c.blob.data(), r, n * sizeof(VkImageResolve));
            scb->sec_cmds.push_back(std::move(c));
        }
        return;
    }
    sm_flush_draw_batch(scb);
    sm_flush_deferred_bar_for_xfer(scb);
    auto* si = from_h<SmImage>(s);
    auto* di = from_h<SmImage>(d);
    if (!si || !di) return;
    sm_wave_flush_if_img(scb, si);
    sm_wave_flush_if_img(scb, di);
    if (si->msaa_scale == 2u && di->msaa_scale == 1u && n > 0 && r) {
        sm_flush_pending_syncs(scb);
        sm_cancel_pending_sync(scb, di, true, false);
        sm_ensure_image_attach_buf(scb->dev, si);
        sm_ensure_image_attach_buf(scb->dev, di);
        if (si->attach_buf && di->attach_buf) {
            for (uint32_t ri = 0; ri < n; ++ri) {
                uint32_t smip = r[ri].srcSubresource.mipLevel;
                uint32_t dmip = r[ri].dstSubresource.mipLevel;
                uint32_t slay = r[ri].srcSubresource.baseArrayLayer;
                uint32_t dlay = r[ri].dstSubresource.baseArrayLayer;
                if (!si->is_swapchain && !si->linear_aliased && si->real_img && !si->attach_dirty) {
                    sm_sync_image_to_attach(scb, si, sl, smip, slay);
                }
                int32_t sx0 = r[ri].srcOffset.x * 2, sy0 = r[ri].srcOffset.y * 2;
                int32_t sx1 = sx0 + (int32_t)r[ri].extent.width * 2, sy1 = sy0 + (int32_t)r[ri].extent.height * 2;
                int32_t dx0 = r[ri].dstOffset.x, dy0 = r[ri].dstOffset.y;
                int32_t dx1 = dx0 + (int32_t)r[ri].extent.width, dy1 = dy0 + (int32_t)r[ri].extent.height;
                sm_resolve_msaa4_buf(scb, si, di, smip, dmip, sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1);
                di->attach_dirty = true;
                di->attach_mip = (int32_t)dmip;
                di->attach_layer = (int32_t)dlay;
                di->real_img_dirty_external = false;
                sm_sync_attach_to_image(scb, di, dl, dmip, dlay);
            }
            return;
        }
    }
    if (si->attach_buf) {
        sm_ensure_image_attach_buf(scb->dev, di);
        uint32_t si_st = si->linear_aliased ? si->row_stride_px : si->extent.width;
        uint32_t di_st = di->linear_aliased ? di->row_stride_px : di->extent.width;
        uint32_t bpp = si->is_depth ? 4u : sm_format_bpp(si->format);
        VkDeviceSize sz = si->linear_aliased ? (si->row_pitch_bytes * si->extent.height)
                                             : ((VkDeviceSize)std::min(si->extent.width, di->extent.width) * std::min(si->extent.height, di->extent.height) * bpp);
        if (sz > 0 && si_st == di_st && si->format == di->format && si->extent.width == di->extent.width && si->extent.height == di->extent.height) {
            emit_compute_barrier(scb);
            VkBufferCopy bc{0, 0, sz};
            scb->dev->fn.CmdCopyBuffer(scb->real_cb, si->attach_buf, di->attach_buf, 1, &bc);
            sm_cb_mark_xfer(scb);
            sm_sync_attach_to_image(scb, di, dl);
            return;
        }
    }
    if (si->real_img && di->real_img && n > 0 && r) {
        sm_ensure_always_general_inited(scb, si);
        sm_ensure_always_general_inited(scb, di);
        VkImageCopy ic{r[0].srcSubresource, r[0].srcOffset, r[0].dstSubresource, r[0].dstOffset, r[0].extent};
        scb->dev->fn.CmdCopyImage(scb->real_cb, si->real_img, sm_img_always_general(si) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(sl),
                                  di->real_img, sm_img_always_general(di) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(dl), 1, &ic);
        sm_cb_mark_xfer(scb);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdResolveImage2(VkCommandBuffer cb, const VkResolveImageInfo2* ci) {
    if (!ci || ci->regionCount == 0) return;
    std::vector<VkImageResolve> r(ci->regionCount);
    for (uint32_t i = 0; i < ci->regionCount; ++i)
        r[i] = {ci->pRegions[i].srcSubresource, ci->pRegions[i].srcOffset, ci->pRegions[i].dstSubresource, ci->pRegions[i].dstOffset, ci->pRegions[i].extent};
    sm_CmdResolveImage(cb, ci->srcImage, ci->srcImageLayout, ci->dstImage, ci->dstImageLayout, ci->regionCount, r.data());
}
VKAPI_ATTR void VKAPI_CALL sm_CmdClearAttachments(VkCommandBuffer cb, uint32_t attachmentCount, const VkClearAttachment* pAttachments, uint32_t rectCount, const VkClearRect* pRects) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!pAttachments || attachmentCount == 0 || !pRects || rectCount == 0) return;
    if (scb->is_secondary) {
        SmSecCmd c{};
        c.type = SmSecCmd::CLEAR_ATT;
        c.u[0] = attachmentCount;
        c.u[1] = rectCount;
        size_t a_bytes = attachmentCount * sizeof(VkClearAttachment);
        size_t r_bytes = rectCount * sizeof(VkClearRect);
        c.blob.resize(a_bytes + r_bytes);
        memcpy(c.blob.data(), pAttachments, a_bytes);
        memcpy(c.blob.data() + a_bytes, pRects, r_bytes);
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    sm_flush_layered_stack(scb);
    sm_flush_draw_batch(scb);
    if (scb->in_dyn_rendering) {
        sm_flush_deferred_i2a(scb);
        for (uint32_t i = 0; i < scb->dyn_col_count && i < SM_MAX_MRT; ++i)
            scb->col_attach_authoritative[i] = true;
    }
    SmImage* col_imgs[SM_MAX_MRT] = {nullptr};
    SmImage* dep_img = nullptr;
    uint32_t W = 0, H = 0;
    if (scb->in_dyn_rendering) {
        for (uint32_t i = 0; i < scb->dyn_col_count && i < SM_MAX_MRT; ++i) col_imgs[i] = scb->dyn_col_imgs[i];
        dep_img = scb->dyn_dep_img; W = scb->dyn_w; H = scb->dyn_h;
    } else if (scb->cur_rp && scb->cur_fb) {
        W = scb->cur_fb->width; H = scb->cur_fb->height;
        const SmSubpassDesc* spd = (scb->cur_subpass < scb->cur_rp->subpasses.size()) ? &scb->cur_rp->subpasses[scb->cur_subpass] : nullptr;
        uint32_t nc = spd ? spd->color_attach_count : scb->cur_rp->color_attach_count;
        for (uint32_t i = 0; i < nc && i < SM_MAX_MRT; ++i) {
            int idx = spd ? spd->color_attach_idxs[i] : scb->cur_rp->color_attach_idxs[i];
            if (idx >= 0 && idx < (int)scb->cur_fb->attachments.size()) col_imgs[i] = scb->cur_fb->attachments[idx]->image;
        }
        int didx = spd ? spd->depth_attach_idx : scb->cur_rp->depth_attach_idx;
        if (didx >= 0 && didx < (int)scb->cur_fb->attachments.size())
            dep_img = scb->cur_fb->attachments[didx]->image;
    } else return;
    if (W == 0 || H == 0) return;

    uint32_t clear_mask = 0;
    uint32_t clear_words[SM_MAX_MRT][4] = {{0}};
    float clear_depth = 1.0f;
    uint32_t clear_stencil = 0u;
    for (uint32_t i = 0; i < attachmentCount; ++i) {
        const auto& a = pAttachments[i];
        if ((a.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) && a.colorAttachment < SM_MAX_MRT && col_imgs[a.colorAttachment]) {
            clear_mask |= (1u << a.colorAttachment);
            pack_clear_words(a.clearValue.color, col_imgs[a.colorAttachment]->format, clear_words[a.colorAttachment]);
        }
        if ((a.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) && dep_img) {
            clear_mask |= 256u;
            clear_depth = a.clearValue.depthStencil.depth;
        }
        if ((a.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) && dep_img && dep_img->has_stencil) {
            clear_mask |= 1024u;
            clear_stencil = a.clearValue.depthStencil.stencil & 0xFFu;
        }
    }
    if (!clear_mask) return;
    if (rectCount == 0 || !pRects) {
        sm_begin_pass_clear_mrt(scb, col_imgs, dep_img, W, H, clear_mask, clear_words, clear_depth, clear_stencil, nullptr);
        return;
    }
    uint32_t pass_msaa = (dep_img && dep_img->msaa_scale > 1u) ? dep_img->msaa_scale : 1u;
    for (uint32_t c = 0; pass_msaa == 1u && c < SM_MAX_MRT; ++c)
        if (col_imgs[c] && col_imgs[c]->msaa_scale > 1u) pass_msaa = col_imgs[c]->msaa_scale;
    for (uint32_t r = 0; r < rectCount; ++r) {
        int32_t x0 = std::max(0, pRects[r].rect.offset.x * (int32_t)pass_msaa);
        int32_t y0 = std::max(0, pRects[r].rect.offset.y * (int32_t)pass_msaa);
        int32_t x1 = std::min((int32_t)W, (int32_t)std::min<int64_t>((int64_t)W, ((int64_t)pRects[r].rect.offset.x + (int64_t)pRects[r].rect.extent.width) * (int64_t)pass_msaa));
        int32_t y1 = std::min((int32_t)H, (int32_t)std::min<int64_t>((int64_t)H, ((int64_t)pRects[r].rect.offset.y + (int64_t)pRects[r].rect.extent.height) * (int64_t)pass_msaa));
        if (x1 <= x0 || y1 <= y0) continue;
        uint32_t crect[4] = {(uint32_t)x0, (uint32_t)y0, (uint32_t)x1, (uint32_t)y1};
        bool full = (x0 == 0 && y0 == 0 && x1 == (int32_t)W && y1 == (int32_t)H);
        sm_begin_pass_clear_mrt(scb, col_imgs, dep_img, W, H, clear_mask, clear_words, clear_depth, clear_stencil, full ? nullptr : crect);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndirectCount(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off, VkBuffer countBuf, VkDeviceSize countOff, uint32_t maxDrawCount, uint32_t stride) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::DRAW_IND_CNT;
        c.h[0] = (uint64_t)(uintptr_t)buf; c.off[0] = off;
        c.h[1] = (uint64_t)(uintptr_t)countBuf; c.off[1] = countOff;
        c.u[0] = maxDrawCount; c.u[1] = stride;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    auto* sb = from_h<SmBuffer>(buf);
    auto* ctb = from_h<SmBuffer>(countBuf);
    uint32_t st = stride ? stride : sizeof(VkDrawIndirectCommand);
    uint32_t n = std::min(maxDrawCount, 65536u);
    sm_execute_mdi_fast(scb, sb, off, ctb, countOff, n, st, false);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndexedIndirectCount(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off, VkBuffer countBuf, VkDeviceSize countOff, uint32_t maxDrawCount, uint32_t stride) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::DRAW_IDX_IND_CNT;
        c.h[0] = (uint64_t)(uintptr_t)buf; c.off[0] = off;
        c.h[1] = (uint64_t)(uintptr_t)countBuf; c.off[1] = countOff;
        c.u[0] = maxDrawCount; c.u[1] = stride;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    auto* sb = from_h<SmBuffer>(buf);
    auto* ctb = from_h<SmBuffer>(countBuf);
    uint32_t st = stride ? stride : sizeof(VkDrawIndexedIndirectCommand);
    uint32_t n = std::min(maxDrawCount, 65536u);
    sm_execute_mdi_fast(scb, sb, off, ctb, countOff, n, st, true);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetEvent(VkCommandBuffer cb, VkEvent ev, VkPipelineStageFlags stage) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_flush_draw_batch(scb);
    if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 0u);
    sm_flush_pending_syncs(scb);
    if (scb->has_gfx_rp) emit_compute_barrier(scb);
    auto* dev = scb->dev;
    auto fn = (PFN_vkCmdSetEvent)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkCmdSetEvent");
    if (fn) fn(scb->real_cb, ev, sanitize_stage_mask(stage));
}
VKAPI_ATTR void VKAPI_CALL sm_CmdResetEvent(VkCommandBuffer cb, VkEvent ev, VkPipelineStageFlags stage) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->rp_buckets_deferred) sm_flush_draw_batch(scb);
    if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 0u);
    auto* dev = scb->dev;
    auto fn = (PFN_vkCmdResetEvent)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkCmdResetEvent");
    if (fn) fn(scb->real_cb, ev, sanitize_stage_mask(stage));
}
VKAPI_ATTR void VKAPI_CALL sm_CmdWaitEvents(
        VkCommandBuffer cb, uint32_t, const VkEvent*, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS,
        uint32_t mbc, const VkMemoryBarrier* mbs, uint32_t bbc, const VkBufferMemoryBarrier* bbs,
        uint32_t ibc, const VkImageMemoryBarrier* ibs) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_flush_draw_batch(scb);
    if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 0u);
    if (mbc > 0 || bbc > 0 || ibc > 0) {
        sm_CmdPipelineBarrier(cb, srcS, dstS, 0, mbc, mbs, bbc, bbs, ibc, ibs);
    } else {
        sm_flush_pending_syncs(scb);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT};
        scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetEvent2(VkCommandBuffer cb, VkEvent ev, const VkDependencyInfo* di) {
    if (di) sm_CmdPipelineBarrier2(cb, di);
    sm_CmdSetEvent(cb, ev, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdResetEvent2(VkCommandBuffer cb, VkEvent ev, VkPipelineStageFlags2) {
    sm_CmdResetEvent(cb, ev, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdWaitEvents2(VkCommandBuffer cb, uint32_t eventCount, const VkEvent*, const VkDependencyInfo* pDependencyInfos) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_flush_draw_batch(scb);
    if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 0u);
    if (pDependencyInfos && eventCount > 0) {
        for (uint32_t i = 0; i < eventCount; ++i)
            sm_CmdPipelineBarrier2(cb, &pDependencyInfos[i]);
    } else {
        sm_flush_pending_syncs(scb);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT};
        scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBeginQueryIndexedEXT(VkCommandBuffer cb, VkQueryPool qp, uint32_t query, VkQueryControlFlags flags, uint32_t index) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BEGIN_Q_IDX; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = query; c.u[1] = flags; c.u[2] = index;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (!qp) return;
    auto* sqp = from_h<SmQueryPool>(qp);
    if (sqp->orig_type == VK_QUERY_TYPE_OCCLUSION || sqp->orig_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
        sm_CmdBeginQuery(cb, qp, query, flags);
    } else if (sqp->orig_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT && sqp->occ_buf && query < sqp->query_count) {
        sm_flush_draw_batch(scb);
        scb->active_pgen_qp = sqp;
        scb->active_pgen_idx = query;
        scb->active_pgen_stream = index;
    } else if (sqp->orig_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT && sqp->occ_buf && query < sqp->query_count) {
        sm_flush_draw_batch(scb);
        scb->active_xfb_qp = sqp;
        scb->active_xfb_idx = query;
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdEndQueryIndexedEXT(VkCommandBuffer cb, VkQueryPool qp, uint32_t query, uint32_t index) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::END_Q_IDX; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = query; c.u[1] = index;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (!qp) return;
    auto* sqp = from_h<SmQueryPool>(qp);
    if (sqp->orig_type == VK_QUERY_TYPE_OCCLUSION || sqp->orig_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
        sm_CmdEndQuery(cb, qp, query);
    } else if (sqp->orig_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT) {
        sm_flush_draw_batch(scb);
        if (scb->active_pgen_qp == sqp && scb->active_pgen_idx == query) {
            scb->active_pgen_qp = nullptr; scb->active_pgen_idx = 0; scb->active_pgen_stream = 0;
        }
    } else if (sqp->orig_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) {
        sm_flush_draw_batch(scb);
        if (scb->active_xfb_qp == sqp && scb->active_xfb_idx == query) scb->active_xfb_qp = nullptr;
    }
}
VKAPI_ATTR VkResult VKAPI_CALL sm_MergePipelineCaches(VkDevice, VkPipelineCache, uint32_t, const VkPipelineCache*) { return VK_SUCCESS; }
VKAPI_ATTR void VKAPI_CALL sm_GetDeviceMemoryCommitment(VkDevice, VkDeviceMemory, VkDeviceSize* pBytes) { if (pBytes) *pBytes = 0; }
VKAPI_ATTR void VKAPI_CALL sm_GetRenderAreaGranularity(VkDevice, VkRenderPass, VkExtent2D* g) { if (g) *g = {16, 16}; }
VKAPI_ATTR void VKAPI_CALL sm_GetImageSparseMemoryRequirements(VkDevice d, VkImage i, uint32_t* c, VkSparseImageMemoryRequirements* r) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* si = from_h<SmImage>(i);
    auto fn = (PFN_vkGetImageSparseMemoryRequirements)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetImageSparseMemoryRequirements");
    if (fn && si && si->real_img) { fn(dev->real_dev, si->real_img, c, r); return; }
    if (c) *c = 0;
}
VKAPI_ATTR void VKAPI_CALL sm_GetImageSparseMemoryRequirements2(VkDevice d, const VkImageSparseMemoryRequirementsInfo2* info, uint32_t* c, VkSparseImageMemoryRequirements2* r) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetImageSparseMemoryRequirements2)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetImageSparseMemoryRequirements2");
    if (fn && info && info->image) {
        auto* si = from_h<SmImage>(info->image);
        if (si && si->real_img) {
            VkImageSparseMemoryRequirementsInfo2 m = *info;
            m.image = si->real_img;
            fn(dev->real_dev, &m, c, r);
            return;
        }
    }
    if (c) *c = 0;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_QueueBindSparse(VkQueue q, uint32_t bindInfoCount, const VkBindSparseInfo* pBindInfo, VkFence fence) {
    auto* sq = reinterpret_cast<SmQueue*>(q);
    auto* dev = sq->dev;
    if (dev->fn.QueueBindSparse) {
        std::vector<VkBindSparseInfo> mod(bindInfoCount);
        std::vector<std::vector<VkSparseBufferMemoryBindInfo>> bbinds(bindInfoCount);
        std::vector<std::vector<VkSparseImageOpaqueMemoryBindInfo>> obinds(bindInfoCount);
        std::vector<std::vector<VkSparseImageMemoryBindInfo>> ibinds(bindInfoCount);
        for (uint32_t i = 0; i < bindInfoCount; ++i) {
            mod[i] = pBindInfo[i];
            if (pBindInfo[i].bufferBindCount > 0 && pBindInfo[i].pBufferBinds) {
                bbinds[i].assign(pBindInfo[i].pBufferBinds, pBindInfo[i].pBufferBinds + pBindInfo[i].bufferBindCount);
                for (auto& b : bbinds[i]) {
                    if (b.buffer) {
                        auto* sb = from_h<SmBuffer>(b.buffer);
                        if (sb->bda_addr == 0 && dev->has_bda && (sb->usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)) {
                            VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, sb->real_buf};
                            sb->bda_addr = dev->fn.GetBufferDeviceAddress(dev->real_dev, &ai);
                            if (__builtin_expect(g_sm_dev_fault_en, 0)) sm_fault_bda_track(dev, sb->real_buf, sb->bda_addr, sb->size, "SparseBuf");
                        }
                        b.buffer = sb->real_buf;
                    }
                }
                mod[i].pBufferBinds = bbinds[i].data();
            }
            if (pBindInfo[i].imageOpaqueBindCount > 0 && pBindInfo[i].pImageOpaqueBinds) {
                obinds[i].assign(pBindInfo[i].pImageOpaqueBinds, pBindInfo[i].pImageOpaqueBinds + pBindInfo[i].imageOpaqueBindCount);
                for (auto& o : obinds[i]) { if (o.image) o.image = from_h<SmImage>(o.image)->real_img; }
                mod[i].pImageOpaqueBinds = obinds[i].data();
            }
            if (pBindInfo[i].imageBindCount > 0 && pBindInfo[i].pImageBinds) {
                ibinds[i].assign(pBindInfo[i].pImageBinds, pBindInfo[i].pImageBinds + pBindInfo[i].imageBindCount);
                for (auto& im : ibinds[i]) { if (im.image) im.image = from_h<SmImage>(im.image)->real_img; }
                mod[i].pImageBinds = ibinds[i].data();
            }
        }
        std::lock_guard<std::mutex> qlk(sq->mtx);
        VkResult sr = dev->fn.QueueBindSparse(sq->real_q, bindInfoCount, bindInfoCount ? mod.data() : nullptr, fence);
        if (sr == VK_ERROR_DEVICE_LOST) sm_dump_device_fault(dev, sq, "QueueBindSparse", sr);
        if (sr == VK_SUCCESS && __builtin_expect(g_sm_calllog_enabled, 0) && bindInfoCount > 0 && pBindInfo)
            sm_calllog_on_bind_sparse(bindInfoCount, pBindInfo);
        return sr;
    }
    if (fence != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> qlk(sq->mtx);
        dev->fn.QueueSubmit(sq->real_q, 0, nullptr, fence);
    }
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_SetDebugUtilsObjectNameEXT(VkDevice, const VkDebugUtilsObjectNameInfoEXT*) { return VK_SUCCESS; }
VKAPI_ATTR VkResult VKAPI_CALL sm_SetDebugUtilsObjectTagEXT(VkDevice, const VkDebugUtilsObjectTagInfoEXT*) { return VK_SUCCESS; }
VKAPI_ATTR void VKAPI_CALL sm_CmdBeginDebugUtilsLabelEXT(VkCommandBuffer, const VkDebugUtilsLabelEXT*) {}
VKAPI_ATTR void VKAPI_CALL sm_CmdEndDebugUtilsLabelEXT(VkCommandBuffer) {}
VKAPI_ATTR void VKAPI_CALL sm_CmdInsertDebugUtilsLabelEXT(VkCommandBuffer, const VkDebugUtilsLabelEXT*) {}
VKAPI_ATTR void VKAPI_CALL sm_QueueBeginDebugUtilsLabelEXT(VkQueue, const VkDebugUtilsLabelEXT*) {}
VKAPI_ATTR void VKAPI_CALL sm_QueueEndDebugUtilsLabelEXT(VkQueue) {}
VKAPI_ATTR void VKAPI_CALL sm_QueueInsertDebugUtilsLabelEXT(VkQueue, const VkDebugUtilsLabelEXT*) {}
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateDebugUtilsMessengerEXT(VkInstance, const VkDebugUtilsMessengerCreateInfoEXT*, const VkAllocationCallbacks*, VkDebugUtilsMessengerEXT* m) {
    if (m) *m = (VkDebugUtilsMessengerEXT)(uintptr_t)0xDEADBEEF;
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyDebugUtilsMessengerEXT(VkInstance, VkDebugUtilsMessengerEXT, const VkAllocationCallbacks*) {}
VKAPI_ATTR void VKAPI_CALL sm_SubmitDebugUtilsMessageEXT(VkInstance, VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT*) {}

VKAPI_ATTR void VKAPI_CALL sm_CmdExecuteCommands(VkCommandBuffer cb, uint32_t count, const VkCommandBuffer* pSecondary) {
    auto* primary = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!primary || !pSecondary || count == 0) return;
    if (primary->is_secondary) {
        // VK_EXT_nested_command_buffer: record child secondary command buffer handles for recursive replay!
        SmSecCmd c{}; c.type = SmSecCmd::EXEC_CMDS; c.u[0] = count;
        c.blob.resize((size_t)count * sizeof(VkCommandBuffer));
        memcpy(c.blob.data(), pSecondary, (size_t)count * sizeof(VkCommandBuffer));
        primary->sec_cmds.push_back(std::move(c));
        return;
    }
    sm_flush_layered_stack(primary);
    if (primary->rp_buckets_deferred) sm_flush_draw_batch(primary);
    primary->fast_ind.valid = false;
    if (!primary->wave_rt_jobs.empty()) sm_wave_flush_all(primary, 0u);
    for (uint32_t i = 0; i < count; ++i) {
        auto* sec = reinterpret_cast<SmCommandBuffer*>(pSecondary[i]);
        if (sec && sec->is_secondary) sm_replay_secondary_cb(primary, sec, 0u);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_GetDeviceBufferMemoryRequirements(VkDevice d, const VkDeviceBufferMemoryRequirements* info, VkMemoryRequirements2* mr) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetDeviceBufferMemoryRequirements)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetDeviceBufferMemoryRequirements");
    VkBufferCreateInfo bci = *info->pCreateInfo;
    bool has_usage2 = false;
    VkExternalMemoryBufferCreateInfo ext_mem_copy{};
    bool has_ext_mem = false;
    VkBufferOpaqueCaptureAddressCreateInfo oca_copy{};
    bool has_oca = false;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(bci.pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR) {
            bci.usage |= (VkBufferUsageFlags)reinterpret_cast<const VkBufferUsageFlags2CreateInfoKHR*>(n)->usage;
            has_usage2 = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO) {
            ext_mem_copy = *reinterpret_cast<const VkExternalMemoryBufferCreateInfo*>(n);
            ext_mem_copy.pNext = nullptr;
            has_ext_mem = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO) {
            oca_copy = *reinterpret_cast<const VkBufferOpaqueCaptureAddressCreateInfo*>(n);
            oca_copy.pNext = nullptr;
            has_oca = true;
        }
    }
    if (has_usage2) {
        const void* rebuilt = nullptr;
        if (has_oca)     { oca_copy.pNext = rebuilt;     rebuilt = &oca_copy; }
        if (has_ext_mem) { ext_mem_copy.pNext = rebuilt; rebuilt = &ext_mem_copy; }
        bci.pNext = rebuilt;
    }
    bci.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE; bci.queueFamilyIndexCount = 0; bci.pQueueFamilyIndices = nullptr;
    VkDeviceBufferMemoryRequirements m = *info; m.pCreateInfo = &bci;
    if (fn) fn(dev->real_dev, &m, mr);
}
VKAPI_ATTR void VKAPI_CALL sm_GetDeviceImageMemoryRequirements(VkDevice d, const VkDeviceImageMemoryRequirements* info, VkMemoryRequirements2* mr) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetDeviceImageMemoryRequirements)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetDeviceImageMemoryRequirements");
    VkImageCreateInfo ici = *info->pCreateInfo;
    ici.usage = (ici.usage & ~(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                               VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                               VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR))
              | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (info->pCreateInfo->usage & (VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR))
        ici.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    if (is_depth_format(ici.format)) { ici.format = VK_FORMAT_R32_SFLOAT; ici.flags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT; ici.pNext = nullptr; ici.usage |= VK_IMAGE_USAGE_SAMPLED_BIT; }
    else if (ici.format == SM_VK_FORMAT_A8_UNORM && !sm_pd_supports_native_a8(dev->pd)) { ici.format = VK_FORMAT_R8_UNORM; ici.flags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT; ici.pNext = nullptr; }
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE; ici.queueFamilyIndexCount = 0; ici.pQueueFamilyIndices = nullptr;
    bool alias = dev->pd->profile.enable_linear_aliasing && sm_can_linear_alias(dev, info->pCreateInfo);
    if (alias) {
        ici.tiling = VK_IMAGE_TILING_LINEAR;
        ici.flags |= VK_IMAGE_CREATE_ALIAS_BIT;
        if (ici.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) ici.flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    }
    VkDeviceImageMemoryRequirements m = *info; m.pCreateInfo = &ici;
    if (fn && mr) {
        mr->memoryRequirements = {};
        VkImageCreateInfo qci = *info->pCreateInfo;
        qci.usage &= ~VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
        if (info->pCreateInfo->usage & VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR)
            qci.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        qci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        qci.queueFamilyIndexCount = 0; qci.pQueueFamilyIndices = nullptr;
        VkDeviceImageMemoryRequirements qm = *info; qm.pCreateInfo = &qci;
        VkMemoryDedicatedRequirements qdr{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS, nullptr, VK_FALSE, VK_FALSE};
        VkMemoryRequirements2 qmr{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &qdr, {}};
        fn(dev->real_dev, &qm, &qmr);
        fn(dev->real_dev, &m, mr);
        if (mr->memoryRequirements.size == 0 && qmr.memoryRequirements.size > 0) {
            mr->memoryRequirements = qmr.memoryRequirements;
        }
        if (alias) {
            uint32_t bpp = sm_format_bpp(info->pCreateInfo->format);
            VkDeviceSize bsz = std::max<VkDeviceSize>(256, std::max(mr->memoryRequirements.size,
                (VkDeviceSize)info->pCreateInfo->extent.width * info->pCreateInfo->extent.height * bpp));
            auto bfn = (PFN_vkGetDeviceBufferMemoryRequirements)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetDeviceBufferMemoryRequirements");
            if (bfn) {
                VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bsz,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_SHARING_MODE_EXCLUSIVE};
                VkDeviceBufferMemoryRequirements bmri{VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS, nullptr, &bci};
                VkMemoryRequirements2 bmr{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
                bfn(dev->real_dev, &bmri, &bmr);
                if (bmr.memoryRequirements.size > mr->memoryRequirements.size) mr->memoryRequirements.size = bmr.memoryRequirements.size;
                if (bmr.memoryRequirements.alignment > mr->memoryRequirements.alignment) mr->memoryRequirements.alignment = bmr.memoryRequirements.alignment;
                if (mr->memoryRequirements.memoryTypeBits & bmr.memoryRequirements.memoryTypeBits)
                    mr->memoryRequirements.memoryTypeBits &= bmr.memoryRequirements.memoryTypeBits;
            }
        }
        if (qmr.memoryRequirements.size > 0) {
            for (auto* n = reinterpret_cast<VkBaseOutStructure*>(mr->pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
                    auto* dr = reinterpret_cast<VkMemoryDedicatedRequirements*>(n);
                    dr->prefersDedicatedAllocation = qdr.prefersDedicatedAllocation;
                    dr->requiresDedicatedAllocation = qdr.requiresDedicatedAllocation;
                }
            }
        }
    }
}

void emit_compute_barrier(SmCommandBuffer* scb) {
    const bool x_dirty = scb->cb_xfer_for_comp || scb->cb_xfer_for_xfer;
    if (!scb->cb_comp_for_comp && !scb->cb_comp_for_xfer && !x_dirty) return;
    VkPipelineStageFlags src_s =
        ((scb->cb_comp_for_comp || scb->cb_comp_for_xfer) ? (VkPipelineStageFlags)VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : (VkPipelineStageFlags)0u) |
        (x_dirty ? (VkPipelineStageFlags)VK_PIPELINE_STAGE_TRANSFER_BIT : (VkPipelineStageFlags)0u);
    VkAccessFlags src_a =
        ((scb->cb_comp_for_comp || scb->cb_comp_for_xfer) ? (VkAccessFlags)VK_ACCESS_SHADER_WRITE_BIT : (VkAccessFlags)0u) |
        (x_dirty ? (VkAccessFlags)VK_ACCESS_TRANSFER_WRITE_BIT : (VkAccessFlags)0u);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       src_a,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
        src_s,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
    scb->cb_comp_for_comp = false;
    scb->cb_comp_for_xfer = false;
    sm_cb_clear_xfer(scb);
    sm_cb_clear_comp_img_track(scb);
    scb->cb_deferred_bar_dst &= ~VK_PIPELINE_STAGE_TRANSFER_BIT;
}
void emit_xfer_to_compute_barrier(SmCommandBuffer* scb, bool include_indirect) {
    // Opt 28.1 + Wave 3I: Pure [COMPUTE|]TRANSFER -> COMPUTE[|INDIRECT] barrier!
    const bool need_ind = include_indirect && scb->cb_xfer_for_ind;
    if (!scb->cb_xfer_for_comp && !scb->cb_xfer_dirty && !need_ind) return;
    const bool inc_c = scb->cb_comp_for_comp;
    VkPipelineStageFlags src_s = VK_PIPELINE_STAGE_TRANSFER_BIT |
        (inc_c ? (VkPipelineStageFlags)VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : (VkPipelineStageFlags)0u);
    VkAccessFlags src_a = VK_ACCESS_TRANSFER_WRITE_BIT |
        (inc_c ? (VkAccessFlags)VK_ACCESS_SHADER_WRITE_BIT : (VkAccessFlags)0u);
    VkPipelineStageFlags dst_s = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
        (include_indirect ? (VkPipelineStageFlags)VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT : (VkPipelineStageFlags)0u);
    VkAccessFlags dst_a = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
        (include_indirect ? (VkAccessFlags)VK_ACCESS_INDIRECT_COMMAND_READ_BIT : (VkAccessFlags)0u);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, src_a, dst_a};
    scb->dev->fn.CmdPipelineBarrier(scb->real_cb, src_s, dst_s, 0, 1, &mb, 0, nullptr, 0, nullptr);
    sm_cb_clear_xfer_comp(scb);
    if (include_indirect) {
        scb->cb_xfer_for_ind = false;
        scb->cb_deferred_bar_dst &= ~VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
    }
    if (inc_c) {
        scb->cb_comp_for_comp = false;
        sm_cb_clear_comp_img_track(scb);
        if (include_indirect) scb->cb_comp_for_ind = false;
    }
}
void emit_pure_compute_barrier(SmCommandBuffer* scb) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
    scb->cb_comp_for_comp = false;
    scb->cb_comp_for_xfer = true;
    sm_cb_clear_comp_img_track(scb);
}
void emit_bin_to_indirect_barrier(SmCommandBuffer* scb) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
    scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
    scb->cb_comp_for_comp = false;
    scb->cb_comp_for_ind  = false;
    scb->cb_comp_for_xfer = true;
    scb->cb_deferred_bar_dst &= ~VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
    sm_cb_clear_comp_img_track(scb);
}
void sm_flush_deferred_bar_for_xfer(SmCommandBuffer* scb) {
    if ((scb->cb_deferred_bar_dst & VK_PIPELINE_STAGE_TRANSFER_BIT) == 0u) return;
    scb->cb_deferred_bar_dst &= ~VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (scb->cb_comp_for_xfer || scb->cb_xfer_for_xfer) emit_compute_barrier(scb);
}
void sm_flush_deferred_bar_for_ind(SmCommandBuffer* scb) {
    if ((scb->cb_deferred_bar_dst & VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT) == 0u) return;
    scb->cb_deferred_bar_dst &= ~VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
    if (scb->cb_xfer_for_ind) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                           VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                           VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
        scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);
        scb->cb_comp_for_comp = false;
        scb->cb_comp_for_xfer = false;
        scb->cb_comp_for_ind  = false;
        sm_cb_clear_xfer(scb);
        scb->cb_xfer_for_ind  = false;
        sm_cb_clear_comp_img_track(scb);
        scb->cb_deferred_bar_dst = 0u;
    } else if (scb->cb_comp_for_ind) {
        emit_bin_to_indirect_barrier(scb);
    }
}
static void sm_flush_deferred_bar_end_cb(SmCommandBuffer* scb) {
    const VkPipelineStageFlags d = scb->cb_deferred_bar_dst;
    if (d == 0u) return;
    scb->cb_deferred_bar_dst = 0u;
    const bool nx = ((d & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u) && (scb->cb_comp_for_xfer || scb->cb_xfer_for_xfer);
    const bool ni = ((d & VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT) != 0u) && (scb->cb_comp_for_ind || scb->cb_xfer_for_ind);
    if (!nx && !ni) return;
    const bool sx = (nx && scb->cb_xfer_for_xfer) || (ni && scb->cb_xfer_for_ind);
    VkPipelineStageFlags src_s = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
        (sx ? (VkPipelineStageFlags)VK_PIPELINE_STAGE_TRANSFER_BIT : (VkPipelineStageFlags)0u);
    VkPipelineStageFlags dst_s = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
        (nx ? (VkPipelineStageFlags)VK_PIPELINE_STAGE_TRANSFER_BIT : (VkPipelineStageFlags)0u) |
        (ni ? (VkPipelineStageFlags)VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT : (VkPipelineStageFlags)0u);
    VkAccessFlags src_a = VK_ACCESS_SHADER_WRITE_BIT |
        (sx ? (VkAccessFlags)VK_ACCESS_TRANSFER_WRITE_BIT : (VkAccessFlags)0u);
    VkAccessFlags dst_a = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
        (nx ? (VkAccessFlags)(VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT) : (VkAccessFlags)0u) |
        (ni ? (VkAccessFlags)VK_ACCESS_INDIRECT_COMMAND_READ_BIT : (VkAccessFlags)0u);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, src_a, dst_a};
    scb->dev->fn.CmdPipelineBarrier(scb->real_cb, src_s, dst_s, 0, 1, &mb, 0, nullptr, 0, nullptr);
    scb->cb_comp_for_comp = false;
    sm_cb_clear_comp_img_track(scb);
    if (sx) sm_cb_clear_xfer_comp(scb);
    if (nx) { scb->cb_comp_for_xfer = false; if (sx) scb->cb_xfer_for_xfer = false; }
    if (ni) { scb->cb_comp_for_ind  = false; if (sx) scb->cb_xfer_for_ind  = false; }
}
void emit_compute_ready_barrier(SmCommandBuffer* scb) {
    // v1.6/v28: Only emit a barrier if prior TRANSFER or COMPUTE writes haven't been made visible to COMPUTE!
    if (scb->cb_xfer_for_comp) emit_xfer_to_compute_barrier(scb);
    else if (scb->cb_comp_for_comp) emit_pure_compute_barrier(scb);
}
void emit_draw_end_barrier(SmCommandBuffer* scb) {
    // v1.4e/v1.6: Pure Compute-to-Compute barrier! Marks compute writes visible to COMPUTE (including TMU reads
    // of linear_aliased images), while preserving cb_comp_for_xfer=true so Transfer consumers emit COMPUTE->TRANSFER!
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
    scb->cb_comp_for_comp = false;
    scb->cb_comp_for_xfer = true;
    sm_cb_clear_comp_img_track(scb);
}

static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x3FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}
static uint32_t f32_to_uf11_host(float v) {
    if (std::isnan(v) || !(v > 0.0f)) return 0u;
    if (std::isinf(v) || v >= 65024.0f) return 0x7BFu;
    uint32_t u; memcpy(&u, &v, 4);
    uint32_t e = (u >> 23) & 255u;
    if (e < 113u) return (uint32_t)(v * 1048576.0f);
    return std::min(((e - 112u) << 6) | ((u >> 17) & 63u), 0x7BFu);
}
static uint32_t f32_to_uf10_host(float v) {
    if (std::isnan(v) || !(v > 0.0f)) return 0u;
    if (std::isinf(v) || v >= 64512.0f) return 0x3DFu;
    uint32_t u; memcpy(&u, &v, 4);
    uint32_t e = (u >> 23) & 255u;
    if (e < 113u) return (uint32_t)(v * 524288.0f);
    return std::min(((e - 112u) << 5) | ((u >> 18) & 31u), 0x3DFu);
}
void pack_clear_words(const VkClearColorValue& cv, VkFormat fmt, uint32_t out[4]) {
    out[0] = out[1] = out[2] = out[3] = 0;
    uint32_t fc = sm_format_code(fmt);
    const float* f = cv.float32;
    auto cl01 = [](float x){ return x < 0.f ? 0.f : (x > 1.f ? 1.f : x); };
    auto cl11 = [](float x){ return x < -1.f ? -1.f : (x > 1.f ? 1.f : x); };
    auto sn8  = [&](float x){ return (uint32_t)(uint8_t)(int8_t)(cl11(x) * 127.f); };
    auto un16 = [&](float x){ return (uint32_t)(uint16_t)(cl01(x) * 65535.f + 0.5f); };
    auto sn16 = [&](float x){ return (uint32_t)(uint16_t)(int16_t)(cl11(x) * 32767.f); };

    if (fc == 4u) { // RGBA16F
        out[0] = (uint32_t)f32_to_f16(f[0]) | ((uint32_t)f32_to_f16(f[1]) << 16);
        out[1] = (uint32_t)f32_to_f16(f[2]) | ((uint32_t)f32_to_f16(f[3]) << 16);
    } else if (fc == 5u) { // R11G11B10F
        out[0] = f32_to_uf11_host(f[0]) | (f32_to_uf11_host(f[1]) << 11) | (f32_to_uf10_host(f[2]) << 22);
    } else if (fc == 6u) { // R32F
        memcpy(&out[0], &f[0], 4);
    } else if (fc == 7u) { // RG16F
        out[0] = (uint32_t)f32_to_f16(f[0]) | ((uint32_t)f32_to_f16(f[1]) << 16);
    } else if (fc == 8u) { // RGBA32F
        memcpy(out, f, 16);
    } else if (fc == 10u) { // RG32F
        memcpy(out, f, 8);
    } else if (fc == 11u) { // R32_UINT / R32_SINT
        out[0] = cv.uint32[0];
    } else if (fc == 9u) { // RGB10A2
        out[0] = (uint32_t)(cl01(f[0])*1023.f+0.5f) | ((uint32_t)(cl01(f[1])*1023.f+0.5f)<<10)
               | ((uint32_t)(cl01(f[2])*1023.f+0.5f)<<20) | ((uint32_t)(cl01(f[3])*3.f+0.5f)<<30);
    } else if (fc == 12u) { // RGBA8_SNORM
        out[0] = sn8(f[0]) | (sn8(f[1]) << 8) | (sn8(f[2]) << 16) | (sn8(f[3]) << 24);
    } else if (fc == 13u) { // RG16_UNORM
        out[0] = un16(f[0]) | (un16(f[1]) << 16);
    } else if (fc == 14u) { // RG16_SNORM
        out[0] = sn16(f[0]) | (sn16(f[1]) << 16);
    } else if (fc == 15u) { // RGBA16_UNORM
        out[0] = un16(f[0]) | (un16(f[1]) << 16);
        out[1] = un16(f[2]) | (un16(f[3]) << 16);
    } else if (fc == 16u) { // RGBA16_SNORM
        out[0] = sn16(f[0]) | (sn16(f[1]) << 16);
        out[1] = sn16(f[2]) | (sn16(f[3]) << 16);
    } else if (fc == 17u) { // R8_UNORM / R8_UINT (replicate 1B x 4)
        uint32_t b = (fmt == VK_FORMAT_R8_UINT || fmt == VK_FORMAT_R8_SINT)
                     ? (cv.uint32[0] & 0xFFu) : ((uint32_t)(cl01(f[0]) * 255.f + 0.5f) & 0xFFu);
        out[0] = b | (b << 8) | (b << 16) | (b << 24);
    } else if (fc == 21u) { // R8_SNORM (replicate 1B x 4)
        uint32_t b = sn8(f[0]) & 0xFFu;
        out[0] = b | (b << 8) | (b << 16) | (b << 24);
    } else if (fc == 18u) { // RG8_UNORM (replicate 2B x 2)
        uint32_t w = ((uint32_t)(cl01(f[0])*255.f+0.5f) & 0xFFu) | (((uint32_t)(cl01(f[1])*255.f+0.5f) & 0xFFu) << 8);
        out[0] = w | (w << 16);
    } else if (fc == 22u) { // RG8_SNORM (replicate 2B x 2)
        uint32_t w = (sn8(f[0]) & 0xFFu) | ((sn8(f[1]) & 0xFFu) << 8);
        out[0] = w | (w << 16);
    } else if (fc == 19u) { // R16_SFLOAT (replicate 2B x 2)
        uint32_t w = (uint32_t)f32_to_f16(f[0]);
        out[0] = w | (w << 16);
    } else if (fc == 20u) { // R16_UNORM / R16_UINT (replicate 2B x 2)
        uint32_t w = (fmt == VK_FORMAT_R16_UINT || fmt == VK_FORMAT_R16_SINT)
                     ? (cv.uint32[0] & 0xFFFFu) : un16(f[0]);
        out[0] = w | (w << 16);
    } else if (fc == 23u) { // R16_SNORM (replicate 2B x 2)
        uint32_t w = sn16(f[0]) & 0xFFFFu;
        out[0] = w | (w << 16);
    } else if (fc == 24u) { // RG8_UINT / SINT (replicate 2B x 2)
        uint32_t w = (cv.uint32[0] & 0xFFu) | ((cv.uint32[1] & 0xFFu) << 8);
        out[0] = w | (w << 16);
    } else if (fc == 25u) { // RGBA8_UINT / SINT
        out[0] = (cv.uint32[0]&0xFFu)|((cv.uint32[1]&0xFFu)<<8)|((cv.uint32[2]&0xFFu)<<16)|((cv.uint32[3]&0xFFu)<<24);
    } else if (fc == 26u) { // RG16_UINT / SINT
        out[0] = (cv.uint32[0]&0xFFFFu)|((cv.uint32[1]&0xFFFFu)<<16);
    } else if (fc == 27u) { // RGBA16_UINT / SINT
        out[0] = (cv.uint32[0]&0xFFFFu)|((cv.uint32[1]&0xFFFFu)<<16);
        out[1] = (cv.uint32[2]&0xFFFFu)|((cv.uint32[3]&0xFFFFu)<<16);
    } else if (fc == 28u) { // RG32_UINT / SINT
        out[0] = cv.uint32[0]; out[1] = cv.uint32[1];
    } else if (fc == 29u) { // RGBA32_UINT / SINT
        memcpy(out, cv.uint32, 16);
    } else if (fc == 30u) { // A2B10G10R10_UINT
        out[0] = (cv.uint32[0]&1023u)|((cv.uint32[1]&1023u)<<10)|((cv.uint32[2]&1023u)<<20)|((cv.uint32[3]&3u)<<30);
    } else if (fc == 31u) { // R5G6B5_UNORM (replicate 2B x 2)
        uint32_t w = ((uint32_t)(cl01(f[0])*31.f+0.5f)<<11)|((uint32_t)(cl01(f[1])*63.f+0.5f)<<5)|((uint32_t)(cl01(f[2])*31.f+0.5f));
        out[0] = w | (w << 16);
    } else if (fc == 32u) { // R4G4B4A4_UNORM (replicate 2B x 2)
        uint32_t w = ((uint32_t)(cl01(f[0])*15.f+0.5f)<<12)|((uint32_t)(cl01(f[1])*15.f+0.5f)<<8)|((uint32_t)(cl01(f[2])*15.f+0.5f)<<4)|((uint32_t)(cl01(f[3])*15.f+0.5f));
        out[0] = w | (w << 16);
    } else {
        out[0] = pack_clear_color(cv, fmt);
    }
}

// =============================================================================
// Core RenderPass / Dynamic Rendering (8x MRT + 33 Formats + 8-bit Stencil!)
// =============================================================================
void sm_begin_pass_clear_mrt(SmCommandBuffer* scb, SmImage* col_imgs[SM_MAX_MRT], SmImage* dep_img,
                                    uint32_t W, uint32_t H, uint32_t clear_mask,
                                    const uint32_t clear_words[SM_MAX_MRT][4], float clear_depth, uint32_t clear_stencil,
                                    const uint32_t clear_rect[4]) {
    auto* dev = scb->dev;
    const uint32_t rslot = scb->cur_rast_slot;
    sm_ensure_slot_vis_ready(scb, W, H, rslot);
    auto& S = dev->rast.slot(rslot);
    bool is_partial = (clear_rect != nullptr && clear_rect[2] > clear_rect[0] && clear_rect[3] > clear_rect[1]);
    SM_GRAPH("RP_BEGIN(cb=%p slot=%u %ux%u clr=0x%x dep=%p(lay=%d/%u mip=%d lin=%d) col0=%p(lay=%d/%u mip=%d lin=%d))",
             (void*)scb, rslot, W, H, clear_mask,
             (void*)dep_img, dep_img ? dep_img->attach_layer : -1, dep_img ? dep_img->array_layers : 0u,
             dep_img ? dep_img->attach_mip : -1, dep_img ? (int)dep_img->linear_aliased : 0,
             (void*)col_imgs[0], col_imgs[0] ? col_imgs[0]->attach_layer : -1, col_imgs[0] ? col_imgs[0]->array_layers : 0u,
             col_imgs[0] ? col_imgs[0]->attach_mip : -1, col_imgs[0] ? (int)col_imgs[0]->linear_aliased : 0);
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
        if (col_imgs[i]) {
            sm_ensure_image_attach_buf(dev, col_imgs[i]);
            if (clear_mask & (1u << i)) {
                col_imgs[i]->attach_dirty = true;
                scb->pass_wrote_col[i] = true;
            }
        }
    }
    uint32_t clr_tx = (W + 15u) / 16u;
    uint32_t clr_ty = (H + 15u) / 16u;
    if (dep_img) {
        sm_ensure_image_attach_buf(dev, dep_img);
        if (dep_img->has_stencil && dep_img->stencil_buf == VK_NULL_HANDLE) sm_ensure_image_stencil_buf(dev, dep_img);
        if (clear_mask & 256u) {
            dep_img->attach_dirty = true;
            scb->pass_wrote_dep = true;
        }
        if (clear_mask & 1024u) { dep_img->stencil_dirty = true; scb->pass_wrote_stn = true; }
    }

    if (g_sm_prof_en) g_sm_prof.rp_begins.fetch_add(1, std::memory_order_relaxed);
    if (clear_mask == 0u) {
        if (g_sm_prof_en) g_sm_prof.rp_skip_clears.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    if (!scb->wave_rt_jobs.empty()) {
        if (is_partial) {
            SmImage* clr_cols[SM_MAX_MRT] = {nullptr};
            for (uint32_t i = 0; i < SM_MAX_MRT; ++i)
                if (clear_mask & (1u << i)) clr_cols[i] = col_imgs[i];
            SmImage* clr_dep = (clear_mask & (256u | 1024u)) ? dep_img : nullptr;
            int16_t ctx0 = (int16_t)(clear_rect[0] >> 4);
            int16_t cty0 = (int16_t)(clear_rect[1] >> 4);
            int16_t ctx1 = (int16_t)((clear_rect[2] + 15u) >> 4);
            int16_t cty1 = (int16_t)((clear_rect[3] + 15u) >> 4);
            sm_wave_flush_if_rt_overlap(scb, clr_dep, clr_cols, ctx0, cty0, ctx1, cty1);
        } else {
            for (uint32_t i = 0; i < SM_MAX_MRT; ++i)
                if ((clear_mask & (1u << i)) && col_imgs[i]) sm_wave_flush_if_img(scb, col_imgs[i], "clear_col");
            if ((clear_mask & (256u | 1024u)) && dep_img) sm_wave_flush_if_img(scb, dep_img, "clear_dep");
        }
    }
    // Update dep_img Hi-Z metadata AFTER flushing any pending WaveRT jobs on dep_img
    // (otherwise a flushed WaveRT job's hiz_update re-arms hiz_has_occluders = true right before the Clear!).
    if (dep_img && (clear_mask & 256u)) {
        if (is_partial) {
            dep_img->hiz_valid = false;
        } else if (dep_img->hiz_buf) {
            dep_img->hiz_valid = true;
            dep_img->hiz_has_occluders = false;
            dep_img->hiz_tx = clr_tx;
            dep_img->hiz_ty = clr_ty;
        }
    }
    if (g_sm_prof_en) g_sm_prof.rp_clears.fetch_add(1, std::memory_order_relaxed);
    SmXrayGpuScope _xg_clr(scb, 6, "Clear(%ux%u mask=0x%x)", W, H, clear_mask);

    bool can_dma_clear = (!is_partial && (clear_mask & 512u) == 0u);
    bool can_tma_fast  = (!is_partial && (clear_mask & 512u) == 0u && dev->hopper.ready && dev->hopper.use_tma_clear);
    SmImage* clr_rg_imgs[10];
    uint16_t clr_rg_mips[10];
    uint16_t clr_rg_lays[10];
    uint32_t clr_rg_cnt = 0u;
    bool clr_rg_ok = true;
    if (can_dma_clear || can_tma_fast) {
        for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
            if (!(clear_mask & (1u << i)) || !col_imgs[i]) continue;
            if (col_imgs[i]->has_mem_alias_overlap) clr_rg_ok = false;
            else if (clr_rg_cnt < 10u) { clr_rg_imgs[clr_rg_cnt] = col_imgs[i]; clr_rg_mips[clr_rg_cnt] = 0xFFFFu; clr_rg_lays[clr_rg_cnt] = 0xFFFFu; clr_rg_cnt++; }
            uint32_t bc = sm_format_bpp_code(col_imgs[i]->format);
            if (bc == 1u && clear_words[i][0] != clear_words[i][1]) { can_dma_clear = false; }
            if (bc == 2u && (clear_words[i][0] != clear_words[i][1] || clear_words[i][0] != clear_words[i][2] || clear_words[i][0] != clear_words[i][3])) { can_dma_clear = false; }
            if (bc == 3u || bc == 4u) {
                uint32_t w = clear_words[i][0];
                if (bc == 3u && w != 0u) { can_dma_clear = false; can_tma_fast = false; }
                if (bc == 4u && (w & 0xFFFFu) != (w >> 16u)) { can_dma_clear = false; can_tma_fast = false; }
            }
        }
        if ((clear_mask & (256u | 1024u)) && dep_img) {
            if (dep_img->has_mem_alias_overlap) clr_rg_ok = false;
            else if (clr_rg_cnt < 10u) { clr_rg_imgs[clr_rg_cnt] = dep_img; clr_rg_mips[clr_rg_cnt] = 0xFFFFu; clr_rg_lays[clr_rg_cnt] = 0xFFFFu; clr_rg_cnt++; }
        }
    }
    // Wave 3D-3 / 3H-6: Prefer Pure-Compute Hopper TMA Clear BEFORE CmdFillBuffer -> 0 TRANSFER barriers & RG-tracked disjoint Clear/Quad overlap!
    if (can_tma_fast) {
        static const bool kNoRgBarElideClr = (sm_config().no_rg_barrier_elide);
        bool clr_xfer_haz = scb->cb_xfer_dirty && scb->cb_xfer_img_dirty;
        bool need_clr_bar = (kNoRgBarElideClr || !clr_rg_ok || clr_xfer_haz || scb->cb_comp_img_unknown);
        if (!need_clr_bar && scb->cb_comp_for_comp) {
            for (uint32_t c = 0u; c < clr_rg_cnt && !need_clr_bar; ++c) {
                SmImage* ci = clr_rg_imgs[c];
                for (uint32_t wi = 0u; wi < scb->cb_comp_wr_cnt; ++wi)
                    if (scb->cb_comp_wr_imgs[wi].img == ci) { need_clr_bar = true; break; }
                for (uint32_t ri = 0u; !need_clr_bar && ri < scb->cb_comp_rd_cnt; ++ri)
                    if (scb->cb_comp_rd_imgs[ri] == ci) { need_clr_bar = true; break; }
            }
        }
        if (need_clr_bar) emit_compute_ready_barrier(scb);
        if (sm_hopper_try_clear(scb, col_imgs, dep_img, W, H, clear_mask, clear_words, clear_depth, clear_stencil, is_partial, clear_rect)) {
            scb->comp_state_dirty = true;
            if (!kNoRgBarElideClr && clr_rg_ok)
                sm_cb_mark_comp_tracked_multi(scb, clr_rg_imgs, clr_rg_mips, clr_rg_lays, clr_rg_cnt, nullptr, 0u, false);
            else
                sm_cb_mark_comp(scb);
            return;
        }
    }
    if (can_dma_clear) {
        emit_compute_barrier(scb);
        for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
            if ((clear_mask & (1u << i)) && col_imgs[i] && col_imgs[i]->attach_buf) {
                VkDeviceSize bpp = sm_format_bpp(col_imgs[i]->format);
                VkDeviceSize fsz = col_imgs[i]->linear_aliased
                                   ? (col_imgs[i]->row_pitch_bytes * H)
                                   : (((VkDeviceSize)W * H * bpp + 3ULL) & ~3ULL);
                dev->fn.CmdFillBuffer(scb->real_cb, col_imgs[i]->attach_buf, 0, fsz, clear_words[i][0]);
            }
        }
        if ((clear_mask & 256u) && dep_img && dep_img->attach_buf) {
            uint32_t dbits = 0u; memcpy(&dbits, &clear_depth, 4);
            dev->fn.CmdFillBuffer(scb->real_cb, dep_img->attach_buf, 0, (VkDeviceSize)W * H * 4ULL, dbits);
            if (dep_img->hiz_buf)
                dev->fn.CmdFillBuffer(scb->real_cb, dep_img->hiz_buf, 0, (VkDeviceSize)clr_tx * clr_ty * 8ULL, dbits);
        }
        if ((clear_mask & 1024u) && dep_img && dep_img->stencil_buf) {
            dev->fn.CmdFillBuffer(scb->real_cb, dep_img->stencil_buf, 0, (VkDeviceSize)W * H * 4ULL, clear_stencil & 0xFFu);
        }
        sm_cb_mark_xfer(scb);
        return;
    }

    // Hopper TMA Async Bulk Clear Fast-Path (zero descriptor sets, 4TB/s HBM3 TMA bulk stores!)
    emit_compute_ready_barrier(scb);
    if (sm_hopper_try_clear(scb, col_imgs, dep_img, W, H, clear_mask, clear_words, clear_depth, clear_stencil, is_partial, clear_rect)) {
        scb->comp_state_dirty = true;
        sm_cb_mark_comp(scb);
        return;
    }

    uint32_t cslot = 0;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        cslot = dev->rast.clear_cursor % SmRasterEngine::MAX_AUX_SLOTS;
        dev->rast.clear_cursor++;

        auto* cubo = reinterpret_cast<SmClearUBO*>((uint8_t*)dev->rast.clr_ubo_ptr + cslot * sizeof(SmClearUBO));
        cubo->width = W;
        cubo->height = H;
        cubo->clear_mask = clear_mask;
        cubo->clear_depth = clear_depth;
        cubo->clear_stencil = clear_stencil & 0xFFu;
        cubo->tiles_x = clr_tx;
        cubo->tiles_y = clr_ty;
        cubo->hiz_en  = (!is_partial && dep_img && dep_img->hiz_buf) ? 1u : 0u;
        for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
            cubo->rt_bpp_code[i] = col_imgs[i] ? sm_format_bpp_code(col_imgs[i]->format) : 0u;
            cubo->rt_stride_px[i] = (col_imgs[i] && col_imgs[i]->linear_aliased) ? col_imgs[i]->row_stride_px : W;
            for (uint32_t k = 0; k < 4; ++k) cubo->rt_clear[i][k] = clear_words[i][k];
        }
        if (is_partial) {
            cubo->clear_rect[0] = clear_rect[0]; cubo->clear_rect[1] = clear_rect[1];
            cubo->clear_rect[2] = clear_rect[2]; cubo->clear_rect[3] = clear_rect[3];
        } else {
            cubo->clear_rect[0] = cubo->clear_rect[1] = cubo->clear_rect[2] = cubo->clear_rect[3] = 0u;
        }

        VkDescriptorBufferInfo bi[14];
        for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
            bi[i] = {col_imgs[i] ? col_imgs[i]->attach_buf : dev->rast.dummy_buf, 0, VK_WHOLE_SIZE};
        }
        bi[8]  = {dep_img ? dep_img->attach_buf : dev->rast.dummy_buf, 0, VK_WHOLE_SIZE};
        bi[9]  = {S.vis_buf, 0, VK_WHOLE_SIZE};
        bi[10] = {(dep_img && dep_img->stencil_buf) ? dep_img->stencil_buf : dev->rast.dummy_buf, 0, VK_WHOLE_SIZE};
        bi[11] = {dev->rast.clr_ubo_buf, cslot * sizeof(SmClearUBO), sizeof(SmClearUBO)};
        bi[12] = {(dep_img && dep_img->hiz_buf) ? dep_img->hiz_buf : dev->rast.dummy_buf, 0, VK_WHOLE_SIZE};
        bi[13] = {S.tile_count_buf, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet ws[14];
        for (uint32_t i = 0; i < 14; ++i) {
            ws[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.clear_ds[cslot], i, 0, 1,
                     (i == 11) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[i]};
        }
        dev->fn.UpdateDescriptorSets(dev->real_dev, 14, ws, 0, nullptr);
    }

    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.clear_pipe);
    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.clear_pl, 0, 1, &dev->rast.clear_ds[cslot], 0, nullptr);
    uint32_t dw = is_partial ? (clear_rect[2] - clear_rect[0]) : W;
    uint32_t dh = is_partial ? (clear_rect[3] - clear_rect[1]) : H;
    dev->fn.CmdDispatch(scb->real_cb, (dw + 15u) / 16u, (dh + 15u) / 16u, 1);
    scb->comp_state_dirty = true;
    sm_cb_mark_comp(scb);
}

static void sm_sync_audit_rec(const char* dir, const SmImage* img) {
    static const bool kSyncAudit = (sm_config().sync_audit);
    if (!__builtin_expect(kSyncAudit, 0) || !img) return;
    static std::mutex s_mtx;
    static std::unordered_map<std::string, uint32_t> s_cnt;
    static uint32_t s_tot = 0u;
    char key[96];
    snprintf(key, sizeof(key), "%s %ux%u fmt=%d m=%u l=%u t=%d u=0x%x ag=%d",
             dir, img->extent.width, img->extent.height, (int)img->format,
             img->mip_levels, img->array_layers, (int)img->image_type,
             (unsigned)img->usage, (int)sm_img_always_general(img));
    std::lock_guard<std::mutex> lk(s_mtx);
    s_cnt[key]++;
    if ((++s_tot % 4000u) == 0u) {
        std::vector<std::pair<uint32_t, std::string>> v;
        v.reserve(s_cnt.size());
        for (const auto& kv : s_cnt) v.push_back({kv.second, kv.first});
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
        fprintf(stderr, "[SmSyncAudit] total=%u top12:\n", s_tot);
        for (size_t i = 0; i < v.size() && i < 12u; ++i)
            fprintf(stderr, "  %6u | %s\n", v[i].first, v[i].second.c_str());
        fflush(stderr);
    }
}

struct SmImgSyncPC {
    uint32_t buf_lo, buf_hi, w, h, d, z_off, wpp, dir;
};

static VkDescriptorSet sm_get_img_sync_ds(SmDevice* dev, VkImageView view) {
    auto& R = dev->rast;
    if (R.img_sync_ds.empty() || !view) return VK_NULL_HANDLE;
    const uint64_t key = (uint64_t)(uintptr_t)view;
    {
        std::shared_lock<std::shared_mutex> lk(R.ds_pool_mtx);
        auto it = R.img_sync_ds_cache.find(key);
        if (it != R.img_sync_ds_cache.end()) return it->second;
    }
    std::unique_lock<std::shared_mutex> lk(R.ds_pool_mtx);
    auto it = R.img_sync_ds_cache.find(key);
    if (it != R.img_sync_ds_cache.end()) return it->second;
    if (R.img_sync_ds_cache.size() >= SmRasterEngine::MAX_AUX_SLOTS) R.img_sync_ds_cache.clear();
    uint32_t slot = R.img_sync_cursor++ % (uint32_t)R.img_sync_ds.size();
    VkDescriptorSet ds = R.img_sync_ds[slot];
    VkDescriptorImageInfo dii{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0u, 0u, 1u,
                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dii, nullptr, nullptr};
    dev->fn.UpdateDescriptorSets(dev->real_dev, 1u, &wds, 0u, nullptr);
    R.img_sync_ds_cache.emplace(key, ds);
    return ds;
}

struct SmImgSyncDispatch {
    SmImage* img = nullptr;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    uint64_t bda = 0;
    uint32_t w = 0, h = 0, d = 1, z_off = 0, wpp = 0, dir = 0;
    bool is_3d = false;
};

static bool sm_try_build_img_sync(SmDevice* dev, SmImage* img, uint64_t buf_bda,
                                  uint32_t mip, uint32_t layer, uint32_t w, uint32_t h, uint32_t d,
                                  uint32_t dir, SmImgSyncDispatch& out) {
    if (!dev || !img || !img->compute_sync_ok || !sm_img_always_general(img) || buf_bda == 0ULL) return false;
    if (w == 0u || h == 0u || d == 0u) return false;
    VkFormat raw_fmt = sm_raw_uint_sync_fmt(img->format);
    if (raw_fmt == VK_FORMAT_UNDEFINED) return false;
    const uint32_t wpp = sm_format_exact_bpp(img->format) >> 2u;
    if (wpp != 1u && wpp != 2u && wpp != 4u) return false;
    const bool is_3d = (img->image_type == VK_IMAGE_TYPE_3D);
    if (!is_3d && d > 1u) return false;
    VkPipeline pipe = is_3d ? dev->rast.img_sync_3d_pipe : dev->rast.img_sync_2d_pipe;
    if (!pipe || !dev->rast.img_sync_pl) return false;
    VkImageView view = sm_get_compute_sync_view(dev, img, raw_fmt, mip, layer, is_3d);
    if (!view) return false;
    VkDescriptorSet ds = sm_get_img_sync_ds(dev, view);
    if (!ds) return false;
    out = {img, pipe, ds, buf_bda, w, h, d, is_3d ? layer : 0u, wpp, dir, is_3d};
    return true;
}

static void sm_exec_img_sync_batch(SmCommandBuffer* scb, const SmImgSyncDispatch* jobs, uint32_t n) {
    if (n == 0u) return;
    auto* dev = scb->dev;
    for (uint32_t i = 0u; i < n; ++i) sm_ensure_always_general_inited(scb, jobs[i].img);
    if (scb->cb_xfer_for_comp || scb->cb_xfer_dirty) emit_xfer_to_compute_barrier(scb);
    emit_pure_compute_barrier(scb);
    VkPipeline cur_pipe = VK_NULL_HANDLE;
    for (uint32_t i = 0u; i < n; ++i) {
        const auto& j = jobs[i];
        if (j.pipe != cur_pipe) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, j.pipe);
            cur_pipe = j.pipe;
        }
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.img_sync_pl, 0u, 1u, &j.ds, 0u, nullptr);
        SmImgSyncPC pc{(uint32_t)(j.bda & 0xFFFFFFFFULL), (uint32_t)(j.bda >> 32), j.w, j.h, j.d, j.z_off, j.wpp, j.dir};
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.img_sync_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        if (j.is_3d)
            dev->fn.CmdDispatch(scb->real_cb, (j.w + 7u) / 8u, (j.h + 7u) / 8u, (j.d + 3u) / 4u);
        else
            dev->fn.CmdDispatch(scb->real_cb, (j.w + 15u) / 16u, (j.h + 15u) / 16u, 1u);
    }
    sm_cb_mark_comp(scb);
    emit_pure_compute_barrier(scb);
    scb->comp_state_dirty = true;
}

void sm_sync_image_to_attach(SmCommandBuffer* scb, SmImage* img, VkImageLayout cur_layout, uint32_t mip, uint32_t layer) {
    if (!img || !img->real_img || img->extent.width == 0 || img->extent.height == 0) return;
    if (img->linear_aliased) {
        // v0.8/v1.6/v28 Zero-Copy: real_img & attach_buf share identical physical VkDeviceMemory!
        if (scb->cb_xfer_for_comp) emit_xfer_to_compute_barrier(scb);
        else if (scb->cb_comp_for_comp) emit_pure_compute_barrier(scb);
        img->attach_dirty = true;
        img->attach_mip = 0;
        img->attach_layer = 0;
        return;
    }
    sm_wave_flush_if_img(scb, img);
    if (g_sm_prof_en) g_sm_prof.sync_i2a.fetch_add(1, std::memory_order_relaxed);
    sm_sync_audit_rec("I2A", img);
    SM_GRAPH("SYNC_I2A(cb=%p img=%p %ux%u lay=%u/%u mip=%u)",
             (void*)scb, (void*)img, img->extent.width >> mip, img->extent.height >> mip, layer, img->array_layers, mip);
    SmXrayGpuScope _xg_i2a(scb, 5, "SyncI2A(%ux%u fmt=%d m=%u/%u l=%u/%u t=%d)",
                           img->extent.width >> mip, img->extent.height >> mip, (int)img->format,
                           mip, img->mip_levels, layer, img->array_layers, (int)img->image_type);
    sm_ensure_image_attach_buf(scb->dev, img);
    auto* dev = scb->dev;
    uint32_t mw = std::max(1u, img->extent.width >> mip);
    uint32_t mh = std::max(1u, img->extent.height >> mip);
    bool is_3d = (img->image_type == VK_IMAGE_TYPE_3D);
    uint32_t bar_lay = is_3d ? 0u : layer;
    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, bar_lay, 1};
    bic.imageOffset = {0, 0, is_3d ? (int32_t)layer : 0};
    bic.imageExtent = {mw, mh, 1};
    SmImgSyncDispatch cjob{};
    if (sm_try_build_img_sync(dev, img, img->attach_bda, mip, layer, mw, mh, 1u, 1u, cjob)) {
        sm_exec_img_sync_batch(scb, &cjob, 1u);
        img->attach_dirty = true;
        img->attach_mip = (int32_t)mip;
        img->attach_layer = (int32_t)layer;
        if (img->is_depth) img->hiz_valid = false;
        return;
    }
    if (sm_img_always_general(img)) {
        sm_ensure_always_general_inited(scb, img);
        emit_compute_barrier(scb);
        dev->fn.CmdCopyImageToBuffer(scb->real_cb, img->real_img, VK_IMAGE_LAYOUT_GENERAL, img->attach_buf, 1, &bic);
        VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
        dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, 1, &post_mb, 0, nullptr, 0, nullptr);
    } else {
        VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            sanitize_layout(cur_layout), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_img,
            {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, bar_lay, 1}};
        dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, 0, nullptr, 0, nullptr, 1, &bar);
        dev->fn.CmdCopyImageToBuffer(scb->real_cb, img->real_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img->attach_buf, 1, &bic);
        // v1.6 Single merged post-barrier (eliminates duplicate back-to-back emit_compute_barrier on every SyncI2A!)
        VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
        bar.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT; bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; bar.newLayout = sanitize_layout(cur_layout);
        dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, 1, &post_mb, 0, nullptr, 1, &bar);
    }
    sm_cb_clear_xfer(scb);
    img->attach_dirty = true;
    img->attach_mip = (int32_t)mip;
    img->attach_layer = (int32_t)layer;
    if (img->is_depth) img->hiz_valid = false;
}

struct SmI2AJob {
    SmImage*      img = nullptr;
    VkImageLayout cur_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    uint32_t      mip = 0u;
    uint32_t      layer = 0u;
};

static void sm_sync_images_to_attach_batch(SmCommandBuffer* scb, const SmI2AJob* jobs, uint32_t count) {
    if (count == 0u) return;
    if (count == 1u) {
        sm_sync_image_to_attach(scb, jobs[0].img, jobs[0].cur_layout, jobs[0].mip, jobs[0].layer);
        return;
    }
    auto* dev = scb->dev;
    SmI2AJob active[12];
    uint32_t n = 0u;
    // Flush pending WaveRT jobs referencing any target image first, and check for duplicate images.
    for (uint32_t i = 0u; i < count && n < 12u; ++i) {
        SmImage* img = jobs[i].img;
        if (!img || !img->real_img || img->extent.width == 0 || img->extent.height == 0) continue;
        if (img->linear_aliased) continue;
        sm_wave_flush_if_img(scb, img);
    }
    for (uint32_t i = 0u; i < count && n < 12u; ++i) {
        SmImage* img = jobs[i].img;
        if (!img || !img->real_img || img->extent.width == 0 || img->extent.height == 0) continue;
        if (img->linear_aliased) {
            if (scb->cb_xfer_for_comp) emit_xfer_to_compute_barrier(scb);
            else if (scb->cb_comp_for_comp) emit_pure_compute_barrier(scb);
            img->attach_dirty = true;
            img->attach_mip = 0;
            img->attach_layer = 0;
            continue;
        }
        bool dup_same = false;
        for (uint32_t j = 0u; j < n; ++j) {
            if (active[j].img == img) {
                if (active[j].mip == jobs[i].mip && active[j].layer == jobs[i].layer) {
                    dup_same = true;
                    break;
                }
                // Different subresources of the same SmImage cannot share one attach_buf concurrently.
                for (uint32_t k = 0u; k < count; ++k)
                    sm_sync_image_to_attach(scb, jobs[k].img, jobs[k].cur_layout, jobs[k].mip, jobs[k].layer);
                return;
            }
        }
        if (dup_same) continue;
        sm_ensure_image_attach_buf(dev, img);
        active[n++] = jobs[i];
    }
    if (n == 0u) return;
    if (n == 1u) {
        sm_sync_image_to_attach(scb, active[0].img, active[0].cur_layout, active[0].mip, active[0].layer);
        return;
    }
    if (g_sm_prof_en) g_sm_prof.sync_i2a.fetch_add(n, std::memory_order_relaxed);
    for (uint32_t ii = 0u; ii < n; ++ii) sm_sync_audit_rec("I2A", active[ii].img);
    SmXrayGpuScope _xg_i2a(scb, 5, "SyncI2ABatch(n=%u %ux%u fmt=%d)",
                           n, active[0].img->extent.width >> active[0].mip,
                           active[0].img->extent.height >> active[0].mip, (int)active[0].img->format);
    SmImgSyncDispatch cjobs[12];
    uint32_t ncjobs = 0u;
    uint32_t nrem = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        SmImage* img = active[i].img;
        uint32_t mw = std::max(1u, img->extent.width >> active[i].mip);
        uint32_t mh = std::max(1u, img->extent.height >> active[i].mip);
        SmImgSyncDispatch cj{};
        if (sm_try_build_img_sync(dev, img, img->attach_bda, active[i].mip, active[i].layer, mw, mh, 1u, 1u, cj)) {
            cjobs[ncjobs++] = cj;
            img->attach_dirty = true;
            img->attach_mip = (int32_t)active[i].mip;
            img->attach_layer = (int32_t)active[i].layer;
            if (img->is_depth) img->hiz_valid = false;
        } else {
            active[nrem++] = active[i];
        }
    }
    if (ncjobs > 0u) sm_exec_img_sync_batch(scb, cjobs, ncjobs);
    n = nrem;
    if (n == 0u) return;
    VkImageMemoryBarrier pre[12], post[12];
    uint32_t npre = 0u, npost = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        SmImage* img = active[i].img;
        bool is_3d = (img->image_type == VK_IMAGE_TYPE_3D);
        uint32_t bar_lay = is_3d ? 0u : active[i].layer;
        if (sm_img_always_general(img)) {
            if (!img->real_layout_inited) {
                pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_img,
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
                img->real_layout_inited = true;
            }
        } else {
            VkImageLayout sl = sanitize_layout(active[i].cur_layout);
            pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                sl, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_img,
                {VK_IMAGE_ASPECT_COLOR_BIT, active[i].mip, 1, bar_lay, 1}};
            post[npost++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_TRANSFER_READ_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sl,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_img,
                {VK_IMAGE_ASPECT_COLOR_BIT, active[i].mip, 1, bar_lay, 1}};
        }
    }
    // Unconditional memory barrier: protects all attach_buf writes against prior Compute/Transfer
    // reads & writes even when none of the batched images are always_general, and keeps cb_comp_for_xfer=false sound.
    VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1u, &pre_mb,
        0, nullptr, npre, npre ? pre : nullptr);
    for (uint32_t i = 0u; i < n; ++i) {
        SmImage* img = active[i].img;
        uint32_t mw = std::max(1u, img->extent.width >> active[i].mip);
        uint32_t mh = std::max(1u, img->extent.height >> active[i].mip);
        bool is_3d = (img->image_type == VK_IMAGE_TYPE_3D);
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, active[i].mip, is_3d ? 0u : active[i].layer, 1};
        bic.imageOffset = {0, 0, is_3d ? (int32_t)active[i].layer : 0};
        bic.imageExtent = {mw, mh, 1};
        VkImageLayout src_lay = sm_img_always_general(img) ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        dev->fn.CmdCopyImageToBuffer(scb->real_cb, img->real_img, src_lay, img->attach_buf, 1, &bic);
    }
    VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 1, &post_mb, 0, nullptr, npost, npost ? post : nullptr);
    sm_cb_clear_xfer(scb);
    scb->cb_comp_for_xfer = false;
    for (uint32_t i = 0u; i < n; ++i) {
        SmImage* img = active[i].img;
        img->attach_dirty = true;
        img->attach_mip = (int32_t)active[i].mip;
        img->attach_layer = (int32_t)active[i].layer;
        if (img->is_depth) img->hiz_valid = false;
    }
}
void sm_flush_deferred_i2a(SmCommandBuffer* scb, uint32_t mask) {
    if (!scb || !scb->in_dyn_rendering) return;
    for (uint32_t i = 0; i < scb->dyn_col_count && i < SM_MAX_MRT; ++i) {
        if ((mask & (1u << i)) && scb->deferred_i2a_col[i]) {
            scb->deferred_i2a_col[i] = false;
            if (scb->dyn_col_imgs[i]) {
                sm_sync_image_to_attach(scb, scb->dyn_col_imgs[i], scb->dyn_col_layout[i], scb->dyn_col_mip[i], scb->dyn_col_lay[i]);
            }
            scb->col_attach_authoritative[i] = true;
        }
    }
}

void sm_sync_attach_to_image(SmCommandBuffer* scb, SmImage* img, VkImageLayout target_layout, uint32_t mip, uint32_t layer) {
    if (!img || img->is_swapchain || !img->real_img || !img->attach_buf) return;
    auto* dev = scb->dev;
    if (img->linear_aliased) {
        // v1.3/v1.6 Zero-Copy Permanent GENERAL Residency: attach_buf IS real_img's dedicated memory!
        if (g_sm_prof_en) g_sm_prof.sync_a2i_skip.fetch_add(1, std::memory_order_relaxed);
        if (!img->real_layout_inited) {
            sm_wave_flush_if_img(scb, img);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                               VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT};
            VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_img,
                {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            dev->fn.CmdPipelineBarrier(scb->real_cb,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 1, &mb, 0, nullptr, 1, &bar);
            img->real_layout_inited = true;
            scb->cb_comp_for_comp = false; scb->cb_comp_for_xfer = false; sm_cb_clear_xfer(scb); sm_cb_clear_comp_img_track(scb);
        } else if (scb->cb_xfer_for_comp) {
            emit_xfer_to_compute_barrier(scb);
        } else if (scb->cb_comp_for_comp) {
            emit_pure_compute_barrier(scb);
        }
        return;
    }
    sm_wave_flush_if_img(scb, img);
    if (g_sm_prof_en) g_sm_prof.sync_a2i.fetch_add(1, std::memory_order_relaxed);
    sm_sync_audit_rec("A2I", img);
    uint32_t mw = std::max(1u, img->extent.width >> mip);
    uint32_t mh = std::max(1u, img->extent.height >> mip);
    bool is_3d = (img->image_type == VK_IMAGE_TYPE_3D);
    uint32_t bar_lay = is_3d ? 0u : layer;
    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, bar_lay, 1};
    bic.imageOffset = {0, 0, is_3d ? (int32_t)layer : 0};
    bic.imageExtent = {mw, mh, 1};
    SmImgSyncDispatch cjob{};
    if (sm_try_build_img_sync(dev, img, img->attach_bda, mip, layer, mw, mh, 1u, 0u, cjob)) {
        sm_exec_img_sync_batch(scb, &cjob, 1u);
        return;
    }
    if (sm_img_always_general(img)) {
        sm_ensure_always_general_inited(scb, img);
        VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
        dev->fn.CmdPipelineBarrier(scb->real_cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1, &pre_mb, 0, nullptr, 0, nullptr);
        scb->cb_comp_for_xfer = false;
        dev->fn.CmdCopyBufferToImage(scb->real_cb, img->attach_buf, img->real_img, VK_IMAGE_LAYOUT_GENERAL, 1, &bic);
        VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT};
        dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, 1, &post_mb, 0, nullptr, 0, nullptr);
    } else {
        // v1.6 Single merged pre-barrier (eliminates back-to-back emit_compute_barrier + image barrier!)
        VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
        VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            is_3d ? sanitize_layout(target_layout) : VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_img,
            {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, bar_lay, 1}};
        dev->fn.CmdPipelineBarrier(scb->real_cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1, &pre_mb, 0, nullptr, 1, &bar);
        scb->cb_comp_for_xfer = false;
        dev->fn.CmdCopyBufferToImage(scb->real_cb, img->attach_buf, img->real_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
        bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; bar.newLayout = sanitize_layout(target_layout);
        dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, 0, nullptr, 0, nullptr, 1, &bar);
    }
}


void sm_sync_attaches_batch(SmCommandBuffer* scb, const SmSyncJob* jobs, uint32_t count) {
    if (count == 0) return;
    if (!scb->wave_rt_jobs.empty()) {
        for (uint32_t i = 0; i < count; ++i) {
            if (jobs[i].sm_img) sm_wave_flush_if_img(scb, jobs[i].sm_img);
            else { sm_wave_flush_all(scb, 1u); break; }
        }
    }
    auto* dev = scb->dev;
    if (g_sm_prof_en) g_sm_prof.sync_a2i.fetch_add(count, std::memory_order_relaxed);
    for (uint32_t ii = 0u; ii < count; ++ii) sm_sync_audit_rec("A2I", jobs[ii].sm_img);
    SM_GRAPH("SYNC_A2I(cb=%p n=%u %ux%u dst0=%p lay0=%u mip0=%u)",
             (void*)scb, count, jobs[0].mw, jobs[0].mh, (void*)jobs[0].dst_img, jobs[0].layer, jobs[0].mip);
    SmXrayGpuScope _xg_a2i(scb, 4, "SyncA2I(n=%u %ux%u fmt=%d m=%u/%u l=%u/%u t=%d)",
                           count, jobs[0].mw, jobs[0].mh,
                           jobs[0].sm_img ? (int)jobs[0].sm_img->format : -1,
                           jobs[0].mip, jobs[0].sm_img ? jobs[0].sm_img->mip_levels : 0u,
                           jobs[0].layer, jobs[0].sm_img ? jobs[0].sm_img->array_layers : 0u,
                           jobs[0].sm_img ? (int)jobs[0].sm_img->image_type : -1);
    uint32_t n_all = std::min(count, 12u);
    SmImgSyncDispatch cjobs[12];
    uint32_t ncjobs = 0u;
    SmSyncJob rem_jobs[12];
    uint32_t nrem = 0u;
    for (uint32_t i = 0u; i < n_all; ++i) {
        SmImage* si = jobs[i].sm_img;
        SmImgSyncDispatch cj{};
        if (si && jobs[i].src_buf == si->attach_buf &&
            sm_try_build_img_sync(dev, si, si->attach_bda, jobs[i].mip, jobs[i].layer, jobs[i].mw, jobs[i].mh, 1u, 0u, cj)) {
            cjobs[ncjobs++] = cj;
        } else {
            rem_jobs[nrem++] = jobs[i];
        }
    }
    if (ncjobs > 0u) sm_exec_img_sync_batch(scb, cjobs, ncjobs);
    if (nrem == 0u) return;
    jobs = rem_jobs;
    uint32_t n = nrem;
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    VkImageMemoryBarrier pre[12], post[12];
    uint32_t npre = 0u, npost = 0u;
    bool any_gen = false;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t bl = jobs[i].is_3d ? 0u : jobs[i].layer;
        if (jobs[i].sm_img && sm_img_always_general(jobs[i].sm_img)) {
            any_gen = true;
            if (!jobs[i].sm_img->real_layout_inited) {
                pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                               VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, jobs[i].dst_img,
                               {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
                jobs[i].sm_img->real_layout_inited = true;
            }
            continue;
        }
        pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                       jobs[i].is_3d ? sanitize_layout(jobs[i].target_layout) : VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, jobs[i].dst_img,
                       {VK_IMAGE_ASPECT_COLOR_BIT, jobs[i].mip, 1, bl, 1}};
        post[npost++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, sanitize_layout(jobs[i].target_layout),
                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, jobs[i].dst_img,
                         {VK_IMAGE_ASPECT_COLOR_BIT, jobs[i].mip, 1, bl, 1}};
    }
    dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, npre, npre ? pre : nullptr);
    scb->cb_comp_for_xfer = false;
    for (uint32_t i = 0; i < n; ++i) {
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, jobs[i].mip, jobs[i].is_3d ? 0u : jobs[i].layer, 1};
        bic.imageOffset = {0, 0, jobs[i].is_3d ? (int32_t)jobs[i].layer : 0};
        bic.imageExtent = {jobs[i].mw, jobs[i].mh, 1};
        VkImageLayout dst_lay = (jobs[i].sm_img && sm_img_always_general(jobs[i].sm_img))
                                ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        dev->fn.CmdCopyBufferToImage(scb->real_cb, jobs[i].src_buf, jobs[i].dst_img, dst_lay, 1, &bic);
    }
    VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_TRANSFER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT};
    dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, any_gen ? 1u : 0u, any_gen ? &post_mb : nullptr, 0, nullptr, npost, npost ? post : nullptr);
}


void sm_abort_layered_stack(SmCommandBuffer* scb) {
    if (!scb || !scb->layered_stack_active) {
        if (scb) scb->layered_stack_in_draw = false;
        return;
    }
    for (uint32_t r = 0; r < scb->layered_stack_nc && r < SM_MAX_MRT; ++r) {
        SmImage* c = scb->layered_stack_imgs[r];
        if (c) {
            c->attach_buf = scb->layered_stack_orig_buf[r];
            c->attach_bda = scb->layered_stack_orig_bda[r];
        }
        scb->layered_stack_imgs[r] = nullptr;
        scb->layered_stack_orig_buf[r] = VK_NULL_HANDLE;
        scb->layered_stack_orig_bda[r] = 0;
    }
    scb->layered_stack_active = false;
    scb->layered_stack_in_draw = false;
    scb->layered_stack_nc = 0;
}

bool sm_begin_layered_stack(SmCommandBuffer* scb, uint32_t l_w, uint32_t l_h, uint32_t lc, uint32_t l_nc,
                            SmImage* l_cols[SM_MAX_MRT], const uint32_t l_cmips[SM_MAX_MRT], const uint32_t l_clbase[SM_MAX_MRT]) {
    auto* dev = scb->dev;
    for (uint32_t r = 0; r < l_nc; ++r) {
        if (!l_cols[r]) continue;
        VkDeviceSize need_sz = (VkDeviceSize)l_w * l_h * lc * sm_format_bpp(l_cols[r]->format);
        if (!sm_ensure_layered_stack_buf(dev, r, need_sz)) return false;
    }
    if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 1u);
    scb->layered_stack_w = l_w;
    scb->layered_stack_h = l_h;
    scb->layered_stack_lc = lc;
    scb->layered_stack_nc = l_nc;
    for (uint32_t r = 0; r < l_nc; ++r) {
        SmImage* c = l_cols[r];
        scb->layered_stack_imgs[r] = c;
        scb->layered_stack_mips[r] = l_cmips[r];
        scb->layered_stack_lbases[r] = l_clbase[r];
        scb->layered_stack_orig_buf[r] = VK_NULL_HANDLE;
        scb->layered_stack_orig_bda[r] = 0;
        if (!c) continue;
        sm_ensure_image_attach_buf(dev, c);
        sm_cancel_pending_sync(scb, c, true, false);
        scb->deferred_i2a_col[r] = false;
        scb->layered_stack_orig_buf[r] = c->attach_buf;
        scb->layered_stack_orig_bda[r] = c->attach_bda;
        c->attach_buf = dev->rast.layered_stack_buf[r];
        c->attach_bda = dev->rast.layered_stack_bda[r];
    }
    for (uint32_t r = l_nc; r < SM_MAX_MRT; ++r) {
        scb->layered_stack_imgs[r] = nullptr;
        scb->layered_stack_orig_buf[r] = VK_NULL_HANDLE;
        scb->layered_stack_orig_bda[r] = 0;
    }
    scb->layered_stack_active = true;

    const bool s0_touched = (!scb->did_layered_sync && (scb->layered_touched_mask & 1ULL) != 0ULL);
    uint32_t full_clear_mask = 0u;
    uint32_t part_clear_mask = 0u;
    uint32_t load_full_mask = 0u;
    uint32_t load_s0_mask = 0u;
    for (uint32_t r = 0; r < l_nc; ++r) {
        if (!l_cols[r]) continue;
        if (!scb->did_layered_sync && ((scb->layered_clear_mask & (1u << r)) != 0u)) {
            if (s0_touched) {
                load_s0_mask |= (1u << r);
                part_clear_mask |= (1u << r);
            } else {
                full_clear_mask |= (1u << r);
            }
        } else if (scb->did_layered_sync || scb->layered_col_load_op[r] == VK_ATTACHMENT_LOAD_OP_LOAD) {
            load_full_mask |= (1u << r);
        } else if (s0_touched) {
            load_s0_mask |= (1u << r);
        }
    }

    if ((load_full_mask | load_s0_mask) != 0u) {
        SmXrayGpuScope _xg_li2a(scb, 5, "SyncI2A_Stack(%ux%ux%u f=0x%x s0=0x%x)", l_w, l_h, lc, load_full_mask, load_s0_mask);
        SmImgSyncDispatch cs_jobs[SM_MAX_MRT];
        uint32_t n_cs = 0u;
        uint32_t cs_mask = 0u;
        for (uint32_t r = 0; r < l_nc; ++r) {
            if (!((load_full_mask | load_s0_mask) & (1u << r))) continue;
            SmImage* c = l_cols[r];
            const uint32_t cnt = ((load_s0_mask & (1u << r)) != 0u) ? 1u : lc;
            SmImgSyncDispatch cj{};
            if (sm_try_build_img_sync(dev, c, dev->rast.layered_stack_bda[r], l_cmips[r], l_clbase[r], l_w, l_h, cnt, 1u, cj)) {
                if (g_sm_prof_en) g_sm_prof.sync_i2a.fetch_add(1, std::memory_order_relaxed);
                sm_sync_audit_rec("I2A_CS", c);
                cs_jobs[n_cs++] = cj;
                cs_mask |= (1u << r);
            }
        }
        if (n_cs > 0u) sm_exec_img_sync_batch(scb, cs_jobs, n_cs);
        load_full_mask &= ~cs_mask;
        load_s0_mask   &= ~cs_mask;
        if ((load_full_mask | load_s0_mask) == 0u) {
            // All stack slices copied via compute shader.
        } else {
        VkImageMemoryBarrier pre[SM_MAX_MRT * 2];
        VkImageMemoryBarrier post[SM_MAX_MRT * 2];
        uint32_t npre = 0u, npost = 0u;
        bool any_gen = false;
        for (uint32_t r = 0; r < l_nc; ++r) {
            if (!((load_full_mask | load_s0_mask) & (1u << r))) continue;
            SmImage* c = l_cols[r];
            if (g_sm_prof_en) g_sm_prof.sync_i2a.fetch_add(1, std::memory_order_relaxed);
            sm_sync_audit_rec("I2A", c);
            if (sm_img_always_general(c)) {
                sm_ensure_always_general_inited(scb, c);
                any_gen = true;
                continue;
            }
            const bool is_3d = (c->image_type == VK_IMAGE_TYPE_3D);
            const bool is_s0 = ((load_s0_mask & (1u << r)) != 0u);
            VkImageLayout base_l = scb->did_layered_sync
                ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                : (scb->in_dyn_rendering ? sanitize_layout(scb->dyn_col_layout[r]) : VK_IMAGE_LAYOUT_GENERAL);
            if (is_3d) {
                VkImageLayout sl = (is_s0 || s0_touched) ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : base_l;
                pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    sl, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], 1, 0u, 1u}};
                post[npost++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sl, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], 1, 0u, 1u}};
            } else if (is_s0) {
                pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], 1, l_clbase[r], 1u}};
                post[npost++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], 1, l_clbase[r], 1u}};
            } else if (s0_touched && base_l != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], 1, l_clbase[r], 1u}};
                pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    base_l, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], 1, l_clbase[r] + 1u, lc - 1u}};
                post[npost++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], 1, l_clbase[r], 1u}};
                post[npost++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, base_l,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], 1, l_clbase[r] + 1u, lc - 1u}};
            } else {
                pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                    base_l, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], 1, l_clbase[r], lc}};
                post[npost++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, base_l, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], 1, l_clbase[r], lc}};
            }
        }
        VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
        dev->fn.CmdPipelineBarrier(scb->real_cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, (any_gen || npre == 0u) ? 1u : 0u, (any_gen || npre == 0u) ? &pre_mb : nullptr,
            0, nullptr, npre, npre ? pre : nullptr);
        for (uint32_t r = 0; r < l_nc; ++r) {
            if (!((load_full_mask | load_s0_mask) & (1u << r))) continue;
            SmImage* c = l_cols[r];
            const bool is_3d = (c->image_type == VK_IMAGE_TYPE_3D);
            const uint32_t cnt = ((load_s0_mask & (1u << r)) != 0u) ? 1u : lc;
            VkBufferImageCopy bic{};
            bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l_cmips[r], is_3d ? 0u : l_clbase[r], is_3d ? 1u : cnt};
            bic.imageOffset = {0, 0, is_3d ? (int32_t)l_clbase[r] : 0};
            bic.imageExtent = {l_w, l_h, is_3d ? cnt : 1u};
            VkImageLayout sl = sm_img_always_general(c) ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            dev->fn.CmdCopyImageToBuffer(scb->real_cb, c->real_img, sl, dev->rast.layered_stack_buf[r], 1, &bic);
        }
        VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
        dev->fn.CmdPipelineBarrier(scb->real_cb,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1u, &post_mb, 0, nullptr, npost, npost ? post : nullptr);
        sm_cb_clear_xfer(scb);
        }
    }

    if (full_clear_mask != 0u) {
        sm_begin_pass_clear_mrt(scb, l_cols, nullptr, l_w, l_h * lc, full_clear_mask,
                                scb->layered_clear_words, scb->layered_clear_depth, scb->layered_clear_stencil);
    }
    if (part_clear_mask != 0u) {
        const uint32_t crect[4] = {0u, l_h, l_w, l_h * lc};
        sm_begin_pass_clear_mrt(scb, l_cols, nullptr, l_w, l_h * lc, part_clear_mask,
                                scb->layered_clear_words, scb->layered_clear_depth, scb->layered_clear_stencil, crect);
    }
    return true;
}

void sm_flush_deferred_clear_col0(SmCommandBuffer* scb) {
    if (!scb || !scb->deferred_clear_col0) return;
    scb->deferred_clear_col0 = false;
    SmImage* img0 = scb->deferred_clear_img0;
    scb->deferred_clear_img0 = nullptr;
    if (!img0) return;
    SmImage* cols[SM_MAX_MRT] = {};
    cols[0] = img0;
    uint32_t cwords[SM_MAX_MRT][4] = {};
    memcpy(cwords[0], scb->deferred_clear_words0, 16u);
    sm_begin_pass_clear_mrt(scb, cols, nullptr, scb->deferred_clear_w, scb->deferred_clear_h, 1u, cwords, 1.0f, 0u);
}

void sm_flush_layered_stack(SmCommandBuffer* scb) {
    if (scb && scb->deferred_clear_col0) sm_flush_deferred_clear_col0(scb);
    if (!scb || !scb->layered_stack_active || scb->layered_stack_in_draw) return;
    sm_flush_draw_batch(scb);
    auto* dev = scb->dev;
    const uint32_t w = scb->layered_stack_w;
    const uint32_t h = scb->layered_stack_h;
    const uint32_t lc = scb->layered_stack_lc;
    const uint32_t nc = scb->layered_stack_nc;
    SmXrayGpuScope _xg_la2i(scb, 4, "SyncA2I_Stack(%ux%ux%u nc=%u)", w, h, lc, nc);
    SmImgSyncDispatch cs_jobs[SM_MAX_MRT];
    uint32_t n_cs = 0u;
    for (uint32_t r = 0; r < nc && r < SM_MAX_MRT; ++r) {
        SmImage* c = scb->layered_stack_imgs[r];
        if (!c || !c->real_img) continue;
        SmImgSyncDispatch cj{};
        if (sm_try_build_img_sync(dev, c, dev->rast.layered_stack_bda[r], scb->layered_stack_mips[r], scb->layered_stack_lbases[r], w, h, lc, 0u, cj)) {
            if (!scb->wave_rt_jobs.empty()) sm_wave_flush_if_img(scb, c);
            if (g_sm_prof_en) g_sm_prof.sync_a2i.fetch_add(1, std::memory_order_relaxed);
            sm_sync_audit_rec("A2I_CS", c);
            cs_jobs[n_cs++] = cj;
            c->attach_buf = scb->layered_stack_orig_buf[r];
            c->attach_bda = scb->layered_stack_orig_bda[r];
            c->attach_mip = (int32_t)scb->layered_stack_mips[r];
            c->attach_layer = (int32_t)(scb->layered_stack_lbases[r] + lc - 1u);
            c->attach_dirty = false;
            c->real_img_dirty_external = false;
            scb->layered_stack_imgs[r] = nullptr;
            scb->layered_stack_orig_buf[r] = VK_NULL_HANDLE;
            scb->layered_stack_orig_bda[r] = 0;
        }
    }
    if (n_cs > 0u) sm_exec_img_sync_batch(scb, cs_jobs, n_cs);
    bool any_rem_stack = false;
    for (uint32_t r = 0; r < nc && r < SM_MAX_MRT; ++r) if (scb->layered_stack_imgs[r] && scb->layered_stack_imgs[r]->real_img) any_rem_stack = true;
    if (any_rem_stack) {
    VkImageMemoryBarrier pre[SM_MAX_MRT];
    VkImageMemoryBarrier post[SM_MAX_MRT];
    uint32_t npre = 0u, npost = 0u;
    for (uint32_t r = 0; r < nc && r < SM_MAX_MRT; ++r) {
        SmImage* c = scb->layered_stack_imgs[r];
        if (!c || !c->real_img) continue;
        if (!scb->wave_rt_jobs.empty()) sm_wave_flush_if_img(scb, c);
        if (g_sm_prof_en) g_sm_prof.sync_a2i.fetch_add(1, std::memory_order_relaxed);
        sm_sync_audit_rec("A2I", c);
        if (sm_img_always_general(c)) {
            if (!c->real_layout_inited) {
                pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    0, VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                    c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
                c->real_layout_inited = true;
            }
            continue;
        }
        const bool is_3d = (c->image_type == VK_IMAGE_TYPE_3D);
        const uint32_t mip = scb->layered_stack_mips[r];
        const uint32_t lbase = scb->layered_stack_lbases[r];
        const uint32_t max_l = is_3d ? std::max(1u, c->extent.depth >> mip) : c->array_layers;
        VkImageLayout old_l = (is_3d && (lbase > 0u || lc < max_l)) ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
        pre[npre++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            old_l, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, is_3d ? 0u : lbase, is_3d ? 1u : lc}};
        post[npost++] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            c->real_img, {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, is_3d ? 0u : lbase, is_3d ? 1u : lc}};
    }
    VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1u, &pre_mb, 0, nullptr, npre, npre ? pre : nullptr);
    for (uint32_t r = 0; r < nc && r < SM_MAX_MRT; ++r) {
        SmImage* c = scb->layered_stack_imgs[r];
        if (!c || !c->real_img) continue;
        const bool is_3d = (c->image_type == VK_IMAGE_TYPE_3D);
        const uint32_t mip = scb->layered_stack_mips[r];
        const uint32_t lbase = scb->layered_stack_lbases[r];
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, is_3d ? 0u : lbase, is_3d ? 1u : lc};
        bic.imageOffset = {0, 0, is_3d ? (int32_t)lbase : 0};
        bic.imageExtent = {w, h, is_3d ? lc : 1u};
        VkImageLayout dl = sm_img_always_general(c) ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        dev->fn.CmdCopyBufferToImage(scb->real_cb, dev->rast.layered_stack_buf[r], c->real_img, dl, 1, &bic);
        c->attach_buf = scb->layered_stack_orig_buf[r];
        c->attach_bda = scb->layered_stack_orig_bda[r];
        c->attach_mip = (int32_t)mip;
        c->attach_layer = (int32_t)(lbase + lc - 1u);
        c->attach_dirty = false;
        c->real_img_dirty_external = false;
        scb->layered_stack_imgs[r] = nullptr;
        scb->layered_stack_orig_buf[r] = VK_NULL_HANDLE;
        scb->layered_stack_orig_bda[r] = 0;
    }
    VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    dev->fn.CmdPipelineBarrier(scb->real_cb,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 1u, &post_mb, 0, nullptr, npost, npost ? post : nullptr);
    sm_cb_clear_xfer(scb);
    }
    scb->did_layered_sync = true;
    scb->layered_touched_mask |= (lc >= 64u) ? ~0ULL : ((1ULL << lc) - 1ULL);
    scb->layered_stack_active = false;
    scb->layered_stack_nc = 0;
}

static bool sm_has_pending_sync(SmCommandBuffer* scb, SmImage* img, uint32_t mip, uint32_t lay, bool check_stencil = false) {
    for (const auto& e : scb->pending_syncs)
        if (e.img == img && (check_stencil ? e.stencil : e.color) && e.mip == mip && e.layer == lay) return true;
    return false;
}
void sm_cancel_pending_sync(SmCommandBuffer* scb, SmImage* img, bool color, bool stencil) {
    if (!img || scb->pending_syncs.empty()) return;
    size_t w = 0;
    for (size_t i = 0; i < scb->pending_syncs.size(); ++i) {
        auto& e = scb->pending_syncs[i];
        if (e.img == img) {
            if (color) e.color = false;
            if (stencil) e.stencil = false;
        }
        if (e.color || e.stencil) scb->pending_syncs[w++] = e;
    }
    scb->pending_syncs.resize(w);
}

void sm_mark_pending_sync(SmCommandBuffer* scb, SmImage* img, bool color_or_depth, bool stencil,
                                 uint32_t mip, uint32_t lay, VkImageLayout target_layout, bool defer_barrier) {
    if (!img || img->is_swapchain) return;
    bool add_col = false;
    bool add_stn = false;
    if (color_or_depth && img->real_img && img->attach_buf) {
        if (img->linear_aliased) {
            // v1.3/v1.6/v2.0 Zero-Copy Permanent GENERAL Residency: init layout ONCE; coalesce redundant barriers!
            // On VK_KHR_dynamic_rendering (defer_barrier=true), no implicit external subpass dep exists so
            // let the immediately-following vkCmdPipelineBarrier2 / next draw emit ONE single exact barrier!
            if (!img->real_layout_inited) {
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT};
                VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_img,
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 1, &mb, 0, nullptr, 1, &bar);
                img->real_layout_inited = true;
                scb->cb_comp_for_comp = false; scb->cb_comp_for_xfer = false; sm_cb_clear_xfer(scb); sm_cb_clear_comp_img_track(scb);
            } else if (!defer_barrier) {
                if (scb->cb_xfer_for_comp) emit_xfer_to_compute_barrier(scb);
                else if (scb->cb_comp_for_comp) emit_pure_compute_barrier(scb);
            }
            if (g_sm_prof_en) g_sm_prof.sync_a2i_skip.fetch_add(1, std::memory_order_relaxed);
        } else {
            add_col = true;
        }
    }
    if (stencil && img->has_stencil && img->stencil_buf && img->real_stencil_img) {
        if (img->stencil_linear_aliased) {
            if (!img->stencil_layout_inited) {
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT};
                VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_stencil_img,
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 1, &mb, 0, nullptr, 1, &bar);
                img->stencil_layout_inited = true;
                scb->cb_comp_for_comp = false; scb->cb_comp_for_xfer = false; sm_cb_clear_xfer(scb); sm_cb_clear_comp_img_track(scb);
            } else if (!defer_barrier) {
                if (scb->cb_xfer_for_comp) emit_xfer_to_compute_barrier(scb);
                else if (scb->cb_comp_for_comp) emit_pure_compute_barrier(scb);
            }
            if (g_sm_prof_en) g_sm_prof.sync_a2i_skip.fetch_add(1, std::memory_order_relaxed);
        } else {
            add_stn = true;
        }
    }
    if (!add_col && !add_stn) return;
    for (auto& e : scb->pending_syncs) {
        if (e.img == img) {
            if (e.mip != mip || e.layer != lay) {
                sm_flush_pending_syncs(scb, img);
                break;
            }
            if (add_col) e.color = true;
            if (add_stn) e.stencil = true;
            e.layout = target_layout;
            return;
        }
    }
    scb->pending_syncs.push_back({img, mip, lay, target_layout, add_col, add_stn});
}

void sm_flush_pending_syncs(SmCommandBuffer* scb, SmImage* only_img) {
    if (scb->pending_syncs.empty()) return;
    SmSyncJob jobs[12];
    uint32_t njobs = 0;
    auto flush_jobs = [&]() {
        if (njobs > 0) { sm_sync_attaches_batch(scb, jobs, njobs); njobs = 0; }
    };
    size_t write_i = 0;
    for (size_t i = 0; i < scb->pending_syncs.size(); ++i) {
        auto e = scb->pending_syncs[i];
        SmImage* img = e.img;
        if (!img || (only_img && img != only_img)) {
            if (img && (e.color || e.stencil))
                scb->pending_syncs[write_i++] = e;
            continue;
        }
        uint32_t mw = std::max(1u, img->extent.width >> e.mip);
        uint32_t mh = std::max(1u, img->extent.height >> e.mip);
        if (e.color && img->real_img && img->attach_buf) {
            if (njobs >= 12) flush_jobs();
            jobs[njobs++] = {img->attach_buf, img->real_img, mw, mh, e.mip, e.layer, e.layout, img->image_type == VK_IMAGE_TYPE_3D, img};
        }
        if (e.stencil && img->real_stencil_img && img->stencil_buf) {
            if (njobs >= 12) flush_jobs();
            jobs[njobs++] = {img->stencil_buf, img->real_stencil_img, mw, mh, e.mip, e.layer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false, img};
        }
    }
    scb->pending_syncs.resize(write_i);
    flush_jobs();
}

void sm_sync_image_to_stencil(SmCommandBuffer* scb, SmImage* img, VkImageLayout cur_layout, uint32_t mip, uint32_t layer) {
    if (!img || !img->has_stencil || img->extent.width == 0 || img->extent.height == 0) return;
    sm_ensure_image_stencil_buf(scb->dev, img);
    if (img->stencil_linear_aliased) {
        if (scb->cb_xfer_for_comp) emit_xfer_to_compute_barrier(scb);
        else if (scb->cb_comp_for_comp) emit_pure_compute_barrier(scb);
        img->stencil_dirty = true;
        img->stencil_mip = 0;
        img->stencil_layer = 0;
        return;
    }
    sm_wave_flush_if_img(scb, img);
    if (!img->real_stencil_img || !img->stencil_buf) return;
    auto* dev = scb->dev;
    uint32_t mw = std::max(1u, img->extent.width >> mip);
    uint32_t mh = std::max(1u, img->extent.height >> mip);
    VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
        sanitize_layout(cur_layout), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_stencil_img,
        {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, layer, 1}};
    dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &bar);
    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1};
    bic.imageExtent = {mw, mh, 1};
    dev->fn.CmdCopyImageToBuffer(scb->real_cb, img->real_stencil_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img->stencil_buf, 1, &bic);
    VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    bar.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT; bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; bar.newLayout = sanitize_layout(cur_layout);
    dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 1, &post_mb, 0, nullptr, 1, &bar);
    sm_cb_clear_xfer(scb);
    img->stencil_dirty = true;
    img->stencil_mip = (int32_t)mip;
    img->stencil_layer = (int32_t)layer;
}

void sm_sync_stencil_to_image(SmCommandBuffer* scb, SmImage* img, VkImageLayout target_layout, uint32_t mip, uint32_t layer) {
    if (!img || !img->has_stencil || !img->stencil_buf) return;
    sm_ensure_image_stencil_buf(scb->dev, img);
    if (!img->real_stencil_img) return;
    if (img->stencil_linear_aliased) {
        if (!img->stencil_layout_inited) {
            sm_wave_flush_if_img(scb, img);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT};
            VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_stencil_img,
                {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 1, &mb, 0, nullptr, 1, &bar);
            img->stencil_layout_inited = true;
            scb->cb_comp_for_comp = false; scb->cb_comp_for_xfer = false; sm_cb_clear_xfer(scb); sm_cb_clear_comp_img_track(scb);
        } else if (scb->cb_xfer_for_comp) {
            emit_xfer_to_compute_barrier(scb);
        } else if (scb->cb_comp_for_comp) {
            emit_pure_compute_barrier(scb);
        }
        return;
    }
    sm_wave_flush_if_img(scb, img);
    auto* dev = scb->dev;
    uint32_t mw = std::max(1u, img->extent.width >> mip);
    uint32_t mh = std::max(1u, img->extent.height >> mip);
    VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_TRANSFER_READ_BIT};
    VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img->real_stencil_img,
        {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, layer, 1}};
    dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 1, &pre_mb, 0, nullptr, 1, &bar);
    scb->cb_comp_for_xfer = false;
    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1};
    bic.imageExtent = {mw, mh, 1};
    dev->fn.CmdCopyBufferToImage(scb->real_cb, img->stencil_buf, img->real_stencil_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
    bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; bar.newLayout = sanitize_layout(target_layout);
    dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &bar);
    sm_cb_clear_xfer(scb);
}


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
        if (scb->cb_xfer_for_comp) emit_xfer_to_compute_barrier(scb);
        else if (scb->cb_comp_for_comp) emit_pure_compute_barrier(scb);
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
        scb->dyn_w = std::min(scb->dyn_w, 4096u);
        scb->dyn_h = std::min(scb->dyn_h, 4096u);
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
        !scb->batch.active && !scb->occ_batch.active && scb->blend_mats.empty() && !scb->light_batch.active && !scb->pass_wrote_stn) {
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

