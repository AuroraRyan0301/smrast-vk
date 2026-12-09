// smrast_cmdbuf.cpp — CommandPool/CommandBuffer lifecycle, Barriers, Clears/Blits & Draw recording
#include "smrast_icd_internal.h"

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
        if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_reset_cb(scb);
        sm_release_cb_cluster_extras(scb);
        if (scb->real_cb != VK_NULL_HANDLE) rcbs.push_back(scb->real_cb);
        delete scb;
    }
    if (!rcbs.empty()) dev->fn.FreeCommandBuffers(dev->real_dev, p, (uint32_t)rcbs.size(), rcbs.data());
}
VKAPI_ATTR VkResult VKAPI_CALL sm_BeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo* bi) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_reset_cb(scb);
    sm_release_cb_cluster_extras(scb);
    scb->one_time_submit = (bi != nullptr && (bi->flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT) != 0);
    scb->ran_bindless_comp = false;
    scb->sec_cmds.clear();
    scb->in_render_pass = false;
    scb->in_dyn_rendering = false;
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
    scb->dual_mirror      = false;
    scb->calllog_mirror   = false;
    if (scb->is_secondary) return VK_SUCCESS;
    if (!scb->is_recording) {
        scb->is_recording = true;
        scb->dev->recording_cbs.fetch_add(1, std::memory_order_relaxed);
    }
    VkResult r = scb->dev->fn.BeginCommandBuffer(scb->real_cb, bi);
    if (__builtin_expect(r == VK_SUCCESS && !sm_tap_is_pass2_active() &&
                         ((g_sm_tap_enabled && g_sm_tap_mode.load(std::memory_order_acquire) == 3) ||
                          (g_sm_calllog_enabled && sm_calllog_is_recording())), 0)) {
        if (g_sm_tap_enabled && g_sm_tap_mode.load(std::memory_order_acquire) == 3) scb->dual_mirror = true;
        if (g_sm_calllog_enabled && sm_calllog_is_recording()) scb->calllog_mirror = true;
        scb->is_secondary = true;
        scb->sec_cmds.clear();
    }
    return r;
}
static void sm_flush_pending_syncs(SmCommandBuffer* scb, SmImage* only_img = nullptr);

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
static inline bool sm_wave_job_dep_only_atomic_mono(const SmWaveRtJob& j, uint32_t& out_dir) {
    if (!j.depth_only_atomic || !j.dep_img || !j.eff_dwrite ||
        (j.fine_rflags2 & SM_FINE_F2_LATE_Z) != 0u || (j.fine_rflags & SM_RFLAG_DEPTH_TEST) == 0u)
        return false;
    for (uint32_t r = 0; r < SM_MAX_MRT; ++r)
        if (j.col_imgs[r] != nullptr) return false;
    uint32_t dop = sm_rflag_depth_op(j.fine_rflags);
    if (dop == 1u || dop == 3u) { out_dir = 1u; return true; }
    if (dop == 4u || dop == 6u) { out_dir = 2u; return true; }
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
        uint32_t ada = 0u, adb = 0u;
        if (sm_wave_job_dep_only_atomic_mono(a, ada) && sm_wave_job_dep_only_atomic_mono(b, adb) &&
            a.dep_img == b.dep_img && ada == adb)
            return false; // Opt 15.4: 100% commutative atomicMin/atomicMax depth-only discard FS + shared W.Ovf barriers!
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
static inline uint32_t sm_wave_rp_exclude_mask(const SmCommandBuffer* scb) {
    uint32_t m = scb->wave_rp_mdi_slot_mask;
    if (scb->wave_rp_slot_op   > 0u) m |= (1u << scb->wave_rp_slot_op);
    if (scb->wave_rp_slot_op2  > 0u) m |= (1u << scb->wave_rp_slot_op2);
    if (scb->wave_rp_slot_disc > 0u) m |= (1u << scb->wave_rp_slot_disc);
    return m;
}
// reason_code: 0=generic, 1=img, 2=buf, 3=slot_full, 4=end_cb


static uint32_t sm_wave_alloc_slot(SmCommandBuffer* scb, uint32_t exclude_mask = 0u) {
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

static void sm_wave_flush_if_img(SmCommandBuffer* scb, SmImage* img, const char* tag = "img") {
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

static void sm_wave_flush_if_buf_write(SmCommandBuffer* scb, VkBuffer real_buf,
                                       VkDeviceSize w_off = 0ULL, VkDeviceSize w_end = UINT64_MAX,
                                       const char* tag = "buf", bool require_war = false,
                                       bool allow_ring_pass = false) {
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

static void sm_wave_flush_for_ds(SmCommandBuffer* scb, uint32_t set_mask, const VkDescriptorSet sets[16],
                                 const SmPushDescSet push_descs[16], bool is_compute) {
    if (scb->wave_rt_jobs.empty() || scb->wave_in_flush) return;
    auto* dev = scb->dev;
    bool hit_img = false, hit_buf = false;
    SmImage* dbg_img = nullptr;
    VkBuffer dbg_buf = VK_NULL_HANDLE;
    VkDeviceSize dbg_wo = 0, dbg_we = 0, dbg_ro = 0, dbg_re = 0;
    uint32_t dbg_wb = 0, dbg_wdyn = 0, dbg_wubo = 0;
    // Opt 10.1: Check lock-free ds_fast_cache first so DX12 bindless sets / empty sets skip dev->mtx completely!
    static const bool kOptV10WaveBlDs = (!sm_config().no_opt_v10);
    const bool dx12_bar = kOptV10WaveBlDs && sm_dx12_barrier_sync_enabled();
    uint32_t lock_set_mask = 0u;
    if (kOptV10WaveBlDs) {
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
    } else {
        lock_set_mask = set_mask;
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
        static const bool kOptV9PushHaz = (!sm_config().no_opt_v9);
        for (uint32_t s = 0; s < 16u && !hit_img && !hit_buf; ++s) {
            if (!push_descs[s].active) continue;
            for (size_t wi = 0; wi < push_descs[s].writes.size() && !hit_img && !hit_buf; ++wi) {
                const auto& w = push_descs[s].writes[wi];
                if (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                    w.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                    w.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                    w.descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
                    if (!kOptV9PushHaz || wi >= push_descs[s].sm_imgs.size()) {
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
                    if (!kOptV9PushHaz || wi >= push_descs[s].bufs.size()) {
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
static inline void sm_cb_clear_comp_img_track(SmCommandBuffer* scb) {
    scb->cb_comp_wr_cnt = 0;
    scb->cb_comp_rd_cnt = 0;
    scb->cb_comp_img_unknown = false;
    scb->cb_comp_ssbo_dirty = false;
}
void sm_cb_mark_comp(SmCommandBuffer* scb) {
    scb->cb_comp_for_comp = true;
    scb->cb_comp_for_xfer = true;
    scb->cb_comp_for_ind  = true;
    scb->cb_comp_img_unknown = true;
    scb->cb_comp_ssbo_dirty = true;
}
static inline void sm_cb_mark_comp_tracked_multi(SmCommandBuffer* scb,
                                                 SmImage* const* wr_imgs, const uint16_t* wr_mips, const uint16_t* wr_lays, uint32_t wr_cnt,
                                                 SmImage* const* rd_imgs, uint32_t rd_cnt, bool wrote_ssbo = false) {
    scb->cb_comp_for_comp = true;
    scb->cb_comp_for_xfer = true;
    scb->cb_comp_for_ind  = true;
    if (wrote_ssbo) scb->cb_comp_ssbo_dirty = true;
    if (scb->cb_comp_img_unknown) return;
    for (uint32_t i = 0u; i < wr_cnt; ++i) {
        SmImage* wi = wr_imgs[i];
        if (!wi) continue;
        uint16_t wm = wr_mips ? wr_mips[i] : 0xFFFFu;
        uint16_t wl = wr_lays ? wr_lays[i] : 0xFFFFu;
        bool seen = false;
        for (uint32_t j = 0u; j < scb->cb_comp_wr_cnt; ++j) {
            if (scb->cb_comp_wr_imgs[j].img == wi && scb->cb_comp_wr_imgs[j].mip == wm && scb->cb_comp_wr_imgs[j].lay == wl) {
                seen = true; break;
            }
        }
        if (!seen) {
            if (scb->cb_comp_wr_cnt < 32u) scb->cb_comp_wr_imgs[scb->cb_comp_wr_cnt++] = {wi, wm, wl};
            else { scb->cb_comp_img_unknown = true; return; }
        }
    }
    for (uint32_t i = 0u; i < rd_cnt; ++i) {
        SmImage* ri = rd_imgs[i];
        if (!ri) continue;
        bool seen = false;
        for (uint32_t j = 0u; j < scb->cb_comp_rd_cnt; ++j) {
            if (scb->cb_comp_rd_imgs[j] == ri) { seen = true; break; }
        }
        if (!seen) {
            if (scb->cb_comp_rd_cnt < 64u) scb->cb_comp_rd_imgs[scb->cb_comp_rd_cnt++] = ri;
            else { scb->cb_comp_img_unknown = true; return; }
        }
    }
}
static inline void sm_cb_mark_comp_tracked(SmCommandBuffer* scb, SmImage* wr_img, uint16_t wr_mip, uint16_t wr_lay,
                                           SmImage* const* rd_imgs, uint32_t rd_cnt) {
    sm_cb_mark_comp_tracked_multi(scb, wr_img ? &wr_img : nullptr, &wr_mip, &wr_lay, wr_img ? 1u : 0u, rd_imgs, rd_cnt, false);
}
static inline bool sm_cb_comp_img_sub_overlaps(const SmCommandBuffer::SmCompImgSub& w, SmImage* img,
                                               uint32_t m0, uint32_t mc, uint32_t l0, uint32_t lc) {
    if (w.img != img) return false;
    if (w.mip != 0xFFFFu && (w.mip < m0 || w.mip >= m0 + mc)) return false;
    if (w.lay != 0xFFFFu && (w.lay < l0 || w.lay >= l0 + lc)) return false;
    return true;
}
static inline void sm_cb_clear_xfer_comp(SmCommandBuffer* scb) {
    scb->cb_xfer_for_comp = false;
    scb->cb_xfer_dirty = false;
    scb->cb_xfer_wr_buf_cnt = 0u;
    scb->cb_xfer_img_dirty = false;
    scb->cb_xfer_buf_overflow = false;
}
static inline void sm_cb_clear_xfer(SmCommandBuffer* scb) {
    sm_cb_clear_xfer_comp(scb);
    scb->cb_xfer_for_xfer = false;
}
void sm_cb_mark_xfer(SmCommandBuffer* scb) {
    scb->cb_xfer_for_comp = true;
    scb->cb_xfer_for_xfer = true;
    scb->cb_xfer_for_ind  = true;
    scb->cb_bda_cpy_need_bar = true;
    scb->cb_xfer_dirty = true;
    scb->cb_xfer_img_dirty = true;
}
static inline void sm_cb_mark_xfer_buf(SmCommandBuffer* scb, VkBuffer dst) {
    scb->cb_xfer_for_comp = true;
    scb->cb_xfer_for_xfer = true;
    scb->cb_xfer_for_ind  = true;
    scb->cb_bda_cpy_need_bar = true;
    scb->cb_xfer_dirty = true;
    if (!dst) { scb->cb_xfer_buf_overflow = true; return; }
    for (uint32_t i = 0u; i < scb->cb_xfer_wr_buf_cnt; ++i)
        if (scb->cb_xfer_wr_bufs[i] == dst) return;
    if (scb->cb_xfer_wr_buf_cnt < 8u) scb->cb_xfer_wr_bufs[scb->cb_xfer_wr_buf_cnt++] = dst;
    else scb->cb_xfer_buf_overflow = true;
}
static inline bool sm_cb_xfer_any(const SmCommandBuffer* scb) {
    return scb->cb_xfer_for_comp || scb->cb_xfer_for_xfer || scb->cb_xfer_for_ind || scb->cb_xfer_dirty;
}
static inline void sm_ensure_slot_vis_ready(SmCommandBuffer* scb, uint32_t W, uint32_t H, uint32_t slot_idx) {
    auto* dev = scb->dev;
    auto& S = dev->rast.slot(slot_idx);
    if (W > S.cur_w || H > S.cur_h || S.vis_buf == VK_NULL_HANDLE) {
        if (!sm_ensure_vis_size(dev, W, H, slot_idx)) {
            fprintf(stderr, "[SmRast] ERROR: sm_ensure_vis_size failed (OOM?) slot=%u %ux%u\n", slot_idx, W, H);
            return;
        }
    }
    if (S.vis_buf == VK_NULL_HANDLE || S.tile_count_buf == VK_NULL_HANDLE) return;
    bool need_vis_init = false;
    if (!S.vis_inited) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        if (!S.vis_inited) {
            S.vis_inited = true;
            need_vis_init = true;
        }
    }
    if (need_vis_init) {
        dev->fn.CmdFillBuffer(scb->real_cb, S.vis_buf, 0, VK_WHOLE_SIZE, 0xFFFFFFFFu);
        dev->fn.CmdFillBuffer(scb->real_cb, S.tile_count_buf, 0, VK_WHOLE_SIZE, 0u);
        sm_cb_mark_xfer(scb);
        emit_compute_barrier(scb);
    }
}

static void sm_invalidate_storage_image_attaches(SmDevice* dev);
static void sm_flush_deferred_bar_for_xfer(SmCommandBuffer* scb);
static void sm_flush_deferred_bar_for_ind(SmCommandBuffer* scb);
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
    if (__builtin_expect(scb->dual_mirror || scb->calllog_mirror, 0)) {
        bool do_dual = scb->dual_mirror;
        bool do_cl = scb->calllog_mirror;
        std::vector<SmSecCmd> saved = std::move(scb->sec_cmds);
        scb->sec_cmds.clear();
        scb->is_secondary = false;
        scb->dual_mirror = false;
        scb->calllog_mirror = false;
        sm_replay_cmds_vec(scb, saved);
        if (do_cl) {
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
        if (do_dual) sm_tap_register_dual_cb(scb, std::move(saved));
    }
    if (scb->is_secondary) return VK_SUCCESS;
    sm_flush_draw_batch(scb);
    scb->fast_ind.valid = false;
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
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_reset_cb(scb);
    sm_release_cb_cluster_extras(scb);
    scb->sec_cmds.clear();
    sm_recycle_batch_vec(scb->rp_buckets, scb->rp_bucket_pool);
    sm_recycle_batch_vec(scb->blend_mats, scb->blend_mat_pool);
    scb->rp_last_bk = 0u;
    scb->fast_ind.valid = false;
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
    reinterpret_cast<SmDevice*>(d)->fn.DestroyFence(reinterpret_cast<SmDevice*>(d)->real_dev, f, a);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_ResetFences(VkDevice d, uint32_t n, const VkFence* f) {
    return reinterpret_cast<SmDevice*>(d)->fn.ResetFences(reinterpret_cast<SmDevice*>(d)->real_dev, n, f);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_GetFenceStatus(VkDevice d, VkFence f) {
    if (__builtin_expect(g_sm_tap_enabled, 0) && sm_tap_is_fence_held(f)) return VK_NOT_READY;
    return reinterpret_cast<SmDevice*>(d)->fn.GetFenceStatus(reinterpret_cast<SmDevice*>(d)->real_dev, f);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_WaitForFences(VkDevice d, uint32_t n, const VkFence* f, VkBool32 all, uint64_t t) {
    if (__builtin_expect(g_sm_tap_enabled, 0)) sm_tap_wait_if_fences_held(n, f);
    SM_TRACE("WaitForFences(n=%u, timeout=%llu) enter", n, (unsigned long long)t);
    SM_TRACE_SYNC("WaitForFences(n=%u, f0=%p, all=%u, t=%llu) enter", n, n ? (void*)f[0] : nullptr, (unsigned)all, (unsigned long long)t);
    uint64_t t0 = (g_sm_prof_en || g_sm_tldiag_env) ? sm_prof_now_us() : 0;
    VkResult r = reinterpret_cast<SmDevice*>(d)->fn.WaitForFences(reinterpret_cast<SmDevice*>(d)->real_dev, n, f, all, t);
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
    reinterpret_cast<SmDevice*>(d)->fn.DestroySemaphore(reinterpret_cast<SmDevice*>(d)->real_dev, s, a);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_GetSemaphoreCounterValue(VkDevice d, VkSemaphore s, uint64_t* v) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.GetSemaphoreCounterValue) {
        fprintf(stderr, "[SmRast] ERROR: vkGetSemaphoreCounterValue unsupported by backend device!\n");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkResult r = dev->fn.GetSemaphoreCounterValue(dev->real_dev, s, v);
    if (__builtin_expect(g_sm_tap_enabled && r == VK_SUCCESS && v != nullptr, 0)) {
        *v = sm_tap_clamp_sem_value(s, *v);
    }
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_WaitSemaphores(VkDevice d, const VkSemaphoreWaitInfo* wi, uint64_t t) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.WaitSemaphores) {
        fprintf(stderr, "[SmRast] ERROR: vkWaitSemaphores unsupported by backend device!\n");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (__builtin_expect(g_sm_tap_enabled, 0)) sm_tap_wait_if_sems_held(wi);
    uint64_t wval0 = (wi && wi->semaphoreCount && wi->pValues) ? wi->pValues[0] : 0ull;
    SM_TRACE("WaitSemaphores(n=%u, val0=%llu, timeout=%llu) enter", wi ? wi->semaphoreCount : 0, (unsigned long long)wval0, (unsigned long long)t);
    SM_TRACE_SYNC("WaitSemaphores(n=%u, s0=%p, val0=%llu, t=%llu) enter", wi ? wi->semaphoreCount : 0, (wi && wi->semaphoreCount) ? (void*)wi->pSemaphores[0] : nullptr, (unsigned long long)wval0, (unsigned long long)t);
    uint64_t t0 = (g_sm_prof_en || g_sm_tldiag_env) ? sm_prof_now_us() : 0;
    VkResult r = dev->fn.WaitSemaphores(dev->real_dev, wi, t);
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
static void sm_emit_qadd(SmCommandBuffer* scb, uint64_t bda, uint32_t base_slot, uint32_t mask, const uint32_t vals[16]) {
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
    static const bool kStrictTsFlush = (sm_config().no_opt_v5 || sm_config().strict_ts_flush);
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
    static const bool kStrictTsFlush2 = (sm_config().no_opt_v5 || sm_config().strict_ts_flush);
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
static void sm_begin_pass_clear_mrt(SmCommandBuffer* scb, SmImage* col_imgs[SM_MAX_MRT], SmImage* dep_img,
                                    uint32_t W, uint32_t H, uint32_t clear_mask,
                                    const uint32_t clear_words[SM_MAX_MRT][4], float clear_depth, uint32_t clear_stencil = 0u,
                                    const uint32_t clear_rect[4] = nullptr);
static void sm_sync_attach_to_image(SmCommandBuffer* scb, SmImage* img, VkImageLayout target_layout, uint32_t mip = 0, uint32_t layer = 0);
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
    uint32_t resolve_filter = (si->samples == VK_SAMPLE_COUNT_2_BIT) ? 4u : 1u;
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
    static const bool kNoOptV28Xfer = (sm_config().no_opt_v28_xfer);
    if (kNoOptV28Xfer && !include_indirect) { emit_compute_barrier(scb); return; }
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
static void sm_flush_deferred_bar_for_xfer(SmCommandBuffer* scb) {
    if ((scb->cb_deferred_bar_dst & VK_PIPELINE_STAGE_TRANSFER_BIT) == 0u) return;
    scb->cb_deferred_bar_dst &= ~VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (scb->cb_comp_for_xfer || scb->cb_xfer_for_xfer) emit_compute_barrier(scb);
}
static void sm_flush_deferred_bar_for_ind(SmCommandBuffer* scb) {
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
static void sm_begin_pass_clear_mrt(SmCommandBuffer* scb, SmImage* col_imgs[SM_MAX_MRT], SmImage* dep_img,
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

static void sm_sync_attach_to_image(SmCommandBuffer* scb, SmImage* img, VkImageLayout target_layout, uint32_t mip, uint32_t layer) {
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

struct SmSyncJob {
    VkBuffer src_buf;
    VkImage  dst_img;
    uint32_t mw, mh, mip, layer;
    VkImageLayout target_layout;
    bool is_3d = false;
    SmImage* sm_img = nullptr;
};

static void sm_sync_attaches_batch(SmCommandBuffer* scb, const SmSyncJob* jobs, uint32_t count) {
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
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    VkImageMemoryBarrier pre[12], post[12];
    uint32_t n = std::min(count, 12u);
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

static inline bool sm_layout_needs_image_sync(VkImageLayout lay) {
    return lay == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT ||
           lay == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ||
           lay == VK_IMAGE_LAYOUT_GENERAL ||
           lay == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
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

static void sm_flush_pending_syncs(SmCommandBuffer* scb, SmImage* only_img) {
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

static void sm_sync_image_to_stencil(SmCommandBuffer* scb, SmImage* img, VkImageLayout cur_layout, uint32_t mip = 0, uint32_t layer = 0) {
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

static void sm_sync_stencil_to_image(SmCommandBuffer* scb, SmImage* img, VkImageLayout target_layout, uint32_t mip = 0, uint32_t layer = 0) {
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

static void sm_dispatch_buf_convert(SmCommandBuffer* scb,
                                    VkBuffer src_buf, VkDeviceSize src_off,
                                    VkBuffer dst_buf, VkDeviceSize dst_off,
                                    uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh,
                                    int32_t sx0, int32_t sy0, int32_t dx0, int32_t dy0,
                                    uint32_t copy_w, uint32_t copy_h,
                                    uint32_t sfc, uint32_t dfc,
                                    uint32_t sstride, uint32_t dstride,
                                    bool dst_visible_to_host,
                                    uint32_t lin_mode = 2u);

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

static void sm_sync_dyn_local_read(SmCommandBuffer* scb) {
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
    sm_flush_draw_batch(scb);
    sm_resolve_subpass_attachments(scb);
    if (__builtin_expect(g_sm_tap_enabled, 0) && (g_sm_tap_mode.load(std::memory_order_acquire) != 0 || sm_tap_is_pass2_active())) {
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

// VK_KHR_dynamic_rendering (supports up to 4 MRT Color Attachments + HDR + Mip/Layer Views!)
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
    static const bool kNoOptV5Xrp = (sm_config().no_opt_v5);
    constexpr VkAttachmentLoadOp kDynLoadNonePre = (VkAttachmentLoadOp)1000400000;
    const bool dyn_resuming   = ((ri->flags & VK_RENDERING_RESUMING_BIT) != 0);
    const bool dyn_suspending = ((ri->flags & VK_RENDERING_SUSPENDING_BIT) != 0);
    bool merged_cross_rp = false;
    bool merged_col_wrote[SM_MAX_MRT] = {false};
    bool merged_dep_wrote = false;
    if (scb->rp_buckets_deferred) {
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
            if (dlo == VK_ATTACHMENT_LOAD_OP_CLEAR || (!kNoOptV5Xrp && chk_dep && !chk_dep->linear_aliased && dlo != VK_ATTACHMENT_LOAD_OP_LOAD && dlo != kDynLoadNonePre))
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
            if (kNoOptV5Xrp) {
                if (!chk_dep->linear_aliased || !chk_dep->real_layout_inited) match = false;
            } else if (chk_dep->linear_aliased) {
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
                    (!kNoOptV5Xrp && cimg && !cimg->linear_aliased && clo != VK_ATTACHMENT_LOAD_OP_LOAD && clo != kDynLoadNonePre) ||
                    ri->pColorAttachments[i].resolveImageView != VK_NULL_HANDLE) match = false;
            }
            if (cimg != scb->deferred_rp_cols[i] || cmip != scb->deferred_rp_col_mips[i] || clay != scb->deferred_rp_col_lays[i])
                match = false;
            if (cimg) {
                if (cimg->is_swapchain) match = false;
                else if (kNoOptV5Xrp) {
                    if (!cimg->linear_aliased || !cimg->real_layout_inited) match = false;
                } else if (cimg->linear_aliased) {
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
            merged_cross_rp = true;
            if (g_sm_prof_en) g_sm_prof.wave_cross_rp_merged.fetch_add(1, std::memory_order_relaxed);
        } else {
            scb->rp_buckets_deferred = false;
            if (g_sm_prof_en) g_sm_prof.wave_xrp_nomatch.fetch_add(1, std::memory_order_relaxed);
            if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 80u) {
                fprintf(stderr, "[WaveDiag] XRP_NOMATCH cb=%p nc=%u/%u dep=%p/%p dmip=%u/%u clrD=%d res=%d\n",
                        (void*)scb, chk_nc, scb->deferred_rp_col_cnt, (void*)chk_dep, (void*)scb->deferred_rp_dep,
                        chk_dmip, scb->deferred_rp_dep_mip,
                        (ri->pDepthAttachment ? (int)ri->pDepthAttachment->loadOp : -1), (int)dyn_resuming);
            }
            sm_flush_draw_batch(scb);
        }
    } else {
        sm_flush_draw_batch(scb);
    }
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
    constexpr VkAttachmentLoadOp kDynLoadNone = (VkAttachmentLoadOp)1000400000;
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
    uint32_t clear_mask = 0u; // v0.7: VisBuf & tile_counts are invariant-clean via self-clearing!
    float clear_depth = 1.0f;
    uint32_t clear_stencil = 0u;
    bool got_dim = false;

    // 1. Bind attachment views/images and record same-CB pending-sync freshness before flushing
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
            if (ri->pColorAttachments[i].resolveImageView != VK_NULL_HANDLE) {
                scb->dyn_res_imgs[i] = from_h<SmImageView>(ri->pColorAttachments[i].resolveImageView)->image;
            }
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

    // 2. Flush pending RT->image syncs BEFORE LOAD_OP_LOAD so aliased heap views, bindless
    //    G-Buffer/Shadow/Depth textures, and read-only/feedback attachments always see fresh real_img!
    if (!scb->pending_syncs.empty()) {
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

    // 3. Apply per-attachment loadOp (CLEAR / LOAD / DONT_CARE).
    //    On LOAD_OP_LOAD, always pull from authoritative real_img whenever !has_same_cb_sync
    //    (thread-safe across parallel CB recording, compute writes, and aliased placed-resource heaps!).
    static const bool kNoOptV4Begin = (sm_config().no_opt_v4);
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
                                     (!kNoOptV5Xrp && sm_dx12_barrier_sync_enabled());
            bool resident_ok = (!dyn_resuming && !ci_img->has_mem_alias_overlap && !ci_img->is_swapchain &&
                                col_stor_ok &&
                                ci_img->attach_dirty && ci_img->attach_mip == (int32_t)col_eff_mip[i] &&
                                ci_img->attach_layer == (int32_t)col_eff_lay[i] && !ci_img->real_img_dirty_external &&
                                scb->dev->recording_gfx_cbs.load(std::memory_order_relaxed) <= 1);
            if (!resident_ok) {
                if (nc == 1u && i == 0u && ci_img->direct_storage_ok && !ci_img->linear_aliased &&
                    !ci_img->is_swapchain && scb->dyn_res_imgs[0] == nullptr && scb->cur_view_mask == 0u &&
                    scb->cur_layer_count == 1u && ci_img->image_type == VK_IMAGE_TYPE_2D) {
                    // v2.0 Lazy SyncI2A: defer until a non-direct draw needs attach_buf;
                    // direct imageStore quad/draw writes straight to real_img with 0 SyncI2A & 0 SyncA2I!
                    scb->deferred_i2a_col[0] = true;
                    scb->col_attach_authoritative[0] = false;
                } else {
                    if (!kNoOptV4Begin && n_batch_i2a < SM_MAX_MRT + 1)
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
                if (!kNoOptV4Begin && n_batch_i2a < SM_MAX_MRT + 1)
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
    if (!got_dim) {
        // Attachmentless UAV-only rendering passes often pass maxFramebuffer renderArea (e.g. 32768x32768);
        // keep within pre-allocated 4096x4096 scratch capacity so vis_buf/tile_bins never explode mid-frame!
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
    sm_begin_pass_clear_mrt(scb, scb->dyn_col_imgs, scb->dyn_dep_img, scb->dyn_w, scb->dyn_h, clear_mask, clear_words, clear_depth, clear_stencil);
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
    // v2.0/v5 Pillar A: Cross-RP Batch Coalescing for back-to-back linear_aliased & OPTIMAL Dynamic Rendering passes!
    static const bool kNoOptV5End = (sm_config().no_opt_v5);
    bool can_defer_rp = false;
    bool defer_has_opt = false;
    if (sm_cross_rp_enabled(scb) && !(__builtin_expect(g_sm_tap_enabled, 0) && (g_sm_tap_mode.load(std::memory_order_acquire) != 0 || sm_tap_is_pass2_active())) &&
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
                if (kNoOptV5End || !col->attach_buf || scb->pass_wrote_direct_img[i] || scb->deferred_i2a_col[i]) {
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
                if (kNoOptV5End || !di->attach_buf) can_defer_rp = false;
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
    if (__builtin_expect(g_sm_tap_enabled, 0) && (g_sm_tap_mode.load(std::memory_order_acquire) != 0 || sm_tap_is_pass2_active())) {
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

static void sm_replay_push_descs(SmDevice* dev, VkCommandBuffer real_cb, VkPipelineLayout layout, uint32_t set, SmPushDescSet& pds) {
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

static void sm_restore_app_compute_state(SmCommandBuffer* scb) {
    if (!scb->comp_state_dirty || !scb->cur_comp_pipe || !scb->cur_comp_pipe->real_compute_pipe) return;
    auto* dev = scb->dev;
    auto* pl = scb->cur_comp_pipe->layout;
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, scb->cur_comp_pipe->real_compute_pipe);
    if (pl && pl->real_layout) {
        for (uint32_t s = 0; s < pl->app_dsls.size() && s < 16; ++s) {
            if (scb->comp_set_mask & (1u << s)) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl->real_layout,
                                              s, 1, &scb->comp_sets[s], scb->comp_dyn_counts[s],
                                              scb->comp_dyn_counts[s] ? scb->comp_dyn_offs[s] : nullptr);
            } else if (scb->comp_push_descs[s].active) {
                sm_replay_push_descs(dev, scb->real_cb, pl->real_layout, s, scb->comp_push_descs[s]);
            }
        }
        if (scb->comp_push_size > 0 && !pl->push_ranges.empty()) {
            for (const auto& pr : pl->push_ranges) {
                if (pr.offset < scb->comp_push_size) {
                    uint32_t sz = std::min(pr.size, scb->comp_push_size - pr.offset);
                    if (sz > 0)
                        dev->fn.CmdPushConstants(scb->real_cb, pl->real_layout, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, scb->comp_push_data + pr.offset);
                }
            }
        }
    }
    scb->comp_state_dirty = false;
}
static void sm_invalidate_storage_image_attaches(SmDevice* dev) {
    std::lock_guard<std::mutex> lk(dev->mtx);
    for (SmImage* img : dev->storage_images) {
        if (!img->linear_aliased) {
            img->attach_dirty = false;
            img->real_img_dirty_external = true;
        }
    }
}

static void sm_invalidate_comp_storage_images(SmCommandBuffer* scb) {
    // Opt 26.2: Static SPIR-V proof — compute pipelines with zero OpImageWrite / OpImageTexelPointer
    // can NEVER mutate any VkImage, eliminating dev->mtx locks and false STORAGE RT I2A/A2I syncs!
    static const bool kNoOptV26Img = (sm_config().no_opt_v26_img);
    if (!kNoOptV26Img && scb->cur_comp_pipe && !scb->cur_comp_pipe->writes_storage_img) return;
    auto* dev = scb->dev;
    if (!sm_dx12_barrier_sync_enabled()) {
        sm_invalidate_storage_image_attaches(dev);
        return;
    }
    bool need_all = false;
    std::lock_guard<std::mutex> lk(dev->mtx);
    for (uint32_t s = 0; s < 16u; ++s) {
        if ((scb->comp_set_mask & (1u << s)) && scb->comp_sets[s] != VK_NULL_HANDLE) {
            const auto* dm = sm_find_ds_meta_locked(dev, scb->comp_sets[s]);
            if (dm) {
                if (dm->imgs_overflow) {
                    // DX12 Bindless Heap: multi-threaded CB recording may record LOAD_OP_LOAD on another CB
                    // before EndCommandBuffer runs, so invalidate non-linear_aliased storage images eagerly.
                    need_all = true;
                    break;
                }
                if (dm->has_storage_img && dm->imgs.empty()) { need_all = true; break; }
                for (SmImage* img : dm->imgs) {
                    if (img && (img->usage & VK_IMAGE_USAGE_STORAGE_BIT) && !img->linear_aliased) {
                        img->attach_dirty = false;
                        img->real_img_dirty_external = true;
                    }
                }
            }
        }
        if (scb->comp_push_descs[s].active) {
            for (const auto& w : scb->comp_push_descs[s].writes) {
                if (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) { need_all = true; break; }
            }
            if (need_all) break;
        }
    }
    if (need_all) {
        for (SmImage* img : dev->storage_images) {
            if (!img->linear_aliased) {
                img->attach_dirty = false;
                img->real_img_dirty_external = true;
            }
        }
    }
}

static void sm_flush_comp_bound_syncs(SmCommandBuffer* scb) {
    if (scb->pending_syncs.empty()) return;
    if (!sm_dx12_barrier_sync_enabled()) {
        sm_flush_pending_syncs(scb);
        return;
    }
    // Check bound non-overflowed compute descriptor sets & push descriptors for any image still in pending_syncs.
    // Overflowed DX12 Bindless Heaps rely on vkCmdPipelineBarrier(2) which already flushed every transitioned RT!
    auto* dev = scb->dev;
    bool flush_all = false;
    SmImage* matched[16];
    uint32_t nmatched = 0u;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        for (uint32_t s = 0; s < 16u && !flush_all; ++s) {
            if ((scb->comp_set_mask & (1u << s)) && scb->comp_sets[s] != VK_NULL_HANDLE) {
                const auto* dm = sm_find_ds_meta_locked(dev, scb->comp_sets[s]);
                if (dm) {
                    static const bool kNoOptV13CompSync = (sm_config().no_opt_v13);
                    if (dm->imgs_overflow) {
                        if (kNoOptV13CompSync) { flush_all = true; break; }
                        continue; // DX12 global bindless heap: vkCmdPipelineBarrier(2) already flushed transitioned RTs!
                    }
                    if (dm->has_storage_img && dm->imgs.empty()) { flush_all = true; break; }
                    for (SmImage* im : dm->imgs) {
                        for (const auto& ps : scb->pending_syncs) {
                            if (ps.img == im && (ps.color || ps.stencil)) {
                                if (nmatched < 16u) matched[nmatched++] = im;
                                else flush_all = true;
                                break;
                            }
                        }
                        if (flush_all) break;
                    }
                }
            }
            if (!flush_all && scb->comp_push_descs[s].active) {
                for (const auto& w : scb->comp_push_descs[s].writes) {
                    if (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                        w.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                        w.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                        w.descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
                        flush_all = true; break;
                    }
                }
            }
        }
    }
    if (flush_all) {
        sm_flush_pending_syncs(scb);
        return;
    }
    if (nmatched == 0u) return;
    SmSyncJob jobs[12];
    uint32_t njobs = 0u;
    auto flush_jobs = [&]() { if (njobs > 0u) { sm_sync_attaches_batch(scb, jobs, njobs); njobs = 0u; } };
    for (auto& e : scb->pending_syncs) {
        if (!e.img || (!e.color && !e.stencil)) continue;
        bool hit = false;
        for (uint32_t m = 0; m < nmatched; ++m) if (matched[m] == e.img) { hit = true; break; }
        if (!hit) continue;
        uint32_t mw = std::max(1u, e.img->extent.width >> e.mip);
        uint32_t mh = std::max(1u, e.img->extent.height >> e.mip);
        if (e.color && e.img->real_img && e.img->attach_buf) {
            if (njobs >= 12u) flush_jobs();
            jobs[njobs++] = {e.img->attach_buf, e.img->real_img, mw, mh, e.mip, e.layer, e.layout, e.img->image_type == VK_IMAGE_TYPE_3D, e.img};
            e.color = false;
        }
        if (e.stencil && e.img->real_stencil_img && e.img->stencil_buf) {
            if (njobs >= 12u) flush_jobs();
            jobs[njobs++] = {e.img->stencil_buf, e.img->real_stencil_img, mw, mh, e.mip, e.layer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false, e.img};
            e.stencil = false;
        }
    }
    size_t w = 0;
    for (auto& e : scb->pending_syncs) if (e.color || e.stencil) scb->pending_syncs[w++] = e;
    scb->pending_syncs.resize(w);
    flush_jobs();
}

// Pure-Compute VK_EXT_conditional_rendering for App Compute Dispatches (zero hardware predication -> zero Hopper Xid 13!)
static void sm_emit_cond_dispatch(SmCommandBuffer* scb, bool is_indirect,
                                  uint32_t x, uint32_t y, uint32_t z,
                                  VkBuffer ind_buf, VkDeviceSize ind_off) {
    auto* dev = scb->dev;
    auto& S0 = dev->rast.slot(0u);
    VkBuffer cbufs[7] = {
        is_indirect ? ind_buf : dev->rast.dummy_buf,
        dev->rast.vs_ubo_buf, S0.tile_count_buf, S0.ind_disp_buf,
        dev->rast.dummy_buf, scb->cond_render_buf->real_buf, dev->rast.mega_meta_buf
    };
    uint64_t key = sm_hash_bufs(cbufs, 7);
    VkDescriptorSet cds = VK_NULL_HANDLE;
    {
        std::unique_lock<std::shared_mutex> lk(dev->rast.ds_pool_mtx);
        auto& cache = dev->rast.ind_prep_ds_cache;
        auto it = cache.find(key);
        if (it != cache.end()) {
            cds = it->second;
        } else {
            if (cache.size() >= SmRasterEngine::MAX_DS_RING / 2) {
                cache.clear();
                dev->rast.ds_cache_gen.fetch_add(1, std::memory_order_release);
            }
            cds = dev->rast.ind_prep_ds[dev->rast.ind_cursor % dev->rast.ind_prep_ds.size()];
            dev->rast.ind_cursor++;
            VkDescriptorBufferInfo bi[7];
            VkWriteDescriptorSet ws[7];
            for (uint32_t k = 0; k < 7u; ++k) {
                bi[k] = {cbufs[k], 0, VK_WHOLE_SIZE};
                ws[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, cds, k, 0, 1,
                         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[k]};
            }
            dev->fn.UpdateDescriptorSets(dev->real_dev, 7, ws, 0, nullptr);
            cache[key] = cds;
        }
    }
    emit_compute_barrier(scb);
    uint32_t cond_w_off = ((uint32_t)(scb->cond_render_off >> 2) & 0x3FFFFFFFu) |
                          0x80000000u | (scb->cond_render_inverted ? 0x40000000u : 0u);
    struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } ipc = {
        is_indirect ? (uint32_t)(ind_off >> 2) : x,
        is_indirect ? 0u : y,
        is_indirect ? 0u : z,
        is_indirect ? 1u : 0u,
        0u, 0u, 0u, 0xFFFFFFFFu, 0u, 0xFFFFFFFCu, cond_w_off
    };
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &cds, 0, nullptr);
    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
    dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
    dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    scb->comp_state_dirty = true;
    sm_restore_app_compute_state(scb);
    dev->fn.CmdDispatchIndirect(scb->real_cb, S0.ind_disp_buf, 4144u * 4u);
}

// Native H20 Compute & Transfer commands pass 100% straight through!
VKAPI_ATTR void VKAPI_CALL sm_CmdDispatch(VkCommandBuffer cb, uint32_t x, uint32_t y, uint32_t z) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::DISPATCH;
        c.u[0] = x; c.u[1] = y; c.u[2] = z;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_dispatch(scb, x, y, z, 0, 0);
    bool had_def_rp = scb->rp_buckets_deferred;
    if (scb->rp_buckets_deferred) {
        scb->rp_buckets_deferred = false;
        if (g_sm_prof_en) g_sm_prof.wave_xrp_disp.fetch_add(1, std::memory_order_relaxed);
        if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 80u) {
            fprintf(stderr, "[WaveDiag] XRP_DISP(%u,%u,%u) cb=%p dep=%p %ux%u\n",
                    x, y, z, (void*)scb, (void*)scb->deferred_rp_dep, scb->deferred_rp_w, scb->deferred_rp_h);
        }
    }
    sm_flush_draw_batch(scb);
    sm_wave_flush_for_ds(scb, scb->comp_set_mask, scb->comp_sets, scb->comp_push_descs, true);
    sm_flush_comp_bound_syncs(scb);
    if (scb->cb_xfer_for_comp || scb->cb_xfer_dirty) emit_xfer_to_compute_barrier(scb, false); // Opt 28.1 + Wave 3I
    else if (had_def_rp && scb->cb_comp_for_comp) emit_pure_compute_barrier(scb);
    sm_restore_app_compute_state(scb);
    if (g_sm_prof_en) g_sm_prof.app_dispatches.fetch_add(1, std::memory_order_relaxed);
    SM_TRACE("CmdDispatch(%u,%u,%u)", x, y, z);
    SM_XRAY("CmdDispatch(%u,%u,%u)", x, y, z);
    SM_GRAPH("APP_CS(cb=%p %u,%u,%u)", (void*)scb, x, y, z);
    {
        SmXrayGpuScope _xg_cs(scb, 3, "AppCS(%u,%u,%u p=%p)", x, y, z, (void*)scb->cur_comp_pipe);
        if (scb->cond_render_active && scb->cond_render_buf && scb->cond_render_buf->real_buf) {
            sm_emit_cond_dispatch(scb, false, x, y, z, VK_NULL_HANDLE, 0);
        } else {
            scb->dev->fn.CmdDispatch(scb->real_cb, x, y, z);
        }
    }
    if (scb->active_pstats_qp && scb->active_pstats_qp->occ_bda != 0ULL &&
        (scb->active_pstats_qp->pstats_flags & VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT) != 0u) {
        uint64_t wg_sz = 1ULL;
        if (scb->cur_comp_pipe) {
            wg_sz = (uint64_t)std::max(1u, scb->cur_comp_pipe->comp_local_size[0]) *
                    (uint64_t)std::max(1u, scb->cur_comp_pipe->comp_local_size[1]) *
                    (uint64_t)std::max(1u, scb->cur_comp_pipe->comp_local_size[2]);
        }
        uint64_t invs = (uint64_t)x * (uint64_t)y * (uint64_t)z * wg_sz;
        uint32_t qvals[16] = {};
        qvals[10] = (uint32_t)std::min<uint64_t>(invs, UINT32_MAX);
        sm_emit_qadd(scb, scb->active_pstats_qp->occ_bda, scb->active_pstats_idx * 16u, (1u << 10u), qvals);
    }
    // Wave 3D-3: Track AppCS image/SSBO footprint in RG hazard tracker instead of poisoning cb_comp_img_unknown!
    {
        static const bool kNoRgBarElideCs = (sm_config().no_rg_barrier_elide);
        bool cs_rg_ok = (!kNoRgBarElideCs && !scb->cond_render_active && !scb->cb_comp_img_unknown);
        bool cs_wr_ssbo = (scb->cur_comp_pipe && scb->cur_comp_pipe->bda_write_mode != 0u);
        SmImage* cs_wr_imgs[16];
        uint16_t cs_wr_mips[16], cs_wr_lays[16];
        uint32_t cs_wr_cnt = 0u;
        SmImage* cs_rd_imgs[32];
        uint32_t cs_rd_cnt = 0u;
        if (cs_rg_ok) {
            std::lock_guard<std::mutex> dlk(scb->dev->mtx);
            for (uint32_t s = 0u; s < 16u && cs_rg_ok; ++s) {
                if (scb->comp_push_descs[s].active) { cs_rg_ok = false; break; }
                if (!(scb->comp_set_mask & (1u << s)) || !scb->comp_sets[s]) continue;
                const auto* dm = sm_find_ds_meta_locked(scb->dev, scb->comp_sets[s]);
                if (!dm || dm->imgs_overflow || (dm->has_storage_img && dm->imgs.empty())) { cs_rg_ok = false; break; }
                if (dm->bufs_overflow) cs_wr_ssbo = true;
                else {
                    for (const auto& br : dm->bufs) if (br.writable) { cs_wr_ssbo = true; break; }
                }
                for (SmImage* im : dm->imgs) {
                    if (!im) continue;
                    if (im->has_mem_alias_overlap) { cs_rg_ok = false; break; }
                    if (dm->has_storage_img && (im->usage & VK_IMAGE_USAGE_STORAGE_BIT)) {
                        if (cs_wr_cnt < 16u) { cs_wr_imgs[cs_wr_cnt] = im; cs_wr_mips[cs_wr_cnt] = 0xFFFFu; cs_wr_lays[cs_wr_cnt] = 0xFFFFu; cs_wr_cnt++; }
                        else { cs_rg_ok = false; break; }
                    }
                    if (cs_rd_cnt < 32u) cs_rd_imgs[cs_rd_cnt++] = im;
                    else { cs_rg_ok = false; break; }
                }
            }
        }
        if (cs_rg_ok) sm_cb_mark_comp_tracked_multi(scb, cs_wr_imgs, cs_wr_mips, cs_wr_lays, cs_wr_cnt, cs_rd_imgs, cs_rd_cnt, cs_wr_ssbo);
        else          sm_cb_mark_comp(scb);
    }
    if (scb->cur_comp_pipe && scb->cur_comp_pipe->bda_write_mode != 0u &&
        scb->dev->idx_cache_any_bda_queried.load(std::memory_order_acquire)) {
        const uint8_t bmode = scb->cur_comp_pipe->bda_write_mode;
        bool any_push_d = false;
        for (uint32_t s = 0; s < 16u; ++s) if (scb->comp_push_descs[s].active) { any_push_d = true; break; }
        bool handled_exact = false;
        if ((bmode == 1u || (scb->comp_set_mask == 0u && !any_push_d)) && scb->comp_push_size >= 8u) {
            // Static SPIR-V proof (mode==1) or zero bound descriptor sets: BDA target can ONLY come from push constants!
            // Bump ONLY the specific index buffer(s) whose BDA range matches, leaving all untouched static slabs L2-hot!
            std::vector<SmBuffer*> hit_bufs;
            {
                std::lock_guard<std::mutex> lk(scb->dev->mtx);
                for (uint32_t off = 0u; off + 8u <= scb->comp_push_size; off += 4u) {
                    uint64_t va = 0;
                    memcpy(&va, scb->comp_push_data + off, 8u);
                    if (va < 0x10000ULL) continue;
                    for (SmBuffer* ib : scb->dev->idx_cache_bufs) {
                        if (ib && ib->idx_cache_eligible.load(std::memory_order_relaxed) &&
                            ib->bda_addr != 0ULL && va >= ib->bda_addr && va < ib->bda_addr + ib->size) {
                            if (std::find(hit_bufs.begin(), hit_bufs.end(), ib) == hit_bufs.end()) hit_bufs.push_back(ib);
                        }
                    }
                }
            }
            for (SmBuffer* ib : hit_bufs) sm_bump_idx_cache_gen(scb->dev, ib, scb);
            handled_exact = true;
        }
        if (!handled_exact) {
            scb->dev->bda_write_epoch.fetch_add(1, std::memory_order_release);
        }
    }
    sm_invalidate_comp_storage_images(scb);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdDispatchIndirect(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::DISPATCH_IND;
        c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = o;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    bool had_def_rp_ind = scb->rp_buckets_deferred;
    if (scb->rp_buckets_deferred) {
        scb->rp_buckets_deferred = false;
        if (g_sm_prof_en) g_sm_prof.wave_xrp_disp.fetch_add(1, std::memory_order_relaxed);
        if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 120u) {
            std::string wbufs;
            {
                std::lock_guard<std::mutex> lk(scb->dev->mtx);
                for (uint32_t s = 0; s < 16u; ++s) {
                    if (!(scb->comp_set_mask & (1u << s)) || !scb->comp_sets[s]) continue;
                    const auto* dm = sm_find_ds_meta_locked(scb->dev, scb->comp_sets[s]);
                    if (!dm) continue;
                    for (const auto& br : dm->bufs) {
                        if (!br.writable) continue;
                        char tmp[96];
                        snprintf(tmp, sizeof(tmp), " %p[b%u:%llu..%llu)", (void*)br.buf, br.binding,
                                 (unsigned long long)br.off, (unsigned long long)br.end);
                        wbufs += tmp;
                    }
                }
            }
            uint64_t ib0 = 0ULL;
            uint32_t io_min = UINT32_MAX, io_max = 0u, tot_d = 0u;
            for (const auto& bk : scb->rp_buckets) {
                for (const auto& d : bk.draws) {
                    tot_d++;
                    if (d.is_indirect) {
                        if (!ib0) ib0 = d.ind_buf_bda;
                        if (d.ind_w_off != 0xFFFFFFFFu) {
                            uint32_t bo = d.ind_w_off * 4u;
                            if (bo < io_min) io_min = bo;
                            if (bo + 20u > io_max) io_max = bo + 20u;
                        }
                    }
                }
            }
            fprintf(stderr, "[WaveDiag] XRP_DISP_IND(off=%llu) cb=%p dep=%p %ux%u bk=%zu d=%u ind0=0x%llx[%u..%u) wr_cs=%s\n",
                    (unsigned long long)o, (void*)scb, (void*)scb->deferred_rp_dep, scb->deferred_rp_w, scb->deferred_rp_h,
                    scb->rp_buckets.size(), tot_d, (unsigned long long)ib0, io_min == UINT32_MAX ? 0u : io_min, io_max,
                    wbufs.empty() ? "none" : wbufs.c_str());
        }
    }
    sm_flush_draw_batch(scb);
    sm_wave_flush_for_ds(scb, scb->comp_set_mask, scb->comp_sets, scb->comp_push_descs, true);
    sm_flush_comp_bound_syncs(scb);
    if (scb->cb_xfer_for_comp || scb->cb_xfer_dirty) emit_xfer_to_compute_barrier(scb, true);
    else if (had_def_rp_ind && scb->cb_comp_for_comp) emit_pure_compute_barrier(scb);
    sm_flush_deferred_bar_for_ind(scb);
    sm_restore_app_compute_state(scb);
    if (g_sm_prof_en) g_sm_prof.app_dispatches.fetch_add(1, std::memory_order_relaxed);
    {
        SmXrayGpuScope _xg_csi(scb, 3, "AppCSInd(off=%llu p=%p)", (unsigned long long)o, (void*)scb->cur_comp_pipe);
        if (scb->cond_render_active && scb->cond_render_buf && scb->cond_render_buf->real_buf) {
            sm_emit_cond_dispatch(scb, true, 0, 0, 0, from_h<SmBuffer>(b)->real_buf, o);
        } else {
            scb->dev->fn.CmdDispatchIndirect(scb->real_cb, from_h<SmBuffer>(b)->real_buf, o);
        }
    }
    sm_cb_mark_comp(scb);
    if (scb->cur_comp_pipe && scb->cur_comp_pipe->bda_write_mode != 0u &&
        scb->dev->idx_cache_any_bda_queried.load(std::memory_order_acquire)) {
        scb->dev->bda_write_epoch.fetch_add(1, std::memory_order_release);
    }
    sm_invalidate_comp_storage_images(scb);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyBuffer(VkCommandBuffer cb, VkBuffer s, VkBuffer d, uint32_t n, const VkBufferCopy* r) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        if (n > 0 && r) {
            SmSecCmd c{}; c.type = SmSecCmd::COPY_BUF;
            c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d; c.u[0] = n;
            c.blob.resize(n * sizeof(VkBufferCopy));
            memcpy(c.blob.data(), r, n * sizeof(VkBufferCopy));
            scb->sec_cmds.push_back(std::move(c));
        }
        return;
    }
    if (scb->rp_buckets_deferred) {
        scb->rp_buckets_deferred = false;
        if (g_sm_prof_en) g_sm_prof.wave_xrp_cpy.fetch_add(1, std::memory_order_relaxed);
        sm_flush_draw_batch(scb);
        emit_compute_barrier(scb);
    }
    if (g_sm_prof_en) g_sm_prof.copies.fetch_add(1, std::memory_order_relaxed);
    auto* sb = from_h<SmBuffer>(s);
    auto* db = from_h<SmBuffer>(d);
    if (__builtin_expect(g_sm_calllog_enabled, 0) && n > 0 && r) sm_calllog_on_copy_buf(scb, sb->real_buf, db->real_buf, n, r);
    const bool allow_ring_pass = (sb != db);
    if (!scb->wave_rt_jobs.empty() && n > 0 && r) {
        for (uint32_t k = 0; k < n && !scb->wave_rt_jobs.empty(); ++k)
            sm_wave_flush_if_buf_write(scb, db->real_buf, r[k].dstOffset, r[k].dstOffset + r[k].size, "copybuf", true, allow_ring_pass);
    } else {
        sm_wave_flush_if_buf_write(scb, db->real_buf, 0ULL, UINT64_MAX, "copybuf", true, false);
    }
    if (n > 0 && r) {
        for (uint32_t k = 0; k < n; ++k)
            sm_bump_idx_cache_gen_range(scb->dev, db, r[k].dstOffset, r[k].size);
    } else {
        sm_bump_idx_cache_gen(scb->dev, db, scb);
    }
    // Opt 29.1: Hopper Native Vectorized BDA Compute Buffer Copy — executes small/medium buffer copies
    // directly on Hopper SMs (100% L2-hot, ZERO GR<->CE Copy-Engine round-trips & L2 flushes, 100% bit-exact!).
    static const bool kNoOptV29Copy = (sm_config().no_opt_v29_copy);
    if (!kNoOptV29Copy && n >= 1u && n <= 8u && r != nullptr &&
        sb && db && sb->bda_addr != 0ULL && db->bda_addr != 0ULL &&
        (sb != db || n == 1u) && scb->dev->hopper.ready && scb->dev->hopper.fn_bda_copy_buf) {
        bool can_bda_cpy = true;
        uint64_t tot_cpy = 0ULL;
        for (uint32_t k = 0; k < n; ++k) {
            if (r[k].size == 0ULL || r[k].size > 1048576ULL ||
                r[k].srcOffset > sb->size || r[k].size > sb->size - r[k].srcOffset ||
                r[k].dstOffset > db->size || r[k].size > db->size - r[k].dstOffset) {
                can_bda_cpy = false; break;
            }
            if (sb == db) {
                const uint64_t s0 = r[k].srcOffset, s1 = s0 + r[k].size;
                const uint64_t d0 = r[k].dstOffset, d1 = d0 + r[k].size;
                if (!(s1 <= d0 || d1 <= s0)) { can_bda_cpy = false; break; }
            }
            tot_cpy += r[k].size;
        }
        if (can_bda_cpy && n > 1u) {
            for (uint32_t i = 0; i < n && can_bda_cpy; ++i) {
                const uint64_t a0 = r[i].dstOffset, a1 = a0 + r[i].size;
                for (uint32_t j = i + 1u; j < n; ++j) {
                    const uint64_t b0 = r[j].dstOffset, b1 = b0 + r[j].size;
                    if (!(a1 <= b0 || b1 <= a0)) { can_bda_cpy = false; break; }
                }
            }
        }
        if (can_bda_cpy && tot_cpy <= 2097152ULL) {
            if (scb->cb_bda_cpy_need_bar || scb->cb_xfer_for_comp) {
                emit_compute_ready_barrier(scb);
                scb->cb_bda_cpy_need_bar = false;
            }
            {
                SmXrayGpuScope _xg_cb(scb, 6, "CopyBufBDA(n=%u b=%llu)", n, (unsigned long long)tot_cpy);
                for (uint32_t k = 0; k < n; ++k) {
                    sm_hopper_try_bda_copy_buf(scb, sb->bda_addr + r[k].srcOffset, db->bda_addr + r[k].dstOffset, r[k].size);
                }
            }
            sm_cb_mark_comp(scb);
            scb->cb_comp_emulated_xfer = true;
            scb->comp_state_dirty = true;
            return;
        }
    }
    sm_flush_deferred_bar_for_xfer(scb);
    {
        uint64_t tot_b = 0;
        if (g_sm_xray_frames.load(std::memory_order_relaxed) > 0 && r)
            for (uint32_t k = 0; k < n; ++k) tot_b += r[k].size;
        SmXrayGpuScope _xg_cb(scb, 6, "CopyBuf(n=%u b=%llu)", n, (unsigned long long)tot_b);
        scb->dev->fn.CmdCopyBuffer(scb->real_cb, sb->real_buf, db->real_buf, n, r);
    }
    sm_cb_mark_xfer_buf(scb, db->real_buf);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t n, const VkImageCopy* r) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        if (n > 0 && r) {
            SmSecCmd c{}; c.type = SmSecCmd::COPY_IMG;
            c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d;
            c.u[0] = (uint32_t)sl; c.u[1] = (uint32_t)dl; c.u[2] = n;
            c.blob.resize(n * sizeof(VkImageCopy));
            memcpy(c.blob.data(), r, n * sizeof(VkImageCopy));
            scb->sec_cmds.push_back(std::move(c));
        }
        return;
    }
    sm_flush_draw_batch(scb);
    sm_flush_deferred_bar_for_xfer(scb);
    auto* si = from_h<SmImage>(s);
    auto* di = from_h<SmImage>(d);
    sm_wave_flush_if_img(scb, si);
    sm_wave_flush_if_img(scb, di);
    sm_flush_pending_syncs(scb);
    sm_cancel_pending_sync(scb, di, true, false);
    SM_TRACE("CopyImage(s=%ux%u f=%d sc=%d ad=%d -> d=%ux%u f=%d sc=%d)",
             si->extent.width, si->extent.height, (int)si->format, (int)si->is_swapchain, (int)si->attach_dirty,
             di->extent.width, di->extent.height, (int)di->format, (int)di->is_swapchain);
    bool copy_stencil = (si->has_stencil && di->has_stencil && n > 0 && r &&
                         (r[0].srcSubresource.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT));
    bool copy_depth_or_color = (!si->has_stencil || n == 0 || !r ||
                                (r[0].srcSubresource.aspectMask & (VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT)));
    if (copy_stencil && si->stencil_buf && si->extent.width == di->extent.width && si->extent.height == di->extent.height) {
        sm_ensure_image_stencil_buf(scb->dev, di);
        if (di->stencil_buf) {
            emit_compute_barrier(scb);
            VkBufferCopy sbc{0, 0, (VkDeviceSize)si->extent.width * si->extent.height * 4u};
            scb->dev->fn.CmdCopyBuffer(scb->real_cb, si->stencil_buf, di->stencil_buf, 1, &sbc);
            di->stencil_dirty = true;
            sm_sync_stencil_to_image(scb, di, dl, r[0].dstSubresource.mipLevel, r[0].dstSubresource.baseArrayLayer);
        }
    }
    if (!copy_depth_or_color) return;
    uint32_t si_st = si->linear_aliased ? si->row_stride_px : si->extent.width;
    uint32_t di_st = di->linear_aliased ? di->row_stride_px : di->extent.width;
    std::vector<VkImageCopy> scaled_r;
    if (n > 0 && r && (si->msaa_scale > 1u || di->msaa_scale > 1u)) {
        scaled_r.assign(r, r + n);
        uint32_t sm = si->msaa_scale, dm = di->msaa_scale;
        for (auto& c : scaled_r) {
            c.srcOffset.x *= (int32_t)sm; c.srcOffset.y *= (int32_t)sm;
            c.dstOffset.x *= (int32_t)dm; c.dstOffset.y *= (int32_t)dm;
            c.extent.width  *= std::max(sm, dm);
            c.extent.height *= std::max(sm, dm);
        }
        r = scaled_r.data();
    }
    bool full_mip0_copy = (n == 1 && r &&
                           r[0].srcSubresource.mipLevel == 0 && r[0].dstSubresource.mipLevel == 0 &&
                           r[0].srcSubresource.baseArrayLayer == 0 && r[0].dstSubresource.baseArrayLayer == 0 &&
                           r[0].srcSubresource.layerCount == 1 && r[0].dstSubresource.layerCount == 1 &&
                           r[0].srcOffset.x == 0 && r[0].srcOffset.y == 0 &&
                           r[0].dstOffset.x == 0 && r[0].dstOffset.y == 0 &&
                           r[0].extent.width == si->extent.width && r[0].extent.height == si->extent.height &&
                           si->attach_mip == 0 && si->attach_layer == 0);
    // Only bypass real_img via attach_buf when source is swapchain (no real_img) or linear_aliased (shared memory).
    // For all other images, real_img is authoritative after sm_flush_pending_syncs(scb)!
    bool si_buf_authoritative = (si->is_swapchain || si->linear_aliased);
    if (full_mip0_copy && si_buf_authoritative && si->attach_buf && di->attach_buf && si->format == di->format &&
        si->extent.width == di->extent.width && si->extent.height == di->extent.height) {
        if (si_st == di_st) {
            emit_compute_barrier(scb);
            uint32_t bpp = si->is_depth ? 4u : sm_format_bpp(si->format);
            VkDeviceSize csz = si->linear_aliased ? (si->row_pitch_bytes * si->extent.height)
                                                  : ((VkDeviceSize)si->extent.width * si->extent.height * bpp);
            VkBufferCopy bc{0, 0, csz};
            scb->dev->fn.CmdCopyBuffer(scb->real_cb, si->attach_buf, di->attach_buf, 1, &bc);
            sm_cb_mark_xfer(scb);
            di->attach_dirty = true;
            if (di->is_depth) di->hiz_valid = false;
            sm_sync_attach_to_image(scb, di, dl);
            return;
        }
        if (si->linear_aliased && si->real_img && di->is_swapchain) {
            sm_sync_attach_to_image(scb, si, VK_IMAGE_LAYOUT_GENERAL);
            emit_compute_barrier(scb);
            VkBufferImageCopy bic{};
            bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            bic.imageExtent = {si->extent.width, si->extent.height, 1};
            scb->dev->fn.CmdCopyImageToBuffer(scb->real_cb, si->real_img, VK_IMAGE_LAYOUT_GENERAL, di->attach_buf, 1, &bic);
            sm_cb_mark_xfer(scb);
            di->attach_dirty = true;
            return;
        }
    }
    if (si->real_img && di->is_swapchain && di->attach_buf && n > 0 && r) {
        if (si->linear_aliased) sm_sync_attach_to_image(scb, si, VK_IMAGE_LAYOUT_GENERAL);
        else sm_ensure_always_general_inited(scb, si);
        emit_compute_barrier(scb);
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, r[0].srcSubresource.mipLevel, r[0].srcSubresource.baseArrayLayer, 1};
        bic.imageOffset = r[0].srcOffset;
        bic.imageExtent = r[0].extent;
        scb->dev->fn.CmdCopyImageToBuffer(scb->real_cb, si->real_img, sm_img_always_general(si) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(sl), di->attach_buf, 1, &bic);
        sm_cb_mark_xfer(scb);
        di->attach_dirty = true;
        return;
    }
    if (si->real_img && di->real_img) {
        if (si->linear_aliased) sm_sync_attach_to_image(scb, si, VK_IMAGE_LAYOUT_GENERAL);
        else sm_ensure_always_general_inited(scb, si);
        if (di->linear_aliased && !di->real_layout_inited) sm_sync_attach_to_image(scb, di, VK_IMAGE_LAYOUT_GENERAL);
        else sm_ensure_always_general_inited(scb, di);
        if (si->linear_aliased || di->linear_aliased) emit_compute_barrier(scb);
        std::vector<VkImageCopy> mr(r, r + n);
        for (auto& c : mr) {
            if (si->is_depth) c.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            if (di->is_depth) c.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        }
        scb->dev->fn.CmdCopyImage(scb->real_cb, si->real_img, sm_img_always_general(si) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(sl),
                                  di->real_img, sm_img_always_general(di) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(dl), n, mr.data());
        sm_cb_mark_xfer(scb);
        if (di->linear_aliased) { di->attach_dirty = true; di->real_layout_inited = true; emit_compute_barrier(scb); return; }
        di->real_img_dirty_external = true;
    }
    if (di->attach_buf && di->real_img) {
        if (n == 1 && r && (r[0].dstSubresource.mipLevel == 0 && r[0].dstSubresource.baseArrayLayer == 0 &&
                            (di->image_type != VK_IMAGE_TYPE_3D || r[0].dstOffset.z == 0))) {
            sm_sync_image_to_attach(scb, di, dl, 0, 0);
            di->real_img_dirty_external = false;
        } else {
            di->attach_dirty = false;
            di->real_img_dirty_external = true;
        }
    }
}
static void sm_dispatch_buf_convert(SmCommandBuffer* scb,
                                    VkBuffer src_buf, VkDeviceSize src_off,
                                    VkBuffer dst_buf, VkDeviceSize dst_off,
                                    uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh,
                                    int32_t sx0, int32_t sy0, int32_t dx0, int32_t dy0,
                                    uint32_t copy_w, uint32_t copy_h,
                                    uint32_t sfc, uint32_t dfc,
                                    uint32_t sstride, uint32_t dstride,
                                    bool dst_visible_to_host,
                                    uint32_t lin_mode) {
    auto* dev = scb->dev;
    if (copy_w == 0 || copy_h == 0) return;
    VkDeviceSize s_base = src_off & ~255ull;
    VkDeviceSize d_base = dst_off & ~255ull;
    uint32_t s_rem = (uint32_t)(src_off - s_base);
    uint32_t d_rem = (uint32_t)(dst_off - d_base);
    uint32_t bslot = 0;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        bslot = dev->rast.blit_cursor % SmRasterEngine::MAX_AUX_SLOTS;
        dev->rast.blit_cursor++;
        VkDescriptorBufferInfo bi[2] = {
            {src_buf, s_base, VK_WHOLE_SIZE},
            {dst_buf, d_base, VK_WHOLE_SIZE},
        };
        VkWriteDescriptorSet ws[2] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.blit_ds[bslot], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[0]},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.blit_ds[bslot], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[1]},
        };
        dev->fn.UpdateDescriptorSets(dev->real_dev, 2, ws, 0, nullptr);
    }
    struct {
        uint32_t sw, sh, dw, dh;
        int32_t sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1;
        uint32_t sfc, dfc, lin, pad;
        uint32_t sstride, dstride;
    } pc = {
        sw, sh, dw, dh,
        sx0, sy0, sx0 + (int32_t)copy_w, sy0 + (int32_t)copy_h,
        dx0, dy0, dx0 + (int32_t)copy_w, dy0 + (int32_t)copy_h,
        sfc, dfc, lin_mode, (d_rem & 255u) | ((s_rem & 255u) << 8u),
        sstride, dstride
    };
    VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    dev->fn.CmdPipelineBarrier(scb->real_cb,
                               VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               0, 1, &pre_mb, 0, nullptr, 0, nullptr);
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.blit_pipe);
    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.blit_pl, 0, 1, &dev->rast.blit_ds[bslot], 0, nullptr);
    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.blit_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    dev->fn.CmdDispatch(scb->real_cb, (copy_w + 15u) / 16u, (copy_h + 15u) / 16u, 1u);
    scb->comp_state_dirty = true;
    VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_SHADER_WRITE_BIT,
                            (dst_visible_to_host ? (VkAccessFlags)(VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT) : (VkAccessFlags)0u) |
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
    dev->fn.CmdPipelineBarrier(scb->real_cb,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               (dst_visible_to_host ? (VkPipelineStageFlags)VK_PIPELINE_STAGE_HOST_BIT : (VkPipelineStageFlags)0u) |
                               VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               0, 1, &post_mb, 0, nullptr, 0, nullptr);
    scb->cb_comp_for_comp = false;
    scb->cb_comp_for_xfer = false;
    sm_cb_clear_comp_img_track(scb);
}

static uint32_t sm_depth_buf_fc(VkFormat f, uint32_t& out_bpp) {
    switch (f) {
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_D16_UNORM_S8_UINT:
            out_bpp = 2u; return 35u;
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_X8_D24_UNORM_PACK32:
            out_bpp = 4u; return 34u;
        default:
            out_bpp = 4u; return 6u; // D32_SFLOAT / D32_SFLOAT_S8_UINT
    }
}

VKAPI_ATTR void VKAPI_CALL sm_CmdCopyBufferToImage(VkCommandBuffer cb, VkBuffer s, VkImage d, VkImageLayout dl, uint32_t n, const VkBufferImageCopy* r) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        if (n > 0 && r) {
            SmSecCmd c{}; c.type = SmSecCmd::COPY_BUF_TO_IMG;
            c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d;
            c.u[0] = (uint32_t)dl; c.u[1] = n;
            c.blob.resize(n * sizeof(VkBufferImageCopy));
            memcpy(c.blob.data(), r, n * sizeof(VkBufferImageCopy));
            scb->sec_cmds.push_back(std::move(c));
        }
        return;
    }
    sm_flush_draw_batch(scb);
    sm_flush_deferred_bar_for_xfer(scb);
    auto* di = from_h<SmImage>(d);
    auto* sb = from_h<SmBuffer>(s);
    if (__builtin_expect(g_sm_calllog_enabled, 0) && n > 0 && r) sm_calllog_on_copy_buf_to_img(scb, sb->real_buf, di->real_img, n, r);
    sm_wave_flush_if_img(scb, di);
    sm_flush_pending_syncs(scb);
    if (scb->has_gfx_rp) emit_compute_barrier(scb);
    if (n > 0 && r) {
        SM_TRACE("CopyBuf2Img(dst=%ux%u fmt=%d n=%u rowLen=%u imgH=%u ext=%ux%u mip=%u)",
                 di->extent.width, di->extent.height, (int)di->format, n,
                 r[0].bufferRowLength, r[0].bufferImageHeight, r[0].imageExtent.width, r[0].imageExtent.height,
                 r[0].imageSubresource.mipLevel);
    }
    if (di->linear_aliased && !di->real_layout_inited) sm_sync_attach_to_image(scb, di, VK_IMAGE_LAYOUT_GENERAL);
    if ((di->is_depth || di->has_stencil) && n > 0 && r) {
        std::vector<VkBufferImageCopy> d32_r;
        uint32_t dep_bpp = 4u;
        uint32_t dep_fc  = sm_depth_buf_fc(di->format, dep_bpp);
        for (uint32_t k = 0; k < n; ++k) {
            const VkBufferImageCopy& c = r[k];
            uint32_t mip = c.imageSubresource.mipLevel;
            uint32_t mw  = std::max(1u, di->extent.width >> mip);
            uint32_t mh  = std::max(1u, di->extent.height >> mip);
            uint32_t ew  = c.imageExtent.width;
            uint32_t eh  = c.imageExtent.height;
            uint32_t row_l = c.bufferRowLength ? c.bufferRowLength : ew;
            uint32_t img_h = c.bufferImageHeight ? c.bufferImageHeight : eh;
            uint32_t lcnt  = std::max(1u, c.imageSubresource.layerCount);
            if ((c.imageSubresource.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) && di->has_stencil) {
                sm_ensure_image_stencil_buf(scb->dev, di);
                if (di->stencil_buf) {
                    for (uint32_t l = 0; l < lcnt; ++l) {
                        uint32_t lay = c.imageSubresource.baseArrayLayer + l;
                        VkDeviceSize loff = c.bufferOffset + (VkDeviceSize)l * row_l * img_h;
                        sm_dispatch_buf_convert(scb, sb->real_buf, loff, di->stencil_buf, 0,
                                                row_l, img_h, mw, mh, 0, 0, c.imageOffset.x, c.imageOffset.y,
                                                ew, eh, 33u, 11u, row_l, mw, false);
                        di->stencil_dirty = true;
                        di->stencil_mip   = (int32_t)mip;
                        di->stencil_layer = (int32_t)lay;
                        if (di->real_stencil_img) sm_sync_stencil_to_image(scb, di, dl, mip, lay);
                    }
                }
            } else if (dep_fc != 6u) {
                sm_ensure_image_attach_buf(scb->dev, di);
                if (di->attach_buf) {
                    uint32_t dst_st = di->linear_aliased ? di->row_stride_px : mw;
                    for (uint32_t l = 0; l < lcnt; ++l) {
                        uint32_t lay = c.imageSubresource.baseArrayLayer + l;
                        VkDeviceSize loff = c.bufferOffset + (VkDeviceSize)l * row_l * img_h * dep_bpp;
                        sm_dispatch_buf_convert(scb, sb->real_buf, loff, di->attach_buf, 0,
                                                row_l, img_h, mw, mh, 0, 0, c.imageOffset.x, c.imageOffset.y,
                                                ew, eh, dep_fc, 6u, row_l, dst_st, false);
                        di->attach_dirty = true;
                        di->attach_mip   = (int32_t)mip;
                        di->attach_layer = (int32_t)lay;
                        di->hiz_valid    = false;
                        if (!di->linear_aliased && di->real_img) sm_sync_attach_to_image(scb, di, dl, mip, lay);
                    }
                }
            } else {
                VkBufferImageCopy cc = c;
                cc.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                d32_r.push_back(cc);
            }
        }
        if (!d32_r.empty() && di->real_img) {
            if (di->linear_aliased && di->attach_buf) {
                sm_ensure_always_general_inited(scb, di);
                for (const auto& cc : d32_r) {
                    uint32_t ew = cc.imageExtent.width, eh = cc.imageExtent.height;
                    uint32_t row_l = cc.bufferRowLength ? cc.bufferRowLength : ew;
                    uint32_t img_h = cc.bufferImageHeight ? cc.bufferImageHeight : eh;
                    if (row_l == di->row_stride_px && cc.imageOffset.x == 0 && ew == di->extent.width && (cc.bufferOffset & 3u) == 0u) {
                        VkBufferCopy bc{cc.bufferOffset, (VkDeviceSize)cc.imageOffset.y * di->row_pitch_bytes, (VkDeviceSize)eh * di->row_pitch_bytes};
                        scb->dev->fn.CmdCopyBuffer(scb->real_cb, sb->real_buf, di->attach_buf, 1, &bc);
                        sm_cb_mark_xfer(scb);
                    } else {
                        sm_dispatch_buf_convert(scb, sb->real_buf, cc.bufferOffset, di->attach_buf, 0,
                                                row_l, img_h, di->extent.width, di->extent.height,
                                                0, 0, cc.imageOffset.x, cc.imageOffset.y,
                                                ew, eh, 4u, 4u, row_l, di->row_stride_px, false, 3u);
                    }
                }
                di->attach_dirty = true;
                di->real_layout_inited = true;
                emit_compute_barrier(scb);
            } else {
                scb->dev->fn.CmdCopyBufferToImage(scb->real_cb, sb->real_buf,
                                                  di->real_img, sanitize_layout(dl),
                                                  (uint32_t)d32_r.size(), d32_r.data());
                sm_cb_mark_xfer(scb);
                di->attach_dirty = false;
                di->real_img_dirty_external = true;
            }
            di->hiz_valid = false;
        }
        return;
    }
    sm_ensure_always_general_inited(scb, di);
    if (di->linear_aliased && di->attach_buf && n > 0 && r) {
        uint32_t bpp = sm_format_bpp(di->format);
        for (uint32_t k = 0; k < n; ++k) {
            const VkBufferImageCopy& c = r[k];
            uint32_t ew = c.imageExtent.width, eh = c.imageExtent.height;
            if (ew == 0u || eh == 0u) continue;
            uint32_t row_l = c.bufferRowLength ? c.bufferRowLength : ew;
            uint32_t img_h = c.bufferImageHeight ? c.bufferImageHeight : eh;
            if (row_l == di->row_stride_px && c.imageOffset.x == 0 && ew == di->extent.width && (c.bufferOffset & 3u) == 0u) {
                VkBufferCopy bc{c.bufferOffset, (VkDeviceSize)c.imageOffset.y * di->row_pitch_bytes, (VkDeviceSize)eh * di->row_pitch_bytes};
                scb->dev->fn.CmdCopyBuffer(scb->real_cb, sb->real_buf, di->attach_buf, 1, &bc);
                sm_cb_mark_xfer(scb);
            } else {
                sm_dispatch_buf_convert(scb, sb->real_buf, c.bufferOffset, di->attach_buf, 0,
                                        row_l, img_h, di->extent.width, di->extent.height,
                                        0, 0, c.imageOffset.x, c.imageOffset.y,
                                        ew, eh, bpp, bpp, row_l, di->row_stride_px, false, 3u);
            }
        }
        di->attach_dirty = true;
        di->real_layout_inited = true;
        emit_compute_barrier(scb);
        return;
    }
    scb->dev->fn.CmdCopyBufferToImage(scb->real_cb, sb->real_buf,
                                      di->real_img, sm_img_always_general(di) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(dl), n, r);
    sm_cb_mark_xfer(scb);
    di->attach_dirty = false;
    di->real_img_dirty_external = true;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyImageToBuffer(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkBuffer d, uint32_t n, const VkBufferImageCopy* r) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        if (n > 0 && r) {
            SmSecCmd c{}; c.type = SmSecCmd::COPY_IMG_TO_BUF;
            c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d;
            c.u[0] = (uint32_t)sl; c.u[1] = n;
            c.blob.resize(n * sizeof(VkBufferImageCopy));
            memcpy(c.blob.data(), r, n * sizeof(VkBufferImageCopy));
            scb->sec_cmds.push_back(std::move(c));
        }
        return;
    }
    sm_flush_draw_batch(scb);
    sm_flush_deferred_bar_for_xfer(scb);
    auto* si = from_h<SmImage>(s);
    auto* db = from_h<SmBuffer>(d);
    sm_wave_flush_if_img(scb, si);
    sm_wave_flush_if_buf_write(scb, db->real_buf);
    sm_bump_idx_cache_gen(scb->dev, db);
    sm_flush_pending_syncs(scb);
    if ((si->is_swapchain || si->linear_aliased) && si->attach_buf && si->array_layers == 1 &&
        (!si->linear_aliased || si->row_stride_px == si->extent.width) &&
        n == 1 && r &&
        !(r[0].imageSubresource.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) &&
        (!si->is_depth || si->format == VK_FORMAT_D32_SFLOAT || si->format == VK_FORMAT_D32_SFLOAT_S8_UINT) &&
        r[0].imageSubresource.mipLevel == 0 && r[0].imageSubresource.baseArrayLayer == 0 &&
        (si->attach_mip == 0 && si->attach_layer == 0) &&
        r[0].imageOffset.x == 0 && r[0].imageOffset.y == 0 &&
        r[0].imageExtent.width == si->extent.width && r[0].imageExtent.height == si->extent.height &&
        (r[0].bufferRowLength == 0 || r[0].bufferRowLength == si->extent.width)) {
        uint32_t bpp = si->is_depth ? 4u : sm_format_bpp(si->format);
        emit_compute_barrier(scb);
        VkBufferCopy bc{0, r[0].bufferOffset, (VkDeviceSize)si->extent.width * si->extent.height * bpp};
        scb->dev->fn.CmdCopyBuffer(scb->real_cb, si->attach_buf, db->real_buf, 1, &bc);
        sm_cb_mark_xfer(scb);
        return;
    }
    if (si->linear_aliased) sm_sync_attach_to_image(scb, si, VK_IMAGE_LAYOUT_GENERAL);
    else if (scb->cb_comp_for_comp) emit_compute_barrier(scb);
    if ((si->is_depth || si->has_stencil) && n > 0 && r) {
        std::vector<VkBufferImageCopy> d32_r;
        uint32_t dep_bpp = 4u;
        uint32_t dep_fc  = sm_depth_buf_fc(si->format, dep_bpp);
        for (uint32_t k = 0; k < n; ++k) {
            const VkBufferImageCopy& c = r[k];
            uint32_t mip = c.imageSubresource.mipLevel;
            uint32_t mw  = std::max(1u, si->extent.width >> mip);
            uint32_t mh  = std::max(1u, si->extent.height >> mip);
            uint32_t ew  = c.imageExtent.width;
            uint32_t eh  = c.imageExtent.height;
            uint32_t row_l = c.bufferRowLength ? c.bufferRowLength : ew;
            uint32_t img_h = c.bufferImageHeight ? c.bufferImageHeight : eh;
            uint32_t lcnt  = std::max(1u, c.imageSubresource.layerCount);
            if ((c.imageSubresource.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) && si->has_stencil) {
                sm_ensure_image_stencil_buf(scb->dev, si);
                if (si->stencil_buf) {
                    for (uint32_t l = 0; l < lcnt; ++l) {
                        uint32_t lay = c.imageSubresource.baseArrayLayer + l;
                        if (!si->stencil_dirty || si->stencil_mip != (int32_t)mip || si->stencil_layer != (int32_t)lay) {
                            if (si->stencil_dirty && si->real_stencil_img)
                                sm_sync_stencil_to_image(scb, si, sl, (uint32_t)std::max(0, si->stencil_mip), (uint32_t)std::max(0, si->stencil_layer));
                            if (si->real_stencil_img)
                                sm_sync_image_to_stencil(scb, si, sl, mip, lay);
                        }
                        VkDeviceSize loff = c.bufferOffset + (VkDeviceSize)l * row_l * img_h;
                        sm_dispatch_buf_convert(scb, si->stencil_buf, 0, db->real_buf, loff,
                                                mw, mh, row_l, img_h, c.imageOffset.x, c.imageOffset.y, 0, 0,
                                                ew, eh, 11u, 33u, mw, row_l, true);
                    }
                }
            } else if (dep_fc != 6u) {
                sm_ensure_image_attach_buf(scb->dev, si);
                if (si->attach_buf) {
                    uint32_t src_st = si->linear_aliased ? si->row_stride_px : mw;
                    for (uint32_t l = 0; l < lcnt; ++l) {
                        uint32_t lay = c.imageSubresource.baseArrayLayer + l;
                        if (!si->linear_aliased && (!si->attach_dirty || si->attach_mip != (int32_t)mip || si->attach_layer != (int32_t)lay)) {
                            if (si->attach_dirty && si->real_img)
                                sm_sync_attach_to_image(scb, si, sl, (uint32_t)std::max(0, si->attach_mip), (uint32_t)std::max(0, si->attach_layer));
                            if (si->real_img)
                                sm_sync_image_to_attach(scb, si, sl, mip, lay);
                        }
                        VkDeviceSize loff = c.bufferOffset + (VkDeviceSize)l * row_l * img_h * dep_bpp;
                        sm_dispatch_buf_convert(scb, si->attach_buf, 0, db->real_buf, loff,
                                                mw, mh, row_l, img_h, c.imageOffset.x, c.imageOffset.y, 0, 0,
                                                ew, eh, 6u, dep_fc, src_st, row_l, true);
                    }
                }
            } else {
                VkBufferImageCopy cc = c;
                cc.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                d32_r.push_back(cc);
            }
        }
        if (!d32_r.empty() && si->real_img) {
            if (!si->linear_aliased && si->attach_dirty && si->attach_buf) {
                sm_sync_attach_to_image(scb, si, sl, (uint32_t)std::max(0, si->attach_mip), (uint32_t)std::max(0, si->attach_layer));
                si->attach_dirty = false;
            }
            if (si->linear_aliased) emit_compute_barrier(scb);
            scb->dev->fn.CmdCopyImageToBuffer(scb->real_cb, si->real_img,
                                              si->linear_aliased ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(sl),
                                              db->real_buf, (uint32_t)d32_r.size(), d32_r.data());
            sm_cb_mark_xfer(scb);
        }
        return;
    }
    if (si->linear_aliased) emit_compute_barrier(scb);
    else sm_ensure_always_general_inited(scb, si);
    scb->dev->fn.CmdCopyImageToBuffer(scb->real_cb, si->real_img, sm_img_always_general(si) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(sl), db->real_buf, n, r);
    sm_cb_mark_xfer(scb);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdFillBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize s, uint32_t v) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::FILL_BUF; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = o; c.off[1] = s; c.u[0] = v;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (scb->rp_buckets_deferred) {
        scb->rp_buckets_deferred = false;
        if (g_sm_prof_en) g_sm_prof.wave_xrp_cpy.fetch_add(1, std::memory_order_relaxed);
        sm_flush_draw_batch(scb);
        emit_compute_barrier(scb);
    }
    auto* sb = from_h<SmBuffer>(b);
    sm_wave_flush_if_buf_write(scb, sb->real_buf, o, (s == VK_WHOLE_SIZE) ? UINT64_MAX : (o + s), "fillbuf");
    sm_bump_idx_cache_gen_range(scb->dev, sb, o, s);
    sm_flush_deferred_bar_for_xfer(scb);
    {
        SmXrayGpuScope _xg_fb(scb, 6, "FillBuf(b=%llu)", (unsigned long long)s);
        scb->dev->fn.CmdFillBuffer(scb->real_cb, sb->real_buf, o, s, v);
    }
    sm_cb_mark_xfer(scb);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdUpdateBuffer(VkCommandBuffer cb, VkBuffer b, VkDeviceSize o, VkDeviceSize s, const void* d) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::UPD_BUF; c.h[0] = (uint64_t)(uintptr_t)b; c.off[0] = o; c.off[1] = s;
        if (s && d) { c.blob.resize((size_t)s); memcpy(c.blob.data(), d, (size_t)s); }
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (scb->rp_buckets_deferred) {
        scb->rp_buckets_deferred = false;
        if (g_sm_prof_en) g_sm_prof.wave_xrp_cpy.fetch_add(1, std::memory_order_relaxed);
        sm_flush_draw_batch(scb);
        emit_compute_barrier(scb);
    }
    auto* sb = from_h<SmBuffer>(b);
    sm_wave_flush_if_buf_write(scb, sb->real_buf, o, o + s, "updbuf");
    sm_bump_idx_cache_gen_range(scb->dev, sb, o, s);
    sm_flush_deferred_bar_for_xfer(scb);
    {
        SmXrayGpuScope _xg_ub(scb, 6, "UpdBuf(b=%llu)", (unsigned long long)s);
        scb->dev->fn.CmdUpdateBuffer(scb->real_cb, sb->real_buf, o, s, d);
    }
    sm_cb_mark_xfer(scb);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdClearColorImage(VkCommandBuffer cb, VkImage i, VkImageLayout l, const VkClearColorValue* c, uint32_t n, const VkImageSubresourceRange* r) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd cmd{}; cmd.type = SmSecCmd::CLR_COL; cmd.h[0] = (uint64_t)(uintptr_t)i; cmd.u[0] = (uint32_t)l; cmd.u[1] = n;
        cmd.blob.resize(sizeof(VkClearColorValue) + n * sizeof(VkImageSubresourceRange));
        if (c) memcpy(cmd.blob.data(), c, sizeof(VkClearColorValue));
        if (n && r) memcpy(cmd.blob.data() + sizeof(VkClearColorValue), r, n * sizeof(VkImageSubresourceRange));
        scb->sec_cmds.push_back(std::move(cmd));
        return;
    }
    sm_flush_draw_batch(scb);
    auto* img = from_h<SmImage>(i);
    sm_wave_flush_if_img(scb, img);
    sm_flush_pending_syncs(scb);
    sm_flush_deferred_bar_for_xfer(scb);
    if (scb->has_gfx_rp) emit_compute_barrier(scb);
    bool full_sub0 = (img->mip_levels == 1 && img->array_layers == 1 && img->image_type != VK_IMAGE_TYPE_3D);
    if (!full_sub0 && n == 1 && r && r[0].baseMipLevel == 0 && r[0].baseArrayLayer == 0 &&
        (r[0].levelCount == 1 || r[0].levelCount == VK_REMAINING_MIP_LEVELS) &&
        (r[0].layerCount == 1 || r[0].layerCount == VK_REMAINING_ARRAY_LAYERS) &&
        img->attach_mip == 0 && img->attach_layer == 0 && img->image_type != VK_IMAGE_TYPE_3D) {
        full_sub0 = true;
    }
    if (img->attach_buf && (full_sub0 || img->linear_aliased)) {
        uint32_t cw[SM_MAX_MRT][4] = {{0}};
        pack_clear_words(*c, img->format, cw[0]);
        SmImage* cols[SM_MAX_MRT] = {img};
        sm_begin_pass_clear_mrt(scb, cols, nullptr, img->extent.width, img->extent.height, 1u, cw, 1.0f, 0u);
        img->real_img_dirty_external = false;
    } else if (!img->linear_aliased) {
        img->attach_dirty = false;
        img->real_img_dirty_external = true;
    }
    if (img->real_img && !img->linear_aliased) {
        sm_ensure_always_general_inited(scb, img);
        scb->dev->fn.CmdClearColorImage(scb->real_cb, img->real_img, sm_img_always_general(img) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(l), c, n, r);
        sm_cb_mark_xfer(scb);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdClearDepthStencilImage(VkCommandBuffer cb, VkImage i, VkImageLayout l, const VkClearDepthStencilValue* ds, uint32_t n, const VkImageSubresourceRange* r) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd cmd{}; cmd.type = SmSecCmd::CLR_DEP; cmd.h[0] = (uint64_t)(uintptr_t)i; cmd.u[0] = (uint32_t)l; cmd.u[1] = n;
        cmd.blob.resize(sizeof(VkClearDepthStencilValue) + n * sizeof(VkImageSubresourceRange));
        if (ds) memcpy(cmd.blob.data(), ds, sizeof(VkClearDepthStencilValue));
        if (n && r) memcpy(cmd.blob.data() + sizeof(VkClearDepthStencilValue), r, n * sizeof(VkImageSubresourceRange));
        scb->sec_cmds.push_back(std::move(cmd));
        return;
    }
    sm_flush_draw_batch(scb);
    auto* img = from_h<SmImage>(i);
    sm_wave_flush_if_img(scb, img);
    sm_flush_pending_syncs(scb);
    sm_flush_deferred_bar_for_xfer(scb);
    if (scb->has_gfx_rp) emit_compute_barrier(scb);
    VkImageAspectFlags amask = (n > 0 && r) ? r[0].aspectMask : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
    uint32_t mip = (n > 0 && r) ? r[0].baseMipLevel : 0u;
    uint32_t lay = (n > 0 && r) ? r[0].baseArrayLayer : 0u;
    uint32_t mw = std::max(1u, img->extent.width >> mip);
    uint32_t mh = std::max(1u, img->extent.height >> mip);
    VkImageLayout dst_l = (l == VK_IMAGE_LAYOUT_UNDEFINED) ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : sanitize_layout(l);
    if (amask & VK_IMAGE_ASPECT_DEPTH_BIT) {
        sm_cancel_pending_sync(scb, img, true, false);
        sm_ensure_image_attach_buf(scb->dev, img);
        uint32_t dbits = 0; memcpy(&dbits, &ds->depth, 4);
        scb->dev->fn.CmdFillBuffer(scb->real_cb, img->attach_buf, 0, (VkDeviceSize)mw * mh * 4, dbits);
        sm_cb_mark_xfer(scb);
        img->attach_dirty = true; img->attach_mip = (int32_t)mip; img->attach_layer = (int32_t)lay;
        img->hiz_valid = false;
        sm_sync_attach_to_image(scb, img, dst_l, mip, lay);
    }
    if ((amask & VK_IMAGE_ASPECT_STENCIL_BIT) && img->has_stencil) {
        sm_cancel_pending_sync(scb, img, false, true);
        sm_ensure_image_stencil_buf(scb->dev, img);
        scb->dev->fn.CmdFillBuffer(scb->real_cb, img->stencil_buf, 0, (VkDeviceSize)mw * mh * 4, ds->stencil & 0xFFu);
        sm_cb_mark_xfer(scb);
        img->stencil_dirty = true; img->stencil_mip = (int32_t)mip; img->stencil_layer = (int32_t)lay;
        sm_sync_stencil_to_image(scb, img, dst_l, mip, lay);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBlitImage(
        VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl,
        uint32_t regionCount, const VkImageBlit* regions, VkFilter filter) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BLIT_IMG; c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d;
        c.u[0] = (uint32_t)sl; c.u[1] = (uint32_t)dl; c.u[2] = regionCount; c.u[3] = (uint32_t)filter;
        if (regionCount && regions) { c.blob.resize(regionCount * sizeof(VkImageBlit)); memcpy(c.blob.data(), regions, regionCount * sizeof(VkImageBlit)); }
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    sm_flush_draw_batch(scb);
    if (g_sm_prof_en) g_sm_prof.blits.fetch_add(1, std::memory_order_relaxed);
    auto* dev = scb->dev;
    auto* si = from_h<SmImage>(s);
    auto* di = from_h<SmImage>(d);
    sm_wave_flush_if_img(scb, si);
    sm_wave_flush_if_img(scb, di);
    sm_flush_pending_syncs(scb);
    sm_flush_deferred_bar_for_xfer(scb);
    if (di) sm_cancel_pending_sync(scb, di, true, false);
    if (!si || !di || regionCount == 0 || !regions) return;
    std::vector<VkImageBlit> scaled_regions;
    if (si->msaa_scale > 1u || di->msaa_scale > 1u) {
        scaled_regions.assign(regions, regions + regionCount);
        int32_t sm = (int32_t)si->msaa_scale, dm = (int32_t)di->msaa_scale;
        for (auto& reg : scaled_regions) {
            reg.srcOffsets[0].x *= sm; reg.srcOffsets[0].y *= sm;
            reg.srcOffsets[1].x *= sm; reg.srcOffsets[1].y *= sm;
            reg.dstOffsets[0].x *= dm; reg.dstOffsets[0].y *= dm;
            reg.dstOffsets[1].x *= dm; reg.dstOffsets[1].y *= dm;
        }
        regions = scaled_regions.data();
    }
    SM_TRACE("BlitImage(s=%ux%u f=%d ad=%d -> d=%ux%u f=%d sc=%d n=%u)",
             si->extent.width, si->extent.height, (int)si->format, (int)si->attach_dirty,
             di->extent.width, di->extent.height, (int)di->format, (int)di->is_swapchain, regionCount);
    uint32_t si_st0 = si->linear_aliased ? si->row_stride_px : si->extent.width;
    uint32_t di_st0 = di->linear_aliased ? di->row_stride_px : di->extent.width;
    bool fast_full_copy = (regionCount == 1u && si != di &&
                           si->image_type != VK_IMAGE_TYPE_3D && di->image_type != VK_IMAGE_TYPE_3D &&
                           regions[0].srcSubresource.mipLevel == 0u && regions[0].dstSubresource.mipLevel == 0u &&
                           regions[0].srcSubresource.baseArrayLayer == 0u && regions[0].dstSubresource.baseArrayLayer == 0u &&
                           regions[0].srcSubresource.layerCount == 1u && regions[0].dstSubresource.layerCount == 1u &&
                           si->attach_buf && di->attach_buf && si->format == di->format &&
                           si_st0 == di_st0 &&
                           si->extent.width == di->extent.width && si->extent.height == di->extent.height &&
                           regions[0].srcOffsets[0].x == 0 && regions[0].srcOffsets[0].y == 0 &&
                           regions[0].srcOffsets[1].x == (int32_t)si->extent.width && regions[0].srcOffsets[1].y == (int32_t)si->extent.height &&
                           regions[0].dstOffsets[0].x == 0 && regions[0].dstOffsets[0].y == 0 &&
                           regions[0].dstOffsets[1].x == (int32_t)di->extent.width && regions[0].dstOffsets[1].y == (int32_t)di->extent.height);
    if (fast_full_copy) {
        if (!si->is_swapchain && !si->linear_aliased && si->real_img) {
            sm_sync_image_to_attach(scb, si, sl, 0u, 0u);
        }
        uint32_t bpp = si->is_depth ? 4u : sm_format_bpp(si->format);
        VkDeviceSize csz = si->linear_aliased ? (si->row_pitch_bytes * si->extent.height)
                                              : ((VkDeviceSize)si->extent.width * si->extent.height * bpp);
        emit_compute_barrier(scb);
        VkBufferCopy bc{0, 0, csz};
        dev->fn.CmdCopyBuffer(scb->real_cb, si->attach_buf, di->attach_buf, 1, &bc);
        sm_cb_mark_xfer(scb);
        di->attach_dirty = true;
        di->attach_mip = 0;
        di->attach_layer = 0;
        di->real_img_dirty_external = false;
        sm_sync_attach_to_image(scb, di, dl, 0u, 0u);
        return;
    }
    sm_ensure_image_attach_buf(dev, si);
    sm_ensure_image_attach_buf(dev, di);
    if (si->attach_buf && di->attach_buf) {
        uint32_t src_fc = si->is_depth ? 6u : sm_format_code(si->format);
        uint32_t dst_fc = di->is_depth ? 6u : sm_format_code(di->format);
        uint32_t sbpp   = si->is_depth ? 4u : sm_format_bpp(si->format);
        for (uint32_t ri = 0; ri < regionCount; ++ri) {
            const auto& reg = regions[ri];
            int dw = std::abs(reg.dstOffsets[1].x - reg.dstOffsets[0].x);
            int dh = std::abs(reg.dstOffsets[1].y - reg.dstOffsets[0].y);
            if (dw <= 0 || dh <= 0) continue;
            uint32_t smip   = reg.srcSubresource.mipLevel;
            uint32_t dmip   = reg.dstSubresource.mipLevel;
            uint32_t sw_mip = std::max(1u, si->extent.width  >> smip);
            uint32_t sh_mip = std::max(1u, si->extent.height >> smip);
            uint32_t dw_mip = std::max(1u, di->extent.width  >> dmip);
            uint32_t dh_mip = std::max(1u, di->extent.height >> dmip);
            uint32_t si_st  = (si->linear_aliased && smip == 0u) ? si->row_stride_px : sw_mip;
            uint32_t di_st  = (di->linear_aliased && dmip == 0u) ? di->row_stride_px : dw_mip;
            bool is_3d_s = (si->image_type == VK_IMAGE_TYPE_3D);
            bool is_3d_d = (di->image_type == VK_IMAGE_TYPE_3D);
            uint32_t sl_cnt = (reg.srcSubresource.layerCount == VK_REMAINING_ARRAY_LAYERS)
                              ? (si->array_layers > reg.srcSubresource.baseArrayLayer ? si->array_layers - reg.srcSubresource.baseArrayLayer : 1u)
                              : std::max(1u, reg.srcSubresource.layerCount);
            uint32_t dl_cnt = (reg.dstSubresource.layerCount == VK_REMAINING_ARRAY_LAYERS)
                              ? (di->array_layers > reg.dstSubresource.baseArrayLayer ? di->array_layers - reg.dstSubresource.baseArrayLayer : 1u)
                              : std::max(1u, reg.dstSubresource.layerCount);
            uint32_t dz_cnt = is_3d_d ? (uint32_t)std::max(1, std::abs(reg.dstOffsets[1].z - reg.dstOffsets[0].z)) : 1u;
            uint32_t lcnt   = (is_3d_s || is_3d_d) ? dz_cnt : std::min(sl_cnt, dl_cnt);
            bool full_dst = (std::min(reg.dstOffsets[0].x, reg.dstOffsets[1].x) <= 0 &&
                             std::min(reg.dstOffsets[0].y, reg.dstOffsets[1].y) <= 0 &&
                             std::max(reg.dstOffsets[0].x, reg.dstOffsets[1].x) >= (int)dw_mip &&
                             std::max(reg.dstOffsets[0].y, reg.dstOffsets[1].y) >= (int)dh_mip);
            for (uint32_t li = 0; li < lcnt; ++li) {
                uint32_t slay = is_3d_s
                    ? (uint32_t)std::clamp(reg.srcOffsets[0].z + (int)((li * (uint32_t)std::max(1, std::abs(reg.srcOffsets[1].z - reg.srcOffsets[0].z))) / std::max(1u, lcnt)),
                                           0, (int)std::max(1u, si->extent.depth >> smip) - 1)
                    : (reg.srcSubresource.baseArrayLayer + li);
                uint32_t dlay = is_3d_d
                    ? (uint32_t)std::clamp(std::min(reg.dstOffsets[0].z, reg.dstOffsets[1].z) + (int)li,
                                           0, (int)std::max(1u, di->extent.depth >> dmip) - 1)
                    : (reg.dstSubresource.baseArrayLayer + li);
                if (!si->is_swapchain && !si->linear_aliased && si->real_img) {
                    sm_sync_image_to_attach(scb, si, sl, smip, slay);
                }
                VkBuffer src_buf = si->attach_buf;
                if (si->attach_buf == di->attach_buf) {
                    VkDeviceSize sbytes = std::max<VkDeviceSize>(16, (VkDeviceSize)si_st * sh_mip * sbpp);
                    VkBuffer sc_buf = sm_ensure_blit_scratch(dev, sbytes);
                    if (sc_buf != VK_NULL_HANDLE) {
                        emit_compute_barrier(scb);
                        VkBufferCopy bc{0, 0, sbytes};
                        dev->fn.CmdCopyBuffer(scb->real_cb, si->attach_buf, sc_buf, 1, &bc);
                        sm_cb_mark_xfer(scb);
                        src_buf = sc_buf;
                    }
                }
                if (!full_dst && !di->is_swapchain && !di->linear_aliased && di->real_img) {
                    sm_sync_image_to_attach(scb, di, dl, dmip, dlay);
                }
                uint32_t bslot = 0;
                {
                    std::lock_guard<std::mutex> lk(dev->mtx);
                    bslot = dev->rast.blit_cursor % SmRasterEngine::MAX_AUX_SLOTS;
                    dev->rast.blit_cursor++;
                    VkDescriptorBufferInfo bi[2] = {
                        {src_buf, 0, VK_WHOLE_SIZE},
                        {di->attach_buf, 0, VK_WHOLE_SIZE},
                    };
                    VkWriteDescriptorSet ws[2] = {
                        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.blit_ds[bslot], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[0]},
                        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.blit_ds[bslot], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[1]},
                    };
                    dev->fn.UpdateDescriptorSets(dev->real_dev, 2, ws, 0, nullptr);
                }
                struct {
                    uint32_t sw, sh, dw, dh;
                    int32_t sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1;
                    uint32_t sfc, dfc, lin, pad;
                    uint32_t sstride, dstride;
                } pc = {
                    sw_mip, sh_mip, dw_mip, dh_mip,
                    reg.srcOffsets[0].x, reg.srcOffsets[0].y, reg.srcOffsets[1].x, reg.srcOffsets[1].y,
                    reg.dstOffsets[0].x, reg.dstOffsets[0].y, reg.dstOffsets[1].x, reg.dstOffsets[1].y,
                    src_fc, dst_fc,
                    (filter == VK_FILTER_LINEAR) ? 1u : 0u, 0u,
                    si_st, di_st
                };
                emit_compute_barrier(scb);
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.blit_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.blit_pl, 0, 1, &dev->rast.blit_ds[bslot], 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.blit_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                dev->fn.CmdDispatch(scb->real_cb, ((uint32_t)dw + 15) / 16, ((uint32_t)dh + 15) / 16, 1);
                sm_cb_mark_comp(scb);
                scb->comp_state_dirty = true;
                emit_compute_barrier(scb);
                di->attach_dirty = true;
                di->attach_mip = (int32_t)dmip;
                di->attach_layer = (int32_t)dlay;
                di->real_img_dirty_external = false;
                sm_sync_attach_to_image(scb, di, dl, dmip, dlay);
            }
        }
        return;
    }
    if (si->real_img && di->real_img) {
        sm_ensure_always_general_inited(scb, si);
        sm_ensure_always_general_inited(scb, di);
        VkImageCopy ic{};
        ic.srcSubresource = regions[0].srcSubresource;
        ic.dstSubresource = regions[0].dstSubresource;
        ic.extent = { std::min(si->extent.width, di->extent.width), std::min(si->extent.height, di->extent.height), 1 };
        dev->fn.CmdCopyImage(scb->real_cb, si->real_img, sm_img_always_general(si) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(sl),
                             di->real_img, sm_img_always_general(di) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(dl), 1, &ic);
        sm_cb_mark_xfer(scb);
    }
}

// VK_EXT_extended_dynamic_state / Vulkan 1.3 core
VKAPI_ATTR void VKAPI_CALL sm_CmdSetCullMode(VkCommandBuffer cb, VkCullModeFlags m) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_CULL; c.u[0] = m; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_cull = true; scb->dyn_cull = m; scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetFrontFace(VkCommandBuffer cb, VkFrontFace f) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_FF; c.u[0] = (uint32_t)f; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_front_face = true; scb->dyn_front_face = f; scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetPrimitiveTopology(VkCommandBuffer cb, VkPrimitiveTopology t) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_TOPO; c.u[0] = (uint32_t)t; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_topo = true; scb->dyn_topo = t; scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetViewportWithCount(VkCommandBuffer cb, uint32_t count, const VkViewport* vps) {
    if (count == 0 || !vps) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_VP; c.u[0] = 0; c.u[1] = count; c.u[2] = 1u;
        c.blob.resize(count * sizeof(VkViewport)); memcpy(c.blob.data(), vps, count * sizeof(VkViewport));
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    sm_CmdSetViewport(cb, 0, count, vps);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetScissorWithCount(VkCommandBuffer cb, uint32_t count, const VkRect2D* scs) {
    if (count == 0 || !scs) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_SC; c.u[0] = 0; c.u[1] = count; c.u[2] = 1u;
        c.blob.resize(count * sizeof(VkRect2D)); memcpy(c.blob.data(), scs, count * sizeof(VkRect2D));
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    sm_CmdSetScissor(cb, 0, count, scs);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBindVertexBuffers2(
        VkCommandBuffer cb, uint32_t first, uint32_t count, const VkBuffer* bufs, const VkDeviceSize* offs,
        const VkDeviceSize* pSizes, const VkDeviceSize* pStrides) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_CmdBindVertexBuffers(cb, first, count, bufs, offs);
    if ((pStrides || pSizes) && scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BIND_VB2_STRIDE; c.u[0] = first; c.u[1] = count;
        c.u[2] = pStrides ? 1u : 0u;
        c.u[3] = pSizes ? 1u : 0u;
        size_t sz_st = pStrides ? count * sizeof(VkDeviceSize) : 0u;
        size_t sz_sz = pSizes   ? count * sizeof(VkDeviceSize) : 0u;
        c.blob.resize(sz_st + sz_sz);
        if (pStrides) memcpy(c.blob.data(), pStrides, sz_st);
        if (pSizes)   memcpy(c.blob.data() + sz_st, pSizes, sz_sz);
        scb->sec_cmds.push_back(std::move(c));
    }
    if (pStrides && !scb->is_secondary) {
        bool str_changed = false;
        for (uint32_t i = 0; i < count && (first + i) < SM_MAX_VTX_BINDINGS; ++i) {
            uint32_t ns = (uint32_t)pStrides[i];
            if (!scb->has_dyn_vtx_stride[first + i] || scb->dyn_vtx_strides[first + i] != ns) str_changed = true;
            scb->dyn_vtx_strides[first + i] = ns;
            scb->has_dyn_vtx_stride[first + i] = true;
        }
        if (str_changed) scb->fast_ind.valid = false;
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthTestEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_DTEST; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_depth_test = true; scb->dyn_depth_test = (e != 0); scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthWriteEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_DWRITE; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_depth_write = true; scb->dyn_depth_write = (e != 0); scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthCompareOp(VkCommandBuffer cb, VkCompareOp op) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_DOP; c.u[0] = (uint32_t)op; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_depth_op = true; scb->dyn_depth_op = op; scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthBoundsTestEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_DB_EN; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_depth_bounds_en = true; scb->dyn_depth_bounds_en = (e != 0); scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetStencilTestEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_STEST; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_stencil_test = true; scb->dyn_stencil_test = (e != 0); scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetStencilOp(VkCommandBuffer cb, VkStencilFaceFlags mask, VkStencilOp failOp, VkStencilOp passOp, VkStencilOp depthFailOp, VkCompareOp cmpOp) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::SET_SOP; c.u[0]=mask; c.u[1]=failOp; c.u[2]=passOp; c.u[3]=depthFailOp; c.u[4]=cmpOp;
        scb->sec_cmds.push_back(std::move(c)); return;
    }
    if (mask & VK_STENCIL_FACE_FRONT_BIT) { scb->has_dyn_stencil_op[0] = true; scb->dyn_stencil_fail[0] = failOp; scb->dyn_stencil_pass[0] = passOp; scb->dyn_stencil_dfail[0] = depthFailOp; scb->dyn_stencil_cmp[0] = cmpOp; }
    if (mask & VK_STENCIL_FACE_BACK_BIT)  { scb->has_dyn_stencil_op[1] = true; scb->dyn_stencil_fail[1] = failOp; scb->dyn_stencil_pass[1] = passOp; scb->dyn_stencil_dfail[1] = depthFailOp; scb->dyn_stencil_cmp[1] = cmpOp; }
    scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetRasterizerDiscardEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_RDISC; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_rast_discard = true; scb->dyn_rast_discard = (e != 0); scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetDepthBiasEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_DBIAS_EN; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_depth_bias_en = true; scb->dyn_depth_bias_en = (e != 0); scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetPrimitiveRestartEnable(VkCommandBuffer cb, VkBool32 e) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) { SmSecCmd c{}; c.type = SmSecCmd::SET_PREST; c.u[0] = (uint32_t)e; scb->sec_cmds.push_back(std::move(c)); return; }
    scb->has_dyn_prim_restart = true; scb->dyn_prim_restart = (e != 0); scb->fast_ind.valid = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBeginConditionalRenderingEXT(VkCommandBuffer cb, const VkConditionalRenderingBeginInfoEXT* info) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb || !info || info->buffer == VK_NULL_HANDLE) return;
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BEGIN_COND_REND;
        c.h[0] = (uint64_t)(uintptr_t)info->buffer; c.off[0] = info->offset; c.u[0] = (uint32_t)info->flags;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    sm_flush_draw_batch(scb);
    scb->cond_render_active   = true;
    scb->cond_render_buf      = from_h<SmBuffer>(info->buffer);
    scb->cond_render_off      = info->offset;
    scb->cond_render_inverted = (info->flags & VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT) != 0;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdEndConditionalRenderingEXT(VkCommandBuffer cb) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb) return;
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::END_COND_REND;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    sm_flush_draw_batch(scb);
    scb->cond_render_active   = false;
    scb->cond_render_buf      = nullptr;
    scb->cond_render_off      = 0;
    scb->cond_render_inverted = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBindTransformFeedbackBuffersEXT(
        VkCommandBuffer cb, uint32_t firstBinding, uint32_t bindingCount,
        const VkBuffer* pBuffers, const VkDeviceSize* pOffsets, const VkDeviceSize* pSizes) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb || !pBuffers || !pOffsets) return;
    sm_flush_draw_batch(scb);
    for (uint32_t i = 0; i < bindingCount; ++i) {
        uint32_t b = firstBinding + i;
        if (b >= 4u) continue;
        SmBuffer* sb = pBuffers[i] ? from_h<SmBuffer>(pBuffers[i]) : nullptr;
        if (sb) sm_disable_idx_cache(scb->dev, sb, "xfb");
        scb->xfb_bufs[b]  = sb;
        scb->xfb_offs[b]  = pOffsets[i];
        VkDeviceSize rem  = (sb && sb->size > pOffsets[i]) ? (sb->size - pOffsets[i]) : 0;
        scb->xfb_sizes[b] = (pSizes && pSizes[i] != VK_WHOLE_SIZE) ? std::min(pSizes[i], rem) : rem;
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBeginTransformFeedbackEXT(
        VkCommandBuffer cb, uint32_t firstCounterBuffer, uint32_t counterBufferCount,
        const VkBuffer* pCounterBuffers, const VkDeviceSize* pCounterBufferOffsets) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb) return;
    sm_flush_draw_batch(scb);
    if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 0u);
    auto* dev = scb->dev;
    dev->fn.CmdFillBuffer(scb->real_cb, dev->rast.xfb_state_buf, 0, 16, 0u);
    if (pCounterBuffers) {
        for (uint32_t i = 0; i < counterBufferCount; ++i) {
            uint32_t b = firstCounterBuffer + i;
            if (b >= 4u || pCounterBuffers[i] == VK_NULL_HANDLE) continue;
            auto* cb_buf = from_h<SmBuffer>(pCounterBuffers[i]);
            if (cb_buf && cb_buf->real_buf) {
                VkDeviceSize off = pCounterBufferOffsets ? pCounterBufferOffsets[i] : 0;
                VkBufferCopy bc{off, (VkDeviceSize)b * 4u, 4u};
                dev->fn.CmdCopyBuffer(scb->real_cb, cb_buf->real_buf, dev->rast.xfb_state_buf, 1, &bc);
            }
        }
    }
    sm_cb_mark_xfer(scb);
    emit_compute_barrier(scb);
    scb->xfb_active = true;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdEndTransformFeedbackEXT(
        VkCommandBuffer cb, uint32_t firstCounterBuffer, uint32_t counterBufferCount,
        const VkBuffer* pCounterBuffers, const VkDeviceSize* pCounterBufferOffsets) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb) return;
    sm_flush_draw_batch(scb);
    auto* dev = scb->dev;
    if (pCounterBuffers) {
        emit_compute_barrier(scb);
        for (uint32_t i = 0; i < counterBufferCount; ++i) {
            uint32_t b = firstCounterBuffer + i;
            if (b >= 4u || pCounterBuffers[i] == VK_NULL_HANDLE) continue;
            auto* cb_buf = from_h<SmBuffer>(pCounterBuffers[i]);
            if (cb_buf && cb_buf->real_buf) {
                sm_bump_idx_cache_gen(dev, cb_buf);
                VkDeviceSize off = pCounterBufferOffsets ? pCounterBufferOffsets[i] : 0;
                VkBufferCopy bc{(VkDeviceSize)b * 4u, off, 4u};
                dev->fn.CmdCopyBuffer(scb->real_cb, dev->rast.xfb_state_buf, cb_buf->real_buf, 1, &bc);
            }
        }
        sm_cb_mark_xfer(scb);
        emit_compute_barrier(scb);
    }
    scb->xfb_active = false;
}
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndirectByteCountEXT(
        VkCommandBuffer cb, uint32_t instanceCount, uint32_t firstInstance,
        VkBuffer counterBuffer, VkDeviceSize counterBufferOffset, uint32_t counterOffset, uint32_t vertexStride) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb || !counterBuffer || instanceCount == 0 || vertexStride == 0) return;
    sm_flush_draw_batch(scb);
    auto* dev = scb->dev;
    auto* cb_buf = from_h<SmBuffer>(counterBuffer);
    if (!cb_buf || !cb_buf->real_buf) return;
    auto& S0 = dev->rast.slot(0u);
    uint32_t params[4] = { counterOffset, vertexStride, instanceCount, firstInstance };
    dev->fn.CmdUpdateBuffer(scb->real_cb, S0.ind_disp_buf, 4136u * 4u, 16u, params);
    sm_cb_mark_xfer(scb);
    emit_compute_barrier(scb);

    VkDescriptorSet ids = VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        ids = dev->rast.ind_prep_ds[dev->rast.ind_cursor % dev->rast.ind_prep_ds.size()];
        dev->rast.ind_cursor++;
        VkBuffer ibufs[7] = { cb_buf->real_buf, dev->rast.vs_ubo_buf, S0.tile_count_buf, S0.ind_disp_buf, dev->rast.dummy_buf, dev->rast.dummy_buf, dev->rast.mega_meta_buf };
        VkDescriptorBufferInfo bi[7];
        VkWriteDescriptorSet ws[7];
        for (uint32_t k = 0; k < 7u; ++k) {
            bi[k] = {ibufs[k], 0, VK_WHOLE_SIZE};
            ws[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ids, k, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[k]};
        }
        dev->fn.UpdateDescriptorSets(dev->real_dev, 7, ws, 0, nullptr);
    }
    struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } ipc = {
        (uint32_t)(counterBufferOffset >> 2), 0u, 0u, 0u, 0u, 0u, 0u, 0xFFFFFFFFu, 0u, 0xFFFFFFFDu, 0xFFFFFFFFu
    };
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &ids, 0, nullptr);
    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
    dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
    sm_cb_mark_comp(scb);
    emit_compute_barrier(scb);
    scb->comp_state_dirty = true;

    SmBuffer tmp_ind{};
    tmp_ind.real_buf = S0.ind_disp_buf;
    tmp_ind.size = 32768;
    sm_execute_draw_core(scb, 0, 1, 0, 0, 0, false, &tmp_ind, 4128u * 4u, nullptr, 0, 0);
    scb->fast_ind.valid = false;
}

// VK_KHR_synchronization2 / Vulkan 1.3 core (sanitizes all graphics stages -> COMPUTE on H20 qf[2]!)
VKAPI_ATTR void VKAPI_CALL sm_CmdPipelineBarrier2(VkCommandBuffer cb, const VkDependencyInfo* di) {
    SmCpuScope _cs_b2(g_sm_cpu_prof.bar_ns, &g_sm_cpu_prof.bar_n);
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BARRIER;
        if (di) {
            uint32_t mbc = di->pMemoryBarriers ? di->memoryBarrierCount : 0u;
            uint32_t bbc = di->pBufferMemoryBarriers ? di->bufferMemoryBarrierCount : 0u;
            uint32_t ibc = di->pImageMemoryBarriers ? di->imageMemoryBarrierCount : 0u;
            c.u[2] = (uint32_t)di->dependencyFlags;
            c.u[3] = mbc; c.u[4] = bbc; c.u[5] = ibc; c.u[6] = 2u; // Sync2 lossless payload
            size_t tot = mbc * sizeof(VkMemoryBarrier2) + bbc * sizeof(VkBufferMemoryBarrier2) + ibc * sizeof(VkImageMemoryBarrier2);
            c.blob.resize(tot);
            uint8_t* p = c.blob.data();
            for (uint32_t i = 0; i < mbc; ++i) {
                VkMemoryBarrier2 m = di->pMemoryBarriers[i]; m.pNext = nullptr;
                memcpy(p, &m, sizeof(m)); p += sizeof(m);
            }
            for (uint32_t i = 0; i < bbc; ++i) {
                VkBufferMemoryBarrier2 b = di->pBufferMemoryBarriers[i]; b.pNext = nullptr;
                memcpy(p, &b, sizeof(b)); p += sizeof(b);
            }
            for (uint32_t i = 0; i < ibc; ++i) {
                VkImageMemoryBarrier2 im = di->pImageMemoryBarriers[i]; im.pNext = nullptr;
                memcpy(p, &im, sizeof(im)); p += sizeof(im);
            }
        }
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (scb->in_dyn_rendering) sm_sync_dyn_local_read(scb);
    constexpr VkAccessFlags2 kAttachOnlyAccess =
        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr VkAccessFlags2 kBufWriteAccess =
        VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
        VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    constexpr VkAccessFlags2 kHostAccess = VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT;
    // Pillar A: preserve deferred cross-RP linear_aliased & OPTIMAL buckets across catch-all/UAV barriers!
    static const bool kNoOptV5Bar2 = (sm_config().no_opt_v5);
    constexpr VkAccessFlags2 kAttachWrite2 =
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr VkPipelineStageFlags2 kAttachSrc2 =
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
    if (scb->rp_buckets_deferred) {
        bool must_flush_rp = false;
        const char* xrp_bar_why = nullptr;
        for (uint32_t i = 0; i < di->bufferMemoryBarrierCount && !must_flush_rp; ++i) {
            if ((di->pBufferMemoryBarriers[i].dstAccessMask & kBufWriteAccess) != 0ULL) { must_flush_rp = true; xrp_bar_why = "bb"; }
        }
        for (uint32_t i = 0; i < di->memoryBarrierCount && !must_flush_rp; ++i) {
            const auto& m = di->pMemoryBarriers[i];
            if ((m.dstAccessMask & kHostAccess) != 0ULL) { must_flush_rp = true; xrp_bar_why = "mb_host"; }
            else if (scb->deferred_rp_has_opt_sync &&
                     ((m.srcAccessMask & (kAttachWrite2 | VK_ACCESS_2_MEMORY_WRITE_BIT)) != 0ULL) &&
                     ((m.srcStageMask & kAttachSrc2) != 0ULL) &&
                     ((m.dstAccessMask & ~kAttachOnlyAccess) != 0ULL)) {
                must_flush_rp = true; xrp_bar_why = "mb_opt";
            }
        }
        for (uint32_t i = 0; i < di->imageMemoryBarrierCount && !must_flush_rp; ++i) {
            const auto& b = di->pImageMemoryBarriers[i];
            auto* si = from_h<SmImage>(b.image);
            if (!si) continue;
            bool is_def_att = (si == scb->deferred_rp_dep);
            for (uint32_t r = 0; !is_def_att && r < scb->deferred_rp_col_cnt; ++r)
                if (si == scb->deferred_rp_cols[r]) is_def_att = true;
            if (is_def_att) {
                if (si->linear_aliased) {
                    if ((b.dstAccessMask & kHostAccess) != 0ULL || !si->real_layout_inited) {
                        must_flush_rp = true; xrp_bar_why = "ib_att";
                    }
                } else {
                    if (kNoOptV5Bar2 || sm_layout_needs_image_sync(b.newLayout) ||
                        b.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
                        (b.dstAccessMask & ~kAttachOnlyAccess) != 0ULL ||
                        (b.dstAccessMask & kHostAccess) != 0ULL) {
                        must_flush_rp = true; xrp_bar_why = "ib_opt";
                    }
                }
            }
        }
        if (must_flush_rp) {
            scb->rp_buckets_deferred = false;
            if (g_sm_prof_en) g_sm_prof.wave_xrp_bar.fetch_add(1, std::memory_order_relaxed);
            if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 80u) {
                fprintf(stderr, "[WaveDiag] XRP_BAR2(%s) cb=%p mb=%u bb=%u ib=%u\n",
                        xrp_bar_why ? xrp_bar_why : "?", (void*)scb,
                        di->memoryBarrierCount, di->bufferMemoryBarrierCount, di->imageMemoryBarrierCount);
            }
            sm_flush_draw_batch(scb);
        }
    } else {
        sm_flush_draw_batch(scb);
    }
    if (!scb->wave_rt_jobs.empty()) {
        constexpr VkPipelineStageFlags2 kSrcFsStage2 =
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
        constexpr VkPipelineStageFlags2 kDstXferStage2 =
            VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT |
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        static const bool kNoLazyBarWave2 = (sm_config().no_lazy_bar_wave);
        const bool any_ovf_imgs2 = scb->dev->any_ds_imgs_overflow.load(std::memory_order_relaxed);
        for (uint32_t i = 0; i < di->imageMemoryBarrierCount; ++i) {
            const auto& b = di->pImageMemoryBarriers[i];
            auto* si = from_h<SmImage>(b.image);
            if (!si) continue;
            // Wave 3D-2: Zero-copy linear_aliased images stay permanently GENERAL; actual readers/writers
            // (CmdDispatch/Draw/Copy/Blit/Clear/EndCB) flush lazily via sm_wave_flush_for_ds/if_img!
            const bool need_img_wf = (kNoLazyBarWave2 || !si->linear_aliased || !si->real_layout_inited ||
                                      si->has_mem_alias_overlap || any_ovf_imgs2 ||
                                      (b.dstAccessMask & kHostAccess) != 0ULL);
            if (need_img_wf &&
                (sm_layout_needs_image_sync(b.newLayout) || (b.dstAccessMask & ~kAttachOnlyAccess) != 0ULL ||
                 (b.dstAccessMask & kHostAccess) != 0ULL)) {
                sm_wave_flush_if_img(scb, si, "bar2_img");
            }
        }
        for (uint32_t i = 0; i < di->bufferMemoryBarrierCount; ++i) {
            const auto& b = di->pBufferMemoryBarriers[i];
            auto* sb = from_h<SmBuffer>(b.buffer);
            bool is_war_xfer = ((b.srcStageMask & kSrcFsStage2) != 0ULL && (b.dstStageMask & kDstXferStage2) != 0ULL);
            if (sb && sb->real_buf && ((b.dstAccessMask & kBufWriteAccess) != 0ULL || is_war_xfer))
                sm_wave_flush_if_buf_write(scb, sb->real_buf, b.offset,
                                           (b.size == VK_WHOLE_SIZE) ? UINT64_MAX : (b.offset + b.size), "bar2");
        }
        if (!scb->wave_rt_jobs.empty() && di->memoryBarrierCount > 0) {
            constexpr VkPipelineStageFlags2 kDstCompStage2 =
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            bool any_aliased = false, any_fs_job = false;
            for (const auto& j : scb->wave_rt_jobs) {
                if (j.has_fs) any_fs_job = true;
                if (j.dep_img && j.dep_img->has_mem_alias_overlap) any_aliased = true;
                for (uint32_t r = 0; r < SM_MAX_MRT && !any_aliased; ++r)
                    if (j.col_imgs[r] && j.col_imgs[r]->has_mem_alias_overlap) any_aliased = true;
            }
            for (uint32_t i = 0; i < di->memoryBarrierCount; ++i) {
                const auto& m = di->pMemoryBarriers[i];
                VkAccessFlags2 sa = m.srcAccessMask;
                VkAccessFlags2 da = m.dstAccessMask;
                bool bindless_raw = sm_dx12_barrier_sync_enabled() &&
                                    scb->dev->any_ds_imgs_overflow.load(std::memory_order_relaxed) &&
                                    ((sa & kAttachOnlyAccess) != 0ULL) && ((da & ~kAttachOnlyAccess) != 0ULL);
                bool bindless_war = sm_dx12_barrier_sync_enabled() && any_fs_job &&
                                    (scb->dev->any_ds_bufs_overflow.load(std::memory_order_relaxed) ||
                                     scb->dev->any_app_cs_uses_bda.load(std::memory_order_relaxed)) &&
                                    ((m.srcStageMask & kSrcFsStage2) != 0ULL) &&
                                    ((m.dstStageMask & kDstCompStage2) != 0ULL) && ((da & kBufWriteAccess) != 0ULL);
                bool alias_raw = any_aliased && ((da & ~kAttachOnlyAccess) != 0ULL) &&
                                 (kNoOptV5Bar2 || (((sa & (kAttachWrite2 | VK_ACCESS_2_MEMORY_WRITE_BIT)) != 0ULL) &&
                                                   ((m.srcStageMask & kAttachSrc2) != 0ULL)));
                if ((da & kHostAccess) != 0ULL || alias_raw || bindless_raw || bindless_war) {
                    sm_wave_flush_all(scb, bindless_war ? 2u : 0u);
                    break;
                }
                if ((m.srcStageMask & kSrcFsStage2) != 0ULL && (m.dstStageMask & kDstXferStage2) != 0ULL) {
                    if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 80u) {
                        fprintf(stderr, "[WaveDiag] BAR2_WAR_XFER cb=%p jobs=%zu src=0x%llx dst=0x%llx da=0x%llx\n",
                                (void*)scb, scb->wave_rt_jobs.size(), (unsigned long long)m.srcStageMask,
                                (unsigned long long)m.dstStageMask, (unsigned long long)da);
                    }
                    for (auto& j : scb->wave_rt_jobs) j.war_xfer_synced = true;
                }
            }
        }
    }
    // Scoped Compute/Transfer -> Attachment invalidation for DX12 barrier-accurate storage tracking
    if (sm_dx12_barrier_sync_enabled()) {
        constexpr VkAccessFlags2 kExtImgWrite2 =
            VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
            VK_ACCESS_2_TRANSFER_WRITE_BIT;
        constexpr VkPipelineStageFlags2 kCompSrc2 =
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
            VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
            VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT;
        constexpr VkPipelineStageFlags2 kAttachDst2Strict =
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        constexpr VkPipelineStageFlags2 kAttachDst2Legacy =
            kAttachDst2Strict | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT;
        for (uint32_t i = 0; i < di->imageMemoryBarrierCount; ++i) {
            const auto& b = di->pImageMemoryBarriers[i];
            auto* si = from_h<SmImage>(b.image);
            if (!si || si->linear_aliased || si->is_swapchain) continue;
            bool ext_wr = ((b.srcAccessMask & kExtImgWrite2) != 0ULL) ||
                          (((b.srcAccessMask & VK_ACCESS_2_MEMORY_WRITE_BIT) != 0ULL) &&
                           ((b.srcStageMask & (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                                               VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT)) != 0ULL));
            if (ext_wr ||
                ((si->usage & VK_IMAGE_USAGE_STORAGE_BIT) && b.oldLayout == VK_IMAGE_LAYOUT_GENERAL &&
                 b.newLayout != VK_IMAGE_LAYOUT_GENERAL)) {
                si->attach_dirty = false;
                si->real_img_dirty_external = true;
            }
        }
        for (uint32_t i = 0; i < di->memoryBarrierCount; ++i) {
            const auto& m = di->pMemoryBarriers[i];
            const bool dst_att_ok = kNoOptV5Bar2
                ? ((m.dstStageMask & kAttachDst2Legacy) != 0ULL)
                : (((m.dstStageMask & kAttachDst2Strict) != 0ULL) &&
                   ((m.dstAccessMask & (kAttachOnlyAccess | VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT)) != 0ULL));
            if (scb->ran_bindless_comp && (m.srcStageMask & kCompSrc2) != 0ULL && (m.srcAccessMask & kExtImgWrite2) != 0ULL && dst_att_ok) {
                sm_invalidate_storage_image_attaches(scb->dev);
                scb->ran_bindless_comp = false;
                break;
            }
        }
    }
    if (scb->rp_buckets_deferred && scb->pending_syncs.empty() &&
        di->bufferMemoryBarrierCount == 0u && !sm_cb_xfer_any(scb) && !scb->cb_comp_for_comp) {
        return; // Zero GPU commands emitted since last barrier & deferred RP still open!
    }
    if (scb->in_render_pass) sm_sync_subpass_inputs(scb);
    // Opt 18.1a: Zero-heap-allocation stack arrays for <=16 barriers (99.9% of DX12 Bar2 calls!)
    uint8_t synced_stk[16] = {}, stn_synced_stk[16] = {};
    std::vector<uint8_t> synced_heap, stn_synced_heap;
    uint8_t* synced_in_bar = synced_stk;
    uint8_t* stn_synced_in_bar = stn_synced_stk;
    if (__builtin_expect(di->imageMemoryBarrierCount > 16u, 0)) {
        synced_heap.assign(di->imageMemoryBarrierCount, 0u);
        stn_synced_heap.assign(di->imageMemoryBarrierCount, 0u);
        synced_in_bar = synced_heap.data();
        stn_synced_in_bar = stn_synced_heap.data();
    }
    if (!scb->pending_syncs.empty()) {
        if (di->imageMemoryBarrierCount > 0) {
            SmSyncJob jobs[12];
            uint32_t njobs = 0;
            auto flush_jobs = [&]() { if (njobs > 0) { sm_sync_attaches_batch(scb, jobs, njobs); njobs = 0; } };
            for (uint32_t i = 0; i < di->imageMemoryBarrierCount; ++i) {
                const auto& b = di->pImageMemoryBarriers[i];
                auto* si = from_h<SmImage>(b.image);
                if (!si) continue;
                if (!sm_layout_needs_image_sync(b.newLayout) && b.oldLayout == b.newLayout) continue;
                if (sm_layout_needs_image_sync(b.newLayout)) {
                    const uint32_t b_m0 = b.subresourceRange.baseMipLevel;
                    const uint32_t b_mc = (b.subresourceRange.levelCount == VK_REMAINING_MIP_LEVELS) ? (si->mip_levels > b_m0 ? si->mip_levels - b_m0 : 1u) : b.subresourceRange.levelCount;
                    const uint32_t b_l0 = b.subresourceRange.baseArrayLayer;
                    const uint32_t b_lc = (b.subresourceRange.layerCount == VK_REMAINING_ARRAY_LAYERS) ? (si->array_layers > b_l0 ? si->array_layers - b_l0 : 1u) : b.subresourceRange.layerCount;
                    const bool b_single_sub = (b_mc == 1u && b_lc == 1u);
                    for (auto& e : scb->pending_syncs) {
                        if (e.img != si || (!e.color && !e.stencil)) continue;
                        if (e.mip < b_m0 || e.mip >= b_m0 + b_mc) continue;
                        if (si->image_type != VK_IMAGE_TYPE_3D && (e.layer < b_l0 || e.layer >= b_l0 + b_lc)) continue;
                        uint32_t mw = std::max(1u, si->extent.width >> e.mip), mh = std::max(1u, si->extent.height >> e.mip);
                        if (e.color && si->real_img && si->attach_buf) {
                            if (njobs >= 12) flush_jobs();
                            VkImageLayout jlay = b_single_sub ? b.newLayout : ((b.oldLayout != VK_IMAGE_LAYOUT_UNDEFINED) ? b.oldLayout : e.layout);
                            jobs[njobs++] = {si->attach_buf, si->real_img, mw, mh, e.mip, e.layer, jlay, si->image_type == VK_IMAGE_TYPE_3D, si};
                            e.color = false;
                            if (b_single_sub) synced_in_bar[i] = 1u;
                        }
                        if (e.stencil && si->real_stencil_img && si->stencil_buf) {
                            if (njobs >= 12) flush_jobs();
                            jobs[njobs++] = {si->stencil_buf, si->real_stencil_img, mw, mh, e.mip, e.layer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false, si};
                            e.stencil = false;
                            if (b_single_sub) stn_synced_in_bar[i] = 1u;
                        }
                    }
                }
            }
            size_t w = 0;
            for (auto& e : scb->pending_syncs) if (e.color || e.stencil) scb->pending_syncs[w++] = e;
            scb->pending_syncs.resize(w);
            flush_jobs();
        }
        if (di->memoryBarrierCount > 0 && !scb->pending_syncs.empty()) {
            bool need_mb_sync = kNoOptV5Bar2;
            for (uint32_t i = 0; i < di->memoryBarrierCount && !need_mb_sync; ++i) {
                const auto& m = di->pMemoryBarriers[i];
                if (((m.srcAccessMask & (kAttachWrite2 | VK_ACCESS_2_MEMORY_WRITE_BIT)) != 0ULL) &&
                    ((m.srcStageMask & kAttachSrc2) != 0ULL) &&
                    ((m.dstAccessMask & ~kAttachOnlyAccess) != 0ULL)) {
                    need_mb_sync = true;
                }
            }
            if (need_mb_sync) sm_flush_pending_syncs(scb);
        }
    }
    // Opt 18.1b: Vulkan-spec-exact Read-After-Read (RAR) elimination & WAR execution-only precision!
    static const bool kNoBar2RarOpt = (sm_config().no_bar2_rar_opt);
    constexpr VkAccessFlags2 kAnyWriteAccess2 =
        VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT |
        VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT |
        VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT;

    VkMemoryBarrier mbs_stk[17];
    VkBufferMemoryBarrier bbs_stk[16];
    VkImageMemoryBarrier ibs_stk[32];
    std::vector<VkMemoryBarrier> mbs_heap;
    std::vector<VkBufferMemoryBarrier> bbs_heap;
    std::vector<VkImageMemoryBarrier> ibs_heap;
    uint32_t n_mbs = 0u, n_bbs = 0u, n_ibs = 0u;
    auto push_mb = [&](const VkMemoryBarrier& v) {
        if (!mbs_heap.empty()) { mbs_heap.push_back(v); n_mbs = (uint32_t)mbs_heap.size(); }
        else if (n_mbs < 17u)  { mbs_stk[n_mbs++] = v; }
        else { mbs_heap.assign(mbs_stk, mbs_stk + n_mbs); mbs_heap.push_back(v); n_mbs = (uint32_t)mbs_heap.size(); }
    };
    auto push_bb = [&](const VkBufferMemoryBarrier& v) {
        if (!bbs_heap.empty()) { bbs_heap.push_back(v); n_bbs = (uint32_t)bbs_heap.size(); }
        else if (n_bbs < 16u)  { bbs_stk[n_bbs++] = v; }
        else { bbs_heap.assign(bbs_stk, bbs_stk + n_bbs); bbs_heap.push_back(v); n_bbs = (uint32_t)bbs_heap.size(); }
    };
    auto push_ib = [&](const VkImageMemoryBarrier& v) {
        if (!ibs_heap.empty()) { ibs_heap.push_back(v); n_ibs = (uint32_t)ibs_heap.size(); }
        else if (n_ibs < 32u)  { ibs_stk[n_ibs++] = v; }
        else { ibs_heap.assign(ibs_stk, ibs_stk + n_ibs); ibs_heap.push_back(v); n_ibs = (uint32_t)ibs_heap.size(); }
    };

    VkPipelineStageFlags srcS = 0u;
    VkPipelineStageFlags dstS = 0u;
    bool has_war_exec = false;
    for (uint32_t i = 0; i < di->memoryBarrierCount; ++i) {
        const auto& bm = di->pMemoryBarriers[i];
        if (!kNoBar2RarOpt && (bm.srcAccessMask != 0ULL || bm.dstAccessMask != 0ULL) &&
            (bm.srcAccessMask & kAnyWriteAccess2) == 0ULL) {
            if ((bm.dstAccessMask & kAnyWriteAccess2) == 0ULL) {
                continue; // Pure Read-After-Read memory barrier: spec no-op!
            }
            // Opt 19.3: Vulkan §7.1 pure Write-After-Read (WAR) needs execution-only dependency, zero L2 flush/inv!
            srcS |= sanitize_stage2_to_stage1(bm.srcStageMask);
            dstS |= sanitize_stage2_to_stage1(bm.dstStageMask);
            has_war_exec = true;
            continue;
        }
        VkAccessFlags sa = sanitize_access_mask2(bm.srcAccessMask);
        VkAccessFlags da = sanitize_access_mask2(bm.dstAccessMask);
        srcS |= sanitize_stage2_to_stage1(bm.srcStageMask);
        dstS |= sanitize_stage2_to_stage1(bm.dstStageMask);
        ensure_stage_covers_access(srcS, sa);
        ensure_stage_covers_access(dstS, da);
        push_mb({VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, sa, da});
    }
    for (uint32_t i = 0; i < di->bufferMemoryBarrierCount; ++i) {
        const auto& b = di->pBufferMemoryBarriers[i];
        auto* sb = from_h<SmBuffer>(b.buffer);
        if (!sb || !sb->real_buf) continue;
        if (!kNoBar2RarOpt && (b.srcAccessMask != 0ULL || b.dstAccessMask != 0ULL) &&
            (b.srcAccessMask & kAnyWriteAccess2) == 0ULL) {
            if ((b.dstAccessMask & kAnyWriteAccess2) == 0ULL) {
                continue; // Pure Read-After-Read buffer barrier: spec no-op!
            }
            // Opt 19.3: Vulkan §7.1 pure WAR buffer barrier needs execution-only dependency, zero L2 flush/inv!
            srcS |= sanitize_stage2_to_stage1(b.srcStageMask);
            dstS |= sanitize_stage2_to_stage1(b.dstStageMask);
            has_war_exec = true;
            continue;
        }
        VkAccessFlags sa = sanitize_access_mask2(b.srcAccessMask);
        VkAccessFlags da = sanitize_access_mask2(b.dstAccessMask);
        srcS |= sanitize_stage2_to_stage1(b.srcStageMask);
        dstS |= sanitize_stage2_to_stage1(b.dstStageMask);
        ensure_stage_covers_access(srcS, sa);
        ensure_stage_covers_access(dstS, da);
        push_bb({VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, nullptr,
                 sa, da,
                 VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 sb->real_buf, b.offset, b.size});
    }
    bool need_lin_mb = false;
    bool lin_has_src_write = false;
    bool lin_dst_xfer = false;
    bool lin_dst_all_cmd = false;
    bool lin_dst_host = false;
    for (uint32_t i = 0; i < di->imageMemoryBarrierCount; ++i) {
        const auto& b = di->pImageMemoryBarriers[i];
        auto* si = from_h<SmImage>(b.image);
        if (!si || !si->real_img) continue;
        VkAccessFlags sa = sanitize_access_mask2(b.srcAccessMask);
        VkAccessFlags da = sanitize_access_mask2(b.dstAccessMask);
        if (sm_img_always_general(si)) {
            if (b.dstStageMask & (VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT |
                                  VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT |
                                  VK_PIPELINE_STAGE_2_RESOLVE_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT)) {
                lin_dst_xfer = true;
            } else if (b.dstStageMask & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) {
                lin_dst_all_cmd = true;
            }
            if (b.dstStageMask & VK_PIPELINE_STAGE_2_HOST_BIT) lin_dst_host = true;
            bool did_init = false;
            if (!si->real_layout_inited) {
                srcS |= sanitize_stage2_to_stage1(b.srcStageMask);
                dstS |= sanitize_stage2_to_stage1(b.dstStageMask);
                ensure_stage_covers_access(srcS, sa);
                ensure_stage_covers_access(dstS, da);
                VkImageMemoryBarrier imb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    sa, da,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, si->real_img,
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
                push_ib(imb);
                si->real_layout_inited = true;
                did_init = true;
            }
            if (si->stencil_linear_aliased && si->real_stencil_img && !si->stencil_layout_inited) {
                srcS |= sanitize_stage2_to_stage1(b.srcStageMask);
                dstS |= sanitize_stage2_to_stage1(b.dstStageMask);
                ensure_stage_covers_access(srcS, sa);
                ensure_stage_covers_access(dstS, da);
                VkImageMemoryBarrier sim{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                    sa, da,
                    VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, si->real_stencil_img,
                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                push_ib(sim);
                si->stencil_layout_inited = true;
                did_init = true;
            }
            const bool is_pure_rar = !did_init && !kNoBar2RarOpt &&
                (b.srcAccessMask != 0ULL || b.dstAccessMask != 0ULL) &&
                (b.srcAccessMask & kAnyWriteAccess2) == 0ULL && (b.dstAccessMask & kAnyWriteAccess2) == 0ULL;
            if (!is_pure_rar) {
                need_lin_mb = true;
                if (kNoBar2RarOpt || (b.srcAccessMask & kAnyWriteAccess2) != 0ULL ||
                    (b.srcAccessMask == 0ULL && b.dstAccessMask == 0ULL)) {
                    lin_has_src_write = true;
                }
            }
            continue;
        }
        VkImageSubresourceRange sr = b.subresourceRange;
        bool has_stn = si->has_stencil && si->real_stencil_img && (sr.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT);
        if (si->is_depth) sr.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        VkImageLayout oldL = synced_in_bar[i] ? sanitize_layout(b.newLayout) : sanitize_layout(b.oldLayout);
        VkImageLayout newL = sanitize_layout(b.newLayout);
        if (!kNoBar2RarOpt && !has_stn && si->real_layout_inited && oldL == newL &&
            (b.srcAccessMask != 0ULL || b.dstAccessMask != 0ULL) &&
            (b.srcAccessMask & kAnyWriteAccess2) == 0ULL) {
            if ((b.dstAccessMask & kAnyWriteAccess2) == 0ULL) {
                continue; // Same-layout pure Read-After-Read OPTIMAL image barrier: spec no-op!
            }
            // Opt 19.3: Same-layout pure WAR OPTIMAL image barrier needs execution-only dependency!
            srcS |= sanitize_stage2_to_stage1(b.srcStageMask);
            dstS |= sanitize_stage2_to_stage1(b.dstStageMask);
            has_war_exec = true;
            continue;
        }
        srcS |= sanitize_stage2_to_stage1(b.srcStageMask);
        dstS |= sanitize_stage2_to_stage1(b.dstStageMask);
        ensure_stage_covers_access(srcS, sa);
        ensure_stage_covers_access(dstS, da);
        si->real_layout_inited = true;
        VkImageMemoryBarrier imb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                       sa, da,
                       oldL, newL,
                       VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, si->real_img, sr};
        push_ib(imb);
        if (has_stn) {
            if (si->stencil_linear_aliased) {
                if (!si->stencil_layout_inited) {
                    imb.image = si->real_stencil_img;
                    imb.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    imb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                    imb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    push_ib(imb);
                    si->stencil_layout_inited = true;
                }
            } else {
                imb.image = si->real_stencil_img;
                imb.oldLayout = stn_synced_in_bar[i] ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : sanitize_layout(b.oldLayout);
                imb.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                push_ib(imb);
            }
        }
    }
    if (need_lin_mb) {
        if (lin_dst_all_cmd && !lin_dst_xfer) {
            scb->cb_deferred_bar_dst |= (VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT);
            scb->cb_bda_cpy_need_bar = true;
        }
        if (n_mbs == 0u && n_bbs == 0u && n_ibs == 0u && !has_war_exec) {
            // v1.6/v2.0 + Opt 18.1b/29.3: Coalesce redundant linear_aliased-only Sync2 barriers; defer ALL_COMMANDS xfer!
            if (!lin_dst_host) {
                if (!lin_dst_xfer) {
                    if (!scb->cb_comp_for_comp && !scb->cb_xfer_img_dirty) return;
                    if (!scb->cb_xfer_img_dirty) {
                        static const bool kNoRgBarElide2 = (sm_config().no_rg_barrier_elide);
                        if (!kNoRgBarElide2 && !scb->cb_comp_img_unknown) {
                            bool any_conflict = false;
                            constexpr VkAccessFlags2 kWriteDst2 =
                                VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
                            for (uint32_t i = 0; i < di->imageMemoryBarrierCount && !any_conflict; ++i) {
                                const auto& b = di->pImageMemoryBarriers[i];
                                auto* si = from_h<SmImage>(b.image);
                                if (!si || !si->real_img) continue;
                                if (si->has_mem_alias_overlap) { any_conflict = true; break; }
                                const uint32_t m0 = b.subresourceRange.baseMipLevel;
                                const uint32_t mc = (b.subresourceRange.levelCount == VK_REMAINING_MIP_LEVELS) ? (si->mip_levels > m0 ? si->mip_levels - m0 : 1u) : b.subresourceRange.levelCount;
                                const uint32_t l0 = b.subresourceRange.baseArrayLayer;
                                const uint32_t lc = (b.subresourceRange.layerCount == VK_REMAINING_ARRAY_LAYERS) ? (si->array_layers > l0 ? si->array_layers - l0 : 1u) : b.subresourceRange.layerCount;
                                for (uint32_t wi = 0; wi < scb->cb_comp_wr_cnt; ++wi) {
                                    if (sm_cb_comp_img_sub_overlaps(scb->cb_comp_wr_imgs[wi], si, m0, mc, l0, lc)) {
                                        any_conflict = true; break;
                                    }
                                }
                                if (!any_conflict && (b.dstAccessMask & kWriteDst2) != 0ULL) {
                                    for (uint32_t ri = 0; ri < scb->cb_comp_rd_cnt; ++ri) {
                                        if (scb->cb_comp_rd_imgs[ri] == si) { any_conflict = true; break; }
                                    }
                                }
                            }
                            if (!any_conflict) return; // Wave 3B-2/3I: Disjoint always_general barrier elided (even with unrelated CopyBuf)!
                        }
                        if (!kNoBar2RarOpt && !lin_has_src_write) {
                            scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0, 0, nullptr, 0, nullptr, 0, nullptr);
                            return;
                        }
                        if (scb->cb_comp_for_comp) emit_pure_compute_barrier(scb);
                        return;
                    }
                    emit_xfer_to_compute_barrier(scb);
                    return;
                }
                if (!scb->cb_comp_for_comp && !scb->cb_comp_for_xfer && !scb->cb_xfer_for_comp && !scb->cb_xfer_for_xfer) return;
                emit_compute_barrier(scb);
                return;
            }
        }
        const bool lin_need_xfer_src = scb->cb_xfer_for_comp || (lin_dst_xfer && scb->cb_xfer_for_xfer) || (lin_dst_host && sm_cb_xfer_any(scb));
        VkAccessFlags lin_sa = lin_has_src_write
            ? (VK_ACCESS_SHADER_WRITE_BIT | (lin_need_xfer_src ? (VkAccessFlags)VK_ACCESS_TRANSFER_WRITE_BIT : (VkAccessFlags)0u))
            : (VkAccessFlags)0u;
        VkAccessFlags lin_da = lin_has_src_write
            ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
               (lin_dst_xfer ? (VkAccessFlags)(VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT) : (VkAccessFlags)0u) |
               (lin_dst_host ? (VkAccessFlags)VK_ACCESS_HOST_READ_BIT : (VkAccessFlags)0u))
            : (VkAccessFlags)0u;
        srcS |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (lin_need_xfer_src ? (VkPipelineStageFlags)VK_PIPELINE_STAGE_TRANSFER_BIT : (VkPipelineStageFlags)0u);
        dstS |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                (lin_dst_xfer ? (VkPipelineStageFlags)VK_PIPELINE_STAGE_TRANSFER_BIT : (VkPipelineStageFlags)0u) |
                (lin_dst_host ? (VkPipelineStageFlags)VK_PIPELINE_STAGE_HOST_BIT : (VkPipelineStageFlags)0u);
        if (lin_sa != 0u || lin_da != 0u) push_mb({VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, lin_sa, lin_da});
    }
    VkMemoryBarrier* mbs_ptr = mbs_heap.empty() ? mbs_stk : mbs_heap.data();
    VkBufferMemoryBarrier* bbs_ptr = bbs_heap.empty() ? bbs_stk : bbs_heap.data();
    VkImageMemoryBarrier* ibs_ptr = ibs_heap.empty() ? ibs_stk : ibs_heap.data();
    if (n_mbs == 0u && n_bbs == 0u && n_ibs == 0u && !need_lin_mb && !has_war_exec) return;
    // Opt 29.1: If a Hopper Compute BDA copy emulated a prior TRANSFER write, promote TRANSFER src -> COMPUTE|TRANSFER
    // so any subsequent TRANSFER -> COMPUTE/TRANSFER/DRAW_INDIRECT/HOST barrier is 100% Vulkan-spec-exact!
    if (scb->cb_comp_emulated_xfer && (srcS & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u) {
        srcS |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        for (uint32_t i = 0; i < n_mbs; ++i)
            if (mbs_ptr[i].srcAccessMask & (VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT))
                mbs_ptr[i].srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
        for (uint32_t i = 0; i < n_bbs; ++i)
            if (bbs_ptr[i].srcAccessMask & (VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT))
                bbs_ptr[i].srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
        for (uint32_t i = 0; i < n_ibs; ++i)
            if (ibs_ptr[i].srcAccessMask & (VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT))
                ibs_ptr[i].srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
    }
    static const bool kNoOptV26Bar = (sm_config().no_opt_v26_bar);
    static const bool kNoOptV28XferBar = (sm_config().no_opt_v28_xfer);
    static const bool kNoOptV29Bar = (sm_config().no_opt_v29_bar);
    if (!kNoOptV26Bar && n_bbs == 0u && !(dstS & VK_PIPELINE_STAGE_HOST_BIT) && (n_ibs == 0u || !kNoOptV29Bar)) {
        // Opt 29.2: Check whether any image memory barrier explicitly involves a TRANSFER layout (TRANSFER_SRC/DST)
        bool ib_src_xfer = false, ib_dst_xfer = false;
        for (uint32_t i = 0; i < n_ibs; ++i) {
            if (ibs_ptr[i].oldLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ||
                ibs_ptr[i].oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) ib_src_xfer = true;
            if (ibs_ptr[i].newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ||
                ibs_ptr[i].newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) ib_dst_xfer = true;
        }
        // Opt 29.1/30.1: Defer pure COMPUTE -> TRANSFER global barrier (n_ibs==0) until an actual Copy Engine command runs;
        // also handles TRANSFER -> TRANSFER when prior transfer was emulated on Hopper Compute BDA and !cb_xfer_for_xfer!
        if (!kNoOptV29Bar && n_ibs == 0u && dstS == VK_PIPELINE_STAGE_TRANSFER_BIT &&
            (srcS == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT ||
             (srcS == (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT) && !scb->cb_xfer_for_xfer))) {
            scb->cb_deferred_bar_dst |= VK_PIPELINE_STAGE_TRANSFER_BIT;
            scb->cb_bda_cpy_need_bar = true;
            return;
        }
        // Opt 26.1/28.1/29.2 Step 1: Narrow ALL_COMMANDS (COMPUTE|TRANSFER|DRAW_INDIRECT) dst -> pure COMPUTE first,
        // deferring TRANSFER & DRAW_INDIRECT until an actual Transfer / DispatchIndirect / EndCB arrives!
        const VkPipelineStageFlags defer_bits = dstS & (VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT);
        const bool can_defer_v28 = !kNoOptV28XferBar
            ? ((srcS & ~(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT)) == 0u && srcS != 0u)
            : (!sm_cb_xfer_any(scb) && srcS == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        if (can_defer_v28 && !ib_dst_xfer &&
            (dstS & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) != 0u && defer_bits != 0u &&
            (dstS & ~(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT)) == 0u) {
            bool all_mb_keep_comp = true;
            constexpr VkAccessFlags kNonCompDst = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
            for (uint32_t i = 0; i < n_mbs; ++i) {
                if (mbs_ptr[i].dstAccessMask != 0u && (mbs_ptr[i].dstAccessMask & ~kNonCompDst) == 0u) {
                    all_mb_keep_comp = false; break;
                }
            }
            for (uint32_t i = 0; i < n_ibs && all_mb_keep_comp; ++i) {
                if (ibs_ptr[i].dstAccessMask != 0u && (ibs_ptr[i].dstAccessMask & ~kNonCompDst) == 0u) {
                    all_mb_keep_comp = false; break;
                }
            }
            if (all_mb_keep_comp) {
                scb->cb_deferred_bar_dst |= defer_bits;
                if (defer_bits & VK_PIPELINE_STAGE_TRANSFER_BIT) scb->cb_bda_cpy_need_bar = true;
                dstS = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                auto narrow_da = [&](VkAccessFlags& da, VkAccessFlags& sa) {
                    da &= ~kNonCompDst;
                    if (da & VK_ACCESS_MEMORY_READ_BIT)  da = (da & ~VK_ACCESS_MEMORY_READ_BIT)  | VK_ACCESS_SHADER_READ_BIT;
                    if (da & VK_ACCESS_MEMORY_WRITE_BIT) da = (da & ~VK_ACCESS_MEMORY_WRITE_BIT) | VK_ACCESS_SHADER_WRITE_BIT;
                    if (sa & VK_ACCESS_MEMORY_WRITE_BIT) {
                        sa = (sa & ~VK_ACCESS_MEMORY_WRITE_BIT) | VK_ACCESS_SHADER_WRITE_BIT |
                             ((srcS & VK_PIPELINE_STAGE_TRANSFER_BIT) ? (VkAccessFlags)VK_ACCESS_TRANSFER_WRITE_BIT : (VkAccessFlags)0u);
                    }
                };
                for (uint32_t i = 0; i < n_mbs; ++i) narrow_da(mbs_ptr[i].dstAccessMask, mbs_ptr[i].srcAccessMask);
                for (uint32_t i = 0; i < n_ibs; ++i) narrow_da(ibs_ptr[i].dstAccessMask, ibs_ptr[i].srcAccessMask);
            }
        }
        // Opt 26.1/28.1/29.2 Step 2: Strip TRANSFER from srcS/srcAccessMask whenever ZERO transfer writes are dirty for ANY remaining dst stage!
        const bool need_xsrc_for_dst = ib_src_xfer ||
            (((dstS & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) != 0u) && scb->cb_xfer_for_comp) ||
            (((dstS & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u)       && scb->cb_xfer_for_xfer) ||
            (((dstS & VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT) != 0u)  && scb->cb_xfer_for_ind);
        if (!need_xsrc_for_dst && (srcS & VK_PIPELINE_STAGE_TRANSFER_BIT)) {
            srcS &= ~VK_PIPELINE_STAGE_TRANSFER_BIT;
            for (uint32_t i = 0; i < n_mbs; ++i)
                mbs_ptr[i].srcAccessMask &= ~(VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            for (uint32_t i = 0; i < n_ibs; ++i)
                ibs_ptr[i].srcAccessMask &= ~(VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            if (n_ibs == 0u && srcS == 0u) return;
        }
        // Opt 26.1/28.1 Step 3: Skip dead global memory barrier (only when n_ibs == 0!) if ZERO dirty producers exist!
        if (n_ibs == 0u) {
            const bool need_c = ((dstS & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) != 0u) && (scb->cb_comp_for_comp || scb->cb_xfer_for_comp);
            const bool need_x = ((dstS & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u)       && (scb->cb_comp_for_xfer || scb->cb_xfer_for_xfer);
            const bool need_i = ((dstS & VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT) != 0u)  && (scb->cb_comp_for_ind  || scb->cb_xfer_for_ind);
            if (!need_c && !need_x && !need_i) return;
        }
    } else if (n_bbs == 0u && n_ibs == 0u &&
        !(dstS & (VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT))) {
        const bool dst_xfer = (dstS & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u;
        if (!dst_xfer) {
            if (!scb->cb_comp_for_comp && !scb->cb_xfer_for_comp) return;
            if (!scb->cb_xfer_for_comp && (srcS & VK_PIPELINE_STAGE_TRANSFER_BIT)) {
                srcS &= ~VK_PIPELINE_STAGE_TRANSFER_BIT;
                for (uint32_t i = 0; i < n_mbs; ++i) mbs_ptr[i].srcAccessMask &= ~(VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
                if (srcS == 0u) srcS = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            }
        } else {
            if (!scb->cb_comp_for_comp && !scb->cb_comp_for_xfer && !scb->cb_xfer_for_comp && !scb->cb_xfer_for_xfer) return;
        }
    }
    if (srcS == 0u) srcS = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    if (dstS == 0u) dstS = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    static const bool kBarProf = (sm_config().bar_prof);
    if (__builtin_expect(kBarProf, 0)) {
        static std::atomic<uint64_t> bp_emit{0}, bp_mb{0}, bp_bb{0}, bp_ib{0}, bp_ib_same{0}, bp_war{0}, bp_lin{0};
        static std::atomic<uint64_t> bp_mb_cs{0}, bp_mb_cs_nobda{0}, bp_mb_xfer{0};
        bp_emit.fetch_add(1, std::memory_order_relaxed);
        if (n_mbs) {
            bp_mb.fetch_add(1, std::memory_order_relaxed);
            if (n_bbs == 0u && n_ibs == 0u && srcS == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT && dstS == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) {
                bp_mb_cs.fetch_add(1, std::memory_order_relaxed);
                if (!scb->cur_comp_pipe || scb->cur_comp_pipe->bda_write_mode == 0u)
                    bp_mb_cs_nobda.fetch_add(1, std::memory_order_relaxed);
            } else if ((srcS | dstS) & VK_PIPELINE_STAGE_TRANSFER_BIT) {
                bp_mb_xfer.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (n_bbs) bp_bb.fetch_add(1, std::memory_order_relaxed);
        if (n_ibs) {
            bp_ib.fetch_add(1, std::memory_order_relaxed);
            bool all_same = true;
            for (uint32_t ii = 0; ii < n_ibs; ++ii) if (ibs_ptr[ii].oldLayout != ibs_ptr[ii].newLayout) { all_same = false; break; }
            if (all_same) bp_ib_same.fetch_add(1, std::memory_order_relaxed);
        }
        if (has_war_exec && n_mbs == 0u && n_bbs == 0u && n_ibs == 0u) bp_war.fetch_add(1, std::memory_order_relaxed);
        if (need_lin_mb) bp_lin.fetch_add(1, std::memory_order_relaxed);
        uint64_t n_e = bp_emit.load(std::memory_order_relaxed);
        if ((n_e % 20000ULL) == 0ULL) {
            fprintf(stderr, "[SmBar2-PROF] emit=%llu (mb=%llu[cs2cs=%llu nobda=%llu xfer=%llu] bb=%llu ib=%llu[sameLay=%llu] warOnly=%llu linMb=%llu)\n",
                    (unsigned long long)n_e, (unsigned long long)bp_mb.load(std::memory_order_relaxed),
                    (unsigned long long)bp_mb_cs.load(std::memory_order_relaxed),
                    (unsigned long long)bp_mb_cs_nobda.load(std::memory_order_relaxed),
                    (unsigned long long)bp_mb_xfer.load(std::memory_order_relaxed),
                    (unsigned long long)bp_bb.load(std::memory_order_relaxed), (unsigned long long)bp_ib.load(std::memory_order_relaxed),
                    (unsigned long long)bp_ib_same.load(std::memory_order_relaxed), (unsigned long long)bp_war.load(std::memory_order_relaxed),
                    (unsigned long long)bp_lin.load(std::memory_order_relaxed));
            fflush(stderr);
        }
    }
    scb->dev->fn.CmdPipelineBarrier(scb->real_cb, srcS, dstS, di->dependencyFlags,
                                    n_mbs, mbs_ptr, n_bbs, bbs_ptr, n_ibs, ibs_ptr);
    if (n_mbs > 0u) {
        VkAccessFlags cov_s = 0, cov_d = 0;
        for (uint32_t i = 0; i < n_mbs; ++i) { cov_s |= mbs_ptr[i].srcAccessMask; cov_d |= mbs_ptr[i].dstAccessMask; }
        const bool s_comp = (srcS & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) != 0u &&
                            (cov_s & (VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT)) != 0u;
        const bool s_xfer = (srcS & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u &&
                            (cov_s & (VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT)) != 0u;
        const bool d_comp_rw = (dstS & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) != 0u &&
                               ((cov_d & VK_ACCESS_MEMORY_READ_BIT) || (cov_d & VK_ACCESS_SHADER_READ_BIT)) &&
                               ((cov_d & VK_ACCESS_MEMORY_WRITE_BIT) || (cov_d & VK_ACCESS_SHADER_WRITE_BIT));
        const bool d_xfer_rw = (dstS & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u &&
                               ((cov_d & VK_ACCESS_MEMORY_READ_BIT) || (cov_d & VK_ACCESS_TRANSFER_READ_BIT)) &&
                               ((cov_d & VK_ACCESS_MEMORY_WRITE_BIT) || (cov_d & VK_ACCESS_TRANSFER_WRITE_BIT));
        const bool d_ind_r = (dstS & VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT) != 0u &&
                             ((cov_d & VK_ACCESS_MEMORY_READ_BIT) || (cov_d & VK_ACCESS_INDIRECT_COMMAND_READ_BIT));
        if (s_comp && d_comp_rw) { scb->cb_comp_for_comp = false; sm_cb_clear_comp_img_track(scb); }
        if (s_comp && d_xfer_rw) { scb->cb_comp_for_xfer = false; scb->cb_deferred_bar_dst &= ~VK_PIPELINE_STAGE_TRANSFER_BIT; }
        if (s_comp && d_ind_r)   { scb->cb_comp_for_ind  = false; scb->cb_deferred_bar_dst &= ~VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT; }
        if (s_xfer && d_comp_rw) sm_cb_clear_xfer_comp(scb);
        if (s_xfer && d_xfer_rw) { scb->cb_xfer_for_xfer = false; scb->cb_deferred_bar_dst &= ~VK_PIPELINE_STAGE_TRANSFER_BIT; }
        if (s_xfer && d_ind_r)   { scb->cb_xfer_for_ind  = false; scb->cb_deferred_bar_dst &= ~VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT; }
        if ((dstS & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u && scb->cb_comp_for_comp) scb->cb_bda_cpy_need_bar = true;
        if (!scb->cb_comp_for_comp && !scb->cb_comp_for_xfer && !scb->cb_comp_for_ind) scb->cb_comp_emulated_xfer = false;
    } else if ((dstS & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u) {
        scb->cb_bda_cpy_need_bar = true;
    }
}

VKAPI_ATTR VkResult VKAPI_CALL sm_QueueSubmit2(
        VkQueue queue, uint32_t count, const VkSubmitInfo2* submits, VkFence fence) {
    if (__builtin_expect(sm_trace_sync_on(), 0)) {
        fprintf(stderr, "[SmSync] QueueSubmit2(q=%p, n=%u, fence=%p)", (void*)queue, count, (void*)fence);
        for (uint32_t i = 0; i < count; ++i) {
            fprintf(stderr, " [%u:cb=%u w(", i, submits[i].commandBufferInfoCount);
            for (uint32_t j = 0; j < submits[i].waitSemaphoreInfoCount; ++j)
                fprintf(stderr, "%s%p=%llu", j ? "," : "", (void*)submits[i].pWaitSemaphoreInfos[j].semaphore, (unsigned long long)submits[i].pWaitSemaphoreInfos[j].value);
            fprintf(stderr, ") s(");
            for (uint32_t j = 0; j < submits[i].signalSemaphoreInfoCount; ++j)
                fprintf(stderr, "%s%p=%llu", j ? "," : "", (void*)submits[i].pSignalSemaphoreInfos[j].semaphore, (unsigned long long)submits[i].pSignalSemaphoreInfos[j].value);
            fprintf(stderr, ")]");
        }
        fprintf(stderr, "\n"); fflush(stderr);
    }
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_sfence();
#endif
    auto* q = reinterpret_cast<SmQueue*>(queue);
    if (sm_graph_dump_active()) {
        for (uint32_t i = 0; i < count; ++i) {
            fprintf(stderr, "[SmGraph] SUBMIT2(sub=%u/%u ncb=%u wait=%u sig=%u fence=%p cbs=",
                    i, count, submits[i].commandBufferInfoCount, submits[i].waitSemaphoreInfoCount,
                    submits[i].signalSemaphoreInfoCount, (void*)fence);
            for (uint32_t j = 0; j < submits[i].commandBufferInfoCount; ++j)
                fprintf(stderr, "%s%p", j ? "," : "", (void*)submits[i].pCommandBufferInfos[j].commandBuffer);
            fprintf(stderr, ")\n");
        }
    }
    if (__builtin_expect(g_sm_tap_enabled, 0)) {
        for (uint32_t i = 0; i < count; ++i) {
            if (submits[i].commandBufferInfoCount > 0 && submits[i].pCommandBufferInfos) {
                std::vector<SmCommandBuffer*> scbs(submits[i].commandBufferInfoCount);
                for (uint32_t j = 0; j < submits[i].commandBufferInfoCount; ++j)
                    scbs[j] = reinterpret_cast<SmCommandBuffer*>(submits[i].pCommandBufferInfos[j].commandBuffer);
                sm_tap_on_submit(scbs.data(), (uint32_t)scbs.size());
            }
            sm_tap_on_submit_sync(fence, submits[i].pSignalSemaphoreInfos, submits[i].signalSemaphoreInfoCount);
        }
    }
    if (__builtin_expect(g_sm_calllog_enabled, 0)) {
        for (uint32_t i = 0; i < count; ++i) {
            if (submits[i].commandBufferInfoCount > 0 && submits[i].pCommandBufferInfos) {
                std::vector<void*> scbs(submits[i].commandBufferInfoCount);
                for (uint32_t j = 0; j < submits[i].commandBufferInfoCount; ++j)
                    scbs[j] = reinterpret_cast<void*>(submits[i].pCommandBufferInfos[j].commandBuffer);
                sm_calllog_on_submit(scbs.data(), (uint32_t)scbs.size());
            }
        }
    }
    if (q->dev->fn.QueueSubmit2) {
        bool has_dag_segs = false;
        for (uint32_t i = 0; i < count && !has_dag_segs; ++i) {
            for (uint32_t j = 0; j < submits[i].commandBufferInfoCount; ++j) {
                if (!reinterpret_cast<SmCommandBuffer*>(submits[i].pCommandBufferInfos[j].commandBuffer)->dag_segs.empty()) {
                    has_dag_segs = true;
                    break;
                }
            }
        }
        if (has_dag_segs) {
            VkResult r = sm_dag_execute_submit2(q, count, submits, fence);
            if (g_sm_prof_en) g_sm_prof.submits.fetch_add(1, std::memory_order_relaxed);
            sm_xray_on_submit(q);
            return r;
        }
        // Forward directly to native vkQueueSubmit2 so 64-bit Timeline Semaphores & values work 100% natively!
        std::vector<VkSubmitInfo2> mod(count);
        std::vector<std::vector<VkSemaphoreSubmitInfo>> wsems(count), ssems(count);
        std::vector<std::vector<VkCommandBufferSubmitInfo>> cbs(count);
        for (uint32_t i = 0; i < count; ++i) {
            mod[i] = submits[i];
            if (submits[i].waitSemaphoreInfoCount > 0 && submits[i].pWaitSemaphoreInfos) {
                wsems[i].assign(submits[i].pWaitSemaphoreInfos, submits[i].pWaitSemaphoreInfos + submits[i].waitSemaphoreInfoCount);
                for (auto& ws : wsems[i]) ws.stageMask = sanitize_stage_mask2(ws.stageMask);
                mod[i].pWaitSemaphoreInfos = wsems[i].data();
            }
            if (submits[i].commandBufferInfoCount > 0 && submits[i].pCommandBufferInfos) {
                cbs[i].assign(submits[i].pCommandBufferInfos, submits[i].pCommandBufferInfos + submits[i].commandBufferInfoCount);
                for (auto& cb : cbs[i]) cb.commandBuffer = reinterpret_cast<SmCommandBuffer*>(cb.commandBuffer)->real_cb;
                mod[i].pCommandBufferInfos = cbs[i].data();
            }
            if (submits[i].signalSemaphoreInfoCount > 0 && submits[i].pSignalSemaphoreInfos) {
                ssems[i].assign(submits[i].pSignalSemaphoreInfos, submits[i].pSignalSemaphoreInfos + submits[i].signalSemaphoreInfoCount);
                for (auto& ss : ssems[i]) ss.stageMask = sanitize_stage_mask2(ss.stageMask);
                mod[i].pSignalSemaphoreInfos = ssems[i].data();
            }
        }
        uint64_t t0_s2 = g_sm_tldiag_env ? sm_prof_now_us() : 0;
        VkResult r = VK_SUCCESS;
        {
            std::lock_guard<std::mutex> qlk(q->mtx);
            r = q->dev->fn.QueueSubmit2(q->real_q, count, mod.data(), fence);
            static const bool kFaultSync = (sm_config().fault_sync);
            if (g_sm_fault_trace_en && kFaultSync && r == VK_SUCCESS && count > 0) {
                bool has_cb = false;
                for (uint32_t i = 0; i < count; ++i)
                    if (submits[i].commandBufferInfoCount > 0) { has_cb = true; break; }
                if (has_cb) {
                    VkResult wr = q->dev->fn.QueueWaitIdle(q->real_q);
                    if (wr != VK_SUCCESS) {
                        sm_fault_bc_dump("QueueSubmit2/QueueWaitIdle", wr);
                        r = wr;
                    }
                }
            }
        }
        if (r != VK_SUCCESS) sm_fault_bc_dump("QueueSubmit2", r);
        if (g_sm_tldiag_env) {
            uint64_t sv0 = (count && submits[0].signalSemaphoreInfoCount >= 1 && submits[0].pSignalSemaphoreInfos) ? submits[0].pSignalSemaphoreInfos[0].value : 0ull;
            uint64_t sv1 = (count && submits[0].signalSemaphoreInfoCount >= 2 && submits[0].pSignalSemaphoreInfos) ? submits[0].pSignalSemaphoreInfos[1].value : 0ull;
            sm_tldiag_rec("SUBMIT2", t0_s2, sm_prof_now_us() - t0_s2, count ? submits[0].commandBufferInfoCount : 0, sv0, sv1);
        }
        if (g_sm_prof_en) g_sm_prof.submits.fetch_add(1, std::memory_order_relaxed);
        sm_xray_on_submit(q);
        SM_TRACE("QueueSubmit2(n=%u, cb0=%u, w0=%u, s0=%u, sval0=%llu, fence=%p) -> %d",
                 count, count ? submits[0].commandBufferInfoCount : 0,
                 count ? submits[0].waitSemaphoreInfoCount : 0,
                 count ? submits[0].signalSemaphoreInfoCount : 0,
                 (count && submits[0].signalSemaphoreInfoCount && submits[0].pSignalSemaphoreInfos) ? (unsigned long long)submits[0].pSignalSemaphoreInfos[0].value : 0ull,
                 (void*)fence, (int)r);
        if (r == VK_ERROR_DEVICE_LOST) q->dev->device_lost.store(true, std::memory_order_release);
        if (r != VK_SUCCESS) fprintf(stderr, "[SmRast] ERROR: QueueSubmit2 returned %d\n", (int)r);
        return r;
    }
    // Fallback preserving Timeline Semaphore values via VkTimelineSemaphoreSubmitInfo
    std::vector<VkSubmitInfo> sis(count);
    std::vector<VkTimelineSemaphoreSubmitInfo> tsis(count);
    std::vector<std::vector<VkCommandBuffer>> cbs(count);
    std::vector<std::vector<VkSemaphore>> wsems(count), ssems(count);
    std::vector<std::vector<uint64_t>> wvals(count), svals(count);
    std::vector<std::vector<VkPipelineStageFlags>> wstages(count);
    for (uint32_t i = 0; i < count; ++i) {
        sis[i].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        tsis[i].sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        for (uint32_t j = 0; j < submits[i].waitSemaphoreInfoCount; ++j) {
            wsems[i].push_back(submits[i].pWaitSemaphoreInfos[j].semaphore);
            wvals[i].push_back(submits[i].pWaitSemaphoreInfos[j].value);
            wstages[i].push_back(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }
        for (uint32_t j = 0; j < submits[i].commandBufferInfoCount; ++j) {
            cbs[i].push_back(reinterpret_cast<SmCommandBuffer*>(submits[i].pCommandBufferInfos[j].commandBuffer)->real_cb);
        }
        for (uint32_t j = 0; j < submits[i].signalSemaphoreInfoCount; ++j) {
            ssems[i].push_back(submits[i].pSignalSemaphoreInfos[j].semaphore);
            svals[i].push_back(submits[i].pSignalSemaphoreInfos[j].value);
        }
        tsis[i].waitSemaphoreValueCount = (uint32_t)wvals[i].size();
        tsis[i].pWaitSemaphoreValues = wvals[i].data();
        tsis[i].signalSemaphoreValueCount = (uint32_t)svals[i].size();
        tsis[i].pSignalSemaphoreValues = svals[i].data();
        sis[i].pNext = &tsis[i];
        sis[i].waitSemaphoreCount = (uint32_t)wsems[i].size();
        sis[i].pWaitSemaphores = wsems[i].data();
        sis[i].pWaitDstStageMask = wstages[i].data();
        sis[i].commandBufferCount = (uint32_t)cbs[i].size();
        sis[i].pCommandBuffers = cbs[i].data();
        sis[i].signalSemaphoreCount = (uint32_t)ssems[i].size();
        sis[i].pSignalSemaphores = ssems[i].data();
    }
    return q->dev->fn.QueueSubmit(q->real_q, count, sis.data(), fence);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdPipelineBarrier(
        VkCommandBuffer cb, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS, VkDependencyFlags dep,
        uint32_t mbc, const VkMemoryBarrier* mbs, uint32_t bbc, const VkBufferMemoryBarrier* bbs,
        uint32_t ibc, const VkImageMemoryBarrier* ibs) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BARRIER;
        uint32_t mbc_s = mbs ? mbc : 0u;
        uint32_t bbc_s = bbs ? bbc : 0u;
        uint32_t ibc_s = ibs ? ibc : 0u;
        c.u[0] = (uint32_t)srcS; c.u[1] = (uint32_t)dstS; c.u[2] = (uint32_t)dep;
        c.u[3] = mbc_s; c.u[4] = bbc_s; c.u[5] = ibc_s; c.u[6] = 1u; // Sync1 lossless payload
        size_t tot = mbc_s * sizeof(VkMemoryBarrier) + bbc_s * sizeof(VkBufferMemoryBarrier) + ibc_s * sizeof(VkImageMemoryBarrier);
        c.blob.resize(tot);
        uint8_t* p = c.blob.data();
        for (uint32_t i = 0; i < mbc_s; ++i) {
            VkMemoryBarrier m = mbs[i]; m.pNext = nullptr;
            memcpy(p, &m, sizeof(m)); p += sizeof(m);
        }
        for (uint32_t i = 0; i < bbc_s; ++i) {
            VkBufferMemoryBarrier b = bbs[i]; b.pNext = nullptr;
            memcpy(p, &b, sizeof(b)); p += sizeof(b);
        }
        for (uint32_t i = 0; i < ibc_s; ++i) {
            VkImageMemoryBarrier im = ibs[i]; im.pNext = nullptr;
            memcpy(p, &im, sizeof(im)); p += sizeof(im);
        }
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (scb->in_dyn_rendering) sm_sync_dyn_local_read(scb);
    constexpr VkAccessFlags kAttachOnlyA =
        VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr VkAccessFlags kBufWriteA =
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    constexpr VkAccessFlags kHostA = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT;
    static const bool kNoOptV5Bar1 = (sm_config().no_opt_v5);
    constexpr VkAccessFlags kAttachWrite1 =
        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr VkPipelineStageFlags kAttachSrc1 =
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    if (scb->rp_buckets_deferred) {
        bool must_flush_rp = false;
        for (uint32_t i = 0; i < bbc && !must_flush_rp; ++i)
            if ((bbs[i].dstAccessMask & kBufWriteA) != 0u) must_flush_rp = true;
        for (uint32_t i = 0; i < mbc && !must_flush_rp; ++i) {
            if ((mbs[i].dstAccessMask & kHostA) != 0u) must_flush_rp = true;
            else if (scb->deferred_rp_has_opt_sync &&
                     ((mbs[i].srcAccessMask & (kAttachWrite1 | VK_ACCESS_MEMORY_WRITE_BIT)) != 0u) &&
                     ((srcS & kAttachSrc1) != 0u) && ((mbs[i].dstAccessMask & ~kAttachOnlyA) != 0u))
                must_flush_rp = true;
        }
        for (uint32_t i = 0; i < ibc && !must_flush_rp; ++i) {
            auto* si = from_h<SmImage>(ibs[i].image);
            if (!si) continue;
            bool is_def_att = (si == scb->deferred_rp_dep);
            for (uint32_t r = 0; !is_def_att && r < scb->deferred_rp_col_cnt; ++r)
                if (si == scb->deferred_rp_cols[r]) is_def_att = true;
            if (is_def_att) {
                if (si->linear_aliased) {
                    if ((ibs[i].dstAccessMask & kHostA) != 0u || !si->real_layout_inited) must_flush_rp = true;
                } else {
                    if (kNoOptV5Bar1 || sm_layout_needs_image_sync(ibs[i].newLayout) ||
                        ibs[i].oldLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
                        (ibs[i].dstAccessMask & ~kAttachOnlyA) != 0u || (ibs[i].dstAccessMask & kHostA) != 0u)
                        must_flush_rp = true;
                }
            }
        }
        if (must_flush_rp) {
            scb->rp_buckets_deferred = false;
            if (g_sm_prof_en) g_sm_prof.wave_xrp_bar.fetch_add(1, std::memory_order_relaxed);
            sm_flush_draw_batch(scb);
        }
    } else {
        sm_flush_draw_batch(scb);
    }
    if (!scb->wave_rt_jobs.empty()) {
        constexpr VkPipelineStageFlags kSrcFsStage =
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
        constexpr VkPipelineStageFlags kDstXferStage =
            VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        const bool is_war_xfer_stage = ((srcS & kSrcFsStage) != 0u && (dstS & kDstXferStage) != 0u);
        static const bool kNoLazyBarWave1 = (sm_config().no_lazy_bar_wave);
        const bool any_ovf_imgs1 = scb->dev->any_ds_imgs_overflow.load(std::memory_order_relaxed);
        for (uint32_t i = 0; i < ibc; ++i) {
            auto* si = from_h<SmImage>(ibs[i].image);
            if (!si) continue;
            const bool need_img_wf = (kNoLazyBarWave1 || !si->linear_aliased || !si->real_layout_inited ||
                                      si->has_mem_alias_overlap || any_ovf_imgs1 ||
                                      (ibs[i].dstAccessMask & kHostA) != 0u);
            if (need_img_wf &&
                (sm_layout_needs_image_sync(ibs[i].newLayout) || (ibs[i].dstAccessMask & ~kAttachOnlyA) != 0u ||
                 (ibs[i].dstAccessMask & kHostA) != 0u)) {
                sm_wave_flush_if_img(scb, si, "bar1_img");
            }
        }
        for (uint32_t i = 0; i < bbc; ++i) {
            auto* sb = from_h<SmBuffer>(bbs[i].buffer);
            if (sb && sb->real_buf && ((bbs[i].dstAccessMask & kBufWriteA) != 0u || is_war_xfer_stage))
                sm_wave_flush_if_buf_write(scb, sb->real_buf, bbs[i].offset,
                                           (bbs[i].size == VK_WHOLE_SIZE) ? UINT64_MAX : (bbs[i].offset + bbs[i].size), "bar");
        }
        if (!scb->wave_rt_jobs.empty() && mbc > 0) {
            constexpr VkPipelineStageFlags kDstCompStage =
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            bool any_aliased = false, any_fs_job = false;
            for (const auto& j : scb->wave_rt_jobs) {
                if (j.has_fs) any_fs_job = true;
                if (j.dep_img && j.dep_img->has_mem_alias_overlap) any_aliased = true;
                for (uint32_t r = 0; r < SM_MAX_MRT && !any_aliased; ++r)
                    if (j.col_imgs[r] && j.col_imgs[r]->has_mem_alias_overlap) any_aliased = true;
            }
            for (uint32_t i = 0; i < mbc; ++i) {
                bool bindless_raw = sm_dx12_barrier_sync_enabled() &&
                                    scb->dev->any_ds_imgs_overflow.load(std::memory_order_relaxed) &&
                                    ((mbs[i].srcAccessMask & kAttachOnlyA) != 0u) && ((mbs[i].dstAccessMask & ~kAttachOnlyA) != 0u);
                bool bindless_war = sm_dx12_barrier_sync_enabled() && any_fs_job &&
                                    (scb->dev->any_ds_bufs_overflow.load(std::memory_order_relaxed) ||
                                     scb->dev->any_app_cs_uses_bda.load(std::memory_order_relaxed)) &&
                                    ((srcS & kSrcFsStage) != 0u) &&
                                    ((dstS & kDstCompStage) != 0u) && ((mbs[i].dstAccessMask & kBufWriteA) != 0u);
                bool alias_raw = any_aliased && ((mbs[i].dstAccessMask & ~kAttachOnlyA) != 0u) &&
                                 (kNoOptV5Bar1 || (((mbs[i].srcAccessMask & (kAttachWrite1 | VK_ACCESS_MEMORY_WRITE_BIT)) != 0u) &&
                                                   ((srcS & kAttachSrc1) != 0u)));
                if ((mbs[i].dstAccessMask & kHostA) != 0u || alias_raw ||
                    bindless_raw || bindless_war) {
                    sm_wave_flush_all(scb, bindless_war ? 2u : 0u);
                    break;
                }
            }
        }
        if (!scb->wave_rt_jobs.empty() && is_war_xfer_stage && (mbc > 0u || (bbc == 0u && ibc == 0u))) {
            if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 80u) {
                fprintf(stderr, "[WaveDiag] BAR_WAR_XFER cb=%p jobs=%zu src=0x%x dst=0x%x mbc=%u\n",
                        (void*)scb, scb->wave_rt_jobs.size(), (unsigned)srcS, (unsigned)dstS, mbc);
            }
            for (auto& j : scb->wave_rt_jobs) j.war_xfer_synced = true;
        }
    }
    if (sm_dx12_barrier_sync_enabled()) {
        constexpr VkAccessFlags kExtImgWrite =
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        constexpr VkPipelineStageFlags kCompSrc =
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT |
            VK_PIPELINE_STAGE_TRANSFER_BIT;
        constexpr VkPipelineStageFlags kAttachDst =
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        for (uint32_t i = 0; i < ibc; ++i) {
            auto* si = from_h<SmImage>(ibs[i].image);
            if (!si || si->linear_aliased || si->is_swapchain) continue;
            bool ext_wr = ((ibs[i].srcAccessMask & kExtImgWrite) != 0u) ||
                          (((ibs[i].srcAccessMask & VK_ACCESS_MEMORY_WRITE_BIT) != 0u) &&
                           ((srcS & (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT)) != 0u));
            if (ext_wr ||
                ((si->usage & VK_IMAGE_USAGE_STORAGE_BIT) && ibs[i].oldLayout == VK_IMAGE_LAYOUT_GENERAL &&
                 ibs[i].newLayout != VK_IMAGE_LAYOUT_GENERAL)) {
                si->attach_dirty = false;
                si->real_img_dirty_external = true;
            }
        }
        for (uint32_t i = 0; i < mbc; ++i) {
            if ((srcS & kCompSrc) != 0u && (mbs[i].srcAccessMask & kExtImgWrite) != 0u &&
                (dstS & kAttachDst) != 0u) {
                sm_invalidate_storage_image_attaches(scb->dev);
                break;
            }
        }
    }
    if (scb->rp_buckets_deferred && scb->pending_syncs.empty() &&
        bbc == 0u && !sm_cb_xfer_any(scb) && !scb->cb_comp_for_comp) {
        return;
    }
    if (scb->in_render_pass) sm_sync_subpass_inputs(scb);
    std::vector<bool> synced_in_bar(ibc, false);
    if (!scb->pending_syncs.empty()) {
        if (ibc > 0) {
            SmSyncJob jobs[12];
            uint32_t njobs = 0;
            auto flush_jobs = [&]() { if (njobs > 0) { sm_sync_attaches_batch(scb, jobs, njobs); njobs = 0; } };
            for (uint32_t i = 0; i < ibc; ++i) {
                const auto& b = ibs[i];
                auto* si = from_h<SmImage>(b.image);
                if (!si) continue;
                if (sm_layout_needs_image_sync(b.newLayout)) {
                    const uint32_t b_m0 = b.subresourceRange.baseMipLevel;
                    const uint32_t b_mc = (b.subresourceRange.levelCount == VK_REMAINING_MIP_LEVELS) ? (si->mip_levels > b_m0 ? si->mip_levels - b_m0 : 1u) : b.subresourceRange.levelCount;
                    const uint32_t b_l0 = b.subresourceRange.baseArrayLayer;
                    const uint32_t b_lc = (b.subresourceRange.layerCount == VK_REMAINING_ARRAY_LAYERS) ? (si->array_layers > b_l0 ? si->array_layers - b_l0 : 1u) : b.subresourceRange.layerCount;
                    const bool b_single_sub = (b_mc == 1u && b_lc == 1u);
                    for (auto& e : scb->pending_syncs) {
                        if (e.img != si || (!e.color && !e.stencil)) continue;
                        if (e.mip < b_m0 || e.mip >= b_m0 + b_mc) continue;
                        if (si->image_type != VK_IMAGE_TYPE_3D && (e.layer < b_l0 || e.layer >= b_l0 + b_lc)) continue;
                        uint32_t mw = std::max(1u, si->extent.width >> e.mip), mh = std::max(1u, si->extent.height >> e.mip);
                        if (e.color && si->real_img && si->attach_buf) {
                            if (njobs >= 12) flush_jobs();
                            VkImageLayout jlay = b_single_sub ? b.newLayout : ((b.oldLayout != VK_IMAGE_LAYOUT_UNDEFINED) ? b.oldLayout : e.layout);
                            jobs[njobs++] = {si->attach_buf, si->real_img, mw, mh, e.mip, e.layer, jlay, si->image_type == VK_IMAGE_TYPE_3D, si};
                            e.color = false;
                            if (b_single_sub) synced_in_bar[i] = true;
                        }
                        if (e.stencil && si->real_stencil_img && si->stencil_buf) {
                            if (njobs >= 12) flush_jobs();
                            jobs[njobs++] = {si->stencil_buf, si->real_stencil_img, mw, mh, e.mip, e.layer, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false, si};
                            e.stencil = false;
                        }
                    }
                }
            }
            size_t w = 0;
            for (auto& e : scb->pending_syncs) if (e.color || e.stencil) scb->pending_syncs[w++] = e;
            scb->pending_syncs.resize(w);
            flush_jobs();
        }
        if (mbc > 0 && !scb->pending_syncs.empty()) {
            bool need_mb_sync = kNoOptV5Bar1;
            for (uint32_t i = 0; i < mbc && !need_mb_sync; ++i) {
                if (((mbs[i].srcAccessMask & (kAttachWrite1 | VK_ACCESS_MEMORY_WRITE_BIT)) != 0u) &&
                    ((srcS & kAttachSrc1) != 0u) && ((mbs[i].dstAccessMask & ~kAttachOnlyA) != 0u)) {
                    need_mb_sync = true;
                }
            }
            if (need_mb_sync) sm_flush_pending_syncs(scb);
        }
    }
    std::vector<VkMemoryBarrier> mmb(mbs, mbs + mbc);
    for (auto& b : mmb) { b.srcAccessMask = sanitize_access_mask(b.srcAccessMask); b.dstAccessMask = sanitize_access_mask(b.dstAccessMask); }
    std::vector<VkBufferMemoryBarrier> mbb(bbs, bbs + bbc);
    for (auto& b : mbb) {
        b.buffer = from_h<SmBuffer>(b.buffer)->real_buf;
        b.srcAccessMask = sanitize_access_mask(b.srcAccessMask);
        b.dstAccessMask = sanitize_access_mask(b.dstAccessMask);
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    }
    std::vector<VkImageMemoryBarrier> mib;
    mib.reserve(ibc * 2);
    bool need_lin_mb = false;
    for (uint32_t i = 0; i < ibc; ++i) {
        VkImageMemoryBarrier b = ibs[i];
        auto* si = from_h<SmImage>(b.image);
        if (sm_img_always_general(si)) {
            if (!si->real_layout_inited) {
                b.image = si->real_img;
                b.srcAccessMask = sanitize_access_mask(b.srcAccessMask);
                b.dstAccessMask = sanitize_access_mask(b.dstAccessMask);
                b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
                mib.push_back(b);
                si->real_layout_inited = true;
            }
            if (si->stencil_linear_aliased && si->real_stencil_img && !si->stencil_layout_inited) {
                VkImageMemoryBarrier sb = b;
                sb.image = si->real_stencil_img;
                sb.srcAccessMask = sanitize_access_mask(b.srcAccessMask);
                sb.dstAccessMask = sanitize_access_mask(b.dstAccessMask);
                sb.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                sb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                sb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                sb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                sb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                mib.push_back(sb);
                si->stencil_layout_inited = true;
            }
            need_lin_mb = true;
            continue;
        }
        bool has_stn = si->has_stencil && si->real_stencil_img && (b.subresourceRange.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT);
        b.image = si->real_img;
        b.srcAccessMask = sanitize_access_mask(b.srcAccessMask);
        b.dstAccessMask = sanitize_access_mask(b.dstAccessMask);
        b.oldLayout = synced_in_bar[i] ? sanitize_layout(b.newLayout) : sanitize_layout(b.oldLayout);
        si->real_layout_inited = true;
        b.newLayout = sanitize_layout(b.newLayout);
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        if (si->is_depth) b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        mib.push_back(b);
        if (has_stn) {
            if (si->stencil_linear_aliased) {
                if (!si->stencil_layout_inited) {
                    b.image = si->real_stencil_img;
                    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    mib.push_back(b);
                    si->stencil_layout_inited = true;
                }
            } else {
                b.image = si->real_stencil_img;
                b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                mib.push_back(b);
            }
        }
    }
    if (need_lin_mb) {
        VkPipelineStageFlags san_dst_c = sanitize_stage_mask(dstS);
        if (mmb.empty() && bbc == 0 && mib.empty() && !(san_dst_c & VK_PIPELINE_STAGE_HOST_BIT)) {
            // v1.6 Coalesce redundant linear_aliased-only barriers emitted by DXVK/apps!
            bool dst_needs_xfer = (san_dst_c & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u;
            if (!dst_needs_xfer) {
                if (!scb->cb_comp_for_comp && !scb->cb_xfer_img_dirty) return;
                if (!scb->cb_xfer_img_dirty) {
                    static const bool kNoRgBarElide1 = (sm_config().no_rg_barrier_elide);
                    if (!kNoRgBarElide1 && !scb->cb_comp_img_unknown) {
                        bool any_conflict = false;
                        constexpr VkAccessFlags kWriteDst1 =
                            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                            VK_ACCESS_MEMORY_WRITE_BIT;
                        for (uint32_t i = 0; i < ibc && !any_conflict; ++i) {
                            const auto& b = ibs[i];
                            auto* si = from_h<SmImage>(b.image);
                            if (!si || !si->real_img) continue;
                            if (si->has_mem_alias_overlap) { any_conflict = true; break; }
                            const uint32_t m0 = b.subresourceRange.baseMipLevel;
                            const uint32_t mc = (b.subresourceRange.levelCount == VK_REMAINING_MIP_LEVELS) ? (si->mip_levels > m0 ? si->mip_levels - m0 : 1u) : b.subresourceRange.levelCount;
                            const uint32_t l0 = b.subresourceRange.baseArrayLayer;
                            const uint32_t lc = (b.subresourceRange.layerCount == VK_REMAINING_ARRAY_LAYERS) ? (si->array_layers > l0 ? si->array_layers - l0 : 1u) : b.subresourceRange.layerCount;
                            for (uint32_t wi = 0; wi < scb->cb_comp_wr_cnt; ++wi) {
                                if (sm_cb_comp_img_sub_overlaps(scb->cb_comp_wr_imgs[wi], si, m0, mc, l0, lc)) {
                                    any_conflict = true; break;
                                }
                            }
                            if (!any_conflict && (b.dstAccessMask & kWriteDst1) != 0u) {
                                for (uint32_t ri = 0; ri < scb->cb_comp_rd_cnt; ++ri) {
                                    if (scb->cb_comp_rd_imgs[ri] == si) { any_conflict = true; break; }
                                }
                            }
                        }
                        if (!any_conflict) return; // Wave 3D-3/3I: Disjoint Sync1 always_general barrier elided!
                    }
                    if (scb->cb_comp_for_comp) emit_pure_compute_barrier(scb);
                    return;
                }
                emit_xfer_to_compute_barrier(scb);
                return;
            }
            if (!scb->cb_comp_for_comp && !scb->cb_comp_for_xfer && !scb->cb_xfer_for_comp && !scb->cb_xfer_for_xfer) return;
            emit_compute_barrier(scb);
            return;
        }
        mmb.push_back({VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT});
    }
    VkPipelineStageFlags san_src = sanitize_stage_mask(srcS);
    VkPipelineStageFlags san_dst = sanitize_stage_mask(dstS);
    if (scb->cb_comp_emulated_xfer && (san_src & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u) {
        san_src |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        for (auto& m : mmb) if (m.srcAccessMask & (VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT)) m.srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
        for (auto& b : mbb) if (b.srcAccessMask & (VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT)) b.srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
        for (auto& im : mib) if (im.srcAccessMask & (VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT)) im.srcAccessMask |= VK_ACCESS_SHADER_WRITE_BIT;
    }
    scb->dev->fn.CmdPipelineBarrier(scb->real_cb, san_src, san_dst, dep,
                                    (uint32_t)mmb.size(), mmb.data(), bbc, mbb.data(), (uint32_t)mib.size(), mib.data());
    if (!mmb.empty()) {
        VkAccessFlags cov_s = 0, cov_d = 0;
        for (const auto& m : mmb) { cov_s |= m.srcAccessMask; cov_d |= m.dstAccessMask; }
        if ((san_src & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) && (san_dst & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) &&
            (cov_s & VK_ACCESS_SHADER_WRITE_BIT) && (cov_d & VK_ACCESS_SHADER_READ_BIT) && (cov_d & VK_ACCESS_SHADER_WRITE_BIT)) {
            scb->cb_comp_for_comp = false;
            sm_cb_clear_comp_img_track(scb);
        }
        if ((san_src & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) && (san_dst & VK_PIPELINE_STAGE_TRANSFER_BIT) &&
            (cov_s & VK_ACCESS_SHADER_WRITE_BIT) && (cov_d & VK_ACCESS_TRANSFER_READ_BIT) && (cov_d & VK_ACCESS_TRANSFER_WRITE_BIT))
            scb->cb_comp_for_xfer = false;
        if ((san_src & VK_PIPELINE_STAGE_TRANSFER_BIT) && (san_dst & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) &&
            (cov_s & VK_ACCESS_TRANSFER_WRITE_BIT) &&
            (cov_d & VK_ACCESS_SHADER_READ_BIT) && (cov_d & VK_ACCESS_SHADER_WRITE_BIT))
            scb->cb_xfer_for_comp = false;
        if ((san_src & VK_PIPELINE_STAGE_TRANSFER_BIT) && (san_dst & VK_PIPELINE_STAGE_TRANSFER_BIT) &&
            (cov_s & VK_ACCESS_TRANSFER_WRITE_BIT) &&
            (cov_d & VK_ACCESS_TRANSFER_READ_BIT) && (cov_d & VK_ACCESS_TRANSFER_WRITE_BIT))
            scb->cb_xfer_for_xfer = false;
        if ((san_src & VK_PIPELINE_STAGE_TRANSFER_BIT) && (san_dst & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) &&
            (cov_s & VK_ACCESS_TRANSFER_WRITE_BIT) && (cov_d & VK_ACCESS_SHADER_READ_BIT))
            sm_cb_clear_xfer_comp(scb);
        if ((san_src & VK_PIPELINE_STAGE_TRANSFER_BIT) && (san_dst & VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT) &&
            (cov_s & VK_ACCESS_TRANSFER_WRITE_BIT) && (cov_d & VK_ACCESS_INDIRECT_COMMAND_READ_BIT))
            scb->cb_xfer_for_ind = false;
    }
    if ((san_dst & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0u && scb->cb_comp_for_comp)
        scb->cb_bda_cpy_need_bar = true;
}

