// cmdbuf_lifecycle.cpp — CommandPool/CommandBuffer lifecycle, reset_recording_state, and WaveRT conflict helpers
#include "cmdbuf_local.h"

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
void SmCommandBuffer::reset_recording_state() {
    ran_bindless_comp = false;
    sec_cmds.clear();
    in_render_pass = false;
    in_dyn_rendering = false;
    deferred_clear_col0 = false;
    deferred_clear_img0 = nullptr;
    cur_subpass = 0;
    cur_view_mask = 0;
    cur_view_index = 0;
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) { dyn_col_imgs[i] = nullptr; dyn_col_views[i] = nullptr; dyn_res_imgs[i] = nullptr; }
    dyn_col_count = 0;
    dyn_dep_img = nullptr;
    dyn_dep_view = nullptr;
    cur_gfx_pipe = nullptr;
    cur_comp_pipe = nullptr;
    cur_rt_pipe = nullptr;
    has_vp = false;
    has_scissor = false;
    cur_vp_count = 1;
    cur_sc_count = 1;
    has_dyn_cull = false;
    has_dyn_front_face = false;
    has_dyn_topo = false;
    has_dyn_depth_test = false;
    has_dyn_depth_write = false;
    has_dyn_depth_op = false;
    has_dyn_depth_bounds_en = false;
    has_dyn_depth_bounds = false;
    has_dyn_depth_bias = false;
    has_dyn_depth_bias_repr = false;
    has_dyn_depth_bias_en = false;
    has_dyn_cwe = false;
    dyn_cwe_cnt = 0;
    has_dyn_drect = false;
    dyn_drect_mask = 0;
    has_dyn_drect_en = false;
    has_dyn_drect_mode = false;
    has_dyn_vtx_input = false;
    dyn_vtx_input_hash = 0;
    has_dyn_rast_discard = false;
    has_dyn_prim_restart = false;
    has_dyn_line_width = false;
    has_dyn_line_stipple = false;
    has_dyn_blend_const = false;
    has_dyn_sample_locs = false;
    has_dyn_sample_locs_en = false;
    has_dyn_vrs = false;
    dyn_vrs_img = nullptr;
    dyn_vrs_view = nullptr;
    dyn_vrs_texel_w = 16u;
    dyn_vrs_texel_h = 16u;
    has_dyn_att_locs = false;
    has_dyn_in_att_idxs = false;
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) { dyn_att_locs[i] = i; dyn_in_att_idxs[i] = i; }
    has_dyn_stencil_test = false;
    active_occ_qp = nullptr;
    active_occ_idx = 0;
    active_xfb_qp = nullptr;
    active_xfb_idx = 0;
    active_pstats_qp = nullptr;
    active_pstats_idx = 0;
    active_pgen_qp = nullptr;
    active_pgen_idx = 0;
    active_pgen_stream = 0;
    active_mesh_pgen_qp = nullptr;
    active_mesh_pgen_idx = 0;
    cond_render_active = false;
    cond_render_buf = nullptr;
    cond_render_off = 0;
    cond_render_inverted = false;
    xfb_active = false;
    for (int b = 0; b < 4; ++b) { xfb_bufs[b] = nullptr; xfb_offs[b] = 0; xfb_sizes[b] = 0; }
    for (int f = 0; f < 2; ++f) {
        has_dyn_stencil_op[f] = false;
        has_dyn_stencil_ref[f] = false;
        has_dyn_stencil_cmask[f] = false;
        has_dyn_stencil_wmask[f] = false;
    }
    gfx_set_mask = 0;
    memset(gfx_dyn_counts, 0, sizeof(gfx_dyn_counts));
    memset(has_dyn_vtx_stride, 0, sizeof(has_dyn_vtx_stride));
    memset(vtx_bufs, 0, sizeof(vtx_bufs));
    memset(vtx_offsets, 0, sizeof(vtx_offsets));
    idx_buf = nullptr;
    idx_offset = 0;
    push_size = 0;
    comp_set_mask = 0;
    memset(comp_dyn_counts, 0, sizeof(comp_dyn_counts));
    comp_push_size = 0;
    comp_state_dirty = false;
#ifdef VK_EXT_descriptor_buffer
    db_bound_count = 0u;
    gfx_db_set_mask = 0u;
    gfx_db_embedded_mask = 0u;
    comp_db_set_mask = 0u;
    comp_db_embedded_mask = 0u;
    comp_db_layout = VK_NULL_HANDLE;
#endif
    rt_set_mask = 0;
    memset(rt_dyn_counts, 0, sizeof(rt_dyn_counts));
    rt_push_size = 0;
    for (int s = 0; s < 16; ++s) {
        gfx_push_descs[s].clear();
        comp_push_descs[s].clear();
    }
    batch.active = false;
    batch.draws.clear();
    rp_buckets.clear();
    rp_last_bk = 0u;
    fast_ind.valid = false;
    draw_slab.reset();
    prof_draws_total = prof_draws_small = prof_draws_ind = 0u;
    prof_draws_dep = prof_draws_batch = prof_disp_opt = 0u;
    last_vs_ds = VK_NULL_HANDLE;
    last_vs_rslot = 0xFFFFFFFFu;
    last_ind_ds = VK_NULL_HANDLE;
    last_ind_rslot = 0xFFFFFFFFu;
    rp_pool_key = 0;
    rp_pool_reorderable = false;
    rp_pool_draws = 0;
    rp_buckets_deferred = false;
    deferred_rp_has_opt_sync = false;
    deferred_rp_dep_sync = false;
    deferred_rp_dep_wrote = false;
    deferred_rp_w = 0u; deferred_rp_h = 0u;
    deferred_rp_dep = nullptr; deferred_rp_dep_mip = 0u; deferred_rp_dep_lay = 0u;
    deferred_rp_col_cnt = 0u;
    for (uint32_t i = 0; i < SM_MAX_MRT; ++i) {
        deferred_rp_cols[i] = nullptr; deferred_rp_col_mips[i] = 0u; deferred_rp_col_lays[i] = 0u;
        deferred_rp_col_sync[i] = false; deferred_rp_col_wrote[i] = false;
    }
    wave_rt_jobs.clear();
    mesh_wave.clear();
    pending_bda_copies.clear();
    wave_ring_writes.clear();
    wave_busy_slot_mask = 0u;
    wave_next_slot = 1u;
    wave_rp_slot_op = 0u;
    wave_rp_slot_op2 = 0u;
    wave_rp_slot_disc = 0u;
    wave_rp_mdi_slot_mask = 0u;
    force_new_mdi_bucket = false;
    wave_rp_op_dep_draws = 0u;
    wave_rp_op_col_mats = 0u;
    wave_rp_disc_draws = 0u;
    wave_rp_disc_mats = 0u;
    wave_gfx_sets_clean = false;
    wave_in_flush = false;
    blend_mats.clear();
    blend_order.clear();
    blend_pool_key = 0;
    blend_accum_verts = 0;
    blend_accum_tris = 0;
    blend_run_count = 0;
    blend_any_ind = false;
    blend_all_attachless_atomic = true;
    light_batch.reset();
    occ_batch.active = false;
    occ_batch.is_occ_direct = false;
    deferred_clear_col0 = false;
    deferred_clear_img0 = nullptr;
    occ_batch.occ_qp = nullptr;
    occ_batch.draws.clear();
    occ_batch.accum_verts = 0;
    occ_batch.accum_tris = 0;
    batch_mat_pool.clear();
    batch_push_pool.clear();
    pending_syncs.clear();
    mat_mru_gen = 0;
    dyn_ubo_mru_gen = 0;
    barriers.reset_dirty();
    for (uint32_t s = 0u; s < 16u; ++s) gfx_push_gen[s]++;
    cur_rast_slot    = 0u;
    calllog_mirror   = false;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_BeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo* bi) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    sm_abort_layered_stack(scb);
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_reset_cb(scb);
    sm_release_cb_cluster_extras(scb);
    scb->one_time_submit = (bi != nullptr && (bi->flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT) != 0);
    scb->reset_recording_state();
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
bool sm_cross_rp_enabled(const SmCommandBuffer* scb) {
    static const bool kNoCrossRp = (false);
    return !kNoCrossRp && scb != nullptr && !scb->is_secondary && !scb->tap_in_gbuf_rp;
}
bool sm_wave_cwd_enabled(const SmDevice* dev, const SmCommandBuffer* scb) {
    static const bool kNoWaveCwd = (false);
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
    static const bool kNoRingCopyPass = (false);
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
    if (scb->batch.active || scb->occ_batch.active || scb->light_batch.active || !scb->blend_mats.empty() || !scb->mesh_wave.empty()) return;
    for (const auto& bk : scb->rp_buckets) if (bk.active) return;
    scb->cur_rast_slot = scb->dev->rast.slot_cursor.fetch_add(1, std::memory_order_relaxed) % scb->dev->rast.num_slots;
}
void sm_cb_mark_comp(SmCommandBuffer* scb) { scb->barriers.mark_comp(); }
void sm_cb_mark_xfer(SmCommandBuffer* scb) { scb->barriers.mark_xfer(); }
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
    if (!scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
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
#if defined(__x86_64__) || defined(_M_X64)
    // Flush CPU Write-Combining buffers on the recording core before handoff to any submitting thread.
    __builtin_ia32_sfence();
#endif
    if (scb->ran_bindless_comp) {
        sm_invalidate_storage_image_attaches(scb->dev);
        scb->ran_bindless_comp = false;
    }
    sm_flush_deferred_bar_end_cb(scb);
    if (scb->barriers.comp_emulated_xfer) { emit_compute_barrier(scb); scb->barriers.comp_emulated_xfer = false; }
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
    sm_recycle_batch_vec(scb->rp_buckets, scb->rp_bucket_pool);
    sm_recycle_batch_vec(scb->blend_mats, scb->blend_mat_pool);
    scb->reset_recording_state();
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

