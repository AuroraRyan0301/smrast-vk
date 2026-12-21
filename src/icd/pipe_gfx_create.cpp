// pipe_gfx_create.cpp — Geometry stage lowering, CreateGraphicsPipelines, and pipeline lifecycle
#include "pipe_local.h"

static bool sm_compile_gfx_geom_stages(SmDevice* dev, SmPipeline* sp,
                                       const std::vector<uint32_t>* tcs_spv_ptr, const VkSpecializationInfo* tcs_spec,
                                       const std::vector<uint32_t>* tes_spv_ptr, const VkSpecializationInfo* tes_spec,
                                       const std::vector<uint32_t>* gs_spv_ptr,  const VkSpecializationInfo* gs_spec,
                                       const std::vector<uint32_t>* task_spv_ptr, const VkSpecializationInfo* task_spec,
                                       const std::vector<uint32_t>* mesh_spv_ptr, const VkSpecializationInfo* mesh_spec,
                                       SmTessCtrlLowerMeta& tcs_meta, SmTessEvalLowerMeta& tes_meta,
                                       SmGsLowerMeta& gs_meta, SmTaskLowerMeta& task_meta, SmMeshLowerMeta& mesh_meta) {
    if (tcs_spv_ptr) {
        std::vector<uint32_t> comp_spv; std::string err;
        if (!sm_lower_tess_ctrl_spirv(*tcs_spv_ptr, tcs_spec, sp->layout->sm_set_index, comp_spv, err, &tcs_meta)) {
            fprintf(stderr, "[SmRast] TCS lowering failed: %s\n", err.c_str()); sm_record_tcs_fail(dev, "tcs_lowering_failed"); return false;
        }
        sp->has_tcs               = true;
        sp->tcs_out_cp            = tcs_meta.out_cp;
        sp->tcs_vert_stride_vec4  = tcs_meta.out_stride_vec4;
        sp->tcs_patch_stride_vec4 = tcs_meta.patch_stride_vec4;
        sp->tcs_clip_count        = tcs_meta.writes_clip_dist ? tcs_meta.clip_count : 0u;
        if (!sm_create_stage_compute_pipe(dev, comp_spv, tcs_spec, sp->layout->sm_gs_layout, "TCS", &sp->tcs_comp_pipe)) return false;
    }
    if (tes_spv_ptr) {
        std::vector<uint32_t> comp_spv; std::string err;
        if (!sm_lower_tess_eval_spirv(*tes_spv_ptr, tes_spec, sp->layout->sm_set_index, comp_spv, err, &tes_meta, tcs_spv_ptr ? &tcs_meta : nullptr)) {
            fprintf(stderr, "[SmRast] TES lowering failed: %s\n", err.c_str()); sm_record_tcs_fail(dev, "tes_lowering_failed"); return false;
        }
        sp->has_tess             = true;
        sp->tes_domain           = tes_meta.domain;
        sp->tes_spacing          = tes_meta.spacing;
        sp->tes_ccw              = tes_meta.ccw;
        sp->tes_point_mode       = tes_meta.point_mode;
        sp->tes_out_topo         = tes_meta.out_topo;
        sp->tes_out_stride_vec4  = tes_meta.out_stride_vec4;
        sp->tes_writes_clip_dist = tes_meta.writes_clip_dist;
        sp->tes_clip_count       = tes_meta.clip_count;
        sp->vs_writes_point_size = tes_meta.writes_point_size;
        sp->vs_writes_clip_dist  = tes_meta.writes_clip_dist;
        sp->vs_writes_cull_dist  = tes_meta.writes_cull_dist;
        sp->vs_clip_count        = tes_meta.clip_count;
        sp->vs_cull_count        = tes_meta.cull_count;
        if (!sm_create_stage_compute_pipe(dev, comp_spv, tes_spec, sp->layout->sm_gs_layout, "TES", &sp->tes_comp_pipe)) return false;
    }
    if (gs_spv_ptr) {
        std::vector<uint32_t> comp_spv; std::string err;
        if (!sm_lower_geometry_spirv(*gs_spv_ptr, gs_spec, sp->layout->sm_set_index, comp_spv, err, &gs_meta)) {
            fprintf(stderr, "[SmRast] GS lowering failed: %s\n", err.c_str()); return false;
        }
        sp->has_gs               = true;
        sp->gs_in_verts          = gs_meta.in_verts;
        sp->gs_out_topo          = gs_meta.out_topo;
        sp->gs_invocations       = gs_meta.invocations;
        sp->gs_max_verts         = gs_meta.max_verts;
        sp->gs_writes_prim_id    = gs_meta.writes_prim_id;
        sp->gs_writes_layer      = gs_meta.writes_layer;
        sp->gs_passthrough_layer = gs_meta.passthrough_layer && (!gs_spec || gs_spec->mapEntryCount == 0u);
        sp->gs_layer_in_loc      = gs_meta.layer_in_loc;
        sp->gs_layer_in_comp     = gs_meta.layer_in_comp;
        sp->vs_writes_point_size = gs_meta.writes_point_size;
        sp->vs_writes_clip_dist  = gs_meta.writes_clip_dist;
        sp->vs_writes_cull_dist  = gs_meta.writes_cull_dist;
        sp->vs_clip_count        = gs_meta.clip_count;
        sp->vs_cull_count        = gs_meta.cull_count;
        if (!sm_create_stage_compute_pipe(dev, comp_spv, gs_spec, sp->layout->sm_gs_layout, "GS", &sp->gs_comp_pipe)) return false;
    }
    if (task_spv_ptr) {
        std::vector<uint32_t> comp_spv; std::string err;
        if (!sm_lower_task_spirv(*task_spv_ptr, task_spec, sp->layout->sm_set_index, comp_spv, err, &task_meta)) {
            fprintf(stderr, "[SmRast] Task lowering failed: %s\n", err.c_str()); return false;
        }
        sp->has_task = true;
        sp->task_local_size[0] = task_meta.local_x;
        sp->task_local_size[1] = task_meta.local_y;
        sp->task_local_size[2] = task_meta.local_z;
        if (!sm_create_stage_compute_pipe(dev, comp_spv, task_spec, sp->layout->sm_gs_layout, "Task", &sp->task_comp_pipe)) return false;
    }
    if (mesh_spv_ptr) {
        std::vector<uint32_t> comp_spv; std::string err;
        if (!sm_lower_mesh_spirv(*mesh_spv_ptr, mesh_spec, sp->layout->sm_set_index, sp->has_task, comp_spv, err, &mesh_meta)) {
            fprintf(stderr, "[SmRast] Mesh lowering failed: %s\n", err.c_str()); return false;
        }
        sp->has_mesh               = true;
        sp->mesh_out_topo          = mesh_meta.out_topo;
        sp->mesh_max_verts         = mesh_meta.max_verts;
        sp->mesh_max_prims         = mesh_meta.max_prims;
        sp->mesh_local_size[0]     = mesh_meta.local_x;
        sp->mesh_local_size[1]     = mesh_meta.local_y;
        sp->mesh_local_size[2]     = mesh_meta.local_z;
        sp->mesh_writes_prim_id    = mesh_meta.writes_prim_id;
        sp->mesh_writes_layer      = mesh_meta.writes_layer;
        sp->mesh_writes_vrs        = mesh_meta.writes_vrs;
        sp->gs_writes_prim_id     |= mesh_meta.writes_prim_id;
        sp->gs_writes_layer       |= mesh_meta.writes_layer;
        sp->vs_writes_prim_vrs    |= mesh_meta.writes_vrs;
        sp->vs_writes_point_size   = mesh_meta.writes_point_size;
        sp->vs_writes_clip_dist    = mesh_meta.writes_clip_dist;
        sp->vs_writes_cull_dist    = mesh_meta.writes_cull_dist;
        sp->vs_clip_count          = mesh_meta.clip_count;
        sp->vs_cull_count          = mesh_meta.cull_count;
        if (!sm_create_stage_compute_pipe(dev, comp_spv, mesh_spec, sp->layout->sm_gs_layout, "Mesh", &sp->mesh_comp_pipe)) return false;
    }
    return true;
}

static bool sm_compile_gfx_fs_stage(SmDevice* dev, SmPipeline* sp, SmPendingGfxCompile& P,
                                    const std::vector<uint32_t>* fs_spv_ptr, const VkSpecializationInfo* fs_spec,
                                    uint32_t& fs_stride) {
    if (!fs_spv_ptr) {
        if (sp->stencil_test || P.has_dyn_stencil) {
            std::vector<uint32_t> stn_spv; std::string err;
            if (sm_build_null_fs_stencil_spv(sp->layout->sm_set_index, stn_spv, err)) {
                sm_create_stage_compute_pipe(dev, stn_spv, nullptr, sp->layout->sm_fs_layout, "NullFSStencil", &sp->fs_comp_pipe);
                sp->is_null_fs_stencil = true;
            }
        }
        return true;
    }
    sp->fs_sem = sm_analyze_fragment_spirv(*fs_spv_ptr);
    SmDynUboDesc batched_du{0, 0, 0xFFFFFFFFu};
    SmFsBindlessMeta bl_meta{};
    bool want_bindless = (dev->rast.has_bindless && dev->has_bda && dev->pd->profile.enable_bindless &&
                          !sp->layout->uses_desc_buf &&
                          sp->layout->sm_set_index < 15u && !sp->fs_sem.has_side_effects());
    P.fs_hints.enable_tbuf = (want_bindless && dev->rast.has_bindless_tbuf && true);
    if (sp->vs_writes_prim_vrs) {
        P.fs_hints.has_vrs = true;
        P.fs_hints.has_wave_a2_m4 = true;
    }
    if (sp->fs_sem.has_fragment_interlock || sp->fs_sem.has_post_depth_coverage) {
        P.fs_hints.has_wave_a2_m4 = true;
    }
    P.fs_hints.enable_fused_blend = dev->has_bda;
    P.fs_hints.enable_direct_storage = (dev->has_storage_write_no_fmt &&
                                        dev->rast.dummy_storage_view != VK_NULL_HANDLE && !P.fs_hints.logic_op_en);
    P.fs_hints.subgroup_size = dev->pd->caps.subgroup_size;
    std::vector<uint32_t> fs_comp_spv;
    std::string err;
    if (!sm_lower_fragment_spirv(*fs_spv_ptr, fs_spec, sp->layout->sm_set_index, P.fs_hints, fs_comp_spv, err,
                                 &sp->fs_uses_push_constants, &sp->fs_has_discard, &sp->fs_writes_depth,
                                 P.pipe_dyn_ubos.empty() ? nullptr : &P.pipe_dyn_ubos,
                                 &sp->fs_batched_push_ok, &batched_du, &fs_stride,
                                 want_bindless, &bl_meta, &sp->fs_uses_flat_or_primid)) {
        fprintf(stderr, "[SmRast] FS lowering failed: %s\n", err.c_str());
        return false;
    }
    sp->fs_has_discard          = sp->fs_has_discard || sp->fs_sem.has_discard;
    sp->fs_writes_depth         = sp->fs_writes_depth || sp->fs_sem.writes_depth;
    sp->fs_sem.has_discard      = sp->fs_has_discard;
    sp->fs_sem.writes_depth     = sp->fs_writes_depth;
    sp->fs_has_discard_or_depth = sp->fs_has_discard || sp->fs_writes_depth;
    sp->fs_fused_blend_ok       = bl_meta.fused_blend_ok;
    sp->fs_fused_depth_ok       = bl_meta.fused_depth_ok;
    sp->fs_mode5_atest_ok       = bl_meta.mode5_atest_ok;
    sp->fs_bindless_ok          = bl_meta.bindless_ok;
    sp->fs_used_set_mask        = bl_meta.used_set_mask;
    sp->fs_bindless_set_mask    = bl_meta.bindless_set_mask;
    sp->fs_used_bindings        = std::move(bl_meta.used_bindings);
    sp->fs_has_used_bindings    = bl_meta.has_used_bindings;
    sp->fs_bindless_slots       = std::move(bl_meta.slots);
    if (batched_du.dyn_slot != 0xFFFFFFFFu) {
        sp->fs_batched_dyn_ubo_ok = true;
        sp->fs_dyn_ubo_set     = batched_du.set;
        sp->fs_dyn_ubo_binding = batched_du.binding;
        sp->fs_dyn_ubo_slot    = batched_du.dyn_slot;
    }
    VkPipelineLayout use_fs_layout = sp->layout->sm_fs_layout;
    SmVsPipeKey fp_key{};
    static const bool kNoFsPipeCache = (false);
    bool can_dedup_fs = (!kNoFsPipeCache && dev->empty_dsl != VK_NULL_HANDLE && !sp->layout->uses_desc_buf);
    if (can_dedup_fs) {
        SmVsLayoutKey flk{};
        flk.sm_set_index = sp->layout->sm_set_index;
        flk.uses_bindless_heap = (sp->fs_bindless_ok && dev->rast.has_bindless && dev->rast.bindless_dsl != VK_NULL_HANDLE && sp->layout->sm_set_index < 15u);
        if (sp->fs_uses_push_constants && !sp->fs_batched_push_ok && !sp->layout->push_ranges.empty()) {
            uint32_t min_off = UINT32_MAX, max_end = 0u;
            for (const auto& pr : sp->layout->push_ranges) {
                min_off = std::min(min_off, pr.offset);
                max_end = std::max(max_end, pr.offset + pr.size);
            }
            if (max_end > min_off) {
                flk.push_off  = min_off;
                flk.push_size = max_end - min_off;
            }
        }
        const uint32_t non_bl_used = sp->fs_used_set_mask & ~sp->fs_bindless_set_mask;
        flk.dsl_ids.resize(sp->layout->app_dsls.size(), 0ULL);
        std::vector<VkDescriptorSetLayout> canon_dsls(sp->layout->app_dsls.size() + 1u);
        {
            std::lock_guard<std::mutex> lk(dev->mtx);
            for (size_t s = 0; s < sp->layout->app_dsls.size(); ++s) {
                bool used = (s < 32u) && ((non_bl_used & (1u << s)) != 0u);
                if (used && sp->layout->app_dsls[s] != VK_NULL_HANDLE) {
                    auto it = dev->dsl_id_map.find(sp->layout->app_dsls[s]);
                    flk.dsl_ids[s] = (it != dev->dsl_id_map.end()) ? it->second : ((uint64_t)(uintptr_t)sp->layout->app_dsls[s] | (1ULL << 63u));
                    canon_dsls[s] = sp->layout->app_dsls[s];
                } else {
                    flk.dsl_ids[s] = 0ULL;
                    canon_dsls[s] = dev->empty_dsl;
                }
            }
            canon_dsls[sp->layout->app_dsls.size()] = dev->rast.fs_int_dsl;
            if (flk.uses_bindless_heap) canon_dsls.push_back(dev->rast.bindless_dsl);
            auto lit = dev->fs_layout_cache.find(flk);
            if (lit != dev->fs_layout_cache.end()) {
                use_fs_layout = lit->second;
            } else {
                VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, flk.push_off, flk.push_size};
                VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                    (uint32_t)canon_dsls.size(), canon_dsls.data(),
                    flk.push_size > 0 ? 1u : 0u, flk.push_size > 0 ? &pr : nullptr};
                VkPipelineLayout new_pl = VK_NULL_HANDLE;
                if (dev->fn.CreatePipelineLayout(dev->real_dev, &lci, nullptr, &new_pl) == VK_SUCCESS && new_pl != VK_NULL_HANDLE) {
                    dev->fs_layout_cache.emplace(std::move(flk), new_pl);
                    use_fs_layout = new_pl;
                } else {
                    can_dedup_fs = false;
                }
            }
        }
        if (can_dedup_fs) {
            sp->fs_canon_layout = use_fs_layout;
            fp_key.layout = use_fs_layout;
            fp_key.spv = fs_comp_spv;
            if (fs_spec && fs_spec->mapEntryCount > 0 && fs_spec->pMapEntries) {
                size_t mb = fs_spec->mapEntryCount * sizeof(VkSpecializationMapEntry);
                fp_key.spec_blob.resize(mb + fs_spec->dataSize);
                memcpy(fp_key.spec_blob.data(), fs_spec->pMapEntries, mb);
                if (fs_spec->dataSize > 0 && fs_spec->pData)
                    memcpy(fp_key.spec_blob.data() + mb, fs_spec->pData, fs_spec->dataSize);
            }
            std::lock_guard<std::mutex> lk(dev->mtx);
            auto pit = dev->fs_pipe_cache.find(fp_key);
            if (pit != dev->fs_pipe_cache.end() && pit->second) {
                sp->fs_comp_pipe   = pit->second->pipe[0];
                sp->fs_comp_mod    = pit->second->mod;
                sp->fs_pipe_cached = true;
                sp->fs_spec_copy.assign(fs_spec);
                dev->fs_pipe_cache_hits++;
            }
        }
    }
    if (!sp->fs_comp_pipe) {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs_comp_spv.size()*4, fs_comp_spv.data()};
        VkShaderModule csm = VK_NULL_HANDLE;
        VkResult mr = dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm);
        if (mr != VK_SUCCESS || csm == VK_NULL_HANDLE) {
            fprintf(stderr, "[SmRast] FS CreateShaderModule failed: %d\n", mr);
            return false;
        }
        VkResult r = sm_create_fs_mode_pipe(dev, csm, use_fs_layout, fs_spec, 0u, &sp->fs_comp_pipe, sp->seq_id);
        if (r != VK_SUCCESS) {
            dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
            fprintf(stderr, "[SmRast] FS CreateComputePipelines failed: %d\n", r);
            return false;
        }
        sp->fs_comp_mod = csm;
        sp->fs_spec_copy.assign(fs_spec);
        if (can_dedup_fs && sp->fs_comp_pipe) {
            auto* entry = new SmDevice::SmFsCachedPipe{};
            entry->mod = csm;
            entry->layout = use_fs_layout;
            entry->pipe[0] = sp->fs_comp_pipe;
            std::lock_guard<std::mutex> lk(dev->mtx);
            auto [it, inserted] = dev->fs_pipe_cache.emplace(std::move(fp_key), entry);
            if (!inserted) {
                dev->fn.DestroyPipeline(dev->real_dev, sp->fs_comp_pipe, nullptr);
                dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
                delete entry;
                sp->fs_comp_pipe = it->second->pipe[0];
                sp->fs_comp_mod  = it->second->mod;
                dev->fs_pipe_cache_hits++;
            } else {
                dev->fs_cached_by_pipe.emplace(entry->pipe[0], entry);
            }
            sp->fs_pipe_cached = true;
        }
    }
    return true;
}

static void sm_cleanup_failed_gfx_pipe(SmDevice* dev, SmPipeline* sp) {
    if (sp->vs_comp_pipe && !sp->vs_pipe_cached) dev->fn.DestroyPipeline(dev->real_dev, sp->vs_comp_pipe, nullptr);
    sp->vs_comp_pipe = VK_NULL_HANDLE;
    sp->vs_pipe_cached = false;
    if (sp->vsfs_quad_pipe && sp->vsfs_quad_pipe != reinterpret_cast<VkPipeline>((uintptr_t)1))
        dev->fn.DestroyPipeline(dev->real_dev, sp->vsfs_quad_pipe, nullptr);
    sp->vsfs_quad_pipe = VK_NULL_HANDLE;
    sp->vs_orig_spv.clear();
    sp->fs_orig_spv.clear();
    if (sp->tcs_comp_pipe)  { dev->fn.DestroyPipeline(dev->real_dev, sp->tcs_comp_pipe, nullptr);  sp->tcs_comp_pipe = VK_NULL_HANDLE; }
    if (sp->tes_comp_pipe)  { dev->fn.DestroyPipeline(dev->real_dev, sp->tes_comp_pipe, nullptr);  sp->tes_comp_pipe = VK_NULL_HANDLE; }
    if (sp->gs_comp_pipe)   { dev->fn.DestroyPipeline(dev->real_dev, sp->gs_comp_pipe, nullptr);   sp->gs_comp_pipe = VK_NULL_HANDLE; }
    if (sp->task_comp_pipe) { dev->fn.DestroyPipeline(dev->real_dev, sp->task_comp_pipe, nullptr); sp->task_comp_pipe = VK_NULL_HANDLE; }
    if (sp->mesh_comp_pipe) { dev->fn.DestroyPipeline(dev->real_dev, sp->mesh_comp_pipe, nullptr); sp->mesh_comp_pipe = VK_NULL_HANDLE; }
    if (!sp->fs_pipe_cached) {
        if (sp->fs_comp_pipe)        dev->fn.DestroyPipeline(dev->real_dev, sp->fs_comp_pipe, nullptr);
        if (sp->fs_pers_pipe)        dev->fn.DestroyPipeline(dev->real_dev, sp->fs_pers_pipe, nullptr);
        if (sp->fs_quad_pipe)        dev->fn.DestroyPipeline(dev->real_dev, sp->fs_quad_pipe, nullptr);
        for (int v = 0; v < 64; ++v)
            if (sp->fs_m4_vars[v])   dev->fn.DestroyPipeline(dev->real_dev, sp->fs_m4_vars[v], nullptr);
        if (sp->fs_m4_mod)           dev->fn.DestroyShaderModule(dev->real_dev, sp->fs_m4_mod, nullptr);
        if (sp->fs_mode5_atest_pipe) dev->fn.DestroyPipeline(dev->real_dev, sp->fs_mode5_atest_pipe, nullptr);
        if (sp->fs_comp_mod)         dev->fn.DestroyShaderModule(dev->real_dev, sp->fs_comp_mod, nullptr);
    }
    for (int v = 0; v < 64; ++v) {
        if (sp->fs_m4_nobind_vars[v]) dev->fn.DestroyPipeline(dev->real_dev, sp->fs_m4_nobind_vars[v], nullptr);
        sp->fs_m4_nobind_vars[v] = VK_NULL_HANDLE;
    }
    if (sp->fs_m4_nobind_mod) { dev->fn.DestroyShaderModule(dev->real_dev, sp->fs_m4_nobind_mod, nullptr); sp->fs_m4_nobind_mod = VK_NULL_HANDLE; }
    for (int v = 0; v < 64; ++v) {
        if (sp->fs_m4_a2_vars[v]) dev->fn.DestroyPipeline(dev->real_dev, sp->fs_m4_a2_vars[v], nullptr);
        sp->fs_m4_a2_vars[v] = VK_NULL_HANDLE;
        if (sp->fs_m4_a2_nobind_vars[v]) dev->fn.DestroyPipeline(dev->real_dev, sp->fs_m4_a2_nobind_vars[v], nullptr);
        sp->fs_m4_a2_nobind_vars[v] = VK_NULL_HANDLE;
    }
    if (sp->fs_m4_a2_mod) { dev->fn.DestroyShaderModule(dev->real_dev, sp->fs_m4_a2_mod, nullptr); sp->fs_m4_a2_mod = VK_NULL_HANDLE; }
    if (sp->fs_m4_a2_nobind_mod) { dev->fn.DestroyShaderModule(dev->real_dev, sp->fs_m4_a2_nobind_mod, nullptr); sp->fs_m4_a2_nobind_mod = VK_NULL_HANDLE; }
    sp->fs_comp_pipe = VK_NULL_HANDLE; sp->fs_pers_pipe = VK_NULL_HANDLE;
    sp->fs_quad_pipe = VK_NULL_HANDLE;
    sp->fs_mode5_atest_pipe = VK_NULL_HANDLE;
    for (int v = 0; v < 64; ++v) sp->fs_m4_vars[v] = VK_NULL_HANDLE;
    sp->fs_m4_mod = VK_NULL_HANDLE;
    sp->fs_comp_mod = VK_NULL_HANDLE; sp->fs_pipe_cached = false;
    std::lock_guard<std::mutex> lk(dev->mtx);
    dev->failed_gfx_pipes++;
}

void sm_ensure_gfx_pipe_compiled(SmDevice* dev, SmPipeline* sp) {
    if (!sp || sp->is_compute || sp->gfx_compiled.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> clk(sp->compile_mtx);
    if (sp->gfx_compiled.load(std::memory_order_relaxed) || !sp->pending) return;
    int old_cancel = PTHREAD_CANCEL_ENABLE;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old_cancel);
    struct CancelRestore { int st; ~CancelRestore() { pthread_setcancelstate(st, nullptr); } } _cr{old_cancel};

    SmPendingGfxCompile& P = *sp->pending;
    if (!sp->layout) {
        sp->pending.reset();
        sp->gfx_compiled.store(true, std::memory_order_release);
        return;
    }
    const std::vector<uint32_t>* vs_spv_ptr   = P.vs_spv.empty()   ? nullptr : &P.vs_spv;
    const std::vector<uint32_t>* tcs_spv_ptr  = P.tcs_spv.empty()  ? nullptr : &P.tcs_spv;
    const std::vector<uint32_t>* tes_spv_ptr  = P.tes_spv.empty()  ? nullptr : &P.tes_spv;
    const std::vector<uint32_t>* gs_spv_ptr   = P.gs_spv.empty()   ? nullptr : &P.gs_spv;
    const std::vector<uint32_t>* task_spv_ptr = P.task_spv.empty() ? nullptr : &P.task_spv;
    const std::vector<uint32_t>* mesh_spv_ptr = P.mesh_spv.empty() ? nullptr : &P.mesh_spv;
    const std::vector<uint32_t>* fs_spv_ptr   = P.fs_spv.empty()   ? nullptr : &P.fs_spv;

    SmVsLowerMeta vs_meta{};
    SmTessCtrlLowerMeta tcs_meta{};
    SmTessEvalLowerMeta tes_meta{};
    SmGsLowerMeta gs_meta{};
    SmTaskLowerMeta task_meta{};
    SmMeshLowerMeta mesh_meta{};
    uint32_t fs_stride = 2u;

    bool ok = sm_compile_gfx_vs_stage(dev, sp, P, vs_spv_ptr, P.vs_spec.ptr(), vs_meta);
    if (ok) ok = sm_compile_gfx_geom_stages(dev, sp, tcs_spv_ptr, P.tcs_spec.ptr(), tes_spv_ptr, P.tes_spec.ptr(),
                                            gs_spv_ptr, P.gs_spec.ptr(), task_spv_ptr, P.task_spec.ptr(),
                                            mesh_spv_ptr, P.mesh_spec.ptr(),
                                            tcs_meta, tes_meta, gs_meta, task_meta, mesh_meta);
    if (ok) {
        const std::vector<uint32_t>* geom_se_spvs[] = {tcs_spv_ptr, tes_spv_ptr, gs_spv_ptr, task_spv_ptr, mesh_spv_ptr};
        for (const auto* gspv : geom_se_spvs) {
            if (gspv && !gspv->empty() && sm_analyze_fragment_spirv(*gspv).has_side_effects()) {
                sp->vs_has_side_effects = true;
                break;
            }
        }
    }
    const std::vector<uint32_t>* xfb_spv = gs_spv_ptr ? gs_spv_ptr : (tes_spv_ptr ? tes_spv_ptr : vs_spv_ptr);
    if (ok && xfb_spv) sp->has_xfb = sm_reflect_xfb_spirv(*xfb_spv, sp->xfb_attrs, sp->xfb_strides);
    if (ok) ok = sm_compile_gfx_fs_stage(dev, sp, P, fs_spv_ptr, P.fs_spec.ptr(), fs_stride);

    if (ok) {
        uint32_t pre_fs_stride = sp->has_mesh ? mesh_meta.out_stride_vec4 : (sp->has_gs ? gs_meta.out_stride_vec4 : (sp->has_tess ? tes_meta.out_stride_vec4 : vs_meta.stride_vec4));
        bool force_full = (sp->vs_writes_point_size || sp->vs_writes_prim_vrs || sp->vs_writes_clip_dist || sp->vs_writes_cull_dist ||
                           sp->line_stipple_enable || sp->line_rast_mode == VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_EXT);
        uint32_t req_stride = std::max<uint32_t>(2u, std::max(pre_fs_stride, fs_stride));
        if (force_full) req_stride = std::max(req_stride, SM_VERT_STRIDE_VEC4);
        sp->vert_stride_vec4 = std::min<uint32_t>(SM_MAX_VERT_STRIDE_VEC4, req_stride);
        if (!sp->has_gs && !sp->has_tess && !sp->has_mesh) sp->vs_out_stride_vec4 = sp->vert_stride_vec4;
        sp->fs_hints_copy = P.fs_hints;
        const bool want_vsfs_q = (vs_spv_ptr && fs_spv_ptr && !sp->has_gs && !sp->has_tess && !sp->has_mesh &&
                                  !sp->fs_sem.has_side_effects() && !sp->is_null_fs_stencil);
        const bool keep_vs_spv = want_vsfs_q || sp->vs_bindless_ok;
        const bool keep_fs_spv = want_vsfs_q || sp->fs_bindless_ok || sp->fs_mode5_atest_ok || sm_pipe_may_use_m4(sp);
        if (keep_vs_spv && vs_spv_ptr) sp->vs_orig_spv = std::move(P.vs_spv);
        if (keep_fs_spv && fs_spv_ptr) sp->fs_orig_spv = std::move(P.fs_spv);
        if (keep_vs_spv || keep_fs_spv) sp->pipe_dyn_ubos_copy = std::move(P.pipe_dyn_ubos);
        uint32_t abm = (sp->fs_bindless_ok ? sp->fs_bindless_set_mask : 0u) |
                       (sp->vs_bindless_ok ? sp->vs_bindless_set_mask : 0u);
        if (sp->fs_bindless_ok) for (const auto& sl : sp->fs_bindless_slots) if (sl.set < 32u) abm |= (1u << sl.set);
        if (sp->vs_bindless_ok) for (const auto& sl : sp->vs_bindless_slots) if (sl.set < 32u) abm |= (1u << sl.set);
        sp->all_bindless_set_mask = abm;

        uint32_t seq = 0;
        {
            std::lock_guard<std::mutex> lk(dev->mtx);
            seq = dev->compiled_gfx_pipes++;
        }
        sp->seq_id = seq;
        if (seq < 15 || (seq % 10) == 0 || sp->has_gs || sp->has_tess || sp->has_mesh) {
            fprintf(stderr, "[SmRast] Compiled Graphics Pipeline #%u -> H20 Compute %s%s%s+Bin+Fine+%s OK!\n",
                    seq, sp->has_mesh ? (sp->has_task ? "Task+Mesh" : "Mesh") : "VS",
                    sp->has_tess ? (sp->has_tcs ? "+TCS+TES" : "+TES") : "", sp->has_gs ? "+GS" : "",
                    fs_spv_ptr ? "QuadFS" : "DepthOnly");
        }
    } else {
        sm_cleanup_failed_gfx_pipe(dev, sp);
    }
    sp->pending.reset();
    sp->gfx_compiled.store(true, std::memory_order_release);
}

// Fail-closed lazy non-bindless direct-descriptor pipeline compiler:
// Invoked ONLY when sm_pack_bindless_mat_entry fails (e.g. bindless table full, cross-type/unsupported view,
// or VS 16-bit TBUF index overflow), guaranteeing zero silent dummy-slot reads!
bool sm_ensure_nobind_pipes(SmDevice* dev, SmPipeline* sp) {
    if (!dev || !sp || !sp->layout) return false;
    std::lock_guard<std::mutex> lk(sp->compile_mtx);
    if (sp->nobind_fallback_tried) {
        return (!sp->fs_bindless_ok || sp->fs_nobind_pipe != VK_NULL_HANDLE) &&
               (!sp->vs_bindless_ok || sp->vs_nobind_pipe != VK_NULL_HANDLE);
    }
    sp->nobind_fallback_tried = true;
    const auto* dyn_ubos = sp->pipe_dyn_ubos_copy.empty() ? nullptr : &sp->pipe_dyn_ubos_copy;
    if (sp->vs_bindless_ok && !sp->vs_orig_spv.empty() && sp->layout->sm_vs_layout != VK_NULL_HANDLE) {
        std::vector<uint32_t> vs_spv;
        std::string err;
        SmVsLowerMeta vm{};
        if (sm_lower_vertex_spirv(sp->vs_orig_spv, sp->vtx_input, sp->vs_spec_copy.ptr(),
                                  sp->layout->sm_set_index, vs_spv, err, &vm, dyn_ubos, false, false)) {
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, vs_spv.size() * 4u, vs_spv.data()};
            VkShaderModule csm = VK_NULL_HANDLE;
            if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm) == VK_SUCCESS && csm != VK_NULL_HANDLE) {
                VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                    {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", sp->vs_spec_copy.ptr()},
                    sp->layout->sm_vs_layout, VK_NULL_HANDLE, -1};
                if (sm_config().pipe_stats) cpci.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
                if (sm_create_compute_pipelines_cached(dev, dev->internal_pipe_cache, 1, &cpci, &sp->vs_nobind_pipe) == VK_SUCCESS)
                    sm_note_pcache_dirty(dev);
                dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
            }
        }
    }
    if (sp->fs_bindless_ok && !sp->fs_orig_spv.empty() && sp->layout->sm_fs_layout != VK_NULL_HANDLE) {
        std::vector<uint32_t> fs_spv;
        std::string err;
        auto hints = sp->fs_hints_copy;
        hints.enable_tbuf = false;
        hints.enable_fused_blend = false;
        bool u_pc = false, u_disc = false, u_wdep = false, u_bp = false, u_flat = false;
        SmDynUboDesc bdu{0, 0, 0xFFFFFFFFu};
        uint32_t fs_st = 2u;
        SmFsBindlessMeta blm{};
        if (sm_lower_fragment_spirv(sp->fs_orig_spv, sp->fs_spec_copy.ptr(), sp->layout->sm_set_index, hints,
                                    fs_spv, err, &u_pc, &u_disc, &u_wdep, dyn_ubos, &u_bp, &bdu, &fs_st, false, &blm, &u_flat)) {
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, fs_spv.size() * 4u, fs_spv.data()};
            VkShaderModule csm = VK_NULL_HANDLE;
            if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm) == VK_SUCCESS && csm != VK_NULL_HANDLE) {
                if (sm_create_fs_mode_pipe(dev, csm, sp->layout->sm_fs_layout, sp->fs_spec_copy.ptr(), 0u, &sp->fs_nobind_pipe, sp->seq_id) == VK_SUCCESS)
                    sm_note_pcache_dirty(dev);
                dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
            }
        }
    }
    bool ok = (!sp->fs_bindless_ok || sp->fs_nobind_pipe != VK_NULL_HANDLE) &&
              (!sp->vs_bindless_ok || sp->vs_nobind_pipe != VK_NULL_HANDLE);
    fprintf(stderr, "[SmRast] Fail-closed bindless fallback -> direct descriptor pipeline #%u (ok=%d vs=%p fs=%p)\n",
            sp->seq_id, (int)ok, (void*)sp->vs_nobind_pipe, (void*)sp->fs_nobind_pipe);
    return ok;
}

const SmPipeline::SmDynVsEntry* sm_get_dyn_vs_pipe(
        SmDevice* dev, SmPipeline* sp, const SmVertexInputState& vin, uint64_t hash) {
    if (!dev || !sp || !sp->layout || sp->vs_dyn_orig_spv.empty()) return nullptr;
    std::lock_guard<std::mutex> clk(sp->compile_mtx);
    auto it = sp->dyn_vs_cache.find(hash);
    if (it != sp->dyn_vs_cache.end()) return &it->second;
    std::vector<uint32_t> comp_spv;
    std::string err;
    SmVsLowerMeta meta{};
    if (!sm_lower_vertex_spirv(sp->vs_dyn_orig_spv, vin, sp->vs_spec_copy.ptr(),
                               sp->layout->sm_set_index, comp_spv, err, &meta,
                               nullptr, false, false)) {
        fprintf(stderr, "[SmRast] Dynamic VertexInput VS lowering failed: %s\n", err.c_str());
        return nullptr;
    }
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                  comp_spv.size() * 4, comp_spv.data()};
    VkShaderModule csm = VK_NULL_HANDLE;
    if (dev->fn.CreateShaderModule(dev->real_dev, &smci, nullptr, &csm) != VK_SUCCESS) return nullptr;
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, csm, "main", sp->vs_spec_copy.ptr()},
        sp->layout->sm_vs_layout, VK_NULL_HANDLE, -1};
    VkPipeline vp = VK_NULL_HANDLE;
    if (sm_config().pipe_stats) cpci.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    VkResult r = sm_create_compute_pipelines_cached(dev, dev->internal_pipe_cache, 1, &cpci, &vp);
    dev->fn.DestroyShaderModule(dev->real_dev, csm, nullptr);
    if (r != VK_SUCCESS || vp == VK_NULL_HANDLE) return nullptr;
    if (sm_config().pipe_stats) sm_dump_pipe_stats(dev, vp, "VS", sp ? sp->seq_id : 0u, 0u);
    sm_note_pcache_dirty(dev);
    SmPipeline::SmDynVsEntry entry{};
    entry.pipe = vp;
    for (const auto& bd : vin.bindings) {
        if (bd.binding < SM_MAX_VTX_BINDINGS) {
            entry.strides[bd.binding] = bd.stride;
            entry.used_vb_mask |= (1u << bd.binding);
            if (bd.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE)
                entry.inst_mask |= (1u << bd.binding);
        }
    }
    auto [ins_it, _] = sp->dyn_vs_cache.emplace(hash, entry);
    return &ins_it->second;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CreateGraphicsPipelines(
        VkDevice d, VkPipelineCache, uint32_t count, const VkGraphicsPipelineCreateInfo* cis,
        const VkAllocationCallbacks*, VkPipeline* outs) {
    if (!d || (count > 0 && (!cis || !outs))) return VK_ERROR_INITIALIZATION_FAILED;
    int old_cancel = PTHREAD_CANCEL_ENABLE;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &old_cancel);
    struct CancelRestore { int st; ~CancelRestore() { pthread_setcancelstate(st, nullptr); } } _cr{old_cancel};
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (dev->device_lost.load(std::memory_order_acquire)) {
        for (uint32_t i = 0; i < count; ++i) outs[i] = VK_NULL_HANDLE;
        return VK_ERROR_DEVICE_LOST;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const auto& gci = cis[i];
        auto* sp = new (std::nothrow) SmPipeline();
        if (!sp) {
            for (uint32_t j = i; j < count; ++j) outs[j] = VK_NULL_HANDLE;
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        sp->is_compute = false;
        sp->layout = from_h<SmPipelineLayout>(gci.layout);
#ifdef VK_EXT_descriptor_buffer
        if (sp->layout && sp->layout->uses_desc_buf) sp->uses_desc_buf = true;
#endif
        if (sp->layout) sp->layout->ref_cnt.fetch_add(1, std::memory_order_relaxed);

        bool has_dyn_stencil = false;
        uint32_t dyn_mask = 0u;
        uint32_t dyn_mask2 = 0u;
        if (gci.pDynamicState && gci.pDynamicState->pDynamicStates) {
            for (uint32_t ds_i = 0; ds_i < gci.pDynamicState->dynamicStateCount; ++ds_i) {
                switch (gci.pDynamicState->pDynamicStates[ds_i]) {
                    case VK_DYNAMIC_STATE_VIEWPORT:
                    case VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT:             dyn_mask |= (1u << 0u);  break;
                    case VK_DYNAMIC_STATE_SCISSOR:
                    case VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT:              dyn_mask |= (1u << 1u);  break;
                    case VK_DYNAMIC_STATE_LINE_WIDTH:                      dyn_mask |= (1u << 2u);  break;
                    case VK_DYNAMIC_STATE_DEPTH_BIAS:                      dyn_mask |= (1u << 3u);  break;
                    case VK_DYNAMIC_STATE_BLEND_CONSTANTS:                 dyn_mask |= (1u << 4u);  break;
                    case VK_DYNAMIC_STATE_DEPTH_BOUNDS:                    dyn_mask |= (1u << 5u);  break;
                    case VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK:            dyn_mask |= (1u << 6u);  break;
                    case VK_DYNAMIC_STATE_STENCIL_WRITE_MASK:              dyn_mask |= (1u << 7u);  break;
                    case VK_DYNAMIC_STATE_STENCIL_REFERENCE:               dyn_mask |= (1u << 8u);  break;
                    case VK_DYNAMIC_STATE_CULL_MODE:                       dyn_mask |= (1u << 9u);  break;
                    case VK_DYNAMIC_STATE_FRONT_FACE:                      dyn_mask |= (1u << 10u); break;
                    case VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY:              dyn_mask |= (1u << 11u); break;
                    case VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE:     dyn_mask |= (1u << 12u); break;
                    case VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE:               dyn_mask |= (1u << 13u); break;
                    case VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE:              dyn_mask |= (1u << 14u); break;
                    case VK_DYNAMIC_STATE_DEPTH_COMPARE_OP:                dyn_mask |= (1u << 15u); break;
                    case VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE:        dyn_mask |= (1u << 16u); break;
                    case VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE:             dyn_mask |= (1u << 17u); has_dyn_stencil = true; break;
                    case VK_DYNAMIC_STATE_STENCIL_OP:                      dyn_mask |= (1u << 18u); has_dyn_stencil = true; break;
                    case VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE:       dyn_mask |= (1u << 19u); break;
                    case VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE:               dyn_mask |= (1u << 20u); break;
                    case VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE:        dyn_mask |= (1u << 21u); break;
                    case VK_DYNAMIC_STATE_LINE_STIPPLE_EXT:                dyn_mask |= (1u << 22u); break;
                    case VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT:          dyn_mask2 |= (1u << 0u); break;
                    case VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT:           dyn_mask2 |= (1u << 1u); break;
                    case VK_DYNAMIC_STATE_DISCARD_RECTANGLE_ENABLE_EXT:    dyn_mask2 |= (1u << 2u); break;
                    case VK_DYNAMIC_STATE_DISCARD_RECTANGLE_MODE_EXT:      dyn_mask2 |= (1u << 3u); break;
                    case VK_DYNAMIC_STATE_VERTEX_INPUT_EXT:                dyn_mask2 |= (1u << 4u); sp->has_dyn_vtx_input = true; break;
                    case VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_EXT:            dyn_mask2 |= (1u << 5u); break;
                    case VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR:       dyn_mask2 |= (1u << 6u); break;
                    case VK_DYNAMIC_STATE_SAMPLE_LOCATIONS_ENABLE_EXT:     dyn_mask2 |= (1u << 9u); break;
                    default: break;
                }
            }
        }
        sp->dyn_state_mask  = dyn_mask;
        sp->dyn_state_mask2 = dyn_mask2;

        if (gci.pVertexInputState && !sp->has_dyn_vtx_input) {
            sp->vtx_input.bindings.assign(gci.pVertexInputState->pVertexBindingDescriptions,
                                          gci.pVertexInputState->pVertexBindingDescriptions + gci.pVertexInputState->vertexBindingDescriptionCount);
            sp->vtx_input.attrs.assign(gci.pVertexInputState->pVertexAttributeDescriptions,
                                       gci.pVertexInputState->pVertexAttributeDescriptions + gci.pVertexInputState->vertexAttributeDescriptionCount);
            for (const auto& bd : sp->vtx_input.bindings) {
                if (bd.binding < SM_MAX_VTX_BINDINGS) {
                    sp->vtx_binding_strides[bd.binding] = bd.stride;
                    sp->used_vb_mask |= (1u << bd.binding);
                    if (bd.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE)
                        sp->vtx_inst_rate_mask |= (1u << bd.binding);
                }
            }
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(gci.pVertexInputState->pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT) {
                    const auto* dci = reinterpret_cast<const VkPipelineVertexInputDivisorStateCreateInfoEXT*>(n);
                    for (uint32_t di = 0; di < dci->vertexBindingDivisorCount && dci->pVertexBindingDivisors; ++di) {
                        uint32_t b = dci->pVertexBindingDivisors[di].binding;
                        if (b < SM_MAX_VTX_BINDINGS) sp->vtx_input.divisors[b] = dci->pVertexBindingDivisors[di].divisor;
                    }
                }
            }
        }
        if (gci.pInputAssemblyState) {
            sp->topology     = gci.pInputAssemblyState->topology;
            sp->prim_restart = (gci.pInputAssemblyState->primitiveRestartEnable == VK_TRUE);
        }
        if (gci.pTessellationState) {
            if (gci.pTessellationState->patchControlPoints > 0) {
                sp->patch_control_points = std::clamp(gci.pTessellationState->patchControlPoints, 1u, 32u);
            }
            for (const auto* n = static_cast<const VkBaseInStructure*>(gci.pTessellationState->pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_DOMAIN_ORIGIN_STATE_CREATE_INFO) {
                    const auto* doci = reinterpret_cast<const VkPipelineTessellationDomainOriginStateCreateInfo*>(n);
                    sp->tes_domain_lower_left = (doci->domainOrigin == VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT);
                    break;
                }
            }
        }
        if (gci.pRasterizationState) {
            sp->polygon_mode       = gci.pRasterizationState->polygonMode;
            sp->cull_mode          = gci.pRasterizationState->cullMode;
            sp->front_face         = gci.pRasterizationState->frontFace;
            sp->line_width         = std::max(1.0f, gci.pRasterizationState->lineWidth);
            sp->depth_clamp        = (gci.pRasterizationState->depthClampEnable == VK_TRUE);
            sp->depth_clip         = !sp->depth_clamp;
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(gci.pRasterizationState->pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT) {
                    sp->depth_clip = (reinterpret_cast<const VkPipelineRasterizationDepthClipStateCreateInfoEXT*>(n)->depthClipEnable == VK_TRUE);
                } else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT) {
                    auto pm = reinterpret_cast<const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT*>(n)->provokingVertexMode;
                    sp->last_provoking_vertex = (pm == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT);
                } else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT) {
                    const auto* ls = reinterpret_cast<const VkPipelineRasterizationLineStateCreateInfoEXT*>(n);
                    sp->line_rast_mode      = ls->lineRasterizationMode;
                    sp->line_stipple_enable = (ls->stippledLineEnable == VK_TRUE);
                    if (sp->line_stipple_enable) {
                        sp->line_stipple_factor  = std::clamp(ls->lineStippleFactor, 1u, 256u);
                        sp->line_stipple_pattern = ls->lineStipplePattern;
                    } else {
                        sp->line_stipple_factor  = 1u;
                        sp->line_stipple_pattern = 0xFFFFu;
                    }
                } else if (n->sType == VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT) {
                    const auto* dbri = reinterpret_cast<const VkDepthBiasRepresentationInfoEXT*>(n);
                    sp->depth_bias_repr  = dbri->depthBiasRepresentation;
                    sp->depth_bias_exact = (dbri->depthBiasExact == VK_TRUE);
                } else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT) {
                    const auto* crci = reinterpret_cast<const VkPipelineRasterizationConservativeStateCreateInfoEXT*>(n);
                    if (crci->conservativeRasterizationMode == VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT) {
                        sp->cons_rast_mode  = 1u;
                        sp->cons_over_extra = std::clamp(crci->extraPrimitiveOverestimationSize, 0.0f, 0.75f);
                    } else if (crci->conservativeRasterizationMode == VK_CONSERVATIVE_RASTERIZATION_MODE_UNDERESTIMATE_EXT) {
                        sp->cons_rast_mode  = 2u;
                        sp->cons_over_extra = 0.0f;
                    }
                }
            }
            sp->rasterizer_discard = (gci.pRasterizationState->rasterizerDiscardEnable == VK_TRUE);
            sp->depth_bias_enable  = (gci.pRasterizationState->depthBiasEnable == VK_TRUE);
            sp->depth_bias_const   = gci.pRasterizationState->depthBiasConstantFactor;
            sp->depth_bias_clamp   = gci.pRasterizationState->depthBiasClamp;
            sp->depth_bias_slope   = gci.pRasterizationState->depthBiasSlopeFactor;
        }
        if (gci.pDepthStencilState) {
            sp->depth_test        = (gci.pDepthStencilState->depthTestEnable == VK_TRUE);
            sp->depth_write       = (gci.pDepthStencilState->depthWriteEnable == VK_TRUE);
            sp->depth_op          = gci.pDepthStencilState->depthCompareOp;
            sp->depth_bounds_test = (gci.pDepthStencilState->depthBoundsTestEnable == VK_TRUE);
            sp->min_depth_bounds  = gci.pDepthStencilState->minDepthBounds;
            sp->max_depth_bounds  = gci.pDepthStencilState->maxDepthBounds;
            sp->stencil_test      = (gci.pDepthStencilState->stencilTestEnable == VK_TRUE);
            sp->stencil_front     = gci.pDepthStencilState->front;
            sp->stencil_back      = gci.pDepthStencilState->back;
        }
        if (gci.pNext) {
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(gci.pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_DISCARD_RECTANGLE_STATE_CREATE_INFO_EXT) {
                    const auto* drci = reinterpret_cast<const VkPipelineDiscardRectangleStateCreateInfoEXT*>(n);
                    sp->discard_rect_enable = true;
                    sp->discard_rect_mode   = drci->discardRectangleMode;
                    sp->discard_rect_count  = std::min(drci->discardRectangleCount, 8u);
                    if (drci->pDiscardRectangles) {
                        for (uint32_t k = 0; k < sp->discard_rect_count; ++k)
                            sp->discard_rects[k] = drci->pDiscardRectangles[k];
                    }
                } else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR) {
                    const auto* fsr = reinterpret_cast<const VkPipelineFragmentShadingRateStateCreateInfoKHR*>(n);
                    sp->vrs_w = std::clamp(fsr->fragmentSize.width, 1u, 4u);
                    sp->vrs_h = std::clamp(fsr->fragmentSize.height, 1u, 4u);
                    sp->vrs_comb[0] = fsr->combinerOps[0];
                    sp->vrs_comb[1] = fsr->combinerOps[1];
                    static_assert(VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR == 0, "KEEP must be 0");
                    if (sp->vrs_w > 1u || sp->vrs_h > 1u) {
                        sp->has_vrs_state = true;
                    }
                } else if (n->sType == VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR) {
                    const auto* rali = reinterpret_cast<const VkRenderingAttachmentLocationInfoKHR*>(n);
                    sp->has_rend_att_locs = true;
                    for (uint32_t k = 0; k < SM_MAX_MRT; ++k) sp->rend_att_locs[k] = k;
                    if (rali->pColorAttachmentLocations) {
                        uint32_t nc = std::min(rali->colorAttachmentCount, SM_MAX_MRT);
                        for (uint32_t k = 0; k < nc; ++k)
                            sp->rend_att_locs[k] = rali->pColorAttachmentLocations[k];
                    }
                } else if (n->sType == VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO_KHR) {
                    const auto* riai = reinterpret_cast<const VkRenderingInputAttachmentIndexInfoKHR*>(n);
                    sp->has_rend_in_att_idxs = true;
                    for (uint32_t k = 0; k < SM_MAX_MRT; ++k) sp->rend_in_att_idxs[k] = k;
                    if (riai->pColorAttachmentInputIndices) {
                        uint32_t nc = std::min(riai->colorAttachmentCount, SM_MAX_MRT);
                        for (uint32_t k = 0; k < nc; ++k)
                            sp->rend_in_att_idxs[k] = riai->pColorAttachmentInputIndices[k];
                    }
                }
            }
        }
        // Dynamic-rendering VRS attachment presence is evaluated per-draw in draw_core (eff_vrs_active),
        // which routes active VRS draws to the lazy Wave-A2 Mode-4 module without penalizing 1x1 draws.
        if ((gci.flags & VK_PIPELINE_CREATE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR) &&
            sp->vrs_comb[1] != VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR && (dyn_mask2 & (1u << 6u)) == 0u) {
            sp->has_vrs_state = true;
        }
        sp->dyn_state_mask = dyn_mask;
        for (uint32_t b = 0; b < SM_MAX_MRT; ++b) {
            sp->blend_enable[b]     = false;
            sp->color_write_mask[b] = 0u;
        }
        if (gci.pColorBlendState) {
            sp->logic_op_enable = (gci.pColorBlendState->logicOpEnable == VK_TRUE);
            sp->logic_op        = gci.pColorBlendState->logicOp;
            for (int k = 0; k < 4; ++k) sp->blend_constants[k] = gci.pColorBlendState->blendConstants[k];
            if (gci.pColorBlendState->attachmentCount > 0 && gci.pColorBlendState->pAttachments) {
                uint32_t nb = std::min(gci.pColorBlendState->attachmentCount, SM_MAX_MRT);
                for (uint32_t b = 0; b < nb; ++b) {
                    const auto& cb = gci.pColorBlendState->pAttachments[b];
                    sp->blend_enable[b]     = (cb.blendEnable == VK_TRUE);
                    sp->src_color_blend[b]  = cb.srcColorBlendFactor;
                    sp->dst_color_blend[b]  = cb.dstColorBlendFactor;
                    sp->color_blend_op[b]   = cb.colorBlendOp;
                    sp->src_alpha_blend[b]  = cb.srcAlphaBlendFactor;
                    sp->dst_alpha_blend[b]  = cb.dstAlphaBlendFactor;
                    sp->alpha_blend_op[b]   = cb.alphaBlendOp;
                    sp->color_write_mask[b] = cb.colorWriteMask;
                    if (cb.blendEnable == VK_TRUE &&
                        (sm_encode_blend_op(cb.colorBlendOp) >= 16u || sm_encode_blend_op(cb.alphaBlendOp) >= 16u)) {
                        sp->has_adv_blend = true;
                    }
                }
            }
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(gci.pColorBlendState->pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_COLOR_WRITE_CREATE_INFO_EXT) {
                    const auto* cw = reinterpret_cast<const VkPipelineColorWriteCreateInfoEXT*>(n);
                    if (cw->pColorWriteEnables) {
                        uint32_t nb = std::min(cw->attachmentCount, SM_MAX_MRT);
                        for (uint32_t b = 0; b < nb; ++b)
                            sp->color_write_enable[b] = (cw->pColorWriteEnables[b] == VK_TRUE);
                    }
                } else if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_ADVANCED_STATE_CREATE_INFO_EXT) {
                    const auto* cba = reinterpret_cast<const VkPipelineColorBlendAdvancedStateCreateInfoEXT*>(n);
                    sp->adv_src_premul = (cba->srcPremultiplied == VK_TRUE);
                    sp->adv_dst_premul = (cba->dstPremultiplied == VK_TRUE);
                    sp->adv_overlap    = cba->blendOverlap;
                }
            }
        }
        if (gci.pViewportState) {
            if (gci.pViewportState->viewportCount > 0 && gci.pViewportState->pViewports) {
                sp->has_static_vp = true; sp->static_vp = gci.pViewportState->pViewports[0];
            }
            if (gci.pViewportState->scissorCount > 0 && gci.pViewportState->pScissors) {
                sp->has_static_scissor = true; sp->static_scissor = gci.pViewportState->pScissors[0];
            }
        }

        // Automatically lower Vertex, Tessellation (TCS/TES), Geometry, Task/Mesh & Fragment SPIR-V -> H20 Compute Shaders!
        SmShaderModule *vs_mod = nullptr, *tcs_mod = nullptr, *tes_mod = nullptr, *gs_mod = nullptr, *task_mod = nullptr, *mesh_mod = nullptr, *fs_mod = nullptr;
        std::vector<uint32_t> vs_inline_spv, tcs_inline_spv, tes_inline_spv, gs_inline_spv, task_inline_spv, mesh_inline_spv, fs_inline_spv;
        const VkSpecializationInfo *vs_spec = nullptr, *tcs_spec = nullptr, *tes_spec = nullptr, *gs_spec = nullptr, *task_spec = nullptr, *mesh_spec = nullptr, *fs_spec = nullptr;
        uint8_t gfx_bda_mode = 0u;
        for (uint32_t s = 0; s < gci.stageCount; ++s) {
            auto extract_inline = [&](const void* pNext, std::vector<uint32_t>& dst) {
                for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(pNext); n; n = n->pNext) {
                    if (n->sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
                        const auto* smci = reinterpret_cast<const VkShaderModuleCreateInfo*>(n);
                        gfx_bda_mode = std::max(gfx_bda_mode, sm_spirv_bda_write_mode(smci->pCode, smci->codeSize));
                        if (smci->pCode && smci->codeSize >= 4)
                            dst.assign(smci->pCode, smci->pCode + smci->codeSize / 4);
                        return;
                    }
                }
            };
            if (gci.pStages[s].stage == VK_SHADER_STAGE_VERTEX_BIT) {
                if (gci.pStages[s].module != VK_NULL_HANDLE) vs_mod = from_h<SmShaderModule>(gci.pStages[s].module);
                else extract_inline(gci.pStages[s].pNext, vs_inline_spv);
                vs_spec = gci.pStages[s].pSpecializationInfo;
            } else if (gci.pStages[s].stage == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) {
                if (gci.pStages[s].module != VK_NULL_HANDLE) tcs_mod = from_h<SmShaderModule>(gci.pStages[s].module);
                else extract_inline(gci.pStages[s].pNext, tcs_inline_spv);
                tcs_spec = gci.pStages[s].pSpecializationInfo;
            } else if (gci.pStages[s].stage == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT) {
                if (gci.pStages[s].module != VK_NULL_HANDLE) tes_mod = from_h<SmShaderModule>(gci.pStages[s].module);
                else extract_inline(gci.pStages[s].pNext, tes_inline_spv);
                tes_spec = gci.pStages[s].pSpecializationInfo;
            } else if (gci.pStages[s].stage == VK_SHADER_STAGE_GEOMETRY_BIT) {
                if (gci.pStages[s].module != VK_NULL_HANDLE) gs_mod = from_h<SmShaderModule>(gci.pStages[s].module);
                else extract_inline(gci.pStages[s].pNext, gs_inline_spv);
                gs_spec = gci.pStages[s].pSpecializationInfo;
            } else if (gci.pStages[s].stage == VK_SHADER_STAGE_TASK_BIT_EXT) {
                if (gci.pStages[s].module != VK_NULL_HANDLE) task_mod = from_h<SmShaderModule>(gci.pStages[s].module);
                else extract_inline(gci.pStages[s].pNext, task_inline_spv);
                task_spec = gci.pStages[s].pSpecializationInfo;
            } else if (gci.pStages[s].stage == VK_SHADER_STAGE_MESH_BIT_EXT) {
                if (gci.pStages[s].module != VK_NULL_HANDLE) mesh_mod = from_h<SmShaderModule>(gci.pStages[s].module);
                else extract_inline(gci.pStages[s].pNext, mesh_inline_spv);
                mesh_spec = gci.pStages[s].pSpecializationInfo;
            } else if (gci.pStages[s].stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
                if (gci.pStages[s].module != VK_NULL_HANDLE) fs_mod = from_h<SmShaderModule>(gci.pStages[s].module);
                else extract_inline(gci.pStages[s].pNext, fs_inline_spv);
                fs_spec = gci.pStages[s].pSpecializationInfo;
            }
        }
        sp->bda_write_mode = std::max({gfx_bda_mode,
                                       vs_mod   ? vs_mod->bda_write_mode   : (uint8_t)0u,
                                       tcs_mod  ? tcs_mod->bda_write_mode  : (uint8_t)0u,
                                       tes_mod  ? tes_mod->bda_write_mode  : (uint8_t)0u,
                                       gs_mod   ? gs_mod->bda_write_mode   : (uint8_t)0u,
                                       task_mod ? task_mod->bda_write_mode : (uint8_t)0u,
                                       mesh_mod ? mesh_mod->bda_write_mode : (uint8_t)0u,
                                       fs_mod   ? fs_mod->bda_write_mode   : (uint8_t)0u});
        const std::vector<uint32_t>* vs_spv_ptr   = vs_mod   ? &vs_mod->spirv   : (!vs_inline_spv.empty()   ? &vs_inline_spv   : nullptr);
        const std::vector<uint32_t>* tcs_spv_ptr  = tcs_mod  ? &tcs_mod->spirv  : (!tcs_inline_spv.empty()  ? &tcs_inline_spv  : nullptr);
        const std::vector<uint32_t>* tes_spv_ptr  = tes_mod  ? &tes_mod->spirv  : (!tes_inline_spv.empty()  ? &tes_inline_spv  : nullptr);
        const std::vector<uint32_t>* gs_spv_ptr   = gs_mod   ? &gs_mod->spirv   : (!gs_inline_spv.empty()   ? &gs_inline_spv   : nullptr);
        const std::vector<uint32_t>* task_spv_ptr = task_mod ? &task_mod->spirv : (!task_inline_spv.empty() ? &task_inline_spv : nullptr);
        const std::vector<uint32_t>* mesh_spv_ptr = mesh_mod ? &mesh_mod->spirv : (!mesh_inline_spv.empty() ? &mesh_inline_spv : nullptr);
        const std::vector<uint32_t>* fs_spv_ptr   = fs_mod   ? &fs_mod->spirv   : (!fs_inline_spv.empty()   ? &fs_inline_spv   : nullptr);
        if (vs_spv_ptr) sp->vs_spv_hash = sm_tap_hash_spv(vs_spv_ptr->data(), vs_spv_ptr->size());
        if (fs_spv_ptr) sp->fs_spv_hash = sm_tap_hash_spv(fs_spv_ptr->data(), fs_spv_ptr->size());
        if (sp->has_dyn_vtx_input && vs_spv_ptr) sp->vs_dyn_orig_spv = *vs_spv_ptr;
        if (gci.pMultisampleState) {
            if (gci.pMultisampleState->rasterizationSamples != 0)
                sp->rasterization_samples = gci.pMultisampleState->rasterizationSamples;
            sp->alpha_to_one = (gci.pMultisampleState->alphaToOneEnable == VK_TRUE);
            if (gci.pMultisampleState->sampleShadingEnable == VK_TRUE &&
                gci.pMultisampleState->minSampleShading > 0.0f) {
                sp->sample_shading = true;
            }
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(gci.pMultisampleState->pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_SAMPLE_LOCATIONS_STATE_CREATE_INFO_EXT) {
                    const auto* slci = reinterpret_cast<const VkPipelineSampleLocationsStateCreateInfoEXT*>(n);
                    sp->sample_locs_en = (slci->sampleLocationsEnable == VK_TRUE);
                    sp->sample_locs_per_px = slci->sampleLocationsInfo.sampleLocationsPerPixel;
                    uint32_t nsl = std::min(slci->sampleLocationsInfo.sampleLocationsCount, 4u);
                    if (slci->sampleLocationsInfo.pSampleLocations) {
                        for (uint32_t k = 0; k < nsl; ++k) {
                            sp->sample_locs[k][0] = slci->sampleLocationsInfo.pSampleLocations[k].x;
                            sp->sample_locs[k][1] = slci->sampleLocationsInfo.pSampleLocations[k].y;
                        }
                    }
                }
            }
        }
        if (!sp->sample_shading && fs_spv_ptr && fs_spv_ptr->size() >= 5 && (*fs_spv_ptr)[0] == sm_spv::kMagicNumber) {
            const auto& fw = *fs_spv_ptr;
            for (size_t p = 5; p < fw.size(); ) {
                uint32_t wc = fw[p] >> 16, op = fw[p] & 0xFFFFu;
                if (wc == 0 || p + wc > fw.size()) break;
                if (op == sm_spv::OpCapability && wc >= 2u && fw[p + 1] == sm_spv::CapSampleRateShading) { sp->sample_shading = true; break; }
                if (op == sm_spv::OpDecorate && wc >= 3u && fw[p + 2] == sm_spv::DecorationSample) { sp->sample_shading = true; break; }
                if (op == sm_spv::OpDecorate && wc >= 4u && fw[p + 2] == sm_spv::DecorationBuiltIn &&
                    (fw[p + 3] == sm_spv::BuiltInSampleId || fw[p + 3] == sm_spv::BuiltInSamplePosition)) { sp->sample_shading = true; break; }
                if (op == sm_spv::OpFunction) break;
                p += wc;
            }
        }

        auto pend = std::make_unique<SmPendingGfxCompile>();
        if (vs_spv_ptr)   pend->vs_spv   = *vs_spv_ptr;
        if (tcs_spv_ptr)  pend->tcs_spv  = *tcs_spv_ptr;
        if (tes_spv_ptr)  pend->tes_spv  = *tes_spv_ptr;
        if (gs_spv_ptr)   pend->gs_spv   = *gs_spv_ptr;
        if (task_spv_ptr) pend->task_spv = *task_spv_ptr;
        if (mesh_spv_ptr) pend->mesh_spv = *mesh_spv_ptr;
        if (fs_spv_ptr)   pend->fs_spv   = *fs_spv_ptr;
        pend->vs_spec.assign(vs_spec);
        pend->tcs_spec.assign(tcs_spec);
        pend->tes_spec.assign(tes_spec);
        pend->gs_spec.assign(gs_spec);
        pend->task_spec.assign(task_spec);
        pend->mesh_spec.assign(mesh_spec);
        pend->fs_spec.assign(fs_spec);
        pend->has_dyn_stencil = has_dyn_stencil;
        if (fs_spv_ptr) {
            pend->fs_hints.stencil_en      = sp->stencil_test || has_dyn_stencil;
            pend->fs_hints.depth_test_en   = sp->depth_test || ((dyn_mask & (1u << 13u)) != 0u);
            pend->fs_hints.depth_write_en  = (sp->depth_write && sp->depth_test) || ((dyn_mask & ((1u << 13u) | (1u << 14u))) != 0u);
            pend->fs_hints.depth_bounds_en = sp->depth_bounds_test || ((dyn_mask & (1u << 16u)) != 0u);
            pend->fs_hints.logic_op_en     = sp->logic_op_enable;
            pend->fs_hints.line_stipple = sp->line_stipple_enable;
            pend->fs_hints.line_smooth  = (sp->line_rast_mode == VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_EXT);
            pend->fs_hints.logic_op    = (uint32_t)sp->logic_op;
            pend->fs_hints.alpha_to_one      = sp->alpha_to_one;
            pend->fs_hints.has_discard_rects = sp->discard_rect_enable || ((dyn_mask2 & (2u | 4u)) != 0u);
            pend->fs_hints.enable_pstats_bda = dev->has_bda;
            bool rp_has_vrs = false;
            if (gci.renderPass != VK_NULL_HANDLE) {
                auto* rp = from_h<SmRenderPass>(gci.renderPass);
                const SmSubpassDesc* spd_sp = (gci.subpass < rp->subpasses.size()) ? &rp->subpasses[gci.subpass] : nullptr;
                if (spd_sp && spd_sp->vrs_attach_idx >= 0) rp_has_vrs = true;
            }
            pend->fs_hints.has_adv_blend = sp->has_adv_blend;
            // Bake Wave-A2 / VRS into default FS/Mode-4 lowering only when statically active;
            // dynamic-only VRS / sample-locations pipelines keep fast Mode-5, fast Mode-4, and fused VS+FS
            // for 1x1 non-Wave-A2 draws and lazily compile fs_m4_a2_* when draw-time wave_a2_m4 activates.
            pend->fs_hints.has_vrs = sp->has_vrs_state || rp_has_vrs;
            pend->fs_hints.has_wave_a2_m4 = (sp->cons_rast_mode != 0u) || sp->sample_locs_en ||
                                            pend->fs_hints.has_vrs || pend->fs_hints.has_adv_blend;
            // Per Vulkan VK_KHR_dynamic_rendering_local_read (VUID-vkCmdDraw-pColorAttachmentLocations-09529),
            // omitting VkRenderingAttachmentLocationInfo fixes locations to identity (0..N-1) even when the
            // device enables dynamicRenderingLocalRead. Only keep dynamic RT slots when the pipeline itself
            // supplies VkRenderingAttachmentLocationInfo (sp->has_rend_att_locs).
            const bool dyn_lr_flex = (gci.renderPass == VK_NULL_HANDLE) && sp->has_rend_att_locs;
            bool any_pipe_blend = false;
            for (uint32_t b = 0; b < SM_MAX_MRT; ++b) if (sp->blend_enable[b]) any_pipe_blend = true;
            for (uint32_t b = 0; b < SM_MAX_MRT; ++b) {
                pend->fs_hints.blend_en[b]   = dyn_lr_flex ? any_pipe_blend : sp->blend_enable[b];
                pend->fs_hints.write_mask[b] = dyn_lr_flex ? 0xFu : sp->color_write_mask[b];
                if (!dyn_lr_flex && sp->blend_enable[b] && !sp->logic_op_enable) {
                    const uint32_t sb = (uint32_t)sp->src_color_blend[b];
                    const uint32_t db = (uint32_t)sp->dst_color_blend[b];
                    const uint32_t sa = (uint32_t)sp->src_alpha_blend[b];
                    const uint32_t da = (uint32_t)sp->dst_alpha_blend[b];
                    const uint32_t bo = sm_encode_blend_op(sp->color_blend_op[b]);
                    const uint32_t ao = sm_encode_blend_op(sp->alpha_blend_op[b]);
                    if (sb <= 18u) pend->fs_hints.src_blend[b] = (int8_t)sb;
                    if (db <= 18u) pend->fs_hints.dst_blend[b] = (int8_t)db;
                    if (sa <= 18u) pend->fs_hints.src_alpha[b] = (int8_t)sa;
                    if (da <= 18u) pend->fs_hints.dst_alpha[b] = (int8_t)da;
                    if (bo <= 4u)  pend->fs_hints.blend_op[b]  = (int8_t)bo;
                    if (ao <= 4u)  pend->fs_hints.alpha_op[b]  = (int8_t)ao;
                }
            }
            if (gci.renderPass != VK_NULL_HANDLE) {
                auto* rp = from_h<SmRenderPass>(gci.renderPass);
                const SmSubpassDesc* spd_sp = (gci.subpass < rp->subpasses.size()) ? &rp->subpasses[gci.subpass] : nullptr;
                uint32_t nc = spd_sp ? spd_sp->color_attach_count : rp->color_attach_count;
                for (uint32_t r = 0; r < SM_MAX_MRT; ++r) {
                    int idx = (r < nc) ? (spd_sp ? spd_sp->color_attach_idxs[r] : rp->color_attach_idxs[r]) : -1;
                    if (idx >= 0 && idx < (int)rp->attachments.size() && rp->attachments[idx].format != VK_FORMAT_UNDEFINED) {
                        pend->fs_hints.rt_fmt[r] = (int)sm_format_code(rp->attachments[idx].format);
                    } else {
                        pend->fs_hints.write_mask[r] = 0u;
                        pend->fs_hints.blend_en[r]   = false;
                    }
                }
            } else if (gci.pNext && !dyn_lr_flex) {
                for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(gci.pNext); n; n = n->pNext) {
                    if (n->sType == VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
                        const auto* prci = reinterpret_cast<const VkPipelineRenderingCreateInfo*>(n);
                        for (uint32_t r = 0; r < SM_MAX_MRT; ++r) {
                            if (r < prci->colorAttachmentCount && prci->pColorAttachmentFormats &&
                                prci->pColorAttachmentFormats[r] != VK_FORMAT_UNDEFINED) {
                                pend->fs_hints.rt_fmt[r] = (int)sm_format_code(prci->pColorAttachmentFormats[r]);
                            } else {
                                pend->fs_hints.write_mask[r] = 0u;
                                pend->fs_hints.blend_en[r]   = false;
                            }
                        }
                    }
                }
            }
        }
        // Populate pipe_dyn_ubos UNCONDITIONALLY (including depth-only / shadow-only pipelines with no FS!)
        // from the PipelineLayout's snapshotted app_dsl_dyn_ubos (safe even if app destroyed the DSLs!).
        if (sp->layout) {
            for (uint32_t s = 0; s < sp->layout->app_dsl_dyn_ubos.size(); ++s) {
                for (auto du : sp->layout->app_dsl_dyn_ubos[s]) {
                    du.set = s;
                    pend->pipe_dyn_ubos.push_back(du);
                }
            }
        }
        sp->pending = std::move(pend);
        sp->gfx_compiled.store(false, std::memory_order_release);
        static const bool kEagerPipe = (false);
        if (kEagerPipe) sm_ensure_gfx_pipe_compiled(dev, sp);
        else            sm_enqueue_async_compile(dev, sp, 0u);
        outs[i] = to_h<VkPipeline>(sp);
        if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_create_gfx_pipe(outs[i], &gci);
    }
    return VK_SUCCESS;
}

void sm_release_pipeline(SmDevice* dev, SmPipeline* sp) {
    if (!sp) return;
    if (sp->ref_cnt.fetch_sub(1u, std::memory_order_acq_rel) != 1u) return;
    if (sp->real_compute_pipe) dev->fn.DestroyPipeline(dev->real_dev, sp->real_compute_pipe, nullptr);
    if (sp->vs_comp_pipe && !sp->vs_pipe_cached) dev->fn.DestroyPipeline(dev->real_dev, sp->vs_comp_pipe, nullptr);
    if (sp->tcs_comp_pipe)     dev->fn.DestroyPipeline(dev->real_dev, sp->tcs_comp_pipe, nullptr);
    if (sp->tes_comp_pipe)     dev->fn.DestroyPipeline(dev->real_dev, sp->tes_comp_pipe, nullptr);
    if (sp->gs_comp_pipe)      dev->fn.DestroyPipeline(dev->real_dev, sp->gs_comp_pipe, nullptr);
    if (sp->task_comp_pipe)    dev->fn.DestroyPipeline(dev->real_dev, sp->task_comp_pipe, nullptr);
    if (sp->mesh_comp_pipe)    dev->fn.DestroyPipeline(dev->real_dev, sp->mesh_comp_pipe, nullptr);
    if (sp->rt_comp_layout)    dev->fn.DestroyPipelineLayout(dev->real_dev, sp->rt_comp_layout, nullptr);
    if (!sp->fs_pipe_cached) {
        if (sp->fs_comp_pipe)        dev->fn.DestroyPipeline(dev->real_dev, sp->fs_comp_pipe, nullptr);
        if (sp->fs_pers_pipe)        dev->fn.DestroyPipeline(dev->real_dev, sp->fs_pers_pipe, nullptr);
        if (sp->fs_quad_pipe)        dev->fn.DestroyPipeline(dev->real_dev, sp->fs_quad_pipe, nullptr);
        for (int v = 0; v < 64; ++v)
            if (sp->fs_m4_vars[v])   dev->fn.DestroyPipeline(dev->real_dev, sp->fs_m4_vars[v], nullptr);
        if (sp->fs_m4_mod)           dev->fn.DestroyShaderModule(dev->real_dev, sp->fs_m4_mod, nullptr);
        if (sp->fs_mode5_atest_pipe) dev->fn.DestroyPipeline(dev->real_dev, sp->fs_mode5_atest_pipe, nullptr);
        if (sp->fs_comp_mod)         dev->fn.DestroyShaderModule(dev->real_dev, sp->fs_comp_mod, nullptr);
    }
    for (int v = 0; v < 64; ++v)
        if (sp->fs_m4_nobind_vars[v]) dev->fn.DestroyPipeline(dev->real_dev, sp->fs_m4_nobind_vars[v], nullptr);
    if (sp->fs_m4_nobind_mod)        dev->fn.DestroyShaderModule(dev->real_dev, sp->fs_m4_nobind_mod, nullptr);
    for (int v = 0; v < 64; ++v) {
        if (sp->fs_m4_a2_vars[v])        dev->fn.DestroyPipeline(dev->real_dev, sp->fs_m4_a2_vars[v], nullptr);
        if (sp->fs_m4_a2_nobind_vars[v]) dev->fn.DestroyPipeline(dev->real_dev, sp->fs_m4_a2_nobind_vars[v], nullptr);
    }
    if (sp->fs_m4_a2_mod)            dev->fn.DestroyShaderModule(dev->real_dev, sp->fs_m4_a2_mod, nullptr);
    if (sp->fs_m4_a2_nobind_mod)     dev->fn.DestroyShaderModule(dev->real_dev, sp->fs_m4_a2_nobind_mod, nullptr);
    if (sp->vsfs_quad_pipe && sp->vsfs_quad_pipe != reinterpret_cast<VkPipeline>((uintptr_t)1))
        dev->fn.DestroyPipeline(dev->real_dev, sp->vsfs_quad_pipe, nullptr);
    if (sp->vs_nobind_pipe)    dev->fn.DestroyPipeline(dev->real_dev, sp->vs_nobind_pipe, nullptr);
    if (sp->fs_nobind_pipe)    dev->fn.DestroyPipeline(dev->real_dev, sp->fs_nobind_pipe, nullptr);
    for (auto& kv : sp->dyn_vs_cache) {
        if (kv.second.pipe) dev->fn.DestroyPipeline(dev->real_dev, kv.second.pipe, nullptr);
    }
    sp->dyn_vs_cache.clear();
    if (sp->layout)            sm_release_pipeline_layout(dev, sp->layout);
    delete sp;
}

VKAPI_ATTR void VKAPI_CALL sm_DestroyPipeline(VkDevice d, VkPipeline p, const VkAllocationCallbacks*) {
    if (!p) return;
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_destroy_obj(SMCL_DESTROY_PIPE, (uint64_t)(uintptr_t)p);
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sp = from_h<SmPipeline>(p);
    sp->destroyed.store(true, std::memory_order_release);
    sm_release_pipeline(dev, sp);
}

