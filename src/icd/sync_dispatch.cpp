// sync_dispatch.cpp — Compute dispatch and buffer/image copy commands
#include "sync_local.h"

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
#ifdef VK_EXT_descriptor_buffer
    if (dev->has_descriptor_buffer && (scb->comp_db_set_mask || scb->comp_db_embedded_mask))
        sm_restore_comp_db_state(dev, scb);
#endif
    scb->comp_state_dirty = false;
}
void sm_invalidate_storage_image_attaches(SmDevice* dev) {
    std::lock_guard<std::mutex> lk(dev->mtx);
    for (SmImage* img : dev->storage_images) {
        if (!img->linear_aliased) {
            img->attach_dirty = false;
            img->real_img_dirty_external = true;
        }
    }
}

static void sm_invalidate_comp_storage_images(SmCommandBuffer* scb) {
    // Static SPIR-V proof: compute pipelines with zero OpImageWrite / OpImageTexelPointer
    // can NEVER mutate any VkImage, eliminating dev->mtx locks and false STORAGE RT I2A/A2I syncs.
    if (scb->cur_comp_pipe && !scb->cur_comp_pipe->writes_storage_img) return;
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
                    if (dm->imgs_overflow) {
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
    if (!scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    sm_flush_draw_batch(scb);
    sm_wave_flush_for_ds(scb, scb->comp_set_mask, scb->comp_sets, scb->comp_push_descs, true);
    sm_flush_comp_bound_syncs(scb);
    if (scb->barriers.xfer_for(smrast::icd::kStageCompute)) emit_xfer_to_compute_barrier(scb, false); // Opt 28.1 + Wave 3I
    else if (had_def_rp && scb->barriers.comp_for(smrast::icd::kStageCompute)) emit_pure_compute_barrier(scb);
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
        static const bool kNoRgBarElideCs = (false);
        bool cs_rg_ok = (!kNoRgBarElideCs && !scb->cond_render_active && !scb->barriers.comp_img_unknown);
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
                    if (!sm_img_rg_alias_trackable(im)) { cs_rg_ok = false; break; }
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
    if (!scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    sm_flush_draw_batch(scb);
    sm_wave_flush_for_ds(scb, scb->comp_set_mask, scb->comp_sets, scb->comp_push_descs, true);
    sm_flush_comp_bound_syncs(scb);
    if (scb->barriers.xfer_for(smrast::icd::kStageCompute)) emit_xfer_to_compute_barrier(scb, true);
    else if (had_def_rp_ind && scb->barriers.comp_for(smrast::icd::kStageCompute)) emit_pure_compute_barrier(scb);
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
void sm_flush_pending_bda_copies(SmCommandBuffer* scb) {
    if (!scb || scb->pending_bda_copies.empty()) return;
    auto copies = std::move(scb->pending_bda_copies);
    scb->pending_bda_copies.clear();
    const uint32_t cnt = (uint32_t)copies.size();
    uint64_t tot_cpy = 0ULL;
    for (uint32_t i = 0; i < cnt; ++i) tot_cpy += copies[i].size;
    if (scb->barriers.bda_copy_need_bar || scb->barriers.xfer_for(smrast::icd::kStageCompute)) {
        emit_compute_ready_barrier(scb);
        scb->barriers.bda_copy_need_bar = false;
    }
    bool dispatched = false;
    {
        SmXrayGpuScope _xg_cb(scb, 6, "CopyBufBDA(n=%u b=%llu)", cnt, (unsigned long long)tot_cpy);
        if (cnt == 1u) {
            dispatched = sm_try_glsl_bda_copy_buf(scb, copies[0].src_va, copies[0].dst_va, copies[0].size);
        } else {
            thread_local std::vector<VkBufferCopy> abs_r;
            abs_r.resize(cnt);
            for (uint32_t i = 0; i < cnt; ++i) {
                abs_r[i].srcOffset = copies[i].src_va;
                abs_r[i].dstOffset = copies[i].dst_va;
                abs_r[i].size      = copies[i].size;
            }
            dispatched = sm_try_glsl_bda_copy_batch_abs(scb, abs_r.data(), cnt);
            if (!dispatched) {
                dispatched = true;
                for (uint32_t i = 0; i < cnt; ++i) {
                    if (!sm_try_glsl_bda_copy_buf(scb, copies[i].src_va, copies[i].dst_va, copies[i].size)) {
                        dispatched = false;
                        break;
                    }
                }
            }
        }
    }
    if (dispatched) {
        scb->barriers.mark_comp_emulated_xfer();
        scb->comp_state_dirty = true;
    }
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
    static const bool kNoBdaCopyBatch = (getenv("SMRAST_NO_BDA_COPY_BATCH") != nullptr && atoi(getenv("SMRAST_NO_BDA_COPY_BATCH")) != 0);
    const bool hopper_bda_copy = (scb->dev->hopper.ready && scb->dev->hopper.fn_bda_copy_buf != VK_NULL_HANDLE && scb->dev->hopper.use_tma_copy);
    const bool glsl_bda_copy   = (!hopper_bda_copy && scb->dev->has_bda && scb->dev->rast.bda_copy_pipe != VK_NULL_HANDLE);
    const bool bda_batch_ready = (!kNoBdaCopyBatch && scb->dev->rast.copy_desc_ptr != nullptr && scb->dev->rast.copy_desc_bda != 0ULL &&
                                  ((hopper_bda_copy && scb->dev->hopper.fn_bda_copy_batch != VK_NULL_HANDLE) || glsl_bda_copy));
    const uint32_t max_bda_n = bda_batch_ready ? 4096u : 8u;
    if (n >= 1u && n <= max_bda_n && r != nullptr &&
        sb && db && sb->bda_addr != 0ULL && db->bda_addr != 0ULL &&
        (sb != db || n == 1u) && (hopper_bda_copy || glsl_bda_copy)) {
        bool can_bda_cpy = true;
        bool sorted_disjoint = true;
        uint64_t prev_end = 0ULL;
        uint64_t tot_cpy = 0ULL;
        uint32_t big_cnt = 0u;
        for (uint32_t k = 0; k < n; ++k) {
            if (r[k].size == 0ULL || r[k].size > 1048576ULL ||
                r[k].srcOffset > sb->size || r[k].size > sb->size - r[k].srcOffset ||
                r[k].dstOffset > db->size || r[k].size > db->size - r[k].dstOffset ||
                (glsl_bda_copy && (((sb->bda_addr | db->bda_addr | r[k].srcOffset | r[k].dstOffset | r[k].size) & 3ULL) != 0ULL))) {
                can_bda_cpy = false; break;
            }
            if (sb == db) {
                const uint64_t s0 = r[k].srcOffset, s1 = s0 + r[k].size;
                const uint64_t d0 = r[k].dstOffset, d1 = d0 + r[k].size;
                if (!(s1 <= d0 || d1 <= s0)) { can_bda_cpy = false; break; }
            }
            if (k > 0u && r[k].dstOffset < prev_end) sorted_disjoint = false;
            prev_end = r[k].dstOffset + r[k].size;
            tot_cpy += r[k].size;
            if (r[k].size > 65536ULL) big_cnt++;
        }
        const uint64_t max_tot = bda_batch_ready ? 16777216ULL : 2097152ULL;
        if (can_bda_cpy && tot_cpy <= max_tot && n > 1u && !sorted_disjoint) {
            if (n <= 16u) {
                for (uint32_t i = 0; i < n && can_bda_cpy; ++i) {
                    const uint64_t a0 = r[i].dstOffset, a1 = a0 + r[i].size;
                    for (uint32_t j = i + 1u; j < n; ++j) {
                        const uint64_t b0 = r[j].dstOffset, b1 = b0 + r[j].size;
                        if (!(a1 <= b0 || b1 <= a0)) { can_bda_cpy = false; break; }
                    }
                }
            } else {
                thread_local std::vector<std::pair<uint64_t, uint64_t>> spans;
                spans.resize(n);
                for (uint32_t i = 0; i < n; ++i) spans[i] = {r[i].dstOffset, r[i].dstOffset + r[i].size};
                std::sort(spans.begin(), spans.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                for (uint32_t i = 1u; i < n; ++i) {
                    if (spans[i].first < spans[i - 1u].second) { can_bda_cpy = false; break; }
                }
            }
        }
        if (can_bda_cpy && tot_cpy <= max_tot) {
            // Wave 3: Cross-call BDA buffer-copy coalescing for consecutive small/medium non-overlapping copies!
            bool can_queue_bda = (glsl_bda_copy && bda_batch_ready && big_cnt == 0u &&
                                  sb->bound_mem != VK_NULL_HANDLE && db->bound_mem != VK_NULL_HANDLE &&
                                  n <= 512u);
#ifdef VK_EXT_descriptor_buffer
            if (scb->db_bound_count > 0u || scb->comp_db_set_mask != 0u || scb->comp_db_embedded_mask != 0u)
                can_queue_bda = false;
#endif
            if (can_queue_bda) {
                const uint64_t sm_key = (uint64_t)(uintptr_t)sb->bound_mem;
                const uint64_t dm_key = (uint64_t)(uintptr_t)db->bound_mem;
                thread_local std::vector<smrast::icd::PendingBdaCopy> cand;
                cand.resize(n);
                bool self_ovl = false;
                for (uint32_t k = 0; k < n; ++k) {
                    auto& c = cand[k];
                    c.src_va      = sb->bda_addr + r[k].srcOffset;
                    c.dst_va      = db->bda_addr + r[k].dstOffset;
                    c.size        = r[k].size;
                    c.src_mem_key = sm_key;
                    c.src_m0      = sb->bound_off + r[k].srcOffset;
                    c.src_m1      = c.src_m0 + r[k].size;
                    c.dst_mem_key = dm_key;
                    c.dst_m0      = db->bound_off + r[k].dstOffset;
                    c.dst_m1      = c.dst_m0 + r[k].size;
                    if (smrast::icd::bda_copy_self_overlaps(c)) { self_ovl = true; break; }
                }
                if (!self_ovl && n > 1u) {
                    for (uint32_t i = 0; i < n && !self_ovl; ++i)
                        for (uint32_t j = i + 1u; j < n; ++j)
                            if (smrast::icd::bda_copy_pair_conflicts(cand[i], cand[j])) { self_ovl = true; break; }
                }
                if (!self_ovl) {
                    bool conflict = false;
                    if (!scb->pending_bda_copies.empty()) {
                        if (scb->pending_bda_copies.size() + n > 1024u) {
                            sm_flush_pending_bda_copies(scb);
                        } else {
                            for (uint32_t k = 0; k < n; ++k) {
                                if (smrast::icd::bda_copy_conflicts_with_queue(scb->pending_bda_copies, cand[k])) {
                                    conflict = true;
                                    break;
                                }
                            }
                            if (conflict) {
                                sm_flush_pending_bda_copies(scb);
                                scb->barriers.bda_copy_need_bar = true;
                            }
                        }
                    }
                    scb->pending_bda_copies.insert(scb->pending_bda_copies.end(), cand.begin(), cand.end());
                    return;
                }
            }
            if (!scb->pending_bda_copies.empty()) {
                sm_flush_pending_bda_copies(scb);
                scb->barriers.bda_copy_need_bar = true;
            }
            if (scb->barriers.bda_copy_need_bar || scb->barriers.xfer_for(smrast::icd::kStageCompute)) {
                emit_compute_ready_barrier(scb);
                scb->barriers.bda_copy_need_bar = false;
            }
            bool dispatched = false;
            {
                SmXrayGpuScope _xg_cb(scb, 6, "CopyBufBDA(n=%u b=%llu)", n, (unsigned long long)tot_cpy);
                const uint32_t small_cnt = n - big_cnt;
                auto do_copy_batch = [&](const VkBufferCopy* regs, uint32_t cnt) -> bool {
                    return hopper_bda_copy ? sm_hopper_try_bda_copy_batch(scb, sb->bda_addr, db->bda_addr, regs, cnt)
                                           : sm_try_glsl_bda_copy_batch(scb, sb->bda_addr, db->bda_addr, regs, cnt);
                };
                auto do_copy_one = [&](uint64_t s_va, uint64_t d_va, uint64_t sz) -> bool {
                    return hopper_bda_copy ? sm_hopper_try_bda_copy_buf(scb, s_va, d_va, sz)
                                           : sm_try_glsl_bda_copy_buf(scb, s_va, d_va, sz);
                };
                if (bda_batch_ready && small_cnt >= 2u) {
                    if (big_cnt == 0u) {
                        dispatched = do_copy_batch(r, n);
                    } else {
                        thread_local std::vector<VkBufferCopy> small_r;
                        small_r.clear();
                        small_r.reserve(small_cnt);
                        for (uint32_t k = 0; k < n; ++k) {
                            if (r[k].size <= 65536ULL) small_r.push_back(r[k]);
                        }
                        if (do_copy_batch(small_r.data(), (uint32_t)small_r.size())) {
                            dispatched = true;
                            for (uint32_t k = 0; k < n; ++k) {
                                if (r[k].size > 65536ULL) {
                                    do_copy_one(sb->bda_addr + r[k].srcOffset, db->bda_addr + r[k].dstOffset, r[k].size);
                                }
                            }
                        }
                    }
                } else if (n <= 8u) {
                    dispatched = true;
                    for (uint32_t k = 0; k < n; ++k) {
                        if (!do_copy_one(sb->bda_addr + r[k].srcOffset, db->bda_addr + r[k].dstOffset, r[k].size)) {
                            dispatched = false;
                            break;
                        }
                    }
                }
            }
            if (dispatched) {
                scb->barriers.mark_comp_emulated_xfer();
                scb->comp_state_dirty = true;
                return;
            }
        }
    }
    if (!scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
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
    if (!scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    sm_flush_draw_batch(scb);
    SmXrayGpuScope _xg_df(scb, 6, "CopyImg(n=%u)", n);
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
void sm_dispatch_buf_convert(SmCommandBuffer* scb,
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
    scb->barriers.on_external_barrier(true, false, true, true, false, true, true);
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
    if (!scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    sm_flush_draw_batch(scb);
    SmXrayGpuScope _xg_df(scb, 6, "CopyB2I(n=%u)", n);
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
    if (!scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    sm_flush_draw_batch(scb);
    SmXrayGpuScope _xg_df(scb, 6, "CopyI2B(n=%u)", n);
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
    else if (scb->barriers.comp_for(smrast::icd::kStageCompute)) emit_compute_barrier(scb);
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
