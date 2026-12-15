// smrast_cmdbuf_sync.cpp — Compute Dispatch, Transfer/Blit/Clear, Barriers, Sync2 & QueueSubmit2
#include "smrast_cmdbuf_internal.h"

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
    static const bool kNoBdaCopyBatch = (getenv("SMRAST_NO_BDA_COPY_BATCH") != nullptr && atoi(getenv("SMRAST_NO_BDA_COPY_BATCH")) != 0);
    const bool bda_batch_ready = (!kNoBdaCopyBatch && scb->dev->hopper.ready && scb->dev->hopper.fn_bda_copy_batch != VK_NULL_HANDLE &&
                                  scb->dev->rast.copy_desc_ptr != nullptr && scb->dev->rast.copy_desc_bda != 0ULL && scb->dev->hopper.use_tma_copy);
    const uint32_t max_bda_n = bda_batch_ready ? 4096u : 8u;
    if (n >= 1u && n <= max_bda_n && r != nullptr &&
        sb && db && sb->bda_addr != 0ULL && db->bda_addr != 0ULL &&
        (sb != db || n == 1u) && scb->dev->hopper.ready && scb->dev->hopper.fn_bda_copy_buf && scb->dev->hopper.use_tma_copy) {
        bool can_bda_cpy = true;
        bool sorted_disjoint = true;
        uint64_t prev_end = 0ULL;
        uint64_t tot_cpy = 0ULL;
        uint32_t big_cnt = 0u;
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
            if (scb->cb_bda_cpy_need_bar || scb->cb_xfer_for_comp) {
                emit_compute_ready_barrier(scb);
                scb->cb_bda_cpy_need_bar = false;
            }
            bool dispatched = false;
            {
                SmXrayGpuScope _xg_cb(scb, 6, "CopyBufBDA(n=%u b=%llu)", n, (unsigned long long)tot_cpy);
                const uint32_t small_cnt = n - big_cnt;
                if (bda_batch_ready && small_cnt >= 2u) {
                    if (big_cnt == 0u) {
                        dispatched = sm_hopper_try_bda_copy_batch(scb, sb->bda_addr, db->bda_addr, r, n);
                    } else {
                        thread_local std::vector<VkBufferCopy> small_r;
                        small_r.clear();
                        small_r.reserve(small_cnt);
                        for (uint32_t k = 0; k < n; ++k) {
                            if (r[k].size <= 65536ULL) small_r.push_back(r[k]);
                        }
                        if (sm_hopper_try_bda_copy_batch(scb, sb->bda_addr, db->bda_addr, small_r.data(), (uint32_t)small_r.size())) {
                            dispatched = true;
                            for (uint32_t k = 0; k < n; ++k) {
                                if (r[k].size > 65536ULL) {
                                    sm_hopper_try_bda_copy_buf(scb, sb->bda_addr + r[k].srcOffset, db->bda_addr + r[k].dstOffset, r[k].size);
                                }
                            }
                        }
                    }
                } else if (n <= 8u) {
                    dispatched = true;
                    for (uint32_t k = 0; k < n; ++k) {
                        if (!sm_hopper_try_bda_copy_buf(scb, sb->bda_addr + r[k].srcOffset, db->bda_addr + r[k].dstOffset, r[k].size)) {
                            dispatched = false;
                            break;
                        }
                    }
                }
            }
            if (dispatched) {
                sm_cb_mark_comp(scb);
                scb->cb_comp_emulated_xfer = true;
                scb->comp_state_dirty = true;
                return;
            }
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

static inline void sm_barrier2_flush_deferred_and_waves(SmCommandBuffer* scb, const VkDependencyInfo* di) {
    constexpr VkAccessFlags2 kAttachOnlyAccess =
        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr VkAccessFlags2 kBufWriteAccess =
        VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
        VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    constexpr VkAccessFlags2 kHostAccess = VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT;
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
                    if (sm_layout_needs_image_sync(b.newLayout) ||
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
                                 ((sa & (kAttachWrite2 | VK_ACCESS_2_MEMORY_WRITE_BIT)) != 0ULL) &&
                                 ((m.srcStageMask & kAttachSrc2) != 0ULL);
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
            const bool dst_att_ok = ((m.dstStageMask & kAttachDst2Strict) != 0ULL) &&
                                    ((m.dstAccessMask & (kAttachOnlyAccess | VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT)) != 0ULL);
            if (scb->ran_bindless_comp && (m.srcStageMask & kCompSrc2) != 0ULL && (m.srcAccessMask & kExtImgWrite2) != 0ULL && dst_att_ok) {
                sm_invalidate_storage_image_attaches(scb->dev);
                scb->ran_bindless_comp = false;
                break;
            }
        }
    }
}

static inline void sm_barrier2_flush_pending_syncs(SmCommandBuffer* scb, const VkDependencyInfo* di,
                                                   uint8_t* synced_in_bar, uint8_t* stn_synced_in_bar) {
    if (scb->pending_syncs.empty()) return;
    constexpr VkAccessFlags2 kAttachOnlyAccess =
        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr VkAccessFlags2 kAttachWrite2 =
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr VkPipelineStageFlags2 kAttachSrc2 =
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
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
        bool need_mb_sync = false;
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

static inline bool sm_barrier2_handle_lin_only(SmCommandBuffer* scb, const VkDependencyInfo* di,
                                               bool lin_has_src_write, bool lin_dst_xfer, bool lin_dst_host) {
    if (lin_dst_host) return false;
    static const bool kNoBar2RarOpt = (sm_config().no_bar2_rar_opt);
    if (!lin_dst_xfer) {
        if (!scb->cb_comp_for_comp && !scb->cb_xfer_img_dirty) return true;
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
                if (!any_conflict) return true;
            }
            if (!kNoBar2RarOpt && !lin_has_src_write) {
                scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr, 0, nullptr, 0, nullptr);
                return true;
            }
            if (scb->cb_comp_for_comp) emit_pure_compute_barrier(scb);
            return true;
        }
        emit_xfer_to_compute_barrier(scb);
        return true;
    }
    if (!scb->cb_comp_for_comp && !scb->cb_comp_for_xfer && !scb->cb_xfer_for_comp && !scb->cb_xfer_for_xfer) return true;
    emit_compute_barrier(scb);
    return true;
}

static inline void sm_barrier2_update_cb_tracking(SmCommandBuffer* scb, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS,
                                                  uint32_t n_mbs, const VkMemoryBarrier* mbs_ptr) {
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
    sm_flush_layered_stack(scb);
    if (scb->in_dyn_rendering) sm_sync_dyn_local_read(scb);
    sm_barrier2_flush_deferred_and_waves(scb, di);
    if (scb->rp_buckets_deferred && scb->pending_syncs.empty() &&
        di->bufferMemoryBarrierCount == 0u && !sm_cb_xfer_any(scb) && !scb->cb_comp_for_comp) {
        return; // Zero GPU commands emitted since last barrier & deferred RP still open!
    }
    if (scb->in_render_pass) sm_sync_subpass_inputs(scb);
    // Zero-heap-allocation stack arrays for <=16 barriers (99.9% of DX12 Bar2 calls!)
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
    sm_barrier2_flush_pending_syncs(scb, di, synced_in_bar, stn_synced_in_bar);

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
            if ((bm.dstAccessMask & kAnyWriteAccess2) == 0ULL) continue;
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
            if ((b.dstAccessMask & kAnyWriteAccess2) == 0ULL) continue;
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
                 sa, da, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                 sb->real_buf, b.offset, b.size});
    }
    bool need_lin_mb = false, lin_has_src_write = false;
    bool lin_dst_xfer = false, lin_dst_all_cmd = false, lin_dst_host = false;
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
                push_ib({VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, sa, da,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, si->real_img,
                         {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}});
                si->real_layout_inited = true;
                did_init = true;
            }
            if (si->stencil_linear_aliased && si->real_stencil_img && !si->stencil_layout_inited) {
                srcS |= sanitize_stage2_to_stage1(b.srcStageMask);
                dstS |= sanitize_stage2_to_stage1(b.dstStageMask);
                ensure_stage_covers_access(srcS, sa);
                ensure_stage_covers_access(dstS, da);
                push_ib({VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, sa, da,
                         VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, si->real_stencil_img,
                         {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}});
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
            if ((b.dstAccessMask & kAnyWriteAccess2) == 0ULL) continue;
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
        VkImageMemoryBarrier imb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, sa, da, oldL, newL,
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
        if (n_mbs == 0u && n_bbs == 0u && n_ibs == 0u && !has_war_exec &&
            sm_barrier2_handle_lin_only(scb, di, lin_has_src_write, lin_dst_xfer, lin_dst_host)) {
            return;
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
    if (n_bbs == 0u && !(dstS & VK_PIPELINE_STAGE_HOST_BIT)) {
        bool ib_src_xfer = false, ib_dst_xfer = false;
        for (uint32_t i = 0; i < n_ibs; ++i) {
            if (ibs_ptr[i].oldLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ||
                ibs_ptr[i].oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) ib_src_xfer = true;
            if (ibs_ptr[i].newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ||
                ibs_ptr[i].newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) ib_dst_xfer = true;
        }
        if (n_ibs == 0u && dstS == VK_PIPELINE_STAGE_TRANSFER_BIT &&
            (srcS == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT ||
             (srcS == (VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT) && !scb->cb_xfer_for_xfer))) {
            scb->cb_deferred_bar_dst |= VK_PIPELINE_STAGE_TRANSFER_BIT;
            scb->cb_bda_cpy_need_bar = true;
            return;
        }
        const VkPipelineStageFlags defer_bits = dstS & (VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT);
        const bool can_defer_v28 =
            ((srcS & ~(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT)) == 0u && srcS != 0u);
        if (can_defer_v28 && !ib_dst_xfer &&
            (dstS & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) != 0u && defer_bits != 0u &&
            (dstS & ~(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT)) == 0u) {
            bool all_mb_keep_comp = true;
            constexpr VkAccessFlags kNonCompDst = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
            for (uint32_t i = 0; i < n_mbs; ++i)
                if (mbs_ptr[i].dstAccessMask != 0u && (mbs_ptr[i].dstAccessMask & ~kNonCompDst) == 0u) { all_mb_keep_comp = false; break; }
            for (uint32_t i = 0; i < n_ibs && all_mb_keep_comp; ++i)
                if (ibs_ptr[i].dstAccessMask != 0u && (ibs_ptr[i].dstAccessMask & ~kNonCompDst) == 0u) { all_mb_keep_comp = false; break; }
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
    sm_barrier2_update_cb_tracking(scb, srcS, dstS, n_mbs, mbs_ptr);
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
                const bool widen_xfer = (q->dev->hopper.ready && q->dev->hopper.fn_bda_copy_buf != VK_NULL_HANDLE && q->dev->hopper.use_tma_copy);
                constexpr VkPipelineStageFlags2 kXfer2 = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                for (auto& ws : wsems[i]) { ws.stageMask = sanitize_stage_mask2(ws.stageMask); if (widen_xfer && (ws.stageMask & kXfer2)) ws.stageMask |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT; }
                mod[i].pWaitSemaphoreInfos = wsems[i].data();
            }
            if (submits[i].commandBufferInfoCount > 0 && submits[i].pCommandBufferInfos) {
                cbs[i].assign(submits[i].pCommandBufferInfos, submits[i].pCommandBufferInfos + submits[i].commandBufferInfoCount);
                for (auto& cb : cbs[i]) cb.commandBuffer = reinterpret_cast<SmCommandBuffer*>(cb.commandBuffer)->real_cb;
                mod[i].pCommandBufferInfos = cbs[i].data();
            }
            if (submits[i].signalSemaphoreInfoCount > 0 && submits[i].pSignalSemaphoreInfos) {
                ssems[i].assign(submits[i].pSignalSemaphoreInfos, submits[i].pSignalSemaphoreInfos + submits[i].signalSemaphoreInfoCount);
                const bool widen_xfer_s = (q->dev->hopper.ready && q->dev->hopper.fn_bda_copy_buf != VK_NULL_HANDLE && q->dev->hopper.use_tma_copy);
                constexpr VkPipelineStageFlags2 kXfer2S = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                for (auto& ss : ssems[i]) { ss.stageMask = sanitize_stage_mask2(ss.stageMask); if (widen_xfer_s && (ss.stageMask & kXfer2S)) ss.stageMask |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT; }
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
        if (r == VK_ERROR_DEVICE_LOST) { q->dev->device_lost.store(true, std::memory_order_release); sm_dump_device_fault(q->dev, q, "QueueSubmit2", r); }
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
    sm_flush_layered_stack(scb);
    if (scb->in_dyn_rendering) sm_sync_dyn_local_read(scb);
    constexpr VkAccessFlags kAttachOnlyA =
        VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    constexpr VkAccessFlags kBufWriteA =
        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    constexpr VkAccessFlags kHostA = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT;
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
                    if (sm_layout_needs_image_sync(ibs[i].newLayout) ||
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
                                 ((mbs[i].srcAccessMask & (kAttachWrite1 | VK_ACCESS_MEMORY_WRITE_BIT)) != 0u) &&
                                 ((srcS & kAttachSrc1) != 0u);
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
            bool need_mb_sync = false;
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

