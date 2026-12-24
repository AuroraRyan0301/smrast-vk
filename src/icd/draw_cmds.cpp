// draw_cmds.cpp — Draw/bind/push-descriptor/MDI Vulkan command entrypoints
#include "draw_local.h"

void sm_replay_push_descs(SmDevice* dev, VkCommandBuffer real_cb, VkPipelineLayout layout, uint32_t set, SmPushDescSet& pds) {
    if (!pds.active || pds.writes.empty() || !dev->fn.CmdPushDescriptorSetKHR) return;
    for (size_t i = 0; i < pds.writes.size(); ++i) {
        pds.writes[i].pBufferInfo      = pds.bufs[i].empty() ? nullptr : pds.bufs[i].data();
        pds.writes[i].pImageInfo       = pds.imgs[i].empty() ? nullptr : pds.imgs[i].data();
        pds.writes[i].pTexelBufferView = pds.bvs[i].empty()  ? nullptr : pds.bvs[i].data();
    }
    dev->fn.CmdPushDescriptorSetKHR(real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, set,
                                    (uint32_t)pds.writes.size(), pds.writes.data());
}


static void sm_execute_draw_compute(SmCommandBuffer* scb, uint32_t vert_or_idx_count, uint32_t instance_count,
                                    uint32_t first_vert_or_idx, int32_t vertex_offset, uint32_t first_instance, bool indexed) {
    sm_execute_draw_core(scb, vert_or_idx_count, instance_count, first_vert_or_idx, vertex_offset, first_instance, indexed, nullptr, 0);
}
void sm_execute_mdi_fast(SmCommandBuffer* scb, SmBuffer* sb, VkDeviceSize offset,
                         SmBuffer* ctb, VkDeviceSize countOff, uint32_t drawCount,
                         uint32_t stride, bool indexed) {
    if (scb->deferred_clear_col0) sm_flush_deferred_clear_col0(scb);
    if (drawCount == 0u || !sb) return;
    if (drawCount == 1u) {
        sm_execute_draw_core(scb, 0, 1, 0, 0, 0, indexed, sb, offset, ctb, countOff, 0u);
        return;
    }
    auto* dev = scb->dev;
    static const bool kMdiGpuCompact = (true);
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
        while (base_i < drawCount) {
            uint32_t chunk = std::min<uint32_t>(drawCount - base_i, 2048u);
            // Record 1 template draw through full validation pipeline
            scb->force_new_mdi_bucket = true;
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
                    const uint32_t fine_dop = sm_rflag_depth_op(B.fine_rflags);
                    static const bool kNoEqualKdp1Mdi = (false);
                    const bool eq_disc = (!kNoEqualKdp1Mdi && !B.eff_dwrite && ((B.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && fine_dop == 2u);
                    const bool m5_disc = (B.fs_owner_pipe && B.fs_owner_pipe->fs_mode5_atest_ok && B.eff_dwrite);
                    const bool m4_disc = (dev->has_bda && B.fs_owner_pipe &&
                                          (B.fs_owner_pipe->fs_fused_blend_ok || B.fs_owner_pipe->fs_fused_depth_ok) &&
                                          (!B.eff_stest || (B.dep_img != nullptr && B.dep_img->stencil_buf != VK_NULL_HANDLE)));
                    discard_fip_ok = eq_disc || m5_disc || m4_disc;
                }
                if (B.active && B.draws.size() == 1u && B.slot_id != 0u &&
                    !B.is_blend_peel && discard_fip_ok && !batch_early_stn && !small_dep &&
                    !any_vs_sf && !any_fs_sf &&
                    dev->rast.slot(B.slot_id).tile_count_bda != 0ULL &&
                    dev->rast.slot(B.slot_id).ind_disp_bda != 0ULL) {
                    // Allocate a contiguous vs_ubo ring slice [vslot_base .. vslot_base + chunk - 1]
                    uint32_t vslot_base = sm_ring_alloc_range(dev, dev->rast.draw_ring, chunk);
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
    const uint32_t ubo_copy_sz = (uint32_t)(offsetof(SmVsParamsUBO, vs_pad2) + 2u * sizeof(uint32_t));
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
            if (B.active && B.draws.size() < fi.max_k && scb->rp_pool_draws < 32768u &&
                (!fi.inc_dep || scb->wave_rp_op_dep_draws < SM_MEGA_MAX_DRAWS)) {
                if (fi.vtx_off_dirty) {
                    for (uint32_t b = 0; b < 4u; ++b) {
                        fi.vs_tmp.vtx_offsets[b]    = (uint32_t)scb->vtx_offsets[b];
                        fi.vs_tmp.vtx_offsets_hi[b] = (uint32_t)scb->vtx_offsets[b + 4u];
                    }
                    if (__builtin_expect((fi.pipe->used_vb_mask & 0xFF00u) != 0u, 0)) {
                        for (uint32_t b = 0; b < 8u; ++b) fi.vs_tmp.vtx_offsets_ext[b] = (uint32_t)scb->vtx_offsets[b + 8u];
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
                avail = std::min<uint32_t>(avail, 32768u - scb->rp_pool_draws);
                if (fi.inc_dep) avail = std::min<uint32_t>(avail, SM_MEGA_MAX_DRAWS - scb->wave_rp_op_dep_draws);
                if (avail > 0u) {
                    uint32_t base_slot = sm_ring_alloc_range(dev, dev->rast.draw_ring, avail, false);
                    B.draws.reserve(B.draws.size() + avail);
                    uint8_t* ubo_base = reinterpret_cast<uint8_t*>(dev->rast.vs_ubo_ptr);
                    for (uint32_t k = 0u; k < avail; ++k) {
                        uint32_t di = i + k;
                        uint32_t slot = (base_slot + k) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
                        fi.vs_tmp.draw_id    = di;
                        fi.vs_tmp.vs_pad2[0] = slot;
                        fi.vs_tmp.vs_pad2[1] = 0u;
                        auto* dst_ubo = reinterpret_cast<SmVsParamsUBO*>(ubo_base + (size_t)slot * sizeof(SmVsParamsUBO));
                        memcpy(dst_ubo, &fi.vs_tmp, ubo_copy_sz);
                        if (__builtin_expect((fi.pipe->used_vb_mask & 0xFF00u) != 0u, 0))
                            memcpy(&dst_ubo->vtx_offsets_ext, &fi.vs_tmp.vtx_offsets_ext, 16u * sizeof(uint32_t));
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
    VkPrimitiveTopology topo = ((pipe->dyn_state_mask & (1u << 11u)) && scb->has_dyn_topo) ? scb->dyn_topo : pipe->topology;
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
        const uint32_t prev_delta = scb->split_base_inst_delta;
        for (uint32_t done_i = 0u; done_i < ic; ) {
            uint32_t cur_i = std::min(step_i, ic - done_i);
            // Preserve original gl_BaseInstance (= fi) so gl_InstanceIndex - gl_BaseInstance (DX11/DX12 SV_InstanceID)
            // stays exact across split chunks!
            scb->split_base_inst_delta = prev_delta + done_i;
            sm_execute_draw_compute(scb, count, cur_i, first, voff, fi + done_i, indexed);
            done_i += cur_i;
        }
        scb->split_base_inst_delta = prev_delta;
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

