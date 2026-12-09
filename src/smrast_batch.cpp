// smrast_batch.cpp — Wave scheduler, Bindless material packing & Draw/Nanite/Light batch flush
#include "smrast_icd_internal.h"

bool sm_pack_bindless_mat_entry(SmDevice* dev, SmCommandBuffer* scb, const SmPipeline* pipe, SmBindlessMatEntry& out) {
    const bool has_fs_bl = (pipe && pipe->fs_bindless_ok && !pipe->fs_bindless_slots.empty());
    const bool has_vs_bl = (pipe && pipe->vs_bindless_ok && !pipe->vs_bindless_slots.empty());
    const bool copy_full_mat = (pipe && pipe->vs_bindless_ok);
    if (!has_fs_bl && !has_vs_bl) {
        memset(&out, 0, sizeof(SmBindlessMatEntry));
        uint32_t dlo = (uint32_t)(dev->rast.dummy_buf_bda & 0xFFFFFFFFULL);
        uint32_t dhi = (uint32_t)(dev->rast.dummy_buf_bda >> 32u);
        for (uint32_t k = 0; k < SM_BINDLESS_MAX_UBOS; ++k) {
            out.ubo_lo[k] = dlo; out.ubo_hi[k] = dhi;
            out.vs_ubo_lo[k] = dlo; out.vs_ubo_hi[k] = dhi;
        }
        return true;
    }

    // Opt 25.2/26.3: Lock-free per-CB 512-entry 8-Set + Push-Descriptor Dynamic-Offset-Aware Bindless Material Cache
    // (covers sets 0..7 including vkCmdPushDescriptorSetKHR, survives unrelated w16 updates & frame boundaries!)
    uint32_t bl_smask = pipe->all_bindless_set_mask;
    bool can_mru = ((bl_smask & ~0xFFu) == 0u);
    uint64_t cur_dgen = dev->ds_destroy_gen.load(std::memory_order_acquire);
    const uint32_t eff_smask = scb->gfx_set_mask & bl_smask;
    uint32_t eff_pmask = 0u;
    if (can_mru) {
        for (uint32_t s = 0; s < 8u; ++s) {
            if ((bl_smask & (1u << s)) && !(eff_smask & (1u << s)) && scb->gfx_push_descs[s].active) {
                eff_pmask |= (1u << s);
            }
        }
    }
    uint32_t mc_idx = 0u;
    if (can_mru) {
        if (!scb->mat_cache) {
            scb->mat_cache.reset(new SmCommandBuffer::SmMatCacheEntry[SmCommandBuffer::MAT_CACHE_SIZE]);
        }
        // Opt 28.3: Hash ONLY (pipe, eff_smask, gfx_sets[], eff_pmask) — excluding gfx_push_gen[] so
        // push-descriptor updates hit the cached non-push base entry and patch push slots 100% LOCK-FREE!
        uint64_t mh = (uint64_t)(uintptr_t)pipe ^ ((uint64_t)(eff_smask | (eff_pmask << 8u)) * 0x9e3779b97f4a7c15ULL);
        for (uint32_t s = 0; s < 8u; ++s) {
            if (eff_smask & (1u << s)) {
                mh ^= (uint64_t)(uintptr_t)scb->gfx_sets[s];
                mh *= 0x100000001b3ULL;
            }
        }
        mc_idx = (uint32_t)((mh ^ (mh >> 16) ^ (mh >> 32)) & (SmCommandBuffer::MAT_CACHE_SIZE - 1u));
        auto& ce = scb->mat_cache[mc_idx];
        if (ce.ok && ce.destroy_gen == cur_dgen && ce.pipe == pipe && ce.set_mask == eff_smask &&
            ce.push_mask == eff_pmask && (!copy_full_mat || ce.has_vs_bl)) {
            bool hit = true;
            bool push_dirty = false;
            for (uint32_t s = 0; s < 8u; ++s) {
                if (eff_smask & (1u << s)) {
                    if (ce.sets[s] != scb->gfx_sets[s] || !ce.set_metas[s] ||
                        ce.set_metas[s]->res_gen.load(std::memory_order_acquire) != ce.set_gens[s]) {
                        hit = false; break;
                    }
                } else if (eff_pmask & (1u << s)) {
                    if (ce.push_gens[s] != scb->gfx_push_gen[s]) push_dirty = true;
                }
            }
            if (hit) {
                memcpy(&out, &ce.base_entry, copy_full_mat ? sizeof(SmBindlessMatEntry) : offsetof(SmBindlessMatEntry, vs_ubo_lo));
                bool push_ok = true;
                if (push_dirty) {
                    const uint32_t dlo_p = (uint32_t)(dev->rast.dummy_buf_bda & 0xFFFFFFFFULL);
                    const uint32_t dhi_p = (uint32_t)(dev->rast.dummy_buf_bda >> 32u);
                    auto find_push_rec = [&](uint32_t set, uint32_t binding) -> const SmDsResourceRec* {
                        const auto& pd = scb->gfx_push_descs[set];
                        for (size_t k = 0; k < pd.writes.size() && k < pd.recs.size(); ++k) {
                            if (pd.writes[k].dstBinding == binding && pd.writes[k].dstArrayElement == 0u) return &pd.recs[k];
                        }
                        return nullptr;
                    };
                    if (has_fs_bl) {
                        for (const auto& sl : pipe->fs_bindless_slots) {
                            if (sl.set >= 8u || !(eff_pmask & (1u << sl.set))) continue;
                            const SmDsResourceRec* rec = find_push_rec(sl.set, sl.binding);
                            if (sl.kind == SM_BL_UBO_BDA && sl.slot_idx < SM_BINDLESS_MAX_UBOS) {
                                if (!rec) {
                                    if (sl.min_bytes > 65536u) { push_ok = false; break; }
                                    out.ubo_lo[sl.slot_idx] = dlo_p; out.ubo_hi[sl.slot_idx] = dhi_p; out.ubo_cnt[sl.slot_idx] = 0u;
                                } else {
                                    if (rec->real_buf != VK_NULL_HANDLE && rec->bda_addr == 0) { push_ok = false; break; }
                                    uint64_t off = rec->base_off;
                                    uint64_t avail = (rec->bda_addr != 0 && off < rec->buf_size) ? (rec->buf_size - off) : 0ULL;
                                    if (rec->range != VK_WHOLE_SIZE && rec->range < avail) avail = rec->range;
                                    uint64_t min_req = (sl.min_bytes > 0u) ? (uint64_t)sl.min_bytes : 16ULL;
                                    bool valid_buf = (rec->bda_addr != 0 && avail >= min_req);
                                    if (!valid_buf && ((sl.min_bytes > 0u && rec->bda_addr != 0) || sl.min_bytes > 65536u)) { push_ok = false; break; }
                                    uint64_t addr = valid_buf ? (rec->bda_addr + off) : dev->rast.dummy_buf_bda;
                                    uint32_t cnt16 = valid_buf ? (uint32_t)std::min<uint64_t>(avail >> 4u, 0x3FFFFFFFu) : 0u;
                                    out.ubo_lo[sl.slot_idx]  = (uint32_t)(addr & 0xFFFFFFFFULL);
                                    out.ubo_hi[sl.slot_idx]  = (uint32_t)(addr >> 32u);
                                    out.ubo_cnt[sl.slot_idx] = cnt16;
                                }
                            } else if (sl.kind == SM_BL_SSBO_BDA && sl.slot_idx < SM_BINDLESS_MAX_UBOS) {
                                if (!rec || rec->real_buf == VK_NULL_HANDLE || rec->bda_addr == 0 ||
                                    sl.dyn_slot != 0xFFFFFFFFu || rec->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
                                    push_ok = false; break;
                                }
                                uint64_t off = rec->base_off;
                                uint64_t avail = (off < rec->buf_size) ? (rec->buf_size - off) : 0ULL;
                                if (rec->range != VK_WHOLE_SIZE && rec->range < avail) avail = rec->range;
                                uint64_t min_req = std::max<uint64_t>(4ULL, (uint64_t)sl.min_bytes);
                                if (avail < min_req) { push_ok = false; break; }
                                uint64_t addr = rec->bda_addr + off;
                                out.ubo_lo[sl.slot_idx]  = (uint32_t)(addr & 0xFFFFFFFFULL);
                                out.ubo_hi[sl.slot_idx]  = (uint32_t)(addr >> 32u);
                                out.ubo_cnt[sl.slot_idx] = (uint32_t)std::min<uint64_t>(avail >> 2u, 0x3FFFFFFFu);
                            } else if (sl.slot_idx < SM_BINDLESS_MAX_RES) {
                                if (!rec) {
                                    if (sl.kind == SM_BL_SAMPLER) { push_ok = false; break; }
                                    out.res_idx[sl.slot_idx] = 0u;
                                } else if (sl.kind == SM_BL_COMBINED_2D) {
                                    if (rec->real_view != VK_NULL_HANDLE && rec->bl_tex_idx == 0u) { push_ok = false; break; }
                                    out.res_idx[sl.slot_idx] = rec->bl_tex_idx;
                                } else if (sl.kind == SM_BL_IMG_2D) {
                                    if (rec->real_view != VK_NULL_HANDLE && rec->bl_img_idx == 0u) { push_ok = false; break; }
                                    out.res_idx[sl.slot_idx] = rec->bl_img_idx;
                                } else if (sl.kind == SM_BL_IMG_3D) {
                                    if (rec->real_view != VK_NULL_HANDLE && rec->bl_img3d_idx == 0u) { push_ok = false; break; }
                                    out.res_idx[sl.slot_idx] = rec->bl_img3d_idx;
                                } else if (sl.kind == SM_BL_IMG_CUBE) {
                                    if (rec->real_view != VK_NULL_HANDLE && rec->bl_cube_idx == 0u) { push_ok = false; break; }
                                    out.res_idx[sl.slot_idx] = rec->bl_cube_idx;
                                } else if (sl.kind == SM_BL_IMG_CUBEARR) {
                                    if (rec->real_view != VK_NULL_HANDLE && rec->bl_cubearr_idx == 0u) { push_ok = false; break; }
                                    out.res_idx[sl.slot_idx] = rec->bl_cubearr_idx;
                                } else if (sl.kind == SM_BL_UIMG_3D) {
                                    if (rec->real_view != VK_NULL_HANDLE && rec->bl_uimg3d_idx == 0u) { push_ok = false; break; }
                                    out.res_idx[sl.slot_idx] = rec->bl_uimg3d_idx;
                                } else if (sl.kind == SM_BL_UIMG_2D) {
                                    if (rec->real_view != VK_NULL_HANDLE && rec->bl_uimg2d_idx == 0u) { push_ok = false; break; }
                                    out.res_idx[sl.slot_idx] = rec->bl_uimg2d_idx;
                                } else if (sl.kind == SM_BL_IMG_2DARR) {
                                    if (rec->real_view != VK_NULL_HANDLE && rec->bl_img2darr_idx == 0u) { push_ok = false; break; }
                                    out.res_idx[sl.slot_idx] = rec->bl_img2darr_idx;
                                } else if (sl.kind == SM_BL_SAMPLER) {
                                    if (rec->bl_samp_idx == 0u) { push_ok = false; break; }
                                    out.res_idx[sl.slot_idx] = rec->bl_samp_idx;
                                } else if (sl.kind == SM_BL_TBUF_F || sl.kind == SM_BL_TBUF_U || sl.kind == SM_BL_TBUF_I) {
                                    uint8_t exp_k = (sl.kind == SM_BL_TBUF_U) ? 1u : ((sl.kind == SM_BL_TBUF_I) ? 2u : 0u);
                                    if (rec->real_bview != VK_NULL_HANDLE && (rec->bl_tbuf_kind != exp_k || rec->bl_tbuf_idx == 0u)) { push_ok = false; break; }
                                    out.res_idx[sl.slot_idx] = (rec->real_bview != VK_NULL_HANDLE) ? rec->bl_tbuf_idx : 0u;
                                } else {
                                    push_ok = false; break;
                                }
                            } else {
                                push_ok = false; break;
                            }
                        }
                    }
                    if (push_ok && has_vs_bl) {
                        for (const auto& sl : pipe->vs_bindless_slots) {
                            if (sl.set >= 8u || !(eff_pmask & (1u << sl.set)) || sl.slot_idx >= SM_BINDLESS_MAX_UBOS) continue;
                            const SmDsResourceRec* rec = find_push_rec(sl.set, sl.binding);
                            if (sl.kind == SM_BL_UBO_BDA) {
                                if (!rec) {
                                    out.vs_ubo_lo[sl.slot_idx] = dlo_p; out.vs_ubo_hi[sl.slot_idx] = dhi_p;
                                    out.vs_ubo_cnt[sl.slot_idx] &= 0xFFFF0000u;
                                } else {
                                    if (rec->real_buf != VK_NULL_HANDLE && rec->bda_addr == 0) { push_ok = false; break; }
                                    uint64_t off = rec->base_off;
                                    uint64_t avail = (rec->bda_addr != 0 && off < rec->buf_size) ? (rec->buf_size - off) : 0ULL;
                                    if (rec->range != VK_WHOLE_SIZE && rec->range < avail) avail = rec->range;
                                    uint64_t min_req = (sl.min_bytes > 0u) ? (uint64_t)sl.min_bytes : 16ULL;
                                    bool valid_buf = (rec->bda_addr != 0 && avail >= min_req);
                                    if (!valid_buf && ((sl.min_bytes > 0u && rec->bda_addr != 0) || sl.min_bytes > 65536u)) { push_ok = false; break; }
                                    uint64_t addr = valid_buf ? (rec->bda_addr + off) : dev->rast.dummy_buf_bda;
                                    uint32_t cnt16 = valid_buf ? (uint32_t)std::min<uint64_t>(avail >> 4u, 0xFFFFu) : 0u;
                                    out.vs_ubo_lo[sl.slot_idx]  = (uint32_t)(addr & 0xFFFFFFFFULL);
                                    out.vs_ubo_hi[sl.slot_idx]  = (uint32_t)(addr >> 32u);
                                    out.vs_ubo_cnt[sl.slot_idx] = (out.vs_ubo_cnt[sl.slot_idx] & 0xFFFF0000u) | cnt16;
                                }
                            } else if (sl.kind == SM_BL_TBUF_F || sl.kind == SM_BL_TBUF_U || sl.kind == SM_BL_TBUF_I) {
                                uint8_t exp_k = (sl.kind == SM_BL_TBUF_U) ? 1u : ((sl.kind == SM_BL_TBUF_I) ? 2u : 0u);
                                uint32_t tidx = 0u;
                                if (rec && rec->real_bview != VK_NULL_HANDLE) {
                                    if (rec->bl_tbuf_kind != exp_k || rec->bl_tbuf_idx == 0u || rec->bl_tbuf_idx > 65535u) { push_ok = false; break; }
                                    tidx = rec->bl_tbuf_idx & 0xFFFFu;
                                }
                                out.vs_ubo_cnt[sl.slot_idx] = (out.vs_ubo_cnt[sl.slot_idx] & 0x0000FFFFu) | (tidx << 16u);
                            }
                        }
                    }
                    if (push_ok) {
                        for (uint32_t s = 0; s < 8u; ++s)
                            if (eff_pmask & (1u << s)) ce.push_gens[s] = scb->gfx_push_gen[s];
                        memcpy(&ce.base_entry, &out, copy_full_mat ? sizeof(SmBindlessMatEntry) : offsetof(SmBindlessMatEntry, vs_ubo_lo));
                    }
                }
                if (push_ok) {
                    bool dyn_ok = true;
                    for (uint32_t di = 0; di < ce.dyn_count; ++di) {
                        const auto& d = ce.dyn[di];
                        uint64_t off = d.base_off;
                        if (d.bda_addr != 0 && (scb->gfx_set_mask & (1u << d.set)) && d.dyn_slot < scb->gfx_dyn_counts[d.set]) {
                            off += scb->gfx_dyn_offs[d.set][d.dyn_slot];
                        }
                        uint64_t avail = (d.bda_addr != 0 && off < d.buf_size) ? (d.buf_size - off) : 0ULL;
                        if (d.range != VK_WHOLE_SIZE && d.range < avail) avail = d.range;
                        uint64_t min_req = (d.min_bytes > 0u) ? (uint64_t)d.min_bytes : 16ULL;
                        bool valid_buf = (d.bda_addr != 0 && avail >= min_req);
                        if (!valid_buf && ((d.min_bytes > 0u && d.bda_addr != 0) || d.min_bytes > 65536u)) { dyn_ok = false; break; }
                        uint64_t addr  = valid_buf ? (d.bda_addr + off) : dev->rast.dummy_buf_bda;
                        if (!d.is_vs) {
                            uint32_t cnt16 = valid_buf ? (uint32_t)std::min<uint64_t>(avail >> 4u, 0x3FFFFFFFu) : 0u;
                            out.ubo_lo[d.slot_idx]  = (uint32_t)(addr & 0xFFFFFFFFULL);
                            out.ubo_hi[d.slot_idx]  = (uint32_t)(addr >> 32u);
                            out.ubo_cnt[d.slot_idx] = cnt16;
                        } else {
                            uint32_t cnt16 = valid_buf ? (uint32_t)std::min<uint64_t>(avail >> 4u, 0xFFFFu) : 0u;
                            out.vs_ubo_lo[d.slot_idx]  = (uint32_t)(addr & 0xFFFFFFFFULL);
                            out.vs_ubo_hi[d.slot_idx]  = (uint32_t)(addr >> 32u);
                            out.vs_ubo_cnt[d.slot_idx] = (out.vs_ubo_cnt[d.slot_idx] & 0xFFFF0000u) | cnt16;
                        }
                    }
                    if (dyn_ok) {
                        if (g_sm_cpu_prof_env) g_sm_cpu_prof.mat_hit_n.fetch_add(1, std::memory_order_relaxed);
                        return true;
                    }
                }
            }
        }
    }

    if (g_sm_cpu_prof_env) {
        if (can_mru) g_sm_cpu_prof.mat_miss_n.fetch_add(1, std::memory_order_relaxed);
        else         g_sm_cpu_prof.mat_nomru_n.fetch_add(1, std::memory_order_relaxed);
    }
    memset(&out, 0, copy_full_mat ? sizeof(SmBindlessMatEntry) : offsetof(SmBindlessMatEntry, vs_ubo_lo));
    uint32_t dlo = (uint32_t)(dev->rast.dummy_buf_bda & 0xFFFFFFFFULL);
    uint32_t dhi = (uint32_t)(dev->rast.dummy_buf_bda >> 32u);
    for (uint32_t k = 0; k < SM_BINDLESS_MAX_UBOS; ++k) {
        out.ubo_lo[k] = dlo; out.ubo_hi[k] = dhi;
        if (copy_full_mat) { out.vs_ubo_lo[k] = dlo; out.vs_ubo_hi[k] = dhi; }
    }

    bool need_lock = false;
    if (has_fs_bl) {
        for (const auto& sl : pipe->fs_bindless_slots) {
            if (sl.set < 16u && (scb->gfx_set_mask & (1u << sl.set))) { need_lock = true; break; }
        }
    }
    if (!need_lock && has_vs_bl) {
        for (const auto& sl : pipe->vs_bindless_slots) {
            if (sl.set < 16u && (scb->gfx_set_mask & (1u << sl.set))) { need_lock = true; break; }
        }
    }
    std::unique_lock<std::mutex> lk(dev->mtx, std::defer_lock);
    SmDevice::SmDsMeta* set_metas[16] = {};
    if (need_lock) {
        lk.lock();
        uint32_t sm = scb->gfx_set_mask & bl_smask;
        while (sm) {
            uint32_t s = (uint32_t)__builtin_ctz(sm);
            sm &= (sm - 1u);
            if (s < 16u && scb->gfx_sets[s] != VK_NULL_HANDLE) {
                set_metas[s] = sm_find_ds_meta_locked(dev, scb->gfx_sets[s]);
            }
        }
    }

    auto find_res_rec = [&](uint32_t set, uint32_t binding) -> const SmDsResourceRec* {
        if (set >= 16u) return nullptr;
        if (scb->gfx_set_mask & (1u << set)) {
            const auto* dm = set_metas[set];
            if (dm) {
                for (const auto& e : dm->res) {
                    if (e.binding == binding) {
                        return sm_res_rec_alive_locked(dev, e.rec) ? &e.rec : nullptr;
                    }
                }
            }
        } else if (scb->gfx_push_descs[set].active) {
            const auto& pd = scb->gfx_push_descs[set];
            for (size_t k = 0; k < pd.writes.size() && k < pd.recs.size(); ++k) {
                if (pd.writes[k].dstBinding == binding && pd.writes[k].dstArrayElement == 0u) return &pd.recs[k];
            }
        }
        return nullptr;
    };

    SmCommandBuffer::SmMatCacheDynSlot dyn_slots[16];
    uint32_t dyn_n = 0u;
    bool cache_ok_entry = can_mru;

    auto find_immut_samp = [&](uint32_t set, uint32_t binding) -> VkSampler {
        if (!pipe->layout || set >= pipe->layout->app_dsl_immut_samps.size()) return VK_NULL_HANDLE;
        for (const auto& is : pipe->layout->app_dsl_immut_samps[set]) {
            if (is.binding == binding) return is.samp;
        }
        return VK_NULL_HANDLE;
    };

    bool ok = true;
    if (has_fs_bl) {
        for (const auto& sl : pipe->fs_bindless_slots) {
            const SmDsResourceRec* rec = find_res_rec(sl.set, sl.binding);
            if (!rec) {
                if (sl.kind == SM_BL_SSBO_BDA) { ok = false; break; }
                if (sl.kind == SM_BL_SAMPLER && sl.slot_idx < SM_BINDLESS_MAX_RES) {
                    VkSampler isamp = find_immut_samp(sl.set, sl.binding);
                    if (isamp != VK_NULL_HANDLE) {
                        if (!lk.owns_lock()) lk.lock();
                        uint32_t sidx = sm_bindless_reg_samp_locked(dev, isamp);
                        if (sidx == 0u) { ok = false; break; }
                        out.res_idx[sl.slot_idx] = sidx;
                    }
                }
                continue;
            }
            if (sl.kind == SM_BL_COMBINED_2D && sl.slot_idx < SM_BINDLESS_MAX_RES) {
                uint32_t tidx = rec->bl_tex_idx;
                if (tidx == 0u && rec->real_view != VK_NULL_HANDLE && rec->real_samp == VK_NULL_HANDLE) {
                    VkSampler isamp = find_immut_samp(sl.set, sl.binding);
                    if (isamp != VK_NULL_HANDLE) {
                        if (!lk.owns_lock()) lk.lock();
                        tidx = sm_bindless_reg_tex_locked(dev, rec->real_view, isamp, rec->layout);
                    }
                }
                if (rec->real_view != VK_NULL_HANDLE && tidx == 0u) { ok = false; break; }
                out.res_idx[sl.slot_idx] = tidx;
            } else if (sl.kind == SM_BL_IMG_2D && sl.slot_idx < SM_BINDLESS_MAX_RES) {
                if (rec->real_view != VK_NULL_HANDLE && rec->bl_img_idx == 0u) { ok = false; break; }
                out.res_idx[sl.slot_idx] = rec->bl_img_idx;
            } else if (sl.kind == SM_BL_IMG_3D && sl.slot_idx < SM_BINDLESS_MAX_RES) {
                if (rec->real_view != VK_NULL_HANDLE && rec->bl_img3d_idx == 0u) { ok = false; break; }
                out.res_idx[sl.slot_idx] = rec->bl_img3d_idx;
            } else if (sl.kind == SM_BL_IMG_CUBE && sl.slot_idx < SM_BINDLESS_MAX_RES) {
                if (rec->real_view != VK_NULL_HANDLE && rec->bl_cube_idx == 0u) { ok = false; break; }
                out.res_idx[sl.slot_idx] = rec->bl_cube_idx;
            } else if (sl.kind == SM_BL_IMG_CUBEARR && sl.slot_idx < SM_BINDLESS_MAX_RES) {
                if (rec->real_view != VK_NULL_HANDLE && rec->bl_cubearr_idx == 0u) { ok = false; break; }
                out.res_idx[sl.slot_idx] = rec->bl_cubearr_idx;
            } else if (sl.kind == SM_BL_UIMG_3D && sl.slot_idx < SM_BINDLESS_MAX_RES) {
                if (rec->real_view != VK_NULL_HANDLE && rec->bl_uimg3d_idx == 0u) { ok = false; break; }
                out.res_idx[sl.slot_idx] = rec->bl_uimg3d_idx;
            } else if (sl.kind == SM_BL_UIMG_2D && sl.slot_idx < SM_BINDLESS_MAX_RES) {
                if (rec->real_view != VK_NULL_HANDLE && rec->bl_uimg2d_idx == 0u) { ok = false; break; }
                out.res_idx[sl.slot_idx] = rec->bl_uimg2d_idx;
            } else if (sl.kind == SM_BL_IMG_2DARR && sl.slot_idx < SM_BINDLESS_MAX_RES) {
                if (rec->real_view != VK_NULL_HANDLE && rec->bl_img2darr_idx == 0u) { ok = false; break; }
                out.res_idx[sl.slot_idx] = rec->bl_img2darr_idx;
            } else if (sl.kind == SM_BL_SAMPLER && sl.slot_idx < SM_BINDLESS_MAX_RES) {
                uint32_t sidx = rec->bl_samp_idx;
                VkSampler isamp = VK_NULL_HANDLE;
                if (sidx == 0u) {
                    isamp = find_immut_samp(sl.set, sl.binding);
                    if (isamp != VK_NULL_HANDLE) {
                        if (!lk.owns_lock()) lk.lock();
                        sidx = sm_bindless_reg_samp_locked(dev, isamp);
                    }
                }
                if ((rec->real_samp != VK_NULL_HANDLE || isamp != VK_NULL_HANDLE) && sidx == 0u) { ok = false; break; }
                out.res_idx[sl.slot_idx] = sidx;
            } else if ((sl.kind == SM_BL_TBUF_F || sl.kind == SM_BL_TBUF_U || sl.kind == SM_BL_TBUF_I) && sl.slot_idx < SM_BINDLESS_MAX_RES) {
                uint8_t exp_k = (sl.kind == SM_BL_TBUF_U) ? 1u : ((sl.kind == SM_BL_TBUF_I) ? 2u : 0u);
                uint32_t tidx = 0u;
                if (rec->real_bview != VK_NULL_HANDLE) {
                    if (rec->bl_tbuf_kind == exp_k && rec->bl_tbuf_idx != 0u) {
                        tidx = rec->bl_tbuf_idx;
                    } else {
                        // Cross-type texel buffer view (e.g. D3D11/DXVK untyped R32_SFLOAT read via usamplerBuffer + uintBitsToFloat):
                        // lazily register into binding (7 + exp_k) so bindless matches direct descriptor semantics!
                        if (!lk.owns_lock()) lk.lock();
                        tidx = sm_bindless_reg_tbuf_kind_locked(dev, rec->real_bview, exp_k);
                    }
                    if (tidx == 0u) { ok = false; break; }
                }
                out.res_idx[sl.slot_idx] = tidx;
            } else if (sl.kind == SM_BL_UBO_BDA && sl.slot_idx < SM_BINDLESS_MAX_UBOS) {
                if (rec->real_buf != VK_NULL_HANDLE && rec->bda_addr == 0) { ok = false; break; }
                uint64_t off = rec->base_off;
                if (sl.dyn_slot != 0xFFFFFFFFu) {
                    if (dyn_n < 16u && sl.dyn_slot < 256u) {
                        dyn_slots[dyn_n++] = {rec->bda_addr, rec->base_off, rec->buf_size, rec->range,
                                              sl.min_bytes, (uint8_t)sl.set, (uint8_t)sl.dyn_slot, (uint8_t)sl.slot_idx, 0u};
                    } else {
                        cache_ok_entry = false;
                    }
                    if (rec->bda_addr != 0 && (scb->gfx_set_mask & (1u << sl.set)) && sl.dyn_slot < scb->gfx_dyn_counts[sl.set]) {
                        off += scb->gfx_dyn_offs[sl.set][sl.dyn_slot];
                    }
                }
                uint64_t avail = (rec->bda_addr != 0 && off < rec->buf_size) ? (rec->buf_size - off) : 0ULL;
                if (rec->range != VK_WHOLE_SIZE && rec->range < avail) avail = rec->range;
                uint64_t min_req = (sl.min_bytes > 0u) ? (uint64_t)sl.min_bytes : 16ULL;
                bool valid_buf = (rec->bda_addr != 0 && avail >= min_req);
                if (!valid_buf && ((sl.min_bytes > 0u && rec->bda_addr != 0) || sl.min_bytes > 65536u)) { ok = false; break; }
                uint64_t addr  = valid_buf ? (rec->bda_addr + off) : dev->rast.dummy_buf_bda;
                uint32_t cnt16 = valid_buf ? (uint32_t)std::min<uint64_t>(avail >> 4u, 0x3FFFFFFFu) : 0u;
                out.ubo_lo[sl.slot_idx]  = (uint32_t)(addr & 0xFFFFFFFFULL);
                out.ubo_hi[sl.slot_idx]  = (uint32_t)(addr >> 32u);
                out.ubo_cnt[sl.slot_idx] = cnt16;
            } else if (sl.kind == SM_BL_SSBO_BDA && sl.slot_idx < SM_BINDLESS_MAX_UBOS) {
                if (rec->real_buf == VK_NULL_HANDLE || rec->bda_addr == 0) { ok = false; break; }
                if (rec->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC && sl.dyn_slot == 0xFFFFFFFFu) { ok = false; break; }
                uint64_t off = rec->base_off;
                if (sl.dyn_slot != 0xFFFFFFFFu) {
                    cache_ok_entry = false;
                    if ((scb->gfx_set_mask & (1u << sl.set)) && sl.dyn_slot < scb->gfx_dyn_counts[sl.set]) {
                        off += scb->gfx_dyn_offs[sl.set][sl.dyn_slot];
                    }
                }
                uint64_t avail = (off < rec->buf_size) ? (rec->buf_size - off) : 0ULL;
                if (rec->range != VK_WHOLE_SIZE && rec->range < avail) avail = rec->range;
                uint64_t min_req = std::max<uint64_t>(4ULL, (uint64_t)sl.min_bytes);
                if (avail < min_req) { ok = false; break; }
                uint64_t addr = rec->bda_addr + off;
                out.ubo_lo[sl.slot_idx]  = (uint32_t)(addr & 0xFFFFFFFFULL);
                out.ubo_hi[sl.slot_idx]  = (uint32_t)(addr >> 32u);
                out.ubo_cnt[sl.slot_idx] = (uint32_t)std::min<uint64_t>(avail >> 2u, 0x3FFFFFFFu);
            }
        }
    }
    if (ok && has_vs_bl) {
        for (const auto& sl : pipe->vs_bindless_slots) {
            if (sl.slot_idx >= SM_BINDLESS_MAX_UBOS) continue;
            const SmDsResourceRec* rec = find_res_rec(sl.set, sl.binding);
            if (!rec) continue;
            if (sl.kind == SM_BL_UBO_BDA) {
                if (rec->real_buf != VK_NULL_HANDLE && rec->bda_addr == 0) { ok = false; break; }
                uint64_t off = rec->base_off;
                if (sl.dyn_slot != 0xFFFFFFFFu) {
                    if (dyn_n < 16u && sl.dyn_slot < 256u) {
                        dyn_slots[dyn_n++] = {rec->bda_addr, rec->base_off, rec->buf_size, rec->range,
                                              sl.min_bytes, (uint8_t)sl.set, (uint8_t)sl.dyn_slot, (uint8_t)sl.slot_idx, 1u};
                    } else {
                        cache_ok_entry = false;
                    }
                    if (rec->bda_addr != 0 && (scb->gfx_set_mask & (1u << sl.set)) && sl.dyn_slot < scb->gfx_dyn_counts[sl.set]) {
                        off += scb->gfx_dyn_offs[sl.set][sl.dyn_slot];
                    }
                }
                uint64_t avail = (rec->bda_addr != 0 && off < rec->buf_size) ? (rec->buf_size - off) : 0ULL;
                if (rec->range != VK_WHOLE_SIZE && rec->range < avail) avail = rec->range;
                uint64_t min_req = (sl.min_bytes > 0u) ? (uint64_t)sl.min_bytes : 16ULL;
                bool valid_buf = (rec->bda_addr != 0 && avail >= min_req);
                if (!valid_buf && ((sl.min_bytes > 0u && rec->bda_addr != 0) || sl.min_bytes > 65536u)) { ok = false; break; }
                uint64_t addr  = valid_buf ? (rec->bda_addr + off) : dev->rast.dummy_buf_bda;
                uint32_t cnt16 = valid_buf ? (uint32_t)std::min<uint64_t>(avail >> 4u, 0xFFFFu) : 0u;
                out.vs_ubo_lo[sl.slot_idx]  = (uint32_t)(addr & 0xFFFFFFFFULL);
                out.vs_ubo_hi[sl.slot_idx]  = (uint32_t)(addr >> 32u);
                out.vs_ubo_cnt[sl.slot_idx] = (out.vs_ubo_cnt[sl.slot_idx] & 0xFFFF0000u) | cnt16;
            } else if (sl.kind == SM_BL_TBUF_F || sl.kind == SM_BL_TBUF_U || sl.kind == SM_BL_TBUF_I) {
                uint8_t exp_k = (sl.kind == SM_BL_TBUF_U) ? 1u : ((sl.kind == SM_BL_TBUF_I) ? 2u : 0u);
                uint32_t raw_tidx = 0u;
                if (rec->real_bview != VK_NULL_HANDLE) {
                    if (rec->bl_tbuf_kind == exp_k && rec->bl_tbuf_idx != 0u) {
                        raw_tidx = rec->bl_tbuf_idx;
                    } else {
                        if (!lk.owns_lock()) lk.lock();
                        raw_tidx = sm_bindless_reg_tbuf_kind_locked(dev, rec->real_bview, exp_k);
                    }
                    if (raw_tidx == 0u || raw_tidx > 65535u) { ok = false; break; }
                }
                uint32_t tidx = raw_tidx & 0xFFFFu;
                out.vs_ubo_cnt[sl.slot_idx] = (out.vs_ubo_cnt[sl.slot_idx] & 0x0000FFFFu) | (tidx << 16u);
            }
        }
    }
    if (ok && cache_ok_entry && scb->mat_cache) {
        auto& ce = scb->mat_cache[mc_idx];
        if (eff_smask) {
            if (!lk.owns_lock()) lk.lock();
            for (uint32_t s = 0; s < 8u; ++s) {
                if ((eff_smask & (1u << s)) && scb->gfx_sets[s] != VK_NULL_HANDLE) {
                    auto* dm = set_metas[s] ? set_metas[s] : sm_get_or_alloc_ds_meta_locked(dev, scb->gfx_sets[s]);
                    dm->mat_cached = true;
                    ce.sets[s] = scb->gfx_sets[s];
                    ce.set_metas[s] = dm;
                    ce.set_gens[s] = dm->res_gen.load(std::memory_order_acquire);
                } else {
                    ce.sets[s] = VK_NULL_HANDLE;
                    ce.set_metas[s] = nullptr;
                    ce.set_gens[s] = 0ULL;
                }
            }
        } else {
            for (uint32_t s = 0; s < 8u; ++s) { ce.sets[s] = VK_NULL_HANDLE; ce.set_metas[s] = nullptr; ce.set_gens[s] = 0ULL; }
        }
        for (uint32_t s = 0; s < 8u; ++s) ce.push_gens[s] = (eff_pmask & (1u << s)) ? scb->gfx_push_gen[s] : 0u;
        ce.destroy_gen = dev->ds_destroy_gen.load(std::memory_order_acquire);
        ce.pipe = pipe;
        ce.set_mask = eff_smask;
        ce.push_mask = eff_pmask;
        ce.ok = true;
        ce.has_vs_bl = copy_full_mat;
        ce.dyn_count = (uint8_t)dyn_n;
        if (dyn_n > 0u) memcpy(ce.dyn, dyn_slots, dyn_n * sizeof(SmCommandBuffer::SmMatCacheDynSlot));
        memcpy(&ce.base_entry, &out, copy_full_mat ? sizeof(SmBindlessMatEntry) : offsetof(SmBindlessMatEntry, vs_ubo_lo));
    }
    return ok;
}

uint32_t sm_get_persistent_wgs(const SmDevice* dev) {
    if (dev && dev->pd && dev->pd->profile.persistent_wgs >= 16u) {
        return dev->pd->profile.persistent_wgs;
    }
    const uint32_t kWgs = sm_config().persistent_wgs ? sm_config().persistent_wgs : SM_PERSISTENT_WGS;
    return kWgs;
}

uint32_t sm_get_pers_mask(const SmDevice* dev) {
    if (sm_get_raster_path_mode() == SmRasterPathMode::REFERENCE) return 0u;
    if (dev && dev->pd) return dev->pd->profile.default_pers_mask;
    const uint32_t kMask = sm_config().pers_mask;
    return kMask;
}

bool sm_idx_reuse_enabled(const SmDevice* dev, uint32_t slot_idx) {
    if (sm_get_raster_path_mode() == SmRasterPathMode::REFERENCE) return false;
    static const bool kEnabled = (!sm_config().no_idx_reuse);
    if (!kEnabled || !dev || !dev->has_bda) return false;
    const auto& S = dev->rast.slot(slot_idx);
    return S.idx_scan_inited &&
           dev->rast.idx_scan_pipe != VK_NULL_HANDLE &&
           dev->rast.bin_bda_pipe != VK_NULL_HANDLE &&
           S.idx_scan_ds != VK_NULL_HANDLE &&
           dev->rast.mega_idx_ptr != nullptr &&
           dev->rast.mega_idx_bda != 0ULL;
}



static inline const uint8_t* sm_bd_push_ptr(const SmCommandBuffer* scb, const SmBatchedDraw& d) {
    return (d.push_size > 0u && d.push_pool_off + d.push_size <= scb->batch_push_pool.size())
           ? (scb->batch_push_pool.data() + d.push_pool_off) : nullptr;
}
static inline const SmBindlessMatEntry* sm_bd_mat_ptr(const SmCommandBuffer* scb, const SmBatchedDraw& d) {
    return (d.has_mat_entry && d.mat_pool_idx >= 0 && (size_t)d.mat_pool_idx < scb->batch_mat_pool.size())
           ? (&scb->batch_mat_pool[(size_t)d.mat_pool_idx]) : nullptr;
}
void sm_bd_store_push(SmCommandBuffer* scb, SmBatchedDraw& d, const uint8_t* src, uint32_t sz) {
    d.push_size = std::min<uint32_t>(sz, 256u);
    if (d.push_size > 0u) {
        d.push_pool_off = (uint32_t)scb->batch_push_pool.size();
        scb->batch_push_pool.insert(scb->batch_push_pool.end(), src, src + d.push_size);
    } else {
        d.push_pool_off = 0u;
    }
}

// v2.0 Step 4.3B: Precomputed 64-bit VS-run key for O(1) compare/reject in sort & run-grouping!
uint64_t sm_compute_vs_run_key(const SmBatchedDraw& a, const uint8_t* push_base) {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
    mix((uint64_t)(uintptr_t)a.vs_pipe);
    mix((uint64_t)(uintptr_t)a.vs_layout);
    mix((uint64_t)(uintptr_t)a.vs_ds);
    const SmPipeline* pa = a.vs_owner_pipe;
    uint32_t uma = pa ? pa->vs_used_set_mask : 0xFFFFFFFFu;
    uint32_t ca = (pa && pa->vs_batched_push_ok ? 1u : 0u) |
                  (pa && pa->vs_batched_dyn_ubo_ok ? 2u : 0u) |
                  ((!pa || pa->vs_uses_push_constants) ? 4u : 0u) |
                  ((pa ? (pa->vs_dyn_ubo_set & 15u) : 0u) << 4u) |
                  ((pa ? (pa->vs_dyn_ubo_slot & 15u) : 0u) << 8u) |
                  ((a.sm_set_index & 15u) << 12u);
    mix(((uint64_t)uma << 32u) | (uint64_t)ca);
    uint32_t lim = (a.sm_set_index >= 8u) ? 0xFFu : ((1u << a.sm_set_index) - 1u);
    uint32_t am = a.app_set_mask & uma & lim;
    mix(am);
    bool bdubo = pa && pa->vs_batched_dyn_ubo_ok;
    for (uint32_t m = am; m; ) {
        uint32_t s = (uint32_t)__builtin_ctz(m);
        m &= (m - 1u);
        mix((uint64_t)(uintptr_t)a.app_sets[s]);
        uint32_t dc = a.app_dyn_cnt[s];
        mix(dc);
        for (uint32_t k = 0; k < dc; ++k) {
            if (bdubo && s == pa->vs_dyn_ubo_set && k == pa->vs_dyn_ubo_slot) continue;
            mix(a.app_dyn_off[s][k]);
        }
    }
    bool upush = !pa || pa->vs_uses_push_constants;
    bool bpush = pa && pa->vs_batched_push_ok;
    if (upush && !bpush) {
        mix(a.push_size);
        if (a.push_size > 0u && push_base) {
            const uint8_t* pp = push_base + a.push_pool_off;
            for (uint32_t p = 0; p < a.push_size; p += 4u) {
                uint32_t w = 0u;
                memcpy(&w, pp + p, std::min(4u, a.push_size - p));
                mix(w);
            }
        }
    }
    return h;
}

static inline bool sm_vs_run_same(const SmBatchedDraw& a, const SmBatchedDraw& b, const uint8_t* push_base) {
    if (a.vs_run_key != b.vs_run_key) return false;
    if (a.vs_pipe != b.vs_pipe || a.vs_layout != b.vs_layout || a.vs_ds != b.vs_ds) return false;
    const SmPipeline* vp = a.vs_owner_pipe;
    const SmPipeline* vpb = b.vs_owner_pipe;
    uint32_t umask = vp ? vp->vs_used_set_mask : 0xFFFFFFFFu;
    uint32_t umaskb = vpb ? vpb->vs_used_set_mask : 0xFFFFFFFFu;
    if (umask != umaskb || a.sm_set_index != b.sm_set_index) return false;
    bool bpush = vp && vp->vs_batched_push_ok;
    bool bdubo = vp && vp->vs_batched_dyn_ubo_ok;
    bool upush = !vp || vp->vs_uses_push_constants;
    uint32_t lim = (a.sm_set_index >= 8u) ? 0xFFu : ((1u << a.sm_set_index) - 1u);
    uint32_t ama = a.app_set_mask & umask & lim;
    uint32_t amb = b.app_set_mask & umask & lim;
    if (ama != amb) return false;
    for (uint32_t m = ama; m; ) {
        uint32_t s = (uint32_t)__builtin_ctz(m);
        m &= (m - 1u);
        if (a.app_sets[s] != b.app_sets[s] || a.app_dyn_cnt[s] != b.app_dyn_cnt[s]) return false;
        for (uint32_t k = 0; k < a.app_dyn_cnt[s]; ++k) {
            if (bdubo && s == vp->vs_dyn_ubo_set && k == vp->vs_dyn_ubo_slot) continue;
            if (a.app_dyn_off[s][k] != b.app_dyn_off[s][k]) return false;
        }
    }
    if (upush && !bpush) {
        if (a.push_size != b.push_size) return false;
        if (a.push_size > 0 && push_base && memcmp(push_base + a.push_pool_off, push_base + b.push_pool_off, a.push_size) != 0) return false;
    }
    return true;
}

// v1.6/v2.0 Strict-Weak-Order Comparator: O(1) vs_run_key fast-path + exact tie-breaker!
static bool sm_vs_run_less(const SmBatchedDraw& a, const SmBatchedDraw& b, const uint8_t* push_base) {
    if (a.vs_run_key != b.vs_run_key) return a.vs_run_key < b.vs_run_key;
    if (a.vs_pipe     != b.vs_pipe)     return a.vs_pipe     < b.vs_pipe;
    if (a.vs_layout   != b.vs_layout)   return a.vs_layout   < b.vs_layout;
    if (a.vs_ds       != b.vs_ds)       return a.vs_ds       < b.vs_ds;
    const SmPipeline* pa = a.vs_owner_pipe;
    const SmPipeline* pb = b.vs_owner_pipe;
    uint32_t uma = pa ? pa->vs_used_set_mask : 0xFFFFFFFFu;
    uint32_t umb = pb ? pb->vs_used_set_mask : 0xFFFFFFFFu;
    if (uma != umb) return uma < umb;
    uint32_t ca = (pa && pa->vs_batched_push_ok ? 1u : 0u) |
                  (pa && pa->vs_batched_dyn_ubo_ok ? 2u : 0u) |
                  ((!pa || pa->vs_uses_push_constants) ? 4u : 0u) |
                  ((pa ? (pa->vs_dyn_ubo_set & 15u) : 0u) << 4u) |
                  ((pa ? (pa->vs_dyn_ubo_slot & 15u) : 0u) << 8u);
    uint32_t cb = (pb && pb->vs_batched_push_ok ? 1u : 0u) |
                  (pb && pb->vs_batched_dyn_ubo_ok ? 2u : 0u) |
                  ((!pb || pb->vs_uses_push_constants) ? 4u : 0u) |
                  ((pb ? (pb->vs_dyn_ubo_set & 15u) : 0u) << 4u) |
                  ((pb ? (pb->vs_dyn_ubo_slot & 15u) : 0u) << 8u);
    if (ca != cb) return ca < cb;
    if (a.sm_set_index != b.sm_set_index) return a.sm_set_index < b.sm_set_index;
    uint32_t lim = (a.sm_set_index >= 8u) ? 0xFFu : ((1u << a.sm_set_index) - 1u);
    uint32_t ama = a.app_set_mask & uma & lim;
    uint32_t amb = b.app_set_mask & uma & lim;
    if (ama != amb) return ama < amb;
    bool bdubo = pa && pa->vs_batched_dyn_ubo_ok;
    for (uint32_t m = ama; m; ) {
        uint32_t s = (uint32_t)__builtin_ctz(m);
        m &= (m - 1u);
        if (a.app_sets[s] != b.app_sets[s]) return a.app_sets[s] < b.app_sets[s];
        if (a.app_dyn_cnt[s] != b.app_dyn_cnt[s]) return a.app_dyn_cnt[s] < b.app_dyn_cnt[s];
        for (uint32_t k = 0; k < a.app_dyn_cnt[s]; ++k) {
            if (bdubo && s == pa->vs_dyn_ubo_set && k == pa->vs_dyn_ubo_slot) continue;
            if (a.app_dyn_off[s][k] != b.app_dyn_off[s][k]) return a.app_dyn_off[s][k] < b.app_dyn_off[s][k];
        }
    }
    bool upush = !pa || pa->vs_uses_push_constants;
    bool bpush = pa && pa->vs_batched_push_ok;
    if (upush && !bpush) {
        if (a.push_size != b.push_size) return a.push_size < b.push_size;
        if (a.push_size > 0 && push_base) {
            int cmp = memcmp(push_base + a.push_pool_off, push_base + b.push_pool_off, a.push_size);
            if (cmp != 0) return cmp < 0;
        }
    }
    return false;
}

uint32_t sm_alloc_ring_range(std::atomic<uint32_t>& cursor, uint32_t count, uint32_t cap) {
    uint32_t cur = cursor.load(std::memory_order_relaxed);
    for (;;) {
        uint32_t base = cur % cap;
        if (base + count > cap) base = 0u;
        uint32_t next = (base + count) % cap;
        if (cursor.compare_exchange_weak(cur, next, std::memory_order_relaxed, std::memory_order_relaxed))
            return base;
    }
}

static inline uint32_t sm_sp_ovf_rounds() {
    const uint32_t kOvfRounds = sm_config().sp_ovf_rounds;
    return kOvfRounds;
}
static inline uint32_t sm_sp_ovf_rounds_blend() {
    const uint32_t kBlendOvfRounds = sm_config().sp_ovf_blend_rounds;
    return kBlendOvfRounds;
}
uint32_t sm_fine_sp_k_bits(uint32_t sp_k) {
    return ((sp_k & 7u) << 13u) | (((sp_k >> 3u) & 1u) << 28u);
}
uint32_t sm_fs_sp_k_bits(uint32_t sp_k) {
    return ((sp_k & 7u) << 12u) | (((sp_k >> 3u) & 7u) << 20u);
}
static constexpr uint32_t SM_FS_SP_K_MASK = (7u << 12u) | (7u << 20u);
uint32_t sm_sp_ovf_rounds_for_k(uint32_t sp_k, bool is_blend) {
    return sm_compute_sp_ovf_rounds(sp_k, is_blend, sm_config());
}
uint32_t sm_sp_ovf_peel_hdr(uint32_t r) {
    return (r <= 4u) ? (SM_DC_PEEL_HDR_BASE + (r - 1u) * 4u) : (SM_DC_PEEL_HDR_EXT + (r - 5u) * 4u);
}
uint32_t sm_sp_ovf_fs_hdr(uint32_t r) {
    return (r <= 4u) ? (SM_DC_OVF_FS_HDR_BASE + (r - 1u) * 4u) : (SM_DC_OVF_FS_HDR_EXT + (r - 5u) * 4u);
}
uint32_t sm_sp_ovf_sel_bits(uint32_t sel) {
    return ((sel & 7u) << 20u) | (((sel >> 3u) & 1u) << 24u);
}
uint32_t sm_sp_ovf_clean_base(uint32_t num_tiles, bool is_nanite, bool per_layer, uint32_t sp_k) {
    return (is_nanite ? (1u + (per_layer ? sp_k : 1u) * SM_NANITE_MAX_MATS) : 2u) * num_tiles;
}
bool sm_sp_ovf_fits(const SmRasterSlot& S, uint32_t num_tiles, bool is_nanite, bool per_layer, uint32_t sp_k, bool is_blend) {
    const uint32_t nr = sm_sp_ovf_rounds_for_k(sp_k, is_blend);
    if (nr == 0u || sp_k < 2u || sp_k > 10u || (per_layer && sp_k > 6u) || num_tiles == 0u) return false;
    uint64_t clean_base = (uint64_t)sm_sp_ovf_clean_base(num_tiles, is_nanite, per_layer, sp_k);
    uint64_t extra_sl = is_nanite ? 3ULL : 4ULL; // Nanite reuses per-mat active_tiles slices!
    return (clean_base + extra_sl * (uint64_t)num_tiles) <= (uint64_t)S.cap_active_tiles;
}
void sm_zero_peel_hdrs_buf(SmDevice* dev, VkCommandBuffer cb, VkBuffer ind_disp_buf) {
    static const uint32_t kZeroPeelHdrs[36] = {
        0u,1u,1u,0u, 0u,1u,1u,0u, 0u,1u,1u,0u, 0u,1u,1u,0u,
        0u,1u,1u,0u, 0u,1u,1u,0u, 0u,1u,1u,0u, 0u,1u,1u,0u, 0u,1u,1u,0u
    };
    dev->fn.CmdUpdateBuffer(cb, ind_disp_buf, (VkDeviceSize)SM_DC_OVF_FS_HDR_BASE * 4u, sizeof(kZeroPeelHdrs), kZeroPeelHdrs);
    dev->fn.CmdUpdateBuffer(cb, ind_disp_buf, (VkDeviceSize)SM_DC_OVF_FS_HDR_EXT * 4u, 32u * 4u, kZeroPeelHdrs);
}

// =============================================================================
// v2.0 Pillar B: Single-Queue Barrierless Hopper CWD Wave Engine
//   - Zero vkQueueSubmit2 splits, zero Timeline Semaphores, zero TSG switch cost!
//   - Lockstep Stage 1 (FusedIP -> 1 bar -> Mega-VS -> 1 bar) across Op/Op2/Disc slots!
//   - Lockstep Stage 2 (Bin -> 1 bar -> Fine -> 1 bar -> FS -> 1 bar -> HiZ -> 1 bar)
//     across disjoint RT quadrants/targets (e.g. ACU Shadow Q1+Q2+Q3)!
//   - Deadlock-proof: Uber-Kernel (78-CTA Grid Barrier) ONLY used when N == 1!
// =============================================================================
// Wave 2A: Exact lossless stencil write-only classification for Opaque Nanite & Mode 5 Alpha-Test:
//   0  = stencil disabled or guaranteed no-op (cmp==ALWAYS, sfail==KEEP, dfail==KEEP, pass==KEEP/wmask==0)
//   1  = write-only pass-through (cmp==ALWAYS, sfail==KEEP, dfail==KEEP -> only winning fragment writes stencil!)
//   -1 = real stencil test or fail/dfail write (never reorder or bypass stencil test)
static inline int sm_stn_writeonly_mode(bool eff_stest, uint32_t front_cfg, uint32_t back_cfg) {
    if (!eff_stest) return 0;
    auto chk = [](uint32_t cfg, bool& noop) -> bool {
        uint32_t cmp   = cfg & 7u;
        uint32_t sfail = (cfg >> 3u) & 7u;
        uint32_t pass  = (cfg >> 6u) & 7u;
        uint32_t dfail = (cfg >> 9u) & 7u;
        uint32_t wm    = (cfg >> 24u) & 0xFFu;
        if (cmp != (uint32_t)VK_COMPARE_OP_ALWAYS ||
            sfail != (uint32_t)VK_STENCIL_OP_KEEP ||
            dfail != (uint32_t)VK_STENCIL_OP_KEEP) return false;
        noop = (wm == 0u || pass == (uint32_t)VK_STENCIL_OP_KEEP);
        return true;
    };
    bool fnoop = false, bnoop = false;
    if (!chk(front_cfg, fnoop) || !chk(back_cfg, bnoop)) return -1;
    return (fnoop && bnoop) ? 0 : 1;
}

static inline bool sm_mode5_enabled() {
    static const bool kNoMode5 = (sm_config().no_mode5);
    return !kNoMode5 && sm_get_raster_path_mode() != SmRasterPathMode::REFERENCE;
}

static void sm_wave_emit_one_bin(SmCommandBuffer* scb, const SmWaveRtJob& J, size_t wave_n,
                                 uint32_t max_pers_wgs, uint32_t bin_ctas_per_sm, uint32_t wave_split_ctas,
                                 bool& out_dpx_ok, bool disable_curast = false) {
    auto* dev = scb->dev;
    auto& S = dev->rast.slot(J.slot_id);
    uint64_t dep_bda = J.dep_img ? J.dep_img->attach_bda : dev->rast.dummy_buf_bda;
    uint64_t hiz_bda = (J.dep_img && J.dep_img->hiz_bda) ? J.dep_img->hiz_bda : dev->rast.dummy_buf_bda;
    uint32_t bin_cap = std::min<uint32_t>(std::max(1u, dev->hopper.sm_count * bin_ctas_per_sm), 1024u);
    if (wave_n >= 2u && wave_split_ctas >= 1u) {
        bin_cap = std::max<uint32_t>(dev->hopper.sm_count * 2u, (bin_cap + (uint32_t)wave_n - 1u) / (uint32_t)wave_n);
    }
    uint32_t hbin_ctas = J.is_indirect
        ? bin_cap
        : std::min<uint32_t>(bin_cap, std::max<uint32_t>(1u, (J.total_tris + 127u) / 128u));
    const uint32_t j_max_tpt = sm_slot_max_tris_per_tile(S, J.tx, J.ty);
    const uint32_t eff_b_fl2 = disable_curast ? (J.b_fl2 | 0x80000000u) : J.b_fl2;
    bool ok = J.dpx_bin_ok && sm_hopper_try_dpx_bin(
        scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
        S.tile_bins_bda, S.vis_bda, dep_bda, S.active_tiles_bda,
        S.ind_disp_bda, hiz_bda, dev->rast.mega_meta_bda,
        J.use_mega_idx_reuse ? dev->rast.mega_idx_bda : 0ULL,
        0u, J.vert_stride_vec4, J.W, J.H, J.tx, J.ty, j_max_tpt,
        J.b_fl, eff_b_fl2, J.vp0.x, J.vp0.y, J.vp0.width, J.vp0.height, J.vp0.minDepth, J.vp0.maxDepth,
        J.sc_x0, J.sc_y0, J.sc_x1, J.sc_y1, 1u, 1u, J.extra_v_base, J.extra_t_base,
        J.dbias_const, J.dbias_slope, J.dbias_clamp, J.d0_min_db, J.d0_max_db,
        J.meta_base, J.K, J.cap_tiles, hbin_ctas);
    if (!ok) {
        SmBinPC bpc = { 0u, J.vert_stride_vec4, J.W, J.H, J.tx, J.ty, j_max_tpt, J.b_fl,
                        J.vp0.x, J.vp0.y, J.vp0.width, J.vp0.height, J.vp0.minDepth, J.vp0.maxDepth,
                        J.sc_x0, J.sc_y0, J.sc_x1, J.sc_y1,
                        1u, 1u, J.extra_v_base, J.extra_t_base,
                        J.dbias_const, J.dbias_slope, J.dbias_clamp, J.line_width,
                        J.meta_base, J.K, eff_b_fl2 & ~0x30000000u, J.d0_min_db, J.d0_max_db, J.cap_tiles };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                J.use_mega_idx_reuse ? dev->rast.bin_bda_pipe : dev->rast.bin_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.bin_pl, 0, 1, &J.bin_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.bin_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
        if (J.is_indirect) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_MEGA_BIN_IND * 4u);
        else               dev->fn.CmdDispatch(scb->real_cb, std::min<uint32_t>(max_pers_wgs * 2u, std::max<uint32_t>(1u, (J.total_tris + 63u) / 64u)), 1, 1);
    }
    scb->comp_state_dirty = true;
    out_dpx_ok = ok;
}

static void sm_wave_emit_one_hiz(SmCommandBuffer* scb, const SmWaveRtJob& J, size_t wave_n,
                                 uint32_t max_pers_wgs, bool pers_dh, uint32_t wave_split_ctas,
                                 bool eff_do_hiz) {
    const bool m5_needs_tc_clear = (J.mode5_atest && (!J.mode5_vis || !J.is_nanite));
    if (!J.is_nanite && !m5_needs_tc_clear && !eff_do_hiz) {
        if (J.dep_img && J.eff_dwrite) { J.dep_img->hiz_valid = false; J.dep_img->hiz_has_occluders = false; }
        return;
    }
    auto* dev = scb->dev;
    auto& S = dev->rast.slot(J.slot_id);
    if (m5_needs_tc_clear) {
        // Wave 2A/3F/3G/3H: Depth-Only or single-material Mode 5 tile_counts/active_flags clear (+ optional inline Hi-Z update!)
        bool cleared_ptx = (!eff_do_hiz) && sm_hopper_try_clear_active_tiles(
            scb, S.tile_count_bda, S.active_tiles_bda, S.ind_disp_bda,
            J.cap_tiles, (J.fine_rflags & SM_RFLAG_DIRECT_2D) != 0u ? 1u : 0u, J.tx * J.ty);
        if (!cleared_ptx) {
            emit_bin_to_indirect_barrier(scb);
            const uint32_t j_max_tpt = sm_slot_max_tris_per_tile(S, J.tx, J.ty);
            const uint32_t ws_f2 = pers_dh ? (4u | ((SM_DC_WS_PEEL_CLEAN - SM_DC_WS_BASE) << 3u)) : 0u;
            SmFinePC fpc = { J.W, J.H, J.tx, j_max_tpt, J.fine_rflags, J.ty,
                             9u, 0u, J.min_db, J.max_db, (eff_do_hiz ? 4096u : 0u) | ws_f2, J.cap_tiles };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &J.fine_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
            dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_dh ? (VkDeviceSize)SM_DC_PERS_TILE_IND * 4u : 32u);
        }
        scb->comp_state_dirty = true;
        if (J.dep_img) {
            if (eff_do_hiz) {
                J.dep_img->hiz_has_occluders = true;
            } else if (J.eff_dwrite) {
                J.dep_img->hiz_valid = false;
                J.dep_img->hiz_has_occluders = false;
            }
        }
        return;
    }
    uint64_t dep_bda = J.dep_img ? J.dep_img->attach_bda : dev->rast.dummy_buf_bda;
    uint64_t hiz_bda = (J.dep_img && J.dep_img->hiz_bda) ? J.dep_img->hiz_bda : dev->rast.dummy_buf_bda;
    uint32_t fine_cap = max_pers_wgs;
    if (wave_n >= 2u && wave_split_ctas >= 2u) {
        fine_cap = std::max<uint32_t>(dev->hopper.sm_count, (max_pers_wgs + (uint32_t)wave_n - 1u) / (uint32_t)wave_n);
    }
    const uint32_t tile_wgs = std::min<uint32_t>(fine_cap, std::max<uint32_t>(1u, J.tx * J.ty));
    const uint32_t d2d = J.is_nanite ? (2u | (eff_do_hiz ? 0u : 4u) | ((J.kDP & 15u) << 3u)) : 0u;
    struct { uint32_t w, h, tx, d2d, ty, ws_cursor; } hpc = {
        J.W, J.H, J.tx, d2d, J.ty, pers_dh ? SM_DC_WS_HIZ : 0u
    };
    if (!sm_hopper_try_hiz_update(scb, S.active_tiles_bda, dep_bda, hiz_bda,
                                  S.ind_disp_bda, S.vis_bda,
                                  hpc.w, hpc.h, hpc.tx, hpc.ty, hpc.d2d, hpc.ws_cursor, tile_wgs)) {
        emit_bin_to_indirect_barrier(scb);
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.hiz_update_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.hiz_update_pl, 0, 1, &J.hiz_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.hiz_update_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hpc), &hpc);
        dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_dh ? (VkDeviceSize)SM_DC_PERS_TILE_IND * 4u : 32u);
    }
    scb->comp_state_dirty = true;
    if (eff_do_hiz && J.dep_img) J.dep_img->hiz_has_occluders = true;
}

static void sm_wave_exec_stage2_wave(SmCommandBuffer* scb, const std::vector<SmWaveRtJob*>& wave,
                                     bool skip_bin = false, std::vector<SmWaveRtJob*>* defer_hiz_out = nullptr) {
    if (wave.empty()) return;
    auto* dev = scb->dev;
    const size_t N = wave.size();
    const uint32_t max_pers_wgs = sm_get_persistent_wgs(dev);
    const uint32_t pmask = sm_get_pers_mask(dev);
    const bool pers_fine = (pmask & 0x02u) != 0u;
    const bool pers_fs   = (pmask & 0x04u) != 0u;
    const bool pers_dh   = (pmask & 0x08u) != 0u;
    const VkDeviceSize pers_tile_ind_off = (VkDeviceSize)SM_DC_PERS_TILE_IND * 4u;

    uint32_t sum_k = 0u;
    for (auto* jp : wave) sum_k += jp->K;
    SmXrayGpuScope _xg_w;
    if (N >= 2u) {
        _xg_w.begin(scb, 1, "WaveRT(N=%zu K=%u %ux%u)", N, sum_k, wave[0]->W, wave[0]->H);
    } else {
        const auto& J = *wave[0];
        const uint32_t jdop = sm_rflag_depth_op(J.fine_rflags);
        if (J.is_nanite)
            _xg_w.begin(scb, J.is_indirect ? 1 : 0, "NaniteRT(M=%u K=%u peel=%d m5=%d dop=%u dw=%d %ux%u)",
                        J.M, J.K, (int)J.is_discard, J.mode5_atest ? (J.mode5_vis ? 2 : 1) : 0, jdop, (int)J.eff_dwrite, J.W, J.H);
        else
            _xg_w.begin(scb, J.is_indirect ? 1 : 0, "MegaRT(K=%u ind=%d peel=%d m5=%d dop=%u dw=%d %ux%u)",
                        J.K, (int)J.is_indirect, (int)J.is_discard, J.mode5_atest ? (J.mode5_vis ? 2 : 1) : 0, jdop, (int)J.eff_dwrite, J.W, J.H);
    }

    // Helper: emit Phase 2A (Bin) for one job (NO barrier!)
    const uint32_t kBinCtasPerSm = sm_config().bin_ctas_per_sm;
    const uint32_t kWaveSplitCtas = sm_config().wave_split_ctas;
    auto emit_job_bin = [&](const SmWaveRtJob& J) -> bool {
        bool ok = false;
        sm_wave_emit_one_bin(scb, J, N, max_pers_wgs, kBinCtasPerSm, kWaveSplitCtas, ok);
        return ok;
    };

    // Helper: emit Phase 2B (Fine) for one job (NO barrier!)
    bool bin_ind_bar_done = true;
    auto ensure_w_ind_bar = [&]() {
        if (!bin_ind_bar_done) {
            emit_bin_to_indirect_barrier(scb);
            bin_ind_bar_done = true;
        }
    };
    auto emit_job_fine = [&](const SmWaveRtJob& J, bool zero_vis_dep, bool atomic_dep_w) {
        auto& S = dev->rast.slot(J.slot_id);
        uint64_t dep_bda = J.dep_img ? J.dep_img->attach_bda : dev->rast.dummy_buf_bda;
        uint64_t hiz_bda = (J.dep_img && J.dep_img->hiz_bda) ? J.dep_img->hiz_bda : dev->rast.dummy_buf_bda;
        uint64_t stn_bda = J.dep_img ? J.dep_img->stencil_bda : 0ULL;
        uint32_t fine_cap = max_pers_wgs;
        if (N >= 2u && kWaveSplitCtas >= 2u) {
            fine_cap = std::max<uint32_t>(dev->hopper.sm_count, (max_pers_wgs + (uint32_t)N - 1u) / (uint32_t)N);
        }
        const uint32_t tile_wgs = std::min<uint32_t>(fine_cap, std::max<uint32_t>(1u, J.tx * J.ty));
        const uint32_t j_max_tpt = sm_slot_max_tris_per_tile(S, J.tx, J.ty);
        bool ok = false;
        if (J.is_nanite) {
            const uint32_t fine_ws_f2 = sm_fine_ws_flags2(pers_fine, SM_DC_WS_FINE_0, SM_DC_WS_BASE);
            uint32_t ovf_f2 = J.sp_ovf_ok ? (0x00040000u | (1u << 20u)) : 0u;
            uint32_t fine_f2 = J.fine_rflags2 | fine_ws_f2 | SM_FINE_F2_NANITE_CLASSIFY |
                               (J.per_layer_nanite ? 131072u : 0u) |
                               ((J.fine_pm == 4u) ? (sm_fine_sp_k_bits(J.kDP) | ovf_f2) : 0u);
            SmFinePC fpc = { J.W, J.H, J.tx, j_max_tpt, J.fine_rflags, J.ty,
                             J.fine_pm, 0u, J.min_db, J.max_db, fine_f2, J.cap_tiles };
            if (J.fine_pm == 0u) {
                ok = sm_hopper_try_fine_v17(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, dep_bda, S.active_tiles_bda, hiz_bda, S.ind_disp_bda, 0ULL,
                    J.W, J.H, J.tx, J.ty, j_max_tpt,
                    fpc.flags, fpc.flags2, J.min_db, J.max_db, J.cap_tiles,
                    0u, 0u, 0u, 0u, tile_wgs);
                if (!ok) {
                    ok = sm_hopper_try_fine(
                        scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                        S.vis_bda, dep_bda, S.active_tiles_bda, hiz_bda, S.ind_disp_bda,
                        J.W, J.H, J.tx, J.ty, j_max_tpt,
                        fpc.flags, fpc.flags2, J.min_db, J.max_db, J.cap_tiles, tile_wgs);
                }
            } else if (J.fine_pm == 4u) {
                ok = sm_hopper_try_fine_sp(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, dep_bda, S.active_tiles_bda, hiz_bda, S.ind_disp_bda,
                    J.W, J.H, J.tx, J.ty, j_max_tpt,
                    fpc.flags, fpc.flags2, J.min_db, J.max_db, J.cap_tiles, tile_wgs);
            }
            if (!ok) {
                ensure_w_ind_bar();
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &J.fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
            }
        } else if (J.is_discard && J.has_fs && J.use_sp_peel && J.kDP > 1u) {
            const uint32_t fine_ws_f2 = sm_fine_ws_flags2(pers_fine, SM_DC_WS_FINE_0, SM_DC_WS_BASE);
            uint32_t ovf_f2 = J.sp_ovf_ok ? (0x00040000u | (1u << 20u)) : 0u;
            uint32_t fine_f2 = J.fine_rflags2 | fine_ws_f2 | sm_fine_sp_k_bits(J.kDP) | ovf_f2;
            SmFinePC fpc = { J.W, J.H, J.tx, j_max_tpt, J.fine_rflags, J.ty,
                             4u, 0u, J.min_db, J.max_db, fine_f2, J.cap_tiles };
            ok = sm_hopper_try_fine_sp(
                scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                S.vis_bda, dep_bda, S.active_tiles_bda, hiz_bda, S.ind_disp_bda,
                J.W, J.H, J.tx, J.ty, j_max_tpt,
                fpc.flags, fpc.flags2, J.min_db, J.max_db, J.cap_tiles, tile_wgs);
            if (!ok) {
                ensure_w_ind_bar();
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &J.fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
            }
        } else {
            const uint32_t fine_ws_f2 = sm_fine_ws_flags2(pers_fine, SM_DC_WS_FINE_0, SM_DC_WS_BASE);
            uint32_t zvis_bit = (zero_vis_dep && J.can_fuse_dep) ? 0x08000000u : 0u;
            uint32_t adep_bit = (atomic_dep_w && J.can_fuse_dep) ? 0x02000000u : 0u;
            SmFinePC fpc = { J.W, J.H, J.tx, j_max_tpt, J.fine_rflags, J.ty,
                             0u, 0u, J.min_db, J.max_db, J.fine_rflags2 | fine_ws_f2 | J.fuse_bits | zvis_bit | adep_bit, J.cap_tiles };
            bool painter_only = sm_fine_is_painter_only(fpc.flags, fpc.flags2);
            if (painter_only && !J.can_fuse_dep && J.tx * J.ty <= 64u) {
                ok = sm_hopper_try_painter_subtile_fine(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, dep_bda, J.W, J.H, J.tx, J.ty, j_max_tpt,
                    fpc.flags, fpc.flags2, J.min_db, J.max_db, J.cap_tiles, S.sync_bda);
            }
            if (!ok) {
                ok = sm_hopper_try_fine_v17(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, dep_bda, S.active_tiles_bda, hiz_bda, S.ind_disp_bda, stn_bda,
                    J.W, J.H, J.tx, J.ty, j_max_tpt,
                    fpc.flags, fpc.flags2, J.min_db, J.max_db, J.cap_tiles,
                    0u, 0u, 0u, 0u, tile_wgs);
            }
            if (!ok && !painter_only) {
                ok = sm_hopper_try_fine(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, dep_bda, S.active_tiles_bda, hiz_bda, S.ind_disp_bda,
                    J.W, J.H, J.tx, J.ty, j_max_tpt,
                    fpc.flags, fpc.flags2 & ~SM_FINE_F2_HOPPER_ZVIS_ADEP, J.min_db, J.max_db, J.cap_tiles, tile_wgs);
            }
            if (!ok) {
                ensure_w_ind_bar();
                fpc.flags2 &= ~SM_FINE_F2_HOPPER_ZVIS_ADEP;
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &J.fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
            }
        }
    };

    // Precompute material dispatch ordering once per Nanite job in the wave (avoids re-sorting per layer!)
    // Wave 3C-1: Separate Mode-5 pipeline order (`wave_disp_ord_m5`) sorted by dedicated `fs_mode5_atest_pipe`
    //            so identical Mode-5 shaders run back-to-back with ZERO Hopper SKED LMEM/SMEM/pipeline WFI ping-pong!
    std::vector<std::vector<uint32_t>> wave_disp_ord(N);
    std::vector<std::vector<uint32_t>> wave_disp_ord_m5(N);
    for (size_t wi = 0; wi < N; ++wi) {
        const auto& J = *wave[wi];
        if (!J.has_fs || !J.is_nanite) continue;
        const uint32_t M_j = (uint32_t)J.mats.size();
        auto& ord = wave_disp_ord[wi];
        ord.resize(M_j);
        for (uint32_t i = 0u; i < M_j; ++i) ord[i] = i;
        if (M_j >= 2u) {
            std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                const auto* pa = J.mats[a].fs_owner_pipe;
                const auto* pb = J.mats[b].fs_owner_pipe;
                VkPipeline ca = pa ? pa->fs_comp_pipe : VK_NULL_HANDLE;
                VkPipeline cb = pb ? pb->fs_comp_pipe : VK_NULL_HANDLE;
                if (ca != cb) return ca < cb;
                VkPipelineLayout la = pa ? (pa->fs_canon_layout ? pa->fs_canon_layout : (pa->layout ? pa->layout->sm_fs_layout : VK_NULL_HANDLE)) : VK_NULL_HANDLE;
                VkPipelineLayout lb = pb ? (pb->fs_canon_layout ? pb->fs_canon_layout : (pb->layout ? pb->layout->sm_fs_layout : VK_NULL_HANDLE)) : VK_NULL_HANDLE;
                if (la != lb) return la < lb;
                return J.mats[a].fs_app_sets[0] < J.mats[b].fs_app_sets[0];
            });
            if (J.mode5_atest) {
                auto& ord5 = wave_disp_ord_m5[wi];
                ord5 = ord;
                std::stable_sort(ord5.begin(), ord5.end(), [&](uint32_t a, uint32_t b) {
                    auto* pa = J.mats[a].fs_owner_pipe;
                    auto* pb = J.mats[b].fs_owner_pipe;
                    VkPipeline ca = pa ? sm_get_fs_mode_pipe(dev, pa, 5u, false) : VK_NULL_HANDLE;
                    VkPipeline cb = pb ? sm_get_fs_mode_pipe(dev, pb, 5u, false) : VK_NULL_HANDLE;
                    if (ca != cb) return ca < cb;
                    VkPipelineLayout la = pa ? (pa->fs_canon_layout ? pa->fs_canon_layout : (pa->layout ? pa->layout->sm_fs_layout : VK_NULL_HANDLE)) : VK_NULL_HANDLE;
                    VkPipelineLayout lb = pb ? (pb->fs_canon_layout ? pb->fs_canon_layout : (pb->layout ? pb->layout->sm_fs_layout : VK_NULL_HANDLE)) : VK_NULL_HANDLE;
                    if (la != lb) return la < lb;
                    return J.mats[a].fs_app_sets[0] < J.mats[b].fs_app_sets[0];
                });
            }
        }
    }

    // Helper: emit Phase 2C (FS or DepthOnly) for one job at layer L (NO barrier!)
    auto emit_job_fs_or_depth = [&](size_t wi, const SmWaveRtJob& J, uint32_t L,
                                    VkPipeline& last_fpipe, VkPipelineLayout& last_fpl, VkDescriptorSet last_fsets[8], uint32_t& last_bl) {
        auto& S = dev->rast.slot(J.slot_id);
        uint32_t fine_cap = max_pers_wgs;
        if (N >= 2u && kWaveSplitCtas >= 2u) {
            fine_cap = std::max<uint32_t>(dev->hopper.sm_count, (max_pers_wgs + (uint32_t)N - 1u) / (uint32_t)N);
        }
        const uint32_t tile_wgs = std::min<uint32_t>(fine_cap, std::max<uint32_t>(1u, J.tx * J.ty));
        if (!J.has_fs) {
            if (L != 0u) return;
            uint64_t dep_bda = J.dep_img ? J.dep_img->attach_bda : dev->rast.dummy_buf_bda;
            struct { uint32_t w, h, dwrite, tx, ty, ws_cursor; } dpc = {
                J.W, J.H, ((J.eff_dwrite && J.dep_img != nullptr) ? 1u : 0u) | (((J.fine_rflags & SM_RFLAG_MSAA_PACKED) != 0u) ? 2u : 0u),
                J.tx, J.ty, pers_dh ? SM_DC_WS_FS_0 : 0u
            };
            if (!sm_hopper_try_depth_only(scb, S.tri_setup_bda, S.vis_bda, dep_bda,
                                          S.active_tiles_bda, S.ind_disp_bda,
                                          dpc.w, dpc.h, dpc.dwrite, J.tx, dpc.ty, false, dpc.ws_cursor, tile_wgs)) {
                ensure_w_ind_bar();
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.depth_only_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.depth_only_pl, 0, 1, &J.dep_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.depth_only_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_dh ? pers_tile_ind_off : 32u);
                last_fpipe = VK_NULL_HANDLE;
                last_fpl = VK_NULL_HANDLE;
            }
            return;
        }
        if (L >= J.num_lay_passes) return;
        const bool is_m5_stageA = J.mode5_atest && (L == 0u);
        const bool use_pfs = (!J.is_nanite && !J.mode5_atest && pers_fs);
        const uint32_t M_j = (uint32_t)J.mats.size();
        const auto& disp_ord = (is_m5_stageA && !wave_disp_ord_m5[wi].empty()) ? wave_disp_ord_m5[wi] : wave_disp_ord[wi];
        for (uint32_t oi = 0u; oi < M_j; ++oi) {
            const uint32_t m = (J.is_nanite && oi < disp_ord.size()) ? disp_ord[oi] : oi;
            const auto& mr = J.mats[m];
            auto* fp = mr.fs_owner_pipe;
            if (!fp || !fp->fs_comp_pipe) continue;
            VkPipelineLayout fpl = fp->fs_canon_layout ? fp->fs_canon_layout : fp->layout->sm_fs_layout;
            bool lc = (fpl != last_fpl);
            if (lc) {
                last_fpl = fpl;
                for (int s = 0; s < 8; ++s) last_fsets[s] = VK_NULL_HANDLE;
                last_bl = 0xFFFFFFFFu;
            }
            uint32_t fs_dyn_off = mr.lay_slots[L] * (uint32_t)sizeof(SmFsParamsUBO);
            VkPipeline target_pipe = is_m5_stageA ? sm_get_fs_mode_pipe(dev, fp, 5u, false)
                                   : (use_pfs ? sm_get_fs_mode_pipe(dev, fp, 1u) : fp->fs_comp_pipe);
            if (target_pipe != last_fpipe) {
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, target_pipe);
                last_fpipe = target_pipe;
            }
            uint32_t non_bl = fp->fs_used_set_mask & ~fp->fs_bindless_set_mask;
            for (uint32_t s = 0; s < fp->layout->sm_set_index && s < 8u; ++s) {
                if ((mr.fs_app_set_mask & (1u << s)) && (non_bl & (1u << s))) {
                    if (lc || mr.fs_app_sets[s] != last_fsets[s] || mr.fs_app_dyn_cnt[s] > 0) {
                        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                      s, 1, &mr.fs_app_sets[s], mr.fs_app_dyn_cnt[s],
                                                      mr.fs_app_dyn_cnt[s] ? mr.fs_app_dyn_off[s] : nullptr);
                        last_fsets[s] = mr.fs_app_sets[s];
                    }
                }
            }
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                          fp->layout->sm_set_index, 1, &mr.fs_ds, 1, &fs_dyn_off);
            if (fp->fs_bindless_ok && dev->rast.bindless_ds) {
                uint32_t bl_idx = fp->layout->sm_set_index + 1u;
                if (lc || last_bl != bl_idx) {
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                  bl_idx, 1, &dev->rast.bindless_ds, 0, nullptr);
                    last_bl = bl_idx;
                }
            }
            if (!fp->fs_batched_push_ok && mr.fs_push_size > 0 && !fp->layout->push_ranges.empty()) {
                for (const auto& pr : fp->layout->push_ranges) {
                    if (pr.offset < mr.fs_push_size) {
                        uint32_t sz = std::min(pr.size, mr.fs_push_size - pr.offset);
                        if (sz > 0)
                            dev->fn.CmdPushConstants(scb->real_cb, fpl, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, mr.fs_push_data + pr.offset);
                    }
                }
            }
            static const bool kM5Xray = (sm_config().m5_xray);
            SmXrayGpuScope _xg_m5;
            if (kM5Xray && is_m5_stageA) {
                _xg_m5.begin(scb, 7, "    -> M5(m=%u p=#%u sl=%d)", m, fp->seq_id, (int)(target_pipe != fp->fs_comp_pipe));
            }
            if (J.is_nanite) {
                const uint32_t hdr_base = J.mode5_atest
                    ? ((L == 0u) ? 5120u : SM_DC_NANITE_LAY_BASE)
                    : ((J.per_layer_nanite && L > 0u) ? (SM_DC_NANITE_LAY_BASE + (L - 1u) * SM_DC_NANITE_LAY_STRIDE) : 5120u);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(hdr_base + m * 4u) * 4u);
            } else {
                if (use_pfs) dev->fn.CmdDispatch(scb->real_cb, tile_wgs, 1, 1);
                else         dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
            }
        }
    };

    // Helper: emit Phase 2D (HiZ + VisClear) for one job (NO barrier!)
    auto emit_job_hiz = [&](const SmWaveRtJob& J) {
        sm_wave_emit_one_hiz(scb, J, N, max_pers_wgs, pers_dh, kWaveSplitCtas, J.do_hiz);
    };

    // Fast Path when N == 1: single-launch Hopper Uber-Kernel (Bin + GPU Grid Barrier + Fine) is safe & zero-overhead!
    // When N >= 2: NEVER run Uber-Kernel concurrently (78-CTA Grid Barrier would deadlock on Hopper CWD)!
    bool single_uber_done = false;
    if (!skip_bin && N == 1u && wave[0]->uber_ok) {
        const auto& J = *wave[0];
        auto& S = dev->rast.slot(J.slot_id);
        uint64_t dep_bda = J.dep_img ? J.dep_img->attach_bda : dev->rast.dummy_buf_bda;
        uint64_t hiz_bda = (J.dep_img && J.dep_img->hiz_bda) ? J.dep_img->hiz_bda : dev->rast.dummy_buf_bda;
        uint32_t u_fine_f2 = J.is_nanite ? (J.fine_rflags2 | SM_FINE_F2_NANITE_CLASSIFY) : (J.fine_rflags2 | J.fuse_bits);
        single_uber_done = sm_hopper_try_uber_mega_bin_fine(
            scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
            S.tile_bins_bda, S.vis_bda, dep_bda, S.active_tiles_bda,
            hiz_bda, S.ind_disp_bda, dev->rast.mega_meta_bda,
            J.use_mega_idx_reuse ? dev->rast.mega_idx_bda : 0ULL,
            J.meta_base, J.K, J.vert_stride_vec4, J.W, J.H, J.tx, J.ty, sm_slot_max_tris_per_tile(S, J.tx, J.ty),
            J.b_fl, J.b_fl2 & ~0x30000000u, J.fine_rflags, u_fine_f2,
            J.vp0.x, J.vp0.y, J.vp0.width, J.vp0.height, J.vp0.minDepth, J.vp0.maxDepth,
            J.sc_x0, J.sc_y0, J.sc_x1, J.sc_y1,
            J.dbias_const, J.dbias_slope, J.dbias_clamp, J.d0_min_db, J.d0_max_db,
            J.extra_v_base, J.extra_t_base, J.cap_tiles, S.sync_bda);
        if (single_uber_done) {
            if (J.can_fuse_dep) {
                if (J.can_use_hiz && J.dep_img) J.dep_img->hiz_has_occluders = true;
                emit_draw_end_barrier(scb);
                scb->comp_state_dirty = true;
                return;
            }
            emit_bin_to_indirect_barrier(scb);
        }
    }

    static const bool kXraySubW = (sm_config().xray_sub);
    static const bool kNoOptV33PfpW = (sm_config().no_opt_v33_pfp);
    SmCommandBuffer* sub_cb_w = kXraySubW ? scb : nullptr;
    bool any_ind_bar = single_uber_done;
    if (!single_uber_done) {
        // Phase 2A: All N jobs' Bin back-to-back with ZERO barriers between them! (skipped if already hoisted!)
        std::vector<uint8_t> bin_dd(N, 0u);
        if (!skip_bin) {
            {
                SmXrayGpuScope _xg_wb(sub_cb_w, 7, "  -> W.Bin(N=%zu K=%u)", N, sum_k);
                for (size_t i = 0u; i < N; ++i) {
                    bool bin_ok = emit_job_bin(*wave[i]);
                    bin_dd[i] = (bin_ok && (wave[i]->b_fl2 & 0x10000000u) != 0u) ? 1u : 0u;
                }
            }
            if (!kNoOptV33PfpW && pers_fine) {
                emit_pure_compute_barrier(scb);
                bin_ind_bar_done = false;
            } else {
                emit_bin_to_indirect_barrier(scb);
                bin_ind_bar_done = true;
            }
        } else if (!kNoOptV33PfpW && pers_fine) {
            bin_ind_bar_done = false;
        }

        // Phase 2B: All N jobs' Fine (or Mode 7 Bin-Mat Classifier for M>=2 Mode 5) back-to-back with ZERO barriers!
        bool any_post_fine = false;
        bool any_p2b_disp = false;
        std::vector<uint8_t> job_atomic_dep(N, 0u);
        if (N >= 2u) {
            for (size_t i = 0u; i < N; ++i) {
                for (size_t j = i + 1u; j < N; ++j) {
                    if (wave[i]->dep_img != nullptr && wave[i]->dep_img == wave[j]->dep_img &&
                        sm_wave_rects_overlap(wave[i]->tx0, wave[i]->ty0, wave[i]->tx1, wave[i]->ty1,
                                              wave[j]->tx0, wave[j]->ty0, wave[j]->tx1, wave[j]->ty1)) {
                        job_atomic_dep[i] = 1u;
                        job_atomic_dep[j] = 1u;
                    }
                }
            }
        }
        {
            bool any_non_m5 = false, any_m5_nan = false;
            for (size_t i = 0u; i < N; ++i) {
                if (wave[i]->mode5_atest) { if (wave[i]->is_nanite) any_m5_nan = true; }
                else any_non_m5 = true;
            }
            if (any_non_m5 || any_m5_nan) {
                SmXrayGpuScope _xg_wf(sub_cb_w, 7, any_non_m5 ? "  -> W.Fine(N=%zu %ux%u)" : "  -> W.M5BinCls(N=%zu %ux%u)", N, wave[0]->W, wave[0]->H);
                bool bound_m7 = false;
                for (size_t i = 0u; i < N; ++i) {
                    auto* jp = wave[i];
                    if (jp->mode5_atest) {
                        any_post_fine = true;
                        if (jp->is_nanite) {
                            auto& S = dev->rast.slot(jp->slot_id);
                            const uint32_t j_max_tpt = sm_slot_max_tris_per_tile(S, jp->tx, jp->ty);
                            const uint32_t cls_f2 = 2048u | (jp->m5_split_tiles ? 4096u : 0u);
                            uint32_t cls_cap = max_pers_wgs;
                            if (N >= 2u && kWaveSplitCtas >= 2u) {
                                cls_cap = std::max<uint32_t>(dev->hopper.sm_count, (max_pers_wgs + (uint32_t)N - 1u) / (uint32_t)N);
                            }
                            if (sm_hopper_try_m5_bin_cls(scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                                                         S.active_tiles_bda, S.ind_disp_bda,
                                                         jp->tx, jp->ty, j_max_tpt, jp->fine_rflags, cls_f2,
                                                         pers_fine ? SM_DC_WS_FINE_0 : 0u, cls_cap)) {
                                bound_m7 = false;
                                scb->comp_state_dirty = true;
                            } else {
                                const uint32_t ws_f2 = sm_fine_ws_flags2(pers_fine, SM_DC_WS_FINE_0, SM_DC_WS_BASE);
                                SmFinePC fpc = { jp->W, jp->H, jp->tx, j_max_tpt, jp->fine_rflags, jp->ty,
                                                 8u, 0u, jp->min_db, jp->max_db, ws_f2 | cls_f2, jp->cap_tiles };
                                if (!bound_m7) {
                                    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                                    bound_m7 = true;
                                }
                                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &jp->fine_ds, 0, nullptr);
                                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                                if (!bin_ind_bar_done) { emit_bin_to_indirect_barrier(scb); bin_ind_bar_done = true; }
                                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
                            }
                            any_p2b_disp = true;
                        }
                        any_ind_bar = true;
                        continue;
                    }
                    bound_m7 = false;
                    emit_job_fine(*jp, bin_dd[i] != 0u, job_atomic_dep[i] != 0u);
                    any_p2b_disp = true;
                    if (!jp->can_fuse_dep) {
                        any_post_fine = true;
                        if (jp->is_nanite || (jp->has_fs && !pers_fs)) any_ind_bar = true;
                    } else if (jp->can_use_hiz && jp->dep_img) {
                        jp->dep_img->hiz_has_occluders = true;
                    }
                }
            } else {
                any_post_fine = true;
            }
        }
        if (!any_post_fine) {
            emit_draw_end_barrier(scb);
            scb->comp_state_dirty = true;
            return;
        }
        if (any_p2b_disp) {
            if (any_ind_bar) {
                emit_bin_to_indirect_barrier(scb);
                bin_ind_bar_done = true;
            } else {
                emit_pure_compute_barrier(scb);
            }
        } else if (!bin_ind_bar_done) {
            emit_bin_to_indirect_barrier(scb);
            bin_ind_bar_done = true;
        }
    }

    // Phase 2C: All N jobs' FS / DepthOnly (layer-lockstepped, ZERO barriers across jobs & materials!)
    uint32_t max_lay = 0u;
    bool any_depth_only = false;
    bool any_hiz = false;
    bool any_m5_vis_nanite = false;
    for (auto* jp : wave) {
        if (jp->can_fuse_dep) continue;
        if (jp->has_fs) max_lay = std::max(max_lay, jp->num_lay_passes);
        else            any_depth_only = true;
        if (jp->is_nanite || jp->mode5_atest || (jp->eff_dwrite && jp->can_use_hiz)) any_hiz = true;
        if (jp->mode5_atest && jp->mode5_vis && jp->is_nanite) any_m5_vis_nanite = true;
    }
    const bool defer_hiz = (defer_hiz_out != nullptr && any_hiz);
    uint32_t n_ovf_w = 0u;
    bool any_ovf_w = false;
    {
        uint32_t max_need_r = 0u;
        for (auto* jp : wave) {
            if (jp->sp_ovf_ok && !jp->can_fuse_dep) {
                uint32_t j_ovf = sm_sp_ovf_rounds_for_k(jp->kDP, false);
                if (j_ovf == 0u) continue;
                any_ovf_w = true;
                if (jp->is_indirect || jp->kDP == 0u) {
                    max_need_r = std::max(max_need_r, j_ovf);
                } else if (jp->total_tris > jp->kDP) {
                    max_need_r = std::max(max_need_r, std::min(j_ovf, (jp->total_tris - 1u) / jp->kDP));
                }
            }
        }
        n_ovf_w = max_need_r;
        if (n_ovf_w == 0u) any_ovf_w = false;
    }
    const uint32_t n_passes = std::max(max_lay, any_depth_only ? 1u : 0u);
    for (uint32_t L = 0u; L < n_passes; ++L) {
        {
            SmXrayGpuScope _xg_ws(sub_cb_w, 7, any_depth_only && max_lay == 0u ? "  -> W.DepthOnly(N=%zu)" : "  -> W.FS(N=%zu L=%u)", N, L);
            VkPipeline last_fpipe = VK_NULL_HANDLE;
            VkPipelineLayout last_fpl = VK_NULL_HANDLE;
            VkDescriptorSet last_fsets[8] = {VK_NULL_HANDLE};
            uint32_t last_bl = 0xFFFFFFFFu;
            for (size_t wi = 0u; wi < N; ++wi) {
                auto* jp = wave[wi];
                if (jp->can_fuse_dep) continue;
                emit_job_fs_or_depth(wi, *jp, L, last_fpipe, last_fpl, last_fsets, last_bl);
            }
        }
        if (L == 0u && any_m5_vis_nanite) {
            emit_pure_compute_barrier(scb);
            {
                SmXrayGpuScope _xg_m8(sub_cb_w, 7, "  -> W.M5VisCls(N=%zu)", N);
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                for (auto* jp : wave) {
                    if (!(jp->mode5_atest && jp->mode5_vis && jp->is_nanite)) continue;
                    auto& S = dev->rast.slot(jp->slot_id);
                    const uint32_t j_max_tpt = sm_slot_max_tris_per_tile(S, jp->tx, jp->ty);
                    const uint32_t ws_f2 = sm_fine_ws_flags2(pers_fine, SM_DC_WS_PEEL_CLEAN, SM_DC_WS_BASE);
                    SmFinePC fpc = { jp->W, jp->H, jp->tx, j_max_tpt, jp->fine_rflags, jp->ty,
                                     9u, 0u, jp->min_db, jp->max_db, 65536u | ws_f2, jp->cap_tiles };
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &jp->fine_ds, 0, nullptr);
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
                }
            }
            emit_bin_to_indirect_barrier(scb);
        } else if (L + 1u < n_passes)       emit_pure_compute_barrier(scb);
        else if (any_ovf_w) {
            static const bool kNoHopperOvfDirectW = (sm_config().no_hopper_ovf_direct);
            if ((pers_fine && !kNoHopperOvfDirectW) || any_ind_bar) emit_pure_compute_barrier(scb);
            else                                                    emit_bin_to_indirect_barrier(scb);
        }
        else if (any_hiz && !defer_hiz)     emit_pure_compute_barrier(scb);
    }

    // Phase 2C.5: Lockstep Lossless Sparse-Tile Overflow Continuation across all sp_ovf wave jobs!
    //   Shared barriers across all jobs in the wave + per-layer per-material Nanite classification (8704+)!
    if (any_ovf_w) {
        static const bool kNoHopperOvfDirectW = (sm_config().no_hopper_ovf_direct);
        static const bool kNoOptV32PersOvfFs  = (sm_config().no_opt_v32_pers_ovf_fs);
        const uint32_t ovf_wgs_cap = dev->hopper.sm_count ? dev->hopper.sm_count : 78u;
        SmXrayGpuScope _xg_wovf(sub_cb_w, 7, "  -> W.Ovf(N=%zu r=%u)", N, n_ovf_w);
        uint32_t max_ovf_lay = 0u;
        bool wave_pers_ovf_fs = (!kNoOptV32PersOvfFs && pers_fs && pers_fine && !kNoHopperOvfDirectW && n_ovf_w <= 6u);
        std::vector<std::vector<uint32_t>> ovf_m_ord(wave.size());
        for (size_t wi = 0; wi < wave.size(); ++wi) {
            auto* jp = wave[wi];
            if (!jp->sp_ovf_ok || jp->can_fuse_dep) continue;
            if (jp->is_nanite) wave_pers_ovf_fs = false;
            max_ovf_lay = std::max(max_ovf_lay, jp->is_nanite ? (jp->depth_only_atomic ? 1u : jp->kDP) : 1u);
            const uint32_t nm = (uint32_t)jp->mats.size();
            auto& ord = ovf_m_ord[wi];
            ord.resize(nm);
            for (uint32_t i = 0u; i < nm; ++i) ord[i] = i;
            if (wave_pers_ovf_fs) {
                for (uint32_t i = 0u; i < nm; ++i) {
                    auto* fp = jp->mats[i].fs_owner_pipe;
                    if (!fp || !fp->fs_comp_pipe) continue;
                    VkPipeline p1 = sm_get_fs_mode_pipe(dev, fp, 1u, false);
                    if (p1 == VK_NULL_HANDLE || p1 == fp->fs_comp_pipe) { wave_pers_ovf_fs = false; break; }
                }
            }
            if (nm >= 2u) {
                std::stable_sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                    const auto* pa = jp->mats[a].fs_owner_pipe;
                    const auto* pb = jp->mats[b].fs_owner_pipe;
                    VkPipeline ca = pa ? pa->fs_comp_pipe : VK_NULL_HANDLE;
                    VkPipeline cb = pb ? pb->fs_comp_pipe : VK_NULL_HANDLE;
                    if (ca != cb) return ca < cb;
                    return jp->mats[a].fs_app_sets[0] < jp->mats[b].fs_app_sets[0];
                });
            }
        }
        for (uint32_t r = 1u; r <= n_ovf_w; ++r) {
            const uint32_t pp = (r - 1u) & 1u;
            const uint32_t in_hdr_w = sm_sp_ovf_peel_hdr(r);
            const VkDeviceSize in_hdr_off = (VkDeviceSize)in_hdr_w * 4u;
            const VkDeviceSize fs_hdr_off = (VkDeviceSize)sm_sp_ovf_fs_hdr(r) * 4u;
            const bool is_last = (r == n_ovf_w);
            bool any_fine_ind = false;
            {
                SmXrayGpuScope _xg_wof(sub_cb_w, 7, "    -> W.Ovf.Fine(r=%u)", r);
                bool bound_fine = false;
                bool did_r1_ind_bar = any_ind_bar || !(pers_fine && !kNoHopperOvfDirectW);
                for (auto* jp : wave) {
                    if (!jp->sp_ovf_ok || jp->can_fuse_dep) continue;
                    const auto& J = *jp;
                    auto& S = dev->rast.slot(J.slot_id);
                    const uint32_t nt = J.tx * J.ty;
                    const uint32_t j_max_tpt = sm_slot_max_tris_per_tile(S, J.tx, J.ty);
                    const uint32_t clean_base = sm_sp_ovf_clean_base(nt, J.is_nanite, J.per_layer_nanite, J.kDP);
                    const uint32_t in_base = clean_base + (1u + pp) * nt;
                    const uint32_t in_hdr = sm_sp_ovf_peel_hdr(r);
                    const uint32_t cf_flags = J.fine_rflags & ~SM_RFLAG_DIRECT_2D;
                    uint32_t cf2 = J.fine_rflags2 | sm_fine_sp_k_bits(J.kDP) | SM_FINE_F2_SP_CONT_ROUND |
                                   (J.depth_only_atomic ? 0x02000000u : 0u) |
                                   (J.is_nanite ? (65536u | (J.per_layer_nanite ? 131072u : 0u)) : 0u) |
                                   (is_last ? (0x00800000u | sm_sp_ovf_sel_bits(r)) : (0x00040000u | sm_sp_ovf_sel_bits(r + 1u)));
                    bool ok = false;
                    if (!kNoHopperOvfDirectW && pers_fine && r <= 8u) {
                        const uint32_t ovf_ws_f2 = sm_fine_ws_flags2(true, SM_DC_WS_PEEL_FINE + (r - 1u), SM_DC_WS_BASE);
                        const uint64_t j_dep_bda = J.dep_img ? J.dep_img->attach_bda : dev->rast.dummy_buf_bda;
                        const uint64_t j_hiz_bda = (J.dep_img && J.dep_img->hiz_bda) ? J.dep_img->hiz_bda : dev->rast.dummy_buf_bda;
                        const uint32_t j_wgs = std::min<uint32_t>(max_pers_wgs, std::max<uint32_t>(1u, nt));
                        ok = sm_hopper_try_fine_sp(
                            scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                            S.vis_bda, j_dep_bda, S.active_tiles_bda, j_hiz_bda, S.ind_disp_bda,
                            J.W, J.H, J.tx, J.ty, j_max_tpt,
                            cf_flags, cf2 | ovf_ws_f2, J.min_db, J.max_db, J.cap_tiles, j_wgs,
                            in_base, in_hdr);
                    }
                    if (ok) {
                        bound_fine = false;
                    } else {
                        any_fine_ind = true;
                        if (r == 1u && !did_r1_ind_bar) {
                            emit_bin_to_indirect_barrier(scb);
                            did_r1_ind_bar = true;
                        }
                        SmFinePC cfpc = { J.W, J.H, J.tx, j_max_tpt, cf_flags, J.ty,
                                          4u, in_base, J.min_db, J.max_db, cf2, J.cap_tiles };
                        if (!bound_fine) {
                            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                            bound_fine = true;
                        }
                        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &J.fine_ds, 0, nullptr);
                        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cfpc), &cfpc);
                        dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, in_hdr_off);
                    }
                }
            }
            if (wave_pers_ovf_fs && !any_fine_ind) emit_pure_compute_barrier(scb);
            else                                   emit_bin_to_indirect_barrier(scb);

            for (uint32_t L = 0u; L < max_ovf_lay; ++L) {
                SmXrayGpuScope _xg_wos(sub_cb_w, 7, "    -> W.Ovf.FS(r=%u L=%u)", r, L);
                VkPipeline last_fpipe = VK_NULL_HANDLE;
                VkPipelineLayout last_fpl = VK_NULL_HANDLE;
                VkDescriptorSet last_fsets[8] = {VK_NULL_HANDLE};
                uint32_t last_bl = 0xFFFFFFFFu;
                for (size_t wi = 0; wi < wave.size(); ++wi) {
                    auto* jp = wave[wi];
                    if (!jp->sp_ovf_ok || jp->can_fuse_dep) continue;
                    const auto& J = *jp;
                    const uint32_t n_lay_r = J.is_nanite ? (J.depth_only_atomic ? 1u : J.kDP) : 1u;
                    if (L >= n_lay_r) continue;
                    auto& S = dev->rast.slot(J.slot_id);
                    const auto& m_ord = ovf_m_ord[wi];
                    const uint32_t nm = (uint32_t)m_ord.size();
                    const uint32_t ovf_mhdr_base = SM_DC_NANITE_OVF_BASE + (r - 1u) * SM_DC_NANITE_OVF_RSTRIDE +
                                                   (J.per_layer_nanite ? (L * SM_DC_NANITE_LAY_STRIDE) : 0u);
                    for (uint32_t oi = 0u; oi < nm; ++oi) {
                        uint32_t m = m_ord[oi];
                        const auto& mr = J.mats[m];
                        auto* fp = mr.fs_owner_pipe;
                        if (!fp || !fp->fs_comp_pipe) continue;
                        VkPipelineLayout fpl = fp->fs_canon_layout ? fp->fs_canon_layout : fp->layout->sm_fs_layout;
                        bool lc = (fpl != last_fpl);
                        if (lc) { last_fpl = fpl; for (int s = 0; s < 8; ++s) last_fsets[s] = VK_NULL_HANDLE; last_bl = 0xFFFFFFFFu; }
                        VkPipeline use_fpipe = wave_pers_ovf_fs ? sm_get_fs_mode_pipe(dev, fp, 1u, false) : fp->fs_comp_pipe;
                        if (use_fpipe != last_fpipe) {
                            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, use_fpipe);
                            last_fpipe = use_fpipe;
                        }
                        uint32_t non_bl = fp->fs_used_set_mask & ~fp->fs_bindless_set_mask;
                        for (uint32_t s = 0; s < fp->layout->sm_set_index && s < 8u; ++s) {
                            if ((mr.fs_app_set_mask & (1u << s)) && (non_bl & (1u << s))) {
                                if (lc || mr.fs_app_sets[s] != last_fsets[s] || mr.fs_app_dyn_cnt[s] > 0) {
                                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                                  s, 1, &mr.fs_app_sets[s], mr.fs_app_dyn_cnt[s],
                                                                  mr.fs_app_dyn_cnt[s] ? mr.fs_app_dyn_off[s] : nullptr);
                                    last_fsets[s] = mr.fs_app_sets[s];
                                }
                            }
                        }
                        uint32_t fs_slot_ovf = J.is_nanite ? mr.lay_slots[L]
                                             : mr.lay_slots_ovf[wave_pers_ovf_fs ? (r - 1u) : L];
                        uint32_t fs_dyn_off = fs_slot_ovf * (uint32_t)sizeof(SmFsParamsUBO);
                        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                      fp->layout->sm_set_index, 1, &mr.fs_ds, 1, &fs_dyn_off);
                        if (fp->fs_bindless_ok && dev->rast.bindless_ds) {
                            uint32_t bl_idx = fp->layout->sm_set_index + 1u;
                            if (lc || last_bl != bl_idx) {
                                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                              bl_idx, 1, &dev->rast.bindless_ds, 0, nullptr);
                                last_bl = bl_idx;
                            }
                        }
                        if (!fp->fs_batched_push_ok && mr.fs_push_size > 0 && !fp->layout->push_ranges.empty()) {
                            for (const auto& pr : fp->layout->push_ranges) {
                                if (pr.offset < mr.fs_push_size) {
                                    uint32_t sz = std::min(pr.size, mr.fs_push_size - pr.offset);
                                    if (sz > 0) dev->fn.CmdPushConstants(scb->real_cb, fpl, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, mr.fs_push_data + pr.offset);
                                }
                            }
                        }
                        if (wave_pers_ovf_fs) {
                            const uint32_t nt_j = std::max<uint32_t>(1u, J.tx * J.ty);
                            dev->fn.CmdDispatch(scb->real_cb, std::min<uint32_t>(ovf_wgs_cap, nt_j), 1, 1);
                        } else {
                            const VkDeviceSize mat_hdr_off = J.is_nanite ? ((VkDeviceSize)(ovf_mhdr_base + m * 4u) * 4u) : fs_hdr_off;
                            dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, mat_hdr_off);
                        }
                    }
                }
                emit_pure_compute_barrier(scb);
            }
        }
        // Cleanup tile_counts + all kDP vis_px slices on ONLY overflow tiles across all jobs (persistent WS -> 0 PFP stall!)
        const bool pers_cl_w = (pers_fine && !kNoOptV32PersOvfFs);
        bool bound_cl = false;
        for (auto* jp : wave) {
            if (!jp->sp_ovf_ok || jp->can_fuse_dep) continue;
            const auto& J = *jp;
            auto& S = dev->rast.slot(J.slot_id);
            const uint32_t nt = J.tx * J.ty;
            const uint32_t j_max_tpt = sm_slot_max_tris_per_tile(S, J.tx, J.ty);
            const uint32_t clean_base = sm_sp_ovf_clean_base(nt, J.is_nanite, J.per_layer_nanite, J.kDP);
            const uint32_t cl_f2 = sm_fine_sp_k_bits(J.kDP) |
                                   (pers_cl_w ? (4u | ((SM_DC_WS_PEEL_CLEAN - SM_DC_WS_BASE) << 3u) | (5u << 8u)) : 0u);
            SmFinePC clpc = { J.W, J.H, J.tx, j_max_tpt, J.fine_rflags & ~(SM_RFLAG_DIRECT_2D | SM_RFLAG_SMALL_TRI_DIRECT), J.ty,
                              3u, clean_base, J.min_db, J.max_db, cl_f2, J.cap_tiles };
            if (!bound_cl) {
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                bound_cl = true;
            }
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &J.fine_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(clpc), &clpc);
            if (pers_cl_w) dev->fn.CmdDispatch(scb->real_cb, std::min<uint32_t>(ovf_wgs_cap, std::max<uint32_t>(1u, nt)), 1, 1);
            else           dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(SM_DC_PEEL_HDR_BASE + 16u) * 4u);
        }
        if (any_hiz && !defer_hiz) emit_pure_compute_barrier(scb);
    }

    // Phase 2D: All N jobs' HiZ + VisClear back-to-back with ZERO barriers between them! (or deferred to batched tail!)
    if (any_hiz) {
        if (defer_hiz) {
            for (auto* jp : wave) {
                if (jp->can_fuse_dep) continue;
                if (jp->is_nanite || jp->mode5_atest || (jp->eff_dwrite && jp->can_use_hiz)) defer_hiz_out->push_back(jp);
            }
        } else {
            SmXrayGpuScope _xg_wh(sub_cb_w, 7, "  -> W.HiZ(N=%zu)", N);
            for (auto* jp : wave) {
                if (jp->can_fuse_dep) continue;
                if (jp->is_nanite || jp->mode5_atest || (jp->eff_dwrite && jp->can_use_hiz)) emit_job_hiz(*jp);
            }
        }
    }
    emit_draw_end_barrier(scb);
    scb->comp_state_dirty = true;
}

void sm_wave_flush_one_wave(SmCommandBuffer* scb, uint32_t reason_code) {
    if (!scb || scb->wave_rt_jobs.empty() || scb->wave_in_flush) return;
    scb->wave_in_flush = true;
    if (g_sm_prof_en) {
        g_sm_prof.wave_flushes.fetch_add(1, std::memory_order_relaxed);
        if (reason_code == 1u)      g_sm_prof.wave_flush_img.fetch_add(1, std::memory_order_relaxed);
        else if (reason_code == 2u) g_sm_prof.wave_flush_buf.fetch_add(1, std::memory_order_relaxed);
        else if (reason_code == 3u) g_sm_prof.wave_flush_slot.fetch_add(1, std::memory_order_relaxed);
        else if (reason_code == 4u) g_sm_prof.wave_flush_end.fetch_add(1, std::memory_order_relaxed);
    }
    emit_compute_ready_barrier(scb);
    static const bool kNoAtomicDepWave = (sm_config().no_atomic_dep_wave);
    static const bool kNoFineV17W      = (sm_config().hopper_no_fine_v17);
    const bool allow_atomic_dep = (!kNoAtomicDepWave && !kNoFineV17W &&
                                   scb->dev->hopper.ready && scb->dev->hopper.use_dpx_fine &&
                                   scb->dev->hopper.fn_dpx_fine_v17 != VK_NULL_HANDLE &&
                                   ((sm_get_pers_mask(scb->dev) & 0x02u) != 0u));
    const size_t total = scb->wave_rt_jobs.size();
    // Opt 19.4: Opaque-First Reordering in sm_wave_flush_one_wave (matching sm_wave_flush_all!)
    // Groups contiguous same-RT opaque & discard depth-only jobs so slot-full waves pop N=2..8 instead of N=1!
    static const bool kNoWaveOpFirstOne = (sm_config().no_wave_op_first);
    if (!kNoWaveOpFirstOne && total >= 2u) {
        auto can_group_op_first = [](const SmWaveRtJob& a, const SmWaveRtJob& b) -> bool {
            if (!a.dep_img || a.dep_img != b.dep_img || a.W != b.W || a.H != b.H) return false;
            if (!a.eff_dwrite || !b.eff_dwrite || a.is_blend_peel || b.is_blend_peel) return false;
            if ((a.fine_rflags & SM_RFLAG_DEPTH_TEST) == 0u || (b.fine_rflags & SM_RFLAG_DEPTH_TEST) == 0u) return false;
            if ((a.fine_rflags2 & SM_FINE_F2_LATE_Z) != 0u || (b.fine_rflags2 & SM_FINE_F2_LATE_Z) != 0u) return false;
            uint32_t dop_a = sm_rflag_depth_op(a.fine_rflags);
            uint32_t dop_b = sm_rflag_depth_op(b.fine_rflags);
            if (dop_a != dop_b || !(dop_a == 1u || dop_a == 3u || dop_a == 4u || dop_a == 6u)) return false;
            for (uint32_t r = 0; r < SM_MAX_MRT; ++r)
                if (a.col_imgs[r] != b.col_imgs[r]) return false;
            return true;
        };
        size_t g0 = 0u;
        while (g0 < total) {
            size_t g1 = g0 + 1u;
            while (g1 < total && can_group_op_first(scb->wave_rt_jobs[g0], scb->wave_rt_jobs[g1])) ++g1;
            if (g1 - g0 >= 2u) {
                std::stable_partition(scb->wave_rt_jobs.begin() + g0, scb->wave_rt_jobs.begin() + g1,
                                      [](const SmWaveRtJob& j) { return !j.is_discard; });
            }
            g0 = g1;
        }
    }
    std::vector<uint8_t> picked(total, 0u);
    std::vector<SmWaveRtJob*> wave;
    wave.reserve(total);
    for (size_t i = 0; i < total; ++i) {
        bool blocked = false;
        for (size_t j = 0; j < i && !blocked; ++j) {
            if (sm_wave_jobs_conflict(scb->wave_rt_jobs[j], scb->wave_rt_jobs[i], allow_atomic_dep))
                blocked = true;
        }
        if (!blocked) {
            picked[i] = 1u;
            wave.push_back(&scb->wave_rt_jobs[i]);
        }
    }
    if (wave.empty()) {
        picked[0] = 1u;
        wave.push_back(&scb->wave_rt_jobs[0]);
    }
    const bool wdiag = sm_wave_diag_enabled();
    if (wdiag && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 120u) {
        fprintf(stderr, "[WaveDiag] FLUSH_ONE_WAVE(reason=%u total=%zu cb=%p) -> WAVE N=%zu jobs=[",
                reason_code, total, (void*)scb, wave.size());
        for (size_t wi = 0; wi < wave.size(); ++wi) {
            const auto& j = *wave[wi];
            fprintf(stderr, "%s%zu(s%u,K=%u,tb=[%d..%d,%d..%d])", wi ? "," : "",
                    (size_t)(wave[wi] - scb->wave_rt_jobs.data()), j.slot_id, j.K,
                    (int)j.tx0, (int)j.tx1, (int)j.ty0, (int)j.ty1);
        }
        fprintf(stderr, "]\n");
    }
    if (g_sm_prof_en) {
        if (wave.size() >= 2u) {
            g_sm_prof.wave_waves_n2p.fetch_add(1, std::memory_order_relaxed);
            g_sm_prof.wave_jobs_in_n2p.fetch_add(wave.size(), std::memory_order_relaxed);
        } else {
            g_sm_prof.wave_waves_n1.fetch_add(1, std::memory_order_relaxed);
        }
    }
    // Wave 3F/3H/3I: Skip 37M-pixel depth Hi-Z rebuild on Depth-Only Mode 5 shadow passes when no LATER (non-picked) job uses Hi-Z on dep_img!
    for (auto* wj : wave) {
        if (wj->mode5_atest && !wj->mode5_vis && wj->do_hiz && wj->dep_img) {
            bool later_hiz_user = false;
            for (size_t k = 0; k < total; ++k) {
                if (picked[k]) continue;
                const auto& Q = scb->wave_rt_jobs[k];
                if (&Q == wj || Q.dep_img != wj->dep_img) continue;
                if (Q.can_use_hiz) { later_hiz_user = true; break; }
            }
            if (!later_hiz_user) wj->do_hiz = false;
        }
    }
    sm_wave_exec_stage2_wave(scb, wave);
    size_t write_idx = 0u;
    uint32_t new_mask = 0u;
    for (size_t i = 0; i < total; ++i) {
        if (!picked[i]) {
            if (write_idx != i) scb->wave_rt_jobs[write_idx] = std::move(scb->wave_rt_jobs[i]);
            new_mask |= (1u << scb->wave_rt_jobs[write_idx].slot_id);
            ++write_idx;
        }
    }
    scb->wave_rt_jobs.resize(write_idx);
    if (scb->wave_rt_jobs.empty()) scb->wave_ring_writes.clear();
    scb->wave_busy_slot_mask = new_mask;
    scb->wave_gfx_sets_clean = false;
    scb->wave_in_flush = false;
}

void sm_wave_flush_all(SmCommandBuffer* scb, uint32_t reason_code) {
    if (!scb || scb->wave_rt_jobs.empty() || scb->wave_in_flush) return;
    SmCpuScope _cs_wfl(g_sm_cpu_prof.wave_fl_ns, &g_sm_cpu_prof.wave_fl_n);
    scb->wave_in_flush = true;
    if (g_sm_prof_en) {
        g_sm_prof.wave_flushes.fetch_add(1, std::memory_order_relaxed);
        if (reason_code == 1u)      g_sm_prof.wave_flush_img.fetch_add(1, std::memory_order_relaxed);
        else if (reason_code == 2u) g_sm_prof.wave_flush_buf.fetch_add(1, std::memory_order_relaxed);
        else if (reason_code == 3u) g_sm_prof.wave_flush_slot.fetch_add(1, std::memory_order_relaxed);
        else if (reason_code == 4u) g_sm_prof.wave_flush_end.fetch_add(1, std::memory_order_relaxed);
    }
    emit_compute_ready_barrier(scb);
    static const bool kNoAtomicDepWaveAll = (sm_config().no_atomic_dep_wave);
    static const bool kNoFineV17WAll      = (sm_config().hopper_no_fine_v17);
    static const bool kNoWaveOpFirst      = (sm_config().no_wave_op_first);
    const bool allow_atomic_dep = (!kNoAtomicDepWaveAll && !kNoFineV17WAll &&
                                   scb->dev->hopper.ready && scb->dev->hopper.use_dpx_fine &&
                                   scb->dev->hopper.fn_dpx_fine_v17 != VK_NULL_HANDLE &&
                                   ((sm_get_pers_mask(scb->dev) & 0x02u) != 0u));
    const size_t total = scb->wave_rt_jobs.size();
    // v2.0 Strike 5.6: Opaque-First Reordering across contiguous same-RT early-Z jobs!
    // Populates full opaque depth + Hi-Z BEFORE alpha-tested peel=1 jobs, AND unblocks N=4 atomic-depth WaveRT!
    if (!kNoWaveOpFirst && total >= 2u) {
        auto can_group_op_first = [](const SmWaveRtJob& a, const SmWaveRtJob& b) -> bool {
            if (!a.dep_img || a.dep_img != b.dep_img || a.W != b.W || a.H != b.H) return false;
            if (!a.eff_dwrite || !b.eff_dwrite || a.is_blend_peel || b.is_blend_peel) return false;
            if ((a.fine_rflags & SM_RFLAG_DEPTH_TEST) == 0u || (b.fine_rflags & SM_RFLAG_DEPTH_TEST) == 0u) return false;
            if ((a.fine_rflags2 & SM_FINE_F2_LATE_Z) != 0u || (b.fine_rflags2 & SM_FINE_F2_LATE_Z) != 0u) return false;
            uint32_t dop_a = sm_rflag_depth_op(a.fine_rflags);
            uint32_t dop_b = sm_rflag_depth_op(b.fine_rflags);
            if (dop_a != dop_b || !(dop_a == 1u || dop_a == 3u || dop_a == 4u || dop_a == 6u)) return false;
            for (uint32_t r = 0; r < SM_MAX_MRT; ++r)
                if (a.col_imgs[r] != b.col_imgs[r]) return false;
            return true;
        };
        size_t g0 = 0u;
        while (g0 < total) {
            size_t g1 = g0 + 1u;
            while (g1 < total && can_group_op_first(scb->wave_rt_jobs[g0], scb->wave_rt_jobs[g1])) ++g1;
            if (g1 - g0 >= 2u) {
                std::stable_partition(scb->wave_rt_jobs.begin() + g0, scb->wave_rt_jobs.begin() + g1,
                                      [](const SmWaveRtJob& j) { return !j.is_discard; });
            }
            g0 = g1;
        }
    }
    const bool wdiag = sm_wave_diag_enabled();
    if (wdiag && total >= 1u && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 200u) {
        fprintf(stderr, "[WaveDiag] FLUSH_ALL(reason=%u total=%zu cb=%p):\n", reason_code, total, (void*)scb);
        for (size_t i = 0; i < total; ++i) {
            const auto& j = scb->wave_rt_jobs[i];
            fprintf(stderr, "  job[%zu] slot=%u %ux%u K=%u M=%u nan=%d disc=%d dep=%p col0=%p vp=[%.0f,%.0f,%.0f,%.0f] sc=[%d,%d..%d,%d] tb=[%d..%d,%d..%d]\n",
                    i, j.slot_id, j.W, j.H, j.K, j.M, (int)j.is_nanite, (int)j.is_discard,
                    (void*)j.dep_img, (void*)j.col_imgs[0],
                    j.vp0.x, j.vp0.y, j.vp0.width, j.vp0.height,
                    j.sc_x0, j.sc_y0, j.sc_x1, j.sc_y1,
                    (int)j.tx0, (int)j.tx1, (int)j.ty0, (int)j.ty1);
        }
    }
    static const bool kNoWaveBinHoist  = (sm_config().no_wave_bin_hoist);
    static const bool kNoWaveHizDefer  = (sm_config().no_wave_hiz_defer);
    const uint32_t kBinCtasPerSmAll = sm_config().bin_ctas_per_sm;
    const uint32_t kWaveSplitCtasAll = sm_config().wave_split_ctas;
    const uint32_t max_pers_wgs_all = sm_get_persistent_wgs(scb->dev);
    const bool pers_dh_all = (sm_get_pers_mask(scb->dev) & 0x08u) != 0u;
    std::vector<uint8_t> done(total, 0u);
    std::vector<uint8_t> bin_hoisted(total, 0u);
    std::vector<SmWaveRtJob*> deferred_hiz_jobs;
    deferred_hiz_jobs.reserve(total);
    size_t remaining = total;
    std::vector<SmWaveRtJob*> wave;
    wave.reserve(total);
    while (remaining > 0u) {
        wave.clear();
        for (size_t i = 0; i < total; ++i) {
            if (done[i]) continue;
            bool blocked = false;
            // Strict API FIFO preservation: never jump ahead of an earlier conflicting job!
            for (size_t j = 0; j < i && !blocked; ++j) {
                if (!done[j] && sm_wave_jobs_conflict(scb->wave_rt_jobs[j], scb->wave_rt_jobs[i], allow_atomic_dep))
                    blocked = true;
            }
            for (auto* wj : wave) {
                if (blocked) break;
                if (sm_wave_jobs_conflict(*wj, scb->wave_rt_jobs[i], allow_atomic_dep)) blocked = true;
            }
            if (!blocked) wave.push_back(&scb->wave_rt_jobs[i]);
        }
        if (wave.empty()) {
            for (size_t i = 0; i < total; ++i)
                if (!done[i]) { wave.push_back(&scb->wave_rt_jobs[i]); break; }
        }
        // v2.0 Strike 5.8: Concurrent W.Bin Wave Hoisting across multi-wave same-RT NaniteRT/Shadow jobs!
        // W.Bin ONLY reads clip_verts + conservative hiz_buf and writes per-slot tile_bins/tri_setup!
        if (!kNoWaveBinHoist && remaining > wave.size()) {
            std::vector<size_t> hoist_idxs;
            std::vector<uint8_t> hoist_no_curast;
            hoist_idxs.reserve(remaining);
            hoist_no_curast.reserve(remaining);
            for (size_t i = 0; i < total; ++i) {
                if (done[i] || bin_hoisted[i]) continue;
                const auto& J = scb->wave_rt_jobs[i];
                if (!J.dpx_bin_ok || (J.b_fl2 & 0x10000000u) != 0u) continue;
                bool prebin_hiz = (J.b_fl & 8192u) != 0u;
                if (prebin_hiz && (!J.dep_img || !J.dep_img->hiz_has_occluders)) continue;
                // Ensure no earlier un-done job on same dep_img uses a non-monotonic or opposite depth op,
                // AND track whether any earlier un-done job writes J.dep_img (so hoisted Bin MUST disable CuRast
                // instead of committing micro-tris against stale pre-wave depth_buf into vis_px!).
                bool hiz_safe = true;
                bool has_earlier_dep_write = false;
                if (J.dep_img) {
                    uint32_t jdop = sm_rflag_depth_op(J.fine_rflags);
                    bool jmono = (jdop == 1u || jdop == 3u || jdop == 4u || jdop == 6u);
                    for (size_t j = 0; j < i; ++j) {
                        if (done[j]) continue;
                        const auto& P = scb->wave_rt_jobs[j];
                        bool p_writes_j_dep = (P.dep_img == J.dep_img && P.eff_dwrite);
                        for (uint32_t r = 0; !p_writes_j_dep && r < SM_MAX_MRT; ++r)
                            if (P.col_imgs[r] == J.dep_img) p_writes_j_dep = true;
                        if (!p_writes_j_dep) continue;
                        has_earlier_dep_write = true;
                        if (prebin_hiz && hiz_safe) {
                            uint32_t pdop = sm_rflag_depth_op(P.fine_rflags);
                            if (P.dep_img != J.dep_img || !jmono || (P.fine_rflags & SM_RFLAG_DEPTH_TEST) == 0u ||
                                ((pdop == 1u || pdop == 3u) != (jdop == 1u || jdop == 3u)) ||
                                !(pdop == 1u || pdop == 3u || pdop == 4u || pdop == 6u))
                                hiz_safe = false;
                        }
                    }
                }
                if (hiz_safe) {
                    hoist_idxs.push_back(i);
                    hoist_no_curast.push_back(has_earlier_dep_write ? 1u : 0u);
                }
            }
            // Only hoist if it actually spans >= 2 jobs AND includes at least 1 job outside current wave!
            bool any_in_wave = false, any_after_wave = false;
            for (size_t idx : hoist_idxs) {
                bool in_w = false;
                for (auto* wj : wave) if (wj == &scb->wave_rt_jobs[idx]) { in_w = true; break; }
                if (in_w) any_in_wave = true;
                else      any_after_wave = true;
            }
            if (hoist_idxs.size() >= 2u && any_in_wave && any_after_wave) {
                uint32_t h_sum_k = 0u;
                for (size_t idx : hoist_idxs) h_sum_k += scb->wave_rt_jobs[idx].K;
                {
                    SmXrayGpuScope _xg_hb(scb, 1, "WaveBinHoist(N=%zu K=%u %ux%u)",
                                          hoist_idxs.size(), h_sum_k,
                                          scb->wave_rt_jobs[hoist_idxs[0]].W, scb->wave_rt_jobs[hoist_idxs[0]].H);
                    for (size_t hi = 0; hi < hoist_idxs.size(); ++hi) {
                        size_t idx = hoist_idxs[hi];
                        bool ok = false;
                        sm_wave_emit_one_bin(scb, scb->wave_rt_jobs[idx], hoist_idxs.size(),
                                             max_pers_wgs_all, kBinCtasPerSmAll, kWaveSplitCtasAll, ok,
                                             hoist_no_curast[hi] != 0u);
                        bin_hoisted[idx] = 1u;
                    }
                }
                static const bool kNoOptV33PfpH = (sm_config().no_opt_v33_pfp);
                if (!kNoOptV33PfpH && ((sm_get_pers_mask(scb->dev) & 0x02u) != 0u)) emit_pure_compute_barrier(scb);
                else                                                                emit_bin_to_indirect_barrier(scb);
            }
        }
        bool wave_all_hoisted = true;
        for (auto* wj : wave) {
            if (!bin_hoisted[(size_t)(wj - scb->wave_rt_jobs.data())]) { wave_all_hoisted = false; break; }
        }
        // Check if W.HiZ/VisClear can be safely deferred to one concurrent tail wave (eliminates N-1 FS->HiZ barriers!).
        // CRITICAL: smrast_hiz_update only refreshes each job's sparse `active_tiles`, so skipping or concurrently racing
        // multiple deferred Hi-Z updates targeting the SAME `dep_img` leaves earlier waves' 16x16 tiles with stale tile_hiz!
        // Therefore only defer when each deferred Hi-Z job targets a unique `dep_img` not shared with any other deferred/remaining job.
        bool can_defer_wave_hiz = (!kNoWaveHizDefer && (remaining > wave.size() || !deferred_hiz_jobs.empty()));
        if (can_defer_wave_hiz) {
            for (size_t wi = 0; wi < wave.size(); ++wi) {
                auto* wj = wave[wi];
                if (wj->can_fuse_dep) continue;
                if (!(wj->is_nanite || wj->mode5_atest || (wj->eff_dwrite && wj->can_use_hiz))) continue;
                if (!wj->dep_img || !wj->dep_img->hiz_has_occluders) { can_defer_wave_hiz = false; break; }
                uint32_t wdop = sm_rflag_depth_op(wj->fine_rflags);
                bool wmono = ((wj->fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && (wdop == 1u || wdop == 3u || wdop == 4u || wdop == 6u);
                if (!wmono) { can_defer_wave_hiz = false; break; }
                // Disallow deferral if this wave's dep_img already has a deferred Hi-Z job or appears in another job of this/later wave!
                for (const auto* dj : deferred_hiz_jobs) {
                    if (dj->dep_img == wj->dep_img && dj->do_hiz) { can_defer_wave_hiz = false; break; }
                }
                if (!can_defer_wave_hiz) break;
                for (size_t k = 0; k < total; ++k) {
                    if (done[k]) continue;
                    const auto& Q = scb->wave_rt_jobs[k];
                    if (&Q == wj || Q.dep_img != wj->dep_img) continue;
                    if (wj->do_hiz) { can_defer_wave_hiz = false; break; }
                }
                if (!can_defer_wave_hiz) break;
            }
        }
        if (wdiag && total >= 2u) {
            fprintf(stderr, "  -> WAVE N=%zu jobs=[", wave.size());
            for (size_t wi = 0; wi < wave.size(); ++wi)
                fprintf(stderr, "%s%zu", wi ? "," : "", (size_t)(wave[wi] - scb->wave_rt_jobs.data()));
            fprintf(stderr, "]\n");
        }
        if (g_sm_prof_en) {
            if (wave.size() >= 2u) {
                g_sm_prof.wave_waves_n2p.fetch_add(1, std::memory_order_relaxed);
                g_sm_prof.wave_jobs_in_n2p.fetch_add(wave.size(), std::memory_order_relaxed);
            } else {
                g_sm_prof.wave_waves_n1.fetch_add(1, std::memory_order_relaxed);
            }
        }
        // Wave 3F/3H/3I: Skip 37M-pixel depth Hi-Z rebuild on Depth-Only Mode 5 shadow passes when no LATER-WAVE job uses Hi-Z on dep_img!
        for (auto* wj : wave) {
            size_t idx = (size_t)(wj - scb->wave_rt_jobs.data());
            done[idx] = 1u;
            remaining--;
        }
        for (auto* wj : wave) {
            bool is_m5_do = (wj->mode5_atest && !wj->mode5_vis);
            bool is_end_do = (reason_code == 4u && !wj->has_fs && wj->col_imgs[0] == nullptr);
            if ((is_m5_do || is_end_do) && wj->do_hiz && wj->dep_img) {
                bool later_hiz_user = false;
                for (size_t k = 0; k < total; ++k) {
                    if (done[k]) continue;
                    const auto& Q = scb->wave_rt_jobs[k];
                    if (&Q == wj || Q.dep_img != wj->dep_img) continue;
                    if (Q.can_use_hiz) { later_hiz_user = true; break; }
                }
                if (!later_hiz_user) wj->do_hiz = false;
            }
        }
        sm_wave_exec_stage2_wave(scb, wave, wave_all_hoisted, can_defer_wave_hiz ? &deferred_hiz_jobs : nullptr);
    }
    if (!deferred_hiz_jobs.empty()) {
        // Run ALL deferred VisClears + HiZ updates (each with distinct dep_img) concurrently in a single tail wave!
        SmXrayGpuScope _xg_dh(scb, 7, "WaveHiZTail(N=%zu)", deferred_hiz_jobs.size());
        for (size_t i = 0; i < deferred_hiz_jobs.size(); ++i) {
            const auto* jp = deferred_hiz_jobs[i];
            sm_wave_emit_one_hiz(scb, *jp, deferred_hiz_jobs.size(), max_pers_wgs_all, pers_dh_all, kWaveSplitCtasAll, jp->do_hiz);
        }
        emit_draw_end_barrier(scb);
    }
    scb->wave_rt_jobs.clear();
    scb->wave_ring_writes.clear();
    scb->wave_busy_slot_mask = 0u;
    scb->wave_gfx_sets_clean = false;
    scb->wave_in_flush = false;
}

struct SmWaveVsRun { uint32_t r0, len, verts, ws_vs_idx; };
struct SmWaveStage1State {
    bool is_nanite = false;
    bool any_ind = false;
    bool use_mega_idx_reuse = false;
    bool need_mat_slots = false;
    bool used_xfer = false;
    bool can_defer_rt = false;
    uint32_t slot_id = 0u;
    uint32_t meta_base = 0u;
    uint32_t bp_base = 0u;
    uint32_t K = 0u;
    std::vector<SmWaveVsRun> vs_runs;
    std::vector<const SmBatchedDraw*> dptrs;
    SmWaveRtJob rt_job;
};

struct SmWaveFsDsRef {
    VkDescriptorSet ds = VK_NULL_HANDLE;
    uint32_t set_idx = 0u;
    const SmPipeline* pipe = nullptr;
    uint32_t dyn_cnt = 0u;
    uint32_t dyn_min[SmBatchedDraw::MAX_DYN] = {0};
    uint32_t dyn_max[SmBatchedDraw::MAX_DYN] = {0};
    bool     dyn_unknown = false;
};
static inline void sm_wave_push_fs_ds_ref(std::vector<SmWaveFsDsRef>& v, VkDescriptorSet ds, uint32_t set_idx,
                                          const SmPipeline* pipe, uint32_t dyn_cnt, const uint32_t* dyn_offs) {
    if (ds == VK_NULL_HANDLE) return;
    const bool unk = (dyn_cnt > SmBatchedDraw::MAX_DYN) || (dyn_cnt > 0u && dyn_offs == nullptr);
    const uint32_t n = unk ? 0u : dyn_cnt;
    // Fast-path: check last entry first (consecutive draws overwhelmingly share the same DS!)
    if (!v.empty()) {
        auto& b = v.back();
        if (b.ds == ds && b.set_idx == set_idx && b.pipe == pipe && b.dyn_cnt == dyn_cnt && b.dyn_unknown == unk) {
            if (n == 0u) return;
            bool near_ok = true;
            for (uint32_t k = 0; k < n; ++k) {
                uint32_t o = dyn_offs[k];
                uint32_t nmin = std::min(b.dyn_min[k], o);
                uint32_t nmax = std::max(b.dyn_max[k], o);
                if (nmax - nmin > 262144u) { near_ok = false; break; }
            }
            if (near_ok) {
                for (uint32_t k = 0; k < n; ++k) {
                    if (dyn_offs[k] < b.dyn_min[k]) b.dyn_min[k] = dyn_offs[k];
                    if (dyn_offs[k] > b.dyn_max[k]) b.dyn_max[k] = dyn_offs[k];
                }
                return;
            }
        }
    }
    for (auto& e : v) {
        if (e.ds != ds || e.set_idx != set_idx || e.pipe != pipe || e.dyn_cnt != dyn_cnt || e.dyn_unknown != unk) continue;
        if (n == 0u) return;
        bool near_ok = true;
        for (uint32_t k = 0; k < n; ++k) {
            uint32_t o = dyn_offs[k];
            uint32_t nmin = std::min(e.dyn_min[k], o);
            uint32_t nmax = std::max(e.dyn_max[k], o);
            if (nmax - nmin > 262144u) { near_ok = false; break; }
        }
        if (near_ok) {
            for (uint32_t k = 0; k < n; ++k) {
                if (dyn_offs[k] < e.dyn_min[k]) e.dyn_min[k] = dyn_offs[k];
                if (dyn_offs[k] > e.dyn_max[k]) e.dyn_max[k] = dyn_offs[k];
            }
            return;
        }
    }
    SmWaveFsDsRef nr{};
    nr.ds = ds; nr.set_idx = set_idx; nr.pipe = pipe; nr.dyn_cnt = dyn_cnt; nr.dyn_unknown = unk;
    for (uint32_t k = 0; k < n; ++k) { nr.dyn_min[k] = dyn_offs[k]; nr.dyn_max[k] = dyn_offs[k]; }
    v.push_back(nr);
}
static inline void sm_wave_collect_job_fs_read_bufs(SmDevice* dev, SmWaveRtJob& job, const std::vector<SmWaveFsDsRef>& fs_refs) {
    if (!job.has_fs || fs_refs.empty()) return;
    static const bool kOptV10WaveBl = (!sm_config().no_opt_v10);
    const bool dx12_bar = kOptV10WaveBl && sm_dx12_barrier_sync_enabled();
    // Opt 10.1: Fast-skip DX12 global bindless sets (bufs_overflow = 0x02u) via lock-free ds_fast_cache without locking dev->mtx!
    if (dx12_bar) {
        bool need_lock = false;
        for (const auto& ref : fs_refs) {
            uint32_t fl = 0u; uint64_t pm = 0ULL; bool ue = false, me = false;
            int r = sm_ds_fast_lookup(dev, ref.ds, fl, pm, ue, me);
            if (r == 0 && me) continue;
            if (r == 1 && (fl & 0x02u) != 0u) continue;
            need_lock = true; break;
        }
        if (!need_lock) return;
    }
    std::lock_guard<std::mutex> lk(dev->mtx);
    for (const auto& ref : fs_refs) {
        const auto* dm = sm_find_ds_meta_locked(dev, ref.ds);
        if (!dm) continue;
        if (dm->bufs_overflow) {
            if (!dx12_bar) job.fs_reads_any_buf = true;
            continue;
        }
        const SmPipeline* fp = ref.pipe;
        const SmPipelineLayout* fpl = fp ? fp->layout : nullptr;
        bool check_all = (!fp || !fp->fs_has_used_bindings);
        for (const auto& br : dm->bufs) {
            if (!check_all) {
                uint64_t bkey = ((uint64_t)ref.set_idx << 32) | (uint64_t)br.binding;
                if (!std::binary_search(fp->fs_used_bindings.begin(), fp->fs_used_bindings.end(), bkey)) continue;
            }
            if (!br.is_dyn) {
                const bool is_tslab = (!br.writable && !br.is_ubo && br.end != UINT64_MAX &&
                                       br.end >= br.off && (br.end - br.off) >= 33554432ULL);
                static std::atomic<uint32_t> g_wave_huge_cnt{0};
                if ((br.end == UINT64_MAX || (br.end > br.off && (br.end - br.off) >= 16777216ULL)) &&
                    sm_wave_diag_enabled() && g_wave_huge_cnt.fetch_add(1, std::memory_order_relaxed) < 8u) {
                    fprintf(stderr, "[WaveDiag] HUGE_BUF(static) buf=%p s=%u b=%u wr=%u ubo=%u arr=%u tslab=%d [%llu..%llu) check_all=%d\n",
                            (void*)br.buf, ref.set_idx, br.binding, br.writable, br.is_ubo, br.is_array, (int)is_tslab,
                            (unsigned long long)br.off, (unsigned long long)br.end, (int)check_all);
                }
                sm_wave_add_fs_read_buf(job, br.buf, br.off, br.end, is_tslab);
            } else {
                bool resolved = false;
                if (!br.is_array && !ref.dyn_unknown && br.end != UINT64_MAX && br.end >= br.off &&
                    fpl && ref.set_idx < fpl->app_dsl_dyn_slots.size()) {
                    for (const auto& ds : fpl->app_dsl_dyn_slots[ref.set_idx]) {
                        if (ds.binding == br.binding && ds.count == 1u && ds.dslot < ref.dyn_cnt && ds.dslot < SmBatchedDraw::MAX_DYN) {
                            VkDeviceSize r_off = br.off + (VkDeviceSize)ref.dyn_min[ds.dslot];
                            VkDeviceSize r_end = br.end + (VkDeviceSize)ref.dyn_max[ds.dslot];
                            sm_wave_add_fs_read_buf(job, br.buf, r_off, r_end, false);
                            resolved = true;
                            break;
                        }
                    }
                }
                if (!resolved) {
                    if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 80u) {
                        fprintf(stderr, "[WaveDiag] WHOLE_BUF(dyn) buf=%p s=%u b=%u arr=%u unk=%d dcnt=%u br=[%llu..%llu) nslots=%zu\n",
                                (void*)br.buf, ref.set_idx, br.binding, br.is_array, (int)ref.dyn_unknown, ref.dyn_cnt,
                                (unsigned long long)br.off, (unsigned long long)br.end,
                                (fpl && ref.set_idx < fpl->app_dsl_dyn_slots.size()) ? fpl->app_dsl_dyn_slots[ref.set_idx].size() : 0u);
                    }
                    sm_wave_add_fs_read_buf(job, br.buf, 0ULL, UINT64_MAX, false);
                }
            }
        }
    }
}

static inline void sm_wave_push_u_ds(std::vector<VkDescriptorSet>& v, VkDescriptorSet ds) {
    if (ds == VK_NULL_HANDLE) return;
    if (!v.empty() && v.back() == ds) return;
    for (VkDescriptorSet x : v) if (x == ds) return;
    v.push_back(ds);
}

static void sm_wave_check_vs_img_hazards(SmCommandBuffer* scb, const std::vector<VkDescriptorSet>& vs_img_ds) {
    if (vs_img_ds.empty() || scb->wave_rt_jobs.empty() || scb->wave_in_flush) return;
    auto* dev = scb->dev;
    static const bool kOptV10WaveBl = (!sm_config().no_opt_v10);
    const bool dx12_bar = kOptV10WaveBl && sm_dx12_barrier_sync_enabled();
    if (dx12_bar) {
        bool need_lock = false;
        for (VkDescriptorSet ds : vs_img_ds) {
            uint32_t fl = 0u; uint64_t pm = 0ULL; bool ue = false, me = false;
            int r = sm_ds_fast_lookup(dev, ds, fl, pm, ue, me);
            if (r == 0 && me) continue;
            if (r == 1 && (fl & 0x01u) != 0u) continue;
            need_lock = true; break;
        }
        if (!need_lock) return;
    }
    bool hit = false;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        for (VkDescriptorSet ds : vs_img_ds) {
            const auto* dm = sm_find_ds_meta_locked(dev, ds);
            if (!dm) continue;
            if (dm->imgs_overflow) {
                if (!dx12_bar) { hit = true; break; }
                continue;
            }
            for (SmImage* im : dm->imgs) {
                for (const auto& j : scb->wave_rt_jobs)
                    if (sm_wave_job_writes_img(j, im)) { hit = true; break; }
                if (hit) break;
            }
            if (hit) break;
        }
    }
    if (hit) {
        if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 200u)
            fprintf(stderr, "[WaveDiag] FLUSH_VS_IMG cb=%p jobs=%zu\n", (void*)scb, scb->wave_rt_jobs.size());
        sm_wave_flush_all(scb, 1u);
    }
}

static void sm_wave_emit_vs_runs(SmCommandBuffer* scb, const SmWaveStage1State& st,
                                 VkPipeline& last_vp, VkPipelineLayout& last_vpl, VkDescriptorSet last_sets[8]) {
    auto* dev = scb->dev;
    auto& S = dev->rast.slot(st.slot_id);
    const uint32_t max_pers_wgs = sm_get_persistent_wgs(dev);
    auto bind_vs_draw_state = [&](const SmBatchedDraw& d) {
        if (d.vs_pipe != last_vp) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_pipe);
            last_vp = d.vs_pipe;
        }
        bool layout_changed = (d.vs_layout != last_vpl);
        if (layout_changed) {
            last_vpl = d.vs_layout;
            for (int s = 0; s < 8; ++s) last_sets[s] = VK_NULL_HANDLE;
            if (d.vs_owner_pipe && d.vs_owner_pipe->vs_uses_bindless_heap && dev->rast.bindless_ds && d.sm_set_index < 15u) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                              d.sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
            }
        }
        uint32_t vs_umask = d.vs_owner_pipe ? d.vs_owner_pipe->vs_used_set_mask : 0xFFFFFFFFu;
        for (uint32_t s = 0; s < d.sm_set_index && s < 8u; ++s) {
            if ((d.app_set_mask & (1u << s)) && (vs_umask & (1u << s))) {
                if (layout_changed || d.app_sets[s] != last_sets[s] || d.app_dyn_cnt[s] > 0) {
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                                  s, 1, &d.app_sets[s], d.app_dyn_cnt[s],
                                                  d.app_dyn_cnt[s] ? d.app_dyn_off[s] : nullptr);
                    last_sets[s] = d.app_sets[s];
                }
            }
        }
        bool vs_upush = (!d.vs_owner_pipe || d.vs_owner_pipe->vs_uses_push_constants);
        bool vs_bpush = (d.vs_owner_pipe && d.vs_owner_pipe->vs_batched_push_ok);
        if (vs_upush && !vs_bpush && d.push_size > 0 && d.vs_pl && !d.vs_pl->push_ranges.empty()) {
            if (const uint8_t* dp = sm_bd_push_ptr(scb, d)) {
                for (const auto& pr : d.vs_pl->push_ranges) {
                    if (pr.offset < d.push_size) {
                        uint32_t sz = std::min(pr.size, d.push_size - pr.offset);
                        if (sz > 0)
                            dev->fn.CmdPushConstants(scb->real_cb, d.vs_layout, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, dp + pr.offset);
                    }
                }
            }
        }
    };
    if (g_sm_diag_en) g_sm_prof.vs_runs_total.fetch_add(st.vs_runs.size(), std::memory_order_relaxed);
    for (const auto& run : st.vs_runs) {
        const auto& d0 = *st.dptrs[run.r0];
        bind_vs_draw_state(d0);
        if (run.ws_vs_idx != 0xFFFFFFFFu) {
            uint32_t ctrl_slot = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
            auto* ctrl_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + ctrl_slot * sizeof(SmVsParamsUBO));
            SmVsParamsUBO tmp{};
            tmp.vs_pad[0] = (run.len & 0xFFFFu) | (run.ws_vs_idx << 16u);
            tmp.vs_pad[1] = st.meta_base + run.r0;
            memcpy(ctrl_ubo, &tmp, offsetof(SmVsParamsUBO, vs_dyn_ubo_off) + sizeof(tmp.vs_dyn_ubo_off));
            uint32_t vs_dyn_off = ctrl_slot * (uint32_t)sizeof(SmVsParamsUBO);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d0.vs_layout,
                                          d0.sm_set_index, 1, &d0.vs_ds, 1, &vs_dyn_off);
            if ((st.any_ind || st.use_mega_idx_reuse) && st.vs_runs.size() == 1u) {
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_MEGA_VS_IND * 4u);
            } else {
                uint32_t vs_cap = max_pers_wgs * 2u;
                uint32_t min_run_wgs = (st.vs_runs.size() >= 16u) ? 32u :
                                       ((st.vs_runs.size() >= 6u) ? 64u : std::max<uint32_t>(78u, max_pers_wgs / 2u));
                uint32_t ind_cap = std::min<uint32_t>(vs_cap, std::max<uint32_t>(min_run_wgs, run.len * 16u));
                uint32_t vs_wgs = st.any_ind ? ind_cap : std::min<uint32_t>(vs_cap, std::max<uint32_t>(1u, (run.verts + 127u) / 128u));
                dev->fn.CmdDispatch(scb->real_cb, vs_wgs, 1, 1);
            }
        } else if (st.any_ind) {
            emit_pure_compute_barrier(scb);
            static const uint32_t kZ = 0u;
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_MEGA_VS_BASE * 4u, 4u, &kZ);
            sm_cb_mark_xfer(scb);
            emit_compute_barrier(scb);
            uint32_t ctrl_slot = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
            auto* ctrl_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + ctrl_slot * sizeof(SmVsParamsUBO));
            SmVsParamsUBO tmp{};
            tmp.vs_pad[0] = (run.len & 0xFFFFu);
            tmp.vs_pad[1] = st.meta_base + run.r0;
            memcpy(ctrl_ubo, &tmp, offsetof(SmVsParamsUBO, vs_dyn_ubo_off) + sizeof(tmp.vs_dyn_ubo_off));
            uint32_t vs_dyn_off = ctrl_slot * (uint32_t)sizeof(SmVsParamsUBO);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d0.vs_layout,
                                          d0.sm_set_index, 1, &d0.vs_ds, 1, &vs_dyn_off);
            dev->fn.CmdDispatch(scb->real_cb, std::min(max_pers_wgs, 78u), 1, 1);
        } else {
            for (uint32_t i = run.r0; i < run.r0 + run.len; ++i) {
                const auto& d = *st.dptrs[i];
                if (i > run.r0) bind_vs_draw_state(d);
                if ((st.is_nanite || st.need_mat_slots) && d.vs_owner_pipe &&
                    (d.vs_owner_pipe->vs_batched_push_ok || d.vs_owner_pipe->vs_bindless_ok)) {
                    reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->vs_pad[1] = st.bp_base + i;
                }
                uint32_t vs_dyn_off = d.vs_slot * (uint32_t)sizeof(SmVsParamsUBO);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                              d.sm_set_index, 1, &d.vs_ds, 1, &vs_dyn_off);
                dev->fn.CmdDispatch(scb->real_cb, (d.total_verts + 127u) / 128u, 1, 1);
            }
        }
    }
    scb->comp_state_dirty = true;
}

uint32_t sm_discard_peel_layers() {
    const uint32_t kDiscardPeels = sm_config().discard_peels;
    return kDiscardPeels;
}
uint32_t sm_clamp_kdp_to_vis(uint32_t want_k, uint32_t W, uint32_t H, uint64_t vis_cap_px, uint32_t max_k) {
    if (W == 0u || H == 0u) return 1u;
    uint64_t px = (uint64_t)W * (uint64_t)H;
    uint32_t max_fit = (uint32_t)std::min<uint64_t>((uint64_t)max_k, vis_cap_px / px);
    return std::max<uint32_t>(1u, std::min<uint32_t>(want_k, max_fit));
}

static bool sm_wave_prep_fip_one(SmCommandBuffer* scb, SmDrawBatch& B, SmWaveStage1State& st,
                                 std::vector<VkDescriptorSet>& out_vs_img_ds) {
    if (!B.active || B.draws.empty() || B.slot_id == 0u) return false;
    auto* dev = scb->dev;
    auto& S = dev->rast.slot(B.slot_id);
    const bool mdi_compact = (B.is_mdi_gpu_compact && B.draws.size() == 1u && B.mdi_draw_count > 1u &&
                              dev->rast.mdi_compact_pipe != VK_NULL_HANDLE);
    const uint32_t K = mdi_compact ? B.mdi_draw_count : (uint32_t)B.draws.size();
    const uint32_t K_cpu = (uint32_t)B.draws.size();
    const uint32_t cap_tiles = S.tiles_x * S.tiles_y;
    const uint32_t max_pers_wgs = sm_get_persistent_wgs(dev);
    const uint32_t pmask = sm_get_pers_mask(dev);
    const bool pers_mega = (pmask & 0x01u) != 0u;
    const bool is_single_small = (!B.is_indirect && !B.fs_has_discard && K == 1u && B.draws[0].total_tris <= 24u);
    const bool batch_has_fs = (B.fs_owner_pipe && B.fs_owner_pipe->fs_comp_pipe != VK_NULL_HANDLE);
    const uint32_t fine_dop = sm_rflag_depth_op(B.fine_rflags);
    static const bool kNoDirectDepth = (sm_config().no_direct_depth);
    const bool direct_depth_only = (!kNoDirectDepth && sm_get_raster_path_mode() != SmRasterPathMode::REFERENCE &&
                                    !is_single_small && (B.is_indirect || B.accum_tris >= 64u) &&
                                    !batch_has_fs && !B.is_blend_peel && !B.fs_has_discard &&
                                    !B.eff_stest && B.eff_dwrite && B.dep_img != nullptr &&
                                    (!B.dep_img->linear_aliased || B.dep_img->row_stride_px == B.W) &&
                                    (B.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u && (B.fine_rflags2 & SM_FINE_F2_DIRECT_DEPTH_WRITE) == 0u &&
                                    (fine_dop == 1u || fine_dop == 3u || fine_dop == 4u || fine_dop == 6u) &&
                                    (uint64_t)B.W * (uint64_t)B.H <= 16384ULL);
    const bool batch_early_stn = ((B.stn_flags & 1u) != 0u) && !direct_depth_only && batch_has_fs;
    if (!pers_mega || is_single_small || direct_depth_only || B.is_blend_peel || batch_early_stn) return false;

    const uint32_t kDiscardPeelsColor = sm_discard_peel_layers();
    static const bool kSinglePassPeel = (!sm_config().no_sp_peel);
    static const bool kNoEqualKdp1    = (sm_config().no_equal_kdp1);
    const bool equal_disc_1lay = (!kNoEqualKdp1 && B.fs_has_discard && batch_has_fs &&
                                  !B.eff_dwrite && ((B.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && fine_dop == 2u);
    const uint64_t vis_cap_px = S.vis_cap_px ? S.vis_cap_px : ((uint64_t)S.cur_w * (uint64_t)S.cur_h);
    const int stn_wo_mode = sm_stn_writeonly_mode(B.eff_stest, B.stn_front_cfg, B.stn_back_cfg);
    const bool m5_dop_ok = ((B.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && (fine_dop == 1u || fine_dop == 3u || fine_dop == 4u || fine_dop == 6u);
    const bool m5_vis_one = B.has_col_rt;
    bool use_mode5_atest = (sm_mode5_enabled() && dev->has_bda && B.fs_has_discard && batch_has_fs && !equal_disc_1lay &&
                            B.eff_dwrite && m5_dop_ok && (B.fine_rflags & SM_RFLAG_MSAA_2X_PACKED) == 0u &&
                            (B.fs_extra_cfg & 1024u) == 0u &&
                            S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL &&
                            B.fs_owner_pipe->fs_mode5_atest_ok && !B.fs_owner_pipe->fs_writes_depth &&
                            !B.fs_owner_pipe->fs_sem.has_side_effects() &&
                            (m5_vis_one ? ((stn_wo_mode == 0 || stn_wo_mode == 1) && ((uint64_t)B.W * (uint64_t)B.H <= vis_cap_px))
                                        : (stn_wo_mode == 0)));
    if (use_mode5_atest) {
        VkPipeline m5p = sm_get_fs_mode_pipe(dev, B.fs_owner_pipe, 5u, false);
        if (m5p == VK_NULL_HANDLE || m5p == B.fs_owner_pipe->fs_comp_pipe) use_mode5_atest = false;
    }
    const uint32_t kDP = (B.fs_has_discard && batch_has_fs && !equal_disc_1lay && !use_mode5_atest)
                         ? sm_clamp_kdp_to_vis(kDiscardPeelsColor, B.W, B.H, vis_cap_px) : 1u;
    const bool use_sp_peel = !use_mode5_atest && B.fs_has_discard && batch_has_fs && !equal_disc_1lay && kSinglePassPeel && kDP <= 10u &&
                             ((uint64_t)kDP * (uint64_t)B.W * (uint64_t)B.H <= vis_cap_px);
    if (B.fs_has_discard && batch_has_fs && !equal_disc_1lay && !use_mode5_atest && !use_sp_peel) return false;

    bool any_side_fx = (B.fs_owner_pipe && B.fs_owner_pipe->fs_sem.has_side_effects());
    int32_t min_x = INT32_MAX, min_y = INT32_MAX, max_x = 0, max_y = 0;
    thread_local std::vector<VkDescriptorSet> fs_ds_list;
    thread_local std::vector<SmWaveFsDsRef> fs_buf_refs;
    fs_ds_list.clear();
    fs_buf_refs.clear();
    if (batch_has_fs) {
        const SmPipeline* fp = B.fs_owner_pipe;
        uint32_t fmask = fp ? fp->fs_used_set_mask : 0xFFu;
        uint32_t nbl = fp ? (fp->fs_used_set_mask & ~fp->fs_bindless_set_mask) : 0xFFu;
        for (uint32_t s = 0; s < 8u; ++s) {
            if ((B.fs_app_set_mask & (1u << s)) && (fmask & (1u << s))) {
                if (nbl & (1u << s)) {
                    sm_wave_push_u_ds(fs_ds_list, B.fs_app_sets[s]);
                    if (!(fp && fp->fs_batched_dyn_ubo_ok && s == fp->fs_dyn_ubo_set))
                        sm_wave_push_fs_ds_ref(fs_buf_refs, B.fs_app_sets[s], s, fp, B.fs_app_dyn_cnt[s], B.fs_app_dyn_off[s]);
                }
            }
        }
    }
    const bool fip_one_per_draw_du = (batch_has_fs && B.fs_owner_pipe && B.fs_owner_pipe->fs_batched_dyn_ubo_ok &&
                                      B.fs_owner_pipe->fs_dyn_ubo_set < 8u &&
                                      (B.fs_app_set_mask & (1u << B.fs_owner_pipe->fs_dyn_ubo_set)) != 0u &&
                                      (B.fs_owner_pipe->fs_bindless_set_mask & (1u << B.fs_owner_pipe->fs_dyn_ubo_set)) == 0u);
    for (uint32_t i = 0; i < K_cpu; ++i) {
        const auto& d = B.draws[i];
        if (d.sc_x0 < min_x) min_x = d.sc_x0;
        if (d.sc_y0 < min_y) min_y = d.sc_y0;
        if (d.sc_x1 > max_x) max_x = d.sc_x1;
        if (d.sc_y1 > max_y) max_y = d.sc_y1;
        if (d.vs_owner_pipe) {
            if (d.vs_owner_pipe->vs_reads_img) {
                uint32_t vm = d.vs_owner_pipe->vs_used_set_mask & d.app_set_mask;
                for (uint32_t s = 0; s < 8u && vm; ++s)
                    if (vm & (1u << s)) sm_wave_push_u_ds(out_vs_img_ds, d.app_sets[s]);
            }
            if (d.vs_owner_pipe->vs_has_side_effects || d.vs_owner_pipe->bda_write_mode != 0u) any_side_fx = true;
        }
        if (fip_one_per_draw_du) {
            uint32_t du_s = B.fs_owner_pipe->fs_dyn_ubo_set;
            if (d.app_set_mask & (1u << du_s))
                sm_wave_push_fs_ds_ref(fs_buf_refs, B.fs_app_sets[du_s], du_s, B.fs_owner_pipe, d.app_dyn_cnt[du_s], d.app_dyn_off[du_s]);
        }
        if (batch_has_fs && B.fs_owner_pipe->fs_bindless_ok) {
            uint32_t bm = B.fs_owner_pipe->fs_bindless_set_mask & d.app_set_mask;
            for (uint32_t s = 0; s < 8u && bm; ++s) {
                if (bm & (1u << s)) {
                    sm_wave_push_u_ds(fs_ds_list, d.app_sets[s]);
                    sm_wave_push_fs_ds_ref(fs_buf_refs, d.app_sets[s], s, B.fs_owner_pipe, d.app_dyn_cnt[s], d.app_dyn_off[s]);
                }
            }
        }
    }
    if (any_side_fx) return false;
    sm_wave_check_vs_img_hazards(scb, out_vs_img_ds);
    if (batch_has_fs && !scb->wave_rt_jobs.empty()) sm_wave_check_vs_img_hazards(scb, fs_ds_list);

    bool can_hopper_fip = !mdi_compact && dev->hopper.ready && dev->hopper.fn_fused_ip &&
                          dev->rast.mega_ind_bda_ptr != nullptr && K <= 2048u;
    if (can_hopper_fip && B.is_indirect) {
        for (uint32_t i = 0; i < K_cpu; ++i) {
            const auto& d = B.draws[i];
            if (d.ind_w_off != 0xFFFFFFFFu &&
                (d.ind_buf_bda == 0ULL || (d.count_w_off != 0xFFFFFFFFu && d.cnt_buf_bda == 0ULL))) {
                can_hopper_fip = false; break;
            }
        }
    }
    // v2.0 Step 4.2 / Strike 5.9: O(K) already-sorted check + 16B key-pair sort (10x faster than field-by-field compare!)
    static const bool kNoVsSort = (sm_config().no_vs_sort);
    st.dptrs.resize(K_cpu);
    for (uint32_t i = 0; i < K_cpu; ++i) st.dptrs[i] = &B.draws[i];
    if (!mdi_compact && !kNoVsSort && K >= 4u && (!batch_has_fs || fine_dop == 1u || fine_dop == 4u)) {
        bool already_sorted = true;
        if (can_hopper_fip) {
            uint64_t prev_k = st.dptrs[0]->vs_run_key;
            for (uint32_t i = 1u; i < K; ++i) {
                uint64_t cur_k = st.dptrs[i]->vs_run_key;
                if (cur_k < prev_k) { already_sorted = false; break; }
                prev_k = cur_k;
            }
        } else {
            already_sorted = false;
        }
        if (!already_sorted) {
            if (can_hopper_fip) {
                struct KeyIdx { uint64_t key; uint32_t idx; };
                thread_local std::vector<KeyIdx> ki;
                ki.resize(K);
                for (uint32_t i = 0; i < K; ++i) ki[i] = {st.dptrs[i]->vs_run_key, i};
                std::stable_sort(ki.begin(), ki.end(), [](const KeyIdx& a, const KeyIdx& b) { return a.key < b.key; });
                for (uint32_t i = 0; i < K; ++i) st.dptrs[i] = &B.draws[ki[i].idx];
            } else {
                const uint8_t* pbase_w1 = scb->batch_push_pool.empty() ? nullptr : scb->batch_push_pool.data();
                std::stable_sort(st.dptrs.begin(), st.dptrs.end(), [pbase_w1](const SmBatchedDraw* a, const SmBatchedDraw* b) {
                    if (a->ind_prep_ds != b->ind_prep_ds) return a->ind_prep_ds < b->ind_prep_ds;
                    return sm_vs_run_less(*a, *b, pbase_w1);
                });
            }
        }
        if (!B.is_indirect) {
            uint32_t cv_cur = 0u, ts_cur = 0u;
            for (uint32_t i = 0; i < K; ++i) {
                auto& d = *const_cast<SmBatchedDraw*>(st.dptrs[i]);
                if (d.clip_vert_base != cv_cur) {
                    d.clip_vert_base = cv_cur;
                    reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->clip_vert_base = cv_cur;
                }
                d.tri_setup_base = ts_cur;
                cv_cur += d.total_verts;
                ts_cur += d.total_tris;
            }
        }
    }

    if (g_sm_prof_en) {
        g_sm_prof.mega_batches.fetch_add(1, std::memory_order_relaxed);
        g_sm_prof.mega_draws_merged.fetch_add(K, std::memory_order_relaxed);
        if (B.fs_owner_pipe && B.fs_owner_pipe->fs_bindless_ok)
            g_sm_prof.bindless_draws.fetch_add(K, std::memory_order_relaxed);
    }

    bool need_fs_mat = (B.fs_owner_pipe && (B.fs_owner_pipe->fs_batched_push_ok ||
                                            B.fs_owner_pipe->fs_batched_dyn_ubo_ok ||
                                            B.fs_owner_pipe->fs_bindless_ok));
    bool any_vs_push = false, any_vs_bl = false;
    for (uint32_t i = 0; i < K_cpu; ++i) {
        const SmPipeline* vp = st.dptrs[i]->vs_owner_pipe;
        if (vp && vp->vs_batched_push_ok) any_vs_push = true;
        if (vp && vp->vs_bindless_ok) any_vs_bl = true;
        if (any_vs_push && any_vs_bl) break;
    }
    bool need_mat_slots = need_fs_mat || any_vs_push || any_vs_bl;
    const bool mdi_shared_bp = (mdi_compact && !batch_has_fs && need_mat_slots);
    uint32_t bp_base = 0u;
    bool copy_push_cfg = false, copy_dyn_cfg = false, copy_bl_mat_cfg = false;
    if (need_mat_slots) {
        bp_base = sm_alloc_ring_range(dev->rast.batch_meta_cursor, mdi_shared_bp ? 1u : K, SmRasterEngine::MAX_DRAWS_IN_FLIGHT);
        bool copy_push = any_vs_push || (B.fs_owner_pipe && B.fs_owner_pipe->fs_batched_push_ok);
        bool copy_dyn  = (B.fs_owner_pipe && B.fs_owner_pipe->fs_batched_dyn_ubo_ok);
        bool copy_fs_bl = (B.fs_owner_pipe && B.fs_owner_pipe->fs_bindless_ok);
        copy_push_cfg = copy_push;
        copy_dyn_cfg = copy_dyn;
        copy_bl_mat_cfg = (copy_fs_bl || any_vs_bl);
        for (uint32_t i = 0; i < K_cpu; ++i) {
            const auto& d = *st.dptrs[i];
            if (copy_push && d.push_size > 0) {
                if (const uint8_t* dp = sm_bd_push_ptr(scb, d))
                    memcpy((uint8_t*)dev->rast.batch_push_ptr + (size_t)(bp_base + i) * 128u, dp, std::min(d.push_size, 128u));
            }
            if (copy_dyn)
                dev->rast.batch_dyn_off_ptr[bp_base + i] = d.fs_dyn_ubo_byte_off;
            bool copy_vs_bl = (d.vs_owner_pipe && d.vs_owner_pipe->vs_bindless_ok);
            if (const SmBindlessMatEntry* mp = sm_bd_mat_ptr(scb, d)) {
                if (copy_vs_bl) memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), mp, sizeof(SmBindlessMatEntry));
                else if (copy_fs_bl) memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), mp, offsetof(SmBindlessMatEntry, vs_ubo_lo));
            }
        }
        if (B.fs_owner_pipe) {
            auto* fup = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO));
            fup->batch_push_base = bp_base;
            if (B.fs_ubo_cpu.vert_stride_vec4 != B.vert_stride_vec4) {
                fup->vert_stride_vec4 = B.vert_stride_vec4;
                B.fs_ubo_cpu.vert_stride_vec4 = B.vert_stride_vec4;
            }
        }
    } else if (B.fs_owner_pipe && B.fs_ubo_cpu.vert_stride_vec4 != B.vert_stride_vec4) {
        reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO))->vert_stride_vec4 = B.vert_stride_vec4;
        B.fs_ubo_cpu.vert_stride_vec4 = B.vert_stride_vec4;
    }

    uint32_t meta_base = sm_alloc_ring_range(dev->rast.mega_meta_cursor, K, SmRasterEngine::MAX_DRAWS_IN_FLIGHT);
    const bool can_idx_reuse = !mdi_compact && sm_idx_reuse_enabled(dev, B.slot_id);
    bool any_idx_elig = false;
    uint32_t idx_elig_tris = 0u;
    // v2.0 Step 4.3 / Strike 5.9: Hoist random vs_ubo_ptr stride patches OUT of sequential WC mega_meta_ptr stream!
    for (uint32_t i = 0; i < K_cpu; ++i) {
        const auto& d = *st.dptrs[i];
        if (d.vs_owner_pipe && d.vs_owner_pipe->vert_stride_vec4 != B.vert_stride_vec4) {
            reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->vert_stride_vec4 = B.vert_stride_vec4;
        }
    }
    for (uint32_t i = 0; i < K_cpu; ++i) {
        const auto& d = *st.dptrs[i];
        SmMegaDrawMeta mm{};
        mm.ind_w_off       = d.ind_w_off;      mm.count_w_off     = d.count_w_off;
        mm.draw_idx        = d.draw_idx;       mm.vs_ubo_slot     = d.vs_slot;
        mm.indexed         = d.indexed;        mm.topo_code       = d.topo_code;
        mm.bin_rflags      = d.bin_rflags;
        mm.bin_rflags2     = d.bin_rflags2 | (B.fs_has_discard ? 4u : 0u);
        mm.vp_x            = d.vp.x;           mm.vp_y            = d.vp.y;
        mm.vp_w            = d.vp.width;       mm.vp_h            = d.vp.height;
        mm.vp_min_d        = d.vp.minDepth;    mm.vp_max_d        = d.vp.maxDepth;
        mm.sc_x0           = d.sc_x0;          mm.sc_y0           = d.sc_y0;
        mm.sc_x1           = d.sc_x1;          mm.sc_y1           = d.sc_y1;
        mm.dbias_const     = d.dbias_const;    mm.dbias_slope     = d.dbias_slope; mm.dbias_clamp = d.dbias_clamp;
        mm.min_db          = d.min_db;         mm.max_db          = d.max_db;
        mm.total_verts     = d.total_verts;    mm.total_tris      = d.total_tris;
        mm.tris_per_inst   = std::max(d.tris_per_inst, 1u);
        mm.verts_per_inst  = std::max(d.verts_per_inst, 1u);
        mm.clip_vert_base  = d.clip_vert_base; mm.tri_setup_base  = d.tri_setup_base;
        mm.tri_prefix_end  = d.tri_setup_base + d.total_tris;
        mm.vert_prefix_end = d.clip_vert_base + d.total_verts;
        mm.mat_meta_slot   = bp_base + i;
        memcpy(dev->rast.mega_meta_ptr + (meta_base + i), &mm, sizeof(SmMegaDrawMeta));
    }
    if (!mdi_compact && dev->rast.mega_ind_bda_ptr) {
        uint64_t* bda_dst = dev->rast.mega_ind_bda_ptr + (size_t)meta_base * 2u;
        for (uint32_t i = 0; i < K_cpu; ++i) {
            const auto& d = *st.dptrs[i];
            bda_dst[(size_t)i * 2u + 0u] = d.ind_buf_bda;
            bda_dst[(size_t)i * 2u + 1u] = d.cnt_buf_bda;
        }
    }
    if (can_idx_reuse) {
        for (uint32_t i = 0; i < K_cpu; ++i) {
            const auto& d = *st.dptrs[i];
            bool d_elig = (d.indexed != 0u && d.idx_bda != 0ULL && d.idx_type_code != 0u &&
                           d.topo_code <= 2u && !(d.topo_code == 2u && d.idx_prim_restart));
            if (d_elig) { any_idx_elig = true; idx_elig_tris += d.total_tris; }
            SmMegaIdxMeta im{};
            im.idx_bda_lo = (uint32_t)(d.idx_bda & 0xFFFFFFFFULL); im.idx_bda_hi = (uint32_t)(d.idx_bda >> 32);
            im.idx_byte_off = d.idx_byte_off; im.first_index = d.idx_first;
            im.flags = ((uint32_t)d.idx_type_code & 3u) | (d.idx_prim_restart ? 4u : 0u) | (d_elig ? 8u : 0u);
            im.min_idx = d.idx_bda_epoch; im.span = d.idx_cache_gen; im.max_elem = d.idx_max_elem;
            memcpy(dev->rast.mega_idx_ptr + (meta_base + i), &im, sizeof(SmMegaIdxMeta));
        }
    }
    const bool use_mega_idx_reuse = can_idx_reuse && any_idx_elig && (B.is_indirect || idx_elig_tris >= 128u);

    auto same_vs_run = [&](const SmBatchedDraw& a, const SmBatchedDraw& b) -> bool { return sm_vs_run_same(a, b, scb->batch_push_pool.empty() ? nullptr : scb->batch_push_pool.data()); };
    uint32_t num_ws_vs_runs = 0u;
    st.vs_runs.clear();
    st.vs_runs.reserve(16);
    if (mdi_compact) {
        st.vs_runs.push_back({0u, K, 0u, 0u});
        num_ws_vs_runs = 1u;
    } else {
        for (uint32_t i = 0; i < K; ) {
            uint32_t j = i + 1u;
            uint32_t rv = st.dptrs[i]->total_verts;
            while (j < K && same_vs_run(*st.dptrs[i], *st.dptrs[j])) { rv += st.dptrs[j]->total_verts; ++j; }
            uint32_t len = j - i;
            uint32_t ws_idx = 0xFFFFFFFFu;
            if ((B.is_indirect || use_mega_idx_reuse || len >= 2u) && num_ws_vs_runs < SM_DC_WS_MEGA_VS_MAX) ws_idx = num_ws_vs_runs++;
            st.vs_runs.push_back({i, len, rv, ws_idx});
            i = j;
        }
    }

    // Emit Stage 1A (GPU MDI Compaction / FusedIP / Reset+IndPrep+IdxScan) WITHOUT trailing barrier!
    bool hopper_fip_done = false;
    bool used_xfer = false;
    if (mdi_compact) {
        const auto& d0_c = *st.dptrs[0];
        uint32_t topo_c = d0_c.topo_code & 0xFFu;
        uint32_t icp_c  = (d0_c.topo_code >> 8u) & 0xFFu;
        uint32_t pcfg   = (B.mdi_indexed ? 1u : 0u) |
                          ((topo_c & 0xFFu) << 1u) |
                          ((icp_c & 0xFFu) << 9u) |
                          ((copy_push_cfg && !mdi_shared_bp) ? (1u << 17u) : 0u) |
                          ((copy_dyn_cfg && !mdi_shared_bp) ? (1u << 18u) : 0u) |
                          ((copy_bl_mat_cfg && !mdi_shared_bp) ? (1u << 19u) : 0u) |
                          (B.fs_has_discard ? (1u << 20u) : 0u) |
                          (mdi_shared_bp ? (1u << 21u) : 0u);
        uint32_t mdi_gen = dev->rast.mdi_gen_cursor.fetch_add(1u, std::memory_order_relaxed);
        if (mdi_gen == 0u) mdi_gen = dev->rast.mdi_gen_cursor.fetch_add(1u, std::memory_order_relaxed);
        struct {
            uint64_t ind_bda, count_bda, mega_meta_bda, vs_ubo_bda, tile_count_bda, disp_cmds_bda;
            uint64_t batch_push_bda, batch_dyn_bda, bindless_mat_bda;
            uint32_t meta_base, vslot_base, bp_base, mdi_count, mdi_base_draw_id, ind_stride_words;
            uint32_t packed_cfg, max_draw_verts, max_draw_tris, meta_idx, mdi_gen;
        } mpc = {
            B.mdi_ind_bda, B.mdi_cnt_bda, dev->rast.mega_meta_bda, dev->rast.vs_ubo_bda,
            S.tile_count_bda, S.ind_disp_bda,
            dev->rast.batch_push_bda, dev->rast.batch_dyn_off_bda, dev->rast.bindless_mat_bda,
            meta_base, B.mdi_vslot_base, bp_base, K, B.mdi_base_draw_id, B.mdi_stride_words,
            pcfg, B.extra_v_base, B.extra_t_base, cap_tiles, mdi_gen
        };
        uint32_t mdi_ctas = (K >= 256u && dev->pd && dev->pd->profile.persistent_wgs >= 32u)
                          ? std::min<uint32_t>((K + 255u) >> 8u, 8u) : 1u;
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.mdi_compact_pipe);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.mdi_compact_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(mpc), &mpc);
        dev->fn.CmdDispatch(scb->real_cb, mdi_ctas, 1u, 1u);
        hopper_fip_done = true;
    } else if (can_hopper_fip && (B.is_indirect || use_mega_idx_reuse)) {
        uint32_t fip_flags = (use_mega_idx_reuse ? 1u : 0u) | ((B.fs_has_discard && !use_mode5_atest) ? 2u : 0u) | (B.is_indirect ? 4u : 0u);
        hopper_fip_done = sm_hopper_try_fused_indprep_idxscan(
            scb, meta_base, K, B.extra_v_base, B.extra_t_base, cap_tiles, num_ws_vs_runs, 0u, fip_flags, B.slot_id);
    }
    if (!hopper_fip_done) {
        if (!B.is_indirect) {
            if (S.direct_reset_ds) {
                uint32_t rflags_rst = ((B.fs_has_discard && !use_mode5_atest) ? 1u : 0u) | 2u;
                struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } rpc = {
                    0u, 0u, cap_tiles, rflags_rst, 0u, B.accum_verts, B.accum_tris,
                    0xFFFFFFFFu, 0u, 0xFFFFFFF9u, num_ws_vs_runs
                };
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &S.direct_reset_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
                dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
            } else {
                if (scb->cb_comp_for_xfer) emit_compute_barrier(scb);
                static const uint32_t kZeroMeta[2] = {0u, 0u};
                static const uint32_t kZeroActiveAndBatch[8] = {0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
                dev->fn.CmdUpdateBuffer(scb->real_cb, S.tile_count_buf, (VkDeviceSize)cap_tiles * 4, 8, kZeroMeta);
                dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, 32, 32, kZeroActiveAndBatch);
                uint32_t ws_init[32] = {0u};
                ws_init[SM_DC_MEGA_TOTAL_TRIS - SM_DC_WS_BASE] = B.accum_tris;
                ws_init[SM_DC_MEGA_TOTAL_VERTS - SM_DC_WS_BASE] = B.accum_verts;
                ws_init[SM_DC_PERS_TILE_IND - SM_DC_WS_BASE + 1u] = 1u;
                ws_init[SM_DC_PERS_TILE_IND - SM_DC_WS_BASE + 2u] = 1u;
                dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_BASE * 4u, 128u, ws_init);
                if (num_ws_vs_runs > 0u) {
                    static const uint32_t kZeroVsCurs[SM_DC_WS_MEGA_VS_MAX] = {0u};
                    dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_MEGA_VS_BASE * 4u, num_ws_vs_runs * 4u, kZeroVsCurs);
                }
                if (B.fs_has_discard) {
                    sm_zero_peel_hdrs_buf(dev, scb->real_cb, S.ind_disp_buf);
                }
                sm_cb_mark_xfer(scb);
                used_xfer = true;
            }
        } else {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
            for (uint32_t r0 = 0; r0 < K; ) {
                VkDescriptorSet run_ds = VK_NULL_HANDLE;
                uint32_t r1 = r0;
                while (r1 < K) {
                    VkDescriptorSet ds_i = st.dptrs[r1]->ind_prep_ds;
                    if (ds_i != VK_NULL_HANDLE) { if (!run_ds) run_ds = ds_i; else if (ds_i != run_ds) break; }
                    ++r1;
                }
                if (!run_ds) for (uint32_t q = 0; q < K; ++q) if (st.dptrs[q]->ind_prep_ds) { run_ds = st.dptrs[q]->ind_prep_ds; break; }
                if (r0 > 0u) emit_pure_compute_barrier(scb);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &run_ds, 0, nullptr);
                struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } ipc = {
                    meta_base, r1 - r0, cap_tiles, 0u, 0u, B.extra_v_base, B.extra_t_base,
                    0xFFFFFFFFu, r0, 0xFFFFFFFAu, (r0 == 0u) ? num_ws_vs_runs : 0u
                };
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
                dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
                r0 = r1;
            }
        }
        if (use_mega_idx_reuse) {
            if (used_xfer) { emit_compute_barrier(scb); used_xfer = false; }
            else emit_pure_compute_barrier(scb);
            uint32_t scan_wgs = std::clamp<uint32_t>((K + 3u) / 4u, 1u, max_pers_wgs);
            SmIdxScanPC spc = { 1u, meta_base, K, scan_wgs, B.extra_v_base, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pl, 0, 1, &S.idx_scan_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.idx_scan_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
            dev->fn.CmdDispatch(scb->real_cb, scan_wgs, 1, 1);
        }
    }

    // Build Stage 2 SmWaveRtJob
    st.is_nanite = false;
    st.any_ind = B.is_indirect;
    st.use_mega_idx_reuse = use_mega_idx_reuse;
    st.need_mat_slots = need_mat_slots;
    st.used_xfer = used_xfer;
    st.can_defer_rt = !(B.fs_owner_pipe && B.fs_owner_pipe->fs_sem.has_side_effects());
    st.slot_id = B.slot_id;
    st.meta_base = meta_base;
    st.bp_base = bp_base;
    st.K = K;

    const auto& d0 = *st.dptrs[0];
    bool uni_state = true;
    bool uber_ok = !B.fs_has_discard;
    bool dpx_bin_ok = true;
    bool all_dd_ok = true;
    for (uint32_t i = 0; i < K_cpu; ++i) {
        const auto& di = *st.dptrs[i];
        if (i > 0u && uni_state) {
            if (di.bin_rflags != d0.bin_rflags || di.bin_rflags2 != d0.bin_rflags2 ||
                di.sc_x0 != d0.sc_x0 || di.sc_y0 != d0.sc_y0 || di.sc_x1 != d0.sc_x1 || di.sc_y1 != d0.sc_y1 ||
                di.vp.x != d0.vp.x || di.vp.y != d0.vp.y || di.vp.width != d0.vp.width || di.vp.height != d0.vp.height ||
                di.vp.minDepth != d0.vp.minDepth || di.vp.maxDepth != d0.vp.maxDepth ||
                di.dbias_const != d0.dbias_const || di.dbias_slope != d0.dbias_slope || di.dbias_clamp != d0.dbias_clamp ||
                di.min_db != d0.min_db || di.max_db != d0.max_db) uni_state = false;
        }
        uint32_t topo = (di.bin_rflags >> 8u) & 7u;
        if (dpx_bin_ok && (topo > 2u || (di.bin_rflags & (65536u | 131072u)) != 0u ||
                           (di.bin_rflags & 1572864u) == 1572864u ||
                           (di.bin_rflags2 & (8u | 16u | 131072u | 262144u)) != 0u)) dpx_bin_ok = false;
        if (uber_ok && (topo > 2u || (di.bin_rflags & (65536u | 131072u)) != 0u ||
                        (di.bin_rflags & 1572864u) == 1572864u ||
                        ((di.bin_rflags2 >> 5u) & 0xFu) != 0u || ((di.bin_rflags2 >> 19u) & 7u) != 0u ||
                        (di.bin_rflags2 & 131072u) != 0u)) uber_ok = false;
        if (all_dd_ok && ((di.bin_rflags & 8u) == 0u || ((di.bin_rflags >> 4u) & 7u) != fine_dop ||
                          (di.bin_rflags2 & (1u | 2048u)) != 0u)) all_dd_ok = false;
    }
    static const bool kNoDirectDepthCurast = (sm_config().no_direct_depth_curast);
    bool can_fuse_dep = (!batch_has_fs && B.eff_dwrite && B.dep_img != nullptr &&
                         (B.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u && (fine_dop == 1u || fine_dop == 3u || fine_dop == 4u || fine_dop == 6u));
    uint32_t fuse_bits = sm_fine_fuse_depth_bits(can_fuse_dep, B.can_use_hiz);
    bool skip_curast_ts = (can_fuse_dep && !B.eff_stest && !B.fs_has_discard);
    bool direct_depth_curast = (!kNoDirectDepthCurast && skip_curast_ts && all_dd_ok &&
                                (B.fine_rflags & SM_RFLAG_DEPTH_BOUNDS_EN) == 0u && (B.fine_rflags2 & SM_FINE_F2_LATE_Z) == 0u);
    auto& J = st.rt_job;
    J = SmWaveRtJob{};
    J.is_nanite = false;
    J.is_indirect = B.is_indirect;
    J.is_discard = B.fs_has_discard;
    J.use_mega_idx_reuse = use_mega_idx_reuse;
    J.can_fuse_dep = can_fuse_dep;
    J.do_hiz = B.eff_dwrite && B.can_use_hiz;
    J.eff_dwrite = B.eff_dwrite;
    J.can_use_hiz = B.can_use_hiz;
    J.has_fs = batch_has_fs;
    J.dpx_bin_ok = dpx_bin_ok;
    J.uber_ok = uber_ok;
    J.use_sp_peel = use_sp_peel;
    J.slot_id = B.slot_id;
    J.meta_base = meta_base;
    J.K = K;
    J.M = 1u;
    J.total_tris = B.accum_tris;
    J.vert_stride_vec4 = B.vert_stride_vec4;
    J.W = B.W; J.H = B.H; J.tx = B.tx; J.ty = B.ty; J.cap_tiles = cap_tiles;
    J.extra_v_base = B.extra_v_base; J.extra_t_base = B.extra_t_base;
    J.b_fl  = uni_state ? d0.bin_rflags : B.fine_rflags;
    J.b_fl2 = (uni_state ? (d0.bin_rflags2 | 65536u) : 0u) | 32768u |
              (B.fs_has_discard ? 4u : 0u) |
              (use_mega_idx_reuse ? 4194304u : 0u) |
              (skip_curast_ts ? 67108864u : 0u) |
              (direct_depth_curast ? (0x10000000u | (J.do_hiz ? 0x20000000u : 0u)) : 0u);
    J.fine_rflags = B.fine_rflags;
    J.fine_rflags2 = B.fine_rflags2;
    J.fuse_bits = fuse_bits;
    J.fine_pm = use_sp_peel ? 4u : 0u;
    J.kDP = kDP;
    J.mode5_atest = use_mode5_atest;
    J.mode5_vis   = use_mode5_atest && m5_vis_one;
    J.num_lay_passes = (use_mode5_atest && m5_vis_one) ? 2u : 1u;
    const bool single_ovf_ok = !use_mode5_atest && use_sp_peel && B.fs_has_discard && batch_has_fs &&
                               (B.is_indirect || B.accum_tris > kDP) &&
                               sm_sp_ovf_fits(S, B.tx * B.ty, false, false, kDP);
    static const bool kNoOptV31MegaDoa = (sm_config().no_opt_v31_mega_doa);
    const bool greater_wins_m = (fine_dop == 4u || fine_dop == 6u);
    const bool depth_only_atomic_m = !kNoOptV31MegaDoa && use_sp_peel && B.fs_has_discard && batch_has_fs &&
                                     !B.has_col_rt && B.eff_dwrite && !B.eff_stest &&
                                     (fine_dop == 1u || fine_dop == 3u || fine_dop == 4u || fine_dop == 6u) &&
                                     (!B.fs_owner_pipe || !B.fs_owner_pipe->fs_sem.has_side_effects());
    J.depth_only_atomic = depth_only_atomic_m;
    J.sp_ovf_ok = single_ovf_ok;
    J.min_db = B.min_db; J.max_db = B.max_db;
    J.vp0 = d0.vp;
    J.sc_x0 = d0.sc_x0; J.sc_y0 = d0.sc_y0; J.sc_x1 = d0.sc_x1; J.sc_y1 = d0.sc_y1;
    J.dbias_const = d0.dbias_const; J.dbias_slope = d0.dbias_slope; J.dbias_clamp = d0.dbias_clamp; J.line_width = d0.line_width;
    J.d0_min_db = d0.min_db; J.d0_max_db = d0.max_db;
    J.bin_ds = B.bin_ds; J.fine_ds = B.fine_ds; J.dep_ds = B.dep_ds; J.hiz_ds = B.hiz_ds;
    J.dep_img = B.dep_img;
    for (uint32_t r = 0; r < SM_MAX_MRT; ++r) J.col_imgs[r] = B.col_imgs[r];
    if (max_x > min_x && max_y > min_y) {
        J.tx0 = (int16_t)(std::max(0, min_x) >> 4);
        J.ty0 = (int16_t)(std::max(0, min_y) >> 4);
        J.tx1 = (int16_t)((max_x + 15) >> 4);
        J.ty1 = (int16_t)((max_y + 15) >> 4);
    } else {
        J.tx0 = 0; J.ty0 = 0; J.tx1 = (int16_t)B.tx; J.ty1 = (int16_t)B.ty;
    }
    if (batch_has_fs) {
        SmWaveMatRec mr{};
        mr.fs_owner_pipe = B.fs_owner_pipe;
        mr.fs_ds = B.fs_ds;
        mr.fs_app_set_mask = B.fs_app_set_mask;
        for (uint32_t s = 0; s < 8u; ++s) {
            mr.fs_app_sets[s] = B.fs_app_sets[s];
            mr.fs_app_dyn_cnt[s] = B.fs_app_dyn_cnt[s];
            for (uint32_t k = 0; k < SmBatchedDraw::MAX_DYN; ++k) mr.fs_app_dyn_off[s][k] = B.fs_app_dyn_off[s][k];
        }
        mr.fs_push_size = B.fs_push_size;
        if (B.fs_push_size > 0) memcpy(mr.fs_push_data, B.fs_push_data, std::min(B.fs_push_size, 128u));
        mr.lay_slots[0] = B.fs_slot;
        const uint32_t doa_mat_fl = (!use_mode5_atest && depth_only_atomic_m) ? (0x40000000u | (greater_wins_m ? 0x20000000u : 0u)) : 0u;
        if (!use_mode5_atest && depth_only_atomic_m) {
            auto* fup0 = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO));
            fup0->mat_filter_id = doa_mat_fl;
        }
        if (use_mode5_atest) {
            const uint32_t j_max_tpt = sm_slot_max_tris_per_tile(S, B.tx, B.ty);
            SmFsParamsUBO fu0 = B.fs_ubo_cpu;
            fu0.vert_stride_vec4 = B.vert_stride_vec4;
            if (need_mat_slots) fu0.batch_push_base = bp_base;
            fu0.peel_in_base  = 0u;
            fu0.ws_cursor_idx = 0u;
            fu0.mat_filter_id = 0u;
            fu0.extra_cfg     = (B.fs_extra_cfg & ~((7u << 12u) | 32768u | 8388608u | 0x08000000u)) |
                                (m5_vis_one ? 0x08000000u : 0u);
            fu0.qv_vb0_lo     = (uint32_t)(S.tile_count_bda & 0xFFFFFFFFULL);
            fu0.qv_vb0_hi     = (uint32_t)(S.tile_count_bda >> 32);
            fu0.qv_vb1_lo     = (uint32_t)(S.tile_bins_bda & 0xFFFFFFFFULL);
            fu0.qv_vb1_hi     = (uint32_t)(S.tile_bins_bda >> 32);
            fu0.qv_vb0_stride = j_max_tpt;
            fu0.qv_vb1_stride = cap_tiles;
            fu0.qv_vcount     = B.fine_rflags;
            memcpy((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO), &fu0, sizeof(SmFsParamsUBO));
            if (m5_vis_one) {
                uint32_t s_b = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
                SmFsParamsUBO fu1 = B.fs_ubo_cpu;
                fu1.vert_stride_vec4 = B.vert_stride_vec4;
                if (need_mat_slots) fu1.batch_push_base = bp_base;
                fu1.peel_in_base  = 0u;
                fu1.ws_cursor_idx = 0u;
                fu1.mat_filter_id = 0u;
                fu1.extra_cfg     = (B.fs_extra_cfg & ~((7u << 12u) | 32768u | 8388608u | 0x08000000u | 2048u));
                memcpy((uint8_t*)dev->rast.fs_ubo_ptr + s_b * sizeof(SmFsParamsUBO), &fu1, sizeof(SmFsParamsUBO));
                mr.lay_slots[1] = s_b;
            }
        } else if (single_ovf_ok) {
            auto* fup0 = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO));
            fup0->extra_cfg = (B.fs_extra_cfg & ~SM_FS_SP_K_MASK) | sm_fs_sp_k_bits(kDP) | 8388608u; // sp_cont_en: preserve cutoff key when all kDP layers discard
            uint32_t nt = B.tx * B.ty;
            uint32_t clean_base = sm_sp_ovf_clean_base(nt, false, false, kDP);
            const uint32_t n_ovf_s = std::min<uint32_t>(std::max<uint32_t>(1u, sm_sp_ovf_rounds()), 6u);
            SmFsParamsUBO fu = B.fs_ubo_cpu;
            fu.direct_2d       = 0u;
            fu.batch_push_base = bp_base;
            fu.peel_in_base    = clean_base + 3u * nt;
            fu.extra_cfg       = (B.fs_extra_cfg & ~SM_FS_SP_K_MASK) | sm_fs_sp_k_bits(kDP) | 8388608u;
            if (depth_only_atomic_m) fu.mat_filter_id = doa_mat_fl;
            for (uint32_t r = 1u; r <= n_ovf_s; ++r) {
                uint32_t s_ovf = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
                fu.ws_cursor_idx = (sm_sp_ovf_fs_hdr(r) << 16u) | (SM_DC_WS_PEEL_FS + (r - 1u));
                memcpy((uint8_t*)dev->rast.fs_ubo_ptr + s_ovf * sizeof(SmFsParamsUBO), &fu, sizeof(SmFsParamsUBO));
                mr.lay_slots_ovf[r - 1u] = s_ovf;
            }
        }
        J.mats.push_back(mr);
        sm_wave_collect_job_fs_read_bufs(dev, J, fs_buf_refs);
    }
    scb->comp_state_dirty = true;
    return true;
}

static bool sm_wave_prep_fip_nanite(SmCommandBuffer* scb, const std::vector<SmDrawBatch*>& mats, SmWaveStage1State& st,
                                    std::vector<VkDescriptorSet>& out_vs_img_ds) {
    const uint32_t M = (uint32_t)mats.size();
    if (M < 2u || M > SM_NANITE_MAX_MATS) return false;
    auto* dev = scb->dev;
    auto& B0 = *mats[0];
    if (B0.slot_id == 0u || B0.is_blend_peel) return false;
    auto& S = dev->rast.slot(B0.slot_id);
    const uint32_t cap_tiles = S.tiles_x * S.tiles_y;
    const uint32_t num_tiles = B0.tx * B0.ty;
    const uint32_t max_pers_wgs = sm_get_persistent_wgs(dev);
    const bool is_discard = B0.fs_has_discard;
    const uint32_t kDiscardPeelsNanite = sm_discard_peel_layers();
    static const bool kNoEqualKdp1 = (sm_config().no_equal_kdp1);
    const uint32_t fine_dop = sm_rflag_depth_op(B0.fine_rflags);
    const bool equal_disc_1lay = (!kNoEqualKdp1 && is_discard && !B0.eff_dwrite &&
                                  ((B0.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && fine_dop == 2u);
    const uint64_t vis_cap_px_wn = S.vis_cap_px ? S.vis_cap_px : ((uint64_t)S.cur_w * (uint64_t)S.cur_h);
    const bool greater_wins = (fine_dop == 4u || fine_dop == 6u);
    const bool m5_dop_ok = ((B0.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && (fine_dop == 1u || fine_dop == 3u || fine_dop == 4u || fine_dop == 6u);
    const bool m5_vis_nan = B0.has_col_rt;
    const bool depth_only_atomic = is_discard && !B0.has_col_rt && B0.eff_dwrite && !B0.eff_stest && m5_dop_ok;
    bool use_mode5_atest = (sm_mode5_enabled() && dev->has_bda && is_discard && !equal_disc_1lay &&
                            B0.eff_dwrite && m5_dop_ok && (B0.fine_rflags & SM_RFLAG_MSAA_2X_PACKED) == 0u &&
                            S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL &&
                            (B0.extra_t_base + 390000u <= 0x00FFFFFFu) &&
                            (!m5_vis_nan || (((uint64_t)(1u + 2u * SM_NANITE_MAX_MATS) * (uint64_t)num_tiles <= (uint64_t)S.cap_active_tiles) &&
                                             ((uint64_t)B0.W * (uint64_t)B0.H <= vis_cap_px_wn))));
    if (use_mode5_atest) {
        for (uint32_t m = 0; m < M; ++m) {
            const auto& Bm = *mats[m];
            auto* fp = Bm.fs_owner_pipe;
            int sm = sm_stn_writeonly_mode(Bm.eff_stest, Bm.stn_front_cfg, Bm.stn_back_cfg);
            if ((Bm.fs_extra_cfg & 1024u) != 0u ||
                (m5_vis_nan ? (sm < 0) : (sm != 0)) ||
                !fp || !fp->fs_mode5_atest_ok || fp->fs_writes_depth || fp->fs_sem.has_side_effects()) {
                use_mode5_atest = false; break;
            }
            VkPipeline m5p = sm_get_fs_mode_pipe(dev, fp, 5u, false);
            if (m5p == VK_NULL_HANDLE || m5p == fp->fs_comp_pipe) {
                use_mode5_atest = false; break;
            }
        }
    }
    const uint32_t kDP = (is_discard && !equal_disc_1lay && !use_mode5_atest)
                         ? sm_clamp_kdp_to_vis(kDiscardPeelsNanite, B0.W, B0.H, vis_cap_px_wn, depth_only_atomic ? 10u : 6u) : 1u;

    bool any_ind = false;
    uint32_t K = 0u, common_stride = B0.vert_stride_vec4;
    bool any_side_fx = false;
    int32_t min_x = INT32_MAX, min_y = INT32_MAX, max_x = 0, max_y = 0;
    thread_local std::vector<VkDescriptorSet> fs_ds_list;
    thread_local std::vector<SmWaveFsDsRef> fs_buf_refs;
    fs_ds_list.clear();
    fs_buf_refs.clear();
    for (uint32_t m = 0; m < M; ++m) {
        const auto& Bm = *mats[m];
        if (Bm.is_indirect) any_ind = true;
        common_stride = std::max(common_stride, Bm.vert_stride_vec4);
        K += (uint32_t)Bm.draws.size();
        const SmPipeline* fp = Bm.fs_owner_pipe;
        if (fp && fp->fs_sem.has_side_effects()) any_side_fx = true;
        uint32_t nbl = fp ? (fp->fs_used_set_mask & ~fp->fs_bindless_set_mask) : 0xFFu;
        const bool mat_per_draw_du = (fp && fp->fs_batched_dyn_ubo_ok && fp->fs_dyn_ubo_set < 8u &&
                                      (Bm.fs_app_set_mask & (1u << fp->fs_dyn_ubo_set)) != 0u &&
                                      (fp->fs_bindless_set_mask & (1u << fp->fs_dyn_ubo_set)) == 0u);
        for (uint32_t s = 0; s < 8u; ++s) {
            if ((Bm.fs_app_set_mask & (1u << s)) && (nbl & (1u << s))) {
                sm_wave_push_u_ds(fs_ds_list, Bm.fs_app_sets[s]);
                if (!(mat_per_draw_du && s == fp->fs_dyn_ubo_set))
                    sm_wave_push_fs_ds_ref(fs_buf_refs, Bm.fs_app_sets[s], s, fp, Bm.fs_app_dyn_cnt[s], Bm.fs_app_dyn_off[s]);
            }
        }
        for (const auto& d : Bm.draws) {
            if (d.sc_x0 < min_x) min_x = d.sc_x0;
            if (d.sc_y0 < min_y) min_y = d.sc_y0;
            if (d.sc_x1 > max_x) max_x = d.sc_x1;
            if (d.sc_y1 > max_y) max_y = d.sc_y1;
            if (d.vs_owner_pipe) {
                if (d.vs_owner_pipe->vs_reads_img) {
                    uint32_t vm = d.vs_owner_pipe->vs_used_set_mask & d.app_set_mask;
                    for (uint32_t s = 0; s < 8u && vm; ++s)
                        if (vm & (1u << s)) sm_wave_push_u_ds(out_vs_img_ds, d.app_sets[s]);
                }
                if (d.vs_owner_pipe->vs_has_side_effects || d.vs_owner_pipe->bda_write_mode != 0u) any_side_fx = true;
            }
            if (mat_per_draw_du) {
                uint32_t du_s = fp->fs_dyn_ubo_set;
                if (d.app_set_mask & (1u << du_s))
                    sm_wave_push_fs_ds_ref(fs_buf_refs, Bm.fs_app_sets[du_s], du_s, fp, d.app_dyn_cnt[du_s], d.app_dyn_off[du_s]);
            }
            if (fp && fp->fs_bindless_ok) {
                uint32_t bm = fp->fs_bindless_set_mask & d.app_set_mask;
                for (uint32_t s = 0; s < 8u && bm; ++s) {
                    if (bm & (1u << s)) {
                        sm_wave_push_u_ds(fs_ds_list, d.app_sets[s]);
                        sm_wave_push_fs_ds_ref(fs_buf_refs, d.app_sets[s], s, fp, d.app_dyn_cnt[s], d.app_dyn_off[s]);
                    }
                }
            }
        }
    }
    if (K == 0u || K > SM_MEGA_MAX_DRAWS || any_side_fx) return false;
    sm_wave_check_vs_img_hazards(scb, out_vs_img_ds);
    if (!scb->wave_rt_jobs.empty()) sm_wave_check_vs_img_hazards(scb, fs_ds_list);

    thread_local std::vector<const SmBatchedDraw*> dptrs;
    thread_local std::vector<uint8_t> dmats;
    dptrs.clear(); dmats.clear();
    if (dptrs.capacity() < K) { dptrs.reserve(K); dmats.reserve(K); }
    for (uint32_t m = 0; m < M; ++m) {
        for (const auto& d : mats[m]->draws) {
            dptrs.push_back(&d);
            dmats.push_back((uint8_t)m);
        }
    }
    bool can_hopper_fip = dev->hopper.ready && dev->hopper.fn_fused_ip &&
                          dev->rast.mega_ind_bda_ptr != nullptr && K <= 2048u;
    if (can_hopper_fip && any_ind) {
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = *dptrs[i];
            if (d.ind_w_off != 0xFFFFFFFFu &&
                (d.ind_buf_bda == 0ULL || (d.count_w_off != 0xFFFFFFFFu && d.cnt_buf_bda == 0ULL))) {
                can_hopper_fip = false; break;
            }
        }
    }
    static const bool kNoVsSortNanite = (sm_config().no_vs_sort);
    const bool nanite_vs_sort_ok = !B0.has_col_rt ||
        (((B0.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && (fine_dop == 1u || fine_dop == 4u));
    if (!kNoVsSortNanite && nanite_vs_sort_ok && K >= 4u) {
        bool already_sorted = true;
        if (can_hopper_fip) {
            uint64_t prev_k = dptrs[0]->vs_run_key;
            for (uint32_t i = 1u; i < K; ++i) {
                uint64_t cur_k = dptrs[i]->vs_run_key;
                if (cur_k < prev_k) { already_sorted = false; break; }
                prev_k = cur_k;
            }
        } else {
            already_sorted = false;
        }
        if (!already_sorted) {
            thread_local std::vector<const SmBatchedDraw*> ndp;
            thread_local std::vector<uint8_t> ndm;
            ndp.resize(K); ndm.resize(K);
            if (can_hopper_fip) {
                struct KeyIdx { uint64_t key; uint32_t idx; };
                thread_local std::vector<KeyIdx> ki;
                ki.resize(K);
                for (uint32_t i = 0; i < K; ++i) ki[i] = {dptrs[i]->vs_run_key, i};
                std::stable_sort(ki.begin(), ki.end(), [](const KeyIdx& a, const KeyIdx& b) { return a.key < b.key; });
                for (uint32_t i = 0; i < K; ++i) { uint32_t oi = ki[i].idx; ndp[i] = dptrs[oi]; ndm[i] = dmats[oi]; }
            } else {
                const uint8_t* pbase_wn = scb->batch_push_pool.empty() ? nullptr : scb->batch_push_pool.data();
                thread_local std::vector<uint32_t> perm;
                perm.resize(K);
                for (uint32_t i = 0; i < K; ++i) perm[i] = i;
                std::stable_sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t b) {
                    if (dptrs[a]->ind_prep_ds != dptrs[b]->ind_prep_ds)
                        return dptrs[a]->ind_prep_ds < dptrs[b]->ind_prep_ds;
                    return sm_vs_run_less(*dptrs[a], *dptrs[b], pbase_wn);
                });
                for (uint32_t i = 0; i < K; ++i) { ndp[i] = dptrs[perm[i]]; ndm[i] = dmats[perm[i]]; }
            }
            dptrs.swap(ndp); dmats.swap(ndm);
        }
    }

    if (g_sm_prof_en) {
        g_sm_prof.mega_batches.fetch_add(1, std::memory_order_relaxed);
        g_sm_prof.mega_draws_merged.fetch_add(K, std::memory_order_relaxed);
    }

    uint32_t bp_base   = sm_alloc_ring_range(dev->rast.batch_meta_cursor, K, SmRasterEngine::MAX_DRAWS_IN_FLIGHT);
    uint32_t meta_base = sm_alloc_ring_range(dev->rast.mega_meta_cursor,  K, SmRasterEngine::MAX_DRAWS_IN_FLIGHT);
    uint32_t cv_cur = 0u, ts_cur = 0u;
    const bool can_idx_reuse = sm_idx_reuse_enabled(dev, B0.slot_id);
    bool any_idx_elig = false;
    uint32_t idx_elig_tris = 0u;
    bool any_mat_bl = false, any_mat_dyn_ubo = false, any_mat_push = false;
    for (uint32_t m = 0; m < M; ++m) {
        const SmPipeline* fp = mats[m]->fs_owner_pipe;
        if (fp) {
            if (fp->fs_bindless_ok) any_mat_bl = true;
            if (fp->fs_batched_dyn_ubo_ok) any_mat_dyn_ubo = true;
            if (fp->fs_batched_push_ok) any_mat_push = true;
        }
    }
    const bool has_push_pool = !scb->batch_push_pool.empty();
    // v2.0 Step 4.3 / Strike 5.9: Skip empty WC streams & hoist random vs_ubo_ptr patches!
    if (any_mat_bl || !scb->batch_mat_pool.empty()) {
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = *dptrs[i];
            const SmBindlessMatEntry* mp = sm_bd_mat_ptr(scb, d);
            if (!mp) continue;
            const SmPipeline* fp = mats[dmats[i]]->fs_owner_pipe;
            bool copy_fs_bl = (fp && fp->fs_bindless_ok);
            bool copy_vs_bl = (d.vs_owner_pipe && d.vs_owner_pipe->vs_bindless_ok);
            if (copy_vs_bl) memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), mp, sizeof(SmBindlessMatEntry));
            else if (copy_fs_bl) memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), mp, offsetof(SmBindlessMatEntry, vs_ubo_lo));
        }
    }
    if (any_mat_dyn_ubo) {
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = *dptrs[i];
            const SmPipeline* fp = mats[dmats[i]]->fs_owner_pipe;
            if (fp && fp->fs_batched_dyn_ubo_ok) dev->rast.batch_dyn_off_ptr[bp_base + i] = d.fs_dyn_ubo_byte_off;
        }
    }
    if (has_push_pool) {
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = *dptrs[i];
            if (d.push_size == 0u) continue;
            const SmPipeline* fp = mats[dmats[i]]->fs_owner_pipe;
            bool copy_push = (d.vs_owner_pipe && d.vs_owner_pipe->vs_batched_push_ok) || (any_mat_push && fp && fp->fs_batched_push_ok);
            if (copy_push) {
                if (const uint8_t* dp = sm_bd_push_ptr(scb, d))
                    memcpy((uint8_t*)dev->rast.batch_push_ptr + (size_t)(bp_base + i) * 128u, dp, std::min(d.push_size, 128u));
            }
        }
    }
    // Hoist random vs_ubo_ptr updates out of sequential WC mega_meta_ptr writes!
    {
        uint32_t cv_p = 0u;
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = *dptrs[i];
            uint32_t m = dmats[i];
            const bool need_vstride = (mats[m]->vert_stride_vec4 != common_stride) ||
                                      (d.vs_owner_pipe && d.vs_owner_pipe->vert_stride_vec4 != common_stride);
            if (need_vstride || (!any_ind && cv_p != d.clip_vert_base)) {
                auto* vup = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO));
                if (need_vstride) vup->vert_stride_vec4 = common_stride;
                if (!any_ind && cv_p != d.clip_vert_base) vup->clip_vert_base = cv_p;
            }
            if (!any_ind) cv_p += d.total_verts;
        }
    }
    for (uint32_t i = 0; i < K; ++i) {
        const auto& d = *dptrs[i];
        uint32_t m = dmats[i];
        uint32_t cv_b = any_ind ? 0u : cv_cur;
        uint32_t ts_b = any_ind ? 0u : ts_cur;
        if (!any_ind) { cv_cur += d.total_verts; ts_cur += d.total_tris; }
        SmMegaDrawMeta mm{};
        mm.ind_w_off = d.ind_w_off; mm.count_w_off = d.count_w_off; mm.draw_idx = d.draw_idx;
        mm.vs_ubo_slot = d.vs_slot; mm.indexed = d.indexed;
        mm.topo_code = (d.topo_code & 0xFFFFu) | ((m & 0x7Fu) << 16u);
        mm.bin_rflags = d.bin_rflags; mm.bin_rflags2 = d.bin_rflags2 | (is_discard ? SM_BIN_F2_NO_CURAST_BYPASS : 0u);
        mm.vp_x = d.vp.x; mm.vp_y = d.vp.y; mm.vp_w = d.vp.width; mm.vp_h = d.vp.height;
        mm.vp_min_d = d.vp.minDepth; mm.vp_max_d = d.vp.maxDepth;
        mm.sc_x0 = d.sc_x0; mm.sc_y0 = d.sc_y0; mm.sc_x1 = d.sc_x1; mm.sc_y1 = d.sc_y1;
        mm.dbias_const = d.dbias_const; mm.dbias_slope = d.dbias_slope; mm.dbias_clamp = d.dbias_clamp;
        mm.min_db = d.min_db; mm.max_db = d.max_db;
        mm.total_verts = d.total_verts; mm.total_tris = d.total_tris;
        mm.tris_per_inst = std::max(d.tris_per_inst, 1u); mm.verts_per_inst = std::max(d.verts_per_inst, 1u);
        mm.clip_vert_base = cv_b; mm.tri_setup_base = ts_b;
        mm.tri_prefix_end = ts_b + d.total_tris; mm.vert_prefix_end = cv_b + d.total_verts;
        mm.mat_meta_slot = bp_base + i;
        memcpy(dev->rast.mega_meta_ptr + (meta_base + i), &mm, sizeof(SmMegaDrawMeta));
    }
    if (dev->rast.mega_ind_bda_ptr) {
        uint64_t* bda_dst = dev->rast.mega_ind_bda_ptr + (size_t)meta_base * 2u;
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = *dptrs[i];
            bda_dst[(size_t)i * 2u + 0u] = d.ind_buf_bda;
            bda_dst[(size_t)i * 2u + 1u] = d.cnt_buf_bda;
        }
    }
    if (can_idx_reuse) {
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = *dptrs[i];
            bool d_elig = (d.indexed != 0u && d.idx_bda != 0ULL && d.idx_type_code != 0u &&
                           d.topo_code <= 2u && !(d.topo_code == 2u && d.idx_prim_restart));
            if (d_elig) { any_idx_elig = true; idx_elig_tris += d.total_tris; }
            SmMegaIdxMeta im{};
            im.idx_bda_lo = (uint32_t)(d.idx_bda & 0xFFFFFFFFULL); im.idx_bda_hi = (uint32_t)(d.idx_bda >> 32);
            im.idx_byte_off = d.idx_byte_off; im.first_index = d.idx_first;
            im.flags = ((uint32_t)d.idx_type_code & 3u) | (d.idx_prim_restart ? 4u : 0u) | (d_elig ? 8u : 0u);
            im.min_idx = d.idx_bda_epoch; im.span = d.idx_cache_gen; im.max_elem = d.idx_max_elem;
            memcpy(dev->rast.mega_idx_ptr + (meta_base + i), &im, sizeof(SmMegaIdxMeta));
        }
    }
    const bool use_mega_idx_reuse = can_idx_reuse && any_idx_elig && (any_ind || idx_elig_tris >= 128u);
    const uint32_t total_v = cv_cur, total_t = ts_cur;

    const bool per_layer_nanite = use_mode5_atest
                                  ? m5_vis_nan
                                  : ((is_discard && !equal_disc_1lay && !depth_only_atomic) && kDP > 1u &&
                                     ((uint64_t)(1u + kDP * SM_NANITE_MAX_MATS) * (uint64_t)num_tiles <= (uint64_t)S.cap_active_tiles));
    const uint32_t num_lay_passes = use_mode5_atest
                                    ? (m5_vis_nan ? 2u : 1u)
                                    : ((is_discard && !equal_disc_1lay && !depth_only_atomic) ? kDP : 1u);

    auto& J = st.rt_job;
    J = SmWaveRtJob{};
    J.mats.resize(M);
    static const bool kNoM5Split = (sm_config().no_m5_split);
    const bool m5_split = (use_mode5_atest && !kNoM5Split &&
                           (!m5_vis_nan || M <= (SM_NANITE_MAX_MATS / 2u)) &&
                           ((uint64_t)num_tiles * (1ULL + 2ULL * (uint64_t)M) <= (uint64_t)S.cap_active_tiles));
    const bool nanite_ovf_ok = !use_mode5_atest && (is_discard && !equal_disc_1lay) &&
                               (any_ind || total_t > kDP) &&
                               sm_sp_ovf_fits(S, num_tiles, true, per_layer_nanite, kDP);
    const uint32_t topo_kdp = (use_mode5_atest && m5_vis_nan) ? 2u : kDP;
    const uint32_t nanite_topo_packed = (M & 0xFFu) | (per_layer_nanite ? ((topo_kdp & 0xFu) << 8u) : 0u) |
                                        (nanite_ovf_ok ? ((sm_sp_ovf_rounds() & 0xFu) << 12u) : 0u);
    const uint32_t n_max_tpt = sm_slot_max_tris_per_tile(S, B0.tx, B0.ty);
    for (uint32_t m = 0; m < M; ++m) {
        const auto& Bm = *mats[m];
        auto& mr = J.mats[m];
        mr.fs_owner_pipe = Bm.fs_owner_pipe;
        mr.fs_ds = Bm.fs_ds;
        mr.fs_app_set_mask = Bm.fs_app_set_mask;
        for (uint32_t s = 0; s < 8u; ++s) {
            mr.fs_app_sets[s] = Bm.fs_app_sets[s];
            mr.fs_app_dyn_cnt[s] = Bm.fs_app_dyn_cnt[s];
            for (uint32_t k = 0; k < SmBatchedDraw::MAX_DYN; ++k) mr.fs_app_dyn_off[s][k] = Bm.fs_app_dyn_off[s][k];
        }
        mr.fs_push_size = Bm.fs_push_size;
        if (Bm.fs_push_size > 0) memcpy(mr.fs_push_data, Bm.fs_push_data, std::min(Bm.fs_push_size, 128u));
        if (use_mode5_atest) {
            SmFsParamsUBO fu0 = Bm.fs_ubo_cpu;
            fu0.vert_stride_vec4 = common_stride;
            fu0.batch_push_base  = bp_base;
            fu0.peel_in_base     = m5_split ? (num_tiles + m * (2u * num_tiles)) : ((m + 1u) * num_tiles);
            fu0.ws_cursor_idx    = 0u;
            fu0.extra_cfg        = (Bm.fs_extra_cfg & ~(SM_FS_SP_K_MASK | 32768u | 8388608u | 0x08000000u)) |
                                   (m5_vis_nan ? 0x08000000u : 0u);
            fu0.mat_filter_id    = 0x80000000u | (m & 0x7Fu);
            fu0.qv_vb0_lo        = (uint32_t)(S.tile_count_bda & 0xFFFFFFFFULL);
            fu0.qv_vb0_hi        = (uint32_t)(S.tile_count_bda >> 32);
            fu0.qv_vb1_lo        = (uint32_t)(S.tile_bins_bda & 0xFFFFFFFFULL);
            fu0.qv_vb1_hi        = (uint32_t)(S.tile_bins_bda >> 32);
            fu0.qv_vb0_stride    = n_max_tpt;
            fu0.qv_vb1_stride    = cap_tiles;
            fu0.qv_vcount        = B0.fine_rflags;
            memcpy((uint8_t*)dev->rast.fs_ubo_ptr + Bm.fs_slot * sizeof(SmFsParamsUBO), &fu0, sizeof(SmFsParamsUBO));
            mr.lay_slots[0] = Bm.fs_slot;
            if (m5_vis_nan) {
                uint32_t s_b = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
                SmFsParamsUBO fu1 = Bm.fs_ubo_cpu;
                fu1.vert_stride_vec4 = common_stride;
                fu1.batch_push_base  = bp_base;
                fu1.peel_in_base     = (1u + SM_NANITE_MAX_MATS + m) * num_tiles;
                fu1.ws_cursor_idx    = 0u;
                fu1.extra_cfg        = (Bm.fs_extra_cfg & ~(SM_FS_SP_K_MASK | 32768u | 8388608u | 0x08000000u)) | 2048u;
                fu1.mat_filter_id    = 0x80000000u | (m & 0x7Fu);
                memcpy((uint8_t*)dev->rast.fs_ubo_ptr + s_b * sizeof(SmFsParamsUBO), &fu1, sizeof(SmFsParamsUBO));
                mr.lay_slots[1] = s_b;
            }
        } else if (!is_discard || equal_disc_1lay || depth_only_atomic) {
            auto* fup = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + Bm.fs_slot * sizeof(SmFsParamsUBO));
            if (Bm.fs_ubo_cpu.vert_stride_vec4 != common_stride) fup->vert_stride_vec4 = common_stride;
            fup->batch_push_base = bp_base;
            fup->peel_in_base = (m + 1u) * num_tiles;
            fup->ws_cursor_idx = 0u;
            if (depth_only_atomic) {
                fup->extra_cfg = (Bm.fs_extra_cfg & ~SM_FS_SP_K_MASK) | 2048u | sm_fs_sp_k_bits(kDP);
                fup->mat_filter_id = 0x80000000u | 0x40000000u | (greater_wins ? 0x20000000u : 0u) | (m & 0x7Fu);
            } else {
                fup->extra_cfg = (Bm.fs_extra_cfg & ~SM_FS_SP_K_MASK) | 2048u;
                fup->mat_filter_id = 0x80000000u | (m & 0x7Fu);
            }
            mr.lay_slots[0] = Bm.fs_slot;
        } else {
            for (uint32_t L = 0u; L < kDP; ++L) {
                uint32_t s_l = (L == 0u) ? Bm.fs_slot
                                         : (dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT);
                mr.lay_slots[L] = s_l;
                SmFsParamsUBO fu = Bm.fs_ubo_cpu;
                fu.vert_stride_vec4 = common_stride;
                fu.batch_push_base = bp_base;
                fu.peel_in_base = (per_layer_nanite ? (1u + L * SM_NANITE_MAX_MATS + m) : (1u + m)) * num_tiles;
                fu.ws_cursor_idx = 0u;
                fu.extra_cfg = (Bm.fs_extra_cfg & ~(SM_FS_SP_K_MASK | 32768u)) | 2048u;
                fu.mat_filter_id = 0x80000000u | 0x10000000u | ((L & 7u) << 8u) | (m & 0x7Fu);
                memcpy((uint8_t*)dev->rast.fs_ubo_ptr + s_l * sizeof(SmFsParamsUBO), &fu, sizeof(SmFsParamsUBO));
            }
        }
    }

    auto same_vs_run = [&](const SmBatchedDraw& a, const SmBatchedDraw& b) -> bool { return sm_vs_run_same(a, b, scb->batch_push_pool.empty() ? nullptr : scb->batch_push_pool.data()); };
    uint32_t num_ws_vs_runs = 0u;
    st.vs_runs.clear();
    st.vs_runs.reserve(32);
    for (uint32_t i = 0; i < K; ) {
        uint32_t j = i + 1u;
        uint32_t rv = dptrs[i]->total_verts;
        while (j < K && same_vs_run(*dptrs[i], *dptrs[j])) { rv += dptrs[j]->total_verts; ++j; }
        uint32_t len = j - i;
        uint32_t ws_idx = 0xFFFFFFFFu;
        if ((any_ind || use_mega_idx_reuse || len >= 2u) && num_ws_vs_runs < SM_DC_WS_MEGA_VS_MAX) ws_idx = num_ws_vs_runs++;
        st.vs_runs.push_back({i, len, rv, ws_idx});
        i = j;
    }

    // Emit Stage 1A (FusedIP / IndPrep / Reset / IdxScan) WITHOUT trailing barrier!
    bool hopper_fip_done = false;
    bool used_xfer = false;
    if (can_hopper_fip && (any_ind || use_mega_idx_reuse)) {
        uint32_t fip_flags = (use_mega_idx_reuse ? 1u : 0u) | (nanite_ovf_ok ? 2u : 0u) | (any_ind ? 4u : 0u);
        hopper_fip_done = sm_hopper_try_fused_indprep_idxscan(
            scb, meta_base, K, B0.extra_v_base, B0.extra_t_base, cap_tiles, num_ws_vs_runs, nanite_topo_packed, fip_flags, B0.slot_id);
    }
    if (!hopper_fip_done) {
        if (any_ind) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
            for (uint32_t r0 = 0; r0 < K; ) {
                VkDescriptorSet run_ds = VK_NULL_HANDLE;
                uint32_t r1 = r0;
                while (r1 < K) {
                    VkDescriptorSet ds_i = dptrs[r1]->ind_prep_ds;
                    if (ds_i != VK_NULL_HANDLE) { if (!run_ds) run_ds = ds_i; else if (ds_i != run_ds) break; }
                    ++r1;
                }
                if (!run_ds) for (uint32_t q = 0; q < K; ++q) if (dptrs[q]->ind_prep_ds) { run_ds = dptrs[q]->ind_prep_ds; break; }
                if (r0 > 0u) emit_pure_compute_barrier(scb);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &run_ds, 0, nullptr);
                struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } ipc = {
                    meta_base, r1 - r0, cap_tiles, (r0 == 0u) ? K : 0u, (r0 == 0u) ? nanite_topo_packed : 0u, B0.extra_v_base, B0.extra_t_base,
                    0xFFFFFFFFu, r0, 0xFFFFFFFAu, (r0 == 0u) ? num_ws_vs_runs : 0u
                };
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
                dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
                r0 = r1;
            }
        } else if (S.direct_reset_ds) {
            struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } rpc = {
                meta_base, K, cap_tiles, nanite_ovf_ok ? 3u : 2u, nanite_topo_packed, total_v, total_t,
                0xFFFFFFFFu, 0u, 0xFFFFFFF9u, num_ws_vs_runs
            };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &S.direct_reset_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
            dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
        } else {
            uint32_t n_d2m = (K + 3u) >> 2u;
            uint32_t d2m_words[512];
            memset(d2m_words, 0, n_d2m * 4u);
            for (uint32_t i = 0; i < K; ++i) d2m_words[i >> 2u] |= ((uint32_t)dmats[i] << ((i & 3u) * 8u));
            uint32_t mdisp_init[SM_NANITE_MAX_MATS * 4u];
            for (uint32_t m = 0; m < M; ++m) { mdisp_init[m*4+0]=0u; mdisp_init[m*4+1]=1u; mdisp_init[m*4+2]=1u; mdisp_init[m*4+3]=0u; }
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)5120u * 4u, M * 16u, mdisp_init);
            if (per_layer_nanite) {
                for (uint32_t lay = 1u; lay < topo_kdp; ++lay)
                    dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(SM_DC_NANITE_LAY_BASE + (lay - 1u) * SM_DC_NANITE_LAY_STRIDE) * 4u, M * 16u, mdisp_init);
            }
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)5632u * 4u, n_d2m * 4u, d2m_words);
            static const uint32_t kZeroMeta[2] = {0u, 0u};
            static const uint32_t kZeroActiveAndBatch[8] = {0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.tile_count_buf, (VkDeviceSize)cap_tiles * 4, 8, kZeroMeta);
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, 32, 32, kZeroActiveAndBatch);
            uint32_t ws_init[32] = {0u};
            ws_init[SM_DC_MEGA_TOTAL_TRIS - SM_DC_WS_BASE] = total_t;
            ws_init[SM_DC_MEGA_TOTAL_VERTS - SM_DC_WS_BASE] = total_v;
            ws_init[SM_DC_PERS_TILE_IND - SM_DC_WS_BASE + 1u] = 1u;
            ws_init[SM_DC_PERS_TILE_IND - SM_DC_WS_BASE + 2u] = 1u;
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_BASE * 4u, 128u, ws_init);
            if (num_ws_vs_runs > 0u) {
                static const uint32_t kZeroVsCurs[SM_DC_WS_MEGA_VS_MAX] = {0u};
                dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_MEGA_VS_BASE * 4u, num_ws_vs_runs * 4u, kZeroVsCurs);
            }
            if (nanite_ovf_ok) {
                sm_zero_peel_hdrs_buf(dev, scb->real_cb, S.ind_disp_buf);
                uint32_t ovf_nl = per_layer_nanite ? kDP : 1u;
                for (uint32_t r = 0u; r < sm_sp_ovf_rounds(); ++r) {
                    for (uint32_t lay = 0u; lay < ovf_nl; ++lay)
                        dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf,
                            (VkDeviceSize)(SM_DC_NANITE_OVF_BASE + r * SM_DC_NANITE_OVF_RSTRIDE + lay * SM_DC_NANITE_LAY_STRIDE) * 4u, M * 16u, mdisp_init);
                }
            }
            sm_cb_mark_xfer(scb);
            used_xfer = true;
        }
        if (use_mega_idx_reuse) {
            if (used_xfer) { emit_compute_barrier(scb); used_xfer = false; }
            else emit_pure_compute_barrier(scb);
            uint32_t scan_wgs = std::clamp<uint32_t>((K + 3u) / 4u, 1u, max_pers_wgs);
            SmIdxScanPC spc = { 1u, meta_base, K, scan_wgs, B0.extra_v_base, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pl, 0, 1, &S.idx_scan_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.idx_scan_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
            dev->fn.CmdDispatch(scb->real_cb, scan_wgs, 1, 1);
        }
    }

    st.is_nanite = true;
    st.any_ind = any_ind;
    st.use_mega_idx_reuse = use_mega_idx_reuse;
    st.need_mat_slots = true;
    st.used_xfer = used_xfer;
    bool any_se_fs = false;
    for (auto* bp : mats) {
        if (bp && bp->fs_owner_pipe && bp->fs_owner_pipe->fs_sem.has_side_effects()) { any_se_fs = true; break; }
    }
    st.can_defer_rt = !any_se_fs;
    st.slot_id = B0.slot_id;
    st.meta_base = meta_base;
    st.bp_base = bp_base;
    st.K = K;
    st.dptrs = std::move(dptrs);

    const auto& d0 = *st.dptrs[0];
    bool uni_state = true;
    bool nanite_uber_ok = !is_discard;
    bool nanite_dpx_bin_ok = true;
    for (uint32_t i = 0; i < K; ++i) {
        const auto& di = *st.dptrs[i];
        if (i > 0u && uni_state) {
            if (di.bin_rflags != d0.bin_rflags || di.bin_rflags2 != d0.bin_rflags2 ||
                di.sc_x0 != d0.sc_x0 || di.sc_y0 != d0.sc_y0 || di.sc_x1 != d0.sc_x1 || di.sc_y1 != d0.sc_y1 ||
                di.vp.x != d0.vp.x || di.vp.y != d0.vp.y || di.vp.width != d0.vp.width || di.vp.height != d0.vp.height ||
                di.vp.minDepth != d0.vp.minDepth || di.vp.maxDepth != d0.vp.maxDepth ||
                di.dbias_const != d0.dbias_const || di.dbias_slope != d0.dbias_slope || di.dbias_clamp != d0.dbias_clamp ||
                di.min_db != d0.min_db || di.max_db != d0.max_db) uni_state = false;
        }
        uint32_t topo = (di.bin_rflags >> 8u) & 7u;
        if (nanite_dpx_bin_ok && (topo > 2u || (di.bin_rflags & (65536u | 131072u)) != 0u ||
                                  (di.bin_rflags & 1572864u) == 1572864u ||
                                  (di.bin_rflags2 & (8u | 16u | 131072u | 262144u)) != 0u)) nanite_dpx_bin_ok = false;
        if (nanite_uber_ok && (topo > 2u || (di.bin_rflags & (65536u | 131072u)) != 0u ||
                               (di.bin_rflags & 1572864u) == 1572864u ||
                               ((di.bin_rflags2 >> 5u) & 0xFu) != 0u || ((di.bin_rflags2 >> 19u) & 7u) != 0u ||
                               (di.bin_rflags2 & 131072u) != 0u)) nanite_uber_ok = false;
    }
    J.is_nanite = true;
    J.is_indirect = any_ind;
    J.is_discard = is_discard;
    J.use_mega_idx_reuse = use_mega_idx_reuse;
    J.can_fuse_dep = false;
    J.do_hiz = B0.eff_dwrite && B0.can_use_hiz;
    J.eff_dwrite = B0.eff_dwrite;
    J.can_use_hiz = B0.can_use_hiz;
    J.has_fs = true;
    J.dpx_bin_ok = nanite_dpx_bin_ok;
    J.uber_ok = nanite_uber_ok;
    J.per_layer_nanite = per_layer_nanite;
    J.depth_only_atomic = depth_only_atomic;
    J.slot_id = B0.slot_id;
    J.meta_base = meta_base;
    J.K = K;
    J.M = M;
    J.total_tris = total_t;
    J.vert_stride_vec4 = common_stride;
    J.W = B0.W; J.H = B0.H; J.tx = B0.tx; J.ty = B0.ty; J.cap_tiles = cap_tiles;
    J.extra_v_base = B0.extra_v_base; J.extra_t_base = B0.extra_t_base;
    J.b_fl  = uni_state ? d0.bin_rflags : B0.fine_rflags;
    J.b_fl2 = (uni_state ? (d0.bin_rflags2 | 65536u) : 0u) | 32768u |
              (is_discard ? 4u : 0u) | (use_mode5_atest ? 8192u : 0u) | (use_mega_idx_reuse ? 4194304u : 0u);
    J.fine_rflags = B0.fine_rflags;
    J.fine_rflags2 = B0.fine_rflags2;
    J.fine_pm = use_mode5_atest ? 7u : ((is_discard && !equal_disc_1lay) ? 4u : 0u);
    J.kDP = kDP;
    J.mode5_atest = use_mode5_atest;
    J.mode5_vis   = use_mode5_atest && m5_vis_nan;
    J.m5_split_tiles = m5_split;
    J.num_lay_passes = num_lay_passes;
    J.sp_ovf_ok = nanite_ovf_ok;
    J.min_db = B0.min_db; J.max_db = B0.max_db;
    J.vp0 = d0.vp;
    J.sc_x0 = d0.sc_x0; J.sc_y0 = d0.sc_y0; J.sc_x1 = d0.sc_x1; J.sc_y1 = d0.sc_y1;
    J.dbias_const = d0.dbias_const; J.dbias_slope = d0.dbias_slope; J.dbias_clamp = d0.dbias_clamp; J.line_width = d0.line_width;
    J.d0_min_db = d0.min_db; J.d0_max_db = d0.max_db;
    J.bin_ds = B0.bin_ds; J.fine_ds = B0.fine_ds; J.dep_ds = B0.dep_ds; J.hiz_ds = B0.hiz_ds;
    J.dep_img = B0.dep_img;
    for (uint32_t r = 0; r < SM_MAX_MRT; ++r) J.col_imgs[r] = B0.col_imgs[r];
    if (max_x > min_x && max_y > min_y) {
        J.tx0 = (int16_t)(std::max(0, min_x) >> 4);
        J.ty0 = (int16_t)(std::max(0, min_y) >> 4);
        J.tx1 = (int16_t)((max_x + 15) >> 4);
        J.ty1 = (int16_t)((max_y + 15) >> 4);
    } else {
        J.tx0 = 0; J.ty0 = 0; J.tx1 = (int16_t)B0.tx; J.ty1 = (int16_t)B0.ty;
    }
    sm_wave_collect_job_fs_read_bufs(dev, J, fs_buf_refs);
    scb->comp_state_dirty = true;
    return true;
}

uint32_t sm_blend_peel_layers(bool /*has_dtest*/) {
    const uint32_t kOverride = sm_config().blend_peels;
    return kOverride;
}
struct SmBatchRasterCtx {
    SmCommandBuffer* scb = nullptr;
    SmCommandBuffer* sub_cb = nullptr;
    SmDevice* dev = nullptr;
    SmDrawBatch* B = nullptr;
    SmRasterSlot* S = nullptr;
    const SmBatchPlanDecision* plan = nullptr;
    uint32_t K = 0u;
    uint32_t cap_tiles = 0u;
    uint32_t max_pers_wgs = 0u;
    uint32_t tile_wgs = 0u;
    uint32_t b_max_tpt = 0u;
    uint32_t b_stn_fl = 0u;
    uint32_t bp_base = 0u;
    uint32_t fuse_bits = 0u;
    VkDeviceSize pers_tile_ind_off = 0u;
    uint64_t dep_bda = 0ULL;
    uint64_t hiz_bda = 0ULL;
    bool pers_fine = false;
    bool pers_fs = false;
    bool pers_dh = false;
    bool is_single_small = false;
    bool b_is_msaa = false;
    bool has_fs = false;
    bool batch_early_stn = false;
    bool batch_compact_stn = false;
    bool need_mat_slots = false;
    bool can_fuse_dep = false;
    bool m_bin_direct_depth = false;
    bool hopper_uber_mega_done = false;
    bool hopper_cluster_done = false;
    bool m_ind_bar_done = true;
    bool fused_dep_hiz_done = false;

    void ensure_m_ind_bar() {
        if (!m_ind_bar_done) {
            emit_bin_to_indirect_barrier(scb);
            m_ind_bar_done = true;
        }
    }

    void bind_batch_fs(uint32_t fs_slot_idx, bool use_pers, VkPipeline override_pipe = VK_NULL_HANDLE) {
        auto* fp = B->fs_owner_pipe;
        VkPipelineLayout fpl = fp->fs_canon_layout ? fp->fs_canon_layout : fp->layout->sm_fs_layout;
        uint32_t fs_dyn_off = fs_slot_idx * (uint32_t)sizeof(SmFsParamsUBO);
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                override_pipe ? override_pipe : (use_pers ? sm_get_fs_mode_pipe(dev, fp, 1u) : fp->fs_comp_pipe));
        uint32_t non_bl = fp->fs_used_set_mask & ~fp->fs_bindless_set_mask;
        for (uint32_t s = 0u; s < fp->layout->sm_set_index && s < 8u; ++s) {
            if ((B->fs_app_set_mask & (1u << s)) && (non_bl & (1u << s))) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                              s, 1, &B->fs_app_sets[s], B->fs_app_dyn_cnt[s],
                                              B->fs_app_dyn_cnt[s] ? B->fs_app_dyn_off[s] : nullptr);
            }
        }
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                      fp->layout->sm_set_index, 1, &B->fs_ds, 1, &fs_dyn_off);
        if (fp->fs_bindless_ok && dev->rast.bindless_ds) {
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                          fp->layout->sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
        }
        if (!fp->fs_batched_push_ok && fp->fs_uses_push_constants && B->fs_push_size > 0u && !fp->layout->push_ranges.empty()) {
            for (const auto& pr : fp->layout->push_ranges) {
                if (pr.offset < B->fs_push_size) {
                    uint32_t sz = std::min(pr.size, B->fs_push_size - pr.offset);
                    if (sz > 0u)
                        dev->fn.CmdPushConstants(scb->real_cb, fpl, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, B->fs_push_data + pr.offset);
                }
            }
        }
    }
};

static void sm_batch_emit_occ_direct(SmBatchRasterCtx& ctx) {
    SmCommandBuffer* scb = ctx.scb;
    SmCommandBuffer* sub_cb = ctx.sub_cb;
    SmDevice* dev = ctx.dev;
    SmDrawBatch& B = *ctx.B;
    SmRasterSlot& S = *ctx.S;
    const uint32_t K = ctx.K;
    const uint32_t cap_tiles = ctx.cap_tiles;
    const uint32_t b_max_tpt = ctx.b_max_tpt;
    const bool pers_fine = ctx.pers_fine;
    const VkDeviceSize pers_tile_ind_off = ctx.pers_tile_ind_off;
    auto ensure_m_ind_bar = [&]() { ctx.ensure_m_ind_bar(); };
        // Opt 15.2 + Opt 19.1b: Multi-Query Direct Occlusion Count (peel_mode==7, 0 vis_px, 0 FS, 0 HiZ!)
        // When all K draws share 1 query index, bit 26 (0x04000000u) enables 1-atomic-per-tile workgroup reduction (8x less L2 contention)!
        bool occ_single_q = (K >= 1u);
        const uint32_t q0 = (K >= 1u) ? B.draws[0].occ_query_idx : 0u;
        for (uint32_t i = 1u; i < K && occ_single_q; ++i)
            if (B.draws[i].occ_query_idx != q0) occ_single_q = false;
        if (scb->cb_xfer_for_comp) emit_xfer_to_compute_barrier(scb);
        uint32_t ws_f2 = sm_fine_ws_flags2(pers_fine, SM_DC_WS_FINE_0, SM_DC_WS_BASE);
        SmFinePC fpc = { B.W, B.H, B.tx, b_max_tpt, B.fine_rflags, B.ty,
                         7u, 0u, B.min_db, B.max_db,
                         B.fine_rflags2 | ws_f2 | (occ_single_q ? SM_FINE_F2_RO_PAINTER_OCC_ONE : 0u), cap_tiles,
                         B.stn_front_cfg, B.stn_back_cfg, B.stn_refs, B.eff_stest ? 1u : 0u };
        {
            SmXrayGpuScope _xg_fn(sub_cb, 7, "  -> Occ.Fine(K=%u st=%d)", K, (int)B.eff_stest);
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B.fine_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
            if (occ_single_q && pers_fine) {
                // Opt 20.2: 1 persistent CTA per SM (78 CTAs on H20) -> 78 global atomics TOTAL vs 28,800 (3.58ms -> 0.04ms)!
                uint32_t occ_wgs = std::min<uint32_t>(dev->hopper.sm_count ? dev->hopper.sm_count : 78u,
                                                      std::max<uint32_t>(1u, B.tx * B.ty));
                dev->fn.CmdDispatch(scb->real_cb, occ_wgs, 1, 1);
            } else {
                ensure_m_ind_bar();
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
            }
        }
        sm_cb_mark_comp(scb);
        scb->comp_state_dirty = true;
        B.active = false;
        B.is_occ_direct = false;
        B.occ_qp = nullptr;
        B.draws.clear();
        B.accum_verts = 0;
        B.accum_tris = 0;
        return;
}

static void sm_batch_emit_blend_peel(SmBatchRasterCtx& ctx) {
    SmCommandBuffer* scb = ctx.scb;
    SmCommandBuffer* sub_cb = ctx.sub_cb;
    SmDevice* dev = ctx.dev;
    SmDrawBatch& B = *ctx.B;
    SmRasterSlot& S = *ctx.S;
    const uint32_t K = ctx.K;
    const uint32_t cap_tiles = ctx.cap_tiles;
    const uint32_t tile_wgs = ctx.tile_wgs;
    const uint32_t b_max_tpt = ctx.b_max_tpt;
    const uint32_t b_stn_fl = ctx.b_stn_fl;
    const uint32_t bp_base = ctx.bp_base;
    const VkDeviceSize pers_tile_ind_off = ctx.pers_tile_ind_off;
    const uint64_t dep_bda = ctx.dep_bda;
    const uint64_t hiz_bda = ctx.hiz_bda;
    const bool pers_fine = ctx.pers_fine;
    const bool pers_fs = ctx.pers_fs;
    const bool pers_dh = ctx.pers_dh;
    const bool is_single_small = ctx.is_single_small;
    const bool b_is_msaa = ctx.b_is_msaa;
    const bool batch_compact_stn = ctx.batch_compact_stn;
    const bool need_mat_slots = ctx.need_mat_slots;
    const bool kNoOptV33PfpM = sm_config().no_opt_v33_pfp;
    bool& m_ind_bar_done = ctx.m_ind_bar_done;
    auto ensure_m_ind_bar = [&]() { ctx.ensure_m_ind_bar(); };
    auto bind_batch_fs = [&](uint32_t s, bool p, VkPipeline ov = VK_NULL_HANDLE) { ctx.bind_batch_fs(s, p, ov); };
    (void)K; (void)hiz_bda; (void)pers_dh;
        // --- v2.0 Tile-SRAM Fused Raster + Inline FS (SM_FS_MODE == 4) for Homogeneous Alpha-Blend! ---
        //   0 Fine dispatch, 0 Fine->FS barrier, 0 vis_px traffic, UNLIMITED exact layers (<=2048/tile via SMEM Bitonic sort)!
        static const bool kNoFusedBlend = (sm_config().no_fused_blend);
        const bool can_fused_m4 = (!kNoFusedBlend && sm_get_raster_path_mode() != SmRasterPathMode::REFERENCE &&
                                   dev->has_bda && !is_single_small &&
                                   (!B.eff_stest || (B.dep_img != nullptr && B.dep_img->stencil_buf != VK_NULL_HANDLE)) &&
                                   !B.fs_owner_pipe->fs_writes_depth &&
                                   B.fs_owner_pipe->fs_fused_blend_ok &&
                                   S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL);
        const uint32_t b_m4_vm = sm_m4_var_mask(B.eff_stest, (B.dep_img != nullptr && B.dep_img->stencil_buf != VK_NULL_HANDLE),
                                                B.eff_dwrite, B.eff_dtest,
                                                ((B.fine_rflags & SM_RFLAG_DEPTH_BOUNDS_EN) != 0u) || ((B.fs_ubo_cpu.extra_cfg & 512u) != 0u),
                                                B.dep_img != nullptr, B.fs_ubo_cpu.extra_cfg);
        VkPipeline m4_pipe = can_fused_m4 ? sm_get_fs_m4_pipe(dev, B.fs_owner_pipe, b_m4_vm, false) : VK_NULL_HANDLE;
        if (m4_pipe != VK_NULL_HANDLE && m4_pipe != B.fs_owner_pipe->fs_comp_pipe) {
            auto* fup = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO));
            fup->peel_in_base  = 0u;
            fup->ws_cursor_idx = 0u;
            fup->mat_filter_id = 0u;
            fup->extra_cfg     = (B.fs_ubo_cpu.extra_cfg & ~8388608u) | 32768u;
            if (B.eff_stest && ((B.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u)) {
                fup->stencil_enable = (B.fs_ubo_cpu.stencil_enable & ~0x74u) | 4u | ((sm_rflag_depth_op(B.fine_rflags)) << 4u);
            }
            fup->qv_vb0_lo     = (uint32_t)(S.tile_count_bda & 0xFFFFFFFFULL);
            fup->qv_vb0_hi     = (uint32_t)(S.tile_count_bda >> 32);
            fup->qv_vb1_lo     = (uint32_t)(S.tile_bins_bda & 0xFFFFFFFFULL);
            fup->qv_vb1_hi     = (uint32_t)(S.tile_bins_bda >> 32);
            fup->qv_vb0_stride = b_max_tpt;
            fup->qv_vb1_stride = cap_tiles;
            fup->qv_vcount     = B.fine_rflags;
            fup->qv_fvert      = B.ty;
            fup->qv_finst      = B.fine_rflags2;
            ensure_m_ind_bar();
            {
                auto* _fp4 = B.fs_owner_pipe;
                uint32_t _bm = 0u, _br = 0u;
                for (uint32_t _r = 0u; _r < SM_MAX_MRT; ++_r) {
                    if (_fp4->blend_enable[_r] && (_fp4->color_write_mask[_r] & 0xFu)) {
                        if (_bm == 0u) _br = _r;
                        _bm |= (1u << _r);
                    }
                }
                SmXrayGpuScope _xg_m4(sub_cb, 7, "  -> M.M4(tris=%u p=#%u bm=%x bl=%u/%u/%u/%u/%u/%u wm=%x d=%d)",
                    B.accum_tris, _fp4->seq_id, _bm,
                    (unsigned)_fp4->src_color_blend[_br], (unsigned)_fp4->dst_color_blend[_br], (unsigned)_fp4->color_blend_op[_br],
                    (unsigned)_fp4->src_alpha_blend[_br], (unsigned)_fp4->dst_alpha_blend[_br], (unsigned)_fp4->alpha_blend_op[_br],
                    (unsigned)_fp4->color_write_mask[_br], (int)_fp4->fs_has_discard);
                bind_batch_fs(B.fs_slot, false, m4_pipe);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
            }
            if (B.eff_dwrite && B.can_use_hiz) emit_pure_compute_barrier(scb);
        } else {
        // --- v1.4/v1.6/v2.0 Batched Single-Pass Register Top-K Alpha-Blend Peeling (+ Lossless Sparse Overflow Continuation!) ---
        const uint64_t b_vis_cap_px = S.vis_cap_px ? S.vis_cap_px : ((uint64_t)S.cur_w * (uint64_t)S.cur_h);
        const uint32_t sp_k = sm_clamp_kdp_to_vis(sm_blend_peel_layers(B.eff_dtest && B.dep_img != nullptr), B.W, B.H, b_vis_cap_px);
        const uint32_t nt = B.tx * B.ty;
        const bool b_ovf = !batch_compact_stn && !is_single_small &&
                           (B.is_indirect || B.accum_tris > sp_k) &&
                           sm_sp_ovf_fits(S, nt, false, false, sp_k, true);
        const uint32_t b_clean_base = b_ovf ? sm_sp_ovf_clean_base(nt, false, false, sp_k) : 0u;
        uint32_t ovf_slots[6] = { B.fs_slot, B.fs_slot, B.fs_slot, B.fs_slot, B.fs_slot, B.fs_slot };
        uint32_t n_ovf_b = 0u;
        auto* fup_bp0 = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO));
        VkPipeline bp_p1 = (!kNoOptV33PfpM && !batch_compact_stn && pers_fs)
                           ? sm_get_fs_mode_pipe(dev, B.fs_owner_pipe, 1u, false) : VK_NULL_HANDLE;
        const bool can_pers_bp0 = (bp_p1 != VK_NULL_HANDLE && bp_p1 != B.fs_owner_pipe->fs_comp_pipe);
        if (can_pers_bp0) {
            fup_bp0->ws_cursor_idx = (8u << 16u) | SM_DC_WS_FS_0;
            fup_bp0->direct_2d = 0u;
        }
        uint32_t base_bp_ec = (B.fs_ubo_cpu.extra_cfg & ~SM_FS_SP_K_MASK) | sm_fs_sp_k_bits(sp_k);
        if (b_ovf) {
            n_ovf_b = sm_sp_ovf_rounds_for_k(sp_k, true);
            if (!B.is_indirect && B.accum_tris > sp_k && sp_k > 0u)
                n_ovf_b = std::min(n_ovf_b, (B.accum_tris - 1u) / sp_k);
            uint32_t eff_ec = base_bp_ec | 8388608u;
            fup_bp0->extra_cfg = eff_ec;
            SmFsParamsUBO fu = B.fs_ubo_cpu;
            fu.direct_2d        = 0u;
            fu.vert_stride_vec4 = B.vert_stride_vec4;
            if (need_mat_slots) fu.batch_push_base = bp_base;
            fu.extra_cfg        = eff_ec;
            fu.peel_in_base     = b_clean_base + 3u * nt;
            const uint32_t n_s = std::min<uint32_t>(std::max<uint32_t>(1u, n_ovf_b), 6u);
            for (uint32_t r = 1u; r <= n_s; ++r) {
                uint32_t sl = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
                fu.ws_cursor_idx = (sm_sp_ovf_fs_hdr(r) << 16u) | (SM_DC_WS_PEEL_FS + (r - 1u));
                memcpy((uint8_t*)dev->rast.fs_ubo_ptr + sl * sizeof(SmFsParamsUBO), &fu, sizeof(SmFsParamsUBO));
                ovf_slots[r - 1u] = sl;
            }
        } else if (base_bp_ec != B.fs_ubo_cpu.extra_cfg) {
            fup_bp0->extra_cfg = base_bp_ec;
        }
        uint32_t ws_f2 = sm_fine_ws_flags2(pers_fine, SM_DC_WS_FINE_0, SM_DC_WS_BASE);
        SmFinePC fpc = { B.W, B.H, B.tx, b_max_tpt, B.fine_rflags | (is_single_small ? SM_RFLAG_SMALL_TRI_DIRECT : 0u), B.ty,
                         5u, 0u, B.min_db, B.max_db,
                         B.fine_rflags2 | SM_FINE_F2_BLEND_ORDER | ws_f2 | sm_fine_sp_k_bits(sp_k) | (b_ovf ? (SM_FINE_F2_SP_OVF_EMIT | (1u << SM_FINE_F2_SP_OVF_SEL_SHIFT)) : 0u),
                         cap_tiles, B.stn_front_cfg, B.stn_back_cfg, B.stn_refs, b_stn_fl };
        {
            SmXrayGpuScope _xg_fn(sub_cb, 7, "  -> M.Fine(bpeel sp_k=%u)", sp_k);
            uint64_t b_stn_bda = B.dep_img ? B.dep_img->stencil_bda : 0ULL;
            if (b_is_msaa || !sm_hopper_try_fine_bpeel(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, dep_bda, S.active_tiles_bda, S.ind_disp_bda, b_stn_bda,
                    B.W, B.H, B.tx, B.ty, b_max_tpt,
                    fpc.flags, fpc.flags2, B.min_db, B.max_db, cap_tiles,
                    fpc.stn_front_cfg, fpc.stn_back_cfg, fpc.stn_refs, fpc.stn_flags, tile_wgs)) {
                ensure_m_ind_bar();
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B.fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
            }
        }
        if (batch_compact_stn || (!can_pers_bp0 && !m_ind_bar_done)) {
            emit_bin_to_indirect_barrier(scb);
            m_ind_bar_done = true;
        } else {
            emit_pure_compute_barrier(scb);
        }

        {
            SmXrayGpuScope _xg_mfs(sub_cb, 7, "  -> M.FS(bpeel r=0)");
            if (can_pers_bp0) {
                bind_batch_fs(B.fs_slot, true, bp_p1);
                dev->fn.CmdDispatch(scb->real_cb, tile_wgs, 1, 1);
            } else {
                bind_batch_fs(B.fs_slot, false);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf,
                                            batch_compact_stn ? ((VkDeviceSize)SM_DC_PEEL_HDR_BASE * 4u) : 32u);
            }
        }
        if (b_ovf) {
            static const bool kNoHopperOvfDirectM = (sm_config().no_hopper_ovf_direct);
            static const bool kNoOptV32PersOvfM   = (sm_config().no_opt_v32_pers_ovf_fs);
            const uint32_t ovf_wgs_m = dev->hopper.sm_count ? dev->hopper.sm_count : 78u;
            const uint32_t n_ovf = n_ovf_b;
            VkPipeline ovf_p1 = (!kNoOptV32PersOvfM && pers_fs && pers_fine && !kNoHopperOvfDirectM)
                                ? sm_get_fs_mode_pipe(dev, B.fs_owner_pipe, 1u, false) : VK_NULL_HANDLE;
            const bool can_pers_ovf_fs = (ovf_p1 != VK_NULL_HANDLE && ovf_p1 != B.fs_owner_pipe->fs_comp_pipe);
            if (pers_fine && !kNoHopperOvfDirectM) emit_pure_compute_barrier(scb);
            else                                   emit_bin_to_indirect_barrier(scb);
            SmXrayGpuScope _xg_movf(sub_cb, 7, "  -> M.Ovf(bpeel r=%u)", n_ovf);
            for (uint32_t r = 1u; r <= n_ovf; ++r) {
                const uint32_t pp = (r - 1u) & 1u;
                const uint32_t in_base = b_clean_base + (1u + pp) * nt;
                const uint32_t in_hdr = sm_sp_ovf_peel_hdr(r);
                const VkDeviceSize in_hdr_off = (VkDeviceSize)in_hdr * 4u;
                const VkDeviceSize fs_hdr_off = (VkDeviceSize)sm_sp_ovf_fs_hdr(r) * 4u;
                const bool is_last = (r == n_ovf);
                uint32_t cf2 = B.fine_rflags2 | SM_FINE_F2_BLEND_ORDER | sm_fine_sp_k_bits(sp_k) | SM_FINE_F2_SP_CONT_ROUND |
                               (is_last ? (0x00800000u | sm_sp_ovf_sel_bits(r)) : (0x00040000u | sm_sp_ovf_sel_bits(r + 1u)));
                bool bp_ovf_ok = false;
                {
                    SmXrayGpuScope _xg_mof(sub_cb, 7, "    -> M.Ovf.Fine(r=%u)", r);
                    if (!kNoHopperOvfDirectM && pers_fine && r <= 8u) {
                        const uint32_t ovf_ws_f2 = sm_fine_ws_flags2(true, SM_DC_WS_PEEL_FINE + (r - 1u), SM_DC_WS_BASE);
                        const uint64_t b_stn_bda = B.dep_img ? B.dep_img->stencil_bda : 0ULL;
                        bp_ovf_ok = sm_hopper_try_fine_bpeel(
                            scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                            S.vis_bda, dep_bda, S.active_tiles_bda, S.ind_disp_bda, b_stn_bda,
                            B.W, B.H, B.tx, B.ty, b_max_tpt,
                            B.fine_rflags & ~SM_RFLAG_DIRECT_2D, cf2 | ovf_ws_f2, B.min_db, B.max_db, cap_tiles,
                            B.stn_front_cfg, B.stn_back_cfg, B.stn_refs, b_stn_fl, tile_wgs,
                            in_base, in_hdr);
                    }
                    if (!bp_ovf_ok) {
                        if (!kNoHopperOvfDirectM && pers_fine && r == 1u) emit_bin_to_indirect_barrier(scb);
                        SmFinePC cfpc = { B.W, B.H, B.tx, b_max_tpt, B.fine_rflags & ~SM_RFLAG_DIRECT_2D, B.ty,
                                          5u, in_base, B.min_db, B.max_db, cf2, cap_tiles,
                                          B.stn_front_cfg, B.stn_back_cfg, B.stn_refs, b_stn_fl };
                        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B.fine_ds, 0, nullptr);
                        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cfpc), &cfpc);
                        dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, in_hdr_off);
                    }
                }
                const bool round_pers_fs = (can_pers_ovf_fs && bp_ovf_ok && r <= 6u);
                if (round_pers_fs) emit_pure_compute_barrier(scb);
                else               emit_bin_to_indirect_barrier(scb);

                {
                    SmXrayGpuScope _xg_mos(sub_cb, 7, "    -> M.Ovf.FS(r=%u)", r);
                    if (round_pers_fs) {
                        bind_batch_fs(ovf_slots[r - 1u], true, ovf_p1);
                        dev->fn.CmdDispatch(scb->real_cb, std::min<uint32_t>(ovf_wgs_m, std::max<uint32_t>(1u, nt)), 1, 1);
                    } else {
                        bind_batch_fs(ovf_slots[0], false);
                        dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, fs_hdr_off);
                    }
                }
                emit_pure_compute_barrier(scb);
            }
            const bool pers_cl_m = (pers_fine && !kNoOptV32PersOvfM);
            const uint32_t cl_f2_m = sm_fine_sp_k_bits(sp_k) |
                                     (pers_cl_m ? (4u | ((SM_DC_WS_PEEL_CLEAN - SM_DC_WS_BASE) << 3u) | (5u << 8u)) : 0u);
            SmFinePC clpc = { B.W, B.H, B.tx, b_max_tpt, B.fine_rflags & ~(SM_RFLAG_DIRECT_2D | SM_RFLAG_SMALL_TRI_DIRECT), B.ty,
                              3u, b_clean_base, B.min_db, B.max_db, cl_f2_m, cap_tiles };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B.fine_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(clpc), &clpc);
            if (pers_cl_m) dev->fn.CmdDispatch(scb->real_cb, std::min<uint32_t>(ovf_wgs_m, std::max<uint32_t>(1u, nt)), 1, 1);
            else           dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(SM_DC_PEEL_HDR_BASE + 16u) * 4u);
        }
        if (B.eff_dwrite && B.can_use_hiz) emit_pure_compute_barrier(scb);
        } // end else (fallback sp_blend + sparse continuation)
}

static void sm_batch_emit_discard_peel(SmBatchRasterCtx& ctx) {
    SmCommandBuffer* scb = ctx.scb;
    SmCommandBuffer* sub_cb = ctx.sub_cb;
    SmDevice* dev = ctx.dev;
    SmDrawBatch& B = *ctx.B;
    SmRasterSlot& S = *ctx.S;
    const SmBatchPlanDecision& plan = *ctx.plan;
    const uint32_t K = ctx.K;
    const uint32_t cap_tiles = ctx.cap_tiles;
    const uint32_t tile_wgs = ctx.tile_wgs;
    const uint32_t b_max_tpt = ctx.b_max_tpt;
    const uint32_t b_stn_fl = ctx.b_stn_fl;
    const uint32_t bp_base = ctx.bp_base;
    const VkDeviceSize pers_tile_ind_off = ctx.pers_tile_ind_off;
    const uint64_t dep_bda = ctx.dep_bda;
    const uint64_t hiz_bda = ctx.hiz_bda;
    const bool pers_fine = ctx.pers_fine;
    const bool pers_fs = ctx.pers_fs;
    const bool pers_dh = ctx.pers_dh;
    const bool is_single_small = ctx.is_single_small;
    const bool b_is_msaa = ctx.b_is_msaa;
    const bool batch_compact_stn = ctx.batch_compact_stn;
    const bool need_mat_slots = ctx.need_mat_slots;
    bool& m_ind_bar_done = ctx.m_ind_bar_done;
    bool& fused_dep_hiz_done = ctx.fused_dep_hiz_done;
    auto ensure_m_ind_bar = [&]() { ctx.ensure_m_ind_bar(); };
    auto bind_batch_fs = [&](uint32_t s, bool p, VkPipeline ov = VK_NULL_HANDLE) { ctx.bind_batch_fs(s, p, ov); };
    (void)K;
        // --- Wave 2A: SM_FS_MODE == 5 Tile-SRAM Commutative Inline Alpha-Test (non-wave direct path) ---
        const uint64_t vis_cap_px = S.vis_cap_px ? S.vis_cap_px : ((uint64_t)S.cur_w * (uint64_t)S.cur_h);
        const int b_stn_wo = sm_stn_writeonly_mode(B.eff_stest, B.stn_front_cfg, B.stn_back_cfg);
        const bool b_m5_dop_ok = plan.m5_dop_ok;
        const bool b_m5_vis = B.has_col_rt;
        const bool can_b_m5 = (sm_mode5_enabled() && dev->has_bda && !is_single_small && !b_is_msaa &&
                               !batch_compact_stn && B.eff_dwrite && b_m5_dop_ok &&
                               (B.fs_extra_cfg & 1024u) == 0u &&
                               S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL &&
                               B.fs_owner_pipe->fs_mode5_atest_ok && !B.fs_owner_pipe->fs_writes_depth &&
                               !B.fs_owner_pipe->fs_sem.has_side_effects() &&
                               (b_m5_vis ? ((b_stn_wo == 0 || b_stn_wo == 1) && ((uint64_t)B.W * (uint64_t)B.H <= vis_cap_px))
                                         : (b_stn_wo == 0)));
        VkPipeline b_m5_pipe = can_b_m5 ? sm_get_fs_mode_pipe(dev, B.fs_owner_pipe, 5u, false) : VK_NULL_HANDLE;
        if (b_m5_pipe != VK_NULL_HANDLE && b_m5_pipe != B.fs_owner_pipe->fs_comp_pipe) {
            SmFsParamsUBO fu0 = B.fs_ubo_cpu;
            fu0.vert_stride_vec4 = B.vert_stride_vec4;
            if (need_mat_slots) fu0.batch_push_base = bp_base;
            fu0.peel_in_base  = 0u;
            fu0.ws_cursor_idx = 0u;
            fu0.mat_filter_id = 0u;
            fu0.extra_cfg     = (B.fs_extra_cfg & ~((7u << 12u) | 32768u | 8388608u | 0x08000000u)) |
                                (b_m5_vis ? 0x08000000u : 0u);
            fu0.qv_vb0_lo     = (uint32_t)(S.tile_count_bda & 0xFFFFFFFFULL);
            fu0.qv_vb0_hi     = (uint32_t)(S.tile_count_bda >> 32);
            fu0.qv_vb1_lo     = (uint32_t)(S.tile_bins_bda & 0xFFFFFFFFULL);
            fu0.qv_vb1_hi     = (uint32_t)(S.tile_bins_bda >> 32);
            fu0.qv_vb0_stride = b_max_tpt;
            fu0.qv_vb1_stride = cap_tiles;
            fu0.qv_vcount     = B.fine_rflags;
            memcpy((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO), &fu0, sizeof(SmFsParamsUBO));
            ensure_m_ind_bar();
            {
                SmXrayGpuScope _xg_m5(sub_cb, 7, "  -> M.M5(vis=%d)", (int)b_m5_vis);
                bind_batch_fs(B.fs_slot, false, b_m5_pipe);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
            }
            if (b_m5_vis) {
                emit_pure_compute_barrier(scb);
                uint32_t s_b = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
                SmFsParamsUBO fu1 = B.fs_ubo_cpu;
                fu1.vert_stride_vec4 = B.vert_stride_vec4;
                if (need_mat_slots) fu1.batch_push_base = bp_base;
                fu1.peel_in_base  = 0u;
                fu1.ws_cursor_idx = 0u;
                fu1.mat_filter_id = 0u;
                fu1.extra_cfg     = (B.fs_extra_cfg & ~((7u << 12u) | 32768u | 8388608u | 0x08000000u | 2048u));
                memcpy((uint8_t*)dev->rast.fs_ubo_ptr + s_b * sizeof(SmFsParamsUBO), &fu1, sizeof(SmFsParamsUBO));
                bind_batch_fs(s_b, false);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
            }
            emit_pure_compute_barrier(scb);
            {
                const bool m5_do_hiz = (B.eff_dwrite && B.can_use_hiz);
                bool cleared_m5_ptx = (!m5_do_hiz) && sm_hopper_try_clear_active_tiles(
                    scb, S.tile_count_bda, S.active_tiles_bda, S.ind_disp_bda,
                    cap_tiles, (B.fine_rflags & SM_RFLAG_DIRECT_2D) != 0u ? 1u : 0u, B.tx * B.ty);
                if (!cleared_m5_ptx) {
                    const uint32_t ws_f2 = pers_dh ? (4u | ((SM_DC_WS_PEEL_CLEAN - SM_DC_WS_BASE) << 3u)) : 0u;
                    SmFinePC clrpc = { B.W, B.H, B.tx, b_max_tpt, B.fine_rflags, B.ty,
                                       9u, 0u, B.min_db, B.max_db, (m5_do_hiz ? 4096u : 0u) | ws_f2, cap_tiles };
                    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B.fine_ds, 0, nullptr);
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(clrpc), &clrpc);
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_dh ? pers_tile_ind_off : 32u);
                }
                if (m5_do_hiz && B.dep_img) B.dep_img->hiz_has_occluders = true;
                fused_dep_hiz_done = true;
            }
        } else {
        // --- v1.4/v2.0 Single-Pass Register Top-K GPU Depth-Peeling Mega-Batch (+ Lossless Sparse Overflow Continuation!) ---
        const uint32_t kDiscardPeelsColor = sm_discard_peel_layers();
        static const bool kSinglePassPeel = (!sm_config().no_sp_peel);
        const uint32_t kDiscardPeels = sm_clamp_kdp_to_vis(kDiscardPeelsColor, B.W, B.H, vis_cap_px);
        const bool use_sp_peel = kSinglePassPeel && kDiscardPeels <= 10u &&
                                 ((uint64_t)kDiscardPeels * (uint64_t)B.W * (uint64_t)B.H <= vis_cap_px);
        if (use_sp_peel) {
            const uint32_t nt = B.tx * B.ty;
            const bool b_ovf = !batch_compact_stn && !is_single_small &&
                               (B.is_indirect || B.accum_tris > kDiscardPeels) &&
                               sm_sp_ovf_fits(S, nt, false, false, kDiscardPeels);
            const uint32_t b_clean_base = b_ovf ? sm_sp_ovf_clean_base(nt, false, false, kDiscardPeels) : 0u;
            uint32_t ovf_slots_d[6] = { B.fs_slot, B.fs_slot, B.fs_slot, B.fs_slot, B.fs_slot, B.fs_slot };
            uint32_t n_ovf_d = 0u;
            auto* fup_dp0 = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO));
            uint32_t base_dp_ec = (B.fs_ubo_cpu.extra_cfg & ~SM_FS_SP_K_MASK) | sm_fs_sp_k_bits(kDiscardPeels);
            if (b_ovf) {
                n_ovf_d = sm_sp_ovf_rounds_for_k(kDiscardPeels, false);
                if (!B.is_indirect && B.accum_tris > kDiscardPeels && kDiscardPeels > 0u)
                    n_ovf_d = std::min(n_ovf_d, (B.accum_tris - 1u) / kDiscardPeels);
                uint32_t eff_ec = base_dp_ec | 8388608u;
                fup_dp0->extra_cfg = eff_ec;
                SmFsParamsUBO fu = B.fs_ubo_cpu;
                fu.direct_2d        = 0u;
                fu.vert_stride_vec4 = B.vert_stride_vec4;
                if (need_mat_slots) fu.batch_push_base = bp_base;
                fu.extra_cfg        = eff_ec;
                fu.peel_in_base     = b_clean_base + 3u * nt;
                const uint32_t n_s = std::min<uint32_t>(std::max<uint32_t>(1u, n_ovf_d), 6u);
                for (uint32_t r = 1u; r <= n_s; ++r) {
                    uint32_t sl = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
                    fu.ws_cursor_idx = (sm_sp_ovf_fs_hdr(r) << 16u) | (SM_DC_WS_PEEL_FS + (r - 1u));
                    memcpy((uint8_t*)dev->rast.fs_ubo_ptr + sl * sizeof(SmFsParamsUBO), &fu, sizeof(SmFsParamsUBO));
                    ovf_slots_d[r - 1u] = sl;
                }
            } else if (base_dp_ec != B.fs_ubo_cpu.extra_cfg) {
                fup_dp0->extra_cfg = base_dp_ec;
            }
            uint32_t ws_f2 = sm_fine_ws_flags2(pers_fine, SM_DC_WS_FINE_0, SM_DC_WS_BASE);
            SmFinePC fpc = { B.W, B.H, B.tx, b_max_tpt, B.fine_rflags, B.ty,
                             4u, 0u, B.min_db, B.max_db,
                             B.fine_rflags2 | ws_f2 | sm_fine_sp_k_bits(kDiscardPeels) | (b_ovf ? (SM_FINE_F2_SP_OVF_EMIT | (1u << SM_FINE_F2_SP_OVF_SEL_SHIFT)) : 0u),
                             cap_tiles };
            if (b_is_msaa || b_stn_fl != 0u ||
                !sm_hopper_try_fine_sp(scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                                       S.vis_bda, dep_bda, S.active_tiles_bda, hiz_bda, S.ind_disp_bda,
                                       B.W, B.H, B.tx, B.ty, b_max_tpt,
                                       fpc.flags, fpc.flags2, B.min_db, B.max_db, cap_tiles, tile_wgs)) {
                ensure_m_ind_bar();
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B.fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
            }
            if (!pers_fs && !m_ind_bar_done) {
                emit_bin_to_indirect_barrier(scb);
                m_ind_bar_done = true;
            } else {
                emit_pure_compute_barrier(scb);
            }

            bind_batch_fs(B.fs_slot, pers_fs);
            if (pers_fs) dev->fn.CmdDispatch(scb->real_cb, tile_wgs, 1, 1);
            else         dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
            if (b_ovf) {
                static const bool kNoHopperOvfDirectD = (sm_config().no_hopper_ovf_direct);
                static const bool kNoOptV32PersOvfD   = (sm_config().no_opt_v32_pers_ovf_fs);
                const uint32_t ovf_wgs_d = dev->hopper.sm_count ? dev->hopper.sm_count : 78u;
                const uint32_t n_ovf = n_ovf_d;
                VkPipeline ovf_p1 = (!kNoOptV32PersOvfD && pers_fs && pers_fine && b_stn_fl == 0u && !kNoHopperOvfDirectD)
                                    ? sm_get_fs_mode_pipe(dev, B.fs_owner_pipe, 1u, false) : VK_NULL_HANDLE;
                const bool can_pers_ovf_fs = (ovf_p1 != VK_NULL_HANDLE && ovf_p1 != B.fs_owner_pipe->fs_comp_pipe);
                if (b_stn_fl == 0u && pers_fine && !kNoHopperOvfDirectD) emit_pure_compute_barrier(scb);
                else                                                     emit_bin_to_indirect_barrier(scb);
                for (uint32_t r = 1u; r <= n_ovf; ++r) {
                    const uint32_t pp = (r - 1u) & 1u;
                    const uint32_t in_base = b_clean_base + (1u + pp) * nt;
                    const uint32_t in_hdr = sm_sp_ovf_peel_hdr(r);
                    const VkDeviceSize in_hdr_off = (VkDeviceSize)in_hdr * 4u;
                    const VkDeviceSize fs_hdr_off = (VkDeviceSize)sm_sp_ovf_fs_hdr(r) * 4u;
                    const bool is_last = (r == n_ovf);
                    uint32_t cf2 = B.fine_rflags2 | sm_fine_sp_k_bits(kDiscardPeels) | SM_FINE_F2_SP_CONT_ROUND |
                                   (is_last ? (0x00800000u | sm_sp_ovf_sel_bits(r)) : (0x00040000u | sm_sp_ovf_sel_bits(r + 1u)));
                    bool ovf_hopper_ok = false;
                    if (!kNoHopperOvfDirectD && b_stn_fl == 0u && pers_fine && r <= 8u) {
                        const uint32_t ovf_ws_f2 = sm_fine_ws_flags2(true, SM_DC_WS_PEEL_FINE + (r - 1u), SM_DC_WS_BASE);
                        ovf_hopper_ok = sm_hopper_try_fine_sp(
                            scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                            S.vis_bda, dep_bda, S.active_tiles_bda, hiz_bda, S.ind_disp_bda,
                            B.W, B.H, B.tx, B.ty, b_max_tpt,
                            B.fine_rflags & ~SM_RFLAG_DIRECT_2D, cf2 | ovf_ws_f2, B.min_db, B.max_db, cap_tiles, tile_wgs,
                            in_base, in_hdr);
                    }
                    if (!ovf_hopper_ok) {
                        if (!kNoHopperOvfDirectD && b_stn_fl == 0u && pers_fine && r == 1u) emit_bin_to_indirect_barrier(scb);
                        SmFinePC cfpc = { B.W, B.H, B.tx, b_max_tpt, B.fine_rflags & ~SM_RFLAG_DIRECT_2D, B.ty,
                                          4u, in_base, B.min_db, B.max_db, cf2, cap_tiles };
                        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B.fine_ds, 0, nullptr);
                        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cfpc), &cfpc);
                        dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, in_hdr_off);
                    }
                    const bool round_pers_fs = (can_pers_ovf_fs && ovf_hopper_ok && r <= 6u);
                    if (round_pers_fs) emit_pure_compute_barrier(scb);
                    else               emit_bin_to_indirect_barrier(scb);

                    if (round_pers_fs) {
                        bind_batch_fs(ovf_slots_d[r - 1u], true, ovf_p1);
                        dev->fn.CmdDispatch(scb->real_cb, std::min<uint32_t>(ovf_wgs_d, std::max<uint32_t>(1u, nt)), 1, 1);
                    } else {
                        bind_batch_fs(ovf_slots_d[0], false);
                        dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, fs_hdr_off);
                    }
                    emit_pure_compute_barrier(scb);
                }
                const bool pers_cl_d = (pers_fine && !kNoOptV32PersOvfD);
                const uint32_t cl_f2_d = sm_fine_sp_k_bits(kDiscardPeels) |
                                         (pers_cl_d ? (4u | ((SM_DC_WS_PEEL_CLEAN - SM_DC_WS_BASE) << 3u) | (5u << 8u)) : 0u);
                SmFinePC clpc = { B.W, B.H, B.tx, b_max_tpt, B.fine_rflags & ~(SM_RFLAG_DIRECT_2D | SM_RFLAG_SMALL_TRI_DIRECT), B.ty,
                                  3u, b_clean_base, B.min_db, B.max_db, cl_f2_d, cap_tiles };
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B.fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(clpc), &clpc);
                if (pers_cl_d) dev->fn.CmdDispatch(scb->real_cb, std::min<uint32_t>(ovf_wgs_d, std::max<uint32_t>(1u, nt)), 1, 1);
                else           dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(SM_DC_PEEL_HDR_BASE + 16u) * 4u);
            }
            if (B.eff_dwrite && B.can_use_hiz) emit_pure_compute_barrier(scb);
        } else {
            ensure_m_ind_bar();
            const uint32_t num_tiles = B.tx * B.ty;
            const VkDeviceSize disp_offs[4] = { 32u, (SM_DC_PEEL_HDR_BASE + 0u) * 4u, (SM_DC_PEEL_HDR_BASE + 4u) * 4u, (SM_DC_PEEL_HDR_BASE + 8u) * 4u };
            const uint32_t mp_iters = std::min<uint32_t>(kDiscardPeels, 4u);
            for (uint32_t iter = 0u; iter < mp_iters; ++iter) {
                bool use_p = (pers_fine && iter == 0u);
                uint32_t ws_f2 = use_p ? (4u | (((SM_DC_WS_PEEL_FINE + iter) - SM_DC_WS_BASE) << 3u) | (iter << 8u)) : 0u;
                SmFinePC fpc = { B.W, B.H, B.tx, b_max_tpt, B.fine_rflags, B.ty,
                                 (iter == 0u) ? 1u : 2u, iter * num_tiles, B.min_db, B.max_db, B.fine_rflags2 | ws_f2, cap_tiles };
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B.fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, use_p ? pers_tile_ind_off : disp_offs[iter]);
                emit_pure_compute_barrier(scb);

                bind_batch_fs(B.fs_peel_slots[iter], pers_fs);
                if (pers_fs) dev->fn.CmdDispatch(scb->real_cb, tile_wgs, 1, 1);
                else         dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, disp_offs[iter]);
                if (iter + 1u == kDiscardPeels) emit_pure_compute_barrier(scb);
                else                            emit_bin_to_indirect_barrier(scb);
            }
            uint32_t clean_ws_f2 = sm_fine_ws_flags2(pers_fine, SM_DC_WS_PEEL_CLEAN, SM_DC_WS_BASE);
            SmFinePC cpc = { B.W, B.H, B.tx, b_max_tpt, B.fine_rflags, B.ty,
                             3u, 0u, B.min_db, B.max_db, B.fine_rflags2 | clean_ws_f2, cap_tiles };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B.fine_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
            dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
            if (B.eff_dwrite && B.can_use_hiz) emit_pure_compute_barrier(scb);
        }
        } // end else (Mode 5 vs SP-Peel)
}

static void sm_batch_emit_standard_fine_fs(SmBatchRasterCtx& ctx) {
    SmCommandBuffer* scb = ctx.scb;
    SmCommandBuffer* sub_cb = ctx.sub_cb;
    SmDevice* dev = ctx.dev;
    SmDrawBatch& B = *ctx.B;
    SmRasterSlot& S = *ctx.S;
    const uint32_t K = ctx.K;
    const uint32_t cap_tiles = ctx.cap_tiles;
    const uint32_t tile_wgs = ctx.tile_wgs;
    const uint32_t b_max_tpt = ctx.b_max_tpt;
    const uint32_t b_stn_fl = ctx.b_stn_fl;
    const uint32_t fuse_bits = ctx.fuse_bits;
    const VkDeviceSize pers_tile_ind_off = ctx.pers_tile_ind_off;
    const uint64_t dep_bda = ctx.dep_bda;
    const uint64_t hiz_bda = ctx.hiz_bda;
    const bool pers_fine = ctx.pers_fine;
    const bool pers_fs = ctx.pers_fs;
    const bool pers_dh = ctx.pers_dh;
    const bool is_single_small = ctx.is_single_small;
    const bool b_is_msaa = ctx.b_is_msaa;
    const bool has_fs = ctx.has_fs;
    const bool batch_compact_stn = ctx.batch_compact_stn;
    const bool can_fuse_dep = ctx.can_fuse_dep;
    const bool m_bin_direct_depth = ctx.m_bin_direct_depth;
    const bool hopper_uber_mega_done = ctx.hopper_uber_mega_done;
    const bool hopper_cluster_done = ctx.hopper_cluster_done;
    bool& m_ind_bar_done = ctx.m_ind_bar_done;
    bool& fused_dep_hiz_done = ctx.fused_dep_hiz_done;
    auto ensure_m_ind_bar = [&]() { ctx.ensure_m_ind_bar(); };
    auto bind_batch_fs = [&](uint32_t s, bool p, VkPipeline ov = VK_NULL_HANDLE) { ctx.bind_batch_fs(s, p, ov); };
        // --- PASS 3: ONE single GPU-Driven Capped Persistent Fine Rasterizer (+ Fused DepthOnly+HiZ when depth-only!) ---
        if (!hopper_uber_mega_done && !hopper_cluster_done) {
            uint32_t fine_ws_f2 = sm_fine_ws_flags2(pers_fine, SM_DC_WS_FINE_0, SM_DC_WS_BASE);
            uint32_t m_zvis_bit = (m_bin_direct_depth && can_fuse_dep) ? 0x08000000u : 0u;
            SmFinePC fpc = { B.W, B.H, B.tx, b_max_tpt,
                             B.fine_rflags | (is_single_small ? SM_RFLAG_SMALL_TRI_DIRECT : 0u), B.ty,
                             0u, 0u, B.min_db, B.max_db, B.fine_rflags2 | fine_ws_f2 | fuse_bits | m_zvis_bit, cap_tiles,
                             B.stn_front_cfg, B.stn_back_cfg, B.stn_refs, b_stn_fl };
            SmXrayGpuScope _xg_fn(sub_cb, 7, "  -> M.Fine(fuse=%d hasFS=%d)", (int)can_fuse_dep, (int)has_fs);
            bool b_painter_only = sm_fine_is_painter_only(fpc.flags, fpc.flags2);
            bool m_hopper_fine_ok = false;
            uint64_t b_stn_bda = B.dep_img ? B.dep_img->stencil_bda : 0ULL;
            if (!b_is_msaa && b_stn_fl == 0u && b_painter_only && !can_fuse_dep && !is_single_small && B.tx * B.ty <= 64u) {
                m_hopper_fine_ok = sm_hopper_try_painter_subtile_fine(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, dep_bda, B.W, B.H, B.tx, B.ty, b_max_tpt,
                    fpc.flags, fpc.flags2, B.min_db, B.max_db, cap_tiles, S.sync_bda);
            }
            if (!b_is_msaa && !m_hopper_fine_ok) {
                m_hopper_fine_ok = sm_hopper_try_fine_v17(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, dep_bda, S.active_tiles_bda, hiz_bda, S.ind_disp_bda, b_stn_bda,
                    B.W, B.H, B.tx, B.ty, b_max_tpt,
                    fpc.flags, fpc.flags2, B.min_db, B.max_db, cap_tiles,
                    fpc.stn_front_cfg, fpc.stn_back_cfg, fpc.stn_refs, fpc.stn_flags, tile_wgs);
            }
            if (!b_is_msaa && !m_hopper_fine_ok && b_stn_fl == 0u && !b_painter_only && !is_single_small) {
                m_hopper_fine_ok = sm_hopper_try_fine(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, dep_bda, S.active_tiles_bda, hiz_bda, S.ind_disp_bda,
                    B.W, B.H, B.tx, B.ty, b_max_tpt,
                    fpc.flags, fpc.flags2 & ~SM_FINE_F2_ZVIS_ONLY, B.min_db, B.max_db, cap_tiles, tile_wgs);
            }
            if (!m_hopper_fine_ok) {
                ensure_m_ind_bar();
                fpc.flags2 &= ~SM_FINE_F2_ZVIS_ONLY;
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B.fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
            }
        }
        if (can_fuse_dep) {
            fused_dep_hiz_done = true;
            if (B.can_use_hiz && B.dep_img) B.dep_img->hiz_has_occluders = true;
        } else {
            if (hopper_uber_mega_done || batch_compact_stn || (has_fs && !hopper_cluster_done && !pers_fs && !m_ind_bar_done)) {
                emit_bin_to_indirect_barrier(scb);
                m_ind_bar_done = true;
            } else if (!hopper_cluster_done) {
                emit_pure_compute_barrier(scb);
            }
            if (__builtin_expect(g_sm_tap_enabled && scb->tap_in_gbuf_rp, 0) && has_fs) {
                uint32_t max_di = 0;
                for (uint32_t i = 0; i < K; ++i) if (B.draws[i].draw_idx < 4096u) max_di = std::max(max_di, B.draws[i].draw_idx + 1u);
                std::vector<uint32_t> dmap(max_di, 0xFFFFFFFFu);
                for (uint32_t i = 0; i < K; ++i) if (B.draws[i].draw_idx < max_di) dmap[B.draws[i].draw_idx] = B.draws[i].tap_global_draw_id;
                sm_tap_stamp_vis_ids(scb, B.slot_id, B.W, B.H, dmap.data(), max_di, 0xFFFFFFFFu);
            }
            // --- PASS 4: ONE single Bindless Quad-FS OR Capped Persistent Depth-Only Dispatch for ALL K draws! ---
            if (has_fs) {
                if (hopper_cluster_done) {
                    // Cluster DSMEM bypassed active_tiles -> run FS directly in coherent 2D tile grid!
                    auto* fubo = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO));
                    fubo->direct_2d = 1u;
                    fubo->ws_cursor_idx = 0u;
                    bind_batch_fs(B.fs_slot, false);
                    dev->fn.CmdDispatch(scb->real_cb, B.tx, B.ty, 1);
                } else {
                    bool use_pfs = pers_fs && !batch_compact_stn;
                    bind_batch_fs(B.fs_slot, use_pfs);
                    if (use_pfs) dev->fn.CmdDispatch(scb->real_cb, tile_wgs, 1, 1);
                    else         dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf,
                                                             batch_compact_stn ? ((VkDeviceSize)SM_DC_PEEL_HDR_BASE * 4u) : 32u);
                }
                if (B.eff_dwrite && B.can_use_hiz) emit_pure_compute_barrier(scb);
            } else {
                struct { uint32_t w, h, dwrite, tx, ty, ws_cursor; } dpc = {
                    B.W, B.H,
                    ((B.eff_dwrite && B.dep_img != nullptr) ? 1u : 0u) |
                    (b_is_msaa ? (2u | ((B.fine_rflags & SM_RFLAG_MSAA_2X) ? 4u : 0u)) : 0u),
                    B.tx | (hopper_cluster_done ? 0x80000000u : 0u), B.ty,
                    (pers_dh && !hopper_cluster_done) ? SM_DC_WS_FS_0 : 0u
                };
                if (b_is_msaa || !sm_hopper_try_depth_only(scb, S.tri_setup_bda, S.vis_bda, dep_bda,
                                              S.active_tiles_bda, S.ind_disp_bda,
                                              dpc.w, dpc.h, dpc.dwrite, B.tx, dpc.ty, hopper_cluster_done, dpc.ws_cursor, tile_wgs)) {
                    if (!hopper_cluster_done) ensure_m_ind_bar();
                    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.depth_only_pipe);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.depth_only_pl, 0, 1, &B.dep_ds, 0, nullptr);
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.depth_only_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
                    if (hopper_cluster_done) dev->fn.CmdDispatch(scb->real_cb, B.tx, B.ty, 1);
                    else                     dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_dh ? pers_tile_ind_off : 32u);
                }
                if (B.eff_dwrite && B.can_use_hiz) emit_pure_compute_barrier(scb);
            }
        }
}

void sm_flush_one_batch(SmCommandBuffer* scb, SmDrawBatch& B) {
    if (!B.active || B.draws.empty()) { B.active = false; B.draws.clear(); return; }
    if (!scb->wave_rt_jobs.empty()) {
        if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 200u)
            fprintf(stderr, "[WaveDiag] FLUSH_ONE_BATCH cb=%p jobs=%zu K=%zu %ux%u bl=%d\n", (void*)scb, scb->wave_rt_jobs.size(), B.draws.size(), B.W, B.H, (int)B.is_blend_peel);
        sm_wave_flush_all(scb, 1u);
    }
    B.active = false;
    auto* dev = scb->dev;
    auto& S = dev->rast.slot(B.slot_id);
    const uint32_t cap_tiles = S.tiles_x * S.tiles_y;
    const uint32_t K = (uint32_t)B.draws.size();
    const uint32_t max_pers_wgs = sm_get_persistent_wgs(dev);
    const uint32_t pmask = sm_get_pers_mask(dev);
    const bool batch_has_fs = (!B.is_occ_direct && B.fs_owner_pipe && B.fs_owner_pipe->fs_comp_pipe != VK_NULL_HANDLE);
    // Pure, GPU-free batch planning decision phase (unit-tested in tests/test_unit.cpp)
    SmBatchPlanInput plan_in{};
    plan_in.draw_count         = K;
    plan_in.first_draw_tris    = B.draws[0].total_tris;
    plan_in.accum_tris         = B.accum_tris;
    plan_in.width              = B.W;
    plan_in.height             = B.H;
    plan_in.tx                 = B.tx;
    plan_in.ty                 = B.ty;
    plan_in.cap_active_tiles   = S.cap_active_tiles;
    plan_in.vis_cap_px         = S.vis_cap_px ? S.vis_cap_px : ((uint64_t)S.cur_w * (uint64_t)S.cur_h);
    plan_in.fine_rflags        = B.fine_rflags;
    plan_in.fine_rflags2       = B.fine_rflags2;
    plan_in.stn_flags          = B.stn_flags;
    plan_in.pers_mask          = pmask;
    plan_in.is_reference_path  = (sm_get_raster_path_mode() == SmRasterPathMode::REFERENCE);
    plan_in.is_indirect        = B.is_indirect;
    plan_in.is_occ_direct      = B.is_occ_direct;
    plan_in.is_blend_peel      = B.is_blend_peel;
    plan_in.fs_has_discard     = B.fs_has_discard;
    plan_in.batch_has_fs       = batch_has_fs;
    plan_in.eff_stest          = B.eff_stest;
    plan_in.eff_dwrite         = B.eff_dwrite;
    plan_in.has_depth_img      = (B.dep_img != nullptr);
    plan_in.depth_img_stride_ok = (B.dep_img == nullptr || !B.dep_img->linear_aliased || B.dep_img->row_stride_px == B.W);
    plan_in.can_use_hiz        = B.can_use_hiz;
    const SmBatchPlanDecision plan = sm_plan_one_batch(plan_in, sm_config());
    const bool pers_fine         = plan.pers_fine;
    const bool pers_fs           = plan.pers_fs;
    const bool pers_dh           = plan.pers_dh;
    const bool is_single_small   = plan.is_single_small;
    const bool use_mega_pipe     = plan.use_mega_pipe;
    const bool direct_depth_only = plan.direct_depth_only;
    // Check whether native Hopper PTX Fused IndPrep+IdxScan can handle this batch (BDA indirect -> zero ind_prep_ds splits!)
    bool can_hopper_fip = use_mega_pipe && dev->hopper.ready && dev->hopper.fn_fused_ip &&
                          dev->rast.mega_ind_bda_ptr != nullptr && K <= 2048u;
    if (can_hopper_fip && B.is_indirect) {
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = B.draws[i];
            if (d.ind_w_off != 0xFFFFFFFFu &&
                (d.ind_buf_bda == 0ULL || (d.count_w_off != 0xFFFFFFFFu && d.cnt_buf_bda == 0ULL))) {
                can_hopper_fip = false; break;
            }
        }
    }
    // Coalesce IndPrep runs AND VS runs
    const uint8_t* pbase_fb = scb->batch_push_pool.empty() ? nullptr : scb->batch_push_pool.data();
    if (plan.should_sort_vs) {
        std::stable_sort(B.draws.begin(), B.draws.end(), [can_hopper_fip, pbase_fb](const SmBatchedDraw& a, const SmBatchedDraw& b) {
            if (!can_hopper_fip && a.ind_prep_ds != b.ind_prep_ds) return a.ind_prep_ds < b.ind_prep_ds;
            return sm_vs_run_less(a, b, pbase_fb);
        });
        if (!B.is_indirect) {
            uint32_t cv_cur = 0u, ts_cur = 0u;
            for (uint32_t i = 0; i < K; ++i) {
                auto& d = B.draws[i];
                if (d.clip_vert_base != cv_cur) {
                    d.clip_vert_base = cv_cur;
                    reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->clip_vert_base = cv_cur;
                }
                d.tri_setup_base = ts_cur;
                cv_cur += d.total_verts;
                ts_cur += d.total_tris;
            }
        }
    }
    const bool batch_early_stn   = plan.batch_early_stn;
    const bool batch_compact_stn = plan.batch_compact_stn;
    emit_compute_ready_barrier(scb); // flush any deferred compute/transfer hazard without duplicating draw-end barrier!
    SM_GRAPH("FLUSH_MEGA(cb=%p slot=%u K=%u %ux%u dep=%p ind=%d hasFS=%d peel=%d ddo=%d vp=[%.0f,%.0f,%.0f,%.0f] sc=[%d,%d..%d,%d] ind0=0x%llx+%u cnt0=0x%llx)",
             (void*)scb, B.slot_id, K, B.W, B.H, (void*)B.dep_img, (int)B.is_indirect,
             (int)batch_has_fs, (int)B.fs_has_discard, (int)direct_depth_only,
             B.draws[0].vp.x, B.draws[0].vp.y, B.draws[0].vp.width, B.draws[0].vp.height,
             B.draws[0].sc_x0, B.draws[0].sc_y0, B.draws[0].sc_x1, B.draws[0].sc_y1,
             (unsigned long long)B.draws[0].ind_buf_bda, B.draws[0].ind_w_off, (unsigned long long)B.draws[0].cnt_buf_bda);
    SmXrayGpuScope _xg_bat(scb, B.is_indirect ? 1 : 0,
                           "MegaBatch(K=%u ind=%d peel=%d pers=%d ddo=%d stnc=%d dw=%d st=%d bl=%d occ=%d dop=%u %ux%u tris=%u)",
                           K, (int)B.is_indirect, (int)B.fs_has_discard, (int)use_mega_pipe, (int)direct_depth_only, (int)batch_compact_stn,
                           (int)B.eff_dwrite, (int)B.eff_stest, (int)B.is_blend_peel, (int)B.is_occ_direct,
                           sm_rflag_depth_op(B.fine_rflags), B.W, B.H, B.accum_tris);
    if (B.is_occ_direct) {
        // Opt 15.2: Upload K 32-bit query indices into disp_cmds[5632..5632+K-1] (overlaps async with VS+Bin!)
        uint32_t occ_qids[512];
        const uint32_t n_q = std::min<uint32_t>(K, 512u);
        for (uint32_t i = 0u; i < n_q; ++i) occ_qids[i] = B.draws[i].occ_query_idx;
        dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)5632u * 4u, (VkDeviceSize)n_q * 4u, occ_qids);
        sm_cb_mark_xfer(scb);
    }
    if (g_sm_prof_en) {
        g_sm_prof.mega_batches.fetch_add(1, std::memory_order_relaxed);
        g_sm_prof.mega_draws_merged.fetch_add(K, std::memory_order_relaxed);
        if (B.fs_owner_pipe && B.fs_owner_pipe->fs_bindless_ok)
            g_sm_prof.bindless_draws.fetch_add(K, std::memory_order_relaxed);
        if (g_sm_diag_en && B.fs_owner_pipe && B.fs_owner_pipe->fs_bindless_ok &&
            (B.fs_owner_pipe->fs_used_set_mask & ~B.fs_owner_pipe->fs_bindless_set_mask) == 0u)
            g_sm_prof.bl_full_set_draws.fetch_add(K, std::memory_order_relaxed);
    }

    // 1. Upload K per-draw Push-Constant + Dynamic-UBO-Offset + Bindless Material metadata entries in 1 contiguous ring slice!
    bool need_fs_mat = (B.fs_owner_pipe && (B.fs_owner_pipe->fs_batched_push_ok ||
                                            B.fs_owner_pipe->fs_batched_dyn_ubo_ok ||
                                            B.fs_owner_pipe->fs_bindless_ok));
    bool any_vs_push = false;
    bool any_vs_bl = false;
    for (uint32_t i = 0; i < K; ++i) {
        const SmPipeline* vp = B.draws[i].vs_owner_pipe;
        if (vp && vp->vs_batched_push_ok) any_vs_push = true;
        if (vp && vp->vs_bindless_ok) any_vs_bl = true;
        if (any_vs_push && any_vs_bl) break;
    }
    bool need_mat_slots = need_fs_mat || any_vs_push || any_vs_bl;
    uint32_t bp_base = 0;
    if (need_mat_slots) {
        bp_base = sm_alloc_ring_range(dev->rast.batch_meta_cursor, K, SmRasterEngine::MAX_DRAWS_IN_FLIGHT);
        bool copy_push = any_vs_push || (B.fs_owner_pipe && B.fs_owner_pipe->fs_batched_push_ok);
        bool copy_dyn  = (B.fs_owner_pipe && B.fs_owner_pipe->fs_batched_dyn_ubo_ok);
        bool copy_fs_bl = (B.fs_owner_pipe && B.fs_owner_pipe->fs_bindless_ok);
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = B.draws[i];
            if (copy_push && d.push_size > 0) {
                if (const uint8_t* dp = sm_bd_push_ptr(scb, d))
                    memcpy((uint8_t*)dev->rast.batch_push_ptr + (size_t)(bp_base + i) * 128u, dp, std::min(d.push_size, 128u));
            }
            if (copy_dyn)
                dev->rast.batch_dyn_off_ptr[bp_base + i] = d.fs_dyn_ubo_byte_off;
            bool copy_vs_bl = (d.vs_owner_pipe && d.vs_owner_pipe->vs_bindless_ok);
            if (const SmBindlessMatEntry* mp = sm_bd_mat_ptr(scb, d)) {
                if (copy_vs_bl)
                    memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), mp, sizeof(SmBindlessMatEntry));
                else if (copy_fs_bl)
                    memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), mp, offsetof(SmBindlessMatEntry, vs_ubo_lo));
            }
        }
        if (B.fs_owner_pipe) {
            if (!B.is_blend_peel && B.fs_has_discard) {
                if (plan.use_sp_peel) {
                    reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO))->batch_push_base = bp_base;
                } else {
                    for (int p = 0; p < 4; ++p)
                        reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_peel_slots[p] * sizeof(SmFsParamsUBO))->batch_push_base = bp_base;
                }
            } else {
                reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO))->batch_push_base = bp_base;
            }
        }
    }

    // Normalize per-draw VS stride + FS stride when draws with different VS strides merged into the same FS bucket!
    for (uint32_t i = 0; i < K; ++i) {
        const auto& d = B.draws[i];
        if (d.vs_owner_pipe && d.vs_owner_pipe->vert_stride_vec4 != B.vert_stride_vec4) {
            reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->vert_stride_vec4 = B.vert_stride_vec4;
        }
    }
    if (B.fs_owner_pipe && B.fs_ubo_cpu.vert_stride_vec4 != B.vert_stride_vec4) {
        reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO))->vert_stride_vec4 = B.vert_stride_vec4;
        if (!B.is_blend_peel && B.fs_has_discard) {
            for (int p = 1; p < 4; ++p)
                if (B.fs_peel_slots[p] != 0u)
                    reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_peel_slots[p] * sizeof(SmFsParamsUBO))->vert_stride_vec4 = B.vert_stride_vec4;
        }
        B.fs_ubo_cpu.vert_stride_vec4 = B.vert_stride_vec4;
    }

    // 2. Pack K SmMegaDrawMeta entries + group homogeneous VS runs for 1-Dispatch Persistent Mega-VS & Mega-Bin!
    struct SmVsRun { uint32_t r0, len, verts, ws_vs_idx; };
    std::vector<SmVsRun> vs_runs;
    uint32_t meta_base = 0;
    uint32_t num_ws_vs_runs = 0;
    bool use_mega_idx_reuse = false;
    if (use_mega_pipe) {
        meta_base = sm_alloc_ring_range(dev->rast.mega_meta_cursor, K, SmRasterEngine::MAX_DRAWS_IN_FLIGHT);
        const bool can_idx_reuse = sm_idx_reuse_enabled(dev, B.slot_id);
        bool any_idx_elig = false;
        uint32_t idx_elig_tris = 0u;
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = B.draws[i];
            SmMegaDrawMeta mm{};
            mm.ind_w_off       = d.ind_w_off;
            mm.count_w_off     = d.count_w_off;
            mm.draw_idx        = d.draw_idx;
            mm.vs_ubo_slot     = d.vs_slot;
            mm.indexed         = d.indexed;
            mm.topo_code       = d.topo_code;
            mm.bin_rflags      = d.bin_rflags;
            mm.bin_rflags2     = d.bin_rflags2 | ((B.fs_has_discard || B.is_blend_peel || batch_early_stn || B.is_occ_direct) ? 4u : 0u);
            mm.vp_x            = d.vp.x;       mm.vp_y     = d.vp.y;
            mm.vp_w            = d.vp.width;   mm.vp_h     = d.vp.height;
            mm.vp_min_d        = d.vp.minDepth; mm.vp_max_d = d.vp.maxDepth;
            mm.sc_x0           = d.sc_x0;      mm.sc_y0    = d.sc_y0;
            mm.sc_x1           = d.sc_x1;      mm.sc_y1    = d.sc_y1;
            mm.dbias_const     = d.dbias_const; mm.dbias_slope = d.dbias_slope; mm.dbias_clamp = d.dbias_clamp;
            mm.min_db          = d.min_db;     mm.max_db   = d.max_db;
            mm.total_verts     = d.total_verts;
            mm.total_tris      = d.total_tris;
            mm.tris_per_inst   = std::max(d.tris_per_inst, 1u);
            mm.verts_per_inst  = std::max(d.verts_per_inst, 1u);
            mm.clip_vert_base  = d.clip_vert_base;
            mm.tri_setup_base  = d.tri_setup_base;
            mm.tri_prefix_end  = d.tri_setup_base + d.total_tris;
            mm.vert_prefix_end = d.clip_vert_base + d.total_verts;
            mm.mat_meta_slot   = bp_base + i;
            memcpy(dev->rast.mega_meta_ptr + (meta_base + i), &mm, sizeof(SmMegaDrawMeta));
            if (dev->rast.mega_ind_bda_ptr) {
                dev->rast.mega_ind_bda_ptr[(size_t)(meta_base + i) * 2u + 0u] = d.ind_buf_bda;
                dev->rast.mega_ind_bda_ptr[(size_t)(meta_base + i) * 2u + 1u] = d.cnt_buf_bda;
            }
            if (can_idx_reuse) {
                bool d_elig = (d.indexed != 0u && d.idx_bda != 0ULL && d.idx_type_code != 0u &&
                               d.topo_code <= 2u && !(d.topo_code == 2u && d.idx_prim_restart));
                if (d_elig) { any_idx_elig = true; idx_elig_tris += d.total_tris; }
                SmMegaIdxMeta im{};
                im.idx_bda_lo   = (uint32_t)(d.idx_bda & 0xFFFFFFFFULL);
                im.idx_bda_hi   = (uint32_t)(d.idx_bda >> 32);
                im.idx_byte_off = d.idx_byte_off;
                im.first_index  = d.idx_first;
                im.flags        = ((uint32_t)d.idx_type_code & 3u) | (d.idx_prim_restart ? 4u : 0u) | (d_elig ? 8u : 0u);
                im.min_idx      = d.idx_bda_epoch;
                im.span         = d.idx_cache_gen;
                im.max_elem     = d.idx_max_elem;
                memcpy(dev->rast.mega_idx_ptr + (meta_base + i), &im, sizeof(SmMegaIdxMeta));
            }
        }
        use_mega_idx_reuse = can_idx_reuse && any_idx_elig && (B.is_indirect || idx_elig_tris >= 128u);

        auto same_vs_run = [&](const SmBatchedDraw& a, const SmBatchedDraw& b) -> bool { return sm_vs_run_same(a, b, scb->batch_push_pool.empty() ? nullptr : scb->batch_push_pool.data()); };
        vs_runs.reserve(16);
        for (uint32_t i = 0; i < K; ) {
            uint32_t j = i + 1u;
            uint32_t rv = B.draws[i].total_verts;
            while (j < K && same_vs_run(B.draws[i], B.draws[j])) { rv += B.draws[j].total_verts; ++j; }
            uint32_t len = j - i;
            uint32_t ws_idx = 0xFFFFFFFFu;
            if ((B.is_indirect || use_mega_idx_reuse || len >= 2u) && num_ws_vs_runs < SM_DC_WS_MEGA_VS_MAX) ws_idx = num_ws_vs_runs++;
            vs_runs.push_back({i, len, rv, ws_idx});
            i = j;
        }
    }

    // --- PASS 0 / 0.5 / 0.75: v1.7 Hopper Single-Launch Fused Reset + BDA IndPrep + redux.sync IdxScan ---
    static const bool kXraySubM = (sm_config().xray_sub);
    static const bool kM5XrayM  = (sm_config().m5_xray);
    SmCommandBuffer* sub_cb = (kXraySubM && (K >= 100u || B.is_blend_peel || (kM5XrayM && K >= 10u))) ? scb : nullptr;
    bool hopper_fip_done = false;
    if (can_hopper_fip && (B.is_indirect || use_mega_idx_reuse)) {
        uint32_t fip_flags = (use_mega_idx_reuse ? 1u : 0u) |
                             ((B.is_blend_peel || B.fs_has_discard || batch_compact_stn) ? 2u : 0u) |
                             (B.is_indirect ? 4u : 0u);
        {
            SmXrayGpuScope _xg_fip(sub_cb, 7, "  -> M.FusedIP(K=%u ir=%d)", K, (int)use_mega_idx_reuse);
            hopper_fip_done = sm_hopper_try_fused_indprep_idxscan(
                scb, meta_base, K, B.extra_v_base, B.extra_t_base, cap_tiles, num_ws_vs_runs, 0u, fip_flags, B.slot_id);
        }
        if (hopper_fip_done) {
            emit_bin_to_indirect_barrier(scb);
        }
    }

    // --- PASS 0: 100% Pure-Compute Reset (0 vkCmdUpdateBuffer DMA handoffs on Direct & Indirect MegaBatches!) ---
    bool inline_ind_reset = (B.is_indirect && use_mega_pipe);
    bool pure_comp_reset  = false;
    if (!hopper_fip_done && !is_single_small && !inline_ind_reset) {
        if (S.direct_reset_ds) {
            uint32_t rflags_rst = ((B.is_blend_peel || B.fs_has_discard || batch_compact_stn) ? 1u : 0u) |
                                  ((use_mega_pipe || pers_fine || pers_fs || pers_dh) ? 2u : 0u);
            struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } rpc = {
                0u, 0u, cap_tiles, rflags_rst, 0u,
                (use_mega_pipe && !B.is_indirect) ? B.accum_verts : 0u,
                (use_mega_pipe && !B.is_indirect) ? B.accum_tris  : 0u,
                0xFFFFFFFFu, 0u, 0xFFFFFFF9u, (use_mega_pipe ? num_ws_vs_runs : 0u)
            };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &S.direct_reset_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
            dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
            pure_comp_reset = true;
        } else {
            static const uint32_t kZeroMeta[2] = {0u, 0u};
            static const uint32_t kZeroActiveAndBatch[8] = {0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.tile_count_buf, (VkDeviceSize)cap_tiles * 4, 8, kZeroMeta);
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, 32, 32, kZeroActiveAndBatch);
            if (use_mega_pipe || pers_fine || pers_fs || pers_dh) {
                uint32_t ws_init[32] = {0u};
                if (use_mega_pipe && !B.is_indirect) {
                    ws_init[SM_DC_MEGA_TOTAL_TRIS  - SM_DC_WS_BASE] = B.accum_tris;
                    ws_init[SM_DC_MEGA_TOTAL_VERTS - SM_DC_WS_BASE] = B.accum_verts;
                }
                ws_init[SM_DC_PERS_TILE_IND - SM_DC_WS_BASE + 1u] = 1u;
                ws_init[SM_DC_PERS_TILE_IND - SM_DC_WS_BASE + 2u] = 1u;
                dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_BASE * 4u, 128u, ws_init);
                if (use_mega_pipe && num_ws_vs_runs > 0u) {
                    static const uint32_t kZeroVsCurs[SM_DC_WS_MEGA_VS_MAX] = {0u};
                    dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_MEGA_VS_BASE * 4u,
                                            num_ws_vs_runs * 4u, kZeroVsCurs);
                }
            }
            if (B.is_blend_peel || B.fs_has_discard || batch_compact_stn) {
                sm_zero_peel_hdrs_buf(dev, scb->real_cb, S.ind_disp_buf);
            }
            sm_cb_mark_xfer(scb);
        }
    }

    // --- PASS 0.5 (Indirect Mega-IndPrep): 1 single 256-thread parallel dispatch per unique indirect buffer! ---
    //   Supports mixed Indirect + Direct draws seamlessly (direct draws have ind_w_off == 0xFFFFFFFFu)!
    if (!hopper_fip_done && B.is_indirect) {
        if (!inline_ind_reset) { if (pure_comp_reset) emit_pure_compute_barrier(scb); else emit_compute_barrier(scb); }
        uint32_t ind_runs = 0u;
        {
            SmXrayGpuScope _xg_ip(sub_cb, 7, "  -> M.IndPrep(K=%u)", K);
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
            if (use_mega_pipe) {
                for (uint32_t r0 = 0; r0 < K; ) {
                    VkDescriptorSet run_ds = VK_NULL_HANDLE;
                    uint32_t r1 = r0;
                    while (r1 < K) {
                        VkDescriptorSet ds_i = B.draws[r1].ind_prep_ds;
                        if (ds_i != VK_NULL_HANDLE) {
                            if (run_ds == VK_NULL_HANDLE) run_ds = ds_i;
                            else if (ds_i != run_ds) break;
                        }
                        ++r1;
                    }
                    if (run_ds == VK_NULL_HANDLE) {
                        for (uint32_t q = 0; q < K; ++q) if (B.draws[q].ind_prep_ds) { run_ds = B.draws[q].ind_prep_ds; break; }
                    }
                    if (r0 > 0u) emit_pure_compute_barrier(scb);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &run_ds, 0, nullptr);
                    struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } ipc = {
                        meta_base, r1 - r0, cap_tiles, 0u, 0u, B.extra_v_base, B.extra_t_base,
                        0xFFFFFFFFu, r0, 0xFFFFFFFAu, (r0 == 0u) ? num_ws_vs_runs : 0u
                    };
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
                    dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
                    ind_runs++;
                    r0 = r1;
                }
                emit_bin_to_indirect_barrier(scb); // syncs SM_DC_MEGA_VS_IND & SM_DC_MEGA_BIN_IND for zero-waste indirect launch!
            } else {
                VkDescriptorSet last_ids = VK_NULL_HANDLE;
                for (uint32_t i = 0; i < K; ++i) {
                    const auto& d = B.draws[i];
                    if (d.ind_prep_ds != last_ids) {
                        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &d.ind_prep_ds, 0, nullptr);
                        last_ids = d.ind_prep_ds;
                    }
                    struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } ipc = {
                        d.ind_w_off, (uint32_t)((d.vs_slot * sizeof(SmVsParamsUBO)) >> 2),
                        cap_tiles, d.indexed, d.topo_code, B.extra_v_base, B.extra_t_base,
                        d.count_w_off, d.draw_idx, i, 0xFFFFFFFFu
                    };
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
                    dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
                }
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT};
                dev->fn.CmdPipelineBarrier(scb->real_cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
            }
        }
        (void)ind_runs;
    }

    // --- PASS 0.75 (v1.5 GPU-Driven Indexed VS Vertex Reuse): Parallel index scan + vertex compaction! ---
    bool pass0_synced = hopper_fip_done || B.is_indirect;
    if (!hopper_fip_done && use_mega_idx_reuse) {
        if (!pass0_synced) {
            if (pure_comp_reset) emit_pure_compute_barrier(scb);
            else                 emit_compute_barrier(scb);
        }
        SmXrayGpuScope _xg_is(sub_cb, 7, "  -> M.IdxScan(K=%u)", K);
        uint32_t scan_wgs = std::clamp<uint32_t>((K + 3u) / 4u, 1u, max_pers_wgs);
        SmIdxScanPC spc = { 1u, meta_base, K, scan_wgs, B.extra_v_base, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pl, 0, 1, &S.idx_scan_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.idx_scan_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
        dev->fn.CmdDispatch(scb->real_cb, scan_wgs, 1, 1);
        emit_bin_to_indirect_barrier(scb);
        pass0_synced = true;
    }

    // --- PASS 1: Persistent Work-Stealing Mega-VS (1 dispatch per homogeneous VS run, ZERO barriers between runs!) ---
    if (!pass0_synced && use_mega_pipe && num_ws_vs_runs > 0u) {
        if (pure_comp_reset) emit_pure_compute_barrier(scb);
        else                 emit_compute_barrier(scb);
        pass0_synced = true;
    }
    VkPipeline last_vp = VK_NULL_HANDLE;
    VkPipelineLayout last_vpl = VK_NULL_HANDLE;
    VkDescriptorSet last_sets[8] = {VK_NULL_HANDLE};
    auto bind_vs_draw_state = [&](const SmBatchedDraw& d) {
        if (d.vs_pipe != last_vp) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_pipe);
            last_vp = d.vs_pipe;
        }
        bool layout_changed = (d.vs_layout != last_vpl);
        if (layout_changed) {
            last_vpl = d.vs_layout;
            for (int s = 0; s < 8; ++s) last_sets[s] = VK_NULL_HANDLE;
            if (d.vs_owner_pipe && d.vs_owner_pipe->vs_uses_bindless_heap && dev->rast.bindless_ds && d.sm_set_index < 15u) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                              d.sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
            }
        }
        uint32_t vs_umask = d.vs_owner_pipe ? d.vs_owner_pipe->vs_used_set_mask : 0xFFFFFFFFu;
        for (uint32_t s = 0; s < d.sm_set_index && s < 8u; ++s) {
            if ((d.app_set_mask & (1u << s)) && (vs_umask & (1u << s))) {
                if (layout_changed || d.app_sets[s] != last_sets[s] || d.app_dyn_cnt[s] > 0) {
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                                  s, 1, &d.app_sets[s], d.app_dyn_cnt[s],
                                                  d.app_dyn_cnt[s] ? d.app_dyn_off[s] : nullptr);
                    last_sets[s] = d.app_sets[s];
                }
            }
        }
        bool vs_upush = (!d.vs_owner_pipe || d.vs_owner_pipe->vs_uses_push_constants);
        bool vs_bpush = (d.vs_owner_pipe && d.vs_owner_pipe->vs_batched_push_ok);
        if (vs_upush && !vs_bpush && d.push_size > 0 && d.vs_pl && !d.vs_pl->push_ranges.empty()) {
            if (const uint8_t* dp = sm_bd_push_ptr(scb, d)) {
                for (const auto& pr : d.vs_pl->push_ranges) {
                    if (pr.offset < d.push_size) {
                        uint32_t sz = std::min(pr.size, d.push_size - pr.offset);
                        if (sz > 0)
                            dev->fn.CmdPushConstants(scb->real_cb, d.vs_layout, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, dp + pr.offset);
                    }
                }
            }
        }
    };
    if (use_mega_pipe) {
        SmXrayGpuScope _xg_vs(sub_cb, 7, "  -> M.VS(runs=%zu idxr=%d)", vs_runs.size(), (int)use_mega_idx_reuse);
        if (g_sm_diag_en) g_sm_prof.vs_runs_total.fetch_add(vs_runs.size(), std::memory_order_relaxed);
        for (const auto& run : vs_runs) {
            const auto& d0 = B.draws[run.r0];
            bind_vs_draw_state(d0);
            if (run.ws_vs_idx != 0xFFFFFFFFu) {
                uint32_t ctrl_slot = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
                auto* ctrl_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + ctrl_slot * sizeof(SmVsParamsUBO));
                SmVsParamsUBO tmp{};
                tmp.vs_pad[0] = (run.len & 0xFFFFu) | (run.ws_vs_idx << 16u);
                tmp.vs_pad[1] = meta_base + run.r0;
                memcpy(ctrl_ubo, &tmp, offsetof(SmVsParamsUBO, vs_dyn_ubo_off) + sizeof(tmp.vs_dyn_ubo_off));
                uint32_t vs_dyn_off = ctrl_slot * (uint32_t)sizeof(SmVsParamsUBO);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d0.vs_layout,
                                              d0.sm_set_index, 1, &d0.vs_ds, 1, &vs_dyn_off);
                if ((B.is_indirect || use_mega_idx_reuse) && vs_runs.size() == 1u) {
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_MEGA_VS_IND * 4u);
                } else {
                    uint32_t vs_cap = max_pers_wgs * 2u;
                    uint32_t min_run_wgs = (vs_runs.size() >= 16u) ? 32u :
                                           (vs_runs.size() >= 6u)  ? 64u : std::max<uint32_t>(64u, max_pers_wgs / 2u);
                    uint32_t ind_cap = std::min<uint32_t>(vs_cap, std::max<uint32_t>(min_run_wgs, run.len * 16u));
                    uint32_t vs_wgs = B.is_indirect ? ind_cap
                                                    : std::min<uint32_t>(vs_cap, std::max<uint32_t>(1u, (run.verts + 127u) / 128u));
                    dev->fn.CmdDispatch(scb->real_cb, vs_wgs, 1, 1);
                }
            } else if (B.is_indirect) {
                // Overflow fallback when >512 distinct VS runs occur in a single indirect Mega-Batch:
                // reuse shared cursor SM_DC_WS_MEGA_VS (4228 -> offset from 4256 is negative, so zero cursor 0 safely!)
                emit_pure_compute_barrier(scb);
                static const uint32_t kZ = 0u;
                dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_MEGA_VS_BASE * 4u, 4u, &kZ);
                sm_cb_mark_xfer(scb);
                emit_compute_barrier(scb);
                uint32_t ctrl_slot = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
                auto* ctrl_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + ctrl_slot * sizeof(SmVsParamsUBO));
                SmVsParamsUBO tmp{};
                tmp.vs_pad[0] = (run.len & 0xFFFFu);
                tmp.vs_pad[1] = meta_base + run.r0;
                memcpy(ctrl_ubo, &tmp, offsetof(SmVsParamsUBO, vs_dyn_ubo_off) + sizeof(tmp.vs_dyn_ubo_off));
                uint32_t vs_dyn_off = ctrl_slot * (uint32_t)sizeof(SmVsParamsUBO);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d0.vs_layout,
                                              d0.sm_set_index, 1, &d0.vs_ds, 1, &vs_dyn_off);
                dev->fn.CmdDispatch(scb->real_cb, std::min(max_pers_wgs, 78u), 1, 1);
            } else {
                for (uint32_t i = run.r0; i < run.r0 + run.len; ++i) {
                    const auto& d = B.draws[i];
                    if (i > run.r0) bind_vs_draw_state(d);
                    if (need_mat_slots && d.vs_owner_pipe && (d.vs_owner_pipe->vs_batched_push_ok || d.vs_owner_pipe->vs_bindless_ok)) {
                        reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->vs_pad[1] = bp_base + i;
                    }
                    uint32_t vs_dyn_off = d.vs_slot * (uint32_t)sizeof(SmVsParamsUBO);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                                  d.sm_set_index, 1, &d.vs_ds, 1, &vs_dyn_off);
                    dev->fn.CmdDispatch(scb->real_cb, (d.total_verts + 127u) / 128u, 1, 1);
                }
            }
        }
    } else {
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = B.draws[i];
            bind_vs_draw_state(d);
            if (need_mat_slots && d.vs_owner_pipe && (d.vs_owner_pipe->vs_batched_push_ok || d.vs_owner_pipe->vs_bindless_ok)) {
                reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->vs_pad[1] = bp_base + i;
            }
            uint32_t vs_dyn_off = d.vs_slot * (uint32_t)sizeof(SmVsParamsUBO);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                          d.sm_set_index, 1, &d.vs_ds, 1, &vs_dyn_off);
            if (B.is_indirect) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(16u + i * 16u) * 4u);
            else               dev->fn.CmdDispatch(scb->real_cb, (d.total_verts + 127u) / 128u, 1, 1);
        }
    }
    if (is_single_small || pass0_synced || pure_comp_reset) emit_pure_compute_barrier(scb);
    else { sm_cb_mark_comp(scb); emit_compute_barrier(scb); }

    // --- PASS 2 + PASS 3: Hopper Native sm_90a Mega-Uber / 4-SM Cluster DSMEM / Vulkan Mega-Bin ---
    bool has_fs = (B.fs_owner_pipe && B.fs_owner_pipe->fs_comp_pipe != VK_NULL_HANDLE);
    uint32_t fine_dop = sm_rflag_depth_op(B.fine_rflags);
    bool can_fuse_dep = (!has_fs && !is_single_small && B.eff_dwrite && B.dep_img != nullptr &&
                         (B.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u && (fine_dop == 1u || fine_dop == 3u || fine_dop == 4u || fine_dop == 6u));
    uint32_t fuse_bits = sm_fine_fuse_depth_bits(can_fuse_dep, B.can_use_hiz);
    uint64_t dep_bda = B.dep_img ? B.dep_img->attach_bda : dev->rast.dummy_buf_bda;
    uint64_t hiz_bda = (B.dep_img && B.dep_img->hiz_bda) ? B.dep_img->hiz_bda : dev->rast.dummy_buf_bda;
    bool hopper_uber_mega_done = false;
    bool hopper_cluster_done   = false;
    bool m_bin_direct_depth    = false;
    const bool b_is_msaa       = (B.fine_rflags & SM_RFLAG_MSAA_PACKED) != 0u;
    const uint32_t b_max_tpt   = sm_slot_max_tris_per_tile(S, B.tx, B.ty);

    if (use_mega_pipe) {
        const auto& d0 = B.draws[0];
        bool uni_state = true;
        bool uber_draws_ok = (!B.is_blend_peel && !B.fs_has_discard && !B.is_occ_direct && !is_single_small && !batch_early_stn && !direct_depth_only);
        bool dpx_bin_ok = (!is_single_small && !direct_depth_only);
        bool all_dd_ok = true;
        for (uint32_t i = 0u; i < K; ++i) {
            const auto& di = B.draws[i];
            if (i > 0u && uni_state) {
                if (di.bin_rflags != d0.bin_rflags || di.bin_rflags2 != d0.bin_rflags2 ||
                    di.sc_x0 != d0.sc_x0 || di.sc_y0 != d0.sc_y0 || di.sc_x1 != d0.sc_x1 || di.sc_y1 != d0.sc_y1 ||
                    di.vp.x != d0.vp.x || di.vp.y != d0.vp.y || di.vp.width != d0.vp.width || di.vp.height != d0.vp.height ||
                    di.vp.minDepth != d0.vp.minDepth || di.vp.maxDepth != d0.vp.maxDepth ||
                    di.dbias_const != d0.dbias_const || di.dbias_slope != d0.dbias_slope || di.dbias_clamp != d0.dbias_clamp ||
                    di.min_db != d0.min_db || di.max_db != d0.max_db) { uni_state = false; }
            }
            uint32_t topo = (di.bin_rflags >> 8u) & 7u;
            if (dpx_bin_ok) {
                if (topo > 2u || (di.bin_rflags & (65536u | 131072u)) != 0u ||
                    (di.bin_rflags2 & (8u | 16u | 131072u | 262144u)) != 0u) {
                    dpx_bin_ok = false;
                }
            }
            if (uber_draws_ok) {
                if (topo > 2u || (di.bin_rflags & (65536u | 131072u)) != 0u ||
                    ((di.bin_rflags2 >> 5u) & 0xFu) != 0u || ((di.bin_rflags2 >> 19u) & 7u) != 0u ||
                    (di.bin_rflags2 & 131072u) != 0u) {
                    uber_draws_ok = false;
                }
            }
            if (all_dd_ok && ((di.bin_rflags & 8u) == 0u || ((di.bin_rflags >> 4u) & 7u) != fine_dop ||
                              (di.bin_rflags2 & (1u | 2048u)) != 0u)) all_dd_ok = false;
        }
        static const bool kNoDirectDepthCurastM = (sm_config().no_direct_depth_curast);
        uint32_t b_fl  = uni_state ? d0.bin_rflags : B.fine_rflags;
        bool skip_curast_ts = (can_fuse_dep && !B.eff_stest && !B.is_blend_peel && !B.fs_has_discard && !B.is_occ_direct && !batch_early_stn);
        bool direct_depth_curast = (!kNoDirectDepthCurastM && skip_curast_ts && all_dd_ok &&
                                    (B.fine_rflags & SM_RFLAG_DEPTH_BOUNDS_EN) == 0u && (B.fine_rflags2 & SM_FINE_F2_LATE_Z) == 0u);
        uint32_t b_fl2 = (uni_state ? (d0.bin_rflags2 | 65536u) : 0u) | 32768u |
                         ((B.fs_has_discard || B.is_blend_peel || batch_early_stn || B.is_occ_direct) ? 4u : 0u) |
                         (use_mega_idx_reuse ? 4194304u : 0u) |
                         (direct_depth_only ? 16777216u : 0u) |
                         (skip_curast_ts ? 67108864u : 0u) |
                         (direct_depth_curast ? (0x10000000u | ((B.eff_dwrite && B.can_use_hiz) ? 0x20000000u : 0u)) : 0u);

        // Path A (Opt-in SMRAST_HOPPER_CLUSTER=1): Real VK_KHR_external_memory_fd + VK_KHR_external_semaphore_fd
        //   4-SM Thread Block Cluster + TMA + Cross-SM DSMEM Super-Tile Rasterizer (ZERO tile_bins HBM3 traffic!)
        const uint32_t kClusterMaxTris = sm_config().hopper_cluster_max_tris;
        bool want_cluster = (B.slot_id == 0u && dev->hopper.cluster_ext_ready && dev->hopper.use_cluster_dsmem &&
                             uber_draws_ok && !scb->is_secondary && scb->owner_real_pool != VK_NULL_HANDLE &&
                             !B.is_indirect && B.accum_tris > 0u && B.accum_tris <= kClusterMaxTris &&
                             S.tri_setup_cu_ptr != 0 && S.vis_cu_ptr != 0 &&
                             B.dep_img != nullptr && B.dep_img->attach_cu_ptr != 0 &&
                             (!can_fuse_dep || !B.can_use_hiz || B.dep_img->hiz_cu_ptr != 0));
        if (want_cluster) {
            // Run TriSetup-only (flags2 |= 33554432u: ZERO tile_counts atomics, ZERO tile_bins HBM3 writes!)
            SmBinPC bpc = { 0u, B.vert_stride_vec4, B.W, B.H, B.tx, B.ty, b_max_tpt, b_fl,
                            d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
                            d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1,
                            1u, 1u, B.extra_v_base, B.extra_t_base,
                            d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.line_width,
                            meta_base, K, b_fl2 | 33554432u, d0.min_db, d0.max_db, cap_tiles };
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    use_mega_idx_reuse ? dev->rast.bin_bda_pipe : dev->rast.bin_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.bin_pl, 0, 1, &B.bin_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.bin_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
            uint32_t bin_wgs = std::min<uint32_t>(max_pers_wgs * 2u, std::max<uint32_t>(1u, (B.accum_tris + 63u) / 64u));
            dev->fn.CmdDispatch(scb->real_cb, bin_wgs, 1, 1);

            // Split CB cleanly: pre_cb -> external semaphore -> 4-SM Cluster DSMEM -> external semaphore -> next_cb!
            VkCommandBuffer next_cb = VK_NULL_HANDLE;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                             scb->owner_real_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (dev->fn.AllocateCommandBuffers(dev->real_dev, &cbai, &next_cb) == VK_SUCCESS) {
                VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                              VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                if (dev->fn.EndCommandBuffer(scb->real_cb) == VK_SUCCESS &&
                    dev->fn.BeginCommandBuffer(next_cb, &cbbi) == VK_SUCCESS) {
                    SmClusterSegment seg{};
                    seg.pre_cb = scb->real_cb;
                    seg.cu_tris_ptr = S.tri_setup_cu_ptr;
                    seg.cu_vis_ptr  = S.vis_cu_ptr;
                    seg.cu_depth_ptr = B.dep_img->attach_cu_ptr;
                    seg.cu_hiz_ptr   = B.dep_img->hiz_cu_ptr;
                    seg.total_tris   = B.accum_tris;
                    seg.W = B.W; seg.H = B.H; seg.tx = B.tx; seg.ty = B.ty;
                    seg.fine_flags  = B.fine_rflags;
                    seg.fine_flags2 = B.fine_rflags2 | fuse_bits;
                    seg.min_db = B.min_db; seg.max_db = B.max_db;
                    scb->cluster_segs.push_back(seg);
                    scb->extra_real_cbs.push_back(scb->real_cb);
                    scb->real_cb = next_cb;
                    hopper_cluster_done = true;
                } else {
                    dev->fn.FreeCommandBuffers(dev->real_dev, scb->owner_real_pool, 1, &next_cb);
                }
            }
        }

        // Path B (Default on Hopper H20/H100/H200): Single-Launch Co-Resident Persistent Mega-Bin +
        //   Sense-Reversing GPU Grid Barrier + Fine (+ Fused DepthOnly+HiZ) Uber-Kernel!
        //   Eliminates the Mega-Bin -> Fine Vulkan pipeline barrier & launch gap completely!
        if (!hopper_cluster_done && uber_draws_ok) {
            uint32_t u_fine_f2 = B.fine_rflags2 | fuse_bits;
            hopper_uber_mega_done = sm_hopper_try_uber_mega_bin_fine(
                scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
                S.tile_bins_bda, S.vis_bda, dep_bda, S.active_tiles_bda,
                hiz_bda, S.ind_disp_bda, dev->rast.mega_meta_bda,
                use_mega_idx_reuse ? dev->rast.mega_idx_bda : 0ULL,
                meta_base, K, B.vert_stride_vec4, B.W, B.H, B.tx, B.ty, b_max_tpt,
                b_fl, b_fl2 & ~0x30000000u, B.fine_rflags, u_fine_f2,
                d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
                d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1,
                d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.min_db, d0.max_db,
                B.extra_v_base, B.extra_t_base, cap_tiles, S.sync_bda);
        }

        if (!hopper_cluster_done && !hopper_uber_mega_done) {
            SmXrayGpuScope _xg_bn(sub_cb, 7, "  -> M.Bin(K=%u)", K);
            uint32_t hbin_ctas = B.is_indirect
                ? std::min<uint32_t>(std::max(1u, dev->hopper.sm_count * 5u), 1024u)
                : std::min<uint32_t>(std::max(1u, dev->hopper.sm_count * 5u), std::max<uint32_t>(1u, (B.accum_tris + 127u) / 128u));
            bool m_hopper_bin_ok = dpx_bin_ok && sm_hopper_try_dpx_bin(
                scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
                S.tile_bins_bda, S.vis_bda, dep_bda, S.active_tiles_bda,
                S.ind_disp_bda, hiz_bda, dev->rast.mega_meta_bda,
                use_mega_idx_reuse ? dev->rast.mega_idx_bda : 0ULL,
                0u, B.vert_stride_vec4, B.W, B.H, B.tx, B.ty, b_max_tpt,
                b_fl, b_fl2, d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
                d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1, 1u, 1u, B.extra_v_base, B.extra_t_base,
                d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.min_db, d0.max_db,
                meta_base, K, cap_tiles, hbin_ctas);
            m_bin_direct_depth = (m_hopper_bin_ok && (b_fl2 & 0x10000000u) != 0u);
            if (!m_hopper_bin_ok) {
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        use_mega_idx_reuse ? dev->rast.bin_bda_pipe : dev->rast.bin_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.bin_pl, 0, 1, &B.bin_ds, 0, nullptr);
                SmBinPC bpc = { 0u, B.vert_stride_vec4, B.W, B.H, B.tx, B.ty, b_max_tpt, b_fl,
                                d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
                                d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1,
                                1u, 1u, B.extra_v_base, B.extra_t_base,
                                d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.line_width,
                                meta_base, K, b_fl2 & ~0x30000000u, d0.min_db, d0.max_db, cap_tiles };
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.bin_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
                if (B.is_indirect) {
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_MEGA_BIN_IND * 4u);
                } else {
                    uint32_t bin_wgs = std::min<uint32_t>(max_pers_wgs * 2u, std::max<uint32_t>(1u, (B.accum_tris + 63u) / 64u));
                    dev->fn.CmdDispatch(scb->real_cb, bin_wgs, 1, 1);
                }
            }
        }
    } else {
        SmXrayGpuScope _xg_bn(sub_cb, 7, "  -> M.Bin(K=%u)", K);
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                use_mega_idx_reuse ? dev->rast.bin_bda_pipe : dev->rast.bin_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.bin_pl, 0, 1, &B.bin_ds, 0, nullptr);
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = B.draws[i];
            uint32_t dflags = d.bin_rflags | ((i & 0xFFu) << 20u) | (is_single_small ? 65536u : 0u);
            uint32_t df2 = d.bin_rflags2 | ((B.fs_has_discard || B.is_blend_peel || batch_early_stn || B.is_occ_direct) ? 4u : 0u) |
                           (direct_depth_only ? 16777216u : 0u);
            uint32_t tc = B.is_indirect ? (0xFFFFFF00u | i) : d.total_tris;
            SmBinPC bpc = { tc, B.vert_stride_vec4, B.W, B.H, B.tx, B.ty, b_max_tpt, dflags,
                            d.vp.x, d.vp.y, d.vp.width, d.vp.height, d.vp.minDepth, d.vp.maxDepth,
                            d.sc_x0, d.sc_y0, d.sc_x1, d.sc_y1,
                            d.tris_per_inst, d.verts_per_inst, B.extra_v_base, B.extra_t_base,
                            d.dbias_const, d.dbias_slope, d.dbias_clamp, d.line_width,
                            d.clip_vert_base, d.tri_setup_base, df2, d.min_db, d.max_db, cap_tiles };
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.bin_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
            if (B.is_indirect) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(20u + i * 16u) * 4u);
            else               dev->fn.CmdDispatch(scb->real_cb, is_single_small ? 1u : ((d.total_tris + 63u) / 64u), 1, 1);
        }
    }
    if (direct_depth_only) {
        if (B.dep_img) B.dep_img->hiz_valid = false;
        sm_cb_mark_comp(scb);
        scb->comp_state_dirty = true;
        B.draws.clear();
        B.accum_verts = 0;
        B.accum_tris = 0;
        return;
    }
    static const bool kNoOptV33PfpM = (sm_config().no_opt_v33_pfp);
    bool m_ind_bar_done = true;
    auto ensure_m_ind_bar = [&]() {
        if (!m_ind_bar_done) {
            emit_bin_to_indirect_barrier(scb);
            m_ind_bar_done = true;
        }
    };
    if (!hopper_cluster_done && !hopper_uber_mega_done) {
        if (!kNoOptV33PfpM && pers_fine) {
            emit_pure_compute_barrier(scb);
            m_ind_bar_done = false;
        } else {
            emit_bin_to_indirect_barrier(scb);
            m_ind_bar_done = true;
        }
    }

    const uint32_t tile_wgs = std::min<uint32_t>(max_pers_wgs, std::max<uint32_t>(1u, B.tx * B.ty));
    const VkDeviceSize pers_tile_ind_off = (VkDeviceSize)SM_DC_PERS_TILE_IND * 4u;
    const uint32_t b_stn_fl = batch_compact_stn ? 3u : (batch_early_stn ? 1u : 0u);
    if (batch_compact_stn && B.fs_owner_pipe) {
        auto* fup = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + B.fs_slot * sizeof(SmFsParamsUBO));
        fup->peel_in_base  = B.tx * B.ty;
        fup->ws_cursor_idx = 0u;
    }
    SmBatchRasterCtx rctx{};
    rctx.scb                   = scb;
    rctx.sub_cb                = sub_cb;
    rctx.dev                   = dev;
    rctx.B                     = &B;
    rctx.S                     = &S;
    rctx.plan                  = &plan;
    rctx.K                     = K;
    rctx.cap_tiles             = cap_tiles;
    rctx.max_pers_wgs          = max_pers_wgs;
    rctx.tile_wgs              = tile_wgs;
    rctx.b_max_tpt             = b_max_tpt;
    rctx.b_stn_fl              = b_stn_fl;
    rctx.bp_base               = bp_base;
    rctx.fuse_bits             = fuse_bits;
    rctx.pers_tile_ind_off     = pers_tile_ind_off;
    rctx.dep_bda               = dep_bda;
    rctx.hiz_bda               = hiz_bda;
    rctx.pers_fine             = pers_fine;
    rctx.pers_fs               = pers_fs;
    rctx.pers_dh               = pers_dh;
    rctx.is_single_small       = is_single_small;
    rctx.b_is_msaa             = b_is_msaa;
    rctx.has_fs                = has_fs;
    rctx.batch_early_stn       = batch_early_stn;
    rctx.batch_compact_stn     = batch_compact_stn;
    rctx.need_mat_slots        = need_mat_slots;
    rctx.can_fuse_dep          = can_fuse_dep;
    rctx.m_bin_direct_depth    = m_bin_direct_depth;
    rctx.hopper_uber_mega_done = hopper_uber_mega_done;
    rctx.hopper_cluster_done   = hopper_cluster_done;
    rctx.m_ind_bar_done        = m_ind_bar_done;
    if (B.is_occ_direct) {
        sm_batch_emit_occ_direct(rctx);
        return;
    } else if (B.is_blend_peel && B.fs_owner_pipe && B.fs_owner_pipe->fs_comp_pipe) {
        sm_batch_emit_blend_peel(rctx);
    } else if (B.fs_has_discard && B.fs_owner_pipe && B.fs_owner_pipe->fs_comp_pipe && !plan.equal_disc_1lay) {
        sm_batch_emit_discard_peel(rctx);
    } else {
        sm_batch_emit_standard_fine_fs(rctx);
    }
    m_ind_bar_done = rctx.m_ind_bar_done;
    const bool fused_dep_hiz_done = rctx.fused_dep_hiz_done;

    // --- PASS 5: ONE single Capped Persistent Incremental Hi-Z Refresh for ALL K draws (skipped when fused into Fine!) ---
    if (!fused_dep_hiz_done && B.eff_dwrite && B.can_use_hiz) {
        struct { uint32_t w, h, tx, d2d, ty, ws_cursor; } hpc = {
            B.W, B.H, B.tx, 0u, B.ty, pers_dh ? SM_DC_WS_HIZ : 0u
        };
        uint64_t dep_bda = B.dep_img ? B.dep_img->attach_bda : dev->rast.dummy_buf_bda;
        uint64_t hiz_bda = (B.dep_img && B.dep_img->hiz_bda) ? B.dep_img->hiz_bda : dev->rast.dummy_buf_bda;
        if (b_is_msaa || !sm_hopper_try_hiz_update(scb, S.active_tiles_bda, dep_bda, hiz_bda,
                                      S.ind_disp_bda, S.vis_bda,
                                      hpc.w, hpc.h, hpc.tx, hpc.ty, hpc.d2d, hpc.ws_cursor, tile_wgs)) {
            ensure_m_ind_bar();
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.hiz_update_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.hiz_update_pl, 0, 1, &B.hiz_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.hiz_update_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hpc), &hpc);
            dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_dh ? pers_tile_ind_off : 32u);
        }
        if (B.dep_img) B.dep_img->hiz_has_occluders = true;
    }
    sm_cb_mark_comp(scb);
    scb->comp_state_dirty = true;
    B.draws.clear();
    B.accum_verts = 0;
    B.accum_tris = 0;
}

// v1.9 Multi-Queue Async Compute DAG Fork/Join Helper (opt-in via SMRAST_ASYNC_DAG=1; Hopper single-queue CWD beats cross-queue vkQueueSubmit2 fork/join on intra-pass N.VS/N.FS)
static inline bool sm_dag_enabled(SmDevice* dev, SmCommandBuffer* scb) {
    static const bool kEnableAsyncDag = (sm_config().async_dag && !sm_config().no_async_dag);
    return kEnableAsyncDag && dev && scb &&
           dev->dag_lane_sem[0] != VK_NULL_HANDLE && dev->dag_lane_sem[1] != VK_NULL_HANDLE &&
           !dev->dag_async_queues.empty() &&
           dev->fn.QueueSubmit2 != nullptr &&
           scb->one_time_submit && !scb->is_secondary &&
           scb->owner_real_pool != VK_NULL_HANDLE && scb->cluster_segs.empty();
}

template <typename RecordFn>
static bool sm_dag_fork_and_join(SmCommandBuffer* scb, uint32_t want_lanes, RecordFn&& record_lane) {
    SmDevice* dev = scb->dev;
    const uint32_t max_lanes = 1u + (uint32_t)std::min<size_t>(dev->dag_async_queues.size(), 7u);
    const uint32_t L = std::min(want_lanes, max_lanes);
    if (L < 2u || !sm_dag_enabled(dev, scb)) return false;

    VkCommandBuffer alloc_cbs[9] = {};
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                     scb->owner_real_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, L + 1u};
    if (dev->fn.AllocateCommandBuffers(dev->real_dev, &cbai, alloc_cbs) != VK_SUCCESS) return false;

    if (dev->fn.EndCommandBuffer(scb->real_cb) != VK_SUCCESS) {
        dev->fn.FreeCommandBuffers(dev->real_dev, scb->owner_real_pool, L + 1u, alloc_cbs);
        return false;
    }

    SmDagSeg pre_seg{};
    pre_seg.cb = scb->real_cb;
    pre_seg.lane = 0u;
    pre_seg.pred_cnt = scb->dag_cur_pred_cnt;
    for (uint32_t p = 0; p < scb->dag_cur_pred_cnt && p < 8u; ++p) pre_seg.preds[p] = scb->dag_cur_preds[p];
    const uint32_t pre_idx = (uint32_t)scb->dag_segs.size();
    scb->dag_segs.push_back(pre_seg);
    scb->extra_real_cbs.push_back(scb->real_cb);

    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                  VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    uint32_t worker_idxs[8] = {};
    for (uint32_t lane = 0; lane < L; ++lane) {
        VkCommandBuffer wcb = alloc_cbs[lane];
        dev->fn.BeginCommandBuffer(wcb, &cbbi);
        record_lane(lane, L, wcb);
        dev->fn.EndCommandBuffer(wcb);
        SmDagSeg wseg{};
        wseg.cb = wcb;
        wseg.lane = lane;
        wseg.pred_cnt = 1u;
        wseg.preds[0] = pre_idx;
        worker_idxs[lane] = (uint32_t)scb->dag_segs.size();
        scb->dag_segs.push_back(wseg);
        scb->extra_real_cbs.push_back(wcb);
    }

    VkCommandBuffer cont_cb = alloc_cbs[L];
    dev->fn.BeginCommandBuffer(cont_cb, &cbbi);
    scb->real_cb = cont_cb;
    scb->dag_cur_pred_cnt = L;
    for (uint32_t lane = 0; lane < L; ++lane) scb->dag_cur_preds[lane] = worker_idxs[lane];
    scb->comp_state_dirty = true;
    return true;
}

// v1.4 True Nanite Deferred Visibility-Buffer Material Classification:
//   Merges M (2..64) heterogeneous opaque Fragment Shader buckets (up to 2,048 mixed Direct+Indirect draws)
//   into ONE single IndPrep -> Mega-VS -> Mega-Bin -> Fine(+64-bit inline tile classifier) ->
//   M CONCURRENT BARRIER-FREE Indirect FS dispatches -> ONE HiZUpdate+VisClear!
//   Eliminates M*(5 barriers) -> 6 barriers, removes 100% inter-material overdraw shading, saturates all 78 H20 SMs!
static void sm_flush_nanite_multi_fs(SmCommandBuffer* scb, const std::vector<SmDrawBatch*>& mats,
                                     const std::vector<std::pair<uint16_t, uint16_t>>* order = nullptr) {
    const uint32_t M = (uint32_t)mats.size();
    if (M < 2u || M > SM_NANITE_MAX_MATS) return;
    if (!scb->wave_rt_jobs.empty()) {
        if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 200u)
            fprintf(stderr, "[WaveDiag] FLUSH_NANITE_MFS cb=%p jobs=%zu M=%u ord=%d %ux%u\n", (void*)scb, scb->wave_rt_jobs.size(), M, (int)(order != nullptr), mats[0]->W, mats[0]->H);
        sm_wave_flush_all(scb, 1u);
    }
    auto* dev = scb->dev;
    auto& B0 = *mats[0];
    auto& S = dev->rast.slot(B0.slot_id);
    const uint32_t cap_tiles = S.tiles_x * S.tiles_y;
    const uint32_t num_tiles = B0.tx * B0.ty;
    const uint32_t max_pers_wgs = sm_get_persistent_wgs(dev);
    const uint32_t pmask = sm_get_pers_mask(dev);
    const bool pers_fine = (pmask & 0x02u) != 0u;
    const bool pers_dh   = (pmask & 0x08u) != 0u;
    const bool is_blend_peel = B0.is_blend_peel && (order != nullptr);
    const bool is_ro_painter = (!B0.is_blend_peel && order != nullptr);
    const bool is_discard = !is_blend_peel && !is_ro_painter && B0.fs_has_discard;
    const uint32_t kDiscardPeelsNanite = sm_discard_peel_layers();
    static const bool kNoEqualKdp1N = (sm_config().no_equal_kdp1);
    const uint32_t fine_dop = sm_rflag_depth_op(B0.fine_rflags);
    const bool equal_disc_1lay = (!kNoEqualKdp1N && is_discard && !B0.eff_dwrite &&
                                  ((B0.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && fine_dop == 2u);
    const uint64_t vis_cap_px_nm = S.vis_cap_px ? S.vis_cap_px : ((uint64_t)S.cur_w * (uint64_t)S.cur_h);
    const bool greater_wins = (fine_dop == 4u || fine_dop == 6u);
    const bool depth_only_atomic = is_discard && !B0.has_col_rt && B0.eff_dwrite && !B0.eff_stest &&
                                   (fine_dop == 1u || fine_dop == 3u || fine_dop == 4u || fine_dop == 6u);
    const uint32_t kDP = is_blend_peel ? sm_clamp_kdp_to_vis(sm_blend_peel_layers(B0.eff_dtest && B0.dep_img != nullptr), B0.W, B0.H, vis_cap_px_nm, 6u)
                                       : ((is_discard && !equal_disc_1lay) ? sm_clamp_kdp_to_vis(kDiscardPeelsNanite, B0.W, B0.H, vis_cap_px_nm, depth_only_atomic ? 10u : 6u) : 1u);

    bool any_ind = false;
    uint32_t K = 0;
    uint32_t total_v = 0, total_t = 0;
    uint32_t common_stride = B0.vert_stride_vec4;
    for (uint32_t m = 0; m < M; ++m) {
        if (mats[m]->is_indirect) any_ind = true;
        common_stride = std::max(common_stride, mats[m]->vert_stride_vec4);
        K += (uint32_t)mats[m]->draws.size();
    }
    if (order) K = (uint32_t)order->size();
    if (K == 0u || K > SM_MEGA_MAX_DRAWS) return;

    emit_compute_ready_barrier(scb); // flush any deferred compute/transfer hazard without duplicating draw-end barrier!
    SM_GRAPH("FLUSH_NANITE(cb=%p slot=%u M=%u K=%u %ux%u dep=%p ind=%d peel=%d bl=%d vp=[%.0f,%.0f,%.0f,%.0f] sc=[%d,%d..%d,%d] ind0=0x%llx+%u cnt0=0x%llx)",
             (void*)scb, B0.slot_id, M, K, B0.W, B0.H, (void*)B0.dep_img, (int)any_ind, (int)is_discard, (int)is_blend_peel,
             B0.draws[0].vp.x, B0.draws[0].vp.y, B0.draws[0].vp.width, B0.draws[0].vp.height,
             B0.draws[0].sc_x0, B0.draws[0].sc_y0, B0.draws[0].sc_x1, B0.draws[0].sc_y1,
             (unsigned long long)B0.draws[0].ind_buf_bda, B0.draws[0].ind_w_off, (unsigned long long)B0.draws[0].cnt_buf_bda);
    SmXrayGpuScope _xg_nan(scb, any_ind ? 1 : 0, "NaniteMultiFS(M=%u K=%u ind=%d peel=%d bl=%d ro=%d %ux%u)",
                           M, K, (int)any_ind, (int)is_discard, (int)is_blend_peel, (int)is_ro_painter, B0.W, B0.H);
    if (g_sm_prof_en) {
        g_sm_prof.mega_batches.fetch_add(1, std::memory_order_relaxed);
        g_sm_prof.mega_draws_merged.fetch_add(K, std::memory_order_relaxed);
        for (uint32_t m = 0; m < M; ++m) {
            if (mats[m]->fs_owner_pipe && mats[m]->fs_owner_pipe->fs_bindless_ok)
                g_sm_prof.bindless_draws.fetch_add(mats[m]->draws.size(), std::memory_order_relaxed);
        }
    }

    // Flatten draw pointers & material IDs (exact API order when order != nullptr for Strict-Order Multi-FS BlendPeel!)
    std::vector<const SmBatchedDraw*> dptrs;
    std::vector<uint8_t> dmats;
    dptrs.reserve(K);
    dmats.reserve(K);
    if (order) {
        for (const auto& entry : *order) {
            uint16_t m = entry.first, li = entry.second;
            dptrs.push_back(&mats[m]->draws[li]);
            dmats.push_back((uint8_t)m);
        }
    } else {
        for (uint32_t m = 0; m < M; ++m) {
            for (const auto& d : mats[m]->draws) {
                dptrs.push_back(&d);
                dmats.push_back((uint8_t)m);
            }
        }
    }
    // v1.7 Check whether native Hopper PTX Fused IndPrep+IdxScan can handle this Nanite batch (BDA indirect -> zero ind_prep_ds splits!)
    bool can_hopper_fip = dev->hopper.ready && dev->hopper.fn_fused_ip &&
                          dev->rast.mega_ind_bda_ptr != nullptr && K <= 2048u;
    if (can_hopper_fip && any_ind) {
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = *dptrs[i];
            if (d.ind_w_off != 0xFFFFFFFFu &&
                (d.ind_buf_bda == 0ULL || (d.count_w_off != 0xFFFFFFFFu && d.cnt_buf_bda == 0ULL))) {
                can_hopper_fip = false; break;
            }
        }
    }
    if (!order) {
        // v1.6/v1.7 Cross-Material Coalescing Sort (pure sm_vs_run_less when Hopper BDA FusedIP is active!)
        static const bool kNoVsSortNanite = (sm_config().no_vs_sort);
        const uint8_t* pbase_nm = scb->batch_push_pool.empty() ? nullptr : scb->batch_push_pool.data();
        const bool nanite_vs_sort_ok = !B0.has_col_rt ||
            (((B0.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) && (fine_dop == 1u || fine_dop == 4u));
        if (!kNoVsSortNanite && nanite_vs_sort_ok && K >= 4u) {
            std::vector<uint32_t> perm(K);
            for (uint32_t i = 0; i < K; ++i) perm[i] = i;
            std::stable_sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t b) {
                if (!can_hopper_fip && dptrs[a]->ind_prep_ds != dptrs[b]->ind_prep_ds)
                    return dptrs[a]->ind_prep_ds < dptrs[b]->ind_prep_ds;
                return sm_vs_run_less(*dptrs[a], *dptrs[b], pbase_nm);
            });
            std::vector<const SmBatchedDraw*> ndp(K);
            std::vector<uint8_t> ndm(K);
            for (uint32_t i = 0; i < K; ++i) { ndp[i] = dptrs[perm[i]]; ndm[i] = dmats[perm[i]]; }
            dptrs.swap(ndp);
            dmats.swap(ndm);
        }
    }

    // Wave 2B: Run-Filtered Multi-FS Mode 4 for Blended Pools (`is_blend_peel`)!
    // Groups `dmats[0..K-1]` into R contiguous same-material runs in strict ascending API order.
    // Replaces 6-layer Fine(bpeel) + 8 OVF rounds (62 serial barriers!) with 1 Bin(bin_mat_pack) + 1 M5BinCls + R Mode-4 dispatches + 1 Clear!
    std::vector<uint8_t> druns;
    std::vector<uint8_t> run_mat;
    bool use_m4_runs = false;
    static const bool kNoFusedBlendNM = (sm_config().no_fused_blend);
    if (is_blend_peel && !kNoFusedBlendNM && sm_get_raster_path_mode() != SmRasterPathMode::REFERENCE &&
        dev->has_bda && S.tile_count_bda != 0ULL && S.tile_bins_bda != 0ULL &&
        (B0.extra_t_base + 390000u <= 0x00FFFFFFu)) {
        druns.resize(K);
        for (uint32_t i = 0; i < K; ++i) {
            if (run_mat.empty() || run_mat.back() != dmats[i]) run_mat.push_back(dmats[i]);
            druns[i] = (uint8_t)(run_mat.size() - 1u);
        }
        const uint32_t R = (uint32_t)run_mat.size();
        if (R >= 1u && R <= 64u &&
            ((uint64_t)(1u + R) * (uint64_t)num_tiles <= (uint64_t)S.cap_active_tiles)) {
            use_m4_runs = true;
            for (uint32_t m = 0; m < M; ++m) {
                const auto& Bm = *mats[m];
                auto* fp = Bm.fs_owner_pipe;
                if (!fp || !fp->fs_comp_pipe || fp->fs_writes_depth || !fp->fs_fused_blend_ok ||
                    fp->fs_sem.has_side_effects()) { use_m4_runs = false; break; }
                const uint32_t nm_vm = sm_m4_var_mask(Bm.eff_stest, (Bm.dep_img != nullptr && Bm.dep_img->stencil_buf != VK_NULL_HANDLE),
                                                      Bm.eff_dwrite, Bm.eff_dtest,
                                                      ((Bm.fine_rflags & SM_RFLAG_DEPTH_BOUNDS_EN) != 0u) || ((Bm.fs_ubo_cpu.extra_cfg & 512u) != 0u),
                                                      Bm.dep_img != nullptr, Bm.fs_ubo_cpu.extra_cfg);
                VkPipeline m4p = sm_get_fs_m4_pipe(dev, fp, nm_vm, false);
                if (m4p == VK_NULL_HANDLE || m4p == fp->fs_comp_pipe) { use_m4_runs = false; break; }
            }
        }
    }
    // Safe fallback: if depth-writing/stencil/MSAA/large blended draws could not enter use_m4_runs (e.g. R > 64), flush each run sequentially!
    if (is_blend_peel && !use_m4_runs) {
        static const bool kM5XrayNM0 = (sm_config().m5_xray);
        if (kM5XrayNM0 && g_sm_xray_frames.load(std::memory_order_relaxed) > 0) {
            uint32_t bad_m = 0xFFu, bad_p = 0u, bad_why = 0u;
            for (uint32_t m = 0; m < M; ++m) {
                const auto& Bm = *mats[m];
                auto* fp = Bm.fs_owner_pipe;
                if (!fp || !fp->fs_comp_pipe) { bad_m = m; bad_why = 1u; break; }
                if (fp->fs_writes_depth)      { bad_m = m; bad_p = fp->seq_id; bad_why = 2u; break; }
                if (!fp->fs_fused_blend_ok)   { bad_m = m; bad_p = fp->seq_id; bad_why = 3u; break; }
                if (fp->fs_sem.has_side_effects()) { bad_m = m; bad_p = fp->seq_id; bad_why = 4u; break; }
                const uint32_t nm_vm = sm_m4_var_mask(Bm.eff_stest, (Bm.dep_img != nullptr && Bm.dep_img->stencil_buf != VK_NULL_HANDLE),
                                                      Bm.eff_dwrite, Bm.eff_dtest,
                                                      ((Bm.fine_rflags & SM_RFLAG_DEPTH_BOUNDS_EN) != 0u) || ((Bm.fs_ubo_cpu.extra_cfg & 512u) != 0u),
                                                      Bm.dep_img != nullptr, Bm.fs_ubo_cpu.extra_cfg);
                VkPipeline m4p = sm_get_fs_m4_pipe(dev, fp, nm_vm, false);
                if (m4p == VK_NULL_HANDLE || m4p == fp->fs_comp_pipe) { bad_m = m; bad_p = fp->seq_id; bad_why = 5u; break; }
            }
            fprintf(stderr, "[SmM4Diag] NaniteMultiFS declined use_m4_runs: M=%u K=%u R=%zu %ux%u dw=%d st=%d bad_m=%u p=#%u why=%u\n",
                    M, K, run_mat.size(), B0.W, B0.H, (int)B0.eff_dwrite, (int)B0.eff_stest, bad_m, bad_p, bad_why);
        }
    }
    if (is_blend_peel && !use_m4_runs) {
        bool any_bp_dw = false, any_bp_st = false, any_bp_msaa = false, any_bp_dstate_diff = false;
        constexpr uint32_t kBpFineMask = 8u | (7u << 4u) | 8192u | 32768u | 65536u | 262144u;
        for (uint32_t m = 0; m < M; ++m) {
            if (mats[m]->eff_dwrite) any_bp_dw = true;
            if (mats[m]->eff_stest)  any_bp_st = true;
            if ((mats[m]->fs_extra_cfg & 0x01000000u) != 0u) any_bp_msaa = true;
            if (mats[m]->eff_dtest != B0.eff_dtest ||
                (mats[m]->fine_rflags & kBpFineMask) != (B0.fine_rflags & kBpFineMask) ||
                mats[m]->fine_rflags2 != B0.fine_rflags2 ||
                mats[m]->min_db != B0.min_db || mats[m]->max_db != B0.max_db) any_bp_dstate_diff = true;
        }
        if (any_bp_dw || any_bp_st || any_bp_msaa || any_bp_dstate_diff || total_t >= 512u) {
            for (uint32_t i = 0; i < K; ) {
                uint32_t j = i + 1u;
            while (j < K && dmats[j] == dmats[i]) ++j;
            SmDrawBatch tmp = *mats[dmats[i]];
            tmp.draws.clear();
            tmp.accum_verts = 0u; tmp.accum_tris = 0u; tmp.is_indirect = false;
            for (uint32_t k = i; k < j; ++k) {
                tmp.draws.push_back(*dptrs[k]);
                tmp.accum_verts += dptrs[k]->total_verts;
                tmp.accum_tris  += dptrs[k]->total_tris;
                if (dptrs[k]->ind_buf_bda != 0ULL) tmp.is_indirect = true;
            }
            sm_flush_one_batch(scb, tmp);
            i = j;
        }
        return;
        }
    }
    const uint32_t eff_M = use_m4_runs ? (uint32_t)run_mat.size() : M;

    // 1. Allocate contiguous material metadata & mega_meta ring slices (lock-free CAS!)
    uint32_t bp_base   = sm_alloc_ring_range(dev->rast.batch_meta_cursor, K, SmRasterEngine::MAX_DRAWS_IN_FLIGHT);
    uint32_t meta_base = sm_alloc_ring_range(dev->rast.mega_meta_cursor,  K, SmRasterEngine::MAX_DRAWS_IN_FLIGHT);

    uint32_t cv_cur = 0, ts_cur = 0;
    const bool can_idx_reuse = sm_idx_reuse_enabled(dev, B0.slot_id);
    bool any_idx_elig = false;
    uint32_t idx_elig_tris = 0u;
    // v2.0 Strike 5.8: Contiguous per-buffer WC PCIe BAR streams (eliminates 6-stream WC buffer thrashing!)
    for (uint32_t i = 0; i < K; ++i) {
        const auto& d = *dptrs[i];
        const SmBindlessMatEntry* mp = sm_bd_mat_ptr(scb, d);
        if (!mp) continue;
        const SmPipeline* fp = mats[dmats[i]]->fs_owner_pipe;
        bool copy_fs_bl = (fp && fp->fs_bindless_ok);
        bool copy_vs_bl = (d.vs_owner_pipe && d.vs_owner_pipe->vs_bindless_ok);
        if (copy_vs_bl) memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), mp, sizeof(SmBindlessMatEntry));
        else if (copy_fs_bl) memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), mp, offsetof(SmBindlessMatEntry, vs_ubo_lo));
    }
    for (uint32_t i = 0; i < K; ++i) {
        const auto& d = *dptrs[i];
        const SmPipeline* fp = mats[dmats[i]]->fs_owner_pipe;
        if (fp && fp->fs_batched_dyn_ubo_ok) dev->rast.batch_dyn_off_ptr[bp_base + i] = d.fs_dyn_ubo_byte_off;
    }
    for (uint32_t i = 0; i < K; ++i) {
        const auto& d = *dptrs[i];
        if (d.push_size == 0u) continue;
        const SmPipeline* fp = mats[dmats[i]]->fs_owner_pipe;
        bool copy_push = (d.vs_owner_pipe && d.vs_owner_pipe->vs_batched_push_ok) || (fp && fp->fs_batched_push_ok);
        if (copy_push) {
            if (const uint8_t* dp = sm_bd_push_ptr(scb, d))
                memcpy((uint8_t*)dev->rast.batch_push_ptr + (size_t)(bp_base + i) * 128u, dp, std::min(d.push_size, 128u));
        }
    }
    bool seen_m4_dwrite = false;
    bool m4_hiz_stripped = false;
    for (uint32_t i = 0; i < K; ++i) {
        const auto& d = *dptrs[i];
        uint32_t m = dmats[i];
        uint32_t cv_b = any_ind ? 0u : cv_cur;
        uint32_t ts_b = any_ind ? 0u : ts_cur;
        const uint32_t d_vstride = d.vs_owner_pipe ? d.vs_owner_pipe->vert_stride_vec4 : mats[m]->vert_stride_vec4;
        if (d_vstride != common_stride || (!any_ind && cv_b != d.clip_vert_base)) {
            auto* vup = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO));
            if (d_vstride != common_stride) vup->vert_stride_vec4 = common_stride;
            if (!any_ind && cv_b != d.clip_vert_base) vup->clip_vert_base = cv_b;
        }
        if (!any_ind) { cv_cur += d.total_verts; ts_cur += d.total_tris; }
        uint32_t eff_bin_rf = d.bin_rflags;
        if (use_m4_runs && seen_m4_dwrite && (eff_bin_rf & 8192u) != 0u) {
            eff_bin_rf &= ~8192u;
            m4_hiz_stripped = true;
        }
        if (use_m4_runs && mats[m]->eff_dwrite) seen_m4_dwrite = true;
        SmMegaDrawMeta mm{};
        mm.ind_w_off       = d.ind_w_off;
        mm.count_w_off     = d.count_w_off;
        mm.draw_idx        = d.draw_idx;
        mm.vs_ubo_slot     = d.vs_slot;
        mm.indexed         = d.indexed;
        mm.topo_code       = (d.topo_code & 0xFFFFu) | (((use_m4_runs ? (uint32_t)druns[i] : m) & 0x7Fu) << 16u);
        mm.bin_rflags      = eff_bin_rf;
        mm.bin_rflags2     = d.bin_rflags2 | ((is_discard || is_blend_peel || is_ro_painter) ? 4u : 0u);
        mm.vp_x            = d.vp.x;       mm.vp_y     = d.vp.y;
        mm.vp_w            = d.vp.width;   mm.vp_h     = d.vp.height;
        mm.vp_min_d        = d.vp.minDepth; mm.vp_max_d = d.vp.maxDepth;
        mm.sc_x0           = d.sc_x0;      mm.sc_y0    = d.sc_y0;
        mm.sc_x1           = d.sc_x1;      mm.sc_y1    = d.sc_y1;
        mm.dbias_const     = d.dbias_const; mm.dbias_slope = d.dbias_slope; mm.dbias_clamp = d.dbias_clamp;
        mm.min_db          = d.min_db;     mm.max_db   = d.max_db;
        mm.total_verts     = d.total_verts;
        mm.total_tris      = d.total_tris;
        mm.tris_per_inst   = std::max(d.tris_per_inst, 1u);
        mm.verts_per_inst  = std::max(d.verts_per_inst, 1u);
        mm.clip_vert_base  = cv_b;
        mm.tri_setup_base  = ts_b;
        mm.tri_prefix_end  = ts_b + d.total_tris;
        mm.vert_prefix_end = cv_b + d.total_verts;
        mm.mat_meta_slot   = bp_base + i;
        memcpy(dev->rast.mega_meta_ptr + (meta_base + i), &mm, sizeof(SmMegaDrawMeta));
    }
    if (dev->rast.mega_ind_bda_ptr) {
        uint64_t* bda_dst = dev->rast.mega_ind_bda_ptr + (size_t)meta_base * 2u;
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = *dptrs[i];
            bda_dst[(size_t)i * 2u + 0u] = d.ind_buf_bda;
            bda_dst[(size_t)i * 2u + 1u] = d.cnt_buf_bda;
        }
    }
    if (can_idx_reuse) {
        for (uint32_t i = 0; i < K; ++i) {
            const auto& d = *dptrs[i];
            bool d_elig = (d.indexed != 0u && d.idx_bda != 0ULL && d.idx_type_code != 0u &&
                           d.topo_code <= 2u && !(d.topo_code == 2u && d.idx_prim_restart));
            if (d_elig) { any_idx_elig = true; idx_elig_tris += d.total_tris; }
            SmMegaIdxMeta im{};
            im.idx_bda_lo   = (uint32_t)(d.idx_bda & 0xFFFFFFFFULL);
            im.idx_bda_hi   = (uint32_t)(d.idx_bda >> 32);
            im.idx_byte_off = d.idx_byte_off;
            im.first_index  = d.idx_first;
            im.flags        = ((uint32_t)d.idx_type_code & 3u) | (d.idx_prim_restart ? 4u : 0u) | (d_elig ? 8u : 0u);
            im.min_idx      = d.idx_bda_epoch;
            im.span         = d.idx_cache_gen;
            im.max_elem     = d.idx_max_elem;
            memcpy(dev->rast.mega_idx_ptr + (meta_base + i), &im, sizeof(SmMegaIdxMeta));
        }
    }
    const bool use_mega_idx_reuse = can_idx_reuse && any_idx_elig && (any_ind || idx_elig_tris >= 128u);
    total_v = cv_cur;
    total_t = ts_cur;

    // Pure-write patch of each material's SmFsParamsUBO (0 WC BAR1 readbacks; ws_cursor_idx=0 -> exact per-mat indirect!)
    // v1.5 / v2.0 Per-Layer Active-Tile Compaction: Layer L material m reads active_tiles[(1 + L*128 + m)*num_tiles]
    // and dispatches from its own indirect header (5120 / 6144+...), skipping 70-90% empty Layer 1..5 tiles!
    const bool per_layer_nanite = (!use_m4_runs && (is_blend_peel || (is_discard && !equal_disc_1lay && !depth_only_atomic)) && kDP > 1u &&
                                   ((uint64_t)(1u + kDP * SM_NANITE_MAX_MATS) * (uint64_t)num_tiles <= (uint64_t)S.cap_active_tiles));
    const uint32_t n_ovf_nm     = sm_sp_ovf_rounds_for_k(kDP, is_blend_peel);
    const bool nanite_ovf_ok    = (!use_m4_runs && (is_blend_peel || (is_discard && !equal_disc_1lay)) &&
                                   (any_ind || total_t > kDP) &&
                                   sm_sp_ovf_fits(S, num_tiles, true, per_layer_nanite, kDP, is_blend_peel));
    const uint32_t nanite_clean_base = nanite_ovf_ok ? sm_sp_ovf_clean_base(num_tiles, true, per_layer_nanite, kDP) : 0u;
    const uint32_t nanite_topo_packed = (eff_M & 0xFFu) | (per_layer_nanite ? ((kDP & 0xFu) << 8u) : 0u) |
                                        (nanite_ovf_ok ? ((n_ovf_nm & 0xFu) << 12u) : 0u);
    uint32_t lay_slots[6][SM_NANITE_MAX_MATS];
    if (!use_m4_runs) {
    for (uint32_t m = 0; m < M; ++m) {
        if ((!is_discard && !is_blend_peel) || equal_disc_1lay || depth_only_atomic) {
            auto* fup = reinterpret_cast<SmFsParamsUBO*>((uint8_t*)dev->rast.fs_ubo_ptr + mats[m]->fs_slot * sizeof(SmFsParamsUBO));
            if (mats[m]->fs_ubo_cpu.vert_stride_vec4 != common_stride) fup->vert_stride_vec4 = common_stride;
            fup->batch_push_base = bp_base;
            fup->peel_in_base    = (m + 1u) * num_tiles;
            fup->ws_cursor_idx   = 0u;
            if (depth_only_atomic) {
                fup->extra_cfg     = (mats[m]->fs_extra_cfg & ~SM_FS_SP_K_MASK) | 2048u | sm_fs_sp_k_bits(kDP);
                fup->mat_filter_id = 0x80000000u | 0x40000000u | (greater_wins ? 0x20000000u : 0u) | (m & 0x7Fu);
            } else {
                fup->extra_cfg     = (mats[m]->fs_extra_cfg & ~SM_FS_SP_K_MASK) | 2048u; // keep_vis=1 -> 100% read-only VisBuf during concurrent M FS!
                fup->mat_filter_id = 0x80000000u | (m & 0x7Fu);
            }
            lay_slots[0][m] = mats[m]->fs_slot;
        } else {
            // Layered Concurrent Color Discard OR Strict-Order BlendPeel Nanite: kDP layer slots copied from CPU L1 shadow (0 WC readback!)
            const uint32_t mode_flag = is_blend_peel ? 0x08000000u : 0x10000000u;
            for (uint32_t L = 0u; L < kDP; ++L) {
                uint32_t s_l = (L == 0u) ? mats[m]->fs_slot
                                         : (dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT);
                lay_slots[L][m] = s_l;
                SmFsParamsUBO fu = mats[m]->fs_ubo_cpu;
                fu.vert_stride_vec4 = common_stride;
                fu.batch_push_base  = bp_base;
                fu.peel_in_base     = (per_layer_nanite ? (1u + L * SM_NANITE_MAX_MATS + m) : (1u + m)) * num_tiles;
                fu.ws_cursor_idx    = 0u;
                uint32_t bdw_lz = (is_blend_peel && B0.eff_dwrite && L > 0u && (B0.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u)
                                  ? (32u | (((sm_rflag_depth_op(B0.fine_rflags))) << 6u)) : 0u;
                fu.extra_cfg        = (mats[m]->fs_extra_cfg & ~(SM_FS_SP_K_MASK | 32768u)) | 2048u | bdw_lz;
                fu.mat_filter_id    = 0x80000000u | mode_flag | ((L & 7u) << 8u) | (m & 0x7Fu);
                memcpy((uint8_t*)dev->rast.fs_ubo_ptr + s_l * sizeof(SmFsParamsUBO), &fu, sizeof(SmFsParamsUBO));
            }
        }
    }
    } // !use_m4_runs

    // Group homogeneous VS runs across all K draws
    struct SmVsRun { uint32_t r0, len, verts, ws_vs_idx; };
    std::vector<SmVsRun> vs_runs;
    uint32_t num_ws_vs_runs = 0;
    auto same_vs_run = [&](const SmBatchedDraw& a, const SmBatchedDraw& b) -> bool { return sm_vs_run_same(a, b, scb->batch_push_pool.empty() ? nullptr : scb->batch_push_pool.data()); };
    vs_runs.reserve(32);
    for (uint32_t i = 0; i < K; ) {
        uint32_t j = i + 1u;
        uint32_t rv = dptrs[i]->total_verts;
        while (j < K && same_vs_run(*dptrs[i], *dptrs[j])) { rv += dptrs[j]->total_verts; ++j; }
        uint32_t len = j - i;
        uint32_t ws_idx = 0xFFFFFFFFu;
        if ((any_ind || use_mega_idx_reuse || len >= 2u) && num_ws_vs_runs < SM_DC_WS_MEGA_VS_MAX) ws_idx = num_ws_vs_runs++;
        vs_runs.push_back({i, len, rv, ws_idx});
        i = j;
    }

    // PASS 0 / 0.5 / 0.75: v1.7 Hopper Single-Launch Fused Nanite Reset + LUT Pack + BDA IndPrep + redux.sync IdxScan!
    static const bool kXraySubN = (sm_config().xray_sub);
    static const bool kM5XrayN = (sm_config().m5_xray);
    SmCommandBuffer* sub_cb = (kXraySubN && (K >= 100u || (kM5XrayN && K >= 10u))) ? scb : nullptr;
    bool hopper_fip_done = false;
    if (can_hopper_fip && (any_ind || use_mega_idx_reuse)) {
        uint32_t fip_flags = (use_mega_idx_reuse ? 1u : 0u) | (nanite_ovf_ok ? 2u : 0u) | (any_ind ? 4u : 0u);
        {
            SmXrayGpuScope _xg_fip(sub_cb, 7, "  -> N.FusedIP(K=%u ir=%d)", K, (int)use_mega_idx_reuse);
            hopper_fip_done = sm_hopper_try_fused_indprep_idxscan(
                scb, meta_base, K, B0.extra_v_base, B0.extra_t_base, cap_tiles, num_ws_vs_runs, nanite_topo_packed, fip_flags, B0.slot_id);
        }
        if (hopper_fip_done) {
            emit_bin_to_indirect_barrier(scb);
        }
    }
    if (!hopper_fip_done && any_ind) {
        uint32_t n_ind_runs = 0u;
        for (uint32_t r0 = 0; r0 < K; ) {
            VkDescriptorSet rds = VK_NULL_HANDLE; uint32_t r1 = r0;
            while (r1 < K) { VkDescriptorSet di = dptrs[r1]->ind_prep_ds; if (di) { if (!rds) rds = di; else if (di != rds) break; } ++r1; }
            n_ind_runs++; r0 = r1;
        }
        SmXrayGpuScope _xg_ip(sub_cb, 7, "  -> N.IndPrep(K=%u ir=%u)", K, n_ind_runs);
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
        for (uint32_t r0 = 0; r0 < K; ) {
            VkDescriptorSet run_ds = VK_NULL_HANDLE;
            uint32_t r1 = r0;
            while (r1 < K) {
                VkDescriptorSet ds_i = dptrs[r1]->ind_prep_ds;
                if (ds_i != VK_NULL_HANDLE) {
                    if (run_ds == VK_NULL_HANDLE) run_ds = ds_i;
                    else if (ds_i != run_ds) break;
                }
                ++r1;
            }
            if (run_ds == VK_NULL_HANDLE) {
                for (uint32_t q = 0; q < K; ++q) if (dptrs[q]->ind_prep_ds) { run_ds = dptrs[q]->ind_prep_ds; break; }
            }
            if (r0 > 0u) emit_pure_compute_barrier(scb);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &run_ds, 0, nullptr);
            struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } ipc = {
                meta_base, r1 - r0, cap_tiles, (r0 == 0u) ? K : 0u, (r0 == 0u) ? nanite_topo_packed : 0u, B0.extra_v_base, B0.extra_t_base,
                0xFFFFFFFFu, r0, 0xFFFFFFFAu, (r0 == 0u) ? num_ws_vs_runs : 0u
            };
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);
            dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
            r0 = r1;
        }
        emit_bin_to_indirect_barrier(scb);
    } else if (!hopper_fip_done && S.direct_reset_ds) {
        struct { uint32_t ind_w_off, vs_w_off, meta_idx, indexed, topo, max_v, max_t, count_w_off, draw_idx, batch_slot, cond_w_off; } rpc = {
            meta_base, K, cap_tiles, nanite_ovf_ok ? 3u : 2u, nanite_topo_packed, total_v, total_t,
            0xFFFFFFFFu, 0u, 0xFFFFFFF9u, num_ws_vs_runs
        };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.ind_prep_pl, 0, 1, &S.direct_reset_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.ind_prep_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
        dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
        emit_pure_compute_barrier(scb);
    } else if (!hopper_fip_done) {
        uint32_t n_d2m = (K + 3u) >> 2u;
        uint32_t d2m_words[512];
        memset(d2m_words, 0, n_d2m * 4u);
        for (uint32_t i = 0; i < K; ++i) d2m_words[i >> 2u] |= ((uint32_t)(use_m4_runs ? druns[i] : dmats[i]) << ((i & 3u) * 8u));
        uint32_t mdisp_init[SM_NANITE_MAX_MATS * 4u];
        for (uint32_t m = 0; m < eff_M; ++m) {
            mdisp_init[m * 4u + 0u] = 0u; mdisp_init[m * 4u + 1u] = 1u;
            mdisp_init[m * 4u + 2u] = 1u; mdisp_init[m * 4u + 3u] = 0u;
        }
        dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)5120u * 4u, eff_M * 16u, mdisp_init);
        if (per_layer_nanite) {
            for (uint32_t lay = 1u; lay < kDP; ++lay)
                dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(SM_DC_NANITE_LAY_BASE + (lay - 1u) * SM_DC_NANITE_LAY_STRIDE) * 4u, M * 16u, mdisp_init);
        }
        if (nanite_ovf_ok) {
            sm_zero_peel_hdrs_buf(dev, scb->real_cb, S.ind_disp_buf);
            uint32_t ovf_nl = per_layer_nanite ? kDP : 1u;
            for (uint32_t r = 0u; r < n_ovf_nm; ++r) {
                for (uint32_t lay = 0u; lay < ovf_nl; ++lay)
                    dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf,
                        (VkDeviceSize)(SM_DC_NANITE_OVF_BASE + r * SM_DC_NANITE_OVF_RSTRIDE + lay * SM_DC_NANITE_LAY_STRIDE) * 4u, M * 16u, mdisp_init);
            }
        }
        dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)5632u * 4u, n_d2m * 4u, d2m_words);
        static const uint32_t kZeroMeta[2] = {0u, 0u};
        static const uint32_t kZeroActiveAndBatch[8] = {0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u};
        dev->fn.CmdUpdateBuffer(scb->real_cb, S.tile_count_buf, (VkDeviceSize)cap_tiles * 4, 8, kZeroMeta);
        dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, 32, 32, kZeroActiveAndBatch);
        uint32_t ws_init[32] = {0u};
        ws_init[SM_DC_MEGA_TOTAL_TRIS  - SM_DC_WS_BASE] = total_t;
        ws_init[SM_DC_MEGA_TOTAL_VERTS - SM_DC_WS_BASE] = total_v;
        ws_init[SM_DC_PERS_TILE_IND - SM_DC_WS_BASE + 1u] = 1u;
        ws_init[SM_DC_PERS_TILE_IND - SM_DC_WS_BASE + 2u] = 1u;
        dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_BASE * 4u, 128u, ws_init);
        if (num_ws_vs_runs > 0u) {
            static const uint32_t kZeroVsCurs[SM_DC_WS_MEGA_VS_MAX] = {0u};
            dev->fn.CmdUpdateBuffer(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_MEGA_VS_BASE * 4u,
                                    num_ws_vs_runs * 4u, kZeroVsCurs);
        }
        sm_cb_mark_xfer(scb);
        emit_compute_barrier(scb);
    }

    // PASS 0.75 (v1.5 GPU-Driven Indexed VS Vertex Reuse): Parallel index scan + vertex compaction across all K draws!
    if (!hopper_fip_done && use_mega_idx_reuse) {
        SmXrayGpuScope _xg_is(sub_cb, 7, "  -> N.IdxScan(K=%u)", K);
        uint32_t scan_wgs = std::clamp<uint32_t>((K + 3u) / 4u, 1u, max_pers_wgs);
        SmIdxScanPC spc = { 1u, meta_base, K, scan_wgs, B0.extra_v_base, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.idx_scan_pl, 0, 1, &S.idx_scan_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.idx_scan_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
        dev->fn.CmdDispatch(scb->real_cb, scan_wgs, 1, 1);
        emit_bin_to_indirect_barrier(scb);
    }

    // PASS 1: Parallel Barrier-Free Persistent Mega-VS across all K draws (Multi-Queue DAG Fan-Out on H20 qf[2]!)
    auto record_vs_run_on_cb = [&](VkCommandBuffer target_cb, const SmVsRun& run,
                                   VkPipeline& last_vp, VkPipelineLayout& last_vpl, VkDescriptorSet last_sets[8]) {
        auto bind_vs_draw_state = [&](const SmBatchedDraw& d) {
            if (d.vs_pipe != last_vp) { dev->fn.CmdBindPipeline(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_pipe); last_vp = d.vs_pipe; }
            bool lc = (d.vs_layout != last_vpl);
            if (lc) {
                last_vpl = d.vs_layout;
                for (int s = 0; s < 8; ++s) last_sets[s] = VK_NULL_HANDLE;
                if (d.vs_owner_pipe && d.vs_owner_pipe->vs_uses_bindless_heap && dev->rast.bindless_ds && d.sm_set_index < 15u) {
                    dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                                  d.sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
                }
            }
            uint32_t vs_umask = d.vs_owner_pipe ? d.vs_owner_pipe->vs_used_set_mask : 0xFFFFFFFFu;
            for (uint32_t s = 0; s < d.sm_set_index && s < 8u; ++s) {
                if ((d.app_set_mask & (1u << s)) && (vs_umask & (1u << s))) {
                    if (lc || d.app_sets[s] != last_sets[s] || d.app_dyn_cnt[s] > 0) {
                        dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                                      s, 1, &d.app_sets[s], d.app_dyn_cnt[s],
                                                      d.app_dyn_cnt[s] ? d.app_dyn_off[s] : nullptr);
                        last_sets[s] = d.app_sets[s];
                    }
                }
            }
            bool vs_upush = (!d.vs_owner_pipe || d.vs_owner_pipe->vs_uses_push_constants);
            bool vs_bpush = (d.vs_owner_pipe && d.vs_owner_pipe->vs_batched_push_ok);
            if (vs_upush && !vs_bpush && d.push_size > 0 && d.vs_pl && !d.vs_pl->push_ranges.empty()) {
                if (const uint8_t* dp = sm_bd_push_ptr(scb, d)) {
                    for (const auto& pr : d.vs_pl->push_ranges) {
                        if (pr.offset < d.push_size) {
                            uint32_t sz = std::min(pr.size, d.push_size - pr.offset);
                            if (sz > 0) dev->fn.CmdPushConstants(target_cb, d.vs_layout, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, dp + pr.offset);
                        }
                    }
                }
            }
        };
        const auto& d0 = *dptrs[run.r0];
        bind_vs_draw_state(d0);
        if (run.ws_vs_idx != 0xFFFFFFFFu) {
            uint32_t ctrl_slot = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
            auto* ctrl_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + ctrl_slot * sizeof(SmVsParamsUBO));
            SmVsParamsUBO tmp{};
            tmp.vs_pad[0] = (run.len & 0xFFFFu) | (run.ws_vs_idx << 16u);
            tmp.vs_pad[1] = meta_base + run.r0;
            memcpy(ctrl_ubo, &tmp, offsetof(SmVsParamsUBO, vs_dyn_ubo_off) + sizeof(tmp.vs_dyn_ubo_off));
            uint32_t vs_dyn_off = ctrl_slot * (uint32_t)sizeof(SmVsParamsUBO);
            dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d0.vs_layout,
                                          d0.sm_set_index, 1, &d0.vs_ds, 1, &vs_dyn_off);
            if ((any_ind || use_mega_idx_reuse) && vs_runs.size() == 1u) {
                dev->fn.CmdDispatchIndirect(target_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_MEGA_VS_IND * 4u);
            } else {
                uint32_t vs_cap = max_pers_wgs * 2u;
                uint32_t min_run_wgs = (vs_runs.size() >= 16u) ? 32u :
                                       (vs_runs.size() >= 6u)  ? 64u : std::max<uint32_t>(64u, max_pers_wgs / 2u);
                uint32_t ind_cap = std::min<uint32_t>(vs_cap, std::max<uint32_t>(min_run_wgs, run.len * 16u));
                uint32_t vs_wgs = any_ind ? ind_cap : std::min<uint32_t>(vs_cap, std::max<uint32_t>(1u, (run.verts + 127u) / 128u));
                dev->fn.CmdDispatch(target_cb, vs_wgs, 1, 1);
            }
        } else if (any_ind) {
            emit_pure_compute_barrier(scb);
            static const uint32_t kZ = 0u;
            dev->fn.CmdUpdateBuffer(target_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_WS_MEGA_VS_BASE * 4u, 4u, &kZ);
            sm_cb_mark_xfer(scb);
            emit_compute_barrier(scb);
            uint32_t ctrl_slot = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
            auto* ctrl_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + ctrl_slot * sizeof(SmVsParamsUBO));
            SmVsParamsUBO tmp{};
            tmp.vs_pad[0] = (run.len & 0xFFFFu);
            tmp.vs_pad[1] = meta_base + run.r0;
            memcpy(ctrl_ubo, &tmp, offsetof(SmVsParamsUBO, vs_dyn_ubo_off) + sizeof(tmp.vs_dyn_ubo_off));
            uint32_t vs_dyn_off = ctrl_slot * (uint32_t)sizeof(SmVsParamsUBO);
            dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d0.vs_layout,
                                          d0.sm_set_index, 1, &d0.vs_ds, 1, &vs_dyn_off);
            dev->fn.CmdDispatch(target_cb, std::min(max_pers_wgs, 78u), 1, 1);
        } else {
            for (uint32_t i = run.r0; i < run.r0 + run.len; ++i) {
                const auto& d = *dptrs[i];
                if (i > run.r0) bind_vs_draw_state(d);
                if (d.vs_owner_pipe && (d.vs_owner_pipe->vs_batched_push_ok || d.vs_owner_pipe->vs_bindless_ok))
                    reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->vs_pad[1] = bp_base + i;
                uint32_t vs_dyn_off = d.vs_slot * (uint32_t)sizeof(SmVsParamsUBO);
                dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                              d.sm_set_index, 1, &d.vs_ds, 1, &vs_dyn_off);
                dev->fn.CmdDispatch(target_cb, (d.total_verts + 127u) / 128u, 1, 1);
            }
        }
    };
    if (g_sm_diag_en) g_sm_prof.vs_runs_total.fetch_add(vs_runs.size(), std::memory_order_relaxed);
    {
    SmXrayGpuScope _xg_vs(sub_cb, 7, "  -> N.VS(runs=%zu idxr=%d)", vs_runs.size(), (int)use_mega_idx_reuse);
    const uint32_t kDagVsLanes = sm_config().dag_vs_lanes;
    const uint32_t kDagVsMinRuns = sm_config().dag_vs_min_runs;
    bool all_vs_ws_ok = true;
    for (const auto& r : vs_runs) if (r.ws_vs_idx == 0xFFFFFFFFu && any_ind) { all_vs_ws_ok = false; break; }
    bool did_dag_vs = false;
    if (kDagVsLanes >= 2u && vs_runs.size() >= kDagVsMinRuns && all_vs_ws_ok && sm_dag_enabled(dev, scb)) {
        did_dag_vs = sm_dag_fork_and_join(scb, kDagVsLanes, [&](uint32_t lane, uint32_t nlanes, VkCommandBuffer wcb) {
            VkPipeline l_vp = VK_NULL_HANDLE;
            VkPipelineLayout l_vpl = VK_NULL_HANDLE;
            VkDescriptorSet l_sets[8] = {VK_NULL_HANDLE};
            for (size_t ri = lane; ri < vs_runs.size(); ri += nlanes) {
                record_vs_run_on_cb(wcb, vs_runs[ri], l_vp, l_vpl, l_sets);
            }
        });
    }
    if (!did_dag_vs) {
        VkPipeline last_vp = VK_NULL_HANDLE;
        VkPipelineLayout last_vpl = VK_NULL_HANDLE;
        VkDescriptorSet last_sets[8] = {VK_NULL_HANDLE};
        for (const auto& run : vs_runs) record_vs_run_on_cb(scb->real_cb, run, last_vp, last_vpl, last_sets);
    }
    } // end N.VS scope
    emit_pure_compute_barrier(scb);

    // PASS 2 + PASS 3: Hopper Native sm_90a Mega-Uber (Mega-Bin + GridBarrier + Fine + 64-Mat Nanite Classifier) or Bin -> Fine
    const auto& d0 = *dptrs[0];
    bool uni_state = !m4_hiz_stripped;
    bool nanite_uber_ok = (!is_discard && !is_blend_peel && !is_ro_painter);
    bool nanite_dpx_bin_ok = true;
    for (uint32_t i = 0u; i < K; ++i) {
        const auto& di = *dptrs[i];
        if (i > 0u && uni_state) {
            if (di.bin_rflags != d0.bin_rflags || di.bin_rflags2 != d0.bin_rflags2 ||
                di.sc_x0 != d0.sc_x0 || di.sc_y0 != d0.sc_y0 || di.sc_x1 != d0.sc_x1 || di.sc_y1 != d0.sc_y1 ||
                di.vp.x != d0.vp.x || di.vp.y != d0.vp.y || di.vp.width != d0.vp.width || di.vp.height != d0.vp.height ||
                di.vp.minDepth != d0.vp.minDepth || di.vp.maxDepth != d0.vp.maxDepth ||
                di.dbias_const != d0.dbias_const || di.dbias_slope != d0.dbias_slope || di.dbias_clamp != d0.dbias_clamp ||
                di.min_db != d0.min_db || di.max_db != d0.max_db) { uni_state = false; }
        }
        uint32_t topo = (di.bin_rflags >> 8u) & 7u;
        if (nanite_dpx_bin_ok) {
            if (topo > 2u || (di.bin_rflags & (65536u | 131072u)) != 0u ||
                (di.bin_rflags2 & (8u | 16u | 131072u | 262144u)) != 0u) {
                nanite_dpx_bin_ok = false;
            }
        }
        if (nanite_uber_ok) {
            if (topo > 2u || (di.bin_rflags & (65536u | 131072u)) != 0u ||
                ((di.bin_rflags2 >> 5u) & 0xFu) != 0u || ((di.bin_rflags2 >> 19u) & 7u) != 0u ||
                (di.bin_rflags2 & 131072u) != 0u) {
                nanite_uber_ok = false;
            }
        }
    }
    if (use_m4_runs) nanite_uber_ok = false;
    uint32_t b_fl  = uni_state ? d0.bin_rflags : B0.fine_rflags;
    uint32_t b_fl2 = (uni_state ? (d0.bin_rflags2 | 65536u) : 0u) | 32768u |
                     ((is_discard || is_blend_peel || is_ro_painter) ? 4u : 0u) |
                     (use_m4_runs ? 8192u : 0u) |
                     (use_mega_idx_reuse ? 4194304u : 0u);
    uint64_t n_dep_bda = B0.dep_img ? B0.dep_img->attach_bda : dev->rast.dummy_buf_bda;
    uint64_t n_hiz_bda = (B0.dep_img && B0.dep_img->hiz_bda) ? B0.dep_img->hiz_bda : dev->rast.dummy_buf_bda;
    bool nanite_uber_done = false;
    const uint32_t n_max_tpt = sm_slot_max_tris_per_tile(S, B0.tx, B0.ty);
    if (nanite_uber_ok) {
        uint32_t u_fine_f2 = B0.fine_rflags2 | SM_FINE_F2_NANITE_CLASSIFY;
        SmXrayGpuScope _xg_ub(sub_cb, 7, "  -> N.Uber(K=%u)", K);
        nanite_uber_done = sm_hopper_try_uber_mega_bin_fine(
            scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
            S.tile_bins_bda, S.vis_bda, n_dep_bda, S.active_tiles_bda,
            n_hiz_bda, S.ind_disp_bda, dev->rast.mega_meta_bda,
            use_mega_idx_reuse ? dev->rast.mega_idx_bda : 0ULL,
            meta_base, K, common_stride, B0.W, B0.H, B0.tx, B0.ty, n_max_tpt,
            b_fl, b_fl2, B0.fine_rflags, u_fine_f2,
            d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
            d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1,
            d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.min_db, d0.max_db,
            B0.extra_v_base, B0.extra_t_base, cap_tiles, S.sync_bda);
    }
    const VkDeviceSize pers_tile_ind_off = (VkDeviceSize)SM_DC_PERS_TILE_IND * 4u;
    if (!nanite_uber_done) {
        {
            SmXrayGpuScope _xg_bn(sub_cb, 7, "  -> N.Bin(K=%u)", K);
            uint32_t hbin_ctas = any_ind
                ? std::min<uint32_t>(std::max(1u, dev->hopper.sm_count * 5u), 1024u)
                : std::min<uint32_t>(std::max(1u, dev->hopper.sm_count * 5u), std::max<uint32_t>(1u, (total_t + 127u) / 128u));
            bool n_hopper_bin_ok = nanite_dpx_bin_ok && sm_hopper_try_dpx_bin(
                scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
                S.tile_bins_bda, S.vis_bda, n_dep_bda, S.active_tiles_bda,
                S.ind_disp_bda, n_hiz_bda, dev->rast.mega_meta_bda,
                use_mega_idx_reuse ? dev->rast.mega_idx_bda : 0ULL,
                0u, common_stride, B0.W, B0.H, B0.tx, B0.ty, n_max_tpt,
                b_fl, b_fl2, d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
                d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1, 1u, 1u, B0.extra_v_base, B0.extra_t_base,
                d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.min_db, d0.max_db,
                meta_base, K, cap_tiles, hbin_ctas);
            if (!n_hopper_bin_ok) {
                SmBinPC bpc = { 0u, common_stride, B0.W, B0.H, B0.tx, B0.ty, n_max_tpt, b_fl,
                                d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
                                d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1,
                                1u, 1u, B0.extra_v_base, B0.extra_t_base,
                                d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.line_width,
                                meta_base, K, b_fl2, d0.min_db, d0.max_db, cap_tiles };
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        use_mega_idx_reuse ? dev->rast.bin_bda_pipe : dev->rast.bin_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.bin_pl, 0, 1, &B0.bin_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.bin_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
                if (any_ind) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_MEGA_BIN_IND * 4u);
                else         dev->fn.CmdDispatch(scb->real_cb, std::min<uint32_t>(max_pers_wgs * 2u, std::max<uint32_t>(1u, (total_t + 63u) / 64u)), 1, 1);
            }
        }
        static const bool kNoOptV33PfpN = (sm_config().no_opt_v33_pfp);
        bool n_bin_ind_bar = false;
        if (!kNoOptV33PfpN && pers_fine) {
            emit_pure_compute_barrier(scb);
        } else {
            emit_bin_to_indirect_barrier(scb);
            n_bin_ind_bar = true;
        }

        if (use_m4_runs) {
            // Wave 2B/3G: Run-Filtered Multi-FS Mode 4 (0 Fine(bpeel), 0 VisBuf, 0 OVF rounds, unlimited exact layers!)
            bool any_dwrite_m4 = false, do_hiz_m4 = false;
            for (uint32_t m = 0; m < M; ++m) {
                if (mats[m]->eff_dwrite) {
                    any_dwrite_m4 = true;
                    if (mats[m]->can_use_hiz) do_hiz_m4 = true;
                }
            }
            bool m4_presort_ok = false;
            {
                SmXrayGpuScope _xg_cls(sub_cb, 7, "  -> N.M4BinCls(R=%u)", eff_M);
                static const bool kNoM4Presort = (sm_config().no_m4_presort);
                uint32_t m4_cls_f2 = kNoM4Presort ? 0u : 8192u;
                m4_presort_ok = sm_hopper_try_m5_bin_cls(scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                                                         S.active_tiles_bda, S.ind_disp_bda,
                                                         B0.tx, B0.ty, n_max_tpt, B0.fine_rflags, m4_cls_f2,
                                                         SM_DC_WS_FINE_0, max_pers_wgs);
                if (!m4_presort_ok) {
                    if (!n_bin_ind_bar) { emit_bin_to_indirect_barrier(scb); n_bin_ind_bar = true; }
                    SmFinePC clspc = { B0.W, B0.H, B0.tx, n_max_tpt, B0.fine_rflags, B0.ty,
                                       8u, 0u, B0.min_db, B0.max_db, 0u, cap_tiles };
                    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B0.fine_ds, 0, nullptr);
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(clspc), &clspc);
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
                } else if (kNoM4Presort) {
                    m4_presort_ok = false;
                }
            }
            uint32_t m4_presort_cap = 0u;
            if (m4_presort_ok && n_max_tpt >= 2u) {
                uint32_t p2 = 1u;
                while ((p2 << 1u) <= n_max_tpt && (p2 << 1u) <= 16384u) p2 <<= 1u;
                m4_presort_cap = p2;
            }
            emit_bin_to_indirect_barrier(scb);
            {
                SmXrayGpuScope _xg_m4r(sub_cb, 7, "  -> N.M4Runs(R=%u)", eff_M);
                // Wave 3C-3: Precompute per-run scissor union + RT write mask + DS-write flag for lossless barrier elision!
                int32_t r_sx0[64], r_sy0[64], r_sx1[64], r_sy1[64];
                uint8_t r_wm[64] = {};
                bool    r_ds[64] = {};
                for (uint32_t r = 0u; r < eff_M && r < 64u; ++r) {
                    r_sx0[r] = INT32_MAX; r_sy0[r] = INT32_MAX; r_sx1[r] = INT32_MIN; r_sy1[r] = INT32_MIN;
                    const auto& Bm = *mats[run_mat[r]];
                    const auto* fp = Bm.fs_owner_pipe;
                    if (fp) {
                        for (uint32_t rt = 0u; rt < SM_MAX_MRT; ++rt)
                            if (fp->color_write_mask[rt] & 0xFu) r_wm[r] |= (uint8_t)(1u << rt);
                    } else {
                        r_wm[r] = 0xFFu;
                    }
                    bool stn_wr = Bm.eff_stest && ((((Bm.stn_front_cfg >> 24u) != 0u) && (((Bm.stn_front_cfg >> 3u) & 0x1FFu) != 0u)) ||
                                                   (((Bm.stn_back_cfg >> 24u) != 0u) && (((Bm.stn_back_cfg >> 3u) & 0x1FFu) != 0u)));
                    r_ds[r] = Bm.eff_dwrite || stn_wr;
                }
                for (uint32_t i = 0u; i < K; ++i) {
                    uint32_t r = druns[i];
                    if (r >= 64u) continue;
                    const auto& di = *dptrs[i];
                    int32_t x0 = std::max<int32_t>(di.sc_x0, (int32_t)std::floor(std::min(di.vp.x, di.vp.x + di.vp.width)));
                    int32_t y0 = std::max<int32_t>(di.sc_y0, (int32_t)std::floor(std::min(di.vp.y, di.vp.y + di.vp.height)));
                    int32_t x1 = std::min<int32_t>(di.sc_x1, (int32_t)std::ceil(std::max(di.vp.x, di.vp.x + di.vp.width)));
                    int32_t y1 = std::min<int32_t>(di.sc_y1, (int32_t)std::ceil(std::max(di.vp.y, di.vp.y + di.vp.height)));
                    if (x0 < r_sx0[r]) r_sx0[r] = x0;
                    if (y0 < r_sy0[r]) r_sy0[r] = y0;
                    if (x1 > r_sx1[r]) r_sx1[r] = x1;
                    if (y1 > r_sy1[r]) r_sy1[r] = y1;
                }
                uint64_t wave_runs_mask = 0ULL;
                VkPipeline last_fpipe = VK_NULL_HANDLE;
                VkPipelineLayout last_fpl = VK_NULL_HANDLE;
                VkDescriptorSet last_fsets[8] = {VK_NULL_HANDLE};
                uint32_t last_bl = 0xFFFFFFFFu;
                for (uint32_t r = 0u; r < eff_M; ++r) {
                    const uint32_t m = run_mat[r];
                    auto& Bm = *mats[m];
                    auto* fp = Bm.fs_owner_pipe;
                    if (!fp || !fp->fs_comp_pipe) continue;
                    // Check if run r conflicts with any active run in the current barrier-free wave
                    bool need_bar = false;
                    if (r < 64u && wave_runs_mask != 0ULL) {
                        uint64_t wm_iter = wave_runs_mask;
                        while (wm_iter) {
                            uint32_t pr = (uint32_t)__builtin_ctzll(wm_iter);
                            wm_iter &= (wm_iter - 1ULL);
                            bool sc_ov = (r_sx0[r] < r_sx1[pr] && r_sx0[pr] < r_sx1[r] &&
                                          r_sy0[r] < r_sy1[pr] && r_sy0[pr] < r_sy1[r]);
                            if (!sc_ov) continue;
                            bool ds_conf = (r_ds[r] && (r_ds[pr] || ((mats[run_mat[pr]]->fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) || mats[run_mat[pr]]->eff_stest)) ||
                                           (r_ds[pr] && (r_ds[r] || ((Bm.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u) || Bm.eff_stest));
                            if (ds_conf || (r_wm[r] & r_wm[pr]) != 0u) { need_bar = true; break; }
                        }
                    } else if (r >= 64u && wave_runs_mask != 0ULL) {
                        need_bar = true;
                    }
                    if (need_bar) {
                        emit_pure_compute_barrier(scb);
                        wave_runs_mask = 0ULL;
                    }
                    uint32_t r_slot = (r == 0u) ? Bm.fs_slot
                                                : (dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT);
                    SmFsParamsUBO fu = Bm.fs_ubo_cpu;
                    fu.vert_stride_vec4 = common_stride;
                    fu.batch_push_base  = bp_base;
                    fu.peel_in_base     = (1u + r) * num_tiles;
                    fu.ws_cursor_idx    = 0u;
                    fu.mat_filter_id    = 0x80000000u | ((m4_presort_cap & 0xFFFFu) << 8u) | (r & 0x7Fu);
                    fu.extra_cfg        = (Bm.fs_ubo_cpu.extra_cfg & ~8388608u) | 32768u;
                    if (Bm.eff_stest && ((Bm.fine_rflags & SM_RFLAG_DEPTH_TEST) != 0u)) {
                        fu.stencil_enable = (Bm.fs_ubo_cpu.stencil_enable & ~0x74u) | 4u | ((sm_rflag_depth_op(Bm.fine_rflags)) << 4u);
                    }
                    fu.qv_vb0_lo        = (uint32_t)(S.tile_count_bda & 0xFFFFFFFFULL);
                    fu.qv_vb0_hi        = (uint32_t)(S.tile_count_bda >> 32);
                    fu.qv_vb1_lo        = (uint32_t)(S.tile_bins_bda & 0xFFFFFFFFULL);
                    fu.qv_vb1_hi        = (uint32_t)(S.tile_bins_bda >> 32);
                    fu.qv_vb0_stride    = n_max_tpt;
                    fu.qv_vb1_stride    = cap_tiles;
                    fu.qv_vcount        = Bm.fine_rflags;
                    fu.qv_fvert         = B0.ty;
                    fu.qv_finst         = Bm.fine_rflags2;
                    memcpy((uint8_t*)dev->rast.fs_ubo_ptr + r_slot * sizeof(SmFsParamsUBO), &fu, sizeof(SmFsParamsUBO));

                    VkPipelineLayout fpl = fp->fs_canon_layout ? fp->fs_canon_layout : fp->layout->sm_fs_layout;
                    bool lc = (fpl != last_fpl);
                    if (lc) { last_fpl = fpl; for (int s = 0; s < 8; ++s) last_fsets[s] = VK_NULL_HANDLE; last_bl = 0xFFFFFFFFu; }
                    const uint32_t r_m4_vm = sm_m4_var_mask(Bm.eff_stest, (Bm.dep_img != nullptr && Bm.dep_img->stencil_buf != VK_NULL_HANDLE),
                                                            Bm.eff_dwrite, Bm.eff_dtest,
                                                            ((Bm.fine_rflags & SM_RFLAG_DEPTH_BOUNDS_EN) != 0u) || ((Bm.fs_ubo_cpu.extra_cfg & 512u) != 0u),
                                                            Bm.dep_img != nullptr, Bm.fs_ubo_cpu.extra_cfg);
                    VkPipeline m4p = sm_get_fs_m4_pipe(dev, fp, r_m4_vm, false);
                    if (m4p != last_fpipe) {
                        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, m4p);
                        last_fpipe = m4p;
                    }
                    uint32_t non_bl = fp->fs_used_set_mask & ~fp->fs_bindless_set_mask;
                    for (uint32_t s = 0; s < fp->layout->sm_set_index && s < 8u; ++s) {
                        if ((Bm.fs_app_set_mask & (1u << s)) && (non_bl & (1u << s))) {
                            if (lc || Bm.fs_app_sets[s] != last_fsets[s] || Bm.fs_app_dyn_cnt[s] > 0) {
                                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                              s, 1, &Bm.fs_app_sets[s], Bm.fs_app_dyn_cnt[s],
                                                              Bm.fs_app_dyn_cnt[s] ? Bm.fs_app_dyn_off[s] : nullptr);
                                last_fsets[s] = Bm.fs_app_sets[s];
                            }
                        }
                    }
                    uint32_t fs_dyn_off = r_slot * (uint32_t)sizeof(SmFsParamsUBO);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                  fp->layout->sm_set_index, 1, &Bm.fs_ds, 1, &fs_dyn_off);
                    if (fp->fs_bindless_ok && dev->rast.bindless_ds) {
                        uint32_t bl_idx = fp->layout->sm_set_index + 1u;
                        if (lc || last_bl != bl_idx) {
                            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                          bl_idx, 1, &dev->rast.bindless_ds, 0, nullptr);
                            last_bl = bl_idx;
                        }
                    }
                    if (!fp->fs_batched_push_ok && Bm.fs_push_size > 0 && !fp->layout->push_ranges.empty()) {
                        for (const auto& pr : fp->layout->push_ranges) {
                            if (pr.offset < Bm.fs_push_size) {
                                uint32_t sz = std::min(pr.size, Bm.fs_push_size - pr.offset);
                                if (sz > 0)
                                    dev->fn.CmdPushConstants(scb->real_cb, fpl, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, Bm.fs_push_data + pr.offset);
                            }
                        }
                    }
                    SmXrayGpuScope _xg_m4i;
                    if (kM5XrayN) _xg_m4i.begin(scb, 7, "    -> M4Run(r=%u/%u p=#%u dw=%d st=%d)", r, eff_M, fp->seq_id, (int)Bm.eff_dwrite, (int)Bm.eff_stest);
                    static const bool kM4Inspect = (sm_config().m4_inspect);
                    if (kM4Inspect) {
                        static std::mutex s_insp_mtx;
                        static std::unordered_set<uint64_t> s_insp_seen;
                        uint64_t ik = ((uint64_t)fp->seq_id << 32) | ((uint64_t)r << 24) | ((uint64_t)eff_M << 16) | (B0.W & 0xFFFFu);
                        bool do_log = false;
                        { std::lock_guard<std::mutex> lk(s_insp_mtx); if (s_insp_seen.insert(ik).second) do_log = true; }
                        if (do_log) {
                            uint32_t rk = 0u, rt = 0u;
                            for (uint32_t ii = 0u; ii < K; ++ii) if (druns[ii] == r) { rk++; rt += dptrs[ii]->total_tris; }
                            fprintf(stderr, "[SmM4Inspect] M=%u K=%u R=%u %ux%u r=%u p=#%u vm=%u rk=%u rt=%u dw=%d dt=%d dop=%u st=%d disc=%d wdep=%d nbl=0x%x bl_en=[%d,%d,%d,%d] srcC=[%d,%d] dstC=[%d,%d] opC=[%d,%d] wm=[%x,%x,%x,%x] presort=%u\n",
                                    M, K, eff_M, B0.W, B0.H, r, fp->seq_id, r_m4_vm, rk, rt,
                                    (int)Bm.eff_dwrite, (int)Bm.eff_dtest, sm_rflag_depth_op(Bm.fine_rflags), (int)Bm.eff_stest,
                                    (int)fp->fs_has_discard, (int)fp->fs_writes_depth, non_bl,
                                    (int)fp->blend_enable[0], (int)fp->blend_enable[1], (int)fp->blend_enable[2], (int)fp->blend_enable[3],
                                    (int)fp->src_color_blend[0], (int)fp->src_color_blend[1],
                                    (int)fp->dst_color_blend[0], (int)fp->dst_color_blend[1],
                                    (int)fp->color_blend_op[0], (int)fp->color_blend_op[1],
                                    fp->color_write_mask[0], fp->color_write_mask[1], fp->color_write_mask[2], fp->color_write_mask[3],
                                    m4_presort_cap);
                        }
                    }
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(5120u + r * 4u) * 4u);
                    if (r < 64u) wave_runs_mask |= (1ULL << r);
                    else         { emit_pure_compute_barrier(scb); wave_runs_mask = 0ULL; }
                }
                if (wave_runs_mask != 0ULL) emit_pure_compute_barrier(scb);
            }
            bool cleared_m4_ptx = (!do_hiz_m4) && sm_hopper_try_clear_active_tiles(
                scb, S.tile_count_bda, S.active_tiles_bda, S.ind_disp_bda,
                cap_tiles, (B0.fine_rflags & SM_RFLAG_DIRECT_2D) != 0u ? 1u : 0u, num_tiles);
            if (!cleared_m4_ptx) {
                SmFinePC clrpc = { B0.W, B0.H, B0.tx, n_max_tpt, B0.fine_rflags, B0.ty,
                                   9u, 0u, B0.min_db, B0.max_db, do_hiz_m4 ? 4096u : 0u, cap_tiles };
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B0.fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(clrpc), &clrpc);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, 32u);
            }
            if (B0.dep_img) {
                if (do_hiz_m4) B0.dep_img->hiz_has_occluders = true;
                else if (any_dwrite_m4) { B0.dep_img->hiz_valid = false; B0.dep_img->hiz_has_occluders = false; }
            }
            sm_cb_mark_comp(scb);
            scb->comp_state_dirty = true;
            for (auto* bp : mats) {
                bp->active = false;
                bp->draws.clear();
                bp->accum_verts = 0;
                bp->accum_tris = 0;
            }
            return;
        }

        // PASS 3: ONE Persistent Fine (+ Top-K Register Peeling if discard;/BlendPeel) + Inline 64-Bit Nanite Per-Material Tile Classifier!
        uint32_t fine_ws_f2 = sm_fine_ws_flags2(pers_fine, SM_DC_WS_FINE_0, SM_DC_WS_BASE);
        uint32_t fine_pm    = is_blend_peel ? 5u : ((is_discard && !equal_disc_1lay) ? 4u : 0u);
        uint32_t fine_f2    = B0.fine_rflags2 | fine_ws_f2 | SM_FINE_F2_NANITE_CLASSIFY |
                              (per_layer_nanite ? SM_FINE_F2_NANITE_PER_LAYER : 0u) |
                              (is_blend_peel ? 2u : 0u) |
                              (is_ro_painter ? 0x04000000u : 0u) |
                              ((fine_pm == 4u || fine_pm == 5u) ? sm_fine_sp_k_bits(kDP) : 0u) |
                              (nanite_ovf_ok ? (0x00040000u | (1u << 20u)) : 0u);
        const uint32_t n_stn_fl = (is_blend_peel && (B0.stn_flags & 1u) != 0u) ? 1u : 0u;
        const uint64_t n_stn_bda = (is_blend_peel && B0.dep_img) ? B0.dep_img->stencil_bda : 0ULL;
        SmFinePC fpc = { B0.W, B0.H, B0.tx, n_max_tpt, B0.fine_rflags, B0.ty,
                         fine_pm, 0u, B0.min_db, B0.max_db, fine_f2, cap_tiles,
                         is_blend_peel ? B0.stn_front_cfg : 0u,
                         is_blend_peel ? B0.stn_back_cfg  : 0u,
                         is_blend_peel ? B0.stn_refs      : 0u,
                         n_stn_fl };
        uint32_t n_fine_wgs = std::min<uint32_t>(max_pers_wgs, std::max<uint32_t>(1u, num_tiles));
        SmXrayGpuScope _xg_fn(sub_cb, 7, "  -> N.Fine(pm=%u kDP=%u pl=%d)", fine_pm, kDP, (int)per_layer_nanite);
        bool n_hopper_fine_ok = false;
        if (fine_pm == 0u) {
            n_hopper_fine_ok = sm_hopper_try_fine_v17(
                scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                S.vis_bda, n_dep_bda, S.active_tiles_bda, n_hiz_bda, S.ind_disp_bda, 0ULL,
                B0.W, B0.H, B0.tx, B0.ty, n_max_tpt,
                fpc.flags, fpc.flags2, B0.min_db, B0.max_db, cap_tiles,
                0u, 0u, 0u, 0u, n_fine_wgs);
            if (!n_hopper_fine_ok && !is_ro_painter) {
                n_hopper_fine_ok = sm_hopper_try_fine(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, n_dep_bda, S.active_tiles_bda, n_hiz_bda, S.ind_disp_bda,
                    B0.W, B0.H, B0.tx, B0.ty, n_max_tpt,
                    fpc.flags, fpc.flags2, B0.min_db, B0.max_db, cap_tiles, n_fine_wgs);
            }
        } else if (fine_pm == 4u) {
            n_hopper_fine_ok = sm_hopper_try_fine_sp(
                scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                S.vis_bda, n_dep_bda, S.active_tiles_bda, n_hiz_bda, S.ind_disp_bda,
                B0.W, B0.H, B0.tx, B0.ty, n_max_tpt,
                fpc.flags, fpc.flags2, B0.min_db, B0.max_db, cap_tiles, n_fine_wgs);
        } else if (fine_pm == 5u) {
            n_hopper_fine_ok = sm_hopper_try_fine_bpeel(
                scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                S.vis_bda, n_dep_bda, S.active_tiles_bda, S.ind_disp_bda, n_stn_bda,
                B0.W, B0.H, B0.tx, B0.ty, n_max_tpt,
                fpc.flags, fpc.flags2, B0.min_db, B0.max_db, cap_tiles,
                fpc.stn_front_cfg, fpc.stn_back_cfg, fpc.stn_refs, fpc.stn_flags, n_fine_wgs);
        }
        if (!n_hopper_fine_ok) {
            if (!n_bin_ind_bar) emit_bin_to_indirect_barrier(scb);
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B0.fine_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
            dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
        }
    }
    emit_bin_to_indirect_barrier(scb);

    // PASS 4: M CONCURRENT BARRIER-FREE Indirect FS Dispatches (Multi-Queue DAG Fan-Out + Descriptor Bind Dedup!)
    const uint32_t num_lay_passes = (is_blend_peel || (is_discard && !equal_disc_1lay && !depth_only_atomic)) ? kDP : 1u;
    if (__builtin_expect(g_sm_tap_enabled && scb->tap_in_gbuf_rp, 0)) {
        uint32_t max_di = 0;
        for (uint32_t m = 0; m < M; ++m)
            for (const auto& di : mats[m]->draws)
                if (di.draw_idx < 4096u) max_di = std::max(max_di, di.draw_idx + 1u);
        std::vector<uint32_t> dmap(max_di, 0xFFFFFFFFu);
        for (uint32_t m = 0; m < M; ++m)
            for (const auto& di : mats[m]->draws)
                if (di.draw_idx < max_di) dmap[di.draw_idx] = di.tap_global_draw_id;
        sm_tap_stamp_vis_ids(scb, B0.slot_id, B0.W, B0.H, dmap.data(), max_di, 0xFFFFFFFFu);
    }
    {
    SmXrayGpuScope _xg_fs(sub_cb, 7, "  -> N.FS(M=%u L=%u doa=%d)", M, num_lay_passes, (int)depth_only_atomic);
    const uint32_t kDagFsLanes = sm_config().dag_fs_lanes;
    const uint32_t kDagFsMinM = sm_config().dag_fs_min_m;
    uint32_t disp_ord[SM_NANITE_MAX_MATS];
    for (uint32_t i = 0u; i < M; ++i) disp_ord[i] = i;
    if (M >= 2u) {
        std::stable_sort(disp_ord, disp_ord + M, [&](uint32_t a, uint32_t b) {
            const auto* pa = mats[a]->fs_owner_pipe;
            const auto* pb = mats[b]->fs_owner_pipe;
            VkPipeline ca = pa ? pa->fs_comp_pipe : VK_NULL_HANDLE;
            VkPipeline cb = pb ? pb->fs_comp_pipe : VK_NULL_HANDLE;
            if (ca != cb) return ca < cb;
            VkPipelineLayout la = pa ? (pa->fs_canon_layout ? pa->fs_canon_layout : (pa->layout ? pa->layout->sm_fs_layout : VK_NULL_HANDLE)) : VK_NULL_HANDLE;
            VkPipelineLayout lb = pb ? (pb->fs_canon_layout ? pb->fs_canon_layout : (pb->layout ? pb->layout->sm_fs_layout : VK_NULL_HANDLE)) : VK_NULL_HANDLE;
            if (la != lb) return la < lb;
            return mats[a]->fs_app_sets[0] < mats[b]->fs_app_sets[0];
        });
    }
    auto record_fs_mat = [&](VkCommandBuffer target_cb, uint32_t L, uint32_t m,
                             VkPipeline& last_fpipe, VkPipelineLayout& last_fpl, VkDescriptorSet last_fsets[8], uint32_t& last_bl_set) {
        auto& Bm = *mats[m];
        auto* fp = Bm.fs_owner_pipe;
        VkPipelineLayout fpl = fp->fs_canon_layout ? fp->fs_canon_layout : fp->layout->sm_fs_layout;
        bool lc = (fpl != last_fpl);
        if (lc) {
            last_fpl = fpl;
            for (int s = 0; s < 8; ++s) last_fsets[s] = VK_NULL_HANDLE;
            last_bl_set = 0xFFFFFFFFu;
        }
        uint32_t fs_dyn_off = lay_slots[L][m] * (uint32_t)sizeof(SmFsParamsUBO);
        if (fp->fs_comp_pipe != last_fpipe) {
            dev->fn.CmdBindPipeline(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fp->fs_comp_pipe);
            last_fpipe = fp->fs_comp_pipe;
        }
        uint32_t non_bl = fp->fs_used_set_mask & ~fp->fs_bindless_set_mask;
        for (uint32_t s = 0; s < fp->layout->sm_set_index && s < 8u; ++s) {
            if ((Bm.fs_app_set_mask & (1u << s)) && (non_bl & (1u << s))) {
                if (lc || Bm.fs_app_sets[s] != last_fsets[s] || Bm.fs_app_dyn_cnt[s] > 0) {
                    dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                  s, 1, &Bm.fs_app_sets[s], Bm.fs_app_dyn_cnt[s],
                                                  Bm.fs_app_dyn_cnt[s] ? Bm.fs_app_dyn_off[s] : nullptr);
                    last_fsets[s] = Bm.fs_app_sets[s];
                }
            }
        }
        dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                      fp->layout->sm_set_index, 1, &Bm.fs_ds, 1, &fs_dyn_off);
        if (fp->fs_bindless_ok && dev->rast.bindless_ds) {
            uint32_t bl_idx = fp->layout->sm_set_index + 1u;
            if (lc || last_bl_set != bl_idx) {
                dev->fn.CmdBindDescriptorSets(target_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                              bl_idx, 1, &dev->rast.bindless_ds, 0, nullptr);
                last_bl_set = bl_idx;
            }
        }
        if (!fp->fs_batched_push_ok && Bm.fs_push_size > 0 && !fp->layout->push_ranges.empty()) {
            for (const auto& pr : fp->layout->push_ranges) {
                if (pr.offset < Bm.fs_push_size) {
                    uint32_t sz = std::min(pr.size, Bm.fs_push_size - pr.offset);
                    if (sz > 0)
                        dev->fn.CmdPushConstants(target_cb, fpl, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, Bm.fs_push_data + pr.offset);
                }
            }
        }
        const uint32_t hdr_base = (per_layer_nanite && L > 0u) ? (SM_DC_NANITE_LAY_BASE + (L - 1u) * SM_DC_NANITE_LAY_STRIDE) : 5120u;
        dev->fn.CmdDispatchIndirect(target_cb, S.ind_disp_buf, (VkDeviceSize)(hdr_base + m * 4u) * 4u);
    };
    for (uint32_t L = 0u; L < num_lay_passes; ++L) {
        bool did_dag_fs = false;
        if (kDagFsLanes >= 2u && M >= kDagFsMinM && sm_dag_enabled(dev, scb)) {
            did_dag_fs = sm_dag_fork_and_join(scb, kDagFsLanes, [&](uint32_t lane, uint32_t nlanes, VkCommandBuffer wcb) {
                VkPipeline l_fpipe = VK_NULL_HANDLE;
                VkPipelineLayout l_fpl = VK_NULL_HANDLE;
                VkDescriptorSet l_fsets[8] = {VK_NULL_HANDLE};
                uint32_t l_bl = 0xFFFFFFFFu;
                for (uint32_t oi = lane; oi < M; oi += nlanes) {
                    record_fs_mat(wcb, L, disp_ord[oi], l_fpipe, l_fpl, l_fsets, l_bl);
                }
            });
        }
        if (!did_dag_fs) {
            VkPipeline last_fpipe = VK_NULL_HANDLE;
            VkPipelineLayout last_fpl = VK_NULL_HANDLE;
            VkDescriptorSet last_fsets[8] = {VK_NULL_HANDLE};
            uint32_t last_bl = 0xFFFFFFFFu;
            for (uint32_t oi = 0; oi < M; ++oi) record_fs_mat(scb->real_cb, L, disp_ord[oi], last_fpipe, last_fpl, last_fsets, last_bl);
        }
        if (L + 1u == num_lay_passes && nanite_ovf_ok) emit_bin_to_indirect_barrier(scb);
        else                                           emit_pure_compute_barrier(scb);
    }
    if (nanite_ovf_ok) {
        // PASS 4.5: Lossless Sparse-Tile Overflow Continuation for NaniteDiscard & NaniteBlend (0 WGs when Round 0 solved depth!)
        const uint32_t n_ovf = n_ovf_nm;
        const uint32_t ovf_pm = is_blend_peel ? 5u : 4u;
        const uint32_t n_ovf_lay = depth_only_atomic ? 1u : kDP;
        const uint32_t ovf_base_f2 = B0.fine_rflags2 | SM_FINE_F2_NANITE_CLASSIFY | (per_layer_nanite ? SM_FINE_F2_NANITE_PER_LAYER : 0u) |
                                     (is_blend_peel ? 2u : 0u) | (depth_only_atomic ? 0x02000000u : 0u) |
                                     sm_fine_sp_k_bits(kDP);
        for (uint32_t r = 1u; r <= n_ovf; ++r) {
            const uint32_t pp = (r - 1u) & 1u;
            const uint32_t in_base = nanite_clean_base + (1u + pp) * num_tiles;
            const uint32_t in_hdr = sm_sp_ovf_peel_hdr(r);
            const VkDeviceSize in_hdr_off = (VkDeviceSize)in_hdr * 4u;
            const bool is_last = (r == n_ovf);
            uint32_t cf2 = ovf_base_f2 | SM_FINE_F2_SP_CONT_ROUND |
                           (is_last ? (0x00800000u | sm_sp_ovf_sel_bits(r)) : (0x00040000u | sm_sp_ovf_sel_bits(r + 1u)));
            const uint32_t c_stn_fl = (is_blend_peel && (B0.stn_flags & 1u) != 0u) ? 1u : 0u;
            static const bool kNoHopperOvfDirectN = (sm_config().no_hopper_ovf_direct);
            bool n_ovf_hopper_ok = false;
            if (!kNoHopperOvfDirectN && !is_blend_peel && pers_fine && r <= 8u) {
                const uint32_t ovf_ws_f2 = sm_fine_ws_flags2(true, SM_DC_WS_PEEL_FINE + (r - 1u), SM_DC_WS_BASE);
                const uint32_t ovf_wgs = std::min<uint32_t>(max_pers_wgs, std::max<uint32_t>(1u, num_tiles));
                n_ovf_hopper_ok = sm_hopper_try_fine_sp(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, n_dep_bda, S.active_tiles_bda, n_hiz_bda, S.ind_disp_bda,
                    B0.W, B0.H, B0.tx, B0.ty, n_max_tpt,
                    B0.fine_rflags & ~SM_RFLAG_DIRECT_2D, cf2 | ovf_ws_f2, B0.min_db, B0.max_db, cap_tiles, ovf_wgs,
                    in_base, in_hdr);
            }
            if (!n_ovf_hopper_ok) {
                SmFinePC cfpc = { B0.W, B0.H, B0.tx, n_max_tpt, B0.fine_rflags & ~SM_RFLAG_DIRECT_2D, B0.ty,
                                  ovf_pm, in_base, B0.min_db, B0.max_db, cf2, cap_tiles,
                                  is_blend_peel ? B0.stn_front_cfg : 0u,
                                  is_blend_peel ? B0.stn_back_cfg  : 0u,
                                  is_blend_peel ? B0.stn_refs      : 0u,
                                  c_stn_fl };
                dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B0.fine_ds, 0, nullptr);
                dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cfpc), &cfpc);
                dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, in_hdr_off);
            }
            emit_bin_to_indirect_barrier(scb);

            for (uint32_t L = 0u; L < n_ovf_lay; ++L) {
                const uint32_t ovf_mhdr_base = SM_DC_NANITE_OVF_BASE + (r - 1u) * SM_DC_NANITE_OVF_RSTRIDE +
                                               (per_layer_nanite ? (L * SM_DC_NANITE_LAY_STRIDE) : 0u);
                VkPipeline last_fpipe = VK_NULL_HANDLE;
                VkPipelineLayout last_fpl = VK_NULL_HANDLE;
                VkDescriptorSet last_fsets[8] = {VK_NULL_HANDLE};
                uint32_t last_bl = 0xFFFFFFFFu;
                for (uint32_t oi = 0; oi < M; ++oi) {
                    uint32_t m = disp_ord[oi];
                    auto& Bm = *mats[m];
                    auto* fp = Bm.fs_owner_pipe;
                    VkPipelineLayout fpl = fp->fs_canon_layout ? fp->fs_canon_layout : fp->layout->sm_fs_layout;
                    bool lc = (fpl != last_fpl);
                    if (lc) { last_fpl = fpl; for (int s = 0; s < 8; ++s) last_fsets[s] = VK_NULL_HANDLE; last_bl = 0xFFFFFFFFu; }
                    if (fp->fs_comp_pipe != last_fpipe) {
                        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fp->fs_comp_pipe);
                        last_fpipe = fp->fs_comp_pipe;
                    }
                    uint32_t non_bl = fp->fs_used_set_mask & ~fp->fs_bindless_set_mask;
                    for (uint32_t s = 0; s < fp->layout->sm_set_index && s < 8u; ++s) {
                        if ((Bm.fs_app_set_mask & (1u << s)) && (non_bl & (1u << s))) {
                            if (lc || Bm.fs_app_sets[s] != last_fsets[s] || Bm.fs_app_dyn_cnt[s] > 0) {
                                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                              s, 1, &Bm.fs_app_sets[s], Bm.fs_app_dyn_cnt[s],
                                                              Bm.fs_app_dyn_cnt[s] ? Bm.fs_app_dyn_off[s] : nullptr);
                                last_fsets[s] = Bm.fs_app_sets[s];
                            }
                        }
                    }
                    uint32_t fs_dyn_off = lay_slots[L][m] * (uint32_t)sizeof(SmFsParamsUBO);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                  fp->layout->sm_set_index, 1, &Bm.fs_ds, 1, &fs_dyn_off);
                    if (fp->fs_bindless_ok && dev->rast.bindless_ds) {
                        uint32_t bl_idx = fp->layout->sm_set_index + 1u;
                        if (lc || last_bl != bl_idx) {
                            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                          bl_idx, 1, &dev->rast.bindless_ds, 0, nullptr);
                            last_bl = bl_idx;
                        }
                    }
                    if (!fp->fs_batched_push_ok && Bm.fs_push_size > 0 && !fp->layout->push_ranges.empty()) {
                        for (const auto& pr : fp->layout->push_ranges) {
                            if (pr.offset < Bm.fs_push_size) {
                                uint32_t sz = std::min(pr.size, Bm.fs_push_size - pr.offset);
                                if (sz > 0)
                                    dev->fn.CmdPushConstants(scb->real_cb, fpl, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, Bm.fs_push_data + pr.offset);
                            }
                        }
                    }
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(ovf_mhdr_base + m * 4u) * 4u);
                }
                emit_pure_compute_barrier(scb);
            }
        }
        // Cleanup tile_counts + all kDP vis_px slices on ONLY overflow tiles (disp_cmds[4216], 0 WGs when no overflow!)
        SmFinePC clpc = { B0.W, B0.H, B0.tx, n_max_tpt, B0.fine_rflags, B0.ty,
                          3u, nanite_clean_base, B0.min_db, B0.max_db, sm_fine_sp_k_bits(kDP), cap_tiles };
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pipe);
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &B0.fine_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(clpc), &clpc);
        dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)(SM_DC_PEEL_HDR_BASE + 16u) * 4u);
        emit_pure_compute_barrier(scb);
    }
    } // end N.FS scope

    // PASS 5: ONE Hi-Z Refresh + Inline Multi-Layer VisBuf Clear (zeros all kDP vis_px slices on active tiles cleanly!)
    bool do_hiz = (B0.eff_dwrite && B0.can_use_hiz);
    struct { uint32_t w, h, tx, d2d, ty, ws_cursor; } hpc = {
        B0.W, B0.H, B0.tx, 2u | (do_hiz ? 0u : 4u) | ((kDP & 15u) << 3u), B0.ty, pers_dh ? SM_DC_WS_HIZ : 0u
    };
    {
        SmXrayGpuScope _xg_hz(sub_cb, 7, "  -> N.HiZ(do=%d kDP=%u)", (int)do_hiz, kDP);
        uint32_t n_tile_wgs = std::min<uint32_t>(max_pers_wgs, std::max<uint32_t>(1u, num_tiles));
        if (!sm_hopper_try_hiz_update(scb, S.active_tiles_bda, n_dep_bda, n_hiz_bda,
                                      S.ind_disp_bda, S.vis_bda,
                                      hpc.w, hpc.h, hpc.tx, hpc.ty, hpc.d2d, hpc.ws_cursor, n_tile_wgs)) {
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.hiz_update_pipe);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.hiz_update_pl, 0, 1, &B0.hiz_ds, 0, nullptr);
            dev->fn.CmdPushConstants(scb->real_cb, dev->rast.hiz_update_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hpc), &hpc);
            dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_dh ? pers_tile_ind_off : 32u);
        }
    }
    if (do_hiz && B0.dep_img) B0.dep_img->hiz_has_occluders = true;

    sm_cb_mark_comp(scb);
    scb->comp_state_dirty = true;
    for (auto* bp : mats) {
        bp->active = false;
        bp->draws.clear();
        bp->accum_verts = 0;
        bp->accum_tris = 0;
    }
}

void sm_flush_light_batch(SmCommandBuffer* scb) {
    auto& L = scb->light_batch;
    if (!L.active || (L.pairs.empty() && !L.has_pending_mark)) {
        L.active = false;
        L.has_pending_mark = false;
        L.fs_mats.clear();
        L.pairs.clear();
        L.accum_verts = 0;
        L.accum_tris = 0;
        return;
    }
    if (!scb->wave_rt_jobs.empty()) {
        if (sm_wave_diag_enabled() && g_wave_diag_cnt.fetch_add(1, std::memory_order_relaxed) < 200u)
            fprintf(stderr, "[WaveDiag] FLUSH_DEF_LIGHT cb=%p jobs=%zu N=%zu\n", (void*)scb, scb->wave_rt_jobs.size(), L.pairs.size());
        sm_wave_flush_all(scb, 1u);
    }
    auto* dev = scb->dev;
    auto& S = dev->rast.slot(L.slot_id);
    const uint32_t N_pairs = (uint32_t)L.pairs.size();
    const bool has_um = L.has_pending_mark;
    const uint32_t N_total = N_pairs + (has_um ? 1u : 0u);
    const uint32_t K = N_total + N_pairs;
    const uint32_t M_light = (uint32_t)L.fs_mats.size();

    std::vector<const SmBatchedDraw*> draws;
    draws.reserve(K);
    for (uint32_t p = 0; p < N_pairs; ++p) draws.push_back(&L.pairs[p].mark);
    if (has_um) draws.push_back(&L.pending_mark);
    for (uint32_t p = 0; p < N_pairs; ++p) draws.push_back(&L.pairs[p].shade);

    const uint32_t common_stride = (N_pairs > 0u) ? std::max(L.mark_vert_stride, L.shade_vert_stride) : L.mark_vert_stride;
    const uint32_t cap_tiles = S.tiles_x * S.tiles_y;
    const uint32_t num_tiles = L.tx * L.ty;
    const uint32_t max_pers_wgs = sm_get_persistent_wgs(dev);
    const uint64_t vis_cap_px = S.vis_cap_px ? S.vis_cap_px : ((uint64_t)S.cur_w * (uint64_t)S.cur_h);
    const uint32_t K_MAX = std::max<uint32_t>(1u, std::min<uint32_t>(63u, (uint32_t)(vis_cap_px / std::max<uint64_t>(1ULL, (uint64_t)L.W * (uint64_t)L.H))));

    uint32_t bp_base   = sm_alloc_ring_range(dev->rast.batch_meta_cursor, K, SmRasterEngine::MAX_DRAWS_IN_FLIGHT);
    uint32_t meta_base = sm_alloc_ring_range(dev->rast.mega_meta_cursor,  K, SmRasterEngine::MAX_DRAWS_IN_FLIGHT);

    uint32_t cv_cur = 0u, ts_cur = 0u;
    for (uint32_t i = 0; i < K; ++i) {
        const auto& d = *draws[i];
        const auto* vp = d.vs_owner_pipe;
        if (d.push_size > 0 && vp && (vp->vs_batched_push_ok || vp->fs_batched_push_ok)) {
            if (const uint8_t* pd = sm_bd_push_ptr(scb, d))
                memcpy((uint8_t*)dev->rast.batch_push_ptr + (size_t)(bp_base + i) * 128u, pd, std::min(d.push_size, 128u));
        }
        if (vp && vp->fs_batched_dyn_ubo_ok) {
            dev->rast.batch_dyn_off_ptr[bp_base + i] = d.fs_dyn_ubo_byte_off;
        }
        if (const SmBindlessMatEntry* mp = sm_bd_mat_ptr(scb, d)) {
            if (vp && vp->vs_bindless_ok)
                memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), mp, sizeof(SmBindlessMatEntry));
            else if (vp && vp->fs_bindless_ok)
                memcpy(dev->rast.bindless_mat_ptr + (bp_base + i), mp, offsetof(SmBindlessMatEntry, vs_ubo_lo));
        }
        auto* vup = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO));
        vup->vert_stride_vec4 = common_stride;
        vup->clip_vert_base   = cv_cur;
        vup->vs_pad[1]        = bp_base + i;

        SmMegaDrawMeta mm{};
        mm.ind_w_off       = 0xFFFFFFFFu;
        mm.count_w_off     = 0xFFFFFFFFu;
        mm.draw_idx        = d.draw_idx;
        mm.vs_ubo_slot     = d.vs_slot;
        mm.indexed         = d.indexed;
        uint32_t mat_tag   = (i >= N_total && M_light >= 2u) ? ((uint32_t)(L.pairs[i - N_total].mat_id & 0x7Fu) << 16u) : 0u;
        mm.topo_code       = (d.topo_code & 0xFFFFu) | mat_tag;
        mm.bin_rflags      = d.bin_rflags & ~(8192u | 32768u); // no Pre-Bin Hi-Z, no direct_2d
        mm.bin_rflags2     = d.bin_rflags2 | 4u;               // always disable CuRast bypass
        mm.vp_x            = d.vp.x;       mm.vp_y     = d.vp.y;
        mm.vp_w            = d.vp.width;   mm.vp_h     = d.vp.height;
        mm.vp_min_d        = d.vp.minDepth; mm.vp_max_d = d.vp.maxDepth;
        mm.sc_x0           = d.sc_x0;      mm.sc_y0    = d.sc_y0;
        mm.sc_x1           = d.sc_x1;      mm.sc_y1    = d.sc_y1;
        mm.dbias_const     = d.dbias_const; mm.dbias_slope = d.dbias_slope; mm.dbias_clamp = d.dbias_clamp;
        mm.min_db          = d.min_db;     mm.max_db   = d.max_db;
        mm.total_verts     = d.total_verts;
        mm.total_tris      = d.total_tris;
        mm.tris_per_inst   = std::max(d.tris_per_inst, 1u);
        mm.verts_per_inst  = std::max(d.verts_per_inst, 1u);
        mm.clip_vert_base  = cv_cur;
        mm.tri_setup_base  = ts_cur;
        mm.tri_prefix_end  = ts_cur + d.total_tris;
        mm.vert_prefix_end = cv_cur + d.total_verts;
        mm.mat_meta_slot   = bp_base + i;
        memcpy(dev->rast.mega_meta_ptr + (meta_base + i), &mm, sizeof(SmMegaDrawMeta));
        cv_cur += d.total_verts;
        ts_cur += d.total_tris;
    }

    auto same_vs_run = [&](const SmBatchedDraw& a, const SmBatchedDraw& b) -> bool { return sm_vs_run_same(a, b, scb->batch_push_pool.empty() ? nullptr : scb->batch_push_pool.data()); };
    struct SmVsRun { uint32_t r0, len, verts, ws_vs_idx; };
    std::vector<SmVsRun> vs_runs;
    vs_runs.reserve(8);
    uint32_t num_ws_vs_runs = 0u;
    for (uint32_t i = 0; i < K; ) {
        uint32_t j = i + 1u;
        uint32_t rv = draws[i]->total_verts;
        while (j < K && same_vs_run(*draws[i], *draws[j])) { rv += draws[j]->total_verts; ++j; }
        uint32_t len = j - i;
        uint32_t ws_idx = (len >= 2u && num_ws_vs_runs < SM_DC_WS_MEGA_VS_MAX) ? num_ws_vs_runs++ : 0xFFFFFFFFu;
        vs_runs.push_back({i, len, rv, ws_idx});
        i = j;
    }

    emit_compute_ready_barrier(scb);
    SM_GRAPH("FLUSH_LIGHT(cb=%p slot=%u N=%u M=%u um=%d %ux%u dep=%p)",
             (void*)scb, L.slot_id, N_pairs, M_light, (int)has_um, L.W, L.H, (void*)L.dep_img);
    SmXrayGpuScope _xg_dl(scb, 0, "DeferredLightBatch(N=%u M=%u um=%d K=%u vsr=%zu tris=%u %ux%u)",
                          N_pairs, M_light, (int)has_um, K, vs_runs.size(), ts_cur, L.W, L.H);

    static const bool kXraySubDL = (sm_config().xray_sub);
    SmCommandBuffer* sub_cb_dl = kXraySubDL ? scb : nullptr;
    // PASS 0: Single-CTA Reset + Prefix Sum (mode_flags = 2u -> reset peel headers + WS cursors + VS cursors;
    //         when M_light >= 2, nanite_topo_packed = M_light populates d2m table at ind_disp_buf[5632..]!)
    {
        SmXrayGpuScope _xg_dl_fip(sub_cb_dl, 7, "  -> L.FusedIP(K=%u M=%u)", K, M_light);
        uint32_t dl_nanite_pk = (M_light >= 2u) ? (M_light & 0xFFu) : 0u;
        bool fip_ok = sm_hopper_try_fused_indprep_idxscan(
            scb, meta_base, K, L.extra_v_base, L.extra_t_base, cap_tiles, num_ws_vs_runs, dl_nanite_pk, 2u, L.slot_id);
        (void)fip_ok;
    }
    emit_bin_to_indirect_barrier(scb);

    // PASS 1: Persistent Mega-VS (typically 2 dispatches total: 1 for all Mark A_p, 1 for all Shade B_p!)
    {
        SmXrayGpuScope _xg_dl_vs(sub_cb_dl, 7, "  -> L.VS(vsr=%zu)", vs_runs.size());
        VkPipeline last_vp = VK_NULL_HANDLE;
        VkPipelineLayout last_vpl = VK_NULL_HANDLE;
        VkDescriptorSet last_sets[8] = {VK_NULL_HANDLE};
        auto bind_vs_draw_state = [&](const SmBatchedDraw& d) {
            if (d.vs_pipe != last_vp) { dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_pipe); last_vp = d.vs_pipe; }
            bool lc = (d.vs_layout != last_vpl);
            if (lc) {
                last_vpl = d.vs_layout;
                for (int s = 0; s < 8; ++s) last_sets[s] = VK_NULL_HANDLE;
                if (d.vs_owner_pipe && d.vs_owner_pipe->vs_uses_bindless_heap && dev->rast.bindless_ds && d.sm_set_index < 15u) {
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                                  d.sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
                }
            }
            uint32_t vs_umask = d.vs_owner_pipe ? d.vs_owner_pipe->vs_used_set_mask : 0xFFFFFFFFu;
            for (uint32_t s = 0; s < d.sm_set_index && s < 8u; ++s) {
                if ((d.app_set_mask & (1u << s)) && (vs_umask & (1u << s))) {
                    if (lc || d.app_sets[s] != last_sets[s] || d.app_dyn_cnt[s] > 0) {
                        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                                      s, 1, &d.app_sets[s], d.app_dyn_cnt[s],
                                                      d.app_dyn_cnt[s] ? d.app_dyn_off[s] : nullptr);
                        last_sets[s] = d.app_sets[s];
                    }
                }
            }
            bool vs_upush = (!d.vs_owner_pipe || d.vs_owner_pipe->vs_uses_push_constants);
            bool vs_bpush = (d.vs_owner_pipe && d.vs_owner_pipe->vs_batched_push_ok);
            if (vs_upush && !vs_bpush && d.push_size > 0 && d.vs_pl && !d.vs_pl->push_ranges.empty()) {
                if (const uint8_t* pd = sm_bd_push_ptr(scb, d)) {
                    for (const auto& pr : d.vs_pl->push_ranges) {
                        if (pr.offset < d.push_size) {
                            uint32_t sz = std::min(pr.size, d.push_size - pr.offset);
                            if (sz > 0) dev->fn.CmdPushConstants(scb->real_cb, d.vs_layout, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, pd + pr.offset);
                        }
                    }
                }
            }
        };
        for (const auto& run : vs_runs) {
            const auto& d0 = *draws[run.r0];
            bind_vs_draw_state(d0);
            if (run.ws_vs_idx != 0xFFFFFFFFu) {
                uint32_t ctrl_slot = dev->rast.draw_cursor.fetch_add(1, std::memory_order_relaxed) % SmRasterEngine::MAX_DRAWS_IN_FLIGHT;
                auto* ctrl_ubo = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + ctrl_slot * sizeof(SmVsParamsUBO));
                SmVsParamsUBO tmp{};
                tmp.vs_pad[0] = (run.len & 0xFFFFu) | (run.ws_vs_idx << 16u);
                tmp.vs_pad[1] = meta_base + run.r0;
                memcpy(ctrl_ubo, &tmp, offsetof(SmVsParamsUBO, vs_dyn_ubo_off) + sizeof(tmp.vs_dyn_ubo_off));
                uint32_t vs_dyn_off = ctrl_slot * (uint32_t)sizeof(SmVsParamsUBO);
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d0.vs_layout,
                                              d0.sm_set_index, 1, &d0.vs_ds, 1, &vs_dyn_off);
                uint32_t vs_wgs = std::min<uint32_t>(max_pers_wgs * 2u, std::max<uint32_t>(1u, (run.verts + 127u) / 128u));
                dev->fn.CmdDispatch(scb->real_cb, vs_wgs, 1, 1);
            } else {
                for (uint32_t i = run.r0; i < run.r0 + run.len; ++i) {
                    const auto& d = *draws[i];
                    if (i > run.r0) bind_vs_draw_state(d);
                    uint32_t vs_dyn_off = d.vs_slot * (uint32_t)sizeof(SmVsParamsUBO);
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, d.vs_layout,
                                                  d.sm_set_index, 1, &d.vs_ds, 1, &vs_dyn_off);
                    dev->fn.CmdDispatch(scb->real_cb, std::max<uint32_t>(1u, (d.total_verts + 127u) / 128u), 1, 1);
                }
            }
        }
    }
    emit_pure_compute_barrier(scb);

    // PASS 2: Hopper Native DPX Mega-Bin (per-draw state from mega_meta, CuRast & Pre-Bin Hi-Z disabled!)
    const auto& d0 = *draws[0];
    const uint64_t dep_bda = (L.dep_img && L.dep_img->attach_bda) ? L.dep_img->attach_bda : dev->rast.dummy_buf_bda;
    const uint32_t b_fl  = d0.bin_rflags & ~(8192u | 32768u);
    const bool use_l_small_chunk1  = (ts_cur <= 384u);
    const bool use_l_small_chunk8  = (!use_l_small_chunk1 && ts_cur <= 4096u);
    const bool use_l_small_chunk16 = (!use_l_small_chunk1 && !use_l_small_chunk8 && ts_cur <= 16384u);
    const uint32_t b_fl2 = 32768u | 4u | (use_l_small_chunk1 ? 0x48000000u :
                                         (use_l_small_chunk8 ? 0x40000000u :
                                         (use_l_small_chunk16 ? 0x08000000u : 0u)));
    const uint32_t hbin_ctas = std::min<uint32_t>(
        std::max(1u, dev->hopper.sm_count * 5u),
        std::max<uint32_t>(1u, use_l_small_chunk1 ? ts_cur :
                               (use_l_small_chunk8 ? ((ts_cur + 7u) / 8u) :
                               (use_l_small_chunk16 ? ((ts_cur + 15u) / 16u) : ((ts_cur + 127u) / 128u)))));
    const uint32_t l_max_tpt = sm_slot_max_tris_per_tile(S, L.tx, L.ty);
    {
        SmXrayGpuScope _xg_dl_bin(sub_cb_dl, 7, "  -> L.Bin(tris=%u)", ts_cur);
        sm_hopper_try_dpx_bin(
            scb, S.clip_vert_bda, S.tri_setup_bda, S.tile_count_bda,
            S.tile_bins_bda, S.vis_bda, dep_bda, S.active_tiles_bda,
            S.ind_disp_bda, dev->rast.dummy_buf_bda, dev->rast.mega_meta_bda, 0ULL,
            0u, common_stride, L.W, L.H, L.tx, L.ty, l_max_tpt,
            b_fl, b_fl2, d0.vp.x, d0.vp.y, d0.vp.width, d0.vp.height, d0.vp.minDepth, d0.vp.maxDepth,
            d0.sc_x0, d0.sc_y0, d0.sc_x1, d0.sc_y1, 1u, 1u, L.extra_v_base, L.extra_t_base,
            d0.dbias_const, d0.dbias_slope, d0.dbias_clamp, d0.min_db, d0.max_db,
            meta_base, K, cap_tiles, hbin_ctas);
    }
    emit_pure_compute_barrier(scb);

    // PASS 3: Hopper Coalesced Deferred-Light In-Register Stencil + Multi-Layer VisBuf Fine
    const uint32_t dop_packed = (L.mark_dop & 7u) | ((L.shade_dop & 7u) << 4u) |
                                (L.mark_dtest ? 256u : 0u) | (L.shade_dtest ? 512u : 0u) |
                                (L.mark_comm_mode ? 2048u : 0u);
    const uint32_t fine_wgs = std::min<uint32_t>(max_pers_wgs, std::max<uint32_t>(1u, num_tiles));
    {
        SmXrayGpuScope _xg_dl_fn(sub_cb_dl, 7, "  -> L.Fine(N=%u)", N_pairs);
        sm_hopper_try_deferred_light_fine(
            scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
            S.vis_bda, dep_bda, L.dep_img->stencil_bda,
            S.active_tiles_bda, S.ind_disp_bda,
            L.W, L.H, L.tx, L.ty, l_max_tpt, cap_tiles,
            N_total, K_MAX, dop_packed,
            L.mark_stn_front_cfg, L.mark_stn_back_cfg, L.mark_stn_refs,
            L.shade_stn_front_cfg, L.shade_stn_back_cfg, L.shade_stn_refs,
            L.shade_dtest_mask,
            fine_wgs);
    }

    // PASS 4: Persistent Multi-Layer sp_bpeel Shade Dispatch(es) (only if N_pairs > 0!)
    //   v2.0 Strike 5.8: When M_light >= 2, pairs have monotonically non-decreasing mat_id (0..M_light-1).
    //   Iterating in REVERSE order (mi = M_light-1 .. 0) ensures every mat_id forms a contiguous suffix of
    //   each pixel's vis_buf stack, so clearing matching layers truncates cleanly with ZERO holes and 100% clean vis_buf!
    if (N_pairs > 0u && M_light > 0u) {
        emit_pure_compute_barrier(scb);
        SmXrayGpuScope _xg_dl_fs(sub_cb_dl, 7, "  -> L.FS(N=%u M=%u)", N_pairs, M_light);
        const uint32_t fs_wgs = std::min<uint32_t>(max_pers_wgs, std::max<uint32_t>(1u, num_tiles));
        for (int mi = (int)M_light - 1; mi >= 0; --mi) {
            const auto& fm = L.fs_mats[(size_t)mi];
            if (!fm.fs_owner_pipe || !fm.fs_owner_pipe->fs_comp_pipe) continue;
            auto* fp = const_cast<SmPipeline*>(fm.fs_owner_pipe);
            SmFsParamsUBO fu = fm.fs_ubo_cpu;
            fu.vert_stride_vec4 = common_stride;
            fu.depth_write      = 0u;
            fu.stencil_enable   = 0u; // already evaluated per-pair in hopper_deferred_light_fine!
            fu.direct_2d        = 0u;
            fu.batch_push_base  = bp_base;
            fu.peel_in_base     = num_tiles;
            fu.peel_out_base    = 0u;
            fu.peel_out_hdr     = 0u;
            if (M_light == 1u) {
                fu.ws_cursor_idx = SM_DC_WS_FS_0 | (SM_DC_PEEL_HDR_BASE << 16u);
                fu.mat_filter_id = 0u;
            } else {
                // SM_DC_WS_PEEL_FINE (4232) + 0..7 are all zeroed by FusedIP P0_WS and unused by DeferredLight!
                fu.ws_cursor_idx = (SM_DC_WS_PEEL_FINE + (uint32_t)mi) | (SM_DC_PEEL_HDR_BASE << 16u);
                fu.mat_filter_id = 0x80000000u | ((uint32_t)mi & 0x7Fu);
            }
            uint32_t ec = fm.fs_ubo_cpu.extra_cfg & ~((7u << 12u) | (7u << 20u) | 32u | 512u | 2048u);
            fu.extra_cfg = ec | 32768u | ((K_MAX & 7u) << 12u) | (((K_MAX >> 3u) & 7u) << 20u);
            memcpy((uint8_t*)dev->rast.fs_ubo_ptr + fm.fs_slot * sizeof(SmFsParamsUBO), &fu, sizeof(SmFsParamsUBO));

            VkPipeline fs_exec_pipe = sm_get_fs_mode_pipe(dev, fp, 1u);
            VkPipelineLayout fpl = fm.fs_layout;
            dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fs_exec_pipe);
            uint32_t non_bl = fp->fs_used_set_mask & ~fp->fs_bindless_set_mask;
            for (uint32_t s = 0; s < fm.fs_sm_set_index && s < 8u; ++s) {
                if ((fm.fs_app_set_mask & (1u << s)) && (non_bl & (1u << s))) {
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                                  s, 1, &fm.fs_app_sets[s], fm.fs_app_dyn_cnt[s],
                                                  fm.fs_app_dyn_cnt[s] ? fm.fs_app_dyn_off[s] : nullptr);
                }
            }
            uint32_t fs_dyn_off = fm.fs_slot * (uint32_t)sizeof(SmFsParamsUBO);
            dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                          fm.fs_sm_set_index, 1, &fm.fs_ds, 1, &fs_dyn_off);
            if (fp->fs_bindless_ok && dev->rast.bindless_ds) {
                dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, fpl,
                                              fm.fs_sm_set_index + 1u, 1, &dev->rast.bindless_ds, 0, nullptr);
            }
            if (fp->fs_uses_push_constants && !fp->fs_batched_push_ok && fm.fs_push_size > 0 && !fp->layout->push_ranges.empty()) {
                for (const auto& pr : fp->layout->push_ranges) {
                    if (pr.offset < fm.fs_push_size) {
                        uint32_t sz = std::min(pr.size, fm.fs_push_size - pr.offset);
                        if (sz > 0) dev->fn.CmdPushConstants(scb->real_cb, fpl, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, fm.fs_push_data + pr.offset);
                    }
                }
            }
            dev->fn.CmdDispatch(scb->real_cb, fs_wgs, 1, 1);
            if (mi > 0) emit_pure_compute_barrier(scb);
        }
    }

    sm_cb_mark_comp(scb);
    scb->comp_state_dirty = true;
    L.active = false;
    L.has_pending_mark = false;
    L.shade_dtest = false;
    L.shade_dtest_mask = 0ULL;
    L.fs_mats.clear();
    L.pairs.clear();
    L.accum_verts = 0;
    L.accum_tris = 0;
    L.accum_hits = 0;
}

static void sm_mark_deferred_rp_pending_syncs(SmCommandBuffer* scb) {
    if (!scb->deferred_rp_has_opt_sync) return;
    scb->deferred_rp_has_opt_sync = false;
    for (uint32_t i = 0; i < scb->deferred_rp_col_cnt && i < SM_MAX_MRT; ++i) {
        SmImage* col = scb->deferred_rp_cols[i];
        if (scb->deferred_rp_col_sync[i] && col && !col->linear_aliased && !col->is_swapchain && col->real_img && col->attach_buf) {
            sm_mark_pending_sync(scb, col, true, false, scb->deferred_rp_col_mips[i], scb->deferred_rp_col_lays[i],
                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, true);
        }
        scb->deferred_rp_col_sync[i] = false;
        scb->deferred_rp_col_wrote[i] = false;
    }
    if (scb->deferred_rp_dep_sync && scb->deferred_rp_dep && !scb->deferred_rp_dep->linear_aliased &&
        scb->deferred_rp_dep->real_img && scb->deferred_rp_dep->attach_buf) {
        sm_mark_pending_sync(scb, scb->deferred_rp_dep, true, false, scb->deferred_rp_dep_mip, scb->deferred_rp_dep_lay,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, true);
    }
    scb->deferred_rp_dep_sync = false;
    scb->deferred_rp_dep_wrote = false;
}
void sm_flush_draw_batch(SmCommandBuffer* scb, bool rotate_slot) {
    scb->fast_ind.valid = false;
    if (!scb->light_batch.active && !scb->batch.active && !scb->occ_batch.active && scb->rp_buckets.empty() && scb->blend_mats.empty() && !scb->rp_buckets_deferred) {
        sm_mark_deferred_rp_pending_syncs(scb);
        return;
    }
    SmCpuScope _cs_fl(g_sm_cpu_prof.flush_ns, &g_sm_cpu_prof.flush_n);
    if (scb->rp_buckets_deferred) {
        if (g_sm_prof_en) g_sm_prof.wave_xrp_other.fetch_add(1, std::memory_order_relaxed);
        scb->rp_buckets_deferred = false;
    }
    bool did_flush = false;
    if (scb->light_batch.active) {
        sm_flush_light_batch(scb);
        did_flush = true;
    }
    if (scb->occ_batch.active && !scb->occ_batch.draws.empty()) {
        sm_flush_one_batch(scb, scb->occ_batch);
        did_flush = true;
    } else if (scb->occ_batch.active) {
        scb->occ_batch.active = false;
        scb->occ_batch.is_occ_direct = false;
        scb->occ_batch.occ_qp = nullptr;
        scb->occ_batch.draws.clear();
    }
    if (scb->batch.active && !scb->batch.draws.empty()) {
        sm_flush_one_batch(scb, scb->batch);
        did_flush = true;
    } else {
        scb->batch.active = false;
        scb->batch.draws.clear();
    }
    if (!scb->rp_buckets.empty()) {
        did_flush = true;
        static const bool kEnableNanite = (!sm_config().no_nanite_fs);
        static const bool kEnableNaniteDiscard = (!sm_config().no_nanite_discard);
        constexpr uint32_t kFineMask = SM_RFLAG_FINE_KEY_MASK;
        const uint32_t pmask = sm_get_pers_mask(scb->dev);
        const bool pers_mega = (pmask & 0x01u) != 0u;
        const bool wave_on = sm_wave_cwd_enabled(scb->dev, scb);

        struct SmRpGroup {
            bool is_nanite = false;
            SmDrawBatch* single = nullptr;
            std::vector<SmDrawBatch*> mats;
            uint32_t slot_id = 0u;
        };
        std::vector<SmRpGroup> groups;
        groups.reserve(8);
        std::vector<uint8_t> claimed(scb->rp_buckets.size(), 0u);

        // 1) Opaque geometry FIRST: coalesce depth-only opaque buckets & Nanite Multi-FS color buckets!
        if (kEnableNanite && pers_mega && scb->rp_buckets.size() >= 2u) {
            // Exact lossless stencil-write-only check for Opaque Nanite Multi-FS coalescing:
            //   mode 0: no stencil test/write (or compareOp==ALWAYS + all ops KEEP / writeMask==0)
            //   mode 1: compareOp==ALWAYS, failOp==KEEP, depthFailOp==KEEP on both faces (Fine never tests/mutates stencil;
            //           ONLY the winning frontmost triangle executes FS with its own per-material stencil cfg/ref!)
            //   mode -1: actual stencil test / RMW op / depthFailOp!=KEEP -> never coalesce into Opaque Nanite.
            auto stn_opaque_nanite_info = [](const SmDrawBatch& b, uint32_t& out_wm, bool& out_uncond_ow) -> int {
                out_wm = 0u; out_uncond_ow = false;
                if (!b.eff_stest) return 0;
                auto chk_face = [](uint32_t cfg, uint32_t& wm, bool& ow, bool& noop) -> bool {
                    uint32_t cmp   = cfg & 7u;
                    uint32_t sfail = (cfg >> 3u) & 7u;
                    uint32_t pass  = (cfg >> 6u) & 7u;
                    uint32_t dfail = (cfg >> 9u) & 7u;
                    wm = (cfg >> 24u) & 0xFFu;
                    if (cmp != (uint32_t)VK_COMPARE_OP_ALWAYS ||
                        sfail != (uint32_t)VK_STENCIL_OP_KEEP ||
                        dfail != (uint32_t)VK_STENCIL_OP_KEEP) return false;
                    noop = (wm == 0u || pass == (uint32_t)VK_STENCIL_OP_KEEP);
                    ow   = noop || (pass == (uint32_t)VK_STENCIL_OP_REPLACE || pass == (uint32_t)VK_STENCIL_OP_ZERO);
                    return true;
                };
                uint32_t fwm = 0u, bwm = 0u;
                bool fow = false, bow = false, fnoop = false, bnoop = false;
                if (!chk_face(b.stn_front_cfg, fwm, fow, fnoop) || !chk_face(b.stn_back_cfg, bwm, bow, bnoop)) return -1;
                if (fnoop && bnoop) return 0;
                out_wm = fwm;
                out_uncond_ow = fow && bow && (fwm == bwm) && !fnoop && !bnoop;
                return 1;
            };
            std::vector<SmDrawBatch*> grp;
            grp.reserve(SM_NANITE_MAX_MATS);
            for (size_t i = 0; i < scb->rp_buckets.size(); ++i) {
                if (claimed[i]) continue;
                auto& bi = scb->rp_buckets[i];
                if (!bi.active || bi.fs_has_discard || bi.is_blend_peel || bi.is_mdi_gpu_compact || bi.draws.empty()) continue;
                if (!bi.fs_owner_pipe || !bi.fs_owner_pipe->fs_comp_pipe) {
                    uint32_t sum_k = (uint32_t)bi.draws.size();
                    uint32_t sum_v = bi.accum_verts, sum_t = bi.accum_tris;
                    bool any_ind = bi.is_indirect;
                    uint32_t common_stride = bi.vert_stride_vec4;
                    std::vector<size_t> dgrp_idx;
                    dgrp_idx.push_back(i);
                    for (size_t j = i + 1; j < scb->rp_buckets.size(); ++j) {
                        if (claimed[j]) continue;
                        auto& bj = scb->rp_buckets[j];
                        if (!bj.active || bj.fs_has_discard || bj.is_blend_peel || bj.is_mdi_gpu_compact || bj.draws.empty()) continue;
                        if (bj.fs_owner_pipe && bj.fs_owner_pipe->fs_comp_pipe) continue;
                        if (bj.slot_id != bi.slot_id ||
                            bj.W != bi.W || bj.H != bi.H || bj.bin_ds != bi.bin_ds || bj.fine_ds != bi.fine_ds ||
                            bj.dep_ds != bi.dep_ds || bj.hiz_ds != bi.hiz_ds || bj.dep_img != bi.dep_img ||
                            (bj.fine_rflags & kFineMask) != (bi.fine_rflags & kFineMask) ||
                            bj.fine_rflags2 != bi.fine_rflags2 || bj.min_db != bi.min_db || bj.max_db != bi.max_db ||
                            bj.eff_dwrite != bi.eff_dwrite || bj.can_use_hiz != bi.can_use_hiz) continue;
                        if (sum_k + bj.draws.size() > SM_MEGA_MAX_DRAWS) continue;
                        bool next_ind = any_ind || bj.is_indirect;
                        if (!next_ind && (sum_v + bj.accum_verts > std::min(bi.extra_v_base, 2800000u) ||
                                          sum_t + bj.accum_tris  > std::min(bi.extra_t_base, 1200000u))) continue;
                        dgrp_idx.push_back(j);
                        sum_k += (uint32_t)bj.draws.size();
                        sum_v += bj.accum_verts; sum_t += bj.accum_tris;
                        any_ind = next_ind;
                        common_stride = std::max(common_stride, bj.vert_stride_vec4);
                    }
                    if (dgrp_idx.size() >= 2u) {
                        auto* dev = scb->dev;
                        if (bi.vert_stride_vec4 != common_stride) {
                            for (const auto& d : bi.draws)
                                reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO))->vert_stride_vec4 = common_stride;
                        }
                        uint32_t cv_cur = bi.accum_verts, ts_cur = bi.accum_tris;
                        bi.draws.reserve(sum_k);
                        for (size_t g = 1; g < dgrp_idx.size(); ++g) {
                            auto& bj = scb->rp_buckets[dgrp_idx[g]];
                            claimed[dgrp_idx[g]] = 1u;
                            for (auto& d : bj.draws) {
                                auto* vup = reinterpret_cast<SmVsParamsUBO*>((uint8_t*)dev->rast.vs_ubo_ptr + d.vs_slot * sizeof(SmVsParamsUBO));
                                if (bj.vert_stride_vec4 != common_stride) vup->vert_stride_vec4 = common_stride;
                                if (!any_ind) {
                                    if (cv_cur != d.clip_vert_base) vup->clip_vert_base = cv_cur;
                                    d.clip_vert_base = cv_cur;
                                    d.tri_setup_base = ts_cur;
                                    cv_cur += d.total_verts;
                                    ts_cur += d.total_tris;
                                }
                                bi.draws.push_back(std::move(d));
                            }
                            bj.active = false; bj.draws.clear(); bj.accum_verts = 0; bj.accum_tris = 0;
                        }
                        bi.vert_stride_vec4 = common_stride;
                        bi.is_indirect = any_ind;
                        bi.accum_verts = sum_v;
                        bi.accum_tris = sum_t;
                    }
                    claimed[i] = 1u;
                    groups.push_back({false, &bi, {}, bi.slot_id});
                    continue;
                }
                uint32_t i_stn_wm = 0u;
                bool i_stn_ow = false;
                const int i_stn_mode = stn_opaque_nanite_info(bi, i_stn_wm, i_stn_ow);
                if (!bi.hiz_ds || i_stn_mode < 0) {
                    claimed[i] = 1u;
                    groups.push_back({false, &bi, {}, bi.slot_id});
                    continue;
                }
                const auto& Si = scb->dev->rast.slot(bi.slot_id);
                const uint32_t num_tiles = bi.tx * bi.ty;
                const uint32_t max_mats = (num_tiles > 0u && Si.cap_active_tiles > num_tiles)
                                          ? std::min<uint32_t>(SM_NANITE_MAX_MATS, (Si.cap_active_tiles / num_tiles) - 1u) : 0u;
                if (max_mats < 2u) { claimed[i] = 1u; groups.push_back({false, &bi, {}, bi.slot_id}); continue; }
                grp.clear();
                grp.push_back(&bi);
                claimed[i] = 1u;
                uint32_t sum_k = (uint32_t)bi.draws.size();
                uint32_t sum_v = bi.accum_verts, sum_t = bi.accum_tris;
                bool any_ind = bi.is_indirect;
                for (size_t j = i + 1; j < scb->rp_buckets.size() && grp.size() < max_mats; ++j) {
                    if (claimed[j]) continue;
                    auto& bj = scb->rp_buckets[j];
                    if (!bj.active || bj.fs_has_discard || bj.is_blend_peel || bj.is_mdi_gpu_compact || bj.draws.empty()) continue;
                    if (!bj.fs_owner_pipe || !bj.fs_owner_pipe->fs_comp_pipe) continue;
                    uint32_t j_stn_wm = 0u;
                    bool j_stn_ow = false;
                    const int j_stn_mode = stn_opaque_nanite_info(bj, j_stn_wm, j_stn_ow);
                    const bool stn_compat = (j_stn_mode == i_stn_mode) &&
                        (i_stn_mode == 0 ||
                         (bj.stn_front_cfg == bi.stn_front_cfg && bj.stn_back_cfg == bi.stn_back_cfg && bj.stn_refs == bi.stn_refs) ||
                         (i_stn_ow && j_stn_ow && j_stn_wm == i_stn_wm));
                    if (bj.slot_id != bi.slot_id || !stn_compat ||
                        bj.W != bi.W || bj.H != bi.H || bj.bin_ds != bi.bin_ds || bj.fine_ds != bi.fine_ds ||
                        bj.hiz_ds != bi.hiz_ds || bj.dep_img != bi.dep_img ||
                        (bj.fine_rflags & kFineMask) != (bi.fine_rflags & kFineMask) ||
                        bj.fine_rflags2 != bi.fine_rflags2 || bj.min_db != bi.min_db || bj.max_db != bi.max_db ||
                        bj.eff_dwrite != bi.eff_dwrite || bj.can_use_hiz != bi.can_use_hiz) continue;
                    if (sum_k + bj.draws.size() > SM_MEGA_MAX_DRAWS) continue;
                    bool next_ind = any_ind || bj.is_indirect;
                    if (!next_ind && (sum_v + bj.accum_verts > std::min(bi.extra_v_base, 2800000u) ||
                                      sum_t + bj.accum_tris  > std::min(bi.extra_t_base, 1200000u))) continue;
                    claimed[j] = 1u;
                    grp.push_back(&bj);
                    sum_k += (uint32_t)bj.draws.size();
                    sum_v += bj.accum_verts; sum_t += bj.accum_tris;
                    any_ind = next_ind;
                }
                if (grp.size() >= 2u) groups.push_back({true, nullptr, grp, bi.slot_id});
                else                  groups.push_back({false, &bi, {}, bi.slot_id});
            }
        }
        for (size_t i = 0; i < scb->rp_buckets.size(); ++i) {
            if (claimed[i]) continue;
            auto& b = scb->rp_buckets[i];
            if (b.active && !b.fs_has_discard && !b.draws.empty()) {
                claimed[i] = 1u;
                groups.push_back({false, &b, {}, b.slot_id});
            }
        }

        // 2) Alpha-tested discard; geometry SECOND: coalesce compatible discard buckets via Nanite Top-K Multi-FS!
        if (kEnableNanite && kEnableNaniteDiscard && pers_mega && scb->rp_buckets.size() >= 2u) {
            std::vector<SmDrawBatch*> dgrp;
            dgrp.reserve(SM_NANITE_MAX_MATS);
            for (size_t i = 0; i < scb->rp_buckets.size(); ++i) {
                if (claimed[i]) continue;
                auto& bi = scb->rp_buckets[i];
                if (!bi.active || !bi.fs_has_discard || bi.is_blend_peel || bi.is_mdi_gpu_compact || bi.draws.empty()) continue;
                if (!bi.fs_owner_pipe || !bi.fs_owner_pipe->fs_comp_pipe || !bi.hiz_ds) {
                    claimed[i] = 1u;
                    groups.push_back({false, &bi, {}, bi.slot_id});
                    continue;
                }
                const auto& Si = scb->dev->rast.slot(bi.slot_id);
                const uint64_t vis_cap_px = Si.vis_cap_px ? Si.vis_cap_px : ((uint64_t)Si.cur_w * (uint64_t)Si.cur_h);
                const uint32_t kDpColRp = sm_discard_peel_layers();
                const uint32_t kdp = sm_clamp_kdp_to_vis(kDpColRp, bi.W, bi.H, vis_cap_px);
                const uint32_t dop = sm_rflag_depth_op(bi.fine_rflags);
                const bool dop_ok  = (dop == 1u || dop == 3u || dop == 4u || dop == 6u);
                const bool mode_ok = bi.has_col_rt || (bi.eff_dwrite && !bi.eff_stest && dop_ok);
                const uint32_t num_tiles = bi.tx * bi.ty;
                const uint32_t max_mats = (num_tiles > 0u && Si.cap_active_tiles > num_tiles)
                                          ? std::min<uint32_t>(SM_NANITE_MAX_MATS, (Si.cap_active_tiles / num_tiles) - 1u) : 0u;
                if (!mode_ok || max_mats < 2u || ((uint64_t)kdp * (uint64_t)bi.W * (uint64_t)bi.H > vis_cap_px)) {
                    claimed[i] = 1u;
                    groups.push_back({false, &bi, {}, bi.slot_id});
                    continue;
                }
                dgrp.clear();
                dgrp.push_back(&bi);
                claimed[i] = 1u;
                uint32_t sum_k = (uint32_t)bi.draws.size();
                uint32_t sum_v = bi.accum_verts, sum_t = bi.accum_tris;
                bool any_ind = bi.is_indirect;
                for (size_t j = i + 1; j < scb->rp_buckets.size() && dgrp.size() < max_mats; ++j) {
                    if (claimed[j]) continue;
                    auto& bj = scb->rp_buckets[j];
                    if (!bj.active || !bj.fs_has_discard || bj.is_blend_peel || bj.is_mdi_gpu_compact || bj.draws.empty()) continue;
                    if (!bj.fs_owner_pipe || !bj.fs_owner_pipe->fs_comp_pipe) continue;
                    if (bj.slot_id != bi.slot_id ||
                        bj.has_col_rt != bi.has_col_rt || bj.eff_stest != bi.eff_stest ||
                        bj.W != bi.W || bj.H != bi.H || bj.bin_ds != bi.bin_ds || bj.fine_ds != bi.fine_ds ||
                        bj.hiz_ds != bi.hiz_ds || bj.dep_img != bi.dep_img ||
                        (bj.fine_rflags & kFineMask) != (bi.fine_rflags & kFineMask) ||
                        bj.fine_rflags2 != bi.fine_rflags2 || bj.min_db != bi.min_db || bj.max_db != bi.max_db ||
                        bj.eff_dwrite != bi.eff_dwrite || bj.can_use_hiz != bi.can_use_hiz) continue;
                    if (sum_k + bj.draws.size() > SM_MEGA_MAX_DRAWS) continue;
                    bool next_ind = any_ind || bj.is_indirect;
                    if (!next_ind && (sum_v + bj.accum_verts > std::min(bi.extra_v_base, 2800000u) ||
                                      sum_t + bj.accum_tris  > std::min(bi.extra_t_base, 1200000u))) continue;
                    claimed[j] = 1u;
                    dgrp.push_back(&bj);
                    sum_k += (uint32_t)bj.draws.size();
                    sum_v += bj.accum_verts; sum_t += bj.accum_tris;
                    any_ind = next_ind;
                }
                if (dgrp.size() >= 2u) groups.push_back({true, nullptr, dgrp, bi.slot_id});
                else                   groups.push_back({false, &bi, {}, bi.slot_id});
            }
        }
        for (size_t i = 0; i < scb->rp_buckets.size(); ++i) {
            if (claimed[i]) continue;
            auto& b = scb->rp_buckets[i];
            if (b.active && b.fs_has_discard && !b.draws.empty()) {
                claimed[i] = 1u;
                groups.push_back({false, &b, {}, b.slot_id});
            }
        }

        // 3) Execute groups: Pillar B1 (Lockstep Interleaved Stage 1 across distinct wave slots)
        //    + Pillar B2 (Defer Stage 2 into single-queue barrierless scb->wave_rt_jobs[]!)
        if (wave_on) {
            size_t gi = 0u;
            while (gi < groups.size()) {
                std::vector<SmWaveStage1State> states;
                std::vector<size_t> run_gidxs;
                uint32_t run_slot_mask = 0u;
                bool any_xfer = false;
                bool emitted_ready_bar = false;
                std::vector<VkDescriptorSet> vs_img_ds;
                while (gi < groups.size()) {
                    auto& g = groups[gi];
                    if (g.slot_id == 0u || (run_slot_mask & (1u << g.slot_id)) != 0u) break;
                    if ((scb->wave_busy_slot_mask & (1u << g.slot_id)) != 0u) {
                        if (!states.empty()) break;
                        while ((scb->wave_busy_slot_mask & (1u << g.slot_id)) != 0u && !scb->wave_rt_jobs.empty())
                            sm_wave_flush_one_wave(scb, 3u);
                    }
                    if (!emitted_ready_bar) {
                        emit_compute_ready_barrier(scb);
                        emitted_ready_bar = true;
                    }
                    SmWaveStage1State st{};
                    bool ok = false;
                    {
                        uint32_t fip_k = 0u;
                        if (g.is_nanite) {
                            for (auto* bp : g.mats) fip_k += (uint32_t)bp->draws.size();
                        } else if (g.single) {
                            fip_k = (uint32_t)g.single->draws.size();
                        }
                        SmXrayGpuScope _xg_fip;
                        _xg_fip.begin(scb, 0, "FusedIP(K=%u n=%d)", fip_k, (int)g.is_nanite);
                        ok = g.is_nanite
                             ? sm_wave_prep_fip_nanite(scb, g.mats, st, vs_img_ds)
                             : sm_wave_prep_fip_one(scb, *g.single, st, vs_img_ds);
                    }
                    if (!ok) break;
                    if (st.used_xfer) any_xfer = true;
                    run_slot_mask |= (1u << g.slot_id);
                    states.push_back(std::move(st));
                    run_gidxs.push_back(gi);
                    ++gi;
                }
                if (!states.empty()) {
                    if (any_xfer) emit_compute_barrier(scb);
                    else          emit_bin_to_indirect_barrier(scb);
                    {
                        uint32_t sum_k = 0u;
                        for (const auto& st : states) sum_k += st.K;
                        SmXrayGpuScope _xg_s1;
                        if (states.size() >= 2u) _xg_s1.begin(scb, 1, "WaveVS(N=%zu K=%u)", states.size(), sum_k);
                        else                     _xg_s1.begin(scb, states[0].any_ind ? 1 : 0, "MegaVS(K=%u n=%d)", states[0].K, (int)states[0].is_nanite);
                        VkPipeline last_vp = VK_NULL_HANDLE;
                        VkPipelineLayout last_vpl = VK_NULL_HANDLE;
                        VkDescriptorSet last_sets[8] = {VK_NULL_HANDLE};
                        for (const auto& st : states) {
                            sm_wave_emit_vs_runs(scb, st, last_vp, last_vpl, last_sets);
                        }
                    }
                    scb->comp_state_dirty = true;
                    emit_pure_compute_barrier(scb);
                    if (states.size() >= 2u && g_sm_prof_en)
                        g_sm_prof.wave_stage1_paired.fetch_add(1, std::memory_order_relaxed);
                    for (size_t k = 0; k < states.size(); ++k) {
                        auto& st = states[k];
                        if (st.can_defer_rt && (scb->wave_busy_slot_mask & (1u << st.slot_id)) == 0u) {
                            scb->wave_rt_jobs.push_back(std::move(st.rt_job));
                            scb->wave_busy_slot_mask |= (1u << st.slot_id);
                            scb->wave_gfx_sets_clean = false;
                            if (g_sm_prof_en) g_sm_prof.wave_rt_deferred.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            sm_wave_flush_if_rt_overlap(scb, st.rt_job.dep_img, st.rt_job.col_imgs,
                                                        st.rt_job.tx0, st.rt_job.ty0, st.rt_job.tx1, st.rt_job.ty1);
                            std::vector<SmWaveRtJob*> single{&st.rt_job};
                            sm_wave_exec_stage2_wave(scb, single);
                        }
                        auto& g = groups[run_gidxs[k]];
                        if (g.is_nanite) {
                            for (auto* bp : g.mats) { bp->active = false; bp->draws.clear(); bp->accum_verts = 0; bp->accum_tris = 0; }
                        } else if (g.single) {
                            g.single->active = false; g.single->draws.clear(); g.single->accum_verts = 0; g.single->accum_tris = 0;
                        }
                    }
                    continue;
                }
                auto& g = groups[gi++];
                if (g.is_nanite) sm_flush_nanite_multi_fs(scb, g.mats);
                else if (g.single) sm_flush_one_batch(scb, *g.single);
            }
        } else {
            for (auto& g : groups) {
                if (g.is_nanite) sm_flush_nanite_multi_fs(scb, g.mats);
                else if (g.single) sm_flush_one_batch(scb, *g.single);
            }
        }
        sm_recycle_batch_vec(scb->rp_buckets, scb->rp_bucket_pool);
        scb->rp_last_bk = 0u;
        scb->rp_pool_key = 0;
        scb->rp_pool_reorderable = false;
        scb->rp_pool_draws = 0;
        scb->wave_rp_slot_op = 0u;
        scb->wave_rp_slot_op2 = 0u;
        scb->wave_rp_slot_disc = 0u;
        scb->wave_rp_mdi_slot_mask = 0u;
        scb->wave_rp_op_dep_draws = 0u;
        scb->wave_rp_op_col_mats = 0u;
        scb->wave_rp_disc_draws = 0u;
        scb->wave_rp_disc_mats = 0u;
    }
    if (!scb->blend_mats.empty()) {
        did_flush = true;
        if (scb->blend_mats.size() == 1u) {
            sm_flush_one_batch(scb, scb->blend_mats[0]);
        } else {
            std::vector<SmDrawBatch*> bmats;
            bmats.reserve(scb->blend_mats.size());
            for (auto& bm : scb->blend_mats) bmats.push_back(&bm);
            sm_flush_nanite_multi_fs(scb, bmats, &scb->blend_order);
        }
        sm_recycle_batch_vec(scb->blend_mats, scb->blend_mat_pool);
        scb->blend_order.clear();
        scb->blend_pool_key = 0;
        scb->blend_accum_verts = 0;
        scb->blend_accum_tris = 0;
        scb->blend_any_ind = false;
    }
    if (!scb->batch.active && !scb->occ_batch.active && scb->rp_buckets.empty() && scb->blend_mats.empty() && !scb->light_batch.active) {
        scb->batch_mat_pool.clear();
        scb->batch_push_pool.clear();
    }
    sm_mark_deferred_rp_pending_syncs(scb);
    if (did_flush && rotate_slot) {
        sm_advance_rast_slot(scb);
    }
}

