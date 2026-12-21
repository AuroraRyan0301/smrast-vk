// batch_bindless_wave.cpp — Bindless material packing, stencil classification, and WaveRT slot emission
#include "batch_local.h"

static inline bool sm_pack_bda_ubo_addr(uint64_t dummy_bda, uint64_t bda_addr, uint64_t off,
                                        uint64_t buf_size, uint64_t range, uint32_t min_bytes,
                                        bool is_vs, uint32_t slot_idx, SmBindlessMatEntry& out) {
    uint64_t avail = (bda_addr != 0 && off < buf_size) ? (buf_size - off) : 0ULL;
    if (range != VK_WHOLE_SIZE && range < avail) avail = range;
    uint64_t min_req = (min_bytes > 0u) ? (uint64_t)min_bytes : 16ULL;
    bool valid_buf = (bda_addr != 0 && avail >= min_req);
    if (!valid_buf && ((min_bytes > 0u && bda_addr != 0) || min_bytes > 65536u)) return false;
    uint64_t addr = valid_buf ? (bda_addr + off) : dummy_bda;
    if (!is_vs) {
        uint32_t cnt16 = valid_buf ? (uint32_t)std::min<uint64_t>(avail >> 4u, 0x3FFFFFFFu) : 0u;
        out.ubo_lo[slot_idx]  = (uint32_t)(addr & 0xFFFFFFFFULL);
        out.ubo_hi[slot_idx]  = (uint32_t)(addr >> 32u);
        out.ubo_cnt[slot_idx] = cnt16;
    } else {
        uint32_t cnt16 = valid_buf ? (uint32_t)std::min<uint64_t>(avail >> 4u, 0xFFFFu) : 0u;
        out.vs_ubo_lo[slot_idx]  = (uint32_t)(addr & 0xFFFFFFFFULL);
        out.vs_ubo_hi[slot_idx]  = (uint32_t)(addr >> 32u);
        out.vs_ubo_cnt[slot_idx] = (out.vs_ubo_cnt[slot_idx] & 0xFFFF0000u) | cnt16;
    }
    return true;
}

static inline bool sm_pack_bda_ssbo_addr(uint64_t bda_addr, uint64_t off, uint64_t buf_size,
                                         uint64_t range, uint32_t min_bytes, uint32_t slot_idx,
                                         SmBindlessMatEntry& out) {
    uint64_t avail = (off < buf_size) ? (buf_size - off) : 0ULL;
    if (range != VK_WHOLE_SIZE && range < avail) avail = range;
    uint64_t min_req = std::max<uint64_t>(4ULL, (uint64_t)min_bytes);
    if (avail < min_req) return false;
    uint64_t addr = bda_addr + off;
    out.ubo_lo[slot_idx]  = (uint32_t)(addr & 0xFFFFFFFFULL);
    out.ubo_hi[slot_idx]  = (uint32_t)(addr >> 32u);
    out.ubo_cnt[slot_idx] = (uint32_t)std::min<uint64_t>(avail >> 2u, 0x3FFFFFFFu);
    return true;
}

static inline bool sm_pack_img_res_slot(const SmBindlessSlot& sl, const SmDsResourceRec* rec,
                                        uint32_t& out_idx) {
    switch (sl.kind) {
        case SM_BL_IMG_2D:      if (rec->real_view != VK_NULL_HANDLE && rec->bl_img_idx == 0u) return false;      out_idx = rec->bl_img_idx; return true;
        case SM_BL_IMG_3D:      if (rec->real_view != VK_NULL_HANDLE && rec->bl_img3d_idx == 0u) return false;    out_idx = rec->bl_img3d_idx; return true;
        case SM_BL_IMG_CUBE:    if (rec->real_view != VK_NULL_HANDLE && rec->bl_cube_idx == 0u) return false;     out_idx = rec->bl_cube_idx; return true;
        case SM_BL_IMG_CUBEARR: if (rec->real_view != VK_NULL_HANDLE && rec->bl_cubearr_idx == 0u) return false;  out_idx = rec->bl_cubearr_idx; return true;
        case SM_BL_UIMG_3D:     if (rec->real_view != VK_NULL_HANDLE && rec->bl_uimg3d_idx == 0u) return false;   out_idx = rec->bl_uimg3d_idx; return true;
        case SM_BL_UIMG_2D:     if (rec->real_view != VK_NULL_HANDLE && rec->bl_uimg2d_idx == 0u) return false;   out_idx = rec->bl_uimg2d_idx; return true;
        case SM_BL_IMG_2DARR:   if (rec->real_view != VK_NULL_HANDLE && rec->bl_img2darr_idx == 0u) return false; out_idx = rec->bl_img2darr_idx; return true;
        default: return false;
    }
}

static inline bool sm_patch_bindless_push_dirty(SmDevice* dev, const SmCommandBuffer* scb,
                                                const SmPipeline* pipe, uint32_t eff_pmask,
                                                bool has_fs_bl, bool has_vs_bl,
                                                SmBindlessMatEntry& out) {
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
                    if (sl.min_bytes > 65536u) return false;
                    out.ubo_lo[sl.slot_idx] = dlo_p; out.ubo_hi[sl.slot_idx] = dhi_p; out.ubo_cnt[sl.slot_idx] = 0u;
                } else {
                    if (rec->real_buf != VK_NULL_HANDLE && rec->bda_addr == 0) return false;
                    if (!sm_pack_bda_ubo_addr(dev->rast.dummy_buf_bda, rec->bda_addr, rec->base_off,
                                              rec->buf_size, rec->range, sl.min_bytes, false, sl.slot_idx, out))
                        return false;
                }
            } else if (sl.kind == SM_BL_SSBO_BDA && sl.slot_idx < SM_BINDLESS_MAX_UBOS) {
                if (!rec || rec->real_buf == VK_NULL_HANDLE || rec->bda_addr == 0 ||
                    sl.dyn_slot != 0xFFFFFFFFu || rec->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
                    return false;
                if (!sm_pack_bda_ssbo_addr(rec->bda_addr, rec->base_off, rec->buf_size, rec->range,
                                           sl.min_bytes, sl.slot_idx, out))
                    return false;
            } else if (sl.slot_idx < SM_BINDLESS_MAX_RES) {
                if (!rec) {
                    if (sl.kind == SM_BL_SAMPLER) return false;
                    out.res_idx[sl.slot_idx] = 0u;
                } else if (sl.kind == SM_BL_COMBINED_2D) {
                    if (rec->real_view != VK_NULL_HANDLE && rec->bl_tex_idx == 0u) return false;
                    out.res_idx[sl.slot_idx] = rec->bl_tex_idx;
                } else if (sl.kind == SM_BL_SAMPLER) {
                    if (rec->bl_samp_idx == 0u) return false;
                    out.res_idx[sl.slot_idx] = rec->bl_samp_idx;
                } else if (sl.kind == SM_BL_TBUF_F || sl.kind == SM_BL_TBUF_U || sl.kind == SM_BL_TBUF_I) {
                    uint8_t exp_k = (sl.kind == SM_BL_TBUF_U) ? 1u : ((sl.kind == SM_BL_TBUF_I) ? 2u : 0u);
                    if (rec->real_bview != VK_NULL_HANDLE && (rec->bl_tbuf_kind != exp_k || rec->bl_tbuf_idx == 0u)) return false;
                    out.res_idx[sl.slot_idx] = (rec->real_bview != VK_NULL_HANDLE) ? rec->bl_tbuf_idx : 0u;
                } else if (!sm_pack_img_res_slot(sl, rec, out.res_idx[sl.slot_idx])) {
                    return false;
                }
            } else {
                return false;
            }
        }
    }
    if (has_vs_bl) {
        for (const auto& sl : pipe->vs_bindless_slots) {
            if (sl.set >= 8u || !(eff_pmask & (1u << sl.set)) || sl.slot_idx >= SM_BINDLESS_MAX_UBOS) continue;
            const SmDsResourceRec* rec = find_push_rec(sl.set, sl.binding);
            if (sl.kind == SM_BL_UBO_BDA) {
                if (!rec) {
                    out.vs_ubo_lo[sl.slot_idx] = dlo_p; out.vs_ubo_hi[sl.slot_idx] = dhi_p;
                    out.vs_ubo_cnt[sl.slot_idx] &= 0xFFFF0000u;
                } else {
                    if (rec->real_buf != VK_NULL_HANDLE && rec->bda_addr == 0) return false;
                    if (!sm_pack_bda_ubo_addr(dev->rast.dummy_buf_bda, rec->bda_addr, rec->base_off,
                                              rec->buf_size, rec->range, sl.min_bytes, true, sl.slot_idx, out))
                        return false;
                }
            } else if (sl.kind == SM_BL_TBUF_F || sl.kind == SM_BL_TBUF_U || sl.kind == SM_BL_TBUF_I) {
                uint8_t exp_k = (sl.kind == SM_BL_TBUF_U) ? 1u : ((sl.kind == SM_BL_TBUF_I) ? 2u : 0u);
                uint32_t tidx = 0u;
                if (rec && rec->real_bview != VK_NULL_HANDLE) {
                    if (rec->bl_tbuf_kind != exp_k || rec->bl_tbuf_idx == 0u || rec->bl_tbuf_idx > 65535u) return false;
                    tidx = rec->bl_tbuf_idx & 0xFFFFu;
                }
                out.vs_ubo_cnt[sl.slot_idx] = (out.vs_ubo_cnt[sl.slot_idx] & 0x0000FFFFu) | (tidx << 16u);
            }
        }
    }
    return true;
}

static inline bool sm_patch_bindless_dyn_slots(SmDevice* dev, const SmCommandBuffer* scb,
                                               const SmCommandBuffer::SmMatCacheEntry& ce,
                                               SmBindlessMatEntry& out) {
    for (uint32_t di = 0; di < ce.dyn_count; ++di) {
        const auto& d = ce.dyn[di];
        uint64_t off = d.base_off;
        if (d.bda_addr != 0 && (scb->gfx_set_mask & (1u << d.set)) && d.dyn_slot < scb->gfx_dyn_counts[d.set]) {
            off += scb->gfx_dyn_offs[d.set][d.dyn_slot];
        }
        if (!sm_pack_bda_ubo_addr(dev->rast.dummy_buf_bda, d.bda_addr, off, d.buf_size, d.range,
                                  d.min_bytes, d.is_vs != 0u, d.slot_idx, out))
            return false;
    }
    return true;
}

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
                    push_ok = sm_patch_bindless_push_dirty(dev, scb, pipe, eff_pmask, has_fs_bl, has_vs_bl, out);
                    if (push_ok) {
                        for (uint32_t s = 0; s < 8u; ++s)
                            if (eff_pmask & (1u << s)) ce.push_gens[s] = scb->gfx_push_gen[s];
                        memcpy(&ce.base_entry, &out, copy_full_mat ? sizeof(SmBindlessMatEntry) : offsetof(SmBindlessMatEntry, vs_ubo_lo));
                    }
                }
                if (push_ok && sm_patch_bindless_dyn_slots(dev, scb, ce, out)) {
                    if (g_sm_cpu_prof_env) g_sm_cpu_prof.mat_hit_n.fetch_add(1, std::memory_order_relaxed);
                    return true;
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
                if (!sm_pack_bda_ubo_addr(dev->rast.dummy_buf_bda, rec->bda_addr, off, rec->buf_size,
                                          rec->range, sl.min_bytes, false, sl.slot_idx, out)) {
                    ok = false; break;
                }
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
                if (!sm_pack_bda_ssbo_addr(rec->bda_addr, off, rec->buf_size, rec->range, sl.min_bytes, sl.slot_idx, out)) {
                    ok = false; break;
                }
            } else if (sl.slot_idx < SM_BINDLESS_MAX_RES) {
                if (!sm_pack_img_res_slot(sl, rec, out.res_idx[sl.slot_idx])) { ok = false; break; }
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
                if (!sm_pack_bda_ubo_addr(dev->rast.dummy_buf_bda, rec->bda_addr, off, rec->buf_size,
                                          rec->range, sl.min_bytes, true, sl.slot_idx, out)) {
                    ok = false; break;
                }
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

uint32_t sm_get_effective_sm_count(const SmDevice* dev) {
    if (dev && dev->pd && dev->pd->caps.sm_count > 0u) return dev->pd->caps.sm_count;
    if (dev && dev->hopper.sm_count > 0u) return dev->hopper.sm_count;
    if (dev && dev->pd) return sm_effective_sm_count(dev->pd->caps, dev->pd->profile);
    return std::max(1u, sm_get_persistent_wgs(dev) / 4u);
}

uint32_t sm_get_pers_mask(const SmDevice* dev) {
    if (sm_get_raster_path_mode() == SmRasterPathMode::REFERENCE) return 0u;
    if (dev && dev->pd) return dev->pd->profile.default_pers_mask;
    const uint32_t kMask = sm_config().pers_mask;
    return kMask;
}

bool sm_idx_reuse_enabled(const SmDevice* dev, uint32_t slot_idx) {
    if (sm_get_raster_path_mode() == SmRasterPathMode::REFERENCE) return false;
    static const bool kEnabled = (true);
    if (!kEnabled || !dev || !dev->has_bda) return false;
    const auto& S = dev->rast.slot(slot_idx);
    return S.idx_scan_inited &&
           dev->rast.idx_scan_pipe != VK_NULL_HANDLE &&
           dev->rast.bin_bda_pipe != VK_NULL_HANDLE &&
           S.idx_scan_ds != VK_NULL_HANDLE &&
           dev->rast.mega_idx_ptr != nullptr &&
           dev->rast.mega_idx_bda != 0ULL;
}



const uint8_t* sm_bd_push_ptr(const SmCommandBuffer* scb, const SmBatchedDraw& d) {
    return (d.push_size > 0u && d.push_pool_off + d.push_size <= scb->batch_push_pool.size())
           ? (scb->batch_push_pool.data() + d.push_pool_off) : nullptr;
}
const SmBindlessMatEntry* sm_bd_mat_ptr(const SmCommandBuffer* scb, const SmBatchedDraw& d) {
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

bool sm_vs_run_same(const SmBatchedDraw& a, const SmBatchedDraw& b, const uint8_t* push_base) {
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
bool sm_vs_run_less(const SmBatchedDraw& a, const SmBatchedDraw& b, const uint8_t* push_base) {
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


uint32_t sm_fine_sp_k_bits(uint32_t sp_k) {
    return ((sp_k & 7u) << 13u) | (((sp_k >> 3u) & 1u) << 28u);
}
uint32_t sm_fs_sp_k_bits(uint32_t sp_k) {
    return ((sp_k & 7u) << 12u) | (((sp_k >> 3u) & 7u) << 20u);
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
int sm_stn_writeonly_mode(bool eff_stest, uint32_t front_cfg, uint32_t back_cfg) {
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

bool sm_stn_ro_depth_ok(bool eff_stest, uint32_t front_cfg, uint32_t back_cfg) {
    int m = sm_stn_writeonly_mode(eff_stest, front_cfg, back_cfg);
    if (m < 0) return false;
    if (m == 0) return true;
    auto idem = [](uint32_t cfg) {
        uint32_t wm = (cfg >> 24u) & 0xFFu;
        uint32_t pass = (cfg >> 6u) & 7u;
        return (wm == 0u) ||
               pass == (uint32_t)VK_STENCIL_OP_KEEP ||
               pass == (uint32_t)VK_STENCIL_OP_ZERO ||
               pass == (uint32_t)VK_STENCIL_OP_REPLACE;
    };
    return idem(front_cfg) && idem(back_cfg);
}

bool sm_mode5_enabled() {
    static const bool kNoMode5 = (false);
    return !kNoMode5 && sm_get_raster_path_mode() != SmRasterPathMode::REFERENCE;
}

void sm_wave_emit_one_bin(SmCommandBuffer* scb, const SmWaveRtJob& J, size_t wave_n,
                                 uint32_t max_pers_wgs, uint32_t bin_ctas_per_sm, uint32_t wave_split_ctas,
                                 bool& out_dpx_ok, bool disable_curast) {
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
        const uint32_t req_wgs = std::max<uint32_t>(1u, (J.total_tris + 63u) / 64u);
        const uint32_t bin_wgs = std::min<uint32_t>(max_pers_wgs * 2u, req_wgs);
        const uint32_t bin_by = (!J.is_indirect && req_wgs == bin_wgs)
            ? sm_bin_stripe_y(dev->rast, S, J.use_mega_idx_reuse, J.total_tris, J.tx, J.ty, J.b_fl, bpc.flags2, J.extra_v_base, J.extra_t_base) : 1u;
        dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                sm_select_bin_pipe(dev->rast, J.use_mega_idx_reuse, J.b_fl, eff_b_fl2, bin_by > 1u));
        dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.bin_pl, 0, 1, &J.bin_ds, 0, nullptr);
        dev->fn.CmdPushConstants(scb->real_cb, dev->rast.bin_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
        if (J.is_indirect) dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, (VkDeviceSize)SM_DC_MEGA_BIN_IND * 4u);
        else               dev->fn.CmdDispatch(scb->real_cb, bin_wgs, bin_by, 1u);
    }
    scb->comp_state_dirty = true;
    out_dpx_ok = ok;
}

void sm_wave_emit_one_hiz(SmCommandBuffer* scb, const SmWaveRtJob& J, size_t wave_n,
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

void sm_wave_exec_stage2_wave(SmCommandBuffer* scb, const std::vector<SmWaveRtJob*>& wave,
                                     bool skip_bin, std::vector<SmWaveRtJob*>* defer_hiz_out) {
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
            uint32_t fine_f2 = J.fine_rflags2 | fine_ws_f2 | SM_FINE_F2_NANITE_CLASSIFY;
            SmFinePC fpc = { J.W, J.H, J.tx, j_max_tpt, J.fine_rflags, J.ty,
                             0u, 0u, J.min_db, J.max_db, fine_f2, J.cap_tiles };
            ok = !sm_needs_unorm_depth_eq(fpc.flags, fpc.flags2) && sm_hopper_try_fine_v17(
                scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                S.vis_bda, dep_bda, S.active_tiles_bda, hiz_bda, S.ind_disp_bda, 0ULL,
                J.W, J.H, J.tx, J.ty, j_max_tpt,
                fpc.flags, fpc.flags2, J.min_db, J.max_db, J.cap_tiles,
                0u, 0u, 0u, 0u, tile_wgs);
            if (!ok) {
                ok = !sm_needs_unorm_depth_eq(fpc.flags, fpc.flags2) && sm_hopper_try_fine(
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
                ok = !sm_needs_unorm_depth_eq(fpc.flags, fpc.flags2) && sm_hopper_try_fine_v17(
                    scb, S.tri_setup_bda, S.tile_count_bda, S.tile_bins_bda,
                    S.vis_bda, dep_bda, S.active_tiles_bda, hiz_bda, S.ind_disp_bda, stn_bda,
                    J.W, J.H, J.tx, J.ty, j_max_tpt,
                    fpc.flags, fpc.flags2, J.min_db, J.max_db, J.cap_tiles,
                    0u, 0u, 0u, 0u, tile_wgs);
            }
            if (!ok && !painter_only) {
                ok = !sm_needs_unorm_depth_eq(fpc.flags, fpc.flags2) && sm_hopper_try_fine(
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
        const bool use_pfs = (!J.is_nanite && !J.mode5_atest && !J.mode4_single && pers_fs);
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
            VkPipeline target_pipe = J.mode4_single ? sm_get_fs_m4_pipe(dev, fp, J.m4_var_mask, false)
                                   : (is_m5_stageA ? sm_get_fs_mode_pipe(dev, fp, 5u, false)
                                   : (use_pfs ? sm_get_fs_mode_pipe(dev, fp, 1u) : fp->fs_comp_pipe));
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
            if (fp->fs_uses_push_constants && !fp->fs_batched_push_ok && mr.fs_push_size > 0 && !fp->layout->push_ranges.empty()) {
                const uint32_t max_ps = std::min<uint32_t>(mr.fs_push_size, (uint32_t)sizeof(mr.fs_push_data));
                for (const auto& pr : fp->layout->push_ranges) {
                    if (pr.offset < max_ps) {
                        uint32_t sz = std::min(pr.size, max_ps - pr.offset);
                        if (sz > 0)
                            dev->fn.CmdPushConstants(scb->real_cb, fpl, VK_SHADER_STAGE_COMPUTE_BIT, pr.offset, sz, mr.fs_push_data + pr.offset);
                    }
                }
            }
            static const bool kM5Xray = (sm_config().m5_xray);
            SmXrayGpuScope _xg_m5;
            if (kM5Xray && is_m5_stageA) {
                _xg_m5.begin(scb, 7, "    -> M5(m=%u p=#%u sl=%d)", m, fp->seq_id, (int)(target_pipe != fp->fs_comp_pipe));
            } else if (g_sm_dev_fault_en) {
                _xg_m5.begin(scb, 7, "    -> FS(m=%u p=#%u m4=%d vm=0x%x m5=%d sl=%u pfs=%d tp=%d)",
                             m, fp->seq_id, (int)J.mode4_single, J.m4_var_mask, (int)is_m5_stageA, J.slot_id,
                             (int)use_pfs, (int)(target_pipe != fp->fs_comp_pipe));
            }
            if (J.is_nanite) {
                const uint32_t hdr_base = (J.mode5_atest && L > 0u) ? SM_DC_NANITE_LAY_BASE : 5120u;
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
        single_uber_done = !sm_needs_unorm_depth_eq(J.fine_rflags, u_fine_f2) && sm_hopper_try_uber_mega_bin_fine(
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
    SmCommandBuffer* sub_cb_w = (kXraySubW || g_sm_dev_fault_en) ? scb : nullptr;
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
            if (pers_fine) {
                emit_pure_compute_barrier(scb);
                bin_ind_bar_done = false;
            } else {
                emit_bin_to_indirect_barrier(scb);
                bin_ind_bar_done = true;
            }
        } else if (pers_fine) {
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
                else if (!wave[i]->mode4_single) any_non_m5 = true;
            }
            if (any_non_m5 || any_m5_nan) {
                SmXrayGpuScope _xg_wf(sub_cb_w, 7, any_non_m5 ? "  -> W.Fine(N=%zu %ux%u)" : "  -> W.M5BinCls(N=%zu %ux%u)", N, wave[0]->W, wave[0]->H);
                bool bound_m7 = false;
                for (size_t i = 0u; i < N; ++i) {
                    auto* jp = wave[i];
                    if (jp->mode4_single) {
                        any_post_fine = true;
                        any_ind_bar = true;
                        continue;
                    }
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
                                     9u, 0u, jp->min_db, jp->max_db, 65536u | ws_f2, jp->cap_tiles, jp->M };
                    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.fine_pl, 0, 1, &jp->fine_ds, 0, nullptr);
                    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.fine_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fpc), &fpc);
                    dev->fn.CmdDispatchIndirect(scb->real_cb, S.ind_disp_buf, pers_fine ? pers_tile_ind_off : 32u);
                }
            }
            emit_bin_to_indirect_barrier(scb);
        } else if (L + 1u < n_passes)       emit_pure_compute_barrier(scb);
        else if (any_hiz && !defer_hiz)     emit_pure_compute_barrier(scb);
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

