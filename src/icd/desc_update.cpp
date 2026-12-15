// desc_update.cpp — Descriptor set update fast/full paths and descriptor copy
#include "desc_local.h"

// Fast zero-heap-allocation path for common DXVK descriptor updates (<=128 writes, descriptorCount<=1)
static void sm_update_ds_stack_fast(SmDevice* dev, SmDsLookupCtx& ctx,
                                    uint32_t wc, const VkWriteDescriptorSet* ws,
                                    uint32_t cc, const VkCopyDescriptorSet* cs) {
    auto fast_get = [&](VkDescriptorSet ds) -> uint32_t { return ctx.fast_get(ds); };
    auto is_promoted_ubo_binding = [&](VkDescriptorSet ds, uint32_t b) -> bool { return ctx.is_promoted_ubo_binding(ds, b); };
        VkWriteDescriptorSet mws[128];
        VkDescriptorBufferInfo bis[128];
        VkDescriptorImageInfo  iis[128];
        SmImage* touched[128];
        VkDescriptorSet touched_ds[128];
        uint32_t ntouched = 0;
        struct PendingDyn { VkDescriptorSet ds; uint32_t binding; SmDsBufBinding rec; };
        // bl_reg: 0=none, 1=tex2d, 2=img2d, 3=img3d, 4=cube, 5=cubearr, 6=samp, 7=tbuf
        struct PendingRes { VkDescriptorSet ds; uint32_t binding; SmDsResourceRec rec; SmImageView* sm_iv; uint8_t bl_reg; };
        struct PendingDag { VkDescriptorSet ds; SmDevice::SmDsBufRange br; bool storage_img; };
        struct PendingBv  { VkDescriptorSet ds; VkBufferView bv; uint32_t binding; uint8_t wr; uint8_t is_arr; };
        PendingDyn pend_dyn[128];
        PendingRes pend_res[128];
        PendingDag pend_dag[128];
        PendingBv  pend_bv[128];
        uint32_t npend_dyn = 0, npend_res = 0, npend_dag = 0, npend_bv = 0;
        auto add_dag_buf = [dev](SmDevice::SmDsMeta& dm, const SmDevice::SmDsBufRange& br) {
            if (dm.bufs_overflow) return;
            if (br.binding < 64u && !br.is_array) {
                uint64_t bit = 1ULL << br.binding;
                if ((dm.buf_bmask & bit) == 0ULL) {
                    if (dm.bufs.size() >= 64u) { dm.bufs.clear(); dm.bufs_overflow = true; dev->any_ds_bufs_overflow.store(true, std::memory_order_relaxed); return; }
                    dm.buf_bmask |= bit;
                    dm.bufs.push_back(br);
                    return;
                }
            }
            for (auto& e : dm.bufs) {
                if (e.binding == br.binding && !e.is_array && !br.is_array) {
                    e = br;
                    return;
                }
                if (e.binding == br.binding && e.buf == br.buf) {
                    e.off = std::min(e.off, br.off);
                    e.end = std::max(e.end, br.end);
                    e.writable |= br.writable;
                    e.is_dyn |= br.is_dyn;
                    e.is_ubo |= br.is_ubo;
                    e.is_array |= br.is_array;
                    return;
                }
            }
            if (dm.bufs.size() >= 64u) { dm.bufs.clear(); dm.bufs_overflow = true; dev->any_ds_bufs_overflow.store(true, std::memory_order_relaxed); return; }
            if (br.binding < 64u) dm.buf_bmask |= (1ULL << br.binding);
            dm.bufs.push_back(br);
        };
        for (uint32_t i = 0; i < wc; ++i) {
            mws[i] = ws[i];
            const uint32_t df = fast_get(mws[i].dstSet);
            bool was_promoted_ubo = false;
            if (mws[i].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
                is_promoted_ubo_binding(mws[i].dstSet, mws[i].dstBinding)) {
                mws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                was_promoted_ubo = true;
            }
            bool was_input_att = (mws[i].descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
            if (was_input_att) mws[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            if (mws[i].descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
                VkAccelerationStructureKHR as_h = VK_NULL_HANDLE;
                for (const auto* pn = reinterpret_cast<const VkBaseInStructure*>(mws[i].pNext); pn; pn = pn->pNext) {
                    if (pn->sType == VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR) {
                        const auto* was = reinterpret_cast<const VkWriteDescriptorSetAccelerationStructureKHR*>(pn);
                        if (was->accelerationStructureCount > 0 && was->pAccelerationStructures)
                            as_h = was->pAccelerationStructures[0];
                        break;
                    }
                }
                bis[i] = sm_rt_get_as_desc_buf(dev, as_h);
                mws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                mws[i].pNext = nullptr;
                mws[i].pBufferInfo = &bis[i];
                continue;
            }
            VkDescriptorType dt = mws[i].descriptorType;
            bool is_buf = (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                           dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
            bool is_img = (dt == VK_DESCRIPTOR_TYPE_SAMPLER || dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                           dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || dt == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                           dt == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
            if (is_buf && mws[i].pBufferInfo && mws[i].descriptorCount == 1u) {
                bis[i] = mws[i].pBufferInfo[0];
                uint64_t bda = 0, rid = 0;
                VkDeviceSize bsz = 0;
                if (bis[i].buffer) {
                    auto* sb = from_h<SmBuffer>(bis[i].buffer);
                    if (!was_promoted_ubo &&
                        (dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)) {
                        sm_disable_idx_cache(dev, sb, "ssbo", bis[i].offset, bis[i].range);
                    }
                    bis[i].buffer = sb->real_buf;
                    bda = sb->bda_addr;
                    bsz = sb->size;
                    rid = sb->res_id;
                } else {
                    bis[i].buffer = VK_NULL_HANDLE; bis[i].offset = 0; bis[i].range = VK_WHOLE_SIZE;
                }
                if (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC && mws[i].dstArrayElement == 0u && bis[i].buffer != VK_NULL_HANDLE) {
                    pend_dyn[npend_dyn++] = {mws[i].dstSet, mws[i].dstBinding, {bis[i].buffer, bis[i].offset, rid}};
                }
                if (bis[i].buffer != VK_NULL_HANDLE && (df & 2u) == 0u) {
                    bool wr = (!was_promoted_ubo &&
                               (dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC));
                    bool is_dyn = (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
                    bool is_ubo = (was_promoted_ubo || dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC);
                    uint8_t is_arr = (mws[i].dstArrayElement > 0u || mws[i].descriptorCount > 1u) ? 1u : 0u;
                    VkDeviceSize bo = bis[i].offset;
                    VkDeviceSize be = (bis[i].range == VK_WHOLE_SIZE) ? UINT64_MAX : (bis[i].offset + bis[i].range);
                    pend_dag[npend_dag++] = {mws[i].dstSet, {bis[i].buffer, bo, be, mws[i].dstBinding, (uint8_t)(wr ? 1u : 0u), (uint8_t)(is_dyn ? 1u : 0u), (uint8_t)(is_ubo ? 1u : 0u), is_arr}, false};
                }
                if (dev->rast.has_bindless && mws[i].dstArrayElement == 0u &&
                    (was_promoted_ubo || dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                     dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)) {
                    SmDsResourceRec rec{};
                    rec.type = dt; rec.real_buf = bis[i].buffer; rec.bda_addr = bda;
                    rec.base_off = bis[i].offset; rec.range = bis[i].range; rec.buf_size = bsz;
                    rec.res_id = rid;
                    pend_res[npend_res++] = {mws[i].dstSet, mws[i].dstBinding, rec, nullptr, 0u};
                }
                mws[i].pBufferInfo = &bis[i];
            } else if (is_img && mws[i].pImageInfo && mws[i].descriptorCount == 1u) {
                iis[i] = mws[i].pImageInfo[0];
                bool is_lin = false;
                bool is_2d_view = true;
                bool is_3d_view = false;
                bool is_cube_view = false;
                bool is_cubearr_view = false;
                bool is_2darr_view = false;
                bool is_uint_view = false;
                uint64_t iv_rid = 0;
                SmImageView* sm_iv = nullptr;
                if (dt != VK_DESCRIPTOR_TYPE_SAMPLER) {
                    if (iis[i].imageView) {
                        auto* iv = from_h<SmImageView>(iis[i].imageView);
                        sm_iv = iv;
                        is_2d_view = (iv->view_type == VK_IMAGE_VIEW_TYPE_2D);
                        is_3d_view = (iv->view_type == VK_IMAGE_VIEW_TYPE_3D);
                        is_cube_view = (iv->view_type == VK_IMAGE_VIEW_TYPE_CUBE);
                        is_cubearr_view = (iv->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY);
                        is_2darr_view = (iv->view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY);
                        is_uint_view = (iv->is_stencil_view || sm_format_tbuf_kind(iv->format) == 1u);
                        iv_rid = iv->res_id;
                        if (iv->image) {
                            iv->image->ever_bound_in_ds = true;
                            is_lin = iv->is_stencil_view ? iv->image->stencil_linear_aliased : sm_img_always_general(iv->image);
                            if ((df & 1u) == 0u) {
                                touched[ntouched] = iv->image;
                                touched_ds[ntouched] = mws[i].dstSet;
                                ntouched++;
                            }
                        }
                        iis[i].imageView = iv->real_view;
                    }
                    iis[i].imageLayout = (is_lin || was_input_att) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(iis[i].imageLayout);
                }
                if (dt == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && (df & 4u) == 0u) {
                    pend_dag[npend_dag++] = {mws[i].dstSet, {VK_NULL_HANDLE, 0ULL, UINT64_MAX, mws[i].dstBinding, 0u}, true};
                }
                if (dev->rast.has_bindless && mws[i].dstArrayElement == 0u &&
                    (dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                     dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                     dt == VK_DESCRIPTOR_TYPE_SAMPLER)) {
                    SmDsResourceRec rec{};
                    rec.type = dt; rec.real_view = iis[i].imageView; rec.real_samp = iis[i].sampler; rec.layout = iis[i].imageLayout;
                    rec.res_id = iv_rid;
                    uint8_t bl_reg = 0u;
                    if (dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && is_2d_view && !is_uint_view && iis[i].imageView && iis[i].sampler) {
                        uint32_t fast_tex = sm_bindless_try_iv_tex_cache(dev, sm_iv, iis[i].sampler, iis[i].imageLayout);
                        if (fast_tex != 0u) rec.bl_tex_idx = fast_tex;
                        else bl_reg = 1u;
                    } else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && iis[i].imageView) {
                        uint32_t fast_slot = sm_bindless_try_iv_cache(sm_iv, iis[i].imageLayout);
                        if (is_2d_view) {
                            if (is_uint_view) {
                                if (fast_slot != 0u) rec.bl_uimg2d_idx = fast_slot;
                                else bl_reg = 8u;
                            } else {
                                if (fast_slot != 0u) rec.bl_img_idx = fast_slot;
                                else bl_reg = 2u;
                            }
                        } else if (is_3d_view) {
                            if (is_uint_view) {
                                if (fast_slot != 0u) rec.bl_uimg3d_idx = fast_slot;
                                else bl_reg = 9u;
                            } else {
                                if (fast_slot != 0u) rec.bl_img3d_idx = fast_slot;
                                else bl_reg = 3u;
                            }
                        } else if (is_cube_view && !is_uint_view) {
                            if (fast_slot != 0u) rec.bl_cube_idx = fast_slot;
                            else bl_reg = 4u;
                        } else if (is_cubearr_view && !is_uint_view) {
                            if (fast_slot != 0u) rec.bl_cubearr_idx = fast_slot;
                            else bl_reg = 5u;
                        } else if (is_2darr_view && !is_uint_view) {
                            if (fast_slot != 0u) rec.bl_img2darr_idx = fast_slot;
                            else bl_reg = 10u;
                        }
                    } else if (dt == VK_DESCRIPTOR_TYPE_SAMPLER && iis[i].sampler != VK_NULL_HANDLE) {
                        bl_reg = 6u;
                    }
                    pend_res[npend_res++] = {mws[i].dstSet, mws[i].dstBinding, rec, sm_iv, bl_reg};
                }
                mws[i].pImageInfo = &iis[i];
            } else if (dt == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER && mws[i].pTexelBufferView && mws[i].descriptorCount == 1u) {
                VkBufferView bv = mws[i].pTexelBufferView[0];
                if (bv != VK_NULL_HANDLE && (df & 2u) == 0u) {
                    uint8_t is_arr = (mws[i].dstArrayElement > 0u) ? 1u : 0u;
                    pend_bv[npend_bv++] = {mws[i].dstSet, bv, mws[i].dstBinding, 0u, is_arr};
                }
                if (dev->rast.has_bindless_tbuf && mws[i].dstArrayElement == 0u) {
                    SmDsResourceRec rec{};
                    rec.type = dt; rec.real_bview = bv;
                    pend_res[npend_res++] = {mws[i].dstSet, mws[i].dstBinding, rec, nullptr, (uint8_t)((bv != VK_NULL_HANDLE) ? 7u : 0u)};
                }
            } else if (dt == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER && mws[i].pTexelBufferView && mws[i].descriptorCount == 1u) {
                VkBufferView bv = mws[i].pTexelBufferView[0];
                if (bv != VK_NULL_HANDLE) {
                    uint8_t is_arr = (mws[i].dstArrayElement > 0u) ? 1u : 0u;
                    pend_bv[npend_bv++] = {mws[i].dstSet, bv, mws[i].dstBinding, 1u, is_arr};
                }
            }
        }
        bool need_copy_lock = (cc > 0 && cs != nullptr);
        if (need_copy_lock) {
            bool all_noop = true;
            for (uint32_t c = 0; c < cc && all_noop; ++c) {
                if (dev->rast.has_bindless && cs[c].srcArrayElement == 0u && cs[c].dstArrayElement == 0u && cs[c].descriptorCount == 1u) {
                    all_noop = false;
                    break;
                }
                uint32_t csf = 0u, cdf = 0u;
                uint64_t cpm = 0ULL;
                bool cue = false, cme = false;
                int csr = sm_ds_fast_lookup(dev, cs[c].srcSet, csf, cpm, cue, cme);
                if (csr < 0) { all_noop = false; break; }
                if (csr == 0) {
                    if (!cme) { all_noop = false; break; }
                    continue; // srcSet has no imgs/bufs/stor_img -> copy is 100% no-op!
                }
                const bool s_img  = (csf & 0x20u) != 0u;
                const bool s_buf  = (csf & 0x40u) != 0u;
                const bool s_stor = (csf & 0x04u) != 0u;
                if (!s_img && !s_buf && !s_stor) continue;
                int cdr = sm_ds_fast_lookup(dev, cs[c].dstSet, cdf, cpm, cue, cme);
                if (cdr != 1) { all_noop = false; break; }
                const bool img_ok  = !s_img  || ((cdf & 0x01u) != 0u);
                const bool buf_ok  = !s_buf  || ((cdf & 0x02u) != 0u);
                const bool stor_ok = !s_stor || ((cdf & 0x04u) != 0u);
                if (!(img_ok && buf_ok && stor_ok)) { all_noop = false; break; }
            }
            if (all_noop) need_copy_lock = false;
            else if (g_sm_diag_en) {
                static std::atomic<int> cc_lk_log{0};
                int n = cc_lk_log.fetch_add(1, std::memory_order_relaxed);
                if (n == 500 || n == 5000 || n == 50000) {
                    uint32_t csf = 0u, cdf = 0u; uint64_t cpm = 0ULL; bool cue = false, cme = false;
                    int csr = sm_ds_fast_lookup(dev, cs[0].srcSet, csf, cpm, cue, cme);
                    int cdr = sm_ds_fast_lookup(dev, cs[0].dstSet, cdf, cpm, cue, cme);
                    fprintf(stderr, "[SmUpdDS-CC-LK] n=%d cc=%u sArr=%u dArr=%u cnt=%u csr=%d csf=0x%x cdr=%d cdf=0x%x me=%d ds_cnt=%u\n",
                            n, cc, cs[0].srcArrayElement, cs[0].dstArrayElement, cs[0].descriptorCount,
                            csr, csf, cdr, cdf, (int)cme, dev->ds_fast_cnt.load(std::memory_order_relaxed));
                }
            }
        }
        bool res_mutated = false, dyn_mutated = false;
        const bool need_mtx = (npend_dyn > 0 || npend_res > 0 || ntouched > 0 || npend_dag > 0 || npend_bv > 0 || need_copy_lock);
        if (__builtin_expect(g_sm_cpu_prof_env, 0)) {
            if (need_mtx) g_sm_cpu_prof.upd_ds_flk_n.fetch_add(1, std::memory_order_relaxed);
            else          g_sm_cpu_prof.upd_ds_fnlk_n.fetch_add(1, std::memory_order_relaxed);
        }
        if (g_sm_diag_en) {
            static std::atomic<uint64_t> d_nolock{0}, d_locked{0}, d_dyn{0}, d_res{0}, d_img{0}, d_dag{0}, d_bv{0}, d_cc{0};
            if (!need_mtx) d_nolock.fetch_add(1, std::memory_order_relaxed);
            else {
                d_locked.fetch_add(1, std::memory_order_relaxed);
                if (npend_dyn) d_dyn.fetch_add(1, std::memory_order_relaxed);
                if (npend_res) d_res.fetch_add(1, std::memory_order_relaxed);
                if (ntouched)  d_img.fetch_add(1, std::memory_order_relaxed);
                if (npend_dag) d_dag.fetch_add(1, std::memory_order_relaxed);
                if (npend_bv)  d_bv.fetch_add(1, std::memory_order_relaxed);
                if (need_copy_lock) d_cc.fetch_add(1, std::memory_order_relaxed);
            }
            uint64_t tot = d_nolock.load(std::memory_order_relaxed) + d_locked.load(std::memory_order_relaxed);
            if (tot == 100000ULL || tot == 500000ULL || tot == 2000000ULL) {
                fprintf(stderr, "[SmUpdDS-DIAG] tot=%llu nolock=%llu locked=%llu (dyn=%llu res=%llu img=%llu dag=%llu bv=%llu cc=%llu)\n",
                        (unsigned long long)tot,
                        (unsigned long long)d_nolock.load(std::memory_order_relaxed),
                        (unsigned long long)d_locked.load(std::memory_order_relaxed),
                        (unsigned long long)d_dyn.load(std::memory_order_relaxed),
                        (unsigned long long)d_res.load(std::memory_order_relaxed),
                        (unsigned long long)d_img.load(std::memory_order_relaxed),
                        (unsigned long long)d_dag.load(std::memory_order_relaxed),
                        (unsigned long long)d_bv.load(std::memory_order_relaxed),
                        (unsigned long long)d_cc.load(std::memory_order_relaxed));
            }
        }
        if (need_mtx) {
            std::lock_guard<std::mutex> lk(dev->mtx);
            VkDescriptorSet cached_ds = VK_NULL_HANDLE;
            SmDevice::SmDsMeta* cached_m = nullptr;
            auto get_m = [&](VkDescriptorSet ds) -> SmDevice::SmDsMeta* {
                if (ds != cached_ds || !cached_m) {
                    cached_ds = ds;
                    cached_m = sm_get_or_alloc_ds_meta_locked(dev, ds);
                }
                return cached_m;
            };
            for (uint32_t k = 0; k < npend_bv; ++k) {
                const auto& pb = pend_bv[k];
                auto it = dev->buf_view_meta.find(pb.bv);
                if (it != dev->buf_view_meta.end() && it->second.buf) {
                    SmBuffer* sb = it->second.buf;
                    if (pb.wr) sm_disable_idx_cache(dev, sb, "stex");
                    if (sb->real_buf != VK_NULL_HANDLE) {
                        auto* dm = get_m(pb.ds);
                        add_dag_buf(*dm, {sb->real_buf, it->second.off, it->second.end, pb.binding, pb.wr, 0u, 0u, pb.is_arr});
                        sm_sync_ds_fast_flags_locked(dev, pb.ds, dm);
                    }
                }
            }
            for (uint32_t k = 0; k < npend_dyn; ++k) {
                if (sm_record_ds_dyn_in_meta(get_m(pend_dyn[k].ds), pend_dyn[k].binding, pend_dyn[k].rec)) dyn_mutated = true;
            }
            for (uint32_t k = 0; k < npend_res; ++k) {
                auto& pr = pend_res[k];
                switch (pr.bl_reg) {
                    case 1u:
                        pr.rec.bl_tex_idx = sm_bindless_reg_tex_locked(dev, pr.rec.real_view, pr.rec.real_samp, pr.rec.layout);
                        sm_bindless_store_iv_tex_cache_locked(dev, pr.sm_iv, pr.rec.real_samp, pr.rec.layout, pr.rec.bl_tex_idx);
                        break;
                    case 2u:
                        pr.rec.bl_img_idx = sm_bindless_reg_img_locked(dev, pr.rec.real_view, pr.rec.layout);
                        sm_bindless_store_iv_cache(pr.sm_iv, pr.rec.layout, pr.rec.bl_img_idx);
                        break;
                    case 3u:
                        pr.rec.bl_img3d_idx = sm_bindless_reg_img3d_locked(dev, pr.rec.real_view, pr.rec.layout);
                        sm_bindless_store_iv_cache(pr.sm_iv, pr.rec.layout, pr.rec.bl_img3d_idx);
                        break;
                    case 4u:
                        pr.rec.bl_cube_idx = sm_bindless_reg_cube_locked(dev, pr.rec.real_view, pr.rec.layout);
                        sm_bindless_store_iv_cache(pr.sm_iv, pr.rec.layout, pr.rec.bl_cube_idx);
                        break;
                    case 5u:
                        pr.rec.bl_cubearr_idx = sm_bindless_reg_cubearr_locked(dev, pr.rec.real_view, pr.rec.layout);
                        sm_bindless_store_iv_cache(pr.sm_iv, pr.rec.layout, pr.rec.bl_cubearr_idx);
                        break;
                    case 6u: {
                        uint32_t sh = (uint32_t)((((uintptr_t)pr.rec.real_samp >> 4) * 2654435761u) & 63u);
                        auto& sc = dev->samp_bl_cache[sh];
                        if (sc.samp == pr.rec.real_samp && sc.slot != 0u) {
                            pr.rec.bl_samp_idx = sc.slot;
                            pr.rec.res_id = sc.res_id;
                        } else {
                            pr.rec.bl_samp_idx = sm_bindless_reg_samp_locked(dev, pr.rec.real_samp);
                            auto it = dev->live_samp_id.find(pr.rec.real_samp);
                            pr.rec.res_id = (it != dev->live_samp_id.end()) ? it->second : 0ULL;
                            if (pr.rec.bl_samp_idx != 0u) {
                                sc.samp = pr.rec.real_samp; sc.slot = pr.rec.bl_samp_idx; sc.res_id = pr.rec.res_id;
                            }
                        }
                        break;
                    }
                    case 7u: {
                        uint32_t bh = (uint32_t)((((uintptr_t)pr.rec.real_bview >> 4) * 2654435761u) & 63u);
                        auto& tc = dev->tbuf_bl_cache[bh];
                        if (tc.bv == pr.rec.real_bview && tc.slot != 0u) {
                            pr.rec.bl_tbuf_idx = tc.slot;
                            pr.rec.bl_tbuf_kind = tc.kind;
                            pr.rec.res_id = tc.res_id;
                        } else {
                            pr.rec.bl_tbuf_idx = sm_bindless_reg_tbuf_locked(dev, pr.rec.real_bview, pr.rec.bl_tbuf_kind, &pr.rec.res_id);
                            if (pr.rec.bl_tbuf_idx != 0u) {
                                tc.bv = pr.rec.real_bview; tc.slot = pr.rec.bl_tbuf_idx; tc.kind = pr.rec.bl_tbuf_kind; tc.res_id = pr.rec.res_id;
                            }
                        }
                        break;
                    }
                    case 8u:
                        pr.rec.bl_uimg2d_idx = sm_bindless_reg_uimg2d_locked(dev, pr.rec.real_view, pr.rec.layout);
                        sm_bindless_store_iv_cache(pr.sm_iv, pr.rec.layout, pr.rec.bl_uimg2d_idx);
                        break;
                    case 9u:
                        pr.rec.bl_uimg3d_idx = sm_bindless_reg_uimg3d_locked(dev, pr.rec.real_view, pr.rec.layout);
                        sm_bindless_store_iv_cache(pr.sm_iv, pr.rec.layout, pr.rec.bl_uimg3d_idx);
                        break;
                    case 10u:
                        pr.rec.bl_img2darr_idx = sm_bindless_reg_img2darr_locked(dev, pr.rec.real_view, pr.rec.layout);
                        sm_bindless_store_iv_cache(pr.sm_iv, pr.rec.layout, pr.rec.bl_img2darr_idx);
                        break;
                    default:
                        break;
                }
                if (sm_record_ds_res_in_meta(get_m(pr.ds), pr.binding, pr.rec)) res_mutated = true;
            }
            for (uint32_t k = 0; k < ntouched; ++k) {
                auto* dm = get_m(touched_ds[k]);
                if (dm->imgs_overflow) continue;
                auto& dst = dm->imgs;
                if ((!dst.empty() && dst.back() == touched[k]) ||
                    std::find(dst.begin(), dst.end(), touched[k]) != dst.end()) continue;
                if (dst.size() >= 64u) { dst.clear(); dm->imgs_overflow = true; dev->any_ds_imgs_overflow.store(true, std::memory_order_relaxed); }
                else dst.push_back(touched[k]);
                sm_sync_ds_fast_flags_locked(dev, touched_ds[k], dm);
            }
            for (uint32_t k = 0; k < npend_dag; ++k) {
                auto* dm = get_m(pend_dag[k].ds);
                if (pend_dag[k].storage_img) dm->has_storage_img = true;
                if (pend_dag[k].br.buf != VK_NULL_HANDLE) add_dag_buf(*dm, pend_dag[k].br);
                sm_sync_ds_fast_flags_locked(dev, pend_dag[k].ds, dm);
            }
            if (need_copy_lock && cc > 0 && cs) {
                VkDescriptorSet prev_ss = VK_NULL_HANDLE, prev_ds = VK_NULL_HANDLE;
                uint32_t prev_sb = UINT32_MAX, prev_db = UINT32_MAX;
                for (uint32_t c = 0; c < cc; ++c) {
                    const auto* sm = sm_find_ds_meta_locked(dev, cs[c].srcSet);
                    if (!sm) continue;
                    auto* dm = get_m(cs[c].dstSet);
                    bool same_pair = (cs[c].srcSet == prev_ss && cs[c].dstSet == prev_ds);
                    bool same_bind = (same_pair && cs[c].srcBinding == prev_sb && cs[c].dstBinding == prev_db);
                    prev_ss = cs[c].srcSet; prev_ds = cs[c].dstSet;
                    prev_sb = cs[c].srcBinding; prev_db = cs[c].dstBinding;
                    if (!same_pair) {
                        if (sm->has_storage_img) dm->has_storage_img = true;
                        if (sm->imgs_overflow) {
                            dm->imgs.clear(); dm->imgs_overflow = true; dev->any_ds_imgs_overflow.store(true, std::memory_order_relaxed);
                        } else if (!dm->imgs_overflow) {
                            for (SmImage* im : sm->imgs) {
                                if (std::find(dm->imgs.begin(), dm->imgs.end(), im) == dm->imgs.end()) {
                                    if (dm->imgs.size() >= 64u) { dm->imgs.clear(); dm->imgs_overflow = true; dev->any_ds_imgs_overflow.store(true, std::memory_order_relaxed); break; }
                                    dm->imgs.push_back(im);
                                }
                            }
                        }
                    }
                    if (!same_bind) {
                        if (sm->bufs_overflow) {
                            dm->bufs.clear(); dm->bufs_overflow = true; dev->any_ds_bufs_overflow.store(true, std::memory_order_relaxed);
                        } else if (!dm->bufs_overflow) {
                            for (auto br : sm->bufs) {
                                if (br.binding == cs[c].srcBinding) {
                                    br.binding = cs[c].dstBinding;
                                    if (cs[c].dstArrayElement > 0u || cs[c].descriptorCount > 1u) br.is_array = 1u;
                                    add_dag_buf(*dm, br);
                                    if (dm->bufs_overflow) break;
                                }
                            }
                        }
                    }
                    sm_sync_ds_fast_flags_locked(dev, cs[c].dstSet, dm);
                    if (dev->rast.has_bindless && cs[c].srcArrayElement == 0u && cs[c].dstArrayElement == 0u && cs[c].descriptorCount >= 1u) {
                        for (const auto& e : sm->res) {
                            if (e.binding == cs[c].srcBinding) {
                                if (sm_record_ds_res_in_meta(dm, cs[c].dstBinding, e.rec)) res_mutated = true;
                                break;
                            }
                        }
                        for (const auto& e : sm->dyn) {
                            if (e.binding == cs[c].srcBinding) {
                                if (sm_record_ds_dyn_in_meta(dm, cs[c].dstBinding, e.rec)) dyn_mutated = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
        if (res_mutated) dev->ds_res_gen.fetch_add(1, std::memory_order_release);
        if (dyn_mutated) dev->ds_dyn_ubo_gen.fetch_add(1, std::memory_order_release);
        {
            SmCpuScope _cs_udr(g_sm_cpu_prof.upd_ds_real_ns);
            dev->fn.UpdateDescriptorSets(dev->real_dev, wc, mws, cc, cs);
        }
        return;
}

// General multi-descriptor / >128-write update path
static void sm_update_ds_heap_slow(SmDevice* dev, SmDsLookupCtx& ctx,
                                   uint32_t wc, const VkWriteDescriptorSet* ws,
                                   uint32_t cc, const VkCopyDescriptorSet* cs) {
    auto is_promoted_ubo_binding = [&](VkDescriptorSet ds, uint32_t b) -> bool { return ctx.is_promoted_ubo_binding(ds, b); };
    if (g_sm_cpu_prof_env) g_sm_cpu_prof.upd_ds_slow_n.fetch_add(1, std::memory_order_relaxed);
    std::vector<VkWriteDescriptorSet> mws(ws, ws + wc);
    std::vector<std::vector<VkDescriptorBufferInfo>> bis(wc);
    std::vector<std::vector<VkDescriptorImageInfo>> iis(wc);
    auto add_dag_buf_slow = [dev](SmDevice::SmDsMeta& dm, const SmDevice::SmDsBufRange& br) {
        if (dm.bufs_overflow) return;
        for (auto& e : dm.bufs) {
            if (e.binding == br.binding && !e.is_array && !br.is_array) {
                e = br;
                return;
            }
            if (e.binding == br.binding && e.buf == br.buf) {
                e.off = std::min(e.off, br.off);
                e.end = std::max(e.end, br.end);
                e.writable |= br.writable;
                e.is_dyn |= br.is_dyn;
                e.is_ubo |= br.is_ubo;
                e.is_array |= br.is_array;
                return;
            }
        }
        if (dm.bufs.size() >= 64u) { dm.bufs.clear(); dm.bufs_overflow = true; dev->any_ds_bufs_overflow.store(true, std::memory_order_relaxed); return; }
        dm.bufs.push_back(br);
    };
    bool any_dyn_wr = false, any_res_wr = false;
    for (uint32_t i = 0; i < wc; ++i) {
        bool was_promoted_ubo = false;
        if (mws[i].descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
            is_promoted_ubo_binding(mws[i].dstSet, mws[i].dstBinding)) {
            mws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            was_promoted_ubo = true;
        }
        bool was_input_att = (mws[i].descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
        if (was_input_att) mws[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        if (mws[i].descriptorType == VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
            const VkWriteDescriptorSetAccelerationStructureKHR* was = nullptr;
            for (const auto* pn = reinterpret_cast<const VkBaseInStructure*>(mws[i].pNext); pn; pn = pn->pNext) {
                if (pn->sType == VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR) {
                    was = reinterpret_cast<const VkWriteDescriptorSetAccelerationStructureKHR*>(pn);
                    break;
                }
            }
            bis[i].resize(mws[i].descriptorCount);
            for (uint32_t j = 0; j < mws[i].descriptorCount; ++j) {
                VkAccelerationStructureKHR as_h = (was && j < was->accelerationStructureCount && was->pAccelerationStructures)
                    ? was->pAccelerationStructures[j] : VK_NULL_HANDLE;
                bis[i][j] = sm_rt_get_as_desc_buf(dev, as_h);
            }
            mws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            mws[i].pNext = nullptr;
            mws[i].pBufferInfo = bis[i].data();
            continue;
        }
        VkDescriptorType dt = mws[i].descriptorType;
        bool is_buf = (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                       dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
        bool is_img = (dt == VK_DESCRIPTOR_TYPE_SAMPLER || dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                       dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || dt == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                       dt == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
        if (is_buf && mws[i].pBufferInfo && mws[i].descriptorCount > 0) {
            bis[i].assign(mws[i].pBufferInfo, mws[i].pBufferInfo + mws[i].descriptorCount);
            uint64_t bda0 = 0, rid0 = 0;
            VkDeviceSize bsz0 = 0;
            for (size_t k = 0; k < bis[i].size(); ++k) {
                auto& bi = bis[i][k];
                if (bi.buffer) {
                    auto* sb = from_h<SmBuffer>(bi.buffer);
                    if (!was_promoted_ubo &&
                        (dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)) {
                        sm_disable_idx_cache(dev, sb, "ssbo", bi.offset, bi.range);
                    }
                    if (k == 0) { bda0 = sb->bda_addr; bsz0 = sb->size; rid0 = sb->res_id; }
                    bi.buffer = sb->real_buf;
                } else { bi.buffer = VK_NULL_HANDLE; bi.offset = 0; bi.range = VK_WHOLE_SIZE; }
            }
            {
                bool wr = (!was_promoted_ubo &&
                           (dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC));
                bool is_dyn = (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
                bool is_ubo = (was_promoted_ubo || dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC);
                uint8_t is_arr = (mws[i].dstArrayElement > 0u || mws[i].descriptorCount > 1u) ? 1u : 0u;
                std::lock_guard<std::mutex> lk(dev->mtx);
                auto* dm = sm_get_or_alloc_ds_meta_locked(dev, mws[i].dstSet);
                if (dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC && mws[i].dstArrayElement == 0u && bis[i][0].buffer != VK_NULL_HANDLE) {
                    if (sm_record_ds_dyn_in_meta(dm, mws[i].dstBinding, {bis[i][0].buffer, bis[i][0].offset, rid0})) any_dyn_wr = true;
                }
                for (const auto& bi : bis[i]) {
                    if (bi.buffer == VK_NULL_HANDLE) continue;
                    VkDeviceSize bo = bi.offset;
                    VkDeviceSize be = (bi.range == VK_WHOLE_SIZE) ? UINT64_MAX : (bi.offset + bi.range);
                    add_dag_buf_slow(*dm, {bi.buffer, bo, be, mws[i].dstBinding, (uint8_t)(wr ? 1u : 0u), (uint8_t)(is_dyn ? 1u : 0u), (uint8_t)(is_ubo ? 1u : 0u), is_arr});
                }
                sm_sync_ds_fast_flags_locked(dev, mws[i].dstSet, dm);
                if (dev->rast.has_bindless && mws[i].dstArrayElement == 0u && mws[i].descriptorCount >= 1u &&
                    (was_promoted_ubo || dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || dt == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                     dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || dt == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)) {
                    SmDsResourceRec rec{};
                    rec.type = dt; rec.real_buf = bis[i][0].buffer; rec.bda_addr = bda0;
                    rec.base_off = bis[i][0].offset; rec.range = bis[i][0].range; rec.buf_size = bsz0;
                    rec.res_id = rid0;
                    if (sm_record_ds_res_in_meta(dm, mws[i].dstBinding, rec)) any_res_wr = true;
                }
            }
            mws[i].pBufferInfo = bis[i].data();
        }
        if (is_img && mws[i].pImageInfo && mws[i].descriptorCount > 0) {
            iis[i].assign(mws[i].pImageInfo, mws[i].pImageInfo + mws[i].descriptorCount);
            std::vector<SmImage*> touched;
            bool is_2d_view0 = true;
            bool is_3d_view0 = false;
            bool is_cube_view0 = false;
            bool is_cubearr_view0 = false;
            bool is_2darr_view0 = false;
            bool is_uint_view0 = false;
            uint64_t iv_rid0 = 0;
            SmImageView* sm_iv0 = nullptr;
            for (size_t idx_ii = 0; idx_ii < iis[i].size(); ++idx_ii) {
                auto& ii = iis[i][idx_ii];
                if (dt != VK_DESCRIPTOR_TYPE_SAMPLER) {
                    bool is_lin = false;
                    if (ii.imageView) {
                        auto* iv = from_h<SmImageView>(ii.imageView);
                        if (idx_ii == 0) {
                            sm_iv0 = iv;
                            is_2d_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_2D);
                            is_3d_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_3D);
                            is_cube_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_CUBE);
                            is_cubearr_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY);
                            is_2darr_view0 = (iv->view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY);
                            is_uint_view0 = (iv->is_stencil_view || sm_format_tbuf_kind(iv->format) == 1u);
                            iv_rid0 = iv->res_id;
                        }
                        if (iv->image) {
                            iv->image->ever_bound_in_ds = true;
                            is_lin = iv->is_stencil_view ? iv->image->stencil_linear_aliased : sm_img_always_general(iv->image);
                            touched.push_back(iv->image);
                        }
                        ii.imageView = iv->real_view;
                    }
                    ii.imageLayout = (is_lin || was_input_att) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(ii.imageLayout);
                }
            }
            const bool do_res_img = (dev->rast.has_bindless && mws[i].dstArrayElement == 0u && mws[i].descriptorCount >= 1u &&
                                     (dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || dt == VK_DESCRIPTOR_TYPE_SAMPLER));
            SmDsResourceRec img_rec{};
            if (do_res_img) {
                img_rec.type = dt; img_rec.real_view = iis[i][0].imageView; img_rec.real_samp = iis[i][0].sampler; img_rec.layout = iis[i][0].imageLayout;
                img_rec.res_id = iv_rid0;
                if (dt == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && is_2d_view0 && !is_uint_view0)
                    img_rec.bl_tex_idx = sm_bindless_reg_tex(dev, iis[i][0].imageView, iis[i][0].sampler, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_2d_view0 && !is_uint_view0)
                    img_rec.bl_img_idx = sm_iv0 ? sm_bindless_reg_img_view(dev, sm_iv0, iis[i][0].imageLayout)
                                                : sm_bindless_reg_img(dev, iis[i][0].imageView, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_2d_view0 && is_uint_view0)
                    img_rec.bl_uimg2d_idx = sm_bindless_reg_uimg2d(dev, iis[i][0].imageView, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_3d_view0 && !is_uint_view0)
                    img_rec.bl_img3d_idx = sm_bindless_reg_img3d(dev, iis[i][0].imageView, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_3d_view0 && is_uint_view0)
                    img_rec.bl_uimg3d_idx = sm_bindless_reg_uimg3d(dev, iis[i][0].imageView, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_2darr_view0 && !is_uint_view0)
                    img_rec.bl_img2darr_idx = sm_bindless_reg_img2darr(dev, iis[i][0].imageView, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_cube_view0 && !is_uint_view0)
                    img_rec.bl_cube_idx = sm_bindless_reg_cube(dev, iis[i][0].imageView, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && is_cubearr_view0 && !is_uint_view0)
                    img_rec.bl_cubearr_idx = sm_bindless_reg_cubearr(dev, iis[i][0].imageView, iis[i][0].imageLayout);
                else if (dt == VK_DESCRIPTOR_TYPE_SAMPLER)
                    img_rec.bl_samp_idx = sm_bindless_reg_samp(dev, iis[i][0].sampler);
            }
            if (do_res_img || dt == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE || !touched.empty()) {
                std::lock_guard<std::mutex> lk(dev->mtx);
                auto* dm = sm_get_or_alloc_ds_meta_locked(dev, mws[i].dstSet);
                if (do_res_img) {
                    if (dt == VK_DESCRIPTOR_TYPE_SAMPLER && iis[i][0].sampler != VK_NULL_HANDLE) {
                        auto sit = dev->live_samp_id.find(iis[i][0].sampler);
                        img_rec.res_id = (sit != dev->live_samp_id.end()) ? sit->second : 0ULL;
                    }
                    if (sm_record_ds_res_in_meta(dm, mws[i].dstBinding, img_rec)) any_res_wr = true;
                }
                if (dt == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) dm->has_storage_img = true;
                if (!dm->imgs_overflow) {
                    for (SmImage* img : touched) {
                        if (std::find(dm->imgs.begin(), dm->imgs.end(), img) == dm->imgs.end()) {
                            if (dm->imgs.size() >= 64u) { dm->imgs.clear(); dm->imgs_overflow = true; dev->any_ds_imgs_overflow.store(true, std::memory_order_relaxed); break; }
                            dm->imgs.push_back(img);
                        }
                    }
                }
                sm_sync_ds_fast_flags_locked(dev, mws[i].dstSet, dm);
            }
            mws[i].pImageInfo = iis[i].data();
        }
        if (dt == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER && mws[i].pTexelBufferView && mws[i].descriptorCount > 0) {
            const bool do_tbuf_res = (mws[i].descriptorCount >= 1u && dev->rast.has_bindless_tbuf && mws[i].dstArrayElement == 0u);
            std::lock_guard<std::mutex> lk(dev->mtx);
            auto* dm = sm_get_or_alloc_ds_meta_locked(dev, mws[i].dstSet);
            uint8_t is_arr = (mws[i].dstArrayElement > 0u || mws[i].descriptorCount > 1u) ? 1u : 0u;
            for (uint32_t k = 0; k < mws[i].descriptorCount; ++k) {
                VkBufferView bv = mws[i].pTexelBufferView[k];
                if (bv == VK_NULL_HANDLE) continue;
                auto it = dev->buf_view_meta.find(bv);
                if (it != dev->buf_view_meta.end() && it->second.buf && it->second.buf->real_buf != VK_NULL_HANDLE) {
                    add_dag_buf_slow(*dm, {it->second.buf->real_buf, it->second.off, it->second.end, mws[i].dstBinding, 0u, 0u, 0u, is_arr});
                }
            }
            sm_sync_ds_fast_flags_locked(dev, mws[i].dstSet, dm);
            if (do_tbuf_res) {
                SmDsResourceRec tbrec{};
                VkBufferView bv0 = mws[i].pTexelBufferView[0];
                tbrec.type = dt; tbrec.real_bview = bv0;
                if (bv0 != VK_NULL_HANDLE) {
                    tbrec.bl_tbuf_idx = sm_bindless_reg_tbuf_locked(dev, bv0, tbrec.bl_tbuf_kind, &tbrec.res_id);
                }
                if (sm_record_ds_res_in_meta(dm, mws[i].dstBinding, tbrec)) any_res_wr = true;
            }
        }
        if (dt == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER && mws[i].pTexelBufferView && mws[i].descriptorCount > 0) {
            uint8_t is_arr = (mws[i].dstArrayElement > 0u || mws[i].descriptorCount > 1u) ? 1u : 0u;
            for (uint32_t k = 0; k < mws[i].descriptorCount; ++k) {
                VkBufferView bv = mws[i].pTexelBufferView[k];
                if (bv != VK_NULL_HANDLE) {
                    SmBuffer* sb = nullptr;
                    {
                        std::lock_guard<std::mutex> lk(dev->mtx);
                        auto it = dev->buf_view_meta.find(bv);
                        if (it != dev->buf_view_meta.end()) {
                            sb = it->second.buf;
                            if (sb && sb->real_buf != VK_NULL_HANDLE) {
                                auto* dm = sm_get_or_alloc_ds_meta_locked(dev, mws[i].dstSet);
                                add_dag_buf_slow(*dm, {sb->real_buf, it->second.off, it->second.end, mws[i].dstBinding, 1u, 0u, 0u, is_arr});
                                sm_sync_ds_fast_flags_locked(dev, mws[i].dstSet, dm);
                            }
                        }
                    }
                    if (sb) sm_disable_idx_cache(dev, sb, "stex");
                }
            }
        }
    }
    if (cc > 0 && cs) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        VkDescriptorSet prev_ss = VK_NULL_HANDLE, prev_ds = VK_NULL_HANDLE;
        uint32_t prev_sb = UINT32_MAX, prev_db = UINT32_MAX;
        for (uint32_t c = 0; c < cc; ++c) {
            const auto* sm = sm_find_ds_meta_locked(dev, cs[c].srcSet);
            if (!sm) continue;
            auto* dm = sm_get_or_alloc_ds_meta_locked(dev, cs[c].dstSet);
            bool same_pair = (cs[c].srcSet == prev_ss && cs[c].dstSet == prev_ds);
            bool same_bind = (same_pair && cs[c].srcBinding == prev_sb && cs[c].dstBinding == prev_db);
            prev_ss = cs[c].srcSet; prev_ds = cs[c].dstSet;
            prev_sb = cs[c].srcBinding; prev_db = cs[c].dstBinding;
            if (!same_pair) {
                if (sm->has_storage_img) dm->has_storage_img = true;
                if (sm->imgs_overflow) {
                    dm->imgs.clear(); dm->imgs_overflow = true; dev->any_ds_imgs_overflow.store(true, std::memory_order_relaxed);
                } else if (!dm->imgs_overflow) {
                    for (SmImage* im : sm->imgs) {
                        if (std::find(dm->imgs.begin(), dm->imgs.end(), im) == dm->imgs.end()) {
                            if (dm->imgs.size() >= 64u) { dm->imgs.clear(); dm->imgs_overflow = true; dev->any_ds_imgs_overflow.store(true, std::memory_order_relaxed); break; }
                            dm->imgs.push_back(im);
                        }
                    }
                }
            }
            if (!same_bind) {
                if (sm->bufs_overflow) {
                    dm->bufs.clear(); dm->bufs_overflow = true; dev->any_ds_bufs_overflow.store(true, std::memory_order_relaxed);
                } else if (!dm->bufs_overflow) {
                    for (auto br : sm->bufs) {
                        if (br.binding == cs[c].srcBinding) {
                            br.binding = cs[c].dstBinding;
                            if (cs[c].dstArrayElement > 0u || cs[c].descriptorCount > 1u) br.is_array = 1u;
                            add_dag_buf_slow(*dm, br);
                            if (dm->bufs_overflow) break;
                        }
                    }
                }
            }
            sm_sync_ds_fast_flags_locked(dev, cs[c].dstSet, dm);
            if (dev->rast.has_bindless && cs[c].srcArrayElement == 0u && cs[c].dstArrayElement == 0u && cs[c].descriptorCount >= 1u) {
                for (const auto& e : sm->res) {
                    if (e.binding == cs[c].srcBinding) {
                        if (sm_record_ds_res_in_meta(dm, cs[c].dstBinding, e.rec)) any_res_wr = true;
                        break;
                    }
                }
                for (const auto& e : sm->dyn) {
                    if (e.binding == cs[c].srcBinding) {
                        if (sm_record_ds_dyn_in_meta(dm, cs[c].dstBinding, e.rec)) any_dyn_wr = true;
                        break;
                    }
                }
            }
        }
    }
    if (any_res_wr && dev->rast.has_bindless) dev->ds_res_gen.fetch_add(1, std::memory_order_release);
    if (any_dyn_wr) dev->ds_dyn_ubo_gen.fetch_add(1, std::memory_order_release);
    {
        SmCpuScope _cs_udr(g_sm_cpu_prof.upd_ds_real_ns);
        dev->fn.UpdateDescriptorSets(dev->real_dev, wc, mws.data(), cc, cs);
    }
}

VKAPI_ATTR void VKAPI_CALL sm_UpdateDescriptorSets(VkDevice d, uint32_t wc, const VkWriteDescriptorSet* ws, uint32_t cc, const VkCopyDescriptorSet* cs) {
    auto* dev = reinterpret_cast<SmDevice*>(d);

    if (__builtin_expect(wc == 0u && cc > 0u && cs != nullptr && !g_sm_calllog_enabled, 1)) {
        if (sm_update_ds_try_copy_only_fast(dev, cc, cs)) return;
    }
    if (__builtin_expect(wc >= 1u && wc <= 16u && cc == 0u && ws != nullptr && !g_sm_calllog_enabled, 1)) {
        if (sm_update_ds_try_bindless16_fast(dev, wc, ws)) return;
    }

    SmCpuScope _cs_uds(g_sm_cpu_prof.upd_ds_ns, &g_sm_cpu_prof.upd_ds_n);
    if (__builtin_expect(g_sm_calllog_enabled, 0) && ((wc > 0u && ws) || (cc > 0u && cs))) {
        sm_calllog_on_update_ds(wc, ws, cc, cs);
    }

    SmDsLookupCtx ctx{};
    ctx.dev = dev;
    ctx.any_ubo_arr = dev->has_ubo_arr_sets.load(std::memory_order_acquire);

    bool fast_ok = (wc <= 128u);
    for (uint32_t i = 0u; fast_ok && i < wc; ++i) {
        if (ws[i].descriptorCount > 1u) fast_ok = false;
    }
    if (fast_ok) {
        sm_update_ds_stack_fast(dev, ctx, wc, ws, cc, cs);
        return;
    }
    sm_update_ds_heap_slow(dev, ctx, wc, ws, cc, cs);
}
