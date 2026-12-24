// Part of libsmrast_replay (exec_descriptors)
#include "smrast/replay/replay_engine.h"

namespace smrast::replay {

bool VkReplayEngine::exec_op_descriptors(uint8_t op, Cursor& c, const std::string& pool_dir, const ZstdDec& zstd, uint64_t fid) {
    switch (op) {
    case SMCL_OP_ALLOC_DS:
    case SMCL_OP_ALLOC_DS_V2: {
        const size_t snap_op_start = c.off;
        uint64_t dsid = c.u64(), dslid = c.u64();
        uint32_t var_cnt = (op == SMCL_OP_ALLOC_DS_V2) ? c.u32() : 0u;
        if (!sync_mode) {
            uint64_t ret_sq = (slots[cur_slot].cb_used > 0u) ? (global_submit_seq + 1ull) : global_submit_seq;
            uint64_t ret_lane[3] = {lane_done_val[0], lane_done_val[1], lane_done_val[2]};
            bool needs_drain = (mq_reorderer.pending_count() > 0u || !pending_v2_commits.empty() ||
                                dag_tracker.unresolved_count() > 0u);
            if (seen_mq) {
                for (uint32_t l = 0u; l < 3u; ++l) {
                    if (!mq_inflight[l].empty() && !lane_done_sem[l]) needs_drain = true;
                }
                if (coal_active && coal_lane < 3u) {
                    if (coal_cand_lane_val > 0ull) {
                        if (coal_cand_lane_val > ret_lane[coal_lane]) ret_lane[coal_lane] = coal_cand_lane_val;
                    } else {
                        needs_drain = true;
                    }
                }
            }
            auto bit = bound_non_uab_ds.find(dsid);
            if (bit != bound_non_uab_ds.end()) {
                if (bit->second.single_q_seq > ret_sq) ret_sq = bit->second.single_q_seq;
                for (uint32_t l = 0u; l < 3u; ++l) {
                    if (bit->second.mq_lane_val[l] > ret_lane[l]) ret_lane[l] = bit->second.mq_lane_val[l];
                }
            }
            ds_recycler.retire_live(dsid, ret_sq, ret_lane, needs_drain);
        }
        auto mit = dsl_metas.find(dslid);
        const bool recycle_eligible = (!sync_mode && var_cnt == 0u && mit != dsl_metas.end() &&
                                       !mit->second.is_uab && !mit->second.is_host_only && !mit->second.has_mutable &&
                                       !mit->second.has_var_cnt && !mit->second.has_inline_uniform);
        VkDescriptorSet ds = VK_NULL_HANDLE;
        if (recycle_eligible) {
            uint64_t rh = ds_recycler.try_pop_free(dslid);
            if (rh == 0ull && ds_recycler.retired_count() > 0u && !device_lost && !sync_faulted &&
                ds_recycle_last_poll_frame != replay_frame_seq) {
                ds_recycle_last_poll_frame = replay_frame_seq;
                if (seen_mq) {
                    for (uint8_t l = 0u; l < 3u; ++l) {
                        if (!mq_inflight[l].empty()) reap_mq_slot(l);
                    }
                }
                reap_ds_recycler();
                rh = ds_recycler.try_pop_free(dslid);
            }
            if (rh != 0ull) ds = reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(rh));
        }
        if (!ds) ds = alloc_ds(dslid, var_cnt);
        if (ds) {
            dss[dsid] = ds;
            bound_non_uab_ds.erase(dsid);
            uab_slot_write_gen.erase(dsid);
            ds_is_uab[dsid] = (mit != dsl_metas.end() && mit->second.is_uab);
            ds_is_uab_uwp[dsid] = (mit != dsl_metas.end() && mit->second.is_uab_uwp);
            ds_to_dsl[dsid] = dslid;
            ds_slot_views.erase(dsid);
            if (!compat_ds_cache.empty()) compat_ds_cache.erase(dsid);
            if (recycle_eligible) {
                ds_recycler.track_live(dsid, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ds)), dslid);
            }
            if (!sync_mode && ds_rename_enabled()) ds_renamer.on_alloc(dsid, dslid, var_cnt);
            if (__builtin_expect(snapshot_recording && c.ok, 0)) {
                snap_tracker.record_create(SnapObjKind::DescriptorSet, dsid, op, c.p + snap_op_start, c.off - snap_op_start, {{SnapObjKind::Dsl, dslid}});
                snap_tracker.clear_ds(dsid);
            }
        }
        break;
    }
    case SMCL_OP_UPDATE_DS: {
        auto dt0 = std::chrono::steady_clock::now();
        const double pw0 = prof_wait_ms;
        uint32_t wc = c.u32();
        scratch_ws.clear();
        scratch_w_dsids.clear();
        scratch_wrefs.clear();
        scratch_bis.clear();
        scratch_iis.clear();
        scratch_tvs.clear();
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
        scratch_as.clear();
        scratch_as_w.clear();
#endif
        scratch_mutated_ds.clear();
        scratch_mutated_uab_prev_ds.clear();
        const bool post_final_submit_w = (!cur_exec_is_init && cur_frame_last_submit_off > 0u && c.off > cur_frame_last_submit_off);
        const uint32_t cur_uab_gen = cur_exec_is_init
            ? 1u
            : static_cast<uint32_t>(uab_write_consumer_epoch(replay_frame_seq, post_final_submit_w));
        const bool track_uab = !sync_mode;
        bool need_uab_f2_wait_w = false;
        uint64_t last_w_dsid = UINT64_MAX;
        VkDescriptorSet last_w_ds = VK_NULL_HANDLE;
        bool last_w_uab = false;
        bool last_w_is_uab_raw = false;
        bool last_w_uab_uwp = false;
        const DsBindEpoch* last_w_bound = nullptr;
        bool last_w_added_full = false, last_w_added_prev = false;
        for (uint32_t i = 0; i < wc; ++i) {
            uint64_t dsid = c.u64();
            if (dsid != last_w_dsid) {
                last_w_dsid = dsid;
                auto dit = dss.find(dsid);
                last_w_ds = (dit != dss.end()) ? dit->second : VK_NULL_HANDLE;
                last_w_is_uab_raw = is_ds_uab(dsid);
                last_w_uab_uwp = last_w_is_uab_raw && is_ds_uab_uwp(dsid);
                last_w_uab = track_uab && last_w_is_uab_raw;
                last_w_bound = nullptr;
                if (!sync_mode && !bound_non_uab_ds.empty()) {
                    auto bit = bound_non_uab_ds.find(dsid);
                    if (bit != bound_non_uab_ds.end()) last_w_bound = &bit->second;
                }
                last_w_added_full = last_w_added_prev = false;
            }
            uint32_t b = c.u32(), ae = c.u32(), dc = c.u32(), dt = c.u32();
            if (last_w_uab && dc > 0u) {
                if (last_w_bound && !last_w_added_full) {
                    static bool uab_prev_only = (getenv("SMRAST_UAB_PREV_ONLY") != nullptr && atoi(getenv("SMRAST_UAB_PREV_ONLY")) != 0);
                    if (cur_exec_is_init) {
                        scratch_mutated_ds.push_back(dsid);
                        last_w_added_full = true;
                    } else if (last_w_uab_uwp && !uab_prev_only) {
                        const bool out_of_range = (ae > kMaxTrackedUabSlots || dc > kMaxTrackedUabSlots - ae);
                        uint32_t max_g = 0u;
                        if (!out_of_range) {
                            if (const auto* dv = uab_find_gen_vec(dsid, b)) {
                                const size_t end = std::min<size_t>(dv->size(), (size_t)ae + dc);
                                for (size_t si = ae; si < end; ++si) {
                                    const uint32_t g = (*dv)[si];
                                    if (g > max_g) max_g = g;
                                }
                            }
                        }
                        const UabWaitKind wk = classify_uab_slot_write_hazard(max_g, cur_uab_gen, out_of_range, post_final_submit_w, last_w_bound->cur_frame_seq == replay_frame_seq);
                        if (wk == UabWaitKind::CurFrame) {
                            scratch_mutated_ds.push_back(dsid);
                            last_w_added_full = true;
                        } else if (wk == UabWaitKind::PrevFrame) {
                            if (!last_w_added_prev) {
                                scratch_mutated_uab_prev_ds.push_back(dsid);
                                last_w_added_prev = true;
                            }
                        } else if (wk == UabWaitKind::FrameMinus2) {
                            need_uab_f2_wait_w = true;
                        }
                    } else {
                        const bool same_frame_bound = (last_w_bound->cur_frame_seq == replay_frame_seq);
                        if (!uab_prev_only && (!same_frame_bound || uab_range_written_this_frame(dsid, b, ae, dc, cur_uab_gen))) {
                            scratch_mutated_ds.push_back(dsid);
                            last_w_added_full = true;
                        } else if (!last_w_added_prev) {
                            scratch_mutated_uab_prev_ds.push_back(dsid);
                            last_w_added_prev = true;
                        }
                    }
                }
                uab_mark_range_written(dsid, b, ae, dc, cur_uab_gen);
            } else if (last_w_bound && !last_w_added_full) {
                scratch_mutated_ds.push_back(dsid);
                last_w_added_full = true;
            }
            uint8_t kind = c.u8();
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = last_w_ds; w.dstBinding = b; w.dstArrayElement = ae;
            w.descriptorCount = dc; w.descriptorType = (VkDescriptorType)dt;
            size_t ref_off = 0;
            bool has_payload = false;
            if (kind == 1) {
                ref_off = scratch_bis.size();
                scratch_bis.resize(ref_off + dc);
                std::vector<SmDsBufBinding>* db_vec = nullptr;
                const bool sync_taint_b = (taint_ready && dsid && taint_bound_ds_ids.count(dsid) != 0u);
                if (asset_tag_active && (!asset_index.empty() || smas02_index.is_open()) && dsid && dc > 0u) {
                    db_vec = &ds_bufs[dsid][b];
                    if (db_vec->size() < (size_t)ae + dc) db_vec->resize((size_t)ae + dc);
                }
                for (uint32_t k = 0; k < dc; ++k) {
                    uint64_t r_b = c.u64();
                    VkBuffer lb = r_b ? lookup(bufs, r_b) : VK_NULL_HANDLE;
                    uint64_t bo = c.u64(), br = c.u64();
                    if (__builtin_expect(snapshot_recording && last_w_ds != VK_NULL_HANDLE, 0)) {
                        snap_tracker.record_ds_write(dsid, b, ae + k, {1u, dt, r_b, bo, br});
                    }
                    if (db_vec) {
                        (*db_vec)[(size_t)ae + k] = {r_b, bo, br};
                        if (sync_taint_b) taint_sync_buf_slot(ae + k, (*db_vec)[(size_t)ae + k]);
                    }
                    auto& bi = scratch_bis[ref_off + k];
                    if (lb) { bi.buffer = lb; bi.offset = bo; bi.range = br; }
                    else if (r_b == 0 && has_null_desc) { bi.buffer = VK_NULL_HANDLE; bi.offset = 0; bi.range = VK_WHOLE_SIZE; }
                    else { if (r_b) stat_missing_handle++; bi.buffer = dummy_buf; bi.offset = 0; bi.range = 256; }
                }
                has_payload = true;
            } else if (kind == 2) {
                ref_off = scratch_iis.size();
                scratch_iis.resize(ref_off + dc);
                CowPagedU64* ds_arr = nullptr;
                const bool sync_taint_i = (taint_ready && dsid && w.descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER && taint_bound_ds_ids.count(dsid) != 0u);
                if (asset_tag_active && dsid && w.descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER && dc > 0u) {
                    tap_snapshot_ds_before_mutate(dsid);
                    ds_arr = &ds_img_views.get_or_emplace(dsid).get_or_add(b);
                }
                for (uint32_t k = 0; k < dc; ++k) {
                    uint64_t r_s = c.u64(), r_v = c.u64();
                    if (ds_arr) {
                        ds_arr->set((size_t)ae + k, r_v);
                        if (sync_taint_i) taint_sync_img_slot(ae + k, r_v);
                    }
                    VkSampler ls = r_s ? lookup(samps, r_s) : VK_NULL_HANDLE;
                    VkImageView lv = r_v ? lookup(views, r_v) : VK_NULL_HANDLE;
                    VkImageLayout lay = (VkImageLayout)c.u32();
                    if (__builtin_expect(snapshot_recording && last_w_ds != VK_NULL_HANDLE, 0)) {
                        snap_tracker.record_ds_write(dsid, b, ae + k, {2u, dt, r_s, r_v, (uint64_t)(uint32_t)lay});
                    }
                    if (asset_tag_active && r_v &&
                        (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                         (lay == VK_IMAGE_LAYOUT_GENERAL && w.descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER))) {
                        auto v2i = view_to_img_id.find(r_v);
                        if (v2i != view_to_img_id.end()) {
                            auto imit = img_metas.find(v2i->second);
                            if (imit != img_metas.end() &&
                                (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                                 ((imit->second.orig_usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u &&
                                  (imit->second.write_ops & 1u) == 0u))) {
                                mark_img_write_ops(v2i->second, imit->second, (1u << 5u));
                            }
                        }
                    }
                    if (r_v && !lv) stat_missing_handle++;
                    auto& ii = scratch_iis[ref_off + k];
                    if (w.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER) {
                        ii.sampler = ls ? ls : dummy_samp;
                        ii.imageView = VK_NULL_HANDLE;
                    } else if (w.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
                        ii.sampler = ls ? ls : dummy_samp;
                        ii.imageView = lv ? lv : ((r_v == 0 && has_null_desc) ? VK_NULL_HANDLE : dummy_view);
                    } else {
                        ii.sampler = VK_NULL_HANDLE;
                        ii.imageView = lv ? lv : ((r_v == 0 && has_null_desc) ? VK_NULL_HANDLE : dummy_view);
                    }
                    ii.imageLayout = (lay == VK_IMAGE_LAYOUT_UNDEFINED) ? VK_IMAGE_LAYOUT_GENERAL : lay;
                    if (r_v != 0ull && dc <= 16u && (ae + k) < 64u && !last_w_is_uab_raw &&
                        (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                         w.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                         w.descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) {
                        ds_slot_views[dsid][(static_cast<uint64_t>(b) << 32u) | (ae + k)] = {w.descriptorType, r_v, r_s, ii.imageLayout};
                        compat_ds_cache.erase(dsid);
                    }
                }
                has_payload = true;
            } else if (kind == 3) {
                ref_off = scratch_tvs.size();
                scratch_tvs.resize(ref_off + dc);
                for (uint32_t k = 0; k < dc; ++k) {
                    uint64_t r_bv = c.u64();
                    if (__builtin_expect(snapshot_recording && last_w_ds != VK_NULL_HANDLE, 0)) {
                        snap_tracker.record_ds_write(dsid, b, ae + k, {3u, dt, r_bv, 0ull, 0ull});
                    }
                    VkBufferView lbv = r_bv ? lookup(bviews, r_bv) : VK_NULL_HANDLE;
                    if (r_bv && !lbv) stat_missing_handle++;
                    scratch_tvs[ref_off + k] = lbv ? lbv : ((r_bv == 0 && has_null_desc) ? VK_NULL_HANDLE : dummy_bview);
                    if (r_bv != 0ull && dc <= 16u && (ae + k) < 64u && !last_w_is_uab_raw &&
                        (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER ||
                         w.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER)) {
                        ds_slot_views[dsid][(static_cast<uint64_t>(b) << 32u) | (ae + k)] = {w.descriptorType, r_bv, 0ull, VK_IMAGE_LAYOUT_UNDEFINED};
                        compat_ds_cache.erase(dsid);
                    }
                }
                has_payload = true;
            } else if (kind == 4) {
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                size_t as_off = scratch_as.size();
                scratch_as.resize(as_off + dc);
                bool any_valid = false;
                for (uint32_t k = 0; k < dc; ++k) {
                    uint64_t r_as = c.u64();
                    if (__builtin_expect(snapshot_recording && last_w_ds != VK_NULL_HANDLE, 0)) {
                        snap_tracker.record_ds_write(dsid, b, ae + k, {4u, dt, r_as, 0ull, 0ull});
                    }
                    VkAccelerationStructureKHR las = r_as ? lookup(asses, r_as) : VK_NULL_HANDLE;
                    scratch_as[as_off + k] = las;
                    if (las) any_valid = true;
                }
                if (has_as && dc > 0 && (any_valid || has_null_desc)) {
                    ref_off = scratch_as_w.size();
                    scratch_as_w.push_back({VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR, nullptr, dc, (const VkAccelerationStructureKHR*)(uintptr_t)as_off});
                    has_payload = true;
                }
#else
                c.bytes(dc * 8u);
#endif
            } else if (__builtin_expect(snapshot_recording, 0)) {
                if (snap_unsupported_reason.empty()) {
                    snap_unsupported_reason = "unsupported UPDATE_DS descriptor kind=" + std::to_string((unsigned)kind);
                }
            }
            if (w.dstSet && dc > 0 && has_payload) {
                scratch_ws.push_back(w);
                scratch_w_dsids.push_back(dsid);
                scratch_wrefs.push_back({kind, ref_off});
            }
        }
        // Resolve flat pointers after all vector resizes are complete
        for (size_t k = 0; k < scratch_ws.size(); ++k) {
            auto& w = scratch_ws[k];
            const auto& r = scratch_wrefs[k];
            if (r.kind == 1) w.pBufferInfo = scratch_bis.data() + r.off;
            else if (r.kind == 2) w.pImageInfo = scratch_iis.data() + r.off;
            else if (r.kind == 3) w.pTexelBufferView = scratch_tvs.data() + r.off;
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
            else if (r.kind == 4) {
                auto& aw = scratch_as_w[r.off];
                aw.pAccelerationStructures = scratch_as.data() + (size_t)(uintptr_t)aw.pAccelerationStructures;
                w.pNext = &aw;
            }
#endif
        }
        static bool mq_sync_ds = (getenv("SMRAST_MQ_SYNC_DS") != nullptr && atoi(getenv("SMRAST_MQ_SYNC_DS")) != 0);
        if (seen_mq && mq_sync_ds && !scratch_ws.empty()) {
            flush_mq_uploads();
            wait_resolved_mq_lanes();
        } else {
            if (!scratch_mutated_ds.empty()) resolve_or_rename_ds_hazards(false);
            if (!scratch_mutated_uab_prev_ds.empty()) resolve_ds_hazards(scratch_mutated_uab_prev_ds, /*prev_frame_only=*/true);
            if (need_uab_f2_wait_w) {
                const uint64_t wm_target = uab_watermark_target_frame(replay_frame_seq, post_final_submit_w);
                if (wm_target > 0ull) wait_frame_epoch_watermark(wm_target);
            }
        }
        if (!scratch_ws.empty()) {
            UpdateDescriptorSets(dev, (uint32_t)scratch_ws.size(), scratch_ws.data(), 0, nullptr);
            if (!sync_mode && ds_rename_enabled()) {
                for (size_t k = 0u; k < scratch_ws.size(); ++k) {
                    const uint64_t wd = scratch_w_dsids[k];
                    const auto& w = scratch_ws[k];
                    if (const DsInitSet* dm = ds_renamer.find_meta(wd)) {
                        if (!dm->non_renameable) {
                            auto mit = dsl_metas.find(dm->dsl_id);
                            if (mit != dsl_metas.end() &&
                                mit->second.fits_binding(w.dstBinding, w.dstArrayElement, w.descriptorCount, dm->var_cnt)) {
                                ds_renamer.record_write(wd, w.dstBinding, w.dstArrayElement, w.descriptorCount);
                            } else {
                                ds_renamer.mark_non_renameable(wd);
                            }
                        }
                    }
                }
            }
        }
        { const double _de = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dt0).count() - (prof_wait_ms - pw0); if (_de > 0.0) prof_ds_ms += _de; }
        break;
    }
    case SMCL_OP_COPY_DS: {
        auto dt0 = std::chrono::steady_clock::now();
        const double pw0 = prof_wait_ms;
        uint32_t cc = c.u32();
        scratch_cps.clear();
        scratch_cps.reserve(cc);
        scratch_cp_dst_dsids.clear();
        scratch_cp_dst_dsids.reserve(cc);
        scratch_mutated_ds.clear();
        scratch_mutated_uab_prev_ds.clear();
        const bool post_final_submit_cp = (!cur_exec_is_init && cur_frame_last_submit_off > 0u && c.off > cur_frame_last_submit_off);
        const uint32_t cur_uab_gen = cur_exec_is_init
            ? 1u
            : static_cast<uint32_t>(uab_write_consumer_epoch(replay_frame_seq, post_final_submit_cp));
        const bool track_uab = !sync_mode;
        bool need_uab_f2_wait_cp = false;
        struct CopyDstCache {
            uint64_t id = UINT64_MAX;
            VkDescriptorSet ds = VK_NULL_HANDLE;
            bool is_uab_raw = false;
            bool is_uab_uwp = false;
            bool is_uab = false;
            const DsBindEpoch* bound = nullptr;
            bool added_full = false;
            bool added_prev = false;
            uint32_t gen_binding = UINT32_MAX;
            std::vector<uint32_t>* gen_vec = nullptr;
        };
        struct CopySrcCache {
            uint64_t id = UINT64_MAX;
            VkDescriptorSet ds = VK_NULL_HANDLE;
            bool is_uab_raw = false;
        };
        CopyDstCache dst_cache[4];
        uint32_t dst_evict = 0u;
        CopySrcCache src_cache[4];
        uint32_t src_evict = 0u;
        // Dedup sets if >4 distinct dstSets occur in one COPY_DS batch
        auto push_unique = [](std::vector<uint64_t>& vec, uint64_t id) {
            for (uint64_t v : vec) if (v == id) return;
            vec.push_back(id);
        };
        static bool uab_prev_only_cp = (getenv("SMRAST_UAB_PREV_ONLY") != nullptr && atoi(getenv("SMRAST_UAB_PREV_ONLY")) != 0);
        for (uint32_t i = 0; i < cc; ++i) {
            VkCopyDescriptorSet cp{VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET};
            uint64_t src_id = c.u64();
            CopySrcCache* sce = nullptr;
            for (uint32_t ci = 0u; ci < 4u; ++ci) {
                if (src_cache[ci].id == src_id) { sce = &src_cache[ci]; break; }
            }
            if (!sce) {
                sce = &src_cache[src_evict++ & 3u];
                sce->id = src_id;
                sce->ds = lookup(dss, src_id);
                sce->is_uab_raw = is_ds_uab(src_id);
            }
            cp.srcSet = sce->ds;
            cp.srcBinding = c.u32();
            cp.srcArrayElement = c.u32();
            uint64_t dst_id = c.u64();
            CopyDstCache* dce = nullptr;
            for (uint32_t ci = 0u; ci < 4u; ++ci) {
                if (dst_cache[ci].id == dst_id) { dce = &dst_cache[ci]; break; }
            }
            if (!dce) {
                dce = &dst_cache[dst_evict++ & 3u];
                dce->id = dst_id;
                dce->ds = (dst_id == src_id) ? sce->ds : lookup(dss, dst_id);
                dce->is_uab_raw = (dst_id == src_id) ? sce->is_uab_raw : is_ds_uab(dst_id);
                dce->is_uab_uwp = dce->is_uab_raw && is_ds_uab_uwp(dst_id);
                dce->is_uab = track_uab && dce->is_uab_raw;
                dce->bound = nullptr;
                if (!sync_mode && !bound_non_uab_ds.empty()) {
                    auto bit = bound_non_uab_ds.find(dst_id);
                    if (bit != bound_non_uab_ds.end()) dce->bound = &bit->second;
                }
                dce->added_full = false;
                dce->added_prev = false;
                dce->gen_binding = UINT32_MAX;
                dce->gen_vec = nullptr;
            }
            cp.dstSet = dce->ds;
            cp.dstBinding = c.u32();
            cp.dstArrayElement = c.u32();
            cp.descriptorCount = c.u32();
            if (dce->is_uab && cp.descriptorCount > 0u) {
                const bool in_range = (cp.dstArrayElement <= kMaxTrackedUabSlots &&
                                       cp.descriptorCount <= kMaxTrackedUabSlots - cp.dstArrayElement);
                std::vector<uint32_t>* dv = nullptr;
                if (in_range) {
                    if (dce->gen_binding != cp.dstBinding || !dce->gen_vec) {
                        dce->gen_vec = &uab_slot_write_gen[dst_id][cp.dstBinding];
                        dce->gen_binding = cp.dstBinding;
                    }
                    dv = dce->gen_vec;
                }
                if (dce->bound && !dce->added_full) {
                    if (cur_exec_is_init) {
                        push_unique(scratch_mutated_ds, dst_id);
                        dce->added_full = true;
                    } else if (dce->is_uab_uwp && !uab_prev_only_cp) {
                        uint32_t max_g = 0u;
                        if (in_range && dv) {
                            const size_t end = std::min<size_t>(dv->size(), (size_t)cp.dstArrayElement + cp.descriptorCount);
                            const uint32_t* dp = dv->data();
                            for (size_t si = cp.dstArrayElement; si < end; ++si) {
                                const uint32_t g = dp[si];
                                if (g > max_g) max_g = g;
                            }
                        }
                        const UabWaitKind wk = classify_uab_slot_write_hazard(max_g, cur_uab_gen, !in_range, post_final_submit_cp, dce->bound->cur_frame_seq == replay_frame_seq);
                        if (wk == UabWaitKind::CurFrame) {
                            push_unique(scratch_mutated_ds, dst_id);
                            dce->added_full = true;
                        } else if (wk == UabWaitKind::PrevFrame) {
                            if (!dce->added_prev) {
                                push_unique(scratch_mutated_uab_prev_ds, dst_id);
                                dce->added_prev = true;
                            }
                        } else if (wk == UabWaitKind::FrameMinus2) {
                            need_uab_f2_wait_cp = true;
                        }
                    } else {
                        const bool same_frame_bound = (dce->bound->cur_frame_seq == replay_frame_seq);
                        bool written_this_frame = !in_range;
                        if (!written_this_frame && same_frame_bound && dv) {
                            const size_t end = std::min<size_t>(dv->size(), (size_t)cp.dstArrayElement + cp.descriptorCount);
                            for (size_t si = cp.dstArrayElement; si < end; ++si) {
                                if ((*dv)[si] == cur_uab_gen) { written_this_frame = true; break; }
                            }
                        }
                        if (!uab_prev_only_cp && (!same_frame_bound || written_this_frame)) {
                            push_unique(scratch_mutated_ds, dst_id);
                            dce->added_full = true;
                        } else if (!dce->added_prev) {
                            push_unique(scratch_mutated_uab_prev_ds, dst_id);
                            dce->added_prev = true;
                        }
                    }
                }
                if (sce->is_uab_raw) {
                    // Propagate original authoring generation across UAB-to-UAB heap mirrors (e.g. vkd3d ping-pong sync)
                    // so stale mirrored slots are not treated as freshly written this frame.
                    uab_copy_range_gen(src_id, cp.srcBinding, cp.srcArrayElement,
                                       dst_id, cp.dstBinding, cp.dstArrayElement, cp.descriptorCount);
                } else if (dv) {
                    const size_t need = (size_t)cp.dstArrayElement + cp.descriptorCount;
                    if (dv->size() < need) {
                        dv->resize(std::max<size_t>(need, std::min<size_t>(kMaxTrackedUabSlots, dv->size() ? dv->size() * 2u : 1024u)), 0u);
                    }
                    uint32_t* dp = dv->data();
                    for (size_t si = cp.dstArrayElement; si < need; ++si) dp[si] = cur_uab_gen;
                }
            } else if (dce->bound && !dce->added_full) {
                push_unique(scratch_mutated_ds, dst_id);
                dce->added_full = true;
            }
            if (asset_tag_active && cp.descriptorCount > 0u) {
                if (const CowDsBindings* sb = ds_img_views.find(src_id)) {
                    if (const CowPagedU64* sv = sb->find(cp.srcBinding)) {
                        // Copy source slice before mutating ds_img_views (avoids self-alias UB)
                        uint64_t small_buf[16];
                        std::vector<uint64_t> big_buf;
                        uint64_t* tmp = small_buf;
                        if (cp.descriptorCount > 16u) {
                            big_buf.resize(cp.descriptorCount);
                            tmp = big_buf.data();
                        }
                        for (uint32_t k = 0; k < cp.descriptorCount; ++k) {
                            tmp[k] = sv->get((size_t)cp.srcArrayElement + k);
                        }
                        tap_snapshot_ds_before_mutate(dst_id);
                        ds_img_views.get_or_emplace(dst_id).get_or_add(cp.dstBinding).set_range(cp.dstArrayElement, tmp, cp.descriptorCount);
                        if (taint_ready && taint_bound_ds_ids.count(dst_id) != 0u) {
                            for (uint32_t k = 0; k < cp.descriptorCount; ++k) {
                                taint_sync_img_slot(cp.dstArrayElement + k, tmp[k]);
                            }
                        }
                    }
                }
                auto bsit = (!ds_bufs.empty()) ? ds_bufs.find(src_id) : ds_bufs.end();
                if (bsit != ds_bufs.end()) {
                    auto bsbit = bsit->second.find(cp.srcBinding);
                    if (bsbit != bsit->second.end()) {
                        const auto& bsv = bsbit->second;
                        SmDsBufBinding b_small[16];
                        std::vector<SmDsBufBinding> b_big;
                        SmDsBufBinding* btmp = b_small;
                        if (cp.descriptorCount > 16u) {
                            b_big.resize(cp.descriptorCount);
                            btmp = b_big.data();
                        }
                        for (uint32_t k = 0; k < cp.descriptorCount; ++k) {
                            const size_t si = (size_t)cp.srcArrayElement + k;
                            btmp[k] = (si < bsv.size()) ? bsv[si] : SmDsBufBinding{};
                        }
                        auto& bdv = ds_bufs[dst_id][cp.dstBinding];
                        const size_t bneed = (size_t)cp.dstArrayElement + cp.descriptorCount;
                        if (bdv.size() < bneed) bdv.resize(bneed);
                        for (uint32_t k = 0; k < cp.descriptorCount; ++k) {
                            bdv[(size_t)cp.dstArrayElement + k] = btmp[k];
                        }
                        if (taint_ready && taint_bound_ds_ids.count(dst_id) != 0u) {
                            for (uint32_t k = 0; k < cp.descriptorCount; ++k) {
                                taint_sync_buf_slot(cp.dstArrayElement + k, btmp[k]);
                            }
                        }
                    }
                }
            }
            if (cp.srcSet && cp.dstSet && cp.descriptorCount > 0) {
                if (cp.descriptorCount <= 16u && !dce->is_uab_raw) {
                    auto svit = ds_slot_views.find(src_id);
                    if (svit != ds_slot_views.end()) {
                        for (uint32_t k = 0u; k < cp.descriptorCount; ++k) {
                            const uint64_t sk = (static_cast<uint64_t>(cp.srcBinding) << 32u) | (cp.srcArrayElement + k);
                            auto eit = svit->second.find(sk);
                            if (eit != svit->second.end()) {
                                const uint64_t dk = (static_cast<uint64_t>(cp.dstBinding) << 32u) | (cp.dstArrayElement + k);
                                ds_slot_views[dst_id][dk] = eit->second;
                            }
                        }
                    }
                }
                if (!compat_ds_cache.empty()) compat_ds_cache.erase(dst_id);
                if (__builtin_expect(snapshot_recording, 0)) {
                    snap_tracker.record_ds_copy(src_id, cp.srcBinding, cp.srcArrayElement,
                                                dst_id, cp.dstBinding, cp.dstArrayElement, cp.descriptorCount);
                }
                scratch_cps.push_back(cp);
                scratch_cp_dst_dsids.push_back(dst_id);
            }
        }
        static bool mq_sync_ds2 = (getenv("SMRAST_MQ_SYNC_DS") != nullptr && atoi(getenv("SMRAST_MQ_SYNC_DS")) != 0);
        if (seen_mq && mq_sync_ds2 && !scratch_cps.empty()) {
            flush_mq_uploads();
            wait_resolved_mq_lanes();
        } else {
            if (!scratch_mutated_ds.empty()) {
                const bool may_rename = (ds_rename_enabled() && !asset_tag_active && !tap_frame.active && !taint_ready && !device_lost);
                if (!may_rename || smrast::replay::has_chained_descriptor_copy(scratch_cps.data(), scratch_cps.size())) {
                    resolve_ds_hazards(scratch_mutated_ds);
                } else {
                    resolve_or_rename_ds_hazards(true);
                }
            }
            if (!scratch_mutated_uab_prev_ds.empty()) {
                resolve_ds_hazards(scratch_mutated_uab_prev_ds, /*prev_frame_only=*/true);
            }
            if (need_uab_f2_wait_cp) {
                const uint64_t wm_target = uab_watermark_target_frame(replay_frame_seq, post_final_submit_cp);
                if (wm_target > 0ull) wait_frame_epoch_watermark(wm_target);
            }
        }
        if (!scratch_cps.empty()) {
            UpdateDescriptorSets(dev, 0, nullptr, (uint32_t)scratch_cps.size(), scratch_cps.data());
            if (!sync_mode && ds_rename_enabled()) {
                uint64_t last_nr_cd = UINT64_MAX;
                for (size_t k = 0u; k < scratch_cps.size(); ++k) {
                    const uint64_t cd = scratch_cp_dst_dsids[k];
                    if (cd == last_nr_cd) continue;
                    const auto& cp = scratch_cps[k];
                    if (const DsInitSet* dm = ds_renamer.find_meta(cd)) {
                        if (!dm->non_renameable) {
                            auto mit = dsl_metas.find(dm->dsl_id);
                            if (mit != dsl_metas.end() &&
                                mit->second.fits_binding(cp.dstBinding, cp.dstArrayElement, cp.descriptorCount, dm->var_cnt)) {
                                ds_renamer.record_write(cd, cp.dstBinding, cp.dstArrayElement, cp.descriptorCount);
                            } else {
                                ds_renamer.mark_non_renameable(cd);
                                last_nr_cd = cd;
                            }
                        } else {
                            last_nr_cd = cd;
                        }
                    } else {
                        last_nr_cd = cd;
                    }
                }
            }
        }
        {
            const double _de = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dt0).count() - (prof_wait_ms - pw0);
            if (_de > 0.0) prof_ds_ms += _de;
        }
        break;
    }
    case SMCL_OP_POOL_BLOB_REF: {
        auto mt0 = std::chrono::steady_clock::now();
        const double mpw0 = prof_wait_ms;
        uint64_t mid = c.u64(), off = c.u64(), sz = c.u64(), h0 = c.u64(), h1 = c.u64();
        auto pit = mapped_ptrs.find(mid);
        std::shared_ptr<const std::vector<uint8_t>> blob_ptr;
        uint64_t ck = pool_cache_key(h0, h1);
        if (cur_prefetched) {
            auto pfit = cur_prefetched->blobs.find(ck);
            if (pfit != cur_prefetched->blobs.end()) blob_ptr = pfit->second;
        }
        if (!blob_ptr && shared_chunk_cache) {
            blob_ptr = shared_chunk_cache->get_or_load(pool_dir, zstd, h0, h1, "mem");
        }
        std::vector<uint8_t> tmp_blob;
        const std::vector<uint8_t>* bp = blob_ptr.get();
        if (!bp) {
            std::string pf = find_pool_file(pool_dir, h0, h1, "mem");
            if (pf.empty()) pf = find_pool_file(pool_dir, h0, h1, "chk");
            if (!pf.empty() && zstd.read_file(pf, tmp_blob)) bp = &tmp_blob;
        }
        if (bp && pit != mapped_ptrs.end()) {
            size_t cp_sz = std::min<size_t>(bp->size(), (size_t)sz);
            if (off + cp_sz <= mem_sizes[mid]) {
                auto& sh = mem_shadows[mid];
                if (sh.size() < off + cp_sz) sh.resize((size_t)(off + cp_sz), 0u);
                std::memcpy(sh.data() + off, bp->data(), cp_sz);
                apply_host_mem_write(mid, off, bp->data(), cp_sz);
            } else {
                stat_mem_write_miss++;
                if (stat_mem_write_miss <= 20)
                    fprintf(stderr, "[replay] WARN: mem_wmiss(POOL_BLOB oob) fid=%llu mid=0x%llx off=%llu sz=%zu msz=%llu\n",
                            (unsigned long long)fid, (unsigned long long)mid, (unsigned long long)off, cp_sz, (unsigned long long)mem_sizes[mid]);
            }
        } else {
            stat_mem_write_miss++;
            if (stat_mem_write_miss <= 20)
                fprintf(stderr, "[replay] WARN: mem_wmiss(POOL_BLOB) fid=%llu mid=0x%llx off=%llu sz=%llu pf=%s mapped=%d\n",
                        (unsigned long long)fid, (unsigned long long)mid, (unsigned long long)off, (unsigned long long)sz,
                        bp ? "OK" : "NONE", (int)(pit != mapped_ptrs.end()));
        }
        { const double _me = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mt0).count() - (prof_wait_ms - mpw0); if (_me > 0.0) prof_mem_ms += _me; }
        break;
    }
    case SMCL_OP_POOL_CHUNKS_REF: {
        auto mt0 = std::chrono::steady_clock::now();
        const double mpw0 = prof_wait_ms;
        uint64_t mid = c.u64(), base_off = c.u64();
        uint32_t ccnt = c.u32();
        auto pit = mapped_ptrs.find(mid);
        uint64_t cur_off = base_off;
        std::vector<uint8_t> tmp_blob;
        for (uint32_t ci = 0; ci < ccnt; ++ci) {
            uint32_t clen = c.u32();
            uint64_t h0 = c.u64(), h1 = c.u64();
            std::shared_ptr<const std::vector<uint8_t>> blob_ptr;
            uint64_t ck = pool_cache_key(h0, h1);
            if (cur_prefetched) {
                auto pfit = cur_prefetched->blobs.find(ck);
                if (pfit != cur_prefetched->blobs.end()) blob_ptr = pfit->second;
            }
            if (!blob_ptr && shared_chunk_cache) {
                blob_ptr = shared_chunk_cache->get_or_load(pool_dir, zstd, h0, h1, "chk");
            }
            const std::vector<uint8_t>* bp = blob_ptr.get();
            if (!bp) {
                std::string pf = find_pool_file(pool_dir, h0, h1, "chk");
                if (pf.empty()) pf = find_pool_file(pool_dir, h0, h1, "mem");
                if (!pf.empty() && zstd.read_file(pf, tmp_blob)) bp = &tmp_blob;
            }
            if (bp && pit != mapped_ptrs.end()) {
                size_t cp_sz = std::min<size_t>(bp->size(), (size_t)clen);
                if (cur_off + cp_sz <= mem_sizes[mid]) {
                    auto& sh = mem_shadows[mid];
                    if (sh.size() < cur_off + cp_sz) sh.resize((size_t)(cur_off + cp_sz), 0u);
                    std::memcpy(sh.data() + cur_off, bp->data(), cp_sz);
                    apply_host_mem_write(mid, cur_off, bp->data(), cp_sz);
                    stat_chunks_replayed++;
                } else {
                    stat_mem_write_miss++;
                    if (stat_mem_write_miss <= 20)
                        fprintf(stderr, "[replay] WARN: mem_wmiss(CHUNKS oob) fid=%llu mid=0x%llx off=%llu sz=%zu msz=%llu\n",
                                (unsigned long long)fid, (unsigned long long)mid, (unsigned long long)cur_off, cp_sz, (unsigned long long)mem_sizes[mid]);
                }
            } else {
                stat_mem_write_miss++;
                if (stat_mem_write_miss <= 20)
                    fprintf(stderr, "[replay] WARN: mem_wmiss(CHUNKS) fid=%llu mid=0x%llx off=%llu clen=%u pf=%s mapped=%d\n",
                            (unsigned long long)fid, (unsigned long long)mid, (unsigned long long)cur_off, clen,
                            bp ? "OK" : "NONE", (int)(pit != mapped_ptrs.end()));
            }
            cur_off += clen;
        }
        { const double _me = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mt0).count() - (prof_wait_ms - mpw0); if (_me > 0.0) prof_mem_ms += _me; }
        break;
    }
    case SMCL_OP_BUF_DELTA:
    case SMCL_OP_BUF_DELTA_XOR: {
        // Universal burst coalescing for consecutive BUF_DELTA / BUF_DELTA_XOR opcodes:
        // applies every delta in exact stream order to mem_shadows, caches per-mid lookups,
        // merges contiguous/overlapping spans (never bridging untouched gaps), and packs into
        // contiguous staging-ring slices instead of 256B-aligned per-delta copies.
        auto mt0 = std::chrono::steady_clock::now();
        const double mpw0 = prof_wait_ms;
        scratch_burst_spans.clear();
        uint64_t last_mid = UINT64_MAX;
        bool last_valid = false;
        uint64_t last_msz = 0ull;
        std::vector<uint8_t>* last_sh = nullptr;
        uint8_t cur_op = op;
        for (;;) {
            uint64_t mid = c.u64(), off = c.u64();
            uint32_t slen = c.u32();
            const uint8_t* ptr = c.bytes(slen);
            if (!c.ok) break;
            if (mid != last_mid) {
                last_mid = mid;
                auto pit = mapped_ptrs.find(mid);
                auto mit = mem_sizes.find(mid);
                last_valid = (pit != mapped_ptrs.end() && mit != mem_sizes.end());
                last_msz = last_valid ? mit->second : 0ull;
                last_sh = last_valid ? &mem_shadows[mid] : nullptr;
            }
            if (ptr && last_valid && off <= last_msz && (uint64_t)slen <= last_msz - off) {
                if (slen > 0u) {
                    const size_t need = (size_t)(off + slen);
                    if (last_sh->size() < need) {
                        if (last_sh->capacity() < (size_t)last_msz && last_msz <= (256ull << 20))
                            last_sh->reserve((size_t)last_msz);
                        last_sh->resize(need, 0u);
                    }
                    uint8_t* sp = last_sh->data() + off;
                    if (cur_op == SMCL_OP_BUF_DELTA_XOR) {
                        stat_xor_ops++;
                        uint32_t k = 0;
                        for (; k + 8 <= slen; k += 8) {
                            uint64_t a, b;
                            std::memcpy(&a, sp + k, 8);
                            std::memcpy(&b, ptr + k, 8);
                            a ^= b;
                            std::memcpy(sp + k, &a, 8);
                        }
                        for (; k < slen; ++k) sp[k] ^= ptr[k];
                    } else {
                        std::memcpy(sp, ptr, slen);
                    }
                    const uint64_t hi = off + slen;
                    if (!scratch_burst_spans.empty()) {
                        auto& prev = scratch_burst_spans.back();
                        if (prev.mid == mid && off <= prev.hi && hi >= prev.lo) {
                            if (off < prev.lo) prev.lo = off;
                            if (hi > prev.hi) prev.hi = hi;
                        } else {
                            scratch_burst_spans.push_back({mid, off, hi});
                        }
                    } else {
                        scratch_burst_spans.push_back({mid, off, hi});
                    }
                    if (scratch_burst_spans.size() >= 32768u) {
                        flush_buf_delta_burst();
                    }
                }
            } else {
                stat_mem_write_miss++;
                if (stat_mem_write_miss <= 20)
                    fprintf(stderr, "[replay] WARN: mem_wmiss(DELTA) fid=%llu mid=0x%llx off=%llu slen=%u mapped=%d msz=%llu\n",
                            (unsigned long long)fid, (unsigned long long)mid, (unsigned long long)off, slen,
                            (int)(mapped_ptrs.find(mid) != mapped_ptrs.end()),
                            (unsigned long long)(mem_sizes.count(mid) ? mem_sizes[mid] : 0ull));
            }
            if (!c.ok || c.off >= c.len) break;
            const uint8_t next_op = c.p[c.off];
            if (next_op != SMCL_OP_BUF_DELTA && next_op != SMCL_OP_BUF_DELTA_XOR) break;
            cur_op = c.u8();
        }
        flush_buf_delta_burst();
        { const double _me = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mt0).count() - (prof_wait_ms - mpw0); if (_me > 0.0) prof_mem_ms += _me; }
        break;
    }
    case SMCL_OP_UPLOAD_BATCH: {
        auto mt0 = std::chrono::steady_clock::now();
        const double mpw0 = prof_wait_ms;
        uint8_t flags = c.u8();
        uint8_t war_mask = c.u8();
        (void)c.u8(); // pad
        uint32_t mcnt = c.u32();
        uint32_t total_payload = c.u32();
        if (!c.ok || mcnt > (c.len - c.off) / 12u) { c.ok = false; stat_decode_errors++; break; }
        auto& grps = scratch_ub_grps;
        auto& spans = scratch_ub_spans;
        grps.resize(mcnt);
        spans.clear();
        uint64_t total_spans = 0;
        for (uint32_t m = 0; m < mcnt && c.ok; ++m) {
            grps[m].mid = c.u64();
            uint32_t scnt = c.u32();
            if (!c.ok || scnt > (c.len - c.off) / 12u) { c.ok = false; stat_decode_errors++; break; }
            grps[m].span_off = static_cast<uint32_t>(spans.size());
            grps[m].span_cnt = scnt;
            const size_t base = spans.size();
            spans.resize(base + scnt);
            total_spans += scnt;
            for (uint32_t s = 0; s < scnt && c.ok; ++s) {
                spans[base + s].off = c.u64();
                spans[base + s].len = c.u32();
            }
        }
        if (!c.ok) break;
        const uint8_t* payload = c.bytes(total_payload);
        if (payload && total_payload > 0 && mcnt > 0) {
            const bool is_xor = ((flags & SMCL_UPLOAD_FLAG_XOR) != 0u);
            const bool is_shuf4 = ((flags & SMCL_UPLOAD_FLAG_SHUFFLE4) != 0u);
            std::vector<uint8_t> unshuf_tmp;
            if (is_shuf4) {
                if ((total_payload & 3u) != 0u) { c.ok = false; stat_decode_errors++; break; }
                unshuf_tmp.resize(total_payload);
                sm_unshuffle4(payload, unshuf_tmp.data(), total_payload);
                payload = unshuf_tmp.data();
            }
            if (is_xor) stat_xor_ops += total_spans;
            auto apply_span_to_shadow = [&](uint64_t mid, uint64_t off, const uint8_t* src, uint32_t len, uint8_t* opt_dst) -> const uint8_t* {
                if (__builtin_expect(pending_ind_ib_epochs > 0u, 0)) flush_pending_ind_ib_for_mem(mid);
                res_versions.on_mem_write(mid);
                auto& sh = mem_shadows[mid];
                const size_t need = (size_t)(off + len);
                if (sh.size() < need) {
                    auto mit = mem_sizes.find(mid);
                    if (mit != mem_sizes.end() && mit->second >= need && sh.capacity() < (size_t)mit->second) {
                        sh.reserve((size_t)mit->second);
                    }
                    sh.resize(need, 0u);
                }
                uint8_t* sp = sh.data() + off;
                if (is_xor) {
                    uint32_t k = 0;
                    if (opt_dst) {
                        for (; k + 8 <= len; k += 8) {
                            uint64_t a, b;
                            std::memcpy(&a, sp + k, 8);
                            std::memcpy(&b, src + k, 8);
                            a ^= b;
                            std::memcpy(sp + k, &a, 8);
                            std::memcpy(opt_dst + k, &a, 8);
                        }
                        for (; k < len; ++k) {
                            uint8_t v = (uint8_t)(sp[k] ^ src[k]);
                            sp[k] = v;
                            opt_dst[k] = v;
                        }
                    } else {
                        for (; k + 8 <= len; k += 8) {
                            uint64_t a, b;
                            std::memcpy(&a, sp + k, 8);
                            std::memcpy(&b, src + k, 8);
                            a ^= b;
                            std::memcpy(sp + k, &a, 8);
                        }
                        for (; k < len; ++k) sp[k] ^= src[k];
                    }
                } else {
                    std::memcpy(sp, src, len);
                    if (opt_dst) std::memcpy(opt_dst, src, len);
                }
                return sp;
            };
            static bool no_staging_ub = (getenv("SMRAST_PIPE_NO_STAGING") != nullptr && atoi(getenv("SMRAST_PIPE_NO_STAGING")) != 0);
            bool can_direct = (sync_mode || no_staging_ub || !has_gpu_work_inflight());
            bool used_ring = false;
            if (!can_direct && !in_suspended_rp && CmdCopyBuffer) {
                // Verify every group has a valid alias buffer & bounds before allocating ring slice
                bool all_alias_ok = true;
                constexpr uint32_t kStackAliases = 32u;
                VkBuffer aliases_stk[kStackAliases];
                std::vector<VkBuffer> aliases_heap;
                VkBuffer* aliases = aliases_stk;
                if (mcnt > kStackAliases) {
                    aliases_heap.assign(mcnt, VK_NULL_HANDLE);
                    aliases = aliases_heap.data();
                }
                for (uint32_t m = 0; m < mcnt; ++m) {
                    uint64_t mid = grps[m].mid;
                    VkBuffer ab = ensure_mem_alias_buf(mid);
                    auto asit = mem_alias_sizes.find(mid);
                    auto msit = mem_sizes.find(mid);
                    if (!ab || asit == mem_alias_sizes.end() || msit == mem_sizes.end()) { all_alias_ok = false; break; }
                    VkDeviceSize msz = std::min(asit->second, msit->second);
                    const uint32_t soff = grps[m].span_off, scnt = grps[m].span_cnt;
                    for (uint32_t s = 0; s < scnt; ++s) {
                        const auto& sp = spans[soff + s];
                        if (sp.off + sp.len > msz) { all_alias_ok = false; break; }
                    }
                    if (!all_alias_ok) break;
                    aliases[m] = ab;
                }
                uint64_t ring_off = 0;
                if (all_alias_ok && alloc_staging_slice(total_payload, ring_off)) {
                    uint8_t* dst_p = staging_ring_ptr + ring_off;
                    uint64_t p_off = 0;
                    bool disjoint_flag = ((flags & 1u) != 0u);
                    const bool has_bda = bda_reloc.has_any();
                    const bool track_mq_spans = seen_mq;
                    for (uint32_t m = 0; m < mcnt; ++m) {
                        const uint64_t mid = grps[m].mid;
                        const uint32_t soff = grps[m].span_off;
                        const size_t sc = grps[m].span_cnt;
                        scratch_copy_regs.resize(sc);
                        if (sc > 0u) {
                            if (__builtin_expect(pending_ind_ib_epochs > 0u, 0)) flush_pending_ind_ib_for_mem(mid);
                            res_versions.on_mem_write(mid);
                            auto& sh = mem_shadows[mid];
                            size_t max_need = 0;
                            for (size_t s = 0; s < sc; ++s) {
                                const size_t nd = (size_t)(spans[soff + s].off + spans[soff + s].len);
                                if (nd > max_need) max_need = nd;
                            }
                            if (sh.size() < max_need) {
                                auto mit = mem_sizes.find(mid);
                                if (mit != mem_sizes.end() && mit->second >= max_need && sh.capacity() < (size_t)mit->second)
                                    sh.reserve((size_t)mit->second);
                                sh.resize(max_need, 0u);
                            }
                            uint8_t* sh_base = sh.data();
                            if (track_mq_spans) pending_upload_spans.reserve(pending_upload_spans.size() + sc);
                            for (size_t s = 0; s < sc; ++s) {
                                const auto& sp = spans[soff + s];
                                if (p_off + sp.len <= total_payload) {
                                    uint8_t* sp_ptr = sh_base + sp.off;
                                    const uint8_t* s_ptr = payload + p_off;
                                    uint8_t* d_ptr = dst_p + p_off;
                                    const uint32_t slen = sp.len;
                                    if (is_xor) {
                                        uint32_t k = 0;
                                        if (!has_bda) {
                                            for (; k + 8 <= slen; k += 8) {
                                                uint64_t a, b;
                                                std::memcpy(&a, sp_ptr + k, 8);
                                                std::memcpy(&b, s_ptr + k, 8);
                                                a ^= b;
                                                std::memcpy(sp_ptr + k, &a, 8);
                                                std::memcpy(d_ptr + k, &a, 8);
                                            }
                                            for (; k < slen; ++k) {
                                                uint8_t v = (uint8_t)(sp_ptr[k] ^ s_ptr[k]);
                                                sp_ptr[k] = v;
                                                d_ptr[k] = v;
                                            }
                                        } else {
                                            for (; k + 8 <= slen; k += 8) {
                                                uint64_t a, b;
                                                std::memcpy(&a, sp_ptr + k, 8);
                                                std::memcpy(&b, s_ptr + k, 8);
                                                a ^= b;
                                                std::memcpy(sp_ptr + k, &a, 8);
                                            }
                                            for (; k < slen; ++k) sp_ptr[k] ^= s_ptr[k];
                                            copy_and_relocate_mem(d_ptr, sp_ptr, slen);
                                        }
                                    } else {
                                        std::memcpy(sp_ptr, s_ptr, slen);
                                        if (has_bda) copy_and_relocate_mem(d_ptr, sp_ptr, slen);
                                        else std::memcpy(d_ptr, s_ptr, slen);
                                    }
                                }
                                scratch_copy_regs[s] = {ring_off + p_off, (VkDeviceSize)sp.off, (VkDeviceSize)sp.len};
                                if (track_mq_spans) pending_upload_spans.push_back({mid, sp.off, sp.len});
                                p_off += sp.len;
                            }
                        }
                        append_merged_copy_group(pending_copy_groups, aliases[m], disjoint_flag,
                                                 scratch_copy_regs.data(), sc);
                    }
                    has_staging_in_batch = true;
                    pending_war_lane_mask |= (war_mask ? war_mask : 0x7u);
                    stat_staging_copies += total_spans;
                    stat_staging_bytes += total_payload;
                    used_ring = true;
                }
            }
            if (!used_ring) {
                if (can_direct && seen_mq && (sync_mode || no_staging_ub)) {
                    flush_mq_uploads();
                    wait_resolved_mq_lanes();
                }
                uint64_t p_off = 0;
                for (uint32_t m = 0; m < mcnt; ++m) {
                    uint64_t mid = grps[m].mid;
                    auto pit = mapped_ptrs.find(mid);
                    VkDeviceSize msz = mem_sizes.count(mid) ? mem_sizes[mid] : 0ull;
                    const uint32_t soff = grps[m].span_off, scnt = grps[m].span_cnt;
                    for (uint32_t si = 0; si < scnt; ++si) {
                        const auto& sp = spans[soff + si];
                        if (pit != mapped_ptrs.end() && sp.off + sp.len <= msz && p_off + sp.len <= total_payload) {
                            const uint8_t* final_src = apply_span_to_shadow(mid, sp.off, payload + p_off, sp.len, nullptr);
                            if (can_direct) {
                                copy_and_relocate_mem(pit->second + sp.off, final_src, sp.len);
                            } else {
                                apply_host_mem_write(mid, sp.off, final_src, sp.len);
                            }
                        }
                        p_off += sp.len;
                    }
                }
            }
        }
        { const double _me = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mt0).count() - (prof_wait_ms - mpw0); if (_me > 0.0) prof_mem_ms += _me; }
        break;
    }
        default: return false;
    }
    return true;
}


void VkReplayEngine::flush_buf_delta_burst() {
    if (scratch_burst_spans.empty()) return;
    if (scratch_burst_spans.size() == 1u) {
        const auto s = scratch_burst_spans[0];
        scratch_burst_spans.clear();
        auto shit = mem_shadows.find(s.mid);
        if (shit != mem_shadows.end() && s.hi <= shit->second.size() && s.hi > s.lo) {
            apply_host_mem_write(s.mid, s.lo, shit->second.data() + s.lo, (size_t)(s.hi - s.lo));
        }
        return;
    }
    // Sort by (mid, lo) if not already ordered, then merge contiguous/overlapping spans only (never bridging gaps).
    bool sorted = true;
    for (size_t i = 1; i < scratch_burst_spans.size(); ++i) {
        const auto& a = scratch_burst_spans[i - 1];
        const auto& b = scratch_burst_spans[i];
        if (b.mid < a.mid || (b.mid == a.mid && b.lo < a.lo)) { sorted = false; break; }
    }
    if (!sorted) {
        std::sort(scratch_burst_spans.begin(), scratch_burst_spans.end(),
                  [](const BurstDeltaSpan& a, const BurstDeltaSpan& b) {
                      return (a.mid != b.mid) ? (a.mid < b.mid) : (a.lo < b.lo);
                  });
    }
    size_t out_n = 0;
    for (size_t i = 0; i < scratch_burst_spans.size(); ++i) {
        const auto cur = scratch_burst_spans[i];
        if (cur.hi <= cur.lo) continue;
        if (out_n > 0 && scratch_burst_spans[out_n - 1].mid == cur.mid &&
            cur.lo <= scratch_burst_spans[out_n - 1].hi) {
            if (cur.hi > scratch_burst_spans[out_n - 1].hi)
                scratch_burst_spans[out_n - 1].hi = cur.hi;
        } else {
            scratch_burst_spans[out_n++] = cur;
        }
    }
    scratch_burst_spans.resize(out_n);
    if (out_n == 0u) return;
    if (out_n == 1u) {
        const auto s = scratch_burst_spans[0];
        scratch_burst_spans.clear();
        auto shit = mem_shadows.find(s.mid);
        if (shit != mem_shadows.end() && s.hi <= shit->second.size()) {
            apply_host_mem_write(s.mid, s.lo, shit->second.data() + s.lo, (size_t)(s.hi - s.lo));
        }
        return;
    }

    static bool no_staging_bd = (getenv("SMRAST_PIPE_NO_STAGING") != nullptr && atoi(getenv("SMRAST_PIPE_NO_STAGING")) != 0);
    const bool can_direct = (sync_mode || no_staging_bd || !has_gpu_work_inflight());
    if (can_direct) {
        if (seen_mq && (sync_mode || no_staging_bd)) {
            flush_mq_uploads();
            wait_resolved_mq_lanes();
        } else if (no_staging_bd && !sync_mode && has_gpu_work_inflight()) {
            drain_all_gpu(DrainReason::MemHazard);
        }
        size_t i = 0;
        while (i < out_n) {
            const uint64_t mid = scratch_burst_spans[i].mid;
            size_t j = i + 1;
            while (j < out_n && scratch_burst_spans[j].mid == mid) ++j;
            if (__builtin_expect(pending_ind_ib_epochs > 0u, 0)) flush_pending_ind_ib_for_mem(mid);
            res_versions.on_mem_write(mid);
            auto pit = mapped_ptrs.find(mid);
            auto shit = mem_shadows.find(mid);
            if (pit != mapped_ptrs.end() && shit != mem_shadows.end()) {
                uint8_t* dst_base = pit->second;
                const uint8_t* sh_base = shit->second.data();
                const size_t sh_sz = shit->second.size();
                for (size_t k = i; k < j; ++k) {
                    const auto& s = scratch_burst_spans[k];
                    if (s.hi <= sh_sz) copy_and_relocate_mem(dst_base + s.lo, sh_base + s.lo, (size_t)(s.hi - s.lo));
                }
            }
            i = j;
        }
        scratch_burst_spans.clear();
        return;
    }

    if (!in_suspended_rp && CmdCopyBuffer) {
        const uint64_t kMaxChunkBytes = 16ull * 1024ull * 1024ull;
        const bool has_bda = bda_reloc.has_any();
        const bool track_mq = seen_mq;
        size_t c_beg = 0;
        while (c_beg < out_n) {
            size_t c_end = c_beg;
            uint64_t chunk_bytes = 0;
            while (c_end < out_n) {
                const uint64_t slen = scratch_burst_spans[c_end].hi - scratch_burst_spans[c_end].lo;
                if (c_end > c_beg && chunk_bytes + slen > kMaxChunkBytes) break;
                chunk_bytes += slen;
                ++c_end;
                if (chunk_bytes >= kMaxChunkBytes) break;
            }
            bool all_ok = (chunk_bytes > 0 && chunk_bytes <= 32ull * 1024ull * 1024ull);
            if (all_ok) {
                size_t i = c_beg;
                while (i < c_end && all_ok) {
                    const uint64_t mid = scratch_burst_spans[i].mid;
                    VkBuffer ab = ensure_mem_alias_buf(mid);
                    auto asit = mem_alias_sizes.find(mid);
                    auto msit = mem_sizes.find(mid);
                    if (!ab || asit == mem_alias_sizes.end() || msit == mem_sizes.end()) {
                        all_ok = false; break;
                    }
                    const uint64_t msz = std::min<uint64_t>(asit->second, msit->second);
                    while (i < c_end && scratch_burst_spans[i].mid == mid) {
                        if (scratch_burst_spans[i].hi > msz) { all_ok = false; break; }
                        ++i;
                    }
                }
            }
            uint64_t ring_off = 0;
            if (all_ok && alloc_staging_slice((size_t)chunk_bytes, ring_off)) {
                uint8_t* dst_p = staging_ring_ptr + ring_off;
                uint64_t p_off = 0;
                size_t i = c_beg;
                if (track_mq) pending_upload_spans.reserve(pending_upload_spans.size() + (c_end - c_beg));
                while (i < c_end) {
                    const uint64_t mid = scratch_burst_spans[i].mid;
                    size_t j = i + 1;
                    while (j < c_end && scratch_burst_spans[j].mid == mid) ++j;
                    if (__builtin_expect(pending_ind_ib_epochs > 0u, 0)) flush_pending_ind_ib_for_mem(mid);
                    res_versions.on_mem_write(mid);
                    VkBuffer alias = ensure_mem_alias_buf(mid);
                    const uint8_t* sh_base = mem_shadows[mid].data();
                    const size_t sc = j - i;
                    scratch_copy_regs.resize(sc);
                    for (size_t k = 0; k < sc; ++k) {
                        const auto& s = scratch_burst_spans[i + k];
                        const size_t slen = (size_t)(s.hi - s.lo);
                        if (has_bda) copy_and_relocate_mem(dst_p + p_off, sh_base + s.lo, slen);
                        else std::memcpy(dst_p + p_off, sh_base + s.lo, slen);
                        scratch_copy_regs[k] = VkBufferCopy{(VkDeviceSize)(ring_off + p_off), (VkDeviceSize)s.lo, (VkDeviceSize)slen};
                        if (track_mq) pending_upload_spans.push_back({mid, s.lo, slen});
                        p_off += slen;
                    }
                    append_merged_copy_group(pending_copy_groups, alias, true, scratch_copy_regs.data(), (uint32_t)sc);
                    i = j;
                }
                has_staging_in_batch = true;
                pending_war_lane_mask = 0x7u;
                stat_staging_copies += (c_end - c_beg);
                stat_staging_bytes += chunk_bytes;
            } else {
                for (size_t k = c_beg; k < c_end; ++k) {
                    const auto& s = scratch_burst_spans[k];
                    auto shit = mem_shadows.find(s.mid);
                    if (shit != mem_shadows.end() && s.hi <= shit->second.size()) {
                        apply_host_mem_write(s.mid, s.lo, shit->second.data() + s.lo, (size_t)(s.hi - s.lo));
                    }
                }
            }
            c_beg = c_end;
        }
        scratch_burst_spans.clear();
        return;
    }

    for (size_t k = 0; k < out_n; ++k) {
        const auto& s = scratch_burst_spans[k];
        auto shit = mem_shadows.find(s.mid);
        if (shit != mem_shadows.end() && s.hi <= shit->second.size()) {
            apply_host_mem_write(s.mid, s.lo, shit->second.data() + s.lo, (size_t)(s.hi - s.lo));
        }
    }
    scratch_burst_spans.clear();
}

} // namespace smrast::replay
