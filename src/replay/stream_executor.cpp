// Part of libsmrast_replay (stream_executor)
#include "smrast/replay/replay_engine.h"

namespace smrast::replay {

void VkReplayEngine::dispatch_v2_submit(PendingV2Commit&& pc) {
    if (__builtin_expect(tap_frame.active && tap_frame.pass_mode == TapPassMode::NORMAL &&
                         (tap_cfg.id_pass_enabled || tap_cfg.dual_hide_enabled || tap_cfg.auto_roi_enabled || tap_cfg.asset_mrt_enabled), 0)) {
        TapSubmitRec tsr;
        tsr.cbs = pc.blobs;
        tap_frame.frame_submits.push_back(std::move(tsr));
    }
    if (mq_dynamic_reorder && !schedule_single_queue) {
        smrast::sync::BufferedMqSubmit bsub{};
        bsub.frame_id = pc.fid;
        bsub.qslot = pc.qslot;
        bsub.waits = std::move(pc.waits);
        bsub.sigs = std::move(pc.sigs);
        bsub.cb_blobs = std::move(pc.blobs);
        std::vector<smrast::sync::BufferedMqSubmit> ready_subs;
        mq_reorderer.enqueue_or_dispatch(std::move(bsub), ready_subs);
        for (auto& rs : ready_subs) {
            std::vector<const std::vector<uint8_t>*> ptrs;
            ptrs.reserve(rs.cb_blobs.size());
            for (const auto& b : rs.cb_blobs) ptrs.push_back(b.get());
            submit_mq_batch(rs.qslot, rs.waits, ptrs, rs.sigs);
        }
    } else {
        std::vector<const std::vector<uint8_t>*> ptrs;
        ptrs.reserve(pc.blobs.size());
        for (const auto& b : pc.blobs) ptrs.push_back(b.get());
        submit_mq_batch(pc.qslot, pc.waits, ptrs, pc.sigs);
    }
}

void VkReplayEngine::flush_uncommitted_v2_submits() {
    while (!pending_v2_order.empty()) {
        const uint64_t sid = pending_v2_order.front();
        pending_v2_order.pop_front();
        auto it = pending_v2_commits.find(sid);
        if (it == pending_v2_commits.end()) continue;
        PendingV2Commit pc = std::move(it->second);
        pending_v2_commits.erase(it);
        dispatch_v2_submit(std::move(pc));
    }
}

bool VkReplayEngine::exec_stream(Cursor& c, const std::string& pool_dir, const ZstdDec& zstd, const std::string& render_out, uint64_t fid, size_t& rendered_cnt, uint64_t dump_from, const std::unordered_set<uint64_t>* dump_set, double* out_dump_ms) {
    cur_pool_dir = pool_dir;
    cur_zstd = &zstd;
    while (c.ok && c.off < c.len && !device_lost) {
        uint8_t op = c.u8();
        note_post_init_op(op);
        if (sync_mode && op != SMCL_OP_SUBMIT_CB_POOL && cb_used > 0) flush_pending_cbs();
        switch (op) {
            case SMCL_OP_ALLOC_MEM:
            case SMCL_OP_ALLOC_MEM_V2: {
                // R3-02: Decode & validate FULL opcode payload BEFORE any driver call or state mutation!
                uint64_t id = c.u64(), sz = c.u64();
                uint32_t mti = c.u32(), hv = c.u32();
                uint32_t alloc_flags = 0u;
                uint64_t opaque_addr = 0ULL, ded_img_id = 0ULL, ded_buf_id = 0ULL;
                if (op == SMCL_OP_ALLOC_MEM_V2) {
                    alloc_flags = c.u32();
                    opaque_addr = c.u64();
                    ded_img_id  = c.u64();
                    ded_buf_id  = c.u64();
                }
                if (!c.ok) { stat_decode_errors++; break; }
                auto old = mems.find(id);
                if (old != mems.end()) {
                    bool was_mapped = (mapped_ptrs.count(id) != 0);
                    mapped_ptrs.erase(id);
                    auto ait = mem_alias_bufs.find(id);
                    if (!sync_mode && has_gpu_work_inflight()) {
                        if (ait != mem_alias_bufs.end()) { slots[cur_slot].destroys.bufs.push_back(ait->second); mem_alias_bufs.erase(ait); }
                        slots[cur_slot].destroys.mems.push_back({old->second, was_mapped});
                    } else {
                        if (ait != mem_alias_bufs.end()) { if (DestroyBuffer) DestroyBuffer(dev, ait->second, nullptr); mem_alias_bufs.erase(ait); }
                        if (was_mapped && UnmapMemory) UnmapMemory(dev, old->second);
                        if (FreeMemory) FreeMemory(dev, old->second, nullptr);
                    }
                    mems.erase(old);
                    res_versions.on_free_mem(id);
                mem_shadows.erase(id);
                    mem_sizes.erase(id);
                    mem_alias_sizes.erase(id);
                    mem_ded_buf_id.erase(id);
                    mem_alias_failed.erase(id);
                    live_oca_ranges.erase(id);
                }
                bool cross_heap = false;
                uint32_t use_mti = select_replay_alloc_mti(mem_props, mti, hv, sz, cross_heap);
                const bool oca_ok = has_bda_cr && opaque_addr != 0ULL && !cross_heap &&
                                    !oca_range_overlaps(live_oca_ranges, opaque_addr, sz);
                VkMemoryAllocateFlags af = (VkMemoryAllocateFlags)alloc_flags;
                if (has_bda) af |= VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
                if (oca_ok) {
                    af |= VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
                } else {
                    af &= ~VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
                }
                VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, af, 0};
                VkMemoryOpaqueCaptureAddressAllocateInfo oca{VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO, nullptr, opaque_addr};
                VkImage live_ded_img = ded_img_id ? lookup(imgs, ded_img_id) : VK_NULL_HANDLE;
                VkBuffer live_ded_buf = ded_buf_id ? lookup(bufs, ded_buf_id) : VK_NULL_HANDLE;
                VkMemoryDedicatedAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, nullptr, live_ded_img, live_ded_buf};
                VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, sz, use_mti};
                auto build_mai_pnext = [&](bool inc_afi, bool inc_oca, bool inc_dai) {
                    mai.pNext = nullptr;
                    auto lk = [&](void* s) {
                        reinterpret_cast<VkBaseOutStructure*>(s)->pNext = reinterpret_cast<VkBaseOutStructure*>(const_cast<void*>(mai.pNext));
                        mai.pNext = s;
                    };
                    if (inc_dai && (live_ded_img || live_ded_buf)) lk(&dai);
                    if (inc_oca && has_bda_cr && opaque_addr != 0ULL) lk(&oca);
                    if (inc_afi && afi.flags != 0u) lk(&afi);
                };
                bool want_oca = oca_ok;
                bool used_oca = false;
                bool want_dai = (live_ded_img != VK_NULL_HANDLE || live_ded_buf != VK_NULL_HANDLE);
                // Preserve exact live FreeMemory -> AllocateMemory temporal order: if prior SMCL_OP_FREE_MEM
                // was deferred into a FrameSlot, retire and free it BEFORE vkAllocateMemory so NVIDIA's
                // HOST_CACHED / BDA capture-replay VA slabs never fragment or exceed peak live footprint.
                if (!sync_mode) {
                    bool has_deferred_mems = false;
                    for (size_t s = 0; s < NUM_SLOTS; ++s) {
                        if (!slots[s].destroys.mems.empty()) { has_deferred_mems = true; break; }
                    }
                    if (has_deferred_mems) {
                        drain_all_gpu(DrainReason::MemHazard);
                    }
                }
                build_mai_pnext(true, want_oca, want_dai);
                VkDeviceMemory m = VK_NULL_HANDLE;
                VkResult r = AllocateMemory(dev, &mai, nullptr, &m);
                if (r == VK_SUCCESS && want_oca) used_oca = true;
                // If a deferred object destroy or our staging/alias buffers occupy the requested opaque VA, drain & yield!
                if (r != VK_SUCCESS && !sync_mode) {
                    bool has_deferred_any = false;
                    for (size_t s = 0; s < NUM_SLOTS; ++s) {
                        if (!slots[s].destroys.empty()) { has_deferred_any = true; break; }
                    }
                    if (has_gpu_work_inflight() || has_deferred_any) {
                        drain_all_gpu(DrainReason::MemHazard);
                        r = AllocateMemory(dev, &mai, nullptr, &m);
                        if (r == VK_SUCCESS && want_oca) used_oca = true;
                    }
                    if (r != VK_SUCCESS && !mem_alias_bufs.empty()) {
                        drain_all_gpu(DrainReason::MemHazard);
                        destroy_aliases();
                        r = AllocateMemory(dev, &mai, nullptr, &m);
                        if (r == VK_SUCCESS && want_oca) used_oca = true;
                    }
                }
                if (r != VK_SUCCESS && want_dai) {
                    build_mai_pnext(true, want_oca, false);
                    r = AllocateMemory(dev, &mai, nullptr, &m);
                }
                if (r != VK_SUCCESS && (want_oca || (afi.flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT))) {
                    VkResult r_oca_fail = r;
                    stat_bda_cr_fallback++;
                    afi.flags &= ~VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
                    build_mai_pnext(true, false, want_dai);
                    r = AllocateMemory(dev, &mai, nullptr, &m);
                    if (r != VK_SUCCESS && want_dai) {
                        build_mai_pnext(true, false, false);
                        r = AllocateMemory(dev, &mai, nullptr, &m);
                    }
                    if (stat_bda_cr_fallback <= 25) {
                        fprintf(stderr, "[replay] WARN: ALLOC_MEM_V2 bda_cr_fb #%llu fid=%llu id=0x%llx sz=%llu mti=%u oca=0x%llx r_oca=%d r_nooca=%d dag_unres=%zu\n",
                                (unsigned long long)stat_bda_cr_fallback, (unsigned long long)fid, (unsigned long long)id,
                                (unsigned long long)sz, use_mti, (unsigned long long)opaque_addr,
                                (int)r_oca_fail, (int)r, dag_tracker.unresolved_count());
                    }
                }
                if (r != VK_SUCCESS) {
                    // Cross-ICD / BAR1 heap fallback (N16): e.g., 246 MiB BAR1 DEVICE_LOCAL|HOST_VISIBLE (mti=4)
                    // -> System RAM HOST_VISIBLE|COHERENT (mti=2) or HOST_VISIBLE|COHERENT|CACHED (mti=3).
                    // NEVER pass the original heap's opaque capture address (oca) across heaps (NVIDIA VA pools
                    // are heap-scoped and BDA relocation already transparently patches the live VA!).
                    std::vector<uint32_t> fb_mtis;
                    if (hv) {
                        uint32_t m_coh = find_mem_type(0xFFFFFFFFu, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                        uint32_t m_cac = find_mem_type(0xFFFFFFFFu, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
                        if (m_coh != use_mti) fb_mtis.push_back(m_coh);
                        if (m_cac != use_mti && m_cac != m_coh) fb_mtis.push_back(m_cac);
                    } else {
                        // R3-11: Try alternate DEVICE_LOCAL types first; if NVIDIA BDA capture-replay VA
                        // sub-aperture on heap0 is exhausted (r=-2 on SW ICD with 65GB VRAM free), fall back
                        // cleanly to compatible system-RAM HOST_VISIBLE|COHERENT type (without oca) so replay
                        // succeeds deterministically with BDA relocation!
                        uint32_t m_dev = find_mem_type(0xFFFFFFFFu, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                        if (m_dev != use_mti) fb_mtis.push_back(m_dev);
                        for (uint32_t ti = 0u; ti < mem_props.memoryTypeCount; ++ti) {
                            if (ti == use_mti || ti == m_dev) continue;
                            if (mem_props.memoryTypes[ti].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
                                fb_mtis.push_back(ti);
                            }
                        }
                        if (r == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
                            uint32_t m_coh = find_mem_type(0xFFFFFFFFu, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                            if (m_coh != use_mti && m_coh < mem_props.memoryTypeCount) fb_mtis.push_back(m_coh);
                        }
                    }
                    afi.flags &= ~VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
                    for (uint32_t fb_mti : fb_mtis) {
                        mai.memoryTypeIndex = fb_mti;
                        build_mai_pnext(true, false, false);
                        r = AllocateMemory(dev, &mai, nullptr, &m);
                        if (r != VK_SUCCESS) {
                            VkMemoryAllocateInfo plain_fb{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, sz, fb_mti};
                            r = AllocateMemory(dev, &plain_fb, nullptr, &m);
                        }
                        if (r == VK_SUCCESS) { use_mti = fb_mti; break; }
                    }
                }
                if (r != VK_SUCCESS) {
                    VkMemoryAllocateInfo plain{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, sz, use_mti};
                    r = AllocateMemory(dev, &plain, nullptr, &m);
                }
                if (r == VK_SUCCESS && m) {
                    res_versions.on_alloc_mem(id);
                    mems[id] = m;
                    mem_sizes[id] = sz;
                    mem_mtis[id] = use_mti;
                    if (used_oca && opaque_addr != 0ULL) live_oca_ranges[id] = {opaque_addr, sz};
                    else live_oca_ranges.erase(id);
                    mem_img_ranges.erase(id);
                    mem_alias_failed.erase(id);
                    if (live_ded_img) mem_is_ded_img.insert(id);
                    else mem_is_ded_img.erase(id);
                    if (live_ded_buf) mem_ded_buf_id[id] = ded_buf_id;
                    else mem_ded_buf_id.erase(id);
                    if (hv) {
                        void* ptr = nullptr;
                        if (MapMemory(dev, m, 0, sz, 0, &ptr) == VK_SUCCESS && ptr) {
                            std::memset(ptr, 0, (size_t)sz);
                            mapped_ptrs[id] = reinterpret_cast<uint8_t*>(ptr);
                        }
                    } else if (sz >= 4 && sz <= 1024ull * 1024ull * 1024ull && !live_ded_img) {
                        // Zero-initialize DEVICE_LOCAL heaps (matches DX12 WDDM zero-page guarantee for deterministic replay!)
                        VkBufferCreateInfo zbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz,
                            VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
                        VkBuffer zb = VK_NULL_HANDLE;
                        if (CreateBuffer(dev, &zbci, nullptr, &zb) == VK_SUCCESS && zb) {
                            VkMemoryRequirements zmr{};
                            GetBufferMemoryRequirements(dev, zb, &zmr);
                            if ((zmr.memoryTypeBits & (1u << use_mti)) && zmr.size <= sz &&
                                BindBufferMemory(dev, zb, m, 0) == VK_SUCCESS) {
                                // Zero-fill newly allocated DEVICE_LOCAL memory immediately on q_slots[3] (never blocks on
                                // unresolved MQ submits, never lingers in slots[cur_slot].cbs across MQ mode switch, and
                                // costs ~0.01 ms/frame amortized since Kyoto steady-state has <0.05 allocs/frame).
                                VkQueue zq = q_slots[3] ? q_slots[3] : q;
                                if (!sync_mode && seen_mq) {
                                    auto ztick = submit_mq_upload_cmd([&](VkCommandBuffer zcb) {
                                        CmdFillBuffer(zcb, zb, 0, sz & ~3ull, 0u);
                                        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                                        CmdPipelineBarrier(zcb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                           0, 1, &mb, 0, nullptr, 0, nullptr);
                                    });
                                    if (ztick && !device_lost && WaitSemaphores && upload_sem) {
                                        wait_upload_ticket_bounded(*ztick, "ALLOC_MEM zero-fill");
                                    } else if (ztick && !device_lost) {
                                        QueueWaitIdle(zq);
                                    }
                                } else {
                                    ResetCommandBuffer(aux_cb, 0);
                                    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                                    BeginCommandBuffer(aux_cb, &cbi);
                                    CmdFillBuffer(aux_cb, zb, 0, sz & ~3ull, 0u);
                                    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                                    CmdPipelineBarrier(aux_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                       0, 1, &mb, 0, nullptr, 0, nullptr);
                                    EndCommandBuffer(aux_cb);
                                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                                    si.commandBufferCount = 1; si.pCommandBuffers = &aux_cb;
                                    QueueSubmit(zq, 1, &si, VK_NULL_HANDLE);
                                    QueueWaitIdle(zq);
                                }
                            }
                            if (zb) DestroyBuffer(dev, zb, nullptr);
                        }
                    }
                } else {
                    stat_mem_fail++;
                    fprintf(stderr, "[replay] ERROR: AllocateMemory failed r=%d fid=%llu id=0x%llx sz=%llu mti=%u hv=%u oca=0x%llx (mems_live=%zu, mem_types=%u)\n",
                            (int)r, (unsigned long long)fid, (unsigned long long)id, (unsigned long long)sz,
                            use_mti, (unsigned)hv, (unsigned long long)opaque_addr, mems.size(), mem_props.memoryTypeCount);
                    if (strict_replay) {
                        sync_faulted = true;
                        return false;
                    }
                }
                break;
            }
            case SMCL_OP_FREE_MEM: {
                uint64_t id = c.u64();
                if (!c.ok) { stat_decode_errors++; break; }
                auto old = mems.find(id);
                if (old != mems.end()) {
                    bool was_mapped = (mapped_ptrs.count(id) != 0);
                    mapped_ptrs.erase(id);
                    const bool defer = (!sync_mode && has_gpu_work_inflight());
                    auto& dd = slots[cur_slot].destroys;
                    auto ait = mem_alias_bufs.find(id);
                    if (ait != mem_alias_bufs.end()) {
                        if (defer) dd.bufs.push_back(ait->second);
                        else if (DestroyBuffer) DestroyBuffer(dev, ait->second, nullptr);
                        mem_alias_bufs.erase(ait);
                    }
                    if (defer) {
                        dd.mems.push_back({old->second, was_mapped});
                    } else {
                        if (was_mapped && UnmapMemory) UnmapMemory(dev, old->second);
                        if (FreeMemory) FreeMemory(dev, old->second, nullptr);
                    }
                    mems.erase(old);
                }
                res_versions.on_free_mem(id);
                mem_shadows.erase(id);
                mem_sizes.erase(id);
                mem_mtis.erase(id);
                mem_img_ranges.erase(id);
                mem_is_ded_img.erase(id);
                mem_alias_sizes.erase(id);
                mem_ded_buf_id.erase(id);
                mem_full_buf_id.erase(id);
                mem_alias_failed.erase(id);
                live_oca_ranges.erase(id);
                break;
            }
            case SMCL_OP_DESTROY_OBJ: {
                uint8_t kind = c.u8();
                uint64_t oid = c.u64();
                if (!c.ok) { stat_decode_errors++; break; }
                stat_destroys++;
                bool defer = (!sync_mode && has_gpu_work_inflight());
                auto& dd = slots[cur_slot].destroys;
                switch (kind) {
                    case SMCL_DESTROY_BUF: {
                        res_versions.on_destroy_buf(oid);
                        auto it = bufs.find(oid);
                        if (it != bufs.end()) {
                            if (it->second && it->second != dummy_buf) {
                                if (defer) dd.bufs.push_back(it->second);
                                else if (DestroyBuffer) DestroyBuffer(dev, it->second, nullptr);
                            }
                            bufs.erase(it);
                        }
                        buf_sizes.erase(oid);
                        break;
                    }
                    case SMCL_DESTROY_IMG: {
                        res_versions.on_destroy_img(oid);
                        auto it = imgs.find(oid);
                        if (it != imgs.end()) {
                            erase_img_layouts(it->second);
                            if (it->second && it->second != dummy_img) {
                                if (defer) dd.imgs.push_back(it->second);
                                else if (DestroyImage) DestroyImage(dev, it->second, nullptr);
                            }
                            imgs.erase(it);
                        }
                        img_flags.erase(oid);
                        img_metas.erase(oid);
                        auto bit = img_bound_mem.find(oid);
                        if (bit != img_bound_mem.end()) {
                            if (bit->second.ded_mem) {
                                if (defer) dd.mems.push_back({bit->second.ded_mem, false});
                                else if (FreeMemory) FreeMemory(dev, bit->second.ded_mem, nullptr);
                            }
                            auto rit = mem_img_ranges.find(bit->second.mid);
                            if (rit != mem_img_ranges.end()) {
                                auto& v = rit->second;
                                for (size_t k = 0; k < v.size(); ++k) {
                                    if (v[k].first == bit->second.lo && v[k].second == bit->second.hi) {
                                        v.erase(v.begin() + k);
                                        break;
                                    }
                                }
                            }
                            img_bound_mem.erase(bit);
                        }
                        break;
                    }
                    case SMCL_DESTROY_IVIEW: {
                        auto it = views.find(oid);
                        if (it != views.end()) {
                            if (it->second && it->second != dummy_view) {
                                if (defer) dd.iviews.push_back(it->second);
                                else if (DestroyImageView) DestroyImageView(dev, it->second, nullptr);
                            }
                            views.erase(it);
                        }
                        view_metas.erase(oid);
                        break;
                    }
                    case SMCL_DESTROY_BVIEW: {
                        auto it = bviews.find(oid);
                        if (it != bviews.end()) {
                            if (it->second && it->second != dummy_bview) {
                                if (defer) dd.bviews.push_back(it->second);
                                else if (DestroyBufferView) DestroyBufferView(dev, it->second, nullptr);
                            }
                            bviews.erase(it);
                        }
                        break;
                    }
                    case SMCL_DESTROY_MOD: {
                        auto it = mods.find(oid);
                        if (it != mods.end()) {
                            if (it->second) deferred_mods.push_back(it->second);
                            mods.erase(it);
                        }
                        break;
                    }
                    case SMCL_DESTROY_PIPE: {
                        lazy_pipes.erase(oid);
                        tap_saved_gfx_pipes.erase(oid);
                        tap_saved_comp_pipes.erase(oid);
                        taint_pipe_reflects.erase(oid);
                        pipe_metas.erase(oid);
                        // N07: purge ALL derived Asset-MRT, ID-Pass, and Taint pipeline caches on destroy/ID reuse!
                        auto retire_derived_pipe = [&](VkPipeline dp) {
                            if (!dp) return;
                            if (defer) dd.pipes.push_back(dp);
                            else if (DestroyPipeline) DestroyPipeline(dev, dp, nullptr);
                        };
                        for (auto ait = tap_asset_pipes.begin(); ait != tap_asset_pipes.end(); ) {
                            if (ait->first.pipe_id == oid) {
                                retire_derived_pipe(ait->second);
                                ait = tap_asset_pipes.erase(ait);
                            } else {
                                ++ait;
                            }
                        }
                        {
                            auto ikit = tap_id_pipe_keys_by_oid.find(oid);
                            if (ikit != tap_id_pipe_keys_by_oid.end()) {
                                for (uint64_t k : ikit->second) {
                                    auto pit = tap_id_pipes.find(k);
                                    if (pit != tap_id_pipes.end()) {
                                        retire_derived_pipe(pit->second);
                                        tap_id_pipes.erase(pit);
                                    }
                                }
                                tap_id_pipe_keys_by_oid.erase(ikit);
                            }
                        }
                        {
                            auto cit = taint_comp_pipes.find(oid);
                            if (cit != taint_comp_pipes.end()) {
                                retire_derived_pipe(cit->second);
                                taint_comp_pipes.erase(cit);
                            }
                        }
                        for (uint64_t mask = 0u; mask < 4u; ++mask) {
                            const uint64_t tk = (oid * 0x9E3779B97F4A7C15ull) ^ mask;
                            auto git = taint_gfx_pipes.find(tk);
                            if (git != taint_gfx_pipes.end()) {
                                retire_derived_pipe(git->second);
                                taint_gfx_pipes.erase(git);
                            }
                        }
                        auto it = pipes.find(oid);
                        if (it != pipes.end()) {
                            if (it->second) {
                                if (defer) dd.pipes.push_back(it->second);
                                else if (DestroyPipeline) DestroyPipeline(dev, it->second, nullptr);
                            }
                            pipes.erase(it);
                        }
                        break;
                    }
                    case SMCL_DESTROY_SAMP: {
                        auto it = samps.find(oid);
                        if (it != samps.end()) {
                            if (it->second && it->second != dummy_samp) {
                                if (defer) dd.samps.push_back(it->second);
                                else if (DestroySampler) DestroySampler(dev, it->second, nullptr);
                            }
                            samps.erase(it);
                        }
                        break;
                    }
                    case SMCL_DESTROY_DSL: {
                        auto it = dsls.find(oid);
                        if (it != dsls.end()) {
                            if (it->second) {
                                if (defer) dd.dsls.push_back(it->second);
                                else if (DestroyDescriptorSetLayout) DestroyDescriptorSetLayout(dev, it->second, nullptr);
                            }
                            dsls.erase(it);
                        }
                        dsl_metas.erase(oid);
                        ds_renamer.on_destroy_dsl(oid);
                        break;
                    }
                    case SMCL_DESTROY_PL: {
                        auto it = pls.find(oid);
                        if (it != pls.end()) {
                            if (it->second) deferred_pls.push_back(it->second);
                            pls.erase(it);
                        }
                        break;
                    }
                    case SMCL_DESTROY_FB: {
                        auto it = fbs.find(oid);
                        if (it != fbs.end()) {
                            if (it->second) {
                                if (defer) dd.fbs.push_back(it->second);
                                else if (DestroyFramebuffer) DestroyFramebuffer(dev, it->second, nullptr);
                            }
                            fbs.erase(it);
                        }
                        fb_metas.erase(oid);
                        break;
                    }
                    case SMCL_DESTROY_RP: {
                        auto it = rps.find(oid);
                        if (it != rps.end()) {
                            if (it->second) deferred_rps.push_back(it->second);
                            rps.erase(it);
                        }
                        rp_metas.erase(oid);
                        break;
                    }
                    case SMCL_DESTROY_QPOOL: {
                        auto it = qpools.find(oid);
                        if (it != qpools.end()) {
                            if (it->second) {
                                if (defer) dd.qpools.push_back(it->second);
                                else if (DestroyQueryPool) DestroyQueryPool(dev, it->second, nullptr);
                            }
                            qpools.erase(it);
                        }
                        break;
                    }
                    case SMCL_DESTROY_SEM: {
                        auto it = sems.find(oid);
                        if (it != sems.end()) {
                            if (it->second) {
                                if (defer) dd.sems.push_back(it->second);
                                else if (DestroySemaphore) DestroySemaphore(dev, it->second, nullptr);
                            }
                            sems.erase(it);
                            bin_sem_gpu_signaled.erase(oid);
                        }
                        break;
                    }
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                    case SMCL_DESTROY_AS: {
                        auto it = asses.find(oid);
                        if (it != asses.end()) {
                            if (it->second) {
                                if (defer) dd.asses.push_back(it->second);
                                else if (DestroyAccelerationStructureKHR) DestroyAccelerationStructureKHR(dev, it->second, nullptr);
                            }
                            asses.erase(it);
                        }
                        as_sizes.erase(oid);
                        break;
                    }
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
                    case SMCL_DESTROY_MICROMAP: {
                        auto it = micromaps.find(oid);
                        if (it != micromaps.end()) {
                            if (it->second) {
                                if (defer) dd.micromaps.push_back(it->second);
                                else if (DestroyMicromapEXT) DestroyMicromapEXT(dev, it->second, nullptr);
                            }
                            micromaps.erase(it);
                        }
                        break;
                    }
#endif
                    default: break;
                }
                break;
            }
            case SMCL_OP_CREATE_BUFFER:
            case SMCL_OP_CREATE_BUFFER_V2: {
                uint64_t id = c.u64(), sz = c.u64();
                uint32_t usage = c.u32(), sharing = c.u32();
                (void)sharing;
                uint32_t flags = 0u;
                uint64_t opaque_addr = 0ULL;
                if (op == SMCL_OP_CREATE_BUFFER_V2) {
                    flags = c.u32();
                    opaque_addr = c.u64();
                }
                if (!has_bda_cr) { flags &= ~VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT; opaque_addr = 0ULL; }
                else if (opaque_addr != 0ULL) flags |= VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
                VkBufferOpaqueCaptureAddressCreateInfo boca{VK_STRUCTURE_TYPE_BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO, nullptr, opaque_addr};
                VkBufferUsageFlags eff_usage = (VkBufferUsageFlags)usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                    (tap_cfg.id_pass_enabled ? (VkBufferUsageFlags)VK_BUFFER_USAGE_TRANSFER_SRC_BIT : (VkBufferUsageFlags)0u);
                VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    (has_bda_cr && opaque_addr != 0ULL) ? (void*)&boca : nullptr,
                    (VkBufferCreateFlags)flags, sz, eff_usage, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
                VkBuffer b = VK_NULL_HANDLE;
                VkResult br = CreateBuffer(dev, &bci, nullptr, &b);
                if (br != VK_SUCCESS && !sync_mode && opaque_addr != 0ULL) {
                    bool has_deferred_any = false;
                    for (size_t s = 0; s < NUM_SLOTS; ++s) {
                        if (!slots[s].destroys.empty()) { has_deferred_any = true; break; }
                    }
                    if (has_gpu_work_inflight() || has_deferred_any) {
                        drain_all_gpu(DrainReason::MemHazard);
                        br = CreateBuffer(dev, &bci, nullptr, &b);
                    }
                    if (br != VK_SUCCESS && !mem_alias_bufs.empty()) {
                        drain_all_gpu(DrainReason::MemHazard);
                        destroy_aliases();
                        br = CreateBuffer(dev, &bci, nullptr, &b);
                    }
                }
                if (br != VK_SUCCESS && eff_usage != (VkBufferUsageFlags)usage) {
                    bci.usage = (VkBufferUsageFlags)usage;
                    br = CreateBuffer(dev, &bci, nullptr, &b);
                }
                if (br != VK_SUCCESS && (opaque_addr != 0ULL || (flags & VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT))) {
                    stat_bda_cr_fallback++;
                    fprintf(stderr, "[replay] WARN: CREATE_BUF_V2 bda_cr_fb #%llu fid=%llu id=0x%llx sz=%llu u=0x%x oca=0x%llx r=%d\n",
                            (unsigned long long)stat_bda_cr_fallback, (unsigned long long)fid, (unsigned long long)id,
                            (unsigned long long)sz, usage, (unsigned long long)opaque_addr, (int)br);
                    bci.pNext = nullptr;
                    bci.flags &= ~VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
                    br = CreateBuffer(dev, &bci, nullptr, &b);
                }
                if (br == VK_SUCCESS && b) { bufs[id] = b; buf_sizes[id] = sz; res_versions.on_create_buf(id); }
                else {
                    stat_buf_fail++;
                    if (stat_buf_fail <= 10)
                        fprintf(stderr, "[replay] WARN: CreateBuffer failed r=%d id=0x%llx sz=%llu u=0x%x fl=0x%x oca=0x%llx\n",
                                (int)br, (unsigned long long)id, (unsigned long long)sz, usage, flags, (unsigned long long)opaque_addr);
                }
                break;
            }
            case SMCL_OP_QUEUE_BIND_SPARSE: {
                if (!sync_mode && has_gpu_work_inflight()) drain_all_gpu();
                uint32_t info_cnt = c.u32();
                std::vector<VkBindSparseInfo> infos(info_cnt);
                std::vector<std::vector<VkSparseBufferMemoryBindInfo>> sbb_vec(info_cnt);
                std::vector<std::vector<std::vector<VkSparseMemoryBind>>> sbb_binds(info_cnt);
                std::vector<std::vector<VkSparseImageOpaqueMemoryBindInfo>> sio_vec(info_cnt);
                std::vector<std::vector<std::vector<VkSparseMemoryBind>>> sio_binds(info_cnt);
                std::vector<std::vector<VkSparseImageMemoryBindInfo>> sib_vec(info_cnt);
                std::vector<std::vector<std::vector<VkSparseImageMemoryBind>>> sib_binds(info_cnt);
                for (uint32_t i = 0; i < info_cnt; ++i) {
                    infos[i] = {VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
                    uint32_t bbc = c.u32();
                    sbb_binds[i].resize(bbc);
                    for (uint32_t j = 0; j < bbc; ++j) {
                        uint64_t bid = c.u64();
                        uint32_t bc = c.u32();
                        VkBuffer lb = lookup(bufs, bid);
                        sbb_binds[i][j].resize(bc);
                        for (uint32_t k = 0; k < bc; ++k) {
                            auto& b = sbb_binds[i][j][k];
                            b.resourceOffset = c.u64();
                            b.size = c.u64();
                            uint64_t mid = c.u64();
                            b.memory = mid ? lookup(mems, mid) : VK_NULL_HANDLE;
                            b.memoryOffset = c.u64();
                            b.flags = (VkSparseMemoryBindFlags)c.u32();
                        }
                        if (lb && bc > 0) sbb_vec[i].push_back({lb, bc, sbb_binds[i][j].data()});
                    }
                    uint32_t ioc = c.u32();
                    sio_binds[i].resize(ioc);
                    for (uint32_t j = 0; j < ioc; ++j) {
                        uint64_t iid = c.u64();
                        uint32_t bc = c.u32();
                        VkImage li = lookup(imgs, iid);
                        sio_binds[i][j].resize(bc);
                        for (uint32_t k = 0; k < bc; ++k) {
                            auto& b = sio_binds[i][j][k];
                            b.resourceOffset = c.u64();
                            b.size = c.u64();
                            uint64_t mid = c.u64();
                            b.memory = mid ? lookup(mems, mid) : VK_NULL_HANDLE;
                            b.memoryOffset = c.u64();
                            b.flags = (VkSparseMemoryBindFlags)c.u32();
                        }
                        if (li && bc > 0) sio_vec[i].push_back({li, bc, sio_binds[i][j].data()});
                    }
                    uint32_t ibc = c.u32();
                    sib_binds[i].resize(ibc);
                    for (uint32_t j = 0; j < ibc; ++j) {
                        uint64_t iid = c.u64();
                        uint32_t bc = c.u32();
                        VkImage li = lookup(imgs, iid);
                        sib_binds[i][j].resize(bc);
                        for (uint32_t k = 0; k < bc; ++k) {
                            auto& b = sib_binds[i][j][k];
                            c.pod(b.subresource);
                            c.pod(b.offset);
                            c.pod(b.extent);
                            uint64_t mid = c.u64();
                            b.memory = mid ? lookup(mems, mid) : VK_NULL_HANDLE;
                            b.memoryOffset = c.u64();
                            b.flags = (VkSparseMemoryBindFlags)c.u32();
                        }
                        if (li && bc > 0) sib_vec[i].push_back({li, bc, sib_binds[i][j].data()});
                    }
                    infos[i].bufferBindCount = (uint32_t)sbb_vec[i].size();
                    infos[i].pBufferBinds = sbb_vec[i].empty() ? nullptr : sbb_vec[i].data();
                    infos[i].imageOpaqueBindCount = (uint32_t)sio_vec[i].size();
                    infos[i].pImageOpaqueBinds = sio_vec[i].empty() ? nullptr : sio_vec[i].data();
                    infos[i].imageBindCount = (uint32_t)sib_vec[i].size();
                    infos[i].pImageBinds = sib_vec[i].empty() ? nullptr : sib_vec[i].data();
                }
                if (QueueBindSparse && info_cnt > 0) {
                    VkResult sr = QueueBindSparse(q, info_cnt, infos.data(), VK_NULL_HANDLE);
                    if (sr == VK_SUCCESS) { QueueWaitIdle(q); stat_sparse_binds++; }
                    else {
                        stat_sparse_fail++;
                        if (stat_sparse_fail <= 10) fprintf(stderr, "[replay] WARN: QueueBindSparse failed r=%d\n", (int)sr);
                    }
                }
                break;
            }
            case SMCL_OP_BIND_BUF_MEM: {
                uint64_t bid = c.u64(), mid = c.u64(), off = c.u64();
                buf_bind_mem[bid] = {mid, off};
                res_versions.on_bind_buf(bid, mid, off);
                VkBuffer b = lookup(bufs, bid); VkDeviceMemory m = lookup(mems, mid);
                if (b && m) {
                    VkResult bbr = BindBufferMemory(dev, b, m, off);
                    if (bbr != VK_SUCCESS) {
                        stat_buf_bind_fail++;
                        if (stat_buf_bind_fail <= 10)
                            fprintf(stderr, "[replay] WARN: BindBufferMemory failed r=%d bid=0x%llx mid=0x%llx off=%llu\n",
                                    (int)bbr, (unsigned long long)bid, (unsigned long long)mid, (unsigned long long)off);
                    } else if (off == 0) {
                        auto bsit = buf_sizes.find(bid);
                        auto msit = mem_sizes.find(mid);
                        if (bsit != buf_sizes.end() && msit != mem_sizes.end() && bsit->second >= msit->second) {
                            mem_full_buf_id[mid] = bid;
                        }
                    }
                }
                break;
            }
            case SMCL_OP_GET_BDA: {
                uint64_t bid = c.u64(), rec_bda = c.u64(), bsz = c.u64();
                VkBuffer b = lookup(bufs, bid);
                if (b && rec_bda && GetBufferDeviceAddress) {
                    VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, b};
                    VkDeviceAddress live_bda = GetBufferDeviceAddress(dev, &ai);
                    auto sit = buf_sizes.find(bid);
                    if (sit != buf_sizes.end() && sit->second > bsz) bsz = sit->second;
                    if (live_bda == rec_bda) {
                        stat_bda_exact++;
                    } else {
                        stat_bda_reloc++;
                        if (stat_bda_reloc <= 5)
                            fprintf(stderr, "[replay] NOTE: BDA reloc #%llu buf=0x%llx rec=0x%llx live=0x%llx sz=%llu\n",
                                    (unsigned long long)stat_bda_reloc, (unsigned long long)bid,
                                    (unsigned long long)rec_bda, (unsigned long long)live_bda, (unsigned long long)bsz);
                        register_bda(rec_bda, bsz, live_bda);
                    }
                }
                break;
            }
            case SMCL_OP_CREATE_IMAGE:
            case SMCL_OP_CREATE_IMAGE_V2: {
                uint64_t id = c.u64();
                VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
                ici.imageType = (VkImageType)c.u32();
                ici.format = (VkFormat)c.u32();
                ici.extent.width = c.u32(); ici.extent.height = c.u32(); ici.extent.depth = c.u32();
                ici.mipLevels = c.u32(); ici.arrayLayers = c.u32();
                ici.samples = (VkSampleCountFlagBits)c.u32();
                ici.tiling = (VkImageTiling)c.u32();
                ici.usage = (VkImageUsageFlags)c.u32();
                ici.flags = (VkImageCreateFlags)c.u32();
                ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                std::vector<VkFormat> vfmts;
                VkImageFormatListCreateInfo flci{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
                if (op == SMCL_OP_CREATE_IMAGE_V2) {
                    uint32_t vfc = c.u32();
                    vfmts.resize(vfc);
                    for (uint32_t k = 0; k < vfc; ++k) c.pod(vfmts[k]);
                    if (vfc) { flci.viewFormatCount = vfc; flci.pViewFormats = vfmts.data(); ici.pNext = &flci; }
                }
                VkImage im = VK_NULL_HANDLE;
                bool want_clear_usage = ((ici.flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) == 0u);
                bool want_tap_src = (tap_cfg.enabled && want_clear_usage &&
                    ((ici.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) != 0u));
                VkImageUsageFlags orig_u = ici.usage;
                if (want_clear_usage) ici.usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
                if (want_tap_src) ici.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                VkResult cr = CreateImage(dev, &ici, nullptr, &im);
                if (cr != VK_SUCCESS && want_tap_src && (orig_u & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0u) {
                    ici.usage = orig_u | (want_clear_usage ? (VkImageUsageFlags)VK_IMAGE_USAGE_TRANSFER_DST_BIT : (VkImageUsageFlags)0u);
                    cr = CreateImage(dev, &ici, nullptr, &im);
                }
                if (cr != VK_SUCCESS && want_clear_usage && (orig_u & VK_IMAGE_USAGE_TRANSFER_DST_BIT) == 0u) {
                    ici.usage = orig_u;
                    cr = CreateImage(dev, &ici, nullptr, &im);
                }
                if (cr == VK_SUCCESS && im) {
                    res_versions.on_create_img(id);
                    imgs[id] = im;
                    img_flags[id] = ici.flags;
                    img_metas[id] = {ici.format, ici.mipLevels, ici.arrayLayers,
                        (ici.usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0u,
                        ici.extent.width, ici.extent.height, (uint32_t)ici.samples, false,
                        (ici.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0u,
                        (uint32_t)orig_u, (uint32_t)ici.flags, 0u, 0u};
                    layout_tracker.set_whole(im, VK_IMAGE_LAYOUT_UNDEFINED);
                } else {
                    stat_img_fail++;
                    if (stat_img_fail <= 10)
                        fprintf(stderr, "[replay] WARN: CreateImage failed id=0x%llx fmt=%d %ux%ux%u u=0x%x fl=0x%x\n",
                                (unsigned long long)id, (int)ici.format, ici.extent.width, ici.extent.height, ici.extent.depth,
                                (unsigned)ici.usage, (unsigned)ici.flags);
                }
                break;
            }
            case SMCL_OP_BIND_IMG_MEM: {
                uint64_t iid = c.u64(), mid = c.u64(), off = c.u64();
                VkImage im = lookup(imgs, iid); VkDeviceMemory m = lookup(mems, mid);
                if (im && m) {
                    VkMemoryRequirements imr{};
                    GetImageMemoryRequirements(dev, im, &imr);
                    bool is_hv = (mapped_ptrs.count(mid) != 0);
                    if (is_hv) {
                        auto imit = img_metas.find(iid);
                        if (imit != img_metas.end()) imit->second.write_ops |= (1u << 8u);
                    }
                    auto mit = mem_sizes.find(mid);
                    auto tit = mem_mtis.find(mid);
                    VkDeviceSize msz = (mit != mem_sizes.end()) ? mit->second : 0;
                    uint32_t mti = (tit != mem_mtis.end()) ? tit->second : 0u;
                    bool overlap = false;
                    if (!is_hv && imr.size > 0) {
                        auto rit = mem_img_ranges.find(mid);
                        if (rit != mem_img_ranges.end()) {
                            for (const auto& rg : rit->second) {
                                if (off < rg.second && (off + imr.size) > rg.first) { overlap = true; break; }
                            }
                        }
                    }
                    bool ok_sz = (off + imr.size <= msz);
                    bool ok_al = (imr.alignment == 0 || (off % imr.alignment) == 0);
                    bool ok_mt = ((imr.memoryTypeBits & (1u << mti)) != 0u);
                    // Preserve 1:1 DX12 placed-resource memory aliasing whenever the target ICD satisfies
                    // size, alignment, and memoryTypeBits (same-ICD RTX HW or SmRast). Only fall back to
                    // isolated dedicated memory when cross-ICD tiling/alignment requirements differ.
                    bool force_ded = (getenv("SMRAST_REPLAY_DED_IMG") != nullptr && atoi(getenv("SMRAST_REPLAY_DED_IMG")) != 0);
                    const PlacedImageBindDecision bind_dec =
                        classify_placed_image_bind(force_ded, ok_sz, ok_al, ok_mt, overlap, strict_replay);
                    bool fit = (bind_dec == PlacedImageBindDecision::DirectBind);
                    VkResult ir = fit ? BindImageMemory(dev, im, m, off) : VK_ERROR_UNKNOWN;
                    bool bound_ok = false;
                    bool used_dedicated = false;
                    if (ir == VK_SUCCESS) {
                        bound_ok = true;
                        if (!is_hv && imr.size > 0) {
                            mem_img_ranges[mid].push_back({off, off + imr.size});
                            img_bound_mem[iid] = {mid, off, off + imr.size, VK_NULL_HANDLE};
                        }
                    } else {
                        if (bind_dec == PlacedImageBindDecision::StrictAliasBroken) {
                            stat_img_alias_broken++;
                            fprintf(stderr, "[replay] ERROR: BIND_IMG_MEM cross-arch placed alias broken (strict-replay): iid=0x%llx mid=0x%llx off=%llu imr_sz=%llu msz=%llu align=%llu mtBits=0x%x mti=%u\n",
                                    (unsigned long long)iid, (unsigned long long)mid, (unsigned long long)off,
                                    (unsigned long long)imr.size, (unsigned long long)msz, (unsigned long long)imr.alignment,
                                    (unsigned)imr.memoryTypeBits, (unsigned)mti);
                        }
                        if (force_ded || overlap) stat_img_ovl_dedicated++;
                        else if (!ok_sz) stat_img_fit_size++;
                        else if (!ok_al) stat_img_fit_align++;
                        else if (!ok_mt) stat_img_fit_mti++;
                        else stat_img_bind_fail++;
                        if (!force_ded && (stat_img_fit_size + stat_img_fit_align + stat_img_fit_mti + stat_img_bind_fail) <= 8u) {
                            auto imit_d = img_metas.find(iid);
                            fprintf(stderr, "[replay] NOTE: BIND_IMG_MEM cross-arch fallback (sz=%d al=%d mt=%d ovl=%d) iid=0x%llx fmt=%d %ux%u off=%llu imr_sz=%llu msz=%llu align=%llu mtBits=0x%x mti=%u\n",
                                    (int)ok_sz, (int)ok_al, (int)ok_mt, (int)overlap,
                                    (unsigned long long)iid, imit_d != img_metas.end() ? (int)imit_d->second.fmt : -1,
                                    imit_d != img_metas.end() ? imit_d->second.w : 0u,
                                    imit_d != img_metas.end() ? imit_d->second.h : 0u,
                                    (unsigned long long)off, (unsigned long long)imr.size, (unsigned long long)msz,
                                    (unsigned long long)imr.alignment, (unsigned)imr.memoryTypeBits, (unsigned)mti);
                        }
                        VkMemoryDedicatedAllocateInfo idai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, nullptr, im, VK_NULL_HANDLE};
                        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &idai, imr.size,
                            find_mem_type(imr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                        VkDeviceMemory dm = VK_NULL_HANDLE;
                        VkResult ar = AllocateMemory(dev, &mai, nullptr, &dm);
                        if (ar != VK_SUCCESS) { mai.pNext = nullptr; ar = AllocateMemory(dev, &mai, nullptr, &dm); }
                        if (ar == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
                            uint32_t hv_mti = find_mem_type(imr.memoryTypeBits,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                            if (hv_mti < mem_props.memoryTypeCount && hv_mti != mai.memoryTypeIndex &&
                                (imr.memoryTypeBits & (1u << hv_mti))) {
                                mai.pNext = nullptr;
                                mai.memoryTypeIndex = hv_mti;
                                ar = AllocateMemory(dev, &mai, nullptr, &dm);
                            }
                        }
                        if (ar == VK_SUCCESS && dm) {
                            if (BindImageMemory(dev, im, dm, 0) == VK_SUCCESS) { bound_ok = true; used_dedicated = true; }
                            else stat_img_bind_fail++;
                            img_bound_mem[iid] = {0, 0, 0, dm};
                        } else {
                            stat_mem_fail++;
                        }
                    }
                    // Zero-clear newly created dedicated images (both fallback and app-dedicated DEVICE_LOCAL);
                    // NEVER wipe app placed-heap memory (those heaps are already zeroed once at ALLOC_MEM!).
                    bool is_app_ded_img = (mem_is_ded_img.count(mid) != 0);
                    if (bound_ok && (used_dedicated || is_app_ded_img) && !is_hv) {
                        auto im_it = img_metas.find(iid);
                        if (im_it != img_metas.end()) {
                            VkFormat fmt = im_it->second.fmt;
                            bool is_ds = (fmt == VK_FORMAT_D16_UNORM || fmt == VK_FORMAT_X8_D24_UNORM_PACK32 ||
                                          fmt == VK_FORMAT_D32_SFLOAT || fmt == VK_FORMAT_S8_UINT ||
                                          fmt == VK_FORMAT_D16_UNORM_S8_UINT || fmt == VK_FORMAT_D24_UNORM_S8_UINT ||
                                          fmt == VK_FORMAT_D32_SFLOAT_S8_UINT);
                            bool is_bc = (fmt >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && fmt <= VK_FORMAT_BC7_SRGB_BLOCK);
                            const bool do_clear = im_it->second.can_xfer_dst && !is_bc;
                            if (do_clear || used_dedicated) {
                                VkImageAspectFlags asp = is_ds ? ((fmt == VK_FORMAT_S8_UINT) ? VK_IMAGE_ASPECT_STENCIL_BIT
                                    : ((fmt == VK_FORMAT_D16_UNORM || fmt == VK_FORMAT_X8_D24_UNORM_PACK32 || fmt == VK_FORMAT_D32_SFLOAT)
                                       ? VK_IMAGE_ASPECT_DEPTH_BIT : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)))
                                    : VK_IMAGE_ASPECT_COLOR_BIT;
                                VkImageSubresourceRange srr{asp, 0, im_it->second.mips, 0, im_it->second.layers};
                                VkQueue cq = q_slots[3] ? q_slots[3] : q;
                                if (!sync_mode && seen_mq) {
                                    auto ctick = submit_mq_upload_cmd([&](VkCommandBuffer ccb) {
                                        if (do_clear) {
                                            VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im, srr};
                                            CmdPipelineBarrier(ccb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);
                                            if (is_ds) {
                                                VkClearDepthStencilValue dsv{0.0f, 0u};
                                                CmdClearDepthStencilImage(ccb, im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &dsv, 1, &srr);
                                            } else {
                                                VkClearColorValue cv{};
                                                CmdClearColorImage(ccb, im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &srr);
                                            }
                                            VkImageMemoryBarrier b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im, srr};
                                            CmdPipelineBarrier(ccb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);
                                        } else {
                                            VkImageMemoryBarrier b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im, srr};
                                            CmdPipelineBarrier(ccb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);
                                        }
                                    });
                                    if (ctick && !device_lost && WaitSemaphores && upload_sem) {
                                        wait_upload_ticket_bounded(*ctick, "BIND_IMG_MEM zero-clear");
                                    } else if (ctick && !device_lost) {
                                        QueueWaitIdle(cq);
                                    }
                                } else {
                                    ResetCommandBuffer(aux_cb, 0);
                                    VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
                                    BeginCommandBuffer(aux_cb, &cbi);
                                    if (do_clear) {
                                        VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                                            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im, srr};
                                        CmdPipelineBarrier(aux_cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);
                                        if (is_ds) {
                                            VkClearDepthStencilValue dsv{0.0f, 0u};
                                            CmdClearDepthStencilImage(aux_cb, im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &dsv, 1, &srr);
                                        } else {
                                            VkClearColorValue cv{};
                                            CmdClearColorImage(aux_cb, im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &srr);
                                        }
                                        VkImageMemoryBarrier b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im, srr};
                                        CmdPipelineBarrier(aux_cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);
                                    } else {
                                        VkImageMemoryBarrier b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im, srr};
                                        CmdPipelineBarrier(aux_cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);
                                    }
                                    EndCommandBuffer(aux_cb);
                                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &aux_cb;
                                    QueueSubmit(cq, 1, &si, VK_NULL_HANDLE); QueueWaitIdle(cq);
                                }
                                layout_tracker.set_whole(im, VK_IMAGE_LAYOUT_GENERAL);
                            }
                        }
                    }
                }
                break;
            }
            case SMCL_OP_CREATE_SWAPCHAIN_IMG: {
                uint64_t id = c.u64();
                VkFormat fmt = (VkFormat)c.u32();
                uint32_t w = c.u32(), h = c.u32();
                VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, fmt,
                    {w, h, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
                VkImage im = VK_NULL_HANDLE;
                if (CreateImage(dev, &ici, nullptr, &im) == VK_SUCCESS && im) {
                    VkMemoryRequirements mr{};
                    GetImageMemoryRequirements(dev, im, &mr);
                    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
                        find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                    VkDeviceMemory sm = VK_NULL_HANDLE;
                    if (AllocateMemory(dev, &mai, nullptr, &sm) == VK_SUCCESS && sm) BindImageMemory(dev, im, sm, 0);
                    imgs[id] = im;
                    img_metas[id] = {fmt, 1u, 1u, true, w, h, 1u, true, true};
                }
                break;
            }
            case SMCL_OP_CREATE_IMG_VIEW:
            case SMCL_OP_CREATE_IMG_VIEW_V2: {
                uint64_t vid = c.u64(), iid = c.u64();
                VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
                vci.image = lookup(imgs, iid);
                vci.viewType = (VkImageViewType)c.u32();
                vci.format = (VkFormat)c.u32();
                vci.subresourceRange.aspectMask = (VkImageAspectFlags)c.u32();
                vci.subresourceRange.baseMipLevel = c.u32();
                vci.subresourceRange.levelCount = c.u32();
                vci.subresourceRange.baseArrayLayer = c.u32();
                vci.subresourceRange.layerCount = c.u32();
                vci.components.r = (VkComponentSwizzle)c.u8();
                vci.components.g = (VkComponentSwizzle)c.u8();
                vci.components.b = (VkComponentSwizzle)c.u8();
                vci.components.a = (VkComponentSwizzle)c.u8();
                VkImageViewUsageCreateInfo ivu{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
                VkImageViewMinLodCreateInfoEXT ivml{VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT};
                VkImageViewSlicedCreateInfoEXT ivsl{VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT};
                if (op == SMCL_OP_CREATE_IMG_VIEW_V2) {
                    uint8_t em = c.u8();
                    auto link_v = [&](void* s) {
                        reinterpret_cast<VkBaseOutStructure*>(s)->pNext = const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(vci.pNext));
                        vci.pNext = s;
                    };
                    if (em & 1u) { ivu.usage = (VkImageUsageFlags)c.u32(); link_v(&ivu); }
                    if (em & 2u) { c.pod(ivml.minLod); if (has_min_lod) link_v(&ivml); }
                    if (em & 4u) { ivsl.sliceOffset = c.u32(); ivsl.sliceCount = c.u32(); if (has_sliced_3d) link_v(&ivsl); }
                }
                VkImageView v = VK_NULL_HANDLE;
                VkResult vr = vci.image ? CreateImageView(dev, &vci, nullptr, &v) : VK_ERROR_UNKNOWN;
                if (vr == VK_SUCCESS && v) {
                    views[vid] = v;
                    if (tap_cfg.enabled) {
                        view_metas[vid] = {iid, vci.format, vci.subresourceRange.aspectMask,
                                           vci.subresourceRange.baseMipLevel, vci.subresourceRange.baseArrayLayer};
                        view_to_img_id[vid] = iid;
                    }
                } else {
                    stat_iview_fail++;
                    if (stat_iview_fail <= 10)
                        fprintf(stderr, "[replay] WARN: CreateImageView failed r=%d vid=0x%llx iid=0x%llx fmt=%d vt=%d\n",
                                (int)vr, (unsigned long long)vid, (unsigned long long)iid, (int)vci.format, (int)vci.viewType);
                }
                break;
            }
            case SMCL_OP_CREATE_BUF_VIEW:
            case SMCL_OP_CREATE_BUF_VIEW_V2: {
                uint64_t bvid = c.u64(), bid = c.u64();
                VkBufferViewCreateInfo bvci{VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO};
                bvci.buffer = lookup(bufs, bid);
                bvci.format = (VkFormat)c.u32();
                bvci.offset = c.u64();
                bvci.range = c.u64();
                uint64_t usage2 = (op == SMCL_OP_CREATE_BUF_VIEW_V2) ? c.u64() : 0ULL;
                VkBufferUsageFlags2CreateInfoKHR bu2{VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR, nullptr, (VkBufferUsageFlags2KHR)usage2};
                if (usage2 != 0ULL && has_maint5) bvci.pNext = &bu2;
                VkBufferView bv = VK_NULL_HANDLE;
                VkResult bvr = (bvci.buffer && CreateBufferView) ? CreateBufferView(dev, &bvci, nullptr, &bv) : VK_ERROR_UNKNOWN;
                if (bvr == VK_SUCCESS && bv) bviews[bvid] = bv;
                else {
                    stat_bview_fail++;
                    if (stat_bview_fail <= 10)
                        fprintf(stderr, "[replay] WARN: CreateBufferView failed r=%d bvid=0x%llx bid=0x%llx fmt=%d\n",
                                (int)bvr, (unsigned long long)bvid, (unsigned long long)bid, (int)bvci.format);
                }
                break;
            }
            case SMCL_OP_CREATE_SAMPLER:
            case SMCL_OP_CREATE_SAMPLER_V2: {
                uint64_t sid = c.u64();
                VkSamplerCreateInfo sci{};
                if (!c.pod(sci)) break;
                sci.pNext = nullptr;
                VkSamplerCustomBorderColorCreateInfoEXT cbc{VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
                VkSamplerReductionModeCreateInfo rmc{VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO};
                if (op == SMCL_OP_CREATE_SAMPLER_V2) {
                    uint8_t em = c.u8();
                    auto link_s = [&](void* s) {
                        reinterpret_cast<VkBaseOutStructure*>(s)->pNext = const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(sci.pNext));
                        sci.pNext = s;
                    };
                    if (em & 1u) { c.pod(cbc.customBorderColor); cbc.format = (VkFormat)c.u32(); if (has_custom_border) link_s(&cbc); }
                    if (em & 2u) { rmc.reductionMode = (VkSamplerReductionMode)c.u32(); link_s(&rmc); }
                }
                VkSampler s = VK_NULL_HANDLE;
                if (CreateSampler(dev, &sci, nullptr, &s) == VK_SUCCESS && s) samps[sid] = s;
                else stat_samp_fail++;
                break;
            }
            case SMCL_OP_SHADER_MODULE: {
                uint64_t mid = c.u64(); uint32_t cb_sz = c.u32(); uint64_t h0 = c.u64(), h1 = c.u64();
                (void)cb_sz;
                std::string pf = find_pool_file(pool_dir, h0, h1, "spv");
                std::vector<uint8_t> spv;
                if (!pf.empty() && zstd.read_file(pf, spv) && spv.size() >= 20) {
                    uint64_t skey = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
                    mod_spv_key[mid] = skey;
                    uint64_t sh = 0ull;
                    if (tap_cfg.enabled) {
                        sh = sm_replay_tap_hash_spv(reinterpret_cast<const uint32_t*>(spv.data()), spv.size() / 4u);
                        mod_spv_hash[mid] = sh;
                        inline_mod_spv_hash[skey] = sh;
                    }
                    if (tap_cfg.asset_mrt_enabled || (tap_cfg.gbuf_enabled && sh != 0ull && tap_fs_normal_info.find(sh) == tap_fs_normal_info.end())) {
                        size_t nw = spv.size() / 4u;
                        std::vector<uint32_t> words(nw);
                        std::memcpy(words.data(), spv.data(), nw * 4u);
                        if (tap_cfg.gbuf_enabled && sh != 0ull && tap_fs_normal_info.find(sh) == tap_fs_normal_info.end()) {
                            tap_fs_normal_info[sh] = sm_spirv_detect_fs_normal_mrt(words);
                        }
                        if (tap_cfg.asset_mrt_enabled && inline_mod_spv_words.find(skey) == inline_mod_spv_words.end()) {
                            inline_mod_spv_words[skey] = std::move(words);
                        }
                    }
                    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size(), (const uint32_t*)spv.data()};
                    VkShaderModule sm = VK_NULL_HANDLE;
                    if (CreateShaderModule(dev, &smci, nullptr, &sm) == VK_SUCCESS && sm) mods[mid] = sm;
                    else stat_mod_fail++;
                }
                break;
            }
            case SMCL_OP_CREATE_DSL:
            case SMCL_OP_CREATE_DSL_V2: {
                uint64_t id = c.u64(); uint32_t flags = c.u32(), cnt = c.u32();
                std::vector<VkDescriptorSetLayoutBinding> bs(cnt);
                std::vector<std::vector<VkSampler>> immut_samps(cnt);
                DslMeta meta{};
                meta.is_uab = ((flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT) != 0u);
                for (uint32_t i = 0; i < cnt; ++i) {
                    bs[i].binding = c.u32();
                    bs[i].descriptorType = (VkDescriptorType)c.u32();
                    bs[i].descriptorCount = c.u32();
                    bs[i].stageFlags = (VkShaderStageFlags)c.u32();
                    bs[i].pImmutableSamplers = nullptr;
                    if (bs[i].descriptorType == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) meta.has_mutable = true;
                    if (static_cast<uint32_t>(bs[i].descriptorType) == 1000138000u) meta.has_inline_uniform = true;
                    meta.bindings.push_back({bs[i].descriptorType, bs[i].descriptorCount});
                    meta.binding_counts.push_back({bs[i].binding, bs[i].descriptorCount});
                    if (op == SMCL_OP_CREATE_DSL_V2) {
                        uint8_t has_is = c.u8();
                        if (has_is) {
                            immut_samps[i].resize(bs[i].descriptorCount);
                            for (uint32_t k = 0; k < bs[i].descriptorCount; ++k) {
                                VkSampler ls = lookup(samps, c.u64());
                                immut_samps[i][k] = ls ? ls : dummy_samp;
                            }
                            bs[i].pImmutableSamplers = immut_samps[i].data();
                        }
                    }
                }
                std::vector<VkDescriptorBindingFlags> bflags;
                VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
                std::vector<VkMutableDescriptorTypeListEXT> mls;
                VkMutableDescriptorTypeCreateInfoEXT mci{VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT};
                const void* dsl_pnext = nullptr;
                auto link_dsl = [&](void* s) {
                    reinterpret_cast<VkBaseOutStructure*>(s)->pNext = reinterpret_cast<VkBaseOutStructure*>(const_cast<void*>(dsl_pnext));
                    dsl_pnext = s;
                };
                if (op == SMCL_OP_CREATE_DSL_V2) {
                    uint32_t bfc = c.u32();
                    bflags.resize(bfc);
                    for (uint32_t i = 0; i < bfc; ++i) {
                        bflags[i] = (VkDescriptorBindingFlags)c.u32();
                        if (bflags[i] & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) {
                            meta.has_var_cnt = true;
                            if (i < cnt) meta.var_binding = static_cast<int32_t>(bs[i].binding);
                        }
                        if (bflags[i] & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT) meta.is_uab = true;
                    }
                    if (bfc > 0) {
                        bfci.bindingCount = bfc;
                        bfci.pBindingFlags = bflags.data();
                        link_dsl(&bfci);
                    }
                    uint32_t mlc = c.u32();
                    meta.mut_lists.resize(mlc);
                    mls.resize(mlc);
                    for (uint32_t i = 0; i < mlc; ++i) {
                        uint32_t tc = c.u32();
                        meta.mut_lists[i].resize(tc);
                        for (uint32_t k = 0; k < tc; ++k) meta.mut_lists[i][k] = (VkDescriptorType)c.u32();
                        mls[i].descriptorTypeCount = tc;
                        mls[i].pDescriptorTypes = tc ? meta.mut_lists[i].data() : nullptr;
                    }
                    if (mlc > 0 && has_mutable_ds) {
                        mci.mutableDescriptorTypeListCount = mlc;
                        mci.pMutableDescriptorTypeLists = mls.data();
                        link_dsl(&mci);
                    }
                }
                VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, dsl_pnext,
                    (VkDescriptorSetLayoutCreateFlags)flags, cnt, cnt ? bs.data() : nullptr};
                VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
                VkResult dsr = CreateDescriptorSetLayout(dev, &dci, nullptr, &dsl);
                if (dsr == VK_SUCCESS && dsl) {
                    dsls[id] = dsl;
                    dsl_metas[id] = std::move(meta);
                } else {
                    stat_dsl_fail++;
                    if (stat_dsl_fail <= 10)
                        fprintf(stderr, "[replay] WARN: CreateDescriptorSetLayout failed r=%d id=0x%llx fl=0x%x cnt=%u mut=%d\n",
                                (int)dsr, (unsigned long long)id, flags, cnt, (int)meta.has_mutable);
                }
                break;
            }
            case SMCL_OP_CREATE_PIPE_LAYOUT: {
                uint64_t id = c.u64(); uint32_t sc = c.u32();
                std::vector<VkDescriptorSetLayout> ss(sc);
                for (uint32_t i = 0; i < sc; ++i) ss[i] = lookup(dsls, c.u64());
                uint32_t pc = c.u32();
                std::vector<VkPushConstantRange> pcs(pc);
                for (uint32_t i = 0; i < pc; ++i) c.pod(pcs[i]);
                VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, sc, sc ? ss.data() : nullptr, pc, pc ? pcs.data() : nullptr};
                VkPipelineLayout pl = VK_NULL_HANDLE;
                if (CreatePipelineLayout(dev, &plci, nullptr, &pl) == VK_SUCCESS && pl) pls[id] = pl;
                else stat_pl_fail++;
                break;
            }
            case SMCL_OP_CREATE_RENDER_PASS: {
                uint64_t id = c.u64(); uint32_t ac = c.u32();
                std::vector<VkAttachmentDescription> atts(ac);
                for (uint32_t i = 0; i < ac; ++i) c.pod(atts[i]);
                uint32_t sc = c.u32();
                std::vector<std::vector<VkAttachmentReference>> cols(sc), inps(sc);
                std::vector<VkAttachmentReference> deps(sc);
                std::vector<VkSubpassDescription> sps(sc);
                for (uint32_t s = 0; s < sc; ++s) {
                    sps[s].pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
                    uint32_t cc = c.u32(); cols[s].resize(cc);
                    for (uint32_t k = 0; k < cc; ++k) c.pod(cols[s][k]);
                    sps[s].colorAttachmentCount = cc; sps[s].pColorAttachments = cc ? cols[s].data() : nullptr;
                    uint32_t hd = c.u32();
                    if (hd) { c.pod(deps[s]); sps[s].pDepthStencilAttachment = &deps[s]; }
                    uint32_t ic = c.u32(); inps[s].resize(ic);
                    for (uint32_t k = 0; k < ic; ++k) c.pod(inps[s][k]);
                    sps[s].inputAttachmentCount = ic; sps[s].pInputAttachments = ic ? inps[s].data() : nullptr;
                }
                VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, 0, ac, ac ? atts.data() : nullptr, sc, sc ? sps.data() : nullptr, 0, nullptr};
                VkRenderPass rp = VK_NULL_HANDLE;
                if (CreateRenderPass(dev, &rpci, nullptr, &rp) == VK_SUCCESS && rp) {
                    rps[id] = rp;
                    if (tap_cfg.enabled) {
                        RpMeta rm{};
                        rm.att_fmts.resize(ac);
                        rm.att_final_layouts.resize(ac);
                        for (uint32_t i = 0; i < ac; ++i) {
                            rm.att_fmts[i] = atts[i].format;
                            rm.att_final_layouts[i] = atts[i].finalLayout;
                        }
                        if (sc > 0) {
                            for (const auto& cr : cols[0]) {
                                if (cr.attachment != VK_ATTACHMENT_UNUSED) rm.col_idxs.push_back((int32_t)cr.attachment);
                            }
                            if (sps[0].pDepthStencilAttachment && sps[0].pDepthStencilAttachment->attachment != VK_ATTACHMENT_UNUSED) {
                                rm.dep_idx = (int32_t)sps[0].pDepthStencilAttachment->attachment;
                            }
                        }
                        rp_metas[id] = std::move(rm);
                    }
                }
                break;
            }
            case SMCL_OP_CREATE_FRAMEBUFFER: {
                uint64_t id = c.u64(), rpid = c.u64();
                uint32_t w = c.u32(), h = c.u32(), lay = c.u32(), ac = c.u32();
                std::vector<VkImageView> av(ac);
                std::vector<uint64_t> av_ids(ac);
                for (uint32_t i = 0; i < ac; ++i) { av_ids[i] = c.u64(); av[i] = lookup(views, av_ids[i]); }
                VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, nullptr, 0, lookup(rps, rpid), ac, ac ? av.data() : nullptr, w, h, lay};
                VkFramebuffer fb = VK_NULL_HANDLE;
                if (fbci.renderPass && CreateFramebuffer(dev, &fbci, nullptr, &fb) == VK_SUCCESS && fb) {
                    fbs[id] = fb;
                    if (tap_cfg.enabled) fb_metas[id] = {w, h, std::move(av_ids)};
                }
                break;
            }
            case SMCL_OP_CREATE_GFX_PIPE:
            case SMCL_OP_CREATE_GFX_PIPE_V2: {
                size_t start_off = c.off;
                uint64_t id = c.u64(), plid = c.u64(), rpid = c.u64();
                (void)c.u32(); // subpass
                uint32_t stc = c.u32();
                LazyPipeRec rec{};
                rec.op = op;
                rec.pl = lookup(pls, plid);
                rec.rp = lookup(rps, rpid);
                rec.stage_mods.resize(stc, VK_NULL_HANDLE);
                rec.stage_spv_keys.resize(stc, 0ull);
                for (uint32_t i = 0; i < stc; ++i) {
                    (void)c.u32();
                    uint64_t smid = c.u64();
                    rec.stage_mods[i] = lookup(mods, smid);
                    auto kit = mod_spv_key.find(smid);
                    if (kit != mod_spv_key.end()) rec.stage_spv_keys[i] = kit->second;
                    (void)c.str();
                    uint8_t em_s = c.u8();
                    if (em_s & 1u) {
                        uint64_t ih0 = c.u64(), ih1 = c.u64();
                        rec.stage_spv_keys[i] = ih0 ^ (ih1 * 0x9E3779B97F4A7C15ull);
                    } // inline spv hash (resolved on first bind)
                    if (em_s & 2u) (void)c.u32(); // stage flags
                    if (em_s & 4u) (void)c.u32(); // requiredSubgroupSize
                    if (c.u8()) {
                        uint32_t ec = c.u32(); c.bytes(ec * sizeof(VkSpecializationMapEntry));
                        uint32_t dsz = c.u32(); c.bytes(dsz);
                    }
                }
                uint32_t vbc = c.u32(); c.bytes(vbc * sizeof(VkVertexInputBindingDescription));
                uint32_t vac = c.u32(); c.bytes(vac * sizeof(VkVertexInputAttributeDescription));
                c.bytes(sizeof(VkPipelineInputAssemblyStateCreateInfo));
                c.bytes(sizeof(VkPipelineRasterizationStateCreateInfo));
                if (c.u32()) c.bytes(sizeof(VkPipelineDepthStencilStateCreateInfo));
                uint32_t cbc = c.u32(); c.bytes(cbc * sizeof(VkPipelineColorBlendAttachmentState));
                c.bytes(16 + 8);
                if (c.u32()) c.bytes(sizeof(VkViewport));
                if (c.u32()) c.bytes(sizeof(VkRect2D));
                uint32_t dsc = c.u32(); c.bytes(dsc * sizeof(VkDynamicState));
                if (c.u32()) { uint32_t dc = c.u32(); c.bytes(dc * sizeof(VkFormat) + 8); }
                if (op == SMCL_OP_CREATE_GFX_PIPE_V2) {
                    uint32_t em = c.u32();
                    if (em & (1u << 0)) c.bytes(sizeof(VkPipelineMultisampleStateCreateInfo) + 5);
                    if (em & (1u << 1)) (void)c.u32();
                    if (em & (1u << 2)) { uint32_t vc = c.u32(); c.bytes(vc * sizeof(VkVertexInputBindingDivisorDescriptionEXT)); }
                    if (em & (1u << 3)) (void)c.u32();
                    if (em & (1u << 4)) (void)c.u32();
                    if (em & (1u << 5)) (void)c.u32();
                    if (em & (1u << 6)) c.bytes(12);
                    if (em & (1u << 7)) c.bytes(16);
                    if (em & (1u << 8)) c.bytes(8);
                    if (em & (1u << 9)) c.bytes(16);
                    if (em & (1u << 10)) c.bytes(8);
                }
                if (c.ok && c.off > start_off) {
                    rec.payload.assign(c.p + start_off, c.p + c.off);
                    auto pit = pipes.find(id);
                    if (pit != pipes.end()) {
                        if (DestroyPipeline && pit->second) DestroyPipeline(dev, pit->second, nullptr);
                        pipes.erase(pit);
                    }
                    lazy_pipes[id] = std::move(rec);
                    stat_pipes_deferred++;
                }
                break;
            }
            case SMCL_OP_CREATE_COMP_PIPE: {
                size_t start_off = c.off;
                uint64_t id = c.u64(), plid = c.u64(), mid = c.u64();
                (void)c.str();
                uint64_t comp_skey = 0ull;
                auto kit = mod_spv_key.find(mid);
                if (kit != mod_spv_key.end()) comp_skey = kit->second;
                uint8_t em_c = c.u8();
                if (em_c & 1u) {
                    uint64_t ih0 = c.u64(), ih1 = c.u64();
                    comp_skey = ih0 ^ (ih1 * 0x9E3779B97F4A7C15ull);
                }
                if (em_c & 2u) (void)c.u32();
                if (em_c & 4u) (void)c.u32();
                if (c.u8()) {
                    uint32_t ec = c.u32(); c.bytes(ec * sizeof(VkSpecializationMapEntry));
                    uint32_t dsz = c.u32(); c.bytes(dsz);
                }
                if (c.ok && c.off > start_off) {
                    LazyPipeRec rec{};
                    rec.op = op;
                    rec.pl = lookup(pls, plid);
                    rec.stage_mods.push_back(lookup(mods, mid));
                    rec.stage_spv_keys.push_back(comp_skey);
                    rec.payload.assign(c.p + start_off, c.p + c.off);
                    auto pit = pipes.find(id);
                    if (pit != pipes.end()) {
                        if (DestroyPipeline && pit->second) DestroyPipeline(dev, pit->second, nullptr);
                        pipes.erase(pit);
                    }
                    lazy_pipes[id] = std::move(rec);
                    stat_pipes_deferred++;
                }
                break;
            }
            case SMCL_OP_ALLOC_DS:
            case SMCL_OP_ALLOC_DS_V2: {
                uint64_t dsid = c.u64(), dslid = c.u64();
                uint32_t var_cnt = (op == SMCL_OP_ALLOC_DS_V2) ? c.u32() : 0u;
                VkDescriptorSet ds = alloc_ds(dslid, var_cnt);
                if (ds) {
                    dss[dsid] = ds;
                    bound_non_uab_ds.erase(dsid);
                    auto mit = dsl_metas.find(dslid);
                    ds_is_uab[dsid] = (mit != dsl_metas.end() && mit->second.is_uab);
                    if (!sync_mode && ds_rename_enabled()) ds_renamer.on_alloc(dsid, dslid, var_cnt);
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
                uint64_t last_w_dsid = UINT64_MAX;
                VkDescriptorSet last_w_ds = VK_NULL_HANDLE;
                uint64_t last_w_mut_dsid = UINT64_MAX;
                for (uint32_t i = 0; i < wc; ++i) {
                    uint64_t dsid = c.u64();
                    if (dsid != last_w_dsid) {
                        last_w_dsid = dsid;
                        auto dit = dss.find(dsid);
                        last_w_ds = (dit != dss.end()) ? dit->second : VK_NULL_HANDLE;
                    }
                    if (!sync_mode && !bound_non_uab_ds.empty() && dsid != last_w_mut_dsid &&
                        bound_non_uab_ds.find(dsid) != bound_non_uab_ds.end()) {
                        scratch_mutated_ds.push_back(dsid);
                        last_w_mut_dsid = dsid;
                    }
                    uint32_t b = c.u32(), ae = c.u32(), dc = c.u32(), dt = c.u32();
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
                        if (asset_tag_active && dsid && dc > 0u) {
                            db_vec = &ds_bufs[dsid][b];
                            if (db_vec->size() < (size_t)ae + dc) db_vec->resize((size_t)ae + dc);
                        }
                        for (uint32_t k = 0; k < dc; ++k) {
                            uint64_t r_b = c.u64();
                            VkBuffer lb = r_b ? lookup(bufs, r_b) : VK_NULL_HANDLE;
                            uint64_t bo = c.u64(), br = c.u64();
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
                        std::vector<uint64_t>* ds_vec = nullptr;
                        const bool sync_taint_i = (taint_ready && dsid && w.descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER && taint_bound_ds_ids.count(dsid) != 0u);
                        if (asset_tag_active && dsid && w.descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER && dc > 0u) {
                            tap_snapshot_ds_before_mutate(dsid);
                            ds_vec = &ds_img_views[dsid][b];
                            if (ds_vec->size() < (size_t)ae + dc) ds_vec->resize((size_t)ae + dc, 0ull);
                        }
                        for (uint32_t k = 0; k < dc; ++k) {
                            uint64_t r_s = c.u64(), r_v = c.u64();
                            if (ds_vec) {
                                (*ds_vec)[(size_t)ae + k] = r_v;
                                if (sync_taint_i) taint_sync_img_slot(ae + k, r_v);
                            }
                            VkSampler ls = r_s ? lookup(samps, r_s) : VK_NULL_HANDLE;
                            VkImageView lv = r_v ? lookup(views, r_v) : VK_NULL_HANDLE;
                            VkImageLayout lay = (VkImageLayout)c.u32();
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
                                        imit->second.write_ops |= (1u << 5u);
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
                        }
                        has_payload = true;
                    } else if (kind == 3) {
                        ref_off = scratch_tvs.size();
                        scratch_tvs.resize(ref_off + dc);
                        for (uint32_t k = 0; k < dc; ++k) {
                            uint64_t r_bv = c.u64();
                            VkBufferView lbv = r_bv ? lookup(bviews, r_bv) : VK_NULL_HANDLE;
                            if (r_bv && !lbv) stat_missing_handle++;
                            scratch_tvs[ref_off + k] = lbv ? lbv : ((r_bv == 0 && has_null_desc) ? VK_NULL_HANDLE : dummy_bview);
                        }
                        has_payload = true;
                    } else if (kind == 4) {
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                        size_t as_off = scratch_as.size();
                        scratch_as.resize(as_off + dc);
                        bool any_valid = false;
                        for (uint32_t k = 0; k < dc; ++k) {
                            uint64_t r_as = c.u64();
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
                } else if (!scratch_mutated_ds.empty()) {
                    resolve_or_rename_ds_hazards(false);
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
                for (uint32_t i = 0; i < cc; ++i) {
                    VkCopyDescriptorSet cp{VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET};
                    uint64_t src_id = c.u64();
                    cp.srcSet = lookup(dss, src_id);
                    cp.srcBinding = c.u32();
                    cp.srcArrayElement = c.u32();
                    uint64_t dst_id = c.u64();
                    if (!sync_mode && !bound_non_uab_ds.empty() && bound_non_uab_ds.find(dst_id) != bound_non_uab_ds.end()) scratch_mutated_ds.push_back(dst_id);
                    cp.dstSet = (dst_id == src_id) ? cp.srcSet : lookup(dss, dst_id);
                    cp.dstBinding = c.u32();
                    cp.dstArrayElement = c.u32();
                    cp.descriptorCount = c.u32();
                    if (asset_tag_active && cp.descriptorCount > 0u) {
                        auto sit = ds_img_views.find(src_id);
                        if (sit != ds_img_views.end()) {
                            auto sbit = sit->second.find(cp.srcBinding);
                            if (sbit != sit->second.end()) {
                                const auto& sv = sbit->second;
                                // Copy source slice before mutating ds_img_views (avoids rehash/self-alias UB)
                                uint64_t small_buf[16];
                                std::vector<uint64_t> big_buf;
                                uint64_t* tmp = small_buf;
                                if (cp.descriptorCount > 16u) {
                                    big_buf.resize(cp.descriptorCount);
                                    tmp = big_buf.data();
                                }
                                for (uint32_t k = 0; k < cp.descriptorCount; ++k) {
                                    const size_t si = (size_t)cp.srcArrayElement + k;
                                    tmp[k] = (si < sv.size()) ? sv[si] : 0ull;
                                }
                                tap_snapshot_ds_before_mutate(dst_id);
                                auto& dv = ds_img_views[dst_id][cp.dstBinding];
                                const size_t need = (size_t)cp.dstArrayElement + cp.descriptorCount;
                                if (dv.size() < need) dv.resize(need, 0ull);
                                std::memcpy(dv.data() + cp.dstArrayElement, tmp, (size_t)cp.descriptorCount * sizeof(uint64_t));
                                if (taint_ready && taint_bound_ds_ids.count(dst_id) != 0u) {
                                    for (uint32_t k = 0; k < cp.descriptorCount; ++k) {
                                        taint_sync_img_slot(cp.dstArrayElement + k, tmp[k]);
                                    }
                                }
                            }
                        }
                        auto bsit = ds_bufs.find(src_id);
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
                        scratch_cps.push_back(cp);
                        scratch_cp_dst_dsids.push_back(dst_id);
                    }
                }
                static bool mq_sync_ds2 = (getenv("SMRAST_MQ_SYNC_DS") != nullptr && atoi(getenv("SMRAST_MQ_SYNC_DS")) != 0);
                if (seen_mq && mq_sync_ds2 && !scratch_cps.empty()) {
                    flush_mq_uploads();
                    wait_resolved_mq_lanes();
                } else if (!scratch_mutated_ds.empty()) {
                    resolve_or_rename_ds_hazards(true);
                }
                if (!scratch_cps.empty()) {
                    UpdateDescriptorSets(dev, 0, nullptr, (uint32_t)scratch_cps.size(), scratch_cps.data());
                    if (!sync_mode && ds_rename_enabled()) {
                        for (size_t k = 0u; k < scratch_cps.size(); ++k) {
                            const uint64_t cd = scratch_cp_dst_dsids[k];
                            const auto& cp = scratch_cps[k];
                            if (const DsInitSet* dm = ds_renamer.find_meta(cd)) {
                                if (!dm->non_renameable) {
                                    auto mit = dsl_metas.find(dm->dsl_id);
                                    if (mit != dsl_metas.end() &&
                                        mit->second.fits_binding(cp.dstBinding, cp.dstArrayElement, cp.descriptorCount, dm->var_cnt)) {
                                        ds_renamer.record_write(cd, cp.dstBinding, cp.dstArrayElement, cp.descriptorCount);
                                    } else {
                                        ds_renamer.mark_non_renameable(cd);
                                    }
                                }
                            }
                        }
                    }
                }
                { const double _de = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dt0).count() - (prof_wait_ms - pw0); if (_de > 0.0) prof_ds_ms += _de; }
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
                auto mt0 = std::chrono::steady_clock::now();
                const double mpw0 = prof_wait_ms;
                uint64_t mid = c.u64(), off = c.u64();
                uint32_t slen = c.u32();
                const uint8_t* ptr = c.bytes(slen);
                auto pit = mapped_ptrs.find(mid);
                if (ptr && pit != mapped_ptrs.end() && off + slen <= mem_sizes[mid]) {
                    auto& sh = mem_shadows[mid];
                    if (sh.size() < off + slen) sh.resize((size_t)(off + slen), 0u);
                    uint8_t* sp = sh.data() + off;
                    if (op == SMCL_OP_BUF_DELTA_XOR) {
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
                    apply_host_mem_write(mid, off, sp, slen);
                } else {
                    stat_mem_write_miss++;
                    if (stat_mem_write_miss <= 20)
                        fprintf(stderr, "[replay] WARN: mem_wmiss(DELTA) fid=%llu mid=0x%llx off=%llu slen=%u mapped=%d msz=%llu\n",
                                (unsigned long long)fid, (unsigned long long)mid, (unsigned long long)off, slen,
                                (int)(pit != mapped_ptrs.end()), (unsigned long long)(mem_sizes.count(mid) ? mem_sizes[mid] : 0ull));
                }
                { const double _me = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mt0).count() - (prof_wait_ms - mpw0); if (_me > 0.0) prof_mem_ms += _me; }
                break;
            }
            case SMCL_OP_CREATE_QUERY_POOL: {
                uint64_t qid = c.u64();
                VkQueryPoolCreateInfo ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
                ci.flags = (VkQueryPoolCreateFlags)c.u32();
                ci.queryType = (VkQueryType)c.u32();
                ci.queryCount = c.u32();
                ci.pipelineStatistics = (VkQueryPipelineStatisticFlags)c.u32();
                if (CreateQueryPool) {
                    VkQueryPool qp = VK_NULL_HANDLE;
                    if (CreateQueryPool(dev, &ci, nullptr, &qp) == VK_SUCCESS && qp) qpools[qid] = qp;
                }
                break;
            }
            case SMCL_OP_HOST_RESET_QPOOL: {
                uint64_t qid = c.u64(); uint32_t fq = c.u32(), qc = c.u32();
                VkQueryPool qp = lookup(qpools, qid);
                if (qp) {
                    if (!sync_mode && CmdResetQueryPool && has_gpu_work_inflight()) {
                        pending_qresets.push_back({qp, fq, qc});
                        stat_qpool_ops++;
                    } else if (ResetQueryPool && has_host_qreset) {
                        ResetQueryPool(dev, qp, fq, qc);
                        stat_qpool_ops++;
                    }
                }
                break;
            }
            case SMCL_OP_CREATE_AS: {
                uint64_t as_id = c.u64();
                uint32_t fl = c.u32();
                uint64_t bid = c.u64(), off = c.u64(), sz = c.u64();
                uint32_t ty = c.u32();
                uint64_t da = c.u64();
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                if (has_as && CreateAccelerationStructureKHR) {
                    if (!has_as_cr && rt_scratch_bda == 0) ensure_rt_scratch(64ull * 1024ull * 1024ull);
                    VkBuffer b = lookup(bufs, bid);
                    if (b) {
                        VkAccelerationStructureCreateInfoKHR ci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
                        ci.createFlags = (VkAccelerationStructureCreateFlagsKHR)fl;
                        if (!has_as_cr) { ci.createFlags &= ~VK_ACCELERATION_STRUCTURE_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT_KHR; da = 0; }
                        else if (da != 0ULL) ci.createFlags |= VK_ACCELERATION_STRUCTURE_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT_KHR;
                        ci.buffer = b; ci.offset = off; ci.size = sz;
                        ci.type = (VkAccelerationStructureTypeKHR)ty;
                        ci.deviceAddress = da;
                        VkAccelerationStructureKHR las = VK_NULL_HANDLE;
                        VkResult r = CreateAccelerationStructureKHR(dev, &ci, nullptr, &las);
                        if (r != VK_SUCCESS && (da != 0ULL || (ci.createFlags & VK_ACCELERATION_STRUCTURE_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT_KHR))) {
                            ci.createFlags &= ~VK_ACCELERATION_STRUCTURE_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT_KHR;
                            ci.deviceAddress = 0ULL;
                            r = CreateAccelerationStructureKHR(dev, &ci, nullptr, &las);
                        }
                        if (r == VK_SUCCESS && las) {
                            asses[as_id] = las;
                            as_sizes[as_id] = sz;
                            if (da != 0ULL && GetAccelerationStructureDeviceAddressKHR) {
                                VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, nullptr, las};
                                VkDeviceAddress live_da = GetAccelerationStructureDeviceAddressKHR(dev, &ai);
                                if (live_da == da) stat_bda_exact++;
                                else if (live_da) { stat_bda_reloc++; register_bda(da, sz, live_da); }
                            }
                        }
                    }
                }
#else
                (void)as_id; (void)fl; (void)bid; (void)off; (void)sz; (void)ty; (void)da;
#endif
                break;
            }
            case SMCL_OP_GET_AS_BDA: {
                uint64_t as_id = c.u64(), rec_bda = c.u64(), sz = c.u64();
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
                VkAccelerationStructureKHR las = lookup(asses, as_id);
                if (las && rec_bda && GetAccelerationStructureDeviceAddressKHR) {
                    VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, nullptr, las};
                    VkDeviceAddress live_bda = GetAccelerationStructureDeviceAddressKHR(dev, &ai);
                    auto sit = as_sizes.find(as_id);
                    if (sit != as_sizes.end() && sit->second > sz) sz = sit->second;
                    if (live_bda == rec_bda) stat_bda_exact++;
                    else if (live_bda) { stat_bda_reloc++; register_bda(rec_bda, sz, live_bda); }
                }
#else
                (void)as_id; (void)rec_bda; (void)sz;
#endif
                break;
            }
            case SMCL_OP_CREATE_RT_PIPE: {
                uint64_t pid = c.u64();
                uint32_t fl = c.u32();
                uint64_t plid = c.u64();
                uint32_t max_depth = c.u32();
                uint32_t stc = c.u32();
                std::vector<VkPipelineShaderStageCreateInfo> stages(stc);
                std::vector<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo> req_sgs(stc);
                std::vector<std::string> names(stc);
                std::vector<VkSpecializationInfo> specs(stc);
                std::vector<std::vector<VkSpecializationMapEntry>> smaps(stc);
                std::vector<std::vector<uint8_t>> sdata(stc);
                bool stages_ok = true;
                for (uint32_t i = 0; i < stc; ++i) {
                    uint32_t st = c.u32();
                    uint64_t mid = c.u64();
                    names[i] = c.str();
                    uint8_t ext_mask = c.u8();
                    VkShaderModule sm = VK_NULL_HANDLE;
                    if (ext_mask & 1u) {
                        uint64_t h0 = c.u64(), h1 = c.u64();
                        sm = get_or_create_inline_mod(h0, h1, pool_dir, zstd);
                    } else {
                        sm = lookup(mods, mid);
                    }
                    VkPipelineShaderStageCreateFlags st_flags = (ext_mask & 2u) ? (VkPipelineShaderStageCreateFlags)c.u32() : 0u;
                    uint32_t req_sg = (ext_mask & 4u) ? c.u32() : 0u;
                    if (req_sg) req_sgs[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, req_sg};
                    uint8_t has_spec = c.u8();
                    if (has_spec) {
                        uint32_t ec = c.u32();
                        smaps[i].resize(ec);
                        const uint8_t* ep = c.bytes(ec * sizeof(VkSpecializationMapEntry));
                        if (ep && ec) std::memcpy(smaps[i].data(), ep, ec * sizeof(VkSpecializationMapEntry));
                        uint32_t dsz = c.u32();
                        sdata[i].resize(dsz);
                        const uint8_t* dp = c.bytes(dsz);
                        if (dp && dsz) std::memcpy(sdata[i].data(), dp, dsz);
                        specs[i] = {ec, smaps[i].data(), dsz, sdata[i].data()};
                    }
                    if (!sm) stages_ok = false;
                    stages[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, req_sg ? (const void*)&req_sgs[i] : nullptr, st_flags,
                                 (VkShaderStageFlagBits)st, sm, names[i].c_str(), has_spec ? &specs[i] : nullptr};
                }
                uint32_t grc = c.u32();
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
                std::vector<VkRayTracingShaderGroupCreateInfoKHR> groups(grc);
                for (uint32_t i = 0; i < grc; ++i) {
                    groups[i] = {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR};
                    groups[i].type = (VkRayTracingShaderGroupTypeKHR)c.u32();
                    groups[i].generalShader = c.u32();
                    groups[i].closestHitShader = c.u32();
                    groups[i].anyHitShader = c.u32();
                    groups[i].intersectionShader = c.u32();
                }
#else
                c.bytes(grc * 20u);
#endif
                uint32_t dsc = c.u32();
                std::vector<VkDynamicState> dss_v(dsc);
                if (dsc) {
                    const uint8_t* dp = c.bytes(dsc * sizeof(VkDynamicState));
                    if (dp) std::memcpy(dss_v.data(), dp, dsc * sizeof(VkDynamicState));
                }
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
                if (has_rt_pipe && CreateRayTracingPipelinesKHR && stages_ok && stc > 0) {
                    VkPipelineLayout pl = lookup(pls, plid);
                    VkPipelineDynamicStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, dsc, dsc ? dss_v.data() : nullptr};
                    VkRayTracingPipelineCreateInfoKHR rci{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
                    rci.flags = (VkPipelineCreateFlags)fl;
                    rci.stageCount = stc; rci.pStages = stages.data();
                    rci.groupCount = grc; rci.pGroups = grc ? groups.data() : nullptr;
                    rci.maxPipelineRayRecursionDepth = max_depth;
                    rci.pDynamicState = dsc ? &dsi : nullptr;
                    rci.layout = pl;
                    VkPipeline lp = VK_NULL_HANDLE;
                    if (pl && CreateRayTracingPipelinesKHR(dev, VK_NULL_HANDLE, pcache, 1, &rci, nullptr, &lp) == VK_SUCCESS && lp) {
                        pipes[pid] = lp;
                        stat_pipes_compiled++;
                    } else {
                        stat_pipe_fail++;
                    }
                }
#else
                (void)pid; (void)fl; (void)plid; (void)max_depth; (void)stages_ok;
#endif
                break;
            }
            case SMCL_OP_RT_GROUP_HANDLES: {
                uint64_t pid = c.u64();
                uint32_t fg = c.u32(), gc = c.u32(), hsz = c.u32();
                const uint8_t* rec_bytes = c.bytes((size_t)gc * (size_t)hsz);
#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
                if (has_rt_pipe && GetRayTracingShaderGroupHandlesKHR && rec_bytes && gc > 0 && hsz > 0) {
                    VkPipeline lp = lookup(pipes, pid);
                    if (lp) {
                        std::vector<uint8_t> live_bytes((size_t)gc * (size_t)hsz, 0u);
                        if (GetRayTracingShaderGroupHandlesKHR(dev, lp, fg, gc, live_bytes.size(), live_bytes.data()) == VK_SUCCESS) {
                            bda_reloc.set_sbt_handle_size(hsz);
                            for (uint32_t g = 0; g < gc; ++g) {
                                const uint8_t* rh = rec_bytes + (size_t)g * hsz;
                                const uint8_t* lh = live_bytes.data() + (size_t)g * hsz;
                                if (std::memcmp(rh, lh, hsz) != 0) {
                                    bda_reloc.register_sbt_remap(
                                        std::string(reinterpret_cast<const char*>(rh), hsz),
                                        std::vector<uint8_t>(lh, lh + hsz));
                                }
                            }
                        }
                    }
                }
#else
                (void)pid; (void)fg; (void)rec_bytes;
#endif
                break;
            }
            case SMCL_OP_CREATE_MICROMAP: {
                uint64_t mm_id = c.u64();
                uint32_t fl = c.u32();
                uint64_t bid = c.u64(), off = c.u64(), sz = c.u64();
                uint32_t ty = c.u32();
                uint64_t da = c.u64();
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
                if (has_omm && CreateMicromapEXT) {
                    VkBuffer b = lookup(bufs, bid);
                    if (b) {
                        VkMicromapCreateInfoEXT ci{VK_STRUCTURE_TYPE_MICROMAP_CREATE_INFO_EXT};
                        ci.createFlags = (VkMicromapCreateFlagsEXT)fl;
                        ci.buffer = b; ci.offset = off; ci.size = sz;
                        ci.type = (VkMicromapTypeEXT)ty; ci.deviceAddress = da;
                        VkMicromapEXT lmm = VK_NULL_HANDLE;
                        if (CreateMicromapEXT(dev, &ci, nullptr, &lmm) == VK_SUCCESS && lmm) micromaps[mm_id] = lmm;
                    }
                }
#else
                (void)mm_id; (void)fl; (void)bid; (void)off; (void)sz; (void)ty; (void)da;
#endif
                break;
            }
            case SMCL_OP_SUBMIT_CB_POOL: {
                uint64_t h0 = c.u64(), h1 = c.u64(); uint32_t raw_len = c.u32();
                (void)raw_len;
                uint64_t ck = pool_cache_key(h0, h1);
                std::shared_ptr<const std::vector<uint8_t>> blob_ptr;
                if (cur_prefetched) {
                    auto pfit = cur_prefetched->blobs.find(ck);
                    if (pfit != cur_prefetched->blobs.end()) blob_ptr = pfit->second;
                }
                if (!blob_ptr && shared_cb_cache) {
                    blob_ptr = shared_cb_cache->get_or_load(pool_dir, zstd, h0, h1, "cb");
                }
                if (blob_ptr) {
                    if (__builtin_expect(tap_frame.active && tap_frame.pass_mode == TapPassMode::NORMAL &&
                                         (tap_cfg.id_pass_enabled || tap_cfg.dual_hide_enabled || tap_cfg.auto_roi_enabled || tap_cfg.asset_mrt_enabled), 0)) {
                        tap_frame.frame_submits.push_back({{blob_ptr}});
                    }
                    replay_cb_blob(*blob_ptr);
                } else {
                    auto it = cb_cache.find(ck);
                    if (it == cb_cache.end()) {
                        std::string pf = find_pool_file(pool_dir, h0, h1, "cb");
                        std::vector<uint8_t> bin;
                        if (!pf.empty() && zstd.read_file(pf, bin)) it = cb_cache.emplace(ck, std::move(bin)).first;
                    }
                    if (it != cb_cache.end()) {
                        if (__builtin_expect(tap_frame.active && tap_frame.pass_mode == TapPassMode::NORMAL &&
                                             (tap_cfg.id_pass_enabled || tap_cfg.dual_hide_enabled || tap_cfg.auto_roi_enabled || tap_cfg.asset_mrt_enabled), 0)) {
                            auto cp = std::make_shared<std::vector<uint8_t>>(it->second);
                            tap_frame.frame_submits.push_back({{cp}});
                        }
                        replay_cb_blob(it->second);
                    }
                }
                break;
            }
            case SMCL_OP_CREATE_SEMAPHORE: {
                uint64_t sid = c.u64();
                uint8_t stype = c.u8();
                uint64_t init_val = c.u64();
                if (!c.ok) { stat_decode_errors++; break; }
                if (CreateSemaphore) {
                    VkSemaphoreTypeCreateInfo stci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr,
                        stype ? VK_SEMAPHORE_TYPE_TIMELINE : VK_SEMAPHORE_TYPE_BINARY, init_val};
                    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, stype ? (void*)&stci : nullptr, 0};
                    VkSemaphore s = VK_NULL_HANDLE;
                    if (CreateSemaphore(dev, &sci, nullptr, &s) == VK_SUCCESS && s) {
                        auto old = sems.find(sid);
                        if (old != sems.end() && old->second) {
                            if (!sync_mode && has_gpu_work_inflight()) slots[cur_slot].destroys.sems.push_back(old->second);
                            else if (DestroySemaphore) DestroySemaphore(dev, old->second, nullptr);
                        }
                        sems[sid] = s;
                        bin_sem_gpu_signaled.erase(sid);
                        dag_tracker.on_create_semaphore(sid, stype != 0u, init_val);
                        mq_reorderer.on_create_semaphore(sid, stype != 0u, init_val);
                    }
                }
                break;
            }
            case SMCL_OP_HOST_SIGNAL_SEM: {
                if (coal_active) flush_coalesced_mq();
                // N03 / R3-01: validate full 16B payload AND SignalSemaphore VkResult BEFORE mutating DAG/reorderer!
                uint64_t sid = c.u64(), val = c.u64();
                if (!c.ok) { stat_decode_errors++; break; }
                VkSemaphore s = lookup(sems, sid);
                if (s && SignalSemaphore) {
                    VkSemaphoreSignalInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, nullptr, s, val};
                    VkResult sr = SignalSemaphore(dev, &ssi);
                    if (sr != VK_SUCCESS) {
                        stat_submit_fail++;
                        sync_faulted = true;
                        if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
                        fprintf(stderr, "[replay] ERROR: vkSignalSemaphore(sid=0x%llx, val=%llu) failed r=%d; NOT advancing sync graph\n",
                                (unsigned long long)sid, (unsigned long long)val, (int)sr);
                        break;
                    }
                }
                dag_tracker.on_host_signal(sid, val);
                // N02: ALWAYS record host signal into mq_reorderer even when pending_count() == 0!
                if (mq_dynamic_reorder) {
                    std::vector<smrast::sync::BufferedMqSubmit> ready_subs;
                    mq_reorderer.on_host_signal(sid, val, ready_subs);
                    for (auto& rs : ready_subs) {
                        std::vector<const std::vector<uint8_t>*> ptrs;
                        ptrs.reserve(rs.cb_blobs.size());
                        for (const auto& b : rs.cb_blobs) ptrs.push_back(b.get());
                        submit_mq_batch(rs.qslot, rs.waits, ptrs, rs.sigs);
                    }
                }
                if (sync_mode && seen_mq && !device_lost) wait_resolved_mq_lanes();
                break;
            }
            case SMCL_OP_REGISTER_QUEUE: {
                // Wire layout: queue_id(8), family(4), index(4), qslot(1), flags(8) = 25B
                const uint64_t qid = c.u64();
                const uint32_t qf  = c.u32();
                const uint32_t qi  = c.u32();
                const uint8_t qs   = c.u8();
                (void)c.u64();
                if (!c.ok) { stat_decode_errors++; break; }
                registered_queues[qid] = {qf, qi, qs};
                break;
            }
            case SMCL_OP_SUBMIT_COMMIT: {
                const uint64_t sid = c.u64();
                const int32_t vr = static_cast<int32_t>(c.u32());
                if (!c.ok) { stat_decode_errors++; break; }
                auto it = pending_v2_commits.find(sid);
                if (it != pending_v2_commits.end()) {
                    PendingV2Commit pc = std::move(it->second);
                    pending_v2_commits.erase(it);
                    if (vr == VK_SUCCESS) {
                        dispatch_v2_submit(std::move(pc));
                    } else {
                        // N02: failed driver submit is discarded cleanly with ZERO GPU side effects!
                        fprintf(stderr, "[replay] INFO: discarded failed SubmitCommit(id=%llu, r=%d)\n",
                                (unsigned long long)sid, (int)vr);
                    }
                } else if (vr != VK_SUCCESS) {
                    fprintf(stderr, "[replay] WARN: trace recorded failed SubmitCommit(id=%llu, r=%d)\n",
                            (unsigned long long)sid, (int)vr);
                }
                break;
            }
            case SMCL_OP_HOST_WAIT_SYNC: {
                if (!c.bytes(21)) { stat_decode_errors++; break; }
                break;
            }
            case SMCL_OP_ACQUIRE_SYNC: {
                // Wire layout: swapchain(8), img_idx(4), sem(8), fence(8), vk_result(4) = 32B
                (void)c.u64(); (void)c.u32();
                const uint64_t acq_sem = c.u64();
                (void)c.u64();
                const int32_t vr = static_cast<int32_t>(c.u32());
                if (!c.ok) { stat_decode_errors++; break; }
                if (vr == VK_SUCCESS && acq_sem != 0ull) {
                    // Acquired binary semaphore transitions unsignaled -> signaled on GPU & DAG tracker
                    dag_tracker.on_binary_signal(acq_sem);
                    if (!schedule_single_queue) signal_binary_sem_gpu(acq_sem, 0u);
                    if (mq_dynamic_reorder) {
                        std::vector<smrast::sync::BufferedMqSubmit> ready_subs;
                        smrast::sync::BufferedMqSubmit synth{};
                        synth.frame_id = fid;
                        synth.qslot = 0u;
                        synth.sigs.push_back({acq_sem, 0ull, 0ull, 0u});
                        mq_reorderer.enqueue_or_dispatch(std::move(synth), ready_subs);
                        for (auto& rs : ready_subs) {
                            if (rs.cb_blobs.empty()) continue;
                            std::vector<const std::vector<uint8_t>*> ptrs;
                            ptrs.reserve(rs.cb_blobs.size());
                            for (const auto& b : rs.cb_blobs) ptrs.push_back(b.get());
                            submit_mq_batch(rs.qslot, rs.waits, ptrs, rs.sigs);
                        }
                    }
                }
                break;
            }
            case SMCL_OP_PRESENT_SYNC: {
                if (coal_active) flush_coalesced_mq();
                // Wire layout: queue_id(8), swapchain_id(8), img_idx(4), vk_result(4), wc(4), wait_sems[wc](8*wc)
                if (!c.bytes(24)) { stat_decode_errors++; break; }
                uint32_t wc = c.u32();
                if (!c.ok || wc > (c.len - c.off) / 8u) { c.ok = false; stat_decode_errors++; break; }
                std::vector<uint64_t> wait_sems;
                wait_sems.reserve(wc);
                for (uint32_t i = 0; i < wc; ++i) {
                    uint64_t ws = c.u64();
                    if (ws != 0ull) {
                        wait_sems.push_back(ws);
                        dag_tracker.on_binary_consume(ws);
                    }
                }
                if (!c.ok) { stat_decode_errors++; break; }
                if (!schedule_single_queue && !wait_sems.empty()) {
                    consume_binary_sems_gpu(wait_sems, 0u);
                }
                break;
            }
            case SMCL_OP_SUBMIT_MQ:
            case SMCL_OP_SUBMIT_MQ_V2: {
                const bool is_v2 = (op == SMCL_OP_SUBMIT_MQ_V2);
                const size_t sem_stride = is_v2 ? 25u : 24u;
                uint64_t rec_submit_id = 0ull, rec_queue_id = 0ull;
                uint8_t qslot = 0u;
                if (is_v2) {
                    rec_submit_id = c.u64();
                    rec_queue_id = c.u64();
                    qslot = c.u8();
                    (void)c.u8(); // flags
                } else {
                    qslot = c.u8();
                }
                // N03: validate all record counts & remaining bytes BEFORE any reserve()/allocation/GPU side effect!
                uint32_t wc = c.u32();
                if (!c.ok || static_cast<size_t>(wc) > (c.len - c.off) / sem_stride) {
                    c.ok = false; stat_decode_errors++; break;
                }
                std::vector<SmClSemOpV2> waits;
                waits.reserve(wc);
                for (uint32_t i = 0; i < wc; ++i) {
                    uint64_t sh = c.u64(), val = c.u64(), stg = c.u64();
                    uint8_t is_tl = is_v2 ? c.u8() : 1u;
                    if (sh && (!is_tl || val > 0)) waits.push_back({sh, val, stg ? stg : (uint64_t)VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, is_tl});
                }
                uint32_t cc = c.u32();
                if (!c.ok || static_cast<size_t>(cc) > (c.len - c.off) / 20u) {
                    c.ok = false; stat_decode_errors++; break;
                }
                struct CbRef { uint64_t h0; uint64_t h1; uint32_t raw_len; };
                std::vector<CbRef> cb_refs;
                cb_refs.reserve(cc);
                for (uint32_t i = 0; i < cc; ++i) {
                    uint64_t h0 = c.u64(), h1 = c.u64();
                    uint32_t rl = c.u32();
                    cb_refs.push_back({h0, h1, rl});
                }
                uint32_t sc = c.u32();
                if (!c.ok || static_cast<size_t>(sc) > (c.len - c.off) / sem_stride) {
                    c.ok = false; stat_decode_errors++; break;
                }
                std::vector<SmClSemOpV2> sigs;
                sigs.reserve(sc);
                for (uint32_t i = 0; i < sc; ++i) {
                    uint64_t sh = c.u64(), val = c.u64(), stg = c.u64();
                    uint8_t is_tl = is_v2 ? c.u8() : 1u;
                    if (sh && (!is_tl || val > 0)) sigs.push_back({sh, val, stg ? stg : (uint64_t)VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, is_tl});
                }
                if (!c.ok) { stat_decode_errors++; break; }

                // Wire record fully validated! Now resolve CB blobs and apply state/submission.
                if (is_v2 && rec_queue_id != 0ull) {
                    auto rqit = registered_queues.find(rec_queue_id);
                    if (rqit != registered_queues.end() && qslot >= 3u) qslot = rqit->second.qslot;
                }
                if (!seen_mq && !sync_mode && slots[cur_slot].cb_used > slots[cur_slot].cb_submitted) {
                    drain_all_gpu(DrainReason::InitBoundary);
                }
                seen_mq = true;
                std::vector<std::shared_ptr<const std::vector<uint8_t>>> held_blobs;
                held_blobs.reserve(cc);
                for (const auto& cr : cb_refs) {
                    uint64_t ck = pool_cache_key(cr.h0, cr.h1);
                    std::shared_ptr<const std::vector<uint8_t>> blob_ptr;
                    if (cur_prefetched) {
                        auto pfit = cur_prefetched->blobs.find(ck);
                        if (pfit != cur_prefetched->blobs.end()) blob_ptr = pfit->second;
                    }
                    if (!blob_ptr && shared_cb_cache) {
                        blob_ptr = shared_cb_cache->get_or_load(pool_dir, zstd, cr.h0, cr.h1, "cb");
                    }
                    if (blob_ptr) {
                        held_blobs.push_back(std::move(blob_ptr));
                    } else {
                        auto it = cb_cache.find(ck);
                        if (it == cb_cache.end()) {
                            std::string pf = find_pool_file(pool_dir, cr.h0, cr.h1, "cb");
                            std::vector<uint8_t> bin;
                            if (!pf.empty() && zstd.read_file(pf, bin)) it = cb_cache.emplace(ck, std::move(bin)).first;
                        }
                        if (it != cb_cache.end()) held_blobs.push_back(std::make_shared<const std::vector<uint8_t>>(it->second));
                        else { stat_decode_errors++; fprintf(stderr, "[replay] ERROR: missing CB blob %016llx%016llx\n", (unsigned long long)cr.h0, (unsigned long long)cr.h1); }
                    }
                }

                PendingV2Commit pc{};
                pc.submit_id = rec_submit_id;
                pc.fid = fid;
                pc.qslot = qslot;
                pc.waits = std::move(waits);
                pc.sigs = std::move(sigs);
                pc.blobs = std::move(held_blobs);

                // N02: SUBMIT_MQ_V2 with non-zero submit_id waits for SMCL_OP_SUBMIT_COMMIT so
                // driver-failed submits (e.g. VK_ERROR_DEVICE_LOST) are cleanly discarded!
                if (is_v2 && rec_submit_id != 0ull) {
                    pending_v2_commits[rec_submit_id] = std::move(pc);
                    pending_v2_order.push_back(rec_submit_id);
                } else {
                    dispatch_v2_submit(std::move(pc));
                }
                break;
            }
            case SMCL_OP_BIND_SPARSE_MQ: {
                if (coal_active) flush_coalesced_mq();
                ensure_lazy_retire_for_hazard();
                seen_mq = true;
                uint8_t qslot = c.u8();
                uint8_t lane = schedule_single_queue ? 0u : ((qslot < 3u) ? qslot : 0u);
                uint32_t wc = c.u32();
                std::vector<VkSemaphore> w_sems; std::vector<uint64_t> w_vals;
                std::vector<SmClSemOpV2> dag_waits, dag_sigs;
                for (uint32_t i = 0; i < wc; ++i) {
                    uint64_t sid = c.u64(), val = c.u64();
                    VkSemaphore s = lookup(sems, sid);
                    if (s && !schedule_single_queue) {
                        w_sems.push_back(s); w_vals.push_back(val);
                        dag_waits.push_back({sid, val, 0ull, 1u});
                    }
                }
                uint32_t sc = c.u32();
                std::vector<VkSemaphore> s_sems; std::vector<uint64_t> s_vals;
                for (uint32_t i = 0; i < sc; ++i) {
                    uint64_t sid = c.u64(), val = c.u64();
                    VkSemaphore s = lookup(sems, sid);
                    if (s) {
                        s_sems.push_back(s); s_vals.push_back(val);
                        dag_sigs.push_back({sid, val, 0ull, 1u});
                    }
                }
                uint32_t info_cnt = c.u32();
                std::vector<VkBindSparseInfo> infos(info_cnt);
                std::vector<std::vector<VkSparseBufferMemoryBindInfo>> sbb_vec(info_cnt);
                std::vector<std::vector<std::vector<VkSparseMemoryBind>>> sbb_binds(info_cnt);
                std::vector<std::vector<VkSparseImageOpaqueMemoryBindInfo>> sio_vec(info_cnt);
                std::vector<std::vector<std::vector<VkSparseMemoryBind>>> sio_binds(info_cnt);
                std::vector<std::vector<VkSparseImageMemoryBindInfo>> sib_vec(info_cnt);
                std::vector<std::vector<std::vector<VkSparseImageMemoryBind>>> sib_binds(info_cnt);
                for (uint32_t i = 0; i < info_cnt; ++i) {
                    infos[i] = {VK_STRUCTURE_TYPE_BIND_SPARSE_INFO};
                    uint32_t bbc = c.u32();
                    sbb_binds[i].resize(bbc);
                    for (uint32_t j = 0; j < bbc; ++j) {
                        uint64_t bid = c.u64(); uint32_t bc = c.u32();
                        VkBuffer lb = lookup(bufs, bid);
                        sbb_binds[i][j].resize(bc);
                        for (uint32_t k = 0; k < bc; ++k) {
                            auto& b = sbb_binds[i][j][k];
                            b.resourceOffset = c.u64(); b.size = c.u64();
                            uint64_t mid = c.u64(); b.memory = mid ? lookup(mems, mid) : VK_NULL_HANDLE;
                            b.memoryOffset = c.u64(); b.flags = (VkSparseMemoryBindFlags)c.u32();
                        }
                        if (lb && bc > 0) sbb_vec[i].push_back({lb, bc, sbb_binds[i][j].data()});
                    }
                    uint32_t ioc = c.u32();
                    sio_binds[i].resize(ioc);
                    for (uint32_t j = 0; j < ioc; ++j) {
                        uint64_t iid = c.u64(); uint32_t bc = c.u32();
                        VkImage li = lookup(imgs, iid);
                        sio_binds[i][j].resize(bc);
                        for (uint32_t k = 0; k < bc; ++k) {
                            auto& b = sio_binds[i][j][k];
                            b.resourceOffset = c.u64(); b.size = c.u64();
                            uint64_t mid = c.u64(); b.memory = mid ? lookup(mems, mid) : VK_NULL_HANDLE;
                            b.memoryOffset = c.u64(); b.flags = (VkSparseMemoryBindFlags)c.u32();
                        }
                        if (li && bc > 0) sio_vec[i].push_back({li, bc, sio_binds[i][j].data()});
                    }
                    uint32_t ibc = c.u32();
                    sib_binds[i].resize(ibc);
                    for (uint32_t j = 0; j < ibc; ++j) {
                        uint64_t iid = c.u64(); uint32_t bc = c.u32();
                        VkImage li = lookup(imgs, iid);
                        sib_binds[i][j].resize(bc);
                        for (uint32_t k = 0; k < bc; ++k) {
                            auto& b = sib_binds[i][j][k];
                            c.pod(b.subresource); c.pod(b.offset); c.pod(b.extent);
                            uint64_t mid = c.u64(); b.memory = mid ? lookup(mems, mid) : VK_NULL_HANDLE;
                            b.memoryOffset = c.u64(); b.flags = (VkSparseMemoryBindFlags)c.u32();
                        }
                        if (li && bc > 0) sib_vec[i].push_back({li, bc, sib_binds[i][j].data()});
                    }
                    infos[i].bufferBindCount = (uint32_t)sbb_vec[i].size();
                    infos[i].pBufferBinds = sbb_vec[i].empty() ? nullptr : sbb_vec[i].data();
                    infos[i].imageOpaqueBindCount = (uint32_t)sio_vec[i].size();
                    infos[i].pImageOpaqueBinds = sio_vec[i].empty() ? nullptr : sio_vec[i].data();
                    infos[i].imageBindCount = (uint32_t)sib_vec[i].size();
                    infos[i].pImageBinds = sib_vec[i].empty() ? nullptr : sib_vec[i].data();
                }
                if (QueueBindSparse && info_cnt > 0) {
                    flush_mq_uploads();
                    if (upload_sem && upload_sem_val > last_upload_waited[lane]) {
                        w_sems.push_back(upload_sem);
                        w_vals.push_back(upload_sem_val);
                        last_upload_waited[lane] = upload_sem_val;
                    }
                    uint64_t my_lane_val = lane_done_sem[lane] ? ++lane_done_val[lane] : 0ull;
                    if (lane_done_sem[lane] && my_lane_val > 0) {
                        s_sems.push_back(lane_done_sem[lane]);
                        s_vals.push_back(my_lane_val);
                    }
                    VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, nullptr,
                        (uint32_t)w_vals.size(), w_vals.empty() ? nullptr : w_vals.data(),
                        (uint32_t)s_vals.size(), s_vals.empty() ? nullptr : s_vals.data()};
                    if (!w_sems.empty() || !s_sems.empty()) {
                        infos[0].pNext = &tsi;
                        infos[0].waitSemaphoreCount = (uint32_t)w_sems.size();
                        infos[0].pWaitSemaphores = w_sems.empty() ? nullptr : w_sems.data();
                        infos[0].signalSemaphoreCount = (uint32_t)s_sems.size();
                        infos[0].pSignalSemaphores = s_sems.empty() ? nullptr : s_sems.data();
                    }
                    VkResult sr = QueueBindSparse(q_slots[lane], info_cnt, infos.data(), VK_NULL_HANDLE);
                    if (sr == VK_SUCCESS) {
                        stat_sparse_binds++;
                        if (lane < 3u && my_lane_val > 0) {
                            auto& ld = last_lane_sub[lane];
                            ld.kind = "sparse"; ld.val = my_lane_val; ld.mq_seq = stat_mq_submits; ld.sparse_seq = stat_sparse_binds;
                            ld.n_subs = info_cnt; ld.n_cbs = 0;
                            ld.waits.clear(); ld.sigs.clear();
                            for (size_t wi = 0; wi < w_sems.size(); ++wi) ld.waits.push_back({w_sems[wi], 0, wi < w_vals.size() ? w_vals[wi] : 0, 1});
                            for (size_t si = 0; si < s_sems.size(); ++si) ld.sigs.push_back({s_sems[si], 0, si < s_vals.size() ? s_vals[si] : 0, 1});
                        }
                        if (my_lane_val > 0) {
                            dag_tracker.on_submit(lane, my_lane_val, dag_waits, dag_sigs);
                        }
                        if (mq_dynamic_reorder && !schedule_single_queue && !dag_sigs.empty()) {
                            std::vector<smrast::sync::BufferedMqSubmit> ready_subs;
                            for (const auto& sg : dag_sigs) {
                                mq_reorderer.on_host_signal(sg.sem_id, sg.value, ready_subs);
                            }
                            for (auto& rs : ready_subs) {
                                std::vector<const std::vector<uint8_t>*> ptrs;
                                ptrs.reserve(rs.cb_blobs.size());
                                for (const auto& b : rs.cb_blobs) ptrs.push_back(b.get());
                                submit_mq_batch(rs.qslot, rs.waits, ptrs, rs.sigs);
                            }
                        }
                    } else {
                        stat_sparse_fail++;
                        if (stat_sparse_fail <= 10) fprintf(stderr, "[replay] WARN: QueueBindSparse(mq) failed r=%d\n", (int)sr);
                    }
                }
                break;
            }
            case SMCL_OP_PRESENT:
            case SMCL_OP_PRESENT_V2: {
                if (coal_active) flush_coalesced_mq();
                uint64_t iid = c.u64(); uint32_t w = c.u32(), h = c.u32(), fmt = c.u32();
                if (op == SMCL_OP_PRESENT_V2) { (void)c.u64(); (void)c.u64(); (void)c.u32(); }
                if (!c.ok) { stat_decode_errors++; break; }
                // R3-01: In strict mode, any SUBMIT_MQ_V2 lacking a paired SUBMIT_COMMIT is a protocol violation -> fail closed!
    if (!pending_v2_commits.empty()) {
        std::vector<uint64_t> stale_ids;
        for (uint64_t sid : pending_v2_order) {
            auto pit = pending_v2_commits.find(sid);
            if (pit != pending_v2_commits.end() && is_pending_v2_commit_stale(fid, pit->second.fid)) {
                stale_ids.push_back(sid);
            }
        }
        if (!stale_ids.empty()) {
            if (strict_replay) {
                fprintf(stderr, "[replay] ERROR: %zu stale SUBMIT_MQ_V2 record(s) missing paired SUBMIT_COMMIT (fid=%llu)\n",
                        stale_ids.size(), (unsigned long long)fid);
                pending_v2_commits.clear();
                pending_v2_order.clear();
                stat_decode_errors++;
                sync_faulted = true;
                c.ok = false;
                return false;
            }
            for (uint64_t sid : stale_ids) {
                auto pit = pending_v2_commits.find(sid);
                if (pit != pending_v2_commits.end()) {
                    PendingV2Commit pc = std::move(pit->second);
                    pending_v2_commits.erase(pit);
                    dispatch_v2_submit(std::move(pc));
                }
            }
        }
        while (!pending_v2_order.empty() && pending_v2_commits.find(pending_v2_order.front()) == pending_v2_commits.end()) {
            pending_v2_order.pop_front();
        }
    }
                bool want_dump = false;
                if (!render_out.empty()) {
                    if (dump_set && !dump_set->empty()) want_dump = (dump_set->count(fid) != 0);
                    else if (dump_from != UINT64_MAX && fid >= dump_from) want_dump = true;
                }
                if (want_dump) {
                    auto dt0 = std::chrono::steady_clock::now();
                    // N01: On MQ path, dump_present_ppm & tap_finish_frame synchronize via timeline semaphore tickets
                    // with ZERO global drain_all_gpu() stalls!
                    if (!seen_mq || sync_mode || schedule_single_queue) {
                        drain_all_gpu(DrainReason::TapBoundary);
                    }
                    char opath[512];
                    snprintf(opath, sizeof(opath), "%s/replay_f%06llu.ppm", render_out.c_str(), (unsigned long long)fid);
                    double mean = 0.0;
                    if (dump_present_ppm(iid, w, h, (VkFormat)fmt, opath, mean)) {
                        rendered_cnt++;
                        if (rendered_cnt <= 10 || (rendered_cnt % 15) == 0 || (dump_set && !dump_set->empty())) {
                            printf("[smrast_replay --render] Frame %llu -> %s (%ux%u, mean=%.2f)\n",
                                   (unsigned long long)fid, opath, w, h, mean);
                            fflush(stdout);
                        }
                    }
                    if (__builtin_expect(tap_frame.active && tap_frame.fid == fid, 0)) {
                        tap_finish_frame(fid, iid, w, h, (VkFormat)fmt, render_out);
                    }
                    if (out_dump_ms) {
                        *out_dump_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dt0).count();
                    }
                } else if (sync_mode) {
                    flush_pending_cbs();
                }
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
                struct SpanRec { uint64_t off; uint32_t len; };
                struct GrpRec { uint64_t mid; std::vector<SpanRec> spans; };
                std::vector<GrpRec> grps(mcnt);
                uint64_t total_spans = 0;
                for (uint32_t m = 0; m < mcnt && c.ok; ++m) {
                    grps[m].mid = c.u64();
                    uint32_t scnt = c.u32();
                    if (!c.ok || scnt > (c.len - c.off) / 12u) { c.ok = false; stat_decode_errors++; break; }
                    grps[m].spans.resize(scnt);
                    total_spans += scnt;
                    for (uint32_t s = 0; s < scnt && c.ok; ++s) {
                        grps[m].spans[s].off = c.u64();
                        grps[m].spans[s].len = c.u32();
                    }
                }
                if (!c.ok) break;
                const uint8_t* payload = c.bytes(total_payload);
                if (payload && total_payload > 0 && mcnt > 0) {
                    const bool is_xor = ((flags & SMCL_UPLOAD_FLAG_XOR) != 0u);
                    if (is_xor) stat_xor_ops += total_spans;
                    auto apply_span_to_shadow = [&](uint64_t mid, uint64_t off, const uint8_t* src, uint32_t len, uint8_t* opt_dst) -> const uint8_t* {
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
                    if (!can_direct && seen_mq && CmdCopyBuffer) {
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
                            for (const auto& sp : grps[m].spans) {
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
                            for (uint32_t m = 0; m < mcnt; ++m) {
                                const size_t sc = grps[m].spans.size();
                                scratch_copy_regs.resize(sc);
                                for (size_t s = 0; s < sc; ++s) {
                                    const auto& sp = grps[m].spans[s];
                                    if (p_off + sp.len <= total_payload) {
                                        if (bda_reloc.has_any()) {
                                            const uint8_t* final_src = apply_span_to_shadow(grps[m].mid, sp.off, payload + p_off, sp.len, nullptr);
                                            copy_and_relocate_mem(dst_p + p_off, final_src, sp.len);
                                        } else {
                                            apply_span_to_shadow(grps[m].mid, sp.off, payload + p_off, sp.len, dst_p + p_off);
                                        }
                                    }
                                    scratch_copy_regs[s] = {ring_off + p_off, (VkDeviceSize)sp.off, (VkDeviceSize)sp.len};
                                    pending_upload_spans.push_back({grps[m].mid, sp.off, sp.len});
                                    p_off += sp.len;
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
                            for (const auto& sp : grps[m].spans) {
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
            case SMCL_OP_FRAME_PIPELINE_HINT: {
                (void)c.u8(); // flags
                (void)c.u8(); // pad
                uint16_t sdepth = 1u;
                c.pod(sdepth);
                (void)c.u32(); // reserved
                if (fid == 0 && !sync_mode) {
                    // Prefix-trimmed init_p*.smcl.zst packs multiple frames per chunk:
                    // close previous sub-frame with its fence and rotate slot so Ping-Pong & deferred destroys work identically!
                    if (seen_mq) {
                        if (coal_active) flush_coalesced_mq();
                        flush_mq_uploads();
                        const bool has_cf_pending = (mq_reorderer.pending_count() > 0u || dag_tracker.unresolved_count() > 0u || !pending_v2_commits.empty());
                        if (!device_lost && mq_present_fences[cur_slot] && !mq_present_inflight[cur_slot] && !has_cf_pending) {
                            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                            VkResult sr = QueueSubmit(q_slots[0], 1, &si, mq_present_fences[cur_slot]);
                            if (sr == VK_SUCCESS) { mq_present_inflight[cur_slot] = true; for (int _l = 0; _l < 3; ++_l) mq_present_lane_val[cur_slot][_l] = lane_done_val[_l]; mq_present_upload_val[cur_slot] = upload_sem_val; }
                            else if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
                        }
                    }
                    begin_frame();
                }
                seen_compiled_hint = true;
                cur_frame_safe_depth = std::max<uint16_t>(1u, sdepth);
                pending_lazy_retire = true;
                break;
            }
            // Skip legacy summary-only telemetry opcodes cleanly
            case SMCL_OP_COPY_BUF: { (void)c.u64(); (void)c.u64(); uint32_t rc = c.u32(); c.bytes(rc * 24); break; }
            case SMCL_OP_COPY_BUF_TO_IMG: { (void)c.u64(); (void)c.u64(); uint32_t rc = c.u32(); c.bytes(rc * 20); break; }
            case SMCL_OP_BEGIN_RENDERING: c.bytes(12); break;
            case SMCL_OP_END_RENDERING: break;
            case SMCL_OP_BIND_PIPE: c.bytes(9); break;
            case SMCL_OP_DRAW: case SMCL_OP_DRAW_IDX: c.bytes(20); break;
            case SMCL_OP_DRAW_IND: case SMCL_OP_DRAW_IDX_IND: c.bytes(36); break;
            case SMCL_OP_DISPATCH: c.bytes(12); break;
            case SMCL_OP_DISPATCH_IND: c.bytes(16); break;
            case SMCL_OP_REPEAT_RP_BLOCK: c.bytes(12); break;
            default:
                fprintf(stderr, "[replay] ERROR: unknown op 0x%02x at off=%zu/%zu\n", op, c.off, c.len);
                c.ok = false;
                return false;
        }
    }
    // R3-01: In strict mode, any SUBMIT_MQ_V2 lacking a paired SUBMIT_COMMIT is a protocol violation -> fail closed!
    if (!pending_v2_commits.empty()) {
        std::vector<uint64_t> stale_ids;
        for (uint64_t sid : pending_v2_order) {
            auto pit = pending_v2_commits.find(sid);
            if (pit != pending_v2_commits.end() && is_pending_v2_commit_stale(fid, pit->second.fid)) {
                stale_ids.push_back(sid);
            }
        }
        if (!stale_ids.empty()) {
            if (strict_replay) {
                fprintf(stderr, "[replay] ERROR: %zu stale SUBMIT_MQ_V2 record(s) missing paired SUBMIT_COMMIT (fid=%llu)\n",
                        stale_ids.size(), (unsigned long long)fid);
                pending_v2_commits.clear();
                pending_v2_order.clear();
                stat_decode_errors++;
                sync_faulted = true;
                c.ok = false;
                return false;
            }
            for (uint64_t sid : stale_ids) {
                auto pit = pending_v2_commits.find(sid);
                if (pit != pending_v2_commits.end()) {
                    PendingV2Commit pc = std::move(pit->second);
                    pending_v2_commits.erase(pit);
                    dispatch_v2_submit(std::move(pc));
                }
            }
        }
        while (!pending_v2_order.empty() && pending_v2_commits.find(pending_v2_order.front()) == pending_v2_commits.end()) {
            pending_v2_order.pop_front();
        }
    }
    if (sync_mode) {
        flush_pending_cbs();
    } else if (fid == 0) {
        // init.smcl: drain once so all init heaps/images/uploads are 100% ready before Frame 1
        drain_all_gpu(DrainReason::InitBoundary);
    } else if (seen_mq) {
        // Multi-queue v4.1+: flush coalesced submits & pending uploads before submitting frame fence or reaping slots!
        if (coal_active) flush_coalesced_mq();
        flush_mq_uploads();
        const bool has_cross_frame_pending = (mq_reorderer.pending_count() > 0u || dag_tracker.unresolved_count() > 0u || !pending_v2_commits.empty());
        if (!device_lost && mq_present_fences[cur_slot] && !mq_present_inflight[cur_slot] && !has_cross_frame_pending) {
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            VkResult sr = QueueSubmit(q_slots[0], 1, &si, mq_present_fences[cur_slot]);
            if (sr == VK_SUCCESS) { mq_present_inflight[cur_slot] = true; for (int _l = 0; _l < 3; ++_l) mq_present_lane_val[cur_slot][_l] = lane_done_val[_l]; mq_present_upload_val[cur_slot] = upload_sem_val; }
            else if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
        }
        const char* env_sync_frame = getenv("SMRAST_MQ_SYNC_FRAME");
        bool mq_sync_frame = (env_sync_frame != nullptr) ? (atoi(env_sync_frame) != 0) : (!seen_compiled_hint && !has_cross_frame_pending);
        if (mq_sync_frame && !has_cross_frame_pending) {
            stat_drain_frame++;
            retire_slot(cur_slot);
        } else {
            for (uint8_t l = 0; l < 4u; ++l) reap_mq_slot(l);
        }
    } else {
        // Normal legacy v4.0 single-queue frame: submit remaining CBs with this slot's fence;
        // default frame-end sync prevents v4.0 LOCKSTEP traces from clobbering UAB bindless descriptors of frame N-1.
        submit_current_batch(true);
        static bool sync_frame = (getenv("SMRAST_PIPE_SYNC_FRAME") == nullptr || atoi(getenv("SMRAST_PIPE_SYNC_FRAME")) != 0);
        if (sync_frame) { stat_drain_frame++; drain_all_gpu(DrainReason::FrameSlot); }
    }
    return c.ok;
}

} // namespace smrast::replay
