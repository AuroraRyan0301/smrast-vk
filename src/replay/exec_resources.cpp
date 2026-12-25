// Part of libsmrast_replay (exec_resources)
#include "smrast/replay/replay_engine.h"

namespace smrast::replay {

bool VkReplayEngine::exec_op_resources(uint8_t op, Cursor& c, uint64_t fid) {
    switch (op) {
    case SMCL_OP_ALLOC_MEM:
    case SMCL_OP_ALLOC_MEM_V2: {
        const size_t snap_op_start = c.off;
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
            mem_zero_filled.erase(id);
            mem_alias_sizes.erase(id);
            mem_ded_buf_id.erase(id);
            mem_alias_failed.erase(id);
            live_oca_ranges.erase(id);
        }
        bool cross_heap = false;
        uint32_t use_mti = select_replay_alloc_mti(mem_props, mti, hv, sz, cross_heap);
        const bool oca_ok = has_bda_cr && opaque_addr != 0ULL && !cross_heap &&
                            !oca_range_overlaps(live_oca_ranges, opaque_addr, sz);
        constexpr VkMemoryAllocateFlags kValidMemAllocFlags =
            VK_MEMORY_ALLOCATE_DEVICE_MASK_BIT |
            VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT |
            VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        VkMemoryAllocateFlags af = (VkMemoryAllocateFlags)(alloc_flags & kValidMemAllocFlags);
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
            if (__builtin_expect(snapshot_recording, 0)) {
                std::vector<SnapObjRef> deps;
                if (live_ded_img && ded_img_id) deps.push_back({SnapObjKind::Image, ded_img_id});
                if (live_ded_buf && ded_buf_id) deps.push_back({SnapObjKind::Buffer, ded_buf_id});
                snap_tracker.record_create(SnapObjKind::Memory, id, op, c.p + snap_op_start, c.off - snap_op_start, deps);
            }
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
            mem_zero_filled.erase(id);
            if (live_ded_buf) mem_ded_buf_id[id] = ded_buf_id;
            else mem_ded_buf_id.erase(id);
            if (hv) {
                void* ptr = nullptr;
                if (MapMemory(dev, m, 0, sz, 0, &ptr) == VK_SUCCESS && ptr) {
                    std::memset(ptr, 0, (size_t)sz);
                    mapped_ptrs[id] = reinterpret_cast<uint8_t*>(ptr);
                    mem_zero_filled.insert(id);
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
                        bool filled_ok = false;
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
                                filled_ok = !device_lost;
                            } else if (ztick && !device_lost) {
                                filled_ok = (QueueWaitIdle(zq) == VK_SUCCESS) && !device_lost;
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
                            filled_ok = (QueueSubmit(zq, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS) &&
                                        (QueueWaitIdle(zq) == VK_SUCCESS) && !device_lost;
                        }
                        if (filled_ok && (sz & 3ull) == 0ull) {
                            mem_zero_filled.insert(id);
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
        const size_t snap_op_start = c.off;
        uint64_t id = c.u64();
        if (__builtin_expect(snapshot_recording && c.ok, 0)) {
            snap_tracker.record_destroy(SnapObjKind::Memory, id, op, c.p + snap_op_start, c.off - snap_op_start);
        }
        if (!c.ok) { stat_decode_errors++; break; }
        auto old = mems.find(id);
        if (old != mems.end()) {
            bool was_mapped = (mapped_ptrs.count(id) != 0);
            mapped_ptrs.erase(id);
            if (__builtin_expect(pending_ind_ib_epochs > 0u, 0)) flush_pending_ind_ib_for_mem(id);
            bool defer = (!sync_mode && has_gpu_work_inflight());
            if (!defer && tap_rb_sem) {
                if (taint_rb_ticket > last_present_waited_val &&
                    wait_rb_ticket_bounded(taint_rb_ticket, "free_mem_taint") != VK_SUCCESS) {
                    defer = true;
                }
                uint64_t max_pt = 0ull;
                for (auto it = present_img_rb_ticket.begin(); it != present_img_rb_ticket.end(); ) {
                    if (it->second <= last_present_waited_val) it = present_img_rb_ticket.erase(it);
                    else { if (it->second > max_pt) max_pt = it->second; ++it; }
                }
                if (max_pt > last_present_waited_val &&
                    wait_rb_ticket_bounded(max_pt, "free_mem_present_img") != VK_SUCCESS) {
                    defer = true;
                }
            }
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
        mem_zero_filled.erase(id);
        mem_alias_sizes.erase(id);
        mem_ded_buf_id.erase(id);
        mem_full_buf_id.erase(id);
        mem_alias_failed.erase(id);
        live_oca_ranges.erase(id);
        break;
    }
    case SMCL_OP_DESTROY_OBJ: {
        const size_t snap_op_start = c.off;
        uint8_t kind = c.u8();
        uint64_t oid = c.u64();
        if (__builtin_expect(snapshot_recording && c.ok, 0)) {
            SnapObjKind sk = SnapObjKind::Count;
            switch (kind) {
                case SMCL_DESTROY_BUF:      sk = SnapObjKind::Buffer; break;
                case SMCL_DESTROY_IMG:      sk = SnapObjKind::Image; break;
                case SMCL_DESTROY_IVIEW:    sk = SnapObjKind::ImageView; break;
                case SMCL_DESTROY_BVIEW:    sk = SnapObjKind::BufferView; break;
                case SMCL_DESTROY_MOD:      sk = SnapObjKind::ShaderModule; break;
                case SMCL_DESTROY_PIPE:     sk = SnapObjKind::Pipeline; break;
                case SMCL_DESTROY_SAMP:     sk = SnapObjKind::Sampler; break;
                case SMCL_DESTROY_DSL:      sk = SnapObjKind::Dsl; break;
                case SMCL_DESTROY_PL:       sk = SnapObjKind::PipeLayout; break;
                case SMCL_DESTROY_FB:       sk = SnapObjKind::Framebuffer; break;
                case SMCL_DESTROY_RP:       sk = SnapObjKind::RenderPass; break;
                case SMCL_DESTROY_QPOOL:    sk = SnapObjKind::QueryPool; break;
                case SMCL_DESTROY_AS:       sk = SnapObjKind::AccelStruct; break;
                case SMCL_DESTROY_MICROMAP: sk = SnapObjKind::Micromap; break;
                default: break;
            }
            if (sk != SnapObjKind::Count) {
                snap_tracker.record_destroy(sk, oid, op, c.p + snap_op_start, c.off - snap_op_start);
            }
        }
        if (!c.ok) { stat_decode_errors++; break; }
        stat_destroys++;
        bool defer = (!sync_mode && has_gpu_work_inflight());
        auto& dd = slots[cur_slot].destroys;
        switch (kind) {
            case SMCL_DESTROY_BUF: {
                if (__builtin_expect(pending_ind_ib_epochs > 0u, 0)) flush_pending_ind_ib_for_buf(oid);
                res_versions.on_destroy_buf(oid);
                auto it = bufs.find(oid);
                if (it != bufs.end()) {
                    ssbo_capable_bufs.erase(it->second);
                    if (it->second && it->second != dummy_buf) {
                        bool defer_buf = defer;
                        if (!defer_buf && tap_rb_sem && taint_rb_ticket > last_present_waited_val &&
                            wait_rb_ticket_bounded(taint_rb_ticket, "destroy_buf_taint") != VK_SUCCESS) {
                            defer_buf = true;
                        }
                        if (defer_buf) dd.bufs.push_back(it->second);
                        else if (DestroyBuffer) DestroyBuffer(dev, it->second, nullptr);
                    }
                    bufs.erase(it);
                }
                buf_sizes.erase(oid);
                buf_can_xfer_src.erase(oid);
                snap_buf_bda_recs.erase(oid);
                tap_dyn_ind_ib_bufs.erase(oid);
                break;
            }
            case SMCL_DESTROY_IMG: {
                res_versions.on_destroy_img(oid);
                auto it = imgs.find(oid);
                if (it != imgs.end()) {
                    erase_img_layouts(it->second);
                    if (it->second && it->second != dummy_img) {
                        bool defer_img = defer;
                        auto pit = present_img_rb_ticket.find(it->second);
                        if (pit != present_img_rb_ticket.end()) {
                            if (wait_rb_ticket_bounded(pit->second, "destroy_present_img") == VK_SUCCESS) {
                                present_img_rb_ticket.erase(pit);
                            } else {
                                defer_img = true;
                            }
                        }
                        if (defer_img) dd.imgs.push_back(it->second);
                        else if (DestroyImage) DestroyImage(dev, it->second, nullptr);
                    }
                    imgs.erase(it);
                }
                img_flags.erase(oid);
                img_metas.erase(oid);
                if (__builtin_expect(asset_tag_active, 0)) cow_erase_img_meta(oid);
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
                auto cit = compat_iviews.find(oid);
                if (cit != compat_iviews.end()) {
                    for (auto& kv : cit->second) {
                        if (kv.second) {
                            if (defer) dd.iviews.push_back(kv.second);
                            else if (DestroyImageView) DestroyImageView(dev, kv.second, nullptr);
                        }
                    }
                    compat_iviews.erase(cit);
                }
                img_view_recs.erase(oid);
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
                auto cit = compat_bviews.find(oid);
                if (cit != compat_bviews.end()) {
                    for (auto& kv : cit->second) {
                        if (kv.second) {
                            if (defer) dd.bviews.push_back(kv.second);
                            else if (DestroyBufferView) DestroyBufferView(dev, kv.second, nullptr);
                        }
                    }
                    compat_bviews.erase(cit);
                }
                buf_view_recs.erase(oid);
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
                ds_recycler.on_destroy_dsl(oid);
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
                fb_att_views.erase(oid);
                break;
            }
            case SMCL_DESTROY_RP: {
                auto it = rps.find(oid);
                if (it != rps.end()) {
                    if (it->second) deferred_rps.push_back(it->second);
                    rps.erase(it);
                }
                rp_metas.erase(oid);
                rp_final_layouts.erase(oid);
                break;
            }
            case SMCL_DESTROY_QPOOL: {
                qpool_dirty.on_destroy(oid);
                qpool_metas.erase(oid);
                snap_qpool_avail.erase(oid);
                snap_qpool_deferred_reset.erase(oid);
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
                    sem_is_timeline.erase(oid);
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
                as_types.erase(oid);
                as_buf_ids.erase(oid);
                as_buf_offs.erase(oid);
                snap_as_bda_recs.erase(oid);
                snap_as_built_ids.erase(oid);
                snap_as_build_seq.erase(oid);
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
        const size_t snap_op_start = c.off;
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
            ((tap_cfg.id_pass_enabled || snapshot_recording) ? (VkBufferUsageFlags)VK_BUFFER_USAGE_TRANSFER_SRC_BIT : (VkBufferUsageFlags)0u);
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
        if (br == VK_SUCCESS && b) { bufs[id] = b; buf_sizes[id] = sz; buf_can_xfer_src[id] = ((bci.usage & VK_BUFFER_USAGE_TRANSFER_SRC_BIT) != 0u); if ((bci.usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) != 0u) ssbo_capable_bufs.insert(b); res_versions.on_create_buf(id); if (__builtin_expect(snapshot_recording && c.ok, 0)) snap_tracker.record_create(SnapObjKind::Buffer, id, op, c.p + snap_op_start, c.off - snap_op_start); }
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
                    if (__builtin_expect(snapshot_recording && c.ok && lb, 0)) {
                        snap_tracker.record_sparse_buf_bind(bid, {b.resourceOffset, b.size, mid, b.memoryOffset, (uint32_t)b.flags, 0ull});
                    }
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
                    if (__builtin_expect(snapshot_recording && c.ok && li, 0)) {
                        snap_tracker.record_sparse_img_opaque_bind(iid, {b.resourceOffset, b.size, mid, b.memoryOffset, (uint32_t)b.flags, 0ull});
                    }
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
                    if (__builtin_expect(snapshot_recording && c.ok && li, 0)) {
                        snap_tracker.record_sparse_img_tile_bind(iid, {b.subresource, b.offset, b.extent, mid, b.memoryOffset, (uint32_t)b.flags, 0ull});
                    }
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
        const size_t snap_op_start = c.off;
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
            } else {
                if (__builtin_expect(snapshot_recording && c.ok, 0)) {
                    snap_tracker.record_attach(SnapObjKind::Buffer, bid, op, c.p + snap_op_start, c.off - snap_op_start, {{SnapObjKind::Memory, mid}});
                }
                if (off == 0) {
                    auto bsit = buf_sizes.find(bid);
                    auto msit = mem_sizes.find(mid);
                    if (bsit != buf_sizes.end() && msit != mem_sizes.end() && bsit->second >= msit->second) {
                        mem_full_buf_id[mid] = bid;
                    }
                }
            }
        }
        break;
    }
    case SMCL_OP_GET_BDA: {
        const size_t snap_op_start = c.off;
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
            if (__builtin_expect(snapshot_recording && c.ok, 0)) {
                snap_tracker.record_attach(SnapObjKind::Buffer, bid, op, c.p + snap_op_start, c.off - snap_op_start);
                snap_buf_bda_recs[bid] = {0u, bid, rec_bda, live_bda, bsz};
            }
        }
        break;
    }
    case SMCL_OP_CREATE_IMAGE:
    case SMCL_OP_CREATE_IMAGE_V2: {
        const size_t snap_op_start = c.off;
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
        ici.initialLayout = ((ici.flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) != 0u) ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_PREINITIALIZED;
        std::vector<VkFormat> vfmts;
        VkImageFormatListCreateInfo flci{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
        if (op == SMCL_OP_CREATE_IMAGE_V2) {
            uint32_t vfc = c.u32();
            vfmts.resize(vfc);
            for (uint32_t k = 0; k < vfc; ++k) c.pod(vfmts[k]);
        }
        // Allow bit-exact twin-format views (e.g. R32_UINT <-> R32_SFLOAT) for DXVK/D3D11 ClearUAV* storage images
        if ((ici.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u &&
            twin_format_for_numeric_type(ici.format, 0u) != VK_FORMAT_UNDEFINED) {
            ici.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            if (!vfmts.empty()) {
                for (uint8_t nt = 0u; nt < 3u; ++nt) {
                    VkFormat tf = twin_format_for_numeric_type(ici.format, nt);
                    if (tf != VK_FORMAT_UNDEFINED && std::find(vfmts.begin(), vfmts.end(), tf) == vfmts.end()) {
                        vfmts.push_back(tf);
                    }
                }
            }
        }
        const bool is_msaa_snap = ((snapshot_recording || restoring_snapshot) &&
            ici.samples != VK_SAMPLE_COUNT_1_BIT &&
            (ici.flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) == 0u);
        if (is_msaa_snap) {
            const VkFormat unorm_alias = snap_vk_format_srgb_to_unorm(ici.format);
            if (unorm_alias != ici.format) {
                ici.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
                if (!vfmts.empty() && std::find(vfmts.begin(), vfmts.end(), unorm_alias) == vfmts.end()) {
                    vfmts.push_back(unorm_alias);
                }
            }
        }
        if (!vfmts.empty()) { flci.viewFormatCount = (uint32_t)vfmts.size(); flci.pViewFormats = vfmts.data(); ici.pNext = &flci; }
        VkImage im = VK_NULL_HANDLE;
        const bool is_transient_att = ((ici.usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) != 0u);
        bool want_clear_usage = ((ici.flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) == 0u);
        bool want_tap_src = ((tap_cfg.enabled && want_clear_usage &&
            ((ici.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) != 0u)) ||
            (snapshot_recording && want_clear_usage));
        VkImageUsageFlags orig_u = ici.usage;
        if (want_clear_usage && is_transient_att) {
            ici.usage &= ~VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
        }
        if (want_clear_usage) ici.usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (want_tap_src) ici.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        if (is_msaa_snap) {
            if (snapshot_recording) ici.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
            if (restoring_snapshot) {
                const SnapMsaaClass mc = snap_vk_format_msaa_class(ici.format);
                if (mc == SnapMsaaClass::DepthOnly || mc == SnapMsaaClass::StencilOnly || mc == SnapMsaaClass::DepthStencil) {
                    ici.usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
                } else if (mc != SnapMsaaClass::Unsupported) {
                    ici.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
                }
            }
        }
        VkResult cr = CreateImage(dev, &ici, nullptr, &im);
        if (cr != VK_SUCCESS && is_msaa_snap) {
            ici.usage = (is_transient_att ? (orig_u & ~VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) : orig_u) |
                        (want_clear_usage ? (VkImageUsageFlags)VK_IMAGE_USAGE_TRANSFER_DST_BIT : (VkImageUsageFlags)0u) |
                        (want_tap_src ? (VkImageUsageFlags)VK_IMAGE_USAGE_TRANSFER_SRC_BIT : (VkImageUsageFlags)0u);
            cr = CreateImage(dev, &ici, nullptr, &im);
        }
        if (cr != VK_SUCCESS && want_tap_src && (orig_u & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) == 0u) {
            ici.usage = (is_transient_att ? (orig_u & ~VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) : orig_u) |
                        (want_clear_usage ? (VkImageUsageFlags)VK_IMAGE_USAGE_TRANSFER_DST_BIT : (VkImageUsageFlags)0u);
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
                ici.extent.width, ici.extent.height, ici.extent.depth, (uint32_t)ici.samples, false,
                (ici.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0u,
                (uint32_t)orig_u, (uint32_t)ici.flags, 0u, 0u, ici.imageType, ici.tiling,
                (ici.usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0u};
            live_img_dims[im] = {ici.mipLevels, (ici.imageType == VK_IMAGE_TYPE_3D) ? 1u : ici.arrayLayers};
            cow_sync_img_meta(id, img_metas[id]);
            layout_tracker.set_whole(im, VK_IMAGE_LAYOUT_UNDEFINED);
            if (__builtin_expect(snapshot_recording && c.ok, 0)) {
                snap_tracker.record_create(SnapObjKind::Image, id, op, c.p + snap_op_start, c.off - snap_op_start);
            }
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
        const size_t snap_op_start = c.off;
        uint64_t iid = c.u64(), mid = c.u64(), off = c.u64();
        VkImage im = lookup(imgs, iid); VkDeviceMemory m = lookup(mems, mid);
        if (im && m) {
            VkMemoryRequirements imr{};
            GetImageMemoryRequirements(dev, im, &imr);
            bool is_hv = (mapped_ptrs.count(mid) != 0);
            if (is_hv) {
                auto imit = img_metas.find(iid);
                if (imit != img_metas.end()) mark_img_write_ops(iid, imit->second, (1u << 8u));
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
            if (bound_ok && __builtin_expect(snapshot_recording && c.ok, 0)) {
                snap_tracker.record_attach(SnapObjKind::Image, iid, op, c.p + snap_op_start, c.off - snap_op_start, {{SnapObjKind::Memory, mid}});
            }
            bool is_app_ded_img = (mem_is_ded_img.count(mid) != 0);
            if (bound_ok && !restoring_snapshot && (used_dedicated || is_app_ded_img) && !is_hv) {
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
        const size_t snap_op_start = c.off;
        uint64_t id = c.u64();
        VkFormat fmt = (VkFormat)c.u32();
        uint32_t w = c.u32(), h = c.u32();
        VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, VK_IMAGE_TYPE_2D, fmt,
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
            img_metas[id] = {fmt, 1u, 1u, true, w, h, 1u, 1u, true, true,
                             (uint32_t)ici.usage, (uint32_t)ici.flags, 0u, 0u, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL};
            live_img_dims[im] = {1u, 1u};
            layout_tracker.set_whole(im, VK_IMAGE_LAYOUT_UNDEFINED);
            cow_sync_img_meta(id, img_metas[id]);
            if (__builtin_expect(snapshot_recording && c.ok, 0)) {
                snap_tracker.record_create(SnapObjKind::Image, id, op, c.p + snap_op_start, c.off - snap_op_start);
            }
        }
        break;
    }
    case SMCL_OP_CREATE_IMG_VIEW:
    case SMCL_OP_CREATE_IMG_VIEW_V2: {
        const size_t snap_op_start = c.off;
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
            ImgViewCreateRec rec{};
            rec.iid = iid;
            rec.vci = vci;
            rec.vci.pNext = nullptr;
            if (op == SMCL_OP_CREATE_IMG_VIEW_V2) {
                rec.ext_usage = ivu.usage;
                rec.ext_min_lod = ivml.minLod;
                rec.ext_slice_off = ivsl.sliceOffset;
                rec.ext_slice_cnt = ivsl.sliceCount;
                if (ivu.usage) rec.ext_mask |= 1u;
                if (ivml.minLod != 0.0f) rec.ext_mask |= 2u;
                if (ivsl.sliceCount != 0u) rec.ext_mask |= 4u;
            }
            img_view_recs[vid] = rec;
            if (__builtin_expect(snapshot_recording && c.ok, 0)) {
                snap_tracker.record_create(SnapObjKind::ImageView, vid, op, c.p + snap_op_start, c.off - snap_op_start, {{SnapObjKind::Image, iid}});
            }
            if (tap_cfg.enabled) {
                view_metas[vid] = {iid, vci.format, vci.subresourceRange.aspectMask,
                                   vci.subresourceRange.baseMipLevel, vci.subresourceRange.baseArrayLayer};
                view_to_img_id[vid] = iid;
                if (__builtin_expect(asset_tag_active, 0)) cow_view_to_img.set(vid, iid);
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
        const size_t snap_op_start = c.off;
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
        if (bvr == VK_SUCCESS && bv) {
            bviews[bvid] = bv;
            buf_view_recs[bvid] = {bid, bvci.format, bvci.offset, bvci.range, usage2};
            if (__builtin_expect(snapshot_recording && c.ok, 0)) {
                snap_tracker.record_create(SnapObjKind::BufferView, bvid, op, c.p + snap_op_start, c.off - snap_op_start, {{SnapObjKind::Buffer, bid}});
            }
        }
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
        const size_t snap_op_start = c.off;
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
        if (CreateSampler(dev, &sci, nullptr, &s) == VK_SUCCESS && s) { samps[sid] = s; if (__builtin_expect(snapshot_recording && c.ok, 0)) snap_tracker.record_create(SnapObjKind::Sampler, sid, op, c.p + snap_op_start, c.off - snap_op_start); }
        else stat_samp_fail++;
        break;
    }
        default: return false;
    }
    return true;
}

} // namespace smrast::replay
