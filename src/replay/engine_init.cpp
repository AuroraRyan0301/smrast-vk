#include "smrast/common/cache_key.h"
#include "smrast_config.h"
// Part of libsmrast_replay (engine_init)
#include "smrast/replay/replay_engine.h"

namespace smrast::replay {

bool VkReplayEngine::init_asset_index() {
    asset_index.clear();
    smas02_index.close();
    img_asset_id.clear();
    img_asset_tag.clear();
    ds_img_views.clear();
    cow_view_to_img.clear();
    cow_img_rec.clear();
    stat_asset_ambiguous = 0;
    asset_tag_active = false;
    if (!tap_cfg.asset_index_path.empty()) {
        if (smrast::asset::Smas02MmapIndex::is_smas02_file(tap_cfg.asset_index_path)) {
            std::string err;
            if (smas02_index.open(tap_cfg.asset_index_path, true, &err)) {
                std::string rerr;
                if (!resolver_ctx.freeze_from_smas02(tap_cfg.asset_index_path, smas02_index, &rerr)) {
                    fprintf(stderr, "[smrast_replay --asset-index] ERROR: USD ResolverContext rejected %s: %s\n",
                            tap_cfg.asset_index_path.c_str(), rerr.c_str());
                    if (strict_replay) {
                        smas02_index.close();
                        return false;
                    }
                }
                asset_tag_active = true;
                const auto& info = smas02_index.info();
                for (uint32_t aid = 1u; aid <= info.asset_count; ++aid) {
                    smrast::asset::Smas02AssetView av{};
                    if (!smas02_index.get_asset(aid, av)) continue;
                    std::string gname;
                    if (av.group_id > 0u) {
                        smrast::asset::Smas02GroupView gv{};
                        if (smas02_index.get_group(av.group_id, gv)) gname = std::string(gv.name);
                    }
                    asset_index.add_asset(std::string(av.path), gname, av.asset_kind, av.flags);
                }
                for (const auto& sub : tap_cfg.hide_asset_substrs) {
                    auto matched = asset_index.match_substr(sub);
                    tap_cfg.skip_asset_ids.insert(matched.begin(), matched.end());
                }
                printf("[smrast_replay --asset-index] Mmap'd SMAS02 %s: game=%s build=%s rev=%llu assets=%u groups=%u buckets=%u max_probe=%u cas=%s\n",
                       tap_cfg.asset_index_path.c_str(), info.game_id.c_str(), info.build_id.c_str(),
                       (unsigned long long)info.database_revision, info.asset_count, info.group_count,
                       info.bucket_count, info.max_probe,
                       resolver_ctx.frozen ? resolver_ctx.cas_uri.c_str() : info.sha256_hex.c_str());
                fflush(stdout);
            } else {
                fprintf(stderr, "[smrast_replay --asset-index] ERROR: failed to open SMAS02 %s: %s\n",
                        tap_cfg.asset_index_path.c_str(), err.c_str());
                return false;
            }
        } else if (asset_index.load(tap_cfg.asset_index_path)) {
            asset_tag_active = true;
            for (const auto& sub : tap_cfg.hide_asset_substrs) {
                auto matched = asset_index.match_substr(sub);
                tap_cfg.skip_asset_ids.insert(matched.begin(), matched.end());
            }
            printf("[smrast_replay --asset-index] Loaded SMAS01_LEGACY %s: assets=%zu tex_hashes=%zu ib_hashes=%zu hide_matched=%zu\n",
                   tap_cfg.asset_index_path.c_str(), asset_index.asset_count(),
                   asset_index.tex_hash_count(), asset_index.ib_hash_count(), tap_cfg.skip_asset_ids.size());
            fflush(stdout);
        } else {
            fprintf(stderr, "[smrast_replay --asset-index] ERROR: failed to load asset index %s\n",
                    tap_cfg.asset_index_path.c_str());
            return false;
        }
    }
    if (!tap_cfg.dump_asset_catalog_path.empty()) asset_tag_active = true;
    if (tap_cfg.asset_mrt_enabled) asset_tag_active = true;
    return true;
}

SmAssetLookupTag VkReplayEngine::smas02_result_to_tag(const smrast::asset::Smas02LookupResult& r) {
    SmAssetLookupTag t{};
    if (!r.found) return t;
    t.hit = true;
    t.cand_count = r.cand_count;
    t.unique_asset_id = r.unique_asset_id; // 0 when cand_count > 1!
    t.canonical_group_id = r.canonical_group_id;
    t.canonical_group_hash = r.canonical_group_hash;
    t.asset_evidence = static_cast<uint8_t>(r.asset_evidence);
    t.group_evidence = static_cast<uint8_t>(r.group_evidence);
    if (r.cand_count > 1u || r.asset_evidence == smrast::common::EvidenceClass::Ambiguous) {
        stat_asset_ambiguous++;
    }
    return t;
}

SmAssetLookupTag VkReplayEngine::lookup_tex_tag_o1(uint64_t h) {
    if (smas02_index.is_open()) {
        return smas02_result_to_tag(smas02_index.lookup(h, SmAssetFingerprintKind::TexMipV2));
    }
    const uint32_t aid = asset_index.lookup_tex(h);
    SmAssetLookupTag t{};
    if (aid != 0u) {
        t.hit = true;
        t.cand_count = 1u;
        t.unique_asset_id = aid;
        t.asset_evidence = static_cast<uint8_t>(smrast::common::EvidenceClass::UniqueFingerprintInSnapshot);
        if (const SmAssetEntry* ae = asset_index.get(aid)) {
            t.canonical_group_hash = ae->group_hash;
            if (ae->group_hash != 0ull) t.group_evidence = t.asset_evidence;
        }
    }
    return t;
}

SmAssetLookupTag VkReplayEngine::lookup_ib_tag_o1(uint64_t h) {
    if (smas02_index.is_open()) {
        auto r = smas02_index.lookup(h, SmAssetFingerprintKind::NativeGpuIb);
        if (!r.found) r = smas02_index.lookup(h, SmAssetFingerprintKind::CanonicalGlbIb);
        if (!r.found) r = smas02_index.lookup(h, SmAssetFingerprintKind::RawBufV1);
        return smas02_result_to_tag(r);
    }
    const uint32_t aid = asset_index.lookup_ib(h);
    SmAssetLookupTag t{};
    if (aid != 0u) {
        t.hit = true;
        t.cand_count = 1u;
        t.unique_asset_id = aid;
        t.asset_evidence = static_cast<uint8_t>(smrast::common::EvidenceClass::UniqueFingerprintInSnapshot);
        if (const SmAssetEntry* ae = asset_index.get(aid)) {
            t.canonical_group_hash = ae->group_hash;
            if (ae->group_hash != 0ull) t.group_evidence = t.asset_evidence;
        }
    }
    return t;
}

uint32_t VkReplayEngine::lookup_tex_asset_o1(uint64_t h) {
    return lookup_tex_tag_o1(h).unique_asset_id;
}

uint32_t VkReplayEngine::lookup_ib_asset_o1(uint64_t h) {
    return lookup_ib_tag_o1(h).unique_asset_id;
}

const uint8_t* VkReplayEngine::get_buf_cpu_bytes(uint64_t bid, size_t& out_avail) const {
    auto bit = buf_bind_mem.find(bid);
    if (bit != buf_bind_mem.end()) {
        auto sit = mem_shadows.find(bit->second.mem_id);
        if (sit != mem_shadows.end() && bit->second.off < sit->second.size()) {
            out_avail = sit->second.size() - (size_t)bit->second.off;
            return sit->second.data() + bit->second.off;
        }
    }
    auto csit = buf_cpu_shadows.find(bid);
    if (csit != buf_cpu_shadows.end() && !csit->second.empty()) {
        out_avail = csit->second.size();
        return csit->second.data();
    }
    out_avail = 0;
    return nullptr;
}

bool VkReplayEngine::is_degenerate_mip_bytes(const uint8_t* src, size_t src_bytes, uint32_t mw, uint32_t mh, uint32_t bw, uint32_t bh, uint32_t bbytes, uint32_t row_pitch_bytes) {
    if (!src || mw == 0u || mh == 0u || bw == 0u || bh == 0u || bbytes == 0u) return true;
    const uint32_t bx = (mw + bw - 1u) / bw;
    const uint32_t by = (mh + bh - 1u) / bh;
    const size_t tight_row = static_cast<size_t>(bx) * bbytes;
    const size_t pitch = (row_pitch_bytes >= tight_row) ? static_cast<size_t>(row_pitch_bytes) : tight_row;
    if (by == 0u || static_cast<size_t>(by - 1u) * pitch + tight_row > src_bytes) return true;
    // Exact constant-block check: early-exits on the very first differing block on any real texture (<5ns).
    // Prevents UE4/UE5 all-zero/solid-placeholder tail mips (e.g. 32x32) from overwriting real resident mips.
    const uint8_t* blk0 = src;
    for (uint32_t r = 0u; r < by; ++r) {
        const uint8_t* row = src + static_cast<size_t>(r) * pitch;
        for (uint32_t c = 0u; c < bx; ++c) {
            if (std::memcmp(row + static_cast<size_t>(c) * bbytes, blk0, bbytes) != 0) return false;
        }
    }
    return true;
}

bool VkReplayEngine::should_replace_content_hash(uint32_t old_dim, uint8_t old_degen, uint32_t new_dim, uint8_t new_degen) {
    if (old_dim == 0u) return true;
    if (old_degen && !new_degen) return true;
    if (!old_degen && new_degen) return false;
    // Streaming-invariant stable mip selection: prefer smallest non-degenerate resident mip >= 64x64
    // (avoids UE4/UE5 shared/placeholder 32x32 tail mips while staying invariant across high-mip streaming).
    if (old_dim < 64u) return new_dim >= old_dim;
    return (new_dim >= 64u && new_dim <= old_dim);
}

void VkReplayEngine::tag_copy_buf_to_img_assets(uint64_t src_buf_id, uint64_t dst_img_id, uint32_t reg_cnt, const VkBufferImageCopy* regs) {
    if (!asset_tag_active || !regs || reg_cnt == 0u) return;
    auto imit = img_metas.find(dst_img_id);
    if (imit == img_metas.end()) return;
    mark_img_write_ops(dst_img_id, imit->second, (1u << 0u));
    uint32_t bw = 0u, bh = 0u, bbytes = 0u;
    if (!sm_asset_vk_format_block_info((uint32_t)imit->second.fmt, bw, bh, bbytes)) {
        imit->second.last_fail_reason = 1u;
        return;
    }
    size_t avail = 0;
    const uint8_t* base = get_buf_cpu_bytes(src_buf_id, avail);
    if (!base || avail == 0) {
        imit->second.last_fail_reason = 2u;
        return;
    }
    for (uint32_t i = 0; i < reg_cnt; ++i) {
        const auto& r = regs[i];
        if (r.bufferOffset >= avail) { imit->second.last_fail_reason = 3u; continue; }
        const uint32_t mw = r.imageExtent.width ? r.imageExtent.width : std::max(1u, imit->second.w >> r.imageSubresource.mipLevel);
        const uint32_t mh = r.imageExtent.height ? r.imageExtent.height : std::max(1u, imit->second.h >> r.imageSubresource.mipLevel);
        const uint32_t row_pitch = r.bufferRowLength ? (((r.bufferRowLength + bw - 1u) / bw) * bbytes) : 0u;
        const uint64_t h = sm_asset_hash_tex_mip(base + r.bufferOffset, avail - (size_t)r.bufferOffset,
                                                 mw, mh, bw, bh, bbytes, row_pitch);
        if (h == 0ull) { imit->second.last_fail_reason = 4u; continue; }
        stat_asset_tex_hashed++;
        const uint8_t degen = is_degenerate_mip_bytes(base + r.bufferOffset, avail - (size_t)r.bufferOffset,
                                                      mw, mh, bw, bh, bbytes, row_pitch) ? 1u : 0u;
        const uint32_t dim = std::min(mw, mh);
        uint32_t& old_dim = img_content_hash_dim[dst_img_id];
        uint8_t& old_degen = img_content_hash_degen[dst_img_id];
        if (should_replace_content_hash(old_dim, old_degen, dim, degen)) {
            img_content_hash[dst_img_id] = h;
            cow_sync_img_hash(dst_img_id, h);
            old_dim = dim;
            old_degen = degen;
        }
        const SmAssetLookupTag tag = lookup_tex_tag_o1(h);
        const uint32_t aid = tag.unique_asset_id;
        if (tag.hit) {
            auto& cur_tag = img_asset_tag[dst_img_id];
            if (!cur_tag.hit || (cur_tag.unique_asset_id == 0u && tag.unique_asset_id != 0u)) {
                cur_tag = tag;
                cow_sync_img_tag(dst_img_id, tag);
            }
            if (aid != 0u && img_asset_id[dst_img_id] == 0u) {
                img_asset_id[dst_img_id] = aid;
                cow_sync_img_asset_id(dst_img_id, aid);
            }
            stat_asset_tex_hits++;
        }
        if (!tap_cfg.dump_asset_catalog_path.empty() && asset_upload_log.size() < 200000u) {
            asset_upload_log.push_back({h, dst_img_id, (uint32_t)imit->second.fmt, mw, mh, aid, false});
        }
    }
}

VkReplayEngine::IbSliceTag VkReplayEngine::resolve_ib_slice_asset(uint64_t ib_id, uint64_t ib_off, uint32_t first_idx, uint32_t cnt, uint32_t idx_type) {
    if (!asset_tag_active || ib_id == 0ull || cnt < 3u) return {};
    const uint32_t tbit = (idx_type == 1u) ? 1u : 0u;
    const size_t elem_sz = tbit ? 4u : 2u;
    const uint64_t byte_off = ib_off + (uint64_t)first_idx * (uint64_t)elem_sz;
    const IbSliceKey k{ib_id, byte_off, cnt, tbit, get_buf_content_ver(ib_id)};
    auto it = ib_slice_cache.find(k);
    if (it != ib_slice_cache.end()) return it->second;
    IbSliceTag tag{};
    size_t avail = 0;
    const uint8_t* base = get_buf_cpu_bytes(ib_id, avail);
    const size_t need = (size_t)cnt * elem_sz;
    if (!base || byte_off >= avail || need > avail - (size_t)byte_off) {
        return tag; // DEVICE_LOCAL Mega-IB: resolved once via batched GPU head+tail readback in tap_finish_frame
    }
    tag.hash = tbit
        ? sm_asset_hash_ib_slice_u32(reinterpret_cast<const uint32_t*>(base + byte_off), cnt)
        : sm_asset_hash_ib_slice_u16(reinterpret_cast<const uint16_t*>(base + byte_off), cnt);
    if (tag.hash != 0ull) {
        stat_asset_ib_hashed++;
        // Skip trivial quad/box primitives (<16 triangles, e.g. 6-idx fullscreen/Nanite quads colliding with /Engine/BasicShapes/Plane)
        if (cnt >= 48u) {
            tag.lookup = lookup_ib_tag_o1(tag.hash);
            tag.asset_id = tag.lookup.unique_asset_id;
            if (tag.lookup.hit) stat_asset_ib_hits++;
        }
        if (!tap_cfg.dump_asset_catalog_path.empty() && asset_upload_log.size() < 200000u) {
            asset_upload_log.push_back({tag.hash, ib_id, tbit, cnt, first_idx, tag.asset_id, true});
        }
    }
    ib_slice_cache[k] = tag;
    ib_slice_cached_bufs.insert(ib_id);
    return tag;
}

void VkReplayEngine::invalidate_ib_slice_cache_range(uint64_t dst_buf_id, uint64_t dst_off, uint64_t sz) {
    if (ib_slice_cached_bufs.count(dst_buf_id) == 0u || sz == 0ull) return;
    const uint64_t dst_end = dst_off + sz;
    bool any_left = false;
    for (auto it = ib_slice_cache.begin(); it != ib_slice_cache.end(); ) {
        if (it->first.ib_id == dst_buf_id) {
            const uint64_t s_beg = it->first.byte_off;
            const uint64_t s_end = s_beg + (uint64_t)it->first.idx_cnt * (it->first.idx_type ? 4ull : 2ull);
            if (s_beg < dst_end && dst_off < s_end) {
                it = ib_slice_cache.erase(it);
                continue;
            }
            any_left = true;
        }
        ++it;
    }
    if (!any_left) ib_slice_cached_bufs.erase(dst_buf_id);
}

void VkReplayEngine::dump_asset_catalog_if_needed() const {
    if (!asset_tag_active) return;
    printf("[smrast_replay --asset-index] O(1) Tagging summary: tex_hashed=%llu (hits=%llu, tagged_imgs=%zu), ib_hashed=%llu (hits=%llu)\n",
           (unsigned long long)stat_asset_tex_hashed, (unsigned long long)stat_asset_tex_hits,
           img_asset_id.size(), (unsigned long long)stat_asset_ib_hashed, (unsigned long long)stat_asset_ib_hits);
    if (tap_cfg.dump_asset_catalog_path.empty()) return;
    FILE* f = fopen(tap_cfg.dump_asset_catalog_path.c_str(), "w");
    if (!f) return;
    fprintf(f, "{\"tex_hashed\":%llu,\"tex_hits\":%llu,\"ib_hashed\":%llu,\"ib_hits\":%llu,\"uploads\":[\n",
            (unsigned long long)stat_asset_tex_hashed, (unsigned long long)stat_asset_tex_hits,
            (unsigned long long)stat_asset_ib_hashed, (unsigned long long)stat_asset_ib_hits);
    for (size_t i = 0; i < asset_upload_log.size(); ++i) {
        const auto& r = asset_upload_log[i];
        const SmAssetEntry* ae = r.asset_id ? asset_index.get(r.asset_id) : nullptr;
        fprintf(f, "  {\"kind\":\"%s\",\"hash\":\"%016llx\",\"obj\":\"%016llx\",\"fmt\":%u,\"w\":%u,\"h\":%u,\"asset_id\":%u,\"path\":\"%s\",\"group\":\"%s\"}%s\n",
                r.is_ib ? "ib" : "tex", (unsigned long long)r.hash, (unsigned long long)r.obj_id,
                r.fmt, r.w, r.h, r.asset_id,
                ae ? ae->path.c_str() : "", ae ? ae->group.c_str() : "",
                (i + 1 < asset_upload_log.size()) ? "," : "");
    }
    fprintf(f, "]}\n");
    fclose(f);
}

bool VkReplayEngine::init(const std::string& icd_path, uint32_t gpu_index, const std::string& calllog_dir) {
    if (!init_device(icd_path, gpu_index, calllog_dir)) return false;
    uint64_t eff_cli_mem_mb = requested_mem_budget_mb;
    if (eff_cli_mem_mb == 0ull) {
        if (const char* env_mb = getenv("SMRAST_MEM_BUDGET_MB"); env_mb && *env_mb) {
            eff_cli_mem_mb = strtoull(env_mb, nullptr, 10);
        }
    }
    resource_plan = sm_compute_replay_resource_plan(
        caps, host_quota.effective_cpus, host_quota.effective_ram_bytes,
        requested_workers, eff_cli_mem_mb, num_hw_queues);
    prefer_host_cached_rb = resource_plan.prefer_host_cached_rb;
    if (const char* e = getenv("SMRAST_NO_HOST_CACHED_RB"); e && *e && atoi(e) != 0) {
        prefer_host_cached_rb = false;
    }
    if (const char* e = getenv("SMRAST_MAX_COALESCE_CBS"); e && *e) {
        const int v = atoi(e);
        if (v >= 1 && v <= 4096) resource_plan.max_coalesce_cbs = static_cast<uint32_t>(v);
    }
    active_tap_rb_slots = std::clamp<uint32_t>(resource_plan.rb_slots, 2u, kTapRbSlots);
    active_tap_staging_slots = std::clamp<uint32_t>(resource_plan.staging_slots, 2u, kTapStagingSlots);
    tap_writer.start(static_cast<size_t>(resource_plan.writer_budget_bytes), resource_plan.workers);
    printf("[smrast_replay] ResourcePlan: workers=%u prefetch=%u gop_prefetch=%u arena_max=%u mem_budget=%lluMiB writer=%lluMiB rb_slots=%u staging_slots=%u taint=%uMiB dev_scratch=%d(%s,cap=%lluMiB) double_asset_rt=%d ded_rb_q=%d max_cbs=%u cached_rb=%d est_pcie=%.1fGB/s policy=[%s]\n",
           resource_plan.workers, resource_plan.prefetch_workers, resource_plan.gop_prefetch_workers,
           resource_plan.arena_max,
           static_cast<unsigned long long>(resource_plan.mem_budget_bytes >> 20),
           static_cast<unsigned long long>(resource_plan.writer_budget_bytes >> 20),
           active_tap_rb_slots, active_tap_staging_slots,
           resource_plan.taint_budget_mb,
           resource_plan.allow_dev_scratch ? 1 : 0,
           resource_plan.dev_scratch_reason.c_str(),
           static_cast<unsigned long long>(resource_plan.dev_scratch_cap_bytes >> 20),
           resource_plan.allow_double_asset_rt ? 1 : 0,
           resource_plan.use_dedicated_rb_queue ? 1 : 0,
           resource_plan.max_coalesce_cbs,
           prefer_host_cached_rb ? 1 : 0,
           resource_plan.est_pcie_gbps,
           resource_plan.policy_notes.c_str());
    fflush(stdout);
    if (CreateSemaphore) {
        VkSemaphoreTypeCreateInfo stci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr, VK_SEMAPHORE_TYPE_TIMELINE, 0};
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &stci, 0};
        if (CreateSemaphore(dev, &sci, nullptr, &upload_sem) != VK_SUCCESS) upload_sem = VK_NULL_HANDLE;
        if (CreateSemaphore(dev, &sci, nullptr, &tap_rb_sem) != VK_SUCCESS) tap_rb_sem = VK_NULL_HANDLE;
        for (int l = 0; l < 3; ++l) {
            if (CreateSemaphore(dev, &sci, nullptr, &lane_done_sem[l]) != VK_SUCCESS) lane_done_sem[l] = VK_NULL_HANDLE;
        }
    }
    if (CreateFence) {
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        for (size_t s = 0; s < NUM_SLOTS; ++s) {
            CreateFence(dev, &fci, nullptr, &mq_present_fences[s]);
        }
    }
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, qf_idx};
    if (CreateCommandPool(dev, &cpci, nullptr, &cp) != VK_SUCCESS) return false;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
    if (AllocateCommandBuffers(dev, &cbai, &aux_cb) != VK_SUCCESS) return false;
    {
        const bool no_ts = (getenv("SMRAST_NO_GPU_TIMESTAMPS") != nullptr && atoi(getenv("SMRAST_NO_GPU_TIMESTAMPS")) != 0);
        const bool sw_ts = (getenv("SMRAST_GPU_TIMESTAMPS_SW") != nullptr && atoi(getenv("SMRAST_GPU_TIMESTAMPS_SW")) != 0);
        gpu_ts_enabled = (!no_ts && (!caps.is_sw_icd || sw_ts) &&
                          timestamp_period_ns > 0.0f && timestamp_valid_bits > 0u &&
                          CreateQueryPool && CmdResetQueryPool && CmdWriteTimestamp && GetQueryPoolResults);
    }

    // Initialize 3-slot pipelined command pools + fences (gracefully fall back to sync_mode if missing)
    if (!sync_mode && ResetCommandPool && CreateFence && WaitForFences && ResetFences) {
        bool slots_ok = true;
        for (size_t s = 0; s < NUM_SLOTS; ++s) {
            VkCommandPoolCreateInfo spci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, qf_idx};
            VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
            if (CreateCommandPool(dev, &spci, nullptr, &slots[s].cp) != VK_SUCCESS ||
                CreateFence(dev, &fci, nullptr, &slots[s].fence) != VK_SUCCESS) {
                slots_ok = false;
                break;
            }
        }
        if (!slots_ok) sync_mode = true;
    } else {
        sync_mode = true;
    }
    printf("[smrast_replay] Execution mode: %s (slots=%zu, hw_queues=%u, inline-upd, sync2=%d)\n",
           sync_mode ? "SYNC (--sync)" : "PIPELINED (zero-stall)",
           sync_mode ? 0 : NUM_SLOTS, num_hw_queues, (int)(QueueSubmit2 != nullptr));
    fflush(stdout);

    if (!add_desc_pool(false)) return false;
    init_dummies();
    return true;
}

void VkReplayEngine::destroy_aliases() {
    for (auto& kv : mem_alias_bufs) {
        ssbo_capable_bufs.erase(kv.second);
        if (kv.second && DestroyBuffer) DestroyBuffer(dev, kv.second, nullptr);
    }
    mem_alias_bufs.clear();
    mem_alias_sizes.clear();
    mem_alias_failed.clear();
}

void VkReplayEngine::init_pcache(const std::string& path) {
    if (!CreatePipelineCache) return;
    pcache_path = path;
    pcache_state_ = {};
    const size_t max_bytes = (size_t)sm_config().pcache_max_mb * 1024ull * 1024ull;
    std::vector<uint8_t> init_data;
    struct stat st{};
    bool oversized = false;
    bool loaded = false;
    if (!path.empty()) {
        loaded = smrast::common::read_file_bounded(path, max_bytes, init_data, &st, &oversized);
        if (oversized) {
            fprintf(stderr, "[smrast_replay] WARN: pcache '%s' exceeds %zu MiB cap; starting fresh in-memory cache\n",
                    path.c_str(), max_bytes >> 20);
        }
    }
    VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0,
        init_data.size(), init_data.empty() ? nullptr : init_data.data()};
    if (CreatePipelineCache(dev, &pcci, nullptr, &pcache) != VK_SUCCESS) {
        pcci.initialDataSize = 0;
        pcci.pInitialData = nullptr;
        if (CreatePipelineCache(dev, &pcci, nullptr, &pcache) != VK_SUCCESS) pcache = VK_NULL_HANDLE;
    } else if (loaded) {
        pcache_state_.record_stat(st);
        pcache_state_.last_fp = smrast::common::fingerprint_blob(init_data.data(), init_data.size());
    }
}

void VkReplayEngine::save_pcache() {
    if (!pcache || pcache_path.empty() || !GetPipelineCacheData) return;
    std::lock_guard<std::mutex> lk(pcache_save_mtx_);
    const size_t max_bytes = (size_t)sm_config().pcache_max_mb * 1024ull * 1024ull;
    auto load_cur = [&](std::vector<uint8_t>& out, bool& oversized) -> bool {
        size_t sz = 0;
        if (GetPipelineCacheData(dev, pcache, &sz, nullptr) != VK_SUCCESS || sz == 0) return false;
        if (sz > max_bytes) { oversized = true; return false; }
        out.resize(sz);
        if (GetPipelineCacheData(dev, pcache, &sz, out.data()) != VK_SUCCESS || sz == 0) return false;
        out.resize(sz);
        return true;
    };
    auto merge_disk = [&](const uint8_t* data, size_t len) -> bool {
        if (!MergePipelineCaches || !CreatePipelineCache || !DestroyPipelineCache) return false;
        VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0, len, data};
        VkPipelineCache disk_cache = VK_NULL_HANDLE;
        if (CreatePipelineCache(dev, &pcci, nullptr, &disk_cache) != VK_SUCCESS || !disk_cache) return false;
        VkResult mr = MergePipelineCaches(dev, pcache, 1u, &disk_cache);
        DestroyPipelineCache(dev, disk_cache, nullptr);
        return mr == VK_SUCCESS;
    };
    const auto res = smrast::common::save_pcache_atomic_merged(
        pcache_path, max_bytes, pcache_state_, load_cur, merge_disk, /*do_fsync=*/true);
    if (res.oversized) {
        fprintf(stderr, "[smrast_replay] WARN: pcache '%s' exceeded %zu MiB cap; keeping prior file untouched\n",
                pcache_path.c_str(), max_bytes >> 20);
    }
}

namespace {

std::string strip_trailing_slashes(std::string s) {
    while (s.size() > 1u && s.back() == '/') s.pop_back();
    return s;
}

std::string dir_parent(const std::string& path) {
    std::string p = strip_trailing_slashes(path);
    const size_t sl = p.find_last_of('/');
    if (sl == std::string::npos) return ".";
    if (sl == 0u) return "/";
    return p.substr(0u, sl);
}

bool is_existing_dir(const std::string& p) {
    if (p.empty()) return false;
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool is_nonempty_dir(const std::string& p) {
    if (!is_existing_dir(p)) return false;
    DIR* d = opendir(p.c_str());
    if (!d) return false;
    bool has_entry = false;
    while (auto* e = readdir(d)) {
        if (strcmp(e->d_name, ".") != 0 && strcmp(e->d_name, "..") != 0) {
            has_entry = true;
            break;
        }
    }
    closedir(d);
    return has_entry;
}

std::string canonicalize_dir_if_possible(const std::string& p) {
    char real_buf[PATH_MAX]{};
    if (realpath(p.c_str(), real_buf) != nullptr) return std::string(real_buf);
    return p;
}

} // namespace

bool is_mid_session_snapshot_header(const SnapshotHeader& hdr) noexcept {
    return hdr.trace_digest_sha256 == kMidSessionTraceDigest;
}

std::string resolve_clip_pool_dir(const std::string& trace_dir) {
    const std::string clean_dir = strip_trailing_slashes(trace_dir);
    const std::string local_pool = clean_dir + "/pool";
    if (is_nonempty_dir(local_pool)) return local_pool;
    const std::string parent_pool = clean_dir + "/../pool";
    if (is_existing_dir(parent_pool)) return canonicalize_dir_if_possible(parent_pool);
    return local_pool;
}

std::string resolve_snapshot_pool_dir(const std::string& primary_pool_dir, const std::string& snap_path) {
    if (is_nonempty_dir(primary_pool_dir)) return strip_trailing_slashes(primary_pool_dir);
    if (!snap_path.empty()) {
        const std::string snap_dir = dir_parent(snap_path);
        const std::string snap_local = snap_dir + "/pool";
        if (is_nonempty_dir(snap_local)) return snap_local;
        const std::string snap_parent = snap_dir + "/../pool";
        if (is_existing_dir(snap_parent)) return canonicalize_dir_if_possible(snap_parent);
        if (is_existing_dir(snap_local)) return snap_local;
    }
    if (!primary_pool_dir.empty()) {
        const std::string primary_clean = strip_trailing_slashes(primary_pool_dir);
        const std::string fallback_parent = dir_parent(dir_parent(primary_clean)) + "/pool";
        if (is_existing_dir(fallback_parent)) return canonicalize_dir_if_possible(fallback_parent);
    }
    return primary_pool_dir;
}

} // namespace smrast::replay
