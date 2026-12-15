// Part of libsmrast_replay (engine_core)
#include "smrast/replay/replay_engine.h"

namespace smrast::replay {

bool VkReplayEngine::init_asset_index() {
    asset_index.clear();
    smas02_index.close();
    img_asset_id.clear();
    img_asset_tag.clear();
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
    imit->second.write_ops |= (1u << 0u);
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
            old_dim = dim;
            old_degen = degen;
        }
        const SmAssetLookupTag tag = lookup_tex_tag_o1(h);
        const uint32_t aid = tag.unique_asset_id;
        if (tag.hit) {
            auto& cur_tag = img_asset_tag[dst_img_id];
            if (!cur_tag.hit || (cur_tag.unique_asset_id == 0u && tag.unique_asset_id != 0u)) {
                cur_tag = tag;
            }
            if (aid != 0u && img_asset_id[dst_img_id] == 0u) img_asset_id[dst_img_id] = aid;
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
    tap_writer.start();
    if (!init_device(icd_path, gpu_index, calllog_dir)) return false;
    if (CreateSemaphore) {
        VkSemaphoreTypeCreateInfo stci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr, VK_SEMAPHORE_TYPE_TIMELINE, 0};
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &stci, 0};
        if (CreateSemaphore(dev, &sci, nullptr, &upload_sem) != VK_SUCCESS) upload_sem = VK_NULL_HANDLE;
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
        if (kv.second && DestroyBuffer) DestroyBuffer(dev, kv.second, nullptr);
    }
    mem_alias_bufs.clear();
    mem_alias_sizes.clear();
    mem_alias_failed.clear();
}

void VkReplayEngine::init_pcache(const std::string& path) {
    if (!CreatePipelineCache) return;
    pcache_path = path;
    std::vector<uint8_t> init_data;
    if (!path.empty()) {
        FILE* f = fopen(path.c_str(), "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            long sz = ftell(f);
            fseek(f, 0, SEEK_SET);
            if (sz > 0 && sz < 512l * 1024l * 1024l) {
                init_data.resize((size_t)sz);
                if (fread(init_data.data(), 1, (size_t)sz, f) != (size_t)sz) init_data.clear();
            }
            fclose(f);
        }
    }
    VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0,
        init_data.size(), init_data.empty() ? nullptr : init_data.data()};
    if (CreatePipelineCache(dev, &pcci, nullptr, &pcache) != VK_SUCCESS) pcache = VK_NULL_HANDLE;
}

void VkReplayEngine::save_pcache() {
    if (!pcache || pcache_path.empty() || !GetPipelineCacheData) return;
    size_t sz = 0;
    if (GetPipelineCacheData(dev, pcache, &sz, nullptr) == VK_SUCCESS && sz > 0 && sz < 512u * 1024u * 1024u) {
        std::vector<uint8_t> data(sz);
        if (GetPipelineCacheData(dev, pcache, &sz, data.data()) == VK_SUCCESS && sz > 0) {
            FILE* f = fopen(pcache_path.c_str(), "wb");
            if (f) { fwrite(data.data(), 1, sz, f); fclose(f); }
        }
    }
}

bool VkReplayEngine::has_gpu_work_inflight() const {
    if (sync_mode) return cb_used > 0;
    if (slots[cur_slot].cb_used > 0 || !pending_upds.empty() || !pending_copy_groups.empty() || !pending_qresets.empty()) return true;
    for (size_t s = 0; s < NUM_SLOTS; ++s) {
        if (slots[s].in_flight || mq_present_inflight[s]) return true;
    }
    if (coal_active) return true;
    if (seen_mq) {
        for (int l = 0; l < 4; ++l) if (!mq_inflight[l].empty()) return true;
    }
    return false;
}

bool VkReplayEngine::ensure_staging_ring() {
    if (staging_ring_ptr) return true;
    if (staging_ring_failed || !CreateBuffer || !AllocateMemory || !BindBufferMemory || !MapMemory || !CmdCopyBuffer) {
        staging_ring_failed = true;
        return false;
    }
    constexpr uint64_t kCap = 64ull * 1024ull * 1024ull;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, kCap,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    if (CreateBuffer(dev, &bci, nullptr, &staging_ring_buf) != VK_SUCCESS || !staging_ring_buf) {
        staging_ring_failed = true;
        return false;
    }
    VkMemoryRequirements mr{};
    GetBufferMemoryRequirements(dev, staging_ring_buf, &mr);
    uint32_t mti = find_mem_type_readback(mr.memoryTypeBits);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, mti};
    if (AllocateMemory(dev, &mai, nullptr, &staging_ring_mem) != VK_SUCCESS || !staging_ring_mem ||
        BindBufferMemory(dev, staging_ring_buf, staging_ring_mem, 0) != VK_SUCCESS) {
        if (staging_ring_buf) { DestroyBuffer(dev, staging_ring_buf, nullptr); staging_ring_buf = VK_NULL_HANDLE; }
        if (staging_ring_mem) { FreeMemory(dev, staging_ring_mem, nullptr); staging_ring_mem = VK_NULL_HANDLE; }
        staging_ring_failed = true;
        return false;
    }
    void* ptr = nullptr;
    if (MapMemory(dev, staging_ring_mem, 0, kCap, 0, &ptr) != VK_SUCCESS || !ptr) {
        DestroyBuffer(dev, staging_ring_buf, nullptr); staging_ring_buf = VK_NULL_HANDLE;
        FreeMemory(dev, staging_ring_mem, nullptr); staging_ring_mem = VK_NULL_HANDLE;
        staging_ring_failed = true;
        return false;
    }
    staging_ring_ptr = reinterpret_cast<uint8_t*>(ptr);
    staging_ring_cap = kCap;
    staging_head = 0;
    staging_tail = 0;
    return true;
}

void VkReplayEngine::reclaim_staging_ring() {
    if (staging_inflight.empty()) {
        if (can_reset_staging_ring(true, has_staging_in_batch, coal_active, coal_inline_had_staging)) {
            staging_head = 0; staging_tail = 0;
        }
        return;
    }
    if (GetSemaphoreCounterValue) {
        while (!staging_inflight.empty()) {
            const auto& fr = staging_inflight.front();
            VkSemaphore s = fr.sem ? fr.sem : upload_sem;
            if (!s) break;
            uint64_t done_val = 0;
            if (GetSemaphoreCounterValue(dev, s, &done_val) != VK_SUCCESS) break;
            if (fr.sem_val > done_val) break;
            staging_tail = fr.new_tail;
            staging_inflight.pop_front();
        }
        if (can_reset_staging_ring(staging_inflight.empty(), has_staging_in_batch, coal_active, coal_inline_had_staging)) {
            staging_head = 0;
            staging_tail = 0;
        }
    }
}

bool VkReplayEngine::alloc_staging_slice(size_t bytes, uint64_t& out_off) {
    if (bytes == 0 || !seen_mq || !upload_sem || !ensure_staging_ring()) return false;
    const uint64_t need = (static_cast<uint64_t>(bytes) + 15ull) & ~15ull;
    if (need > staging_ring_cap / 2ull) return false;
    reclaim_staging_ring();
    for (int iter = 0; iter < 64 && !device_lost; ++iter) {
        if (can_reset_staging_ring(staging_inflight.empty(), has_staging_in_batch, coal_active, coal_inline_had_staging)) {
            staging_head = 0;
            staging_tail = 0;
        }
        if (try_alloc_staging_ring_slice(staging_head, staging_tail, staging_ring_cap, bytes, out_off)) {
            return true;
        }
        if (has_staging_in_batch) {
            flush_mq_uploads();
            reclaim_staging_ring();
            continue;
        }
        if (coal_active && coal_inline_had_staging && !in_coal_recording) {
            flush_coalesced_mq();
            reclaim_staging_ring();
            continue;
        }
        if (!staging_inflight.empty()) {
            VkSemaphore wsem = staging_inflight.front().sem ? staging_inflight.front().sem : upload_sem;
            uint64_t wv = staging_inflight.front().sem_val;
            auto wt0 = std::chrono::steady_clock::now();
            if (WaitSemaphores && wsem) {
                VkSemaphoreWaitInfo swi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &wsem, &wv};
                VkResult wr = WaitSemaphores(dev, &swi, 10000000000ull); // 10s safety timeout
                if (wr != VK_SUCCESS) {
                    fprintf(stderr, "[replay] ERROR: alloc_staging_slice WaitSemaphores r=%d (wv=%llu)\n",
                            (int)wr, (unsigned long long)wv);
                    if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
                    return false;
                }
            } else {
                QueueWaitIdle(q_slots[3]);
            }
            prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
            staging_tail = staging_inflight.front().new_tail;
            staging_inflight.pop_front();
            reclaim_staging_ring();
            continue;
        }
        break;
    }
    return false;
}

void VkReplayEngine::ensure_lazy_retire_for_hazard() {
    if (!pending_lazy_retire || sync_mode || !seen_mq) return;
    pending_lazy_retire = false;
    // Compiled traces with Pass 5 (2-Bank Ping-Pong DS Renaming) emit safe_depth=2 ONLY when
    // Frame F uses Bank B and Frame F-1 uses Bank (1-B) with zero lifecycle/non-pingpong DS hazards.
    // In that case we retire F-2 (freeing Bank B) while letting F-1 execute concurrently on Bank (1-B)!
    size_t dist = std::min<size_t>(std::max<uint16_t>(1u, cur_frame_safe_depth), NUM_SLOTS);
    size_t target_slot = (cur_slot + NUM_SLOTS - dist) % NUM_SLOTS;
    if (mq_present_inflight[target_slot]) {
        stat_drain_frame++;
        retire_slot(target_slot);
    }
}

void VkReplayEngine::exec_destroys(DeferredDestroys& d) {
    // Destroy dependent objects (AS/Micromap/views/FBs) BEFORE backing buffers/images/memory!
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    if (DestroyAccelerationStructureKHR) for (auto h : d.asses) if (h) DestroyAccelerationStructureKHR(dev, h, nullptr);
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
    if (DestroyMicromapEXT) for (auto h : d.micromaps) if (h) DestroyMicromapEXT(dev, h, nullptr);
#endif
    if (DestroyFramebuffer) for (auto h : d.fbs) if (h) DestroyFramebuffer(dev, h, nullptr);
    if (DestroyImageView) for (auto h : d.iviews) if (h) DestroyImageView(dev, h, nullptr);
    if (DestroyBufferView) for (auto h : d.bviews) if (h) DestroyBufferView(dev, h, nullptr);
    if (DestroyBuffer) for (auto h : d.bufs) if (h) DestroyBuffer(dev, h, nullptr);
    if (DestroyImage) for (auto h : d.imgs) if (h) DestroyImage(dev, h, nullptr);
    if (DestroySampler) for (auto h : d.samps) if (h) DestroySampler(dev, h, nullptr);
    if (DestroyPipeline) for (auto h : d.pipes) if (h) DestroyPipeline(dev, h, nullptr);
    if (DestroyDescriptorSetLayout) for (auto h : d.dsls) if (h) DestroyDescriptorSetLayout(dev, h, nullptr);
    if (DestroyQueryPool) for (auto h : d.qpools) if (h) DestroyQueryPool(dev, h, nullptr);
    if (DestroySemaphore) for (auto h : d.sems) if (h) DestroySemaphore(dev, h, nullptr);
    for (const auto& mp : d.mems) {
        if (mp.first) {
            if (mp.second && UnmapMemory) UnmapMemory(dev, mp.first);
            if (FreeMemory) FreeMemory(dev, mp.first, nullptr);
        }
    }
    d.bufs.clear(); d.imgs.clear(); d.iviews.clear(); d.bviews.clear();
    d.samps.clear(); d.pipes.clear(); d.dsls.clear(); d.fbs.clear();
    d.qpools.clear(); d.sems.clear(); d.mems.clear();
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    d.asses.clear();
#endif
#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
    d.micromaps.clear();
#endif
}

void VkReplayEngine::reap_mq_slot(uint8_t lane) {
    if (!GetFenceStatus || !ResetFences || !ResetCommandPool) return;
    bool advanced = false;
    while (!mq_inflight[lane].empty()) {
        auto& front = mq_inflight[lane].front();
        if (GetFenceStatus(dev, front.fence) != VK_SUCCESS) break;
        if (lane < 3u && front.lane_seq > lane_completed_val[lane]) {
            lane_completed_val[lane] = front.lane_seq;
            advanced = true;
        }
        ResetFences(dev, 1, &front.fence);
        ResetCommandPool(dev, front.cp, 0);
        mq_free[lane].push_back(std::move(front));
        mq_inflight[lane].pop_front();
    }
    if (advanced) {
        hazard_tracker.retire_completed(lane_completed_val);
        ds_renamer.reap(retired_submit_seq, lane_completed_val);
        if (!has_gpu_work_inflight()) bound_non_uab_ds.clear();
    }
}

VkResult VkReplayEngine::submit_aux_cb_wait(VkQueue target_q) {
    if (device_lost) return VK_ERROR_DEVICE_LOST;
    if (!aux_fence && CreateFence) {
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        CreateFence(dev, &fci, nullptr, &aux_fence);
    }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &aux_cb;
    VkResult sr = QueueSubmit(target_q, 1u, &si, aux_fence);
    if (sr != VK_SUCCESS) {
        stat_submit_fail++;
        sync_faulted = true;
        if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
        return sr;
    }
    VkResult wr = VK_SUCCESS;
    if (aux_fence && WaitForFences && ResetFences) {
        wr = WaitForFences(dev, 1u, &aux_fence, VK_TRUE, 30000000000ull);
        if (wr == VK_SUCCESS) ResetFences(dev, 1u, &aux_fence);
    } else {
        wr = QueueWaitIdle(target_q);
    }
    if (wr != VK_SUCCESS) {
        stat_submit_fail++;
        sync_faulted = true;
        if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
    }
    return wr;
}

VkReplayEngine::MqExecSlot VkReplayEngine::acquire_mq_slot(uint8_t lane, size_t need_cbs) {
    reap_mq_slot(lane);
    MqExecSlot ms{};
    if (!mq_free[lane].empty()) {
        ms = std::move(mq_free[lane].back());
        mq_free[lane].pop_back();
    } else {
        VkCommandPoolCreateInfo spci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, qf_idx};
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        CreateCommandPool(dev, &spci, nullptr, &ms.cp);
        CreateFence(dev, &fci, nullptr, &ms.fence);
    }
    while (ms.cbs.size() < need_cbs) {
        VkCommandBuffer ncb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, ms.cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        if (AllocateCommandBuffers(dev, &cbai, &ncb) != VK_SUCCESS || !ncb) break;
        ms.cbs.push_back(ncb);
    }
    return ms;
}

VkResult VkReplayEngine::wait_resolved_mq_lanes() {
    stat_wait_mq_lanes++;
    if (device_lost) return VK_ERROR_DEVICE_LOST;
    if (coal_active) flush_coalesced_mq();
    auto wt0 = std::chrono::steady_clock::now();
    const uint64_t snap_upload_val = upload_sem_val;
    VkResult wr = VK_SUCCESS;
    if (WaitSemaphores) {
        VkSemaphore wsems[4];
        uint64_t wvals[4];
        const char* wtags[4] = {};
        static const char* kLaneTags[3] = {"lane0", "lane1", "lane2"};
        uint32_t wcnt = 0;
        if (upload_sem && upload_sem_val > 0) {
            wsems[wcnt] = upload_sem; wvals[wcnt] = upload_sem_val; wtags[wcnt] = "upload"; wcnt++;
        }
        for (int l = 0; l < 3; ++l) {
            const uint64_t rv = lane_resolved_val(static_cast<uint8_t>(l));
            if (lane_done_sem[l] && rv > 0) {
                wsems[wcnt] = lane_done_sem[l]; wvals[wcnt] = rv; wtags[wcnt] = kLaneTags[l]; wcnt++;
            }
        }
        if (wcnt > 0) {
            VkSemaphoreWaitInfo swi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, wcnt, wsems, wvals};
            wr = WaitSemaphores(dev, &swi, 30000000000ull);
            if (wr != VK_SUCCESS) {
                stat_submit_fail++;
                sync_faulted = true;
                fprintf(stderr, "[replay] ERROR: wait_resolved_mq_lanes WaitSemaphores r=%d (unresolved_dag=%zu pending_reord=%zu)",
                        (int)wr, dag_tracker.unresolved_count(), mq_reorderer.pending_count());
                for (uint32_t i = 0; i < wcnt; ++i) {
                    uint64_t cur = 0;
                    VkResult gr = GetSemaphoreCounterValue ? GetSemaphoreCounterValue(dev, wsems[i], &cur) : VK_ERROR_FEATURE_NOT_PRESENT;
                    fprintf(stderr, " %s=%llu/%llu(gr=%d)", wtags[i], (unsigned long long)cur, (unsigned long long)wvals[i], (int)gr);
                }
                fprintf(stderr, "\n");
                if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
            }
        }
    } else {
        wr = QueueWaitIdle(q_slots[3]);
        if (wr == VK_SUCCESS && q_slots[0] != q_slots[3]) wr = QueueWaitIdle(q_slots[0]);
        if (wr != VK_SUCCESS) {
            stat_submit_fail++;
            sync_faulted = true;
            if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
        }
    }
    if (wr == VK_SUCCESS && snap_upload_val > upload_completed_val) upload_completed_val = snap_upload_val;
    prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
    for (uint8_t l = 0; l < 4u; ++l) reap_mq_slot(l);
    return wr;
}

void VkReplayEngine::flush_mq_uploads() {
    if (pending_upds.empty() && pending_copy_groups.empty() && pending_qresets.empty()) return;
    if (coal_active) flush_coalesced_mq();
    if (device_lost) {
        pending_upds.clear(); pending_upd_bytes.clear();
        pending_copy_groups.clear(); pending_qresets.clear();
        pending_upload_spans.clear();
        has_staging_in_batch = false; pending_war_lane_mask = 0u;
        return;
    }
    static bool war_sync = (getenv("SMRAST_MQ_WAR_SYNC") == nullptr || atoi(getenv("SMRAST_MQ_WAR_SYNC")) != 0);
    const bool had_staging = has_staging_in_batch;
    const uint64_t batch_staging_end = staging_head;
    has_staging_in_batch = false;
    pending_war_lane_mask = 0u;
    std::vector<smrast::sync::IntervalHazardTracker::MemSpan> batch_spans;
    batch_spans.swap(pending_upload_spans);

    MqExecSlot ms = acquire_mq_slot(3u, 1u);
    if (ms.cbs.empty()) return;
    VkCommandBuffer cb = ms.cbs[0];
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    BeginCommandBuffer(cb, &bi);
    emit_pending_preamble(cb);
    EndCommandBuffer(cb);
    const uint64_t cand_val = upload_sem_val + 1ull;
    uint64_t cand_waited[3] = {last_lane_waited_by_upload[0], last_lane_waited_by_upload[1], last_lane_waited_by_upload[2]};
    auto st0 = std::chrono::steady_clock::now();
    VkResult sr = VK_SUCCESS;
    if (QueueSubmit2 && upload_sem) {
        VkSemaphoreSubmitInfo w_infos[3];
        uint32_t wcnt = 0;
        if (war_sync) {
            uint64_t war_req[3] = {0, 0, 0};
            hazard_tracker.query_war(batch_spans, war_req);
            for (int l = 0; l < 3; ++l) {
                const uint64_t rv = std::min(lane_resolved_val(static_cast<uint8_t>(l)), war_req[l]);
                if (lane_done_sem[l] && rv > cand_waited[l]) {
                    w_infos[wcnt++] = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                        lane_done_sem[l], rv, VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0};
                    cand_waited[l] = rv;
                }
            }
        }
        VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cb, 0};
        VkSemaphoreSubmitInfo sigi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, upload_sem, cand_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
        VkSubmitInfo2 si2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, wcnt, wcnt ? w_infos : nullptr, 1, &cbsi, 1, &sigi};
        sr = QueueSubmit2(q_slots[3], 1, &si2, ms.fence);
    } else {
        VkSemaphore w_sems[3]; uint64_t w_vals[3]; VkPipelineStageFlags w_stages[3];
        uint32_t wcnt = 0;
        if (war_sync) {
            uint64_t war_req[3] = {0, 0, 0};
            hazard_tracker.query_war(batch_spans, war_req);
            for (int l = 0; l < 3; ++l) {
                const uint64_t rv = std::min(lane_resolved_val(static_cast<uint8_t>(l)), war_req[l]);
                if (lane_done_sem[l] && rv > cand_waited[l]) {
                    w_sems[wcnt] = lane_done_sem[l];
                    w_vals[wcnt] = rv;
                    w_stages[wcnt] = VK_PIPELINE_STAGE_TRANSFER_BIT;
                    wcnt++;
                    cand_waited[l] = rv;
                }
            }
        }
        VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, nullptr,
            wcnt, wcnt ? w_vals : nullptr,
            upload_sem ? 1u : 0u, upload_sem ? &cand_val : nullptr};
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, (upload_sem || wcnt) ? (void*)&tsi : nullptr,
            wcnt, wcnt ? w_sems : nullptr, wcnt ? w_stages : nullptr,
            1, &cb, upload_sem ? 1u : 0u, upload_sem ? &upload_sem : nullptr};
        sr = QueueSubmit(q_slots[3], 1, &si, ms.fence);
    }
    prof_submit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st0).count();
    if (sr == VK_SUCCESS) {
        upload_sem_val = cand_val;
        for (int l = 0; l < 3; ++l) last_lane_waited_by_upload[l] = cand_waited[l];
        stat_batches_submitted++;
        if (had_staging) {
            staging_inflight.push_back({upload_sem, cand_val, batch_staging_end});
        }
        mq_inflight[3].push_back(std::move(ms));
    } else {
        stat_submit_fail++;
        sync_faulted = true;
        fprintf(stderr, "[replay] ERROR: flush_mq_uploads QueueSubmit failed r=%d\n", (int)sr);
        if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
        if (ms.cp && ResetCommandPool) ResetCommandPool(dev, ms.cp, 0);
        mq_free[3].push_back(std::move(ms));
    }
}

void VkReplayEngine::retire_slot(size_t s) {
    FrameSlot& sl = slots[s];
    bool proven_complete = true;
    bool waited_mq_lanes = false;
    if (mq_present_inflight[s] && !device_lost && mq_present_fences[s]) {
        if (mq_reorderer.pending_count() > 0u || dag_tracker.unresolved_count() > 0u || !pending_v2_commits.empty()) {
            // Bounded non-blocking poll when cross-frame future producers are still pending
            if (GetFenceStatus && GetFenceStatus(dev, mq_present_fences[s]) == VK_SUCCESS) {
                ResetFences(dev, 1, &mq_present_fences[s]);
                mq_present_inflight[s] = false;
            } else {
                proven_complete = false;
            }
            for (uint8_t l = 0; l < 4u; ++l) reap_mq_slot(l);
        } else {
            if (coal_active) flush_coalesced_mq();
            auto wt0 = std::chrono::steady_clock::now();
            VkResult wr = WaitForFences(dev, 1, &mq_present_fences[s], VK_TRUE, 30000000000ull);
            prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
            if (wr != VK_SUCCESS) {
                stat_submit_fail++;
                sync_faulted = true;
                proven_complete = false;
                fprintf(stderr, "[replay] ERROR: retire_slot(%zu) mq_present WaitForFences r=%d "
                        "(cur_slot=%zu safe_depth=%u v2_pend=%zu reord=%zu dag_unres=%zu "
                        "inflight=[%zu,%zu,%zu,%zu] coal=%d copy_grps=%zu destroys=%d)\n",
                        s, (int)wr, cur_slot, (unsigned)cur_frame_safe_depth,
                        pending_v2_commits.size(), mq_reorderer.pending_count(), dag_tracker.unresolved_count(),
                        mq_inflight[0].size(), mq_inflight[1].size(), mq_inflight[2].size(), mq_inflight[3].size(),
                        (int)coal_active, pending_copy_groups.size(), (int)!sl.destroys.empty());
                if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
            } else {
                ResetFences(dev, 1, &mq_present_fences[s]);
                mq_present_inflight[s] = false;
                // Wait only on slot `s`'s own recorded async-lane watermarks (plus slot `s`'s upload
                // watermark when executing deferred destroys), never draining newer in-flight frames.
                for (uint8_t l = 1u; l < 3u && !device_lost; ++l) {
                    const uint64_t req = mq_present_lane_val[s][l];
                    if (req <= lane_completed_val[l]) continue;
                    if (lane_done_sem[l] && WaitSemaphores && req <= lane_resolved_val(l)) {
                        auto wt1 = std::chrono::steady_clock::now();
                        VkResult lwr = wait_timeline_sem_bounded(WaitSemaphores, dev, lane_done_sem[l], req,
                                                                 sync_faulted, device_lost, stat_submit_fail,
                                                                 "retire_slot async lane");
                        prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt1).count();
                        if (lwr == VK_SUCCESS && req > lane_completed_val[l]) lane_completed_val[l] = req;
                        else if (lwr != VK_SUCCESS) proven_complete = false;
                    } else {
                        proven_complete = false;
                    }
                }
                if (!sl.destroys.empty() && !device_lost) {
                    const uint64_t ureq = mq_present_upload_val[s];
                    if (ureq > upload_completed_val) {
                        if (upload_sem && WaitSemaphores) {
                            auto wt2 = std::chrono::steady_clock::now();
                            VkResult uwr = wait_upload_ticket_bounded(ureq, "retire_slot upload");
                            prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt2).count();
                            if (uwr != VK_SUCCESS) proven_complete = false;
                        } else {
                            proven_complete = false;
                        }
                    }
                    if (dag_tracker.unresolved_count() > 0u || !pending_v2_commits.empty() || mq_reorderer.pending_count() > 0u) {
                        proven_complete = false;
                    } else if (proven_complete) {
                        waited_mq_lanes = true;
                    }
                }
                for (uint8_t l = 0; l < 4u; ++l) reap_mq_slot(l);
                for (int _l = 0; _l < 3; ++_l) mq_present_lane_val[s][_l] = 0ull;
                mq_present_upload_val[s] = 0ull;
            }
        }
    }
    if (seen_mq && !mq_present_inflight[s] && !waited_mq_lanes && !sl.destroys.empty() && !device_lost) {
        if (mq_reorderer.pending_count() > 0u || dag_tracker.unresolved_count() > 0u || !pending_v2_commits.empty()) {
            proven_complete = false;
        } else if (wait_resolved_mq_lanes() != VK_SUCCESS || dag_tracker.unresolved_count() > 0u) {
            proven_complete = false;
        } else {
            waited_mq_lanes = true;
        }
    }
    if (sl.in_flight && !device_lost) {
        auto wt0 = std::chrono::steady_clock::now();
        VkResult wr = WaitForFences(dev, 1, &sl.fence, VK_TRUE, 30000000000ull);
        prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
        if (wr != VK_SUCCESS) {
            stat_submit_fail++;
            sync_faulted = true;
            proven_complete = false;
            fprintf(stderr, "[replay] ERROR: retire_slot(%zu) WaitForFences r=%d (seq=%llu)\n",
                    s, (int)wr, (unsigned long long)sl.submit_seq);
            if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
        } else {
            ResetFences(dev, 1, &sl.fence);
            sl.in_flight = false;
            if (sl.submit_seq > retired_submit_seq) retired_submit_seq = sl.submit_seq;
        }
    }
    if (!proven_complete) return; // Fail-closed: NEVER reset pools or destroy objects without CompletionProof!
    if (sl.cb_used > 0 || sl.cb_submitted > 0) {
        if (!device_lost && sl.cp && ResetCommandPool) ResetCommandPool(dev, sl.cp, 0);
        sl.cb_used = 0;
        sl.cb_submitted = 0;
    }
    sl.has_staging = false;
    sl.staging_start = 0;
    sl.staging_end = 0;
    if (!sl.destroys.empty()) exec_destroys(sl.destroys);
    ds_renamer.reap(retired_submit_seq, lane_completed_val);
    if (!has_gpu_work_inflight()) bound_non_uab_ds.clear();
}

void VkReplayEngine::begin_frame() {
    if (sync_mode) return;
    cur_slot = (cur_slot + 1) % NUM_SLOTS;
    retire_slot(cur_slot);
}

VkCommandBuffer VkReplayEngine::acquire_cb() {
    if (sync_mode) {
        if (cb_used >= cb_pool.size()) {
            VkCommandBuffer ncb = VK_NULL_HANDLE;
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
            if (AllocateCommandBuffers(dev, &cbai, &ncb) != VK_SUCCESS || !ncb) return aux_cb;
            cb_pool.push_back(ncb);
        }
        VkCommandBuffer out = cb_pool[cb_used++];
        ResetCommandBuffer(out, 0);
        return out;
    }
    FrameSlot& sl = slots[cur_slot];
    if (sl.cb_used >= sl.cbs.size()) {
        VkCommandBuffer ncb = VK_NULL_HANDLE;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, sl.cp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        if (AllocateCommandBuffers(dev, &cbai, &ncb) != VK_SUCCESS || !ncb) return aux_cb;
        sl.cbs.push_back(ncb);
    }
    return sl.cbs[sl.cb_used++];
}

void VkReplayEngine::emit_pending_preamble(VkCommandBuffer cb) {
    if (!pending_qresets.empty()) {
        for (const auto& qr : pending_qresets) {
            if (CmdResetQueryPool && qr.qp && qr.count > 0) {
                CmdResetQueryPool(cb, qr.qp, qr.first, qr.count);
            }
        }
        pending_qresets.clear();
    }
    if (pending_upds.empty() && pending_copy_groups.empty()) return;
    // 1. Pre-update barrier: finish all prior reads/writes on destination buffers
    VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT};
    CmdPipelineBarrier(cb,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 1, &pre_mb, 0, nullptr, 0, nullptr);

    // 2a. Fast batched vkCmdCopyBuffer from persistent 64 MB staging ring (v4.2 compiled & large uploads)
    if (!pending_copy_groups.empty() && staging_ring_buf && CmdCopyBuffer) {
        constexpr size_t kSmallDsts = 16u;
        VkBuffer small_dsts[kSmallDsts];
        size_t small_cnt = 0u;
        std::unordered_set<VkBuffer> written_dsts;
        const bool use_set = pending_copy_groups.size() > kSmallDsts;
        if (use_set) written_dsts.reserve(pending_copy_groups.size());
        auto has_dst = [&](VkBuffer b) -> bool {
            if (use_set) return written_dsts.count(b) != 0u;
            for (size_t i = 0u; i < small_cnt; ++i) if (small_dsts[i] == b) return true;
            return false;
        };
        auto add_dst = [&](VkBuffer b) {
            if (use_set) written_dsts.insert(b);
            else small_dsts[small_cnt++] = b;
        };
        auto clr_dst = [&]() {
            if (use_set) written_dsts.clear();
            else small_cnt = 0u;
        };
        bool emitted_any = false;
        for (size_t gi = 0; gi < pending_copy_groups.size(); ++gi) {
            const auto& grp = pending_copy_groups[gi];
            if (!grp.dst || grp.regions.empty()) continue;
            if (emitted_any && (!grp.disjoint || has_dst(grp.dst))) {
                VkMemoryBarrier waw{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
                CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, 1, &waw, 0, nullptr, 0, nullptr);
                clr_dst();
            }
            CmdCopyBuffer(cb, staging_ring_buf, grp.dst, static_cast<uint32_t>(grp.regions.size()), grp.regions.data());
            add_dst(grp.dst);
            emitted_any = true;
        }
        if (!pending_upds.empty()) {
            VkMemoryBarrier waw{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
            CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 1, &waw, 0, nullptr, 0, nullptr);
        }
        pending_copy_groups.clear();
    }

    // 2b. Legacy inline vkCmdUpdateBuffer path (raw uncompiled traces / fallback)
    // Track written ranges per buffer within this batch so overlapping writes get a WAW barrier.
    std::vector<std::pair<VkDeviceSize, VkDeviceSize>> cur_ranges;
    VkBuffer cur_dst = VK_NULL_HANDLE;
    for (const auto& pu : pending_upds) {
        if (pu.dst != cur_dst) {
            cur_dst = pu.dst;
            cur_ranges.clear();
        } else {
            bool overlap = false;
            for (const auto& rg : cur_ranges) {
                if (pu.dst_off < rg.second && (pu.dst_off + pu.size) > rg.first) { overlap = true; break; }
            }
            if (overlap) {
                VkMemoryBarrier waw{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT};
                CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   0, 1, &waw, 0, nullptr, 0, nullptr);
                cur_ranges.clear();
            }
        }
        cur_ranges.push_back({pu.dst_off, pu.dst_off + pu.size});
        const uint8_t* p = pending_upd_bytes.data() + pu.data_off;
        VkDeviceSize rem = pu.size;
        VkDeviceSize off = pu.dst_off;
        while (rem > 0) {
            VkDeviceSize chunk = std::min<VkDeviceSize>(rem, 65536ull);
            CmdUpdateBuffer(cb, pu.dst, off, chunk, p);
            p += chunk;
            off += chunk;
            rem -= chunk;
        }
    }
    pending_upds.clear();
    pending_upd_bytes.clear();
    pending_upload_spans.clear();

    // 3. Post-update barrier: make written bytes visible to ALL subsequent GPU commands
    VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
    CmdPipelineBarrier(cb,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        0, 1, &post_mb, 0, nullptr, 0, nullptr);
}

void VkReplayEngine::submit_current_batch(bool with_fence) {
    if (sync_mode) {
        flush_pending_cbs();
        return;
    }
    FrameSlot& sl = slots[cur_slot];
    if (!in_suspended_rp && (!pending_upds.empty() || !pending_qresets.empty())) {
        VkCommandBuffer cb = acquire_cb();
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        BeginCommandBuffer(cb, &bi);
        emit_pending_preamble(cb);
        EndCommandBuffer(cb);
    }
    size_t cnt = sl.cb_used - sl.cb_submitted;
    if (cnt == 0 && !with_fence) return;
    if (!device_lost) {
        auto st0 = std::chrono::steady_clock::now();
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = (uint32_t)cnt;
        si.pCommandBuffers = cnt ? (sl.cbs.data() + sl.cb_submitted) : nullptr;
        VkFence f = with_fence ? sl.fence : VK_NULL_HANDLE;
        VkResult sr = QueueSubmit(q, 1, &si, f);
        prof_submit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st0).count();
        stat_batches_submitted++;
        if (sr != VK_SUCCESS) {
            stat_submit_fail++;
            if (stat_submit_fail <= 5) {
                fprintf(stderr, "[replay] ERROR: submit_current_batch submit=%d (cnt=%zu, fence=%d)\n",
                        (int)sr, cnt, (int)with_fence);
            }
            if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
        }
    }
    sl.cb_submitted = sl.cb_used;
    in_suspended_rp = false;
    if (with_fence) {
        sl.in_flight = true;
        sl.submit_seq = ++global_submit_seq;
    }
}

void VkReplayEngine::resolve_ds_hazards(const std::vector<uint64_t>& mutated_ds) {
    if (sync_mode || mutated_ds.empty() || bound_non_uab_ds.empty()) return;
    auto build_plan = [&]() -> DsHazardPlan {
        DsHazardPlan plan{};
        for (uint64_t dsid : mutated_ds) {
            auto it = bound_non_uab_ds.find(dsid);
            if (it == bound_non_uab_ds.end()) continue;
            VkDescriptorSet live_ds = lookup(dss, dsid);
            if (it->second.live_ds != live_ds) {
                bound_non_uab_ds.erase(it);
                continue;
            }
            accumulate_ds_hazard(it->second, live_ds, retired_submit_seq, lane_completed_val, plan);
        }
        return plan;
    };
    DsHazardPlan plan = build_plan();
    if (!plan.any_wait()) {
        for (uint64_t dsid : mutated_ds) bound_non_uab_ds.erase(dsid);
        return;
    }
    // Step 1: Non-blocking reap of completed MQ lanes before waiting
    if (seen_mq) {
        for (uint8_t l = 0u; l < 3u; ++l) {
            if (plan.req_mq_lane_val[l] > lane_completed_val[l]) reap_mq_slot(l);
        }
        plan = build_plan();
        if (!plan.any_wait()) {
            for (uint64_t dsid : mutated_ds) bound_non_uab_ds.erase(dsid);
            return;
        }
    }
    // Step 2: Targeted MQ per-lane timeline semaphore wait (ZERO vkQueueWaitIdle / global drain!)
    if (coal_active) flush_coalesced_mq();
    bool need_fallback_drain = false;
    bool all_waits_ok = true;
    if (seen_mq) {
        for (uint8_t l = 0u; l < 3u; ++l) {
            const uint64_t req = plan.req_mq_lane_val[l];
            if (req <= lane_completed_val[l]) continue;
            if (lane_done_sem[l] && WaitSemaphores && req <= lane_done_val[l] && req <= lane_resolved_val(l) && !device_lost) {
                auto wt0 = std::chrono::steady_clock::now();
                VkResult wr = wait_timeline_sem_bounded(WaitSemaphores, dev, lane_done_sem[l], req,
                                                        sync_faulted, device_lost, stat_submit_fail,
                                                        "resolve_ds_hazards lane_done_sem");
                prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
                if (wr == VK_SUCCESS) {
                    if (req > lane_completed_val[l]) lane_completed_val[l] = req;
                    reap_mq_slot(l);
                } else {
                    all_waits_ok = false;
                    uint64_t lcur[3] = {0,0,0}, ucur = 0;
                    if (GetSemaphoreCounterValue) {
                        for (int _k = 0; _k < 3; ++_k) if (lane_done_sem[_k]) GetSemaphoreCounterValue(dev, lane_done_sem[_k], &lcur[_k]);
                        if (upload_sem) GetSemaphoreCounterValue(dev, upload_sem, &ucur);
                    }
                    fprintf(stderr, "[replay]   ds_wait lane=%u req=%llu done=%llu res=%llu lcur=[%llu/%llu,%llu/%llu,%llu/%llu] up=%llu/%llu v2=%zu reord=%zu unres=%zu\n",
                            (unsigned)l, (unsigned long long)req, (unsigned long long)lane_done_val[l], (unsigned long long)lane_resolved_val(l),
                            (unsigned long long)lcur[0], (unsigned long long)lane_done_val[0],
                            (unsigned long long)lcur[1], (unsigned long long)lane_done_val[1],
                            (unsigned long long)lcur[2], (unsigned long long)lane_done_val[2],
                            (unsigned long long)ucur, (unsigned long long)upload_sem_val,
                            pending_v2_commits.size(), mq_reorderer.pending_count(), dag_tracker.unresolved_count());
                    const auto& ld = last_lane_sub[l];
                    VkResult fstat = (GetFenceStatus && !mq_inflight[l].empty() && mq_inflight[l].back().fence)
                                     ? GetFenceStatus(dev, mq_inflight[l].back().fence) : VK_NOT_READY;
                    fprintf(stderr, "[replay]   last_sub[%u] kind=%s val=%llu mq=%llu sp=%llu subs=%u cbs=%u fstat=%d waits=%zu sigs=%zu\n",
                            (unsigned)l, ld.kind, (unsigned long long)ld.val, (unsigned long long)ld.mq_seq,
                            (unsigned long long)ld.sparse_seq, ld.n_subs, ld.n_cbs, (int)fstat, ld.waits.size(), ld.sigs.size());
                    for (size_t wi = 0; wi < ld.waits.size() && wi < 16u; ++wi) {
                        uint64_t cv = 0;
                        if (ld.waits[wi].is_tl && GetSemaphoreCounterValue && ld.waits[wi].sem)
                            GetSemaphoreCounterValue(dev, ld.waits[wi].sem, &cv);
                        fprintf(stderr, "[replay]     w[%zu] id=0x%llx tl=%u req=%llu cur=%llu up=%d\n",
                                wi, (unsigned long long)ld.waits[wi].id, (unsigned)ld.waits[wi].is_tl,
                                (unsigned long long)ld.waits[wi].val, (unsigned long long)cv,
                                (int)(ld.waits[wi].sem == upload_sem));
                    }
                    for (size_t si = 0; si < ld.sigs.size() && si < 16u; ++si) {
                        uint64_t cv = 0;
                        if (ld.sigs[si].is_tl && GetSemaphoreCounterValue && ld.sigs[si].sem)
                            GetSemaphoreCounterValue(dev, ld.sigs[si].sem, &cv);
                        fprintf(stderr, "[replay]     s[%zu] id=0x%llx tl=%u val=%llu cur=%llu\n",
                                si, (unsigned long long)ld.sigs[si].id, (unsigned)ld.sigs[si].is_tl,
                                (unsigned long long)ld.sigs[si].val, (unsigned long long)cv);
                    }
                }
            } else {
                need_fallback_drain = true;
            }
        }
    }
    // Step 3: Targeted single-queue FrameSlot fence retirement (ZERO vkQueueWaitIdle!)
    if (plan.req_single_q_seq > retired_submit_seq && !need_fallback_drain) {
        if (plan.req_single_q_seq <= global_submit_seq) {
            size_t best_slot = NUM_SLOTS;
            uint64_t best_seq = UINT64_MAX;
            for (size_t s = 0; s < NUM_SLOTS; ++s) {
                if (slots[s].in_flight && slots[s].submit_seq >= plan.req_single_q_seq && slots[s].submit_seq < best_seq) {
                    best_seq = slots[s].submit_seq;
                    best_slot = s;
                }
            }
            if (best_slot < NUM_SLOTS) {
                retire_slot(best_slot);
            } else {
                need_fallback_drain = true;
            }
        } else {
            // Bound inside current unsubmitted cur_slot -> must flush & wait
            need_fallback_drain = true;
        }
    }
    if (need_fallback_drain && has_gpu_work_inflight()) {
        stat_drain_ds++;
        drain_all_gpu(DrainReason::DsHazard);
    } else if (all_waits_ok && !device_lost) {
        for (uint64_t dsid : mutated_ds) bound_non_uab_ds.erase(dsid);
    }
}

void VkReplayEngine::resolve_or_rename_ds_hazards(bool is_copy) {
    if (sync_mode || scratch_mutated_ds.empty() || bound_non_uab_ds.empty()) return;
    if (!ds_rename_enabled() || asset_tag_active || tap_frame.active || device_lost) {
        resolve_ds_hazards(scratch_mutated_ds);
        return;
    }
    if (scratch_mutated_ds.size() > 1u) {
        std::sort(scratch_mutated_ds.begin(), scratch_mutated_ds.end());
        scratch_mutated_ds.erase(std::unique(scratch_mutated_ds.begin(), scratch_mutated_ds.end()),
                                 scratch_mutated_ds.end());
    }
    if (seen_mq) {
        DsHazardPlan probe{};
        for (uint64_t dsid : scratch_mutated_ds) {
            auto bit = bound_non_uab_ds.find(dsid);
            if (bit == bound_non_uab_ds.end()) continue;
            auto dit = dss.find(dsid);
            if (dit == dss.end() || bit->second.live_ds != dit->second) {
                bound_non_uab_ds.erase(bit);
                continue;
            }
            accumulate_ds_hazard(bit->second, dit->second, retired_submit_seq, lane_completed_val, probe);
        }
        if (!probe.any_wait()) {
            for (uint64_t dsid : scratch_mutated_ds) bound_non_uab_ds.erase(dsid);
            return;
        }
        for (uint8_t l = 0u; l < 3u; ++l) {
            if (probe.req_mq_lane_val[l] > lane_completed_val[l]) reap_mq_slot(l);
        }
    }
    ds_renamer.reap(retired_submit_seq, lane_completed_val);
    scratch_still_mut_ds.clear();
    scratch_rename_copies.clear();
    for (uint64_t dsid : scratch_mutated_ds) {
        auto bit = bound_non_uab_ds.find(dsid);
        if (bit == bound_non_uab_ds.end()) continue;
        auto dit = dss.find(dsid);
        if (dit == dss.end() || !dit->second || bit->second.live_ds != dit->second) {
            bound_non_uab_ds.erase(bit);
            continue;
        }
        DsHazardPlan p{};
        accumulate_ds_hazard(bit->second, dit->second, retired_submit_seq, lane_completed_val, p);
        if (!p.any_wait()) {
            bound_non_uab_ds.erase(bit);
            continue;
        }
        const DsInitSet* meta = ds_renamer.find_meta(dsid);
        bool can_rename = (meta != nullptr && !meta->non_renameable &&
                           meta->total <= DsRenameTracker::kMaxRenameDescriptors);
        if (can_rename) {
            auto mit = dsl_metas.find(meta->dsl_id);
            if (mit == dsl_metas.end() || mit->second.has_mutable || mit->second.has_inline_uniform) {
                can_rename = false;
            }
        }
        VkDescriptorSet new_ds = VK_NULL_HANDLE;
        if (can_rename) {
            const uint64_t recycled = ds_renamer.try_pop_free(meta->dsl_id, meta->var_cnt);
            if (recycled != 0ull) {
                new_ds = reinterpret_cast<VkDescriptorSet>(static_cast<uintptr_t>(recycled));
            } else if (ds_renamer.can_alloc_new(meta->dsl_id, meta->var_cnt)) {
                new_ds = alloc_ds(meta->dsl_id, meta->var_cnt);
                if (new_ds) ds_renamer.note_alloc_new(meta->dsl_id, meta->var_cnt);
            }
        }
        if (!new_ds) {
            ds_renamer.stat_fallbacks++;
            scratch_still_mut_ds.push_back(dsid);
            continue;
        }
        VkDescriptorSet old_ds = dit->second;
        scratch_ds_ovw.clear();
        if (!is_copy) {
            for (size_t k = 0u; k < scratch_ws.size(); ++k) {
                if (scratch_w_dsids[k] == dsid) {
                    const auto& w = scratch_ws[k];
                    scratch_ds_ovw.push_back(DsInitSpan{w.dstBinding, w.dstArrayElement, w.descriptorCount});
                    scratch_ws[k].dstSet = new_ds;
                }
            }
        } else {
            for (size_t k = 0u; k < scratch_cps.size(); ++k) {
                if (scratch_cp_dst_dsids[k] == dsid) {
                    const auto& cp = scratch_cps[k];
                    scratch_ds_ovw.push_back(DsInitSpan{cp.dstBinding, cp.dstArrayElement, cp.descriptorCount});
                    scratch_cps[k].dstSet = new_ds; // cp.srcSet stays old_ds for self-copies
                }
            }
        }
        ds_renamer.collect_unmodified(dsid, scratch_ds_ovw, scratch_ds_unmod);
        for (const auto& u : scratch_ds_unmod) {
            VkCopyDescriptorSet cpy{VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET};
            cpy.srcSet = old_ds;
            cpy.srcBinding = u.binding;
            cpy.srcArrayElement = u.start;
            cpy.dstSet = new_ds;
            cpy.dstBinding = u.binding;
            cpy.dstArrayElement = u.start;
            cpy.descriptorCount = u.count;
            scratch_rename_copies.push_back(cpy);
        }
        dit->second = new_ds;
        const DsBindEpoch ep = bit->second;
        ds_renamer.retire(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(old_ds)),
                          meta->dsl_id, meta->var_cnt, ep.single_q_seq, ep.mq_lane_val);
        bound_non_uab_ds.erase(bit);
    }
    if (!scratch_still_mut_ds.empty()) {
        resolve_ds_hazards(scratch_still_mut_ds);
    }
    if (!scratch_rename_copies.empty() && !device_lost) {
        UpdateDescriptorSets(dev, 0u, nullptr,
                             static_cast<uint32_t>(scratch_rename_copies.size()),
                             scratch_rename_copies.data());
    }
}

bool VkReplayEngine::drain_all_gpu(DrainReason reason) {
    stat_drains++;
    const size_t ridx = static_cast<size_t>(reason);
    if (ridx < 11u) stat_drains_by_reason[ridx]++;
    const bool is_boundary = (reason == DrainReason::InitBoundary ||
                              reason == DrainReason::BenchBegin ||
                              reason == DrainReason::BenchEnd ||
                              reason == DrainReason::Eof);
    if (in_steady_state && !is_boundary) {
        stat_drains_steady++;
    }
    if (sync_mode) {
        flush_pending_cbs();
        bound_non_uab_ds.clear();
        return !device_lost && !sync_faulted;
    }
    if (seen_mq) {
        if (coal_active) flush_coalesced_mq();
        flush_mq_uploads();
        FrameSlot& cur = slots[cur_slot];
        if (cur.cb_used > cur.cb_submitted) submit_current_batch(false);
        bool all_queues_idle = false;
        if (!device_lost) {
            VkResult wr = wait_resolved_mq_lanes();
            if (wr == VK_SUCCESS && dag_tracker.unresolved_count() == 0u) {
                auto wt0 = std::chrono::steady_clock::now();
                VkResult qwr = QueueWaitIdle(q_slots[3]);
                for (int l = 0; l < 3 && qwr == VK_SUCCESS; ++l) {
                    if (q_slots[l] != q_slots[3]) qwr = QueueWaitIdle(q_slots[l]);
                }
                prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
                if (qwr == VK_SUCCESS) {
                    all_queues_idle = true;
                } else {
                    stat_submit_fail++;
                    sync_faulted = true;
                    fprintf(stderr, "[replay] ERROR: drain_all_gpu(mq) QueueWaitIdle r=%d\n", (int)qwr);
                    if (qwr == VK_ERROR_DEVICE_LOST) device_lost = true;
                }
            }
        }
        for (uint8_t l = 0; l < 4u; ++l) reap_mq_slot(l);
        // P0-01 FAIL-CLOSED LIFETIME INVARIANT:
        // NEVER reset in-flight staging, fences, command pools, or deferred destroys unless
        // GPU completion is strictly proven (`all_queues_idle == true`, VUID-01123).
        if (!all_queues_idle) {
            retirement_queue.quarantine_on_fault();
            if (!device_lost) {
                fprintf(stderr, "[replay] WARN: drain_all_gpu(mq) completion unproven (unresolved_dag=%zu); skipping unsafe resource retirement\n",
                        dag_tracker.unresolved_count());
            }
            return false;
        }
        retirement_queue.retire_all_if_healthy();
        staging_inflight.clear();
        hazard_tracker.retire_completed(lane_done_val);
        staging_head = 0;
        staging_tail = 0;
        has_staging_in_batch = false;
        pending_war_lane_mask = 0u;
        pending_lazy_retire = false;
        for (size_t s = 0; s < NUM_SLOTS; ++s) {
            if (mq_present_inflight[s] && !device_lost && mq_present_fences[s]) {
                ResetFences(dev, 1, &mq_present_fences[s]);
            }
            mq_present_inflight[s] = false;
            for (int _l = 0; _l < 3; ++_l) mq_present_lane_val[s][_l] = 0ull;
            mq_present_upload_val[s] = 0ull;
            FrameSlot& sl = slots[s];
            if (sl.in_flight && !device_lost && sl.fence) ResetFences(dev, 1, &sl.fence);
            sl.in_flight = false;
            if (sl.cb_used > 0 || sl.cb_submitted > 0) {
                if (!device_lost && sl.cp && ResetCommandPool) ResetCommandPool(dev, sl.cp, 0);
                sl.cb_used = 0; sl.cb_submitted = 0;
            }
            if (!sl.destroys.empty()) exec_destroys(sl.destroys);
        }
        in_suspended_rp = false;
        if (global_submit_seq > retired_submit_seq) retired_submit_seq = global_submit_seq;
        for (uint8_t l = 0u; l < 3u; ++l) {
            if (lane_done_val[l] > lane_completed_val[l]) lane_completed_val[l] = lane_done_val[l];
        }
        if (upload_sem_val > upload_completed_val) upload_completed_val = upload_sem_val;
        ds_renamer.reap_all();
        bound_non_uab_ds.clear();
        return true;
    }
    FrameSlot& cur = slots[cur_slot];
    if (cur.cb_used > cur.cb_submitted || !pending_upds.empty() || !pending_qresets.empty()) {
        submit_current_batch(false);
    }
    bool idle_ok = false;
    if (!device_lost) {
        auto wt0 = std::chrono::steady_clock::now();
        VkResult wr = QueueWaitIdle(q);
        prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
        if (wr == VK_SUCCESS) {
            idle_ok = true;
        } else {
            stat_submit_fail++;
            sync_faulted = true;
            fprintf(stderr, "[replay] ERROR: drain_all_gpu QueueWaitIdle r=%d\n", (int)wr);
            if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
        }
    }
    if (!idle_ok) {
        retirement_queue.quarantine_on_fault();
        return false;
    }
    retirement_queue.retire_all_if_healthy();
    for (size_t s = 0; s < NUM_SLOTS; ++s) {
        FrameSlot& sl = slots[s];
        if (sl.in_flight && !device_lost && sl.fence) {
            ResetFences(dev, 1, &sl.fence);
        }
        sl.in_flight = false;
        if (sl.cb_used > 0 || sl.cb_submitted > 0) {
            if (!device_lost && sl.cp && ResetCommandPool) ResetCommandPool(dev, sl.cp, 0);
            sl.cb_used = 0;
            sl.cb_submitted = 0;
        }
        sl.has_staging = false;
        sl.staging_start = 0;
        sl.staging_end = 0;
        if (!sl.destroys.empty()) exec_destroys(sl.destroys);
    }
    in_suspended_rp = false;
    if (global_submit_seq > retired_submit_seq) retired_submit_seq = global_submit_seq;
    ds_renamer.reap_all();
    bound_non_uab_ds.clear();
    return true;
}

void VkReplayEngine::flush_pending_cbs() {
    if (!sync_mode) {
        drain_all_gpu(DrainReason::MemHazard);
        return;
    }
    if (cb_used == 0) return;
    if (cb_used > 1) stat_suspended_batches++;
    if (!device_lost) {
        auto st0 = std::chrono::steady_clock::now();
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = (uint32_t)cb_used;
        si.pCommandBuffers = cb_pool.data();
        VkResult sr = QueueSubmit(q, 1, &si, VK_NULL_HANDLE);
        auto wt0 = std::chrono::steady_clock::now();
        prof_submit_ms += std::chrono::duration<double, std::milli>(wt0 - st0).count();
        VkResult wr = (sr == VK_SUCCESS) ? QueueWaitIdle(q) : sr;
        prof_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
        if (sr != VK_SUCCESS || wr != VK_SUCCESS) {
            stat_submit_fail++;
            if (stat_submit_fail <= 5) {
                fprintf(stderr, "[replay] ERROR: flush_pending_cbs submit=%d wait=%d (cb_used=%zu)\n",
                        (int)sr, (int)wr, cb_used);
            }
            if (sr == VK_ERROR_DEVICE_LOST || wr == VK_ERROR_DEVICE_LOST) device_lost = true;
        }
    }
    cb_used = 0;
    in_suspended_rp = false;
}

VkBuffer VkReplayEngine::ensure_mem_alias_buf(uint64_t mid) {
    // First prefer an existing full-heap app buffer (zero extra GPU VA allocation!)
    auto fbit = mem_full_buf_id.find(mid);
    if (fbit != mem_full_buf_id.end()) {
        VkBuffer fb = lookup(bufs, fbit->second);
        if (fb) {
            auto bsit = buf_sizes.find(fbit->second);
            mem_alias_sizes[mid] = (bsit != buf_sizes.end()) ? bsit->second : mem_sizes[mid];
            return fb;
        }
        mem_full_buf_id.erase(fbit);
    }
    auto it = mem_alias_bufs.find(mid);
    if (it != mem_alias_bufs.end()) return it->second;
    if (mem_alias_failed.count(mid) || mem_is_ded_img.count(mid)) return VK_NULL_HANDLE;
    auto dit = mem_ded_buf_id.find(mid);
    if (dit != mem_ded_buf_id.end()) {
        VkBuffer db = lookup(bufs, dit->second);
        if (db) {
            auto bsit = buf_sizes.find(dit->second);
            mem_alias_sizes[mid] = (bsit != buf_sizes.end()) ? bsit->second : mem_sizes[mid];
            return db; // owned by bufs[dit->second], not mem_alias_bufs
        }
        mem_alias_failed.insert(mid);
        return VK_NULL_HANDLE;
    }
    auto mit = mems.find(mid);
    auto sit = mem_sizes.find(mid);
    auto tit = mem_mtis.find(mid);
    if (mit == mems.end() || sit == mem_sizes.end() || tit == mem_mtis.end() || sit->second == 0) {
        mem_alias_failed.insert(mid);
        return VK_NULL_HANDLE;
    }
    VkDeviceSize msz = sit->second;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, msz,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    VkBuffer ab = VK_NULL_HANDLE;
    if (CreateBuffer(dev, &bci, nullptr, &ab) == VK_SUCCESS && ab) {
        VkMemoryRequirements mr{};
        GetBufferMemoryRequirements(dev, ab, &mr);
        if ((mr.memoryTypeBits & (1u << tit->second)) && mr.size <= msz &&
            BindBufferMemory(dev, ab, mit->second, 0) == VK_SUCCESS) {
            mem_alias_bufs[mid] = ab;
            mem_alias_sizes[mid] = msz;
            return ab;
        }
        DestroyBuffer(dev, ab, nullptr);
    }
    mem_alias_failed.insert(mid);
    return VK_NULL_HANDLE;
}

void VkReplayEngine::apply_host_mem_write(uint64_t mid, uint64_t off, const uint8_t* src, size_t len) {
    if (len == 0) return;
    res_versions.on_mem_write(mid);
    auto pit = mapped_ptrs.find(mid);
    if (pit == mapped_ptrs.end()) return;
    // Fast direct write when GPU is completely idle or in --sync mode
    static bool no_staging = (getenv("SMRAST_PIPE_NO_STAGING") != nullptr && atoi(getenv("SMRAST_PIPE_NO_STAGING")) != 0);
    if (sync_mode || no_staging || !has_gpu_work_inflight()) {
        if (seen_mq && (sync_mode || no_staging)) {
            flush_mq_uploads();
            wait_resolved_mq_lanes();
        } else if (no_staging && !sync_mode && has_gpu_work_inflight()) {
            drain_all_gpu(DrainReason::MemHazard);
        }
        copy_and_relocate_mem(pit->second + off, src, len);
        return;
    }
    // Fast-path: persistent 64 MB staging ring + batched vkCmdCopyBuffer (handles ANY size up to 32 MB with zero drain!)
    VkBuffer alias = ensure_mem_alias_buf(mid);
    auto asit = mem_alias_sizes.find(mid);
    if (seen_mq && alias && asit != mem_alias_sizes.end() && off + len <= asit->second && off + len <= mem_sizes[mid] && CmdCopyBuffer) {
        uint64_t ring_off = 0;
        if (alloc_staging_slice(len, ring_off)) {
            uint8_t* dst_p = staging_ring_ptr + ring_off;
            copy_and_relocate_mem(dst_p, src, len);
            const VkBufferCopy reg{ring_off, (VkDeviceSize)off, (VkDeviceSize)len};
            append_merged_copy_group(pending_copy_groups, alias, true, &reg, 1u);
            has_staging_in_batch = true;
            pending_war_lane_mask = 0x7u;
            pending_upload_spans.push_back({mid, off, len});
            stat_staging_copies++;
            stat_staging_bytes += len;
            return;
        }
    }
    // Fallback: Pipelined GPU inline vkCmdUpdateBuffer for <= 256 KB updates (zero extra VkDeviceMemory!)
    // If pending_upd_bytes nears 4 MB, flush an async transfer CB with ZERO CPU wait!
    if (len > 256ull * 1024ull) alias = VK_NULL_HANDLE;
    uint64_t a_off = off & ~3ull;
    uint64_t a_end = (off + len + 3ull) & ~3ull;
    auto& sh = mem_shadows[mid];
    if (alias && asit != mem_alias_sizes.end() && a_end <= asit->second && a_end <= mem_sizes[mid] && CmdUpdateBuffer) {
        if (!in_suspended_rp && !pending_upds.empty() && pending_upd_bytes.size() + (a_end - a_off) > 4ull * 1024ull * 1024ull) {
            if (seen_mq) flush_mq_uploads();
            else submit_current_batch(false);
        }
        if (sh.size() < a_end) sh.resize((size_t)a_end, 0u);
        size_t a_len = (size_t)(a_end - a_off);
        size_t vec_off = pending_upd_bytes.size();
        pending_upd_bytes.resize(vec_off + a_len);
        uint8_t* dst_p = pending_upd_bytes.data() + vec_off;
        copy_and_relocate_mem(dst_p, sh.data() + a_off, a_len);
        pending_upds.push_back({alias, vec_off, (VkDeviceSize)a_off, (VkDeviceSize)a_len});
        pending_upload_spans.push_back({mid, a_off, a_len});
        stat_staging_copies++;
        stat_staging_bytes += a_len;
        return;
    }
    stat_drain_mem++;
    if (stat_drain_mem <= 10) {
        fprintf(stderr, "[replay] NOTE: drain_mem #%llu mid=0x%llx off=%llu len=%zu alias=%p msz=%llu\n",
                (unsigned long long)stat_drain_mem, (unsigned long long)mid, (unsigned long long)off, len,
                (void*)alias, (unsigned long long)(mem_sizes.count(mid) ? mem_sizes[mid] : 0ull));
    }
    drain_all_gpu(DrainReason::MemHazard);
    copy_and_relocate_mem(pit->second + off, src, len);
}

bool VkReplayEngine::add_desc_pool(bool uab) {
    std::vector<VkDescriptorPoolSize> dps = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 32768},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 16384},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32768},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 8192},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 65536},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 65536},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 16384},
        {VK_DESCRIPTOR_TYPE_SAMPLER, 16384},
        {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 16384},
        {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 16384},
        {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 4096},
    };
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    if (has_as) dps.push_back({VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 4096});
#endif
    VkDescriptorPoolCreateFlags fl = (uab && has_uab) ? (VkDescriptorPoolCreateFlags)VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT : 0u;
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, fl, 65536, (uint32_t)dps.size(), dps.data()};
    VkDescriptorPool p = VK_NULL_HANDLE;
    if (CreateDescriptorPool(dev, &dpci, nullptr, &p) != VK_SUCCESS || !p) return false;
    (uab ? dp_uab_list : dp_list).push_back(p);
    return true;
}

VkDescriptorPool VkReplayEngine::create_custom_dsl_pool(const DslMeta& meta, uint32_t var_cnt, uint32_t max_sets) {
    std::unordered_map<uint32_t, uint32_t> counts;
    for (size_t i = 0; i < meta.bindings.size(); ++i) {
        uint32_t cnt = meta.bindings[i].second;
        if (meta.has_var_cnt && var_cnt > 0 && i + 1 == meta.bindings.size()) cnt = var_cnt;
        if (cnt == 0) cnt = 1;
        counts[(uint32_t)meta.bindings[i].first] += cnt;
    }
    std::vector<VkDescriptorPoolSize> dps;
    dps.reserve(counts.size());
    std::vector<VkDescriptorType> merged_mut_types;
    VkMutableDescriptorTypeListEXT pool_ml{};
    VkMutableDescriptorTypeCreateInfoEXT mci{VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT};
    // Put VK_DESCRIPTOR_TYPE_MUTABLE_EXT at index 0 so pMutableDescriptorTypeLists[0] matches it 1:1 per spec!
    auto mut_it = counts.find((uint32_t)VK_DESCRIPTOR_TYPE_MUTABLE_EXT);
    if (mut_it != counts.end()) {
        uint64_t total = (uint64_t)mut_it->second * (uint64_t)max_sets;
        if (total > 0x7FFFFFFFull) total = 0x7FFFFFFFull;
        dps.push_back({VK_DESCRIPTOR_TYPE_MUTABLE_EXT, (uint32_t)total});
        for (const auto& ml : meta.mut_lists) {
            for (VkDescriptorType t : ml) {
                if (std::find(merged_mut_types.begin(), merged_mut_types.end(), t) == merged_mut_types.end())
                    merged_mut_types.push_back(t);
            }
        }
        if (!merged_mut_types.empty()) {
            pool_ml.descriptorTypeCount = (uint32_t)merged_mut_types.size();
            pool_ml.pDescriptorTypes = merged_mut_types.data();
            mci.mutableDescriptorTypeListCount = 1u;
            mci.pMutableDescriptorTypeLists = &pool_ml;
        }
    }
    for (const auto& kv : counts) {
        if (kv.first == (uint32_t)VK_DESCRIPTOR_TYPE_MUTABLE_EXT) continue;
        uint64_t total = (uint64_t)kv.second * (uint64_t)max_sets;
        if (total > 0x7FFFFFFFull) total = 0x7FFFFFFFull;
        dps.push_back({(VkDescriptorType)kv.first, (uint32_t)total});
    }
    if (dps.empty()) dps.push_back({VK_DESCRIPTOR_TYPE_SAMPLER, max_sets});
    VkDescriptorPoolCreateFlags fl = (meta.is_uab && has_uab) ? (VkDescriptorPoolCreateFlags)VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT : 0u;
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        (has_mutable_ds && mci.mutableDescriptorTypeListCount > 0) ? (void*)&mci : nullptr,
        fl, max_sets, (uint32_t)dps.size(), dps.data()};
    VkDescriptorPool p = VK_NULL_HANDLE;
    if (CreateDescriptorPool(dev, &dpci, nullptr, &p) == VK_SUCCESS && p) {
        dp_uab_list.push_back(p);
        return p;
    }
    return VK_NULL_HANDLE;
}

VkDescriptorSet VkReplayEngine::alloc_ds(uint64_t dsl_id, uint32_t var_cnt) {
    VkDescriptorSetLayout dsl = lookup(dsls, dsl_id);
    if (!dsl) { stat_ds_fail++; return VK_NULL_HANDLE; }
    auto mit = dsl_metas.find(dsl_id);
    const DslMeta* meta = (mit != dsl_metas.end()) ? &mit->second : nullptr;
    bool need_custom = (var_cnt > 1024u) || (meta && (meta->has_mutable || meta->has_var_cnt));
    VkDescriptorSetVariableDescriptorCountAllocateInfo vci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO, nullptr, 1, &var_cnt};
    const void* pnext = (var_cnt > 0u) ? (const void*)&vci : nullptr;
    if (need_custom && meta) {
        if (var_cnt <= 1024u) {
            for (int attempt = 0; attempt < 2; ++attempt) {
                if (!mit->second.cached_pool)
                    mit->second.cached_pool = create_custom_dsl_pool(mit->second, var_cnt, 1024u);
                if (!mit->second.cached_pool) break;
                VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, pnext, mit->second.cached_pool, 1, &dsl};
                VkDescriptorSet ds = VK_NULL_HANDLE;
                if (AllocateDescriptorSets(dev, &dsai, &ds) == VK_SUCCESS && ds) return ds;
                mit->second.cached_pool = VK_NULL_HANDLE;
            }
        }
        VkDescriptorPool dp = create_custom_dsl_pool(*meta, var_cnt, 1u);
        if (dp) {
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, pnext, dp, 1, &dsl};
            VkDescriptorSet ds = VK_NULL_HANDLE;
            if (AllocateDescriptorSets(dev, &dsai, &ds) == VK_SUCCESS && ds) return ds;
        }
        stat_ds_fail++;
        return VK_NULL_HANDLE;
    }
    bool use_uab = (meta && meta->is_uab && has_uab);
    auto& plist = use_uab ? dp_uab_list : dp_list;
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (plist.empty() && !add_desc_pool(use_uab)) { stat_ds_fail++; return VK_NULL_HANDLE; }
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, pnext, plist.back(), 1, &dsl};
        VkDescriptorSet ds = VK_NULL_HANDLE;
        if (AllocateDescriptorSets(dev, &dsai, &ds) == VK_SUCCESS && ds) return ds;
        if (!add_desc_pool(use_uab)) { stat_ds_fail++; return VK_NULL_HANDLE; }
    }
    stat_ds_fail++;
    return VK_NULL_HANDLE;
}

void VkReplayEngine::init_dummies() {
    // 4KB zero-filled dummy buffer + texel buffer view
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, 4096,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
    if (CreateBuffer(dev, &bci, nullptr, &dummy_buf) == VK_SUCCESS && dummy_buf) {
        VkMemoryRequirements mr{};
        GetBufferMemoryRequirements(dev, dummy_buf, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
            find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
        if (AllocateMemory(dev, &mai, nullptr, &dummy_buf_mem) == VK_SUCCESS && dummy_buf_mem) {
            BindBufferMemory(dev, dummy_buf, dummy_buf_mem, 0);
            void* p = nullptr;
            if (MapMemory(dev, dummy_buf_mem, 0, mr.size, 0, &p) == VK_SUCCESS && p) {
                std::memset(p, 0, (size_t)mr.size);
                UnmapMemory(dev, dummy_buf_mem);
            }
        }
        if (CreateBufferView) {
            VkBufferViewCreateInfo bvci{VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, nullptr, 0, dummy_buf, VK_FORMAT_R32G32B32A32_SFLOAT, 0, 4096};
            CreateBufferView(dev, &bvci, nullptr, &dummy_bview);
        }
    }
    // 1x1 RGBA8 dummy image + view + sampler
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, nullptr, 0, VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
        {1, 1, 1}, 1, 1, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_TILING_OPTIMAL,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_SHARING_MODE_EXCLUSIVE, 0, nullptr, VK_IMAGE_LAYOUT_UNDEFINED};
    if (CreateImage(dev, &ici, nullptr, &dummy_img) == VK_SUCCESS && dummy_img) {
        VkMemoryRequirements mr{};
        GetImageMemoryRequirements(dev, dummy_img, &mr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size,
            find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
        if (AllocateMemory(dev, &mai, nullptr, &dummy_img_mem) == VK_SUCCESS && dummy_img_mem)
            BindImageMemory(dev, dummy_img, dummy_img_mem, 0);
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, dummy_img,
            VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        CreateImageView(dev, &vci, nullptr, &dummy_view);
        // Transition dummy_img UNDEFINED -> GENERAL so Native HW Vulkan never sees UNDEFINED layout
        ResetCommandBuffer(aux_cb, 0);
        VkCommandBufferBeginInfo dbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        BeginCommandBuffer(aux_cb, &dbi);
        VkImageMemoryBarrier dimb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, 0, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            dummy_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        CmdPipelineBarrier(aux_cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &dimb);
        EndCommandBuffer(aux_cb);
        VkSubmitInfo dsi{VK_STRUCTURE_TYPE_SUBMIT_INFO}; dsi.commandBufferCount = 1; dsi.pCommandBuffers = &aux_cb;
        QueueSubmit(q, 1, &dsi, VK_NULL_HANDLE);
        QueueWaitIdle(q);
    }
    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_NEAREST; sci.minFilter = VK_FILTER_NEAREST;
    sci.maxLod = 1.0f;
    CreateSampler(dev, &sci, nullptr, &dummy_samp);
}

VkShaderModule VkReplayEngine::get_or_create_inline_mod(uint64_t h0, uint64_t h1, const std::string& pool_dir, const ZstdDec& zstd) {
    uint64_t k = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
    auto it = inline_mods.find(k);
    if (it != inline_mods.end()) return it->second;
    std::string pf = find_pool_file(pool_dir, h0, h1, "spv");
    std::vector<uint8_t> spv;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (!pf.empty() && zstd.read_file(pf, spv) && spv.size() >= 20) {
        uint64_t sh = 0ull;
        if (tap_cfg.enabled) {
            sh = sm_replay_tap_hash_spv(reinterpret_cast<const uint32_t*>(spv.data()), spv.size() / 4u);
            inline_mod_spv_hash[k] = sh;
        }
        if (tap_cfg.asset_mrt_enabled || (tap_cfg.gbuf_enabled && sh != 0ull && tap_fs_normal_info.find(sh) == tap_fs_normal_info.end())) {
            size_t nw = spv.size() / 4u;
            std::vector<uint32_t> words(nw);
            std::memcpy(words.data(), spv.data(), nw * 4u);
            if (tap_cfg.gbuf_enabled && sh != 0ull && tap_fs_normal_info.find(sh) == tap_fs_normal_info.end()) {
                tap_fs_normal_info[sh] = sm_spirv_detect_fs_normal_mrt(words);
            }
            if (tap_cfg.asset_mrt_enabled) {
                inline_mod_spv_words[k] = std::move(words);
            }
        }
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, spv.size(), (const uint32_t*)spv.data()};
        CreateShaderModule(dev, &smci, nullptr, &sm);
    }
    inline_mods[k] = sm;
    return sm;
}

bool VkReplayEngine::ensure_slot_buf(ReadbackSlot& s, VkDeviceSize bytes) {
    if (s.cap >= bytes && s.ptr) return true;
    VkDeviceSize sz = std::max<VkDeviceSize>(bytes, 16ull * 1024ull * 1024ull);
    VkBuffer new_buf = VK_NULL_HANDLE;
    VkDeviceMemory new_mem = VK_NULL_HANDLE;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE};
    if (CreateBuffer(dev, &bci, nullptr, &new_buf) != VK_SUCCESS) return false;
    VkMemoryRequirements mr{};
    GetBufferMemoryRequirements(dev, new_buf, &mr);
    uint32_t rb_mti = find_mem_type_readback(mr.memoryTypeBits);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, mr.size, rb_mti};
    VkResult ar = AllocateMemory(dev, &mai, nullptr, &new_mem);
    if (ar != VK_SUCCESS) {
        uint32_t fb_mti = find_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (fb_mti != rb_mti && fb_mti < mem_props.memoryTypeCount) {
            mai.memoryTypeIndex = fb_mti;
            ar = AllocateMemory(dev, &mai, nullptr, &new_mem);
        }
    }
    if (ar != VK_SUCCESS) {
        fprintf(stderr, "[replay] ERROR: ensure_slot_buf AllocateMemory sz=%llu mti=%u failed r=%d\n",
                (unsigned long long)mr.size, mai.memoryTypeIndex, (int)ar);
        if (DestroyBuffer) DestroyBuffer(dev, new_buf, nullptr);
        return false;
    }
    if (BindBufferMemory(dev, new_buf, new_mem, 0) != VK_SUCCESS) {
        if (DestroyBuffer) DestroyBuffer(dev, new_buf, nullptr);
        if (FreeMemory) FreeMemory(dev, new_mem, nullptr);
        return false;
    }
    void* p = nullptr;
    if (MapMemory(dev, new_mem, 0, sz, 0, &p) != VK_SUCCESS || !p) {
        if (DestroyBuffer) DestroyBuffer(dev, new_buf, nullptr);
        if (FreeMemory) FreeMemory(dev, new_mem, nullptr);
        return false;
    }
    if (s.buf || s.mem) {
        if (s.buf && DestroyBuffer) DestroyBuffer(dev, s.buf, nullptr);
        if (s.mem && FreeMemory) FreeMemory(dev, s.mem, nullptr);
    }
    s.buf = new_buf;
    s.mem = new_mem;
    s.ptr = reinterpret_cast<uint8_t*>(p);
    s.cap = sz;
    return true;
}

bool VkReplayEngine::ensure_present_readback(VkDeviceSize bytes) {
    return ensure_slot_buf(present_rb, bytes);
}

bool VkReplayEngine::rotate_readback_slot() {
    const uint32_t next_idx = rb_ring_idx ^ 1u;
    // Never select or reuse a FaultedLeaked slot (N01); try fallback to other slot if free
    uint32_t chosen = next_idx;
    if (smrast::tap::tap_epoch_is_faulted(pending_tap_epochs[chosen].state)) {
        if (!smrast::tap::tap_epoch_is_faulted(pending_tap_epochs[rb_ring_idx].state)) {
            chosen = rb_ring_idx;
        } else {
            return false;
        }
    }
    rb_ring_idx = chosen;
    if (pending_tap_epochs[rb_ring_idx].pending) {
        if (!harvest_pending_tap_epoch(rb_ring_idx)) {
            rb_buf = VK_NULL_HANDLE; rb_mem = VK_NULL_HANDLE; rb_ptr = nullptr; rb_cap = 0;
            return false;
        }
    }
    const ReadbackSlot& s = rb_ring[rb_ring_idx];
    rb_buf = s.buf;
    rb_mem = s.mem;
    rb_ptr = s.ptr;
    rb_cap = s.cap;
    return true;
}

bool VkReplayEngine::ensure_readback(VkDeviceSize bytes) {
    if (smrast::tap::tap_epoch_is_faulted(pending_tap_epochs[rb_ring_idx].state)) {
        return false; // Quarantined in-flight slot after timeout/device_lost (N01)
    }
    if (pending_tap_epochs[rb_ring_idx].pending) {
        if (!harvest_pending_tap_epoch(rb_ring_idx)) return false;
    }
    ReadbackSlot& s = rb_ring[rb_ring_idx];
    if (!ensure_slot_buf(s, bytes)) return false;
    rb_buf = s.buf; rb_mem = s.mem; rb_ptr = s.ptr; rb_cap = s.cap;
    return true;
}

VkPipeline VkReplayEngine::resolve_pipe(uint64_t id) {
    auto pit = pipes.find(id);
    if (pit != pipes.end()) return pit->second;
    auto lit = lazy_pipes.find(id);
    if (lit == lazy_pipes.end()) return VK_NULL_HANDLE;
    LazyPipeRec rec = std::move(lit->second);
    lazy_pipes.erase(lit);
    Cursor c{rec.payload.data(), rec.payload.size(), 0, true};
    if (rec.op == SMCL_OP_CREATE_COMP_PIPE) {
        if (tap_cfg.asset_mrt_enabled) {
            tap_saved_comp_pipes[id] = rec;
        }
        (void)c.u64(); (void)c.u64(); (void)c.u64();
        std::string nm = c.str();
        VkShaderModule sm = rec.stage_mods.empty() ? VK_NULL_HANDLE : rec.stage_mods[0];
        uint8_t ext_mask = c.u8();
        if (ext_mask & 1u) {
            uint64_t h0 = c.u64(), h1 = c.u64();
            if (!sm && cur_zstd) sm = get_or_create_inline_mod(h0, h1, cur_pool_dir, *cur_zstd);
        }
        VkPipelineShaderStageCreateFlags st_flags = (ext_mask & 2u) ? (VkPipelineShaderStageCreateFlags)c.u32() : 0u;
        uint32_t req_sg = (ext_mask & 4u) ? c.u32() : 0u;
        uint8_t has_spec = c.u8();
        std::vector<VkSpecializationMapEntry> se;
        std::vector<uint8_t> sd;
        VkSpecializationInfo si{};
        if (has_spec) {
            uint32_t ec = c.u32(); se.resize(ec);
            for (uint32_t k = 0; k < ec; ++k) c.pod(se[k]);
            uint32_t dsz = c.u32();
            const uint8_t* dp_b = c.bytes(dsz);
            if (dp_b && dsz) sd.assign(dp_b, dp_b + dsz);
            si = {ec, ec ? se.data() : nullptr, sd.size(), sd.empty() ? nullptr : sd.data()};
        }
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rsg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, req_sg};
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, req_sg ? (const void*)&rsg : nullptr, st_flags, VK_SHADER_STAGE_COMPUTE_BIT, sm, nm.empty() ? "main" : nm.c_str(), has_spec ? &si : nullptr};
        cpci.layout = rec.pl;
        VkPipeline p = VK_NULL_HANDLE;
        VkResult pr = (cpci.layout && cpci.stage.module) ? CreateComputePipelines(dev, pcache, 1, &cpci, nullptr, &p) : VK_ERROR_UNKNOWN;
        if (pr == VK_SUCCESS && p) { pipes[id] = p; stat_pipes_compiled++; return p; }
        stat_pipe_fail++;
        if (stat_pipe_fail <= 10)
            fprintf(stderr, "[replay] WARN: CreateComputePipelines(lazy) failed r=%d id=0x%llx layout=%p mod=%p\n",
                    (int)pr, (unsigned long long)id, (void*)cpci.layout, (void*)cpci.stage.module);
        return VK_NULL_HANDLE;
    }
    // Graphics pipeline (V1 or V2)
    if (tap_cfg.id_pass_enabled || tap_cfg.auto_roi_enabled || tap_cfg.asset_mrt_enabled) {
        tap_saved_gfx_pipes[id] = rec;
    }
    PipeMeta pmeta{};
    (void)c.u64(); (void)c.u64(); (void)c.u64();
    uint32_t subp = c.u32(), stc = c.u32();
    std::vector<std::string> names(stc);
    std::vector<VkPipelineShaderStageCreateInfo> stages(stc);
    std::vector<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo> req_sgs(stc);
    std::vector<std::vector<VkSpecializationMapEntry>> spec_entries(stc);
    std::vector<std::vector<uint8_t>> spec_data(stc);
    std::vector<VkSpecializationInfo> spec_infos(stc);
    for (uint32_t i = 0; i < stc; ++i) {
        stages[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stages[i].stage = (VkShaderStageFlagBits)c.u32();
        uint64_t rec_mid = c.u64();
        stages[i].module = (i < rec.stage_mods.size()) ? rec.stage_mods[i] : VK_NULL_HANDLE;
        names[i] = c.str();
        stages[i].pName = names[i].empty() ? "main" : names[i].c_str();
        uint8_t ext_mask = c.u8();
        uint64_t st_hash = 0;
        uint64_t skey = (i < rec.stage_spv_keys.size()) ? rec.stage_spv_keys[i] : 0ull;
        if (ext_mask & 1u) {
            uint64_t h0 = c.u64(), h1 = c.u64();
            if (!stages[i].module && cur_zstd) stages[i].module = get_or_create_inline_mod(h0, h1, cur_pool_dir, *cur_zstd);
            skey = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
        }
        if (tap_cfg.enabled) {
            if (skey != 0ull) {
                auto hit = inline_mod_spv_hash.find(skey);
                if (hit != inline_mod_spv_hash.end()) st_hash = hit->second;
            }
            if (st_hash == 0 && rec_mid) {
                auto hmit = mod_spv_hash.find(rec_mid);
                if (hmit != mod_spv_hash.end()) st_hash = hmit->second;
            }
        }
        if (tap_cfg.enabled) {
            if (stages[i].stage == VK_SHADER_STAGE_VERTEX_BIT || stages[i].stage == VK_SHADER_STAGE_MESH_BIT_EXT) pmeta.vs_hash = st_hash;
            if (stages[i].stage == VK_SHADER_STAGE_FRAGMENT_BIT) pmeta.fs_hash = st_hash;
        }
        if (ext_mask & 2u) stages[i].flags = (VkPipelineShaderStageCreateFlags)c.u32();
        if (ext_mask & 4u) {
            req_sgs[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, c.u32()};
            stages[i].pNext = &req_sgs[i];
        }
        uint8_t has_spec = c.u8();
        if (has_spec) {
            uint32_t ec = c.u32();
            spec_entries[i].resize(ec);
            for (uint32_t k = 0; k < ec; ++k) c.pod(spec_entries[i][k]);
            uint32_t dsz = c.u32();
            const uint8_t* dp_b = c.bytes(dsz);
            if (dp_b && dsz) spec_data[i].assign(dp_b, dp_b + dsz);
            spec_infos[i] = {ec, ec ? spec_entries[i].data() : nullptr, spec_data[i].size(), spec_data[i].empty() ? nullptr : spec_data[i].data()};
            stages[i].pSpecializationInfo = &spec_infos[i];
        }
    }
    uint32_t vbc = c.u32(); std::vector<VkVertexInputBindingDescription> vbs(vbc);
    for (uint32_t i = 0; i < vbc; ++i) c.pod(vbs[i]);
    uint32_t vac = c.u32(); std::vector<VkVertexInputAttributeDescription> vas(vac);
    for (uint32_t i = 0; i < vac; ++i) c.pod(vas[i]);
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, vbc, vbc ? vbs.data() : nullptr, vac, vac ? vas.data() : nullptr};
    VkPipelineInputAssemblyStateCreateInfo ia{}; c.pod(ia); ia.pNext = nullptr;
    VkPipelineRasterizationStateCreateInfo rs{}; c.pod(rs); rs.pNext = nullptr;
    uint32_t hds = c.u32(); VkPipelineDepthStencilStateCreateInfo ds{};
    if (hds) { c.pod(ds); ds.pNext = nullptr; }
    uint32_t cbc = c.u32(); std::vector<VkPipelineColorBlendAttachmentState> cbs(cbc);
    for (uint32_t i = 0; i < cbc; ++i) c.pod(cbs[i]);
    float bconst[4] = {0,0,0,0}; c.pod(bconst);
    uint32_t lop_en = c.u32(), lop = c.u32();
    VkPipelineColorBlendStateCreateInfo cb_st{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, (VkBool32)lop_en, (VkLogicOp)lop, cbc, cbc ? cbs.data() : nullptr, {bconst[0], bconst[1], bconst[2], bconst[3]}};
    uint32_t has_svp = c.u32(); VkViewport svp{}; if (has_svp) c.pod(svp);
    uint32_t has_ssc = c.u32(); VkRect2D ssc{}; if (has_ssc) c.pod(ssc);
    uint32_t dsc = c.u32(); std::vector<VkDynamicState> dyns; dyns.reserve(dsc);
    bool pipe_has_dyn_samples = false;
    for (uint32_t i = 0; i < dsc; ++i) {
        VkDynamicState ds_e{}; c.pod(ds_e);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
        if (ds_e == VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT) {
            if (has_eds3_samples) { pipe_has_dyn_samples = true; dyns.push_back(ds_e); }
            continue; // On ICDs without EDS3 (e.g. SmRast), bake static ms_st.rasterizationSamples!
        }
#endif
        dyns.push_back(ds_e);
    }
    VkPipelineDynamicStateCreateInfo dyn_st{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0,
        (uint32_t)dyns.size(), dyns.empty() ? nullptr : dyns.data()};
    VkPipelineViewportStateCreateInfo vp_st{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, has_svp ? &svp : nullptr, 1, has_ssc ? &ssc : nullptr};
    VkPipelineMultisampleStateCreateInfo ms_st{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VK_SAMPLE_COUNT_1_BIT};
    VkSampleMask ms_mask = 0xFFFFFFFFu;
    VkPipelineTessellationStateCreateInfo tess_st{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
    bool has_tess = false;
    std::vector<VkVertexInputBindingDivisorDescriptionEXT> vdivs;
    VkPipelineVertexInputDivisorStateCreateInfoEXT vdiv_ci{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT};
    VkPipelineRasterizationDepthClipStateCreateInfoEXT dclip_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT};
    VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pvert_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT};
    VkPipelineViewportDepthClipControlCreateInfoEXT dcc_ci{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT};
    VkPipelineRasterizationLineStateCreateInfoEXT lstate_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT};
    VkPipelineRasterizationConservativeStateCreateInfoEXT crast_ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT};
    VkDepthBiasRepresentationInfoEXT dbrep_ci{VK_STRUCTURE_TYPE_DEPTH_BIAS_REPRESENTATION_INFO_EXT};
    VkPipelineFragmentShadingRateStateCreateInfoKHR fsr_ci{VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR};
    bool has_fsr_ci = false;
    uint32_t has_dr = c.u32();
    VkPipelineRenderingCreateInfo dr{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    std::vector<VkFormat> dr_fmts;
    if (has_dr) {
        uint32_t dc = c.u32(); dr_fmts.resize(dc);
        for (uint32_t i = 0; i < dc; ++i) c.pod(dr_fmts[i]);
        dr.colorAttachmentCount = dc; dr.pColorAttachmentFormats = dc ? dr_fmts.data() : nullptr;
        dr.depthAttachmentFormat = (VkFormat)c.u32();
        dr.stencilAttachmentFormat = (VkFormat)c.u32();
    }
    if (rec.op == SMCL_OP_CREATE_GFX_PIPE_V2) {
        uint32_t em = c.u32();
        if (em & (1u << 0)) {
            c.pod(ms_st); ms_st.pNext = nullptr; ms_st.pSampleMask = nullptr;
            uint8_t hsm = c.u8(); ms_mask = c.u32();
            if (hsm) ms_st.pSampleMask = &ms_mask;
        }
        if (em & (1u << 1)) { tess_st.patchControlPoints = c.u32(); has_tess = (tess_st.patchControlPoints > 0); }
        if (em & (1u << 2)) {
            uint32_t vc = c.u32(); vdivs.resize(vc);
            for (uint32_t k = 0; k < vc; ++k) c.pod(vdivs[k]);
            if (vc && has_vdiv) {
                vdiv_ci.vertexBindingDivisorCount = vc; vdiv_ci.pVertexBindingDivisors = vdivs.data();
                vi.pNext = &vdiv_ci;
            }
        }
        auto link_rs = [&](void* s) {
            reinterpret_cast<VkBaseOutStructure*>(s)->pNext = const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(rs.pNext));
            rs.pNext = s;
        };
        if (em & (1u << 3)) { dclip_ci.depthClipEnable = (VkBool32)c.u32(); if (has_dclip) link_rs(&dclip_ci); }
        if (em & (1u << 4)) { pvert_ci.provokingVertexMode = (VkProvokingVertexModeEXT)c.u32(); if (has_pvert) link_rs(&pvert_ci); }
        if (em & (1u << 5)) { dcc_ci.negativeOneToOne = (VkBool32)c.u32(); if (has_dcc) vp_st.pNext = &dcc_ci; }
        if (em & (1u << 6)) {
            dr.viewMask = c.u32();
            uint32_t vpc = c.u32(), scc = c.u32();
            if (!has_svp) vp_st.viewportCount = vpc;
            if (!has_ssc) vp_st.scissorCount = scc;
        }
        if (em & (1u << 7)) {
            lstate_ci.lineRasterizationMode = (VkLineRasterizationModeEXT)c.u32();
            lstate_ci.stippledLineEnable = (VkBool32)c.u32();
            lstate_ci.lineStippleFactor = c.u32();
            lstate_ci.lineStipplePattern = (uint16_t)c.u32();
            if (has_line_rast) link_rs(&lstate_ci);
        }
        if (em & (1u << 8)) {
            crast_ci.conservativeRasterizationMode = (VkConservativeRasterizationModeEXT)c.u32();
            c.pod(crast_ci.extraPrimitiveOverestimationSize);
            if (has_cons_rast) link_rs(&crast_ci);
        }
        if (em & (1u << 9)) {
            fsr_ci.fragmentSize.width = c.u32();
            fsr_ci.fragmentSize.height = c.u32();
            fsr_ci.combinerOps[0] = (VkFragmentShadingRateCombinerOpKHR)c.u32();
            fsr_ci.combinerOps[1] = (VkFragmentShadingRateCombinerOpKHR)c.u32();
            if (has_fsr) has_fsr_ci = true;
        }
        if (em & (1u << 10)) {
            dbrep_ci.depthBiasRepresentation = (VkDepthBiasRepresentationEXT)c.u32();
            dbrep_ci.depthBiasExact = (VkBool32)c.u32();
            if (has_dbias_ctrl) link_rs(&dbrep_ci);
        }
    }
    bool is_mesh_pipe = false;
    for (uint32_t i = 0; i < stc; ++i) {
        if (stages[i].stage == VK_SHADER_STAGE_MESH_BIT_EXT) { is_mesh_pipe = true; break; }
    }
    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    if (has_fsr && has_dr) gpci.flags |= VK_PIPELINE_CREATE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
    const void* gp_pnext = nullptr;
    auto link_gp = [&](void* s) {
        reinterpret_cast<VkBaseOutStructure*>(s)->pNext = reinterpret_cast<VkBaseOutStructure*>(const_cast<void*>(gp_pnext));
        gp_pnext = s;
    };
    if (has_dr) link_gp(&dr);
    if (has_fsr_ci) link_gp(&fsr_ci);
    gpci.pNext = gp_pnext;
    gpci.stageCount = stc; gpci.pStages = stc ? stages.data() : nullptr;
    gpci.pVertexInputState = is_mesh_pipe ? nullptr : &vi;
    gpci.pInputAssemblyState = is_mesh_pipe ? nullptr : &ia;
    gpci.pTessellationState = has_tess ? &tess_st : nullptr;
    gpci.pViewportState = &vp_st; gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms_st;
    gpci.pDepthStencilState = hds ? &ds : nullptr;
    gpci.pColorBlendState = &cb_st;
    gpci.pDynamicState = !dyns.empty() ? &dyn_st : nullptr;
    gpci.layout = rec.pl;
    gpci.renderPass = rec.rp;
    gpci.subpass = subp;
    VkPipeline p = VK_NULL_HANDLE;
    VkResult pr = (gpci.layout && stc > 0) ? CreateGraphicsPipelines(dev, pcache, 1, &gpci, nullptr, &p) : VK_ERROR_UNKNOWN;
    if (pr == VK_SUCCESS && p) {
        pipes[id] = p;
        if (tap_cfg.enabled) {
            pmeta.blend0 = (!cbs.empty() && cbs[0].blendEnable != VK_FALSE);
            pmeta.depth_write = (hds && ds.depthWriteEnable != VK_FALSE);
            pmeta.is_mesh = is_mesh_pipe;
            pipe_metas[id] = pmeta;
        }
        if (pipe_has_dyn_samples) pipe_dyn_samples[id] = ms_st.rasterizationSamples ? ms_st.rasterizationSamples : VK_SAMPLE_COUNT_1_BIT;
        stat_pipes_compiled++;
        return p;
    }
    stat_pipe_fail++;
    if (stat_pipe_fail <= 10)
        fprintf(stderr, "[replay] WARN: CreateGraphicsPipelines(lazy) failed r=%d id=0x%llx stc=%u mesh=%d layout=%p rp=%p\n",
                (int)pr, (unsigned long long)id, stc, (int)is_mesh_pipe, (void*)gpci.layout, (void*)gpci.renderPass);
    return VK_NULL_HANDLE;
}

VkImageAspectFlags VkReplayEngine::tap_full_aspect(VkFormat fmt, bool is_depth) {
    if (!is_depth) return VK_IMAGE_ASPECT_COLOR_BIT;
    if (fmt == VK_FORMAT_D16_UNORM_S8_UINT || fmt == VK_FORMAT_D24_UNORM_S8_UINT || fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
        return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    return VK_IMAGE_ASPECT_DEPTH_BIT;
}

void VkReplayEngine::signal_binary_sem_gpu(uint64_t sem_id, uint8_t lane) {
    if (coal_active) flush_coalesced_mq();
    if (device_lost || sem_id == 0ull || bin_sem_gpu_signaled.count(sem_id) != 0u) return;
    VkSemaphore s = lookup(sems, sem_id);
    if (!s) return;
    uint8_t l = (lane < 3u) ? lane : 0u;
    VkResult sr = VK_SUCCESS;
    if (QueueSubmit2) {
        VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, s, 0ull, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0u};
        VkSubmitInfo2 si2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0u, 0u, nullptr, 0u, nullptr, 1u, &ssi};
        sr = QueueSubmit2(q_slots[l], 1u, &si2, VK_NULL_HANDLE);
    } else if (QueueSubmit) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.signalSemaphoreCount = 1u;
        si.pSignalSemaphores = &s;
        sr = QueueSubmit(q_slots[l], 1u, &si, VK_NULL_HANDLE);
    }
    if (sr == VK_SUCCESS) {
        bin_sem_gpu_signaled.insert(sem_id);
    } else {
        stat_submit_fail++;
        if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
    }
}

void VkReplayEngine::consume_binary_sems_gpu(const std::vector<uint64_t>& sem_ids, uint8_t lane) {
    if (coal_active) flush_coalesced_mq();
    if (device_lost || sem_ids.empty()) return;
    std::vector<uint64_t> active_ids;
    std::vector<VkSemaphore> active_sems;
    active_ids.reserve(sem_ids.size());
    active_sems.reserve(sem_ids.size());
    for (uint64_t id : sem_ids) {
        if (id == 0ull || bin_sem_gpu_signaled.count(id) == 0u) continue;
        VkSemaphore s = lookup(sems, id);
        if (!s) { bin_sem_gpu_signaled.erase(id); continue; }
        active_ids.push_back(id);
        active_sems.push_back(s);
    }
    if (active_sems.empty()) return;
    uint8_t l = (lane < 3u) ? lane : 0u;
    VkResult sr = VK_SUCCESS;
    if (QueueSubmit2) {
        std::vector<VkSemaphoreSubmitInfo> w_infos;
        w_infos.reserve(active_sems.size());
        for (VkSemaphore s : active_sems) {
            w_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, s, 0ull, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0u});
        }
        VkSubmitInfo2 si2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0u,
            (uint32_t)w_infos.size(), w_infos.data(), 0u, nullptr, 0u, nullptr};
        sr = QueueSubmit2(q_slots[l], 1u, &si2, VK_NULL_HANDLE);
    } else if (QueueSubmit) {
        std::vector<VkPipelineStageFlags> w_stages(active_sems.size(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.waitSemaphoreCount = (uint32_t)active_sems.size();
        si.pWaitSemaphores = active_sems.data();
        si.pWaitDstStageMask = w_stages.data();
        sr = QueueSubmit(q_slots[l], 1u, &si, VK_NULL_HANDLE);
    }
    if (sr == VK_SUCCESS) {
        for (uint64_t id : active_ids) bin_sem_gpu_signaled.erase(id);
    } else {
        stat_submit_fail++;
        if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
    }
}

void VkReplayEngine::flush_coalesced_mq() {
    if (!coal_active) return;
    const uint8_t lane = coal_lane;
    const uint64_t cand_lane_val = coal_cand_lane_val;
    const uint64_t new_upload_waited = coal_new_upload_waited;
    const bool inline_had_staging = coal_inline_had_staging;
    const uint64_t inline_staging_end = coal_inline_staging_end;
    MqExecSlot ms = std::move(coal_ms);
    coal_ms = MqExecSlot{};
    auto subs = std::move(coal_subs);
    coal_subs.clear();
    coal_total_cbs = 0u;
    coal_inline_had_staging = false;
    coal_inline_staging_end = 0ull;
    coal_active = false;
    if (subs.empty() || device_lost) {
        if (ms.cp && ResetCommandPool && !device_lost) ResetCommandPool(dev, ms.cp, 0);
        if (ms.cp) mq_free[lane].push_back(std::move(ms));
        return;
    }
    if (lane_done_sem[lane] && cand_lane_val > 0) {
        subs.back().s_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                                       lane_done_sem[lane], cand_lane_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
    }
    std::vector<VkSubmitInfo2> si2s(subs.size());
    for (size_t i = 0; i < subs.size(); ++i) {
        si2s[i] = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0,
                   (uint32_t)subs[i].w_infos.size(), subs[i].w_infos.empty() ? nullptr : subs[i].w_infos.data(),
                   (uint32_t)subs[i].cb_infos.size(), subs[i].cb_infos.empty() ? nullptr : subs[i].cb_infos.data(),
                   (uint32_t)subs[i].s_infos.size(), subs[i].s_infos.empty() ? nullptr : subs[i].s_infos.data()};
    }
    auto st0 = std::chrono::steady_clock::now();
    VkResult sr = QueueSubmit2(q_slots[lane], (uint32_t)si2s.size(), si2s.data(), ms.fence);
    prof_submit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st0).count();
    stat_batches_submitted++;
    if (sr == VK_SUCCESS) {
        last_upload_waited[lane] = new_upload_waited;
        if (cand_lane_val > 0) lane_done_val[lane] = cand_lane_val;
        if (inline_had_staging && lane_done_sem[lane] && cand_lane_val > 0) {
            staging_inflight.push_back({lane_done_sem[lane], cand_lane_val, inline_staging_end});
        }
        if (cand_lane_val > 0) {
            for (const auto& sub : subs) {
                dag_tracker.on_submit(lane, cand_lane_val, sub.dag_w, sub.dag_s);
            }
            hazard_tracker.record_opaque_read(lane, cand_lane_val);
        }
        if (lane < 3u && cand_lane_val > 0) {
            auto& ld = last_lane_sub[lane];
            ld.kind = "coal"; ld.val = cand_lane_val; ld.mq_seq = stat_mq_submits; ld.sparse_seq = stat_sparse_binds;
            ld.n_subs = (uint32_t)subs.size(); ld.n_cbs = 0;
            ld.waits.clear(); ld.sigs.clear();
            for (const auto& sub : subs) {
                ld.n_cbs += (uint32_t)sub.cb_infos.size();
                for (const auto& w : sub.w_infos) ld.waits.push_back({w.semaphore, 0, w.value, 1});
                for (const auto& s : sub.s_infos) ld.sigs.push_back({s.semaphore, 0, s.value, 1});
            }
        }
        ms.lane_seq = cand_lane_val;
        mq_inflight[lane].push_back(std::move(ms));
    } else {
        stat_submit_fail++;
        sync_faulted = true;
        if (stat_submit_fail <= 5) {
            fprintf(stderr, "[replay] ERROR: flush_coalesced_mq(lane=%u, subs=%zu) r=%d\n",
                    (unsigned)lane, subs.size(), (int)sr);
        }
        if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
        if (ms.cp && ResetCommandPool) ResetCommandPool(dev, ms.cp, 0);
        mq_free[lane].push_back(std::move(ms));
    }
}

void VkReplayEngine::submit_mq_batch(uint8_t qslot, const std::vector<SmClSemOpV2>& waits, const std::vector<const std::vector<uint8_t>*>& cb_blobs, const std::vector<SmClSemOpV2>& sigs) {
    if (device_lost) return;
    const bool sq_override = schedule_single_queue;
    uint8_t lane = sq_override ? 0u : ((qslot < 3u) ? qslot : 0u);
    const bool sq_need_barrier = (sq_override && !waits.empty());
    static const bool kNoCoalesce = (getenv("SMRAST_NO_COALESCE_SUBMIT") != nullptr && atoi(getenv("SMRAST_NO_COALESCE_SUBMIT")) != 0);
    static const bool kWaitEveryMq = (getenv("SMRAST_MQ_WAIT_EVERY_SUBMIT") != nullptr && atoi(getenv("SMRAST_MQ_WAIT_EVERY_SUBMIT")) != 0);
    bool has_bin_sem = false;
    if (!sq_override) {
        for (const auto& w : waits) if (!w.is_timeline && w.sem_id != 0ull) { has_bin_sem = true; break; }
        if (!has_bin_sem) for (const auto& s : sigs) if (!s.is_timeline && s.sem_id != 0ull) { has_bin_sem = true; break; }
    }
    const bool can_coalesce = (!kNoCoalesce && !sync_mode && !kWaitEveryMq && !tap_cfg.enabled &&
                               QueueSubmit2 != nullptr && !has_bin_sem);
    if (can_coalesce) {
        if (coal_active && coal_lane != lane) {
            flush_coalesced_mq();
        }
        const bool has_pending_pre = (!pending_upds.empty() || !pending_copy_groups.empty() || !pending_qresets.empty());
        const bool inline_pre_q0 = (lane == 0u && (has_pending_pre || sq_need_barrier) &&
                                    lane_done_val[1] == 0ull && lane_done_val[2] == 0ull &&
                                    mq_inflight[1].empty() && mq_inflight[2].empty() && mq_inflight[3].empty());
        const size_t pre_cnt = (inline_pre_q0 || sq_need_barrier) ? 1u : 0u;
        const size_t need_more = cb_blobs.size() + pre_cnt;
        if (coal_active && (coal_lane != lane || coal_subs.size() >= 16u ||
                            coal_total_cbs + need_more > 64u ||
                            (!inline_pre_q0 && has_pending_pre) ||
                            (inline_pre_q0 && pending_upd_bytes.size() > (8ull << 20)))) {
            flush_coalesced_mq();
        }
        if (!inline_pre_q0 && has_pending_pre) {
            flush_mq_uploads();
        }
        if (!coal_active || coal_ms.cbs.size() < coal_total_cbs + need_more) {
            if (coal_active) flush_coalesced_mq();
            const size_t alloc_cbs = std::max<size_t>(64u, need_more);
            coal_ms = acquire_mq_slot(lane, alloc_cbs);
            coal_lane = lane;
            coal_cand_lane_val = lane_done_sem[lane] ? (lane_done_val[lane] + 1ull) : 0ull;
            coal_new_upload_waited = last_upload_waited[lane];
            coal_inline_had_staging = false;
            coal_inline_staging_end = 0ull;
            coal_total_cbs = 0u;
            coal_subs.clear();
            coal_active = true;
        }
        CoalescedMqSub ent{};
        if (upload_sem && upload_sem_val > coal_new_upload_waited) {
            ent.w_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, upload_sem, upload_sem_val,
                                   VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
            coal_new_upload_waited = upload_sem_val;
        }
        if (!sq_override) {
            for (const auto& w : waits) {
                VkSemaphore s = lookup(sems, w.sem_id);
                if (!s) continue;
                ent.w_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, s,
                                       w.is_timeline ? w.value : 0ull,
                                       w.stage_mask ? (VkPipelineStageFlags2)w.stage_mask : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
                ent.dag_w.push_back(w);
            }
        }
        if (inline_pre_q0) {
            if (has_staging_in_batch) {
                coal_inline_had_staging = true;
                coal_inline_staging_end = staging_head;
            }
            has_staging_in_batch = false;
            pending_war_lane_mask = 0u;
            pending_upload_spans.clear();
        }
        if (pre_cnt > 0u && coal_total_cbs < coal_ms.cbs.size()) {
            VkCommandBuffer pcb = coal_ms.cbs[coal_total_cbs++];
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            BeginCommandBuffer(pcb, &bi);
            in_coal_recording = true;
            if (inline_pre_q0) emit_pending_preamble(pcb);
            if (sq_need_barrier) {
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                CmdPipelineBarrier(pcb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   0, 1, &mb, 0, nullptr, 0, nullptr);
            }
            in_coal_recording = false;
            EndCommandBuffer(pcb);
            ent.cb_infos.push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, pcb, 0});
        }
        cur_rec_is_mq = true;
        cur_rec_mq_lane = lane;
        cur_rec_mq_target_val = coal_cand_lane_val ? coal_cand_lane_val : (lane_done_val[lane] + 1ull);
        for (size_t i = 0; i < cb_blobs.size() && coal_total_cbs < coal_ms.cbs.size(); ++i) {
            if (cb_blobs[i]) {
                VkCommandBuffer rcb = coal_ms.cbs[coal_total_cbs++];
                record_cb_blob_into(rcb, *cb_blobs[i], false);
                ent.cb_infos.push_back({VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, rcb, 0});
            }
        }
        cur_rec_is_mq = false;
        for (const auto& sg : sigs) {
            if (sq_override && !sg.is_timeline) continue;
            VkSemaphore s = lookup(sems, sg.sem_id);
            if (!s) continue;
            ent.s_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, s,
                                   sg.is_timeline ? sg.value : 0ull,
                                   sg.stage_mask ? (VkPipelineStageFlags2)sg.stage_mask : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
            ent.dag_s.push_back(sg);
        }
        stat_mq_submits++;
        if (!coal_subs.empty() && ent.w_infos.empty() && coal_subs.back().s_infos.empty()) {
            auto& prev = coal_subs.back();
            prev.cb_infos.insert(prev.cb_infos.end(), ent.cb_infos.begin(), ent.cb_infos.end());
            prev.s_infos.insert(prev.s_infos.end(), ent.s_infos.begin(), ent.s_infos.end());
            prev.dag_s.insert(prev.dag_s.end(), ent.dag_s.begin(), ent.dag_s.end());
        } else {
            coal_subs.push_back(std::move(ent));
        }
        return;
    }
    if (coal_active) flush_coalesced_mq();
    // Pure single-queue DX11-style inline upload fast-path:
    // When only lane 0 has ever been used (e.g., --flatten-single-queue or --schedule=single-queue),
    // record pending staging copies directly into the leading CB on q_slots[0] — ZERO q_slots[3]
    // queue switch and ZERO multi-writer upload_sem mutation!
    const bool has_pending_pre = (!pending_upds.empty() || !pending_copy_groups.empty() || !pending_qresets.empty());
    const bool inline_pre_q0 = (lane == 0u && (has_pending_pre || sq_need_barrier) &&
                                lane_done_val[1] == 0 && lane_done_val[2] == 0 &&
                                mq_inflight[1].empty() && mq_inflight[2].empty() && mq_inflight[3].empty());
    bool inline_had_staging = false;
    uint64_t inline_staging_end = 0;
    if (!inline_pre_q0) {
        // Multi-queue path: flush pending uploads onto dedicated q_upload (q_slots[3])
        flush_mq_uploads();
    } else {
        inline_had_staging = has_staging_in_batch;
        inline_staging_end = staging_head;
        has_staging_in_batch = false;
        pending_war_lane_mask = 0u;
        pending_upload_spans.clear();
    }
    const size_t pre_cnt = (inline_pre_q0 || sq_need_barrier) ? 1u : 0u;
    MqExecSlot ms = acquire_mq_slot(lane, cb_blobs.size() + pre_cnt);
    std::vector<VkCommandBuffer> rec_cbs;
    rec_cbs.reserve(cb_blobs.size() + pre_cnt);
    if (pre_cnt > 0u && !ms.cbs.empty()) {
        VkCommandBuffer pcb = ms.cbs[0];
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        BeginCommandBuffer(pcb, &bi);
        if (inline_pre_q0) emit_pending_preamble(pcb);
        if (sq_need_barrier) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
            CmdPipelineBarrier(pcb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               0, 1, &mb, 0, nullptr, 0, nullptr);
        }
        EndCommandBuffer(pcb);
        rec_cbs.push_back(pcb);
    }
    const uint64_t cand_lane_val = lane_done_sem[lane] ? (lane_done_val[lane] + 1ull) : 0ull;
    cur_rec_is_mq = true;
    cur_rec_mq_lane = lane;
    cur_rec_mq_target_val = cand_lane_val ? cand_lane_val : (lane_done_val[lane] + 1ull);
    for (size_t i = 0; i < cb_blobs.size() && (i + pre_cnt) < ms.cbs.size(); ++i) {
        if (cb_blobs[i]) {
            record_cb_blob_into(ms.cbs[i + pre_cnt], *cb_blobs[i], false);
            rec_cbs.push_back(ms.cbs[i + pre_cnt]);
        }
    }
    cur_rec_is_mq = false;
    auto st0 = std::chrono::steady_clock::now();
    VkResult sr = VK_SUCCESS;
    const uint64_t prev_upload_waited = last_upload_waited[lane];
    uint64_t new_upload_waited = prev_upload_waited;
    // Prevent VUID-vkQueueSubmit-pSignalSemaphores-00067 double-signal on binary semaphores:
    // if a binary semaphore is still signaled on GPU (e.g. legacy trace without PRESENT_SYNC), consume it first.
    if (!sq_override) {
        std::vector<uint64_t> already_sig_bins;
        for (const auto& sg : sigs) {
            if (!sg.is_timeline && sg.sem_id != 0ull && bin_sem_gpu_signaled.count(sg.sem_id) != 0u) {
                bool also_waited = false;
                for (const auto& w : waits) {
                    if (!w.is_timeline && w.sem_id == sg.sem_id) { also_waited = true; break; }
                }
                if (!also_waited) already_sig_bins.push_back(sg.sem_id);
            }
        }
        if (!already_sig_bins.empty()) consume_binary_sems_gpu(already_sig_bins, lane);
    }
    std::vector<uint64_t> consumed_bin_waits;
    std::vector<uint64_t> produced_bin_sigs;
    if (QueueSubmit2) {
        std::vector<VkSemaphoreSubmitInfo> w_infos;
        w_infos.reserve(waits.size() + 1);
        if (upload_sem && upload_sem_val > new_upload_waited) {
            w_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, upload_sem, upload_sem_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
            new_upload_waited = upload_sem_val;
        }
        if (!sq_override) {
            for (const auto& w : waits) {
                VkSemaphore s = lookup(sems, w.sem_id);
                if (!s) continue;
                if (!w.is_timeline) {
                    if (bin_sem_gpu_signaled.count(w.sem_id) == 0u) continue;
                    consumed_bin_waits.push_back(w.sem_id);
                }
                w_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, s,
                                   w.is_timeline ? w.value : 0ull,
                                   w.stage_mask ? (VkPipelineStageFlags2)w.stage_mask : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
            }
        }
        std::vector<VkCommandBufferSubmitInfo> cb_infos(rec_cbs.size());
        for (size_t i = 0; i < rec_cbs.size(); ++i) {
            cb_infos[i] = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, rec_cbs[i], 0};
        }
        std::vector<VkSemaphoreSubmitInfo> s_infos;
        s_infos.reserve(sigs.size() + 1);
        if (lane_done_sem[lane] && cand_lane_val > 0) {
            s_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, lane_done_sem[lane], cand_lane_val, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
        }
        for (const auto& sg : sigs) {
            if (sq_override && !sg.is_timeline) continue;
            VkSemaphore s = lookup(sems, sg.sem_id);
            if (!s) continue;
            if (!sg.is_timeline) produced_bin_sigs.push_back(sg.sem_id);
            s_infos.push_back({VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, s,
                               sg.is_timeline ? sg.value : 0ull,
                               sg.stage_mask ? (VkPipelineStageFlags2)sg.stage_mask : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
        }
        VkSubmitInfo2 si2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0,
            (uint32_t)w_infos.size(), w_infos.empty() ? nullptr : w_infos.data(),
            (uint32_t)cb_infos.size(), cb_infos.empty() ? nullptr : cb_infos.data(),
            (uint32_t)s_infos.size(), s_infos.empty() ? nullptr : s_infos.data()};
        sr = QueueSubmit2(q_slots[lane], 1, &si2, ms.fence);
    } else {
        std::vector<VkSemaphore> w_sems, s_sems;
        std::vector<uint64_t> w_vals, s_vals;
        std::vector<VkPipelineStageFlags> w_stages;
        if (upload_sem && upload_sem_val > new_upload_waited) {
            w_sems.push_back(upload_sem); w_vals.push_back(upload_sem_val);
            w_stages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            new_upload_waited = upload_sem_val;
        }
        if (!sq_override) {
            for (const auto& w : waits) {
                VkSemaphore s = lookup(sems, w.sem_id);
                if (!s) continue;
                if (!w.is_timeline) {
                    if (bin_sem_gpu_signaled.count(w.sem_id) == 0u) continue;
                    consumed_bin_waits.push_back(w.sem_id);
                }
                w_sems.push_back(s); w_vals.push_back(w.is_timeline ? w.value : 0ull);
                VkPipelineStageFlags st = (VkPipelineStageFlags)(w.stage_mask & 0xFFFFu);
                w_stages.push_back(st ? st : (VkPipelineStageFlags)VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            }
        }
        if (lane_done_sem[lane] && cand_lane_val > 0) {
            s_sems.push_back(lane_done_sem[lane]); s_vals.push_back(cand_lane_val);
        }
        for (const auto& sg : sigs) {
            if (sq_override && !sg.is_timeline) continue;
            VkSemaphore s = lookup(sems, sg.sem_id);
            if (!s) continue;
            if (!sg.is_timeline) produced_bin_sigs.push_back(sg.sem_id);
            s_sems.push_back(s); s_vals.push_back(sg.is_timeline ? sg.value : 0ull);
        }
        VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, nullptr,
            (uint32_t)w_vals.size(), w_vals.empty() ? nullptr : w_vals.data(),
            (uint32_t)s_vals.size(), s_vals.empty() ? nullptr : s_vals.data()};
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, &tsi,
            (uint32_t)w_sems.size(), w_sems.empty() ? nullptr : w_sems.data(), w_stages.empty() ? nullptr : w_stages.data(),
            (uint32_t)rec_cbs.size(), rec_cbs.empty() ? nullptr : rec_cbs.data(),
            (uint32_t)s_sems.size(), s_sems.empty() ? nullptr : s_sems.data()};
        sr = QueueSubmit(q_slots[lane], 1, &si, ms.fence);
    }
    prof_submit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st0).count();
    stat_mq_submits++;
    stat_batches_submitted++;
    if (sr == VK_SUCCESS) {
        for (uint64_t id : consumed_bin_waits) bin_sem_gpu_signaled.erase(id);
        for (uint64_t id : produced_bin_sigs) bin_sem_gpu_signaled.insert(id);
        last_upload_waited[lane] = new_upload_waited;
        if (cand_lane_val > 0) lane_done_val[lane] = cand_lane_val;
        // Single-writer staging retirement: inline uploads on lane 0 retire on lane_done_sem[0] (NEVER multi-writer upload_sem!)
        if (inline_had_staging && lane_done_sem[lane] && cand_lane_val > 0) {
            staging_inflight.push_back({lane_done_sem[lane], cand_lane_val, inline_staging_end});
        }
        if (cand_lane_val > 0) {
            std::vector<SmClSemOpV2> dag_w, dag_s;
            if (!sq_override) {
                for (const auto& w : waits) {
                    if (!lookup(sems, w.sem_id)) continue;
                    if (!w.is_timeline && std::find(consumed_bin_waits.begin(), consumed_bin_waits.end(), w.sem_id) == consumed_bin_waits.end()) continue;
                    dag_w.push_back(w);
                }
            }
            for (const auto& sg : sigs) {
                if (sq_override && !sg.is_timeline) continue;
                if (lookup(sems, sg.sem_id)) dag_s.push_back(sg);
            }
            dag_tracker.on_submit(lane, cand_lane_val, dag_w, dag_s);
            hazard_tracker.record_opaque_read(lane, cand_lane_val);
        }
        if (lane < 3u && cand_lane_val > 0) {
            auto& ld = last_lane_sub[lane];
            ld.kind = "batch"; ld.val = cand_lane_val; ld.mq_seq = stat_mq_submits; ld.sparse_seq = stat_sparse_binds;
            ld.n_subs = 1; ld.n_cbs = (uint32_t)rec_cbs.size();
            ld.waits.clear(); ld.sigs.clear();
            if (upload_sem && new_upload_waited > prev_upload_waited)
                ld.waits.push_back({upload_sem, 0, new_upload_waited, 1});
            for (const auto& w : waits) ld.waits.push_back({lookup(sems, w.sem_id), w.sem_id, w.value, w.is_timeline ? (uint8_t)1 : (uint8_t)0});
            for (const auto& sg : sigs) ld.sigs.push_back({lookup(sems, sg.sem_id), sg.sem_id, sg.value, sg.is_timeline ? (uint8_t)1 : (uint8_t)0});
        }
        ms.lane_seq = cand_lane_val;
        mq_inflight[lane].push_back(std::move(ms));
    } else {
        stat_submit_fail++;
        sync_faulted = true;
        if (stat_submit_fail <= 5) {
            fprintf(stderr, "[replay] ERROR: submit_mq_batch(lane=%u, cbs=%zu, w=%zu, s=%zu) r=%d\n",
                    (unsigned)lane, rec_cbs.size(), waits.size(), sigs.size(), (int)sr);
        }
        if (sr == VK_ERROR_DEVICE_LOST) device_lost = true;
        if (ms.cp && ResetCommandPool) ResetCommandPool(dev, ms.cp, 0);
        mq_free[lane].push_back(std::move(ms));
    }
    static bool wait_every_mq = (getenv("SMRAST_MQ_WAIT_EVERY_SUBMIT") != nullptr && atoi(getenv("SMRAST_MQ_WAIT_EVERY_SUBMIT")) != 0);
    if ((sync_mode || wait_every_mq) && !device_lost) {
        wait_resolved_mq_lanes();
    }
}

bool VkReplayEngine::dump_present_ppm(uint64_t rec_img, uint32_t w, uint32_t h, VkFormat fmt, const std::string& out_path, double& out_mean) {
    if (!seen_mq || sync_mode || schedule_single_queue) flush_pending_cbs();
    VkImage im = lookup(imgs, rec_img);
    if (!im || w == 0 || h == 0) {
        fprintf(stderr, "[replay] WARN: dump_present_ppm skipped rec_img=0x%llx im=%p %ux%u\n",
                (unsigned long long)rec_img, (void*)im, w, h);
        return false;
    }
    const size_t bpp = (fmt == VK_FORMAT_R16G16B16A16_SFLOAT) ? 8u : 4u;
    const VkDeviceSize bytes = (VkDeviceSize)w * (VkDeviceSize)h * (VkDeviceSize)bpp;
    // Use dedicated present_rb (NEVER touches asset rb_ring_idx / rb_ring[2]; N01!)
    if (!ensure_present_readback(bytes)) {
        fprintf(stderr, "[replay] WARN: dump_present_ppm ensure_present_readback(%llu) failed\n",
                (unsigned long long)bytes);
        return false;
    }

    auto record_readback = [&](VkCommandBuffer cbuf) {
        VkImageLayout cur_lay = get_img_layout_subres(im, 0u, 0u, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
        if (cur_lay != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            VkImageMemoryBarrier to_src{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                cur_lay, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im,
                {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &to_src);
        }
        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {w, h, 1};
        CmdCopyImageToBuffer(cbuf, im, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, present_rb.buf, 1, &reg);
        if (cur_lay != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
            VkImageMemoryBarrier restore{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cur_lay,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, im,
                {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               0, 0, nullptr, 0, nullptr, 1, &restore);
        }
    };
    if (seen_mq && !schedule_single_queue && WaitSemaphores && upload_sem) {
        auto ticket = submit_mq_upload_cmd(record_readback, /*wait_all_lanes=*/true);
        if (!ticket) return false;
        uint64_t tv = *ticket;
        VkSemaphoreWaitInfo swi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &upload_sem, &tv};
        VkResult wr = WaitSemaphores(dev, &swi, 10000000000ull);
        if (wr != VK_SUCCESS) {
            sync_faulted = true;
            fprintf(stderr, "[replay] ERROR: dump_present_ppm WaitSemaphores r=%d\n", (int)wr);
            if (wr == VK_ERROR_DEVICE_LOST) device_lost = true;
            return false;
        }
    } else {
        ResetCommandBuffer(aux_cb, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        BeginCommandBuffer(aux_cb, &bi);
        debug_label_begin(aux_cb, "smrast/present_readback", 0.2f, 0.9f, 0.4f);
        record_readback(aux_cb);
        debug_label_end(aux_cb);
        EndCommandBuffer(aux_cb);
        if (submit_aux_cb_wait(q) != VK_SUCCESS) return false;
    }

    const uint8_t* p = present_rb.ptr;
    double sum = 0.0;
    if (bpp == 4u) {
        for (size_t i = 0; i < (size_t)w * h; ++i) sum += (p[i*4] + p[i*4+1] + p[i*4+2]) / 3.0;
    }
    out_mean = sum / (double)((size_t)w * h);
    const size_t copy_bytes = (size_t)bytes;
    std::vector<uint8_t> raw_copy(p, p + copy_bytes);
    tap_writer.enqueue_ppm_from_rgba(out_path, w, h, (uint32_t)fmt, std::move(raw_copy));
    return true;
}

bool VkReplayEngine::export_gop_checkpoint(const std::string& path, uint64_t fid, std::string* err_out) {
    if (!drain_all_gpu()) {
        if (err_out) *err_out = "drain_all_gpu failed before checkpoint export";
        return false;
    }
    ReplayCheckpoint ckpt{};
    ckpt.frame_id = fid;
    ckpt.generation = 2u;
    ckpt.trace_digest_sha256 = !trace_content_sha256.empty() ? trace_content_sha256 : active_trace_dir;
    ckpt.backend_fingerprint = active_device_name;

    if (init_watermark_recorded) {
        uint64_t delta = post_init_lifecycle_ops;
        auto diff = [](size_t a, size_t b) -> uint64_t { return (a > b) ? (a - b) : (b - a); };
        const uint64_t wm_diff = diff(mems.size(), init_watermark_mems)
                               + diff(bufs.size(), init_watermark_bufs)
                               + diff(imgs.size(), init_watermark_imgs)
                               + diff(pipes.size(), init_watermark_pipes)
                               + diff(dss.size(), init_watermark_dss);
        if (wm_diff > delta) delta = wm_diff;
        ckpt.post_init_object_count = delta;
        ckpt.has_post_init_dynamic_objects = (delta > 0u);
    }

    std::vector<uint64_t> sorted_mids;
    sorted_mids.reserve(mem_shadows.size());
    for (const auto& kv : mem_shadows) sorted_mids.push_back(kv.first);
    std::sort(sorted_mids.begin(), sorted_mids.end());
    for (uint64_t mid : sorted_mids) {
        const auto& bytes = mem_shadows[mid];
        CheckpointMemEntry ent{};
        ent.mem_id = mid;
        ent.bytes = bytes;
        ckpt.memories.push_back(std::move(ent));
    }

    // Export BDA relocation table
    for (const auto& br : bda_reloc.ranges()) {
        CheckpointBdaEntry be{};
        be.rec_bda = br.rec_start;
        be.size = (br.rec_end > br.rec_start) ? (br.rec_end - br.rec_start) : 0u;
        be.live_bda = br.live_start;
        ckpt.bda_relocs.push_back(be);
    }

    // Export tracked VkImage subresource layouts (reverse-mapped to recorded img_id)
    std::unordered_map<VkImage, uint64_t> live_img_to_rec;
    live_img_to_rec.reserve(imgs.size());
    for (const auto& kv : imgs) {
        if (kv.second != VK_NULL_HANDLE) live_img_to_rec[kv.second] = kv.first;
    }
    layout_tracker.for_each_tracked_layout([&](VkImage im, uint32_t mip, uint32_t lay, VkImageLayout ly) {
        auto it = live_img_to_rec.find(im);
        if (it == live_img_to_rec.end()) return;
        CheckpointLayoutEntry le{};
        le.img_id = it->second;
        le.mip = mip;
        le.layer = lay;
        le.vk_layout = static_cast<uint32_t>(ly);
        ckpt.image_layouts.push_back(le);
    });
    std::sort(ckpt.image_layouts.begin(), ckpt.image_layouts.end(), [](const auto& a, const auto& b) {
        if (a.img_id != b.img_id) return a.img_id < b.img_id;
        if (a.mip != b.mip) return a.mip < b.mip;
        return a.layer < b.layer;
    });

    for (uint8_t l = 0; l < 3u; ++l) {
        ckpt.timeline_sems.push_back({static_cast<uint64_t>(l), lane_done_val[l]});
    }
    ckpt.timeline_sems.push_back({3ull, upload_sem_val});
    return save_replay_checkpoint(path, ckpt, err_out);
}

bool VkReplayEngine::restore_gop_checkpoint(const std::string& path, uint64_t& out_fid, std::string* err_out,
                                            bool allow_partial_checkpoint) {
    ReplayCheckpoint ckpt{};
    if (!load_replay_checkpoint(path, ckpt, err_out)) return false;
    // R3-17: Verify trace content digest BEFORE restoring so cross-trace checkpoints (e.g. Paris -> Iga) fail closed!
    if (!trace_content_sha256.empty() && !ckpt.trace_digest_sha256.empty() &&
        ckpt.trace_digest_sha256 != trace_content_sha256) {
        if (err_out) {
            *err_out = "checkpoint trace_digest mismatch (ckpt=" + ckpt.trace_digest_sha256 +
                       " current=" + trace_content_sha256 + "); refusing cross-trace restore";
        }
        return false;
    }
    if ((ckpt.version < 2u || ckpt.has_post_init_dynamic_objects) && !allow_partial_checkpoint) {
        if (err_out) {
            *err_out = "checkpoint at fid=" + std::to_string(ckpt.frame_id) +
                       " (v" + std::to_string(ckpt.version) + ", post_init_ops=" +
                       std::to_string(ckpt.post_init_object_count) +
                       ") cannot safely skip post-init Vulkan object creation; "
                       "refusing partial restore (replay from init.smcl or pass --allow-partial-checkpoint)";
        }
        return false;
    }
    // Verify EVERY checkpoint memory ID exists in the restored live registry before mutating state!
    for (const auto& ent : ckpt.memories) {
        if (!ent.bytes.empty() && !mems.count(ent.mem_id)) {
            if (err_out) {
                *err_out = "checkpoint references missing mem_id=" + std::to_string(ent.mem_id) +
                           " not created by init.smcl; refusing incomplete restore";
            }
            return false;
        }
    }
    if (!drain_all_gpu()) {
        if (err_out) *err_out = "drain_all_gpu failed before checkpoint restore";
        return false;
    }
    for (const auto& ent : ckpt.memories) {
        if (!ent.bytes.empty()) {
            apply_host_mem_write(ent.mem_id, 0u, ent.bytes.data(), ent.bytes.size());
        }
    }
    for (const auto& le : ckpt.image_layouts) {
        auto iit = imgs.find(le.img_id);
        if (iit != imgs.end() && iit->second != VK_NULL_HANDLE) {
            VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, le.mip, 1u, le.layer, 1u};
            layout_tracker.set_range(iit->second, r, static_cast<VkImageLayout>(le.vk_layout));
        }
    }
    out_fid = ckpt.frame_id;
    return true;
}

} // namespace smrast::replay
