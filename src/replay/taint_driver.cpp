// Part of libsmrast_replay (taint_driver)
#include "smrast/replay/replay_engine.h"

namespace smrast::replay {

bool VkReplayEngine::taint_buf_is_device_local(uint64_t bid) const {
    auto bit = buf_bind_mem.find(bid);
    if (bit == buf_bind_mem.end()) return false;
    return mapped_ptrs.count(bit->second.mem_id) == 0u;
}

uint32_t VkReplayEngine::taint_resolve_raw_buf_asset(uint64_t bid, uint64_t off, uint64_t rng) {
    if (!bid || (asset_index.empty() && !smas02_index.is_open())) return 0u;
    const uint64_t ver = get_buf_content_ver(bid);
    const RawBufCacheKey ck{bid, off, rng, ver};
    auto cit = taint_raw_buf_cache.find(ck);
    if (cit != taint_raw_buf_cache.end()) return cit->second;
    size_t avail = 0u;
    const uint8_t* sp = get_buf_cpu_bytes(bid, avail);
    if (!sp || off >= avail) return 0u; // Do not cache misses before COPY_BUF uploads data
    // Clamp VK_WHOLE_SIZE to the VkBuffer logical size (Section 4.3.G)
    auto bsit = buf_sizes.find(bid);
    const uint64_t logical_lim = (bsit != buf_sizes.end()) ? std::min<uint64_t>(avail, bsit->second) : static_cast<uint64_t>(avail);
    if (off >= logical_lim) return 0u;
    uint64_t eff_rng = (rng == VK_WHOLE_SIZE || rng == 0ull) ? (logical_lim - off) : rng;
    if (eff_rng < 16ull || eff_rng > logical_lim - off) return 0u;
    const uint64_t h = sm_asset_hash_raw_buf(sp + off, static_cast<size_t>(eff_rng));
    uint32_t aid = 0u;
    if (smas02_index.is_open()) {
        const auto r = smas02_index.lookup(h, SmAssetFingerprintKind::RawBufV1);
        if (r.found && r.cand_count == 1u && r.first_asset_id != 0u) aid = r.first_asset_id;
    }
    if (aid == 0u && !asset_index.empty()) aid = asset_index.lookup_ib(h);
    taint_raw_buf_cache[ck] = aid;
    return aid;
}

uint32_t VkReplayEngine::taint_alloc_buf_pages(uint64_t bid) {
    if (!bid) return 0u;
    auto it = taint_buf_base_page.find(bid);
    if (it != taint_buf_base_page.end()) return it->second;
    auto sit = buf_sizes.find(bid);
    if (sit == buf_sizes.end() || sit->second < 256ull) return 0u;
    const uint64_t np = (sit->second + 4095ull) >> 12u;
    if (np == 0ull || np >= (uint64_t)taint_pages_cap || taint_next_page + np > (uint64_t)taint_pages_cap) {
        stat_taint_page_overflow++;
        return 0u;
    }
    const uint32_t base = taint_next_page;
    taint_next_page += (uint32_t)np;
    taint_buf_base_page[bid] = base;
    return base;
}

void VkReplayEngine::taint_sync_buf_slot(uint32_t slot, const SmDsBufBinding& b) {
    if (!taint_ready || !taint_ds_ptr || slot >= taint_ds_cap) return;
    const size_t widx = (size_t)slot * 2u;
    const uint32_t prev = taint_ds_ptr[widx];
    uint32_t val = 0u;
    uint32_t sub_off = 0u;
    if (b.buf_id) {
        const uint32_t aid = taint_resolve_raw_buf_asset(b.buf_id, b.off, b.rng);
        if (aid != 0u) {
            val = 0x80000000u | (aid & 0x7FFFFFFFu);
        } else if (taint_buf_is_device_local(b.buf_id)) {
            const uint32_t base = taint_alloc_buf_pages(b.buf_id);
            if (base != 0u) {
                const uint64_t pg = (uint64_t)base + (b.off >> 12u);
                if (pg > 0ull && pg < (uint64_t)taint_pages_cap) {
                    val = (uint32_t)pg;
                    sub_off = (uint32_t)(b.off & 4095ull);
                }
            }
        }
    }
    taint_ds_ptr[widx + 0u] = val;
    taint_ds_ptr[widx + 1u] = sub_off;
    const bool was_st = (prev & 0x80000000u) != 0u;
    const bool now_st = (val & 0x80000000u) != 0u;
    if (!was_st && now_st) {
        taint_static_buf_hits++;
        taint_static_slot_set.insert(slot);
        taint_static_slots_dirty = true;
    } else if (was_st && !now_st) {
        if (taint_static_buf_hits > 0u) taint_static_buf_hits--;
        taint_static_slot_set.erase(slot);
        taint_static_slots_dirty = true;
    }
}

void VkReplayEngine::taint_sync_img_slot(uint32_t slot, uint64_t view_id) {
    if (!taint_ready || !taint_img_lut_ptr || slot >= taint_img_lut_cap) return;
    uint32_t* dst = taint_img_lut_ptr + (size_t)slot * 4u;
    if (view_id) {
        auto v2i = view_to_img_id.find(view_id);
        if (v2i != view_to_img_id.end()) {
            auto sit = taint_img_slices.find(v2i->second);
            if (sit != taint_img_slices.end() && sit->second.base_word != 0u) {
                if (dst[0] == 0u) taint_img_lut_dirty_slots.push_back(slot);
                dst[0] = sit->second.base_word;
                dst[1] = sit->second.w;
                dst[2] = sit->second.h;
                dst[3] = 0u;
                return;
            }
        }
    }
    if (dst[0] != 0u) { dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u; }
}

void VkReplayEngine::taint_broadcast_img_slice(uint64_t img_id, const TaintImgSlice& sl) {
    if (!taint_ready || !taint_img_lut_ptr || !img_id) return;
    for (uint64_t dsid : taint_bound_ds_ids) {
        auto dit = ds_img_views.find(dsid);
        if (dit == ds_img_views.end()) continue;
        for (const auto& bkv : dit->second) {
            const auto& vec = bkv.second;
            const size_t n = std::min<size_t>(vec.size(), taint_img_lut_cap);
            for (size_t s = 0u; s < n; ++s) {
                const uint64_t vid = vec[s];
                if (!vid) continue;
                auto v2i = view_to_img_id.find(vid);
                if (v2i != view_to_img_id.end() && v2i->second == img_id) {
                    uint32_t* dst = taint_img_lut_ptr + s * 4u;
                    if (sl.base_word != 0u && dst[0] == 0u) taint_img_lut_dirty_slots.push_back((uint32_t)s);
                    dst[0] = sl.base_word;
                    dst[1] = sl.w;
                    dst[2] = sl.h;
                    dst[3] = 0u;
                }
            }
        }
    }
}

void VkReplayEngine::taint_assign_img_slice(uint64_t img_id, const TaintImgSlice& sl) {
    if (!img_id || sl.base_word == 0u) return;
    auto prev = taint_img_slices.find(img_id);
    if (prev != taint_img_slices.end()) {
        if (prev->second.base_word == sl.base_word && prev->second.w == sl.w && prev->second.h == sl.h) return;
        auto rit = taint_slice_ref_cnt.find(prev->second.base_word);
        if (rit != taint_slice_ref_cnt.end() && rit->second > 0u) rit->second--;
    }
    taint_img_slices[img_id] = sl;
    taint_slice_ref_cnt[sl.base_word]++;
    taint_broadcast_img_slice(img_id, sl);
}

VkReplayEngine::TaintImgSlice VkReplayEngine::taint_ensure_img_slice(uint64_t img_id) {
    if (!img_id || !taint_ready) return {};
    auto it = taint_img_slices.find(img_id);
    if (it != taint_img_slices.end()) return it->second;
    auto imit = img_metas.find(img_id);
    if (imit == img_metas.end()) return {};
    const uint32_t w = imit->second.w, h = imit->second.h;
    if (w == 0u || h == 0u || w > 8192u || h > 8192u) return {};
    const uint64_t n = (uint64_t)w * (uint64_t)h;
    if (taint_next_img_word + n > (uint64_t)taint_img_prov_words) {
        stat_taint_img_overflow++;
        return {};
    }
    TaintImgSlice sl{taint_next_img_word, w, h};
    taint_next_img_word += (uint32_t)n;
    if (taint_next_img_word > taint_prev_max_img_word) taint_prev_max_img_word = taint_next_img_word;
    taint_assign_img_slice(img_id, sl);
    return sl;
}

void VkReplayEngine::taint_on_img_clear(VkCommandBuffer cb, uint64_t img_id, bool active_cr, const VkConditionalRenderingBeginInfoEXT* cur_cr) {
    if (!taint_ready || !img_id) return;
    auto it = taint_img_slices.find(img_id);
    if (it == taint_img_slices.end() || it->second.base_word == 0u) return;
    const TaintImgSlice sl = it->second;
    auto rit = taint_slice_ref_cnt.find(sl.base_word);
    const uint32_t rc = (rit != taint_slice_ref_cnt.end()) ? rit->second : 1u;
    if (rc <= 1u) {
        if (active_cr && CmdEndConditionalRenderingEXT) CmdEndConditionalRenderingEXT(cb);
        const VkDeviceSize off = (VkDeviceSize)sl.base_word * 4ull;
        const VkDeviceSize sz  = (VkDeviceSize)sl.w * (VkDeviceSize)sl.h * 4ull;
        CmdFillBuffer(cb, taint_img_prov_buf, off, sz, 0u);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                           0, 1, &mb, 0, nullptr, 0, nullptr);
        if (active_cr && CmdBeginConditionalRenderingEXT) CmdBeginConditionalRenderingEXT(cb, cur_cr);
    } else {
        // Copy-on-write detach: sibling attachments keep their intact provenance slice!
        rit->second--;
        taint_img_slices.erase(it);
        taint_dirty_imgs.erase(img_id);
        taint_broadcast_img_slice(img_id, {0u, 0u, 0u});
    }
}

void VkReplayEngine::taint_sync_bound_ds(uint64_t dsid) {
    if (!taint_ready || !dsid) return;
    auto bit = ds_bufs.find(dsid);
    if (bit != ds_bufs.end()) {
        for (const auto& bkv : bit->second) {
            const auto& vec = bkv.second;
            const size_t n = std::min<size_t>(vec.size(), taint_ds_cap);
            for (size_t s = 0u; s < n; ++s) {
                if (vec[s].buf_id) taint_sync_buf_slot((uint32_t)s, vec[s]);
            }
        }
    }
    auto iit = ds_img_views.find(dsid);
    if (iit != ds_img_views.end()) {
        for (const auto& bkv : iit->second) {
            const auto& vec = bkv.second;
            const size_t n = std::min<size_t>(vec.size(), taint_img_lut_cap);
            for (size_t s = 0u; s < n; ++s) {
                if (vec[s]) taint_sync_img_slot((uint32_t)s, vec[s]);
            }
        }
    }
}

bool VkReplayEngine::ensure_taint_buffers() {
    if (taint_ready) return true;
    if (taint_failed || !tap_cfg.asset_mrt_enabled || (asset_index.empty() && !smas02_index.is_open()) ||
        !has_bda || !GetBufferDeviceAddress || !CmdFillBuffer || !CmdUpdateBuffer) {
        return false;
    }
    // Budgeted lazy provenance sizing (P2-04): default 24 MiB (vs legacy 292 MiB = 12.2x VRAM savings)
    uint64_t budget_mb = 24ull;
    if (const char* env_b = getenv("SMRAST_TAINT_BUDGET_MB")) {
        unsigned long long v = strtoull(env_b, nullptr, 10);
        if (v >= 16ull && v <= 1024ull) budget_mb = v;
    }
    const uint64_t scale = std::max<uint64_t>(1ull, std::min<uint64_t>(4ull, budget_mb / 64ull));
    taint_ds_cap      = static_cast<uint32_t>(262144ull * scale);   // 2..8 MiB
    taint_pages_cap   = static_cast<uint32_t>(1048576ull * scale);  // 4..16 MiB (4..16 GB GPU SSBO space)
    taint_img_lut_cap = static_cast<uint32_t>(262144ull * scale);   // 4..16 MiB
    const uint64_t fixed_bytes = static_cast<uint64_t>(taint_ds_cap) * 8ull
                               + static_cast<uint64_t>(taint_pages_cap) * 4ull
                               + static_cast<uint64_t>(taint_img_lut_cap) * 16ull;
    const uint64_t total_bytes = budget_mb * 1024ull * 1024ull;
    const uint64_t prov_bytes = (total_bytes > fixed_bytes + 4ull * 1024ull * 1024ull)
        ? (total_bytes - fixed_bytes) : (4ull * 1024ull * 1024ull);
    taint_img_prov_words = static_cast<uint32_t>(std::min<uint64_t>(prov_bytes / 4ull, 268435456ull));
    auto make_bda_buf = [&](VkDeviceSize bytes, VkBufferUsageFlags usage, bool host_vis,
                            VkBuffer& out_b, VkDeviceMemory& out_m, uint32_t** out_ptr, uint64_t& out_bda) -> bool {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bytes,
            usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        if (CreateBuffer(dev, &bci, nullptr, &out_b) != VK_SUCCESS) return false;
        VkMemoryRequirements mr{};
        GetBufferMemoryRequirements(dev, out_b, &mr);
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
        VkMemoryPropertyFlags mpf = host_vis
            ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
            : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, mr.size, find_mem_type(mr.memoryTypeBits, mpf)};
        if (AllocateMemory(dev, &mai, nullptr, &out_m) != VK_SUCCESS) return false;
        if (BindBufferMemory(dev, out_b, out_m, 0) != VK_SUCCESS) return false;
        if (out_ptr) {
            void* p = nullptr;
            if (MapMemory(dev, out_m, 0, bytes, 0, &p) != VK_SUCCESS || !p) return false;
            std::memset(p, 0, (size_t)bytes);
            *out_ptr = reinterpret_cast<uint32_t*>(p);
        }
        VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, out_b};
        out_bda = GetBufferDeviceAddress(dev, &ai);
        return out_bda != 0ull;
    };
    if (!make_bda_buf((VkDeviceSize)taint_ds_cap * 8ull,
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true,
                      taint_ds_buf, taint_ds_mem, &taint_ds_ptr, taint_ds_bda) ||
        !make_bda_buf((VkDeviceSize)taint_pages_cap * 4ull,
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false,
                      taint_pages_buf, taint_pages_mem, nullptr, taint_pages_bda) ||
        !make_bda_buf((VkDeviceSize)taint_img_lut_cap * 16ull,
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true,
                      taint_img_lut_buf, taint_img_lut_mem, &taint_img_lut_ptr, taint_img_lut_bda) ||
        !make_bda_buf((VkDeviceSize)taint_img_prov_words * 4ull,
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false,
                      taint_img_prov_buf, taint_img_prov_mem, nullptr, taint_img_prov_bda) ||
        !make_bda_buf(16ull,
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false,
                      taint_cur_out_rt_buf, taint_cur_out_rt_mem, nullptr, taint_cur_out_rt_bda)) {
        taint_failed = true;
        return false;
    }
    taint_ready = true;
    taint_prev_max_img_word = taint_img_prov_words;
    for (uint64_t dsid : taint_bound_ds_ids) taint_sync_bound_ds(dsid);
    printf("[smrast_replay --tap] BDA Render-Graph Taint ready (budget=%llu MiB, ds=%u, pages=%u, img_lut=%u, img_prov_words=%u): ds=0x%llx pages=0x%llx img_lut=0x%llx img_prov=0x%llx static_buf_hits=%u dyn_bufs=%zu\n",
           (unsigned long long)budget_mb, taint_ds_cap, taint_pages_cap, taint_img_lut_cap, taint_img_prov_words,
           (unsigned long long)taint_ds_bda, (unsigned long long)taint_pages_bda,
           (unsigned long long)taint_img_lut_bda, (unsigned long long)taint_img_prov_bda,
           taint_static_buf_hits, taint_buf_base_page.size());
    return true;
}

void VkReplayEngine::taint_begin_frame() {
    if (!ensure_taint_buffers()) return;
    for (uint32_t s : taint_img_lut_dirty_slots) {
        if (s < taint_img_lut_cap) {
            uint32_t* p = taint_img_lut_ptr + (size_t)s * 4u;
            p[0] = 0u; p[1] = 0u; p[2] = 0u; p[3] = 0u;
        }
    }
    taint_img_lut_dirty_slots.clear();
    taint_img_slices.clear();
    taint_slice_ref_cnt.clear();
    taint_dirty_gpu_bufs.clear();
    taint_dirty_imgs.clear();
    taint_next_img_word = 1u;

    // Non-draining async clear (P0-07): on MQ traces, submit taint table clears via upload queue
    // so all subsequent frame submits automatically order after `upload_sem` with ZERO QueueWaitIdle/drain!
    const VkDeviceSize clear_pg_bytes = std::min<VkDeviceSize>(
        (VkDeviceSize)taint_pages_cap * 4ull,
        std::max<VkDeviceSize>(4096ull, ((VkDeviceSize)taint_next_page + 64ull) * 4ull));
    const VkDeviceSize clear_img_bytes = std::min<VkDeviceSize>(
        (VkDeviceSize)taint_img_prov_words * 4ull,
        std::max<VkDeviceSize>(4096ull, (VkDeviceSize)taint_prev_max_img_word * 4ull));
    taint_prev_max_img_word = 1u;
    auto emit_taint_clears = [&](VkCommandBuffer cbuf) {
        CmdFillBuffer(cbuf, taint_pages_buf, 0, clear_pg_bytes, 0u);
        CmdFillBuffer(cbuf, taint_img_prov_buf, 0, clear_img_bytes, 0u);
        CmdFillBuffer(cbuf, taint_cur_out_rt_buf, 0, 16ull, 0u);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        CmdPipelineBarrier(cbuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    };
    if (seen_mq && !schedule_single_queue) {
        submit_mq_upload_cmd(emit_taint_clears);
    } else {
        ResetCommandBuffer(aux_cb, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        BeginCommandBuffer(aux_cb, &bi);
        emit_taint_clears(aux_cb);
        EndCommandBuffer(aux_cb);
        (void)submit_aux_cb_wait(q_slots[0]);
    }
}

const VkReplayEngine::TaintPipeReflect& VkReplayEngine::taint_get_comp_reflect(uint64_t pipe_id) {
    auto& tr = taint_pipe_reflects[pipe_id];
    if (tr.ready) return tr;
    tr.ready = true;
    auto sit = tap_saved_comp_pipes.find(pipe_id);
    if (sit == tap_saved_comp_pipes.end()) {
        (void)resolve_pipe(pipe_id);
        sit = tap_saved_comp_pipes.find(pipe_id);
    }
    if (sit == tap_saved_comp_pipes.end()) return tr;
    const LazyPipeRec& rec = sit->second;
    Cursor c{rec.payload.data(), rec.payload.size(), 0, true};
    (void)c.u64(); (void)c.u64();
    uint64_t rec_mid = c.u64();
    (void)c.str();
    uint64_t skey = (!rec.stage_spv_keys.empty()) ? rec.stage_spv_keys[0] : 0ull;
    uint8_t ext_mask = c.u8();
    if (ext_mask & 1u) {
        uint64_t h0 = c.u64(), h1 = c.u64();
        if (cur_zstd) (void)get_or_create_inline_mod(h0, h1, cur_pool_dir, *cur_zstd);
        skey = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
    }
    const std::vector<uint32_t>* spv = nullptr;
    if (skey != 0ull) {
        auto wit = inline_mod_spv_words.find(skey);
        if (wit != inline_mod_spv_words.end()) spv = &wit->second;
    }
    if (!spv && rec_mid) {
        auto wit = mod_spv_words.find(rec_mid);
        if (wit != mod_spv_words.end()) spv = &wit->second;
    }
    if (spv) tr.cs_ref = sm_spirv_reflect_taint_refs(*spv);
    return tr;
}

const VkReplayEngine::TaintPipeReflect& VkReplayEngine::taint_get_gfx_reflect(uint64_t pipe_id) {
    auto& tr = taint_pipe_reflects[pipe_id];
    if (tr.ready) return tr;
    tr.ready = true;
    auto sit = tap_saved_gfx_pipes.find(pipe_id);
    if (sit == tap_saved_gfx_pipes.end()) {
        (void)resolve_pipe(pipe_id);
        sit = tap_saved_gfx_pipes.find(pipe_id);
    }
    if (sit == tap_saved_gfx_pipes.end()) return tr;
    const LazyPipeRec& rec = sit->second;
    Cursor c{rec.payload.data(), rec.payload.size(), 0, true};
    (void)c.u64(); (void)c.u64(); (void)c.u64();
    (void)c.u32();
    uint32_t stc = c.u32();
    for (uint32_t i = 0; i < stc; ++i) {
        VkShaderStageFlagBits stg = (VkShaderStageFlagBits)c.u32();
        uint64_t rec_mid = c.u64();
        (void)c.str();
        uint64_t skey = (i < rec.stage_spv_keys.size()) ? rec.stage_spv_keys[i] : 0ull;
        uint8_t ext_mask = c.u8();
        if (ext_mask & 1u) {
            uint64_t h0 = c.u64(), h1 = c.u64();
            if (cur_zstd) (void)get_or_create_inline_mod(h0, h1, cur_pool_dir, *cur_zstd);
            skey = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
        }
        if (ext_mask & 2u) (void)c.u32();
        if (ext_mask & 4u) (void)c.u32();
        if (c.u8()) {
            uint32_t ec = c.u32(); c.bytes(ec * sizeof(VkSpecializationMapEntry));
            uint32_t dsz = c.u32(); c.bytes(dsz);
        }
        if (stg != VK_SHADER_STAGE_VERTEX_BIT && stg != VK_SHADER_STAGE_FRAGMENT_BIT) continue;
        const std::vector<uint32_t>* spv = nullptr;
        if (skey != 0ull) {
            auto wit = inline_mod_spv_words.find(skey);
            if (wit != inline_mod_spv_words.end()) spv = &wit->second;
        }
        if (!spv && rec_mid) {
            auto wit = mod_spv_words.find(rec_mid);
            if (wit != mod_spv_words.end()) spv = &wit->second;
        }
        if (spv) {
            if (stg == VK_SHADER_STAGE_VERTEX_BIT) tr.vs_ref = sm_spirv_reflect_taint_refs(*spv);
            else if (stg == VK_SHADER_STAGE_FRAGMENT_BIT) tr.fs_ref = sm_spirv_reflect_taint_refs(*spv);
        }
    }
    return tr;
}

bool VkReplayEngine::taint_eval_desc_slot(const SmSpirvDescRef& ref, uint32_t& out_slot) const {
    if (ref.pc_byte_off == 0xFFFFFFFFu) {
        out_slot = ref.delta;
        return true;
    }
    if (ref.pc_byte_off + 4u > tap_frame.cur_pc_len) return false;
    uint32_t base = 0u;
    std::memcpy(&base, tap_frame.cur_pc + ref.pc_byte_off, 4u);
    out_slot = base + ref.delta;
    return true;
}

bool VkReplayEngine::taint_has_static_slot_in_range(uint32_t lo, uint32_t hi_excl) {
    if (taint_static_slot_set.empty()) return false;
    if (taint_static_slots_dirty) {
        taint_static_slots_sorted.assign(taint_static_slot_set.begin(), taint_static_slot_set.end());
        std::sort(taint_static_slots_sorted.begin(), taint_static_slots_sorted.end());
        taint_static_slots_dirty = false;
    }
    auto it = std::lower_bound(taint_static_slots_sorted.begin(), taint_static_slots_sorted.end(), lo);
    return (it != taint_static_slots_sorted.end() && *it < hi_excl);
}

bool VkReplayEngine::taint_refs_touch_buf(const std::vector<SmSpirvDescRef>& refs, const uint64_t bound_ds[4], bool check_static, bool check_dirty_dyn) {
    if (!taint_ready || !taint_ds_ptr || refs.empty()) return false;
    for (const auto& r : refs) {
        if (r.is_image || r.is_write) continue;
        uint32_t slot = 0u;
        if (!taint_eval_desc_slot(r, slot) || slot >= taint_ds_cap) continue;
        if (!r.is_dynamic) {
            if (check_static && (taint_ds_ptr[(size_t)slot * 2u] & 0x80000000u) != 0u) return true;
            if (check_dirty_dyn && !taint_dirty_gpu_bufs.empty()) {
                for (int s = 0; s < 4; ++s) {
                    const uint64_t dsid = bound_ds[s];
                    if (!dsid) continue;
                    auto dit = ds_bufs.find(dsid);
                    if (dit == ds_bufs.end()) continue;
                    for (const auto& bkv : dit->second) {
                        if (slot < bkv.second.size() && bkv.second[slot].buf_id &&
                            taint_dirty_gpu_bufs.count(bkv.second[slot].buf_id) != 0u) return true;
                    }
                }
            }
        } else {
            const uint32_t hi = (uint32_t)std::min<uint64_t>((uint64_t)slot + 4096ull, (uint64_t)taint_ds_cap);
            if (check_static && taint_has_static_slot_in_range(slot, hi)) return true;
            if (check_dirty_dyn && !taint_dirty_gpu_bufs.empty()) {
                for (int s = 0; s < 4; ++s) {
                    const uint64_t dsid = bound_ds[s];
                    if (!dsid) continue;
                    auto dit = ds_bufs.find(dsid);
                    if (dit == ds_bufs.end()) continue;
                    for (const auto& bkv : dit->second) {
                        const auto& vec = bkv.second;
                        const size_t end = std::min<size_t>(vec.size(), hi);
                        for (size_t idx = slot; idx < end; ++idx) {
                            if (vec[idx].buf_id && taint_dirty_gpu_bufs.count(vec[idx].buf_id) != 0u) return true;
                        }
                    }
                }
            }
        }
    }
    return false;
}

void VkReplayEngine::taint_mark_ref_write_bufs_dirty(const std::vector<SmSpirvDescRef>& refs, const uint64_t bound_ds[4]) {
    if (!taint_ready || !taint_ds_ptr) return;
    for (const auto& r : refs) {
        if (r.is_image || !r.is_write) continue;
        uint32_t slot = 0u;
        if (!taint_eval_desc_slot(r, slot) || slot >= taint_ds_cap) continue;
        const uint32_t span = r.is_dynamic ? 64u : 1u;
        const uint32_t hi = (uint32_t)std::min<uint64_t>((uint64_t)slot + span, (uint64_t)taint_ds_cap);
        for (int s = 0; s < 4; ++s) {
            const uint64_t dsid = bound_ds[s];
            if (!dsid) continue;
            auto dit = ds_bufs.find(dsid);
            if (dit == ds_bufs.end()) continue;
            for (const auto& bkv : dit->second) {
                const auto& vec = bkv.second;
                const size_t end = std::min<size_t>(vec.size(), hi);
                for (size_t idx = slot; idx < end; ++idx) {
                    const uint32_t ent = taint_ds_ptr[idx * 2u];
                    if (ent != 0u && (ent & 0x80000000u) == 0u && vec[idx].buf_id != 0ull) {
                        taint_dirty_gpu_bufs.insert(vec[idx].buf_id);
                    }
                }
            }
        }
    }
}

bool VkReplayEngine::taint_refs_touch_dirty_img(const std::vector<SmSpirvDescRef>& refs, const uint64_t bound_ds[4]) const {
    if (!taint_ready || taint_dirty_imgs.empty() || refs.empty()) return false;
    for (const auto& r : refs) {
        if (!r.is_image || r.is_write) continue;
        uint32_t slot = 0u;
        if (!taint_eval_desc_slot(r, slot) || slot >= taint_img_lut_cap) continue;
        const uint32_t span = r.is_dynamic ? 64u : 1u;
        const uint32_t hi = (uint32_t)std::min<uint64_t>((uint64_t)slot + span, (uint64_t)taint_img_lut_cap);
        for (int s = 0; s < 4; ++s) {
            const uint64_t dsid = bound_ds[s];
            if (!dsid) continue;
            auto dit = ds_img_views.find(dsid);
            if (dit == ds_img_views.end()) continue;
            for (const auto& bkv : dit->second) {
                const auto& vec = bkv.second;
                const size_t end = std::min<size_t>(vec.size(), hi);
                for (size_t idx = slot; idx < end; ++idx) {
                    const uint64_t vid = vec[idx];
                    if (!vid) continue;
                    auto v2i = view_to_img_id.find(vid);
                    if (v2i != view_to_img_id.end() && taint_dirty_imgs.count(v2i->second) != 0u) return true;
                }
            }
        }
    }
    return false;
}

void VkReplayEngine::taint_ensure_ref_write_imgs_dirty(const std::vector<SmSpirvDescRef>& refs, const uint64_t bound_ds[4]) {
    if (!taint_ready) return;
    for (const auto& r : refs) {
        if (!r.is_image || !r.is_write) continue;
        uint32_t slot = 0u;
        if (!taint_eval_desc_slot(r, slot) || slot >= taint_img_lut_cap) continue;
        const uint32_t span = r.is_dynamic ? 64u : 1u;
        const uint32_t hi = (uint32_t)std::min<uint64_t>((uint64_t)slot + span, (uint64_t)taint_img_lut_cap);
        for (int s = 0; s < 4; ++s) {
            const uint64_t dsid = bound_ds[s];
            if (!dsid) continue;
            auto dit = ds_img_views.find(dsid);
            if (dit == ds_img_views.end()) continue;
            for (const auto& bkv : dit->second) {
                const auto& vec = bkv.second;
                const size_t end = std::min<size_t>(vec.size(), hi);
                for (size_t idx = slot; idx < end; ++idx) {
                    const uint64_t vid = vec[idx];
                    if (!vid) continue;
                    auto v2i = view_to_img_id.find(vid);
                    if (v2i == view_to_img_id.end()) continue;
                    const uint64_t iid = v2i->second;
                    auto imit = img_metas.find(iid);
                    if (imit != img_metas.end() && !imit->second.is_swapchain) {
                        TaintImgSlice sl = taint_ensure_img_slice(iid);
                        if (sl.base_word != 0u) taint_dirty_imgs.insert(iid);
                    }
                }
            }
        }
    }
}

int32_t VkReplayEngine::spv_max_io_location(const std::vector<uint32_t>& spv, uint32_t storage_class) {
    if (spv.size() < 5u) return -1;
    std::unordered_map<uint32_t, uint32_t> var_loc;
    std::unordered_set<uint32_t> sc_vars;
    for (size_t p = 5u; p < spv.size(); ) {
        const uint32_t wc = spv[p] >> 16u, op = spv[p] & 0xFFFFu;
        if (wc == 0u || p + wc > spv.size()) break;
        if (op == 71u /* OpDecorate */ && wc >= 4u && spv[p + 2u] == 30u /* Location */) {
            var_loc[spv[p + 1u]] = spv[p + 3u];
        } else if (op == 59u /* OpVariable */ && wc >= 4u && spv[p + 3u] == storage_class) {
            sc_vars.insert(spv[p + 2u]);
        }
        p += wc;
    }
    int32_t mx = -1;
    for (uint32_t v : sc_vars) {
        auto it = var_loc.find(v);
        if (it != var_loc.end() && (int32_t)it->second > mx) mx = (int32_t)it->second;
    }
    return mx;
}

VkPipeline VkReplayEngine::get_or_create_taint_comp_pipe(uint64_t pipe_id) {
    if (!taint_ready) return VK_NULL_HANDLE;
    auto it = taint_comp_pipes.find(pipe_id);
    if (it != taint_comp_pipes.end()) return it->second;
    auto sit = tap_saved_comp_pipes.find(pipe_id);
    if (sit == tap_saved_comp_pipes.end()) {
        (void)resolve_pipe(pipe_id);
        sit = tap_saved_comp_pipes.find(pipe_id);
        if (sit == tap_saved_comp_pipes.end()) { taint_comp_pipes[pipe_id] = VK_NULL_HANDLE; return VK_NULL_HANDLE; }
    }
    const LazyPipeRec& rec = sit->second;
    Cursor c{rec.payload.data(), rec.payload.size(), 0, true};
    (void)c.u64(); (void)c.u64();
    uint64_t rec_mid = c.u64();
    std::string nm = c.str();
    uint64_t skey = (!rec.stage_spv_keys.empty()) ? rec.stage_spv_keys[0] : 0ull;
    uint8_t ext_mask = c.u8();
    if (ext_mask & 1u) {
        uint64_t h0 = c.u64(), h1 = c.u64();
        if (cur_zstd) (void)get_or_create_inline_mod(h0, h1, cur_pool_dir, *cur_zstd);
        skey = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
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
    const std::vector<uint32_t>* orig_spv = nullptr;
    if (skey != 0ull) {
        auto wit = inline_mod_spv_words.find(skey);
        if (wit != inline_mod_spv_words.end()) orig_spv = &wit->second;
    }
    if (!orig_spv && rec_mid) {
        auto wit = mod_spv_words.find(rec_mid);
        if (wit != mod_spv_words.end()) orig_spv = &wit->second;
    }
    if (!orig_spv || !rec.pl) { taint_comp_pipes[pipe_id] = VK_NULL_HANDLE; return VK_NULL_HANDLE; }
    std::vector<uint32_t> patched = *orig_spv;
    SmSpirvTaintPatchResult pr = sm_spirv_patch_cs_ssbo_taint(patched, taint_ds_bda, taint_pages_bda, taint_ds_cap, taint_pages_cap);
    if (!pr.patched) { taint_comp_pipes[pipe_id] = VK_NULL_HANDLE; return VK_NULL_HANDLE; }
    VkShaderModule nm_mod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, patched.size() * 4u, patched.data()};
    if (CreateShaderModule(dev, &smci, nullptr, &nm_mod) != VK_SUCCESS || !nm_mod) {
        taint_comp_pipes[pipe_id] = VK_NULL_HANDLE; return VK_NULL_HANDLE;
    }
    taint_patched_mods.push_back(nm_mod);
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rsg{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, req_sg};
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, req_sg ? (const void*)&rsg : nullptr,
        st_flags, VK_SHADER_STAGE_COMPUTE_BIT, nm_mod, nm.empty() ? "main" : nm.c_str(), has_spec ? &si : nullptr};
    cpci.layout = rec.pl;
    VkPipeline tp = VK_NULL_HANDLE;
    VkResult r = CreateComputePipelines(dev, pcache, 1, &cpci, nullptr, &tp);
    if (r == VK_SUCCESS && tp) {
        taint_comp_pipes[pipe_id] = tp;
        printf("[smrast_replay --tap] BDA Taint CS pipe=0x%llx compiled (loads=%u stores=%u)\n",
               (unsigned long long)pipe_id, pr.loads_hooked, pr.stores_hooked);
        return tp;
    }
    fprintf(stderr, "[smrast_replay --tap] WARN: BDA Taint CS pipe=0x%llx compile failed r=%d\n",
            (unsigned long long)pipe_id, (int)r);
    taint_comp_pipes[pipe_id] = VK_NULL_HANDLE;
    return VK_NULL_HANDLE;
}

VkPipeline VkReplayEngine::get_or_create_taint_gfx_pipe(uint64_t pipe_id, bool want_vs, bool want_out_rt) {
    if (!taint_ready) return VK_NULL_HANDLE;
    const uint64_t key = (pipe_id * 0x9E3779B97F4A7C15ull) ^ (want_vs ? 1ull : 0ull) ^ (want_out_rt ? 2ull : 0ull);
    auto it = taint_gfx_pipes.find(key);
    if (it != taint_gfx_pipes.end()) return it->second;
    auto sit = tap_saved_gfx_pipes.find(pipe_id);
    if (sit == tap_saved_gfx_pipes.end()) {
        (void)resolve_pipe(pipe_id);
        sit = tap_saved_gfx_pipes.find(pipe_id);
        if (sit == tap_saved_gfx_pipes.end()) { taint_gfx_pipes[key] = VK_NULL_HANDLE; return VK_NULL_HANDLE; }
    }
    const LazyPipeRec& rec = sit->second;
    Cursor c{rec.payload.data(), rec.payload.size(), 0, true};
    (void)c.u64(); (void)c.u64(); (void)c.u64();
    uint32_t subp = c.u32(), stc = c.u32();
    std::vector<std::string> names(stc);
    std::vector<VkPipelineShaderStageCreateInfo> stages(stc);
    std::vector<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo> req_sgs(stc);
    std::vector<std::vector<VkSpecializationMapEntry>> spec_entries(stc);
    std::vector<std::vector<uint8_t>> spec_data(stc);
    std::vector<VkSpecializationInfo> spec_infos(stc);
    std::vector<const std::vector<uint32_t>*> stage_spvs(stc, nullptr);
    int vs_idx = -1, fs_idx = -1;
    bool is_mesh_pipe = false;
    for (uint32_t i = 0; i < stc; ++i) {
        stages[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stages[i].stage = (VkShaderStageFlagBits)c.u32();
        uint64_t rec_mid = c.u64();
        stages[i].module = (i < rec.stage_mods.size()) ? rec.stage_mods[i] : VK_NULL_HANDLE;
        names[i] = c.str();
        stages[i].pName = names[i].empty() ? "main" : names[i].c_str();
        uint64_t skey = (i < rec.stage_spv_keys.size()) ? rec.stage_spv_keys[i] : 0ull;
        uint8_t ext_mask = c.u8();
        if (ext_mask & 1u) {
            uint64_t h0 = c.u64(), h1 = c.u64();
            if (!stages[i].module && cur_zstd) stages[i].module = get_or_create_inline_mod(h0, h1, cur_pool_dir, *cur_zstd);
            skey = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
        }
        if (skey != 0ull) {
            auto wit = inline_mod_spv_words.find(skey);
            if (wit != inline_mod_spv_words.end()) stage_spvs[i] = &wit->second;
        }
        if (!stage_spvs[i] && rec_mid) {
            auto wit = mod_spv_words.find(rec_mid);
            if (wit != mod_spv_words.end()) stage_spvs[i] = &wit->second;
        }
        if (ext_mask & 2u) stages[i].flags = (VkPipelineShaderStageCreateFlags)c.u32();
        if (ext_mask & 4u) {
            req_sgs[i] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, c.u32()};
            stages[i].pNext = &req_sgs[i];
        }
        uint8_t has_spec = c.u8();
        if (has_spec) {
            uint32_t ec = c.u32(); spec_entries[i].resize(ec);
            for (uint32_t k = 0; k < ec; ++k) c.pod(spec_entries[i][k]);
            uint32_t dsz = c.u32();
            const uint8_t* dp_b = c.bytes(dsz);
            if (dp_b && dsz) spec_data[i].assign(dp_b, dp_b + dsz);
            spec_infos[i] = {ec, ec ? spec_entries[i].data() : nullptr, spec_data[i].size(), spec_data[i].empty() ? nullptr : spec_data[i].data()};
            stages[i].pSpecializationInfo = &spec_infos[i];
        }
        if (stages[i].stage == VK_SHADER_STAGE_VERTEX_BIT) vs_idx = (int)i;
        if (stages[i].stage == VK_SHADER_STAGE_FRAGMENT_BIT) fs_idx = (int)i;
        if (stages[i].stage == VK_SHADER_STAGE_MESH_BIT_EXT) is_mesh_pipe = true;
    }
    if (fs_idx < 0 || !stage_spvs[fs_idx]) { taint_gfx_pipes[key] = VK_NULL_HANDLE; return VK_NULL_HANDLE; }

    uint32_t taint_loc = 0xFFFFFFFFu;
    SmSpirvTaintPatchResult vs_res{};
    if (want_vs && vs_idx >= 0 && stage_spvs[vs_idx]) {
        const int32_t max_vo = spv_max_io_location(*stage_spvs[vs_idx], 3u /* Output */);
        const int32_t max_fi = spv_max_io_location(*stage_spvs[fs_idx], 1u /* Input */);
        const uint32_t cand_loc = (uint32_t)(std::max(max_vo, max_fi) + 1);
        std::vector<uint32_t> pvs = *stage_spvs[vs_idx];
        vs_res = sm_spirv_patch_vs_ssbo_taint(pvs, taint_ds_bda, taint_pages_bda, taint_ds_cap, taint_pages_cap, cand_loc);
        if (vs_res.patched) {
            VkShaderModule nm = VK_NULL_HANDLE;
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, pvs.size() * 4u, pvs.data()};
            if (CreateShaderModule(dev, &smci, nullptr, &nm) == VK_SUCCESS && nm) {
                stages[vs_idx].module = nm;
                taint_patched_mods.push_back(nm);
                taint_loc = cand_loc;
            }
        }
    }
    std::vector<uint32_t> pfs = *stage_spvs[fs_idx];
    SmSpirvTaintPatchResult fs_res = sm_spirv_patch_fs_rt_taint(
        pfs, taint_img_lut_bda, taint_img_prov_bda, taint_img_lut_cap, taint_img_prov_words,
        taint_loc, want_out_rt ? taint_cur_out_rt_bda : 0ull);
    if (!fs_res.patched) { taint_gfx_pipes[key] = VK_NULL_HANDLE; return VK_NULL_HANDLE; }
    VkShaderModule nm_fs = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo fs_smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, pfs.size() * 4u, pfs.data()};
    if (CreateShaderModule(dev, &fs_smci, nullptr, &nm_fs) != VK_SUCCESS || !nm_fs) {
        taint_gfx_pipes[key] = VK_NULL_HANDLE; return VK_NULL_HANDLE;
    }
    stages[fs_idx].module = nm_fs;
    taint_patched_mods.push_back(nm_fs);

    // Reconstruct exact original fixed-function pipeline state (100% identical to resolve_pipe)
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
    for (uint32_t i = 0; i < dsc; ++i) {
        VkDynamicState ds_e{}; c.pod(ds_e);
#ifdef VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME
        if (ds_e == VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT) {
            if (has_eds3_samples) dyns.push_back(ds_e);
            continue;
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
    gpci.pDynamicState = &dyn_st;
    gpci.layout = rec.pl;
    gpci.renderPass = has_dr ? VK_NULL_HANDLE : rec.rp;
    gpci.subpass = subp;
    VkPipeline tp = VK_NULL_HANDLE;
    VkResult r = gpci.layout ? CreateGraphicsPipelines(dev, pcache, 1, &gpci, nullptr, &tp) : VK_ERROR_UNKNOWN;
    if (r == VK_SUCCESS && tp) {
        taint_gfx_pipes[key] = tp;
        printf("[smrast_replay --tap] BDA Taint GFX pipe=0x%llx compiled (vs=%d[loc=%d,loads=%u] fs[reads=%u,writes=%u,out_rt=%d])\n",
               (unsigned long long)pipe_id, (int)vs_res.patched, (int)taint_loc, vs_res.loads_hooked,
               fs_res.loads_hooked, fs_res.stores_hooked, (int)want_out_rt);
        return tp;
    }
    fprintf(stderr, "[smrast_replay --tap] WARN: BDA Taint GFX pipe=0x%llx compile failed r=%d\n",
            (unsigned long long)pipe_id, (int)r);
    taint_gfx_pipes[key] = VK_NULL_HANDLE;
    return VK_NULL_HANDLE;
}

} // namespace smrast::replay
