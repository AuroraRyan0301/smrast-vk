#include <thread>
// Part of libsmrast_replay (engine_resources)
#include "smrast/replay/replay_engine.h"

namespace smrast::replay {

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
    for (int attempt = 0; attempt < 2; ++attempt) {
        const VkBufferUsageFlags uflags = (attempt == 0)
            ? (VkBufferUsageFlags)(VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
            : (VkBufferUsageFlags)VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, msz,
            uflags, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        VkBuffer ab = VK_NULL_HANDLE;
        if (CreateBuffer(dev, &bci, nullptr, &ab) == VK_SUCCESS && ab) {
            VkMemoryRequirements mr{};
            GetBufferMemoryRequirements(dev, ab, &mr);
            if ((mr.memoryTypeBits & (1u << tit->second)) && mr.size <= msz &&
                BindBufferMemory(dev, ab, mit->second, 0) == VK_SUCCESS) {
                mem_alias_bufs[mid] = ab;
                mem_alias_sizes[mid] = msz;
                if (attempt == 0) ssbo_capable_bufs.insert(ab);
                return ab;
            }
            DestroyBuffer(dev, ab, nullptr);
        }
    }
    mem_alias_failed.insert(mid);
    return VK_NULL_HANDLE;
}

void VkReplayEngine::apply_host_mem_write(uint64_t mid, uint64_t off, const uint8_t* src, size_t len) {
    if (len == 0) return;
    if (__builtin_expect(pending_ind_ib_epochs > 0u, 0)) flush_pending_ind_ib_for_mem(mid);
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
    if (!in_suspended_rp && alias && asit != mem_alias_sizes.end() && off + len <= asit->second && off + len <= mem_sizes[mid] && CmdCopyBuffer) {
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
    VkDescriptorPoolCreateFlags fl = 0u;
    if (meta.is_host_only && has_mutable_ds) {
        fl |= VK_DESCRIPTOR_POOL_CREATE_HOST_ONLY_BIT_EXT;
    } else if (meta.is_uab && has_uab) {
        fl |= VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    }
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        (has_mutable_ds && mci.mutableDescriptorTypeListCount > 0) ? (void*)&mci : nullptr,
        fl, max_sets, (uint32_t)dps.size(), dps.data()};
    VkDescriptorPool p = VK_NULL_HANDLE;
    if (CreateDescriptorPool(dev, &dpci, nullptr, &p) == VK_SUCCESS && p) {
        dp_custom_list.push_back(p);
        return p;
    }
    return VK_NULL_HANDLE;
}

VkDescriptorSet VkReplayEngine::alloc_ds(uint64_t dsl_id, uint32_t var_cnt) {
    VkDescriptorSetLayout dsl = lookup(dsls, dsl_id);
    if (!dsl) { stat_ds_fail++; return VK_NULL_HANDLE; }
    auto mit = dsl_metas.find(dsl_id);
    const DslMeta* meta = (mit != dsl_metas.end()) ? &mit->second : nullptr;
    bool need_custom = (var_cnt > 1024u) || (meta && (meta->has_mutable || meta->has_var_cnt || meta->is_host_only));
    VkDescriptorSetVariableDescriptorCountAllocateInfo vci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO, nullptr, 1, &var_cnt};
    const void* pnext = (var_cnt > 0u) ? (const void*)&vci : nullptr;
    if (need_custom && meta) {
        uint64_t per_set_descs = 0ull;
        for (const auto& kv : meta->bindings) per_set_descs += kv.second;
        const uint32_t batch_sets = (per_set_descs > 65536ull) ? 1u
                                  : (per_set_descs > 4096ull)  ? 16u
                                  : (per_set_descs > 256ull)   ? 128u : 1024u;
        if (var_cnt <= 1024u && batch_sets > 1u) {
            for (int attempt = 0; attempt < 2; ++attempt) {
                if (!mit->second.cached_pool)
                    mit->second.cached_pool = create_custom_dsl_pool(mit->second, var_cnt, batch_sets);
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
        if (spv_comp_img_bindings.find(k) == spv_comp_img_bindings.end()) {
            auto cb = extract_comp_img_bindings(reinterpret_cast<const uint32_t*>(spv.data()), spv.size() / 4u);
            if (!cb.empty()) spv_comp_img_bindings[k] = std::move(cb);
        }
        uint64_t sh = 0ull;
        if (tap_cfg.enabled) {
            sh = sm_replay_tap_hash_spv(reinterpret_cast<const uint32_t*>(spv.data()), spv.size() / 4u);
            inline_mod_spv_hash[k] = sh;
        }
        const bool want_fs_spv_id = (!tap_cfg.asset_mrt_enabled && (tap_cfg.id_pass_enabled || tap_cfg.auto_roi_enabled));
        if (tap_cfg.asset_mrt_enabled || want_fs_spv_id || (tap_cfg.gbuf_enabled && sh != 0ull && tap_fs_normal_info.find(sh) == tap_fs_normal_info.end())) {
            size_t nw = spv.size() / 4u;
            std::vector<uint32_t> words(nw);
            std::memcpy(words.data(), spv.data(), nw * 4u);
            if (tap_cfg.gbuf_enabled && sh != 0ull && tap_fs_normal_info.find(sh) == tap_fs_normal_info.end()) {
                tap_fs_normal_info[sh] = sm_spirv_detect_fs_normal_mrt(words);
            }
            if (tap_cfg.asset_mrt_enabled || (want_fs_spv_id && sm_spirv_is_fragment_module(words))) {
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
    // Grow geometrically rounded to 16 MiB so fluctuating Asset-MRT RT provenance slices avoid reallocating every frame.
    VkDeviceSize target = std::max<VkDeviceSize>(bytes, 16ull << 20);
    if (s.cap > 0ull) {
        target = std::max<VkDeviceSize>(target, s.cap + (s.cap >> 1u));
    } else if (bytes > (16ull << 20)) {
        target = bytes + (bytes >> 1u);
    }
    constexpr VkDeviceSize kRbAlign = 16ull << 20;
    VkDeviceSize sz = (target + kRbAlign - 1ull) & ~(kRbAlign - 1ull);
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

std::shared_ptr<void> VkReplayEngine::acquire_present_slot_guard(uint32_t slot) {
    if (slot >= kPresentRbSlots) return {};
    {
        std::lock_guard<std::mutex> lk(tap_slot_mtx_);
        present_refs[slot]++;
    }
    return std::shared_ptr<void>(static_cast<void*>(this), [this, slot](void*) {
        bool zero = false;
        {
            std::lock_guard<std::mutex> lk(tap_slot_mtx_);
            if (present_refs[slot] > 0u) --present_refs[slot];
            zero = (present_refs[slot] == 0u);
        }
        if (zero) tap_slot_cv_.notify_all();
    });
}

void VkReplayEngine::wait_present_slot_cpu_idle(uint32_t slot) {
    if (slot >= kPresentRbSlots) return;
    std::unique_lock<std::mutex> lk(tap_slot_mtx_);
    tap_slot_cv_.wait(lk, [&]() { return present_refs[slot] == 0u; });
}

bool VkReplayEngine::ensure_present_readback(uint32_t slot, VkDeviceSize bytes) {
    if (slot >= kPresentRbSlots || present_pending[slot].faulted) return false;
    if (present_pending[slot].pending && !harvest_pending_present_readback(slot)) return false;
    wait_present_slot_cpu_idle(slot);
    return ensure_slot_buf(present_rb_ring[slot], bytes);
}

std::shared_ptr<void> VkReplayEngine::acquire_rb_slot_guard(uint32_t slot) {
    if (slot >= kTapRbSlots) return {};
    {
        std::lock_guard<std::mutex> lk(tap_slot_mtx_);
        rb_refs[slot]++;
    }
    return std::shared_ptr<void>(static_cast<void*>(this), [this, slot](void*) {
        bool zero = false;
        {
            std::lock_guard<std::mutex> lk(tap_slot_mtx_);
            if (rb_refs[slot] > 0u) --rb_refs[slot];
            zero = (rb_refs[slot] == 0u);
        }
        if (zero) tap_slot_cv_.notify_all();
    });
}

void VkReplayEngine::wait_rb_slot_cpu_idle(uint32_t slot) {
    if (slot >= kTapRbSlots) return;
    std::unique_lock<std::mutex> lk(tap_slot_mtx_);
    tap_slot_cv_.wait(lk, [&]() { return rb_refs[slot] == 0u; });
}

bool VkReplayEngine::rotate_readback_slot() {
    poll_completed_tap_epochs();
    const uint32_t nslots = std::clamp<uint32_t>(active_tap_rb_slots, 2u, kTapRbSlots);
    uint32_t chosen = kTapRbSlots;
    // Never select or reuse a FaultedLeaked slot (N01). Prefer a completely idle slot first.
    {
        std::lock_guard<std::mutex> lk(tap_slot_mtx_);
        // Pass 1a: reuse an already-allocated idle slot different from rb_ring_idx (preserves N01 alternation telemetry).
        for (uint32_t k = 1u; k < nslots; ++k) {
            const uint32_t cand = (rb_ring_idx + k) % nslots;
            if (rb_ring[cand].buf != VK_NULL_HANDLE &&
                !smrast::tap::tap_epoch_is_faulted(pending_tap_epochs[cand].state) &&
                !pending_tap_epochs[cand].pending && rb_refs[cand] == 0u) {
                chosen = cand;
                break;
            }
        }
        // Pass 1b: allocate a fresh idle slot (only when no other allocated slot is idle).
        if (chosen >= nslots) {
            for (uint32_t k = 1u; k <= nslots; ++k) {
                const uint32_t cand = (rb_ring_idx + k) % nslots;
                if (!smrast::tap::tap_epoch_is_faulted(pending_tap_epochs[cand].state) &&
                    !pending_tap_epochs[cand].pending && rb_refs[cand] == 0u) {
                    chosen = cand;
                    break;
                }
            }
        }
        if (chosen >= nslots) {
            uint32_t best_refs = UINT32_MAX;
            for (uint32_t k = 1u; k <= nslots; ++k) {
                const uint32_t cand = (rb_ring_idx + k) % nslots;
                if (!smrast::tap::tap_epoch_is_faulted(pending_tap_epochs[cand].state) &&
                    !pending_tap_epochs[cand].pending && rb_refs[cand] < best_refs) {
                    best_refs = rb_refs[cand];
                    chosen = cand;
                }
            }
        }
    }
    if (chosen >= nslots) {
        for (uint32_t k = 1u; k <= nslots; ++k) {
            const uint32_t cand = (rb_ring_idx + k) % nslots;
            if (smrast::tap::tap_epoch_is_faulted(pending_tap_epochs[cand].state)) continue;
            if (chosen >= nslots ||
                pending_tap_epochs[cand].wait_sem_val < pending_tap_epochs[chosen].wait_sem_val ||
                (pending_tap_epochs[cand].wait_sem_val == pending_tap_epochs[chosen].wait_sem_val &&
                 pending_tap_epochs[cand].fid < pending_tap_epochs[chosen].fid)) {
                chosen = cand;
            }
        }
    }
    if (chosen >= nslots) return false;
    rb_ring_idx = chosen;
    if (pending_tap_epochs[rb_ring_idx].pending) {
        if (!harvest_pending_tap_epoch(rb_ring_idx, /*async_offload=*/true)) {
            rb_buf = VK_NULL_HANDLE; rb_mem = VK_NULL_HANDLE; rb_ptr = nullptr; rb_cap = 0;
            return false;
        }
    }
    wait_rb_slot_cpu_idle(rb_ring_idx);
    const ReadbackSlot& s = rb_ring[rb_ring_idx];
    rb_buf = s.buf;
    rb_mem = s.mem;
    rb_ptr = s.ptr;
    rb_cap = s.cap;
    return true;
}

bool VkReplayEngine::ensure_readback(VkDeviceSize bytes) {
    if (rb_ring_idx >= active_tap_rb_slots) rb_ring_idx %= std::clamp<uint32_t>(active_tap_rb_slots, 1u, kTapRbSlots);
    if (smrast::tap::tap_epoch_is_faulted(pending_tap_epochs[rb_ring_idx].state)) {
        return false; // Quarantined in-flight slot after timeout/device_lost (N01)
    }
    if (pending_tap_epochs[rb_ring_idx].pending) {
        if (!harvest_pending_tap_epoch(rb_ring_idx, /*async_offload=*/true)) return false;
    }
    wait_rb_slot_cpu_idle(rb_ring_idx);
    ReadbackSlot& s = rb_ring[rb_ring_idx];
    if (!ensure_slot_buf(s, bytes)) return false;
    rb_buf = s.buf; rb_mem = s.mem; rb_ptr = s.ptr; rb_cap = s.cap;
    return true;
}

VkPipeline VkReplayEngine::resolve_pipe(uint64_t id) {
    LazyPipeRec rec{};
    {
        std::unique_lock<std::mutex> mlk(pipe_maps_mtx_, std::defer_lock);
        if (warmup_parallel_) mlk.lock();
        auto pit = pipes.find(id);
        if (pit != pipes.end()) return pit->second;
        auto lit = lazy_pipes.find(id);
        if (lit == lazy_pipes.end()) return VK_NULL_HANDLE;
        rec = std::move(lit->second);
        lazy_pipes.erase(lit);
    }
    const auto _pipe_t0 = std::chrono::steady_clock::now();
    auto _record_pipe_time = [&]() {
        const double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _pipe_t0).count();
        if (warmup_parallel_) {
            std::lock_guard<std::mutex> flk(first_pipes_mtx_);
            if (stat_first_pipes_cnt.load(std::memory_order_relaxed) < 10u) {
                stat_first_pipes_cnt.fetch_add(1u, std::memory_order_relaxed);
                first_10_pipes_compile_ms += dt;
            }
        } else {
            prof_pipe_ms += dt;
            if (stat_first_pipes_cnt.load(std::memory_order_relaxed) < 10u) {
                stat_first_pipes_cnt.fetch_add(1u, std::memory_order_relaxed);
                first_10_pipes_compile_ms += dt;
            }
        }
    };
    struct ScopedPipeRecord {
        decltype(_record_pipe_time)& fn;
        ~ScopedPipeRecord() { fn(); }
    } _pt{_record_pipe_time};
    Cursor c{rec.payload.data(), rec.payload.size(), 0, true};
    if (rec.op == SMCL_OP_CREATE_COMP_PIPE) {
        if (tap_cfg.asset_mrt_enabled) {
            std::unique_lock<std::mutex> mlk(pipe_maps_mtx_, std::defer_lock);
            if (warmup_parallel_) mlk.lock();
            tap_saved_comp_pipes[id] = rec;
        }
        (void)c.u64(); (void)c.u64(); (void)c.u64();
        std::string nm = c.str();
        VkShaderModule sm = rec.stage_mods.empty() ? VK_NULL_HANDLE : rec.stage_mods[0];
        uint8_t ext_mask = c.u8();
        if (ext_mask & 1u) {
            uint64_t h0 = c.u64(), h1 = c.u64();
            if (!sm && cur_zstd) { std::unique_lock<std::mutex> mlk(pipe_maps_mtx_, std::defer_lock); if (warmup_parallel_) mlk.lock(); sm = get_or_create_inline_mod(h0, h1, cur_pool_dir, *cur_zstd); }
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
        if (pr == VK_SUCCESS && p) {
            std::unique_lock<std::mutex> mlk(pipe_maps_mtx_, std::defer_lock);
            if (warmup_parallel_) mlk.lock();
            pipes[id] = p; stat_pipes_compiled++; return p;
        }
        uint64_t fail_n = 0u;
        {
            std::unique_lock<std::mutex> mlk(pipe_maps_mtx_, std::defer_lock);
            if (warmup_parallel_) mlk.lock();
            fail_n = ++stat_pipe_fail;
        }
        if (fail_n <= 10u)
            fprintf(stderr, "[replay] WARN: CreateComputePipelines(lazy) failed r=%d id=0x%llx layout=%p mod=%p\n",
                    (int)pr, (unsigned long long)id, (void*)cpci.layout, (void*)cpci.stage.module);
        return VK_NULL_HANDLE;
    }
    // Graphics pipeline (V1 or V2)
    if (tap_cfg.id_pass_enabled || tap_cfg.auto_roi_enabled || tap_cfg.asset_mrt_enabled) {
        std::unique_lock<std::mutex> mlk(pipe_maps_mtx_, std::defer_lock);
        if (warmup_parallel_) mlk.lock();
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
            if (!stages[i].module && cur_zstd) { std::unique_lock<std::mutex> mlk(pipe_maps_mtx_, std::defer_lock); if (warmup_parallel_) mlk.lock(); stages[i].module = get_or_create_inline_mod(h0, h1, cur_pool_dir, *cur_zstd); }
            skey = h0 ^ (h1 * 0x9E3779B97F4A7C15ull);
        }
        if (tap_cfg.enabled) {
            std::unique_lock<std::mutex> mlk(pipe_maps_mtx_, std::defer_lock);
            if (warmup_parallel_) mlk.lock();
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
        std::unique_lock<std::mutex> mlk(pipe_maps_mtx_, std::defer_lock);
        if (warmup_parallel_) mlk.lock();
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
    uint64_t gfx_fail_n = 0u;
    {
        std::unique_lock<std::mutex> mlk(pipe_maps_mtx_, std::defer_lock);
        if (warmup_parallel_) mlk.lock();
        gfx_fail_n = ++stat_pipe_fail;
    }
    if (gfx_fail_n <= 10u)
        fprintf(stderr, "[replay] WARN: CreateGraphicsPipelines(lazy) failed r=%d id=0x%llx stc=%u mesh=%d layout=%p rp=%p\n",
                (int)pr, (unsigned long long)id, stc, (int)is_mesh_pipe, (void*)gpci.layout, (void*)gpci.renderPass);
    return VK_NULL_HANDLE;
}

uint32_t VkReplayEngine::warmup_compile_all_lazy_pipes(uint32_t num_threads, const std::string& pool_dir, ZstdDec& zstd,
                                                       const std::vector<uint64_t>* filter_ids, uint32_t flush_every) {
    if (lazy_pipes.empty()) return 0u;
    std::vector<uint64_t> ids;
    if (filter_ids != nullptr) {
        ids.reserve(std::min(lazy_pipes.size(), filter_ids->size()));
        for (uint64_t id : *filter_ids) {
            if (lazy_pipes.find(id) != lazy_pipes.end() && pipes.find(id) == pipes.end()) {
                ids.push_back(id);
            }
        }
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    } else {
        ids.reserve(lazy_pipes.size());
        for (const auto& kv : lazy_pipes) {
            if (pipes.find(kv.first) == pipes.end()) ids.push_back(kv.first);
        }
        std::sort(ids.begin(), ids.end());
    }
    if (ids.empty()) return 0u;
    cur_pool_dir = pool_dir;
    cur_zstd = &zstd;
    const size_t batch_sz = (flush_every > 0u) ? static_cast<size_t>(flush_every) : ids.size();
    uint32_t total_ok = 0u;
    for (size_t base = 0u; base < ids.size(); base += batch_sz) {
        const size_t end = std::min(ids.size(), base + batch_sz);
        const size_t count = end - base;
        const uint32_t n_th = std::max(1u, std::min<uint32_t>(num_threads, std::min<uint32_t>(16u, static_cast<uint32_t>(count))));
        std::atomic<size_t> cursor{base};
        std::atomic<uint32_t> ok_cnt{0u};
        warmup_parallel_ = (n_th > 1u);
        auto run_worker = [&]() {
            for (;;) {
                size_t idx = cursor.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= end) break;
                if (resolve_pipe(ids[idx]) != VK_NULL_HANDLE) ok_cnt.fetch_add(1u, std::memory_order_relaxed);
            }
        };
        if (n_th == 1u) {
            run_worker();
        } else {
            std::vector<std::thread> ths;
            ths.reserve(n_th);
            for (uint32_t i = 0u; i < n_th; ++i) ths.emplace_back(run_worker);
            for (auto& th : ths) th.join();
        }
        warmup_parallel_ = false;
        total_ok += ok_cnt.load(std::memory_order_relaxed);
        if (end < ids.size() && flush_every > 0u) {
            save_pcache();
        }
    }
    return total_ok;
}

uint32_t VkReplayEngine::precompile_lazy_pipe_subset(const std::vector<uint64_t>& cand_ids, uint32_t num_threads,
                                                     const std::string& pool_dir, ZstdDec& zstd) {
    if (lazy_pipes.empty() || cand_ids.empty()) return 0u;
    std::vector<uint64_t> todo;
    for (uint64_t id : cand_ids) {
        if (lazy_pipes.find(id) != lazy_pipes.end() && pipes.find(id) == pipes.end()) {
            todo.push_back(id);
        }
    }
    if (todo.empty()) return 0u;
    cur_pool_dir = pool_dir;
    cur_zstd = &zstd;
    if (todo.size() == 1u || num_threads <= 1u) {
        uint32_t ok = 0u;
        for (uint64_t id : todo) {
            if (resolve_pipe(id) != VK_NULL_HANDLE) ok++;
        }
        return ok;
    }
    const auto wt0 = std::chrono::steady_clock::now();
    const uint32_t n_th = std::max(2u, std::min<uint32_t>(num_threads, std::min<uint32_t>(16u, (uint32_t)todo.size())));
    std::atomic<size_t> cursor{0u};
    std::atomic<uint32_t> ok_cnt{0u};
    warmup_parallel_ = true;
    auto run_worker = [&]() {
        for (;;) {
            const size_t idx = cursor.fetch_add(1u, std::memory_order_relaxed);
            if (idx >= todo.size()) break;
            if (resolve_pipe(todo[idx]) != VK_NULL_HANDLE) ok_cnt.fetch_add(1u, std::memory_order_relaxed);
        }
    };
    std::vector<std::thread> ths;
    ths.reserve(n_th);
    for (uint32_t i = 0u; i < n_th; ++i) ths.emplace_back(run_worker);
    for (auto& th : ths) th.join();
    warmup_parallel_ = false;
    prof_pipe_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wt0).count();
    return ok_cnt.load(std::memory_order_relaxed);
}


uint32_t VkReplayEngine::precompile_init_chunk_pipes(const std::string& pool_dir, const ZstdDec& zstd) {
    if (!cur_exec_is_init || lazy_pipes.empty() || init_chunk_bind_pipes.empty()) return 0u;
    std::vector<uint64_t> ready;
    ready.reserve(std::min(lazy_pipes.size(), init_chunk_bind_pipes.size()));
    for (uint64_t id : init_chunk_bind_pipes) {
        if (lazy_pipes.find(id) != lazy_pipes.end() && pipes.find(id) == pipes.end()) {
            ready.push_back(id);
        }
    }
    if (ready.size() < 2u) return 0u;
    const uint32_t p_th = std::clamp<uint32_t>(host_quota.effective_cpus / 2u, 4u, 16u);
    return precompile_lazy_pipe_subset(ready, p_th, pool_dir, const_cast<ZstdDec&>(zstd));
}

uint8_t VkReplayEngine::format_numeric_type(VkFormat fmt) noexcept {
    switch (fmt) {
        case VK_FORMAT_R8_UINT: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_R16_UINT: case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R32_UINT: case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_A2B10G10R10_UINT_PACK32:
            return 1u; // UINT
        case VK_FORMAT_R8_SINT: case VK_FORMAT_R8G8_SINT: case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_R16_SINT: case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R32_SINT: case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32B32A32_SINT:
            return 2u; // SINT
        case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SNORM:
        case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_SNORM:
        case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SNORM: case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B8G8R8A8_SRGB:
        case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16_SNORM: case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R16G16_SNORM: case VK_FORMAT_R16G16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_SNORM: case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_R32G32_SFLOAT: case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32: case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
            return 0u; // FLOAT
        default:
            return 3u;
    }
}

VkFormat VkReplayEngine::twin_format_for_numeric_type(VkFormat fmt, uint8_t want_type) noexcept {
    if (want_type > 2u) return VK_FORMAT_UNDEFINED;
    switch (fmt) {
        case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT:
            return (want_type == 0u) ? VK_FORMAT_R32_SFLOAT : (want_type == 1u ? VK_FORMAT_R32_UINT : VK_FORMAT_R32_SINT);
        case VK_FORMAT_R32G32_SFLOAT: case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT:
            return (want_type == 0u) ? VK_FORMAT_R32G32_SFLOAT : (want_type == 1u ? VK_FORMAT_R32G32_UINT : VK_FORMAT_R32G32_SINT);
        case VK_FORMAT_R32G32B32A32_SFLOAT: case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT:
            return (want_type == 0u) ? VK_FORMAT_R32G32B32A32_SFLOAT : (want_type == 1u ? VK_FORMAT_R32G32B32A32_UINT : VK_FORMAT_R32G32B32A32_SINT);
        case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT:
            return (want_type == 0u) ? VK_FORMAT_R16_SFLOAT : (want_type == 1u ? VK_FORMAT_R16_UINT : VK_FORMAT_R16_SINT);
        case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT:
            return (want_type == 0u) ? VK_FORMAT_R16G16_SFLOAT : (want_type == 1u ? VK_FORMAT_R16G16_UINT : VK_FORMAT_R16G16_SINT);
        case VK_FORMAT_R16G16B16A16_SFLOAT: case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_SINT:
            return (want_type == 0u) ? VK_FORMAT_R16G16B16A16_SFLOAT : (want_type == 1u ? VK_FORMAT_R16G16B16A16_UINT : VK_FORMAT_R16G16B16A16_SINT);
        case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT:
            return (want_type == 0u) ? VK_FORMAT_R8_UNORM : (want_type == 1u ? VK_FORMAT_R8_UINT : VK_FORMAT_R8_SINT);
        case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
            return (want_type == 0u) ? VK_FORMAT_R8G8_UNORM : (want_type == 1u ? VK_FORMAT_R8G8_UINT : VK_FORMAT_R8G8_SINT);
        case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT:
            return (want_type == 0u) ? VK_FORMAT_R8G8B8A8_UNORM : (want_type == 1u ? VK_FORMAT_R8G8B8A8_UINT : VK_FORMAT_R8G8B8A8_SINT);
        default:
            return VK_FORMAT_UNDEFINED;
    }
}

std::vector<VkReplayEngine::CompImgBinding> VkReplayEngine::extract_comp_img_bindings(const uint32_t* words, size_t nwords) {
    std::vector<CompImgBinding> out;
    if (!words || nwords < 6u || words[0] != 0x07230203u) return out;
    bool is_comp = false;
    std::unordered_map<uint32_t, uint32_t> dec_set, dec_binding;
    std::unordered_map<uint32_t, uint8_t> scalar_num_type;
    struct ImgTypeInfo { uint8_t is_buffer; uint8_t num_type; };
    std::unordered_map<uint32_t, ImgTypeInfo> img_types;
    std::unordered_map<uint32_t, uint32_t> ptr_to_pointee;
    std::unordered_map<uint32_t, uint32_t> arr_to_elem;
    struct VarRec { uint32_t id; uint32_t type_id; };
    std::vector<VarRec> uconst_vars;

    size_t i = 5u;
    while (i < nwords) {
        const uint32_t op = words[i] & 0xFFFFu;
        const uint32_t wc = words[i] >> 16u;
        if (wc == 0u || i + wc > nwords) break;
        if (op == 15u && wc >= 3u) {
            if (words[i + 1u] == 5u) is_comp = true;
        } else if (op == 71u && wc >= 4u) {
            if (words[i + 2u] == 34u) dec_set[words[i + 1u]] = words[i + 3u];
            else if (words[i + 2u] == 33u) dec_binding[words[i + 1u]] = words[i + 3u];
        } else if (op == 21u && wc >= 4u) {
            scalar_num_type[words[i + 1u]] = (words[i + 3u] == 0u) ? 1u : 2u;
        } else if (op == 22u && wc >= 3u) {
            scalar_num_type[words[i + 1u]] = 0u;
        } else if (op == 25u && wc >= 9u) {
            const uint32_t res_id = words[i + 1u];
            const uint32_t sampled_type_id = words[i + 2u];
            const uint32_t dim = words[i + 3u];
            const uint32_t sampled = words[i + 7u];
            auto sit = scalar_num_type.find(sampled_type_id);
            if (sit != scalar_num_type.end() && (sampled == 1u || sampled == 2u)) {
                img_types[res_id] = {(uint8_t)(dim == 5u ? 1u : 0u), sit->second};
            }
        } else if (op == 27u && wc >= 3u) {
            auto it = img_types.find(words[i + 2u]);
            if (it != img_types.end()) img_types[words[i + 1u]] = it->second;
        } else if ((op == 28u || op == 29u) && wc >= 3u) {
            arr_to_elem[words[i + 1u]] = words[i + 2u];
        } else if (op == 32u && wc >= 4u) {
            if (words[i + 2u] == 0u) ptr_to_pointee[words[i + 1u]] = words[i + 3u];
        } else if (op == 59u && wc >= 4u) {
            if (words[i + 3u] == 0u) uconst_vars.push_back({words[i + 2u], words[i + 1u]});
        } else if (op == 54u) {
            break;
        }
        i += wc;
    }
    if (!is_comp) return out;
    for (const auto& vr : uconst_vars) {
        auto bit = dec_binding.find(vr.id);
        if (bit == dec_binding.end()) continue;
        auto pit = ptr_to_pointee.find(vr.type_id);
        if (pit == ptr_to_pointee.end()) continue;
        uint32_t tid = pit->second;
        auto ait = arr_to_elem.find(tid);
        if (ait != arr_to_elem.end()) tid = ait->second;
        auto iit = img_types.find(tid);
        if (iit == img_types.end()) continue;
        uint32_t set = 0u;
        auto sit = dec_set.find(vr.id);
        if (sit != dec_set.end()) set = sit->second;
        out.push_back({set, bit->second, iit->second.is_buffer, iit->second.num_type});
    }
    return out;
}

VkImageView VkReplayEngine::get_or_create_compat_iview(uint64_t vid, VkFormat twin_fmt) {
    auto& by_fmt = compat_iviews[vid];
    auto it = by_fmt.find((uint32_t)twin_fmt);
    if (it != by_fmt.end()) return it->second;
    auto rit = img_view_recs.find(vid);
    if (rit == img_view_recs.end() || !CreateImageView) return VK_NULL_HANDLE;
    const auto& rec = rit->second;
    VkImage im = lookup(imgs, rec.iid);
    if (!im) return VK_NULL_HANDLE;
    VkImageViewCreateInfo vci = rec.vci;
    vci.image = im;
    vci.format = twin_fmt;
    vci.pNext = nullptr;
    VkImageViewUsageCreateInfo ivu{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, nullptr, rec.ext_usage};
    VkImageViewMinLodCreateInfoEXT ivml{VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT, nullptr, rec.ext_min_lod};
    VkImageViewSlicedCreateInfoEXT ivsl{VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT, nullptr, rec.ext_slice_off, rec.ext_slice_cnt};
    auto link_v = [&](void* s) {
        reinterpret_cast<VkBaseOutStructure*>(s)->pNext = reinterpret_cast<VkBaseOutStructure*>(const_cast<void*>(vci.pNext));
        vci.pNext = s;
    };
    if (rec.ext_mask & 1u) link_v(&ivu);
    if ((rec.ext_mask & 2u) && has_min_lod) link_v(&ivml);
    if ((rec.ext_mask & 4u) && has_sliced_3d) link_v(&ivsl);
    VkImageView v = VK_NULL_HANDLE;
    if (CreateImageView(dev, &vci, nullptr, &v) == VK_SUCCESS && v) {
        by_fmt[(uint32_t)twin_fmt] = v;
        return v;
    }
    return VK_NULL_HANDLE;
}

VkBufferView VkReplayEngine::get_or_create_compat_bview(uint64_t bvid, VkFormat twin_fmt) {
    auto& by_fmt = compat_bviews[bvid];
    auto it = by_fmt.find((uint32_t)twin_fmt);
    if (it != by_fmt.end()) return it->second;
    auto rit = buf_view_recs.find(bvid);
    if (rit == buf_view_recs.end() || !CreateBufferView) return VK_NULL_HANDLE;
    const auto& rec = rit->second;
    VkBuffer buf = lookup(bufs, rec.bid);
    if (!buf) return VK_NULL_HANDLE;
    VkBufferViewCreateInfo bvci{VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, nullptr, 0, buf, twin_fmt, rec.offset, rec.range};
    VkBufferUsageFlags2CreateInfoKHR bu2{VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR, nullptr, (VkBufferUsageFlags2KHR)rec.usage2};
    if (rec.usage2 != 0ULL && has_maint5) bvci.pNext = &bu2;
    VkBufferView bv = VK_NULL_HANDLE;
    if (CreateBufferView(dev, &bvci, nullptr, &bv) == VK_SUCCESS && bv) {
        by_fmt[(uint32_t)twin_fmt] = bv;
        return bv;
    }
    return VK_NULL_HANDLE;
}

void VkReplayEngine::prepare_compat_comp_ds(VkCommandBuffer cb, uint64_t comp_pipe_id,
                                            const VkPipelineLayout* set_pls, const uint64_t* set_dsids,
                                            std::vector<CompDsRestore>& restores) {
    restores.clear();
    if (!comp_pipe_id) return;
    auto skit = comp_pipe_spv_key.find(comp_pipe_id);
    if (skit == comp_pipe_spv_key.end()) return;
    auto bit = spv_comp_img_bindings.find(skit->second);
    if (bit == spv_comp_img_bindings.end() || bit->second.empty()) return;

    struct PatchEntry {
        uint32_t binding;
        uint8_t is_buffer;
        VkDescriptorType desc_type;
        VkImageView iv;
        VkBufferView bv;
        VkSampler samp;
        VkImageLayout layout;
    };
    std::unordered_map<uint32_t, std::vector<PatchEntry>> per_set;

    for (const auto& cb_ent : bit->second) {
        if (cb_ent.set >= 8u) continue;
        const uint64_t dsid = set_dsids[cb_ent.set];
        if (!dsid || !set_pls[cb_ent.set]) continue;
        auto dsit = ds_slot_views.find(dsid);
        if (dsit == ds_slot_views.end()) continue;
        const uint64_t slot_k = (static_cast<uint64_t>(cb_ent.binding) << 32u);
        auto slit = dsit->second.find(slot_k);
        if (slit == dsit->second.end() || slit->second.view_id == 0ull) continue;
        const auto& sl = slit->second;
        if (cb_ent.is_buffer) {
            auto bvit = buf_view_recs.find(sl.view_id);
            if (bvit == buf_view_recs.end()) continue;
            const uint8_t cur_nt = format_numeric_type(bvit->second.format);
            if (cur_nt == 3u || cur_nt == cb_ent.num_type) continue;
            const VkFormat tf = twin_format_for_numeric_type(bvit->second.format, cb_ent.num_type);
            if (tf == VK_FORMAT_UNDEFINED) continue;
            VkBufferView cbv = get_or_create_compat_bview(sl.view_id, tf);
            if (cbv) per_set[cb_ent.set].push_back({cb_ent.binding, 1u, sl.desc_type, VK_NULL_HANDLE, cbv, VK_NULL_HANDLE, sl.layout});
        } else {
            auto ivit = img_view_recs.find(sl.view_id);
            if (ivit == img_view_recs.end()) continue;
            const uint8_t cur_nt = format_numeric_type(ivit->second.vci.format);
            if (cur_nt == 3u || cur_nt == cb_ent.num_type) continue;
            const VkFormat tf = twin_format_for_numeric_type(ivit->second.vci.format, cb_ent.num_type);
            if (tf == VK_FORMAT_UNDEFINED) continue;
            VkImageView civ = get_or_create_compat_iview(sl.view_id, tf);
            if (civ) {
                VkSampler s = sl.samp_id ? lookup(samps, sl.samp_id) : VK_NULL_HANDLE;
                per_set[cb_ent.set].push_back({cb_ent.binding, 0u, sl.desc_type, civ, VK_NULL_HANDLE, s, sl.layout});
            }
        }
    }
    if (per_set.empty()) return;

    for (const auto& kv : per_set) {
        const uint32_t set = kv.first;
        const uint64_t dsid = set_dsids[set];
        VkDescriptorSet orig_ds = lookup(dss, dsid);
        if (!orig_ds) continue;
        auto& ccache = compat_ds_cache[dsid];
        VkDescriptorSet cds = VK_NULL_HANDLE;
        auto ccit = ccache.find(skit->second);
        if (ccit != ccache.end()) {
            cds = ccit->second;
        } else {
            auto dit = ds_to_dsl.find(dsid);
            if (dit == ds_to_dsl.end()) continue;
            auto mit = dsl_metas.find(dit->second);
            if (mit == dsl_metas.end()) continue;
            cds = alloc_ds(dit->second, 0u);
            if (!cds) continue;
            std::vector<VkCopyDescriptorSet> cps;
            std::vector<VkWriteDescriptorSet> ws;
            std::vector<VkDescriptorImageInfo> iis;
            std::vector<VkBufferView> bvs;
            iis.reserve(kv.second.size());
            bvs.reserve(kv.second.size());
            std::unordered_set<uint32_t> patched_b;
            for (const auto& pe : kv.second) patched_b.insert(pe.binding);
            for (const auto& bc : mit->second.binding_counts) {
                if (patched_b.count(bc.first) != 0u || bc.second == 0u) continue;
                VkCopyDescriptorSet cp{VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET, nullptr,
                    orig_ds, bc.first, 0u, cds, bc.first, 0u, bc.second};
                cps.push_back(cp);
            }
            for (const auto& pe : kv.second) {
                VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, cds, pe.binding, 0u, 1u, pe.desc_type};
                if (pe.is_buffer) {
                    bvs.push_back(pe.bv);
                    w.pTexelBufferView = reinterpret_cast<const VkBufferView*>(bvs.size() - 1u);
                } else {
                    iis.push_back({pe.samp ? pe.samp : (pe.desc_type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ? dummy_samp : VK_NULL_HANDLE),
                                   pe.iv, pe.layout});
                    w.pImageInfo = reinterpret_cast<const VkDescriptorImageInfo*>(iis.size() - 1u);
                }
                ws.push_back(w);
            }
            for (auto& w : ws) {
                if (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER ||
                    w.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER) {
                    w.pTexelBufferView = &bvs[reinterpret_cast<size_t>(w.pTexelBufferView)];
                } else {
                    w.pImageInfo = &iis[reinterpret_cast<size_t>(w.pImageInfo)];
                }
            }
            UpdateDescriptorSets(dev, (uint32_t)ws.size(), ws.empty() ? nullptr : ws.data(),
                                 (uint32_t)cps.size(), cps.empty() ? nullptr : cps.data());
            ccache[skit->second] = cds;
        }
        if (cds) {
            CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, set_pls[set], set, 1u, &cds, 0u, nullptr);
            restores.push_back({set, set_pls[set], orig_ds});
        }
    }
}

} // namespace smrast::replay
