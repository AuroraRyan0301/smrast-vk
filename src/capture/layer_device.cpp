// Part of VkLayer_SMRAST_calllog (layer_device)
#include "layer_internal.h"

#pragma GCC visibility push(hidden)
namespace smrast::capture::layer {

// =============================================================================
// Resource & Object Lifecycle Hooks
// =============================================================================
uint8_t get_queue_slot(DevData* dd, VkQueue q) {
    std::lock_guard<std::mutex> lk(dd->res_mtx);
    auto it = dd->queue_slot.find(q);
    return (it != dd->queue_slot.end()) ? it->second : 0u;
}

VKAPI_ATTR void VKAPI_CALL hk_GetDeviceQueue(VkDevice d, uint32_t qf, uint32_t qi, VkQueue* q) {
    DevData* dd = get_dev(d);
    dd->GetDeviceQueue(d, qf, qi, q);
    if (q && *q) {
        uint8_t slot = 0u;
        VkQueueFlags qfl = 0u;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            dd->queue_fam[*q] = qf;
            auto sit = dd->qfam_to_slot.find(qf);
            slot = (sit != dd->qfam_to_slot.end()) ? sit->second : 0u;
            dd->queue_slot[*q] = slot;
            auto fit = dd->qfam_flags.find(qf);
            if (fit != dd->qfam_flags.end()) qfl = fit->second;
            if (!dd->default_gfx_q && (slot == 0u || (qfl & VK_QUEUE_GRAPHICS_BIT))) {
                dd->default_gfx_q = *q;
                dd->graphics_qfam = qf;
            }
        }
        if (sm_calllog_is_snapshot_mode() && (slot == 0u || (qfl & VK_QUEUE_GRAPHICS_BIT))) {
            smrast::capture::mid_session_tracker().update_gfx_queue(d, *q, qf);
        }
        sm_calllog_on_register_queue((uint64_t)(uintptr_t)*q, qf, qi, 0u, (uint32_t)qfl, slot);
    }
}
VKAPI_ATTR void VKAPI_CALL hk_GetDeviceQueue2(VkDevice d, const VkDeviceQueueInfo2* info, VkQueue* q) {
    DevData* dd = get_dev(d);
    dd->GetDeviceQueue2(d, info, q);
    if (q && *q && info) {
        uint8_t slot = 0u;
        VkQueueFlags qfl = 0u;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            dd->queue_fam[*q] = info->queueFamilyIndex;
            auto sit = dd->qfam_to_slot.find(info->queueFamilyIndex);
            slot = (sit != dd->qfam_to_slot.end()) ? sit->second : 0u;
            dd->queue_slot[*q] = slot;
            auto fit = dd->qfam_flags.find(info->queueFamilyIndex);
            if (fit != dd->qfam_flags.end()) qfl = fit->second;
            if (!dd->default_gfx_q && (slot == 0u || (qfl & VK_QUEUE_GRAPHICS_BIT))) {
                dd->default_gfx_q = *q;
                dd->graphics_qfam = info->queueFamilyIndex;
            }
        }
        if (sm_calllog_is_snapshot_mode() && (slot == 0u || (qfl & VK_QUEUE_GRAPHICS_BIT))) {
            smrast::capture::mid_session_tracker().update_gfx_queue(d, *q, info->queueFamilyIndex);
        }
        sm_calllog_on_register_queue((uint64_t)(uintptr_t)*q, info->queueFamilyIndex, info->queueIndex,
                                     (uint32_t)info->flags, (uint32_t)qfl, slot);
    }
}

VKAPI_ATTR VkResult VKAPI_CALL hk_AllocateMemory(
    VkDevice d, const VkMemoryAllocateInfo* a, const VkAllocationCallbacks* c, VkDeviceMemory* m) {
    DevData* dd = get_dev(d);
    if (!g_sm_calllog_enabled || !a) return dd->AllocateMemory(d, a, c, m);

    // Inspect original pNext & optionally inject CAPTURE_REPLAY_BIT for 1:1 BDA VA preservation!
    VkMemoryAllocateInfo mai = *a;
    VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, 0, 0};
    const VkMemoryAllocateFlagsInfo* orig_afi = nullptr;
    const VkMemoryDedicatedAllocateInfo* orig_dai = nullptr;
    bool has_imp = false;
    bool has_oca = false;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(a->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO) orig_afi = (const VkMemoryAllocateFlagsInfo*)n;
        else if (n->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO) orig_dai = (const VkMemoryDedicatedAllocateInfo*)n;
        else if (n->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR) has_imp = true;
        else if (n->sType == VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO) has_oca = true;
    }

    // Upgrade pure uncached HOST_VISIBLE (pf=0x6) -> HOST_CACHED (pf=0xe) ONLY in pure MEMCMP mode;
    // under UFFD_WP / shadowed WRITEWATCH, keeping pf=0x6 uncached lets upload heaps use zero-fault
    // cached DDR5 shadow tracking without snoop overhead or losing UFFD_WP eligibility.
    static const bool s_upgrade_cached = []() {
        if (const char* uc = getenv("SMRAST_CALLLOG_UPGRADE_CACHED"); uc && *uc) return atoi(uc) != 0;
        // Default ON: keeps sysmem HOST_VISIBLE (!DEVICE_LOCAL) unshadowed HOST_CACHED (zero GPU->CPU readback
        // loss, ~0.7ms SLRU WW), while DEVICE_LOCAL BAR1 (pf=0x7) stays uncached -> UFFD_WP / ww_shadow (~10x faster!).
        return true;
    }();
    uint32_t orig_mti = mai.memoryTypeIndex;
    if (s_upgrade_cached && orig_mti < dd->mem_props.memoryTypeCount) {
        VkMemoryPropertyFlags pf = dd->mem_props.memoryTypes[orig_mti].propertyFlags;
        if ((pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && !(pf & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) && !(pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            for (uint32_t i = 0; i < dd->mem_props.memoryTypeCount; ++i) {
                if ((dd->mem_props.memoryTypes[i].propertyFlags & want) == want &&
                    !(dd->mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                    mai.memoryTypeIndex = i;
                    break;
                }
            }
        }
    }

    bool injected_cr = false;
    VkMemoryAllocateFlags eff_flags = orig_afi ? orig_afi->flags : 0u;
    if (dd->has_bda_cr && !has_imp && !has_oca && (eff_flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT)) {
        if (!(eff_flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT)) {
            if (orig_afi) {
                // Safe non-mutating: splice a shallow copy of afi only if afi is head, else prepend/patch via const_cast?
                // Even cleaner: rebuild pNext ONLY if orig_afi is not present; if orig_afi IS present, clone chain nodes we know or temporarily add bit!
                // Note: Vulkan pNext chains for VkMemoryAllocateInfo are short; copy known structs safely onto stack!
                afi = *orig_afi;
                afi.flags |= VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
                // Preserve any unknown pNext nodes after orig_afi by only replacing orig_afi if it's the head!
                if (a->pNext == orig_afi) {
                    mai.pNext = &afi;
                    injected_cr = true;
                } else {
                    // Temporarily patch flags on copy-free path? Never mutate caller const memory; instead check if chain is just DAI+AFI.
                    // In vkd3d-proton & dxvk, chain is at most {AFI, DAI, Priority}. Rebuild safely if all nodes are known!
                    bool all_known = true;
                    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(a->pNext); n; n = n->pNext) {
                        if (n->sType != VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO &&
                            n->sType != VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO &&
                            n->sType != VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT) {
                            all_known = false; break;
                        }
                    }
                    if (all_known) {
                        VkMemoryDedicatedAllocateInfo dai_cp{};
                        VkMemoryPriorityAllocateInfoEXT prio_cp{};
                        bool use_dai = false, use_prio = false;
                        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(a->pNext); n; n = n->pNext) {
                            if (n->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO) { dai_cp = *(const VkMemoryDedicatedAllocateInfo*)n; dai_cp.pNext = nullptr; use_dai = true; }
                            else if (n->sType == VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT) { prio_cp = *(const VkMemoryPriorityAllocateInfoEXT*)n; prio_cp.pNext = nullptr; use_prio = true; }
                        }
                        afi.pNext = nullptr;
                        mai.pNext = &afi;
                        if (use_dai) { dai_cp.pNext = mai.pNext; mai.pNext = &dai_cp; }
                        if (use_prio) { prio_cp.pNext = mai.pNext; mai.pNext = &prio_cp; }
                        VkResult r = dd->AllocateMemory(d, &mai, c, m);
                        if (r != VK_SUCCESS && mai.memoryTypeIndex != orig_mti) { mai.memoryTypeIndex = orig_mti; r = dd->AllocateMemory(d, &mai, c, m); }
                        if (r != VK_SUCCESS) r = dd->AllocateMemory(d, a, c, m);
                        if (r == VK_SUCCESS && m && *m) {
                            VkMemoryPropertyFlags pf = (mai.memoryTypeIndex < dd->mem_props.memoryTypeCount) ? dd->mem_props.memoryTypes[mai.memoryTypeIndex].propertyFlags : 0u;
                            uint64_t oca = 0ULL;
                            auto fn_oca = dd->GetDeviceMemoryOpaqueCaptureAddress ? dd->GetDeviceMemoryOpaqueCaptureAddress : dd->GetDeviceMemoryOpaqueCaptureAddressKHR;
                            if (fn_oca) {
                                VkDeviceMemoryOpaqueCaptureAddressInfo oai{VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO, nullptr, *m};
                                oca = fn_oca(d, &oai);
                            }
                            { std::lock_guard<std::mutex> lk(dd->res_mtx); dd->mem_mti[*m] = mai.memoryTypeIndex; }
                            sm_calllog_on_alloc_memory(*m, mai.allocationSize, mai.memoryTypeIndex,
                                (pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? 1u : 0u, afi.flags, oca,
                                orig_dai ? orig_dai->image : VK_NULL_HANDLE, orig_dai ? orig_dai->buffer : VK_NULL_HANDLE);
                            if (smrast::capture::skip_render().is_enabled()) {
                                smrast::capture::skip_render().on_allocate_memory(
                                    d, *m, (pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0);
                            }
                            if (sm_calllog_is_snapshot_mode()) {
                                smrast::capture::mid_session_tracker().on_alloc_mem_meta(
                                    *m, mai.allocationSize, mai.memoryTypeIndex,
                                    (pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0,
                                    orig_dai ? orig_dai->image : VK_NULL_HANDLE,
                                    orig_dai ? orig_dai->buffer : VK_NULL_HANDLE);
                            }
                        }
                        return r;
                    }
                }
            }
        }
    }

    VkResult r = dd->AllocateMemory(d, &mai, c, m);
    if (r != VK_SUCCESS && mai.memoryTypeIndex != orig_mti) {
        mai.memoryTypeIndex = orig_mti;
        r = dd->AllocateMemory(d, &mai, c, m);
    }
    if (r != VK_SUCCESS && injected_cr) {
        injected_cr = false;
        mai.pNext = a->pNext;
        r = dd->AllocateMemory(d, &mai, c, m);
    }
    if (r == VK_SUCCESS && m && *m) {
        VkMemoryPropertyFlags pf = (mai.memoryTypeIndex < dd->mem_props.memoryTypeCount) ? dd->mem_props.memoryTypes[mai.memoryTypeIndex].propertyFlags : 0u;
        VkMemoryAllocateFlags rec_flags = injected_cr ? afi.flags : eff_flags;
        uint64_t oca = 0ULL;
        auto fn_oca = dd->GetDeviceMemoryOpaqueCaptureAddress ? dd->GetDeviceMemoryOpaqueCaptureAddress : dd->GetDeviceMemoryOpaqueCaptureAddressKHR;
        if (fn_oca && (rec_flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT)) {
            VkDeviceMemoryOpaqueCaptureAddressInfo oai{VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO, nullptr, *m};
            oca = fn_oca(d, &oai);
        }
        { std::lock_guard<std::mutex> lk(dd->res_mtx); dd->mem_mti[*m] = mai.memoryTypeIndex; }
        sm_calllog_on_alloc_memory(*m, mai.allocationSize, mai.memoryTypeIndex,
            (pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? 1u : 0u, rec_flags, oca,
            orig_dai ? orig_dai->image : VK_NULL_HANDLE, orig_dai ? orig_dai->buffer : VK_NULL_HANDLE);
        if (smrast::capture::skip_render().is_enabled()) {
            smrast::capture::skip_render().on_allocate_memory(
                d, *m, (pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0);
        }
        if (sm_calllog_is_snapshot_mode()) {
            smrast::capture::mid_session_tracker().on_alloc_mem_meta(
                *m, mai.allocationSize, mai.memoryTypeIndex,
                (pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0,
                orig_dai ? orig_dai->image : VK_NULL_HANDLE,
                orig_dai ? orig_dai->buffer : VK_NULL_HANDLE);
        }
    }
    return r;
}

VKAPI_ATTR void VKAPI_CALL hk_FreeMemory(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks* c) {
    DevData* dd = get_dev(d);
    if (g_sm_calllog_enabled && m) {
        if (smrast::capture::skip_render().is_enabled()) {
            smrast::capture::skip_render().on_free_memory(d, m);
        }
        sm_calllog_on_free_memory(m); // unprotects & drops write-watch BEFORE kernel unmaps!
        std::lock_guard<std::mutex> lk(dd->res_mtx);
        dd->mem_mti.erase(m);
    }
    dd->FreeMemory(d, m, c);
}

VKAPI_ATTR VkResult VKAPI_CALL hk_MapMemory(
    VkDevice d, VkDeviceMemory m, VkDeviceSize off, VkDeviceSize sz, VkMemoryMapFlags fl, void** pp) {
    DevData* dd = get_dev(d);
    VkResult r = dd->MapMemory(d, m, off, sz, fl, pp);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && pp && *pp) {
        uint32_t prop_flags = 0;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto it = dd->mem_mti.find(m);
            if (it != dd->mem_mti.end() && it->second < dd->mem_props.memoryTypeCount)
                prop_flags = dd->mem_props.memoryTypes[it->second].propertyFlags;
        }
        bool is_dl = (prop_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        sm_calllog_on_map_memory(m, *pp, off, sz, is_dl, prop_flags, pp);
    }
    return r;
}

VKAPI_ATTR void VKAPI_CALL hk_UnmapMemory(VkDevice d, VkDeviceMemory m) {
    DevData* dd = get_dev(d);
    if (g_sm_calllog_enabled && m) sm_calllog_on_unmap_memory(m);
    dd->UnmapMemory(d, m);
}

VKAPI_ATTR VkResult VKAPI_CALL hk_FlushMappedMemoryRanges(
    VkDevice d, uint32_t cnt, const VkMappedMemoryRange* ranges) {
    DevData* dd = get_dev(d);
    if (g_sm_calllog_enabled && cnt > 0u && ranges && sm_calllog_has_shadowed_slabs()) {
        sm_calllog_on_flush_mapped_memory_ranges(cnt, ranges);
    }
    return dd->FlushMappedMemoryRanges(d, cnt, ranges);
}

#ifdef VK_KHR_MAP_MEMORY_2_EXTENSION_NAME
VKAPI_ATTR VkResult VKAPI_CALL hk_MapMemory2KHR(VkDevice d, const VkMemoryMapInfoKHR* info, void** pp) {
    DevData* dd = get_dev(d);
    VkResult r = dd->MapMemory2KHR(d, info, pp);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && info && pp && *pp) {
        uint32_t prop_flags = 0;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto it = dd->mem_mti.find(info->memory);
            if (it != dd->mem_mti.end() && it->second < dd->mem_props.memoryTypeCount)
                prop_flags = dd->mem_props.memoryTypes[it->second].propertyFlags;
        }
        bool is_dl = (prop_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        sm_calllog_on_map_memory(info->memory, *pp, info->offset, info->size, is_dl, prop_flags, pp);
    }
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL hk_UnmapMemory2KHR(VkDevice d, const VkMemoryUnmapInfoKHR* info) {
    DevData* dd = get_dev(d);
    if (g_sm_calllog_enabled && info && info->memory) sm_calllog_on_unmap_memory(info->memory);
    return dd->UnmapMemory2KHR(d, info);
}
#endif

VKAPI_ATTR VkResult VKAPI_CALL hk_CreateBuffer(
    VkDevice d, const VkBufferCreateInfo* ci, const VkAllocationCallbacks* c, VkBuffer* out) {
    DevData* dd = get_dev(d);
    if (!g_sm_calllog_enabled || !ci) return dd->CreateBuffer(d, ci, c, out);
    VkBufferCreateInfo bci = *ci;
    VkBufferUsageFlags u = ci->usage;
    const VkBufferUsageFlags2CreateInfoKHR* orig_u2 = nullptr;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR) {
            orig_u2 = reinterpret_cast<const VkBufferUsageFlags2CreateInfoKHR*>(n);
            u |= (VkBufferUsageFlags)orig_u2->usage;
        }
    }
    bool injected_cr = false;
    if (dd->has_bda_cr && (u & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) &&
        !(bci.flags & VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT)) {
        bci.flags |= VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        injected_cr = true;
    }
    bool injected_tsrc = false;
    VkBufferUsageFlags2CreateInfoKHR u2_copy{};
    if (sm_calllog_is_snapshot_mode() && !(u & VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) {
        if (orig_u2) {
            // Safe prepend: Vulkan takes first occurrence or we only modify when orig_u2 is head of pNext
            if (ci->pNext == orig_u2) {
                u2_copy = *orig_u2;
                u2_copy.usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
                bci.pNext = &u2_copy;
                injected_tsrc = true;
            }
        } else {
            bci.usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            injected_tsrc = true;
        }
    }
    VkResult r = dd->CreateBuffer(d, &bci, c, out);
    if (r != VK_SUCCESS && injected_tsrc) {
        injected_tsrc = false;
        bci.usage = ci->usage;
        bci.pNext = ci->pNext;
        r = dd->CreateBuffer(d, &bci, c, out);
    }
    if (r != VK_SUCCESS && injected_cr) {
        injected_cr = false;
        bci.flags = ci->flags;
        r = dd->CreateBuffer(d, &bci, c, out);
    }
    if (r == VK_SUCCESS && out && *out) {
        const VkBufferUsageFlags eff_u = injected_tsrc ? (u | VK_BUFFER_USAGE_TRANSFER_SRC_BIT) : u;
        uint64_t oca = 0ULL;
        auto fn_boca = dd->GetBufferOpaqueCaptureAddress ? dd->GetBufferOpaqueCaptureAddress : dd->GetBufferOpaqueCaptureAddressKHR;
        if (fn_boca && (bci.flags & VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT)) {
            VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, *out};
            oca = fn_boca(d, &ai);
        }
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            dd->buf_sizes[*out] = bci.size;
            dd->buf_usages[*out] = u;
        }
        sm_calllog_on_create_buffer(*out, &bci, eff_u, oca);
        if (sm_calllog_is_snapshot_mode()) {
            smrast::capture::mid_session_tracker().on_create_buf_meta(
                *out, bci.size, (eff_u & VK_BUFFER_USAGE_TRANSFER_SRC_BIT) != 0, oca);
        }
    }
    return r;
}

VKAPI_ATTR void VKAPI_CALL hk_DestroyBuffer(VkDevice d, VkBuffer b, const VkAllocationCallbacks* c) {
    DevData* dd = get_dev(d);
    std::unique_lock<std::mutex> slk(dd->submit_mtx, std::defer_lock);
    if (dd->lockstep_submit) slk.lock();
    if (g_sm_calllog_enabled && b) {
        if (smrast::capture::skip_render().is_enabled()) {
            smrast::capture::skip_render().on_destroy_buffer(d, b);
        }
        sm_calllog_on_destroy_obj(SMCL_DESTROY_BUF, (uint64_t)(uintptr_t)b);
        std::lock_guard<std::mutex> lk(dd->res_mtx);
        dd->buf_sizes.erase(b);
        dd->buf_usages.erase(b);
    }
    dd->DestroyBuffer(d, b, c);
}

VKAPI_ATTR VkResult VKAPI_CALL hk_BindBufferMemory(VkDevice d, VkBuffer b, VkDeviceMemory m, VkDeviceSize off) {
    DevData* dd = get_dev(d);
    VkResult r = dd->BindBufferMemory(d, b, m, off);
    if (r == VK_SUCCESS && g_sm_calllog_enabled) {
        VkDeviceSize sz = 0; VkBufferUsageFlags u = 0;
        {
            std::lock_guard<std::mutex> lk(dd->res_mtx);
            auto sit = dd->buf_sizes.find(b); if (sit != dd->buf_sizes.end()) sz = sit->second;
            auto uit = dd->buf_usages.find(b); if (uit != dd->buf_usages.end()) u = uit->second;
        }
        sm_calllog_on_bind_buffer_mem(b, m, u, off, sz);
        if (smrast::capture::skip_render().is_enabled()) {
            smrast::capture::skip_render().on_bind_buffer_memory(d, b, m);
        }
        if (sm_calllog_is_snapshot_mode()) {
            smrast::capture::mid_session_tracker().on_bind_buf_meta(b, m, off);
        }
    }
    return r;
}

static VkResult do_BindBufferMemory2(PFN_vkBindBufferMemory2 fn, VkDevice d, uint32_t cnt, const VkBindBufferMemoryInfo* infos) {
    DevData* dd = get_dev(d);
    VkResult r = fn(d, cnt, infos);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && infos) {
        for (uint32_t i = 0; i < cnt; ++i) {
            VkDeviceSize sz = 0; VkBufferUsageFlags u = 0;
            {
                std::lock_guard<std::mutex> lk(dd->res_mtx);
                auto sit = dd->buf_sizes.find(infos[i].buffer); if (sit != dd->buf_sizes.end()) sz = sit->second;
                auto uit = dd->buf_usages.find(infos[i].buffer); if (uit != dd->buf_usages.end()) u = uit->second;
            }
            sm_calllog_on_bind_buffer_mem(infos[i].buffer, infos[i].memory, u, infos[i].memoryOffset, sz);
            if (smrast::capture::skip_render().is_enabled()) {
                smrast::capture::skip_render().on_bind_buffer_memory(d, infos[i].buffer, infos[i].memory);
            }
            if (sm_calllog_is_snapshot_mode()) {
                smrast::capture::mid_session_tracker().on_bind_buf_meta(infos[i].buffer, infos[i].memory, infos[i].memoryOffset);
            }
        }
    }
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL hk_BindBufferMemory2(VkDevice d, uint32_t c, const VkBindBufferMemoryInfo* i) { return do_BindBufferMemory2(get_dev(d)->BindBufferMemory2, d, c, i); }
VKAPI_ATTR VkResult VKAPI_CALL hk_BindBufferMemory2KHR(VkDevice d, uint32_t c, const VkBindBufferMemoryInfo* i) { return do_BindBufferMemory2(get_dev(d)->BindBufferMemory2KHR, d, c, i); }

static VkDeviceAddress do_GetBDA(PFN_vkGetBufferDeviceAddress fn, VkDevice d, const VkBufferDeviceAddressInfo* info) {
    VkDeviceAddress bda = fn(d, info);
    if (g_sm_calllog_enabled && info && info->buffer && bda) {
        sm_calllog_on_get_bda(info->buffer, bda);
        if (sm_calllog_is_snapshot_mode()) {
            smrast::capture::mid_session_tracker().on_get_buf_bda_meta(info->buffer, bda);
        }
    }
    return bda;
}
VKAPI_ATTR VkDeviceAddress VKAPI_CALL hk_GetBufferDeviceAddress(VkDevice d, const VkBufferDeviceAddressInfo* i) { return do_GetBDA(get_dev(d)->GetBufferDeviceAddress, d, i); }
VKAPI_ATTR VkDeviceAddress VKAPI_CALL hk_GetBufferDeviceAddressKHR(VkDevice d, const VkBufferDeviceAddressInfo* i) { return do_GetBDA(get_dev(d)->GetBufferDeviceAddressKHR, d, i); }
VKAPI_ATTR VkDeviceAddress VKAPI_CALL hk_GetBufferDeviceAddressEXT(VkDevice d, const VkBufferDeviceAddressInfo* i) { return do_GetBDA(get_dev(d)->GetBufferDeviceAddressEXT, d, i); }


VKAPI_ATTR VkResult VKAPI_CALL hk_QueueBindSparse(VkQueue q, uint32_t cnt, const VkBindSparseInfo* infos, VkFence f) {
    DevData* dd = get_dev(q);
    if (g_sm_calllog_enabled && cnt > 0 && infos) {
        if (dd->mq_mode) {
            uint8_t qslot = get_queue_slot(dd, q);
            {
                std::lock_guard<std::mutex> lk(dd->submit_mtx);
                for (uint32_t i = 0; i < cnt; ++i) {
                    const VkTimelineSemaphoreSubmitInfo* tsi = nullptr;
                    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(infos[i].pNext); n; n = n->pNext) {
                        if (n->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                            tsi = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(n);
                            break;
                        }
                    }
                    std::vector<SmClSemOp> waits, sigs;
                    if (tsi && tsi->pWaitSemaphoreValues && infos[i].pWaitSemaphores) {
                        uint32_t wc = std::min(infos[i].waitSemaphoreCount, tsi->waitSemaphoreValueCount);
                        for (uint32_t w = 0; w < wc; ++w) {
                            uint64_t sh = (uint64_t)(uintptr_t)infos[i].pWaitSemaphores[w];
                            if (sh && tsi->pWaitSemaphoreValues[w] > 0 && dd->sem_is_timeline.count(sh)) {
                                waits.push_back({sh, tsi->pWaitSemaphoreValues[w], (uint64_t)VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT});
                            }
                        }
                    }
                    if (tsi && tsi->pSignalSemaphoreValues && infos[i].pSignalSemaphores) {
                        uint32_t sc = std::min(infos[i].signalSemaphoreCount, tsi->signalSemaphoreValueCount);
                        for (uint32_t s = 0; s < sc; ++s) {
                            uint64_t sh = (uint64_t)(uintptr_t)infos[i].pSignalSemaphores[s];
                            if (sh && tsi->pSignalSemaphoreValues[s] > 0 && dd->sem_is_timeline.count(sh)) {
                                sigs.push_back({sh, tsi->pSignalSemaphoreValues[s], (uint64_t)VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT});
                            }
                        }
                    }
                    if (sm_calllog_is_snapshot_mode()) {
                        std::vector<uint64_t> bw, bs;
                        for (uint32_t w = 0; w < infos[i].waitSemaphoreCount && infos[i].pWaitSemaphores; ++w) {
                            uint64_t sh = (uint64_t)(uintptr_t)infos[i].pWaitSemaphores[w];
                            if (sh && dd->sem_is_timeline.count(sh) == 0) bw.push_back(sh);
                        }
                        for (uint32_t si = 0; si < infos[i].signalSemaphoreCount && infos[i].pSignalSemaphores; ++si) {
                            uint64_t sh = (uint64_t)(uintptr_t)infos[i].pSignalSemaphores[si];
                            if (sh && dd->sem_is_timeline.count(sh) == 0) bs.push_back(sh);
                        }
                        if (!bw.empty() || !bs.empty()) {
                            smrast::capture::mid_session_tracker().on_submit_apply(
                                bw.empty() ? nullptr : bw.data(), (uint32_t)bw.size(),
                                nullptr, 0u,
                                bs.empty() ? nullptr : bs.data(), (uint32_t)bs.size());
                        }
                    }
                    sm_calllog_emit_bind_sparse_mq(qslot, waits.data(), (uint32_t)waits.size(),
                                                   sigs.data(), (uint32_t)sigs.size(), 1u, &infos[i]);
                }
            }
            VkResult r = dd->QueueBindSparse(q, cnt, infos, f);
            if (r == VK_SUCCESS && dd->lockstep_submit && dd->QueueWaitIdle) dd->QueueWaitIdle(q);
            return r;
        }
        std::unique_lock<std::mutex> lk(dd->submit_mtx);
        bool all_ready = true;
        for (uint32_t i = 0; i < cnt; ++i) {
            const VkTimelineSemaphoreSubmitInfo* tsi = nullptr;
            for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(infos[i].pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                    tsi = reinterpret_cast<const VkTimelineSemaphoreSubmitInfo*>(n);
                    break;
                }
            }
            DevData::PendingSubmit entry;
            if (tsi && tsi->pWaitSemaphoreValues && infos[i].pWaitSemaphores) {
                uint32_t wc = std::min(infos[i].waitSemaphoreCount, tsi->waitSemaphoreValueCount);
                for (uint32_t w = 0; w < wc; ++w) {
                    if (tsi->pWaitSemaphoreValues[w] > 0 && infos[i].pWaitSemaphores[w]) {
                        uint64_t sh = (uint64_t)(uintptr_t)infos[i].pWaitSemaphores[w];
                        entry.waits.push_back({sh, tsi->pWaitSemaphoreValues[w]});
                        auto it = dd->sem_val.find(sh);
                        if (it != dd->sem_val.end() && it->second < tsi->pWaitSemaphoreValues[w]) all_ready = false;
                    }
                }
            }
            if (tsi && tsi->pSignalSemaphoreValues && infos[i].pSignalSemaphores) {
                uint32_t sc = std::min(infos[i].signalSemaphoreCount, tsi->signalSemaphoreValueCount);
                for (uint32_t s = 0; s < sc; ++s) {
                    if (tsi->pSignalSemaphoreValues[s] > 0 && infos[i].pSignalSemaphores[s])
                        entry.signals.push_back({(uint64_t)(uintptr_t)infos[i].pSignalSemaphores[s], tsi->pSignalSemaphoreValues[s]});
                }
            }
            std::vector<uint8_t> sp_pkt;
            if (sm_calllog_serialize_bind_sparse(1u, &infos[i], sp_pkt)) entry.raw_ops = std::move(sp_pkt);
            if (!entry.raw_ops.empty() || !entry.signals.empty()) {
                uint64_t p_before = dd->stat_parked_submits;
                record_submit_entry_locked(dd, std::move(entry));
                if (dd->stat_parked_submits > p_before) dd->stat_sparse_parked++;
            }
        }
        bool hold_lock = dd->lockstep_submit && all_ready && dd->pending_submits.empty();
        if (!hold_lock) lk.unlock();
        VkResult r = dd->QueueBindSparse(q, cnt, infos, f);
        if (r == VK_SUCCESS && hold_lock && dd->QueueWaitIdle) dd->QueueWaitIdle(q);
        return r;
    }
    VkResult r = dd->QueueBindSparse(q, cnt, infos, f);
    if (r == VK_SUCCESS && dd->lockstep_submit && dd->QueueWaitIdle) dd->QueueWaitIdle(q);
    return r;
}

static bool image_format_supports(InstData* id, VkPhysicalDevice pd, const VkImageCreateInfo& ici) {
    if (!id || !id->GetPhysicalDeviceImageFormatProperties) return true;
    VkImageFormatProperties ifp{};
    VkResult qr = id->GetPhysicalDeviceImageFormatProperties(
        pd, ici.format, ici.imageType, ici.tiling, ici.usage, ici.flags, &ifp);
    if (qr != VK_SUCCESS) return false;
    return (ifp.sampleCounts & ici.samples) != 0;
}

VKAPI_ATTR VkResult VKAPI_CALL hk_CreateImage(VkDevice d, const VkImageCreateInfo* ci, const VkAllocationCallbacks* c, VkImage* out) {
    DevData* dd = get_dev(d);
    if (!ci) return dd->CreateImage(d, ci, c, out);
    VkImageCreateInfo ici = *ci;
    bool augmented = false;
    if (g_sm_calllog_enabled) {
        InstData* id = get_inst(dd->pd);
        if (sm_calllog_is_snapshot_mode()) {
            if (ici.samples == VK_SAMPLE_COUNT_1_BIT) {
                if (!(ici.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
                    !(ici.usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT)) {
                    VkImageCreateInfo cand = ici;
                    cand.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                    if (image_format_supports(id, dd->pd, cand)) {
                        ici = cand;
                        augmented = true;
                    }
                }
            } else {
                VkImageCreateInfo cand = ici;
                cand.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
                if (smrast::replay::snap_vk_format_srgb_to_unorm(ici.format) != ici.format) {
                    cand.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
                }
                if (image_format_supports(id, dd->pd, cand)) {
                    ici = cand;
                    augmented = true;
                } else if (cand.flags != ici.flags) {
                    cand.flags = ici.flags;
                    if (image_format_supports(id, dd->pd, cand)) {
                        ici = cand;
                        augmented = true;
                    }
                }
            }
        } else if (ici.samples == VK_SAMPLE_COUNT_1_BIT &&
                   (smrast::capture::format_aspect_mask(ici.format) & VK_IMAGE_ASPECT_DEPTH_BIT) != 0u &&
                   !(ici.usage & VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) &&
                   !(ici.usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
            VkImageCreateInfo cand = ici;
            cand.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            if (image_format_supports(id, dd->pd, cand)) {
                ici = cand;
                augmented = true;
            }
        }
    }
    VkResult r = dd->CreateImage(d, &ici, c, out);
    if (r != VK_SUCCESS && augmented) {
        ici = *ci;
        augmented = false;
        r = dd->CreateImage(d, &ici, c, out);
    }
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out) {
        sm_calllog_on_create_image(*out, &ici);
        if (sm_calllog_is_snapshot_mode()) {
            smrast::capture::mid_session_tracker().on_create_img_meta(*out, ici);
        }
    }
    return r;
}
VKAPI_ATTR void VKAPI_CALL hk_DestroyImage(VkDevice d, VkImage im, const VkAllocationCallbacks* c) {
    DevData* dd = get_dev(d);
    std::unique_lock<std::mutex> slk(dd->submit_mtx, std::defer_lock);
    if (dd->lockstep_submit) slk.lock();
    if (im) {
        {
            std::lock_guard<std::mutex> dlk(dd->depth_cand_mtx);
            dd->frame_depth_cands.erase(im);
            dd->last_frame_depth_cands.erase(im);
        }
        {
            std::lock_guard<std::mutex> zlk(dd->zsnap_mid_mtx);
            uint32_t out_n = 0u;
            for (uint32_t i = 0u; i < dd->zsnap_recent_target_cnt; ++i) {
                if (dd->zsnap_recent_targets[i] != im) {
                    dd->zsnap_recent_targets[out_n++] = dd->zsnap_recent_targets[i];
                }
            }
            for (uint32_t i = out_n; i < DevData::kZsnapRecentTargetCap; ++i) {
                dd->zsnap_recent_targets[i] = VK_NULL_HANDLE;
            }
            dd->zsnap_recent_target_cnt = out_n;
        }
    }
    if (g_sm_calllog_enabled && im) {
        if (smrast::capture::skip_render().is_enabled()) {
            smrast::capture::skip_render().on_destroy_image(d, im);
        }
        sm_calllog_on_destroy_obj(SMCL_DESTROY_IMG, (uint64_t)(uintptr_t)im);
    }
    dd->DestroyImage(d, im, c);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_BindImageMemory(VkDevice d, VkImage im, VkDeviceMemory m, VkDeviceSize off) {
    DevData* dd = get_dev(d);
    VkResult r = dd->BindImageMemory(d, im, m, off);
    if (r == VK_SUCCESS && g_sm_calllog_enabled) {
        sm_calllog_on_bind_image_mem(im, m, off);
        if (sm_calllog_is_snapshot_mode()) {
            VkDeviceSize req_sz = 0ull;
            if (dd->GetImageMemoryRequirements && im) {
                VkMemoryRequirements mr{};
                dd->GetImageMemoryRequirements(d, im, &mr);
                req_sz = mr.size;
            }
            smrast::capture::mid_session_tracker().on_bind_img_meta(im, m, off, req_sz);
        }
    }
    return r;
}
static VkResult do_BindImageMemory2(PFN_vkBindImageMemory2 fn, VkDevice d, uint32_t cnt, const VkBindImageMemoryInfo* infos) {
    DevData* dd = get_dev(d);
    VkResult r = fn(d, cnt, infos);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && infos) {
        for (uint32_t i = 0; i < cnt; ++i) {
            sm_calllog_on_bind_image_mem(infos[i].image, infos[i].memory, infos[i].memoryOffset);
            if (sm_calllog_is_snapshot_mode()) {
                VkDeviceSize req_sz = 0ull;
                if (dd->GetImageMemoryRequirements && infos[i].image) {
                    VkMemoryRequirements mr{};
                    dd->GetImageMemoryRequirements(d, infos[i].image, &mr);
                    req_sz = mr.size;
                }
                smrast::capture::mid_session_tracker().on_bind_img_meta(
                    infos[i].image, infos[i].memory, infos[i].memoryOffset, req_sz);
            }
        }
    }
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL hk_BindImageMemory2(VkDevice d, uint32_t c, const VkBindImageMemoryInfo* i) { return do_BindImageMemory2(get_dev(d)->BindImageMemory2, d, c, i); }
VKAPI_ATTR VkResult VKAPI_CALL hk_BindImageMemory2KHR(VkDevice d, uint32_t c, const VkBindImageMemoryInfo* i) { return do_BindImageMemory2(get_dev(d)->BindImageMemory2KHR, d, c, i); }

VKAPI_ATTR VkResult VKAPI_CALL hk_CreateImageView(VkDevice d, const VkImageViewCreateInfo* ci, const VkAllocationCallbacks* c, VkImageView* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateImageView(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out) {
        sm_calllog_on_create_image_view(*out, ci);
        if (ci && smrast::capture::skip_render().is_enabled()) {
            smrast::capture::skip_render().on_create_image_view(d, *out, ci->image);
        }
        if (sm_calllog_is_snapshot_mode() && ci) {
            smrast::capture::mid_session_tracker().on_create_iview_meta(*out, ci->image, ci->subresourceRange);
        }
    }
    return r;
}
VKAPI_ATTR void VKAPI_CALL hk_DestroyImageView(VkDevice d, VkImageView v, const VkAllocationCallbacks* c) {
    DevData* dd = get_dev(d);
    std::unique_lock<std::mutex> slk(dd->submit_mtx, std::defer_lock);
    if (dd->lockstep_submit) slk.lock();
    if (g_sm_calllog_enabled && v) {
        if (smrast::capture::skip_render().is_enabled()) {
            smrast::capture::skip_render().on_destroy_image_view(d, v);
        }
        sm_calllog_on_destroy_obj(SMCL_DESTROY_IVIEW, (uint64_t)(uintptr_t)v);
    }
    dd->DestroyImageView(d, v, c);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateBufferView(VkDevice d, const VkBufferViewCreateInfo* ci, const VkAllocationCallbacks* c, VkBufferView* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateBufferView(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out) sm_calllog_on_create_buffer_view(*out, ci);
    return r;
}
VKAPI_ATTR void VKAPI_CALL hk_DestroyBufferView(VkDevice d, VkBufferView v, const VkAllocationCallbacks* c) {
    if (g_sm_calllog_enabled && v) sm_calllog_on_destroy_obj(SMCL_DESTROY_BVIEW, (uint64_t)(uintptr_t)v);
    get_dev(d)->DestroyBufferView(d, v, c);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateSampler(VkDevice d, const VkSamplerCreateInfo* ci, const VkAllocationCallbacks* c, VkSampler* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateSampler(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out) sm_calllog_on_create_sampler(*out, ci);
    return r;
}
VKAPI_ATTR void VKAPI_CALL hk_DestroySampler(VkDevice d, VkSampler s, const VkAllocationCallbacks* c) {
    if (g_sm_calllog_enabled && s) sm_calllog_on_destroy_obj(SMCL_DESTROY_SAMP, (uint64_t)(uintptr_t)s);
    get_dev(d)->DestroySampler(d, s, c);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateShaderModule(VkDevice d, const VkShaderModuleCreateInfo* ci, const VkAllocationCallbacks* c, VkShaderModule* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateShaderModule(d, ci, c, out);
    if (r == VK_SUCCESS && out && *out && ci) {
        if (g_sm_calllog_enabled)
            sm_calllog_on_shader_module((uint64_t)(uintptr_t)*out, ci->pCode, ci->codeSize);
        if (__builtin_expect(smrast::capture::skip_render().is_enabled(), 0))
            smrast::capture::skip_render().on_create_shader_module(d, *out, ci->pCode, ci->codeSize);
    }
    return r;
}
VKAPI_ATTR void VKAPI_CALL hk_DestroyShaderModule(VkDevice d, VkShaderModule m, const VkAllocationCallbacks* c) {
    if (m) {
        if (g_sm_calllog_enabled) sm_calllog_on_destroy_obj(SMCL_DESTROY_MOD, (uint64_t)(uintptr_t)m);
        if (__builtin_expect(smrast::capture::skip_render().is_enabled(), 0))
            smrast::capture::skip_render().on_destroy_shader_module(d, m);
    }
    get_dev(d)->DestroyShaderModule(d, m, c);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateDescriptorSetLayout(VkDevice d, const VkDescriptorSetLayoutCreateInfo* ci, const VkAllocationCallbacks* c, VkDescriptorSetLayout* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateDescriptorSetLayout(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out) sm_calllog_on_create_dsl(*out, ci);
    return r;
}
VKAPI_ATTR void VKAPI_CALL hk_DestroyDescriptorSetLayout(VkDevice d, VkDescriptorSetLayout l, const VkAllocationCallbacks* c) {
    if (g_sm_calllog_enabled && l) sm_calllog_on_destroy_obj(SMCL_DESTROY_DSL, (uint64_t)(uintptr_t)l);
    get_dev(d)->DestroyDescriptorSetLayout(d, l, c);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_CreatePipelineLayout(VkDevice d, const VkPipelineLayoutCreateInfo* ci, const VkAllocationCallbacks* c, VkPipelineLayout* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreatePipelineLayout(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out) sm_calllog_on_create_pipe_layout(*out, ci);
    return r;
}
VKAPI_ATTR void VKAPI_CALL hk_DestroyPipelineLayout(VkDevice d, VkPipelineLayout l, const VkAllocationCallbacks* c) {
    if (g_sm_calllog_enabled && l) sm_calllog_on_destroy_obj(SMCL_DESTROY_PL, (uint64_t)(uintptr_t)l);
    get_dev(d)->DestroyPipelineLayout(d, l, c);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateRenderPass(VkDevice d, const VkRenderPassCreateInfo* ci, const VkAllocationCallbacks* c, VkRenderPass* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateRenderPass(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out) {
        sm_calllog_on_create_render_pass(*out, ci);
        if (sm_calllog_is_snapshot_mode() && ci) {
            std::vector<smrast::capture::RpAttFinalLayout> finals(ci->attachmentCount);
            for (uint32_t i = 0; i < ci->attachmentCount; ++i) {
                const auto& a = ci->pAttachments[i];
                finals[i].aspect_mask = smrast::capture::format_aspect_mask(a.format);
                finals[i].final_layout = a.finalLayout;
                finals[i].load_clear = (a.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
                finals[i].store_dont_care = (a.storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE);
            }
            smrast::capture::mid_session_tracker().on_create_rp_meta(*out, std::move(finals));
        }
    }
    return r;
}
static VkResult do_CreateRenderPass2(PFN_vkCreateRenderPass2 fn, VkDevice d, const VkRenderPassCreateInfo2* ci, const VkAllocationCallbacks* c, VkRenderPass* out) {
    VkResult r = fn(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out && ci) {
        std::vector<VkAttachmentDescription> atts(ci->attachmentCount);
        for (uint32_t i = 0; i < ci->attachmentCount; ++i) {
            const auto& a = ci->pAttachments[i];
            atts[i] = {a.flags, a.format, a.samples, a.loadOp, a.storeOp, a.stencilLoadOp, a.stencilStoreOp, a.initialLayout, a.finalLayout};
        }
        std::vector<VkSubpassDescription> sps(ci->subpassCount);
        std::vector<std::vector<VkAttachmentReference>> cols(ci->subpassCount), ress(ci->subpassCount), ins(ci->subpassCount);
        std::vector<VkAttachmentReference> deps(ci->subpassCount);
        for (uint32_t s = 0; s < ci->subpassCount; ++s) {
            const auto& sp = ci->pSubpasses[s];
            cols[s].resize(sp.colorAttachmentCount);
            for (uint32_t k = 0; k < sp.colorAttachmentCount; ++k) cols[s][k] = {sp.pColorAttachments[k].attachment, sp.pColorAttachments[k].layout};
            if (sp.pResolveAttachments && sp.colorAttachmentCount > 0u) {
                ress[s].resize(sp.colorAttachmentCount);
                for (uint32_t k = 0; k < sp.colorAttachmentCount; ++k) ress[s][k] = {sp.pResolveAttachments[k].attachment, sp.pResolveAttachments[k].layout};
            }
            ins[s].resize(sp.inputAttachmentCount);
            for (uint32_t k = 0; k < sp.inputAttachmentCount; ++k) ins[s][k] = {sp.pInputAttachments[k].attachment, sp.pInputAttachments[k].layout};
            sps[s] = {};
            sps[s].flags = sp.flags;
            sps[s].pipelineBindPoint = sp.pipelineBindPoint;
            sps[s].colorAttachmentCount = sp.colorAttachmentCount;
            sps[s].pColorAttachments = cols[s].empty() ? nullptr : cols[s].data();
            sps[s].pResolveAttachments = ress[s].empty() ? nullptr : ress[s].data();
            sps[s].inputAttachmentCount = sp.inputAttachmentCount;
            sps[s].pInputAttachments = ins[s].empty() ? nullptr : ins[s].data();
            if (sp.pDepthStencilAttachment) {
                deps[s] = {sp.pDepthStencilAttachment->attachment, sp.pDepthStencilAttachment->layout};
                sps[s].pDepthStencilAttachment = &deps[s];
            }
        }
        std::vector<VkSubpassDependency> rp_deps(ci->dependencyCount);
        for (uint32_t d_i = 0; d_i < ci->dependencyCount; ++d_i) {
            const auto& sd = ci->pDependencies[d_i];
            rp_deps[d_i] = {sd.srcSubpass, sd.dstSubpass, sd.srcStageMask, sd.dstStageMask, sd.srcAccessMask, sd.dstAccessMask, sd.dependencyFlags};
        }
        VkRenderPassCreateInfo rp1{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, nullptr, ci->flags,
            (uint32_t)atts.size(), atts.empty() ? nullptr : atts.data(),
            (uint32_t)sps.size(), sps.empty() ? nullptr : sps.data(),
            (uint32_t)rp_deps.size(), rp_deps.empty() ? nullptr : rp_deps.data()};
        sm_calllog_on_create_render_pass(*out, &rp1);
        if (sm_calllog_is_snapshot_mode()) {
            std::vector<smrast::capture::RpAttFinalLayout> finals(ci->attachmentCount);
            for (uint32_t i = 0; i < ci->attachmentCount; ++i) {
                const auto& a = ci->pAttachments[i];
                finals[i].aspect_mask = smrast::capture::format_aspect_mask(a.format);
                finals[i].final_layout = a.finalLayout;
                finals[i].load_clear = (a.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR);
                finals[i].store_dont_care = (a.storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE);
                for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(a.pNext); n; n = n->pNext) {
                    if (n->sType == VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_STENCIL_LAYOUT) {
                        const auto* sl = reinterpret_cast<const VkAttachmentDescriptionStencilLayout*>(n);
                        finals[i].has_separate_stencil = true;
                        finals[i].stencil_final_layout = sl->stencilFinalLayout;
                    }
                }
            }
            smrast::capture::mid_session_tracker().on_create_rp_meta(*out, std::move(finals));
        }
    }
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateRenderPass2(VkDevice d, const VkRenderPassCreateInfo2* ci, const VkAllocationCallbacks* c, VkRenderPass* o) { return do_CreateRenderPass2(get_dev(d)->CreateRenderPass2, d, ci, c, o); }
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateRenderPass2KHR(VkDevice d, const VkRenderPassCreateInfo2* ci, const VkAllocationCallbacks* c, VkRenderPass* o) { return do_CreateRenderPass2(get_dev(d)->CreateRenderPass2KHR, d, ci, c, o); }
VKAPI_ATTR void VKAPI_CALL hk_DestroyRenderPass(VkDevice d, VkRenderPass rp, const VkAllocationCallbacks* c) {
    if (g_sm_calllog_enabled && rp) sm_calllog_on_destroy_obj(SMCL_DESTROY_RP, (uint64_t)(uintptr_t)rp);
    get_dev(d)->DestroyRenderPass(d, rp, c);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateFramebuffer(VkDevice d, const VkFramebufferCreateInfo* ci, const VkAllocationCallbacks* c, VkFramebuffer* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateFramebuffer(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out) {
        sm_calllog_on_create_framebuffer(*out, ci);
        if (ci && smrast::capture::skip_render().is_enabled()) {
            smrast::capture::skip_render().on_create_framebuffer(d, *out, ci);
        }
        if (sm_calllog_is_snapshot_mode() && ci) {
            std::vector<VkImageView> atts;
            if (!(ci->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) && ci->pAttachments && ci->attachmentCount > 0) {
                atts.assign(ci->pAttachments, ci->pAttachments + ci->attachmentCount);
            }
            smrast::capture::mid_session_tracker().on_create_fb_meta(*out, std::move(atts));
        }
    }
    return r;
}
VKAPI_ATTR void VKAPI_CALL hk_DestroyFramebuffer(VkDevice d, VkFramebuffer fb, const VkAllocationCallbacks* c) {
    if (g_sm_calllog_enabled && fb) {
        if (smrast::capture::skip_render().is_enabled()) {
            smrast::capture::skip_render().on_destroy_framebuffer(d, fb);
        }
        sm_calllog_on_destroy_obj(SMCL_DESTROY_FB, (uint64_t)(uintptr_t)fb);
    }
    get_dev(d)->DestroyFramebuffer(d, fb, c);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateGraphicsPipelines(
    VkDevice d, VkPipelineCache pc, uint32_t cnt, const VkGraphicsPipelineCreateInfo* cis, const VkAllocationCallbacks* c, VkPipeline* outs) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateGraphicsPipelines(d, pc, cnt, cis, c, outs);
    if ((r == VK_SUCCESS || r == VK_PIPELINE_COMPILE_REQUIRED) && cis && outs) {
        const bool sr_en = __builtin_expect(smrast::capture::skip_render().is_enabled(), 0);
        for (uint32_t i = 0; i < cnt; ++i) {
            if (!outs[i]) continue;
            if (g_sm_calllog_enabled) sm_calllog_on_create_gfx_pipe(outs[i], &cis[i]);
            if (sr_en) smrast::capture::skip_render().on_create_graphics_pipeline(d, outs[i], &cis[i]);
        }
    }
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateComputePipelines(
    VkDevice d, VkPipelineCache pc, uint32_t cnt, const VkComputePipelineCreateInfo* cis, const VkAllocationCallbacks* c, VkPipeline* outs) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateComputePipelines(d, pc, cnt, cis, c, outs);
    if ((r == VK_SUCCESS || r == VK_PIPELINE_COMPILE_REQUIRED) && g_sm_calllog_enabled && cis && outs) {
        for (uint32_t i = 0; i < cnt; ++i) if (outs[i]) sm_calllog_on_create_comp_pipe(outs[i], &cis[i]);
    }
    return r;
}
VKAPI_ATTR void VKAPI_CALL hk_DestroyPipeline(VkDevice d, VkPipeline p, const VkAllocationCallbacks* c) {
    if (p) {
        if (g_sm_calllog_enabled) sm_calllog_on_destroy_obj(SMCL_DESTROY_PIPE, (uint64_t)(uintptr_t)p);
        if (__builtin_expect(smrast::capture::skip_render().is_enabled(), 0))
            smrast::capture::skip_render().on_destroy_pipeline(d, p);
    }
    get_dev(d)->DestroyPipeline(d, p, c);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_AllocateDescriptorSets(VkDevice d, const VkDescriptorSetAllocateInfo* ai, VkDescriptorSet* outs) {
    DevData* dd = get_dev(d);
    VkResult r = dd->AllocateDescriptorSets(d, ai, outs);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && ai && outs) {
        const VkDescriptorSetVariableDescriptorCountAllocateInfo* vdc = nullptr;
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ai->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO) {
                vdc = reinterpret_cast<const VkDescriptorSetVariableDescriptorCountAllocateInfo*>(n);
                break;
            }
        }
        for (uint32_t i = 0; i < ai->descriptorSetCount; ++i) {
            uint32_t vc = (vdc && i < vdc->descriptorSetCount && vdc->pDescriptorCounts) ? vdc->pDescriptorCounts[i] : 0u;
            sm_calllog_on_alloc_ds(outs[i], ai->pSetLayouts[i], vc, ai->descriptorPool);
            if (sm_calllog_is_snapshot_mode()) {
                smrast::capture::mid_session_tracker().on_alloc_ds_pool(ai->descriptorPool, outs[i]);
            }
        }
    }
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL hk_FreeDescriptorSets(VkDevice d, VkDescriptorPool pool, uint32_t cnt, const VkDescriptorSet* sets) {
    DevData* dd = get_dev(d);
    if (g_sm_calllog_enabled && sets && cnt > 0u) {
        if (sm_calllog_is_snapshot_mode()) {
            smrast::capture::mid_session_tracker().on_free_ds_pool(pool, cnt, sets);
        }
        for (uint32_t i = 0; i < cnt; ++i) {
            if (sets[i]) sm_calllog_on_free_ds((uint64_t)(uintptr_t)sets[i]);
        }
    }
    return dd->FreeDescriptorSets(d, pool, cnt, sets);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_ResetDescriptorPool(VkDevice d, VkDescriptorPool pool, VkDescriptorPoolResetFlags fl) {
    DevData* dd = get_dev(d);
    if (g_sm_calllog_enabled && pool) {
        sm_calllog_on_reset_or_destroy_ds_pool(pool);
        if (sm_calllog_is_snapshot_mode()) {
            smrast::capture::mid_session_tracker().on_reset_or_destroy_ds_pool(pool);
        }
    }
    return dd->ResetDescriptorPool(d, pool, fl);
}
VKAPI_ATTR void VKAPI_CALL hk_DestroyDescriptorPool(VkDevice d, VkDescriptorPool pool, const VkAllocationCallbacks* c) {
    DevData* dd = get_dev(d);
    if (g_sm_calllog_enabled && pool) {
        sm_calllog_on_reset_or_destroy_ds_pool(pool);
        if (sm_calllog_is_snapshot_mode()) {
            smrast::capture::mid_session_tracker().on_reset_or_destroy_ds_pool(pool);
        }
    }
    dd->DestroyDescriptorPool(d, pool, c);
}
VKAPI_ATTR void VKAPI_CALL hk_UpdateDescriptorSets(
    VkDevice d, uint32_t wc, const VkWriteDescriptorSet* ws, uint32_t cc, const VkCopyDescriptorSet* cs) {
    DevData* dd = get_dev(d);
    std::unique_lock<std::mutex> slk(dd->submit_mtx, std::defer_lock);
    if (dd->lockstep_submit) slk.lock();
    if (g_sm_calllog_enabled) {
        uint64_t t0 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
        sm_calllog_on_update_ds(wc, ws, cc, cs);
        if (__builtin_expect(dd->profile_cap, 0)) {
            dd->prof_upd_ds_ns.fetch_add(layer_now_ns() - t0, std::memory_order_relaxed);
            dd->prof_upd_ds_cnt.fetch_add(1u, std::memory_order_relaxed);
        }
    }
    dd->UpdateDescriptorSets(d, wc, ws, cc, cs);
}


void expand_desc_template(const DevData::DescTemplateRec& tpl,
                                 VkDescriptorSet dst_set,
                                 const void* pData,
                                 ExpandedDescWrites& out) {
    out.clear();
    if (!pData || tpl.entries.empty()) return;
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(pData);
    // Pass 1: count exact capacities so backing vectors never reallocate.
    size_t n_img = 0, n_buf = 0, n_bv = 0, n_as = 0, n_asw = 0, n_iub = 0;
    for (const auto& e : tpl.entries) {
        if (e.descriptorCount == 0) continue;
        switch (e.descriptorType) {
            case VK_DESCRIPTOR_TYPE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
                n_img += e.descriptorCount; break;
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
                n_buf += e.descriptorCount; break;
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
                n_bv += e.descriptorCount; break;
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
            case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
                n_as += e.descriptorCount; n_asw += 1; break;
#endif
#ifdef VK_EXT_INLINE_UNIFORM_BLOCK_EXTENSION_NAME
            case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
                n_iub += 1; break;
#endif
            default: break;
        }
    }
    out.writes.reserve(tpl.entries.size());
    out.imgs.reserve(n_img);
    out.bufs.reserve(n_buf);
    out.bviews.reserve(n_bv);
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
    out.ases.reserve(n_as);
    out.as_writes.reserve(n_asw);
#endif
#ifdef VK_EXT_INLINE_UNIFORM_BLOCK_EXTENSION_NAME
    out.iub_writes.reserve(n_iub);
#endif

    // Pass 2: materialize VkWriteDescriptorSet entries with stable backing pointers.
    for (const auto& e : tpl.entries) {
        if (e.descriptorCount == 0) continue;
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = dst_set;
        w.dstBinding = e.dstBinding;
        w.dstArrayElement = e.dstArrayElement;
        w.descriptorCount = e.descriptorCount;
        w.descriptorType = e.descriptorType;
        const uint8_t* base = raw + e.offset;
        bool handled = true;
        switch (e.descriptorType) {
            case VK_DESCRIPTOR_TYPE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
                size_t start = out.imgs.size();
                for (uint32_t j = 0; j < e.descriptorCount; ++j) {
                    VkDescriptorImageInfo info{};
                    memcpy(&info, base + (size_t)j * e.stride, sizeof(info));
                    out.imgs.push_back(info);
                }
                w.pImageInfo = out.imgs.data() + start;
                break;
            }
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
                size_t start = out.bufs.size();
                for (uint32_t j = 0; j < e.descriptorCount; ++j) {
                    VkDescriptorBufferInfo info{};
                    memcpy(&info, base + (size_t)j * e.stride, sizeof(info));
                    out.bufs.push_back(info);
                }
                w.pBufferInfo = out.bufs.data() + start;
                break;
            }
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
                size_t start = out.bviews.size();
                for (uint32_t j = 0; j < e.descriptorCount; ++j) {
                    VkBufferView bv = VK_NULL_HANDLE;
                    memcpy(&bv, base + (size_t)j * e.stride, sizeof(bv));
                    out.bviews.push_back(bv);
                }
                w.pTexelBufferView = out.bviews.data() + start;
                break;
            }
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
            case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: {
                size_t start = out.ases.size();
                for (uint32_t j = 0; j < e.descriptorCount; ++j) {
                    VkAccelerationStructureKHR as = VK_NULL_HANDLE;
                    memcpy(&as, base + (size_t)j * e.stride, sizeof(as));
                    out.ases.push_back(as);
                }
                VkWriteDescriptorSetAccelerationStructureKHR asw{};
                asw.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
                asw.accelerationStructureCount = e.descriptorCount;
                asw.pAccelerationStructures = out.ases.data() + start;
                out.as_writes.push_back(asw);
                w.pNext = &out.as_writes.back();
                break;
            }
#endif
#ifdef VK_EXT_INLINE_UNIFORM_BLOCK_EXTENSION_NAME
            case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK: {
                VkWriteDescriptorSetInlineUniformBlock iub{};
                iub.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK;
                iub.dataSize = e.descriptorCount;
                iub.pData = base;
                out.iub_writes.push_back(iub);
                w.pNext = &out.iub_writes.back();
                break;
            }
#endif
            default:
                handled = false;
                break;
        }
        if (handled) out.writes.push_back(w);
    }
}

static VkResult do_CreateDescTemplate(PFN_vkCreateDescriptorUpdateTemplate fn,
                                      VkDevice d,
                                      const VkDescriptorUpdateTemplateCreateInfo* ci,
                                      const VkAllocationCallbacks* c,
                                      VkDescriptorUpdateTemplate* out) {
    DevData* dd = get_dev(d);
    VkResult r = fn(d, ci, c, out);
    if (r == VK_SUCCESS && ci && out && *out) {
        auto rec = std::make_shared<DevData::DescTemplateRec>();
        rec->type = ci->templateType;
        rec->bind_point = ci->pipelineBindPoint;
        rec->layout = ci->pipelineLayout;
        rec->set = ci->set;
        if (ci->descriptorUpdateEntryCount && ci->pDescriptorUpdateEntries) {
            rec->entries.assign(ci->pDescriptorUpdateEntries,
                                ci->pDescriptorUpdateEntries + ci->descriptorUpdateEntryCount);
        }
        std::unique_lock<std::shared_mutex> lk(dd->desc_tpl_mtx);
        dd->desc_templates[(uint64_t)(uintptr_t)*out] = std::move(rec);
    }
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateDescriptorUpdateTemplate(
    VkDevice d, const VkDescriptorUpdateTemplateCreateInfo* ci, const VkAllocationCallbacks* c, VkDescriptorUpdateTemplate* out) {
    return do_CreateDescTemplate(get_dev(d)->CreateDescriptorUpdateTemplate, d, ci, c, out);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateDescriptorUpdateTemplateKHR(
    VkDevice d, const VkDescriptorUpdateTemplateCreateInfo* ci, const VkAllocationCallbacks* c, VkDescriptorUpdateTemplate* out) {
    return do_CreateDescTemplate(get_dev(d)->CreateDescriptorUpdateTemplateKHR, d, ci, c, out);
}

static void do_DestroyDescTemplate(PFN_vkDestroyDescriptorUpdateTemplate fn,
                                   VkDevice d, VkDescriptorUpdateTemplate tpl, const VkAllocationCallbacks* c) {
    DevData* dd = get_dev(d);
    if (tpl) {
        std::unique_lock<std::shared_mutex> lk(dd->desc_tpl_mtx);
        dd->desc_templates.erase((uint64_t)(uintptr_t)tpl);
    }
    fn(d, tpl, c);
}
VKAPI_ATTR void VKAPI_CALL hk_DestroyDescriptorUpdateTemplate(
    VkDevice d, VkDescriptorUpdateTemplate tpl, const VkAllocationCallbacks* c) {
    do_DestroyDescTemplate(get_dev(d)->DestroyDescriptorUpdateTemplate, d, tpl, c);
}
VKAPI_ATTR void VKAPI_CALL hk_DestroyDescriptorUpdateTemplateKHR(
    VkDevice d, VkDescriptorUpdateTemplate tpl, const VkAllocationCallbacks* c) {
    do_DestroyDescTemplate(get_dev(d)->DestroyDescriptorUpdateTemplateKHR, d, tpl, c);
}

static void do_UpdateDescWithTemplate(PFN_vkUpdateDescriptorSetWithTemplate fn,
                                      VkDevice d, VkDescriptorSet ds, VkDescriptorUpdateTemplate tpl, const void* pData) {
    DevData* dd = get_dev(d);
    std::unique_lock<std::mutex> slk(dd->submit_mtx, std::defer_lock);
    if (dd->lockstep_submit) slk.lock();
    if (g_sm_calllog_enabled && ds && tpl && pData) {
        uint64_t t0 = __builtin_expect(dd->profile_cap, 0) ? layer_now_ns() : 0ull;
        std::shared_ptr<const DevData::DescTemplateRec> tpl_rec;
        {
            std::shared_lock<std::shared_mutex> lk(dd->desc_tpl_mtx);
            auto it = dd->desc_templates.find((uint64_t)(uintptr_t)tpl);
            if (it != dd->desc_templates.end()) tpl_rec = it->second;
        }
        if (tpl_rec) {
            static thread_local ExpandedDescWrites exp;
            expand_desc_template(*tpl_rec, ds, pData, exp);
            if (!exp.writes.empty()) {
                sm_calllog_on_update_ds((uint32_t)exp.writes.size(), exp.writes.data(), 0, nullptr);
            }
        }
        if (__builtin_expect(dd->profile_cap, 0)) {
            dd->prof_upd_ds_ns.fetch_add(layer_now_ns() - t0, std::memory_order_relaxed);
            dd->prof_upd_ds_cnt.fetch_add(1u, std::memory_order_relaxed);
        }
    }
    fn(d, ds, tpl, pData);
}
VKAPI_ATTR void VKAPI_CALL hk_UpdateDescriptorSetWithTemplate(
    VkDevice d, VkDescriptorSet ds, VkDescriptorUpdateTemplate tpl, const void* pData) {
    do_UpdateDescWithTemplate(get_dev(d)->UpdateDescriptorSetWithTemplate, d, ds, tpl, pData);
}
VKAPI_ATTR void VKAPI_CALL hk_UpdateDescriptorSetWithTemplateKHR(
    VkDevice d, VkDescriptorSet ds, VkDescriptorUpdateTemplate tpl, const void* pData) {
    do_UpdateDescWithTemplate(get_dev(d)->UpdateDescriptorSetWithTemplateKHR, d, ds, tpl, pData);
}

// Queries
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateQueryPool(VkDevice d, const VkQueryPoolCreateInfo* ci, const VkAllocationCallbacks* c, VkQueryPool* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateQueryPool(d, ci, c, out);
    if (r == VK_SUCCESS && out && *out) {
        if (g_sm_calllog_enabled) {
            sm_calllog_on_create_query_pool(*out, ci);
            if (sm_calllog_is_snapshot_mode() && ci) {
                smrast::capture::mid_session_tracker().on_create_qpool_meta(*out, ci->queryType, ci->queryCount, ci->pipelineStatistics);
            }
        }
        if (ci && __builtin_expect(smrast::capture::skip_render().is_enabled(), 0)) {
            smrast::capture::skip_render().on_create_query_pool(d, *out, ci->queryType);
        }
    }
    return r;
}
VKAPI_ATTR void VKAPI_CALL hk_DestroyQueryPool(VkDevice d, VkQueryPool qp, const VkAllocationCallbacks* c) {
    if (qp) {
        if (g_sm_calllog_enabled) sm_calllog_on_destroy_obj(SMCL_DESTROY_QPOOL, (uint64_t)(uintptr_t)qp);
        if (__builtin_expect(smrast::capture::skip_render().is_enabled(), 0))
            smrast::capture::skip_render().on_destroy_query_pool(d, qp);
    }
    get_dev(d)->DestroyQueryPool(d, qp, c);
}
VKAPI_ATTR void VKAPI_CALL hk_ResetQueryPool(VkDevice d, VkQueryPool qp, uint32_t fq, uint32_t qc) {
    if (g_sm_calllog_enabled) {
        sm_calllog_on_host_reset_query_pool(qp, fq, qc);
        if (sm_calllog_is_snapshot_mode()) smrast::capture::mid_session_tracker().on_host_reset_qpool(qp, fq, qc);
    }
    if (qp && __builtin_expect(smrast::capture::skip_render().is_enabled(), 0))
        smrast::capture::skip_render().on_reset_query_pool(d, qp);
    get_dev(d)->ResetQueryPool(d, qp, fq, qc);
}
VKAPI_ATTR void VKAPI_CALL hk_ResetQueryPoolEXT(VkDevice d, VkQueryPool qp, uint32_t fq, uint32_t qc) {
    if (g_sm_calllog_enabled) {
        sm_calllog_on_host_reset_query_pool(qp, fq, qc);
        if (sm_calllog_is_snapshot_mode()) smrast::capture::mid_session_tracker().on_host_reset_qpool(qp, fq, qc);
    }
    if (qp && __builtin_expect(smrast::capture::skip_render().is_enabled(), 0))
        smrast::capture::skip_render().on_reset_query_pool(d, qp);
    get_dev(d)->ResetQueryPoolEXT(d, qp, fq, qc);
}
VKAPI_ATTR VkResult VKAPI_CALL hk_GetQueryPoolResults(
    VkDevice d, VkQueryPool qp, uint32_t fq, uint32_t qc, size_t dataSize, void* pData, VkDeviceSize stride, VkQueryResultFlags fl) {
    auto& sr = smrast::capture::skip_render();
    if (__builtin_expect(sr.is_enabled(), 0) && sr.should_spoof_occlusion_pool(d, qp)) {
        if (smrast::capture::skip_render_fill_spoofed_occlusion_results(qc, dataSize, pData, stride, fl)) {
            sr.record_occ_spoofed(qc);
            return VK_SUCCESS;
        }
    }
    return get_dev(d)->GetQueryPoolResults(d, qp, fq, qc, dataSize, pData, stride, fl);
}

// Ray Tracing & Micromap Object Hooks
#ifdef VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateAccelerationStructureKHR(
    VkDevice d, const VkAccelerationStructureCreateInfoKHR* ci, const VkAllocationCallbacks* c, VkAccelerationStructureKHR* out) {
    DevData* dd = get_dev(d);
    if (!g_sm_calllog_enabled || !ci) return dd->CreateAccelerationStructureKHR(d, ci, c, out);
    VkAccelerationStructureCreateInfoKHR asci = *ci;
    bool injected = false;
    if (dd->has_as_cr && !(asci.createFlags & VK_ACCELERATION_STRUCTURE_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT_KHR)) {
        asci.createFlags |= VK_ACCELERATION_STRUCTURE_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT_KHR;
        injected = true;
    }
    VkResult r = dd->CreateAccelerationStructureKHR(d, &asci, c, out);
    if (r != VK_SUCCESS && injected) {
        asci.createFlags = ci->createFlags;
        r = dd->CreateAccelerationStructureKHR(d, &asci, c, out);
    }
    if (r == VK_SUCCESS && out && *out) {
        uint64_t as_bda = 0ULL;
        if (dd->GetAccelerationStructureDeviceAddressKHR) {
            VkAccelerationStructureDeviceAddressInfoKHR ai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, nullptr, *out};
            as_bda = dd->GetAccelerationStructureDeviceAddressKHR(d, &ai);
        }
        sm_calllog_on_create_as(*out, &asci, as_bda);
        if (sm_calllog_is_snapshot_mode()) {
            smrast::capture::mid_session_tracker().on_create_as_meta(
                *out, asci.size, as_bda ? as_bda : asci.deviceAddress,
                asci.buffer, asci.offset, static_cast<uint32_t>(asci.type));
        }
    }
    return r;
}
VKAPI_ATTR void VKAPI_CALL hk_DestroyAccelerationStructureKHR(VkDevice d, VkAccelerationStructureKHR as, const VkAllocationCallbacks* c) {
    if (g_sm_calllog_enabled && as) sm_calllog_on_destroy_obj(SMCL_DESTROY_AS, (uint64_t)(uintptr_t)as);
    get_dev(d)->DestroyAccelerationStructureKHR(d, as, c);
}
VKAPI_ATTR VkDeviceAddress VKAPI_CALL hk_GetAccelerationStructureDeviceAddressKHR(VkDevice d, const VkAccelerationStructureDeviceAddressInfoKHR* info) {
    DevData* dd = get_dev(d);
    VkDeviceAddress bda = dd->GetAccelerationStructureDeviceAddressKHR(d, info);
    if (g_sm_calllog_enabled && info && info->accelerationStructure && bda) {
        sm_calllog_on_get_as_bda(info->accelerationStructure, bda);
        if (sm_calllog_is_snapshot_mode()) {
            smrast::capture::mid_session_tracker().on_get_as_bda_meta(info->accelerationStructure, bda);
        }
    }
    return bda;
}
#endif

#ifdef VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateRayTracingPipelinesKHR(
    VkDevice d, VkDeferredOperationKHR dop, VkPipelineCache pc, uint32_t cnt,
    const VkRayTracingPipelineCreateInfoKHR* cis, const VkAllocationCallbacks* c, VkPipeline* outs) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateRayTracingPipelinesKHR(d, dop, pc, cnt, cis, c, outs);
    if ((r == VK_SUCCESS || r == VK_OPERATION_DEFERRED_KHR || r == VK_OPERATION_NOT_DEFERRED_KHR) && g_sm_calllog_enabled && cis && outs) {
        for (uint32_t i = 0; i < cnt; ++i) if (outs[i]) sm_calllog_on_create_rt_pipe(outs[i], &cis[i]);
    }
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL hk_GetRayTracingShaderGroupHandlesKHR(
    VkDevice d, VkPipeline pipe, uint32_t firstGroup, uint32_t groupCount, size_t dataSize, void* pData) {
    DevData* dd = get_dev(d);
    VkResult r = dd->GetRayTracingShaderGroupHandlesKHR(d, pipe, firstGroup, groupCount, dataSize, pData);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && groupCount > 0 && pData && dataSize >= groupCount) {
        uint32_t hsz = (uint32_t)(dataSize / groupCount);
        sm_calllog_on_rt_group_handles(pipe, firstGroup, groupCount, hsz, pData);
    }
    return r;
}
#endif

#ifdef VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME
VKAPI_ATTR VkResult VKAPI_CALL hk_CreateMicromapEXT(VkDevice d, const VkMicromapCreateInfoEXT* ci, const VkAllocationCallbacks* c, VkMicromapEXT* out) {
    DevData* dd = get_dev(d);
    VkResult r = dd->CreateMicromapEXT(d, ci, c, out);
    if (r == VK_SUCCESS && g_sm_calllog_enabled && out && *out && ci) sm_calllog_on_create_micromap(*out, ci, ci->deviceAddress);
    return r;
}
VKAPI_ATTR void VKAPI_CALL hk_DestroyMicromapEXT(VkDevice d, VkMicromapEXT mm, const VkAllocationCallbacks* c) {
    if (g_sm_calllog_enabled && mm) sm_calllog_on_destroy_obj(SMCL_DESTROY_MICROMAP, (uint64_t)(uintptr_t)mm);
    get_dev(d)->DestroyMicromapEXT(d, mm, c);
}
#endif

// =============================================================================
// Swapchain & Present Hooks (with Live Frame Dump & VClock/Audio Sync!)
// =============================================================================

} // namespace smrast::capture::layer
#pragma GCC visibility pop
