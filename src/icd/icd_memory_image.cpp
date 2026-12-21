// icd_memory_image.cpp — Memory, Buffer, Image, ImageView, and Sampler ICD entrypoints
#include "icd_local.h"

// =============================================================================
// Memory, Buffer, Image, ImageView, Sampler (Native H20 HBM3 + TMUs!)
// =============================================================================
static inline uint32_t sm_next_idx_cache_epoch(SmDevice* dev) {
    uint32_t g = dev->idx_cache_epoch.fetch_add(1, std::memory_order_relaxed) & 0x7FFFFFFFu;
    if (g == 0u) g = dev->idx_cache_epoch.fetch_add(1, std::memory_order_relaxed) & 0x7FFFFFFFu;
    return g ? g : 1u;
}
static inline void sm_publish_idx_snap(SmDevice* dev, SmBuffer* sb) {
    if (!dev || !sb || !dev->rast.idx_snap_ptr) return;
    while (sb->idx_snap_lock.test_and_set(std::memory_order_acquire)) {}
    if (!sb->idx_cache_eligible.load(std::memory_order_acquire)) {
        sb->idx_snap_slot.store(0u, std::memory_order_release);
        sb->idx_snap_lock.clear(std::memory_order_release);
        return;
    }
    uint32_t slot = (dev->rast.idx_snap_cursor.fetch_add(1u, std::memory_order_relaxed) % (SmRasterEngine::IDX_SNAP_SLOTS - 1u)) + 1u;
    uint32_t* dst = dev->rast.idx_snap_ptr + (size_t)slot * 64u;
    uint64_t dis = sb->idx_chunk_disabled_mask.load(std::memory_order_acquire);
    uint32_t tmp[64];
    for (uint32_t c = 0u; c < 64u; ++c) {
        tmp[c] = ((dis & (1ULL << c)) != 0ULL) ? 0u : (sb->idx_chunk_gen[c].load(std::memory_order_acquire) & 0x7FFFFFFFu);
    }
    memcpy(dst, tmp, sizeof(tmp));
    sb->idx_snap_slot.store(slot, std::memory_order_release);
    sb->idx_snap_lock.clear(std::memory_order_release);
}

static inline void sm_idx_chunk_bounds(const SmBuffer* sb, VkDeviceSize off, VkDeviceSize rng, uint32_t& c0, uint32_t& c1) {
    if (!sb || sb->size == 0 || rng == 0) { c0 = 1u; c1 = 0u; return; }
    uint32_t sh = sb->idx_chunk_shift;
    if (off >= sb->size) { c0 = 63u; c1 = 63u; return; }
    c0 = (uint32_t)std::min<uint64_t>(off >> sh, 63ULL);
    if (rng == VK_WHOLE_SIZE || rng >= sb->size - off) { c1 = 63u; return; }
    VkDeviceSize end = off + rng;
    c1 = (uint32_t)std::min<uint64_t>((end - 1ULL) >> sh, 63ULL);
}
void sm_bump_idx_cache_gen_range(SmDevice* dev, SmBuffer* sb, VkDeviceSize off, VkDeviceSize rng) {
    if (!sb || !sb->idx_cache_eligible.load(std::memory_order_relaxed)) return;
    uint32_t ep = sm_next_idx_cache_epoch(dev);
    uint32_t c0 = 0u, c1 = 63u;
    sm_idx_chunk_bounds(sb, off, rng, c0, c1);
    for (uint32_t c = c0; c <= c1; ++c) sb->idx_chunk_gen[c].store(ep, std::memory_order_release);
    if (c0 == 0u && c1 == 63u) sb->idx_cache_gen.store(ep, std::memory_order_release);
    sm_publish_idx_snap(dev, sb);
}
void sm_bump_idx_cache_gen(SmDevice* dev, SmBuffer* sb, SmCommandBuffer* /*scb*/) {
    sm_bump_idx_cache_gen_range(dev, sb, 0, VK_WHOLE_SIZE);
}
void sm_disable_idx_cache(SmDevice* dev, SmBuffer* sb, const char* /*why*/, VkDeviceSize off, VkDeviceSize rng) {
    if (!sb) return;
    if (rng != 0 && rng != VK_WHOLE_SIZE && sb->size > 0 && sb->idx_cache_eligible.load(std::memory_order_acquire)) {
        uint32_t c0 = 1u, c1 = 0u;
        sm_idx_chunk_bounds(sb, off, rng, c0, c1);
        if (c0 <= c1) {
            uint32_t cnt = c1 - c0 + 1u;
            uint64_t m = (cnt >= 64u) ? ~0ULL : (((1ULL << cnt) - 1ULL) << c0);
            uint64_t prev = sb->idx_chunk_disabled_mask.fetch_or(m, std::memory_order_acq_rel);
            if ((prev | m) == ~0ULL) {
                sb->idx_cache_eligible.store(false, std::memory_order_release);
                sb->idx_cache_gen.store(0u, std::memory_order_release);
            }
            sm_publish_idx_snap(dev, sb);
            return;
        }
    }
    sb->idx_chunk_disabled_mask.store(~0ULL, std::memory_order_release);
    if (sb->idx_cache_eligible.exchange(false, std::memory_order_acq_rel)) {
        sb->idx_cache_gen.store(0u, std::memory_order_release);
    }
    sb->idx_snap_slot.store(0u, std::memory_order_release);
}
uint32_t sm_query_idx_cache_gen(SmDevice* dev, const SmCommandBuffer* scb, const SmPipeline* pipe,
                                              const SmBuffer* sb, VkDeviceSize off, VkDeviceSize rng) {
    if (!sb || !scb->one_time_submit || !sb->idx_cache_eligible.load(std::memory_order_acquire) || pipe->bda_write_mode != 0u)
        return 0u;
    uint32_t c0 = 1u, c1 = 0u;
    sm_idx_chunk_bounds(sb, off, rng, c0, c1);
    if (c0 > c1) return 0u;
    uint32_t cnt = c1 - c0 + 1u;
    uint64_t m = (cnt >= 64u) ? ~0ULL : (((1ULL << cnt) - 1ULL) << c0);
    if ((sb->idx_chunk_disabled_mask.load(std::memory_order_acquire) & m) != 0ULL) return 0u;
    uint32_t ic_gen = 0u;
    if (c0 == c1) {
        ic_gen = sb->idx_chunk_gen[c0].load(std::memory_order_acquire) & 0x7FFFFFFFu;
    } else {
        uint32_t h = 2166136261u;
        for (uint32_t c = c0; c <= c1; ++c) {
            uint32_t g = sb->idx_chunk_gen[c].load(std::memory_order_acquire);
            if (g == 0u) return 0u;
            h = (h ^ g) * 16777619u;
        }
        ic_gen = h & 0x7FFFFFFFu;
        if (ic_gen == 0u) ic_gen = 1u;
    }
    if (ic_gen != 0u && sb->app_bda_queried.load(std::memory_order_acquire)) {
        uint32_t be = dev->bda_write_epoch.load(std::memory_order_acquire);
        ic_gen = ((ic_gen * 0x9E3779B1u) ^ (be * 0x85EBCA6Bu)) & 0x7FFFFFFFu;
        if (ic_gen == 0u) ic_gen = 1u;
    }
    return ic_gen;
}
uint32_t sm_query_idx_cache_gen_indirect(SmDevice* dev, const SmCommandBuffer* scb, const SmPipeline* pipe,
                                                       const SmBuffer* sb, VkDeviceSize off, uint32_t& out_bda_epoch) {
    out_bda_epoch = 0u;
    if (!sb || !scb->one_time_submit || !sb->idx_cache_eligible.load(std::memory_order_acquire) || pipe->bda_write_mode != 0u)
        return 0u;
    static const bool kNoIdxSnap = (false);
    if (!kNoIdxSnap && dev->hopper.ready && dev->hopper.fn_fused_ip && dev->rast.idx_snap_bda != 0ULL) {
        uint32_t snap = sb->idx_snap_slot.load(std::memory_order_acquire);
        if (snap != 0u) {
            if (sb->app_bda_queried.load(std::memory_order_acquire)) {
                uint32_t be = dev->bda_write_epoch.load(std::memory_order_acquire);
                out_bda_epoch = (be == 0u) ? 1u : be;
            }
            return 0x80000000u | ((snap & 0x3FFFu) << 6u) | (sb->idx_chunk_shift & 0x3Fu);
        }
    }
    return sm_query_idx_cache_gen(dev, scb, pipe, sb, off, VK_WHOLE_SIZE);
}
static inline void sm_record_mem_props(SmDevice* dev, const VkMemoryAllocateInfo* a, VkDeviceMemory m,
                                       uint32_t alloc_flags = 0u, VkImage orig_ded_img = VK_NULL_HANDLE, VkBuffer orig_ded_buf = VK_NULL_HANDLE) {
    if (!dev || !dev->pd || !a || m == VK_NULL_HANDLE) return;
    VkMemoryPropertyFlags pf = 0;
    if (a->memoryTypeIndex < dev->pd->mem_props.memoryTypeCount) {
        pf = dev->pd->mem_props.memoryTypes[a->memoryTypeIndex].propertyFlags;
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->mem_props_map[m] = pf;
    }
    if (__builtin_expect(g_sm_calllog_enabled, 0)) {
        uint64_t oca = 0ULL;
        if (dev->has_bda_cr && (alloc_flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT) &&
            dev->fn.GetDeviceMemoryOpaqueCaptureAddress) {
            VkDeviceMemoryOpaqueCaptureAddressInfo oai{VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO, nullptr, m};
            oca = dev->fn.GetDeviceMemoryOpaqueCaptureAddress(dev->real_dev, &oai);
        }
        sm_calllog_on_alloc_memory(m, a->allocationSize, a->memoryTypeIndex,
            (pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? 1u : 0u,
            alloc_flags, oca, orig_ded_img, orig_ded_buf);
    }
}

static inline uint32_t sm_calllog_upgrade_host_cached_mti(SmDevice* dev, uint32_t mti, bool /*is_image_dedicated*/) {
    if (!g_sm_calllog_enabled || !dev || !dev->pd) return mti;
    const auto& mp = dev->pd->mem_props;
    if (mti >= mp.memoryTypeCount) return mti;
    VkMemoryPropertyFlags pf = mp.memoryTypes[mti].propertyFlags;
    if ((pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && !(pf & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
        VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            if ((mp.memoryTypes[i].propertyFlags & want) == want) return i;
        }
    }
    return mti;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_AllocateMemory(VkDevice d, const VkMemoryAllocateInfo* a, const VkAllocationCallbacks* c, VkDeviceMemory* m) {
    if (!d || !m) return VK_ERROR_INITIALIZATION_FAILED;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!a) return dev->fn.AllocateMemory(dev->real_dev, a, c, m);
    if (!a->pNext) {
        VkMemoryAllocateInfo mai = *a;
        mai.memoryTypeIndex = sm_calllog_upgrade_host_cached_mti(dev, mai.memoryTypeIndex, false);
        if (!dev->has_bda) {
            VkResult r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
            if (r == VK_SUCCESS && m) sm_record_mem_props(dev, &mai, *m);
            return r;
        }
        VkMemoryAllocateFlags af = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        if (g_sm_calllog_enabled && dev->has_bda_cr) af |= VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr, af, 0};
        mai.pNext = &afi;
        if (mai.allocationSize > 0 && (mai.allocationSize & 0xFFFFULL) != 0)
            mai.allocationSize = (mai.allocationSize + 0xFFFFULL) & ~0xFFFFULL;
        VkResult r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
        if (r != VK_SUCCESS && (afi.flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT)) {
            afi.flags &= ~VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
            r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
        }
        if (r != VK_SUCCESS) {
            // Retry without synthetically injected BDA flag (e.g. image-only memory types or driver 535 strict checks)
            VkMemoryAllocateInfo mai_plain = *a;
            mai_plain.memoryTypeIndex = sm_calllog_upgrade_host_cached_mti(dev, mai_plain.memoryTypeIndex, false);
            r = dev->fn.AllocateMemory(dev->real_dev, &mai_plain, c, m);
            if (r != VK_SUCCESS && mai_plain.memoryTypeIndex != a->memoryTypeIndex) {
                mai_plain.memoryTypeIndex = a->memoryTypeIndex;
                r = dev->fn.AllocateMemory(dev->real_dev, &mai_plain, c, m);
            }
            if (r != VK_SUCCESS) {
                fprintf(stderr, "[SmRast] WARN: AllocateMemory(no-pNext) failed r=%d sz=%llu mti=%u\n",
                        (int)r, (unsigned long long)mai_plain.allocationSize, mai_plain.memoryTypeIndex);
            }
            if (r == VK_SUCCESS && m) sm_record_mem_props(dev, &mai_plain, *m);
            return r;
        }
        if (r == VK_SUCCESS && m) sm_record_mem_props(dev, &mai, *m, afi.flags);
        return r;
    }
    // Unwrap VkMemoryDedicatedAllocateInfo (SmImage*/SmBuffer* -> real Vulkan handle, and omit for linear_aliased
    // images whose VkDeviceMemory is private/dedicated!) and ensure BDA flag is set on non-import allocations.
    bool has_bda = false;
    bool has_imp = false;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(a->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO) {
            if (reinterpret_cast<const VkMemoryAllocateFlagsInfo*>(n)->flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT)
                has_bda = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR) {
            has_imp = true;
        }
    }
    const bool orig_has_bda = has_bda;
    VkMemoryAllocateInfo mai = *a;
    VkMemoryDedicatedAllocateInfo dai{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    VkMemoryPriorityAllocateInfoEXT prio{VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT};
    VkMemoryOpaqueCaptureAddressAllocateInfo oca{VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO};
    VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    VkImportMemoryFdInfoKHR imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR};
    bool use_dai = false, use_afi = false, use_prio = false, use_oca = false, use_exp = false, use_imp = false;
    bool dai_was_image = false;
    VkImage orig_ded_img = VK_NULL_HANDLE;
    VkBuffer orig_ded_buf = VK_NULL_HANDLE;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(a->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO) {
            dai = *reinterpret_cast<const VkMemoryDedicatedAllocateInfo*>(n);
            dai.pNext = nullptr;
            orig_ded_img = dai.image;
            orig_ded_buf = dai.buffer;
            bool skip_dai = false;
            if (dai.image != VK_NULL_HANDLE) {
                dai_was_image = true;
                auto* si = from_h<SmImage>(dai.image);
                if (si && (si->linear_aliased || si->msaa_scale > 1u)) {
                    skip_dai = true;
                } else {
                    dai.image = si ? si->real_img : VK_NULL_HANDLE;
                }
            }
            if (dai.buffer != VK_NULL_HANDLE) {
                auto* sb = from_h<SmBuffer>(dai.buffer);
                dai.buffer = sb ? sb->real_buf : VK_NULL_HANDLE;
            }
            if (!skip_dai && (dai.image != VK_NULL_HANDLE || dai.buffer != VK_NULL_HANDLE)) use_dai = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO) {
            afi = *reinterpret_cast<const VkMemoryAllocateFlagsInfo*>(n); afi.pNext = nullptr; use_afi = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT) {
            prio = *reinterpret_cast<const VkMemoryPriorityAllocateInfoEXT*>(n); prio.pNext = nullptr; use_prio = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_MEMORY_OPAQUE_CAPTURE_ADDRESS_ALLOCATE_INFO) {
            oca = *reinterpret_cast<const VkMemoryOpaqueCaptureAddressAllocateInfo*>(n); oca.pNext = nullptr; use_oca = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO) {
            exp = *reinterpret_cast<const VkExportMemoryAllocateInfo*>(n); exp.pNext = nullptr; use_exp = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR) {
            imp = *reinterpret_cast<const VkImportMemoryFdInfoKHR*>(n); imp.pNext = nullptr; use_imp = true;
        }
    }
    bool injected_bda = false;
    if (dev->has_bda && !has_imp && !dai_was_image && !(use_dai && dai.image != VK_NULL_HANDLE)) {
        if (!(afi.flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT)) injected_bda = true;
        afi.flags |= VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        use_afi = true;
        has_bda = true;
    }
    if (g_sm_calllog_enabled && dev->has_bda_cr && has_bda && !has_imp && !use_oca) {
        afi.flags |= VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        use_afi = true;
    }
    // P0-2: Dedicated images and non-capture non-OCA replay allocations MUST NOT carry CAPTURE_REPLAY_BIT,
    // otherwise stripping dai for linear_aliased images causes NVIDIA to place them in the 0xe000000000+ CR
    // aperture, colliding with subsequent OCA allocs and poisoning heap0 >=16MB allocations to r=-2!
    if (!use_oca && (dai_was_image || !g_sm_calllog_enabled) &&
        (afi.flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT)) {
        afi.flags &= ~VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        if (afi.flags == 0u && afi.deviceMask == 0u) use_afi = false;
    }
    if (has_bda && !use_dai && mai.allocationSize > 0 && (mai.allocationSize & 0xFFFFULL) != 0) {
        mai.allocationSize = (mai.allocationSize + 0xFFFFULL) & ~0xFFFFULL;
    }
    auto rebuild_pnext = [&](bool inc_dai, bool inc_afi, bool inc_oca) {
        mai.pNext = nullptr;
        auto link_m = [&](void* s) {
            reinterpret_cast<VkBaseOutStructure*>(s)->pNext = reinterpret_cast<VkBaseOutStructure*>(const_cast<void*>(mai.pNext));
            mai.pNext = s;
        };
        if (inc_dai)  link_m(&dai);
        if (inc_afi)  link_m(&afi);
        if (use_prio) link_m(&prio);
        if (inc_oca)  link_m(&oca);
        if (use_exp)  link_m(&exp);
        if (use_imp)  link_m(&imp);
    };
    rebuild_pnext(use_dai, use_afi, use_oca);
    uint32_t orig_mti = mai.memoryTypeIndex;
    mai.memoryTypeIndex = sm_calllog_upgrade_host_cached_mti(dev, orig_mti, (use_dai && dai.image != VK_NULL_HANDLE));
    VkResult r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
    if (r != VK_SUCCESS && mai.memoryTypeIndex != orig_mti) {
        mai.memoryTypeIndex = orig_mti;
        r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
    }
    if (r != VK_SUCCESS && injected_bda) {
        afi.flags &= ~(VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT | VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT);
        bool keep_afi = (afi.flags != 0 || afi.deviceMask != 0);
        mai.allocationSize = a->allocationSize;
        rebuild_pnext(use_dai, keep_afi, use_oca);
        r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
    }
    if (r != VK_SUCCESS && use_dai && dai.image != VK_NULL_HANDLE) {
        // If real_img dedicated allocation requirements shifted (e.g. OPTIMAL direct_storage vs driver 535),
        // retry as non-dedicated allocation of at least real_img's size.
        VkMemoryRequirements imr{};
        dev->fn.GetImageMemoryRequirements(dev->real_dev, dai.image, &imr);
        if (imr.size > mai.allocationSize) mai.allocationSize = imr.size;
        use_dai = false; orig_ded_img = VK_NULL_HANDLE; orig_ded_buf = VK_NULL_HANDLE;
        rebuild_pnext(false, orig_has_bda ? use_afi : false, use_oca);
        r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
    }
    static std::atomic<uint64_t> g_alloc_cnt{0}, g_alloc_bytes{0};
    if (r != VK_SUCCESS && (use_oca || (afi.flags & VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT))) {
        afi.flags &= ~VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        bool keep_afi = (afi.flags != 0 || afi.deviceMask != 0);
        rebuild_pnext(use_dai, keep_afi, false);
        r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
        if (r != VK_SUCCESS && use_dai) {
            use_dai = false; orig_ded_img = VK_NULL_HANDLE; orig_ded_buf = VK_NULL_HANDLE;
            rebuild_pnext(false, keep_afi, false);
            r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
        }
    }
    if (r != VK_SUCCESS && use_prio) {
        use_prio = false;
        use_dai = false; orig_ded_img = VK_NULL_HANDLE; orig_ded_buf = VK_NULL_HANDLE;
        bool keep_afi = (afi.flags != 0 || afi.deviceMask != 0);
        rebuild_pnext(false, keep_afi, false);
        r = dev->fn.AllocateMemory(dev->real_dev, &mai, c, m);
    }
    if (r != VK_SUCCESS) {
        VkMemoryAllocateInfo bare = *a;
        bare.pNext = nullptr;
        VkResult rb = dev->fn.AllocateMemory(dev->real_dev, &bare, c, m);
        VkPhysicalDeviceMemoryBudgetPropertiesEXT mb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &mb};
        if (dev->pd && dev->pd->inst && dev->pd->inst->fn.GetPhysicalDeviceMemoryProperties2)
            dev->pd->inst->fn.GetPhysicalDeviceMemoryProperties2(dev->pd->real_pd, &mp2);
        VkMemoryAllocateInfo bare2 = bare; bare2.memoryTypeIndex = 2;
        VkDeviceMemory m2 = VK_NULL_HANDLE;
        VkResult rb2 = (rb != VK_SUCCESS) ? dev->fn.AllocateMemory(dev->real_dev, &bare2, c, &m2) : VK_SUCCESS;
        if (m2) dev->fn.FreeMemory(dev->real_dev, m2, c);
        fprintf(stderr, "[SmRast] WARN: AllocateMemory failed r=%d bare_r=%d bare_mt2_r=%d sz=%llu mti=%u(a_mti=%u) dai=%d afi=%d(fl=0x%x) oca=%d ok_cnt=%llu ok_MB=%llu heap0_use=%lluMB/%lluMB heap1_use=%lluMB/%lluMB\n",
                (int)r, (int)rb, (int)rb2, (unsigned long long)mai.allocationSize, mai.memoryTypeIndex, a->memoryTypeIndex,
                (int)use_dai, (int)use_afi, (unsigned)afi.flags, (int)use_oca,
                (unsigned long long)g_alloc_cnt.load(), (unsigned long long)(g_alloc_bytes.load() >> 20),
                (unsigned long long)(mb.heapUsage[0] >> 20), (unsigned long long)(mb.heapBudget[0] >> 20),
                (unsigned long long)(mb.heapUsage[1] >> 20), (unsigned long long)(mb.heapBudget[1] >> 20));
        if (rb == VK_SUCCESS) { r = rb; mai = bare; afi.flags = 0u; orig_ded_img = VK_NULL_HANDLE; orig_ded_buf = VK_NULL_HANDLE; }
    }
    if (r == VK_SUCCESS && m) {
        g_alloc_cnt.fetch_add(1, std::memory_order_relaxed);
        g_alloc_bytes.fetch_add(mai.allocationSize, std::memory_order_relaxed);
        sm_record_mem_props(dev, &mai, *m, use_afi ? afi.flags : 0u, orig_ded_img, orig_ded_buf);
    }
    return r;
}
VKAPI_ATTR void VKAPI_CALL sm_FreeMemory(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks* c) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (__builtin_expect(g_sm_calllog_enabled, 0) && m != VK_NULL_HANDLE) sm_calllog_on_free_memory(m);
    if (m != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->mem_props_map.erase(m);
        dev->mem_mapped_map.erase(m);
        if (!dev->bda_queried_ranges.empty()) {
            dev->bda_queried_ranges.erase(
                std::remove_if(dev->bda_queried_ranges.begin(), dev->bda_queried_ranges.end(),
                               [m](const SmDevice::SmMemRange& r) { return r.mem == m; }),
                dev->bda_queried_ranges.end());
        }
    }
    dev->fn.FreeMemory(dev->real_dev, m, c);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_MapMemory(VkDevice d, VkDeviceMemory m, VkDeviceSize o, VkDeviceSize s, VkMemoryMapFlags f, void** p) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    VkResult r = dev->fn.MapMemory(dev->real_dev, m, o, s, f, p);
    if (r == VK_SUCCESS && p && *p) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->mem_mapped_map[m] = {*p, o};
    }
    if (__builtin_expect(g_sm_calllog_enabled, 0) && r == VK_SUCCESS && p && *p) sm_calllog_on_map_memory(m, *p, o, s);
    return r;
}
VKAPI_ATTR void VKAPI_CALL sm_UnmapMemory(VkDevice d, VkDeviceMemory m) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_unmap_memory(m);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->mem_mapped_map.erase(m);
    }
    dev->fn.UnmapMemory(dev->real_dev, m);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_FlushMappedMemoryRanges(VkDevice d, uint32_t n, const VkMappedMemoryRange* r) {
    return reinterpret_cast<SmDevice*>(d)->fn.FlushMappedMemoryRanges(reinterpret_cast<SmDevice*>(d)->real_dev, n, r);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_InvalidateMappedMemoryRanges(VkDevice d, uint32_t n, const VkMappedMemoryRange* r) {
    return reinterpret_cast<SmDevice*>(d)->fn.InvalidateMappedMemoryRanges(reinterpret_cast<SmDevice*>(d)->real_dev, n, r);
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CreateBuffer(VkDevice d, const VkBufferCreateInfo* ci, const VkAllocationCallbacks*, VkBuffer* out) {
    if (!d || !ci || !out) return VK_ERROR_INITIALIZATION_FAILED;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    VkBufferCreateInfo bci = *ci;
    bool has_usage2 = false;
    VkExternalMemoryBufferCreateInfo ext_mem_copy{};
    bool has_ext_mem = false;
    VkBufferOpaqueCaptureAddressCreateInfo oca_copy{};
    bool has_oca = false;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
        if (n->sType == VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO_KHR) {
            bci.usage |= (VkBufferUsageFlags)reinterpret_cast<const VkBufferUsageFlags2CreateInfoKHR*>(n)->usage;
            has_usage2 = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO) {
            ext_mem_copy = *reinterpret_cast<const VkExternalMemoryBufferCreateInfo*>(n);
            ext_mem_copy.pNext = nullptr;
            has_ext_mem = true;
        } else if (n->sType == VK_STRUCTURE_TYPE_BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO) {
            oca_copy = *reinterpret_cast<const VkBufferOpaqueCaptureAddressCreateInfo*>(n);
            oca_copy.pNext = nullptr;
            has_oca = true;
        }
    }
    if (has_usage2) {
        const void* rebuilt = nullptr;
        if (has_oca)     { oca_copy.pNext = rebuilt;     rebuilt = &oca_copy; }
        if (has_ext_mem) { ext_mem_copy.pNext = rebuilt; rebuilt = &ext_mem_copy; }
        bci.pNext = rebuilt;
    }
    VkBufferUsageFlags app_usage = bci.usage;
    // Every vertex/index/uniform buffer must also be readable as a STORAGE_BUFFER (+ BDA for Bindless UBO Mega-Batching!)
    // Strip emulated RT buffer usage bits before forwarding to compute-only backend device!
    bci.usage &= ~(VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                   VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                   VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR |
                   VK_BUFFER_USAGE_MICROMAP_BUILD_INPUT_READ_ONLY_BIT_EXT |
                   VK_BUFFER_USAGE_MICROMAP_STORAGE_BIT_EXT);
    bci.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (dev->has_bda) bci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    // Pad physical VkBuffer size to 16-byte alignment (while preserving logical sb->size = ci->size)
    // so 32-bit BDA fetches of 8-bit/16-bit index buffers (e.g. 6-byte u16 or 3-byte u8 buffers) can NEVER read OOB!
    if (bci.size > 0 && bci.size <= (UINT64_MAX - 15ULL)) {
        VkDeviceSize padded = (bci.size + 15ULL) & ~15ULL;
        VkDeviceSize max_bsz = dev->pd->props.limits.maxStorageBufferRange;
        if (max_bsz == 0 || padded <= max_bsz || bci.size < 4096ULL) bci.size = padded;
    }
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    bci.queueFamilyIndexCount = 0; bci.pQueueFamilyIndices = nullptr;
    if (g_sm_calllog_enabled && dev->has_bda_cr && (bci.flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) != 0u &&
        (bci.usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0u) {
        bci.flags |= VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
    }
    VkBuffer rb = VK_NULL_HANDLE;
    VkResult r = dev->fn.CreateBuffer(dev->real_dev, &bci, nullptr, &rb);
    if (r != VK_SUCCESS && (bci.flags & VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT) != 0u &&
        (ci->flags & VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT) == 0u) {
        bci.flags &= ~VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        r = dev->fn.CreateBuffer(dev->real_dev, &bci, nullptr, &rb);
    }
    if (r != VK_SUCCESS) return r;
    auto* sb = new (std::nothrow) SmBuffer();
    if (!sb) {
        dev->fn.DestroyBuffer(dev->real_dev, rb, nullptr);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    sb->real_buf = rb;
    sb->size = ci->size;
    sb->usage = bci.usage;
    sb->bda_addr = 0;
    uint64_t buf_oca = 0ULL;
    if ((ci->flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) != 0u &&
        dev->has_bda && (bci.usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)) {
        VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, rb};
        sb->bda_addr = dev->fn.GetBufferDeviceAddress(dev->real_dev, &ai);
        if ((bci.flags & VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT) != 0u && dev->fn.GetBufferOpaqueCaptureAddress) {
            buf_oca = dev->fn.GetBufferOpaqueCaptureAddress(dev->real_dev, &ai);
        }
        if (buf_oca == 0ULL && (bci.flags & VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT) != 0u)
            buf_oca = sb->bda_addr;
    }
    sb->app_usage = app_usage;
    sb->res_id = dev->next_res_id.fetch_add(1, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->live_buf_id[rb] = sb->res_id;
    }
    *out = to_h<VkBuffer>(sb);
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_create_buffer(*out, ci, app_usage, buf_oca);
    return VK_SUCCESS;
}
void sm_invalidate_ds_caches(SmDevice* dev) {
    std::unique_lock<std::shared_mutex> dlk(dev->rast.ds_pool_mtx);
    dev->rast.vs_ds_cache.clear();
    dev->rast.gs_ds_cache.clear();
    dev->rast.fs_ds_cache.clear();
    dev->rast.bin_ds_cache.clear();
    dev->rast.fine_ds_cache.clear();
    dev->rast.dep_ds_cache.clear();
    dev->rast.hiz_ds_cache.clear();
    dev->rast.ind_prep_ds_cache.clear();
    dev->rast.img_sync_ds_cache.clear();
    dev->rast.ds_cache_gen.fetch_add(1, std::memory_order_release);
}
uint64_t sm_hash_bufs(const VkBuffer* b, uint32_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (uint32_t i = 0; i < n; ++i) {
        uint64_t v = (uint64_t)(uintptr_t)b[i];
        h ^= v; h *= 1099511628211ULL;
        h ^= (v >> 32); h *= 1099511628211ULL;
    }
    return h;
}
uint64_t sm_ds_bind_key(VkDescriptorSet ds, uint32_t binding) {
    return ((uint64_t)(uintptr_t)ds * 11400714819323198485ULL) ^ ((uint64_t)binding * 0x9E3779B97F4A7C15ULL);
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyBuffer(VkDevice d, VkBuffer b, const VkAllocationCallbacks*) {
    if (!b) return;
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_destroy_obj(SMCL_DESTROY_BUF, (uint64_t)(uintptr_t)b);
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sb = from_h<SmBuffer>(b);
    sm_invalidate_ds_caches(dev);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        // v2.0 O(1) resource invalidation (zero O(N) scan of ds_res_bindings / ds_dyn_ubo_bindings / buf_view_map!)
        dev->live_buf_id.erase(sb->real_buf);
        dev->real_buf_addr_size.erase(sb->real_buf);
        for (VkBufferView bv : sb->live_bviews) {
            dev->buf_view_meta.erase(bv);
            if (dev->rast.has_bindless_tbuf) {
                uint32_t bh = (uint32_t)((((uintptr_t)bv >> 4) * 2654435761u) & 63u);
                if (dev->tbuf_bl_cache[bh].bv == bv) { dev->tbuf_bl_cache[bh].bv = VK_NULL_HANDLE; dev->tbuf_bl_cache[bh].slot = 0u; }
                for (int k = 0; k < 3; ++k) {
                    auto tit = dev->rast.bl_tbuf_map[k].find(bv);
                    if (tit != dev->rast.bl_tbuf_map[k].end()) {
                        if (tit->second != 0u) dev->rast.bl_tbuf_free[k].push_back(tit->second);
                        dev->rast.bl_tbuf_map[k].erase(tit);
                    }
                }
            }
        }
        sb->live_bviews.clear();
        dev->idx_cache_bufs.erase(std::remove(dev->idx_cache_bufs.begin(), dev->idx_cache_bufs.end(), sb), dev->idx_cache_bufs.end());
        dev->ds_res_gen.fetch_add(1, std::memory_order_release);
        dev->ds_destroy_gen.fetch_add(1, std::memory_order_release);
        dev->ds_dyn_ubo_gen.fetch_add(1, std::memory_order_release);
    }
    if (__builtin_expect(g_sm_dev_fault_en, 0)) sm_fault_bda_free(dev, sb->real_buf);
    dev->fn.DestroyBuffer(dev->real_dev, sb->real_buf, nullptr);
    delete sb;
}
VKAPI_ATTR void VKAPI_CALL sm_GetBufferMemoryRequirements(VkDevice d, VkBuffer b, VkMemoryRequirements* mr) {
    reinterpret_cast<SmDevice*>(d)->fn.GetBufferMemoryRequirements(reinterpret_cast<SmDevice*>(d)->real_dev, from_h<SmBuffer>(b)->real_buf, mr);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_BindBufferMemory(VkDevice d, VkBuffer b, VkDeviceMemory m, VkDeviceSize o) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sb = from_h<SmBuffer>(b);
    VkResult r = dev->fn.BindBufferMemory(dev->real_dev, sb->real_buf, m, o);
    if (r == VK_SUCCESS) {
        if (dev->has_bda && (sb->usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)) {
            VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, sb->real_buf};
            sb->bda_addr = dev->fn.GetBufferDeviceAddress(dev->real_dev, &ai);
            if (dev->has_descriptor_buffer && sb->bda_addr) {
                std::lock_guard<std::mutex> lk(dev->mtx);
                dev->real_buf_addr_size[sb->real_buf] = {sb->bda_addr, sb->size > 0u ? sb->size : 16u};
            }
            if (__builtin_expect(g_sm_dev_fault_en, 0) && sb->bda_addr) sm_fault_bda_track(dev, sb->real_buf, sb->bda_addr, sb->size, "SmBuf");
        }
        sb->bound_mem = m;
        sb->bound_off = o;
        if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_bind_buffer_mem(b, m, sb->usage, o, sb->size);
        sb->idx_cache_eligible.store(false, std::memory_order_relaxed);
        sb->idx_cache_gen.store(0u, std::memory_order_relaxed);
        sb->idx_chunk_disabled_mask.store(0ULL, std::memory_order_relaxed);
        {
            uint32_t sh = 12u;
            while (sh < 30u && sb->size > (64ULL << sh)) ++sh;
            sb->idx_chunk_shift = sh;
            for (uint32_t c = 0u; c < 64u; ++c) sb->idx_chunk_gen[c].store(0u, std::memory_order_relaxed);
        }
        // Any non-HOST_VISIBLE DEVICE_LOCAL buffer with INDEX_BUFFER_BIT starts eligible; runtime hooks
        // immediately disable caching on SSBO/storage-texel/XFB bindings and track exact memory-range BDA aliasing
        // so non-BDA static index buffers stay 100% L2-hot in the lock-free Seqlock index-scan cache!
        if ((sb->app_usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT) != 0 && m != VK_NULL_HANDLE) {
            VkMemoryPropertyFlags pf = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
            bool aliased_bda = sb->app_bda_queried.load(std::memory_order_acquire);
            {
                std::lock_guard<std::mutex> lk(dev->mtx);
                auto it = dev->mem_props_map.find(m);
                if (it != dev->mem_props_map.end()) pf = it->second;
                if ((pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) {
                    const VkDeviceSize s0 = o, e0 = o + sb->size;
                    for (const auto& rr : dev->bda_queried_ranges) {
                        if (rr.mem == m && rr.start < e0 && s0 < rr.end) { aliased_bda = true; break; }
                    }
                    if (std::find(dev->idx_cache_bufs.begin(), dev->idx_cache_bufs.end(), sb) == dev->idx_cache_bufs.end())
                        dev->idx_cache_bufs.push_back(sb);
                }
            }
            if ((pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) {
                if (aliased_bda) {
                    sb->app_bda_queried.store(true, std::memory_order_release);
                    dev->idx_cache_any_bda_queried.store(true, std::memory_order_release);
                }
                uint32_t init_ep = sm_next_idx_cache_epoch(dev);
                for (uint32_t c = 0u; c < 64u; ++c) sb->idx_chunk_gen[c].store(init_ep, std::memory_order_relaxed);
                sb->idx_cache_gen.store(init_ep, std::memory_order_release);
                sb->idx_cache_eligible.store(true, std::memory_order_release);
                sm_publish_idx_snap(dev, sb);
            }
        }
    }
    return r;
}

static VkFormatFeatureFlags sm_get_linear_fmt_feats(SmDevice* dev, VkFormat fmt) {
    uint32_t k = (uint32_t)fmt;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto it = dev->linear_fmt_feats.find(k);
        if (it != dev->linear_fmt_feats.end()) return it->second;
    }
    VkFormatProperties fp{};
    if (dev->pd && dev->pd->inst && dev->pd->inst->fn.GetPhysicalDeviceFormatProperties)
        dev->pd->inst->fn.GetPhysicalDeviceFormatProperties(dev->pd->real_pd, fmt, &fp);
    std::lock_guard<std::mutex> lk(dev->mtx);
    dev->linear_fmt_feats[k] = fp.linearTilingFeatures;
    return fp.linearTilingFeatures;
}

VkFormatFeatureFlags sm_get_optimal_fmt_feats(SmDevice* dev, VkFormat fmt) {
    uint32_t k = (uint32_t)fmt;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto it = dev->optimal_fmt_feats.find(k);
        if (it != dev->optimal_fmt_feats.end()) return it->second;
    }
    VkFormatProperties fp{};
    if (dev->pd && dev->pd->inst && dev->pd->inst->fn.GetPhysicalDeviceFormatProperties)
        dev->pd->inst->fn.GetPhysicalDeviceFormatProperties(dev->pd->real_pd, fmt, &fp);
    std::lock_guard<std::mutex> lk(dev->mtx);
    dev->optimal_fmt_feats[k] = fp.optimalTilingFeatures;
    return fp.optimalTilingFeatures;
}

bool sm_dx12_barrier_sync_enabled() {
    static const bool en = (true);
    return en;
}

bool sm_is_direct_storage_fmt(VkFormat fmt) {
    switch (fmt) {
        case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R16G16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        case VK_FORMAT_R8_UNORM:
        case VK_FORMAT_R8G8_UNORM:
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R16G16_UNORM:
        case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_R8_SNORM:
        case VK_FORMAT_R8G8_SNORM:
        case VK_FORMAT_R8G8B8A8_SNORM:
        case VK_FORMAT_R16_SNORM:
        case VK_FORMAT_R16G16_SNORM:
        case VK_FORMAT_R16G16B16A16_SNORM:
            // Note: UINT/SINT formats require uimage2D/iimage2D (not float image2D) and must NOT
            // enter direct_storage_ok until integer imageStore descriptors are bound separately.
            return true;
        default:
            return false;
    }
}

VkFormat sm_raw_uint_sync_fmt(VkFormat fmt) {
    if (is_depth_format(fmt)) return VK_FORMAT_UNDEFINED;
    uint32_t eb = sm_format_exact_bpp(fmt);
    if (eb == 0u || eb != sm_format_bpp(fmt)) return VK_FORMAT_UNDEFINED;
    if (eb == 4u)  return VK_FORMAT_R32_UINT;
    if (eb == 8u)  return VK_FORMAT_R32G32_UINT;
    if (eb == 16u) return VK_FORMAT_R32G32B32A32_UINT;
    return VK_FORMAT_UNDEFINED;
}

VkImageView sm_get_compute_sync_view(SmDevice* dev, SmImage* img, VkFormat raw_fmt, uint32_t mip, uint32_t layer, bool is_3d) {
    if (!dev || !img || !img->real_img || !img->compute_sync_ok || raw_fmt == VK_FORMAT_UNDEFINED) return VK_NULL_HANDLE;
    uint32_t eff_layer = is_3d ? 0u : layer;
    uint64_t key = (is_3d ? (1ULL << 63) : (1ULL << 62)) | ((uint64_t)(uint32_t)raw_fmt << 32) | ((uint64_t)(mip & 0xFFFFu) << 16) | (uint64_t)(eff_layer & 0xFFFFu);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto it = img->direct_img_views.find(key);
        if (it != img->direct_img_views.end()) return it->second;
    }
    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0,
                               img->real_img, is_3d ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D, raw_fmt, {},
                               {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1u, eff_layer, 1u}};
    VkImageView view = VK_NULL_HANDLE;
    if (dev->fn.CreateImageView(dev->real_dev, &ivci, nullptr, &view) != VK_SUCCESS || !view)
        return VK_NULL_HANDLE;
    std::lock_guard<std::mutex> lk(dev->mtx);
    auto [it, ins] = img->direct_img_views.emplace(key, view);
    if (!ins) {
        dev->fn.DestroyImageView(dev->real_dev, view, nullptr);
        return it->second;
    }
    return view;
}

VkImageView sm_get_direct_storage_view(SmDevice* dev, SmImage* img, VkFormat fmt, uint32_t mip, uint32_t layer) {
    if (!dev || !img || !img->real_img || !img->direct_storage_ok) return VK_NULL_HANDLE;
    uint64_t key = ((uint64_t)(uint32_t)fmt << 32) | ((uint64_t)(mip & 0xFFFFu) << 16) | (uint64_t)(layer & 0xFFFFu);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto it = img->direct_img_views.find(key);
        if (it != img->direct_img_views.end()) return it->second;
    }
    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0,
                               img->real_img, VK_IMAGE_VIEW_TYPE_2D, fmt, {},
                               {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, layer, 1}};
    VkImageView view = VK_NULL_HANDLE;
    if (dev->fn.CreateImageView(dev->real_dev, &ivci, nullptr, &view) != VK_SUCCESS || !view)
        return VK_NULL_HANDLE;
    std::lock_guard<std::mutex> lk(dev->mtx);
    auto [it, ins] = img->direct_img_views.emplace(key, view);
    if (!ins) {
        dev->fn.DestroyImageView(dev->real_dev, view, nullptr);
        return it->second;
    }
    return view;
}

bool sm_can_linear_alias(SmDevice* dev, const VkImageCreateInfo* ci) {
    // v1.3 Safe Dedicated-Memory Zero-Copy Linear-Aliasing (ENABLED BY DEFAULT!):
    //   Backed by a private SmRast-owned VkDeviceMemory (ZERO OPTIMAL images in that allocation ->
    //   0% bufferImageGranularity L2 PTE corruption even when app uses suballocated heaps!),
    //   and permanently resident in VK_IMAGE_LAYOUT_GENERAL -> ZERO SyncA2I, ZERO SyncI2A, ZERO layout transitions!
    static const bool kEnableLinearAlias = (!sm_config().disable_linear_alias);
    if (!kEnableLinearAlias || !ci) return false;
    auto reject = [&](const char* why) -> bool {
        if (g_sm_diag_en && (ci->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) && ci->extent.width >= 64) {
            static std::atomic<int> diag_rt_cnt{0};
            if (diag_rt_cnt.fetch_add(1, std::memory_order_relaxed) < 40) {
                fprintf(stderr, "[SmRast-DIAG-RT] REJECT(%s): %ux%u fmt=%d mips=%u lay=%u samp=%u usage=0x%x flags=0x%x til=%d\n",
                        why, ci->extent.width, ci->extent.height, (int)ci->format, ci->mipLevels, ci->arrayLayers,
                        (unsigned)ci->samples, (unsigned)ci->usage, (unsigned)ci->flags, (int)ci->tiling);
                fflush(stderr);
            }
        }
        return false;
    };
    bool is_dep = is_depth_format(ci->format);
    if (is_dep) {
        static const bool kEnableDepthLin = (true);
        if (!kEnableDepthLin || (ci->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) == 0) return false;
        if (ci->samples != VK_SAMPLE_COUNT_1_BIT || ci->imageType != VK_IMAGE_TYPE_2D ||
            ci->mipLevels != 1 || ci->arrayLayers != 1 || ci->extent.depth != 1 ||
            ci->extent.width < 64 || ci->extent.height < 64 || ci->tiling != VK_IMAGE_TILING_OPTIMAL) return false;
        static const bool kAllowAliasRtLin = (true);
        if ((ci->flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                          VK_IMAGE_CREATE_SPARSE_ALIASED_BIT | VK_IMAGE_CREATE_PROTECTED_BIT |
                          (kAllowAliasRtLin ? 0u : (uint32_t)VK_IMAGE_CREATE_ALIAS_BIT))) != 0) return false;
        if ((ci->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0) return false;
        VkFormatFeatureFlags lf = sm_get_linear_fmt_feats(dev, VK_FORMAT_R32_SFLOAT);
        VkFormatFeatureFlags req_lf = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        return (lf & req_lf) == req_lf;
    }
    if ((ci->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == 0) return false;
    if (ci->imageType != VK_IMAGE_TYPE_2D || ci->mipLevels != 1 || ci->arrayLayers != 1 || ci->extent.depth != 1) return reject("dims_mip_lay");
    if (ci->samples != VK_SAMPLE_COUNT_1_BIT) {
        // v1.6 Tight-pitch 1x-emulated MSAA RTs (real_img is already 1x!): linear-alias when row pitch has 0 padding!
        uint32_t bpp_ms = sm_format_exact_bpp(ci->format);
        if (bpp_ms == 0 || ((ci->extent.width * bpp_ms) & 255u) != 0u) return reject("msaa");
    }
    if (ci->extent.width == 0 || ci->extent.height == 0) return false;
    if (ci->tiling != VK_IMAGE_TILING_OPTIMAL) return reject("tiling");
    // Opt 14.4 + Opt 17.3a: DX12 Placed Resources (VK_IMAGE_CREATE_ALIAS_BIT) >= 32x32 (including STORAGE_BIT when
    // linear_storage_image_coherent==true!) use private dedicated alias_priv_mem -> zero SyncI2A/SyncA2I copies!
    static const bool kAllowAliasRtLinCol = (true);
    const bool allow_alias_col = kAllowAliasRtLinCol && ci->extent.width >= 32u && ci->extent.height >= 32u;
    if ((ci->flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT | VK_IMAGE_CREATE_PROTECTED_BIT |
                      (allow_alias_col ? 0u : (uint32_t)VK_IMAGE_CREATE_ALIAS_BIT))) != 0) return reject("flags");
    if (sm_format_bpp(ci->format) != sm_format_exact_bpp(ci->format)) return reject("bpp");
    VkFormatFeatureFlags lf = sm_get_linear_fmt_feats(dev, ci->format);
    VkFormatFeatureFlags req_lf = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if ((ci->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0) {
        static const bool kNoStorageAliasRt = (false);
        const bool alias_storage_ok = allow_alias_col && !kNoStorageAliasRt;
        if (!dev->linear_storage_image_coherent ||
            (!alias_storage_ok && (ci->flags & VK_IMAGE_CREATE_ALIAS_BIT) != 0) ||
            false)
            return reject("storage_lin");
        req_lf |= VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    }
    if ((lf & req_lf) != req_lf) return reject("lin_feats");
    // If MUTABLE_FORMAT_BIT with format list (e.g. DXVK _TYPELESS UNORM/SRGB G-Buffers), verify all view formats support LINEAR sampling + identical bpp
    if (ci->flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) {
        uint32_t base_bpp = sm_format_exact_bpp(ci->format);
        VkFormatFeatureFlags mreq = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        if ((ci->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0) mreq |= VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
                const auto* fl = reinterpret_cast<const VkImageFormatListCreateInfo*>(n);
                for (uint32_t i = 0; i < fl->viewFormatCount && fl->pViewFormats; ++i) {
                    VkFormat vf = fl->pViewFormats[i];
                    if (sm_format_exact_bpp(vf) != base_bpp) return reject("mut_bpp");
                    const bool vf_srgb = (vf == VK_FORMAT_R8G8B8A8_SRGB || vf == VK_FORMAT_B8G8R8A8_SRGB ||
                                          vf == VK_FORMAT_A8B8G8R8_SRGB_PACK32 || vf == VK_FORMAT_R8_SRGB || vf == VK_FORMAT_R8G8_SRGB);
                    VkFormatFeatureFlags vreq = vf_srgb ? (VkFormatFeatureFlags)VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT : mreq;
                    if ((sm_get_linear_fmt_feats(dev, vf) & vreq) != vreq) return reject("mut_feats");
                }
            }
        }
    }
    if (g_sm_diag_en) {
        static std::atomic<int> diag_ok_cnt{0};
        if (diag_ok_cnt.fetch_add(1, std::memory_order_relaxed) < 40) {
            fprintf(stderr, "[SmRast-DIAG-RT] ACCEPT: %ux%u fmt=%d usage=0x%x flags=0x%x\n",
                    ci->extent.width, ci->extent.height, (int)ci->format, (unsigned)ci->usage, (unsigned)ci->flags);
            fflush(stderr);
        }
    }
    return true;
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CreateImage(VkDevice d, const VkImageCreateInfo* ci, const VkAllocationCallbacks*, VkImage* out) {
    if (!d || !ci || !out) return VK_ERROR_INITIALIZATION_FAILED;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    VkImageCreateInfo ici = *ci;
    bool depth = is_depth_format(ci->format);
    bool stencil = is_stencil_format(ci->format);
    static const bool kNoMsaa4 = (false);
    uint32_t msaa_scale = 1u;
    if (!kNoMsaa4 &&
        (ci->samples == VK_SAMPLE_COUNT_2_BIT || ci->samples == VK_SAMPLE_COUNT_4_BIT) &&
        ci->imageType == VK_IMAGE_TYPE_2D && ci->mipLevels == 1u &&
        ci->arrayLayers == 1u && ci->extent.depth == 1u &&
        (ci->flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT | VK_IMAGE_CREATE_PROTECTED_BIT)) == 0u &&
        ci->extent.width <= 4096u && ci->extent.height <= 4096u) {
        msaa_scale = 2u;
    }
    // Strip GRAPHICS attachment bits & MSAA samples when creating real H20 image; add transfer bits for clean Compute interop!
    ici.usage = (ci->usage & ~(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                               VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                               VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR))
              | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (ci->usage & (VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR))
        ici.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if ((ci->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) &&
        !(ici.usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT))) {
        ici.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    }
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.extent.width  *= msaa_scale;
    ici.extent.height *= msaa_scale;
    bool a8_emulated = (ci->format == SM_VK_FORMAT_A8_UNORM && !sm_pd_supports_native_a8(dev->pd));
    if (depth) {
        // Store depth in real H20 image as R32_SFLOAT if sampled/transfer, and linear attach_buf for rasterizer
        ici.format = VK_FORMAT_R32_SFLOAT;
        ici.flags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        ici.pNext = nullptr; // avoid VkImageFormatListCreateInfo format mismatch with R32_SFLOAT
        ici.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    } else if (a8_emulated) {
        // 1:1 bit-exact VK_FORMAT_A8_UNORM emulation on Vulkan 1.3 backends without VK_KHR_maintenance5:
        // identical 1-byte/texel storage in R8_UNORM + (ZERO, ZERO, ZERO, R) swizzle in CreateImageView!
        ici.format = VK_FORMAT_R8_UNORM;
        ici.flags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        ici.pNext = nullptr;
    }
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.queueFamilyIndexCount = 0; ici.pQueueFamilyIndices = nullptr;

    VkImageCreateInfo ci_phys = *ci;
    ci_phys.extent = ici.extent;
    ci_phys.samples = VK_SAMPLE_COUNT_1_BIT;

    // v1.3 Safe Dedicated-Memory Zero-Copy Linear-Aliased Color G-Buffer Fast-Path:
    //   Back LINEAR real_img + attach_buf on a private dedicated SmRast-owned VkDeviceMemory
    //   (ZERO OPTIMAL images share this memory -> 0% bufferImageGranularity PTE hazard!),
    //   and keep permanently resident in VK_IMAGE_LAYOUT_GENERAL -> ZERO SyncA2I & ZERO SyncI2A copies!
    VkImage ri = VK_NULL_HANDLE;
    VkBuffer alias_buf = VK_NULL_HANDLE;
    VkDeviceMemory alias_priv_mem = VK_NULL_HANDLE;
    VkDeviceSize alias_priv_sz = 0;
    bool alias_exported_fd = false;
    bool linear_aliased = false;
    uint32_t row_stride_px = 0;
    VkDeviceSize row_pitch_bytes = 0;

    if (dev->pd->profile.enable_linear_aliasing && sm_can_linear_alias(dev, &ci_phys)) {
            bool want_dep_exp = depth && dev->hopper.has_ext_mem_fd &&
                                (sm_config().hopper_cluster || sm_config().hopper_cluster_init);
            VkExternalMemoryImageCreateInfo emici{
                VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, nullptr,
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
            };
            VkImageCreateInfo lci = ici;
            lci.tiling = VK_IMAGE_TILING_LINEAR;
            lci.flags |= VK_IMAGE_CREATE_ALIAS_BIT;
            if (lci.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) lci.flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            lci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (want_dep_exp) { emici.pNext = lci.pNext; lci.pNext = &emici; }
            VkImage limg = VK_NULL_HANDLE;
            if (dev->fn.CreateImage(dev->real_dev, &lci, nullptr, &limg) == VK_SUCCESS) {
                VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
                VkSubresourceLayout sl{};
                dev->fn.GetImageSubresourceLayout(dev->real_dev, limg, &sub, &sl);
                VkMemoryRequirements imr{};
                dev->fn.GetImageMemoryRequirements(dev->real_dev, limg, &imr);
                uint32_t bpp = depth ? 4u : sm_format_bpp(ci->format);
                bool pitch_ok = depth ? (sl.rowPitch == (VkDeviceSize)ici.extent.width * 4u)
                                      : (sl.rowPitch >= (VkDeviceSize)ici.extent.width * bpp);
                if (sl.offset == 0 && pitch_ok &&
                    (sl.rowPitch % bpp) == 0 && (sl.rowPitch % 4) == 0 &&
                    sl.rowPitch * ici.extent.height <= imr.size) {
                    VkDeviceSize bsz = std::max<VkDeviceSize>(256, std::max(imr.size, sl.rowPitch * ici.extent.height));
                    VkBufferUsageFlags lbuf_u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
                    if (dev->has_bda) lbuf_u |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
                    VkExternalMemoryBufferCreateInfo embci{
                        VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, nullptr,
                        VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
                    };
                    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, want_dep_exp ? &embci : nullptr, 0, bsz,
                        lbuf_u,
                        VK_SHARING_MODE_EXCLUSIVE};
                    VkBuffer lbuf = VK_NULL_HANDLE;
                    if (dev->fn.CreateBuffer(dev->real_dev, &bci, nullptr, &lbuf) == VK_SUCCESS) {
                        VkMemoryRequirements bmr{};
                        dev->fn.GetBufferMemoryRequirements(dev->real_dev, lbuf, &bmr);
                        uint32_t common_bits = imr.memoryTypeBits & bmr.memoryTypeBits;
                        VkDeviceSize alloc_sz = std::max(imr.size, bmr.size);
                        const uint64_t kAliasPrivCapBytes = sm_config().alias_priv_cap_bytes;
                        const bool is_alias_ci = ((ci->flags & VK_IMAGE_CREATE_ALIAS_BIT) != 0);
                        const bool alias_cap_ok = (!is_alias_ci) ||
                            (dev->alias_priv_bytes.load(std::memory_order_relaxed) + alloc_sz <= kAliasPrivCapBytes);
                        VkDeviceMemory pmem = VK_NULL_HANDLE;
                        if (common_bits != 0 && alias_cap_ok) {
                            VkExportMemoryAllocateInfo pemai{
                                VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, nullptr,
                                VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
                            };
                            VkMemoryAllocateFlagsInfo pafi{
                                VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
                                want_dep_exp ? (void*)&pemai : nullptr,
                                VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0
                            };
                            void* pmai_next = dev->has_bda ? (void*)&pafi : (want_dep_exp ? (void*)&pemai : nullptr);
                            VkMemoryAllocateInfo pmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, pmai_next, alloc_sz,
                                sm_find_mem_type(dev->pd, common_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
                            if (dev->fn.AllocateMemory(dev->real_dev, &pmai, nullptr, &pmem) == VK_SUCCESS) {
                                if (dev->fn.BindImageMemory(dev->real_dev, limg, pmem, 0) == VK_SUCCESS &&
                                    dev->fn.BindBufferMemory(dev->real_dev, lbuf, pmem, 0) == VK_SUCCESS) {
                                    ri = limg;
                                    alias_buf = lbuf;
                                    alias_priv_mem = pmem;
                                    alias_priv_sz = alloc_sz;
                                    alias_exported_fd = want_dep_exp;
                                    linear_aliased = true;
                                    row_pitch_bytes = sl.rowPitch;
                                    row_stride_px = (uint32_t)(sl.rowPitch / bpp);
                                } else {
                                    dev->fn.FreeMemory(dev->real_dev, pmem, nullptr);
                                    dev->fn.DestroyBuffer(dev->real_dev, lbuf, nullptr);
                                    dev->fn.DestroyImage(dev->real_dev, limg, nullptr);
                                }
                            } else {
                                dev->fn.DestroyBuffer(dev->real_dev, lbuf, nullptr);
                                dev->fn.DestroyImage(dev->real_dev, limg, nullptr);
                            }
                        } else {
                            dev->fn.DestroyBuffer(dev->real_dev, lbuf, nullptr);
                            dev->fn.DestroyImage(dev->real_dev, limg, nullptr);
                        }
                    } else {
                        dev->fn.DestroyImage(dev->real_dev, limg, nullptr);
                    }
                } else {
                    dev->fn.DestroyImage(dev->real_dev, limg, nullptr);
                }
            }
    }

    bool direct_storage_ok = false;
    bool compute_sync_ok = false;
    if (ri == VK_NULL_HANDLE) {
        static const bool kNoDirectStorage = (false);
        static const bool kNoComputeImgSync = (false);
        bool want_ds = (!kNoDirectStorage && dev->has_storage_write_no_fmt && !depth &&
                        (ci->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0u &&
                        ci->imageType == VK_IMAGE_TYPE_2D && ci->tiling == VK_IMAGE_TILING_OPTIMAL &&
                        (ci->flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                      VK_IMAGE_CREATE_SPARSE_ALIASED_BIT | VK_IMAGE_CREATE_PROTECTED_BIT)) == 0u &&
                        sm_is_direct_storage_fmt(ci->format) &&
                        (sm_get_optimal_fmt_feats(dev, ci->format) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0u);
        VkFormat raw_sync_fmt = sm_raw_uint_sync_fmt(ci->format);
        bool want_csync = (!kNoComputeImgSync && dev->has_bda && dev->has_storage_write_no_fmt && dev->has_storage_read_no_fmt &&
                           (ci->imageType == VK_IMAGE_TYPE_3D ? dev->rast.img_sync_3d_pipe : dev->rast.img_sync_2d_pipe) != VK_NULL_HANDLE &&
                           !depth && !a8_emulated && ci->pNext == nullptr &&
                           (ci->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0u &&
                           (ci->imageType == VK_IMAGE_TYPE_2D || ci->imageType == VK_IMAGE_TYPE_3D) &&
                           ci->tiling == VK_IMAGE_TILING_OPTIMAL &&
                           (ci->flags & (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                                         VK_IMAGE_CREATE_SPARSE_ALIASED_BIT | VK_IMAGE_CREATE_PROTECTED_BIT)) == 0u &&
                           raw_sync_fmt != VK_FORMAT_UNDEFINED &&
                           (sm_get_optimal_fmt_feats(dev, raw_sync_fmt) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0u);
        if (want_csync) {
            VkImageCreateInfo dci = ici;
            dci.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
            dci.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            VkImage cand = VK_NULL_HANDLE, base = VK_NULL_HANDLE;
            if (dev->fn.CreateImage(dev->real_dev, &dci, nullptr, &cand) == VK_SUCCESS && cand) {
                bool mr_ok = true;
                if (dev->fn.CreateImage(dev->real_dev, &ici, nullptr, &base) == VK_SUCCESS && base) {
                    VkMemoryRequirements cmr{}, bmr{};
                    dev->fn.GetImageMemoryRequirements(dev->real_dev, cand, &cmr);
                    dev->fn.GetImageMemoryRequirements(dev->real_dev, base, &bmr);
                    mr_ok = (cmr.size <= bmr.size && cmr.alignment <= bmr.alignment &&
                             (bmr.memoryTypeBits & ~cmr.memoryTypeBits) == 0u);
                    dev->fn.DestroyImage(dev->real_dev, base, nullptr);
                }
                if (mr_ok) {
                    ri = cand;
                    compute_sync_ok = true;
                    direct_storage_ok = want_ds;
                } else {
                    dev->fn.DestroyImage(dev->real_dev, cand, nullptr);
                }
            }
        }
        if (ri == VK_NULL_HANDLE && want_ds) {
            VkImageCreateInfo dci = ici;
            dci.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
            if (dci.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) dci.flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            if (dev->fn.CreateImage(dev->real_dev, &dci, nullptr, &ri) == VK_SUCCESS) {
                direct_storage_ok = true;
            }
        }
        if (ri == VK_NULL_HANDLE) {
            VkResult r = dev->fn.CreateImage(dev->real_dev, &ici, nullptr, &ri);
            if (r != VK_SUCCESS) {
                fprintf(stderr, "[SmRast] WARN: CreateImage failed r=%d fmt=%d ici_fmt=%d %ux%u\n", (int)r, (int)ci->format, (int)ici.format, ici.extent.width, ici.extent.height);
                return r;
            }
        }
    }
    auto* si = new (std::nothrow) SmImage();
    if (!si) {
        if (alias_buf != VK_NULL_HANDLE) dev->fn.DestroyBuffer(dev->real_dev, alias_buf, nullptr);
        if (ri != VK_NULL_HANDLE) dev->fn.DestroyImage(dev->real_dev, ri, nullptr);
        if (alias_priv_mem != VK_NULL_HANDLE) dev->fn.FreeMemory(dev->real_dev, alias_priv_mem, nullptr);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    si->real_img = ri;
    si->direct_storage_ok = direct_storage_ok;
    si->compute_sync_ok = compute_sync_ok;
    si->image_type = ci->imageType;
    si->format = ci->format;
    si->extent = ici.extent;
    si->mip_levels = ci->mipLevels;
    si->array_layers = ci->arrayLayers;
    si->usage = ci->usage;
    si->samples = ci->samples;
    si->msaa_scale = msaa_scale;
    si->is_depth = depth;
    si->has_stencil = stencil;
    {
        auto dfn = (PFN_vkGetDeviceImageMemoryRequirements)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetDeviceImageMemoryRequirements");
        if (dfn && ci) {
            VkImageCreateInfo qci = *ci;
            qci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            qci.queueFamilyIndexCount = 0; qci.pQueueFamilyIndices = nullptr;
            VkDeviceImageMemoryRequirements dimr{VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS, nullptr, &qci, (VkImageAspectFlagBits)0};
            VkMemoryDedicatedRequirements qdr{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS, nullptr, VK_FALSE, VK_FALSE};
            VkMemoryRequirements2 qmr{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &qdr, {}};
            dfn(dev->real_dev, &dimr, &qmr);
            if (qmr.memoryRequirements.size > 0) {
                si->orig_mr       = qmr.memoryRequirements;
                si->orig_pref_ded = (qdr.prefersDedicatedAllocation == VK_TRUE);
                si->orig_req_ded  = (qdr.requiresDedicatedAllocation == VK_TRUE);
            }
        }
    }
    si->a8_emulated = a8_emulated;
    si->is_aliased = ((ci->flags & VK_IMAGE_CREATE_ALIAS_BIT) != 0);
    if (linear_aliased) {
        si->linear_aliased = true;
        si->row_pitch_bytes = row_pitch_bytes;
        si->row_stride_px = row_stride_px;
        si->attach_buf = alias_buf;
        si->attach_mem = VK_NULL_HANDLE;
        if (dev->has_bda && dev->fn.GetBufferDeviceAddress && alias_buf) {
            VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, alias_buf};
            si->attach_bda = dev->fn.GetBufferDeviceAddress(dev->real_dev, &bdai);
        }
        si->real_img_mem = alias_priv_mem;
        if (si->is_aliased && alias_priv_sz > 0) {
            si->alias_priv_tracked_sz = (uint64_t)alias_priv_sz;
            dev->alias_priv_bytes.fetch_add(si->alias_priv_tracked_sz, std::memory_order_relaxed);
        }
        if (alias_exported_fd && dev->hopper.cluster_ext_ready) {
            sm_hopper_cluster_export_and_import_mem(dev, alias_priv_mem, alias_priv_sz,
                                                    &si->attach_cu_ptr, &si->attach_cu_ext);
        }
        si->attach_dirty = true;
        si->attach_mip = 0;
        si->attach_layer = 0;
        si->real_img_dirty_external = false;
        if (depth) sm_ensure_image_attach_buf(dev, si); // allocates hiz_buf while keeping alias_buf!
    } else if (msaa_scale > 1u && ri != VK_NULL_HANDLE) {
        // Always back spatial-packed 2Wx2H MSAA images on private SmRast-owned VkDeviceMemory so
        // .gfxr replays (whose recorded app allocations may be sized for 1x) never OOB-bind!
        VkMemoryRequirements imr{};
        dev->fn.GetImageMemoryRequirements(dev->real_dev, ri, &imr);
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, imr.size,
            sm_find_mem_type(dev->pd, imr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
        VkDeviceMemory pmem = VK_NULL_HANDLE;
        if (dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &pmem) == VK_SUCCESS) {
            if (dev->fn.BindImageMemory(dev->real_dev, ri, pmem, 0) == VK_SUCCESS) {
                si->real_img_mem = pmem;
            } else {
                dev->fn.FreeMemory(dev->real_dev, pmem, nullptr);
            }
        }
    }
    if (ci->usage & VK_IMAGE_USAGE_STORAGE_BIT) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->storage_images.push_back(si);
    }
    if (!linear_aliased && (ci->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))) {
        sm_ensure_image_attach_buf(dev, si);
        if (stencil) sm_ensure_image_stencil_buf(dev, si);
    }
    SM_TRACE("CreateImage(%ux%u mips=%u lay=%u fmt=%d usage=0x%x til=%d alias=%d stride=%u)",
             ci->extent.width, ci->extent.height, ci->mipLevels, ci->arrayLayers,
             (int)ci->format, (unsigned)ci->usage, (int)ci->tiling, (int)linear_aliased, row_stride_px);
    *out = to_h<VkImage>(si);
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_create_image(*out, ci);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyImage(VkDevice d, VkImage i, const VkAllocationCallbacks*) {
    if (!i) return;
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_destroy_obj(SMCL_DESTROY_IMG, (uint64_t)(uintptr_t)i);
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* si = from_h<SmImage>(i);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        if (si->usage & VK_IMAGE_USAGE_STORAGE_BIT) {
            auto& v = dev->storage_images;
            v.erase(std::remove(v.begin(), v.end(), si), v.end());
        }
        if (si->is_aliased) {
            auto& v = dev->aliased_images;
            v.erase(std::remove(v.begin(), v.end(), si), v.end());
        }
        for (void* mp : si->ref_ds_metas) {
            auto& v = static_cast<SmDevice::SmDsMeta*>(mp)->imgs;
            if (!v.empty()) v.erase(std::remove(v.begin(), v.end(), si), v.end());
        }
        si->ref_ds_metas.clear();
    }
    if (si->attach_buf || si->hiz_buf || si->stencil_buf || !si->direct_img_views.empty()) sm_invalidate_ds_caches(dev);
    for (auto& kv : si->direct_img_views) {
        if (kv.second) dev->fn.DestroyImageView(dev->real_dev, kv.second, nullptr);
    }
    si->direct_img_views.clear();
    if (si->attach_cu_ext || si->attach_cu_ptr) {
        sm_hopper_cluster_free_imported_mem(dev, si->attach_cu_ext, si->attach_cu_ptr);
        si->attach_cu_ext = nullptr; si->attach_cu_ptr = 0;
    }
    if (si->hiz_cu_ext || si->hiz_cu_ptr) {
        sm_hopper_cluster_free_imported_mem(dev, si->hiz_cu_ext, si->hiz_cu_ptr);
        si->hiz_cu_ext = nullptr; si->hiz_cu_ptr = 0;
    }
    if (si->attach_buf)       { dev->fn.DestroyBuffer(dev->real_dev, si->attach_buf, nullptr);  if (si->attach_mem) dev->fn.FreeMemory(dev->real_dev, si->attach_mem, nullptr); }
    if (si->hiz_buf)          { dev->fn.DestroyBuffer(dev->real_dev, si->hiz_buf, nullptr);     dev->fn.FreeMemory(dev->real_dev, si->hiz_mem, nullptr); }
    if (si->stencil_buf)      { dev->fn.DestroyBuffer(dev->real_dev, si->stencil_buf, nullptr); if (si->stencil_mem) dev->fn.FreeMemory(dev->real_dev, si->stencil_mem, nullptr); }
    if (si->real_stencil_img) { dev->fn.DestroyImage(dev->real_dev, si->real_stencil_img, nullptr); if (si->real_stencil_mem) dev->fn.FreeMemory(dev->real_dev, si->real_stencil_mem, nullptr); }
    if (si->host_buf)         { dev->fn.DestroyBuffer(dev->real_dev, si->host_buf, nullptr);    dev->fn.FreeMemory(dev->real_dev, si->host_mem, nullptr); }
    if (si->real_img)         dev->fn.DestroyImage(dev->real_dev, si->real_img, nullptr);
    if (si->real_img_mem)     dev->fn.FreeMemory(dev->real_dev, si->real_img_mem, nullptr);
    if (si->alias_priv_tracked_sz > 0) {
        dev->alias_priv_bytes.fetch_sub(si->alias_priv_tracked_sz, std::memory_order_relaxed);
        si->alias_priv_tracked_sz = 0;
    }
    delete si;
}
VKAPI_ATTR void VKAPI_CALL sm_GetImageMemoryRequirements(VkDevice d, VkImage i, VkMemoryRequirements* mr) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* si = from_h<SmImage>(i);
    dev->fn.GetImageMemoryRequirements(dev->real_dev, si->real_img, mr);
    if (si->real_img_mem != VK_NULL_HANDLE) {
        smrast::replay::adjust_private_image_mem_reqs(dev->pd->mem_props, si->orig_mr, *mr);
        return;
    }
    if (si->linear_aliased && si->attach_buf) {
        VkMemoryRequirements bmr{};
        dev->fn.GetBufferMemoryRequirements(dev->real_dev, si->attach_buf, &bmr);
        if (bmr.size > mr->size) mr->size = bmr.size;
        if (bmr.alignment > mr->alignment) mr->alignment = bmr.alignment;
        if (mr->memoryTypeBits & bmr.memoryTypeBits) mr->memoryTypeBits &= bmr.memoryTypeBits;
    }
}
VKAPI_ATTR VkResult VKAPI_CALL sm_BindImageMemory(VkDevice d, VkImage i, VkDeviceMemory m, VkDeviceSize o) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* si = from_h<SmImage>(i);
    // v1.3/v2.0 Safe Dedicated-Memory Linear-Aliasing / MSAA4: real_img is ALREADY bound to private si->real_img_mem!
    if (si->real_img_mem != VK_NULL_HANDLE) {
        if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_bind_image_mem(i, m, o);
        return VK_SUCCESS;
    }
    VkResult r = dev->fn.BindImageMemory(dev->real_dev, si->real_img, m, o);
    if (r == VK_SUCCESS && si->linear_aliased && si->attach_buf) {
        r = dev->fn.BindBufferMemory(dev->real_dev, si->attach_buf, m, o);
    }
    if (r == VK_SUCCESS && si->is_aliased && m != VK_NULL_HANDLE) {
        VkMemoryRequirements mr{};
        dev->fn.GetImageMemoryRequirements(dev->real_dev, si->real_img, &mr);
        si->bound_mem = m;
        si->bound_off = o;
        si->bound_size = mr.size;
        VkDeviceSize s0 = o, e0 = o + mr.size;
        std::lock_guard<std::mutex> lk(dev->mtx);
        bool ovl = false;
        for (SmImage* other : dev->aliased_images) {
            if (!other || other == si || other->bound_mem != m) continue;
            if (other->bound_off < e0 && s0 < other->bound_off + other->bound_size) {
                ovl = true;
                other->has_mem_alias_overlap = true;
                if (!other->linear_aliased) {
                    other->attach_dirty = false;
                    other->real_img_dirty_external = true;
                }
            }
        }
        si->has_mem_alias_overlap = ovl;
        if (std::find(dev->aliased_images.begin(), dev->aliased_images.end(), si) == dev->aliased_images.end())
            dev->aliased_images.push_back(si);
    }
    if (r == VK_SUCCESS && __builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_bind_image_mem(i, m, o);
    return r;
}
VKAPI_ATTR void VKAPI_CALL sm_GetImageSubresourceLayout(VkDevice d, VkImage i, const VkImageSubresource* sr, VkSubresourceLayout* l) {
    reinterpret_cast<SmDevice*>(d)->fn.GetImageSubresourceLayout(reinterpret_cast<SmDevice*>(d)->real_dev, from_h<SmImage>(i)->real_img, sr, l);
}

VKAPI_ATTR VkResult VKAPI_CALL sm_CreateImageView(VkDevice d, const VkImageViewCreateInfo* ci, const VkAllocationCallbacks*, VkImageView* out) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* si = from_h<SmImage>(ci->image);
    VkImageViewCreateInfo ivci = *ci;
    ivci.image = si->real_img;
    // Sanitize VkImageViewUsageCreateInfo (strip COLOR_ATTACHMENT/DEPTH_STENCIL_ATTACHMENT bits stripped from real_img!)
    VkImageViewUsageCreateInfo san_ivu{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    VkImageViewMinLodCreateInfoEXT san_minlod{VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT};
    VkImageViewSlicedCreateInfoEXT san_sliced{VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT};
    bool has_ivu = false, has_minlod = false, has_sliced = false;
    if (ci->pNext) {
        for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(ci->pNext); n; n = n->pNext) {
            if (n->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO) {
                san_ivu = *reinterpret_cast<const VkImageViewUsageCreateInfo*>(n);
                san_ivu.pNext = nullptr;
                bool had_inp = (san_ivu.usage & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) != 0;
                san_ivu.usage &= ~(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                   VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT);
                if (had_inp) san_ivu.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
                if (san_ivu.usage == 0) san_ivu.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
                has_ivu = true;
            } else if (n->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT) {
                san_minlod = *reinterpret_cast<const VkImageViewMinLodCreateInfoEXT*>(n);
                san_minlod.pNext = nullptr;
                has_minlod = true;
            } else if (n->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT) {
                san_sliced = *reinterpret_cast<const VkImageViewSlicedCreateInfoEXT*>(n);
                san_sliced.pNext = nullptr;
                has_sliced = true;
            }
        }
        if (has_ivu) {
            ivci.pNext = nullptr;
            auto link = [&](void* s) {
                reinterpret_cast<VkBaseOutStructure*>(s)->pNext = const_cast<VkBaseOutStructure*>(reinterpret_cast<const VkBaseOutStructure*>(ivci.pNext));
                ivci.pNext = s;
            };
            link(&san_ivu);
            if (has_minlod) link(&san_minlod);
            if (has_sliced) link(&san_sliced);
        }
    }
    bool is_stn_view = false;
    if (si->has_stencil &&
        (ci->subresourceRange.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) &&
        !(ci->subresourceRange.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT)) {
        // Sampled Stencil Aspect SRV -> route to companion R32_UINT shadow VkImage (preserves ivci.components swizzle!)
        sm_ensure_image_stencil_buf(dev, si);
        if (si->real_stencil_img != VK_NULL_HANDLE) {
            ivci.image = si->real_stencil_img;
            ivci.format = VK_FORMAT_R32_UINT;
            ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            ivci.pNext = nullptr;
            is_stn_view = true;
        }
    } else if (si->is_depth) {
        ivci.format = VK_FORMAT_R32_SFLOAT;
        ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        ivci.pNext = nullptr;
    } else if (si->a8_emulated || (ci->format == SM_VK_FORMAT_A8_UNORM && !sm_pd_supports_native_a8(dev->pd))) {
        ivci.format = VK_FORMAT_R8_UNORM;
        auto map_a8_sw = [](VkComponentSwizzle sw, VkComponentSwizzle id_sw) -> VkComponentSwizzle {
            if (sw == VK_COMPONENT_SWIZZLE_IDENTITY) sw = id_sw;
            if (sw == VK_COMPONENT_SWIZZLE_A) return VK_COMPONENT_SWIZZLE_R;
            if (sw == VK_COMPONENT_SWIZZLE_R || sw == VK_COMPONENT_SWIZZLE_G || sw == VK_COMPONENT_SWIZZLE_B)
                return VK_COMPONENT_SWIZZLE_ZERO;
            return sw; // ZERO or ONE
        };
        ivci.components.r = map_a8_sw(ci->components.r, VK_COMPONENT_SWIZZLE_R);
        ivci.components.g = map_a8_sw(ci->components.g, VK_COMPONENT_SWIZZLE_G);
        ivci.components.b = map_a8_sw(ci->components.b, VK_COMPONENT_SWIZZLE_B);
        ivci.components.a = map_a8_sw(ci->components.a, VK_COMPONENT_SWIZZLE_A);
    }
    VkImageView rv = VK_NULL_HANDLE;
    VkResult r = dev->fn.CreateImageView(dev->real_dev, &ivci, nullptr, &rv);
    if (r != VK_SUCCESS) return r;
    auto* sv = new (std::nothrow) SmImageView{rv, si, ci->format,
                               ci->subresourceRange.baseMipLevel, ci->subresourceRange.levelCount,
                               ci->subresourceRange.baseArrayLayer, ci->subresourceRange.layerCount,
                               is_stn_view,
                               has_sliced ? san_sliced.sliceOffset : 0u,
                               has_sliced ? san_sliced.sliceCount : 1u,
                               ci->components, ci->viewType,
                               dev->next_res_id.fetch_add(1, std::memory_order_relaxed)};
    if (!sv) {
        dev->fn.DestroyImageView(dev->real_dev, rv, nullptr);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        dev->live_iview_id[rv] = sv->res_id;
    }
    *out = to_h<VkImageView>(sv);
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_create_image_view(*out, ci);
    return VK_SUCCESS;
}

