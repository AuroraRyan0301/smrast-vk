// cmdbuf_queries_sync.cpp — Fences, semaphores, events, query pools, templates, copies, resolves, and indirect count
#include "cmdbuf_local.h"
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateFence(VkDevice d, const VkFenceCreateInfo* ci, const VkAllocationCallbacks* a, VkFence* f) {
    return reinterpret_cast<SmDevice*>(d)->fn.CreateFence(reinterpret_cast<SmDevice*>(d)->real_dev, ci, a, f);
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyFence(VkDevice d, VkFence f, const VkAllocationCallbacks* a) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    sm_rings_on_fence_done(dev, f);
    dev->fn.DestroyFence(dev->real_dev, f, a);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_ResetFences(VkDevice d, uint32_t n, const VkFence* f) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (f) for (uint32_t i = 0u; i < n; ++i) sm_rings_on_fence_done(dev, f[i]);
    return dev->fn.ResetFences(dev->real_dev, n, f);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_GetFenceStatus(VkDevice d, VkFence f) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    VkResult r = dev->fn.GetFenceStatus(dev->real_dev, f);
    if (r == VK_SUCCESS) sm_rings_on_fence_done(dev, f);
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_WaitForFences(VkDevice d, uint32_t n, const VkFence* f, VkBool32 all, uint64_t t) {
    SM_TRACE("WaitForFences(n=%u, timeout=%llu) enter", n, (unsigned long long)t);
    SM_TRACE_SYNC("WaitForFences(n=%u, f0=%p, all=%u, t=%llu) enter", n, n ? (void*)f[0] : nullptr, (unsigned)all, (unsigned long long)t);
    uint64_t t0 = (g_sm_prof_en || g_sm_tldiag_env) ? sm_prof_now_us() : 0;
    auto* wdev = reinterpret_cast<SmDevice*>(d);
    VkResult r = wdev->fn.WaitForFences(wdev->real_dev, n, f, all, t);
    if (r == VK_SUCCESS && all == VK_TRUE && f) {
        for (uint32_t i = 0u; i < n; ++i) sm_rings_on_fence_done(wdev, f[i]);
    }
    if (r == VK_ERROR_DEVICE_LOST || (r == VK_TIMEOUT && t >= 2000000000ull)) sm_dump_device_fault(wdev, nullptr, "WaitForFences", r);
    if (g_sm_prof_en || g_sm_tldiag_env) {
        uint64_t dt = sm_prof_now_us() - t0;
        if (g_sm_prof_en) g_sm_prof.wait_fences_us.fetch_add(dt, std::memory_order_relaxed);
        sm_tldiag_rec("WAIT_FENCE", t0, dt, n, t, (uint64_t)r);
    }
    SM_TRACE("WaitForFences -> %d", (int)r);
    SM_TRACE_SYNC("WaitForFences -> %d", (int)r);
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateSemaphore(VkDevice d, const VkSemaphoreCreateInfo* ci, const VkAllocationCallbacks* a, VkSemaphore* s) {
    return reinterpret_cast<SmDevice*>(d)->fn.CreateSemaphore(reinterpret_cast<SmDevice*>(d)->real_dev, ci, a, s);
}
VKAPI_ATTR void VKAPI_CALL sm_DestroySemaphore(VkDevice d, VkSemaphore s, const VkAllocationCallbacks* a) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    sm_rings_on_semaphore_destroy(dev, s);
    dev->fn.DestroySemaphore(dev->real_dev, s, a);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_GetSemaphoreCounterValue(VkDevice d, VkSemaphore s, uint64_t* v) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.GetSemaphoreCounterValue) {
        fprintf(stderr, "[SmRast] ERROR: vkGetSemaphoreCounterValue unsupported by backend device!\n");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    return dev->fn.GetSemaphoreCounterValue(dev->real_dev, s, v);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_WaitSemaphores(VkDevice d, const VkSemaphoreWaitInfo* wi, uint64_t t) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.WaitSemaphores) {
        fprintf(stderr, "[SmRast] ERROR: vkWaitSemaphores unsupported by backend device!\n");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    uint64_t wval0 = (wi && wi->semaphoreCount && wi->pValues) ? wi->pValues[0] : 0ull;
    SM_TRACE("WaitSemaphores(n=%u, val0=%llu, timeout=%llu) enter", wi ? wi->semaphoreCount : 0, (unsigned long long)wval0, (unsigned long long)t);
    SM_TRACE_SYNC("WaitSemaphores(n=%u, s0=%p, val0=%llu, t=%llu) enter", wi ? wi->semaphoreCount : 0, (wi && wi->semaphoreCount) ? (void*)wi->pSemaphores[0] : nullptr, (unsigned long long)wval0, (unsigned long long)t);
    uint64_t t0 = (g_sm_prof_en || g_sm_tldiag_env) ? sm_prof_now_us() : 0;
    VkResult r = dev->fn.WaitSemaphores(dev->real_dev, wi, t);
    if (r == VK_SUCCESS && wi && (wi->flags & VK_SEMAPHORE_WAIT_ANY_BIT) == 0u && wi->pSemaphores && wi->pValues) {
        for (uint32_t i = 0u; i < wi->semaphoreCount; ++i) sm_rings_on_timeline_done(dev, wi->pSemaphores[i], wi->pValues[i]);
    }
    if (r == VK_ERROR_DEVICE_LOST || (r == VK_TIMEOUT && t >= 2000000000ull)) sm_dump_device_fault(dev, nullptr, "WaitSemaphores", r);
    if (g_sm_prof_en || g_sm_tldiag_env) {
        uint64_t dt = sm_prof_now_us() - t0;
        if (g_sm_prof_en) g_sm_prof.wait_sems_us.fetch_add(dt, std::memory_order_relaxed);
        sm_tldiag_rec("WAIT_SEM", t0, dt, wi ? wi->semaphoreCount : 0, wval0, (uint64_t)r);
    }
    SM_TRACE("WaitSemaphores -> %d", (int)r);
    SM_TRACE_SYNC("WaitSemaphores -> %d", (int)r);
    return r;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_SignalSemaphore(VkDevice d, const VkSemaphoreSignalInfo* si) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.SignalSemaphore) {
        fprintf(stderr, "[SmRast] ERROR: vkSignalSemaphore unsupported by backend device!\n");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    return dev->fn.SignalSemaphore(dev->real_dev, si);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateEvent(VkDevice d, const VkEventCreateInfo* ci, const VkAllocationCallbacks* a, VkEvent* e) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.CreateEvent) {
        fprintf(stderr, "[SmRast] ERROR: vkCreateEvent unsupported by backend device!\n");
        if (e) *e = VK_NULL_HANDLE;
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    return dev->fn.CreateEvent(dev->real_dev, ci, a, e);
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyEvent(VkDevice d, VkEvent e, const VkAllocationCallbacks* a) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (dev->fn.DestroyEvent) dev->fn.DestroyEvent(dev->real_dev, e, a);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_GetEventStatus(VkDevice d, VkEvent e) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.GetEventStatus) {
        fprintf(stderr, "[SmRast] ERROR: vkGetEventStatus unsupported by backend device!\n");
        return VK_ERROR_DEVICE_LOST;
    }
    return dev->fn.GetEventStatus(dev->real_dev, e);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_SetEvent(VkDevice d, VkEvent e) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.SetEvent) {
        fprintf(stderr, "[SmRast] ERROR: vkSetEvent unsupported by backend device!\n");
        return VK_ERROR_DEVICE_LOST;
    }
    return dev->fn.SetEvent(dev->real_dev, e);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_ResetEvent(VkDevice d, VkEvent e) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.ResetEvent) {
        fprintf(stderr, "[SmRast] ERROR: vkResetEvent unsupported by backend device!\n");
        return VK_ERROR_DEVICE_LOST;
    }
    return dev->fn.ResetEvent(dev->real_dev, e);
}
static inline bool sm_is_u64_single_query(VkQueryType t) {
    return t == VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT ||
           t == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR ||
           t == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR ||
           t == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SIZE_KHR ||
           t == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR ||
           t == VK_QUERY_TYPE_MICROMAP_SERIALIZATION_SIZE_EXT ||
           t == VK_QUERY_TYPE_MICROMAP_COMPACTED_SIZE_EXT;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateQueryPool(VkDevice d, const VkQueryPoolCreateInfo* ci, const VkAllocationCallbacks* a, VkQueryPool* qp) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.CreateQueryPool) {
        fprintf(stderr, "[SmRast] ERROR: vkCreateQueryPool unsupported by backend device!\n");
        if (qp) *qp = VK_NULL_HANDLE;
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkQueryPoolCreateInfo m = *ci;
    if (m.queryType != VK_QUERY_TYPE_TIMESTAMP) {
        m.queryType = VK_QUERY_TYPE_TIMESTAMP;
        m.pipelineStatistics = 0;
    }
    VkQueryPool rqp = VK_NULL_HANDLE;
    VkResult r = dev->fn.CreateQueryPool(dev->real_dev, &m, a, &rqp);
    if (r != VK_SUCCESS) return r;
    auto* sqp = new SmQueryPool();
    sqp->real_qp = rqp;
    sqp->orig_type = ci->queryType;
    sqp->query_count = ci->queryCount;
    sqp->pstats_flags = (ci->queryType == VK_QUERY_TYPE_PIPELINE_STATISTICS) ? ci->pipelineStatistics : 0u;
    bool need_gpu_buf = (ci->queryType == VK_QUERY_TYPE_OCCLUSION ||
                         ci->queryType == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT ||
                         ci->queryType == VK_QUERY_TYPE_PIPELINE_STATISTICS ||
                         ci->queryType == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT ||
                         sm_is_u64_single_query(ci->queryType));
    if (need_gpu_buf && ci->queryCount > 0) {
        uint32_t stride_u32 = 1u;
        if (ci->queryType == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) stride_u32 = 2u;
        else if (ci->queryType == VK_QUERY_TYPE_PIPELINE_STATISTICS)      stride_u32 = 32u; // 16 x uint64
        else if (ci->queryType == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT) stride_u32 = 8u;  // 4 x uint64
        else if (sm_is_u64_single_query(ci->queryType))                   stride_u32 = 2u;  // 1 x uint64
        sqp->query_stride_u32 = stride_u32;
        VkDeviceSize bsz = std::max<VkDeviceSize>(256, (VkDeviceSize)ci->queryCount * stride_u32 * 4u);
        VkBufferUsageFlags bu = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bool want_bda = dev->has_bda && (dev->fn.GetBufferDeviceAddress != nullptr);
        if (want_bda) bu |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bsz, bu, VK_SHARING_MODE_EXCLUSIVE};
        auto cleanup_qp_fail = [&](VkResult err_r) -> VkResult {
            if (sqp->occ_buf) dev->fn.DestroyBuffer(dev->real_dev, sqp->occ_buf, nullptr);
            if (sqp->occ_mem) dev->fn.FreeMemory(dev->real_dev, sqp->occ_mem, nullptr);
            if (auto dfn = (PFN_vkDestroyQueryPool)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkDestroyQueryPool")) {
                if (sqp->real_qp) dfn(dev->real_dev, sqp->real_qp, a);
            }
            delete sqp;
            if (qp) *qp = VK_NULL_HANDLE;
            return err_r;
        };
        VkResult rb = dev->fn.CreateBuffer(dev->real_dev, &bci, nullptr, &sqp->occ_buf);
        if (rb != VK_SUCCESS) return cleanup_qp_fail(rb);
        VkMemoryRequirements mr{};
        dev->fn.GetBufferMemoryRequirements(dev->real_dev, sqp->occ_buf, &mr);
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
                                      VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, want_bda ? (void*)&afi : nullptr, mr.size,
            sm_find_mem_type(dev->pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
        rb = dev->fn.AllocateMemory(dev->real_dev, &mai, nullptr, &sqp->occ_mem);
        if (rb != VK_SUCCESS) return cleanup_qp_fail(rb);
        rb = dev->fn.BindBufferMemory(dev->real_dev, sqp->occ_buf, sqp->occ_mem, 0);
        if (rb != VK_SUCCESS) return cleanup_qp_fail(rb);
        if (want_bda) {
            VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, sqp->occ_buf};
            sqp->occ_bda = dev->fn.GetBufferDeviceAddress(dev->real_dev, &bdai);
        }
        void* p = nullptr;
        rb = dev->fn.MapMemory(dev->real_dev, sqp->occ_mem, 0, bsz, 0, &p);
        if (rb != VK_SUCCESS || !p) return cleanup_qp_fail(rb != VK_SUCCESS ? rb : VK_ERROR_MEMORY_MAP_FAILED);
        sqp->occ_ptr = reinterpret_cast<uint32_t*>(p);
        memset(sqp->occ_ptr, 0, (size_t)bsz);
    }
    *qp = to_h<VkQueryPool>(sqp);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyQueryPool(VkDevice d, VkQueryPool qp, const VkAllocationCallbacks* a) {
    if (!qp) return;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sqp = from_h<SmQueryPool>(qp);
    auto fn = (PFN_vkDestroyQueryPool)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkDestroyQueryPool");
    if (fn && sqp->real_qp) fn(dev->real_dev, sqp->real_qp, a);
    if (sqp->occ_buf) {
        sm_invalidate_ds_caches(dev);
        dev->fn.DestroyBuffer(dev->real_dev, sqp->occ_buf, nullptr);
    }
    if (sqp->occ_mem) dev->fn.FreeMemory(dev->real_dev, sqp->occ_mem, nullptr);
    delete sqp;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_GetQueryPoolResults(VkDevice d, VkQueryPool qp, uint32_t firstQuery, uint32_t count, size_t sz, void* data, VkDeviceSize stride, VkQueryResultFlags fl) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sqp = qp ? from_h<SmQueryPool>(qp) : nullptr;
    uint64_t t0_q = g_sm_tldiag_env ? sm_prof_now_us() : 0;
    if (sqp && sqp->orig_type == VK_QUERY_TYPE_TIMESTAMP && sqp->real_qp) {
        auto fn = (PFN_vkGetQueryPoolResults)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetQueryPoolResults");
        if (fn) {
            VkResult r = fn(dev->real_dev, sqp->real_qp, firstQuery, count, sz, data, stride, fl);
            if (g_sm_tldiag_env) sm_tldiag_rec("QPR_TS", t0_q, sm_prof_now_us() - t0_q, count, fl, (uint64_t)r);
            return r;
        }
    }
    if (!data || sz == 0) return VK_SUCCESS;
    memset(data, 0, sz);
    if (sqp && sqp->orig_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT && sqp->occ_ptr) {
        if (fl & VK_QUERY_RESULT_WAIT_BIT) dev->fn.DeviceWaitIdle(dev->real_dev);
        if (g_sm_tldiag_env) sm_tldiag_rec("QPR_XFB", t0_q, sm_prof_now_us() - t0_q, count, fl, 0);
        bool is64 = (fl & VK_QUERY_RESULT_64_BIT) != 0;
        bool with_avail = (fl & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
        size_t elem = is64 ? 8 : 4;
        size_t st = stride ? (size_t)stride : (with_avail ? elem * 3 : elem * 2);
        uint8_t* dst = reinterpret_cast<uint8_t*>(data);
        for (uint32_t i = 0; i < count; ++i) {
            size_t off = (size_t)i * st;
            uint32_t qidx = firstQuery + i;
            uint64_t v0 = (qidx < sqp->query_count) ? (uint64_t)sqp->occ_ptr[qidx * 2u + 0u] : 0ULL;
            uint64_t v1 = (qidx < sqp->query_count) ? (uint64_t)sqp->occ_ptr[qidx * 2u + 1u] : 0ULL;
            if (off + elem * 2 <= sz) {
                if (is64) { memcpy(dst + off, &v0, 8); memcpy(dst + off + 8, &v1, 8); }
                else      { uint32_t a = (uint32_t)v0, b = (uint32_t)v1; memcpy(dst + off, &a, 4); memcpy(dst + off + 4, &b, 4); }
            }
            if (with_avail && off + elem * 3 <= sz) {
                if (is64) { uint64_t av = 1; memcpy(dst + off + 16, &av, 8); }
                else      { uint32_t av = 1; memcpy(dst + off + 8, &av, 4); }
            }
        }
        return VK_SUCCESS;
    }
    if (sqp && sqp->orig_type == VK_QUERY_TYPE_OCCLUSION && sqp->occ_ptr) {
        if (fl & VK_QUERY_RESULT_WAIT_BIT) dev->fn.DeviceWaitIdle(dev->real_dev);
        if (g_sm_tldiag_env) sm_tldiag_rec("QPR_OCC", t0_q, sm_prof_now_us() - t0_q, count, fl, 0);
        bool is64 = (fl & VK_QUERY_RESULT_64_BIT) != 0;
        bool with_avail = (fl & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
        size_t elem = is64 ? 8 : 4;
        size_t st = stride ? (size_t)stride : (with_avail ? elem * 2 : elem);
        uint8_t* dst = reinterpret_cast<uint8_t*>(data);
        for (uint32_t i = 0; i < count; ++i) {
            size_t off = (size_t)i * st;
            uint32_t qidx = firstQuery + i;
            uint64_t v = (qidx < sqp->query_count) ? (uint64_t)sqp->occ_ptr[qidx] : 0ULL;
            if (off + elem <= sz) {
                if (is64) { memcpy(dst + off, &v, 8); }
                else      { uint32_t v32 = (uint32_t)v; memcpy(dst + off, &v32, 4); }
            }
            if (with_avail && off + elem * 2 <= sz) {
                if (is64) { uint64_t av = 1; memcpy(dst + off + 8, &av, 8); }
                else      { uint32_t av = 1; memcpy(dst + off + 4, &av, 4); }
            }
        }
        return VK_SUCCESS;
    }
    if (sqp && sqp->orig_type == VK_QUERY_TYPE_PIPELINE_STATISTICS && sqp->occ_ptr) {
        if (fl & VK_QUERY_RESULT_WAIT_BIT) dev->fn.DeviceWaitIdle(dev->real_dev);
        bool is64 = (fl & VK_QUERY_RESULT_64_BIT) != 0;
        bool with_avail = (fl & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
        uint32_t nvals = (uint32_t)__builtin_popcount(sqp->pstats_flags);
        size_t elem = is64 ? 8 : 4;
        size_t st = stride ? (size_t)stride : (size_t)(nvals + (with_avail ? 1u : 0u)) * elem;
        const uint64_t* src64 = reinterpret_cast<const uint64_t*>(sqp->occ_ptr);
        uint8_t* dst = reinterpret_cast<uint8_t*>(data);
        for (uint32_t i = 0; i < count; ++i) {
            size_t off = (size_t)i * st;
            uint32_t qidx = firstQuery + i;
            uint32_t k = 0;
            uint32_t m = sqp->pstats_flags;
            while (m != 0u) {
                uint32_t b = (uint32_t)__builtin_ctz(m);
                m &= (m - 1u);
                uint64_t v = (qidx < sqp->query_count && b < 16u) ? src64[(size_t)qidx * 16u + b] : 0ULL;
                if (off + (size_t)(k + 1u) * elem <= sz) {
                    if (is64) { memcpy(dst + off + (size_t)k * 8u, &v, 8); }
                    else      { uint32_t v32 = (uint32_t)v; memcpy(dst + off + (size_t)k * 4u, &v32, 4); }
                }
                ++k;
            }
            if (with_avail && off + (size_t)(k + 1u) * elem <= sz) {
                if (is64) { uint64_t av = 1; memcpy(dst + off + (size_t)k * 8u, &av, 8); }
                else      { uint32_t av = 1; memcpy(dst + off + (size_t)k * 4u, &av, 4); }
            }
        }
        return VK_SUCCESS;
    }
    if (sqp && (sqp->orig_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT || sm_is_u64_single_query(sqp->orig_type)) && sqp->occ_ptr) {
        if (fl & VK_QUERY_RESULT_WAIT_BIT) dev->fn.DeviceWaitIdle(dev->real_dev);
        bool is64 = (fl & VK_QUERY_RESULT_64_BIT) != 0;
        bool with_avail = (fl & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
        size_t elem = is64 ? 8 : 4;
        size_t st = stride ? (size_t)stride : (with_avail ? elem * 2 : elem);
        const uint64_t* src64 = reinterpret_cast<const uint64_t*>(sqp->occ_ptr);
        uint32_t stride_u64 = (sqp->orig_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT) ? 4u : 1u;
        uint8_t* dst = reinterpret_cast<uint8_t*>(data);
        for (uint32_t i = 0; i < count; ++i) {
            size_t off = (size_t)i * st;
            uint32_t qidx = firstQuery + i;
            uint64_t v = (qidx < sqp->query_count) ? src64[(size_t)qidx * stride_u64] : 0ULL;
            if (off + elem <= sz) {
                if (is64) { memcpy(dst + off, &v, 8); }
                else      { uint32_t v32 = (uint32_t)v; memcpy(dst + off, &v32, 4); }
            }
            if (with_avail && off + elem * 2 <= sz) {
                if (is64) { uint64_t av = 1; memcpy(dst + off + 8, &av, 8); }
                else      { uint32_t av = 1; memcpy(dst + off + 4, &av, 4); }
            }
        }
        return VK_SUCCESS;
    }
    static std::atomic<uint64_t> g_ts{1000000};
    bool is64 = (fl & VK_QUERY_RESULT_64_BIT) != 0;
    bool with_avail = (fl & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
    size_t elem = is64 ? 8 : 4;
    size_t st = stride ? (size_t)stride : (with_avail ? elem * 2 : elem);
    uint8_t* dst = reinterpret_cast<uint8_t*>(data);
    for (uint32_t i = 0; i < count; ++i) {
        size_t off = (size_t)i * st;
        uint64_t v = (sqp && sqp->orig_type == VK_QUERY_TYPE_TIMESTAMP) ? g_ts.fetch_add(1000) : 0ULL;
        if (off + elem <= sz) {
            if (is64) { memcpy(dst + off, &v, 8); }
            else      { uint32_t val = (uint32_t)v; memcpy(dst + off, &val, 4); }
        }
        if (with_avail && off + elem * 2 <= sz) {
            if (is64) { uint64_t av = 1; memcpy(dst + off + 8, &av, 8); }
            else      { uint32_t av = 1; memcpy(dst + off + 4, &av, 4); }
        }
    }
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_ResetQueryPool(VkDevice d, VkQueryPool qp, uint32_t f, uint32_t c) {
    if (!qp) return;
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sqp = from_h<SmQueryPool>(qp);
    if (sqp->occ_ptr && f < sqp->query_count) {
        uint32_t n = std::min(c, sqp->query_count - f);
        uint32_t words = std::max(1u, sqp->query_stride_u32);
        memset(sqp->occ_ptr + (size_t)f * words, 0, (size_t)n * words * 4u);
    }
    auto fn = (PFN_vkResetQueryPool)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkResetQueryPool");
    if (fn && sqp->real_qp) fn(dev->real_dev, sqp->real_qp, f, c);
}
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateBufferView(VkDevice d, const VkBufferViewCreateInfo* ci, const VkAllocationCallbacks* a, VkBufferView* bv) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (!dev->fn.CreateBufferView) {
        fprintf(stderr, "[SmRast] ERROR: vkCreateBufferView unsupported by backend device!\n");
        if (bv) *bv = VK_NULL_HANDLE;
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    auto* sb = from_h<SmBuffer>(ci->buffer);
    VkBufferViewCreateInfo m = *ci;
    m.buffer = sb->real_buf;
    VkResult r = dev->fn.CreateBufferView(dev->real_dev, &m, a, bv);
    if (r == VK_SUCCESS && bv && *bv != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> lk(dev->mtx);
        VkDeviceSize bve = (ci->range == VK_WHOLE_SIZE) ? UINT64_MAX : (ci->offset + ci->range);
        uint64_t rid = dev->next_res_id.fetch_add(1, std::memory_order_relaxed);
        dev->buf_view_meta[*bv] = {sb, ci->offset, bve, rid, {0u, 0u, 0u}, sm_format_tbuf_kind(ci->format)};
        if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_create_buffer_view(*bv, ci);
        sb->live_bviews.push_back(*bv);
    }
    return r;
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyBufferView(VkDevice d, VkBufferView bv, const VkAllocationCallbacks* a) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (bv != VK_NULL_HANDLE) {
        if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_destroy_obj(SMCL_DESTROY_BVIEW, (uint64_t)(uintptr_t)bv);
        std::lock_guard<std::mutex> lk(dev->mtx);
        auto bit = dev->buf_view_meta.find(bv);
        if (bit != dev->buf_view_meta.end()) {
            SmBuffer* sb = bit->second.buf;
            if (sb && !sb->live_bviews.empty()) {
                auto& v = sb->live_bviews;
                v.erase(std::remove(v.begin(), v.end(), bv), v.end());
            }
            dev->buf_view_meta.erase(bit);
        }
        // v2.0 O(1) invalidation: ZERO O(N) scan of ds_res_bindings (eliminates 6.2ms/frame dxvk-queue GPU blackout!)
        if (dev->rast.has_bindless_tbuf) {
            uint32_t bh = (uint32_t)((((uintptr_t)bv >> 4) * 2654435761u) & 63u);
            if (dev->tbuf_bl_cache[bh].bv == bv) { dev->tbuf_bl_cache[bh].bv = VK_NULL_HANDLE; dev->tbuf_bl_cache[bh].slot = 0u; }
            bool was_reg = false;
            for (int k = 0; k < 3; ++k) {
                if (sm_bl_erase_and_free(dev->rast.bl_tbuf_map[k], bv, dev->rast.bl_tbuf_free[k])) was_reg = true;
            }
            if (was_reg) {
                dev->ds_res_gen.fetch_add(1, std::memory_order_release);
                dev->ds_destroy_gen.fetch_add(1, std::memory_order_release);
            }
        }
    }
    if (dev->fn.DestroyBufferView) {
        dev->fn.DestroyBufferView(dev->real_dev, bv, a);
    } else {
        auto fn = (PFN_vkDestroyBufferView)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkDestroyBufferView");
        if (fn) fn(dev->real_dev, bv, a);
    }
}
VKAPI_ATTR VkDeviceAddress VKAPI_CALL sm_GetBufferDeviceAddress(VkDevice d, const VkBufferDeviceAddressInfo* info) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* sb = from_h<SmBuffer>(info->buffer);
    sb->app_bda_queried.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        bool affects_ib = ((sb->app_usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT) != 0);
        if (sb->bound_mem != VK_NULL_HANDLE && sb->size > 0) {
            const VkDeviceSize s0 = sb->bound_off, e0 = sb->bound_off + sb->size;
            dev->bda_queried_ranges.push_back({sb->bound_mem, s0, e0});
            for (SmBuffer* ib : dev->idx_cache_bufs) {
                if (!ib) continue;
                if (ib == sb || (ib->bound_mem == sb->bound_mem && ib->bound_off < e0 && s0 < ib->bound_off + ib->size)) {
                    ib->app_bda_queried.store(true, std::memory_order_release);
                    affects_ib = true;
                }
            }
        }
        if (affects_ib) dev->idx_cache_any_bda_queried.store(true, std::memory_order_release);
    }
    VkBufferDeviceAddressInfo m = *info;
    m.buffer = sb->real_buf;
    VkDeviceAddress addr = 0;
    if (dev->fn.GetBufferDeviceAddress) addr = dev->fn.GetBufferDeviceAddress(dev->real_dev, &m);
    else {
        auto fn = (PFN_vkGetBufferDeviceAddress)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetBufferDeviceAddress");
        addr = fn ? fn(dev->real_dev, &m) : 0;
    }
    if (addr != 0 && sb->bda_addr == 0) sb->bda_addr = addr;
    if (__builtin_expect(g_sm_dev_fault_en, 0) && addr != 0) sm_fault_bda_track(dev, sb->real_buf, addr, sb->size, "SmBufBDA");
    if (__builtin_expect(g_sm_calllog_enabled, 0)) sm_calllog_on_get_bda(info->buffer, addr);
    return addr;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateDescriptorUpdateTemplate(VkDevice, const VkDescriptorUpdateTemplateCreateInfo* ci, const VkAllocationCallbacks*, VkDescriptorUpdateTemplate* out) {
    auto* t = new SmDescriptorUpdateTemplate();
    if (ci) {
        t->bind_point = ci->pipelineBindPoint;
        if (ci->descriptorUpdateEntryCount > 0 && ci->pDescriptorUpdateEntries) {
            t->entries.assign(ci->pDescriptorUpdateEntries, ci->pDescriptorUpdateEntries + ci->descriptorUpdateEntryCount);
        }
    }
    *out = to_h<VkDescriptorUpdateTemplate>(t);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyDescriptorUpdateTemplate(VkDevice, VkDescriptorUpdateTemplate t, const VkAllocationCallbacks*) {
    if (t) delete from_h<SmDescriptorUpdateTemplate>(t);
}
VKAPI_ATTR void VKAPI_CALL sm_UpdateDescriptorSetWithTemplate(VkDevice d, VkDescriptorSet ds, VkDescriptorUpdateTemplate tmpl, const void* data) {
    if (!tmpl || !data) return;
    auto* t = from_h<SmDescriptorUpdateTemplate>(tmpl);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(data);
    const size_t ne = t->entries.size();
    bool fast_ok = (ne <= 128u);
    for (size_t i = 0; fast_ok && i < ne; ++i) {
        if (t->entries[i].descriptorCount > 1u) fast_ok = false;
    }
    if (fast_ok) {
        VkWriteDescriptorSet writes[128];
        VkDescriptorBufferInfo bufs[128];
        VkDescriptorImageInfo  imgs[128];
        VkBufferView           bvs[128];
        uint32_t nw = 0;
        for (size_t i = 0; i < ne; ++i) {
            const auto& e = t->entries[i];
            if (e.descriptorCount == 0) continue;
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = ds; w.dstBinding = e.dstBinding; w.dstArrayElement = e.dstArrayElement;
            w.descriptorCount = 1u; w.descriptorType = e.descriptorType;
            switch (e.descriptorType) {
                case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
                case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
                case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
                case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
                    bufs[nw] = *reinterpret_cast<const VkDescriptorBufferInfo*>(base + e.offset);
                    w.pBufferInfo = &bufs[nw]; writes[nw++] = w; break;
                case VK_DESCRIPTOR_TYPE_SAMPLER:
                case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
                case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
                case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
                case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
                    imgs[nw] = *reinterpret_cast<const VkDescriptorImageInfo*>(base + e.offset);
                    w.pImageInfo = &imgs[nw]; writes[nw++] = w; break;
                case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
                case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
                    bvs[nw] = *reinterpret_cast<const VkBufferView*>(base + e.offset);
                    w.pTexelBufferView = &bvs[nw]; writes[nw++] = w; break;
                default: break;
            }
        }
        if (nw > 0) sm_UpdateDescriptorSets(d, nw, writes, 0, nullptr);
        return;
    }

    std::vector<VkWriteDescriptorSet> writes;
    std::vector<std::vector<VkDescriptorBufferInfo>> bufs(ne);
    std::vector<std::vector<VkDescriptorImageInfo>>  imgs(ne);
    std::vector<std::vector<VkBufferView>>           bvs(ne);
    writes.reserve(ne);
    for (size_t i = 0; i < ne; ++i) {
        const auto& e = t->entries[i];
        if (e.descriptorCount == 0) continue;
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = ds;
        w.dstBinding = e.dstBinding;
        w.dstArrayElement = e.dstArrayElement;
        w.descriptorCount = e.descriptorCount;
        w.descriptorType = e.descriptorType;
        switch (e.descriptorType) {
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
                bufs[i].resize(e.descriptorCount);
                for (uint32_t k = 0; k < e.descriptorCount; ++k) {
                    const auto* src = reinterpret_cast<const VkDescriptorBufferInfo*>(base + e.offset + k * e.stride);
                    bufs[i][k] = *src;
                }
                w.pBufferInfo = bufs[i].data();
                writes.push_back(w);
                break;
            }
            case VK_DESCRIPTOR_TYPE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
                imgs[i].resize(e.descriptorCount);
                for (uint32_t k = 0; k < e.descriptorCount; ++k) {
                    const auto* src = reinterpret_cast<const VkDescriptorImageInfo*>(base + e.offset + k * e.stride);
                    imgs[i][k] = *src;
                }
                w.pImageInfo = imgs[i].data();
                writes.push_back(w);
                break;
            }
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
                bvs[i].resize(e.descriptorCount);
                for (uint32_t k = 0; k < e.descriptorCount; ++k) {
                    const auto* src = reinterpret_cast<const VkBufferView*>(base + e.offset + k * e.stride);
                    bvs[i][k] = *src;
                }
                w.pTexelBufferView = bvs[i].data();
                writes.push_back(w);
                break;
            }
            default: break;
        }
    }
    if (!writes.empty()) sm_UpdateDescriptorSets(d, (uint32_t)writes.size(), writes.data(), 0, nullptr);
}
static VkPipelineStageFlagBits sanitize_ts_stage(VkPipelineStageFlagBits s) {
    if (s == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT) return VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    if (s == VK_PIPELINE_STAGE_TRANSFER_BIT) return VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (s == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) return VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    return VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
}
static VkPipelineStageFlags2 sanitize_ts_stage2(VkPipelineStageFlags2 s) {
    if (s == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT || s == VK_PIPELINE_STAGE_2_NONE) return VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    if (s & (VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT))
        return VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    if (s & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) return VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    return VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
}
void sm_emit_qadd(SmCommandBuffer* scb, uint64_t bda, uint32_t base_slot, uint32_t mask, const uint32_t vals[16]) {
    if (!scb || !scb->dev || bda == 0ULL || mask == 0u) return;
    auto* dev = scb->dev;
    if (!dev->rast.qadd_pipe || !dev->rast.qadd_pl) return;
    struct { uint64_t bda; uint32_t base_slot; uint32_t mask; uint32_t vals[16]; } pc{};
    pc.bda = bda;
    pc.base_slot = base_slot;
    pc.mask = mask;
    memcpy(pc.vals, vals, sizeof(pc.vals));
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.qadd_pipe);
    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.qadd_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    dev->fn.CmdDispatch(scb->real_cb, 1, 1, 1);
    scb->comp_state_dirty = true;
    sm_cb_mark_comp(scb);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdResetQueryPool(VkCommandBuffer cb, VkQueryPool qp, uint32_t firstQuery, uint32_t queryCount) {
    if (!qp || queryCount == 0) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb->is_secondary && !scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    auto* sqp = from_h<SmQueryPool>(qp);
    if (sqp->occ_buf && firstQuery < sqp->query_count &&
        (sqp->orig_type == VK_QUERY_TYPE_OCCLUSION ||
         sqp->orig_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT ||
         sqp->orig_type == VK_QUERY_TYPE_PIPELINE_STATISTICS ||
         sqp->orig_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT ||
         sm_is_u64_single_query(sqp->orig_type))) {
        sm_flush_draw_batch(scb);
        uint32_t n = std::min(queryCount, sqp->query_count - firstQuery);
        VkDeviceSize bpe = (VkDeviceSize)std::max(1u, sqp->query_stride_u32) * 4u;
        scb->dev->fn.CmdFillBuffer(scb->real_cb, sqp->occ_buf, (VkDeviceSize)firstQuery * bpe, (VkDeviceSize)n * bpe, 0u);
        sm_cb_mark_xfer(scb);
        emit_compute_barrier(scb);
    }
    if (!sqp->real_qp) return;
    auto fn = (PFN_vkCmdResetQueryPool)scb->dev->pd->inst->fn.GetDeviceProcAddr(scb->dev->real_dev, "vkCmdResetQueryPool");
    if (fn) fn(scb->real_cb, sqp->real_qp, firstQuery, queryCount);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBeginQuery(VkCommandBuffer cb, VkQueryPool qp, uint32_t query, VkQueryControlFlags flags) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BEGIN_Q; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = query; c.u[1] = flags;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (!scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    if (!qp) return;
    auto* sqp = from_h<SmQueryPool>(qp);
    if (sqp->orig_type == VK_QUERY_TYPE_OCCLUSION && sqp->occ_buf && query < sqp->query_count) {
        if (scb->batch.active || !scb->rp_buckets.empty() || !scb->blend_mats.empty() || scb->light_batch.active || !scb->mesh_wave.empty() ||
            scb->rp_buckets_deferred || (scb->occ_batch.active && scb->occ_batch.occ_qp != sqp)) {
            sm_flush_draw_batch(scb);
        }
        scb->active_occ_qp = sqp;
        scb->active_occ_idx = query;
    } else if (sqp->orig_type == VK_QUERY_TYPE_PIPELINE_STATISTICS && sqp->occ_buf && query < sqp->query_count) {
        sm_flush_draw_batch(scb);
        scb->active_pstats_qp = sqp;
        scb->active_pstats_idx = query;
    } else if (sqp->orig_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT && sqp->occ_buf && query < sqp->query_count) {
        sm_flush_draw_batch(scb);
        scb->active_pgen_qp = sqp;
        scb->active_pgen_idx = query;
        scb->active_pgen_stream = 0u;
    } else if (sqp->orig_type == VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT && sqp->occ_buf && query < sqp->query_count) {
        sm_flush_draw_batch(scb);
        scb->active_mesh_pgen_qp = sqp;
        scb->active_mesh_pgen_idx = query;
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdEndQuery(VkCommandBuffer cb, VkQueryPool qp, uint32_t query) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::END_Q; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = query;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (!scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    if (!qp) return;
    auto* sqp = from_h<SmQueryPool>(qp);
    if (scb->active_occ_qp == sqp) {
        if (!scb->occ_batch.active) sm_flush_draw_batch(scb);
        scb->active_occ_qp = nullptr;
        scb->active_occ_idx = 0;
    } else if (scb->active_pstats_qp == sqp) {
        sm_flush_draw_batch(scb);
        scb->active_pstats_qp = nullptr;
        scb->active_pstats_idx = 0;
    } else if (scb->active_pgen_qp == sqp) {
        sm_flush_draw_batch(scb);
        scb->active_pgen_qp = nullptr;
        scb->active_pgen_idx = 0;
        scb->active_pgen_stream = 0;
    } else if (scb->active_mesh_pgen_qp == sqp) {
        sm_flush_draw_batch(scb);
        scb->active_mesh_pgen_qp = nullptr;
        scb->active_mesh_pgen_idx = 0;
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdWriteTimestamp(VkCommandBuffer cb, VkPipelineStageFlagBits stage, VkQueryPool qp, uint32_t query) {
    if (!qp) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb->is_secondary && !scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    static const bool kStrictTsFlush = false;
    if (kStrictTsFlush) {
        if (scb->rp_buckets_deferred) sm_flush_draw_batch(scb);
        if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 0u);
    }
    auto* sqp = from_h<SmQueryPool>(qp);
    if (!sqp->real_qp) return;
    auto fn = scb->dev->fn.CmdWriteTimestamp;
    if (fn) fn(scb->real_cb, sanitize_ts_stage(stage), sqp->real_qp, query);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdWriteTimestamp2(VkCommandBuffer cb, VkPipelineStageFlags2 stage, VkQueryPool qp, uint32_t query) {
    if (!qp) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb->is_secondary && !scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    static const bool kStrictTsFlush2 = false;
    if (kStrictTsFlush2) {
        if (scb->rp_buckets_deferred) sm_flush_draw_batch(scb);
        if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 0u);
    }
    auto* sqp = from_h<SmQueryPool>(qp);
    if (!sqp->real_qp) return;
    auto fn2 = scb->dev->fn.CmdWriteTimestamp2;
    if (fn2) {
        fn2(scb->real_cb, sanitize_ts_stage2(stage), sqp->real_qp, query);
    } else {
        auto fn = scb->dev->fn.CmdWriteTimestamp;
        if (fn) fn(scb->real_cb, sanitize_ts_stage((VkPipelineStageFlagBits)(stage & 0xFFFFFFFFu)), sqp->real_qp, query);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyQueryPoolResults(
        VkCommandBuffer cb, VkQueryPool qp, uint32_t firstQuery, uint32_t queryCount,
        VkBuffer dstBuffer, VkDeviceSize dstOffset, VkDeviceSize stride, VkQueryResultFlags flags) {
    if (!qp || !dstBuffer || queryCount == 0) return;
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb->is_secondary && !scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    if (scb->rp_buckets_deferred) sm_flush_draw_batch(scb);
    sm_flush_deferred_bar_for_xfer(scb);
    auto* sqp = from_h<SmQueryPool>(qp);
    auto* dst = from_h<SmBuffer>(dstBuffer);
    if (!dst || !dst->real_buf) return;
    sm_wave_flush_if_buf_write(scb, dst->real_buf);
    sm_bump_idx_cache_gen(scb->dev, dst);
    if (sqp->orig_type == VK_QUERY_TYPE_TIMESTAMP && sqp->real_qp) {
        auto fn = (PFN_vkCmdCopyQueryPoolResults)scb->dev->pd->inst->fn.GetDeviceProcAddr(scb->dev->real_dev, "vkCmdCopyQueryPoolResults");
        if (fn) {
            fn(scb->real_cb, sqp->real_qp, firstQuery, queryCount, dst->real_buf, dstOffset, stride, flags);
            return;
        }
    }
    bool is64 = (flags & VK_QUERY_RESULT_64_BIT) != 0;
    bool with_avail = (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
    VkDeviceSize elem = is64 ? 8 : 4;
    VkDeviceSize st = stride ? stride : (with_avail ? elem * 2 : elem);
    if (sqp->orig_type == VK_QUERY_TYPE_OCCLUSION && sqp->occ_buf && firstQuery < sqp->query_count) {
        sm_flush_draw_batch(scb);
        emit_compute_barrier(scb);
        uint32_t n = std::min(queryCount, sqp->query_count - firstQuery);
        if (!is64 && !with_avail && st == 4u) {
            VkBufferCopy bc{(VkDeviceSize)firstQuery * 4u, dstOffset, (VkDeviceSize)n * 4u};
            scb->dev->fn.CmdCopyBuffer(scb->real_cb, sqp->occ_buf, dst->real_buf, 1, &bc);
            sm_cb_mark_xfer(scb);
        } else {
            VkDeviceSize total = (VkDeviceSize)n * st;
            if ((dstOffset % 4) == 0 && total >= 4) {
                scb->dev->fn.CmdFillBuffer(scb->real_cb, dst->real_buf, dstOffset, (total + 3) & ~3ULL, 0u);
                sm_cb_mark_xfer(scb);
            }
            emit_compute_barrier(scb);
            std::vector<VkBufferCopy> bcs(n);
            for (uint32_t i = 0; i < n; ++i)
                bcs[i] = {(VkDeviceSize)(firstQuery + i) * 4u, dstOffset + (VkDeviceSize)i * st, 4u};
            scb->dev->fn.CmdCopyBuffer(scb->real_cb, sqp->occ_buf, dst->real_buf, n, bcs.data());
            if (with_avail) {
                uint64_t one64 = 1ULL; uint32_t one32 = 1u;
                for (uint32_t i = 0; i < n; ++i)
                    scb->dev->fn.CmdUpdateBuffer(scb->real_cb, dst->real_buf, dstOffset + (VkDeviceSize)i * st + elem, elem, is64 ? (const void*)&one64 : (const void*)&one32);
            }
            sm_cb_mark_xfer(scb);
        }
        emit_compute_barrier(scb);
        return;
    }
    if ((sqp->orig_type == VK_QUERY_TYPE_PIPELINE_STATISTICS || sqp->orig_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT ||
         sm_is_u64_single_query(sqp->orig_type)) &&
        sqp->occ_bda != 0ULL && dst->bda_addr != 0ULL && scb->dev->rast.qadd_pipe && firstQuery < sqp->query_count) {
        sm_flush_draw_batch(scb);
        emit_compute_barrier(scb);
        uint32_t n = std::min(queryCount, sqp->query_count - firstQuery);
        bool is_ps = (sqp->orig_type == VK_QUERY_TYPE_PIPELINE_STATISTICS);
        uint32_t stat_mask = is_ps ? sqp->pstats_flags : 1u;
        uint32_t nvals = (uint32_t)__builtin_popcount(stat_mask);
        VkDeviceSize q_st = stride ? stride : (VkDeviceSize)(nvals + (with_avail ? 1u : 0u)) * elem;
        uint64_t dst_va = dst->bda_addr + dstOffset;
        struct { uint64_t bda; uint32_t base_slot; uint32_t mask; uint32_t vals[16]; } qpc{};
        qpc.bda = sqp->occ_bda;
        qpc.base_slot = 0u;
        qpc.mask = 0x80000000u; // COPY mode
        qpc.vals[0] = (uint32_t)(dst_va & 0xFFFFFFFFULL);
        qpc.vals[1] = (uint32_t)(dst_va >> 32);
        qpc.vals[2] = firstQuery;
        qpc.vals[3] = n;
        qpc.vals[4] = is_ps ? 16u : ((sqp->orig_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT) ? 4u : 1u);
        qpc.vals[5] = (uint32_t)q_st;
        qpc.vals[6] = stat_mask;
        qpc.vals[7] = (is64 ? 1u : 0u) | (with_avail ? 2u : 0u);
        scb->dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, scb->dev->rast.qadd_pipe);
        scb->dev->fn.CmdPushConstants(scb->real_cb, scb->dev->rast.qadd_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(qpc), &qpc);
        scb->dev->fn.CmdDispatch(scb->real_cb, n, 1, 1);
        scb->comp_state_dirty = true;
        sm_cb_mark_comp(scb);
        emit_compute_barrier(scb);
        return;
    }
    VkDeviceSize total = (VkDeviceSize)queryCount * st;
    if (total > 0 && total <= 65536 && (dstOffset % 4) == 0 && (total % 4) == 0) {
        std::vector<uint8_t> tmp((size_t)total, 0);
        for (uint32_t i = 0; i < queryCount; ++i) {
            size_t off = (size_t)i * (size_t)st;
            if (with_avail && off + elem * 2 <= tmp.size()) {
                if (is64) { uint64_t av = 1; memcpy(tmp.data() + off + 8, &av, 8); }
                else      { uint32_t av = 1; memcpy(tmp.data() + off + 4, &av, 4); }
            }
        }
        scb->dev->fn.CmdUpdateBuffer(scb->real_cb, dst->real_buf, dstOffset, total, tmp.data());
        sm_cb_mark_xfer(scb);
    } else if (total >= 4 && (dstOffset % 4) == 0) {
        scb->dev->fn.CmdFillBuffer(scb->real_cb, dst->real_buf, dstOffset, (total + 3) & ~3ULL, 0u);
        sm_cb_mark_xfer(scb);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyBuffer2(VkCommandBuffer cb, const VkCopyBufferInfo2* ci) {
    std::vector<VkBufferCopy> r(ci->regionCount);
    for (uint32_t i = 0; i < ci->regionCount; ++i) r[i] = {ci->pRegions[i].srcOffset, ci->pRegions[i].dstOffset, ci->pRegions[i].size};
    sm_CmdCopyBuffer(cb, ci->srcBuffer, ci->dstBuffer, ci->regionCount, r.data());
}
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyImage2(VkCommandBuffer cb, const VkCopyImageInfo2* ci) {
    std::vector<VkImageCopy> r(ci->regionCount);
    for (uint32_t i = 0; i < ci->regionCount; ++i)
        r[i] = {ci->pRegions[i].srcSubresource, ci->pRegions[i].srcOffset, ci->pRegions[i].dstSubresource, ci->pRegions[i].dstOffset, ci->pRegions[i].extent};
    sm_CmdCopyImage(cb, ci->srcImage, ci->srcImageLayout, ci->dstImage, ci->dstImageLayout, ci->regionCount, r.data());
}
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyBufferToImage2(VkCommandBuffer cb, const VkCopyBufferToImageInfo2* ci) {
    std::vector<VkBufferImageCopy> r(ci->regionCount);
    for (uint32_t i = 0; i < ci->regionCount; ++i)
        r[i] = {ci->pRegions[i].bufferOffset, ci->pRegions[i].bufferRowLength, ci->pRegions[i].bufferImageHeight,
                ci->pRegions[i].imageSubresource, ci->pRegions[i].imageOffset, ci->pRegions[i].imageExtent};
    sm_CmdCopyBufferToImage(cb, ci->srcBuffer, ci->dstImage, ci->dstImageLayout, ci->regionCount, r.data());
}
VKAPI_ATTR void VKAPI_CALL sm_CmdCopyImageToBuffer2(VkCommandBuffer cb, const VkCopyImageToBufferInfo2* ci) {
    std::vector<VkBufferImageCopy> r(ci->regionCount);
    for (uint32_t i = 0; i < ci->regionCount; ++i)
        r[i] = {ci->pRegions[i].bufferOffset, ci->pRegions[i].bufferRowLength, ci->pRegions[i].bufferImageHeight,
                ci->pRegions[i].imageSubresource, ci->pRegions[i].imageOffset, ci->pRegions[i].imageExtent};
    sm_CmdCopyImageToBuffer(cb, ci->srcImage, ci->srcImageLayout, ci->dstBuffer, ci->regionCount, r.data());
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBlitImage2(VkCommandBuffer cb, const VkBlitImageInfo2* ci) {
    std::vector<VkImageBlit> r(ci->regionCount);
    for (uint32_t i = 0; i < ci->regionCount; ++i) {
        r[i].srcSubresource = ci->pRegions[i].srcSubresource;
        r[i].srcOffsets[0] = ci->pRegions[i].srcOffsets[0]; r[i].srcOffsets[1] = ci->pRegions[i].srcOffsets[1];
        r[i].dstSubresource = ci->pRegions[i].dstSubresource;
        r[i].dstOffsets[0] = ci->pRegions[i].dstOffsets[0]; r[i].dstOffsets[1] = ci->pRegions[i].dstOffsets[1];
    }
    sm_CmdBlitImage(cb, ci->srcImage, ci->srcImageLayout, ci->dstImage, ci->dstImageLayout, ci->regionCount, r.data(), ci->filter);
}
void sm_resolve_msaa4_buf(SmCommandBuffer* scb, SmImage* si, SmImage* di,
                                 uint32_t smip, uint32_t dmip,
                                 int32_t sx0, int32_t sy0, int32_t sx1, int32_t sy1,
                                 int32_t dx0, int32_t dy0, int32_t dx1, int32_t dy1) {
    auto* dev = scb->dev;
    if (!si || !di || !si->attach_buf || !di->attach_buf) return;
    int dw = std::abs(dx1 - dx0), dh = std::abs(dy1 - dy0);
    if (dw <= 0 || dh <= 0) return;
    uint32_t sw_mip = std::max(1u, si->extent.width >> smip);
    uint32_t sh_mip = std::max(1u, si->extent.height >> smip);
    uint32_t dw_mip = std::max(1u, di->extent.width >> dmip);
    uint32_t dh_mip = std::max(1u, di->extent.height >> dmip);
    uint32_t si_st = (si->linear_aliased && smip == 0u) ? si->row_stride_px : sw_mip;
    uint32_t di_st = (di->linear_aliased && dmip == 0u) ? di->row_stride_px : dw_mip;
    uint32_t src_fc = si->is_depth ? 6u : sm_format_code(si->format);
    uint32_t dst_fc = di->is_depth ? 6u : sm_format_code(di->format);
    uint32_t bslot = 0;
    {
        std::lock_guard<std::mutex> lk(dev->mtx);
        bslot = dev->rast.blit_cursor % SmRasterEngine::MAX_AUX_SLOTS;
        dev->rast.blit_cursor++;
        VkDescriptorBufferInfo bi[2] = { {si->attach_buf, 0, VK_WHOLE_SIZE}, {di->attach_buf, 0, VK_WHOLE_SIZE} };
        VkWriteDescriptorSet ws[2] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.blit_ds[bslot], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[0]},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dev->rast.blit_ds[bslot], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bi[1]},
        };
        dev->fn.UpdateDescriptorSets(dev->real_dev, 2, ws, 0, nullptr);
    }
    auto is_int_fmt = [](VkFormat f) noexcept {
        switch (f) {
            case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT:
            case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
            case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT:
            case VK_FORMAT_B8G8R8A8_UINT: case VK_FORMAT_B8G8R8A8_SINT:
            case VK_FORMAT_A2B10G10R10_UINT_PACK32: case VK_FORMAT_A2R10G10B10_UINT_PACK32:
            case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT:
            case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT:
            case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_SINT:
            case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT:
            case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT:
            case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT:
                return true;
            default: return false;
        }
    };
    const bool int_resolve = is_int_fmt(si->format) || is_int_fmt(di->format);
    uint32_t resolve_filter = int_resolve ? 5u : ((si->samples == VK_SAMPLE_COUNT_2_BIT) ? 4u : 1u);
    if (int_resolve) {
        src_fc = sm_format_bpp(si->format);
        dst_fc = sm_format_bpp(di->format);
    }
    struct {
        uint32_t sw, sh, dw, dh;
        int32_t sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1;
        uint32_t sfc, dfc, lin, pad;
        uint32_t sstride, dstride;
    } pc = { sw_mip, sh_mip, dw_mip, dh_mip, sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1,
             src_fc, dst_fc, resolve_filter, 0u, si_st, di_st };
    emit_compute_barrier(scb);
    dev->fn.CmdBindPipeline(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.blit_pipe);
    dev->fn.CmdBindDescriptorSets(scb->real_cb, VK_PIPELINE_BIND_POINT_COMPUTE, dev->rast.blit_pl, 0, 1, &dev->rast.blit_ds[bslot], 0, nullptr);
    dev->fn.CmdPushConstants(scb->real_cb, dev->rast.blit_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    dev->fn.CmdDispatch(scb->real_cb, ((uint32_t)dw + 15u) / 16u, ((uint32_t)dh + 15u) / 16u, 1u);
    sm_cb_mark_comp(scb);
    scb->comp_state_dirty = true;
    emit_compute_barrier(scb);
}

VKAPI_ATTR void VKAPI_CALL sm_CmdResolveImage(VkCommandBuffer cb, VkImage s, VkImageLayout sl, VkImage d, VkImageLayout dl, uint32_t n, const VkImageResolve* r) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        if (n > 0 && r) {
            SmSecCmd c{}; c.type = SmSecCmd::RESOLVE_IMG;
            c.h[0] = (uint64_t)(uintptr_t)s; c.h[1] = (uint64_t)(uintptr_t)d;
            c.u[0] = (uint32_t)sl; c.u[1] = (uint32_t)dl; c.u[2] = n;
            c.blob.resize(n * sizeof(VkImageResolve));
            memcpy(c.blob.data(), r, n * sizeof(VkImageResolve));
            scb->sec_cmds.push_back(std::move(c));
        }
        return;
    }
    if (!scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    sm_flush_draw_batch(scb);
    sm_flush_deferred_bar_for_xfer(scb);
    auto* si = from_h<SmImage>(s);
    auto* di = from_h<SmImage>(d);
    if (!si || !di) return;
    sm_wave_flush_if_img(scb, si);
    sm_wave_flush_if_img(scb, di);
    if (si->msaa_scale == 2u && di->msaa_scale == 1u && n > 0 && r) {
        sm_flush_pending_syncs(scb);
        sm_cancel_pending_sync(scb, di, true, false);
        sm_ensure_image_attach_buf(scb->dev, si);
        sm_ensure_image_attach_buf(scb->dev, di);
        if (si->attach_buf && di->attach_buf) {
            for (uint32_t ri = 0; ri < n; ++ri) {
                uint32_t smip = r[ri].srcSubresource.mipLevel;
                uint32_t dmip = r[ri].dstSubresource.mipLevel;
                uint32_t slay = r[ri].srcSubresource.baseArrayLayer;
                uint32_t dlay = r[ri].dstSubresource.baseArrayLayer;
                if (!si->is_swapchain && !si->linear_aliased && si->real_img && !si->attach_dirty) {
                    sm_sync_image_to_attach(scb, si, sl, smip, slay);
                }
                int32_t sx0 = r[ri].srcOffset.x * 2, sy0 = r[ri].srcOffset.y * 2;
                int32_t sx1 = sx0 + (int32_t)r[ri].extent.width * 2, sy1 = sy0 + (int32_t)r[ri].extent.height * 2;
                int32_t dx0 = r[ri].dstOffset.x, dy0 = r[ri].dstOffset.y;
                int32_t dx1 = dx0 + (int32_t)r[ri].extent.width, dy1 = dy0 + (int32_t)r[ri].extent.height;
                sm_resolve_msaa4_buf(scb, si, di, smip, dmip, sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1);
                di->attach_dirty = true;
                di->attach_mip = (int32_t)dmip;
                di->attach_layer = (int32_t)dlay;
                di->real_img_dirty_external = false;
                sm_sync_attach_to_image(scb, di, dl, dmip, dlay);
            }
            return;
        }
    }
    if (si->attach_buf) {
        sm_ensure_image_attach_buf(scb->dev, di);
        uint32_t si_st = si->linear_aliased ? si->row_stride_px : si->extent.width;
        uint32_t di_st = di->linear_aliased ? di->row_stride_px : di->extent.width;
        uint32_t bpp = si->is_depth ? 4u : sm_format_bpp(si->format);
        VkDeviceSize sz = si->linear_aliased ? (si->row_pitch_bytes * si->extent.height)
                                             : ((VkDeviceSize)std::min(si->extent.width, di->extent.width) * std::min(si->extent.height, di->extent.height) * bpp);
        if (sz > 0 && si_st == di_st && si->format == di->format && si->extent.width == di->extent.width && si->extent.height == di->extent.height) {
            emit_compute_barrier(scb);
            VkBufferCopy bc{0, 0, sz};
            scb->dev->fn.CmdCopyBuffer(scb->real_cb, si->attach_buf, di->attach_buf, 1, &bc);
            sm_cb_mark_xfer(scb);
            sm_sync_attach_to_image(scb, di, dl);
            return;
        }
    }
    if (si->real_img && di->real_img && n > 0 && r) {
        sm_ensure_always_general_inited(scb, si);
        sm_ensure_always_general_inited(scb, di);
        VkImageCopy ic{r[0].srcSubresource, r[0].srcOffset, r[0].dstSubresource, r[0].dstOffset, r[0].extent};
        scb->dev->fn.CmdCopyImage(scb->real_cb, si->real_img, sm_img_always_general(si) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(sl),
                                  di->real_img, sm_img_always_general(di) ? VK_IMAGE_LAYOUT_GENERAL : sanitize_layout(dl), 1, &ic);
        sm_cb_mark_xfer(scb);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdResolveImage2(VkCommandBuffer cb, const VkResolveImageInfo2* ci) {
    if (!ci || ci->regionCount == 0) return;
    std::vector<VkImageResolve> r(ci->regionCount);
    for (uint32_t i = 0; i < ci->regionCount; ++i)
        r[i] = {ci->pRegions[i].srcSubresource, ci->pRegions[i].srcOffset, ci->pRegions[i].dstSubresource, ci->pRegions[i].dstOffset, ci->pRegions[i].extent};
    sm_CmdResolveImage(cb, ci->srcImage, ci->srcImageLayout, ci->dstImage, ci->dstImageLayout, ci->regionCount, r.data());
}
VKAPI_ATTR void VKAPI_CALL sm_CmdClearAttachments(VkCommandBuffer cb, uint32_t attachmentCount, const VkClearAttachment* pAttachments, uint32_t rectCount, const VkClearRect* pRects) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!pAttachments || attachmentCount == 0 || !pRects || rectCount == 0) return;
    if (scb->is_secondary) {
        SmSecCmd c{};
        c.type = SmSecCmd::CLEAR_ATT;
        c.u[0] = attachmentCount;
        c.u[1] = rectCount;
        size_t a_bytes = attachmentCount * sizeof(VkClearAttachment);
        size_t r_bytes = rectCount * sizeof(VkClearRect);
        c.blob.resize(a_bytes + r_bytes);
        memcpy(c.blob.data(), pAttachments, a_bytes);
        memcpy(c.blob.data() + a_bytes, pRects, r_bytes);
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    sm_flush_layered_stack(scb);
    sm_flush_draw_batch(scb);
    if (scb->in_dyn_rendering) {
        sm_flush_deferred_i2a(scb);
        for (uint32_t i = 0; i < scb->dyn_col_count && i < SM_MAX_MRT; ++i)
            scb->col_attach_authoritative[i] = true;
    }
    SmImage* col_imgs[SM_MAX_MRT] = {nullptr};
    SmImage* dep_img = nullptr;
    uint32_t W = 0, H = 0;
    if (scb->in_dyn_rendering) {
        for (uint32_t i = 0; i < scb->dyn_col_count && i < SM_MAX_MRT; ++i) col_imgs[i] = scb->dyn_col_imgs[i];
        dep_img = scb->dyn_dep_img; W = scb->dyn_w; H = scb->dyn_h;
    } else if (scb->cur_rp && scb->cur_fb) {
        W = scb->cur_fb->width; H = scb->cur_fb->height;
        const SmSubpassDesc* spd = (scb->cur_subpass < scb->cur_rp->subpasses.size()) ? &scb->cur_rp->subpasses[scb->cur_subpass] : nullptr;
        uint32_t nc = spd ? spd->color_attach_count : scb->cur_rp->color_attach_count;
        for (uint32_t i = 0; i < nc && i < SM_MAX_MRT; ++i) {
            int idx = spd ? spd->color_attach_idxs[i] : scb->cur_rp->color_attach_idxs[i];
            if (idx >= 0 && idx < (int)scb->cur_fb->attachments.size()) col_imgs[i] = scb->cur_fb->attachments[idx]->image;
        }
        int didx = spd ? spd->depth_attach_idx : scb->cur_rp->depth_attach_idx;
        if (didx >= 0 && didx < (int)scb->cur_fb->attachments.size())
            dep_img = scb->cur_fb->attachments[didx]->image;
    } else return;
    if (W == 0 || H == 0) return;

    uint32_t clear_mask = 0;
    uint32_t clear_words[SM_MAX_MRT][4] = {{0}};
    float clear_depth = 1.0f;
    uint32_t clear_stencil = 0u;
    for (uint32_t i = 0; i < attachmentCount; ++i) {
        const auto& a = pAttachments[i];
        if ((a.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) && a.colorAttachment < SM_MAX_MRT && col_imgs[a.colorAttachment]) {
            clear_mask |= (1u << a.colorAttachment);
            pack_clear_words(a.clearValue.color, col_imgs[a.colorAttachment]->format, clear_words[a.colorAttachment]);
        }
        if ((a.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) && dep_img) {
            clear_mask |= 256u;
            clear_depth = a.clearValue.depthStencil.depth;
        }
        if ((a.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) && dep_img && dep_img->has_stencil) {
            clear_mask |= 1024u;
            clear_stencil = a.clearValue.depthStencil.stencil & 0xFFu;
        }
    }
    if (!clear_mask) return;
    if (rectCount == 0 || !pRects) {
        sm_begin_pass_clear_mrt(scb, col_imgs, dep_img, W, H, clear_mask, clear_words, clear_depth, clear_stencil, nullptr);
        return;
    }
    uint32_t pass_msaa = (dep_img && dep_img->msaa_scale > 1u) ? dep_img->msaa_scale : 1u;
    for (uint32_t c = 0; pass_msaa == 1u && c < SM_MAX_MRT; ++c)
        if (col_imgs[c] && col_imgs[c]->msaa_scale > 1u) pass_msaa = col_imgs[c]->msaa_scale;
    for (uint32_t r = 0; r < rectCount; ++r) {
        int32_t x0 = std::max(0, pRects[r].rect.offset.x * (int32_t)pass_msaa);
        int32_t y0 = std::max(0, pRects[r].rect.offset.y * (int32_t)pass_msaa);
        int32_t x1 = std::min((int32_t)W, (int32_t)std::min<int64_t>((int64_t)W, ((int64_t)pRects[r].rect.offset.x + (int64_t)pRects[r].rect.extent.width) * (int64_t)pass_msaa));
        int32_t y1 = std::min((int32_t)H, (int32_t)std::min<int64_t>((int64_t)H, ((int64_t)pRects[r].rect.offset.y + (int64_t)pRects[r].rect.extent.height) * (int64_t)pass_msaa));
        if (x1 <= x0 || y1 <= y0) continue;
        uint32_t crect[4] = {(uint32_t)x0, (uint32_t)y0, (uint32_t)x1, (uint32_t)y1};
        bool full = (x0 == 0 && y0 == 0 && x1 == (int32_t)W && y1 == (int32_t)H);
        sm_begin_pass_clear_mrt(scb, col_imgs, dep_img, W, H, clear_mask, clear_words, clear_depth, clear_stencil, full ? nullptr : crect);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndirectCount(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off, VkBuffer countBuf, VkDeviceSize countOff, uint32_t maxDrawCount, uint32_t stride) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::DRAW_IND_CNT;
        c.h[0] = (uint64_t)(uintptr_t)buf; c.off[0] = off;
        c.h[1] = (uint64_t)(uintptr_t)countBuf; c.off[1] = countOff;
        c.u[0] = maxDrawCount; c.u[1] = stride;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    auto* sb = from_h<SmBuffer>(buf);
    auto* ctb = from_h<SmBuffer>(countBuf);
    uint32_t st = stride ? stride : sizeof(VkDrawIndirectCommand);
    uint32_t n = std::min(maxDrawCount, 65536u);
    sm_execute_mdi_fast(scb, sb, off, ctb, countOff, n, st, false);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdDrawIndexedIndirectCount(VkCommandBuffer cb, VkBuffer buf, VkDeviceSize off, VkBuffer countBuf, VkDeviceSize countOff, uint32_t maxDrawCount, uint32_t stride) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::DRAW_IDX_IND_CNT;
        c.h[0] = (uint64_t)(uintptr_t)buf; c.off[0] = off;
        c.h[1] = (uint64_t)(uintptr_t)countBuf; c.off[1] = countOff;
        c.u[0] = maxDrawCount; c.u[1] = stride;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    auto* sb = from_h<SmBuffer>(buf);
    auto* ctb = from_h<SmBuffer>(countBuf);
    uint32_t st = stride ? stride : sizeof(VkDrawIndexedIndirectCommand);
    uint32_t n = std::min(maxDrawCount, 65536u);
    sm_execute_mdi_fast(scb, sb, off, ctb, countOff, n, st, true);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetEvent(VkCommandBuffer cb, VkEvent ev, VkPipelineStageFlags stage) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb->is_secondary && !scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    sm_flush_draw_batch(scb);
    if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 0u);
    sm_flush_pending_syncs(scb);
    if (scb->has_gfx_rp) emit_compute_barrier(scb);
    auto* dev = scb->dev;
    auto fn = (PFN_vkCmdSetEvent)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkCmdSetEvent");
    if (fn) fn(scb->real_cb, ev, sanitize_stage_mask(stage));
}
VKAPI_ATTR void VKAPI_CALL sm_CmdResetEvent(VkCommandBuffer cb, VkEvent ev, VkPipelineStageFlags stage) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb->is_secondary && !scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    if (scb->rp_buckets_deferred) sm_flush_draw_batch(scb);
    if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 0u);
    auto* dev = scb->dev;
    auto fn = (PFN_vkCmdResetEvent)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkCmdResetEvent");
    if (fn) fn(scb->real_cb, ev, sanitize_stage_mask(stage));
}
VKAPI_ATTR void VKAPI_CALL sm_CmdWaitEvents(
        VkCommandBuffer cb, uint32_t, const VkEvent*, VkPipelineStageFlags srcS, VkPipelineStageFlags dstS,
        uint32_t mbc, const VkMemoryBarrier* mbs, uint32_t bbc, const VkBufferMemoryBarrier* bbs,
        uint32_t ibc, const VkImageMemoryBarrier* ibs) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb->is_secondary && !scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    sm_flush_draw_batch(scb);
    if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 0u);
    if (mbc > 0 || bbc > 0 || ibc > 0) {
        sm_CmdPipelineBarrier(cb, srcS, dstS, 0, mbc, mbs, bbc, bbs, ibc, ibs);
    } else {
        sm_flush_pending_syncs(scb);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
        scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdSetEvent2(VkCommandBuffer cb, VkEvent ev, const VkDependencyInfo* di) {
    if (di) sm_CmdPipelineBarrier2(cb, di);
    sm_CmdSetEvent(cb, ev, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdResetEvent2(VkCommandBuffer cb, VkEvent ev, VkPipelineStageFlags2) {
    sm_CmdResetEvent(cb, ev, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT);
}
VKAPI_ATTR void VKAPI_CALL sm_CmdWaitEvents2(VkCommandBuffer cb, uint32_t eventCount, const VkEvent*, const VkDependencyInfo* pDependencyInfos) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!scb->is_secondary && !scb->pending_bda_copies.empty()) sm_flush_pending_bda_copies(scb);
    sm_flush_draw_batch(scb);
    if (!scb->wave_rt_jobs.empty()) sm_wave_flush_all(scb, 0u);
    if (pDependencyInfos && eventCount > 0) {
        for (uint32_t i = 0; i < eventCount; ++i)
            sm_CmdPipelineBarrier2(cb, &pDependencyInfos[i]);
    } else {
        sm_flush_pending_syncs(scb);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
        scb->dev->fn.CmdPipelineBarrier(scb->real_cb,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdBeginQueryIndexedEXT(VkCommandBuffer cb, VkQueryPool qp, uint32_t query, VkQueryControlFlags flags, uint32_t index) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::BEGIN_Q_IDX; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = query; c.u[1] = flags; c.u[2] = index;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (!qp) return;
    auto* sqp = from_h<SmQueryPool>(qp);
    if (sqp->orig_type == VK_QUERY_TYPE_OCCLUSION || sqp->orig_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
        sm_CmdBeginQuery(cb, qp, query, flags);
    } else if (sqp->orig_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT && sqp->occ_buf && query < sqp->query_count) {
        sm_flush_draw_batch(scb);
        scb->active_pgen_qp = sqp;
        scb->active_pgen_idx = query;
        scb->active_pgen_stream = index;
    } else if (sqp->orig_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT && sqp->occ_buf && query < sqp->query_count) {
        sm_flush_draw_batch(scb);
        scb->active_xfb_qp = sqp;
        scb->active_xfb_idx = query;
    }
}
VKAPI_ATTR void VKAPI_CALL sm_CmdEndQueryIndexedEXT(VkCommandBuffer cb, VkQueryPool qp, uint32_t query, uint32_t index) {
    auto* scb = reinterpret_cast<SmCommandBuffer*>(cb);
    if (scb->is_secondary) {
        SmSecCmd c{}; c.type = SmSecCmd::END_Q_IDX; c.h[0] = (uint64_t)(uintptr_t)qp; c.u[0] = query; c.u[1] = index;
        scb->sec_cmds.push_back(std::move(c));
        return;
    }
    if (!qp) return;
    auto* sqp = from_h<SmQueryPool>(qp);
    if (sqp->orig_type == VK_QUERY_TYPE_OCCLUSION || sqp->orig_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
        sm_CmdEndQuery(cb, qp, query);
    } else if (sqp->orig_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT) {
        sm_flush_draw_batch(scb);
        if (scb->active_pgen_qp == sqp && scb->active_pgen_idx == query) {
            scb->active_pgen_qp = nullptr; scb->active_pgen_idx = 0; scb->active_pgen_stream = 0;
        }
    } else if (sqp->orig_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT) {
        sm_flush_draw_batch(scb);
        if (scb->active_xfb_qp == sqp && scb->active_xfb_idx == query) scb->active_xfb_qp = nullptr;
    }
}
VKAPI_ATTR VkResult VKAPI_CALL sm_MergePipelineCaches(VkDevice d, VkPipelineCache dst, uint32_t cnt, const VkPipelineCache* srcs) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    if (dev && dev->real_dev && dev->fn.MergePipelineCaches)
        return dev->fn.MergePipelineCaches(dev->real_dev, dst, cnt, srcs);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_GetDeviceMemoryCommitment(VkDevice, VkDeviceMemory, VkDeviceSize* pBytes) { if (pBytes) *pBytes = 0; }
VKAPI_ATTR void VKAPI_CALL sm_GetRenderAreaGranularity(VkDevice, VkRenderPass, VkExtent2D* g) { if (g) *g = {16, 16}; }
VKAPI_ATTR void VKAPI_CALL sm_GetImageSparseMemoryRequirements(VkDevice d, VkImage i, uint32_t* c, VkSparseImageMemoryRequirements* r) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto* si = from_h<SmImage>(i);
    auto fn = (PFN_vkGetImageSparseMemoryRequirements)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetImageSparseMemoryRequirements");
    if (fn && si && si->real_img) { fn(dev->real_dev, si->real_img, c, r); return; }
    if (c) *c = 0;
}
VKAPI_ATTR void VKAPI_CALL sm_GetImageSparseMemoryRequirements2(VkDevice d, const VkImageSparseMemoryRequirementsInfo2* info, uint32_t* c, VkSparseImageMemoryRequirements2* r) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetImageSparseMemoryRequirements2)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetImageSparseMemoryRequirements2");
    if (fn && info && info->image) {
        auto* si = from_h<SmImage>(info->image);
        if (si && si->real_img) {
            VkImageSparseMemoryRequirementsInfo2 m = *info;
            m.image = si->real_img;
            fn(dev->real_dev, &m, c, r);
            return;
        }
    }
    if (c) *c = 0;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_QueueBindSparse(VkQueue q, uint32_t bindInfoCount, const VkBindSparseInfo* pBindInfo, VkFence fence) {
    auto* sq = reinterpret_cast<SmQueue*>(q);
    auto* dev = sq->dev;
    if (dev->fn.QueueBindSparse) {
        std::vector<VkBindSparseInfo> mod(bindInfoCount);
        std::vector<std::vector<VkSparseBufferMemoryBindInfo>> bbinds(bindInfoCount);
        std::vector<std::vector<VkSparseImageOpaqueMemoryBindInfo>> obinds(bindInfoCount);
        std::vector<std::vector<VkSparseImageMemoryBindInfo>> ibinds(bindInfoCount);
        for (uint32_t i = 0; i < bindInfoCount; ++i) {
            mod[i] = pBindInfo[i];
            if (pBindInfo[i].bufferBindCount > 0 && pBindInfo[i].pBufferBinds) {
                bbinds[i].assign(pBindInfo[i].pBufferBinds, pBindInfo[i].pBufferBinds + pBindInfo[i].bufferBindCount);
                for (auto& b : bbinds[i]) {
                    if (b.buffer) {
                        auto* sb = from_h<SmBuffer>(b.buffer);
                        if (sb->bda_addr == 0 && dev->has_bda && (sb->usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)) {
                            VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, sb->real_buf};
                            sb->bda_addr = dev->fn.GetBufferDeviceAddress(dev->real_dev, &ai);
                            if (__builtin_expect(g_sm_dev_fault_en, 0)) sm_fault_bda_track(dev, sb->real_buf, sb->bda_addr, sb->size, "SparseBuf");
                        }
                        b.buffer = sb->real_buf;
                    }
                }
                mod[i].pBufferBinds = bbinds[i].data();
            }
            if (pBindInfo[i].imageOpaqueBindCount > 0 && pBindInfo[i].pImageOpaqueBinds) {
                obinds[i].assign(pBindInfo[i].pImageOpaqueBinds, pBindInfo[i].pImageOpaqueBinds + pBindInfo[i].imageOpaqueBindCount);
                for (auto& o : obinds[i]) { if (o.image) o.image = from_h<SmImage>(o.image)->real_img; }
                mod[i].pImageOpaqueBinds = obinds[i].data();
            }
            if (pBindInfo[i].imageBindCount > 0 && pBindInfo[i].pImageBinds) {
                ibinds[i].assign(pBindInfo[i].pImageBinds, pBindInfo[i].pImageBinds + pBindInfo[i].imageBindCount);
                for (auto& im : ibinds[i]) { if (im.image) im.image = from_h<SmImage>(im.image)->real_img; }
                mod[i].pImageBinds = ibinds[i].data();
            }
        }
        std::lock_guard<std::mutex> qlk(sq->mtx);
        VkResult sr = dev->fn.QueueBindSparse(sq->real_q, bindInfoCount, bindInfoCount ? mod.data() : nullptr, fence);
        if (sr == VK_ERROR_DEVICE_LOST) sm_dump_device_fault(dev, sq, "QueueBindSparse", sr);
        if (sr == VK_SUCCESS && __builtin_expect(g_sm_calllog_enabled, 0) && bindInfoCount > 0 && pBindInfo)
            sm_calllog_on_bind_sparse(bindInfoCount, pBindInfo);
        return sr;
    }
    if (fence != VK_NULL_HANDLE) {
        std::lock_guard<std::mutex> qlk(sq->mtx);
        dev->fn.QueueSubmit(sq->real_q, 0, nullptr, fence);
    }
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL sm_SetDebugUtilsObjectNameEXT(VkDevice, const VkDebugUtilsObjectNameInfoEXT*) { return VK_SUCCESS; }
VKAPI_ATTR VkResult VKAPI_CALL sm_SetDebugUtilsObjectTagEXT(VkDevice, const VkDebugUtilsObjectTagInfoEXT*) { return VK_SUCCESS; }
VKAPI_ATTR void VKAPI_CALL sm_CmdBeginDebugUtilsLabelEXT(VkCommandBuffer, const VkDebugUtilsLabelEXT*) {}
VKAPI_ATTR void VKAPI_CALL sm_CmdEndDebugUtilsLabelEXT(VkCommandBuffer) {}
VKAPI_ATTR void VKAPI_CALL sm_CmdInsertDebugUtilsLabelEXT(VkCommandBuffer, const VkDebugUtilsLabelEXT*) {}
VKAPI_ATTR void VKAPI_CALL sm_QueueBeginDebugUtilsLabelEXT(VkQueue, const VkDebugUtilsLabelEXT*) {}
VKAPI_ATTR void VKAPI_CALL sm_QueueEndDebugUtilsLabelEXT(VkQueue) {}
VKAPI_ATTR void VKAPI_CALL sm_QueueInsertDebugUtilsLabelEXT(VkQueue, const VkDebugUtilsLabelEXT*) {}
VKAPI_ATTR VkResult VKAPI_CALL sm_CreateDebugUtilsMessengerEXT(VkInstance, const VkDebugUtilsMessengerCreateInfoEXT*, const VkAllocationCallbacks*, VkDebugUtilsMessengerEXT* m) {
    if (m) *m = (VkDebugUtilsMessengerEXT)(uintptr_t)0xDEADBEEF;
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL sm_DestroyDebugUtilsMessengerEXT(VkInstance, VkDebugUtilsMessengerEXT, const VkAllocationCallbacks*) {}
VKAPI_ATTR void VKAPI_CALL sm_SubmitDebugUtilsMessageEXT(VkInstance, VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT*) {}

VKAPI_ATTR void VKAPI_CALL sm_CmdExecuteCommands(VkCommandBuffer cb, uint32_t count, const VkCommandBuffer* pSecondary) {
    auto* primary = reinterpret_cast<SmCommandBuffer*>(cb);
    if (!primary || !pSecondary || count == 0) return;
    if (primary->is_secondary) {
        // VK_EXT_nested_command_buffer: record child secondary command buffer handles for recursive replay!
        SmSecCmd c{}; c.type = SmSecCmd::EXEC_CMDS; c.u[0] = count;
        c.blob.resize((size_t)count * sizeof(VkCommandBuffer));
        memcpy(c.blob.data(), pSecondary, (size_t)count * sizeof(VkCommandBuffer));
        primary->sec_cmds.push_back(std::move(c));
        return;
    }
    sm_flush_layered_stack(primary);
    if (primary->rp_buckets_deferred) sm_flush_draw_batch(primary);
    primary->fast_ind.valid = false;
    if (!primary->wave_rt_jobs.empty()) sm_wave_flush_all(primary, 0u);
    for (uint32_t i = 0; i < count; ++i) {
        auto* sec = reinterpret_cast<SmCommandBuffer*>(pSecondary[i]);
        if (sec && sec->is_secondary) sm_replay_secondary_cb(primary, sec, 0u);
    }
}
VKAPI_ATTR void VKAPI_CALL sm_GetDeviceBufferMemoryRequirements(VkDevice d, const VkDeviceBufferMemoryRequirements* info, VkMemoryRequirements2* mr) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetDeviceBufferMemoryRequirements)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetDeviceBufferMemoryRequirements");
    VkBufferCreateInfo bci = *info->pCreateInfo;
    bool has_usage2 = false;
    VkExternalMemoryBufferCreateInfo ext_mem_copy{};
    bool has_ext_mem = false;
    VkBufferOpaqueCaptureAddressCreateInfo oca_copy{};
    bool has_oca = false;
    for (const auto* n = reinterpret_cast<const VkBaseInStructure*>(bci.pNext); n; n = n->pNext) {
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
    bci.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE; bci.queueFamilyIndexCount = 0; bci.pQueueFamilyIndices = nullptr;
    VkDeviceBufferMemoryRequirements m = *info; m.pCreateInfo = &bci;
    if (fn) fn(dev->real_dev, &m, mr);
}
VKAPI_ATTR void VKAPI_CALL sm_GetDeviceImageMemoryRequirements(VkDevice d, const VkDeviceImageMemoryRequirements* info, VkMemoryRequirements2* mr) {
    auto* dev = reinterpret_cast<SmDevice*>(d);
    auto fn = (PFN_vkGetDeviceImageMemoryRequirements)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetDeviceImageMemoryRequirements");
    VkImageCreateInfo ici = *info->pCreateInfo;
    ici.usage = (ici.usage & ~(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                               VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT |
                               VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR))
              | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (info->pCreateInfo->usage & (VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR))
        ici.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    if (is_depth_format(ici.format)) { ici.format = VK_FORMAT_R32_SFLOAT; ici.flags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT; ici.pNext = nullptr; ici.usage |= VK_IMAGE_USAGE_SAMPLED_BIT; }
    else if (ici.format == SM_VK_FORMAT_A8_UNORM && !sm_pd_supports_native_a8(dev->pd)) { ici.format = VK_FORMAT_R8_UNORM; ici.flags &= ~VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT; ici.pNext = nullptr; }
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE; ici.queueFamilyIndexCount = 0; ici.pQueueFamilyIndices = nullptr;
    bool alias = dev->pd->profile.enable_linear_aliasing && sm_can_linear_alias(dev, info->pCreateInfo);
    if (alias) {
        ici.tiling = VK_IMAGE_TILING_LINEAR;
        ici.flags |= VK_IMAGE_CREATE_ALIAS_BIT;
        if (ici.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) ici.flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    }
    VkDeviceImageMemoryRequirements m = *info; m.pCreateInfo = &ici;
    if (fn && mr) {
        mr->memoryRequirements = {};
        VkImageCreateInfo qci = *info->pCreateInfo;
        qci.usage &= ~VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
        if (info->pCreateInfo->usage & VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR)
            qci.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        qci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        qci.queueFamilyIndexCount = 0; qci.pQueueFamilyIndices = nullptr;
        VkDeviceImageMemoryRequirements qm = *info; qm.pCreateInfo = &qci;
        VkMemoryDedicatedRequirements qdr{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS, nullptr, VK_FALSE, VK_FALSE};
        VkMemoryRequirements2 qmr{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &qdr, {}};
        fn(dev->real_dev, &qm, &qmr);
        fn(dev->real_dev, &m, mr);
        if (mr->memoryRequirements.size == 0 && qmr.memoryRequirements.size > 0) {
            mr->memoryRequirements = qmr.memoryRequirements;
        }
        if (alias) {
            uint32_t bpp = sm_format_bpp(info->pCreateInfo->format);
            VkDeviceSize bsz = std::max<VkDeviceSize>(256, std::max(mr->memoryRequirements.size,
                (VkDeviceSize)info->pCreateInfo->extent.width * info->pCreateInfo->extent.height * bpp));
            auto bfn = (PFN_vkGetDeviceBufferMemoryRequirements)dev->pd->inst->fn.GetDeviceProcAddr(dev->real_dev, "vkGetDeviceBufferMemoryRequirements");
            if (bfn) {
                VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, bsz,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_SHARING_MODE_EXCLUSIVE};
                VkDeviceBufferMemoryRequirements bmri{VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS, nullptr, &bci};
                VkMemoryRequirements2 bmr{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
                bfn(dev->real_dev, &bmri, &bmr);
                if (bmr.memoryRequirements.size > mr->memoryRequirements.size) mr->memoryRequirements.size = bmr.memoryRequirements.size;
                if (bmr.memoryRequirements.alignment > mr->memoryRequirements.alignment) mr->memoryRequirements.alignment = bmr.memoryRequirements.alignment;
                if (mr->memoryRequirements.memoryTypeBits & bmr.memoryRequirements.memoryTypeBits)
                    mr->memoryRequirements.memoryTypeBits &= bmr.memoryRequirements.memoryTypeBits;
            }
        }
        if (qmr.memoryRequirements.size > 0) {
            for (auto* n = reinterpret_cast<VkBaseOutStructure*>(mr->pNext); n; n = n->pNext) {
                if (n->sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
                    auto* dr = reinterpret_cast<VkMemoryDedicatedRequirements*>(n);
                    dr->prefersDedicatedAllocation = qdr.prefersDedicatedAllocation;
                    dr->requiresDedicatedAllocation = qdr.requiresDedicatedAllocation;
                }
            }
        }
    }
}

