#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Pure, lossless pre-trim semaphore state fix layer for GFXReconstruct trimmed replays.
// Handles QueueSubmit, QueueSubmit2(KHR), QueueBindSparse, QueuePresentKHR,
// AcquireNextImage(2)KHR, and WaitSemaphores(KHR).
// Strips waits ONLY on binary semaphores never signaled since trim state-load, and advances
// pre-trim timeline semaphores whose wait counter exceeds the post-trim signal counter.
// Never drops or alters any draw call, dispatch, barrier, sparse bind, or shader.

static std::mutex g_mtx;
static bool g_quiet = false;
static bool g_trace = false;

struct DevData {
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkGetDeviceProcAddr gdpa = nullptr;
    PFN_vkDestroyDevice DestroyDevice = nullptr;
    PFN_vkCreateSemaphore CreateSemaphore = nullptr;
    PFN_vkDestroySemaphore DestroySemaphore = nullptr;
    PFN_vkSignalSemaphore SignalSemaphore = nullptr;
    PFN_vkSignalSemaphoreKHR SignalSemaphoreKHR = nullptr;
    PFN_vkGetSemaphoreCounterValue GetSemaphoreCounterValue = nullptr;
    PFN_vkGetSemaphoreCounterValueKHR GetSemaphoreCounterValueKHR = nullptr;
    PFN_vkWaitSemaphores WaitSemaphores = nullptr;
    PFN_vkWaitSemaphoresKHR WaitSemaphoresKHR = nullptr;
    PFN_vkAcquireNextImageKHR AcquireNextImageKHR = nullptr;
    PFN_vkAcquireNextImage2KHR AcquireNextImage2KHR = nullptr;
    PFN_vkQueueSubmit QueueSubmit = nullptr;
    PFN_vkQueueSubmit2 QueueSubmit2 = nullptr;
    PFN_vkQueueSubmit2KHR QueueSubmit2KHR = nullptr;
    PFN_vkQueueBindSparse QueueBindSparse = nullptr;
    PFN_vkQueuePresentKHR QueuePresentKHR = nullptr;
    std::unordered_set<VkSemaphore> binary_sems;
    std::unordered_set<VkSemaphore> binary_signaled;
    std::unordered_map<VkSemaphore, uint64_t> timeline_max_sig;
    uint64_t stripped_bin = 0;
    uint64_t advanced_tl = 0;
    uint64_t sparse_calls = 0;
};

static std::unordered_map<void*, PFN_vkGetInstanceProcAddr> g_inst_gipa;
static std::unordered_map<void*, PFN_vkDestroyInstance> g_inst_destroy;
static std::unordered_map<void*, DevData*> g_dev_map;
static inline void* dkey(void* h) { return *(void**)h; }

static void init_env() {
    static bool done = false;
    if (done) return;
    done = true;
    if (const char* s = getenv("TRIM_SEM_FIX_QUIET")) g_quiet = (atoi(s) != 0);
    if (const char* s = getenv("TRIM_SEM_FIX_TRACE")) g_trace = (atoi(s) != 0);
}

static void ensure_tl(DevData* dd, VkSemaphore sem, uint64_t wv, const char* where) {
    auto it = dd->timeline_max_sig.find(sem);
    if (it == dd->timeline_max_sig.end() || wv <= it->second) return;
    uint64_t cur = 0;
    auto fg = dd->GetSemaphoreCounterValue ? dd->GetSemaphoreCounterValue : dd->GetSemaphoreCounterValueKHR;
    auto fs = dd->SignalSemaphore ? dd->SignalSemaphore : dd->SignalSemaphoreKHR;
    if (fg) fg(dd->device, sem, &cur);
    if (wv > cur && fs) {
        VkSemaphoreSignalInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, nullptr, sem, wv};
        fs(dd->device, &si);
        dd->advanced_tl++;
        if (!g_quiet && (g_trace || dd->advanced_tl <= 32))
            fprintf(stderr, "[TrimSemFix] Advanced pre-trim timeline sem=%p %llu -> %llu (%s)\n",
                    (void*)sem, (unsigned long long)cur, (unsigned long long)wv, where);
    }
    it->second = wv;
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateSemaphore(
    VkDevice d, const VkSemaphoreCreateInfo* ci, const VkAllocationCallbacks* a, VkSemaphore* s) {
    DevData* dd;
    { std::lock_guard<std::mutex> lk(g_mtx); dd = g_dev_map[dkey(d)]; }
    VkResult r = dd->CreateSemaphore(d, ci, a, s);
    if (r == VK_SUCCESS && s && *s) {
        bool tl = false; uint64_t iv = 0;
        for (auto* p = (const VkBaseInStructure*)(ci ? ci->pNext : nullptr); p; p = p->pNext) {
            if (p->sType == VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO) {
                auto* tc = (const VkSemaphoreTypeCreateInfo*)p;
                if (tc->semaphoreType == VK_SEMAPHORE_TYPE_TIMELINE) { tl = true; iv = tc->initialValue; }
            }
        }
        std::lock_guard<std::mutex> lk(g_mtx);
        if (tl) dd->timeline_max_sig[*s] = iv;
        else { dd->binary_sems.insert(*s); dd->binary_signaled.erase(*s); }
    }
    return r;
}

static VKAPI_ATTR void VKAPI_CALL hk_DestroySemaphore(VkDevice d, VkSemaphore s, const VkAllocationCallbacks* a) {
    DevData* dd;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        dd = g_dev_map[dkey(d)];
        dd->binary_sems.erase(s);
        dd->binary_signaled.erase(s);
        dd->timeline_max_sig.erase(s);
    }
    dd->DestroySemaphore(d, s, a);
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_SignalSemaphore(VkDevice d, const VkSemaphoreSignalInfo* si) {
    DevData* dd;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        dd = g_dev_map[dkey(d)];
        if (si) {
            auto it = dd->timeline_max_sig.find(si->semaphore);
            if (it != dd->timeline_max_sig.end() && si->value > it->second) it->second = si->value;
        }
    }
    return dd->SignalSemaphore(d, si);
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_SignalSemaphoreKHR(VkDevice d, const VkSemaphoreSignalInfo* si) {
    DevData* dd;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        dd = g_dev_map[dkey(d)];
        if (si) {
            auto it = dd->timeline_max_sig.find(si->semaphore);
            if (it != dd->timeline_max_sig.end() && si->value > it->second) it->second = si->value;
        }
    }
    return dd->SignalSemaphoreKHR(d, si);
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_WaitSemaphores(VkDevice d, const VkSemaphoreWaitInfo* wi, uint64_t t) {
    DevData* dd;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        dd = g_dev_map[dkey(d)];
        if (wi && wi->pSemaphores && wi->pValues) {
            for (uint32_t i = 0; i < wi->semaphoreCount; ++i) {
                if (g_trace) fprintf(stderr, "[TrimSemFix] WaitSemaphores sem=%p val=%llu timeout=%llu\n",
                                     (void*)wi->pSemaphores[i], (unsigned long long)wi->pValues[i], (unsigned long long)t);
                ensure_tl(dd, wi->pSemaphores[i], wi->pValues[i], "WaitSemaphores");
            }
        }
    }
    return dd->WaitSemaphores(d, wi, t);
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_WaitSemaphoresKHR(VkDevice d, const VkSemaphoreWaitInfo* wi, uint64_t t) {
    DevData* dd;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        dd = g_dev_map[dkey(d)];
        if (wi && wi->pSemaphores && wi->pValues) {
            for (uint32_t i = 0; i < wi->semaphoreCount; ++i) {
                if (g_trace) fprintf(stderr, "[TrimSemFix] WaitSemaphoresKHR sem=%p val=%llu timeout=%llu\n",
                                     (void*)wi->pSemaphores[i], (unsigned long long)wi->pValues[i], (unsigned long long)t);
                ensure_tl(dd, wi->pSemaphores[i], wi->pValues[i], "WaitSemaphoresKHR");
            }
        }
    }
    return dd->WaitSemaphoresKHR(d, wi, t);
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_ANI(
    VkDevice d, VkSwapchainKHR sc, uint64_t t, VkSemaphore s, VkFence f, uint32_t* idx) {
    DevData* dd; { std::lock_guard<std::mutex> lk(g_mtx); dd = g_dev_map[dkey(d)]; }
    VkResult r = dd->AcquireNextImageKHR(d, sc, t, s, f, idx);
    if ((r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) && s) {
        std::lock_guard<std::mutex> lk(g_mtx);
        dd->binary_signaled.insert(s);
    }
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_ANI2(VkDevice d, const VkAcquireNextImageInfoKHR* info, uint32_t* idx) {
    DevData* dd; { std::lock_guard<std::mutex> lk(g_mtx); dd = g_dev_map[dkey(d)]; }
    VkResult r = dd->AcquireNextImage2KHR(d, info, idx);
    if ((r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR) && info && info->semaphore) {
        std::lock_guard<std::mutex> lk(g_mtx);
        dd->binary_signaled.insert(info->semaphore);
    }
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_QS(VkQueue q, uint32_t c, const VkSubmitInfo* ps, VkFence f) {
    DevData* dd;
    std::vector<VkSubmitInfo> mods(c);
    std::vector<std::vector<VkSemaphore>> ws(c);
    std::vector<std::vector<VkPipelineStageFlags>> wst(c);
    std::vector<std::vector<uint64_t>> wv(c);
    std::vector<VkTimelineSemaphoreSubmitInfo> tlc(c);
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        dd = g_dev_map[dkey(q)];
        for (uint32_t i = 0; i < c; ++i) {
            mods[i] = ps[i];
            const VkTimelineSemaphoreSubmitInfo* tlo = nullptr;
            for (auto* p = (const VkBaseInStructure*)ps[i].pNext; p; p = p->pNext)
                if (p->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                    tlo = (const VkTimelineSemaphoreSubmitInfo*)p; break;
                }
            bool drop = false;
            for (uint32_t w = 0; w < ps[i].waitSemaphoreCount; ++w) {
                VkSemaphore s = ps[i].pWaitSemaphores[w];
                uint64_t v = (tlo && w < tlo->waitSemaphoreValueCount) ? tlo->pWaitSemaphoreValues[w] : 0;
                if (dd->timeline_max_sig.count(s)) {
                    ensure_tl(dd, s, v, "QueueSubmit");
                    ws[i].push_back(s); wst[i].push_back(ps[i].pWaitDstStageMask[w]); wv[i].push_back(v);
                } else if (dd->binary_sems.count(s)) {
                    if (dd->binary_signaled.count(s)) {
                        dd->binary_signaled.erase(s);
                        ws[i].push_back(s); wst[i].push_back(ps[i].pWaitDstStageMask[w]); wv[i].push_back(v);
                    } else {
                        drop = true; dd->stripped_bin++;
                        if (!g_quiet && (g_trace || dd->stripped_bin <= 32))
                            fprintf(stderr, "[TrimSemFix] STRIP unsignaled bin wait sem=%p (QueueSubmit)\n", (void*)s);
                    }
                } else {
                    ws[i].push_back(s); wst[i].push_back(ps[i].pWaitDstStageMask[w]); wv[i].push_back(v);
                }
            }
            if (drop) {
                mods[i].waitSemaphoreCount = (uint32_t)ws[i].size();
                mods[i].pWaitSemaphores = ws[i].empty() ? nullptr : ws[i].data();
                mods[i].pWaitDstStageMask = wst[i].empty() ? nullptr : wst[i].data();
                if (tlo) {
                    tlc[i] = *tlo; tlc[i].pNext = nullptr;
                    tlc[i].waitSemaphoreValueCount = (uint32_t)wv[i].size();
                    tlc[i].pWaitSemaphoreValues = wv[i].empty() ? nullptr : wv[i].data();
                    mods[i].pNext = &tlc[i];
                }
            }
            for (uint32_t si = 0; si < ps[i].signalSemaphoreCount; ++si) {
                VkSemaphore s = ps[i].pSignalSemaphores[si];
                auto it = dd->timeline_max_sig.find(s);
                if (it != dd->timeline_max_sig.end()) {
                    uint64_t v = (tlo && si < tlo->signalSemaphoreValueCount) ? tlo->pSignalSemaphoreValues[si] : 0;
                    if (v > it->second) it->second = v;
                } else {
                    dd->binary_signaled.insert(s);
                }
            }
        }
    }
    return dd->QueueSubmit(q, c, c ? mods.data() : nullptr, f);
}

static VkResult do_QS2(PFN_vkQueueSubmit2 fn, VkQueue q, uint32_t c, const VkSubmitInfo2* ps, VkFence f) {
    DevData* dd;
    std::vector<VkSubmitInfo2> mods(c);
    std::vector<std::vector<VkSemaphoreSubmitInfo>> wi(c);
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        dd = g_dev_map[dkey(q)];
        for (uint32_t i = 0; i < c; ++i) {
            mods[i] = ps[i];
            bool drop = false;
            for (uint32_t w = 0; w < ps[i].waitSemaphoreInfoCount; ++w) {
                const auto& x = ps[i].pWaitSemaphoreInfos[w];
                if (dd->timeline_max_sig.count(x.semaphore)) {
                    ensure_tl(dd, x.semaphore, x.value, "QueueSubmit2"); wi[i].push_back(x);
                } else if (dd->binary_sems.count(x.semaphore)) {
                    if (dd->binary_signaled.count(x.semaphore)) {
                        dd->binary_signaled.erase(x.semaphore); wi[i].push_back(x);
                    } else {
                        drop = true; dd->stripped_bin++;
                        if (!g_quiet && (g_trace || dd->stripped_bin <= 32))
                            fprintf(stderr, "[TrimSemFix] STRIP unsignaled bin wait sem=%p (QueueSubmit2)\n", (void*)x.semaphore);
                    }
                } else {
                    wi[i].push_back(x);
                }
            }
            if (drop) {
                mods[i].waitSemaphoreInfoCount = (uint32_t)wi[i].size();
                mods[i].pWaitSemaphoreInfos = wi[i].empty() ? nullptr : wi[i].data();
            }
            for (uint32_t si = 0; si < ps[i].signalSemaphoreInfoCount; ++si) {
                const auto& x = ps[i].pSignalSemaphoreInfos[si];
                auto it = dd->timeline_max_sig.find(x.semaphore);
                if (it != dd->timeline_max_sig.end()) {
                    if (x.value > it->second) it->second = x.value;
                } else {
                    dd->binary_signaled.insert(x.semaphore);
                }
            }
        }
    }
    return fn(q, c, c ? mods.data() : nullptr, f);
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_QS2(VkQueue q, uint32_t c, const VkSubmitInfo2* ps, VkFence f) {
    DevData* dd; { std::lock_guard<std::mutex> lk(g_mtx); dd = g_dev_map[dkey(q)]; }
    return do_QS2(dd->QueueSubmit2, q, c, ps, f);
}
static VKAPI_ATTR VkResult VKAPI_CALL hk_QS2KHR(VkQueue q, uint32_t c, const VkSubmitInfo2* ps, VkFence f) {
    DevData* dd; { std::lock_guard<std::mutex> lk(g_mtx); dd = g_dev_map[dkey(q)]; }
    return do_QS2(dd->QueueSubmit2KHR, q, c, ps, f);
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_BindSparse(VkQueue q, uint32_t c, const VkBindSparseInfo* pb, VkFence f) {
    DevData* dd;
    std::vector<VkBindSparseInfo> mods(c);
    std::vector<std::vector<VkSemaphore>> ws(c);
    std::vector<std::vector<uint64_t>> wv(c);
    std::vector<VkTimelineSemaphoreSubmitInfo> tlc(c);
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        dd = g_dev_map[dkey(q)];
        dd->sparse_calls++;
        for (uint32_t i = 0; i < c; ++i) {
            mods[i] = pb[i];
            const VkTimelineSemaphoreSubmitInfo* tlo = nullptr;
            for (auto* p = (const VkBaseInStructure*)pb[i].pNext; p; p = p->pNext)
                if (p->sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
                    tlo = (const VkTimelineSemaphoreSubmitInfo*)p; break;
                }
            bool drop = false;
            for (uint32_t w = 0; w < pb[i].waitSemaphoreCount; ++w) {
                VkSemaphore s = pb[i].pWaitSemaphores[w];
                uint64_t v = (tlo && w < tlo->waitSemaphoreValueCount) ? tlo->pWaitSemaphoreValues[w] : 0;
                if (dd->timeline_max_sig.count(s)) {
                    ensure_tl(dd, s, v, "QueueBindSparse");
                    ws[i].push_back(s); wv[i].push_back(v);
                } else if (dd->binary_sems.count(s)) {
                    if (dd->binary_signaled.count(s)) {
                        dd->binary_signaled.erase(s);
                        ws[i].push_back(s); wv[i].push_back(v);
                    } else {
                        drop = true; dd->stripped_bin++;
                        if (!g_quiet && (g_trace || dd->stripped_bin <= 32))
                            fprintf(stderr, "[TrimSemFix] STRIP unsignaled bin wait sem=%p (QueueBindSparse)\n", (void*)s);
                    }
                } else {
                    ws[i].push_back(s); wv[i].push_back(v);
                }
            }
            if (drop) {
                mods[i].waitSemaphoreCount = (uint32_t)ws[i].size();
                mods[i].pWaitSemaphores = ws[i].empty() ? nullptr : ws[i].data();
                if (tlo) {
                    tlc[i] = *tlo; tlc[i].pNext = nullptr;
                    tlc[i].waitSemaphoreValueCount = (uint32_t)wv[i].size();
                    tlc[i].pWaitSemaphoreValues = wv[i].empty() ? nullptr : wv[i].data();
                    mods[i].pNext = &tlc[i];
                }
            }
            for (uint32_t si = 0; si < pb[i].signalSemaphoreCount; ++si) {
                VkSemaphore s = pb[i].pSignalSemaphores[si];
                auto it = dd->timeline_max_sig.find(s);
                if (it != dd->timeline_max_sig.end()) {
                    uint64_t v = (tlo && si < tlo->signalSemaphoreValueCount) ? tlo->pSignalSemaphoreValues[si] : 0;
                    if (v > it->second) it->second = v;
                } else {
                    dd->binary_signaled.insert(s);
                }
            }
        }
    }
    return dd->QueueBindSparse(q, c, c ? mods.data() : nullptr, f);
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_Present(VkQueue q, const VkPresentInfoKHR* pi) {
    DevData* dd; VkPresentInfoKHR mod = *pi; std::vector<VkSemaphore> kept;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        dd = g_dev_map[dkey(q)];
        bool drop = false;
        for (uint32_t i = 0; i < pi->waitSemaphoreCount; ++i) {
            VkSemaphore s = pi->pWaitSemaphores[i];
            if (dd->binary_sems.count(s)) {
                if (dd->binary_signaled.count(s)) { dd->binary_signaled.erase(s); kept.push_back(s); }
                else {
                    drop = true; dd->stripped_bin++;
                    if (!g_quiet && (g_trace || dd->stripped_bin <= 32))
                        fprintf(stderr, "[TrimSemFix] STRIP unsignaled bin wait sem=%p (Present)\n", (void*)s);
                }
            } else {
                kept.push_back(s);
            }
        }
        if (drop) {
            mod.waitSemaphoreCount = (uint32_t)kept.size();
            mod.pWaitSemaphores = kept.empty() ? nullptr : kept.data();
        }
    }
    return dd->QueuePresentKHR(q, &mod);
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateDevice(
    VkPhysicalDevice pd, const VkDeviceCreateInfo* ci, const VkAllocationCallbacks* a, VkDevice* dev) {
    init_env();
    auto* ch = (VkLayerDeviceCreateInfo*)ci->pNext;
    while (ch && !(ch->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && ch->function == VK_LAYER_LINK_INFO))
        ch = (VkLayerDeviceCreateInfo*)ch->pNext;
    if (!ch) return VK_ERROR_INITIALIZATION_FAILED;
    auto gipa = ch->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    auto gdpa = ch->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    ch->u.pLayerInfo = ch->u.pLayerInfo->pNext;
    VkResult r = ((PFN_vkCreateDevice)gipa(VK_NULL_HANDLE, "vkCreateDevice"))(pd, ci, a, dev);
    if (r != VK_SUCCESS) return r;
    auto* dd = new DevData(); dd->device = *dev; dd->gdpa = gdpa;
    #define LD(n) dd->n = (PFN_vk##n)gdpa(*dev, "vk" #n)
    LD(DestroyDevice); LD(CreateSemaphore); LD(DestroySemaphore); LD(SignalSemaphore); LD(SignalSemaphoreKHR);
    LD(GetSemaphoreCounterValue); LD(GetSemaphoreCounterValueKHR); LD(WaitSemaphores); LD(WaitSemaphoresKHR);
    LD(AcquireNextImageKHR); LD(AcquireNextImage2KHR); LD(QueueSubmit); LD(QueueSubmit2); LD(QueueSubmit2KHR);
    LD(QueueBindSparse); LD(QueuePresentKHR);
    #undef LD
    std::lock_guard<std::mutex> lk(g_mtx);
    g_dev_map[dkey(*dev)] = dd;
    return r;
}

static VKAPI_ATTR void VKAPI_CALL hk_DestroyDevice(VkDevice d, const VkAllocationCallbacks* a) {
    DevData* dd = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        auto it = g_dev_map.find(dkey(d));
        if (it != g_dev_map.end()) { dd = it->second; g_dev_map.erase(it); }
    }
    if (dd) {
        if (!g_quiet)
            fprintf(stderr, "[TrimSemFix] Summary: stripped_bin=%llu advanced_tl=%llu sparse=%llu\n",
                    (unsigned long long)dd->stripped_bin, (unsigned long long)dd->advanced_tl,
                    (unsigned long long)dd->sparse_calls);
        dd->DestroyDevice(d, a);
        delete dd;
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL hk_CreateInstance(
    const VkInstanceCreateInfo* ci, const VkAllocationCallbacks* a, VkInstance* inst) {
    init_env();
    auto* ch = (VkLayerInstanceCreateInfo*)ci->pNext;
    while (ch && !(ch->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && ch->function == VK_LAYER_LINK_INFO))
        ch = (VkLayerInstanceCreateInfo*)ch->pNext;
    if (!ch) return VK_ERROR_INITIALIZATION_FAILED;
    auto gipa = ch->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    ch->u.pLayerInfo = ch->u.pLayerInfo->pNext;
    VkResult r = ((PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance"))(ci, a, inst);
    if (r != VK_SUCCESS) return r;
    std::lock_guard<std::mutex> lk(g_mtx);
    g_inst_gipa[dkey(*inst)] = gipa;
    g_inst_destroy[dkey(*inst)] = (PFN_vkDestroyInstance)gipa(*inst, "vkDestroyInstance");
    return r;
}

static VKAPI_ATTR void VKAPI_CALL hk_DestroyInstance(VkInstance inst, const VkAllocationCallbacks* a) {
    PFN_vkDestroyInstance fn = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        auto it = g_inst_destroy.find(dkey(inst));
        if (it != g_inst_destroy.end()) { fn = it->second; g_inst_destroy.erase(it); }
        g_inst_gipa.erase(dkey(inst));
    }
    if (fn) fn(inst, a);
}

extern "C" {
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL trimSem_GetDeviceProcAddr(VkDevice d, const char* n) {
    if (!strcmp(n, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)trimSem_GetDeviceProcAddr;
    if (!strcmp(n, "vkDestroyDevice")) return (PFN_vkVoidFunction)hk_DestroyDevice;
    if (!strcmp(n, "vkCreateSemaphore")) return (PFN_vkVoidFunction)hk_CreateSemaphore;
    if (!strcmp(n, "vkDestroySemaphore")) return (PFN_vkVoidFunction)hk_DestroySemaphore;
    if (!strcmp(n, "vkSignalSemaphore")) return (PFN_vkVoidFunction)hk_SignalSemaphore;
    if (!strcmp(n, "vkSignalSemaphoreKHR")) return (PFN_vkVoidFunction)hk_SignalSemaphoreKHR;
    if (!strcmp(n, "vkWaitSemaphores")) return (PFN_vkVoidFunction)hk_WaitSemaphores;
    if (!strcmp(n, "vkWaitSemaphoresKHR")) return (PFN_vkVoidFunction)hk_WaitSemaphoresKHR;
    if (!strcmp(n, "vkAcquireNextImageKHR")) return (PFN_vkVoidFunction)hk_ANI;
    if (!strcmp(n, "vkAcquireNextImage2KHR")) return (PFN_vkVoidFunction)hk_ANI2;
    if (!strcmp(n, "vkQueueSubmit")) return (PFN_vkVoidFunction)hk_QS;
    if (!strcmp(n, "vkQueueSubmit2")) return (PFN_vkVoidFunction)hk_QS2;
    if (!strcmp(n, "vkQueueSubmit2KHR")) return (PFN_vkVoidFunction)hk_QS2KHR;
    if (!strcmp(n, "vkQueueBindSparse")) return (PFN_vkVoidFunction)hk_BindSparse;
    if (!strcmp(n, "vkQueuePresentKHR")) return (PFN_vkVoidFunction)hk_Present;
    std::lock_guard<std::mutex> lk(g_mtx);
    auto it = g_dev_map.find(dkey(d));
    return (it != g_dev_map.end() && it->second->gdpa) ? it->second->gdpa(d, n) : nullptr;
}
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL trimSem_GetInstanceProcAddr(VkInstance i, const char* n) {
    if (!strcmp(n, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)trimSem_GetInstanceProcAddr;
    if (!strcmp(n, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)trimSem_GetDeviceProcAddr;
    if (!strcmp(n, "vkCreateInstance")) return (PFN_vkVoidFunction)hk_CreateInstance;
    if (!strcmp(n, "vkDestroyInstance")) return (PFN_vkVoidFunction)hk_DestroyInstance;
    if (!strcmp(n, "vkCreateDevice")) return (PFN_vkVoidFunction)hk_CreateDevice;
    if (!i) return nullptr;
    std::lock_guard<std::mutex> lk(g_mtx);
    auto it = g_inst_gipa.find(dkey(i));
    return (it != g_inst_gipa.end() && it->second) ? it->second(i, n) : nullptr;
}
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance i, const char* n) {
    return trimSem_GetInstanceProcAddr(i, n);
}
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice d, const char* n) {
    return trimSem_GetDeviceProcAddr(d, n);
}
VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface* pVer) {
    if (!pVer || pVer->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) return VK_ERROR_INITIALIZATION_FAILED;
    if (pVer->loaderLayerInterfaceVersion >= 2) {
        pVer->loaderLayerInterfaceVersion = 2;
        pVer->pfnGetInstanceProcAddr = trimSem_GetInstanceProcAddr;
        pVer->pfnGetDeviceProcAddr = trimSem_GetDeviceProcAddr;
        pVer->pfnGetPhysicalDeviceProcAddr = nullptr;
    }
    return VK_SUCCESS;
}
}
